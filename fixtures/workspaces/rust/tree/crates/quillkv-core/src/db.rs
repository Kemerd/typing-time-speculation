//! The database handle: open, write, read, flush and compact.
//!
//! Concurrency model: one mutex guards the mutable state (active memtable,
//! WAL, version set). Writers, flushes and compactions run under it. Readers
//! take it only long enough to clone the memtable and version `Arc`s and then
//! search without holding it.

use crate::batch::{BatchOp, WriteBatch};
use crate::compaction::{self, CompactionContext};
use crate::error::{Error, Result};
use crate::iterator::{vec_iter, EntryIter, MergingIterator, UserIter};
use crate::manifest::VersionEdit;
use crate::memtable::MemTable;
use crate::options::{Options, MAX_KEY_LEN, NUM_LEVELS};
use crate::sstable_writer::{self, TableBuilder};
use crate::table_cache::TableCache;
use crate::types::{user_key_of, Entry, LookupResult, SeqNo, MAX_SEQ};
use crate::version::{FileMeta, Version, VersionSet};
use crate::wal::{self, WalWriter};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

/// How many times a read retries after a table vanished under it.
const READ_RETRIES: usize = 3;

/// A point-in-time summary of the database, for tooling and tests.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DbStats {
    /// Highest sequence number assigned.
    pub last_seq: SeqNo,
    /// Bytes buffered in the active memtable.
    pub memtable_bytes: usize,
    /// Table count per level.
    pub files_per_level: Vec<usize>,
    /// Table bytes per level.
    pub bytes_per_level: Vec<u64>,
    /// Compaction jobs run since the database was opened.
    pub compactions_run: u64,
    /// Lookups the bloom filters answered without reading a block.
    pub bloom_skips: u64,
}

/// Mutable state guarded by the database mutex.
struct State {
    mem: Arc<MemTable>,
    wal: WalWriter,
    wal_number: u64,
    versions: VersionSet,
    last_seq: SeqNo,
    compactions_run: u64,
    closed: bool,
}

struct Inner {
    dir: PathBuf,
    options: Options,
    state: Mutex<State>,
    cache: TableCache,
}

/// Handle to an open database. Cloning is cheap and shares the same store.
#[derive(Clone)]
pub struct Db {
    inner: Arc<Inner>,
}

/// Applies every operation of `batch` to `mem`, numbering from `first_seq`.
fn apply_batch(mem: &MemTable, first_seq: SeqNo, batch: &WriteBatch) {
    for (i, op) in batch.ops().iter().enumerate() {
        let seq = first_seq + i as u64;
        match op {
            BatchOp::Put(k, v) => mem.add(seq, op.kind(), k, v),
            BatchOp::Delete(k) => mem.add(seq, op.kind(), k, &[]),
        }
    }
}

/// Numbers of the `.log` files found in `dir`, ascending.
fn list_log_numbers(dir: &Path) -> Result<Vec<u64>> {
    let mut numbers = Vec::new();
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if let Some(stem) = name.strip_suffix(".log") {
            if let Ok(n) = stem.parse::<u64>() {
                numbers.push(n);
            }
        }
    }
    numbers.sort_unstable();
    Ok(numbers)
}

impl Db {
    /// Opens (and with `create_if_missing`, creates) the database in `path`.
    ///
    /// Recovery replays every WAL newer than the manifest's log number into a
    /// memtable and flushes it, so the database starts with an empty WAL.
    pub fn open(path: impl AsRef<Path>, options: Options) -> Result<Db> {
        options.validate()?;
        let dir = path.as_ref().to_path_buf();
        if options.create_if_missing {
            fs::create_dir_all(&dir)?;
        } else if !dir.is_dir() {
            return Err(Error::NotFound(format!("no database in {}", dir.display())));
        }

        let mut versions = VersionSet::open(&dir, options.create_if_missing)?;
        let mem = MemTable::new();
        let mut last_seq = versions.last_seq();

        // Replay unflushed logs in order; each record is one write batch.
        for number in list_log_numbers(&dir)? {
            versions.mark_file_used(number);
            if number < versions.log_number() {
                continue;
            }
            for record in wal::read_all(&dir.join(wal::file_name(number)))? {
                let (first_seq, batch) = WriteBatch::decode(&record)?;
                apply_batch(&mem, first_seq, &batch);
                if !batch.is_empty() {
                    last_seq = last_seq.max(first_seq + batch.len() as u64 - 1);
                }
            }
        }

        let wal_number = versions.new_file_number();
        let wal = WalWriter::create(&dir.join(wal::file_name(wal_number)), options.sync_wal)?;
        let db = Db {
            inner: Arc::new(Inner {
                cache: TableCache::new(&dir),
                state: Mutex::new(State {
                    mem: Arc::new(mem),
                    wal,
                    wal_number,
                    versions,
                    last_seq,
                    compactions_run: 0,
                    closed: false,
                }),
                dir,
                options,
            }),
        };

        // Flush whatever recovery found, rotate to a clean log and sweep stale files.
        {
            let mut state = db.lock()?;
            db.flush_locked(&mut state)?;
            db.remove_obsolete_files(&state)?;
        }
        Ok(db)
    }

    /// Locks the state, mapping a poisoned mutex to an error instead of a panic.
    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        self.inner
            .state
            .lock()
            .map_err(|_| Error::corruption("database state lock was poisoned"))
    }

    /// Locks the state and refuses to continue when the handle is closed.
    fn lock_open(&self) -> Result<MutexGuard<'_, State>> {
        let state = self.lock()?;
        if state.closed {
            return Err(Error::Closed);
        }
        Ok(state)
    }

    /// Stores `value` under `key`.
    pub fn put(&self, key: &[u8], value: &[u8]) -> Result<()> {
        let mut batch = WriteBatch::new();
        batch.put(key, value)?;
        self.write(&batch)
    }

    /// Removes `key`. Deleting a missing key is not an error.
    pub fn delete(&self, key: &[u8]) -> Result<()> {
        let mut batch = WriteBatch::new();
        batch.delete(key)?;
        self.write(&batch)
    }

    /// Applies `batch` atomically: logged as one WAL record, then memtable.
    pub fn write(&self, batch: &WriteBatch) -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        let mut state = self.lock_open()?;
        let first_seq = state.last_seq + 1;
        let last = first_seq + batch.len() as u64 - 1;
        if last > MAX_SEQ {
            return Err(Error::invalid("sequence numbers exhausted"));
        }

        // Log first: once the record is in the WAL the write survives a crash.
        state.wal.append(&batch.encode(first_seq))?;
        apply_batch(&state.mem, first_seq, batch);
        state.last_seq = last;

        if state.mem.approximate_bytes() >= self.inner.options.write_buffer_bytes {
            self.flush_locked(&mut state)?;
            self.maybe_compact_locked(&mut state)?;
        }
        Ok(())
    }

    /// Newest value of `key`, or `None` when it is absent or deleted.
    pub fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        if key.is_empty() || key.len() > MAX_KEY_LEN {
            return Err(Error::invalid("key must be 1..=MAX_KEY_LEN bytes"));
        }
        // A compaction can delete a table between taking the version and
        // opening the file; a fresh version fixes that, so retry a few times.
        let mut attempt = 0;
        loop {
            match self.get_once(key) {
                Err(Error::NotFound(_)) if attempt + 1 < READ_RETRIES => attempt += 1,
                other => return other,
            }
        }
    }

    /// One lookup pass against a consistent view of memtable and tables.
    fn get_once(&self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        let (mem, version, snapshot) = {
            let state = self.lock_open()?;
            (Arc::clone(&state.mem), state.versions.current(), state.last_seq)
        };
        // Memtable first: it always holds the newest data.
        if let Some(found) = mem.get(key, snapshot) {
            return Ok(into_option(found));
        }
        // Then tables, newest level-0 file first, one file per deeper level.
        for (_level, meta) in version.files_for_key(key) {
            let table = self.inner.cache.get(meta.number)?;
            if let Some(found) = table.get(key, snapshot)? {
                return Ok(into_option(found));
            }
        }
        Ok(None)
    }

    /// Live key/value pairs in `[start, end)`, at most `limit` of them.
    pub fn scan(
        &self,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
        limit: usize,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let (mem, version, snapshot) = {
            let state = self.lock_open()?;
            (Arc::clone(&state.mem), state.versions.current(), state.last_seq)
        };

        // Sources are listed newest first: memtable, level 0 newest to oldest,
        // then deeper levels. Files wholly outside the range are skipped.
        let mut sources: Vec<EntryIter> = vec![vec_iter(mem.entries())];
        for level in 0..NUM_LEVELS {
            let files: Vec<&Arc<FileMeta>> = if level == 0 {
                version.levels[0].iter().rev().collect()
            } else {
                version.levels[level].iter().collect()
            };
            for meta in files {
                if end.map_or(false, |e| user_key_of(&meta.smallest) >= e) {
                    continue;
                }
                if start.map_or(false, |s| user_key_of(&meta.largest) < s) {
                    continue;
                }
                sources.push(Box::new(self.inner.cache.get(meta.number)?.iter()));
            }
        }
        UserIter::new(MergingIterator::new(sources), snapshot, start, end, limit)
            .collect::<Result<Vec<_>>>()
    }

    /// Writes the memtable to level 0 and rotates the WAL.
    pub fn flush(&self) -> Result<()> {
        let mut state = self.lock_open()?;
        self.flush_locked(&mut state)?;
        self.maybe_compact_locked(&mut state)
    }

    /// Runs compactions until no level is over budget; returns the job count.
    pub fn compact(&self) -> Result<usize> {
        let mut state = self.lock_open()?;
        self.flush_locked(&mut state)?;
        let mut jobs = 0;
        // Each job lowers some score, so this ends; the cap guards against bugs.
        while jobs < 10_000 {
            let version = state.versions.current();
            match compaction::pick(&version, self.inner.options.l0_compaction_trigger) {
                Some(plan) => self.run_compaction_locked(&mut state, plan)?,
                None => break,
            }
            jobs += 1;
        }
        Ok(jobs)
    }

    /// A snapshot of sizes and counters.
    pub fn stats(&self) -> Result<DbStats> {
        let state = self.lock()?;
        let version = state.versions.current();
        Ok(DbStats {
            last_seq: state.last_seq,
            memtable_bytes: state.mem.approximate_bytes(),
            files_per_level: (0..NUM_LEVELS).map(|l| version.num_files(l)).collect(),
            bytes_per_level: (0..NUM_LEVELS).map(|l| version.level_bytes(l)).collect(),
            compactions_run: state.compactions_run,
            bloom_skips: self.inner.cache.bloom_skips(),
        })
    }

    /// Flushes, syncs the log and marks the handle closed. Idempotent.
    pub fn close(&self) -> Result<()> {
        let mut state = self.lock()?;
        if state.closed {
            return Ok(());
        }
        self.flush_locked(&mut state)?;
        state.wal.sync()?;
        state.closed = true;
        Ok(())
    }

    /// Directory this database lives in.
    pub fn path(&self) -> &Path {
        &self.inner.dir
    }

    /// Builds a table from `entries` under the given file number.
    fn write_table(&self, entries: &[Entry], number: u64) -> Result<FileMeta> {
        let path = self.inner.dir.join(sstable_writer::file_name(number));
        let mut builder = TableBuilder::create(&path, number, &self.inner.options)?;
        for e in entries {
            if let Err(err) = builder.add(&e.key, &e.value) {
                builder.abandon();
                return Err(err);
            }
        }
        builder.finish()
    }

    /// Flush body; the caller already holds the lock.
    fn flush_locked(&self, state: &mut State) -> Result<()> {
        let entries = state.mem.entries();
        let new_wal_number = state.versions.new_file_number();
        let new_wal = WalWriter::create(
            &self.inner.dir.join(wal::file_name(new_wal_number)),
            self.inner.options.sync_wal,
        )?;

        let mut edit = VersionEdit::default();
        if !entries.is_empty() {
            let number = state.versions.new_file_number();
            match self.write_table(&entries, number) {
                Ok(meta) => edit.add_file(0, meta),
                Err(e) => {
                    let _ = fs::remove_file(new_wal.path());
                    return Err(e);
                }
            }
        }
        // Once the manifest records the new log number, older logs are garbage.
        edit.log_number = Some(new_wal_number);
        edit.last_seq = Some(state.last_seq);
        state.versions.log_and_apply(edit)?;

        let old_wal = state.wal_number;
        state.wal = new_wal;
        state.wal_number = new_wal_number;
        state.mem = Arc::new(MemTable::new());
        let _ = fs::remove_file(self.inner.dir.join(wal::file_name(old_wal)));
        Ok(())
    }

    /// Runs compaction jobs until the tree is quiet or the per-write cap is hit.
    fn maybe_compact_locked(&self, state: &mut State) -> Result<()> {
        for _ in 0..self.inner.options.max_compactions_per_write {
            let version = state.versions.current();
            match compaction::pick(&version, self.inner.options.l0_compaction_trigger) {
                Some(plan) => self.run_compaction_locked(state, plan)?,
                None => break,
            }
        }
        Ok(())
    }

    /// Executes one compaction job and installs its result.
    fn run_compaction_locked(&self, state: &mut State, plan: compaction::CompactionPlan) -> Result<()> {
        let version: Arc<Version> = state.versions.current();
        // No snapshots exist, so every reader sees at most the latest sequence.
        let ctx = CompactionContext {
            dir: &self.inner.dir,
            cache: &self.inner.cache,
            options: &self.inner.options,
            version: &version,
            smallest_snapshot: state.last_seq,
        };
        let (mut edit, _stats) = {
            let versions = &mut state.versions;
            let mut alloc = || versions.new_file_number();
            compaction::run(&plan, &ctx, &mut alloc)?
        };
        edit.last_seq = Some(state.last_seq);
        state.versions.log_and_apply(edit)?;
        state.compactions_run += 1;
        self.remove_obsolete_files(state)
    }

    /// Deletes logs older than the manifest's log number and tables no version uses.
    fn remove_obsolete_files(&self, state: &State) -> Result<()> {
        let live: Vec<u64> = state.versions.current().live_files();
        let log_floor = state.versions.log_number();
        for entry in fs::read_dir(&self.inner.dir)? {
            let name = entry?.file_name().to_string_lossy().into_owned();
            if let Some(stem) = name.strip_suffix(".log") {
                let stale = stem.parse::<u64>().map_or(false, |n| n < log_floor);
                if stale {
                    let _ = fs::remove_file(self.inner.dir.join(&name));
                }
            } else if let Some(stem) = name.strip_suffix(".sst") {
                if let Ok(n) = stem.parse::<u64>() {
                    if !live.contains(&n) {
                        self.inner.cache.evict(n);
                        let _ = fs::remove_file(self.inner.dir.join(&name));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Maps a lookup result to the value the caller sees.
fn into_option(found: LookupResult) -> Option<Vec<u8>> {
    match found {
        LookupResult::Found(v) => Some(v),
        LookupResult::Deleted => None,
    }
}
