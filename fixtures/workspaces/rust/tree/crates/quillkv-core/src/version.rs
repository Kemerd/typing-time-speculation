//! The set of live table files, arranged by level.
//!
//! A [`Version`] is an immutable snapshot of the tree shape. Readers clone an
//! `Arc<Version>` and keep using it while compactions install newer ones.
//! [`VersionSet`] owns the current version and persists every change to the
//! manifest before it becomes visible.

use crate::error::{Error, Result};
use crate::manifest::{self, ManifestWriter, VersionEdit};
use crate::options::NUM_LEVELS;
use crate::types::{compare_encoded, user_key_of, SeqNo};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Metadata the tree keeps about one table file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileMeta {
    /// File number, also the name of the file on disk.
    pub number: u64,
    /// Size in bytes.
    pub size: u64,
    /// Number of internal entries stored.
    pub entries: u64,
    /// Smallest encoded internal key in the file.
    pub smallest: Vec<u8>,
    /// Largest encoded internal key in the file.
    pub largest: Vec<u8>,
}

impl FileMeta {
    /// User-key part of the smallest key.
    pub fn smallest_user(&self) -> &[u8] {
        user_key_of(&self.smallest)
    }

    /// User-key part of the largest key.
    pub fn largest_user(&self) -> &[u8] {
        user_key_of(&self.largest)
    }

    /// True when `user_key` lies inside this file's key range.
    pub fn covers(&self, user_key: &[u8]) -> bool {
        self.smallest_user() <= user_key && user_key <= self.largest_user()
    }
}

/// Immutable snapshot of which files live on which level.
#[derive(Clone, Debug)]
pub struct Version {
    /// `levels[0]` is ordered by file number (oldest first, ranges may overlap).
    /// Every deeper level is ordered by key range and has no overlaps.
    pub levels: Vec<Vec<Arc<FileMeta>>>,
}

impl Version {
    /// A tree with no files.
    pub fn empty() -> Version {
        Version { levels: vec![Vec::new(); NUM_LEVELS] }
    }

    /// Returns the version that results from applying `edit`.
    ///
    /// Deletions are applied before additions, so a trivial move (delete from
    /// level N, add the same file to level N+1) is a valid single edit.
    pub fn apply(&self, edit: &VersionEdit) -> Result<Version> {
        let mut levels = self.levels.clone();

        for &(level, number) in &edit.deleted {
            let files = levels
                .get_mut(level)
                .ok_or_else(|| Error::corruption(format!("edit names level {}", level)))?;
            let before = files.len();
            files.retain(|f| f.number != number);
            if files.len() == before {
                return Err(Error::corruption(format!(
                    "edit deletes file {} which is not on level {}",
                    number, level
                )));
            }
        }
        for (level, meta) in &edit.added {
            let files = levels
                .get_mut(*level)
                .ok_or_else(|| Error::corruption(format!("edit names level {}", level)))?;
            files.push(Arc::new(meta.clone()));
        }

        // Restore the ordering invariants and verify the deeper levels.
        for (level, files) in levels.iter_mut().enumerate() {
            if level == 0 {
                files.sort_by_key(|f| f.number);
                continue;
            }
            files.sort_by(|a, b| compare_encoded(&a.smallest, &b.smallest));
            for pair in files.windows(2) {
                if pair[0].largest_user() >= pair[1].smallest_user() {
                    return Err(Error::corruption(format!(
                        "files {} and {} overlap on level {}",
                        pair[0].number, pair[1].number, level
                    )));
                }
            }
        }
        Ok(Version { levels })
    }

    /// Number of files on `level` (0 for levels past the bottom).
    pub fn num_files(&self, level: usize) -> usize {
        self.levels.get(level).map_or(0, |f| f.len())
    }

    /// Total bytes of the files on `level`.
    pub fn level_bytes(&self, level: usize) -> u64 {
        self.levels.get(level).map_or(0, |f| f.iter().map(|m| m.size).sum())
    }

    /// Every file number referenced by this version.
    pub fn live_files(&self) -> Vec<u64> {
        self.levels.iter().flatten().map(|f| f.number).collect()
    }

    /// Files that may hold `user_key`, in the order a reader must consult them.
    ///
    /// Level 0 comes first, newest file first, because its files overlap and a
    /// newer file always shadows an older one. Each deeper level contributes at
    /// most one file.
    pub fn files_for_key(&self, user_key: &[u8]) -> Vec<(usize, Arc<FileMeta>)> {
        let mut out = Vec::new();
        for f in self.levels[0].iter().rev() {
            if f.covers(user_key) {
                out.push((0, Arc::clone(f)));
            }
        }
        for (level, files) in self.levels.iter().enumerate().skip(1) {
            if let Some(f) = files.iter().find(|f| f.covers(user_key)) {
                out.push((level, Arc::clone(f)));
            }
        }
        out
    }

    /// Files on `level` whose range intersects `[lo, hi]` (user keys).
    pub fn overlapping(&self, level: usize, lo: &[u8], hi: &[u8]) -> Vec<Arc<FileMeta>> {
        self.levels
            .get(level)
            .map(|files| {
                files
                    .iter()
                    .filter(|f| !(f.largest_user() < lo || f.smallest_user() > hi))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    /// True when some level deeper than `level` has a file covering `user_key`.
    ///
    /// A tombstone may only be dropped when this is false, otherwise an older
    /// value further down would come back to life.
    pub fn has_overlap_below(&self, level: usize, user_key: &[u8]) -> bool {
        self.levels
            .iter()
            .skip(level + 1)
            .any(|files| files.iter().any(|f| f.covers(user_key)))
    }
}

/// The current version plus everything needed to change it durably.
pub struct VersionSet {
    dir: PathBuf,
    current: Arc<Version>,
    manifest: ManifestWriter,
    next_file_number: u64,
    last_seq: SeqNo,
    log_number: u64,
}

impl VersionSet {
    /// Recovers the tree shape from the manifest, or creates a fresh one.
    ///
    /// Every open starts a new manifest holding one snapshot edit, which keeps
    /// the manifest from growing without bound across restarts.
    pub fn open(dir: &Path, create_if_missing: bool) -> Result<VersionSet> {
        let mut version = Version::empty();
        let mut next_file_number = 2u64;
        let mut last_seq: SeqNo = 0;
        let mut log_number = 0u64;

        let previous = manifest::read_current(dir)?;
        match &previous {
            Some(name) => {
                // Replay every edit in order to rebuild the in-memory state.
                for edit in manifest::read_edits(&dir.join(name))? {
                    version = version.apply(&edit)?;
                    next_file_number = edit.next_file_number.unwrap_or(next_file_number);
                    last_seq = edit.last_seq.unwrap_or(last_seq);
                    log_number = edit.log_number.unwrap_or(log_number);
                }
            }
            None if !create_if_missing => {
                return Err(Error::NotFound(format!("no database in {}", dir.display())));
            }
            None => {}
        }

        // Start the next manifest with a full snapshot of what we recovered.
        let manifest_number = next_file_number;
        next_file_number += 1;
        let mut writer = ManifestWriter::create(dir, manifest_number)?;
        let mut snapshot = VersionEdit::default();
        snapshot.log_number = Some(log_number);
        snapshot.next_file_number = Some(next_file_number);
        snapshot.last_seq = Some(last_seq);
        for (level, files) in version.levels.iter().enumerate() {
            for f in files {
                snapshot.added.push((level, (**f).clone()));
            }
        }
        writer.log_edit(&snapshot)?;
        let name = manifest::manifest_file_name(manifest_number);
        manifest::set_current(dir, &name)?;
        if let Some(old) = previous {
            if old != name {
                let _ = fs::remove_file(dir.join(old));
            }
        }

        Ok(VersionSet {
            dir: dir.to_path_buf(),
            current: Arc::new(version),
            manifest: writer,
            next_file_number,
            last_seq,
            log_number,
        })
    }

    /// The version readers should use right now.
    pub fn current(&self) -> Arc<Version> {
        Arc::clone(&self.current)
    }

    /// Hands out a fresh file number (used for tables, logs and manifests).
    pub fn new_file_number(&mut self) -> u64 {
        let n = self.next_file_number;
        self.next_file_number += 1;
        n
    }

    /// Makes sure numbers at or below `number` are never handed out again.
    pub fn mark_file_used(&mut self, number: u64) {
        if number >= self.next_file_number {
            self.next_file_number = number + 1;
        }
    }

    /// Smallest log number that still holds unflushed data.
    pub fn log_number(&self) -> u64 {
        self.log_number
    }

    /// Highest sequence number recorded in the manifest.
    pub fn last_seq(&self) -> SeqNo {
        self.last_seq
    }

    /// Directory the manifest lives in.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Validates `edit`, appends it to the manifest, then installs the result.
    ///
    /// The new version is computed first so an invalid edit never reaches disk.
    pub fn log_and_apply(&mut self, mut edit: VersionEdit) -> Result<()> {
        edit.next_file_number = Some(self.next_file_number);
        let next = self.current.apply(&edit)?;
        self.manifest.log_edit(&edit)?;

        self.current = Arc::new(next);
        if let Some(n) = edit.log_number {
            self.log_number = n;
        }
        if let Some(s) = edit.last_seq {
            self.last_seq = self.last_seq.max(s);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{InternalKey, ValueKind};

    fn meta(number: u64, lo: &str, hi: &str) -> FileMeta {
        FileMeta {
            number,
            size: 1000,
            entries: 10,
            smallest: InternalKey::new(lo.as_bytes(), 1, ValueKind::Put).encode(),
            largest: InternalKey::new(hi.as_bytes(), 1, ValueKind::Put).encode(),
        }
    }

    fn add(level: usize, m: FileMeta) -> VersionEdit {
        let mut e = VersionEdit::default();
        e.add_file(level, m);
        e
    }

    #[test]
    fn level_zero_is_searched_newest_first() {
        let mut v = Version::empty();
        v = v.apply(&add(0, meta(5, "a", "z"))).unwrap();
        v = v.apply(&add(0, meta(9, "a", "z"))).unwrap();
        v = v.apply(&add(1, meta(2, "a", "z"))).unwrap();
        let order: Vec<(usize, u64)> =
            v.files_for_key(b"m").iter().map(|(l, f)| (*l, f.number)).collect();
        assert_eq!(order, vec![(0, 9), (0, 5), (1, 2)]);
    }

    #[test]
    fn deeper_levels_reject_overlap() {
        let v = Version::empty().apply(&add(1, meta(1, "a", "m"))).unwrap();
        assert!(v.apply(&add(1, meta(2, "k", "z"))).is_err());
        assert!(v.apply(&add(1, meta(3, "n", "z"))).is_ok());
    }

    #[test]
    fn deleting_an_unknown_file_is_corruption() {
        let mut e = VersionEdit::default();
        e.delete_file(0, 77);
        assert!(Version::empty().apply(&e).unwrap_err().is_corruption());
    }

    #[test]
    fn overlap_queries() {
        let v = Version::empty()
            .apply(&add(1, meta(1, "a", "f")))
            .unwrap()
            .apply(&add(1, meta(2, "g", "m")))
            .unwrap()
            .apply(&add(3, meta(3, "c", "d")))
            .unwrap();
        let hits: Vec<u64> = v.overlapping(1, b"e", b"h").iter().map(|f| f.number).collect();
        assert_eq!(hits, vec![1, 2]);
        assert!(v.has_overlap_below(1, b"c"));
        assert!(!v.has_overlap_below(1, b"x"));
        assert!(!v.has_overlap_below(3, b"c"));
    }
}
