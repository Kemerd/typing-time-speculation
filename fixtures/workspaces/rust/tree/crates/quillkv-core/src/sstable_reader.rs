//! Opens finished tables and serves point lookups and ordered scans.
//!
//! A lookup consults the bloom filter first, then binary searches the index
//! block for the one data block that can hold the key, then binary searches
//! inside that block. At most one data block is read per table per lookup.

use crate::block::{Block, BlockHandle, BlockIter, BLOCK_TRAILER_LEN};
use crate::bloom::BloomFilter;
use crate::coding::{get_fixed32, get_fixed64};
use crate::crc::{crc32, crc32_extend, unmask};
use crate::error::{Error, Result};
use crate::options::{FOOTER_LEN, SST_MAGIC};
use crate::types::{Entry, InternalKey, LookupResult, SeqNo, ValueKind};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// An open, immutable table.
pub struct Table {
    file: Mutex<File>,
    number: u64,
    size: u64,
    index: Arc<Block>,
    filter: Option<BloomFilter>,
    bloom_skips: AtomicU64,
}

impl Table {
    /// Opens `path`, validating the footer and loading index and filter.
    pub fn open(path: &Path, number: u64) -> Result<Table> {
        let mut file = File::open(path)
            .map_err(|e| Error::NotFound(format!("table {} ({})", path.display(), e)))?;
        let size = file.metadata()?.len();
        if size < FOOTER_LEN as u64 {
            return Err(Error::corruption("file too short to be a table"));
        }

        // The footer holds the filter handle, the index handle and the magic.
        file.seek(SeekFrom::Start(size - FOOTER_LEN as u64))?;
        let mut footer = [0u8; FOOTER_LEN];
        file.read_exact(&mut footer)?;
        let field = |i: usize| get_fixed64(&footer[i * 8..]).unwrap_or(0);
        if field(4) != SST_MAGIC {
            return Err(Error::corruption("bad table magic"));
        }
        let filter_handle = BlockHandle { offset: field(0), size: field(1) };
        let index_handle = BlockHandle { offset: field(2), size: field(3) };

        let file = Mutex::new(file);
        let index = Arc::new(Block::new(read_raw(&file, size, index_handle)?)?);
        let filter = if filter_handle.size > 0 {
            BloomFilter::from_bytes(&read_raw(&file, size, filter_handle)?)
        } else {
            None
        };
        Ok(Table { file, number, size, index, filter, bloom_skips: AtomicU64::new(0) })
    }

    /// File number this table was created with.
    pub fn number(&self) -> u64 {
        self.number
    }

    /// File size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// How many lookups the bloom filter answered without touching a block.
    pub fn bloom_skips(&self) -> u64 {
        self.bloom_skips.load(Ordering::Relaxed)
    }

    /// Reads and verifies the data block at `handle`.
    fn read_block(&self, handle: BlockHandle) -> Result<Arc<Block>> {
        Ok(Arc::new(Block::new(read_raw(&self.file, self.size, handle)?)?))
    }

    /// Newest version of `user_key` visible at `snapshot`, if this table has it.
    pub fn get(&self, user_key: &[u8], snapshot: SeqNo) -> Result<Option<LookupResult>> {
        // A negative filter answer saves the block read entirely.
        if let Some(filter) = &self.filter {
            if !filter.may_contain(user_key) {
                self.bloom_skips.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
        }
        let target = InternalKey::lookup(user_key, snapshot).encode();

        // The first index key >= target names the only block that can match.
        let mut index_iter = self.index.iter();
        index_iter.seek(&target)?;
        let handle_bytes = match index_iter.next_entry()? {
            Some((_, v)) => v,
            None => return Ok(None),
        };
        let block = self.read_block(BlockHandle::decode(&handle_bytes)?)?;
        let mut it = block.iter();
        it.seek(&target)?;

        match it.next_entry()? {
            Some((k, v)) => {
                let found = InternalKey::decode(&k)?;
                if found.user_key != user_key {
                    return Ok(None);
                }
                Ok(Some(match found.kind {
                    ValueKind::Put => LookupResult::Found(v),
                    ValueKind::Delete => LookupResult::Deleted,
                }))
            }
            None => Ok(None),
        }
    }

    /// Iterates every entry of the table in internal-key order.
    pub fn iter(self: &Arc<Self>) -> TableIter {
        TableIter {
            table: Arc::clone(self),
            index: self.index.iter(),
            data: None,
            finished: false,
        }
    }
}

/// Reads a block's bytes, checks bounds and the trailer checksum, and returns
/// the contents without the trailer.
fn read_raw(file: &Mutex<File>, file_size: u64, handle: BlockHandle) -> Result<Vec<u8>> {
    let total = handle
        .size
        .checked_add(BLOCK_TRAILER_LEN as u64)
        .and_then(|n| n.checked_add(handle.offset))
        .ok_or_else(|| Error::corruption("block handle overflows"))?;
    if total > file_size {
        return Err(Error::corruption("block handle points past the end of the file"));
    }
    let len = handle.size as usize;
    let mut buf = vec![0u8; len + BLOCK_TRAILER_LEN];
    {
        // Seek and read must not interleave with another reader.
        let mut f = file.lock().unwrap_or_else(|e| e.into_inner());
        f.seek(SeekFrom::Start(handle.offset))?;
        f.read_exact(&mut buf)?;
    }
    let stored = get_fixed32(&buf[len + 1..]).unwrap_or(0);
    let actual = crc32_extend(crc32(&buf[..len]), &buf[len..len + 1]);
    if unmask(stored) != actual {
        return Err(Error::corruption("block checksum mismatch"));
    }
    buf.truncate(len);
    Ok(buf)
}

/// Two-level iterator: walks the index and opens data blocks lazily.
pub struct TableIter {
    table: Arc<Table>,
    index: BlockIter,
    data: Option<BlockIter>,
    finished: bool,
}

impl TableIter {
    /// Pulls the next entry, opening the next data block when needed.
    fn advance(&mut self) -> Result<Option<Entry>> {
        loop {
            if let Some(data) = self.data.as_mut() {
                if let Some((k, v)) = data.next_entry()? {
                    return Ok(Some(Entry { key: InternalKey::decode(&k)?, value: v }));
                }
                self.data = None;
            }
            match self.index.next_entry()? {
                Some((_, handle_bytes)) => {
                    let block = self.table.read_block(BlockHandle::decode(&handle_bytes)?)?;
                    self.data = Some(block.iter());
                }
                None => return Ok(None),
            }
        }
    }
}

impl Iterator for TableIter {
    type Item = Result<Entry>;

    fn next(&mut self) -> Option<Result<Entry>> {
        if self.finished {
            return None;
        }
        match self.advance() {
            Ok(Some(e)) => Some(Ok(e)),
            Ok(None) => {
                self.finished = true;
                None
            }
            Err(e) => {
                // After an error the position is meaningless; stop for good.
                self.finished = true;
                Some(Err(e))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::Options;
    use crate::sstable_writer::TableBuilder;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("quillkv-sstr-{}-{}", std::process::id(), name));
        p
    }

    /// Writes `n` keys with 2 versions each for every 10th key.
    fn build(path: &Path, n: usize) -> Arc<Table> {
        let opts = Options { block_size: 256, ..Options::default() };
        let mut tb = TableBuilder::create(path, 9, &opts).unwrap();
        for i in 0..n {
            let key = format!("key-{:05}", i);
            if i % 10 == 0 {
                tb.add(&InternalKey::new(key.as_bytes(), 200, ValueKind::Put), b"newer").unwrap();
            }
            tb.add(&InternalKey::new(key.as_bytes(), 100, ValueKind::Put), format!("v{}", i).as_bytes())
                .unwrap();
        }
        tb.finish().unwrap();
        Arc::new(Table::open(path, 9).unwrap())
    }

    #[test]
    fn point_lookups_respect_snapshots() {
        let path = scratch("get.sst");
        let t = build(&path, 500);
        assert_eq!(t.get(b"key-00020", 500).unwrap(), Some(LookupResult::Found(b"newer".to_vec())));
        assert_eq!(t.get(b"key-00020", 150).unwrap(), Some(LookupResult::Found(b"v20".to_vec())));
        assert_eq!(t.get(b"key-00021", 500).unwrap(), Some(LookupResult::Found(b"v21".to_vec())));
        assert_eq!(t.get(b"key-99999", 500).unwrap(), None);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn bloom_filter_short_circuits_missing_keys() {
        let path = scratch("bloom.sst");
        let t = build(&path, 500);
        for i in 0..200 {
            let _ = t.get(format!("absent-{}", i).as_bytes(), 500).unwrap();
        }
        assert!(t.bloom_skips() > 150, "skips = {}", t.bloom_skips());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn full_iteration_is_sorted_and_complete() {
        let path = scratch("iter.sst");
        let t = build(&path, 300);
        let all: Vec<Entry> = t.iter().map(|e| e.unwrap()).collect();
        assert_eq!(all.len(), 300 + 30);
        assert!(all.windows(2).all(|w| w[0].key < w[1].key));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn bad_magic_is_reported() {
        let path = scratch("magic.sst");
        let t = build(&path, 10);
        drop(t);
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x55;
        std::fs::write(&path, &bytes).unwrap();
        match Table::open(&path, 9) {
            Err(e) => assert!(e.to_string().contains("bad table magic")),
            Ok(_) => panic!("a table with a damaged footer must not open"),
        }
        let _ = std::fs::remove_file(&path);
    }
}
