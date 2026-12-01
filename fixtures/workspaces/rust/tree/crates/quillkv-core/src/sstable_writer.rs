//! Writes a sorted run of internal keys as an immutable table (SSTable).
//!
//! File layout:
//!
//! ```text
//! [data block + trailer]*  [filter block + trailer]  [index block + trailer]  [footer]
//! ```
//!
//! The footer is `FOOTER_LEN` (40) bytes: filter offset and size, index offset
//! and size (four u64) and finally the `SST_MAGIC` marker. The index block maps
//! the last key of every data block to that block's handle.

use crate::block::{BlockBuilder, BlockHandle};
use crate::bloom::BloomBuilder;
use crate::coding::{put_fixed32, put_fixed64};
use crate::crc::{crc32, crc32_extend, mask};
use crate::error::{Error, Result};
use crate::options::{Options, BLOCK_RESTART_INTERVAL, FOOTER_LEN, SST_MAGIC};
use crate::types::{compare_encoded, user_key_of, InternalKey};
use crate::version::FileMeta;
use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Name of the table file with the given number, e.g. `000012.sst`.
pub fn file_name(number: u64) -> String {
    format!("{:06}.sst", number)
}

/// Streams entries into a new table file.
pub struct TableBuilder {
    file: BufWriter<File>,
    path: PathBuf,
    number: u64,
    block_size: usize,
    bloom_bits: usize,
    data_block: BlockBuilder,
    index_block: BlockBuilder,
    bloom: BloomBuilder,
    offset: u64,
    entries: u64,
    smallest: Vec<u8>,
    last_key: Vec<u8>,
    last_user_key: Vec<u8>,
}

impl TableBuilder {
    /// Creates the file at `path` for table `number`.
    pub fn create(path: &Path, number: u64, options: &Options) -> Result<TableBuilder> {
        let file = File::create(path)?;
        Ok(TableBuilder {
            file: BufWriter::new(file),
            path: path.to_path_buf(),
            number,
            block_size: options.block_size,
            bloom_bits: options.bloom_bits_per_key,
            data_block: BlockBuilder::new(BLOCK_RESTART_INTERVAL),
            // The index is small and searched by binary search only, so every
            // entry is a restart point.
            index_block: BlockBuilder::new(1),
            bloom: BloomBuilder::new(),
            offset: 0,
            entries: 0,
            smallest: Vec::new(),
            last_key: Vec::new(),
            last_user_key: Vec::new(),
        })
    }

    /// Adds one entry. Keys must be strictly increasing in internal order.
    pub fn add(&mut self, key: &InternalKey, value: &[u8]) -> Result<()> {
        let encoded = key.encode();
        if !self.last_key.is_empty() && compare_encoded(&encoded, &self.last_key) != Ordering::Greater {
            return Err(Error::invalid("table keys must be added in increasing order"));
        }
        // Cut the current block first so the new key opens a fresh one.
        if self.data_block.estimated_size() >= self.block_size {
            self.flush_data_block()?;
        }
        if self.entries == 0 {
            self.smallest = encoded.clone();
        }
        // The filter indexes user keys, and versions of one key sit side by side.
        if self.entries == 0 || self.last_user_key != key.user_key {
            self.bloom.add(&key.user_key);
            self.last_user_key = key.user_key.clone();
        }
        self.data_block.add(&encoded, value);
        self.last_key = encoded;
        self.entries += 1;
        Ok(())
    }

    /// Bytes the file would occupy if it were finished right now (approximate).
    pub fn estimated_size(&self) -> u64 {
        self.offset + self.data_block.estimated_size() as u64
    }

    /// Number of entries added so far.
    pub fn entry_count(&self) -> u64 {
        self.entries
    }

    /// User key of the most recent entry (empty before the first add).
    pub fn last_user_key(&self) -> &[u8] {
        user_key_of(&self.last_key)
    }

    /// Writes the pending data block and records it in the index.
    fn flush_data_block(&mut self) -> Result<()> {
        if self.data_block.is_empty() {
            return Ok(());
        }
        let contents = self.data_block.finish();
        let handle = self.write_block(&contents)?;
        self.index_block.add(&self.last_key, &handle.encode());
        Ok(())
    }

    /// Writes `contents` plus the 5 byte trailer and returns its handle.
    fn write_block(&mut self, contents: &[u8]) -> Result<BlockHandle> {
        let handle = BlockHandle { offset: self.offset, size: contents.len() as u64 };
        // Trailer: compression type (always 0, stored raw) then the masked crc
        // of the contents followed by that type byte.
        let crc = mask(crc32_extend(crc32(contents), &[0u8]));
        let mut trailer = vec![0u8];
        put_fixed32(&mut trailer, crc);
        self.file.write_all(contents)?;
        self.file.write_all(&trailer)?;
        self.offset += (contents.len() + trailer.len()) as u64;
        Ok(handle)
    }

    /// Finishes the table: flushes blocks, writes filter, index and footer.
    pub fn finish(mut self) -> Result<FileMeta> {
        if self.entries == 0 {
            return Err(Error::invalid("refusing to write an empty table"));
        }
        self.flush_data_block()?;

        // Filter block is empty when filters are disabled.
        let filter = if self.bloom_bits > 0 { self.bloom.finish(self.bloom_bits) } else { Vec::new() };
        let filter_handle = self.write_block(&filter)?;
        let index = self.index_block.finish();
        let index_handle = self.write_block(&index)?;

        let mut footer = Vec::with_capacity(FOOTER_LEN);
        put_fixed64(&mut footer, filter_handle.offset);
        put_fixed64(&mut footer, filter_handle.size);
        put_fixed64(&mut footer, index_handle.offset);
        put_fixed64(&mut footer, index_handle.size);
        put_fixed64(&mut footer, SST_MAGIC);
        self.file.write_all(&footer)?;
        self.file.flush()?;
        self.file.get_ref().sync_all()?;

        Ok(FileMeta {
            number: self.number,
            size: self.offset + FOOTER_LEN as u64,
            entries: self.entries,
            smallest: self.smallest,
            largest: self.last_key,
        })
    }

    /// Deletes the partial file; used when a flush or compaction fails.
    pub fn abandon(self) {
        let path = self.path.clone();
        drop(self);
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ValueKind;

    fn scratch(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("quillkv-sstw-{}-{}", std::process::id(), name));
        p
    }

    #[test]
    fn file_names_are_zero_padded() {
        assert_eq!(file_name(7), "000007.sst");
    }

    #[test]
    fn out_of_order_keys_are_rejected() {
        let path = scratch("order.sst");
        let mut tb = TableBuilder::create(&path, 1, &Options::default()).unwrap();
        tb.add(&InternalKey::new(b"b", 1, ValueKind::Put), b"v").unwrap();
        assert!(tb.add(&InternalKey::new(b"a", 2, ValueKind::Put), b"v").is_err());
        // Equal keys are not strictly increasing either.
        assert!(tb.add(&InternalKey::new(b"b", 1, ValueKind::Put), b"v").is_err());
        tb.abandon();
        assert!(!path.exists());
    }

    #[test]
    fn finished_table_reports_its_bounds() {
        let path = scratch("bounds.sst");
        let mut tb = TableBuilder::create(&path, 3, &Options::default()).unwrap();
        for i in 0..100u64 {
            let k = InternalKey::new(format!("k{:03}", i).as_bytes(), i + 1, ValueKind::Put);
            tb.add(&k, b"payload").unwrap();
        }
        let meta = tb.finish().unwrap();
        assert_eq!(meta.entries, 100);
        assert_eq!(meta.size, std::fs::metadata(&path).unwrap().len());
        assert_eq!(user_key_of(&meta.smallest), b"k000");
        assert_eq!(user_key_of(&meta.largest), b"k099");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn empty_tables_are_refused() {
        let path = scratch("empty.sst");
        let tb = TableBuilder::create(&path, 4, &Options::default()).unwrap();
        assert!(tb.finish().is_err());
        let _ = std::fs::remove_file(&path);
    }
}
