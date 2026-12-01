//! Tunable constants and the runtime [`Options`] struct.
//!
//! The constants describe the on-disk format and the shape of the LSM tree.
//! Changing a format constant makes existing databases unreadable.

use crate::error::{Error, Result};

/// Target uncompressed size of one data block in a table.
pub const BLOCK_SIZE: usize = 4096;

/// Every Nth key in a block is stored in full so readers can binary search.
pub const BLOCK_RESTART_INTERVAL: usize = 16;

/// Memtable size at which a flush to level 0 is triggered (4 MiB).
pub const DEFAULT_WRITE_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Number of levels in the tree, level 0 included.
pub const NUM_LEVELS: usize = 7;

/// Level 0 files that make level 0 eligible for compaction.
pub const L0_COMPACTION_TRIGGER: usize = 4;

/// Size budget of level 1 (10 MiB).
pub const L1_MAX_BYTES: u64 = 10 * 1024 * 1024;

/// Each level below level 1 may hold this many times more bytes than the one above.
pub const LEVEL_SIZE_MULTIPLIER: u64 = 10;

/// Compaction output files are cut once they reach this size (2 MiB).
pub const TARGET_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Bloom filter bits spent per key; about a 1% false positive rate.
pub const BLOOM_BITS_PER_KEY: usize = 10;

/// Longest user key accepted.
pub const MAX_KEY_LEN: usize = 8 * 1024;

/// Longest value accepted (16 MiB).
pub const MAX_VALUE_LEN: usize = 16 * 1024 * 1024;

/// Last 8 bytes of every table: the ASCII string "QUILLKV1".
pub const SST_MAGIC: u64 = 0x5155_494c_4c4b_5631;

/// Fixed footer size: four u64 handle fields plus the magic.
pub const FOOTER_LEN: usize = 40;

/// WAL record header: crc (4) + length (4) + kind (1).
pub const WAL_HEADER_LEN: usize = 9;

/// Settings chosen by whoever opens the database.
#[derive(Clone, Debug)]
pub struct Options {
    /// Create the directory and manifest when they do not exist yet.
    pub create_if_missing: bool,
    /// Memtable flush threshold in bytes.
    pub write_buffer_bytes: usize,
    /// Data block target size in bytes.
    pub block_size: usize,
    /// Bloom filter budget per key; 0 disables filters for new tables.
    pub bloom_bits_per_key: usize,
    /// fsync the WAL after every write batch.
    pub sync_wal: bool,
    /// Level 0 file count that schedules a compaction.
    pub l0_compaction_trigger: usize,
    /// Upper bound on compaction jobs run after a single write.
    pub max_compactions_per_write: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            create_if_missing: true,
            write_buffer_bytes: DEFAULT_WRITE_BUFFER_BYTES,
            block_size: BLOCK_SIZE,
            bloom_bits_per_key: BLOOM_BITS_PER_KEY,
            sync_wal: false,
            l0_compaction_trigger: L0_COMPACTION_TRIGGER,
            max_compactions_per_write: 16,
        }
    }
}

impl Options {
    /// Rejects settings that would make the engine misbehave.
    pub fn validate(&self) -> Result<()> {
        if self.write_buffer_bytes < 1024 {
            return Err(Error::invalid("write_buffer_bytes must be at least 1024"));
        }
        if self.block_size < 64 {
            return Err(Error::invalid("block_size must be at least 64"));
        }
        if self.l0_compaction_trigger == 0 {
            return Err(Error::invalid("l0_compaction_trigger must be at least 1"));
        }
        if self.bloom_bits_per_key > 64 {
            return Err(Error::invalid("bloom_bits_per_key above 64 is pointless"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_validate() {
        assert!(Options::default().validate().is_ok());
    }

    #[test]
    fn tiny_buffers_are_rejected() {
        let opts = Options { write_buffer_bytes: 10, ..Options::default() };
        assert!(opts.validate().is_err());
    }

    #[test]
    fn footer_fits_four_handles_and_magic() {
        assert_eq!(FOOTER_LEN, 4 * 8 + 8);
    }
}
