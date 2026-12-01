//! Prefix-compressed key/value blocks, the unit of I/O inside a table.
//!
//! Layout of one block:
//!
//! ```text
//! entry*  restart_offset(fixed32)*  num_restarts(fixed32)
//!
//! entry := shared(varint) unshared(varint) value_len(varint) key_suffix value
//! ```
//!
//! Every `BLOCK_RESTART_INTERVAL`-th entry is a restart point: its key is stored
//! in full (`shared == 0`) and its offset is listed in the restart array, which
//! lets a reader binary search the block instead of scanning it.

use crate::coding::{get_fixed32, get_fixed64, get_varint64, put_fixed32, put_fixed64, put_varint64};
use crate::error::{Error, Result};
use crate::types::compare_encoded;
use std::cmp::Ordering;
use std::sync::Arc;

/// Bytes after each block on disk: compression type (1) + masked crc (4).
pub const BLOCK_TRAILER_LEN: usize = 5;

/// Where a block lives inside a table file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockHandle {
    /// Byte offset of the first byte of the block.
    pub offset: u64,
    /// Block length, trailer not included.
    pub size: u64,
}

impl BlockHandle {
    /// Fixed encoded size: two little-endian u64 values.
    pub const ENCODED_LEN: usize = 16;

    /// Serialises the handle (used as the value of index entries).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::ENCODED_LEN);
        put_fixed64(&mut out, self.offset);
        put_fixed64(&mut out, self.size);
        out
    }

    /// Parses a handle from the front of `src`.
    pub fn decode(src: &[u8]) -> Result<BlockHandle> {
        match (get_fixed64(src), src.get(8..).and_then(get_fixed64)) {
            (Some(offset), Some(size)) => Ok(BlockHandle { offset, size }),
            _ => Err(Error::corruption("truncated block handle")),
        }
    }
}

/// Length of the common prefix of two byte strings.
fn shared_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Accumulates sorted entries and serialises them as one block.
pub struct BlockBuilder {
    buf: Vec<u8>,
    restarts: Vec<u32>,
    counter: usize,
    interval: usize,
    last_key: Vec<u8>,
    entries: usize,
}

impl BlockBuilder {
    /// A builder that restarts key compression every `interval` entries.
    pub fn new(interval: usize) -> BlockBuilder {
        BlockBuilder {
            buf: Vec::new(),
            restarts: vec![0],
            counter: 0,
            interval: interval.max(1),
            last_key: Vec::new(),
            entries: 0,
        }
    }

    /// Appends an entry. Keys must arrive in comparator order; the caller
    /// ([`TableBuilder`](crate::sstable_writer::TableBuilder)) enforces that.
    pub fn add(&mut self, key: &[u8], value: &[u8]) {
        let shared = if self.counter < self.interval {
            shared_prefix(&self.last_key, key)
        } else {
            // Start a new restart run: store this key in full.
            self.restarts.push(self.buf.len() as u32);
            self.counter = 0;
            0
        };
        put_varint64(&mut self.buf, shared as u64);
        put_varint64(&mut self.buf, (key.len() - shared) as u64);
        put_varint64(&mut self.buf, value.len() as u64);
        self.buf.extend_from_slice(&key[shared..]);
        self.buf.extend_from_slice(value);

        self.last_key.clear();
        self.last_key.extend_from_slice(key);
        self.counter += 1;
        self.entries += 1;
    }

    /// Size the block would have if finished now.
    pub fn estimated_size(&self) -> usize {
        self.buf.len() + self.restarts.len() * 4 + 4
    }

    /// True when no entry has been added since the last finish.
    pub fn is_empty(&self) -> bool {
        self.entries == 0
    }

    /// Serialises the block and resets the builder for the next one.
    pub fn finish(&mut self) -> Vec<u8> {
        let mut out = std::mem::take(&mut self.buf);
        for &r in &self.restarts {
            put_fixed32(&mut out, r);
        }
        put_fixed32(&mut out, self.restarts.len() as u32);

        self.restarts.clear();
        self.restarts.push(0);
        self.counter = 0;
        self.last_key.clear();
        self.entries = 0;
        out
    }
}

/// An immutable, validated block ready for iteration.
pub struct Block {
    data: Vec<u8>,
    restart_offset: usize,
    num_restarts: usize,
}

impl Block {
    /// Validates the restart array and wraps the bytes.
    pub fn new(data: Vec<u8>) -> Result<Block> {
        if data.len() < 4 {
            return Err(Error::corruption("block shorter than its restart count"));
        }
        let num_restarts = get_fixed32(&data[data.len() - 4..]).unwrap_or(0) as usize;
        let array_bytes = num_restarts
            .checked_mul(4)
            .and_then(|n| n.checked_add(4))
            .ok_or_else(|| Error::corruption("block restart count overflows"))?;
        if num_restarts == 0 || array_bytes > data.len() {
            return Err(Error::corruption("block restart array is out of bounds"));
        }
        let restart_offset = data.len() - array_bytes;
        Ok(Block { data, restart_offset, num_restarts })
    }

    /// Creates an iterator that keeps the block alive through an `Arc`.
    pub fn iter(self: &Arc<Self>) -> BlockIter {
        BlockIter { block: Arc::clone(self), pos: 0, key: Vec::new(), pending: None }
    }

    /// Offset of the i-th restart entry.
    fn restart_point(&self, i: usize) -> usize {
        let at = self.restart_offset + i * 4;
        get_fixed32(&self.data[at..]).unwrap_or(0) as usize
    }

    /// Decodes the entry at `pos`, expanding the key against `prev_key`.
    /// Returns the key, the value and the offset of the following entry.
    fn decode_entry(&self, pos: usize, prev_key: &[u8]) -> Result<(Vec<u8>, Vec<u8>, usize)> {
        let region = &self.data[..self.restart_offset];
        let mut p = pos;
        let mut fields = [0usize; 3];
        for f in fields.iter_mut() {
            let (v, used) = region
                .get(p..)
                .and_then(get_varint64)
                .ok_or_else(|| Error::corruption("bad varint in block entry"))?;
            *f = usize::try_from(v).map_err(|_| Error::corruption("block field too large"))?;
            p += used;
        }
        let [shared, unshared, value_len] = fields;
        if shared > prev_key.len() {
            return Err(Error::corruption("block entry shares more than the previous key has"));
        }
        let key_end = p
            .checked_add(unshared)
            .ok_or_else(|| Error::corruption("block key length overflows"))?;
        let value_end = key_end
            .checked_add(value_len)
            .ok_or_else(|| Error::corruption("block value length overflows"))?;
        if value_end > region.len() {
            return Err(Error::corruption("block entry runs past the restart array"));
        }
        let mut key = prev_key[..shared].to_vec();
        key.extend_from_slice(&region[p..key_end]);
        Ok((key, region[key_end..value_end].to_vec(), value_end))
    }
}

/// Forward iterator with binary-search seek over one block.
pub struct BlockIter {
    block: Arc<Block>,
    pos: usize,
    key: Vec<u8>,
    pending: Option<(Vec<u8>, Vec<u8>)>,
}

impl BlockIter {
    /// Returns the next key/value pair, or `None` at the end of the block.
    pub fn next_entry(&mut self) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
        // A preceding seek may already have decoded the entry we stopped on.
        if let Some(found) = self.pending.take() {
            return Ok(Some(found));
        }
        if self.pos >= self.block.restart_offset {
            return Ok(None);
        }
        let (key, value, next) = self.block.decode_entry(self.pos, &self.key)?;
        self.key.clone_from(&key);
        self.pos = next;
        Ok(Some((key, value)))
    }

    /// Positions the iterator at the first entry whose key is >= `target`.
    pub fn seek(&mut self, target: &[u8]) -> Result<()> {
        // Binary search the restart array for the first restart key >= target.
        let (mut lo, mut hi) = (0usize, self.block.num_restarts);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let (key, _, _) = self.block.decode_entry(self.block.restart_point(mid), &[])?;
            if compare_encoded(&key, target) == Ordering::Less {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        // The answer lies in the run that starts one restart earlier.
        let start = lo.saturating_sub(1);
        self.pos = self.block.restart_point(start);
        self.key.clear();
        self.pending = None;

        // Scan that run forward until the key reaches the target.
        while let Some((k, v)) = self.next_entry()? {
            if compare_encoded(&k, target) != Ordering::Less {
                self.pending = Some((k, v));
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{InternalKey, ValueKind};

    /// Builds a block of `n` internal keys `key-0000..` with sequence 1.
    fn sample(n: usize) -> Arc<Block> {
        let mut b = BlockBuilder::new(4);
        for i in 0..n {
            let k = InternalKey::new(format!("key-{:04}", i).as_bytes(), 1, ValueKind::Put);
            b.add(&k.encode(), format!("value-{}", i).as_bytes());
        }
        Arc::new(Block::new(b.finish()).unwrap())
    }

    #[test]
    fn iterates_in_insertion_order() {
        let block = sample(40);
        let mut it = block.iter();
        let mut count = 0;
        while let Some((k, v)) = it.next_entry().unwrap() {
            let ik = InternalKey::decode(&k).unwrap();
            assert_eq!(ik.user_key, format!("key-{:04}", count).into_bytes());
            assert_eq!(v, format!("value-{}", count).into_bytes());
            count += 1;
        }
        assert_eq!(count, 40);
    }

    #[test]
    fn seek_lands_on_the_first_key_not_below_target() {
        let block = sample(40);
        let mut it = block.iter();
        it.seek(&InternalKey::lookup(b"key-0017", 9).encode()).unwrap();
        let (k, _) = it.next_entry().unwrap().unwrap();
        assert_eq!(InternalKey::decode(&k).unwrap().user_key, b"key-0017");

        // Between two keys: lands on the following one.
        it.seek(&InternalKey::lookup(b"key-0017x", 9).encode()).unwrap();
        let (k, _) = it.next_entry().unwrap().unwrap();
        assert_eq!(InternalKey::decode(&k).unwrap().user_key, b"key-0018");

        // Past the end: nothing left.
        it.seek(&InternalKey::lookup(b"zzz", 9).encode()).unwrap();
        assert!(it.next_entry().unwrap().is_none());
    }

    #[test]
    fn prefix_compression_shrinks_the_block() {
        let block = sample(64);
        let raw: usize = (0..64).map(|i| format!("key-{:04}", i).len() + 8 + 8).sum();
        assert!(block.data.len() < raw + 64 * 6);
    }

    #[test]
    fn handles_round_trip() {
        let h = BlockHandle { offset: 123_456, size: 4_096 };
        assert_eq!(BlockHandle::decode(&h.encode()).unwrap(), h);
        assert!(BlockHandle::decode(&[1, 2, 3]).is_err());
    }

    #[test]
    fn corrupt_restart_count_is_rejected() {
        assert!(Block::new(vec![0, 0, 0]).is_err());
        assert!(Block::new(vec![0xff, 0xff, 0xff, 0x7f]).is_err());
    }
}
