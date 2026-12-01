//! Atomic groups of writes.
//!
//! A [`WriteBatch`] is encoded as one WAL record, so either every operation in
//! it is replayed after a crash or none is.

use crate::coding::{
    get_fixed64, get_length_prefixed, get_varint64, put_fixed64, put_length_prefixed, put_varint64,
};
use crate::error::{Error, Result};
use crate::options::{MAX_KEY_LEN, MAX_VALUE_LEN};
use crate::types::{SeqNo, ValueKind};

/// A single operation inside a batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchOp {
    /// Store `value` under `key`.
    Put(Vec<u8>, Vec<u8>),
    /// Remove `key`.
    Delete(Vec<u8>),
}

impl BatchOp {
    /// The kind this operation turns into inside the memtable.
    pub fn kind(&self) -> ValueKind {
        match self {
            BatchOp::Put(..) => ValueKind::Put,
            BatchOp::Delete(_) => ValueKind::Delete,
        }
    }

    /// The user key the operation touches.
    pub fn key(&self) -> &[u8] {
        match self {
            BatchOp::Put(k, _) | BatchOp::Delete(k) => k,
        }
    }
}

/// Ordered list of operations applied together.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WriteBatch {
    ops: Vec<BatchOp>,
}

/// Validates a key before it is accepted into a batch.
fn check_key(key: &[u8]) -> Result<()> {
    if key.is_empty() {
        return Err(Error::invalid("empty keys are not allowed"));
    }
    if key.len() > MAX_KEY_LEN {
        return Err(Error::invalid(format!("key longer than {} bytes", MAX_KEY_LEN)));
    }
    Ok(())
}

impl WriteBatch {
    /// An empty batch.
    pub fn new() -> WriteBatch {
        WriteBatch::default()
    }

    /// Queues a put.
    pub fn put(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        check_key(key)?;
        if value.len() > MAX_VALUE_LEN {
            return Err(Error::invalid(format!("value longer than {} bytes", MAX_VALUE_LEN)));
        }
        self.ops.push(BatchOp::Put(key.to_vec(), value.to_vec()));
        Ok(())
    }

    /// Queues a delete.
    pub fn delete(&mut self, key: &[u8]) -> Result<()> {
        check_key(key)?;
        self.ops.push(BatchOp::Delete(key.to_vec()));
        Ok(())
    }

    /// Number of queued operations.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// True when nothing is queued.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// The queued operations in order.
    pub fn ops(&self) -> &[BatchOp] {
        &self.ops
    }

    /// Rough payload size, used for accounting.
    pub fn approximate_bytes(&self) -> usize {
        self.ops
            .iter()
            .map(|op| match op {
                BatchOp::Put(k, v) => k.len() + v.len(),
                BatchOp::Delete(k) => k.len(),
            })
            .sum()
    }

    /// Serialises the batch. Operation `i` receives sequence `first_seq + i`.
    ///
    /// Layout: first_seq (fixed64), count (varint), then per op a kind byte,
    /// the key (length prefixed) and, for puts, the value (length prefixed).
    pub fn encode(&self, first_seq: SeqNo) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.approximate_bytes());
        put_fixed64(&mut out, first_seq);
        put_varint64(&mut out, self.ops.len() as u64);
        for op in &self.ops {
            out.push(op.kind() as u8);
            put_length_prefixed(&mut out, op.key());
            if let BatchOp::Put(_, v) = op {
                put_length_prefixed(&mut out, v);
            }
        }
        out
    }

    /// Parses a record produced by [`encode`](Self::encode).
    pub fn decode(src: &[u8]) -> Result<(SeqNo, WriteBatch)> {
        let first_seq = get_fixed64(src).ok_or_else(|| Error::corruption("batch missing sequence"))?;
        let mut pos = 8usize;
        let (count, used) = get_varint64(&src[pos..])
            .ok_or_else(|| Error::corruption("batch missing operation count"))?;
        pos += used;

        let mut batch = WriteBatch::new();
        for _ in 0..count {
            let kind_byte = *src.get(pos).ok_or_else(|| Error::corruption("batch truncated"))?;
            pos += 1;
            let (key, used) = get_length_prefixed(&src[pos..])
                .ok_or_else(|| Error::corruption("batch key truncated"))?;
            pos += used;
            match ValueKind::from_u8(kind_byte) {
                Some(ValueKind::Put) => {
                    let (value, used) = get_length_prefixed(&src[pos..])
                        .ok_or_else(|| Error::corruption("batch value truncated"))?;
                    pos += used;
                    batch.ops.push(BatchOp::Put(key.to_vec(), value.to_vec()));
                }
                Some(ValueKind::Delete) => batch.ops.push(BatchOp::Delete(key.to_vec())),
                None => return Err(Error::corruption("unknown operation kind in batch")),
            }
        }
        if pos != src.len() {
            return Err(Error::corruption("trailing bytes after batch"));
        }
        Ok((first_seq, batch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_round_trip() {
        let mut b = WriteBatch::new();
        b.put(b"alpha", b"1").unwrap();
        b.delete(b"beta").unwrap();
        b.put(b"gamma", &[0u8; 300]).unwrap();
        let (seq, back) = WriteBatch::decode(&b.encode(77)).unwrap();
        assert_eq!(seq, 77);
        assert_eq!(back, b);
    }

    #[test]
    fn empty_and_oversized_keys_are_refused() {
        let mut b = WriteBatch::new();
        assert!(b.put(b"", b"v").is_err());
        assert!(b.delete(&vec![1u8; MAX_KEY_LEN + 1]).is_err());
        assert!(b.is_empty());
    }

    #[test]
    fn truncated_records_do_not_decode() {
        let mut b = WriteBatch::new();
        b.put(b"key", b"value").unwrap();
        let enc = b.encode(1);
        for cut in 0..enc.len() {
            assert!(WriteBatch::decode(&enc[..cut]).is_err(), "cut at {}", cut);
        }
    }
}
