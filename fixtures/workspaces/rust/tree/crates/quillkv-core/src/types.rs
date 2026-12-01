//! Core value types: sequence numbers, internal keys and lookup results.
//!
//! Every record in the engine is versioned. A user key is stored together with
//! a sequence number and a kind (put or delete), which is the "internal key".
//! Internal keys sort by user key ascending and then by sequence number
//! DESCENDING, so the newest version of a key is always met first.

use crate::error::{Error, Result};
use std::cmp::Ordering;

/// Monotonic write counter. The top 8 bits are reserved for the kind.
pub type SeqNo = u64;

/// Largest sequence number that fits next to the kind byte in 64 bits.
pub const MAX_SEQ: SeqNo = (1 << 56) - 1;

/// Number of bytes the sequence+kind trailer adds to an encoded internal key.
pub const TRAILER_LEN: usize = 8;

/// Whether a record stores a value or hides older ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ValueKind {
    /// Tombstone: the key is deleted as of this sequence number.
    Delete = 0,
    /// Regular value.
    Put = 1,
}

impl ValueKind {
    /// Decodes the kind byte, returning `None` for unknown values.
    pub fn from_u8(b: u8) -> Option<ValueKind> {
        match b {
            0 => Some(ValueKind::Delete),
            1 => Some(ValueKind::Put),
            _ => None,
        }
    }
}

/// A user key plus the version information that orders it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InternalKey {
    /// The key as the caller supplied it.
    pub user_key: Vec<u8>,
    /// Write counter value assigned when the record was created.
    pub seq: SeqNo,
    /// Put or delete.
    pub kind: ValueKind,
}

impl InternalKey {
    /// Creates an internal key, copying the user key.
    pub fn new(user_key: &[u8], seq: SeqNo, kind: ValueKind) -> InternalKey {
        InternalKey { user_key: user_key.to_vec(), seq, kind }
    }

    /// The key a reader seeks to: it sorts before every record of `user_key`
    /// whose sequence number is at most `snapshot`.
    pub fn lookup(user_key: &[u8], snapshot: SeqNo) -> InternalKey {
        InternalKey::new(user_key, snapshot, ValueKind::Put)
    }

    /// Packs sequence and kind into the 8 byte trailer value.
    fn pack(&self) -> u64 {
        (self.seq << 8) | self.kind as u64
    }

    /// Appends the on-disk encoding (user key bytes then little-endian trailer).
    pub fn encode_into(&self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.user_key);
        dst.extend_from_slice(&self.pack().to_le_bytes());
    }

    /// Returns the on-disk encoding as a fresh vector.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.user_key.len() + TRAILER_LEN);
        self.encode_into(&mut out);
        out
    }

    /// Parses an encoded internal key, rejecting short or unknown-kind input.
    pub fn decode(src: &[u8]) -> Result<InternalKey> {
        if src.len() < TRAILER_LEN {
            return Err(Error::corruption("internal key shorter than its trailer"));
        }
        let (user, trailer) = src.split_at(src.len() - TRAILER_LEN);
        let packed = read_trailer(trailer);
        let kind = ValueKind::from_u8((packed & 0xff) as u8)
            .ok_or_else(|| Error::corruption("unknown value kind in internal key"))?;
        Ok(InternalKey { user_key: user.to_vec(), seq: packed >> 8, kind })
    }
}

impl Ord for InternalKey {
    fn cmp(&self, other: &Self) -> Ordering {
        // User key ascending, then newest (largest trailer) first.
        self.user_key
            .cmp(&other.user_key)
            .then_with(|| other.pack().cmp(&self.pack()))
    }
}

impl PartialOrd for InternalKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Reads the little-endian trailer, treating malformed input as zero.
fn read_trailer(t: &[u8]) -> u64 {
    let bytes: [u8; 8] = t.try_into().unwrap_or([0u8; 8]);
    u64::from_le_bytes(bytes)
}

/// Returns the user-key part of an encoded internal key (empty when too short).
pub fn user_key_of(encoded: &[u8]) -> &[u8] {
    if encoded.len() < TRAILER_LEN {
        return &[];
    }
    &encoded[..encoded.len() - TRAILER_LEN]
}

/// Compares two encoded internal keys without decoding them into structs.
///
/// Used by blocks and tables, which only ever see the encoded form.
pub fn compare_encoded(a: &[u8], b: &[u8]) -> Ordering {
    if a.len() < TRAILER_LEN || b.len() < TRAILER_LEN {
        return a.cmp(b);
    }
    let (ua, ta) = a.split_at(a.len() - TRAILER_LEN);
    let (ub, tb) = b.split_at(b.len() - TRAILER_LEN);
    ua.cmp(ub).then_with(|| read_trailer(tb).cmp(&read_trailer(ta)))
}

/// One record travelling through iterators: key plus value bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Versioned key.
    pub key: InternalKey,
    /// Value bytes; empty for tombstones.
    pub value: Vec<u8>,
}

/// Result of probing one source (memtable or table) for a user key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LookupResult {
    /// The newest visible version is a put with this value.
    Found(Vec<u8>),
    /// The newest visible version is a tombstone.
    Deleted,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newer_versions_sort_first() {
        let old = InternalKey::new(b"k", 3, ValueKind::Put);
        let new = InternalKey::new(b"k", 9, ValueKind::Put);
        assert!(new < old);
        assert!(InternalKey::new(b"a", 1, ValueKind::Put) < InternalKey::new(b"b", 99, ValueKind::Put));
    }

    #[test]
    fn encode_round_trips() {
        let k = InternalKey::new(b"hello", 42, ValueKind::Delete);
        assert_eq!(InternalKey::decode(&k.encode()).unwrap(), k);
    }

    #[test]
    fn encoded_comparison_matches_struct_comparison() {
        let a = InternalKey::new(b"k", 5, ValueKind::Put);
        let b = InternalKey::new(b"k", 6, ValueKind::Put);
        assert_eq!(compare_encoded(&a.encode(), &b.encode()), a.cmp(&b));
    }

    #[test]
    fn decode_rejects_garbage() {
        assert!(InternalKey::decode(b"short").is_err());
        let mut bad = b"key".to_vec();
        bad.extend_from_slice(&((1u64 << 8) | 7).to_le_bytes());
        assert!(InternalKey::decode(&bad).is_err());
    }
}
