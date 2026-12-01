//! In-memory write buffer.
//!
//! The memtable is an ordered map of internal keys to values. Writers take the
//! write lock for the duration of one insert; readers share the read lock. The
//! database swaps in a fresh memtable after each flush, so a table never grows
//! past the configured write buffer by more than one batch.

use crate::types::{Entry, InternalKey, LookupResult, SeqNo, ValueKind};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::RwLock;

/// Fixed per-entry overhead charged on top of key and value bytes.
const ENTRY_OVERHEAD: usize = 32;

/// Sorted in-memory buffer of recent writes.
#[derive(Default)]
pub struct MemTable {
    map: RwLock<BTreeMap<InternalKey, Vec<u8>>>,
    bytes: AtomicUsize,
}

impl MemTable {
    /// An empty memtable.
    pub fn new() -> MemTable {
        MemTable::default()
    }

    /// Inserts one record. `value` is ignored (stored empty) for deletes.
    pub fn add(&self, seq: SeqNo, kind: ValueKind, user_key: &[u8], value: &[u8]) {
        let stored = if kind == ValueKind::Delete { &[][..] } else { value };
        let cost = user_key.len() + stored.len() + ENTRY_OVERHEAD;
        let key = InternalKey::new(user_key, seq, kind);
        // A poisoned lock only means another thread panicked mid-insert; the
        // map itself is still a valid BTreeMap, so keep going.
        let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
        map.insert(key, stored.to_vec());
        self.bytes.fetch_add(cost, Ordering::Relaxed);
    }

    /// Newest version of `user_key` visible at `snapshot`, if this table has one.
    pub fn get(&self, user_key: &[u8], snapshot: SeqNo) -> Option<LookupResult> {
        let map = self.map.read().unwrap_or_else(|e| e.into_inner());
        // Seeking to (key, snapshot) lands on the newest record at or below it.
        let probe = InternalKey::lookup(user_key, snapshot);
        let (found, value) = map.range(probe..).next()?;
        if found.user_key != user_key {
            return None;
        }
        match found.kind {
            ValueKind::Put => Some(LookupResult::Found(value.clone())),
            ValueKind::Delete => Some(LookupResult::Deleted),
        }
    }

    /// Bytes charged so far (keys, values and per-entry overhead).
    pub fn approximate_bytes(&self) -> usize {
        self.bytes.load(Ordering::Relaxed)
    }

    /// Number of stored versions.
    pub fn len(&self) -> usize {
        self.map.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// True when no record has been added.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Copies every record out in internal-key order, for flushes and scans.
    pub fn entries(&self) -> Vec<Entry> {
        let map = self.map.read().unwrap_or_else(|e| e.into_inner());
        map.iter()
            .map(|(k, v)| Entry { key: k.clone(), value: v.clone() })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newest_visible_version_wins() {
        let m = MemTable::new();
        m.add(1, ValueKind::Put, b"k", b"old");
        m.add(5, ValueKind::Put, b"k", b"new");
        assert_eq!(m.get(b"k", 9), Some(LookupResult::Found(b"new".to_vec())));
        // A reader pinned at sequence 3 must not see the later write.
        assert_eq!(m.get(b"k", 3), Some(LookupResult::Found(b"old".to_vec())));
        assert_eq!(m.get(b"k", 0), None);
    }

    #[test]
    fn tombstones_hide_older_values() {
        let m = MemTable::new();
        m.add(1, ValueKind::Put, b"k", b"v");
        m.add(2, ValueKind::Delete, b"k", b"ignored");
        assert_eq!(m.get(b"k", 10), Some(LookupResult::Deleted));
        assert!(m.entries().iter().any(|e| e.key.kind == ValueKind::Delete && e.value.is_empty()));
    }

    #[test]
    fn neighbours_do_not_leak() {
        let m = MemTable::new();
        m.add(1, ValueKind::Put, b"b", b"x");
        assert_eq!(m.get(b"a", 9), None);
        assert_eq!(m.get(b"c", 9), None);
    }

    #[test]
    fn accounting_grows_with_every_add() {
        let m = MemTable::new();
        assert!(m.is_empty());
        m.add(1, ValueKind::Put, b"key", b"value");
        assert_eq!(m.approximate_bytes(), 3 + 5 + ENTRY_OVERHEAD);
        assert_eq!(m.len(), 1);
    }
}
