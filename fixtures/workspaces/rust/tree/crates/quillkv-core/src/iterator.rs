//! Iterator adapters: k-way merge of sorted sources and user-visible scans.

use crate::error::{Error, Result};
use crate::types::{Entry, SeqNo, ValueKind};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Boxed stream of internal entries in internal-key order.
pub type EntryIter = Box<dyn Iterator<Item = Result<Entry>>>;

/// Wraps an in-memory list (a memtable snapshot) as an [`EntryIter`].
pub fn vec_iter(entries: Vec<Entry>) -> EntryIter {
    Box::new(entries.into_iter().map(Ok))
}

/// One candidate sitting in the merge heap.
struct HeapItem {
    entry: Entry,
    source: usize,
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap; reverse so the smallest key pops first.
        // Ties go to the lower source index, which callers order newest first.
        other
            .entry
            .key
            .cmp(&self.entry.key)
            .then_with(|| other.source.cmp(&self.source))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapItem {}

/// Merges several sorted entry streams into one sorted stream.
pub struct MergingIterator {
    sources: Vec<EntryIter>,
    heap: BinaryHeap<HeapItem>,
    failed: Option<Error>,
    done: bool,
}

impl MergingIterator {
    /// Builds a merger. Earlier sources win ties, so pass newest data first.
    pub fn new(sources: Vec<EntryIter>) -> MergingIterator {
        let mut m = MergingIterator {
            sources,
            heap: BinaryHeap::new(),
            failed: None,
            done: false,
        };
        // Prime the heap with the first entry of every source.
        for i in 0..m.sources.len() {
            m.refill(i);
        }
        m
    }

    /// Pulls the next entry of source `i` into the heap, remembering errors.
    fn refill(&mut self, i: usize) {
        match self.sources[i].next() {
            Some(Ok(entry)) => self.heap.push(HeapItem { entry, source: i }),
            Some(Err(e)) => {
                if self.failed.is_none() {
                    self.failed = Some(e);
                }
            }
            None => {}
        }
    }
}

impl Iterator for MergingIterator {
    type Item = Result<Entry>;

    fn next(&mut self) -> Option<Result<Entry>> {
        // Surface a pending source error before handing out more data.
        if let Some(e) = self.failed.take() {
            self.done = true;
            return Some(Err(e));
        }
        if self.done {
            return None;
        }
        let item = self.heap.pop()?;
        self.refill(item.source);
        Some(Ok(item.entry))
    }
}

/// Turns a merged internal stream into what a caller sees: the newest version
/// at or below `snapshot` of each user key, with tombstones removed, limited to
/// the half-open range `[start, end)`.
pub struct UserIter<I> {
    inner: I,
    snapshot: SeqNo,
    start: Option<Vec<u8>>,
    end: Option<Vec<u8>>,
    limit: usize,
    yielded: usize,
    last_user_key: Option<Vec<u8>>,
}

impl<I> UserIter<I> {
    /// Wraps `inner`. A `limit` of zero yields nothing.
    pub fn new(
        inner: I,
        snapshot: SeqNo,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
        limit: usize,
    ) -> UserIter<I> {
        UserIter {
            inner,
            snapshot,
            start: start.map(|s| s.to_vec()),
            end: end.map(|e| e.to_vec()),
            limit,
            yielded: 0,
            last_user_key: None,
        }
    }
}

impl<I: Iterator<Item = Result<Entry>>> Iterator for UserIter<I> {
    type Item = Result<(Vec<u8>, Vec<u8>)>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.yielded >= self.limit {
                return None;
            }
            let entry = match self.inner.next()? {
                Ok(e) => e,
                Err(e) => return Some(Err(e)),
            };
            // Versions newer than the snapshot do not exist for this reader.
            if entry.key.seq > self.snapshot {
                continue;
            }
            if let Some(end) = &self.end {
                if entry.key.user_key.as_slice() >= end.as_slice() {
                    return None;
                }
            }
            // The first visible version of a key decides; later ones are shadowed.
            if self.last_user_key.as_deref() == Some(entry.key.user_key.as_slice()) {
                continue;
            }
            self.last_user_key = Some(entry.key.user_key.clone());
            if let Some(start) = &self.start {
                if entry.key.user_key.as_slice() < start.as_slice() {
                    continue;
                }
            }
            match entry.key.kind {
                ValueKind::Delete => continue,
                ValueKind::Put => {
                    self.yielded += 1;
                    return Some(Ok((entry.key.user_key, entry.value)));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::InternalKey;

    fn e(key: &str, seq: u64, kind: ValueKind, value: &str) -> Entry {
        Entry { key: InternalKey::new(key.as_bytes(), seq, kind), value: value.as_bytes().to_vec() }
    }

    #[test]
    fn merge_interleaves_sources_in_key_order() {
        let a = vec_iter(vec![e("a", 5, ValueKind::Put, "a5"), e("c", 5, ValueKind::Put, "c5")]);
        let b = vec_iter(vec![e("a", 2, ValueKind::Put, "a2"), e("b", 2, ValueKind::Put, "b2")]);
        let merged: Vec<Entry> = MergingIterator::new(vec![a, b]).map(|r| r.unwrap()).collect();
        let order: Vec<(&[u8], u64)> =
            merged.iter().map(|m| (m.key.user_key.as_slice(), m.key.seq)).collect();
        assert_eq!(order, vec![(&b"a"[..], 5), (&b"a"[..], 2), (&b"b"[..], 2), (&b"c"[..], 5)]);
    }

    #[test]
    fn user_view_hides_old_versions_and_tombstones() {
        let src = vec_iter(vec![
            e("a", 9, ValueKind::Delete, ""),
            e("a", 3, ValueKind::Put, "old"),
            e("b", 4, ValueKind::Put, "b4"),
            e("b", 1, ValueKind::Put, "b1"),
            e("c", 8, ValueKind::Put, "c8"),
        ]);
        let got: Vec<_> = UserIter::new(MergingIterator::new(vec![src]), 10, None, None, 100)
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(got, vec![(b"b".to_vec(), b"b4".to_vec()), (b"c".to_vec(), b"c8".to_vec())]);
    }

    #[test]
    fn snapshot_range_and_limit_apply() {
        let mk = || {
            vec_iter(vec![
                e("a", 1, ValueKind::Put, "1"),
                e("b", 2, ValueKind::Put, "2"),
                e("c", 30, ValueKind::Put, "3"),
                e("d", 4, ValueKind::Put, "4"),
            ])
        };
        // Snapshot 10 hides "c" (seq 30).
        let got: Vec<_> = UserIter::new(mk(), 10, Some(b"b"), None, 10).map(|r| r.unwrap().0).collect();
        assert_eq!(got, vec![b"b".to_vec(), b"d".to_vec()]);
        let got: Vec<_> = UserIter::new(mk(), 99, None, Some(b"c"), 10).map(|r| r.unwrap().0).collect();
        assert_eq!(got, vec![b"a".to_vec(), b"b".to_vec()]);
        let got: Vec<_> = UserIter::new(mk(), 99, None, None, 1).map(|r| r.unwrap().0).collect();
        assert_eq!(got, vec![b"a".to_vec()]);
    }

    #[test]
    fn source_errors_surface_once() {
        let bad: EntryIter = Box::new(vec![Err(Error::corruption("boom"))].into_iter());
        let mut m = MergingIterator::new(vec![bad]);
        assert!(m.next().unwrap().is_err());
        assert!(m.next().is_none());
    }
}
