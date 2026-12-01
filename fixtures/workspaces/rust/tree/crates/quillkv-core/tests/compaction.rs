//! Flush and compaction behaviour observed through the public API.

mod common;

use common::{key, small_options, value, TempDir};
use quillkv_core::Db;
use std::collections::BTreeMap;

/// Tiny deterministic generator so the tests need no random-number crate.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

#[test]
fn level_zero_is_drained_into_deeper_levels() {
    let dir = TempDir::new("cmp-drain");
    let db = Db::open(dir.path(), small_options()).unwrap();
    for i in 0..3_000 {
        db.put(&key(i), &value(i)).unwrap();
    }
    db.compact().unwrap();

    let stats = db.stats().unwrap();
    assert!(stats.compactions_run > 0, "writes of this size must compact");
    assert!(stats.files_per_level[0] < 4, "level 0 stays under the trigger");
    assert!(stats.files_per_level[1..].iter().sum::<usize>() > 0);
    for i in (0..3_000).step_by(13) {
        assert_eq!(db.get(&key(i)).unwrap(), Some(value(i)), "key {}", i);
    }
}

#[test]
fn deletes_survive_compaction() {
    let dir = TempDir::new("cmp-delete");
    let db = Db::open(dir.path(), small_options()).unwrap();
    for i in 0..1_500 {
        db.put(&key(i), &value(i)).unwrap();
    }
    for i in (0..1_500).filter(|i| i % 3 == 0) {
        db.delete(&key(i)).unwrap();
    }
    db.compact().unwrap();

    for i in 0..1_500 {
        let expected = if i % 3 == 0 { None } else { Some(value(i)) };
        assert_eq!(db.get(&key(i)).unwrap(), expected, "key {}", i);
    }
    assert_eq!(db.scan(None, None, usize::MAX).unwrap().len(), 1_000);
}

#[test]
fn missing_keys_are_answered_by_bloom_filters() {
    let dir = TempDir::new("cmp-bloom");
    let db = Db::open(dir.path(), small_options()).unwrap();
    for i in 0..1_000 {
        db.put(&key(i), &value(i)).unwrap();
    }
    db.flush().unwrap();
    // Absent keys that fall inside the tables' key ranges, so only the filter
    // (not the range check in Version::files_for_key) can rule them out.
    for i in 0..300 {
        let mut absent = key(i);
        absent.push(b'x');
        assert_eq!(db.get(&absent).unwrap(), None);
    }
    assert!(db.stats().unwrap().bloom_skips > 0);
}

#[test]
fn scan_matches_a_model_after_random_traffic() {
    let dir = TempDir::new("cmp-model");
    let db = Db::open(dir.path(), small_options()).unwrap();
    let mut model: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let mut rng = Lcg(0x5eed);

    for step in 0..4_000 {
        let k = key((rng.next() % 500) as usize);
        if rng.next() % 4 == 0 {
            db.delete(&k).unwrap();
            model.remove(&k);
        } else {
            let v = value(step);
            db.put(&k, &v).unwrap();
            model.insert(k, v);
        }
    }
    db.compact().unwrap();

    let got = db.scan(None, None, usize::MAX).unwrap();
    let want: Vec<(Vec<u8>, Vec<u8>)> = model.into_iter().collect();
    assert_eq!(got.len(), want.len());
    assert_eq!(got, want);
}
