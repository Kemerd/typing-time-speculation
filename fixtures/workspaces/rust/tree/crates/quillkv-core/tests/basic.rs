//! Point reads, writes, deletes, batches and scans through the public API.

mod common;

use common::{key, small_options, value, TempDir};
use quillkv_core::{Db, Error, Options, WriteBatch};

#[test]
fn put_then_get_returns_the_value() {
    let dir = TempDir::new("basic-put");
    let db = Db::open(dir.path(), Options::default()).unwrap();
    db.put(b"greeting", b"hello").unwrap();
    assert_eq!(db.get(b"greeting").unwrap(), Some(b"hello".to_vec()));
    assert_eq!(db.get(b"missing").unwrap(), None);
}

#[test]
fn overwrites_return_the_latest_value() {
    let dir = TempDir::new("basic-overwrite");
    let db = Db::open(dir.path(), Options::default()).unwrap();
    for round in 0..5 {
        db.put(b"counter", format!("{}", round).as_bytes()).unwrap();
    }
    assert_eq!(db.get(b"counter").unwrap(), Some(b"4".to_vec()));
}

#[test]
fn deleted_keys_read_as_absent() {
    let dir = TempDir::new("basic-delete");
    let db = Db::open(dir.path(), Options::default()).unwrap();
    db.put(b"k", b"v").unwrap();
    db.delete(b"k").unwrap();
    assert_eq!(db.get(b"k").unwrap(), None);
    // Deleting something that never existed is fine.
    db.delete(b"never-existed").unwrap();
}

#[test]
fn empty_values_are_stored() {
    let dir = TempDir::new("basic-empty");
    let db = Db::open(dir.path(), Options::default()).unwrap();
    db.put(b"blank", b"").unwrap();
    assert_eq!(db.get(b"blank").unwrap(), Some(Vec::new()));
}

#[test]
fn later_operations_in_a_batch_win() {
    let dir = TempDir::new("basic-batch");
    let db = Db::open(dir.path(), Options::default()).unwrap();
    let mut batch = WriteBatch::new();
    batch.put(b"a", b"1").unwrap();
    batch.put(b"b", b"2").unwrap();
    batch.delete(b"a").unwrap();
    batch.put(b"b", b"3").unwrap();
    db.write(&batch).unwrap();
    assert_eq!(db.get(b"a").unwrap(), None);
    assert_eq!(db.get(b"b").unwrap(), Some(b"3".to_vec()));
    // Four operations consumed four sequence numbers.
    assert_eq!(db.stats().unwrap().last_seq, 4);
}

#[test]
fn scan_is_sorted_bounded_and_limited() {
    let dir = TempDir::new("basic-scan");
    let db = Db::open(dir.path(), small_options()).unwrap();
    for i in (0..300).rev() {
        db.put(&key(i), &value(i)).unwrap();
    }
    db.delete(&key(150)).unwrap();

    let rows = db.scan(Some(&key(100)), Some(&key(200)), usize::MAX).unwrap();
    assert_eq!(rows.len(), 99, "range is half open and one key was deleted");
    assert_eq!(rows.first().unwrap().0, key(100));
    assert_eq!(rows.last().unwrap().0, key(199));
    assert!(rows.windows(2).all(|w| w[0].0 < w[1].0));

    let limited = db.scan(None, None, 7).unwrap();
    assert_eq!(limited.len(), 7);
    assert_eq!(limited[0].0, key(0));
}

#[test]
fn data_stays_readable_across_many_flushes() {
    let dir = TempDir::new("basic-flush");
    let db = Db::open(dir.path(), small_options()).unwrap();
    for i in 0..1_000 {
        db.put(&key(i), &value(i)).unwrap();
    }
    let stats = db.stats().unwrap();
    assert!(stats.files_per_level.iter().sum::<usize>() > 0, "small buffer must have flushed");
    for i in (0..1_000).step_by(7) {
        assert_eq!(db.get(&key(i)).unwrap(), Some(value(i)), "key {}", i);
    }
}

#[test]
fn bad_arguments_are_rejected() {
    let dir = TempDir::new("basic-args");
    let db = Db::open(dir.path(), Options::default()).unwrap();
    assert!(matches!(db.put(b"", b"v"), Err(Error::InvalidArgument(_))));
    assert!(matches!(db.get(b""), Err(Error::InvalidArgument(_))));
    assert!(db.put(&vec![b'k'; 9_000], b"v").is_err());
}

#[test]
fn closed_handles_refuse_work() {
    let dir = TempDir::new("basic-closed");
    let db = Db::open(dir.path(), Options::default()).unwrap();
    db.put(b"k", b"v").unwrap();
    db.close().unwrap();
    assert!(matches!(db.put(b"k", b"w"), Err(Error::Closed)));
    assert!(matches!(db.get(b"k"), Err(Error::Closed)));
    // Closing twice is harmless.
    db.close().unwrap();
}

#[test]
fn opening_a_missing_database_without_create_fails() {
    let dir = TempDir::new("basic-missing");
    let target = dir.path().join("nope");
    let opts = Options { create_if_missing: false, ..Options::default() };
    assert!(matches!(Db::open(&target, opts), Err(Error::NotFound(_))));
}
