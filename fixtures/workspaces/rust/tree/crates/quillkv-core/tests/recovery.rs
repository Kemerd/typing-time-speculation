//! Crash and restart behaviour: WAL replay, torn tails and stale files.

mod common;

use common::{key, small_options, value, TempDir};
use quillkv_core::{Db, Options};
use std::fs::{self, OpenOptions};

#[test]
fn reopen_after_close_sees_everything() {
    let dir = TempDir::new("rec-close");
    {
        let db = Db::open(dir.path(), small_options()).unwrap();
        for i in 0..400 {
            db.put(&key(i), &value(i)).unwrap();
        }
        db.close().unwrap();
    }
    let db = Db::open(dir.path(), small_options()).unwrap();
    for i in 0..400 {
        assert_eq!(db.get(&key(i)).unwrap(), Some(value(i)), "key {}", i);
    }
}

#[test]
fn unflushed_writes_come_back_from_the_wal() {
    let dir = TempDir::new("rec-wal");
    {
        // Large buffer: nothing is flushed, so only the WAL has the data.
        let db = Db::open(dir.path(), Options::default()).unwrap();
        db.put(b"alpha", b"1").unwrap();
        db.put(b"beta", b"2").unwrap();
        db.delete(b"alpha").unwrap();
        // Dropped without close(): simulates a crash after the WAL append.
    }
    assert!(!dir.files_with_extension("log").is_empty());
    let db = Db::open(dir.path(), Options::default()).unwrap();
    assert_eq!(db.get(b"alpha").unwrap(), None);
    assert_eq!(db.get(b"beta").unwrap(), Some(b"2".to_vec()));
}

#[test]
fn sequence_numbers_continue_after_reopen() {
    let dir = TempDir::new("rec-seq");
    {
        let db = Db::open(dir.path(), Options::default()).unwrap();
        db.put(b"k", b"old").unwrap();
        db.put(b"k", b"older-than-next").unwrap();
    }
    let db = Db::open(dir.path(), Options::default()).unwrap();
    let before = db.stats().unwrap().last_seq;
    assert_eq!(before, 2);
    db.put(b"k", b"newest").unwrap();
    assert_eq!(db.get(b"k").unwrap(), Some(b"newest".to_vec()));
    assert_eq!(db.stats().unwrap().last_seq, 3);
}

#[test]
fn truncated_wal_tail_is_ignored() {
    let dir = TempDir::new("rec-torn");
    {
        let db = Db::open(dir.path(), Options::default()).unwrap();
        db.put(b"one", b"1").unwrap();
        db.put(b"two", b"2").unwrap();
        db.put(b"three", b"3").unwrap();
    }
    let logs = dir.files_with_extension("log");
    assert_eq!(logs.len(), 1);
    let len = fs::metadata(&logs[0]).unwrap().len();
    OpenOptions::new().write(true).open(&logs[0]).unwrap().set_len(len - 5).unwrap();

    // The cut-off record is the torn tail of a crashed write: it is dropped and
    // everything before it is recovered.
    let db = Db::open(dir.path(), Options::default()).unwrap();
    assert_eq!(db.get(b"one").unwrap(), Some(b"1".to_vec()));
    assert_eq!(db.get(b"two").unwrap(), Some(b"2".to_vec()));
    assert_eq!(db.get(b"three").unwrap(), None);
    assert_eq!(db.stats().unwrap().last_seq, 2);
}

#[test]
fn damaged_current_pointer_is_an_error() {
    let dir = TempDir::new("rec-current");
    {
        let db = Db::open(dir.path(), Options::default()).unwrap();
        db.put(b"k", b"v").unwrap();
        db.close().unwrap();
    }
    fs::write(dir.path().join("CURRENT"), "MANIFEST-999999\n").unwrap();
    assert!(Db::open(dir.path(), Options::default()).is_err());
}

#[test]
fn orphaned_tables_are_swept_on_open() {
    let dir = TempDir::new("rec-orphan");
    {
        let db = Db::open(dir.path(), small_options()).unwrap();
        for i in 0..200 {
            db.put(&key(i), &value(i)).unwrap();
        }
        db.close().unwrap();
    }
    let orphan = dir.path().join("999999.sst");
    fs::write(&orphan, b"left behind by a crashed compaction").unwrap();
    let db = Db::open(dir.path(), small_options()).unwrap();
    assert!(!orphan.exists());
    assert_eq!(db.get(&key(10)).unwrap(), Some(value(10)));
}
