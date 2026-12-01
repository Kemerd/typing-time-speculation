//! quillkv-core: the storage engine behind quillkv.
//!
//! A log-structured merge tree in safe, dependency-free Rust:
//!
//! * writes go to a write-ahead log ([`wal`]) and an in-memory table ([`memtable`]);
//! * full memtables are flushed to immutable sorted tables ([`sstable_writer`],
//!   [`sstable_reader`]) made of prefix-compressed blocks ([`block`]) with a
//!   bloom filter ([`bloom`]) per table;
//! * tables are organised in levels tracked by a manifest ([`manifest`],
//!   [`version`]) and merged by leveled compaction ([`compaction`]);
//! * [`db::Db`] ties everything together behind `put`, `get`, `delete`, `scan`.

pub mod batch;
pub mod block;
pub mod bloom;
pub mod coding;
pub mod compaction;
pub mod crc;
pub mod db;
pub mod error;
pub mod iterator;
pub mod manifest;
pub mod memtable;
pub mod options;
pub mod sstable_reader;
pub mod sstable_writer;
pub mod table_cache;
pub mod types;
pub mod version;
pub mod wal;

pub use batch::WriteBatch;
pub use db::{Db, DbStats};
pub use error::{Error, Result};
pub use options::Options;
