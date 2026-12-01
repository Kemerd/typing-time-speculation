//! quillkv-core: the storage engine behind quillkv.
//!
//! This first cut only holds the foundations: the error type, tunables, key
//! encoding and the checksum and integer coding helpers every later module
//! builds on.

pub mod coding;
pub mod crc;
pub mod error;
pub mod options;
pub mod types;

pub use error::{Error, Result};
pub use options::Options;
