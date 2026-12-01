//! Keeps opened tables around so lookups do not reopen files every time.

use crate::error::Result;
use crate::sstable_reader::Table;
use crate::sstable_writer;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Maps file numbers to opened tables.
pub struct TableCache {
    dir: PathBuf,
    tables: Mutex<HashMap<u64, Arc<Table>>>,
    /// Bloom skips counted by tables that have since been evicted.
    retired_skips: AtomicU64,
}

impl TableCache {
    /// A cache for the tables in `dir`.
    pub fn new(dir: &Path) -> TableCache {
        TableCache {
            dir: dir.to_path_buf(),
            tables: Mutex::new(HashMap::new()),
            retired_skips: AtomicU64::new(0),
        }
    }

    /// Returns the open table for `number`, opening it on first use.
    pub fn get(&self, number: u64) -> Result<Arc<Table>> {
        let mut map = self.tables.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = map.get(&number) {
            return Ok(Arc::clone(t));
        }
        let path = self.dir.join(sstable_writer::file_name(number));
        let table = Arc::new(Table::open(&path, number)?);
        map.insert(number, Arc::clone(&table));
        Ok(table)
    }

    /// Forgets a table whose file is about to be (or was) deleted.
    pub fn evict(&self, number: u64) {
        let mut map = self.tables.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = map.remove(&number) {
            self.retired_skips.fetch_add(t.bloom_skips(), Ordering::Relaxed);
        }
    }

    /// Total lookups answered by bloom filters since the database opened.
    pub fn bloom_skips(&self) -> u64 {
        let map = self.tables.lock().unwrap_or_else(|e| e.into_inner());
        let live: u64 = map.values().map(|t| t.bloom_skips()).sum();
        live + self.retired_skips.load(Ordering::Relaxed)
    }

    /// Number of tables currently held open.
    pub fn len(&self) -> usize {
        self.tables.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// True when no table is cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_tables_report_not_found() {
        let dir = std::env::temp_dir().join(format!("quillkv-cache-{}", std::process::id()));
        let cache = TableCache::new(&dir);
        assert!(cache.is_empty());
        match cache.get(42) {
            Err(e) => assert!(e.to_string().starts_with("not found")),
            Ok(_) => panic!("table 42 cannot exist"),
        }
    }
}
