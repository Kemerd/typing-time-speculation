//! Helpers shared by the integration tests.
#![allow(dead_code)]

use quillkv_core::Options;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Distinguishes directories created by the same process.
static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A scratch directory removed when it goes out of scope.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Creates a unique empty directory under the system temp dir.
    pub fn new(label: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let mut path = std::env::temp_dir();
        path.push(format!("quillkv-it-{}-{}-{}", label, std::process::id(), n));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create scratch directory");
        TempDir { path }
    }

    /// Location of the directory.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Paths of the files in the directory with the given extension, sorted.
    pub fn files_with_extension(&self, ext: &str) -> Vec<PathBuf> {
        let mut found: Vec<PathBuf> = fs::read_dir(&self.path)
            .expect("list scratch directory")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map_or(false, |x| x == ext))
            .collect();
        found.sort();
        found
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Options that make flushes and compactions happen after a few KiB of writes.
pub fn small_options() -> Options {
    Options {
        write_buffer_bytes: 2048,
        block_size: 256,
        ..Options::default()
    }
}

/// Deterministic key for index `i`.
pub fn key(i: usize) -> Vec<u8> {
    format!("user:{:06}", i).into_bytes()
}

/// Deterministic value for index `i`; length varies so blocks fill unevenly.
pub fn value(i: usize) -> Vec<u8> {
    format!("payload-{}-{}", i, "x".repeat(i % 40)).into_bytes()
}
