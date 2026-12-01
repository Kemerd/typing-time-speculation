//! Measures sequential-write and random-read throughput.
//!
//! Run with `cargo bench -p quillkv-core --bench write_path`. The bench owns its
//! `main`, so no external harness is needed.

use quillkv_core::{Db, Options};
use std::time::Instant;

/// Number of keys written and then read back.
const KEYS: usize = 50_000;

/// Value size in bytes.
const VALUE_BYTES: usize = 100;

/// Small deterministic generator for the random read phase.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn main() {
    let mut dir = std::env::temp_dir();
    dir.push(format!("quillkv-bench-write-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let db = Db::open(&dir, Options::default()).expect("open bench database");
    let value = vec![b'v'; VALUE_BYTES];

    // Phase 1: sequential inserts, which exercise the WAL, memtable and flushes.
    let start = Instant::now();
    for i in 0..KEYS {
        db.put(format!("bench:{:08}", i).as_bytes(), &value).expect("put");
    }
    let write_secs = start.elapsed().as_secs_f64();

    // Phase 2: random point reads, which exercise bloom filters and blocks.
    let mut rng = Lcg(42);
    let start = Instant::now();
    let mut hits = 0usize;
    for _ in 0..KEYS {
        let k = format!("bench:{:08}", rng.next() as usize % KEYS);
        if db.get(k.as_bytes()).expect("get").is_some() {
            hits += 1;
        }
    }
    let read_secs = start.elapsed().as_secs_f64();

    let stats = db.stats().expect("stats");
    println!("{:<14} {:>12} {:>12}", "phase", "seconds", "ops/sec");
    println!("{:<14} {:>12.3} {:>12.0}", "seq write", write_secs, KEYS as f64 / write_secs);
    println!("{:<14} {:>12.3} {:>12.0}", "random read", read_secs, KEYS as f64 / read_secs);
    println!("read hits: {} of {}", hits, KEYS);
    println!("files per level: {:?}", stats.files_per_level);
    println!("compactions: {}", stats.compactions_run);

    let _ = db.close();
    let _ = std::fs::remove_dir_all(&dir);
}
