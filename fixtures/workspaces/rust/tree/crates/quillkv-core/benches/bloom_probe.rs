//! Compares bloom filter budgets: false positive rate and probe cost.
//!
//! Run with `cargo bench -p quillkv-core --bench bloom_probe`.

use quillkv_core::bloom::{probe_count, BloomBuilder, BloomFilter};
use std::time::Instant;

/// Keys inserted into each filter.
const KEYS: usize = 100_000;

/// Absent keys probed to estimate the false positive rate.
const PROBES: usize = 200_000;

fn main() {
    println!(
        "{:>12} {:>8} {:>12} {:>12} {:>12}",
        "bits/key", "probes", "bytes", "fp rate %", "ns/probe"
    );
    for &bits in &[6usize, 8, 10, 12, 16] {
        let mut builder = BloomBuilder::new();
        for i in 0..KEYS {
            builder.add(format!("member:{:08}", i).as_bytes());
        }
        let encoded = builder.finish(bits);
        let filter = BloomFilter::from_bytes(&encoded).expect("filter decodes");

        // Probe keys that were never inserted and count the false positives.
        let keys: Vec<String> = (0..PROBES).map(|i| format!("absent:{:08}", i)).collect();
        let start = Instant::now();
        let hits = keys.iter().filter(|k| filter.may_contain(k.as_bytes())).count();
        let nanos = start.elapsed().as_nanos() as f64 / PROBES as f64;

        println!(
            "{:>12} {:>8} {:>12} {:>12.3} {:>12.1}",
            bits,
            probe_count(bits),
            encoded.len(),
            100.0 * hits as f64 / PROBES as f64,
            nanos
        );
    }
}
