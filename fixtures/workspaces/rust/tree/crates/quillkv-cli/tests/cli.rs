//! End-to-end tests that run the compiled `quillkv` binary.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Keeps directories of concurrently running tests apart.
static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A scratch database directory removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Scratch {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let mut p = std::env::temp_dir();
        p.push(format!("quillkv-cli-{}-{}-{}", label, std::process::id(), n));
        let _ = fs::remove_dir_all(&p);
        Scratch(p)
    }

    /// Runs the binary against this database; returns (exit code, stdout, stderr).
    fn run(&self, args: &[&str]) -> (i32, String, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_quillkv"))
            .arg("--db")
            .arg(&self.0)
            .args(args)
            .output()
            .expect("spawn quillkv");
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn values_persist_between_invocations() {
    let db = Scratch::new("persist");
    assert_eq!(db.run(&["put", "colour", "teal"]).0, 0);
    let (code, stdout, _) = db.run(&["get", "colour"]);
    assert_eq!(code, 0);
    assert_eq!(stdout.trim(), "teal");
}

#[test]
fn missing_keys_exit_with_status_one() {
    let db = Scratch::new("missing");
    let (code, stdout, stderr) = db.run(&["get", "ghost"]);
    assert_eq!(code, 1);
    assert!(stdout.is_empty());
    assert!(stderr.contains("not found"));
}

#[test]
fn deleted_keys_stop_appearing_in_scans() {
    let db = Scratch::new("scan");
    for (k, v) in [("a", "1"), ("b", "2"), ("c", "3")] {
        assert_eq!(db.run(&["put", k, v]).0, 0);
    }
    assert_eq!(db.run(&["del", "b"]).0, 0);
    let (_, stdout, _) = db.run(&["scan"]);
    assert_eq!(stdout, "a\t1\nc\t3\n");
    let (_, limited, _) = db.run(&["scan", "--start", "b", "--limit", "1"]);
    assert_eq!(limited, "c\t3\n");
}

#[test]
fn fill_flush_and_stats_work_together() {
    let db = Scratch::new("stats");
    let (code, stdout, _) = db.run(&["fill", "500", "--value-bytes", "64"]);
    assert_eq!(code, 0);
    assert_eq!(stdout.trim(), "wrote 500 keys");
    assert_eq!(db.run(&["flush"]).0, 0);

    let (_, stats, _) = db.run(&["stats"]);
    assert!(stats.contains("last_seq: 500"), "stats were: {}", stats);
    assert!(stats.contains("files: 1"), "stats were: {}", stats);
    assert!(stats.contains("L0: 1 files"), "stats were: {}", stats);
}

#[test]
fn usage_errors_exit_with_status_two() {
    let db = Scratch::new("usage");
    let (code, _, stderr) = db.run(&["frobnicate"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("unknown command"));
    // A usage error must not have created the database directory.
    assert!(!db.0.exists());
}
