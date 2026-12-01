//! Executes parsed commands against a database and writes results to `out`.

use crate::args::{Cli, Command};
use quillkv_core::{Db, DbStats, Options};
use std::error::Error;
use std::io::{self, Write};

/// Error type used by command handlers; main prints it and exits non-zero.
pub type CmdResult = Result<(), Box<dyn Error>>;

/// Opens the database named by `cli` and runs its command.
pub fn run(cli: &Cli, out: &mut dyn Write) -> CmdResult {
    let db = Db::open(&cli.db_path, Options::default())?;
    let result = dispatch(&db, &cli.command, out);
    // Close even when the command failed so the WAL is synced and rotated.
    let closed = db.close();
    result?;
    closed?;
    Ok(())
}

/// Routes one command to its handler.
fn dispatch(db: &Db, command: &Command, out: &mut dyn Write) -> CmdResult {
    match command {
        Command::Put { key, value } => {
            db.put(key.as_bytes(), value.as_bytes())?;
            writeln!(out, "ok")?;
        }
        Command::Get { key } => match db.get(key.as_bytes())? {
            Some(value) => writeln!(out, "{}", String::from_utf8_lossy(&value))?,
            None => return Err(format!("key '{}' not found", key).into()),
        },
        Command::Delete { key } => {
            db.delete(key.as_bytes())?;
            writeln!(out, "ok")?;
        }
        Command::Scan { start, end, limit } => {
            let rows = db.scan(
                start.as_deref().map(str::as_bytes),
                end.as_deref().map(str::as_bytes),
                *limit,
            )?;
            for (k, v) in &rows {
                writeln!(out, "{}\t{}", String::from_utf8_lossy(k), String::from_utf8_lossy(v))?;
            }
        }
        Command::Fill { count, value_bytes } => {
            let value = vec![b'x'; *value_bytes];
            for i in 0..*count {
                db.put(format!("fill:{:08}", i).as_bytes(), &value)?;
            }
            writeln!(out, "wrote {} keys", count)?;
        }
        Command::Flush => {
            db.flush()?;
            writeln!(out, "flushed")?;
        }
        Command::Compact => {
            let jobs = db.compact()?;
            writeln!(out, "ran {} compaction jobs", jobs)?;
        }
        Command::Stats => write_stats(out, &db.stats()?)?,
    }
    Ok(())
}

/// Prints the stats block shown by `quillkv stats`.
fn write_stats(out: &mut dyn Write, stats: &DbStats) -> io::Result<()> {
    writeln!(out, "last_seq: {}", stats.last_seq)?;
    writeln!(out, "memtable_bytes: {}", stats.memtable_bytes)?;
    writeln!(out, "files: {}", stats.files_per_level.iter().sum::<usize>())?;
    // One line per populated level, shallowest first, so the shape of the tree
    // is visible at a glance.
    for (level, (files, bytes)) in
        stats.files_per_level.iter().zip(stats.bytes_per_level.iter()).enumerate()
    {
        if *files > 0 {
            writeln!(out, "L{}: {} files, {} bytes", level, files, bytes)?;
        }
    }
    Ok(())
}
