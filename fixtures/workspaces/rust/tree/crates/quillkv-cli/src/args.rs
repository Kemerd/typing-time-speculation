//! Command line parsing for the `quillkv` binary.
//!
//! The grammar is small enough that a hand-written parser is clearer than a
//! dependency: global flags, one sub-command, then its arguments.

use std::path::PathBuf;

/// Text printed for `--help` and after usage errors.
pub const USAGE: &str = "\
quillkv - embedded LSM key-value store

USAGE:
    quillkv [--db <dir>] <command> [arguments]

COMMANDS:
    put <key> <value>                 store a value
    get <key>                         print a value (exit 1 when absent)
    del <key>                         remove a key
    scan [--start K] [--end K] [--limit N]
                                      list keys in [start, end)
    fill <count> [--value-bytes N]    write <count> synthetic keys
    flush                             write the memtable to level 0
    compact                           run compactions until the tree is quiet
    stats                             print sizes and counters

OPTIONS:
    --db <dir>    database directory (default: ./quillkv-data)
    -h, --help    show this text
";

/// Default database directory when `--db` is not given.
pub const DEFAULT_DB_DIR: &str = "./quillkv-data";

/// A fully parsed sub-command.
#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    /// `put <key> <value>`
    Put { key: String, value: String },
    /// `get <key>`
    Get { key: String },
    /// `del <key>`
    Delete { key: String },
    /// `scan [--start K] [--end K] [--limit N]`
    Scan { start: Option<String>, end: Option<String>, limit: usize },
    /// `fill <count> [--value-bytes N]`
    Fill { count: usize, value_bytes: usize },
    /// `flush`
    Flush,
    /// `compact`
    Compact,
    /// `stats`
    Stats,
}

/// Global options plus the chosen command.
#[derive(Debug, PartialEq, Eq)]
pub struct Cli {
    /// Database directory.
    pub db_path: PathBuf,
    /// What to run.
    pub command: Command,
}

/// Result of parsing: either run something or just show the help text.
#[derive(Debug, PartialEq, Eq)]
pub enum Parsed {
    /// Execute this invocation.
    Run(Cli),
    /// The user asked for help.
    Help,
}

/// Pulls the value that must follow `flag`.
fn take_value<'a>(it: &mut std::slice::Iter<'a, String>, flag: &str) -> Result<&'a String, String> {
    it.next().ok_or_else(|| format!("{} needs a value", flag))
}

/// Parses a non-negative integer flag value.
fn parse_number(text: &str, flag: &str) -> Result<usize, String> {
    text.parse::<usize>()
        .map_err(|_| format!("{} expects a whole number, got '{}'", flag, text))
}

/// Parses everything after the program name.
pub fn parse(argv: &[String]) -> Result<Parsed, String> {
    let mut db_path = PathBuf::from(DEFAULT_DB_DIR);
    let mut positional: Vec<&String> = Vec::new();
    let mut start: Option<String> = None;
    let mut end: Option<String> = None;
    let mut limit: usize = 100;
    let mut value_bytes: usize = 100;

    // One pass: flags may appear anywhere, everything else is positional.
    let mut it = argv.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Parsed::Help),
            "--db" => db_path = PathBuf::from(take_value(&mut it, "--db")?),
            "--start" => start = Some(take_value(&mut it, "--start")?.clone()),
            "--end" => end = Some(take_value(&mut it, "--end")?.clone()),
            "--limit" => limit = parse_number(take_value(&mut it, "--limit")?, "--limit")?,
            "--value-bytes" => {
                value_bytes = parse_number(take_value(&mut it, "--value-bytes")?, "--value-bytes")?
            }
            flag if flag.starts_with("--") => return Err(format!("unknown option {}", flag)),
            _ => positional.push(arg),
        }
    }

    let name = positional.first().ok_or_else(|| "missing command".to_string())?;
    let rest = &positional[1..];
    let need = |n: usize, shape: &str| -> Result<(), String> {
        if rest.len() == n {
            Ok(())
        } else {
            Err(format!("{} expects {}", name, shape))
        }
    };

    let command = match name.as_str() {
        "put" => {
            need(2, "<key> <value>")?;
            Command::Put { key: rest[0].clone(), value: rest[1].clone() }
        }
        "get" => {
            need(1, "<key>")?;
            Command::Get { key: rest[0].clone() }
        }
        "del" => {
            need(1, "<key>")?;
            Command::Delete { key: rest[0].clone() }
        }
        "scan" => {
            need(0, "no positional arguments")?;
            Command::Scan { start, end, limit }
        }
        "fill" => {
            need(1, "<count>")?;
            Command::Fill { count: parse_number(rest[0], "<count>")?, value_bytes }
        }
        "flush" => {
            need(0, "no arguments")?;
            Command::Flush
        }
        "compact" => {
            need(0, "no arguments")?;
            Command::Compact
        }
        "stats" => {
            need(0, "no arguments")?;
            Command::Stats
        }
        other => return Err(format!("unknown command '{}'", other)),
    };
    Ok(Parsed::Run(Cli { db_path, command }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(text: &str) -> Vec<String> {
        text.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn parses_put_with_a_database_flag() {
        let parsed = parse(&argv("--db /tmp/x put alpha beta")).unwrap();
        assert_eq!(
            parsed,
            Parsed::Run(Cli {
                db_path: PathBuf::from("/tmp/x"),
                command: Command::Put { key: "alpha".into(), value: "beta".into() },
            })
        );
    }

    #[test]
    fn scan_flags_and_defaults() {
        match parse(&argv("scan --start a --limit 5")).unwrap() {
            Parsed::Run(cli) => {
                assert_eq!(cli.db_path, PathBuf::from(DEFAULT_DB_DIR));
                assert_eq!(
                    cli.command,
                    Command::Scan { start: Some("a".into()), end: None, limit: 5 }
                );
            }
            Parsed::Help => panic!("not a help request"),
        }
    }

    #[test]
    fn bad_input_has_readable_errors() {
        assert_eq!(parse(&argv("")).unwrap_err(), "missing command");
        assert!(parse(&argv("explode")).unwrap_err().contains("unknown command"));
        assert!(parse(&argv("get")).unwrap_err().contains("expects <key>"));
        assert!(parse(&argv("scan --limit lots")).unwrap_err().contains("whole number"));
        assert!(parse(&argv("--db")).unwrap_err().contains("needs a value"));
    }

    #[test]
    fn help_wins_over_everything() {
        assert_eq!(parse(&argv("put a --help")).unwrap(), Parsed::Help);
    }
}
