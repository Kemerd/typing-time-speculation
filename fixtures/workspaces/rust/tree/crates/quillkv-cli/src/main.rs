//! `quillkv`: command line front end for the quillkv storage engine.
//!
//! Exit codes: 0 success, 1 the command failed (including `get` on a missing
//! key), 2 the command line could not be parsed.

mod args;
mod commands;

use args::{Parsed, USAGE};
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();

    // Parse first so usage mistakes never open (or create) a database.
    let cli = match args::parse(&argv) {
        Ok(Parsed::Help) => {
            print!("{}", USAGE);
            return ExitCode::SUCCESS;
        }
        Ok(Parsed::Run(cli)) => cli,
        Err(message) => {
            eprintln!("quillkv: {}\n\n{}", message, USAGE);
            return ExitCode::from(2);
        }
    };

    // Buffer stdout: scans can print many lines.
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let outcome = commands::run(&cli, &mut out);
    let flushed = out.flush();

    match (outcome, flushed) {
        (Ok(()), Ok(())) => ExitCode::SUCCESS,
        (Err(e), _) => {
            eprintln!("quillkv: {}", e);
            ExitCode::from(1)
        }
        (Ok(()), Err(e)) => {
            eprintln!("quillkv: cannot write output: {}", e);
            ExitCode::from(1)
        }
    }
}
