//! Inspects `.opus` files.

mod error;
mod headers;
mod info;
mod ogg;
mod picture;
mod reader;

use std::{
    fs::File,
    io::{self, ErrorKind, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{Parser, Subcommand};

use crate::error::Error;

/// The exit code if a file has problems. `clap` would use it for a wrong command line.
const HAS_PROBLEMS: u8 = 2;

/// Inspects .opus files
#[derive(Debug, Parser)]
#[command(name = "opurs", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Shows the headers, tags and packets of files, and their problems
    ///
    /// The exit code is 0 if all files are intact, 1 after an error, and 2 if a file has problems.
    Info {
        /// Files to show, `-` for the standard input
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
}

fn main() -> ExitCode {
    match Cli::try_parse() {
        Ok(Cli {
            command: Command::Info { files },
        }) => info_all(&files),
        Err(error) => {
            let is_error = error.use_stderr();
            // Without a terminal to print to, only the exit code is left.
            let _ = error.print();
            if is_error {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
    }
}

fn info_all(files: &[PathBuf]) -> ExitCode {
    let mut out = io::stdout().lock();
    let (mut errors, mut problems) = (0, 0);
    for file in files {
        let label = terminal_text(file.as_os_str().as_encoded_bytes());
        match info_file(file, &label, &mut out) {
            Ok(count) => problems += count,
            // Programs such as `head` close the pipe when they have enough.
            Err(Error::Write(error)) if error.kind() == ErrorKind::BrokenPipe => {
                return ExitCode::FAILURE;
            }
            Err(error) => {
                // `eprintln` panics if the terminal is gone.
                let _ = writeln!(io::stderr(), "opurs: {label}: {error}");
                errors += 1;
                if matches!(error, Error::Write(_)) {
                    break;
                }
            }
        }
    }
    match (errors, problems) {
        (0, 0) => ExitCode::SUCCESS,
        (0, _) => ExitCode::from(HAS_PROBLEMS),
        _ => ExitCode::FAILURE,
    }
}

fn info_file(file: &Path, label: &str, out: &mut impl Write) -> Result<u64, Error> {
    writeln!(out, "{label}").map_err(Error::Write)?;
    if file == Path::new("-") {
        info::info(io::stdin().lock(), out)
    } else {
        info::info(File::open(file)?, out)
    }
}

/// Converts text for the terminal, without its control characters.
fn terminal_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace(char::is_control, " ")
}
