//! Inspects, decodes and encodes `.opus` files.

mod decode;
mod dither;
mod downmix;
mod encode;
mod error;
mod extrapolate;
mod flac;
mod headers;
mod info;
mod input;
mod ogg_flac;
mod output;
mod pages;
mod picture;
mod position;
mod reader;
mod resample;
#[cfg(test)]
mod test_signal;
mod wav;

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

/// Inspects, decodes and encodes .opus files
#[derive(Debug, Parser)]
#[command(name = "opurs", version, args_override_self = true)]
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
    /// Decodes a file to WAV or to raw samples
    ///
    /// The output is WAV if its file ends with .wav, or with --force-wav. Otherwise it has only the
    /// samples: little endian, 16 bits, and the channels of a surround file in the order of Vorbis.
    ///
    /// The exit code is 0 if the file is intact, 1 after an error, and 2 if audio is lost.
    Decode(decode::Options),
    /// Encodes a WAV file, a FLAC file or raw samples
    ///
    /// FLAC files need 8, 12, 16, 20 or 24 bits and no escaped partitions, and can be in Ogg.
    ///
    /// The exit code is 0 after success, 1 after an error, and 2 if audio is lost.
    Encode(Box<encode::Options>),
}

fn main() -> ExitCode {
    match Cli::try_parse() {
        Ok(Cli {
            command: Command::Info { files },
        }) => info_all(&files),
        Ok(Cli {
            command: Command::Decode(options),
        }) => exit_code(&options.input, decode::decode(&options)),
        Ok(Cli {
            command: Command::Encode(options),
        }) => exit_code(&options.input, encode::encode(&options)),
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

/// Prints an error, and returns the exit code for the number of problems.
fn exit_code(input: &Path, result: Result<u64, Error>) -> ExitCode {
    match result {
        Ok(0) => ExitCode::SUCCESS,
        Ok(_) => ExitCode::from(HAS_PROBLEMS),
        // Programs such as `head` close the pipe when they have enough.
        Err(Error::Write(error)) if error.kind() == ErrorKind::BrokenPipe => ExitCode::FAILURE,
        Err(error) => {
            print_message(input, &error.to_string());
            ExitCode::FAILURE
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
                print_message(file, &error.to_string());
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

/// Writes a message about `file` to the terminal.
fn print_message(file: &Path, message: &str) {
    let label = terminal_text(file.as_os_str().as_encoded_bytes());
    // `eprintln` panics if the terminal is gone.
    let _ = writeln!(io::stderr(), "opurs: {label}: {message}");
}

/// Converts text for the terminal, without its control characters.
fn terminal_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace(char::is_control, " ")
}
