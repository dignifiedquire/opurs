//! A utility to compare PCM data
//!
//! It is used to run opus test vectors

#![forbid(unsafe_code)]
#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

use std::{fs, io, path::PathBuf, process::ExitCode};

use clap::Parser;
use opurs_tools::{
    CompareError, CompareParams, CompareResult,
    demo::{Channels, SampleRate},
    opus_compare,
};

#[derive(Parser)]
struct Args {
    /// Whether to compare in stereo or mono
    #[arg(short, long)]
    stereo: bool,

    /// The sampling rate to use
    #[arg(short = 'r', long = "rate", default_value = "48000")]
    sample_rate: SampleRate,

    /// The true file to compare to
    true_file: PathBuf,

    /// The tested file to compare
    tested_file: PathBuf,
}

#[derive(Debug, thiserror::Error)]
enum Error {
    #[error("reading {path}: {source}")]
    Read { path: PathBuf, source: io::Error },
    #[error(transparent)]
    Compare(#[from] CompareError),
}

fn main() -> ExitCode {
    let args: Args = Args::parse();

    let CompareResult { error, quality } = match compare(&args) {
        Ok(result) => result,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    if quality < 0f64 {
        eprintln!("Test vector FAILS");
        eprintln!("Internal weighted error is {}", error);
        ExitCode::FAILURE
    } else {
        eprintln!("Test vector PASSES");
        eprintln!(
            "Opus quality metric: {} % (internal weighted error is {})",
            quality, error
        );
        ExitCode::SUCCESS
    }
}

fn compare(args: &Args) -> Result<CompareResult, Error> {
    let params = CompareParams {
        sample_rate: args.sample_rate,
        channels: if args.stereo {
            Channels::Stereo
        } else {
            Channels::Mono
        },
    };

    let read = |path: &PathBuf| {
        fs::read(path).map_err(|source| Error::Read {
            path: path.clone(),
            source,
        })
    };
    let fin1 = read(&args.true_file)?;
    let fin2 = read(&args.tested_file)?;

    let result = opus_compare(params, &fin1, &fin2)?;
    Ok(result)
}
