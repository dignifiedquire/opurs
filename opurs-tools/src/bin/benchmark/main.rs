//! Compares the CPU cycles of opurs with those of the libopus builds people ship.

#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

mod build;
mod data;
mod error;
mod fetch;
mod measure;
mod plan;
mod random;
mod report;
mod statistics;

use std::{error::Error as _, iter, process::ExitCode};

use clap::Parser;

use crate::error::Error;

#[derive(Parser)]
#[command(about = "Compares the CPU cycles of opurs with those of the libopus builds people ship")]
enum Cli {
    /// Downloads the shipped libraries, the test vectors and the DNN models.
    Fetch(fetch::Fetch),
    /// Builds `codec_cycles` with opurs and libopus, from the last commit.
    Build(build::Build),
    /// Runs all builds in turn and writes a row for each run.
    Measure(measure::Measure),
    /// Prints the tables of BENCHMARKS.md for measured runs.
    Report(report::Report),
}

fn main() -> ExitCode {
    let result = match Cli::parse() {
        Cli::Fetch(fetch) => fetch.run(),
        Cli::Build(build) => build.run(),
        Cli::Measure(measure) => measure.run(),
        Cli::Report(report) => report.run(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            print_error(&error);
            ExitCode::FAILURE
        }
    }
}

fn print_error(error: &Error) {
    eprint!("error: {error}");
    for cause in iter::successors(error.source(), |&cause| cause.source()) {
        eprint!(": {cause}");
    }
    eprintln!();
}
