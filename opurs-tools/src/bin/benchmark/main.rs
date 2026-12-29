//! Compares the speed of opurs with that of the libopus builds people ship.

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
#[command(about = "Compares the speed of opurs with that of the libopus builds people ship")]
enum Cli {
    /// Downloads the shipped libraries, the test vectors and the DNN models.
    Fetch(fetch::Fetch),
    /// Builds `codec_time` with opurs and libopus, from the last commit.
    Build(build::Build),
    /// Runs all builds in turn and writes a row for each run.
    ///
    /// Every file also gets a few cases of C as controls. They show how much the speed of the
    /// machine differs between two sessions.
    ///
    /// A row has the wall-clock time of all passes, and also the cycles and instructions of the
    /// CPU. On macOS a run stops if more than 1 percent of its instructions ran on efficiency cores.
    /// The same command then continues with the missing round.
    Measure(measure::Measure),
    /// Prints the tables of BENCHMARKS.md for measured runs, and then the ranges of all numbers.
    ///
    /// Each number has a 95 percent range for the differences between the rounds. If opurs and C
    /// were measured in two sessions, both ends of "times as fast" are wider by the largest
    /// difference of a control between the sessions. The range does not cover other machines, other
    /// audio, the position of the codec's state on the heap or a difference between the sessions
    /// that no control shows.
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
