//! Everything that stops the benchmark.

use std::{
    fmt::Write as _,
    io,
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
};

use thiserror::Error;

use crate::{
    build::SETUP,
    plan::{OPURS_FILE, ORDERS},
};

#[derive(Debug, Error)]
pub(crate) enum Error {
    #[error("{path}")]
    File { path: PathBuf, source: io::Error },
    #[error("starting {command}")]
    Start { command: String, source: io::Error },
    #[error("{command}: {status}")]
    Command { command: String, status: ExitStatus },
    #[error("there is no plan for {0}")]
    Target(String),
    #[error("{path} has the SHA-256 {actual}")]
    Checksum { path: PathBuf, actual: String },
    #[error("{0} has uncommitted changes")]
    Uncommitted(PathBuf),
    #[error("{path} is missing, `benchmark {step}` writes it")]
    Missing { path: PathBuf, step: &'static str },
    #[error(
        "{program} does not have the functions in the order of the file, only {ordered} of {all}"
    )]
    Order {
        program: PathBuf,
        ordered: usize,
        all: usize,
    },
    #[error("the file {file} has the columns `{columns}`, but needs `{expected}`: {}", write_again(.file))]
    Columns {
        file: String,
        columns: String,
        expected: &'static str,
    },
    #[error("{file}, line {line} is not a run: {text}: {}", write_again(.file))]
    Row {
        file: String,
        line: usize,
        text: String,
    },
    #[error("the file {file} has no line `# {key}`: {}", write_again(.file))]
    Header { file: String, key: String },
    #[error("the file {file} has more than one line `# {key}`: {}", write_again(.file))]
    RepeatedHeader { file: String, key: String },
    #[error("there is no build `{0}` to select")]
    NoBuild(String),
    #[error(
        "the setup changed since {file}.csv was measured, {key} is `{new}` and was `{old}`: {}",
        measure_again(.file)
    )]
    OtherSetup {
        file: String,
        key: String,
        old: String,
        new: String,
    },
    #[error(
        "the plan changed since {file}.csv was measured, {key} is `{new}` and was `{old}`: {}",
        measure_again(.file)
    )]
    OtherSource {
        file: String,
        key: String,
        old: String,
        new: String,
    },
    #[error(
        "{file}.csv and opurs.csv do not have the same {key}: {}",
        measure_older("c")
    )]
    OtherMachine { file: String, key: &'static str },
    #[error(
        "opurs codes other samples or packets than for {file}.csv, for example in `{case}`: {}",
        measure_older("c")
    )]
    OtherInput { file: String, case: String },
    #[error(
        "{file}.csv and opurs.csv have the same control, but another `{key}`: {}",
        measure_older("c")
    )]
    OtherControl { file: String, key: String },
    #[error(
        "the speed of the machine changed between {file}.csv and opurs.csv, {build}'s libopus \
         differs by {percent:.1} percent in `{case}`: {}",
        measure_older(&format!("c --only {file}"))
    )]
    Drift {
        file: String,
        build: String,
        case: String,
        percent: f64,
    },
    #[error(
        "{file}.csv, round {round}, {build}, {case}: {problem}: {}",
        measure_again(.file)
    )]
    Run {
        file: String,
        round: u32,
        build: String,
        case: String,
        problem: Problem,
    },
    #[error(
        "{file}.csv has {rounds} rounds, but only a multiple of 8 has each function order equally \
         often: run `benchmark measure {} --rounds {}`",
        selection(.file),
        (*.rounds).max(1).next_multiple_of(ORDERS)
    )]
    Rounds { file: String, rounds: u32 },
    #[error("{file}.csv has no round {round}")]
    NoRound { file: String, round: u32 },
    #[error("codec_cycles printed no `{0}`, or zero")]
    NoCount(&'static str),
    #[error("the document has no place for the table `{0}`")]
    MissingTable(String),
    #[error("the table `{0}` in the document has no end")]
    OpenTable(String),
    #[error("the document has a place for the table `{0}`, which the runs do not give")]
    UnknownTable(String),
    #[error("{path} has `{old}`, but the runs give `{new}`: run `benchmark report --write`")]
    Stale {
        path: PathBuf,
        old: String,
        new: String,
    },
}

impl Error {
    /// Adds `path` to an IO error.
    pub(crate) fn file(path: impl AsRef<Path>) -> impl FnOnce(io::Error) -> Self {
        let path = path.as_ref().to_owned();
        move |source| Self::File { path, source }
    }
}

/// Returns the arguments to select a file.
fn selection(file: &str) -> String {
    if file == OPURS_FILE {
        OPURS_FILE.to_owned()
    } else {
        format!("c --only {file}")
    }
}

/// Returns the advice to start a file again.
fn measure_again(file: &str) -> String {
    format!("run `benchmark measure {} --new`", selection(file))
}

/// Returns the advice to write a damaged file again, also for the description of the programs.
fn write_again(file: &str) -> String {
    if Path::new(SETUP).file_stem() == Some(file.as_ref()) {
        "run `benchmark build`".to_owned()
    } else {
        measure_again(file)
    }
}

/// Returns the advice to start the older one of opurs.csv and the selected files again.
fn measure_older(selection: &str) -> String {
    format!(
        "run `benchmark measure {selection} --new`, or `benchmark measure opurs --new` if \
         opurs.csv is older"
    )
}

/// What is wrong with the rows of a run.
#[derive(Clone, Copy, Debug, Error, PartialEq)]
pub(crate) enum Problem {
    #[error("the plan has this run, but the file does not")]
    Missing,
    #[error("there is more than one row")]
    Repeated,
    #[error("the plan does not have this run any more")]
    Unplanned,
    #[error("the output differs from that of an earlier round")]
    ChangedOutput,
    #[error("the input differs from that of an earlier round")]
    ChangedInput,
}

/// Runs a command and returns what it prints.
///
/// # Errors
///
/// If the command cannot start or fails.
pub(crate) fn run(command: &mut Command) -> Result<String, Error> {
    let output = command.stderr(Stdio::inherit()).output();
    let mut line = command.get_program().to_string_lossy().into_owned();
    for argument in command.get_args() {
        // A write to a string cannot fail.
        let _ = write!(line, " {}", argument.to_string_lossy());
    }
    match output {
        Ok(output) if output.status.success() => {
            Ok(String::from_utf8_lossy(&output.stdout).into_owned())
        }
        Ok(output) => Err(Error::Command {
            command: line,
            status: output.status,
        }),
        Err(source) => Err(Error::Start {
            command: line,
            source,
        }),
    }
}
