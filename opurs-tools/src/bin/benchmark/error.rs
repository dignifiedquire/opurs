//! Everything that stops the benchmark.

use std::{
    fmt::Write as _,
    io,
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
};

use thiserror::Error;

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
    #[error("{file}, line {line} is not a run: {text}")]
    Row {
        file: String,
        line: usize,
        text: String,
    },
    #[error("{file}.csv has no line `# {key}`")]
    Header { file: String, key: &'static str },
    #[error("there is no build `{0}` to select")]
    NoBuild(String),
    #[error("{key} is `{new}`, but {file}.csv has `{old}`, `--new` starts the file again")]
    OtherSetup {
        file: String,
        key: String,
        old: String,
        new: String,
    },
    #[error("{key} is `{new}` in the plan, but {file}.csv has `{old}`")]
    OtherSource {
        file: String,
        key: &'static str,
        old: String,
        new: String,
    },
    #[error("{file}.csv and opurs.csv do not have the same {key}")]
    OtherMachine { file: String, key: &'static str },
    #[error(
        "{file}.csv has other input than opurs.csv in `{case}`, `benchmark measure c` measures \
         such cases again"
    )]
    OtherInput { file: String, case: String },
    #[error(
        "C in {file}.csv and opurs.csv differs by {percent:.1} percent in the control `{case}`, so \
         the machine or a compiler changed: measure the older file again with `--new`"
    )]
    Drift {
        file: String,
        case: String,
        percent: f64,
    },
    #[error("{file}.csv, round {round}, {build}, {case}: {problem}")]
    Run {
        file: String,
        round: u32,
        build: String,
        case: String,
        problem: Problem,
    },
    #[error(
        "{file}.csv has {rounds} rounds, but only a multiple of 8 has each function order equally \
         often"
    )]
    Rounds { file: String, rounds: u32 },
    #[error("{file}.csv has no round {round}")]
    NoRound { file: String, round: u32 },
    #[error("codec_cycles printed no `{0}`")]
    NoCount(&'static str),
    #[error("the document has no place for the table `{0}`")]
    MissingTable(String),
    #[error("the table `{0}` in the document has no end")]
    OpenTable(String),
    #[error("the document has a place for the table `{0}`, which the runs do not give")]
    UnknownTable(String),
    #[error("the document has `{old}`, but the runs give `{new}`")]
    Stale { old: String, new: String },
}

impl Error {
    /// Adds `path` to an IO error.
    pub(crate) fn file(path: impl AsRef<Path>) -> impl FnOnce(io::Error) -> Self {
        let path = path.as_ref().to_owned();
        move |source| Self::File { path, source }
    }
}

/// What is wrong with the rows of a run.
#[derive(Clone, Copy, Debug, Error, PartialEq)]
pub(crate) enum Problem {
    #[error("the row is missing")]
    Missing,
    #[error("there is more than one row")]
    Repeated,
    #[error("the plan has no such run")]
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
