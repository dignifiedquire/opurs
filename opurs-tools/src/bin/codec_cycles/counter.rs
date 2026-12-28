//! Counts the cycles and instructions of a run.

use std::io;

#[cfg(target_os = "linux")]
use self::linux::Counter;
#[cfg(target_os = "macos")]
use self::macos::Counter;
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
use self::unsupported::Counter;
use crate::Error;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod unsupported;

/// CPU cycles and instructions.
#[derive(Clone, Copy)]
pub(crate) struct Count {
    pub(crate) cycles: u64,
    pub(crate) instructions: u64,
}

#[derive(Debug, thiserror::Error)]
#[expect(dead_code, reason = "each system has only some of the errors")]
pub(crate) enum CounterError {
    #[error(
        "opening the counters of the CPU, which many virtual machines do not have, and which \
         /proc/sys/kernel/perf_event_paranoid above 2 forbids"
    )]
    Open(#[source] io::Error),
    #[error("reading the counters of the CPU")]
    Read(#[source] io::Error),
    #[error("too few instructions ran on performance cores")]
    EfficiencyCores,
    #[error("cycles can only be counted on Linux and macOS")]
    Unsupported,
}

/// Runs `pass` a number of times and returns what that took. With 0 it opens no counters.
pub(crate) fn count(
    passes: u32,
    pass: impl FnMut() -> Result<(), Error>,
) -> Result<Option<Count>, Error> {
    if passes == 0 {
        return Ok(None);
    }
    let mut counter = Counter::new()?;
    let start = counter.read()?;
    repeat(passes, pass)?;
    let count = counter.read()?.since(start)?;
    Ok(Some(count))
}

fn repeat(passes: u32, mut pass: impl FnMut() -> Result<(), Error>) -> Result<(), Error> {
    (0..passes).try_for_each(|_| pass())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_runs_every_pass() {
        for passes in [1, 60] {
            let mut done = 0;
            repeat(passes, || {
                done += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(done, passes);
        }
    }
}
