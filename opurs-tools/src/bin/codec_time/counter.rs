//! Measures the time, cycles and instructions of a run.

use std::{
    io,
    time::{Duration, Instant},
};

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

/// What a number of passes took.
#[derive(Clone, Copy)]
pub(crate) struct Cost {
    /// The wall-clock time.
    pub(crate) time: Duration,
    pub(crate) count: Count,
}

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
    #[error("more than 1 percent of the instructions ran on efficiency cores")]
    EfficiencyCores,
    #[error("cycles can only be counted on Linux and macOS")]
    Unsupported,
}

/// Runs `pass` a number of times and returns what that took. With 0 it opens no counters.
pub(crate) fn measure(
    passes: u32,
    pass: impl FnMut() -> Result<(), Error>,
) -> Result<Option<Cost>, Error> {
    if passes == 0 {
        return Ok(None);
    }
    let mut counter = Counter::new()?;
    let start = counter.read()?;
    let time = time(passes, pass)?;
    let count = counter.read()?.since(start)?;
    Ok(Some(Cost { time, count }))
}

/// Runs `pass` a number of times and returns the wall-clock time of all passes.
fn time(passes: u32, mut pass: impl FnMut() -> Result<(), Error>) -> Result<Duration, Error> {
    let start = Instant::now();
    (0..passes).try_for_each(|_| pass())?;
    Ok(start.elapsed())
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    #[test]
    fn time_covers_every_pass() {
        let pause = Duration::from_millis(1);
        for passes in [1, 60] {
            let mut done = 0;
            let time = time(passes, || {
                done += 1;
                thread::sleep(pause);
                Ok(())
            })
            .unwrap();
            assert_eq!(done, passes);
            assert!(time >= pause * passes, "{time:?}");
        }
    }
}
