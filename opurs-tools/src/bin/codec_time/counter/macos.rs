//! The resource usage of a process on macOS.

use std::{ffi::c_int, io};

use super::{Count, CounterError};

/// The cycles and instructions of this process, with those of the kernel on its behalf.
pub(super) struct Counter;

impl Counter {
    #[expect(clippy::unnecessary_wraps, reason = "other systems open counters here")]
    pub(super) fn new() -> Result<Self, CounterError> {
        Ok(Self)
    }

    pub(super) fn read(&mut self) -> Result<Reading, CounterError> {
        const RUSAGE_INFO_V6: c_int = 6;
        // `struct rusage_info_v6` of `sys/resource.h`: a UUID of 16 bytes and 56 fields of 8 bytes.
        let mut info = [0u64; 58];
        // SAFETY: `getpid` has no preconditions. With this flavor the kernel writes a
        // `rusage_info_v6`, and `info` has its size and alignment.
        let result = unsafe {
            libc::proc_pid_rusage(libc::getpid(), RUSAGE_INFO_V6, (&raw mut info).cast())
        };
        if result != 0 {
            return Err(CounterError::Read(io::Error::last_os_error()));
        }
        Ok(Reading {
            instructions: info[31],
            performance_instructions: info[40],
            performance_cycles: info[41],
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Reading {
    instructions: u64,
    performance_instructions: u64,
    performance_cycles: u64,
}

impl Reading {
    /// Returns the cycles of all instructions at the speed of the performance cores.
    ///
    /// # Errors
    ///
    /// If more than 1 percent of the instructions ran on efficiency cores.
    pub(super) fn since(self, start: Self) -> Result<Count, CounterError> {
        let instructions = self.instructions - start.instructions;
        let performance = self.performance_instructions - start.performance_instructions;
        if performance == 0 || performance < instructions - instructions / 100 {
            return Err(CounterError::EfficiencyCores);
        }
        let cycles = (self.performance_cycles - start.performance_cycles) as f64;
        let cycles = cycles / performance as f64 * instructions as f64;
        Ok(Count {
            cycles: cycles.round() as u64,
            instructions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(performance_instructions: u64) -> Result<Count, CounterError> {
        let start = Reading {
            instructions: 5000,
            performance_instructions: 1000,
            performance_cycles: 1000,
        };
        let end = Reading {
            instructions: 5000 + 10_000,
            performance_instructions: 1000 + performance_instructions,
            performance_cycles: 1000 + performance_instructions / 4,
        };
        end.since(start)
    }

    #[test]
    fn since_rejects_more_than_one_percent_on_efficiency_cores() {
        assert_eq!(count(9900).unwrap().cycles, 2500);
        assert!(matches!(count(9899), Err(CounterError::EfficiencyCores)));
        assert!(matches!(count(0), Err(CounterError::EfficiencyCores)));
    }
}
