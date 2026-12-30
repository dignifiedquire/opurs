//! The performance events of Linux.

use std::{
    ffi::{c_int, c_ulong},
    fs::File,
    io::{self, Read as _},
    os::fd::{AsRawFd as _, FromRawFd as _},
};

use super::{Count, CounterError};

const CPU_CYCLES: u64 = 0;
const INSTRUCTIONS: u64 = 1;

/// The user cycles and instructions of the calling thread.
pub(super) struct Counter {
    cycles: File,
    /// Counts for as long as it is open. A read of `cycles` returns both.
    _instructions: File,
}

impl Counter {
    pub(super) fn new() -> Result<Self, CounterError> {
        let cycles = open_event(CPU_CYCLES, None)?;
        let _instructions = open_event(INSTRUCTIONS, Some(&cycles))?;
        Ok(Self {
            cycles,
            _instructions,
        })
    }

    pub(super) fn read(&mut self) -> Result<Reading, CounterError> {
        let mut words = [[0; 8]; 3];
        self.cycles
            .read_exact(words.as_flattened_mut())
            .map_err(CounterError::Read)?;
        let [_, cycles, instructions] = words.map(u64::from_ne_bytes);
        Ok(Reading(Count {
            cycles,
            instructions,
        }))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Reading(Count);

impl Reading {
    pub(super) fn since(self, start: Self) -> Result<Count, CounterError> {
        Ok(Count {
            cycles: self.0.cycles - start.0.cycles,
            instructions: self.0.instructions - start.0.instructions,
        })
    }
}

/// `struct perf_event_attr` of `linux/perf_event.h` in its first version.
#[repr(C)]
struct EventAttributes {
    kind: u32,
    size: u32,
    config: u64,
    sample_period: u64,
    sample_kind: u64,
    read_format: u64,
    flags: u64,
    wakeup_events: u32,
    breakpoint_kind: u32,
    breakpoint_address: u64,
}

/// Opens a counter for a hardware event. It joins the group of `leader`, or starts a group that
/// always has the CPU's counters.
#[allow(
    trivial_numeric_casts,
    reason = "a system call returns an i64 or an i32, depending on the target"
)]
fn open_event(event: u64, leader: Option<&File>) -> Result<File, CounterError> {
    const PERF_TYPE_HARDWARE: u32 = 0;
    const PERF_FORMAT_GROUP: u64 = 1 << 3;
    const PINNED: u64 = 1 << 2;
    const EXCLUDE_KERNEL: u64 = 1 << 5;
    const EXCLUDE_HYPERVISOR: u64 = 1 << 6;
    const THIS_THREAD: c_int = 0;
    const ANY_CPU: c_int = -1;
    const NO_FLAGS: c_ulong = 0;
    let pinned = if leader.is_none() { PINNED } else { 0 };
    let group = leader.map_or(-1, File::as_raw_fd);
    let attributes = EventAttributes {
        kind: PERF_TYPE_HARDWARE,
        size: size_of::<EventAttributes>() as u32,
        config: event,
        sample_period: 0,
        sample_kind: 0,
        read_format: PERF_FORMAT_GROUP,
        flags: pinned | EXCLUDE_KERNEL | EXCLUDE_HYPERVISOR,
        wakeup_events: 0,
        breakpoint_kind: 0,
        breakpoint_address: 0,
    };
    // SAFETY: the kernel reads `size` bytes from `attributes`. The struct has that size and lives
    // until the call returns. The other arguments are integers, and the call writes no memory.
    let fd = unsafe {
        libc::syscall(
            libc::SYS_perf_event_open,
            &raw const attributes,
            THIS_THREAD,
            ANY_CPU,
            group,
            NO_FLAGS,
        )
    };
    if fd < 0 {
        return Err(CounterError::Open(io::Error::last_os_error()));
    }
    // SAFETY: the call above returned `fd` as a new file descriptor, and nothing else has it.
    Ok(unsafe { File::from_raw_fd(fd as c_int) })
}
