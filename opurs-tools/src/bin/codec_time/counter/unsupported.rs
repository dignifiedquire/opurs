//! Systems without a known way to count cycles.

use super::{Count, CounterError};

pub(super) struct Counter;

impl Counter {
    pub(super) fn new() -> Result<Self, CounterError> {
        Err(CounterError::Unsupported)
    }

    pub(super) fn read(&mut self) -> Result<Reading, CounterError> {
        Err(CounterError::Unsupported)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Reading;

impl Reading {
    pub(super) fn since(self, _: Self) -> Result<Count, CounterError> {
        Err(CounterError::Unsupported)
    }
}
