//! Upstream's test random number generator.

#![allow(dead_code, reason = "each user of this module needs a part of it")]

use rand_core::{Infallible, Rng, TryRng, utils};

/// A Marsaglia multiply-with-carry generator matching upstream's `fast_rand()`.
///
/// Upstream C: tests/test_opus_common.h:fast_rand
pub(crate) struct TestRng {
    rz: u32,
    rw: u32,
}

impl TestRng {
    /// Creates a generator with `Rz = seed` and `Rw = 0`.
    pub(crate) fn new(seed: u32) -> Self {
        Self { rz: seed, rw: 0 }
    }

    /// Creates a generator seeded as upstream's tests seed it, with `Rz = Rw = iseed`.
    pub(crate) fn from_iseed(iseed: u32) -> Self {
        Self {
            rz: iseed,
            rw: iseed,
        }
    }

    /// Returns the next value reinterpreted as an `i32`.
    pub(crate) fn next_i32(&mut self) -> i32 {
        self.next_u32() as i32
    }

    /// Returns the next value scaled to `[-1, 1]`.
    pub(crate) fn next_f32(&mut self) -> f32 {
        let unit = self.next_u32() as f32 / u32::MAX as f32;
        2.0 * unit - 1.0
    }
}

impl TryRng for TestRng {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Infallible> {
        self.rz = 36969u32
            .wrapping_mul(self.rz & 65535)
            .wrapping_add(self.rz >> 16);
        self.rw = 18000u32
            .wrapping_mul(self.rw & 65535)
            .wrapping_add(self.rw >> 16);
        Ok((self.rz << 16).wrapping_add(self.rw))
    }

    fn try_next_u64(&mut self) -> Result<u64, Infallible> {
        utils::next_u64_via_u32(self)
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
        utils::fill_bytes_via_next_word(dst, || self.try_next_u32())
    }
}
