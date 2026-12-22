#![allow(dead_code, unused_imports)]
//! Shared test infrastructure for opurs tests.
//!
//! Replaces the C `test_opus_common.h` with idiomatic Rust equivalents.
//! Provides deterministic RNG, seed management, and De Bruijn sequences.
//!
//! The `#![allow(dead_code, unused_imports)]` is needed because Rust compiles
//! each integration test as a separate binary, so items used by only a subset
//! of tests appear unused in the others.

mod rng;

use opurs::Error;
pub use rng::TestRng;

// ---------------------------------------------------------------------------
// seed management
// ---------------------------------------------------------------------------

/// Get test seed from `TEST_SEED` environment variable, or generate a random
/// one and print it for reproducibility.
pub fn get_test_seed() -> u32 {
    if let Ok(val) = std::env::var("TEST_SEED") {
        let seed: u32 = val.parse().expect("TEST_SEED must be a valid u32");
        eprintln!("Using TEST_SEED={seed}");
        seed
    } else {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        eprintln!("Random seed: {seed} (set TEST_SEED={seed} to reproduce)");
        seed
    }
}

// ---------------------------------------------------------------------------
// De Bruijn sequence generator
// ---------------------------------------------------------------------------

/// Generate a De Bruijn sequence B(k, 2) of length k^2 into `output`.
///
/// Matches upstream `debruijn2()` from `test_opus_common.h`.
pub fn debruijn2(k: i32, output: &mut [u8]) {
    assert!(output.len() >= (k * k) as usize);
    let mut t = vec![0u8; (k * 2) as usize];
    let mut pos = (k * k) as usize;
    debruijn2_impl(&mut t, &mut pos, output, k, 1, 1);
}

fn debruijn2_impl(t: &mut [u8], pos: &mut usize, output: &mut [u8], k: i32, x: i32, y: i32) {
    if x > 2 {
        if y < 3 {
            for i in 0..y {
                *pos -= 1;
                output[*pos] = t[(i + 1) as usize];
            }
        }
    } else {
        t[x as usize] = t[(x - y) as usize];
        debruijn2_impl(t, pos, output, k, x + 1, y);
        let start = t[(x - y) as usize] as i32 + 1;
        for i in start..k {
            t[x as usize] = i as u8;
            debruijn2_impl(t, pos, output, k, x + 1, x);
        }
    }
}

/// Returns the upstream status code of `error`, as upstream's tests compare codes.
pub fn error_code(error: Error) -> i32 {
    error as i32
}

/// Converts an upstream test's integer to a `u8` value type, panicking on a value upstream rejects.
pub fn narrow<T: TryFrom<u8, Error = Error>>(value: i32) -> T {
    let value = u8::try_from(value).expect("value should fit a u8");
    T::try_from(value).expect("value should be in the accepted range")
}
