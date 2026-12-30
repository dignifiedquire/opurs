//! Shared test infrastructure for opurs tests.
//!
//! Replaces the C `test_opus_common.h` with idiomatic Rust equivalents.
//! Provides deterministic RNG, seed management, and De Bruijn sequences.

#![allow(
    dead_code,
    unused_imports,
    reason = "each test is a crate of its own and uses a part of these helpers"
)]

mod rng;

use std::{
    env,
    time::{SystemTime, UNIX_EPOCH},
};

use opurs::{Decoder, Error, Input};
pub(crate) use rng::TestRng;

// ---------------------------------------------------------------------------
// seed management
// ---------------------------------------------------------------------------

/// Get test seed from `TEST_SEED` environment variable, or generate a random
/// one and print it for reproducibility.
pub(crate) fn get_test_seed() -> u32 {
    if let Ok(val) = env::var("TEST_SEED") {
        let seed: u32 = val.parse().expect("TEST_SEED must be a valid u32");
        eprintln!("Using TEST_SEED={seed}");
        seed
    } else if cfg!(all(target_family = "wasm", target_os = "unknown")) {
        // This target has no clock.
        1
    } else {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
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
pub(crate) fn debruijn2(k: i32, output: &mut [u8]) {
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
        let start = i32::from(t[(x - y) as usize]) + 1;
        for i in start..k {
            t[x as usize] = i as u8;
            debruijn2_impl(t, pos, output, k, x + 1, x);
        }
    }
}

/// Returns the upstream status code of `error`, as upstream's tests compare codes.
pub(crate) fn error_code(error: Error) -> i32 {
    error as i32
}

/// Decodes `data` as upstream's tests call `opus_decode`, where an empty `data` is a lost packet.
///
/// The output holds at most `frame_size` samples per channel, and no more than fit `pcm`, since
/// upstream's tests pass a `frame_size` larger than the space left when the packet is shorter.
pub(crate) fn opus_decode(
    dec: &mut Decoder,
    data: &[u8],
    pcm: &mut [i16],
    frame_size: i32,
    decode_fec: i32,
) -> Result<usize, Error> {
    let input = match (decode_fec, data.is_empty()) {
        (_, true) => Input::Lost,
        (0, _) => Input::Packet(data),
        _ => Input::Fec(data),
    };
    let channels = dec.channels() as usize;
    let len =
        (usize::try_from(frame_size).unwrap_or(0) * channels).min(pcm.len() / channels * channels);
    dec.decode(input, &mut pcm[..len])
}

/// Converts an upstream test's integer to a `u8` value type, panicking on a value upstream rejects.
pub(crate) fn narrow<T: TryFrom<u8, Error = Error>>(value: i32) -> T {
    let value = u8::try_from(value).expect("value should fit a u8");
    T::try_from(value).expect("value should be in the accepted range")
}
