//! Upstream DRED random parse/process port.
//!
//! Upstream C: `tests/test_opus_dred.c:test_random_dred`

#![cfg(all(feature = "dred", feature = "builtin-weights"))]

mod test_common;

use std::env;

use opurs::{
    SampleRate,
    dred::{Dred, DredDecoder, Processing},
};
use rand_core::Rng;
use test_common::TestRng;

const DEFAULT_ITERS: usize = 20_000;
const MAX_EXTENSION_SIZE: usize = 200;

fn iterations_from_env() -> usize {
    env::var("OPURS_DRED_RANDOM_ITERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_ITERS)
}

/// Upstream C: tests/test_opus_dred.c:test_random_dred
#[test]
fn dred_random_parse_process() {
    let mut rng = TestRng::from_iseed(0x1357_9BDF);
    let iters = iterations_from_env();

    let dred_dec = DredDecoder::new().expect("DredDecoder::new failed");
    let mut dred = Dred::new();

    for _ in 0..iters {
        let len = (rng.next_u32() as usize) % (MAX_EXTENSION_SIZE + 1);
        let mut payload = vec![0u8; len];
        for b in &mut payload {
            *b = (rng.next_u32() & 0xFF) as u8;
        }

        let processing = if (rng.next_u32() & 1) != 0 {
            Processing::Deferred
        } else {
            Processing::Now
        };
        let res1 = dred_dec.parse(&payload, 48_000, SampleRate::Hz48000, processing, &mut dred);

        if let Ok(span) = res1
            && span.available > 0
        {
            let res2 = dred_dec.process(&mut dred);
            assert_eq!(res2, Ok(()), "process should succeed if parse succeeds");
            assert!(span.available >= span.end, "end before beginning");
        }
    }
}
