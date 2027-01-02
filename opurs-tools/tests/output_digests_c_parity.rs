//! Compares the streams of `tests/output_digests.rs` with C at arch level 0.
//!
//! The digests in that test then hold for C, also where it runs without C.

// C has no scalar build for aarch64 with SIMD.
#![cfg(not(all(feature = "simd", target_arch = "aarch64")))]

#[path = "test_common/stream_parity.rs"]
mod stream_parity;
mod test_common;

#[cfg(feature = "qext")]
use opurs::Float;
use opurs_tools::parity::{Reference, set_arch_cap};
use stream_parity::{
    compare,
    streams::{self, Group, digest},
};
use test_common::arithmetic_tests;

fn check<A: Reference>(arithmetic: A, group: &Group) {
    set_arch_cap(0);
    let digests: Vec<_> = group
        .streams
        .iter()
        .map(|stream| {
            let calls = stream.run(arithmetic);
            compare(arithmetic, stream, &calls);
            digest(&calls)
        })
        .collect();
    // These features change some samples also without a model.
    if !cfg!(any(feature = "deep-plc", feature = "osce")) {
        assert_eq!(digests, group.digests);
    }
}

fn silk_streams_match_c<A: Reference>(arithmetic: A) {
    check(arithmetic, &streams::silk());
}

fn hybrid_streams_match_c<A: Reference>(arithmetic: A) {
    check(arithmetic, &streams::hybrid());
}

fn celt_streams_match_c<A: Reference>(arithmetic: A) {
    check(arithmetic, &streams::celt());
}

fn mode_changes_match_c<A: Reference>(arithmetic: A) {
    check(arithmetic, &streams::mode_changes());
}

fn applications_match_c<A: Reference>(arithmetic: A) {
    check(arithmetic, &streams::applications());
}

fn multichannel_streams_match_c<A: Reference>(arithmetic: A) {
    check(arithmetic, &streams::multichannel());
}

#[cfg(feature = "qext")]
#[test]
fn qext_streams_match_c() {
    check(Float, &streams::qext());
}

arithmetic_tests! {
    silk_streams_match_c,
    hybrid_streams_match_c,
    celt_streams_match_c,
    mode_changes_match_c,
    applications_match_c,
    multichannel_streams_match_c,
}
