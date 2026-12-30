//! Compares the streams of `tests/output_digests.rs` with C at arch level 0.
//!
//! The digests in that test then hold for C, also where it runs without C.

// C has no scalar build for aarch64 with SIMD.
#![cfg(not(all(feature = "simd", target_arch = "aarch64")))]

#[path = "test_common/stream_parity.rs"]
mod stream_parity;

use opurs_tools::parity::set_arch_cap;
use stream_parity::{
    compare,
    streams::{self, Group, digest},
};

fn check(group: &Group) {
    set_arch_cap(0);
    let digests: Vec<_> = group
        .streams
        .iter()
        .map(|stream| {
            let calls = stream.run();
            compare(stream, &calls);
            digest(&calls)
        })
        .collect();
    // These features change some samples also without a model.
    if !cfg!(any(feature = "deep-plc", feature = "osce")) {
        assert_eq!(digests, group.digests);
    }
}

#[test]
fn silk_streams_match_c() {
    check(&streams::silk());
}

#[test]
fn hybrid_streams_match_c() {
    check(&streams::hybrid());
}

#[test]
fn celt_streams_match_c() {
    check(&streams::celt());
}

#[test]
fn mode_changes_match_c() {
    check(&streams::mode_changes());
}

#[test]
fn applications_match_c() {
    check(&streams::applications());
}

#[test]
fn multichannel_streams_match_c() {
    check(&streams::multichannel());
}

#[cfg(feature = "qext")]
#[test]
fn qext_streams_match_c() {
    check(&streams::qext());
}
