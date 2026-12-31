//! Compares the library as users get it with C.
//!
//! The other harnesses build opurs with the feature `__internals`. Here `opurs-shipped` codes the same
//! streams without it, on the same machine, because the output of an encoder can depend on the CPU.

// `opurs-shipped` has the default features.
#![cfg(all(
    feature = "simd",
    feature = "std",
    not(any(feature = "qext", feature = "deep-plc", feature = "osce")),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

#[path = "test_common/stream_parity.rs"]
mod stream_parity;
#[allow(
    clippy::duplicate_mod,
    reason = "each of the two modules codes the streams with its own `codec`"
)]
#[path = "../../tests/test_common/streams.rs"]
mod streams;

use opurs_shipped::{self as codec, Encoder, Mode};
use stream_parity::{compare, streams as internal};
use streams::digest;

const MANIFEST: &str = include_str!("../../Cargo.toml");
const SHIPPED_MANIFEST: &str = include_str!("../shipped/Cargo.toml");

fn force_mode(_: &mut Encoder, _: Mode) {
    unreachable!("the streams need only the public API");
}

#[test]
fn shipped_streams_match_c() {
    let shipped = streams::public_api();
    let streams = internal::public_api();
    assert!(!shipped.is_empty());
    for (index, (stream, shipped)) in streams.iter().zip(shipped).enumerate() {
        let calls = stream.run();
        compare(stream, &calls);
        assert_eq!(
            digest(&shipped.run()),
            internal::digest(&calls),
            "stream {index}"
        );
    }
}

// On aarch64, `libopus-sys` builds C without the custom API here, so this compares only opurs.
#[test]
fn shipped_custom_stream_matches_internals() {
    assert_eq!(
        digest(&streams::run_custom()),
        internal::digest(&internal::run_custom())
    );
}

#[test]
fn shipped_manifest_matches_opurs() {
    let (_, shipped) = SHIPPED_MANIFEST.split_once("[features]").unwrap();
    assert!(!shipped.contains("__internals"));
    let package = SHIPPED_MANIFEST
        .lines()
        .filter(|line| line.starts_with("edition") || line.starts_with("rust-version"));
    for line in package.chain(shipped.lines()) {
        assert!(
            MANIFEST.lines().any(|other| other == line),
            "not in Cargo.toml of opurs: {line}"
        );
    }
}
