//! Compares the library as users get it with C.
//!
//! The other harnesses build opurs with the feature `__internals`. Here `opurs-shipped` codes the same
//! streams without it, on the same machine, because the output of an encoder can depend on the CPU.

#[path = "test_common/stream_parity.rs"]
mod stream_parity;
#[allow(
    clippy::duplicate_mod,
    reason = "each of the two modules codes the streams with its own `codec`"
)]
#[path = "../../tests/test_common/streams.rs"]
mod streams;

use std::collections::BTreeSet;

use opurs::Float;
use opurs_shipped::{self as codec, Arithmetic, Encoder, Mode};
use opurs_tools::parity::Reference;
use stream_parity::{compare, streams as internal};
use streams::digest;

const MANIFEST: &str = include_str!("../../Cargo.toml");
const SHIPPED_MANIFEST: &str = include_str!("../shipped/Cargo.toml");

fn force_mode<A: Arithmetic>(_: &mut Encoder<A>, _: Mode) {
    unreachable!("the streams need only the public API");
}

/// Compares the streams of the shipped library and of opurs, both with the same arithmetic, with C.
fn compare_with_c<S: Arithmetic, A: Reference>(shipped_arithmetic: S, arithmetic: A) {
    let shipped = streams::public_api();
    let streams = internal::public_api();
    assert!(!shipped.is_empty());
    for (index, (stream, shipped)) in streams.iter().zip(shipped).enumerate() {
        let calls = stream.run(arithmetic);
        compare(arithmetic, stream, &calls);
        assert_eq!(
            digest(&shipped.run(shipped_arithmetic)),
            internal::digest(&calls),
            "stream {index}"
        );
    }
}

#[test]
fn shipped_streams_match_c() {
    compare_with_c(codec::Float, Float);
}

// On aarch64, `libopus-sys` builds C without the custom API here, so this compares only opurs.
#[test]
fn shipped_custom_stream_matches_internals() {
    assert_eq!(
        digest(&streams::run_custom(codec::Float)),
        internal::digest(&internal::run_custom(Float))
    );
}

/// Returns the lines of a manifest that change the library, except the private features.
fn library_lines(manifest: &str) -> BTreeSet<(String, String)> {
    let mut section = "";
    let mut lines = BTreeSet::new();
    for line in manifest.lines() {
        if line.starts_with('[') {
            section = line;
            continue;
        }
        let is_relevant = match section {
            "[package]" => line.starts_with("edition") || line.starts_with("rust-version"),
            "[features]" => !line.starts_with("__"),
            _ => section.ends_with("dependencies]") && !section.contains("dev-dependencies"),
        };
        if is_relevant && !line.is_empty() && !line.starts_with('#') {
            lines.insert((section.to_owned(), line.replace("../../", "")));
        }
    }
    lines
}

#[test]
fn shipped_manifest_matches_opurs() {
    let mut lines = SHIPPED_MANIFEST.lines();
    assert!(!lines.any(|line| line.starts_with("__")));
    assert_eq!(library_lines(SHIPPED_MANIFEST), library_lines(MANIFEST));
}
