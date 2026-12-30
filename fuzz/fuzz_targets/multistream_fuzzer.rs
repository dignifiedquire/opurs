//! Compares opurs with C encoding and decoding multistream packets, also with surround layouts.
//!
//! `opurs_fuzz::run_streams` describes the input. `scripts/make_fuzz_seeds.py` writes seeds in this
//! format.
#![no_main]

use libfuzzer_sys::fuzz_target;
use opurs_fuzz::{StreamKind, run_streams};

fuzz_target!(|data: &[u8]| run_streams(data, StreamKind::Multistream));
