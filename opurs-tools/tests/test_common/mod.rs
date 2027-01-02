//! Test helpers for the C parity tests.

#![allow(
    dead_code,
    unused_imports,
    unused_macros,
    reason = "each test is a crate of its own and uses a part of these helpers"
)]

#[cfg(feature = "hot-functions")]
pub(crate) mod analysis;
#[cfg(feature = "hot-functions")]
pub(crate) mod fields;
#[path = "../../../tests/test_common/mod.rs"]
mod opurs_common;
pub(crate) mod signal;
#[cfg(feature = "hot-functions")]
pub(crate) mod silk;
pub(crate) mod sound;

#[cfg(feature = "qext")]
use std::iter;

#[cfg(any(feature = "deep-plc", feature = "osce"))]
use opurs::internals::{WeightArray, parse_weights, write_weights};
pub(crate) use opurs_common::TestRng;
use opurs_tools::parity::EncoderControl;
#[cfg(feature = "qext")]
use rand_core::Rng;

/// Runs each test for every arithmetic.
///
/// A test takes the arithmetic as its only argument, and compares opurs with the build of C that
/// uses the same one.
macro_rules! arithmetic_tests {
    ($($test:ident),+ $(,)?) => {
        mod float {
            $(
                #[test]
                fn $test() {
                    super::$test(opurs::Float);
                }
            )+
        }
    };
}
pub(crate) use arithmetic_tests;

/// Control values on both sides of the edges of each range an upstream control accepts.
pub(crate) const CONTROL_PROBES: &[i32] = &[
    i32::MIN,
    -1001,
    -1000,
    -999,
    -2,
    -1,
    0,
    1,
    2,
    3,
    7,
    8,
    10,
    11,
    24,
    25,
    100,
    101,
    104,
    105,
    255,
    256,
    500,
    501,
    999,
    1000,
    1002,
    1003,
    1100,
    1101,
    1105,
    1106,
    2048,
    2051,
    2052,
    3001,
    3002,
    3003,
    4999,
    5000,
    5001,
    5009,
    5010,
    i32::MAX,
];

/// Returns every encoder control, each set to `value`.
pub(crate) fn encoder_controls(value: i32) -> Vec<EncoderControl> {
    vec![
        EncoderControl::Application(value),
        EncoderControl::Bitrate(value),
        EncoderControl::Complexity(value),
        EncoderControl::Signal(value),
        EncoderControl::Bandwidth(value),
        EncoderControl::MaxBandwidth(value),
        EncoderControl::Vbr(value),
        EncoderControl::VbrConstraint(value),
        EncoderControl::ForceChannels(value),
        EncoderControl::InbandFec(value),
        EncoderControl::PacketLossPerc(value),
        EncoderControl::Dtx(value),
        EncoderControl::LsbDepth(value),
        EncoderControl::ExpertFrameDuration(value),
        EncoderControl::PredictionDisabled(value),
        EncoderControl::PhaseInversionDisabled(value),
        EncoderControl::ForceMode(value),
        #[cfg(feature = "dred")]
        EncoderControl::DredDuration(value),
        #[cfg(feature = "qext")]
        EncoderControl::Qext(value),
    ]
}

/// Returns a stereo CELT packet of 20 ms with a QEXT payload of `payload_len` bytes.
#[cfg(feature = "qext")]
pub(crate) fn qext_packet(payload_len: usize) -> Vec<u8> {
    const QEXT_EXTENSION_ID: u8 = 124;
    let mut rng = TestRng::from_iseed(1);
    let mut random_bytes = |len| {
        iter::repeat_with(|| rng.next_u32() as u8)
            .take(len)
            .collect::<Vec<_>>()
    };
    let padding = payload_len + 1;
    let mut packet = vec![31 << 3 | 1 << 2 | 3, 0x41];
    packet.extend(iter::repeat_n(255, padding / 254));
    packet.push((padding % 254) as u8);
    packet.extend(random_bytes(400));
    packet.push(QEXT_EXTENSION_ID << 1);
    packet.extend(random_bytes(payload_len));
    packet
}

/// Returns the weights of the C library.
#[cfg(any(feature = "deep-plc", feature = "osce"))]
#[allow(unsafe_code, reason = "calls the C reference library")]
pub(crate) fn read_c_weights() -> Vec<WeightArray> {
    // SAFETY: the size function takes no arguments, and the write function fills exactly that many
    // bytes, the length of `blob`.
    let blob = unsafe {
        let mut blob = vec![0u8; libopus_sys::opus_dnn_weights_blob_size() as usize];
        libopus_sys::opus_dnn_write_weights_blob(blob.as_mut_ptr());
        blob
    };
    parse_weights(&blob).expect("C's own blob")
}

/// Returns a blob with C's weights except those of the layers that start with `prefix`.
#[cfg(any(feature = "deep-plc", feature = "osce"))]
pub(crate) fn blob_without(prefix: &str) -> Vec<u8> {
    let mut arrays = read_c_weights();
    let all = arrays.len();
    arrays.retain(|array| !array.name.starts_with(prefix));
    assert_ne!(arrays.len(), all);
    write_weights(&arrays)
}
