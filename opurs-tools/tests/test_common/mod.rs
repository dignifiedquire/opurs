//! Test helpers for the C parity tests.

#![allow(
    dead_code,
    unused_imports,
    reason = "each test is a crate of its own and uses a part of these helpers"
)]

#[path = "../../../tests/test_common/mod.rs"]
mod opurs_common;
pub(crate) mod signal;

pub(crate) use opurs_common::TestRng;
use opurs_tools::parity::EncoderControl;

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
