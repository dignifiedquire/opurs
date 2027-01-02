//! The kernels of CELT in fixed point, for 24-bit and 16-bit samples.
// Upstream C: `celt/arch.h`

pub(crate) mod bands;
pub(crate) mod comb_filter;
pub(crate) mod fft;
pub(crate) mod lpc;
pub(crate) mod math;
pub(crate) mod mdct;
pub(crate) mod pitch;
pub(crate) mod tables;
pub(crate) mod vq;

/// Selects 64-bit products of 32-bit numbers, as C does for this CPU.
// Upstream C: celt/arch.h:OPUS_FAST_INT64
pub const FAST_INT64: bool = cfg!(all(
    not(feature = "__fixed-point-32-bit"),
    any(
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_arch = "mips",
        target_arch = "mips32r6",
    ),
));

/// Fractional bits of a signal.
// Upstream C: celt/arch.h:SIG_SHIFT
pub const SIG_SHIFT: i32 = 12;
/// Fractional bits of a normalized coefficient.
// Upstream C: celt/arch.h:NORM_SHIFT
pub const NORM_SHIFT: i32 = 24;
/// Fractional bits of a log gain.
// Upstream C: celt/arch.h:DB_SHIFT
pub const DB_SHIFT: i32 = 24;
/// The limit of a signal, 12 dB above full scale.
// Upstream C: celt/arch.h:SIG_SAT
pub const SIG_SAT: i32 = 536_870_911;
// Upstream C: celt/arch.h:Q15ONE
pub const Q15ONE: i16 = 32767;
// Upstream C: celt/arch.h:Q31ONE
pub const Q31ONE: i32 = i32::MAX;
// Upstream C: celt/arch.h:EPSILON
pub const EPSILON: i32 = 1;
