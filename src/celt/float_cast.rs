//! Conversions between floating-point samples and integers.
// Upstream C: `celt/float_cast.h`

use crate::{arch::Arch, float};

/// Ratio of the 16-bit range used internally to the range of -1 to 1 used by the API.
// Upstream C: celt/arch.h:CELT_SIG_SCALE
pub(crate) const SIG_SCALE: f32 = 32768.0f32;

/// Converts a sample to 16 bits, rounds ties to even, and saturates.
///
/// NaN becomes -32768.
// Upstream C: celt/float_cast.h:FLOAT2INT16
#[inline]
#[must_use]
pub fn float2int16(x: f32) -> i16 {
    let x = x * SIG_SCALE;
    let x = x.max(-32768.0);
    let x = x.min(32767.0);
    // The sum lies between 2^23 and 2^24, where the step of `f32` is 1, so it rounds ties to even.
    // The low 16 bits of 1.5 * 2^23 are 0, so those of the sum are the sample.
    (x + 12_582_912.0).to_bits() as i16
}

/// Converts a sample to 24 bits, rounds ties to even, and limits it to twice full scale.
///
/// NaN becomes -16777216.
// Upstream C: celt/float_cast.h:FLOAT2INT24
#[inline]
#[must_use]
pub(crate) fn float2int24(x: f32) -> i32 {
    let x = x * (SIG_SCALE * 256.0);
    let x = x.max(-16_777_216.0);
    let x = x.min(16_777_216.0);
    float2int(x)
}

/// Converts the first `cnt` samples of `input` to 16 bits.
///
/// NEON rounds ties away from zero in whole blocks of 16 samples, as C's kernel does. Every other
/// tier rounds them to even.
// Upstream C: celt/mathops.h:celt_float2int16
#[inline]
pub fn float2int16_slice(input: &[f32], output: &mut [i16], cnt: usize, arch: Arch) {
    let (input, output) = (&input[..cnt], &mut output[..cnt]);
    #[cfg(feature = "simd")]
    super::simd::float2int16_slice(input, output, arch);
    #[cfg(not(feature = "simd"))]
    {
        let _ = arch;
        float2int16_slice_scalar(input, output);
    }
}

/// Converts every sample of `input` with [`float2int16`].
// Upstream C: celt/mathops.c:celt_float2int16_c
#[inline]
pub(crate) fn float2int16_slice_scalar(input: &[f32], output: &mut [i16]) {
    for (y, &x) in output.iter_mut().zip(input) {
        *y = float2int16(x);
    }
}

/// Converts `x` to an integer as C's `(int)x` does on the target.
///
/// x86 gives `i32::MIN` for NaN and values out of range. Other targets
/// saturate, with NaN as 0.
#[cfg(feature = "deep-plc")]
#[inline]
#[must_use]
pub(crate) fn double_to_int(x: f64) -> i32 {
    if cfg!(any(target_arch = "x86", target_arch = "x86_64"))
        && (x.is_nan() || x >= 2_147_483_648.0 || x <= -2_147_483_649.0)
    {
        i32::MIN
    } else {
        x as i32
    }
}

/// Rounds down to an integer, and saturates.
///
/// NaN becomes 0.
#[inline]
#[must_use]
pub(crate) fn floor_to_int(x: f32) -> i32 {
    // Without SSE4.1, x86 has no instruction for `floor`, and a call takes longer than this.
    if cfg!(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse",
        not(target_feature = "sse4.1")
    )) {
        let nearest = float2int(x);
        if nearest == i32::MIN {
            // `x` is NaN, out of range or `i32::MIN`.
            return x as i32;
        }
        nearest - i32::from(nearest as f32 > x)
    } else {
        float::floorf(x) as i32
    }
}

/// Rounds to the nearest integer, with ties to even.
///
/// x86 gives `i32::MIN` for NaN and values out of range. Other targets
/// saturate, with NaN as 0.
// Upstream C: celt/float_cast.h:float2int
#[inline]
#[must_use]
pub(crate) fn float2int(x: f32) -> i32 {
    float2int_impl(x)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse"))]
#[inline]
#[allow(unsafe_code, reason = "calls SSE intrinsics")]
fn float2int_impl(x: f32) -> i32 {
    // SAFETY: this function is compiled only where SSE is enabled, and both intrinsics only work
    // on register values.
    unsafe {
        use core::arch::x86_64::{_mm_cvtss_si32, _mm_set_ss};
        _mm_cvtss_si32(_mm_set_ss(x))
    }
}

#[cfg(all(target_arch = "x86", target_feature = "sse"))]
#[inline]
#[allow(unsafe_code, reason = "calls SSE intrinsics")]
fn float2int_impl(x: f32) -> i32 {
    // SAFETY: this function is compiled only where SSE is enabled, and both intrinsics only work
    // on register values.
    unsafe {
        use core::arch::x86::{_mm_cvtss_si32, _mm_set_ss};
        _mm_cvtss_si32(_mm_set_ss(x))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[allow(unsafe_code, reason = "calls NEON intrinsics")]
fn float2int_impl(x: f32) -> i32 {
    // SAFETY: this function is compiled only where NEON is enabled, and the intrinsic only works on
    // register values.
    unsafe {
        use core::arch::aarch64::vcvtns_s32_f32;
        vcvtns_s32_f32(x)
    }
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse"),
    all(target_arch = "x86", target_feature = "sse"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
#[inline]
fn float2int_impl(x: f32) -> i32 {
    float::roundevenf(x) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float2int16_rounds_like_float2int() {
        let ties = (-32768..32767).map(|n| (n as f32 + 0.5) / SIG_SCALE);
        let limits = [0.0, 1.0 / SIG_SCALE, 32767.0 / SIG_SCALE, 1.0, f32::MAX];
        let samples = ties.chain(limits).chain(limits.map(|x| -x));
        for x in samples.flat_map(|x| [x.next_down(), x, x.next_up()]) {
            let clamped = (x * SIG_SCALE).clamp(-32768.0, 32767.0);
            assert_eq!(i32::from(float2int16(x)), float2int(clamped), "{x:e}");
        }
        assert_eq!(float2int16(f32::INFINITY), i16::MAX);
        assert_eq!(float2int16(f32::NEG_INFINITY), i16::MIN);
        assert_eq!(float2int16(f32::NAN), i16::MIN);
    }

    #[test]
    fn floor_to_int_equals_floor() {
        let limits = [
            i32::MIN as f32,
            i32::MAX as f32,
            f32::INFINITY,
            f32::NAN,
            0.0,
        ];
        let halves = (-1000..1000).map(|n| n as f32 / 2.0);
        let edges = limits.into_iter().chain(limits.map(|x| -x)).chain(halves);
        let neighbors = edges.flat_map(|x| [x.next_down(), x, x.next_up()]);
        let all_exponents = (0..=u32::MAX).step_by(1021).map(f32::from_bits);
        for x in neighbors.chain(all_exponents) {
            assert_eq!(floor_to_int(x), float::floorf(x) as i32, "{x:e}");
        }
    }
}
