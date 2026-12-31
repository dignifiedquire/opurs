//! SIMD dispatch for performance-critical SILK functions.
//!
//! On x86, runtime CPU feature detection selects the kernels for SSE2, SSE4.1
//! and AVX2. On aarch64, the kernels for NEON run unless the caller lowers
//! `arch`. On 32-bit ARM, runtime detection selects NEON, and its kernels need
//! the feature `nightly`. In all other cases, the scalar functions run.

#![allow(
    unsafe_code,
    reason = "calls target-feature kernels, and vector loads and stores take raw pointers"
)]

use core::iter;

use crate::{
    arch::Arch,
    silk::{
        constants::{MAX_LPC_ORDER, MAX_SHAPE_LPC_ORDER, MAX_SUB_FRAME_LENGTH, SHAPE_LPC_WIN_MAX},
        decoder_state::{DecoderFrameParams, DecoderState, synthesize_speech_scalar},
        ltp::{VqWmatEcParams, VqWmatEcResult},
        nsq::PredictionCoefs,
        resampler::down_fir::{ResamplerDownFirParams, down_fir_interpol_scalar},
    },
};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod x86;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(all(target_arch = "arm", target_feature = "v7", feature = "nightly"))]
mod arm;
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "arm", target_feature = "v7", feature = "nightly")
))]
pub(crate) mod neon;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod wasm32;

/// Dispatches the short-term prediction of the noise shape quantizer to the best kernel.
// Upstream C: silk/NSQ.h:silk_noise_shape_quantizer_short_prediction
#[inline(always)]
#[must_use]
pub(crate) fn noise_shape_quantizer_short_prediction(
    buf32: &[i32],
    coefs: &PredictionCoefs<'_>,
    order: usize,
    arch: Arch,
) -> i32 {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if arch.has_neon() {
        // SAFETY: the function needs NEON, and `arch.has_neon()` holds only when the target
        // includes it or detection found it. Other crates cannot construct a NEON tier of `Arch`,
        // and `Arch::capped` never raises one. Detection returns it if the target includes NEON,
        // and on 32-bit ARM also if Linux reports NEON for this CPU. Only CPUs with ARMv7 or later
        // have it, so `v7` holds too.
        return unsafe {
            neon::noise_shape_quantizer_short_prediction_neon(buf32, &coefs.reversed_q27, order)
        };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse4_1() {
        // SAFETY: `arch.has_sse4_1()` holds only when the target includes SSE4.1 or runtime
        // detection found it, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe {
            x86::noise_shape_quantizer_short_prediction_sse4_1(buf32, coefs.a_q12, order as i32)
        };
    }

    let _ = arch;
    super::nsq::noise_shape_quantizer_short_prediction_scalar(buf32, coefs.a_q12, order)
}

/// Dispatches the inner product to the best kernel for `arch`.
///
/// As in C, only AVX2 has its own code. On 32-bit ARM with NEON, this is the
/// scalar code compiled for NEON.
// Upstream C: silk/float/SigProc_FLP.h:silk_inner_product_FLP
#[inline]
#[must_use]
pub(crate) fn inner_product(data1: &[f32], data2: &[f32], arch: Arch) -> f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_avx2() {
        // SAFETY: `arch.has_avx2()` holds only when the target includes AVX2 and FMA or runtime
        // detection found them, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::inner_product_avx2(data1, data2) };
    }

    #[cfg(all(target_arch = "arm", target_feature = "v7", feature = "nightly"))]
    if arch.has_neon() {
        // SAFETY: the function needs NEON, and `arch.has_neon()` holds only when detection found it.
        // Other crates cannot construct a NEON tier of `Arch`, and `Arch::capped` never raises one.
        // Detection returns it if the target includes NEON, or if Linux reports NEON for this CPU.
        // Only CPUs with ARMv7 or later have it, so `v7` holds too.
        return unsafe { arm::inner_product_neon(data1, data2) };
    }

    let _ = arch;
    super::float::math::inner_product_scalar(data1, data2)
}

/// Computes the autocorrelations of two or four windows for a warped frequency axis.
///
/// `corr` receives the lags 0 to `order`, and `warping` is the warping
/// coefficient. Only four windows have a kernel, for AVX2.
// Upstream C: silk/float/main_FLP.h:silk_warped_autocorrelation_FLP
#[inline]
pub fn warped_autocorrelation(
    corr: &mut [[f32; MAX_SHAPE_LPC_ORDER + 1]],
    windows: &[[f32; SHAPE_LPC_WIN_MAX]],
    warping: f32,
    length: usize,
    order: usize,
    arch: Arch,
) {
    debug_assert!(corr.len() == windows.len() && corr.len().is_multiple_of(2));
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_avx2()
        && let (Ok(corr), Ok(windows)) = (corr.try_into(), windows.try_into())
    {
        // SAFETY: `arch.has_avx2()` holds only when the target includes AVX2 and FMA or runtime
        // detection found them, because other crates cannot construct a SIMD tier of `Arch`.
        unsafe { x86::warped_autocorrelation_avx2(corr, windows, warping, length, order) };
        return;
    }

    let _ = arch;
    for (corr, windows) in iter::zip(corr.as_chunks_mut::<2>().0, windows.as_chunks::<2>().0) {
        super::float::noise_shaping::warped_autocorrelation_scalar(
            corr, windows, warping, length, order,
        );
    }
}

/// Downsamples a batch with the FIR filter of `params`, and returns the rest of `out`.
// Upstream C: silk/resampler_private_down_FIR.c:silk_resampler_private_down_FIR_INTERPOL
#[inline]
pub(crate) fn down_fir_interpol<'a>(
    out: &'a mut [i16],
    buf: &[i32],
    params: &ResamplerDownFirParams,
    max_index_q16: i32,
    index_increment_q16: i32,
    arch: Arch,
) -> &'a mut [i16] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_avx2() {
        // SAFETY: `arch.has_avx2()` holds only when the target includes AVX2 and FMA or runtime
        // detection found them, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe {
            x86::down_fir_interpol_avx2(out, buf, params, max_index_q16, index_increment_q16)
        };
    }

    let _ = arch;
    down_fir_interpol_scalar(out, buf, params, max_index_q16, index_increment_q16)
}

/// Runs [`DecoderState::synthesize_scalar`], compiled for AVX2 if the CPU has it.
pub(crate) fn synthesize(
    state: &mut DecoderState,
    params: &mut DecoderFrameParams,
    xq: &mut [i16],
    pulses: &[i16],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if state.arch.has_avx2() {
        // SAFETY: `has_avx2()` holds only when the target includes AVX2 and FMA or runtime detection
        // found them, because other crates cannot construct a SIMD tier of `Arch`.
        unsafe { x86::synthesize_avx2(state, params, xq, pulses) };
        return;
    }

    state.synthesize_scalar(params, xq, pulses);
}

/// Runs [`synthesize_speech_scalar`], compiled for AVX2 if the CPU has it.
pub(crate) fn synthesize_speech<const ORDER: usize>(
    s_lpc_q14: &mut [i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER],
    res_q14: &[i32],
    a_q12: &[i16],
    gain_q10: i32,
    xq: &mut [i16],
    arch: Arch,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_avx2() {
        // SAFETY: `arch.has_avx2()` holds only when the target includes AVX2 and FMA or runtime
        // detection found them, because other crates cannot construct a SIMD tier of `Arch`.
        unsafe { x86::synthesize_speech_avx2::<ORDER>(s_lpc_q14, res_q14, a_q12, gain_q10, xq) };
        return;
    }

    let _ = arch;
    synthesize_speech_scalar::<ORDER>(s_lpc_q14, res_q14, a_q12, gain_q10, xq);
}

/// Computes LPC coefficients with Burg's method, compiled for NEON if the CPU has it.
// Upstream C: silk/float/SigProc_FLP.h:silk_burg_modified_FLP
#[cfg(all(target_arch = "arm", target_feature = "v7", feature = "nightly"))]
#[inline]
pub fn burg_modified(
    a: &mut [f32],
    x: &[f32],
    min_inv_gain: f32,
    subfr_length: usize,
    nb_subfr: usize,
    d: usize,
    arch: Arch,
) -> f32 {
    if arch.has_neon() {
        // SAFETY: the function needs NEON, and `arch.has_neon()` holds only when detection found it.
        // Other crates cannot construct a NEON tier of `Arch`, and `Arch::capped` never raises one.
        // Detection returns it if the target includes NEON, or if Linux reports NEON for this CPU.
        // Only CPUs with ARMv7 or later have it, so `v7` holds too.
        return unsafe {
            arm::burg_modified_neon(a, x, min_inv_gain, subfr_length, nb_subfr, d, arch)
        };
    }

    super::float::lpc::burg_modified_scalar(a, x, min_inv_gain, subfr_length, nb_subfr, d, arch)
}

/// Returns the sum of `(sample >> 3)^2`, with SSE2 on x86.
#[inline]
#[must_use]
pub fn vad_energy(x: &[i16], arch: Arch) -> i32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse2() {
        // SAFETY: `arch.has_sse2()` holds only when the target includes SSE2 or runtime detection
        // found it, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::vad_energy_sse2(x) };
    }

    let _ = arch;
    super::vad::vad_energy_scalar(x)
}

/// Dispatches the noise shape feedback loop to the best kernel for `arch`.
// Upstream C: silk/NSQ.h:silk_NSQ_noise_shape_feedback_loop
#[inline(always)]
pub(crate) fn nsq_noise_shape_feedback_loop(
    data0: i32,
    data1: &mut [i32],
    coef: &[i16],
    order: usize,
    arch: Arch,
) -> i32 {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if arch.has_neon() {
        // SAFETY: the function needs NEON, and `arch.has_neon()` holds only when the target
        // includes it or detection found it. Other crates cannot construct a NEON tier of `Arch`,
        // and `Arch::capped` never raises one. Detection returns it if the target includes NEON,
        // and on 32-bit ARM also if Linux reports NEON for this CPU. Only CPUs with ARMv7 or later
        // have it, so `v7` holds too.
        return unsafe { neon::nsq_noise_shape_feedback_loop_neon(data0, data1, coef, order) };
    }

    let _ = arch;
    super::nsq::nsq_noise_shape_feedback_loop_scalar(data0, data1, coef, order)
}

/// Dispatches the entropy constrained matrix-weighted VQ to the best kernel for `arch`.
// Upstream C: silk/main.h:silk_VQ_WMat_EC
#[inline]
#[must_use]
pub fn vq_wmat_ec(params: &VqWmatEcParams<'_>, arch: Arch) -> VqWmatEcResult {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse4_1() {
        // SAFETY: `arch.has_sse4_1()` holds only when the target includes SSE4.1 or runtime
        // detection found it, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::vq_wmat_ec_sse4_1(params) };
    }

    let _ = arch;
    super::ltp::vq_wmat_ec_scalar(params)
}

/// Dispatches the inverse prediction gain to the best kernel for `arch`.
// Upstream C: silk/SigProc_FIX.h:silk_LPC_inverse_pred_gain
#[inline]
#[must_use]
pub fn lpc_inverse_pred_gain(a_q12: &[i16], arch: Arch) -> i32 {
    // On 32-bit ARM, voice decoding takes 1 percent more cycles with the NEON kernel.
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: `arch.has_neon()` holds only when the target includes NEON, because detection
        // finds it only then and other crates cannot construct a NEON tier of `Arch`.
        return unsafe { aarch64::lpc_inverse_pred_gain_neon(a_q12) };
    }

    let _ = arch;
    super::lpc::lpc_inverse_pred_gain_scalar(a_q12)
}

/// Returns whether the noise shape quantizers use their SSE4.1 kernels.
#[inline]
#[must_use]
pub(crate) fn use_nsq_sse4_1(arch: Arch) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        arch.has_sse4_1()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = arch;
        false
    }
}

/// Dispatches the noise shape quantizer with delayed decisions to the best kernel.
///
/// The kernels for AVX2 and NEON replace the whole quantizer, for 3 or 4
/// states. The scalar function calls the SSE4.1 kernels for its parts.
// Upstream C: silk/main.h:silk_NSQ_del_dec
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn nsq_del_dec(
    ps_enc_c: &super::nsq::NsqConfig,
    nsq: &mut super::nsq::NsqState,
    ps_indices: &mut super::indices::SideInfoIndices,
    x16: &[i16],
    pulses: &mut [i8],
    pred_coef_q12: &[i16],
    ltp_coef_q14: &[i16],
    ar_q13: &[i16],
    harm_shape_gain_q14: &[i32],
    tilt_q14: &[i32],
    lf_shp_q14: &[i32],
    gains_q16: &[i32],
    pitch_l: &[usize],
    lambda_q10: i32,
    ltp_scale_q14: i32,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if ps_enc_c.arch.has_avx2()
            && use_nsq_del_dec_avx2(ps_enc_c.arch, ps_enc_c.n_states_delayed_decision)
        {
            // SAFETY: `ps_enc_c.arch.has_avx2()` holds only when the target includes AVX2 and FMA
            // or runtime detection found them, because other crates cannot construct a SIMD tier of
            // `Arch`.
            unsafe {
                x86::nsq_del_dec_avx2(
                    ps_enc_c,
                    nsq,
                    ps_indices,
                    x16,
                    pulses,
                    pred_coef_q12,
                    ltp_coef_q14,
                    ar_q13,
                    harm_shape_gain_q14,
                    tilt_q14,
                    lf_shp_q14,
                    gains_q16,
                    pitch_l,
                    lambda_q10,
                    ltp_scale_q14,
                );
            }
            return;
        }
    }

    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    {
        if use_neon_nsq_del_dec(ps_enc_c.arch, ps_enc_c.n_states_delayed_decision) {
            // SAFETY: the function needs NEON, and `use_neon_nsq_del_dec` returns true only when
            // `arch.has_neon()` does, which needs a target that includes it or a detection that
            // found it. Other crates cannot construct a NEON tier of `Arch`, and `Arch::capped`
            // never raises one. Detection returns it if the target includes NEON, and on 32-bit ARM
            // also if Linux reports NEON for this CPU. Only CPUs with ARMv7 or later have it, so
            // `v7` holds too.
            unsafe {
                neon::nsq_del_dec_neon(
                    ps_enc_c,
                    nsq,
                    ps_indices,
                    x16,
                    pulses,
                    pred_coef_q12,
                    ltp_coef_q14,
                    ar_q13,
                    harm_shape_gain_q14,
                    tilt_q14,
                    lf_shp_q14,
                    gains_q16,
                    pitch_l,
                    lambda_q10,
                    ltp_scale_q14,
                );
            }
            return;
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if ps_enc_c.n_states_delayed_decision > 2 {
        wasm32::nsq_del_dec_simd128(
            ps_enc_c,
            nsq,
            ps_indices,
            x16,
            pulses,
            pred_coef_q12,
            ltp_coef_q14,
            ar_q13,
            harm_shape_gain_q14,
            tilt_q14,
            lf_shp_q14,
            gains_q16,
            pitch_l,
            lambda_q10,
            ltp_scale_q14,
        );
        return;
    }

    super::nsq_del_dec::nsq_del_dec_scalar(
        ps_enc_c,
        nsq,
        ps_indices,
        x16,
        pulses,
        pred_coef_q12,
        ltp_coef_q14,
        ar_q13,
        harm_shape_gain_q14,
        tilt_q14,
        lf_shp_q14,
        gains_q16,
        pitch_l,
        lambda_q10,
        ltp_scale_q14,
    );
}

/// Scales the input and the states of the single-state quantizer with SSE4.1.
// Upstream C: silk/x86/NSQ_sse4_1.c:silk_nsq_scale_states_sse4_1
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn nsq_scale_states_sse4_1(
    ps_enc_c: &super::nsq::NsqConfig,
    nsq: &mut super::nsq::NsqState,
    x16: &[i16],
    x_sc_q10: &mut [i32],
    s_ltp: &[i16],
    s_ltp_q15: &mut [i32],
    subfr: usize,
    ltp_scale_q14: i32,
    gains_q16: &[i32],
    pitch_l: &[usize],
    signal_type: super::indices::SignalType,
) {
    assert!(ps_enc_c.arch.has_sse4_1());
    // SAFETY: the callee has no precondition besides SSE4.1. The assertion above holds only when
    // the target includes it or runtime detection found it, because other crates cannot construct a
    // SIMD tier of `Arch`.
    unsafe {
        x86::nsq_scale_states_sse4_1(
            ps_enc_c,
            nsq,
            x16,
            x_sc_q10,
            s_ltp,
            s_ltp_q15,
            subfr,
            ltp_scale_q14,
            gains_q16,
            pitch_l,
            signal_type,
        );
    }
}

/// Scales the input and the delayed decision states with SSE4.1.
// Upstream C: silk/x86/NSQ_del_dec_sse4_1.c:silk_nsq_del_dec_scale_states_sse4_1
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn nsq_del_dec_scale_states_sse4_1(
    ps_enc_c: &super::nsq::NsqConfig,
    nsq: &mut super::nsq::NsqState,
    ps_del_dec: &mut [super::nsq_del_dec::NsqDelDecState],
    x16: &[i16],
    x_sc_q10: &mut [i32],
    s_ltp: &[i16],
    s_ltp_q15: &mut [i32],
    subfr: usize,
    n_states_delayed_decision: usize,
    ltp_scale_q14: i32,
    gains_q16: &[i32],
    pitch_l: &[usize],
    signal_type: super::indices::SignalType,
    decision_delay: usize,
) {
    assert!(ps_enc_c.arch.has_sse4_1());
    // SAFETY: `ps_enc_c.arch.has_sse4_1()` holds only when the target includes SSE4.1 or runtime
    // detection found it, because other crates cannot construct a SIMD tier of `Arch`.
    unsafe {
        x86::nsq_del_dec_scale_states_sse4_1(
            ps_enc_c,
            nsq,
            ps_del_dec,
            x16,
            x_sc_q10,
            s_ltp,
            s_ltp_q15,
            subfr,
            n_states_delayed_decision,
            ltp_scale_q14,
            gains_q16,
            pitch_l,
            signal_type,
            decision_delay,
        );
    }
}

/// Returns whether the quantizer with delayed decisions uses AVX2, for 3 or 4 states.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[must_use]
fn use_nsq_del_dec_avx2(arch: Arch, n_states: usize) -> bool {
    // With one or two states, the AVX2 code can be slower on some AMD Zen CPUs.
    arch.has_avx2() && n_states > 2 && n_states <= 4
}

/// Quantizes one subframe with noise shaping and delayed decisions, with SSE4.1.
// Upstream C: silk/x86/NSQ_del_dec_sse4_1.c:silk_noise_shape_quantizer_del_dec_sse4_1
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn noise_shape_quantizer_del_dec_sse4_1(
    nsq: &mut super::nsq::NsqState,
    ps_del_dec: &mut [super::nsq_del_dec::NsqDelDecState],
    signal_type: super::indices::SignalType,
    x_q10: &[i32],
    pulses: &mut [i8],
    pulses_off: usize,
    xq_off: usize,
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; 40],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    lag: usize,
    harm_shape_fir_packed_q14: i32,
    tilt_q14: i32,
    lf_shp_q14: i32,
    gain_q16: i32,
    lambda_q10: i32,
    offset_q10: i32,
    length: usize,
    subfr: usize,
    shaping_lpc_order: usize,
    predict_lpc_order: usize,
    warping_q16: i32,
    n_states_delayed_decision: usize,
    smpl_buf_idx: &mut usize,
    decision_delay: usize,
    arch: Arch,
) {
    assert!(arch.has_sse4_1());
    // SAFETY: `arch.has_sse4_1()` holds only when the target includes SSE4.1 or runtime detection
    // found it, because other crates cannot construct a SIMD tier of `Arch`.
    unsafe {
        x86::noise_shape_quantizer_del_dec_sse4_1(
            nsq,
            ps_del_dec,
            signal_type,
            x_q10,
            pulses,
            pulses_off,
            xq_off,
            s_ltp_q15,
            delayed_gain_q10,
            a_q12,
            b_q14,
            ar_shp_q13,
            lag,
            harm_shape_fir_packed_q14,
            tilt_q14,
            lf_shp_q14,
            gain_q16,
            lambda_q10,
            offset_q10,
            length,
            subfr,
            shaping_lpc_order,
            predict_lpc_order,
            warping_q16,
            n_states_delayed_decision,
            smpl_buf_idx,
            decision_delay,
        );
    }
}

/// Returns whether the quantizer with delayed decisions uses NEON, for 3 or 4 states.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "arm", target_feature = "v7", feature = "nightly")
))]
#[inline]
#[must_use]
fn use_neon_nsq_del_dec(arch: Arch, n_states: usize) -> bool {
    // The NEON code holds up to 4 states, and can be slower than the scalar code with one or two.
    arch.has_neon() && n_states > 2 && n_states <= 4
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "aarch64")]
    use super::*;

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_nsq_del_dec_gate_accepts_dotprod_for_3_and_4_states() {
        for arch in [Arch::Neon, Arch::DotProd] {
            assert!(!use_neon_nsq_del_dec(arch, 1));
            assert!(!use_neon_nsq_del_dec(arch, 2));
            assert!(use_neon_nsq_del_dec(arch, 3));
            assert!(use_neon_nsq_del_dec(arch, 4));
            assert!(!use_neon_nsq_del_dec(arch, 5));
        }
    }
}
