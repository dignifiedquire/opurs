//! x86 SIMD kernels for SILK functions, with SSE2, SSE4.1 and AVX2.
//!
//! They are called only after runtime feature detection.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::{iter, ops::Range};

use crate::silk::{
    constants::{
        DECISION_DELAY, HARM_SHAPE_FIR_TAPS, LTP_ORDER, MAX_DEL_DEC_STATES, MAX_FRAME_LENGTH,
        MAX_LPC_ORDER, MAX_SHAPE_LPC_ORDER, MAX_SUB_FRAME_LENGTH, NSQ_LPC_BUF_LENGTH,
        QUANT_LEVEL_ADJUST_Q10, SHAPE_LPC_WIN_MAX,
    },
    decoder_state::{DecoderFrameParams, DecoderState, synthesize_speech_scalar},
    fixed_point::{
        RAND_INCREMENT, RAND_MULTIPLIER, div32_varq, fix_const, inverse32_varq, lin2log, rand,
        rshift_round, smlawb, smlawt, smulbb, smulwb, smulww,
    },
    indices::{SideInfoIndices, SignalType},
    ltp::{VqWmatEcParams, VqWmatEcResult},
    nsq::{NsqConfig, NsqState},
    nsq_del_dec::{NsqDelDecState, NsqSample, NsqSamplePair, apply_shaping_filters},
    resampler::{
        down_fir::{MAX_FIR_FRACS, ResamplerDownFirParams, downsample},
        tables::{RESAMPLER_DOWN_ORDER_FIR0, RESAMPLER_DOWN_ORDER_FIR1, RESAMPLER_DOWN_ORDER_FIR2},
    },
};

/// The number of samples filtered in each pass over the allpass sections.
const SAMPLES_PER_PASS: usize = 4;

/// Loads `v[i..i + 8]`.
#[target_feature(enable = "sse2")]
#[inline]
fn loadu_i16x8(v: &[i16], i: usize) -> __m128i {
    let v = &v[i..i + 8];
    // SAFETY: `v` holds the 16 bytes the unaligned load reads.
    unsafe { _mm_loadu_si128(v.as_ptr().cast::<__m128i>()) }
}

/// Loads `v[i..i + 4]` into the low 64 bits and zeroes the rest.
#[target_feature(enable = "sse2")]
#[inline]
fn loadl_i16x4(v: &[i16], i: usize) -> __m128i {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 8 bytes the load reads.
    unsafe { _mm_loadl_epi64(v.as_ptr().cast::<__m128i>()) }
}

/// Loads `v[i..i + 4]`.
#[target_feature(enable = "sse2")]
#[inline]
fn loadu_i32x4(v: &[i32], i: usize) -> __m128i {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 16 bytes the unaligned load reads.
    unsafe { _mm_loadu_si128(v.as_ptr().cast::<__m128i>()) }
}

/// Loads `v[i..i + 8]`.
#[target_feature(enable = "avx2")]
#[inline]
fn loadu_i32x8(v: &[i32], i: usize) -> __m256i {
    _mm256_setr_m128i(loadu_i32x4(v, i), loadu_i32x4(v, i + 4))
}

/// Stores `a` into `v[i..i + 4]`.
#[target_feature(enable = "sse2")]
#[inline]
fn storeu_i32x4(v: &mut [i32], i: usize, a: __m128i) {
    let v = &mut v[i..i + 4];
    // SAFETY: `v` holds the 16 bytes the unaligned store writes.
    unsafe { _mm_storeu_si128(v.as_mut_ptr().cast::<__m128i>(), a) }
}

/// Loads `v[i..i + 4]`.
#[target_feature(enable = "sse")]
#[inline]
fn loadu_ps(v: &[f32], i: usize) -> __m128 {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the unaligned load reads.
    unsafe { _mm_loadu_ps(v.as_ptr()) }
}

/// Returns the 4 bytes of `v[i..i + 4]` as an `i32` in memory order.
#[inline]
fn read_i32_i8(v: &[i8], i: usize) -> i32 {
    let v = &v[i..i + 4];
    i32::from_ne_bytes([v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8])
}

/// Returns the 4 bytes of `v[i..i + 2]` as an `i32` in memory order.
#[inline]
fn read_i32_i16(v: &[i16], i: usize) -> i32 {
    let v = &v[i..i + 2];
    let [a0, a1] = v[0].to_ne_bytes();
    let [b0, b1] = v[1].to_ne_bytes();
    i32::from_ne_bytes([a0, a1, b0, b1])
}

/// Predicts a sample like `noise_shape_quantizer_short_prediction_scalar`, with SSE4.1.
// Upstream C: silk/x86/NSQ_sse4_1.c:silk_noise_shape_quantizer_10_16_sse4_1
#[target_feature(enable = "sse4.1")]
#[must_use]
pub(crate) fn noise_shape_quantizer_short_prediction_sse4_1(
    buf32: &[i32],
    coef16: &[i16],
    // A `usize` adds bounds checks to the loop of the quantizer.
    order: i32,
) -> i32 {
    let b = buf32.len();
    // The loads below read buf32[b - order..b] and coef16[..order].
    assert!((order == 10 || order == 16) && b >= order as usize && coef16.len() >= order as usize);

    let mut out: i32 = order >> 1;

    // Process first 8 elements (always present for order 10 or 16)
    // buf32 is indexed backwards from end: buf32[b-1] pairs with coef16[0],
    // buf32[b-2] with coef16[1], etc. When loading buf32 in memory order
    // [b-8..b-5] and [b-4..b-1], we must reverse the coefficient order within
    // each group so the pairings are correct.
    let top = &buf32[b - 8..];
    let b0 = loadu_i32x4(top, 0); // [b-8, b-7, b-6, b-5]
    let b1 = loadu_i32x4(top, 4); // [b-4, b-3, b-2, b-1]
    let coef_top = &coef16[..8];

    // Load coef16[4..8] and reverse to [7,6,5,4] so b0*c0 gives correct pairings
    let c0 = _mm_shuffle_epi32(
        _mm_cvtepi16_epi32(loadl_i16x4(coef_top, 4)),
        0x1B, // reverse: 3,2,1,0
    );
    // Load coef16[0..4] and reverse to [3,2,1,0] so b1*c1 gives correct pairings
    let c1 = _mm_shuffle_epi32(
        _mm_cvtepi16_epi32(loadl_i16x4(coef_top, 0)),
        0x1B, // reverse: 3,2,1,0
    );

    // Widening multiply: (buf * coef) >> 16
    // For each pair: (buf32[_i] as i64 * coef16[_i] as i64) >> 16
    let p0_lo = _mm_mul_epi32(b0, c0);
    let p0_hi = _mm_mul_epi32(_mm_srli_si128(b0, 4), _mm_srli_si128(c0, 4));
    let p1_lo = _mm_mul_epi32(b1, c1);
    let p1_hi = _mm_mul_epi32(_mm_srli_si128(b1, 4), _mm_srli_si128(c1, 4));

    // Shift right by 16 and truncate to i32
    let s0_lo = _mm_shuffle_epi32(_mm_srli_epi64(p0_lo, 16), 0x08);
    let s0_hi = _mm_shuffle_epi32(_mm_srli_epi64(p0_hi, 16), 0x08);
    let s1_lo = _mm_shuffle_epi32(_mm_srli_epi64(p1_lo, 16), 0x08);
    let s1_hi = _mm_shuffle_epi32(_mm_srli_epi64(p1_hi, 16), 0x08);

    let sum0 = _mm_add_epi32(
        _mm_unpacklo_epi32(s0_lo, s0_hi),
        _mm_unpacklo_epi32(s1_lo, s1_hi),
    );

    if order == 16 {
        let low = &buf32[b - 16..b - 8];
        let b2 = loadu_i32x4(low, 0);
        let b3 = loadu_i32x4(low, 4);
        let coef_low = &coef16[8..16];

        // Reverse coefficient order within each group (same reason as above)
        let c2 = _mm_shuffle_epi32(_mm_cvtepi16_epi32(loadl_i16x4(coef_low, 4)), 0x1B);
        let c3 = _mm_shuffle_epi32(_mm_cvtepi16_epi32(loadl_i16x4(coef_low, 0)), 0x1B);

        let p2_lo = _mm_mul_epi32(b2, c2);
        let p2_hi = _mm_mul_epi32(_mm_srli_si128(b2, 4), _mm_srli_si128(c2, 4));
        let p3_lo = _mm_mul_epi32(b3, c3);
        let p3_hi = _mm_mul_epi32(_mm_srli_si128(b3, 4), _mm_srli_si128(c3, 4));

        let s2_lo = _mm_shuffle_epi32(_mm_srli_epi64(p2_lo, 16), 0x08);
        let s2_hi = _mm_shuffle_epi32(_mm_srli_epi64(p2_hi, 16), 0x08);
        let s3_lo = _mm_shuffle_epi32(_mm_srli_epi64(p3_lo, 16), 0x08);
        let s3_hi = _mm_shuffle_epi32(_mm_srli_epi64(p3_hi, 16), 0x08);

        let sum1 = _mm_add_epi32(
            _mm_unpacklo_epi32(s2_lo, s2_hi),
            _mm_unpacklo_epi32(s3_lo, s3_hi),
        );
        let total = _mm_add_epi32(sum0, sum1);

        // Horizontal sum
        let hi = _mm_srli_si128(total, 8);
        let sum = _mm_add_epi32(total, hi);
        let hi2 = _mm_srli_si128(sum, 4);
        let sum = _mm_add_epi32(sum, hi2);
        out += _mm_cvtsi128_si32(sum);
    } else {
        // order == 10: process 2 more elements scalar
        let sum_vec = sum0;
        let hi = _mm_srli_si128(sum_vec, 8);
        let sum = _mm_add_epi32(sum_vec, hi);
        let hi2 = _mm_srli_si128(sum, 4);
        let sum = _mm_add_epi32(sum, hi2);
        out += _mm_cvtsi128_si32(sum);

        // Remaining 2 elements (indices 8, 9)
        out = smlawb(out, buf32[b - 9], i32::from(coef16[8]));
        out = smlawb(out, buf32[b - 10], i32::from(coef16[9]));
    }

    out
}

/// Returns the sum of `(sample >> 3)^2`.
#[target_feature(enable = "sse2")]
#[must_use]
pub(crate) fn vad_energy_sse2(x: &[i16]) -> i32 {
    let mut acc = _mm_setzero_si128();
    let (body, tail) = x.split_at(x.len() & !7);

    // Process 8 samples at a time
    for x8 in body.chunks_exact(8) {
        let xmm = loadu_i16x8(x8, 0);
        // Arithmetic right shift by 3 (stays in i16)
        let shifted = _mm_srai_epi16(xmm, 3);
        // Multiply pairs of i16 and sum adjacent pairs → 4 x i32
        let squared = _mm_madd_epi16(shifted, shifted);
        acc = _mm_add_epi32(acc, squared);
    }

    // Horizontal sum of 4 x i32
    let hi64 = _mm_unpackhi_epi64(acc, acc);
    acc = _mm_add_epi32(acc, hi64);
    let hi32 = _mm_shufflelo_epi16(acc, 0x0E);
    acc = _mm_add_epi32(acc, hi32);
    let mut result = _mm_cvtsi128_si32(acc);

    // Handle remaining elements
    for &xi in tail {
        let x_tmp = i32::from(xi) >> 3;
        result += smulbb(x_tmp, x_tmp);
    }

    result
}

/// Returns the inner product of two `f32` slices as `f64`, with AVX2 and FMA.
///
/// This adds eight products at a time with fused multiply-add. The result can
/// differ from the one of `inner_product_scalar`.
// Upstream C: silk/float/x86/inner_product_FLP_avx2.c:silk_inner_product_FLP_avx2
#[target_feature(enable = "avx2", enable = "fma")]
#[must_use]
pub(crate) fn inner_product_avx2(data1: &[f32], data2: &[f32]) -> f64 {
    let n = data1.len().min(data2.len());
    let mut d1 = data1[..n].chunks_exact(8);
    let mut d2 = data2[..n].chunks_exact(8);
    let mut accum1 = _mm256_setzero_pd();
    let mut accum2 = _mm256_setzero_pd();

    // Main loop: 8 f32s per iteration (two groups of 4 → 4 f64s each)
    for (a, b) in d1.by_ref().zip(d2.by_ref()) {
        let x1d = _mm256_cvtps_pd(loadu_ps(a, 0));
        let x2d = _mm256_cvtps_pd(loadu_ps(b, 0));
        accum1 = _mm256_fmadd_pd(x1d, x2d, accum1);

        let x1d = _mm256_cvtps_pd(loadu_ps(a, 4));
        let x2d = _mm256_cvtps_pd(loadu_ps(b, 4));
        accum2 = _mm256_fmadd_pd(x1d, x2d, accum2);
    }

    // Secondary loop: 4 f32s for remainder 4-7
    let (mut r1, mut r2) = (d1.remainder(), d2.remainder());
    if r1.len() >= 4 {
        let x1d = _mm256_cvtps_pd(loadu_ps(r1, 0));
        let x2d = _mm256_cvtps_pd(loadu_ps(r2, 0));
        accum1 = _mm256_fmadd_pd(x1d, x2d, accum1);
        (r1, r2) = (&r1[4..], &r2[4..]);
    }

    // Horizontal reduction: combine two accumulators, then reduce 4 f64s → 1
    accum1 = _mm256_add_pd(accum1, accum2);
    accum1 = _mm256_add_pd(accum1, _mm256_permute2f128_pd(accum1, accum1, 1));
    accum1 = _mm256_hadd_pd(accum1, accum1);
    let mut result = _mm256_cvtsd_f64(accum1);

    // Scalar tail for remaining 0-3 elements
    for (a, b) in r1.iter().zip(r2) {
        result += f64::from(*a) * f64::from(*b);
    }

    result
}

/// What an allpass section passes on from one sample to the next, for four windows.
#[derive(Clone, Copy, Debug)]
struct Section {
    /// The last input plus the warped last output.
    input: __m256d,
    /// The autocorrelation up to the last sample.
    sum: __m256d,
}

/// A pass of samples over the allpass sections, each sample one section behind the one before it.
#[derive(Debug)]
struct Pass {
    warping: __m256d,
    /// The output of the last section, for each sample.
    outputs: [__m256d; SAMPLES_PER_PASS],
    /// `outputs` times `warping`.
    warped: [__m256d; SAMPLES_PER_PASS],
    /// The next section of each sample. The first sample takes it from the last pass.
    sections: [Section; SAMPLES_PER_PASS],
}

impl Pass {
    /// Filters each sample `n` of `range` with section `step - n`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn step(
        &mut self,
        samples: &[__m256d; SAMPLES_PER_PASS],
        sections: &mut [Section; MAX_SHAPE_LPC_ORDER],
        step: usize,
        range: Range<usize>,
    ) {
        for n in range.rev() {
            let section = if n == 0 {
                sections[step]
            } else {
                self.sections[n]
            };
            // The result would round differently with `warping` factored out.
            let output = _mm256_sub_pd(section.input, self.warped[n]);
            self.warped[n] = _mm256_mul_pd(self.warping, output);
            let section = Section {
                input: _mm256_add_pd(self.outputs[n], self.warped[n]),
                sum: _mm256_add_pd(section.sum, _mm256_mul_pd(samples[n], output)),
            };
            self.outputs[n] = output;
            if n + 1 < SAMPLES_PER_PASS {
                self.sections[n + 1] = section;
            } else {
                sections[step - n] = section;
            }
        }
    }
}

/// Computes the autocorrelations of four windows for a warped frequency axis.
// Upstream C: silk/float/warped_autocorrelation_FLP.c:silk_warped_autocorrelation_FLP
#[target_feature(enable = "avx2")]
pub(crate) fn warped_autocorrelation_avx2(
    corr: &mut [[f32; MAX_SHAPE_LPC_ORDER + 1]; 4],
    windows: &[[f32; SHAPE_LPC_WIN_MAX]; 4],
    warping: f32,
    length: usize,
    order: usize,
) {
    // These limits remove the bounds checks of a step, and more sections than `order` change
    // nothing.
    let last_step = order.clamp(SAMPLES_PER_PASS, MAX_SHAPE_LPC_ORDER);
    let zero = _mm256_setzero_pd();
    let start = Section {
        input: zero,
        sum: zero,
    };

    let [a, b, c, d] = windows;
    let warping = _mm256_set1_pd(f64::from(warping));
    let mut energy = zero;
    let mut sections = [start; MAX_SHAPE_LPC_ORDER];
    for first in (0..length).step_by(SAMPLES_PER_PASS) {
        // Zeros fill up the last pass, and add nothing to the sums.
        let mut samples = [zero; SAMPLES_PER_PASS];
        for (n, sample) in (first..length).zip(&mut samples) {
            *sample = _mm256_cvtps_pd(_mm_setr_ps(a[n], b[n], c[n], d[n]));
            energy = _mm256_add_pd(energy, _mm256_mul_pd(*sample, *sample));
        }
        let mut pass = Pass {
            warping,
            outputs: samples,
            warped: samples.map(|sample| _mm256_mul_pd(warping, sample)),
            sections: [start; SAMPLES_PER_PASS],
        };
        for step in 0..SAMPLES_PER_PASS - 1 {
            pass.step(&samples, &mut sections, step, 0..step + 1);
        }
        for step in SAMPLES_PER_PASS - 1..last_step {
            pass.step(&samples, &mut sections, step, 0..SAMPLES_PER_PASS);
        }
        for n in 1..SAMPLES_PER_PASS {
            let step = last_step + n - 1;
            pass.step(&samples, &mut sections, step, n..SAMPLES_PER_PASS);
        }
    }

    let sums = sections[..order].iter().map(|section| section.sum);
    for (i, sum) in iter::once(energy).chain(sums).enumerate() {
        let sum: [f32; 4] = bytemuck::cast(_mm256_cvtpd_ps(sum));
        for (corr, sum) in corr.iter_mut().zip(sum) {
            corr[i] = sum;
        }
    }
}

/// Adds the high halves of eight 64-bit products to the odd lanes of `sum`.
// The low halves add up in the even lanes, without a carry into the odd ones.
#[target_feature(enable = "avx2")]
#[inline]
fn add_high_products(sum: __m256i, a: __m256i, b: __m256i) -> __m256i {
    let even = _mm256_mul_epi32(a, b);
    // If `b` is constant in a loop, LLVM moves a shift of `b` out of the loop. It then multiplies
    // all 64 bits, with more instructions.
    let odd = _mm256_mul_epi32(_mm256_shuffle_epi32(a, 0xF5), _mm256_shuffle_epi32(b, 0xF5));
    _mm256_add_epi32(_mm256_add_epi32(sum, even), odd)
}

/// Loads the coefficients of `TAPS` taps into the high halves of the lanes.
///
/// If `TAPS` is no multiple of 8, the last vector starts at tap `TAPS - 8`. It
/// has zeros for the taps in the vector before it.
#[target_feature(enable = "avx2")]
#[inline]
fn load_fir_coefs<const TAPS: usize, const VECTORS: usize>(
    coef: impl Fn(usize) -> i16,
) -> [__m256i; VECTORS] {
    let mut coefs = [[0; 8]; VECTORS];
    for tap in 0..TAPS {
        let vector = tap / 8;
        let start = (8 * vector).min(TAPS - 8);
        coefs[vector][tap - start] = i32::from(coef(tap)) << 16;
    }
    coefs.map(|coefs| loadu_i32x8(&coefs, 0))
}

/// Downsamples with a symmetric filter of twice `HALF_ORDER` taps.
#[target_feature(enable = "avx2")]
fn downsample_symmetric_avx2<
    'a,
    const ORDER: usize,
    const HALF_ORDER: usize,
    const VECTORS: usize,
>(
    out: &'a mut [i16],
    buf: &[i32],
    fir_coefs: &[i16],
    max_index_q16: i32,
    index_increment_q16: i32,
) -> &'a mut [i16] {
    let coefs = load_fir_coefs::<HALF_ORDER, VECTORS>(|tap| fir_coefs[tap]);
    downsample::<ORDER>(out, buf, max_index_q16, index_increment_q16, |window, _| {
        let mut sum = _mm256_setzero_si256();
        for (vector, &coefs) in coefs.iter().enumerate() {
            let start = (8 * vector).min(HALF_ORDER - 8);
            let first = loadu_i32x8(window, start);
            let last = mm256_reverse_epi32(loadu_i32x8(window, ORDER - 8 - start));
            sum = add_high_products(sum, _mm256_add_epi32(first, last), coefs);
        }
        mm256_hsum_epi32(_mm256_srli_epi64(sum, 32))
    })
}

/// Downsamples like `down_fir_interpol_scalar`, with eight taps at once.
// Upstream C: silk/resampler_private_down_FIR.c:silk_resampler_private_down_FIR_INTERPOL
#[target_feature(enable = "avx2")]
pub(crate) fn down_fir_interpol_avx2<'a>(
    out: &'a mut [i16],
    buf: &[i32],
    params: &ResamplerDownFirParams,
    max_index_q16: i32,
    index_increment_q16: i32,
) -> &'a mut [i16] {
    let fir_coefs = &params.coefs[2..];
    match params.fir_order {
        RESAMPLER_DOWN_ORDER_FIR0 => {
            const HALF_ORDER: usize = RESAMPLER_DOWN_ORDER_FIR0 / 2;
            const VECTORS: usize = RESAMPLER_DOWN_ORDER_FIR0.div_ceil(8);
            let fir_fracs = params.fir_fracs as usize;
            let mut filters = [[_mm256_setzero_si256(); VECTORS]; MAX_FIR_FRACS];
            for (fraction, filter) in filters[..fir_fracs].iter_mut().enumerate() {
                // The second half is the first half of the opposite fraction, reversed.
                *filter = load_fir_coefs::<RESAMPLER_DOWN_ORDER_FIR0, VECTORS>(|tap| {
                    if tap < HALF_ORDER {
                        fir_coefs[fraction * HALF_ORDER + tap]
                    } else {
                        let opposite = fir_fracs - 1 - fraction;
                        fir_coefs[opposite * HALF_ORDER + RESAMPLER_DOWN_ORDER_FIR0 - 1 - tap]
                    }
                });
            }
            downsample::<RESAMPLER_DOWN_ORDER_FIR0>(
                out,
                buf,
                max_index_q16,
                index_increment_q16,
                |window, fraction_q16| {
                    let fraction = (fraction_q16 as usize * fir_fracs) >> 16;
                    let mut sum = _mm256_setzero_si256();
                    for (vector, &coefs) in filters[fraction].iter().enumerate() {
                        let start = (8 * vector).min(RESAMPLER_DOWN_ORDER_FIR0 - 8);
                        sum = add_high_products(sum, loadu_i32x8(window, start), coefs);
                    }
                    mm256_hsum_epi32(_mm256_srli_epi64(sum, 32))
                },
            )
        }
        RESAMPLER_DOWN_ORDER_FIR1 => {
            downsample_symmetric_avx2::<
                RESAMPLER_DOWN_ORDER_FIR1,
                { RESAMPLER_DOWN_ORDER_FIR1 / 2 },
                { RESAMPLER_DOWN_ORDER_FIR1.div_ceil(16) },
            >(out, buf, fir_coefs, max_index_q16, index_increment_q16)
        }
        RESAMPLER_DOWN_ORDER_FIR2 => {
            downsample_symmetric_avx2::<
                RESAMPLER_DOWN_ORDER_FIR2,
                { RESAMPLER_DOWN_ORDER_FIR2 / 2 },
                { RESAMPLER_DOWN_ORDER_FIR2.div_ceil(16) },
            >(out, buf, fir_coefs, max_index_q16, index_increment_q16)
        }
        _ => {
            debug_assert!(false, "libopus: assert(0) called");
            out
        }
    }
}

/// Runs [`DecoderState::synthesize_scalar`], compiled for AVX2.
#[target_feature(enable = "avx2")]
pub(crate) fn synthesize_avx2(
    state: &mut DecoderState,
    params: &mut DecoderFrameParams,
    xq: &mut [i16],
    pulses: &[i16],
) {
    state.synthesize_scalar(params, xq, pulses);
}

/// Runs [`synthesize_speech_scalar`], compiled for AVX2.
// Inlined into `synthesize_avx2`, LLVM computes a part of the filter in scalar code, and voice takes
// longer than without AVX2.
#[target_feature(enable = "avx2")]
#[inline(never)]
pub(crate) fn synthesize_speech_avx2<const ORDER: usize>(
    s_lpc_q14: &mut [i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER],
    res_q14: &[i32],
    a_q12: &[i16],
    gain_q10: i32,
    xq: &mut [i16],
) {
    synthesize_speech_scalar::<ORDER>(s_lpc_q14, res_q14, a_q12, gain_q10, xq);
}

/// Returns `smulww(v, gain)` per lane, with one gain for all lanes.
#[target_feature(enable = "sse4.1")]
#[inline]
fn smulww_sse4_1(v: __m128i, gain: __m128i) -> __m128i {
    let odd = _mm_shuffle_epi32(v, 0x39);
    let even = _mm_srli_epi64(_mm_mul_epi32(v, gain), 16);
    let odd = _mm_slli_epi64(_mm_mul_epi32(odd, gain), 16);
    _mm_blend_epi16(even, odd, 0xCC)
}

/// Writes `smulww(x, gain)` of every value to `out`.
#[target_feature(enable = "sse4.1")]
#[inline]
fn scale_i16_sse4_1(out: &mut [i32], x: &[i16], gain: i32) {
    let gains = _mm_set1_epi32(gain);
    let mut xs = x.chunks_exact(4);
    let mut outs = out.chunks_exact_mut(4);
    for (x4, out4) in xs.by_ref().zip(outs.by_ref()) {
        let x4 = _mm_cvtepi16_epi32(loadl_i16x4(x4, 0));
        storeu_i32x4(out4, 0, smulww_sse4_1(x4, gains));
    }
    for (x, out) in xs.remainder().iter().zip(outs.into_remainder()) {
        *out = smulww(i32::from(*x), gain);
    }
}

/// Replaces every value with `smulww(value, gain)`.
#[target_feature(enable = "sse4.1")]
#[inline]
fn scale_i32_sse4_1(values: &mut [i32], gain: i32) {
    let gains = _mm_set1_epi32(gain);
    let mut chunks = values.chunks_exact_mut(4);
    for v4 in chunks.by_ref() {
        let scaled = smulww_sse4_1(loadu_i32x4(v4, 0), gains);
        storeu_i32x4(v4, 0, scaled);
    }
    for value in chunks.into_remainder() {
        *value = smulww(*value, gain);
    }
}

/// Scales the input and the states like [`NsqState::scale_states`], with SSE4.1.
// Upstream C: silk/x86/NSQ_sse4_1.c:silk_nsq_scale_states_sse4_1
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn nsq_scale_states_sse4_1(
    ps_enc_c: &NsqConfig,
    nsq: &mut NsqState,
    x16: &[i16],
    x_sc_q10: &mut [i32],
    s_ltp: &[i16],
    s_ltp_q15: &mut [i32],
    subfr: usize,
    ltp_scale_q14: i32,
    gains_q16: &[i32],
    pitch_l: &[usize],
    signal_type: SignalType,
) {
    let lag = pitch_l[subfr];
    let mut inv_gain_q31 = inverse32_varq(gains_q16[subfr].max(1), 47);
    let inv_gain_q26 = ((inv_gain_q31 >> 4) + 1) >> 1;

    let subfr_len = ps_enc_c.subfr_length;
    scale_i16_sse4_1(&mut x_sc_q10[..subfr_len], &x16[..subfr_len], inv_gain_q26);

    if nsq.rewhite_flag {
        if subfr == 0 {
            inv_gain_q31 = smulwb(inv_gain_q31, ltp_scale_q14) << 2;
        }
        let end = nsq.s_ltp_buf_idx;
        let start = end - lag - LTP_ORDER / 2;
        scale_i16_sse4_1(&mut s_ltp_q15[start..end], &s_ltp[start..end], inv_gain_q31);
    }

    if gains_q16[subfr] != nsq.prev_gain_q16 {
        let gain_adj_q16 = div32_varq(nsq.prev_gain_q16, gains_q16[subfr], 16);

        let shp_start = nsq.s_ltp_shp_buf_idx - ps_enc_c.ltp_mem_length;
        let shp_end = nsq.s_ltp_shp_buf_idx;
        scale_i32_sse4_1(&mut nsq.s_ltp_shp_q14[shp_start..shp_end], gain_adj_q16);

        if signal_type == SignalType::Voiced && !nsq.rewhite_flag {
            let end = nsq.s_ltp_buf_idx;
            let start = end - lag - LTP_ORDER / 2;
            scale_i32_sse4_1(&mut s_ltp_q15[start..end], gain_adj_q16);
        }

        nsq.s_lf_ar_shp_q14 = smulww(gain_adj_q16, nsq.s_lf_ar_shp_q14);
        nsq.s_diff_shp_q14 = smulww(gain_adj_q16, nsq.s_diff_shp_q14);
        scale_i32_sse4_1(&mut nsq.s_lpc_q14[..NSQ_LPC_BUF_LENGTH], gain_adj_q16);
        scale_i32_sse4_1(&mut nsq.s_ar2_q14, gain_adj_q16);

        nsq.prev_gain_q16 = gains_q16[subfr];
    }
}

/// Scales the input and the states like `nsq_del_dec_scale_states_scalar`, with SSE4.1.
///
/// Only the input and the long-term shaping state are vectorized.
// Upstream C: silk/x86/NSQ_del_dec_sse4_1.c:silk_nsq_del_dec_scale_states_sse4_1
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn nsq_del_dec_scale_states_sse4_1(
    ps_enc_c: &NsqConfig,
    nsq: &mut NsqState,
    ps_del_dec: &mut [NsqDelDecState],
    x16: &[i16],
    x_sc_q10: &mut [i32],
    s_ltp: &[i16],
    s_ltp_q15: &mut [i32],
    subfr: usize,
    n_states_delayed_decision: usize,
    ltp_scale_q14: i32,
    gains_q16: &[i32],
    pitch_l: &[usize],
    signal_type: SignalType,
    decision_delay: usize,
) {
    // The raw loads and stores below cover x16[..subfr_length] and x_sc_q10[..subfr_length].
    assert!(x16.len() >= ps_enc_c.subfr_length && x_sc_q10.len() >= ps_enc_c.subfr_length);
    let lag = pitch_l[subfr];
    let mut inv_gain_q31 = inverse32_varq(gains_q16[subfr].max(1), 47);

    let inv_gain_q26 = ((inv_gain_q31 >> 4) + 1) >> 1;

    let subfr_len = ps_enc_c.subfr_length;
    scale_i16_sse4_1(&mut x_sc_q10[..subfr_len], &x16[..subfr_len], inv_gain_q26);

    // LTP state rewhitening (scalar)
    if nsq.rewhite_flag {
        if subfr == 0 {
            inv_gain_q31 = smulwb(inv_gain_q31, ltp_scale_q14) << 2;
        }
        let start = nsq.s_ltp_buf_idx - lag - LTP_ORDER / 2;
        let end = nsq.s_ltp_buf_idx;
        for j in start..end {
            s_ltp_q15[j] = smulwb(inv_gain_q31, i32::from(s_ltp[j]));
        }
    }

    // Gain adjustment
    if gains_q16[subfr] != nsq.prev_gain_q16 {
        let gain_adj_q16 = div32_varq(nsq.prev_gain_q16, gains_q16[subfr], 16);

        let shp_start = nsq.s_ltp_shp_buf_idx - ps_enc_c.ltp_mem_length;
        let shp_end = nsq.s_ltp_shp_buf_idx;
        scale_i32_sse4_1(&mut nsq.s_ltp_shp_q14[shp_start..shp_end], gain_adj_q16);

        // Scale LTP prediction state
        if signal_type == SignalType::Voiced && !nsq.rewhite_flag {
            let start = nsq.s_ltp_buf_idx - lag - LTP_ORDER / 2;
            let end = nsq.s_ltp_buf_idx - decision_delay;
            for val in s_ltp_q15[start..end].iter_mut() {
                *val = smulww(gain_adj_q16, *val);
            }
        }

        // Per-state scaling
        for ps_dd in ps_del_dec[..n_states_delayed_decision].iter_mut() {
            ps_dd.lf_ar_q14 = smulww(gain_adj_q16, ps_dd.lf_ar_q14);
            ps_dd.diff_q14 = smulww(gain_adj_q16, ps_dd.diff_q14);
            for j in 0..NSQ_LPC_BUF_LENGTH {
                ps_dd.s_lpc_q14[j] = smulww(gain_adj_q16, ps_dd.s_lpc_q14[j]);
            }
            for j in 0..MAX_SHAPE_LPC_ORDER {
                ps_dd.s_ar2_q14[j] = smulww(gain_adj_q16, ps_dd.s_ar2_q14[j]);
            }
            for j in 0..DECISION_DELAY {
                ps_dd.pred_q15[j] = smulww(gain_adj_q16, ps_dd.pred_q15[j]);
                ps_dd.shape_q14[j] = smulww(gain_adj_q16, ps_dd.shape_q14[j]);
            }
        }

        nsq.prev_gain_q16 = gains_q16[subfr];
    }
}

/// Quantizes one subframe with noise shaping and delayed decisions, with SSE4.1.
///
/// Only the short-term and long-term predictions are vectorized.
// Upstream C: silk/x86/NSQ_del_dec_sse4_1.c:silk_noise_shape_quantizer_del_dec_sse4_1
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn noise_shape_quantizer_del_dec_sse4_1(
    nsq: &mut NsqState,
    ps_del_dec: &mut [NsqDelDecState],
    signal_type: SignalType,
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
) {
    let n_states = n_states_delayed_decision;
    let mut ps_sample_state: [NsqSamplePair; MAX_DEL_DEC_STATES] =
        [[NsqSample::default(); 2]; MAX_DEL_DEC_STATES];
    let ps_sample_state = &mut ps_sample_state[..n_states];

    let mut shp_lag_idx = nsq.s_ltp_shp_buf_idx - lag + HARM_SHAPE_FIR_TAPS / 2;
    let mut pred_lag_idx = nsq.s_ltp_buf_idx - lag + LTP_ORDER / 2;
    let gain_q10: i32 = gain_q16 >> 6;

    // The raw loads below read a_q12[..8] (a_q12[..16] at order 16), b_q14[..4] and, when voiced,
    // s_ltp_q15 from p0 - 3 to p0 + length - 1; each state's s_lpc_q14 rows reach length + 14.
    assert!(a_q12.len() >= 8 && a_q12.len() >= predict_lpc_order);
    assert!(length <= MAX_SUB_FRAME_LENGTH);
    if signal_type == SignalType::Voiced {
        assert!(b_q14.len() >= LTP_ORDER && nsq.s_ltp_buf_idx + LTP_ORDER / 2 >= lag + 4);
        let p0 = nsq.s_ltp_buf_idx - lag + LTP_ORDER / 2;
        assert!(p0 + length <= s_ltp_q15.len());
    }
    let rdo_offset = (lambda_q10 >> 1) - 512;

    // Pre-load a_q12 coefficients into SIMD registers
    let a_q12_0123 = _mm_cvtepi16_epi32(loadl_i16x4(a_q12, 0));
    let a_q12_4567 = _mm_cvtepi16_epi32(loadl_i16x4(a_q12, 4));
    let (a_q12_89_ab, a_q12_cdef) = if predict_lpc_order == 16 {
        (
            _mm_cvtepi16_epi32(loadl_i16x4(a_q12, 8)),
            _mm_cvtepi16_epi32(loadl_i16x4(a_q12, 12)),
        )
    } else {
        (_mm_setzero_si128(), _mm_setzero_si128())
    };

    // Pre-load b_q14 for LTP
    let b_q14_0123 = if signal_type == SignalType::Voiced {
        _mm_cvtepi16_epi32(loadl_i16x4(b_q14, 0))
    } else {
        _mm_setzero_si128()
    };

    for (_i, &x_q10_i) in x_q10.iter().take(length).enumerate() {
        // ---- LTP prediction (SIMD for 4 taps + 1 scalar) ----
        let mut ltp_pred_q14: i32;
        if signal_type == SignalType::Voiced {
            ltp_pred_q14 = 2;
            let pred_vals = loadu_i32x4(s_ltp_q15, pred_lag_idx - 3);
            let pred_rev = _mm_shuffle_epi32(pred_vals, 0x1B);
            let tmpa = _mm_srli_epi64(_mm_mul_epi32(pred_rev, b_q14_0123), 16);
            let pred_rot = _mm_shuffle_epi32(pred_rev, 0x39);
            let b_rot = _mm_shuffle_epi32(b_q14_0123, 0x39);
            let tmpb = _mm_srli_epi64(_mm_mul_epi32(pred_rot, b_rot), 16);
            let sum4 = _mm_add_epi32(tmpa, tmpb);
            let sum2 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0x0E));
            ltp_pred_q14 += _mm_cvtsi128_si32(sum2);
            ltp_pred_q14 = smlawb(
                ltp_pred_q14,
                s_ltp_q15[pred_lag_idx - 4],
                i32::from(b_q14[4]),
            );
            ltp_pred_q14 <<= 1;
            pred_lag_idx += 1;
        } else {
            ltp_pred_q14 = 0;
        }

        // ---- Harmonic noise shaping (scalar, shared across states) ----
        let n_ltp_q14: i32;
        if lag > 0 {
            n_ltp_q14 = {
                let t1 = smulwb(
                    nsq.s_ltp_shp_q14[shp_lag_idx]
                        .saturating_add(nsq.s_ltp_shp_q14[shp_lag_idx - 2]),
                    harm_shape_fir_packed_q14,
                );
                let t2 = smlawt(
                    t1,
                    nsq.s_ltp_shp_q14[shp_lag_idx - 1],
                    harm_shape_fir_packed_q14,
                );
                ltp_pred_q14 - (t2 << 2)
            };
            shp_lag_idx += 1;
        } else {
            n_ltp_q14 = 0;
        }

        let n_ar_q11 = apply_shaping_filters(
            &mut ps_del_dec[..n_states],
            &ar_shp_q13[..shaping_lpc_order],
            warping_q16,
        );

        // ---- Per-state processing ----
        for k in 0..n_states {
            let ps_dd = &mut ps_del_dec[k];
            ps_dd.seed = rand(ps_dd.seed);

            // ---- SIMD LPC prediction ----
            // The 16 LPC states ending at index NSQ_LPC_BUF_LENGTH - 1 + _i.
            let lpc = &ps_dd.s_lpc_q14[_i..NSQ_LPC_BUF_LENGTH + _i];
            let mut lpc_pred_q14: i32 = predict_lpc_order as i32 >> 1;

            let mut acc = _mm_setzero_si128();

            // Step 1: coefficients 0-3
            let lpc_vals = loadu_i32x4(lpc, 12);
            let lpc_rev = _mm_shuffle_epi32(lpc_vals, 0x1B);
            acc = _mm_add_epi32(acc, _mm_srli_epi64(_mm_mul_epi32(lpc_rev, a_q12_0123), 16));
            let lpc_rot = _mm_shuffle_epi32(lpc_rev, 0x39);
            let a_rot = _mm_shuffle_epi32(a_q12_0123, 0x39);
            acc = _mm_add_epi32(acc, _mm_srli_epi64(_mm_mul_epi32(lpc_rot, a_rot), 16));

            // Step 2: coefficients 4-7
            let lpc_vals = loadu_i32x4(lpc, 8);
            let lpc_rev = _mm_shuffle_epi32(lpc_vals, 0x1B);
            acc = _mm_add_epi32(acc, _mm_srli_epi64(_mm_mul_epi32(lpc_rev, a_q12_4567), 16));
            let lpc_rot = _mm_shuffle_epi32(lpc_rev, 0x39);
            let a_rot = _mm_shuffle_epi32(a_q12_4567, 0x39);
            acc = _mm_add_epi32(acc, _mm_srli_epi64(_mm_mul_epi32(lpc_rot, a_rot), 16));

            if predict_lpc_order == 16 {
                // Step 3: coefficients 8-11
                let lpc_vals = loadu_i32x4(lpc, 4);
                let lpc_rev = _mm_shuffle_epi32(lpc_vals, 0x1B);
                acc = _mm_add_epi32(acc, _mm_srli_epi64(_mm_mul_epi32(lpc_rev, a_q12_89_ab), 16));
                let lpc_rot = _mm_shuffle_epi32(lpc_rev, 0x39);
                let a_rot = _mm_shuffle_epi32(a_q12_89_ab, 0x39);
                acc = _mm_add_epi32(acc, _mm_srli_epi64(_mm_mul_epi32(lpc_rot, a_rot), 16));

                // Step 4: coefficients 12-15
                let lpc_vals = loadu_i32x4(lpc, 0);
                let lpc_rev = _mm_shuffle_epi32(lpc_vals, 0x1B);
                acc = _mm_add_epi32(acc, _mm_srli_epi64(_mm_mul_epi32(lpc_rev, a_q12_cdef), 16));
                let lpc_rot = _mm_shuffle_epi32(lpc_rev, 0x39);
                let a_rot = _mm_shuffle_epi32(a_q12_cdef, 0x39);
                acc = _mm_add_epi32(acc, _mm_srli_epi64(_mm_mul_epi32(lpc_rot, a_rot), 16));

                let hi = _mm_shuffle_epi32(acc, 0x0E);
                acc = _mm_add_epi32(acc, hi);
                lpc_pred_q14 += _mm_cvtsi128_si32(acc);
            } else {
                let hi = _mm_shuffle_epi32(acc, 0x0E);
                acc = _mm_add_epi32(acc, hi);
                lpc_pred_q14 += _mm_cvtsi128_si32(acc);
                lpc_pred_q14 = smlawb(lpc_pred_q14, lpc[7], i32::from(a_q12[8]));
                lpc_pred_q14 = smlawb(lpc_pred_q14, lpc[6], i32::from(a_q12[9]));
            }

            lpc_pred_q14 <<= 4;

            // ---- Noise shaping with warping (scalar) ----
            let mut n_ar_q14 = n_ar_q11[k];
            n_ar_q14 <<= 1;
            n_ar_q14 = smlawb(n_ar_q14, ps_dd.lf_ar_q14, tilt_q14);
            n_ar_q14 <<= 2;

            let n_lf_q14: i32 = {
                let t1 = smulwb(ps_dd.shape_q14[*smpl_buf_idx], lf_shp_q14);
                let t2 = smlawt(t1, ps_dd.lf_ar_q14, lf_shp_q14);
                t2 << 2
            };

            // ---- Combine prediction and noise feedback ----
            let tmp1 = n_ar_q14.saturating_add(n_lf_q14);
            let tmp2 = n_ltp_q14.wrapping_add(lpc_pred_q14);
            let tmp1 = tmp2.saturating_sub(tmp1);
            let tmp1 = ((tmp1 >> 3) + 1) >> 1;

            let mut r_q10 = x_q10_i - tmp1;
            if ps_dd.seed < 0 {
                r_q10 = -r_q10;
            }
            r_q10 = r_q10.clamp(-(31 << 10), 30 << 10);

            // ---- Quantization decision ----
            let mut q1_q10 = r_q10 - offset_q10;
            let mut q1_q0 = q1_q10 >> 10;
            if lambda_q10 > 2048 {
                if q1_q10 > rdo_offset {
                    q1_q0 = (q1_q10 - rdo_offset) >> 10;
                } else if q1_q10 < -rdo_offset {
                    q1_q0 = (q1_q10 + rdo_offset) >> 10;
                } else if q1_q10 < 0 {
                    q1_q0 = -1;
                } else {
                    q1_q0 = 0;
                }
            }
            let q2_q10: i32;
            let rd1_q10: i32;
            let rd2_q10: i32;
            if q1_q0 > 0 {
                q1_q10 = (q1_q0 << 10) - 80 + offset_q10;
                q2_q10 = q1_q10 + 1024;
                rd1_q10 = smulbb(q1_q10, lambda_q10);
                rd2_q10 = smulbb(q2_q10, lambda_q10);
            } else if q1_q0 == 0 {
                q1_q10 = offset_q10;
                q2_q10 = q1_q10 + (1024 - 80);
                rd1_q10 = smulbb(q1_q10, lambda_q10);
                rd2_q10 = smulbb(q2_q10, lambda_q10);
            } else if q1_q0 == -1 {
                q2_q10 = offset_q10;
                q1_q10 = q2_q10 - (1024 - 80);
                rd1_q10 = smulbb(-q1_q10, lambda_q10);
                rd2_q10 = smulbb(q2_q10, lambda_q10);
            } else {
                q1_q10 = (q1_q0 << 10) + 80 + offset_q10;
                q2_q10 = q1_q10 + 1024;
                rd1_q10 = smulbb(-q1_q10, lambda_q10);
                rd2_q10 = smulbb(-q2_q10, lambda_q10);
            }
            let mut rr_q10 = r_q10 - q1_q10;
            let rd1_q10 = (rd1_q10 + smulbb(rr_q10, rr_q10)) >> 10;
            rr_q10 = r_q10 - q2_q10;
            let rd2_q10 = (rd2_q10 + smulbb(rr_q10, rr_q10)) >> 10;

            if rd1_q10 < rd2_q10 {
                ps_sample_state[k][0].rd_q10 = ps_dd.rd_q10 + rd1_q10;
                ps_sample_state[k][1].rd_q10 = ps_dd.rd_q10 + rd2_q10;
                ps_sample_state[k][0].q_q10 = q1_q10;
                ps_sample_state[k][1].q_q10 = q2_q10;
            } else {
                ps_sample_state[k][0].rd_q10 = ps_dd.rd_q10 + rd2_q10;
                ps_sample_state[k][1].rd_q10 = ps_dd.rd_q10 + rd1_q10;
                ps_sample_state[k][0].q_q10 = q2_q10;
                ps_sample_state[k][1].q_q10 = q1_q10;
            }

            // Compute outputs for best and second-best
            let mut exc_q14 = ps_sample_state[k][0].q_q10 << 4;
            if ps_dd.seed < 0 {
                exc_q14 = -exc_q14;
            }
            let mut lpc_exc_q14 = exc_q14 + ltp_pred_q14;
            let mut xq_q14 = lpc_exc_q14.wrapping_add(lpc_pred_q14);
            ps_sample_state[k][0].diff_q14 = xq_q14.wrapping_sub(x_q10_i << 4);
            let mut s_lf_ar_shp_q14 = ps_sample_state[k][0].diff_q14.wrapping_sub(n_ar_q14);
            ps_sample_state[k][0].s_ltp_shp_q14 = s_lf_ar_shp_q14.saturating_sub(n_lf_q14);
            ps_sample_state[k][0].lf_ar_q14 = s_lf_ar_shp_q14;
            ps_sample_state[k][0].lpc_exc_q14 = lpc_exc_q14;
            ps_sample_state[k][0].xq_q14 = xq_q14;

            exc_q14 = ps_sample_state[k][1].q_q10 << 4;
            if ps_dd.seed < 0 {
                exc_q14 = -exc_q14;
            }
            lpc_exc_q14 = exc_q14 + ltp_pred_q14;
            xq_q14 = lpc_exc_q14.wrapping_add(lpc_pred_q14);
            ps_sample_state[k][1].diff_q14 = xq_q14.wrapping_sub(x_q10_i << 4);
            s_lf_ar_shp_q14 = ps_sample_state[k][1].diff_q14.wrapping_sub(n_ar_q14);
            ps_sample_state[k][1].s_ltp_shp_q14 = s_lf_ar_shp_q14.saturating_sub(n_lf_q14);
            ps_sample_state[k][1].lf_ar_q14 = s_lf_ar_shp_q14;
            ps_sample_state[k][1].lpc_exc_q14 = lpc_exc_q14;
            ps_sample_state[k][1].xq_q14 = xq_q14;
        }

        // ---- Winner selection, pruning, output ----
        *smpl_buf_idx = (*smpl_buf_idx + DECISION_DELAY - 1) % DECISION_DELAY;
        let last_smple_idx = (*smpl_buf_idx + decision_delay) % DECISION_DELAY;

        let mut rdmin_q10 = ps_sample_state[0][0].rd_q10;
        let mut winner_ind: usize = 0;
        for (k, sample_state) in ps_sample_state.iter().take(n_states).enumerate().skip(1) {
            if sample_state[0].rd_q10 < rdmin_q10 {
                rdmin_q10 = sample_state[0].rd_q10;
                winner_ind = k;
            }
        }

        let winner_rand_state = ps_del_dec[winner_ind].rand_state[last_smple_idx];
        for k in 0..n_states {
            if ps_del_dec[k].rand_state[last_smple_idx] != winner_rand_state {
                ps_sample_state[k][0].rd_q10 += 0x7fffffff >> 4;
                ps_sample_state[k][1].rd_q10 += 0x7fffffff >> 4;
            }
        }

        let mut rdmax_q10 = ps_sample_state[0][0].rd_q10;
        rdmin_q10 = ps_sample_state[0][1].rd_q10;
        let mut rdmax_ind: usize = 0;
        let mut rdmin_ind: usize = 0;
        for (k, sample_state) in ps_sample_state.iter().take(n_states).enumerate().skip(1) {
            if sample_state[0].rd_q10 > rdmax_q10 {
                rdmax_q10 = sample_state[0].rd_q10;
                rdmax_ind = k;
            }
            if sample_state[1].rd_q10 < rdmin_q10 {
                rdmin_q10 = sample_state[1].rd_q10;
                rdmin_ind = k;
            }
        }

        if rdmin_q10 < rdmax_q10 {
            if rdmax_ind != rdmin_ind {
                let (left, right) = if rdmax_ind < rdmin_ind {
                    let (left_states, right_states) = ps_del_dec.split_at_mut(rdmin_ind);
                    (&mut left_states[rdmax_ind], &right_states[0])
                } else {
                    let (left_states, right_states) = ps_del_dec.split_at_mut(rdmax_ind);
                    (&mut right_states[0], &left_states[rdmin_ind])
                };
                left.copy_partial_from(right, _i);
            }
            ps_sample_state[rdmax_ind][0] = ps_sample_state[rdmin_ind][1];
        }

        if subfr > 0 || _i >= decision_delay {
            let ps_dd_w = &ps_del_dec[winner_ind];
            let out_idx = pulses_off + _i - decision_delay;
            pulses[out_idx] = (((ps_dd_w.q_q10[last_smple_idx] >> 9) + 1) >> 1) as i8;
            let xq_val = (i64::from(ps_dd_w.xq_q14[last_smple_idx])
                * i64::from(delayed_gain_q10[last_smple_idx]))
                >> 16;
            let rounded = ((xq_val as i32 >> 7) + 1) >> 1;
            nsq.xq[xq_off + _i - decision_delay] = rounded.clamp(-32768, 32767) as i16;
            nsq.s_ltp_shp_q14[nsq.s_ltp_shp_buf_idx - decision_delay] =
                ps_dd_w.shape_q14[last_smple_idx];
            s_ltp_q15[nsq.s_ltp_buf_idx - decision_delay] = ps_dd_w.pred_q15[last_smple_idx];
        }
        nsq.s_ltp_shp_buf_idx += 1;
        nsq.s_ltp_buf_idx += 1;

        for k in 0..n_states {
            let ps_ss = &ps_sample_state[k][0];
            let ps_dd = &mut ps_del_dec[k];
            ps_dd.lf_ar_q14 = ps_ss.lf_ar_q14;
            ps_dd.diff_q14 = ps_ss.diff_q14;
            ps_dd.s_lpc_q14[NSQ_LPC_BUF_LENGTH + _i] = ps_ss.xq_q14;
            ps_dd.xq_q14[*smpl_buf_idx] = ps_ss.xq_q14;
            ps_dd.q_q10[*smpl_buf_idx] = ps_ss.q_q10;
            ps_dd.pred_q15[*smpl_buf_idx] = ps_ss.lpc_exc_q14 << 1;
            ps_dd.shape_q14[*smpl_buf_idx] = ps_ss.s_ltp_shp_q14;
            ps_dd.seed = ps_dd.seed.wrapping_add(((ps_ss.q_q10 >> 9) + 1) >> 1);
            ps_dd.rand_state[*smpl_buf_idx] = ps_dd.seed;
            ps_dd.rd_q10 = ps_ss.rd_q10;
        }
        delayed_gain_q10[*smpl_buf_idx] = gain_q10;
    }

    for dd in ps_del_dec[..n_states].iter_mut() {
        dd.s_lpc_q14
            .copy_within(length..length + NSQ_LPC_BUF_LENGTH, 0);
    }
}

/// Finds the best codebook vector like `vq_wmat_ec_scalar`, with SSE4.1.
///
/// This is an entropy constrained matrix-weighted VQ, hard-coded to 5-element
/// vectors. Only the first row of the matrix is vectorized.
// Upstream C: silk/x86/VQ_WMat_EC_sse4_1.c:silk_VQ_WMat_EC_sse4_1
#[target_feature(enable = "sse4.1")]
#[must_use]
pub(crate) fn vq_wmat_ec_sse4_1(params: &VqWmatEcParams<'_>) -> VqWmatEcResult {
    let &VqWmatEcParams {
        xx_q17,
        x_x_q17,
        cb_q7,
        cb_gain_q7,
        cl_q5,
        subfr_len,
        max_gain_q7,
    } = params;
    let l = cl_q5.len();
    let mut neg_x_x_q24: [i32; 5] = [0; 5];
    neg_x_x_q24[0] = -(x_x_q17[0] << 7);
    neg_x_x_q24[1] = -(x_x_q17[1] << 7);
    neg_x_x_q24[2] = -(x_x_q17[2] << 7);
    neg_x_x_q24[3] = -(x_x_q17[3] << 7);
    neg_x_x_q24[4] = -(x_x_q17[4] << 7);

    // The raw loads below read xx_q17[1..5] and cb_q7 up to row l - 1.
    assert!(xx_q17.len() >= LTP_ORDER * LTP_ORDER);
    assert!(cb_q7.len() >= LTP_ORDER * l);
    // Load XX_Q17[1..5] and create two shuffled views for the first row SIMD computation
    // v_XX_31_Q17 = [XX_Q17[1], XX_Q17[2], XX_Q17[3], XX_Q17[4]]
    let v_xx_31_q17 = loadu_i32x4(xx_q17, 1);
    // v_XX_42_Q17 = [XX_Q17[2], XX_Q17[3], XX_Q17[4], XX_Q17[1]]
    let v_xx_42_q17 = _mm_shuffle_epi32(v_xx_31_q17, 0x39); // _MM_SHUFFLE(0,3,2,1)

    let mut out = VqWmatEcResult {
        ind: 0,
        res_nrg_q15: i32::MAX,
        rate_dist_q8: i32::MAX,
        gain_q7: 0,
    };

    for k in 0..l {
        let cb_row_q7 = &cb_q7[k * LTP_ORDER..][..LTP_ORDER];
        let gain_tmp_q7 = i32::from(cb_gain_q7[k]);
        let mut sum1_q15: i32 = fix_const!(1.001, 15);

        let penalty: i32 = (if gain_tmp_q7 - max_gain_q7 > 0 {
            gain_tmp_q7 - max_gain_q7
        } else {
            0
        }) << 11;

        // First row of XX_Q17 — SIMD accelerated
        // Sign-extend cb_row_Q7[1..5] from i8 to i32
        let v_cb_row_31_q7 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(read_i32_i8(cb_row_q7, 1)));
        let v_cb_row_42_q7 = _mm_shuffle_epi32(v_cb_row_31_q7, 0x39);

        // Widening multiply: XX_Q17[_i] * cb_Q7[j] -> i64, then horizontal sum
        let v_prod_31 = _mm_mul_epi32(v_xx_31_q17, v_cb_row_31_q7);
        let v_prod_42 = _mm_mul_epi32(v_xx_42_q17, v_cb_row_42_q7);
        let v_acc1 = _mm_add_epi64(v_prod_31, v_prod_42);
        let v_acc2 = _mm_shuffle_epi32(v_acc1, 0x4E); // swap hi/lo 64-bit
        let v_acc1 = _mm_add_epi64(v_acc1, v_acc2);
        let mut sum2_q24: i32 = _mm_cvtsi128_si32(v_acc1);

        sum2_q24 = neg_x_x_q24[0].wrapping_add(sum2_q24);
        sum2_q24 <<= 1;
        sum2_q24 = sum2_q24.wrapping_add(xx_q17[0].wrapping_mul(i32::from(cb_row_q7[0])));
        sum1_q15 = smlawb(sum1_q15, sum2_q24, i32::from(cb_row_q7[0]));

        // Rows 2-5: scalar (same as scalar version)
        sum2_q24 = neg_x_x_q24[1] + xx_q17[7] * i32::from(cb_row_q7[2]);
        sum2_q24 += xx_q17[8] * i32::from(cb_row_q7[3]);
        sum2_q24 += xx_q17[9] * i32::from(cb_row_q7[4]);
        sum2_q24 <<= 1;
        sum2_q24 += xx_q17[6] * i32::from(cb_row_q7[1]);
        sum1_q15 = smlawb(sum1_q15, sum2_q24, i32::from(cb_row_q7[1]));

        sum2_q24 = neg_x_x_q24[2] + xx_q17[13] * i32::from(cb_row_q7[3]);
        sum2_q24 += xx_q17[14] * i32::from(cb_row_q7[4]);
        sum2_q24 <<= 1;
        sum2_q24 += xx_q17[12] * i32::from(cb_row_q7[2]);
        sum1_q15 = smlawb(sum1_q15, sum2_q24, i32::from(cb_row_q7[2]));

        sum2_q24 = neg_x_x_q24[3] + xx_q17[19] * i32::from(cb_row_q7[4]);
        sum2_q24 <<= 1;
        sum2_q24 += xx_q17[18] * i32::from(cb_row_q7[3]);
        sum1_q15 = smlawb(sum1_q15, sum2_q24, i32::from(cb_row_q7[3]));

        sum2_q24 = neg_x_x_q24[4] << 1;
        sum2_q24 += xx_q17[24] * i32::from(cb_row_q7[4]);
        sum1_q15 = smlawb(sum1_q15, sum2_q24, i32::from(cb_row_q7[4]));

        if sum1_q15 >= 0 {
            let bits_res_q8 = smulbb(subfr_len as i32, lin2log(sum1_q15 + penalty) - (15 << 7));
            let bits_tot_q8 = bits_res_q8 + (u32::from(cl_q5[k]) << (3 - 1)) as i32;
            if bits_tot_q8 <= out.rate_dist_q8 {
                out.rate_dist_q8 = bits_tot_q8;
                out.res_nrg_q15 = sum1_q15 + penalty;
                out.ind = k as i8;
                out.gain_q7 = gain_tmp_q7;
            }
        }
    }
    out
}

// ============================================================================
// AVX2 nsq del_dec implementation
// Port of silk/x86/NSQ_del_dec_avx2.c
// ============================================================================

/// Returns the high 32 bits of each 64-bit lane.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_cvtepi64_epi32_high
#[target_feature(enable = "avx2")]
#[inline]
fn cvtepi64_epi32_high(num: __m256i) -> __m128i {
    _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
        num,
        _mm256_set_epi32(0, 0, 0, 0, 7, 5, 3, 1),
    ))
}

/// Returns the low 32 bits of each 64-bit lane.
#[target_feature(enable = "avx2")]
#[inline]
fn cvtepi64_epi32_low(num: __m256i) -> __m128i {
    cvtepi64_epi32_high(_mm256_slli_epi64::<32>(num))
}

/// Saturates `num` to an `i16`.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_sat16
#[inline]
fn sat16(num: i32) -> i16 {
    let num = if num > i32::from(i16::MAX) {
        i32::from(i16::MAX)
    } else {
        num
    };
    let num = if num < i32::from(i16::MIN) {
        i32::from(i16::MIN)
    } else {
        num
    };
    num as i16
}

/// Returns `(a * b) >> (bits + 16)` with rounding, for a product with 64 bits.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_sar_round_smulww
#[inline]
fn sar_round_smulww(a: i32, b: i32, bits: i32) -> i64 {
    debug_assert!(bits > 0 && bits < 63);
    // The scalar code truncates the product to 32 bits before it rounds, so the results differ when
    // that overflows.
    let t: i64 = i64::from(a) * i64::from(b);
    let total_bits = bits + 16;
    let round = (1u64 as i64) << (total_bits - 1);
    (t.wrapping_add(round)) >> total_bits
}

/// Returns `a + b`, saturated.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_add_sat32
#[inline]
fn add_sat32(a: i32, b: i32) -> i32 {
    match a.checked_add(b) {
        Some(sum) => sum,
        None => {
            if a >= 0 {
                i32::MAX
            } else {
                i32::MIN
            }
        }
    }
}

/// Shifts each lane right by `bits`, with rounding.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_srai_round_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_srai_round_epi32(a: __m128i, bits: i32) -> __m128i {
    debug_assert!(bits > 0 && bits < 31);
    let shifted = _mm_sra_epi32(a, _mm_cvtsi32_si128(bits - 1));
    _mm_srai_epi32(_mm_add_epi32(shifted, _mm_set1_epi32(1)), 1)
}

/// Adds with output saturated.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_add_sat_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_add_sat_epi32(a: __m128i, b: __m128i) -> __m128i {
    let r = _mm_add_epi32(a, b);
    // The sum overflows if its sign differs from both terms. `sat` is the limit on the side of `a`.
    let of = _mm_and_si128(_mm_xor_si128(a, r), _mm_xor_si128(b, r));
    let sat = _mm_add_epi32(_mm_srli_epi32(a, 31), _mm_set1_epi32(0x7FFFFFFF));
    _mm_blendv_epi8(r, sat, _mm_srai_epi32(of, 31))
}

/// Subtracts with output saturated.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_sub_sat_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_sub_sat_epi32(a: __m128i, b: __m128i) -> __m128i {
    let r = _mm_sub_epi32(a, b);
    // The difference overflows if its sign differs from `a` but not from `b`.
    let of = _mm_andnot_si128(_mm_xor_si128(b, r), _mm_xor_si128(a, r));
    let sat = _mm_add_epi32(_mm_srli_epi32(a, 31), _mm_set1_epi32(0x7FFFFFFF));
    _mm_blendv_epi8(r, sat, _mm_srai_epi32(of, 31))
}

/// Subtracts with output saturated.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm256_sub_sat_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm256_sub_sat_epi32(a: __m256i, b: __m256i) -> __m256i {
    let r = _mm256_sub_epi32(a, b);
    let of = _mm256_andnot_si256(_mm256_xor_si256(b, r), _mm256_xor_si256(a, r));
    let sat = _mm256_add_epi32(_mm256_srli_epi32(a, 31), _mm256_set1_epi32(0x7FFFFFFF));
    _mm256_blendv_epi8(r, sat, _mm256_srai_epi32(of, 31))
}

/// Limits each lane to the range between `limit1` and `limit2`, in any order.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_limit_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_limit_epi32(num: __m128i, limit1: i32, limit2: i32) -> __m128i {
    let lo = limit1.min(limit2);
    let hi = limit1.max(limit2);
    let num = _mm_min_epi32(num, _mm_set1_epi32(hi));
    _mm_max_epi32(num, _mm_set1_epi32(lo))
}

/// Returns `-num` for the lanes with `cond < 0`, and `num` for the others.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_sign_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_sign_epi32(num: __m128i, cond: __m128i) -> __m128i {
    _mm_sign_epi32(num, _mm_or_si128(cond, _mm_set1_epi32(1)))
}

/// Returns `-num` for the lanes with `cond < 0`, and `num` for the others.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm256_sign_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm256_sign_epi32(num: __m256i, cond: __m256i) -> __m256i {
    _mm256_sign_epi32(num, _mm256_or_si256(cond, _mm256_set1_epi32(1)))
}

/// Returns `(a * b) >> 16` for each lane.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_smulww_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_smulww_epi32(a: __m128i, b: i32) -> __m128i {
    cvtepi64_epi32_high(_mm256_slli_epi64(
        _mm256_mul_epi32(_mm256_cvtepi32_epi64(a), _mm256_set1_epi32(b)),
        16,
    ))
}

/// Returns `(a * b as i16) >> 16` for each lane.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_smulwb_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_smulwb_epi32(a: __m128i, b: i32) -> __m128i {
    cvtepi64_epi32_high(_mm256_mul_epi32(
        _mm256_cvtepi32_epi64(a),
        _mm256_set1_epi32(b << 16),
    ))
}

/// Returns `(a * b) >> 16` for the low halves of the 64-bit lanes.
///
/// `b_shifted` is `b` shifted left by 16.
#[target_feature(enable = "avx2")]
#[inline]
fn mm256_smulwb_epi64(a: __m256i, b_shifted: __m256i) -> __m256i {
    _mm256_srli_epi64::<32>(_mm256_mul_epi32(a, b_shifted))
}

/// Returns `a as i16 * b as i16` for each 32-bit lane.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm256_smulbb_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm256_smulbb_epi32(a: __m256i, b: __m256i) -> __m256i {
    let ff: i8 = -1; // 0xFF
    let msk = _mm256_set_epi8(
        ff, ff, ff, ff, ff, ff, ff, ff, 13, 12, 9, 8, 5, 4, 1, 0, ff, ff, ff, ff, ff, ff, ff, ff,
        13, 12, 9, 8, 5, 4, 1, 0,
    );
    let lo = _mm256_mullo_epi16(a, b);
    let hi = _mm256_mulhi_epi16(a, b);
    let lo = _mm256_shuffle_epi8(lo, msk);
    let hi = _mm256_shuffle_epi8(hi, msk);
    _mm256_unpacklo_epi16(lo, hi)
}

/// Reverses the order of the lanes.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm256_reverse_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm256_reverse_epi32(v: __m256i) -> __m256i {
    let v = _mm256_shuffle_epi32(v, 0x1B);
    _mm256_permute4x64_epi64(v, 0x4E)
}

/// Returns the sum of the lanes.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm256_hsum_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm256_hsum_epi32(v: __m256i) -> i32 {
    let sum = _mm_add_epi32(
        _mm256_extracti128_si256(v, 1),
        _mm256_extracti128_si256(v, 0),
    );
    let sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x4E));
    let sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0xB1));
    _mm_cvtsi128_si32(sum)
}

/// Returns the minimum of the lanes, in every lane.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_hmin_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_hmin_epi32(num: __m128i) -> __m128i {
    let num = _mm_min_epi32(num, _mm_shuffle_epi32(num, 0x4E));
    _mm_min_epi32(num, _mm_shuffle_epi32(num, 0xB1))
}

/// Returns the maximum of the lanes, in every lane.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_hmax_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_hmax_epi32(num: __m128i) -> __m128i {
    let num = _mm_max_epi32(num, _mm_shuffle_epi32(num, 0x4E));
    _mm_max_epi32(num, _mm_shuffle_epi32(num, 0xB1))
}

/// Returns the minimum of the lanes not set in `mask`, in every lane.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_mask_hmin_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_mask_hmin_epi32(num: __m128i, mask: __m128i) -> __m128i {
    let num = _mm_blendv_epi8(num, _mm_set1_epi32(i32::MAX), mask);
    mm_hmin_epi32(num)
}

/// Returns the maximum of the lanes not set in `mask`, in every lane.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm_mask_hmax_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm_mask_hmax_epi32(num: __m128i, mask: __m128i) -> __m128i {
    let num = _mm_blendv_epi8(num, _mm_set1_epi32(i32::MIN), mask);
    mm_hmax_epi32(num)
}

/// Returns the next pseudo-random number of each lane, like `rand`.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_mm256_rand_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn mm256_rand_epi32(seed: __m128i) -> __m128i {
    let seed = _mm_mullo_epi32(seed, _mm_set1_epi32(RAND_MULTIPLIER));
    _mm_add_epi32(seed, _mm_set1_epi32(RAND_INCREMENT))
}

/// Returns the index of the first lane with equal values in `a` and `b`.
///
/// At least one lane must be equal.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_index_of_first_equal_epi32
#[target_feature(enable = "avx2")]
#[inline]
fn index_of_first_equal_epi32(a: __m128i, b: __m128i) -> i32 {
    let mask = _mm_movemask_epi8(_mm_cmpeq_epi32(a, b)) as u32 & 0x1111;
    debug_assert!(mask != 0);
    mask.trailing_zeros() as i32 >> 2
}

/// Returns the byte shuffle selector to copy the lane `index` to every lane.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_index_to_selector
#[target_feature(enable = "avx2")]
#[inline]
fn index_to_selector(index: i32) -> __m128i {
    debug_assert!(index < 4);
    let index = index << 2;
    _mm_set_epi8(
        (index + 3) as i8,
        (index + 2) as i8,
        (index + 1) as i8,
        index as i8,
        (index + 3) as i8,
        (index + 2) as i8,
        (index + 1) as i8,
        index as i8,
        (index + 3) as i8,
        (index + 2) as i8,
        (index + 1) as i8,
        index as i8,
        (index + 3) as i8,
        (index + 2) as i8,
        (index + 1) as i8,
        index as i8,
    )
}

/// Returns the byte shuffle selector to keep every lane in place.
#[target_feature(enable = "avx2")]
#[inline]
fn identity_selector() -> __m128i {
    _mm_set_epi8(
        0xF, 0xE, 0xD, 0xC, 0xB, 0xA, 0x9, 0x8, 0x7, 0x6, 0x5, 0x4, 0x3, 0x2, 0x1, 0x0,
    )
}

/// Returns the lane of `num` chosen by the first 4 bytes of `selector`.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_select_winner
#[target_feature(enable = "avx2")]
#[inline]
fn select_winner(num: __m128i, selector: __m128i) -> i32 {
    _mm_cvtsi128_si32(_mm_shuffle_epi8(num, selector))
}

/// Computes the short-term prediction for 4 states at the same time.
///
/// `samples` has the oldest sample first, and `coefs_q28` its coefficient. The
/// coefficients are shifted left by 16.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_noise_shape_quantizer_short_prediction_x4
#[target_feature(enable = "avx2")]
#[inline]
fn noise_shape_quantizer_short_prediction_x4(
    samples: &[__m128i],
    coefs_q28: &[__m256i],
) -> __m128i {
    debug_assert!(coefs_q28.len() == 10 || coefs_q28.len() == 16);
    debug_assert_eq!(samples.len(), coefs_q28.len());

    // Avoids introducing a bias because smlawb() always rounds to -inf
    let mut out = _mm256_set1_epi32(coefs_q28.len() as i32 >> 1);
    for (&sample, &coef_q28) in samples.iter().zip(coefs_q28) {
        let product = _mm256_mul_epi32(_mm256_cvtepi32_epi64(sample), coef_q28);
        out = _mm256_add_epi32(out, product);
    }
    cvtepi64_epi32_high(out)
}

/// Subtracts the prediction with the coefficients `b` from `input` (LPC analysis filter).
///
/// `b` holds MA prediction coefficients in Q12. The filter always starts with
/// zero state, and the first `order` output samples are set to zero.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_LPC_analysis_filter_avx2
#[target_feature(enable = "avx2")]
fn lpc_analysis_filter_avx2(out: &mut [i16], input: &[i16], b: &[i16], len: usize, order: usize) {
    // The loads below read input[i - order..=i] for i < len, and b[..order].
    assert!((order == 10 || order == 16) && b.len() >= order);
    assert!(len <= order || len <= input.len());

    for i in order..len {
        let in_v = _mm256_cvtepi16_epi32(loadu_i16x8(input, i - 8));
        let b_v = _mm256_cvtepi16_epi32(loadu_i16x8(b, 0));
        let mut sum = _mm256_mullo_epi32(in_v, mm256_reverse_epi32(b_v));

        if order > 10 {
            let in_v = _mm256_cvtepi16_epi32(loadu_i16x8(input, i - 16));
            let b_v = _mm256_cvtepi16_epi32(loadu_i16x8(b, 8));
            let b_v = mm256_reverse_epi32(b_v);
            sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(in_v, b_v));
        } else {
            // order == 10: only need 2 more coefficients
            let in_v = _mm256_cvtepi16_epi32(_mm_cvtsi32_si128(read_i32_i16(input, i - 10)));
            let b_v = _mm256_cvtepi16_epi32(_mm_cvtsi32_si128(read_i32_i16(b, 8)));
            let b_v = _mm256_shuffle_epi32(b_v, 0x01);
            sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(in_v, b_v));
        }

        let out32_q12 = mm256_hsum_epi32(sum);

        // Subtract prediction: silk_LSHIFT(in[i], 12) - out32_q12
        let out32_q12 = (i32::from(input[i]) << 12).wrapping_sub(out32_q12);

        // Scale to Q0 with rounding
        let out32 = rshift_round(out32_q12, 12);

        // Saturate output
        out[i] = sat16(out32);
    }

    // Set first d output samples to zero
    for val in out.iter_mut().take(order) {
        *val = 0;
    }
}

/// Delayed values of one sample, with the 4 states in the lanes of each field.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:NSQ_del_dec_sample_struct
#[repr(C)]
#[derive(Copy, Clone, derive_more::Debug)]
struct NsqDelDecSampleAvx2 {
    #[debug(skip)]
    rand_state: __m128i,
    #[debug(skip)]
    q_q10: __m128i,
    #[debug(skip)]
    xq_q14: __m128i,
    #[debug(skip)]
    pred_q15: __m128i,
    #[debug(skip)]
    shape_q14: __m128i,
}

impl NsqDelDecSampleAvx2 {
    #[target_feature(enable = "sse2")]
    fn new_zeroed() -> Self {
        Self {
            rand_state: _mm_setzero_si128(),
            q_q10: _mm_setzero_si128(),
            xq_q14: _mm_setzero_si128(),
            pred_q15: _mm_setzero_si128(),
            shape_q14: _mm_setzero_si128(),
        }
    }
}

/// Delayed decision states, with the 4 states in the lanes of each field.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:NSQ_del_dec_struct
#[repr(C)]
#[derive(derive_more::Debug)]
struct NsqDelDecAvx2 {
    #[debug(skip)]
    s_lpc_q14: [__m128i; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
    lf_ar_q14: __m128i,
    seed: __m128i,
    seed_init: __m128i,
    rd_q10: __m128i,
    diff_q14: __m128i,
    /// The states are in the low halves of the 64-bit lanes, and the high halves are arbitrary.
    #[debug(skip)]
    s_ar2_q14: [__m256i; MAX_SHAPE_LPC_ORDER],
    #[debug(skip)]
    samples: [NsqDelDecSampleAvx2; DECISION_DELAY],
    /// For each delayed sample, the byte selector from its lanes to the current states.
    ///
    /// The delayed samples stay in place when a state is replaced, and only these change.
    #[debug(skip)]
    origins: [__m128i; DECISION_DELAY],
}

impl NsqDelDecAvx2 {
    #[target_feature(enable = "avx2")]
    fn new_zeroed() -> Self {
        Self {
            s_lpc_q14: [_mm_setzero_si128(); MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
            lf_ar_q14: _mm_setzero_si128(),
            seed: _mm_setzero_si128(),
            seed_init: _mm_setzero_si128(),
            rd_q10: _mm_setzero_si128(),
            diff_q14: _mm_setzero_si128(),
            s_ar2_q14: [_mm256_setzero_si256(); MAX_SHAPE_LPC_ORDER],
            samples: [NsqDelDecSampleAvx2::new_zeroed(); DECISION_DELAY],
            origins: [identity_selector(); DECISION_DELAY],
        }
    }
}

/// Quantizes one subframe with noise shaping, with 4 delayed decision states in parallel.
///
/// The lanes set in `mask_del_dec` are not in use.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_noise_shape_quantizer_del_dec_avx2
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn noise_shape_quantizer_del_dec_avx2(
    nsq: &mut NsqState,
    ps_del_dec: &mut NsqDelDecAvx2,
    signal_type: SignalType,
    x_q10: &[i32],
    pulses: &mut [i8],
    pulses_off: usize,
    pxq_off: usize,
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY],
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
    mask_del_dec: __m128i,
    smpl_buf_idx: &mut usize,
    decision_delay: usize,
) {
    let mut shp_lag_ptr_idx = nsq.s_ltp_shp_buf_idx - lag + HARM_SHAPE_FIR_TAPS / 2;
    let mut pred_lag_ptr_idx = nsq.s_ltp_buf_idx - lag + LTP_ORDER / 2;
    let gain_q10 = gain_q16 >> 6;
    let warping_q32 = _mm256_set1_epi32(warping_q16 << 16);
    let mut a_q28 = [_mm256_setzero_si256(); NSQ_LPC_BUF_LENGTH];
    let a_q28 = &mut a_q28[..predict_lpc_order];
    for (shifted, &a_q12) in a_q28.iter_mut().zip(a_q12.iter().rev()) {
        *shifted = _mm256_set1_epi32(i32::from(a_q12) << 16);
    }
    let mut ar_shp_q29 = [_mm256_setzero_si256(); MAX_SHAPE_LPC_ORDER];
    for (shifted, &ar_shp_q13) in ar_shp_q29.iter_mut().zip(ar_shp_q13) {
        *shifted = _mm256_set1_epi32(i32::from(ar_shp_q13) << 16);
    }

    for (_i, &x_q10_i) in x_q10.iter().take(length).enumerate() {
        // Long-term prediction
        let ltp_pred_q14: i32;
        if signal_type == SignalType::Voiced {
            let mut ltp = 2i32;
            // smulwb = (a * (i16)b) >> 16
            ltp = smlawb(ltp, s_ltp_q15[pred_lag_ptr_idx], i32::from(b_q14[0]));
            ltp = smlawb(ltp, s_ltp_q15[pred_lag_ptr_idx - 1], i32::from(b_q14[1]));
            ltp = smlawb(ltp, s_ltp_q15[pred_lag_ptr_idx - 2], i32::from(b_q14[2]));
            ltp = smlawb(ltp, s_ltp_q15[pred_lag_ptr_idx - 3], i32::from(b_q14[3]));
            ltp = smlawb(ltp, s_ltp_q15[pred_lag_ptr_idx - 4], i32::from(b_q14[4]));
            ltp_pred_q14 = ltp << 1; // Q13 -> Q14
            pred_lag_ptr_idx += 1;
        } else {
            ltp_pred_q14 = 0;
        }

        // Long-term shaping
        let n_ltp_q14: i32;
        if lag > 0 {
            let mut n = add_sat32(
                nsq.s_ltp_shp_q14[shp_lag_ptr_idx],
                nsq.s_ltp_shp_q14[shp_lag_ptr_idx - 2],
            );
            // smulwb
            n = smulwb(n, harm_shape_fir_packed_q14);
            // silk_SMULWT
            n = smlawt(
                n,
                nsq.s_ltp_shp_q14[shp_lag_ptr_idx - 1],
                harm_shape_fir_packed_q14,
            );
            n_ltp_q14 = ltp_pred_q14 - (n << 2); // Q12 -> Q14
            shp_lag_ptr_idx += 1;
        } else {
            n_ltp_q14 = 0;
        }

        // Generate dither
        ps_del_dec.seed = mm256_rand_epi32(ps_del_dec.seed);

        // Short-term prediction
        let lpc_pred_q14 = noise_shape_quantizer_short_prediction_x4(
            &ps_del_dec.s_lpc_q14[NSQ_LPC_BUF_LENGTH - a_q28.len() + _i..][..a_q28.len()],
            a_q28,
        );
        let lpc_pred_q14 = _mm_slli_epi32(lpc_pred_q14, 4); // Q10 -> Q14

        // Noise shape feedback
        debug_assert!(shaping_lpc_order > 0);
        debug_assert!(shaping_lpc_order & 1 == 0);
        // Output of lowpass section
        let mut tmp0 = _mm256_add_epi32(
            _mm256_cvtepi32_epi64(ps_del_dec.diff_q14),
            mm256_smulwb_epi64(ps_del_dec.s_ar2_q14[0], warping_q32),
        );
        // The products are summed in the high halves of the lanes
        let mut n_ar_q11 = _mm256_set1_epi32(shaping_lpc_order as i32 >> 1);
        for j in 0..shaping_lpc_order - 1 {
            let tmp1 = ps_del_dec.s_ar2_q14[j];
            ps_del_dec.s_ar2_q14[j] = tmp0;
            n_ar_q11 = _mm256_add_epi32(n_ar_q11, _mm256_mul_epi32(tmp0, ar_shp_q29[j]));
            tmp0 = _mm256_add_epi32(
                tmp1,
                mm256_smulwb_epi64(
                    _mm256_sub_epi32(ps_del_dec.s_ar2_q14[j + 1], tmp0),
                    warping_q32,
                ),
            );
        }
        ps_del_dec.s_ar2_q14[shaping_lpc_order - 1] = tmp0;
        n_ar_q11 = _mm256_add_epi32(
            n_ar_q11,
            _mm256_mul_epi32(tmp0, ar_shp_q29[shaping_lpc_order - 1]),
        );

        let mut n_ar_q14 = cvtepi64_epi32_high(n_ar_q11);
        n_ar_q14 = _mm_slli_epi32(n_ar_q14, 1); // Q11 -> Q12
        n_ar_q14 = _mm_add_epi32(n_ar_q14, mm_smulwb_epi32(ps_del_dec.lf_ar_q14, tilt_q14)); // Q12
        n_ar_q14 = _mm_slli_epi32(n_ar_q14, 2); // Q12 -> Q14

        let tmp0_lf = mm_smulwb_epi32(ps_del_dec.samples[*smpl_buf_idx].shape_q14, lf_shp_q14);
        let tmp1_lf = mm_smulwb_epi32(ps_del_dec.lf_ar_q14, lf_shp_q14 >> 16);
        let n_lf_q14 = _mm_add_epi32(tmp0_lf, tmp1_lf); // Q12
        let n_lf_q14 = _mm_slli_epi32(n_lf_q14, 2); // Q12 -> Q14

        // r = x[_i] - LTP_pred - LPC_pred + n_AR + n_Tilt + n_LF + n_LTP
        let tmp0 = mm_add_sat_epi32(n_ar_q14, n_lf_q14); // Q14
        let tmp1 = _mm_add_epi32(_mm_set1_epi32(n_ltp_q14), lpc_pred_q14); // Q14
        let tmp0 = mm_sub_sat_epi32(tmp1, tmp0); // Q14
        let tmp0 = mm_srai_round_epi32(tmp0, 4); // Q10

        let r_q10 = _mm_sub_epi32(_mm_set1_epi32(x_q10_i), tmp0);

        // Flip sign depending on dither
        let r_q10 = mm_sign_epi32(r_q10, ps_del_dec.seed);
        let r_q10 = mm_limit_epi32(r_q10, -(31 << 10), 30 << 10);

        // Find two quantization level candidates and measure their rate-distortion
        let mut q1_q10 = _mm_sub_epi32(r_q10, _mm_set1_epi32(offset_q10));
        let mut q1_q0 = _mm_srai_epi32(q1_q10, 10);
        if lambda_q10 > 2048 {
            // For aggressive RDO
            let tmp0 = _mm_sub_epi32(_mm_abs_epi32(q1_q10), _mm_set1_epi32(lambda_q10 / 2 - 512));
            q1_q0 = _mm_srai_epi32(q1_q10, 31);
            let tmp1 = _mm_cmpgt_epi32(tmp0, _mm_setzero_si128());
            let tmp0 = _mm_srai_epi32(mm_sign_epi32(tmp0, q1_q10), 10);
            q1_q0 = _mm_blendv_epi8(q1_q0, tmp0, tmp1);
        }

        let tmp0 = _mm_sign_epi32(_mm_set1_epi32(QUANT_LEVEL_ADJUST_Q10), q1_q0);
        q1_q10 = _mm_sub_epi32(_mm_slli_epi32(q1_q0, 10), tmp0);
        q1_q10 = _mm_add_epi32(q1_q10, _mm_set1_epi32(offset_q10));

        // check if q1_q0 is 0 or -1
        let tmp0 = _mm_add_epi32(_mm_srli_epi32(q1_q0, 31), q1_q0);
        let tmp1 = _mm_cmpeq_epi32(tmp0, _mm_setzero_si128());
        let tmp0 = _mm_blendv_epi8(
            _mm_set1_epi32(1024),
            _mm_set1_epi32(1024 - QUANT_LEVEL_ADJUST_Q10),
            tmp1,
        );
        let q2_q10 = _mm_add_epi32(q1_q10, tmp0);
        let q_q10 = _mm256_set_m128i(q2_q10, q1_q10);

        let rr_q10 = _mm256_sub_epi32(_mm256_broadcastsi128_si256(r_q10), q_q10);
        let mut rd_q10 = _mm256_abs_epi32(q_q10);
        let rr_q10 = mm256_smulbb_epi32(rr_q10, rr_q10);
        rd_q10 = mm256_smulbb_epi32(rd_q10, _mm256_set1_epi32(lambda_q10));
        let mut rd_q10 = _mm256_add_epi32(rd_q10, rr_q10);
        rd_q10 = _mm256_srai_epi32(rd_q10, 10);

        let mask = _mm256_broadcastsi128_si256(_mm_cmplt_epi32(
            _mm256_extracti128_si256(rd_q10, 0),
            _mm256_extracti128_si256(rd_q10, 1),
        ));
        // The low half of each `ss` vector holds the better candidate of every state, and the high
        // half the other one.
        let mut ss_rd_q10 = _mm256_add_epi32(
            _mm256_broadcastsi128_si256(ps_del_dec.rd_q10),
            _mm256_blendv_epi8(_mm256_permute2x128_si256(rd_q10, rd_q10, 0x1), rd_q10, mask),
        );
        let mut ss_q_q10 =
            _mm256_blendv_epi8(_mm256_permute2x128_si256(q_q10, q_q10, 0x1), q_q10, mask);

        // Quantized excitation
        let mut exc_q14 = mm256_sign_epi32(
            _mm256_slli_epi32(ss_q_q10, 4),
            _mm256_broadcastsi128_si256(ps_del_dec.seed),
        );

        // Add predictions
        exc_q14 = _mm256_add_epi32(exc_q14, _mm256_set1_epi32(ltp_pred_q14));
        let mut ss_lpc_exc_q14 = _mm256_slli_epi32(exc_q14, 1);
        let mut ss_xq_q14 = _mm256_add_epi32(exc_q14, _mm256_broadcastsi128_si256(lpc_pred_q14));

        // Update states
        let mut ss_diff_q14 = _mm256_sub_epi32(ss_xq_q14, _mm256_set1_epi32(x_q10_i << 4));
        let mut ss_lf_ar_q14 = _mm256_sub_epi32(ss_diff_q14, _mm256_broadcastsi128_si256(n_ar_q14));
        let mut ss_s_ltp_shp_q14 =
            mm256_sub_sat_epi32(ss_lf_ar_q14, _mm256_broadcastsi128_si256(n_lf_q14));

        // Update buffer indices
        *smpl_buf_idx = (*smpl_buf_idx + DECISION_DELAY - 1) % DECISION_DELAY;
        let last_smple_idx = (*smpl_buf_idx + decision_delay) % DECISION_DELAY;

        // Copy last sample fields to avoid borrow conflicts when mutating ps_del_dec.samples below
        let last_rand_state = _mm_shuffle_epi8(
            ps_del_dec.samples[last_smple_idx].rand_state,
            ps_del_dec.origins[last_smple_idx],
        );
        let last_q_q10 = ps_del_dec.samples[last_smple_idx].q_q10;
        let last_xq_q14 = ps_del_dec.samples[last_smple_idx].xq_q14;
        let last_shape_q14 = ps_del_dec.samples[last_smple_idx].shape_q14;
        let last_pred_q15 = ps_del_dec.samples[last_smple_idx].pred_q15;

        // Find winner
        let rdmin_q10 = mm_mask_hmin_epi32(_mm256_castsi256_si128(ss_rd_q10), mask_del_dec);
        let winner_selector = index_to_selector(index_of_first_equal_epi32(
            rdmin_q10,
            _mm256_castsi256_si128(ss_rd_q10),
        ));

        // Increase RD values of expired states
        let winner_rand_state = _mm_shuffle_epi8(last_rand_state, winner_selector);

        ss_rd_q10 = _mm256_blendv_epi8(
            _mm256_add_epi32(ss_rd_q10, _mm256_set1_epi32(i32::MAX >> 4)),
            ss_rd_q10,
            _mm256_broadcastsi128_si256(_mm_cmpeq_epi32(last_rand_state, winner_rand_state)),
        );

        // Find worst in first set
        let rdmax_q10 = mm_mask_hmax_epi32(_mm256_extracti128_si256(ss_rd_q10, 0), mask_del_dec);
        // Find best in second set
        let rdmin_q10 = mm_mask_hmin_epi32(_mm256_extracti128_si256(ss_rd_q10, 1), mask_del_dec);

        // Replace a state if best from second set outperforms worst in first set
        let cmp_tmp = _mm_cmplt_epi32(rdmin_q10, rdmax_q10);
        if _mm_test_all_zeros(cmp_tmp, cmp_tmp) == 0 {
            let rdmax_ind =
                index_of_first_equal_epi32(rdmax_q10, _mm256_extracti128_si256(ss_rd_q10, 0));
            let rdmin_ind =
                index_of_first_equal_epi32(rdmin_q10, _mm256_extracti128_si256(ss_rd_q10, 1));
            let tmp1 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(
                (0xFFu32 << ((rdmax_ind as u32) << 3)) as i32,
            ));
            let tmp0 = _mm_blendv_epi8(identity_selector(), index_to_selector(rdmin_ind), tmp1);
            for s_lpc_q14 in &mut ps_del_dec.s_lpc_q14[_i..][..NSQ_LPC_BUF_LENGTH] {
                *s_lpc_q14 = _mm_shuffle_epi8(*s_lpc_q14, tmp0);
            }
            ps_del_dec.seed = _mm_shuffle_epi8(ps_del_dec.seed, tmp0);
            ps_del_dec.seed_init = _mm_shuffle_epi8(ps_del_dec.seed_init, tmp0);
            let ar2_mask = _mm256_cvtepi32_epi64(_mm_blendv_epi8(
                _mm_set_epi32(0x6, 0x4, 0x2, 0x0),
                _mm_set1_epi32(rdmin_ind << 1),
                tmp1,
            ));
            for s_ar2_q14 in &mut ps_del_dec.s_ar2_q14 {
                *s_ar2_q14 = _mm256_permutevar8x32_epi32(*s_ar2_q14, ar2_mask);
            }
            for origin in &mut ps_del_dec.origins {
                *origin = _mm_shuffle_epi8(*origin, tmp0);
            }
            let perm_mask = _mm256_castsi128_si256(_mm_blendv_epi8(
                _mm_set_epi32(0x3, 0x2, 0x1, 0x0),
                _mm_set1_epi32(rdmin_ind + 4),
                tmp1,
            ));
            ss_q_q10 = _mm256_permutevar8x32_epi32(ss_q_q10, perm_mask);
            ss_rd_q10 = _mm256_permutevar8x32_epi32(ss_rd_q10, perm_mask);
            ss_xq_q14 = _mm256_permutevar8x32_epi32(ss_xq_q14, perm_mask);
            ss_lf_ar_q14 = _mm256_permutevar8x32_epi32(ss_lf_ar_q14, perm_mask);
            ss_diff_q14 = _mm256_permutevar8x32_epi32(ss_diff_q14, perm_mask);
            ss_s_ltp_shp_q14 = _mm256_permutevar8x32_epi32(ss_s_ltp_shp_q14, perm_mask);
            ss_lpc_exc_q14 = _mm256_permutevar8x32_epi32(ss_lpc_exc_q14, perm_mask);
        }

        // Write samples from winner to output and long-term filter states
        if subfr > 0 || _i >= decision_delay {
            // As in C, the origin is read after the replacement of a state.
            let winner_selector =
                _mm_shuffle_epi8(ps_del_dec.origins[last_smple_idx], winner_selector);
            pulses[pulses_off + _i - decision_delay] =
                rshift_round(select_winner(last_q_q10, winner_selector), 10) as i8;
            nsq.xq[pxq_off + _i - decision_delay] = sat16(sar_round_smulww(
                select_winner(last_xq_q14, winner_selector),
                delayed_gain_q10[last_smple_idx],
                8,
            ) as i32);
            nsq.s_ltp_shp_q14[nsq.s_ltp_shp_buf_idx - decision_delay] =
                select_winner(last_shape_q14, winner_selector);
            s_ltp_q15[nsq.s_ltp_buf_idx - decision_delay] =
                select_winner(last_pred_q15, winner_selector);
        }
        nsq.s_ltp_shp_buf_idx += 1;
        nsq.s_ltp_buf_idx += 1;

        // Update states
        let ps_sample = &mut ps_del_dec.samples[*smpl_buf_idx];
        ps_del_dec.seed = _mm_add_epi32(
            ps_del_dec.seed,
            mm_srai_round_epi32(_mm256_castsi256_si128(ss_q_q10), 10),
        );
        ps_del_dec.lf_ar_q14 = _mm256_castsi256_si128(ss_lf_ar_q14);
        ps_del_dec.diff_q14 = _mm256_castsi256_si128(ss_diff_q14);
        ps_del_dec.s_lpc_q14[_i + NSQ_LPC_BUF_LENGTH] = _mm256_castsi256_si128(ss_xq_q14);
        ps_del_dec.rd_q10 = _mm256_castsi256_si128(ss_rd_q10);
        ps_sample.xq_q14 = _mm256_castsi256_si128(ss_xq_q14);
        ps_sample.q_q10 = _mm256_castsi256_si128(ss_q_q10);
        ps_sample.pred_q15 = _mm256_castsi256_si128(ss_lpc_exc_q14);
        ps_sample.shape_q14 = _mm256_castsi256_si128(ss_s_ltp_shp_q14);
        ps_sample.rand_state = ps_del_dec.seed;
        ps_del_dec.origins[*smpl_buf_idx] = identity_selector();
        delayed_gain_q10[*smpl_buf_idx] = gain_q10;
    }

    // Update LPC states
    for ii in 0..NSQ_LPC_BUF_LENGTH {
        ps_del_dec.s_lpc_q14[ii] = ps_del_dec.s_lpc_q14[length + ii];
    }
}

/// Scales the input and the states like `nsq_del_dec_scale_states_scalar`, with AVX2.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_nsq_del_dec_scale_states_avx2
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn nsq_del_dec_scale_states_avx2(
    ps_enc_c: &NsqConfig,
    nsq: &mut NsqState,
    ps_del_dec: &mut NsqDelDecAvx2,
    x16: &[i16],
    x_sc_q10: &mut [i32],
    s_ltp: &[i16],
    s_ltp_q15: &mut [i32],
    subfr: usize,
    ltp_scale_q14: i32,
    gains_q16: &[i32],
    pitch_l: &[usize],
    signal_type: SignalType,
    decision_delay: usize,
) {
    // The raw loads and stores below cover x16[..subfr_length] and x_sc_q10[..subfr_length].
    assert!(x16.len() >= ps_enc_c.subfr_length && x_sc_q10.len() >= ps_enc_c.subfr_length);
    let lag = pitch_l[subfr];
    let mut inv_gain_q31 = inverse32_varq(gains_q16[subfr].max(1), 47);

    // Scale input
    let inv_gain_q26 = rshift_round(inv_gain_q31, 5);
    let subfr_len = ps_enc_c.subfr_length;
    let mut xs = x16[..subfr_len].chunks_exact(4);
    let mut outs = x_sc_q10[..subfr_len].chunks_exact_mut(4);
    for (x4, out4) in xs.by_ref().zip(outs.by_ref()) {
        let x = _mm256_cvtepi16_epi64(loadl_i16x4(x4, 0));
        let x = _mm256_slli_epi64(_mm256_mul_epi32(x, _mm256_set1_epi32(inv_gain_q26)), 16);
        storeu_i32x4(out4, 0, cvtepi64_epi32_high(x));
    }
    for (x, out) in xs.remainder().iter().zip(outs.into_remainder()) {
        *out = smulww(i32::from(*x), inv_gain_q26);
    }

    // After a rewhitening, the LTP state has no gain yet.
    if nsq.rewhite_flag {
        if subfr == 0 {
            // Do LTP downscaling
            // silk_LSHIFT(smulwb(inv_gain_q31, ltp_scale_q14), 2)
            inv_gain_q31 = smulwb(inv_gain_q31, ltp_scale_q14) << 2;
        }
        let start = nsq.s_ltp_buf_idx - lag - LTP_ORDER / 2;
        let end = nsq.s_ltp_buf_idx;
        for jj in start..end {
            s_ltp_q15[jj] = smulwb(inv_gain_q31, i32::from(s_ltp[jj]));
        }
    }

    // Adjust for changing gain
    if gains_q16[subfr] != nsq.prev_gain_q16 {
        let gain_adj_q16 = div32_varq(nsq.prev_gain_q16, gains_q16[subfr], 16);

        // Scale long-term shaping state
        assert!(nsq.s_ltp_shp_buf_idx >= ps_enc_c.ltp_mem_length);
        assert!(nsq.s_ltp_shp_buf_idx <= nsq.s_ltp_shp_q14.len());
        let shp_start = nsq.s_ltp_shp_buf_idx - ps_enc_c.ltp_mem_length;
        let shp_end = nsq.s_ltp_shp_buf_idx;
        let mut shp = nsq.s_ltp_shp_q14[shp_start..shp_end].chunks_exact_mut(4);
        for v4 in shp.by_ref() {
            storeu_i32x4(v4, 0, mm_smulww_epi32(loadu_i32x4(v4, 0), gain_adj_q16));
        }
        for v in shp.into_remainder() {
            *v = smulww(*v, gain_adj_q16);
        }

        // Scale long-term prediction state
        if signal_type == SignalType::Voiced && !nsq.rewhite_flag {
            let start = nsq.s_ltp_buf_idx - lag - LTP_ORDER / 2;
            let end = nsq.s_ltp_buf_idx - decision_delay;
            for val in s_ltp_q15[start..end].iter_mut() {
                *val = smulww(*val, gain_adj_q16);
            }
        }

        // Scale scalar states (SoA vectors)
        ps_del_dec.lf_ar_q14 = mm_smulww_epi32(ps_del_dec.lf_ar_q14, gain_adj_q16);
        ps_del_dec.diff_q14 = mm_smulww_epi32(ps_del_dec.diff_q14, gain_adj_q16);

        // Scale short-term prediction and shaping states
        for jj in 0..NSQ_LPC_BUF_LENGTH {
            ps_del_dec.s_lpc_q14[jj] = mm_smulww_epi32(ps_del_dec.s_lpc_q14[jj], gain_adj_q16);
        }
        for jj in 0..DECISION_DELAY {
            ps_del_dec.samples[jj].pred_q15 =
                mm_smulww_epi32(ps_del_dec.samples[jj].pred_q15, gain_adj_q16);
            ps_del_dec.samples[jj].shape_q14 =
                mm_smulww_epi32(ps_del_dec.samples[jj].shape_q14, gain_adj_q16);
        }
        for jj in 0..MAX_SHAPE_LPC_ORDER {
            ps_del_dec.s_ar2_q14[jj] = _mm256_srli_epi64::<16>(_mm256_mul_epi32(
                ps_del_dec.s_ar2_q14[jj],
                _mm256_set1_epi32(gain_adj_q16),
            ));
        }

        // Save inverse gain
        nsq.prev_gain_q16 = gains_q16[subfr];
    }
}

/// Quantizes a frame like `nsq_del_dec_scalar`, with AVX2.
///
/// This works for up to 4 states. With one or two, it can be slower than the
/// scalar function on some AMD Zen CPUs.
// Upstream C: silk/x86/NSQ_del_dec_avx2.c:silk_NSQ_del_dec_avx2
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn nsq_del_dec_avx2(
    ps_enc_c: &NsqConfig,
    nsq: &mut NsqState,
    ps_indices: &mut SideInfoIndices,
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
    use crate::silk::constants::MAX_LPC_ORDER;

    let ltp_mem_len = ps_enc_c.ltp_mem_length;
    let frame_len = ps_enc_c.frame_length;
    let subfr_len = ps_enc_c.subfr_length;

    // Build mask_del_dec: lanes beyond n_states_delayed_decision get masked out
    let mask_del_dec = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(
        (0xFFFFFF00u32 << ((ps_enc_c.n_states_delayed_decision as u32 - 1) << 3)) as i32,
    ));

    // Set unvoiced lag to the previous one
    let mut lag = nsq.lag_prev;

    debug_assert!(nsq.prev_gain_q16 != 0);

    let mut ps_del_dec = NsqDelDecAvx2::new_zeroed();
    ps_del_dec.seed = _mm_and_si128(
        _mm_add_epi32(
            _mm_set_epi32(3, 2, 1, 0),
            _mm_set1_epi32(i32::from(ps_indices.seed)),
        ),
        _mm_set1_epi32(3),
    );
    ps_del_dec.seed_init = ps_del_dec.seed;
    ps_del_dec.rd_q10 = _mm_setzero_si128();
    ps_del_dec.lf_ar_q14 = _mm_set1_epi32(nsq.s_lf_ar_shp_q14);
    ps_del_dec.diff_q14 = _mm_set1_epi32(nsq.s_diff_shp_q14);
    ps_del_dec.samples[0].shape_q14 = _mm_set1_epi32(nsq.s_ltp_shp_q14[ltp_mem_len - 1]);
    for ii in 0..NSQ_LPC_BUF_LENGTH {
        ps_del_dec.s_lpc_q14[ii] = _mm_set1_epi32(nsq.s_lpc_q14[ii]);
    }
    for ii in 0..MAX_SHAPE_LPC_ORDER {
        ps_del_dec.s_ar2_q14[ii] = _mm256_set1_epi32(nsq.s_ar2_q14[ii]);
    }

    let offset_q10 = ps_indices.quant_offset_q10();
    let mut smpl_buf_idx: usize = 0;

    let mut decision_delay = DECISION_DELAY.min(subfr_len);

    // For voiced frames limit the decision delay
    if ps_indices.signal_type == SignalType::Voiced {
        for &pl in pitch_l.iter().take(ps_enc_c.nb_subfr) {
            decision_delay = decision_delay.min(pl - LTP_ORDER / 2 - 1);
        }
    } else if lag > 0 {
        decision_delay = decision_delay.min(lag - LTP_ORDER / 2 - 1);
    }

    let lsf_interpolation_flag: usize = if i32::from(ps_indices.nlsf_interp_coef_q2) == 4 {
        0
    } else {
        1
    };

    let mut s_ltp_q15 = [0i32; 2 * MAX_FRAME_LENGTH];
    let s_ltp_q15 = &mut s_ltp_q15[..ltp_mem_len + frame_len];
    let mut s_ltp = [0i16; 2 * MAX_FRAME_LENGTH];
    let s_ltp = &mut s_ltp[..ltp_mem_len + frame_len];
    let mut x_sc_q10 = [0i32; MAX_SUB_FRAME_LENGTH];
    let mut delayed_gain_q10 = [0i32; DECISION_DELAY];

    let mut pxq_off: usize = ltp_mem_len;
    nsq.s_ltp_shp_buf_idx = ltp_mem_len;
    nsq.s_ltp_buf_idx = ltp_mem_len;
    let mut subfr: usize = 0;
    let mut x16_off: usize = 0;
    let mut pulses_off: usize = 0;

    for k in 0..ps_enc_c.nb_subfr {
        let a_q12_off = ((k >> 1) | (1 - lsf_interpolation_flag)) * MAX_LPC_ORDER;
        let a_q12 = &pred_coef_q12[a_q12_off..a_q12_off + ps_enc_c.predict_lpc_order];
        let b_q14_off = k * LTP_ORDER;
        let b_q14 = &ltp_coef_q14[b_q14_off..b_q14_off + LTP_ORDER];
        let ar_shp_off = k * MAX_SHAPE_LPC_ORDER;
        let ar_shp_q13 = &ar_q13[ar_shp_off..ar_shp_off + ps_enc_c.shaping_lpc_order];

        // Noise shape parameters
        debug_assert!(harm_shape_gain_q14[k] >= 0);
        let mut harm_shape_fir_packed_q14: i32 = harm_shape_gain_q14[k] >> 2;
        harm_shape_fir_packed_q14 |= (harm_shape_gain_q14[k] >> 1) << 16;

        nsq.rewhite_flag = false;
        if ps_indices.signal_type == SignalType::Voiced {
            lag = pitch_l[k];

            // Re-whitening
            if k & (3 ^ (lsf_interpolation_flag << 1)) == 0 {
                if k == 2 {
                    // RESET DELAYED DECISIONS
                    let rdmin_q10 = mm_mask_hmin_epi32(ps_del_dec.rd_q10, mask_del_dec);
                    let winner_ind = index_of_first_equal_epi32(rdmin_q10, ps_del_dec.rd_q10);
                    let winner_selector = index_to_selector(winner_ind);
                    ps_del_dec.rd_q10 = _mm_add_epi32(
                        ps_del_dec.rd_q10,
                        _mm_blendv_epi8(
                            _mm_set1_epi32(i32::MAX >> 4),
                            _mm_setzero_si128(),
                            _mm_cvtepi8_epi32(_mm_cvtsi32_si128(
                                (0xFFu32 << ((winner_ind as u32) << 3)) as i32,
                            )),
                        ),
                    );

                    // Copy final part of signals from winner state to output
                    let mut last_smple_idx = smpl_buf_idx + decision_delay;
                    for ii in 0..decision_delay {
                        last_smple_idx = (last_smple_idx + DECISION_DELAY - 1) % DECISION_DELAY;
                        let ps_sample = &ps_del_dec.samples[last_smple_idx];
                        let winner_selector =
                            _mm_shuffle_epi8(ps_del_dec.origins[last_smple_idx], winner_selector);
                        pulses[pulses_off + ii - decision_delay] =
                            rshift_round(select_winner(ps_sample.q_q10, winner_selector), 10) as i8;
                        nsq.xq[pxq_off + ii - decision_delay] = sat16(sar_round_smulww(
                            select_winner(ps_sample.xq_q14, winner_selector),
                            gains_q16[1],
                            14,
                        )
                            as i32);
                        nsq.s_ltp_shp_q14[nsq.s_ltp_shp_buf_idx + ii - decision_delay] =
                            select_winner(ps_sample.shape_q14, winner_selector);
                    }

                    subfr = 0;
                }

                // Rewhiten with new a coefs
                let start_idx = ltp_mem_len - lag - ps_enc_c.predict_lpc_order - LTP_ORDER / 2;
                debug_assert!(start_idx > 0);

                lpc_analysis_filter_avx2(
                    &mut s_ltp[start_idx..],
                    &nsq.xq[(start_idx + k * subfr_len)..],
                    a_q12,
                    ltp_mem_len - start_idx,
                    ps_enc_c.predict_lpc_order,
                );

                nsq.s_ltp_buf_idx = ltp_mem_len;
                nsq.rewhite_flag = true;
            }
        }

        nsq_del_dec_scale_states_avx2(
            ps_enc_c,
            nsq,
            &mut ps_del_dec,
            &x16[x16_off..x16_off + subfr_len],
            &mut x_sc_q10[..subfr_len],
            s_ltp,
            s_ltp_q15,
            k,
            ltp_scale_q14,
            gains_q16,
            pitch_l,
            ps_indices.signal_type,
            decision_delay,
        );

        let fresh_subfr = subfr;
        subfr += 1;

        noise_shape_quantizer_del_dec_avx2(
            nsq,
            &mut ps_del_dec,
            ps_indices.signal_type,
            &x_sc_q10[..subfr_len],
            pulses,
            pulses_off,
            pxq_off,
            s_ltp_q15,
            &mut delayed_gain_q10,
            a_q12,
            b_q14,
            ar_shp_q13,
            lag,
            harm_shape_fir_packed_q14,
            tilt_q14[k],
            lf_shp_q14[k],
            gains_q16[k],
            lambda_q10,
            offset_q10,
            subfr_len,
            fresh_subfr,
            ps_enc_c.shaping_lpc_order,
            ps_enc_c.predict_lpc_order,
            ps_enc_c.warping_q16,
            mask_del_dec,
            &mut smpl_buf_idx,
            decision_delay,
        );

        x16_off += subfr_len;
        pulses_off += subfr_len;
        pxq_off += subfr_len;
    }

    // Find winner
    let rdmin_q10 = mm_mask_hmin_epi32(ps_del_dec.rd_q10, mask_del_dec);
    let winner_selector =
        index_to_selector(index_of_first_equal_epi32(rdmin_q10, ps_del_dec.rd_q10));

    // Copy final part of signals from winner state to output
    ps_indices.seed = select_winner(ps_del_dec.seed_init, winner_selector) as i8;
    let mut last_smple_idx = smpl_buf_idx + decision_delay;
    let gain_q10 = gains_q16[ps_enc_c.nb_subfr - 1] >> 6;
    for ii in 0..decision_delay {
        last_smple_idx = (last_smple_idx + DECISION_DELAY - 1) % DECISION_DELAY;
        let ps_sample = &ps_del_dec.samples[last_smple_idx];
        let winner_selector = _mm_shuffle_epi8(ps_del_dec.origins[last_smple_idx], winner_selector);

        pulses[pulses_off + ii - decision_delay] =
            rshift_round(select_winner(ps_sample.q_q10, winner_selector), 10) as i8;
        nsq.xq[pxq_off + ii - decision_delay] = sat16(sar_round_smulww(
            select_winner(ps_sample.xq_q14, winner_selector),
            gain_q10,
            8,
        ) as i32);
        nsq.s_ltp_shp_q14[nsq.s_ltp_shp_buf_idx + ii - decision_delay] =
            select_winner(ps_sample.shape_q14, winner_selector);
    }
    for ii in 0..NSQ_LPC_BUF_LENGTH {
        nsq.s_lpc_q14[ii] = select_winner(ps_del_dec.s_lpc_q14[ii], winner_selector);
    }
    for ii in 0..MAX_SHAPE_LPC_ORDER {
        let s_ar2_q14 = cvtepi64_epi32_low(ps_del_dec.s_ar2_q14[ii]);
        nsq.s_ar2_q14[ii] = select_winner(s_ar2_q14, winner_selector);
    }

    // Update states
    nsq.s_lf_ar_shp_q14 = select_winner(ps_del_dec.lf_ar_q14, winner_selector);
    nsq.s_diff_shp_q14 = select_winner(ps_del_dec.diff_q14, winner_selector);
    nsq.lag_prev = pitch_l[ps_enc_c.nb_subfr - 1];

    // Save quantized speech signal
    nsq.xq.copy_within(frame_len..frame_len + ltp_mem_len, 0);
    nsq.s_ltp_shp_q14
        .copy_within(frame_len..frame_len + ltp_mem_len, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::silk::lpc::lpc_analysis_filter;

    fn run_scalar_and_avx2(input: &[i16; 17], b: &[i16; 16]) -> Option<([i16; 17], [i16; 17])> {
        if !std::is_x86_feature_detected!("avx2") {
            return None;
        }
        let mut scalar = [0i16; 17];
        lpc_analysis_filter(&mut scalar, input, b);
        let mut avx2 = [0i16; 17];
        // SAFETY: runtime detection above found AVX2, the only feature this function enables.
        unsafe { lpc_analysis_filter_avx2(&mut avx2, input, b, 17, 16) };
        Some((scalar, avx2))
    }

    #[test]
    fn avx2_lpc_analysis_filter_rounds_like_scalar_near_i32_max() {
        // The prediction for sample 16 is 1000 - 2^31, so its Q12 residual is i32::MAX - 1000.
        let mut input = [0i16; 17];
        input[13..16].copy_from_slice(&[5, 32767, 32767]);
        let mut b = [0i16; 16];
        b[..3].copy_from_slice(&[-32768, -32768, -12907]);
        let Some((scalar, avx2)) = run_scalar_and_avx2(&input, &b) else {
            return;
        };
        assert_eq!(scalar[16], i16::MAX);
        assert_eq!(avx2, scalar);
    }

    #[test]
    fn avx2_lpc_analysis_filter_wraps_the_residual_like_scalar() {
        // Sample 16 in Q12 minus a prediction near -2^31 overflows an i32.
        let mut input = [0i16; 17];
        input[14..].copy_from_slice(&[32767, 32767, 32767]);
        let mut b = [0i16; 16];
        b[..2].copy_from_slice(&[-32768, -32768]);
        let Some((scalar, avx2)) = run_scalar_and_avx2(&input, &b) else {
            return;
        };
        assert_eq!(scalar[16], i16::MIN);
        assert_eq!(avx2, scalar);
    }
}
