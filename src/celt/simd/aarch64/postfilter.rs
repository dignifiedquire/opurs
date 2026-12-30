//! aarch64 NEON kernels of the pitch post-filter and the de-emphasis.
// Upstream C: `celt/arm/celt_neon_aarch64.S`

// Copyright (c) 2026 Lynne
// Ported and relicensed from FFmpeg, libavcodec/aarch64/opusdsp_neon.S
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// - Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//
// - Redistributions in binary form must reproduce the above copyright
// notice, this list of conditions and the following disclaimer in the
// documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
// OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
// LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
// NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

use core::arch::aarch64::*;

use crate::celt::{
    comb_filter::COMBFILTER_MINPERIOD,
    float_cast::SIG_SCALE,
    simd::neon::{ld1q, st1q},
};

/// Returns the 5 taps of 4 samples.
///
/// `taps0` holds the first tap of each sample, and `taps4` the last one, 4 samples later.
#[target_feature(enable = "neon")]
#[inline]
fn extract_taps(taps0: float32x4_t, taps4: float32x4_t) -> [float32x4_t; 5] {
    let taps1 = vextq_f32::<1>(taps0, taps4);
    let taps2 = vextq_f32::<2>(taps0, taps4);
    let taps3 = vextq_f32::<3>(taps0, taps4);
    [taps0, taps1, taps2, taps3, taps4]
}

/// Adds up the weighted taps of 4 samples.
///
/// The order of the additions decides the rounding.
#[target_feature(enable = "neon")]
#[inline]
fn sum_taps(
    [taps0, taps1, taps2, taps3, taps4]: [float32x4_t; 5],
    [g10, g11, g12]: [f32; 3],
) -> float32x4_t {
    let sum = vfmaq_n_f32(vmulq_n_f32(taps0, g12), taps4, g12);
    let sum = vfmaq_n_f32(sum, taps2, g10);
    vfmaq_n_f32(sum, vaddq_f32(taps3, taps1), g11)
}

/// Runs `comb_filter_const` with NEON.
// Upstream C: celt/arm/pitch_arm.h:comb_filter_const_neon
#[target_feature(enable = "neon")]
pub(crate) fn comb_filter_const_neon(
    y: &mut [f32],
    x: &[f32],
    x_start: usize,
    t: usize,
    gains: [f32; 3],
) {
    assert!(t >= COMBFILTER_MINPERIOD);
    let first_tap = x_start - t - 2;
    let (x_blocks, x_rest) = x[x_start..][..y.len()].as_chunks::<4>();
    let (tap_blocks, _) = x[first_tap + 4..].as_chunks::<4>();
    let (y_blocks, y_rest) = y.as_chunks_mut::<4>();
    let filled = y_blocks.len();
    let mut taps0 = ld1q(x, first_tap);
    for ((y, x), taps4) in y_blocks.iter_mut().zip(x_blocks).zip(tap_blocks) {
        let taps4 = ld1q(taps4, 0);
        let sum = sum_taps(extract_taps(taps0, taps4), gains);
        st1q(y, 0, vaddq_f32(ld1q(x, 0), sum));
        taps0 = taps4;
    }
    if !y_rest.is_empty() {
        let mut sums = [0.0; 4];
        let taps = extract_taps(taps0, ld1q(&tap_blocks[filled], 0));
        st1q(&mut sums, 0, sum_taps(taps, gains));
        for ((y, x), sum) in y_rest.iter_mut().zip(x_rest).zip(sums) {
            *y = x + sum;
        }
    }
}

/// Runs `comb_filter_const_inplace` with NEON.
// Upstream C: celt/arm/pitch_arm.h:comb_filter_const_neon
#[target_feature(enable = "neon")]
pub(crate) fn comb_filter_const_inplace_neon(
    buf: &mut [f32],
    start: usize,
    t: usize,
    gains: [f32; 3],
) {
    assert!(t >= COMBFILTER_MINPERIOD);
    let mut taps0 = ld1q(buf, start - t - 2);
    let mut i = start;
    while i < buf.len() {
        // The taps of the next `t - 2` samples are final, so a loop over them has no bounds checks.
        let (past, current) = buf.split_at_mut(i);
        let past = &past[i - t - 2..];
        let (blocks1, _) = past[1..].as_chunks::<4>();
        let (blocks2, _) = past[2..].as_chunks::<4>();
        let (blocks3, _) = past[3..].as_chunks::<4>();
        let (blocks4, _) = past[4..].as_chunks::<4>();
        let (blocks, rest) = current.as_chunks_mut::<4>();
        if blocks.is_empty() {
            let mut sums = [0.0; 4];
            let taps = extract_taps(taps0, ld1q(&blocks4[0], 0));
            st1q(&mut sums, 0, sum_taps(taps, gains));
            for (x, sum) in rest.iter_mut().zip(sums) {
                *x += sum;
            }
            return;
        }
        i += 4 * blocks.len().min(blocks4.len());
        let tap_blocks = blocks1.iter().zip(blocks2).zip(blocks3).zip(blocks4);
        for (y, (((taps1, taps2), taps3), taps4)) in blocks.iter_mut().zip(tap_blocks) {
            // For periods around 100, `extract_taps` takes 3 times as long on an Apple M4.
            let (taps1, taps2) = (ld1q(taps1, 0), ld1q(taps2, 0));
            let (taps3, taps4) = (ld1q(taps3, 0), ld1q(taps4, 0));
            let sum = sum_taps([taps0, taps1, taps2, taps3, taps4], gains);
            let x = ld1q(y, 0);
            st1q(y, 0, vaddq_f32(x, sum));
            taps0 = taps4;
        }
    }
}

/// Returns the weights of a sample in the output after it.
///
/// The last vector is `{c, c^2, c^3, c^4}` with `c = coef0`, the weights of a
/// sample in the 4 samples after it. Vector `i` of the first three is that
/// vector shifted right by `i + 1` lanes, and holds the weights of sample `i`
/// of a block of 4 in that block.
#[target_feature(enable = "neon")]
#[inline]
fn decay_weights(coef0: f32) -> [float32x4_t; 4] {
    let coef2 = coef0 * coef0;
    let zero = vdupq_n_f32(0.0);
    let decay = ld1q(&[coef0, coef2, coef0 * coef2, coef2 * coef2], 0);
    [
        vextq_f32::<3>(zero, decay),
        vextq_f32::<2>(zero, decay),
        vextq_f32::<1>(zero, decay),
        decay,
    ]
}

/// Returns what the filter state `m` adds to the next 4 samples, `{1, c, c^2, c^3} * m`.
#[target_feature(enable = "neon")]
#[inline]
fn spread_state(m: f32, [decay0, ..]: [float32x4_t; 4]) -> float32x4_t {
    vsetq_lane_f32::<0>(m, vmulq_n_f32(decay0, m))
}

/// Filters and scales 8 samples of one channel, and returns them with what they add to the next 4.
///
/// The order of the operations decides the rounding.
#[target_feature(enable = "neon")]
#[inline]
fn deemphasize_block(
    x: &[f32; 8],
    state: float32x4_t,
    [decay0, decay1, decay2, decay]: [float32x4_t; 4],
) -> ([float32x4_t; 2], float32x4_t) {
    let (x0, x4) = (ld1q(x, 0), ld1q(x, 4));
    let sum0 = vfmaq_laneq_f32::<0>(state, decay0, x0);
    let sum0 = vfmaq_laneq_f32::<1>(sum0, decay1, x0);
    let sum0 = vfmaq_laneq_f32::<2>(sum0, decay2, x0);
    let sum4 = vmulq_laneq_f32::<2>(decay2, x4);
    let sum4 = vfmaq_laneq_f32::<1>(sum4, decay1, x4);
    let sum4 = vfmaq_laneq_f32::<0>(sum4, decay0, x4);
    let y0 = vaddq_f32(x0, sum0);
    let y4 = vfmaq_laneq_f32::<3>(vaddq_f32(x4, sum4), decay, y0);
    let state = vmulq_laneq_f32::<3>(decay, y4);
    let scale = 1.0 / SIG_SCALE;
    ([vmulq_n_f32(y0, scale), vmulq_n_f32(y4, scale)], state)
}

/// Runs `deemphasis_mono` with NEON.
// Upstream C: celt/arm/pitch_arm.h:celt_deemphasis_neon
#[target_feature(enable = "neon")]
#[must_use]
pub(crate) fn deemphasis_mono_neon(x: &[f32], y: &mut [f32], coef0: f32, m: f32) -> f32 {
    let weights = decay_weights(coef0);
    let (x_blocks, x_tail) = x.as_chunks::<8>();
    let (y_blocks, y_tail) = y.as_chunks_mut::<8>();
    let mut state = spread_state(m, weights);
    for (x, y) in x_blocks.iter().zip(y_blocks) {
        let ([y0, y4], next) = deemphasize_block(x, state, weights);
        state = next;
        st1q(y, 0, y0);
        st1q(y, 4, y4);
    }
    let mut m = vgetq_lane_f32::<0>(state);
    for (x, y) in x_tail.iter().zip(y_tail) {
        let sum = x + m;
        m = coef0 * sum;
        *y = sum * (1.0 / SIG_SCALE);
    }
    m
}

/// Runs `deemphasis_stereo` with NEON.
// Upstream C: celt/arm/pitch_arm.h:deemphasis_stereo_simple_neon
#[cfg(not(feature = "qext"))]
#[target_feature(enable = "neon")]
pub(crate) fn deemphasis_stereo_neon(
    ch0: &[f32],
    ch1: &[f32],
    pcm: &mut [f32],
    coef0: f32,
    mem: &mut [f32; 2],
) {
    let weights = decay_weights(coef0);
    let (blocks0, tail0) = ch0.as_chunks::<8>();
    let (blocks1, tail1) = ch1.as_chunks::<8>();
    let (pcm_blocks, pcm_tail) = pcm.as_chunks_mut::<16>();
    let mut state0 = spread_state(mem[0], weights);
    let mut state1 = spread_state(mem[1], weights);
    for ((x0, x1), pcm) in blocks0.iter().zip(blocks1).zip(pcm_blocks) {
        let ([left0, left4], next0) = deemphasize_block(x0, state0, weights);
        let ([right0, right4], next1) = deemphasize_block(x1, state1, weights);
        (state0, state1) = (next0, next1);
        st1q(pcm, 0, vzip1q_f32(left0, right0));
        st1q(pcm, 4, vzip2q_f32(left0, right0));
        st1q(pcm, 8, vzip1q_f32(left4, right4));
        st1q(pcm, 12, vzip2q_f32(left4, right4));
    }
    let mut m0 = vgetq_lane_f32::<0>(state0);
    let mut m1 = vgetq_lane_f32::<0>(state1);
    let (pcm_tail, _) = pcm_tail.as_chunks_mut::<2>();
    for ((x0, x1), pcm) in tail0.iter().zip(tail1).zip(pcm_tail) {
        let (sum0, sum1) = (x0 + m0, x1 + m1);
        m0 = coef0 * sum0;
        m1 = coef0 * sum1;
        *pcm = [sum0 * (1.0 / SIG_SCALE), sum1 * (1.0 / SIG_SCALE)];
    }
    *mem = [m0, m1];
}
