//! The rotations and the FFT of the inverse MDCT with NEON.
//!
//! The FFT of `15 * M` points runs `M` transforms of 15 points and then 15 split-radix transforms
//! of `M` points. Each step repeats the operations of C's assembly in their order, with the same
//! fused ones, because the output has to be equal bit by bit.
//!
//! Upstream C: `celt/arm/celt_tx_neon.S`, `celt/arm/celt_mdct_tx.c`

// Copyright (c) 2026 Lynne
// Ported and relicensed from FFmpeg, libavutil/aarch64/tx_float_neon.S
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

use core::{arch::aarch64::*, array, f32::consts::FRAC_1_SQRT_2};

use num_complex::Complex;

use crate::celt::simd::neon::{ld1q, st1q};
use crate::celt::{fft::FftState, mdct::inverse_mdct_scalar};

const NEGATE_RE: [f32; 4] = [-1.0, 1.0, -1.0, 1.0];

/// The order in which a transform of 15 points takes its inputs, which are `M` values apart.
const ORDER_15: [usize; 15] = [10, 5, 0, 7, 4, 1, 13, 2, 14, 11, 8, 12, 9, 6, 3];

/// The cosines of `2 * pi * i / 32`.
///
/// Upstream C: celt/celt_tx_tables.c:celt_tx_tab_32
const TWIDDLES_32: [f32; 9] = [
    1.0,
    0.980_785_25,
    0.923_879_5,
    0.831_469_6,
    0.707_106_77,
    0.555_570_24,
    0.382_683_43,
    0.195_090_32,
    0.0,
];

/// The cosines of `2 * pi * i / 64`.
///
/// Upstream C: celt/celt_tx_tables.c:celt_tx_tab_64
const TWIDDLES_64: [f32; 17] = [
    1.0,
    0.995_184_7,
    0.980_785_25,
    0.956_940_35,
    0.923_879_5,
    0.881_921_3,
    0.831_469_6,
    0.773_010_43,
    0.707_106_77,
    0.634_393_3,
    0.555_570_24,
    0.471_396_74,
    0.382_683_43,
    0.290_284_66,
    0.195_090_32,
    0.098_017_14,
    0.0,
];

/// Two complex numbers.
type Pair = float32x4_t;

/// Rotates the coefficients, transforms them and rotates the result.
///
/// `input` holds two coefficients for each value of `out`, `stride` apart. `trig` holds the
/// cosines of the rotations and then the negated sines. The scalar code runs if no kernel exists
/// for the length of `out`.
///
/// Upstream C: celt/arm/celt_mdct_tx.c:clt_mdct_backward_tx
#[target_feature(enable = "neon")]
pub(crate) fn inverse_mdct_neon(
    st: &FftState<'_>,
    input: &[f32],
    stride: usize,
    trig: &[f32],
    out: &mut [Complex<f32>],
) {
    match out.len() {
        60 => inverse_mdct::<4>(input, stride, trig, out, &[0, 3, 2, 1]),
        120 => inverse_mdct::<8>(input, stride, trig, out, &[0, 3, 5, 6, 4, 7, 1, 2]),
        240 => inverse_mdct::<16>(
            input,
            stride,
            trig,
            out,
            &[0, 12, 3, 11, 5, 15, 6, 10, 4, 14, 7, 9, 1, 13, 2, 8],
        ),
        480 => inverse_mdct::<32>(
            input,
            stride,
            trig,
            out,
            &[
                0, 24, 12, 19, 3, 27, 11, 21, 5, 29, 15, 22, 6, 30, 10, 20, 4, 28, 14, 23, 7, 31,
                9, 17, 1, 25, 13, 18, 2, 26, 8, 16,
            ],
        ),
        #[cfg(feature = "qext")]
        960 => inverse_mdct::<64>(
            input,
            stride,
            trig,
            out,
            &[
                0, 48, 24, 44, 12, 60, 19, 35, 3, 51, 27, 43, 11, 59, 21, 37, 5, 53, 29, 47, 15,
                63, 22, 38, 6, 54, 30, 42, 10, 58, 20, 36, 4, 52, 28, 46, 14, 62, 23, 39, 7, 55,
                31, 41, 9, 57, 17, 33, 1, 49, 25, 45, 13, 61, 18, 34, 2, 50, 26, 40, 8, 56, 16, 32,
            ],
        ),
        _ => inverse_mdct_scalar(st, input, stride, trig, out),
    }
}

/// Computes the inverse MDCT with an FFT of `15 * M` points.
///
/// `positions` holds the place of each transform of 15 points in the input of the split-radix
/// transforms.
#[target_feature(enable = "neon")]
#[inline(never)] // Inlined, the buffers of all lengths would be on the stack together.
fn inverse_mdct<const M: usize>(
    input: &[f32],
    stride: usize,
    trig: &[f32],
    out: &mut [Complex<f32>],
    positions: &[u8; M],
) {
    let (cos, sin) = trig[..2 * 15 * M].split_at(15 * M);
    if stride == 1 {
        pre_rotate_contiguous(input, sin, cos, out);
    } else {
        pre_rotate_strided(input, stride, sin, cos, out);
    }

    // Input `i` of the transform `j` is the value `(i * M + 15 * j) % (15 * M)`. The rows of `M`
    // values stand here twice, so that no index wraps around.
    let rows = out.as_chunks::<M>().0;
    let rows: [_; 30] = array::from_fn(|i| &rows[i % 15]);
    let mut columns = [[Complex::ZERO; M]; 15];
    for (j, &position) in positions.iter().enumerate() {
        let (first, i) = (15 * j / M, 15 * j % M);
        let mut input = [Complex::ZERO; 15];
        for (input, row) in input.iter_mut().zip(ORDER_15) {
            *input = rows[first + row][i];
        }
        fft15(&input, &mut columns, usize::from(position));
    }
    for column in &mut columns {
        fft::<M>(column);
    }
    // Output `i` is the value `i % M` of the transform `i % 15`.
    for (j, out) in out.as_chunks_mut::<15>().0.iter_mut().enumerate() {
        for (i, (out, column)) in out.iter_mut().zip(&columns).enumerate() {
            *out = column[(15 * j + i) % M];
        }
    }

    let (out0, out1) = out.split_at_mut(15 * M / 2);
    post_rotate(out0, out1, sin, cos);
}

/// Rotates coefficients that are `stride` apart.
///
/// It rounds every product, unlike [`pre_rotate_contiguous`].
#[target_feature(enable = "neon")]
#[inline]
fn pre_rotate_strided(
    input: &[f32],
    stride: usize,
    sin: &[f32],
    cos: &[f32],
    out: &mut [Complex<f32>],
) {
    let even = input.chunks_exact(2 * stride);
    let odd_reversed = input.rchunks_exact(2 * stride);
    let twiddles = sin.iter().zip(cos);
    for (((im, re), (&sin, &cos)), out) in even.zip(odd_reversed).zip(twiddles).zip(out) {
        *out = Complex::new(re[stride], im[0]) * Complex::new(sin, cos);
    }
}

/// Rotates adjacent coefficients.
#[target_feature(enable = "neon")]
#[inline]
fn pre_rotate_contiguous(input: &[f32], sin: &[f32], cos: &[f32], out: &mut [Complex<f32>]) {
    let n = out.len();
    let (input, sin, cos) = (&input[..2 * n], &sin[..n], &cos[..n]);
    for i in 0..n {
        let (re, im) = (input[2 * n - 1 - 2 * i], input[2 * i]);
        let (cos, sin) = (cos[i], sin[i]);
        out[i] = Complex::new(fmls(re * sin, im, cos), fmla(re * cos, im, sin));
    }
}

/// Rotates the output of the FFT from both ends at once, its first half in `z0` and its second in
/// `z1`.
// Two arguments tell LLVM that the halves do not alias, and it vectorizes the loop only then.
#[target_feature(enable = "neon")]
#[inline]
fn post_rotate(z0: &mut [Complex<f32>], z1: &mut [Complex<f32>], sin: &[f32], cos: &[f32]) {
    let half = z0.len();
    let z1 = &mut z1[..half];
    let (cos0, cos1) = cos[..2 * half].split_at(half);
    let (sin0, sin1) = sin[..2 * half].split_at(half);
    for i in 0..half {
        let j = half - 1 - i;
        let (x0, x1) = (z0[i], z1[j]);
        z0[i] = Complex::new(
            fmls(x0.im * cos0[i], x0.re, sin0[i]),
            fmla(x1.im * sin1[j], x1.re, cos1[j]),
        );
        z1[j] = Complex::new(
            fmls(x1.im * cos1[j], x1.re, sin1[j]),
            fmla(x0.im * sin0[i], x0.re, cos0[i]),
        );
    }
}

/// Returns `a + b * c`, rounded once.
#[target_feature(enable = "neon")]
#[inline]
fn fmla(a: f32, b: f32, c: f32) -> f32 {
    vfmas_lane_f32::<0>(a, b, vdup_n_f32(c))
}

/// Returns `a - b * c`, rounded once.
#[target_feature(enable = "neon")]
#[inline]
fn fmls(a: f32, b: f32, c: f32) -> f32 {
    vfmss_lane_f32::<0>(a, b, vdup_n_f32(c))
}

/// Loads `z[i]` and `z[i + 1]`.
#[target_feature(enable = "neon")]
#[inline]
fn load(z: &[Complex<f32>], i: usize) -> Pair {
    ld1q(bytemuck::cast_slice(z), 2 * i)
}

/// Stores `a` into `z[i]` and `z[i + 1]`.
#[target_feature(enable = "neon")]
#[inline]
fn store(z: &mut [Complex<f32>], i: usize, a: Pair) {
    st1q(bytemuck::cast_slice_mut(z), 2 * i, a);
}

/// Returns the numbers of `a`.
#[target_feature(enable = "neon")]
#[inline]
fn split(a: Pair) -> [Complex<f32>; 2] {
    let a = vreinterpretq_u64_f32(a);
    [vgetq_lane_u64::<0>(a), vgetq_lane_u64::<1>(a)].map(bytemuck::cast)
}

/// Returns the first number of `a` and the first of `b`.
#[target_feature(enable = "neon")]
#[inline]
fn firsts(a: Pair, b: Pair) -> Pair {
    vcombine_f32(vget_low_f32(a), vget_low_f32(b))
}

/// Returns the second number of `a` and the second of `b`.
#[target_feature(enable = "neon")]
#[inline]
fn seconds(a: Pair, b: Pair) -> Pair {
    vcombine_f32(vget_high_f32(a), vget_high_f32(b))
}

/// Returns the second number of `a` and the first of `b`.
#[target_feature(enable = "neon")]
#[inline]
fn second_first(a: Pair, b: Pair) -> Pair {
    vextq_f32::<2>(a, b)
}

/// Swaps the real and the imaginary part of each number.
#[target_feature(enable = "neon")]
#[inline]
fn swap_parts(a: Pair) -> Pair {
    vrev64q_f32(a)
}

/// Transforms 15 points, and writes output `k` to `columns[k][position]`.
///
/// Upstream C: celt/arm/celt_tx_neon.S:FFT15_CORE
#[target_feature(enable = "neon")]
#[inline]
fn fft15<const M: usize>(
    input: &[Complex<f32>; 15],
    columns: &mut [[Complex<f32>; M]; 15],
    position: usize,
) {
    const COS_1: f32 = 0.309_017;
    const COS_2: f32 = 0.809_017;
    const SIN_1: f32 = 0.951_056_54;
    const SIN_2: f32 = 0.587_785_24;
    const SIN_3: f32 = 0.866_025_4;

    let negate_re = ld1q(&NEGATE_RE, 0);
    let negate_second = ld1q(&[1.0, 1.0, -1.0, -1.0], 0);
    let cos_1 = vdupq_n_f32(COS_1);
    let cos_2 = vdupq_n_f32(COS_2);
    let sin_1 = vdupq_n_f32(SIN_1);
    let sin_2 = ld1q(&[SIN_2, SIN_2, -SIN_2, -SIN_2], 0);
    let sin_3 = ld1q(&[-SIN_3, SIN_3, -SIN_3, SIN_3], 0);
    let half = vdupq_n_f32(-0.5);
    let first_three = ld1q(&[SIN_3, SIN_3, 0.5, -0.5], 0);

    let in_01 = load(input, 0);
    let in_2 = load(input, 2);
    let in_2 = firsts(in_2, in_2);

    // The inputs 0 to 2: one transform of 3 points.
    let swapped = second_first(in_01, in_01);
    let sum = vaddq_f32(in_01, swapped);
    let difference = swap_parts(vsubq_f32(in_01, swapped));
    let dc0 = vaddq_f32(in_2, sum);
    let t = vmulq_f32(second_first(difference, sum), first_three);
    let t = vfmaq_f32(t, second_first(t, t), negate_second);
    let dc12 = vfmaq_f32(in_2, t, negate_re);

    // The inputs 3 to 14: four transforms of 3 points.
    let [a0, a1, b0, b1, c0, c1] = [
        load(input, 3),
        load(input, 5),
        load(input, 7),
        load(input, 9),
        load(input, 11),
        load(input, 13),
    ];
    let (sum0, sum1) = (vaddq_f32(a0, b0), vaddq_f32(a1, b1));
    let q0 = vmulq_f32(swap_parts(vsubq_f32(a0, b0)), sin_3);
    let q1 = vmulq_f32(swap_parts(vsubq_f32(a1, b1)), sin_3);
    let (y0, y1) = (vaddq_f32(c0, sum0), vaddq_f32(c1, sum1));
    let (m0, m1) = (vfmaq_f32(c0, sum0, half), vfmaq_f32(c1, sum1, half));

    let five = |x0: Pair, x1: Pair| {
        let x1 = second_first(x1, x1);
        (vaddq_f32(x0, x1), vsubq_f32(x0, x1))
    };
    let (even0, odd0) = five(y0, y1);
    let (even1, odd1) = five(vsubq_f32(m0, q0), vsubq_f32(m1, q1));
    let (even2, odd2) = five(vaddq_f32(m0, q0), vaddq_f32(m1, q1));

    let direct0 = vaddq_f32(vaddq_f32(second_first(even0, even0), even0), dc0);
    let direct12 = vaddq_f32(vaddq_f32(firsts(even1, even2), seconds(even1, even2)), dc12);

    // Each pair of outputs is `m - r` and `m + r`.
    let rest = |dc: Pair, even: Pair, odd: Pair| {
        let m = vfmaq_f32(dc, even, cos_1);
        let m = vfmsq_f32(m, second_first(even, even), cos_2);
        let r = vfmaq_f32(vmulq_f32(odd, sin_1), second_first(odd, odd), sin_2);
        let r = vmulq_f32(swap_parts(r), negate_re);
        (split(vsubq_f32(m, r)), split(vaddq_f32(m, r)))
    };
    let ([out6, out3], [out9, out12]) = rest(dc0, even0, odd0);
    let ([out1, out13], [out4, out7]) = rest(firsts(dc12, dc12), even1, odd1);
    let ([out11, out8], [out14, out2]) = rest(seconds(dc12, dc12), even2, odd2);
    let [out0, _] = split(direct0);
    let [out10, out5] = split(direct12);

    let out = [
        out0, out1, out2, out3, out4, out5, out6, out7, out8, out9, out10, out11, out12, out13,
        out14,
    ];
    for (column, out) in columns.iter_mut().zip(out) {
        column[position % M] = out;
    }
}

/// Transforms `M` points in place.
#[target_feature(enable = "neon")]
#[inline]
fn fft<const M: usize>(z: &mut [Complex<f32>; M]) {
    match M {
        4 => fft4(z),
        8 => fft8(z),
        16 => fft16(z),
        32 => fft32(z),
        _ => fft64(z),
    }
}

/// Transforms 4 points in place.
///
/// Upstream C: celt/arm/celt_tx_neon.S:FFT4
#[target_feature(enable = "neon")]
#[inline]
fn fft4(z: &mut [Complex<f32>]) {
    let (a, b) = (load(z, 0), load(z, 2));
    let sum = vaddq_f32(a, b);
    let difference = vsubq_f32(a, b);
    let even = firsts(sum, difference);
    let odd = seconds(sum, swap_parts(difference));
    let low = vaddq_f32(even, odd);
    let high = vsubq_f32(even, odd);
    store(z, 0, vcopyq_laneq_f32::<3, 3>(low, high));
    store(z, 2, vcopyq_laneq_f32::<3, 3>(high, low));
}

/// Transforms 8 points in place.
///
/// Upstream C: celt/arm/celt_tx_neon.S:FFT8_FN
#[target_feature(enable = "neon")]
#[inline]
fn fft8(z: &mut [Complex<f32>]) {
    let [e0, e1, o0, o1] = radix8([load(z, 0), load(z, 2), load(z, 4), load(z, 6)]);
    store_interleaved(z, 0, [e0, e1], [o0, o1]);
}

/// Transforms 16 points in place.
///
/// Upstream C: celt/arm/celt_tx_neon.S:FFT16_FN
#[target_feature(enable = "neon")]
#[inline]
fn fft16(z: &mut [Complex<f32>]) {
    let [e0, e1, e2, e3, o0, o1, o2, o3] = radix16(load8(z, 0));
    store_interleaved(z, 0, [e0, e1], [o0, o2]);
    store_interleaved(z, 8, [e2, e3], [o1, o3]);
}

/// Transforms 32 points in place.
///
/// Upstream C: celt/arm/celt_tx_neon.S:FFT32_FN
#[target_feature(enable = "neon")]
#[inline]
fn fft32(z: &mut [Complex<f32>]) {
    let mut even = radix16(load8(z, 0));
    let mut odd = radix8_twice(load8(z, 16));
    combine(&mut even, &mut odd, &TWIDDLES_32, 0);
    let [e0, e1, e2, e3, e4, e5, e6, e7] = even;
    let [o0, o1, o2, o3, o4, o5, o6, o7] = odd;
    store_interleaved(z, 0, [e0, e1], [e4, e6]);
    store_interleaved(z, 8, [e2, e3], [e5, e7]);
    store_interleaved(z, 16, [o0, o1], [o4, o5]);
    store_interleaved(z, 24, [o2, o3], [o6, o7]);
}

/// Transforms 64 points in place.
///
/// Upstream C: celt/arm/celt_tx_neon.S:FFT_SPLIT_RADIX_FN
#[target_feature(enable = "neon")]
#[inline]
fn fft64(z: &mut [Complex<f32>]) {
    let mut a = radix16(load8(z, 0));
    let mut b = radix8_twice(load8(z, 16));
    combine(&mut a, &mut b, &TWIDDLES_32, 0);
    let [a0, a1, a2, a3, a4, a5, a6, a7] = a;
    let [b0, b1, b2, b3, b4, b5, b6, b7] = b;
    let [c0, c1, c2, c3, c4, c5, c6, c7] = radix16(load8(z, 32));
    let [d0, d1, d2, d3, d4, d5, d6, d7] = radix16(load8(z, 48));

    let (e, o) = combine_first([a0, a1, b0, b1], [c0, c1, d0, d1], &TWIDDLES_64);
    let (f, p) = combine_second([a4, a6, b4, b5], [c4, c6, d4, d6], &TWIDDLES_64);
    let mut g = [a2, a3, b2, b3, a5, b6, a7, b7];
    let mut q = [c2, c3, c5, c7, d2, d3, d5, d7];
    combine(&mut g, &mut q, &TWIDDLES_64, 8);

    store_interleaved(z, 0, [e[0], e[1]], [f[0], p[2]]);
    store_interleaved(z, 8, [g[0], g[1]], [g[4], g[6]]);
    store_interleaved(z, 16, [e[2], e[3]], [f[2], p[3]]);
    store_interleaved(z, 24, [g[2], g[3]], [g[5], g[7]]);
    store_interleaved(z, 32, [o[0], o[1]], [p[0], f[1]]);
    store_interleaved(z, 40, [q[0], q[1]], [q[4], q[5]]);
    store_interleaved(z, 48, [o[2], o[3]], [p[1], f[3]]);
    store_interleaved(z, 56, [q[2], q[3]], [q[6], q[7]]);
}

/// Loads eight pairs, the 16 points from `z[i]` on.
#[target_feature(enable = "neon")]
#[inline]
fn load8(z: &[Complex<f32>], i: usize) -> [Pair; 8] {
    [
        load(z, i),
        load(z, i + 2),
        load(z, i + 4),
        load(z, i + 6),
        load(z, i + 8),
        load(z, i + 10),
        load(z, i + 12),
        load(z, i + 14),
    ]
}

/// Stores 8 points from `z[i]` on, in turns from `even` and `odd`.
#[target_feature(enable = "neon")]
#[inline]
fn store_interleaved(z: &mut [Complex<f32>], i: usize, even: [Pair; 2], odd: [Pair; 2]) {
    store(z, i, firsts(even[0], odd[0]));
    store(z, i + 2, seconds(even[0], odd[0]));
    store(z, i + 4, firsts(even[1], odd[1]));
    store(z, i + 6, seconds(even[1], odd[1]));
}

/// Transforms 4 points, and returns the even outputs and the odd ones.
///
/// Upstream C: celt/arm/celt_tx_neon.S:FFT4_X2
#[target_feature(enable = "neon")]
#[inline]
fn radix4(a: Pair, b: Pair) -> [Pair; 2] {
    let sum = vaddq_f32(a, b);
    let difference = vsubq_f32(a, b);
    let swapped = swap_parts(difference);
    let odd = vcopyq_laneq_f32::<3, 3>(seconds(sum, swapped), vnegq_f32(swapped));
    let even = firsts(sum, difference);
    let (high, low) = (vsubq_f32(even, odd), vaddq_f32(even, odd));
    [firsts(low, high), seconds(low, high)]
}

/// Transforms 8 points, and returns the even outputs and then the odd ones.
///
/// Upstream C: celt/arm/celt_tx_neon.S:FFT8
#[target_feature(enable = "neon")]
#[inline]
fn radix8([a, b, c, d]: [Pair; 4]) -> [Pair; 4] {
    let negate_re = ld1q(&NEGATE_RE, 0);
    let j = vsubq_f32(b, d);
    let k = vaddq_f32(b, d);
    let r = vsubq_f32(a, c);
    let q = vaddq_f32(a, c);

    let k = swap_parts(vextq_f32::<3>(k, k));
    let t = second_first(q, k);
    let q = vcombine_f32(vget_low_f32(q), vget_high_f32(k));
    let s = vsubq_f32(q, t);
    let t = vaddq_f32(q, t);
    let u = firsts(t, s);
    let v = seconds(t, swap_parts(s));
    let e0 = vaddq_f32(u, v);
    let e1 = vsubq_f32(u, v);

    let j = vmulq_f32(
        j,
        ld1q(
            &[FRAC_1_SQRT_2, -FRAC_1_SQRT_2, -FRAC_1_SQRT_2, FRAC_1_SQRT_2],
            0,
        ),
    );
    let z = vfmsq_f32(
        firsts(r, r),
        swap_parts(seconds(r, r)),
        ld1q(&[-1.0, 1.0, 1.0, -1.0], 0),
    );
    let l = vfmaq_f32(j, swap_parts(j), negate_re);
    let m = swap_parts(l);
    let t = vfmaq_f32(second_first(m, m), l, negate_re);
    [e0, e1, vsubq_f32(z, t), vaddq_f32(z, t)]
}

/// Transforms two blocks of 8 points.
#[target_feature(enable = "neon")]
#[inline]
fn radix8_twice([a0, a1, a2, a3, b0, b1, b2, b3]: [Pair; 8]) -> [Pair; 8] {
    let [a0, a1, a2, a3] = radix8([a0, a1, a2, a3]);
    let [b0, b1, b2, b3] = radix8([b0, b1, b2, b3]);
    [a0, a1, a2, a3, b0, b1, b2, b3]
}

/// Transforms 16 points, and returns the even outputs and then the odd ones.
///
/// Upstream C: celt/arm/celt_tx_neon.S:FFT16
#[target_feature(enable = "neon")]
#[inline]
fn radix16([e0, e1, e2, e3, o0, o1, o2, o3]: [Pair; 8]) -> [Pair; 8] {
    const COS_1: f32 = 0.923_879_5;
    const COS_3: f32 = 0.382_683_43;

    let negate_re = ld1q(&NEGATE_RE, 0);
    let twiddles_re = ld1q(&[-COS_1, COS_1, -COS_3, COS_3], 0);
    let twiddles_im = ld1q(&[COS_3, COS_3, COS_1, COS_1], 0);
    let scale = ld1q(&[1.0, 1.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2], 0);
    let zero = vdupq_n_f32(0.0);

    let [e0, e1, e2, e3] = radix8([e0, e1, e2, e3]);
    let [o0, o1] = radix4(o0, o1);
    let [o2, o3] = radix4(o2, o3);

    // The first number of each pair needs no rotation.
    let s0 = vfmsq_f32(o0, seconds_only(swap_parts(o0), zero), negate_re);
    let s1 = vfmaq_f32(o2, seconds_only(swap_parts(o2), zero), negate_re);
    let s2 = vfmsq_f32(vmulq_f32(o1, twiddles_re), swap_parts(o1), twiddles_im);
    let s3 = vfmaq_f32(vmulq_f32(o3, twiddles_re), swap_parts(o3), twiddles_im);
    let s0 = vmulq_f32(s0, scale);
    let s1 = vmulq_f32(s1, scale);

    let y34 = swap_parts(vsubq_f32(s3, s2));
    let w34 = vmulq_f32(swap_parts(vsubq_f32(s1, s0)), negate_re);
    let y56 = vmulq_f32(vaddq_f32(s2, s3), negate_re);
    let w56 = vaddq_f32(s0, s1);
    [
        vaddq_f32(e0, w56),
        vaddq_f32(e1, w34),
        vsubq_f32(e0, w56),
        vsubq_f32(e1, w34),
        vaddq_f32(e2, y56),
        vsubq_f32(e2, y56),
        vsubq_f32(e3, y34),
        vaddq_f32(e3, y34),
    ]
}

/// Returns `a` with its first number replaced by that of `zero`.
#[target_feature(enable = "neon")]
#[inline]
fn seconds_only(a: Pair, zero: Pair) -> Pair {
    vcombine_f32(vget_low_f32(zero), vget_high_f32(a))
}

/// Returns `a` with its real parts in both places, and then `a` with its imaginary parts in both.
#[target_feature(enable = "neon")]
#[inline]
fn spread(a: Pair) -> (Pair, Pair) {
    (vtrn1q_f32(a, a), vtrn2q_f32(a, a))
}

/// Combines the transforms of the even inputs `e` with those of the odd inputs `o`.
///
/// `offset` selects the twiddles.
///
/// Upstream C: celt/arm/celt_tx_neon.S:SR_COMBINE
#[target_feature(enable = "neon")]
#[inline]
fn combine(e: &mut [Pair; 8], o: &mut [Pair; 8], twiddles: &[f32], offset: usize) {
    let negate_re = ld1q(&NEGATE_RE, 0);
    let (cos_0, cos_2) = spread(ld1q(twiddles, offset));
    let (cos_1, cos_3) = spread(ld1q(twiddles, offset + 4));
    let im = twiddles.len() - 8 - offset;
    let (sin_low, sin_high) = (ld1q(twiddles, im), ld1q(twiddles, im + 4));
    let (sin_2, sin_0) = spread(second_first(sin_high, sin_high));
    let (sin_3, sin_1) = spread(second_first(sin_low, sin_low));
    let [sin_0, sin_1, sin_2, sin_3] = [
        vmulq_f32(sin_0, negate_re),
        vmulq_f32(sin_1, negate_re),
        vmulq_f32(sin_2, negate_re),
        vmulq_f32(sin_3, negate_re),
    ];

    let [o0, o1, o2, o3, o4, o5, o6, o7] = *o;
    let rotate = |x: Pair, cos: Pair, sin: Pair| vfmaq_f32(vmulq_f32(swap_parts(x), cos), x, sin);
    let rotate_back =
        |x: Pair, cos: Pair, sin: Pair| vfmsq_f32(vmulq_f32(swap_parts(x), cos), x, sin);
    let (w0, j0) = (rotate(o0, cos_0, sin_0), rotate_back(o4, cos_0, sin_0));
    let (w1, j1) = (rotate(o1, cos_1, sin_1), rotate_back(o5, cos_1, sin_1));
    let (w2, j2) = (rotate(o2, cos_2, sin_2), rotate_back(o6, cos_2, sin_2));
    let (w3, j3) = (rotate(o3, cos_3, sin_3), rotate_back(o7, cos_3, sin_3));

    let sum = |j: Pair, w: Pair| swap_parts(vaddq_f32(j, w));
    let (s0, s1, s2, s3) = (sum(j0, w0), sum(j1, w1), sum(j2, w2), sum(j3, w3));
    let d0 = vmulq_f32(vsubq_f32(j0, w0), negate_re);
    let d1 = vmulq_f32(vsubq_f32(j1, w1), negate_re);
    let d2 = vmulq_f32(vsubq_f32(w2, j2), negate_re);
    let d3 = vmulq_f32(vsubq_f32(j3, w3), negate_re);

    let [e0, e1, e2, e3, e4, e5, e6, e7] = *e;
    *o = [
        vsubq_f32(e0, s0),
        vsubq_f32(e1, s1),
        vsubq_f32(e2, d0),
        vsubq_f32(e3, d1),
        vsubq_f32(e4, s2),
        vsubq_f32(e6, s3),
        vaddq_f32(e5, d2),
        vsubq_f32(e7, d3),
    ];
    *e = [
        vaddq_f32(e0, s0),
        vaddq_f32(e1, s1),
        vaddq_f32(e2, d0),
        vaddq_f32(e3, d1),
        vaddq_f32(e4, s2),
        vsubq_f32(e5, d2),
        vaddq_f32(e6, s3),
        vaddq_f32(e7, d3),
    ];
}

/// Combines the values 0 and 1 of each quarter of a transform of 64 points.
///
/// It rounds the products for `d` before it subtracts them, unlike [`combine`].
///
/// Upstream C: celt/arm/celt_tx_neon.S:SR_COMBINE_LITE
#[target_feature(enable = "neon")]
#[inline]
fn combine_first(
    [e0, e1, e2, e3]: [Pair; 4],
    [o0, o1, o2, o3]: [Pair; 4],
    twiddles: &[f32; 17],
) -> ([Pair; 4], [Pair; 4]) {
    let negate_re = ld1q(&NEGATE_RE, 0);
    let (cos_0, _) = spread(ld1q(twiddles, 0));
    let (cos_1, _) = spread(ld1q(twiddles, 4));
    let (sin_low, sin_high) = (ld1q(twiddles, 9), ld1q(twiddles, 13));
    let (_, sin_0) = spread(second_first(sin_high, sin_high));
    let (_, sin_1) = spread(second_first(sin_low, sin_low));
    let sin_0 = vmulq_f32(sin_0, negate_re);
    let sin_1 = vmulq_f32(sin_1, negate_re);

    let rotate = |x: Pair, cos: Pair, sin: Pair| vfmaq_f32(vmulq_f32(x, sin), swap_parts(x), cos);
    let rotate_back =
        |x: Pair, cos: Pair, sin: Pair| vsubq_f32(vmulq_f32(swap_parts(x), cos), vmulq_f32(x, sin));
    let (w0, j0) = (rotate(o0, cos_0, sin_0), rotate_back(o2, cos_0, sin_0));
    let (w1, j1) = (rotate(o1, cos_1, sin_1), rotate_back(o3, cos_1, sin_1));

    let s0 = swap_parts(vaddq_f32(j0, w0));
    let s1 = swap_parts(vaddq_f32(j1, w1));
    let d0 = vmulq_f32(vsubq_f32(j0, w0), negate_re);
    let d1 = vmulq_f32(vsubq_f32(j1, w1), negate_re);
    (
        [
            vaddq_f32(e0, s0),
            vaddq_f32(e1, s1),
            vaddq_f32(e2, d0),
            vaddq_f32(e3, d1),
        ],
        [
            vsubq_f32(e0, s0),
            vsubq_f32(e1, s1),
            vsubq_f32(e2, d0),
            vsubq_f32(e3, d1),
        ],
    )
}

/// Combines the values 4 and 6 of each quarter of a transform of 64 points.
///
/// Upstream C: celt/arm/celt_tx_neon.S:SR_COMBINE_HALF
#[target_feature(enable = "neon")]
#[inline]
fn combine_second(
    [e0, e1, e2, e3]: [Pair; 4],
    [o0, o1, o2, o3]: [Pair; 4],
    twiddles: &[f32; 17],
) -> ([Pair; 4], [Pair; 4]) {
    let negate_re = ld1q(&NEGATE_RE, 0);
    let (_, cos_0) = spread(ld1q(twiddles, 0));
    let (_, cos_1) = spread(ld1q(twiddles, 4));
    let (sin_low, sin_high) = (ld1q(twiddles, 9), ld1q(twiddles, 13));
    let (sin_0, _) = spread(second_first(sin_high, sin_high));
    let (sin_1, _) = spread(second_first(sin_low, sin_low));
    let sin_0 = vmulq_f32(sin_0, negate_re);
    let sin_1 = vmulq_f32(sin_1, negate_re);

    let rotate = |x: Pair, cos: Pair, sin: Pair| vfmaq_f32(vmulq_f32(x, sin), swap_parts(x), cos);
    let rotate_back =
        |x: Pair, cos: Pair, sin: Pair| vfmsq_f32(vmulq_f32(swap_parts(x), cos), x, sin);
    let (w0, j0) = (rotate(o0, cos_0, sin_0), rotate_back(o2, cos_0, sin_0));
    let (w1, j1) = (rotate(o1, cos_1, sin_1), rotate_back(o3, cos_1, sin_1));

    let s0 = swap_parts(vaddq_f32(j0, w0));
    let s1 = swap_parts(vaddq_f32(j1, w1));
    let d0 = vmulq_f32(vsubq_f32(j0, w0), negate_re);
    let d1 = vmulq_f32(vsubq_f32(j1, w1), negate_re);
    (
        [
            vaddq_f32(e0, s0),
            vsubq_f32(e1, s1),
            vaddq_f32(e2, d0),
            vsubq_f32(e3, d1),
        ],
        [
            vsubq_f32(e0, s0),
            vsubq_f32(e2, d0),
            vaddq_f32(e1, s1),
            vaddq_f32(e3, d1),
        ],
    )
}
