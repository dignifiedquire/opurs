//! Modified Discrete Cosine Transform.
//!
//! Upstream C: `celt/mdct.c`

#![forbid(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unused_assignments
)]

use std::ops::Neg as _;

use num_complex::Complex;

use crate::celt::kiss_fft::{KissFftState, opus_fft_impl};

/// Upstream C: celt/mdct.h:mdct_lookup
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MdctLookup<'a> {
    pub n: usize,
    pub maxshift: i32,
    pub kfft: [&'a KissFftState<'a>; 4],
    pub trig: &'a [&'a [f32]; 4],
}

/// Rotates the FFT output from both ends at once, its first half in `yp0` and its second in `yp1`.
// Two arguments tell LLVM that the halves do not alias, and it vectorizes the loop only then.
#[inline]
fn post_rotate(yp0: &mut [Complex<f32>], yp1: &mut [Complex<f32>], trig: &[f32]) {
    let half = yp0.len();
    let yp1 = &mut yp1[..half];
    let (trig_real, trig_imag) = trig.split_at(2 * half);
    let (re0, re1) = trig_real.split_at(half);
    let (im0, im1) = trig_imag[..2 * half].split_at(half);
    for i in 0..half {
        let j = half - 1 - i;
        let x0 = yp0[i];
        let x1 = yp1[j];
        let t0 = Complex::new(re0[i], im0[i]);
        let t1 = Complex::new(re1[j], im1[j]);
        yp0[i] = Complex::new(x0.im * t0.re + x0.re * t0.im, x1.im * t1.im - x1.re * t1.re);
        yp1[j] = Complex::new(x1.im * t1.re + x1.re * t1.im, x0.im * t0.im - x0.re * t0.re);
    }
}

/// Upstream C: celt/mdct.c:clt_mdct_forward_c
#[inline]
pub fn mdct_forward(
    l: &MdctLookup,
    input: &[f32],
    out: &mut [f32],
    window: &[f32],
    overlap: usize,
    shift: usize,
    output_stride: usize,
) {
    let st: &KissFftState = l.kfft[shift];
    let scale = st.scale;
    let trig = l.trig[shift];
    let n = l.n >> shift;
    let n2 = n / 2;
    let n4 = n / 4;

    let o = overlap;
    let o2 = overlap / 2;
    let o4 = overlap / 4;

    debug_assert_eq!(window.len(), o);
    debug_assert_eq!(trig.len(), n2);

    // TODO: make sure all callers pass the exactly-sized slice
    debug_assert!(input.len() >= n2 + o);
    let input = &input[..n2 + o];

    debug_assert!(out.len() >= n2 * output_stride);

    debug_assert_eq!(o % 4, 0);

    let trig_real = &trig[..n4];
    let trig_imag = &trig[n4..];

    // n4 = mdct_size / 4; max 960 (QEXT 96kHz).
    const MAX_N4: usize = 960;
    debug_assert!(n4 <= MAX_N4);
    let mut f = [Complex::ZERO; MAX_N4];

    /* Consider the input to be composed of four blocks: [a, b, c, d] */
    /* Window, shuffle, fold */
    {
        /* Head chunk (fh): indices 0..o4 */
        for i in 0..o4 {
            let w1 = window[o2 + 2 * i]; /* wtf */
            let w2 = window[o2 - 1 - 2 * i]; /* whb */
            let x1_n2 = input[n2 + o2 + 2 * i]; /* xt2f */
            let x2 = input[n2 + o2 - 1 - 2 * i]; /* xt1b */
            f[i].re = w2 * x1_n2 + w1 * x2;

            let x1 = input[o2 + 2 * i]; /* xh2f */
            let x2_n2 = input[o2 - 1 - 2 * i]; /* xh1b */
            f[i].im = w1 * x1 - w2 * x2_n2;
        }

        /* Middle chunk (fmid): indices o4..(n4-o4) */
        let mid_len = n4 - o2; /* = n4 - 2*o4 */
        for i in 0..mid_len {
            f[o4 + i].re = input[n2 - 1 - 2 * i]; /* xmidb */
            f[o4 + i].im = input[o + 2 * i]; /* xmidf */
        }

        /* Tail chunk (ft): indices (n4-o4)..n4 */
        for i in 0..o4 {
            let w1 = window[2 * i]; /* whf */
            let w2 = window[o - 1 - 2 * i]; /* wtb */
            let x1_n2 = input[2 * i]; /* xh1f */
            let x2 = input[o - 1 - 2 * i]; /* xh2b */
            f[n4 - o4 + i].re = -(w1 * x1_n2) + w2 * x2;

            let x1 = input[n2 + 2 * i]; /* xt1f */
            let x2_n2 = input[n2 + o - 1 - 2 * i]; /* xt2b */
            f[n4 - o4 + i].im = w2 * x1 + w1 * x2_n2;
        }
    }

    let mut f2 = [Complex::ZERO; MAX_N4];

    /* Pre-rotation */
    {
        for i in 0..n4 {
            let t = Complex::new(trig_real[i], trig_imag[i]);
            // With QEXT, C scales the post-rotation twiddles instead.
            #[cfg(feature = "qext")]
            let yc = f[i] * t;
            #[cfg(not(feature = "qext"))]
            let yc = scale * (f[i] * t);
            f2[st.bitrev[i] as usize] = yc;
        }
    }

    /* N/4 complex FFT, does not downscale anymore */
    opus_fft_impl(st, &mut f2[..n4]);

    /* Post-rotate */
    {
        for i in 0..n4 {
            #[cfg(feature = "qext")]
            let t = Complex::new(trig_real[i] * scale, trig_imag[i] * scale);
            #[cfg(not(feature = "qext"))]
            let t = Complex::new(trig_real[i], trig_imag[i]);
            let yc = (f2[i] * t).conj().neg();
            out[2 * i * output_stride] = yc.re;
            out[(n2 - 1 - 2 * i) * output_stride] = yc.im;
        }
    }
}

/// Upstream C: celt/mdct.c:clt_mdct_backward_c
#[inline]
pub fn mdct_backward(
    l: &MdctLookup,
    input: &[f32],
    out: &mut [f32],
    window: &[f32],
    overlap: usize,
    shift: usize,
    input_stride: usize,
) {
    let trig = l.trig[shift];
    let n = l.n >> shift;
    let n2 = n / 2;
    let n4 = n / 4;

    let o = overlap;
    let o2 = overlap / 2;

    let st = l.kfft[shift];
    debug_assert_eq!(st.nfft, n4);

    debug_assert_eq!(window.len(), o);
    debug_assert_eq!(trig.len(), n2);
    debug_assert_eq!(n4 % 2, 0);

    debug_assert_eq!(input.len(), n2 * input_stride);
    let input = &input[..n2 * input_stride];

    debug_assert_eq!(out.len(), n2 + o);
    let out = &mut out[..n2 + o];

    let trig_real = &trig[..n4];
    let trig_imag = &trig[n4..][..n4];

    let outmid_scalar = &mut out[o2..][..n2];

    // use the output space temporarily to compute fft there
    let outmid: &mut [Complex<f32>] = bytemuck::cast_slice_mut(outmid_scalar);

    /* Pre-rotate */
    {
        let bitrev = &st.bitrev[..n4];
        let xf = input.chunks_exact(2 * input_stride); /* even indices */
        let xb = input.rchunks_exact(2 * input_stride); /* odd indices reversed */
        for (i, (xf, xb)) in (0..n4).zip(xf.zip(xb)) {
            let x = Complex::new(xf[0], xb[input_stride]);
            let t = Complex::new(trig_real[i], trig_imag[i]);
            outmid[bitrev[i] as usize] = x * t;
        }
    }
    opus_fft_impl(st, outmid);

    /* Post-rotate and de-shuffle from both ends of the buffer at once to make
    it in-place. */
    let (yp0, yp1) = outmid.split_at_mut(n4 / 2);
    post_rotate(yp0, yp1, trig);

    /* Mirror on both sides for TDAC */
    {
        let (yp1, xp1) = out[..o].split_at_mut(o2);
        let (wp1, wp2) = window.split_at(o2);
        // Lengths that LLVM knows to be equal let it vectorize the loop.
        let (xp1, wp2) = (&mut xp1[..o2], &wp2[..o2]);
        for i in 0..o2 {
            let j = o2 - 1 - i;
            let x1 = xp1[j];
            let x2 = yp1[i];
            let wf = wp1[i];
            let wb = wp2[j];
            yp1[i] = wb * x2 - wf * x1;
            xp1[j] = wf * x2 + wb * x1;
        }
    }
}
