//! Modified Discrete Cosine Transform.
//!
//! A complex FFT of a quarter of the length does most of the work.
// Upstream C: `celt/mdct.c`

#![forbid(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unused_assignments
)]

use core::array;

use num_complex::Complex;

#[cfg(feature = "simd")]
use crate::celt::simd;
use crate::{arch::Arch, celt::fft::FftState};

/// Tables of the MDCT in several lengths, indexed by how often they halve the longest one.
// Upstream C: celt/mdct.h:mdct_lookup
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Mdct<'a> {
    /// The length of the longest transform, twice the number of its coefficients.
    pub n: usize,
    pub maxshift: i32,
    pub kfft: [&'a FftState<'a>; 4],
    pub trig: &'a [&'a [f32]; 4],
}

impl Mdct<'_> {
    /// Computes a forward MDCT of `input`, and scales by `4 / n`.
    ///
    /// `n` is `self.n >> shift`. `input` holds at least `n / 2 + overlap`
    /// samples, and `out` receives `n / 2` coefficients, `output_stride` apart.
    /// `window` applies to the first `overlap` samples, and in reverse to the
    /// last ones.
    // Upstream C: celt/mdct.c:clt_mdct_forward_c
    #[inline]
    pub fn forward(
        &self,
        input: &[f32],
        out: &mut [f32],
        window: &[f32],
        overlap: usize,
        shift: usize,
        output_stride: usize,
    ) {
        let st: &FftState<'_> = self.kfft[shift];
        let scale = st.scale;
        let trig = self.trig[shift];
        let n = self.n >> shift;
        let n2 = n / 2;
        let n4 = n / 4;

        let o = overlap;
        let o2 = overlap / 2;
        let o4 = overlap / 4;

        debug_assert_eq!(window.len(), o);
        debug_assert_eq!(trig.len(), n2);
        debug_assert_eq!(n4 % 2, 0);

        // TODO: make sure all callers pass the exactly-sized slice
        debug_assert!(input.len() >= n2 + o);
        let input = &input[..n2 + o];

        debug_assert!(out.len() >= n2 * output_stride);

        debug_assert_eq!(o % 4, 0);

        let trig_real = &trig[..n4];
        let trig_imag = &trig[n4..][..n4];

        // With QEXT, C scales the post-rotation twiddles instead.
        let (pre_scale, post_scale) = if cfg!(feature = "qext") {
            (1.0, scale)
        } else {
            (scale, 1.0)
        };

        // A long buffer would cost a short transform a tenth of its time to zero.
        let (mut short, mut long);
        let f2: &mut [Complex<f32>] = if n4 <= SHORT_N4 {
            short = [Complex::ZERO; SHORT_N4];
            &mut short
        } else {
            long = [Complex::ZERO; MAX_N4];
            &mut long
        };
        let f2 = &mut f2[..n4];

        let mut pre_rotate = |x: Complex<f32>, t: Complex<f32>, rev: i16| {
            f2[rev as usize] = pre_scale * (x * t);
        };

        // The MDCT takes four blocks `[a, b, c, d]` of `n4` samples, and `input` holds only the
        // samples where the window is above 0. With R for a reversed block, the FFT takes every
        // other value of `(d + cR) + i(b - aR)`, and then of `(bR - a) + i(c + dR)`.
        /* Window, shuffle, fold, pre-rotate */
        {
            let (wh, wt) = window.split_at(o2);
            let (xh1, xh2) = input[..o].split_at(o2);
            let (xt1, xt2) = input[n2..].split_at(o2);
            let halves = [wh, wt, xh1, xh2, xt1, xt2];
            // `map` is not inlined in every build, and the loop then checks every index.
            let [wh, wt, xh1, xh2, xt1, xt2]: [&[[f32; 2]]; 6] =
                array::from_fn(|k| &halves[k].as_chunks::<2>().0[..o4]);

            /* Head chunk: indices 0..o4 */
            let (t0, t1, rev) = (&trig_real[..o4], &trig_imag[..o4], &st.bitrev[..o4]);
            for i in 0..o4 {
                let j = o4 - 1 - i;
                let w1 = wt[i][0];
                let w2 = wh[j][1];
                let re = w2 * xt2[i][0] + w1 * xt1[j][1];
                let im = w1 * xh2[i][0] - w2 * xh1[j][1];
                pre_rotate(Complex::new(re, im), Complex::new(t0[i], t1[i]), rev[i]);
            }

            /* Middle chunk: indices o4..(n4-o4) */
            let mid_len = n4 - o2; /* = n4 - 2*o4 */
            let (t0, t1) = (&trig_real[o4..][..mid_len], &trig_imag[o4..][..mid_len]);
            let rev = &st.bitrev[o4..][..mid_len];
            let xf = input[o..].chunks_exact(2);
            let xb = input[..n2].rchunks_exact(2);
            for (i, (xf, xb)) in (0..mid_len).zip(xf.zip(xb)) {
                pre_rotate(
                    Complex::new(xb[1], xf[0]),
                    Complex::new(t0[i], t1[i]),
                    rev[i],
                );
            }

            /* Tail chunk: indices (n4-o4)..n4 */
            let (t0, t1) = (&trig_real[n4 - o4..][..o4], &trig_imag[n4 - o4..][..o4]);
            let rev = &st.bitrev[n4 - o4..][..o4];
            for i in 0..o4 {
                let j = o4 - 1 - i;
                let w1 = wh[i][0];
                let w2 = wt[j][1];
                let re = -(w1 * xh1[i][0]) + w2 * xh2[j][1];
                let im = w2 * xt1[i][0] + w1 * xt2[j][1];
                pre_rotate(Complex::new(re, im), Complex::new(t0[i], t1[i]), rev[i]);
            }
        }

        /* N/4 complex FFT, does not downscale anymore */
        st.transform_in_place(f2);

        /* Post-rotate */
        if output_stride == 1 {
            let (yp0, yp1) = f2.split_at_mut(n4 / 2);
            post_rotate(yp0, yp1, trig, post_scale);
            let y: &[f32] = bytemuck::cast_slice(f2);
            for (out, &y) in out[..n2].iter_mut().zip(y.iter().rev()) {
                *out = y;
            }
        } else {
            let t = trig_real.iter().zip(trig_imag);
            for (i, (x, (&t0, &t1))) in f2.iter().zip(t).enumerate() {
                let t = Complex::new(t0 * post_scale, t1 * post_scale);
                out[2 * i * output_stride] = x.im * t.im - x.re * t.re;
                out[(n2 - 1 - 2 * i) * output_stride] = x.re * t.im + x.im * t.re;
            }
        }
    }

    /// Computes a backward MDCT without scaling, and performs weighted overlap-add.
    ///
    /// This scales implicitly by 1/2.
    ///
    /// `n` is `self.n >> shift`. `input` holds `n / 2` coefficients,
    /// `input_stride` apart, and `out` holds `n / 2 + overlap` samples. On
    /// entry, `out` starts with the last `overlap / 2` samples written for the
    /// previous block. The last `overlap / 2` samples of `out` stay unchanged.
    // Upstream C: celt/mdct.c:clt_mdct_backward_c
    #[inline]
    pub fn backward(
        &self,
        input: &[f32],
        out: &mut [f32],
        window: &[f32],
        overlap: usize,
        shift: usize,
        input_stride: usize,
        arch: Arch,
    ) {
        let trig = self.trig[shift];
        let n = self.n >> shift;
        let n2 = n / 2;
        let n4 = n / 4;

        let o = overlap;
        let o2 = overlap / 2;

        let st = self.kfft[shift];
        debug_assert_eq!(st.nfft, n4);

        debug_assert_eq!(window.len(), o);
        debug_assert_eq!(trig.len(), n2);
        debug_assert_eq!(n4 % 2, 0);

        debug_assert_eq!(input.len(), n2 * input_stride);
        let input = &input[..n2 * input_stride];

        debug_assert_eq!(out.len(), n2 + o);
        let out = &mut out[..n2 + o];

        // use the output space temporarily to compute fft there
        let outmid: &mut [Complex<f32>] = bytemuck::cast_slice_mut(&mut out[o2..][..n2]);

        #[cfg(feature = "simd")]
        simd::inverse_mdct(st, input, input_stride, trig, outmid, arch);
        #[cfg(not(feature = "simd"))]
        {
            let _ = arch;
            inverse_mdct_scalar(st, input, input_stride, trig, outmid);
        }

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
}

/// FFT size of the longest transform.
const MAX_N4: usize = if cfg!(feature = "qext") { 960 } else { 480 };
/// Largest FFT size of the short blocks in a transient frame.
const SHORT_N4: usize = 120;

/// Rotates the coefficients, transforms them and rotates the result.
///
/// `input` holds two coefficients for each value of `out`, `stride` apart. `trig` holds the
/// cosines of the rotations and then the negated sines.
// Upstream C: celt/mdct.c:clt_mdct_backward_c
#[inline(never)] // Inlined, every caller would contain a copy of the FFT.
pub(crate) fn inverse_mdct_scalar(
    st: &FftState<'_>,
    input: &[f32],
    stride: usize,
    trig: &[f32],
    out: &mut [Complex<f32>],
) {
    let n4 = out.len();
    /* Pre-rotate */
    {
        let bitrev = &st.bitrev[..n4];
        let trig_real = &trig[..n4];
        let trig_imag = &trig[n4..][..n4];
        let xf = input.chunks_exact(2 * stride); /* even indices */
        let xb = input.rchunks_exact(2 * stride); /* odd indices reversed */
        for (i, (xf, xb)) in (0..n4).zip(xf.zip(xb)) {
            let x = Complex::new(xf[0], xb[stride]);
            let t = Complex::new(trig_real[i], trig_imag[i]);
            out[bitrev[i] as usize] = x * t;
        }
    }
    // The rotation above swaps real and imaginary parts, so that a forward FFT acts as an inverse
    // one.
    st.transform_in_place(out);

    /* Post-rotate and de-shuffle from both ends of the buffer at once to make
    it in-place. */
    let (yp0, yp1) = out.split_at_mut(n4 / 2);
    post_rotate(yp0, yp1, trig, 1.0);
}

/// Rotates the FFT output from both ends at once, its first half in `yp0` and its second in `yp1`.
// Two arguments tell LLVM that the halves do not alias, and it vectorizes the loop only then.
#[inline]
fn post_rotate(yp0: &mut [Complex<f32>], yp1: &mut [Complex<f32>], trig: &[f32], scale: f32) {
    let half = yp0.len();
    let yp1 = &mut yp1[..half];
    let (trig_real, trig_imag) = trig.split_at(2 * half);
    let (re0, re1) = trig_real.split_at(half);
    let (im0, im1) = trig_imag[..2 * half].split_at(half);
    for i in 0..half {
        let j = half - 1 - i;
        let x0 = yp0[i];
        let x1 = yp1[j];
        let t0 = Complex::new(re0[i] * scale, im0[i] * scale);
        let t1 = Complex::new(re1[j] * scale, im1[j] * scale);
        yp0[i] = Complex::new(x0.im * t0.re + x0.re * t0.im, x1.im * t1.im - x1.re * t1.re);
        yp1[j] = Complex::new(x1.im * t1.re + x1.re * t1.im, x0.im * t0.im - x0.re * t0.re);
    }
}
