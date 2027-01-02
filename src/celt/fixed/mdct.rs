//! MDCT in fixed point.
// Upstream C: `celt/mdct.c`, `celt/mdct.h`

use num_complex::Complex;

use super::{
    fft::{FftState, mul},
    math::{ilog2, mult16_32_q15, mult16_32_q16, pshr32_wrapping, zlog2},
};

/// FFT size of the longest transform.
const MAX_N4: usize = 480;

/// Tables of the MDCT in several lengths, indexed by how often they halve the longest one.
// Upstream C: celt/mdct.h:mdct_lookup
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Mdct<'a> {
    /// The length of the longest transform, twice the number of its coefficients.
    pub n: usize,
    pub maxshift: i32,
    pub kfft: [&'a FftState<'a>; 4],
    /// For each length, the negated sine and the cosine of each point, in Q15.
    pub trig: &'a [&'a [i16]; 4],
}

impl Mdct<'_> {
    /// Computes a forward MDCT of `input`, and scales by `4 / n`.
    ///
    /// `n` is `self.n >> shift`. `input` holds `n / 2 + overlap` samples, and
    /// `out` receives `n / 2` coefficients, `output_stride` apart. `window`
    /// applies to the first `overlap` samples, and in reverse to the last ones.
    // Upstream C: celt/mdct.c:clt_mdct_forward_c
    pub fn forward(
        &self,
        input: &[i32],
        out: &mut [i32],
        window: &[i16],
        overlap: usize,
        shift: usize,
        output_stride: usize,
    ) {
        let st = self.kfft[shift];
        /* Allows us to scale with mult16_32_q16(), which is faster than
        mult16_32_q15() on ARM. */
        let scale_shift = st.scale_shift - 1;
        let trig = self.trig[shift].as_chunks::<2>().0;
        let n = self.n >> shift;
        let n2 = n / 2;
        let n4 = n / 4;
        let o2 = overlap / 2;
        let o4 = overlap / 4;

        debug_assert_eq!(st.nfft, n4);
        debug_assert_eq!(trig.len(), n4);
        debug_assert_eq!(window.len(), overlap);
        debug_assert_eq!(overlap % 4, 0);
        debug_assert_eq!(input.len(), n2 + overlap);

        let mut f2 = [Complex::new(0, 0); MAX_N4];
        let f2 = &mut f2[..n4];
        let mut maxval = 1;
        let mut pre_rotate = |i: usize, re: i32, im: i32| {
            let [t0, t1] = trig[i];
            let yr = mult16_32_q15(t1, re) - mult16_32_q15(t0, im);
            let yi = mult16_32_q15(t1, im) + mult16_32_q15(t0, re);
            let yc = Complex::new(mult16_32_q16(st.scale, yr), mult16_32_q16(st.scale, yi));
            maxval = maxval.max(yc.re.abs()).max(yc.im.abs());
            f2[st.bitrev[i] as usize] = yc;
        };

        // The MDCT takes four blocks `[a, b, c, d]` of `n4` samples, and `input` holds only the
        // samples where the window is above 0. With R for a reversed block, the FFT takes every
        // other value of `(d + cR) + i(b - aR)`, and then of `(bR - a) + i(c + dR)`.
        /* Window, shuffle, fold, pre-rotate */
        for i in 0..o4 {
            let (x1, x2) = (o2 + 2 * i, n2 + o2 - 1 - 2 * i);
            let (w1, w2) = (window[o2 + 2 * i], window[o2 - 1 - 2 * i]);
            let re = mult16_32_q15(w2, input[x1 + n2]) + mult16_32_q15(w1, input[x2]);
            let im = mult16_32_q15(w1, input[x1]) - mult16_32_q15(w2, input[x2 - n2]);
            pre_rotate(i, re, im);
        }
        for i in o4..n4 - o4 {
            pre_rotate(i, input[n2 + o2 - 1 - 2 * i], input[o2 + 2 * i]);
        }
        for i in n4 - o4..n4 {
            let (x1, x2) = (o2 + 2 * i, n2 + o2 - 1 - 2 * i);
            let j = 2 * (i - (n4 - o4));
            let (w1, w2) = (window[j], window[overlap - 1 - j]);
            let re = -mult16_32_q15(w1, input[x1 - n2]) + mult16_32_q15(w2, input[x2]);
            let im = mult16_32_q15(w2, input[x1]) + mult16_32_q15(w1, input[x2 + n2]);
            pre_rotate(i, re, im);
        }
        let headroom = (28 - ilog2(maxval)).clamp(0, scale_shift);

        /* N/4 complex FFT */
        st.transform_in_place(f2, scale_shift - headroom);

        /* Post-rotate */
        for (i, (x, &[t0, t1])) in f2.iter().zip(trig).enumerate() {
            // For some tones these sums exceed 32 bits, and compiled C wraps.
            let yr = mult16_32_q15(t0, x.im).wrapping_sub(mult16_32_q15(t1, x.re));
            let yi = mult16_32_q15(t0, x.re).wrapping_add(mult16_32_q15(t1, x.im));
            out[2 * i * output_stride] = pshr32_wrapping(yr, headroom);
            out[(n2 - 1 - 2 * i) * output_stride] = pshr32_wrapping(yi, headroom);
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
    pub fn backward(
        &self,
        input: &[i32],
        out: &mut [i32],
        window: &[i16],
        overlap: usize,
        shift: usize,
        input_stride: usize,
    ) {
        let st = self.kfft[shift];
        let trig = self.trig[shift].as_chunks::<2>().0;
        let n = self.n >> shift;
        let n2 = n / 2;
        let n4 = n / 4;
        let o2 = overlap / 2;

        debug_assert_eq!(st.nfft, n4);
        debug_assert_eq!(trig.len(), n4);
        debug_assert_eq!(n4 % 2, 0);
        debug_assert_eq!(window.len(), overlap);
        debug_assert_eq!(input.len(), n2 * input_stride);
        let input = &input[..n2 * input_stride];
        debug_assert_eq!(out.len(), n2 + overlap);

        let mut sumval = n2 as i32;
        let mut maxval = 0;
        for &x in input.iter().step_by(input_stride) {
            maxval = x.abs().max(maxval);
            sumval = sumval.wrapping_add((x >> 11).abs());
        }
        let pre_shift = (29 - zlog2(1 + maxval)).max(0);
        /* Worst-case where all the energy goes to a single sample. */
        let post_shift = (19 - ilog2(sumval.abs())).clamp(0, pre_shift);
        let fft_shift = pre_shift - post_shift;

        // use the output space temporarily to compute fft there
        let outmid: &mut [Complex<i32>] = bytemuck::cast_slice_mut(&mut out[o2..][..n2]);

        /* Pre-rotate */
        let xf = input.chunks_exact(2 * input_stride); /* even indices */
        let xb = input.rchunks_exact(2 * input_stride); /* odd indices reversed */
        for ((&[t0, t1], &rev), (xf, xb)) in trig.iter().zip(st.bitrev).zip(xf.zip(xb)) {
            let x = Complex::new(xf[0] << pre_shift, xb[input_stride] << pre_shift);
            outmid[rev as usize] = mul(x, Complex::new(t1, t0));
        }

        // The rotation above swaps real and imaginary parts, so that a forward FFT acts as an
        // inverse one.
        st.transform_in_place(outmid, fft_shift);

        /* Post-rotate and de-shuffle from both ends of the buffer at once to make
        it in-place. */
        let post_rotate = |x: Complex<i32>, [t0, t1]: [i16; 2]| {
            let (re, im) = (x.im, x.re);
            /* We'd scale up by 2 here, but instead it's done when mixing the windows */
            let yr = mult16_32_q15(t1, re).wrapping_add(mult16_32_q15(t0, im));
            let yi = mult16_32_q15(t0, re).wrapping_sub(mult16_32_q15(t1, im));
            [yr, yi].map(|y| pshr32_wrapping(y, post_shift))
        };
        for i in 0..n4 / 2 {
            let j = n4 - 1 - i;
            let [yr0, yi0] = post_rotate(outmid[i], trig[i]);
            let [yr1, yi1] = post_rotate(outmid[j], trig[j]);
            outmid[i] = Complex::new(yr0, yi1);
            outmid[j] = Complex::new(yr1, yi0);
        }

        /* Mirror on both sides for TDAC */
        for i in 0..o2 {
            let j = overlap - 1 - i;
            let (x1, x2) = (out[j], out[i]);
            let (w1, w2) = (window[i], window[j]);
            out[i] = mult16_32_q15(w2, x2).wrapping_sub(mult16_32_q15(w1, x1));
            out[j] = mult16_32_q15(w1, x2).wrapping_add(mult16_32_q15(w2, x1));
        }
    }
}
