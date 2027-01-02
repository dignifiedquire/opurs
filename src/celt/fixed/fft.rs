//! FFT in fixed point, with stages of the radices 2 to 5.
// Upstream C: `celt/kiss_fft.c`, `celt/kiss_fft.h`

use core::f32::consts::FRAC_1_SQRT_2;

use num_complex::Complex;

use super::math::{mult16_32_q15, mult16_32_q16, pshr32, qconst32};

/// Tables of a complex FFT with `nfft` points.
// Upstream C: celt/kiss_fft.h:kiss_fft_state
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FftState<'a> {
    pub nfft: usize,
    /// The factor `1 / nfft` with a shift left by `scale_shift` bits, in Q15.
    pub scale: i16,
    pub scale_shift: i32,
    /// How often `nfft` halves the length of the longest transform, or -1 for that transform.
    pub shift: i32,
    /// The radix of each stage, and the length of the transforms it combines. Ends at the length 1.
    pub factors: [(i32, i32); 8],
    /// The position of each input for [`Self::transform_in_place`].
    pub bitrev: &'a [i16],
    /// The twiddles of the longest transform, in Q15.
    pub twiddles: &'a [Complex<i16>],
}

impl FftState<'_> {
    /// Transforms inputs in the order of [`Self::bitrev`], and divides by `2^downshift`.
    // Upstream C: celt/kiss_fft.c:opus_fft_impl
    pub fn transform_in_place(&self, fout: &mut [Complex<i32>], mut downshift: i32) {
        debug_assert_eq!(self.nfft, fout.len());
        let shift = self.shift.max(0);

        let mut fstride: [i32; 8] = [0; 8];
        fstride[0] = 1;

        let mut levels = 0_usize;
        loop {
            let (p, m) = self.factors[levels];
            fstride[levels + 1] = fstride[levels] * p;
            levels += 1;
            if m == 1 {
                break;
            }
        }

        for i in (0..levels).rev() {
            let (p, m) = self.factors[i];
            let n = fstride[i];
            debug_assert_eq!(fout.len(), (n * p * m) as usize);
            let fstride = (n << shift) as usize;
            let m = m as usize;
            match p {
                2 => {
                    shift_right(fout, &mut downshift, 1);
                    butterfly2(fout, m);
                }
                4 => {
                    shift_right(fout, &mut downshift, 2);
                    butterfly4(fout, fstride, self, m);
                }
                3 => {
                    shift_right(fout, &mut downshift, 2);
                    butterfly3(fout, fstride, self, m);
                }
                5 => {
                    shift_right(fout, &mut downshift, 3);
                    butterfly5(fout, fstride, self, m);
                }
                _ => {}
            }
        }
        let rest = downshift;
        shift_right(fout, &mut downshift, rest);
    }

    /// Performs an FFT on the complex input buffer `fin`, and scales by `1 / nfft`.
    ///
    /// `fin` should be `f[0], f[1], ..., f[nfft-1]`, and `fout` will be
    /// `F[0], F[1], ..., F[nfft-1]`.
    // Upstream C: celt/kiss_fft.c:opus_fft_c
    pub fn transform(&self, fin: &[Complex<i32>], fout: &mut [Complex<i32>]) {
        debug_assert_eq!(fin.len(), self.nfft);
        debug_assert_eq!(fout.len(), self.nfft);
        /* Allows us to scale with mult16_32_q16(), which is faster than
        mult16_32_q15() on ARM. */
        let scale_shift = self.scale_shift - 1;
        for (x, &i) in fin.iter().zip(self.bitrev) {
            fout[i as usize] = Complex::new(
                mult16_32_q16(self.scale, x.re),
                mult16_32_q16(self.scale, x.im),
            );
        }
        self.transform_in_place(fout, scale_shift);
    }
}

// Upstream C: celt/_kiss_fft_guts.h:C_ADD
#[inline]
fn add(a: Complex<i32>, b: Complex<i32>) -> Complex<i32> {
    Complex::new(a.re.wrapping_add(b.re), a.im.wrapping_add(b.im))
}

// Upstream C: celt/_kiss_fft_guts.h:C_SUB
#[inline]
fn sub(a: Complex<i32>, b: Complex<i32>) -> Complex<i32> {
    Complex::new(a.re.wrapping_sub(b.re), a.im.wrapping_sub(b.im))
}

/// Multiplies by a number in Q15.
// Upstream C: celt/_kiss_fft_guts.h:C_MUL
#[must_use]
#[inline]
pub(super) fn mul(a: Complex<i32>, b: Complex<i16>) -> Complex<i32> {
    Complex::new(
        mult16_32_q15(b.re, a.re).wrapping_sub(mult16_32_q15(b.im, a.im)),
        mult16_32_q15(b.im, a.re).wrapping_add(mult16_32_q15(b.re, a.im)),
    )
}

/// Multiplies both parts by a number in Q15.
// Upstream C: celt/_kiss_fft_guts.h:C_MULBYSCALAR
#[inline]
fn mul_by_scalar(c: Complex<i32>, s: i16) -> Complex<i32> {
    Complex::new(mult16_32_q15(s, c.re), mult16_32_q15(s, c.im))
}

/// Shifts right by `step` bits, but by no more than `total`, and subtracts them from `total`.
// Upstream C: celt/kiss_fft.c:fft_downshift
#[inline]
fn shift_right(x: &mut [Complex<i32>], total: &mut i32, step: i32) {
    let shift = step.min(*total);
    *total -= shift;
    let x: &mut [i32] = bytemuck::cast_slice_mut(x);
    // Only a shift by more than one bit rounds to nearest.
    if shift == 1 {
        for x in x {
            *x >>= 1;
        }
    } else if shift > 0 {
        for x in x {
            *x = pshr32(*x, shift);
        }
    }
}

// Upstream C: celt/kiss_fft.c:kf_bfly2
#[inline]
fn butterfly2(fout: &mut [Complex<i32>], m: usize) {
    const TW: i16 = qconst32(FRAC_1_SQRT_2 as f64, 15) as i16;
    /* We know that m==4 here because the radix-2 is just after a radix-4 */
    debug_assert_eq!(m, 4);
    for chunk in fout.chunks_exact_mut(8) {
        let (fout, fout2) = chunk.split_at_mut(4);

        let t = fout2[0];
        fout2[0] = sub(fout[0], t);
        fout[0] = add(fout[0], t);

        let t = Complex::new(
            mult16_32_q15(TW, fout2[1].re.wrapping_add(fout2[1].im)),
            mult16_32_q15(TW, fout2[1].im.wrapping_sub(fout2[1].re)),
        );
        fout2[1] = sub(fout[1], t);
        fout[1] = add(fout[1], t);

        let t = Complex::new(fout2[2].im, fout2[2].re.wrapping_neg());
        fout2[2] = sub(fout[2], t);
        fout[2] = add(fout[2], t);

        let t = Complex::new(
            mult16_32_q15(TW, fout2[3].im.wrapping_sub(fout2[3].re)),
            mult16_32_q15(TW, fout2[3].im.wrapping_add(fout2[3].re).wrapping_neg()),
        );
        fout2[3] = sub(fout[3], t);
        fout[3] = add(fout[3], t);
    }
}

// Upstream C: celt/kiss_fft.c:kf_bfly4
#[inline]
fn butterfly4(fout: &mut [Complex<i32>], fstride: usize, st: &FftState<'_>, m: usize) {
    if m == 1 {
        /* Degenerate case where all the twiddles are 1. */
        for chunk in fout.chunks_exact_mut(4) {
            let scratch0 = sub(chunk[0], chunk[2]);
            chunk[0] = add(chunk[0], chunk[2]);
            let scratch1 = add(chunk[1], chunk[3]);
            chunk[2] = sub(chunk[0], scratch1);
            chunk[0] = add(chunk[0], scratch1);
            let scratch1 = sub(chunk[1], chunk[3]);

            chunk[1].re = scratch0.re.wrapping_add(scratch1.im);
            chunk[1].im = scratch0.im.wrapping_sub(scratch1.re);
            chunk[3].re = scratch0.re.wrapping_sub(scratch1.im);
            chunk[3].im = scratch0.im.wrapping_add(scratch1.re);
        }
    } else {
        let tw = st.twiddles;
        for chunk in fout.chunks_exact_mut(4 * m) {
            let (f0, rest) = chunk.split_at_mut(m);
            let (f1, rest) = rest.split_at_mut(m);
            let (f2, f3) = rest.split_at_mut(m);
            for j in 0..m {
                let scratch0 = mul(f1[j], tw[j * fstride]);
                let scratch1 = mul(f2[j], tw[2 * j * fstride]);
                let scratch2 = mul(f3[j], tw[3 * j * fstride]);

                let scratch5 = sub(f0[j], scratch1);
                let sum = add(f0[j], scratch1);
                let scratch3 = add(scratch0, scratch2);
                let scratch4 = sub(scratch0, scratch2);
                f2[j] = sub(sum, scratch3);
                f0[j] = add(sum, scratch3);

                f1[j].re = scratch5.re.wrapping_add(scratch4.im);
                f1[j].im = scratch5.im.wrapping_sub(scratch4.re);
                f3[j].re = scratch5.re.wrapping_sub(scratch4.im);
                f3[j].im = scratch5.im.wrapping_add(scratch4.re);
            }
        }
    }
}

// Upstream C: celt/kiss_fft.c:kf_bfly3
#[inline]
fn butterfly3(fout: &mut [Complex<i32>], fstride: usize, st: &FftState<'_>, m: usize) {
    const EPI3_IM: i16 = -qconst32(0.866_025_4_f32 as f64, 15) as i16;
    let tw = st.twiddles;
    for chunk in fout.chunks_exact_mut(3 * m) {
        let (f0, rest) = chunk.split_at_mut(m);
        let (f1, f2) = rest.split_at_mut(m);
        for j in 0..m {
            let scratch1 = mul(f1[j], tw[j * fstride]);
            let scratch2 = mul(f2[j], tw[2 * j * fstride]);

            let scratch3 = add(scratch1, scratch2);
            let scratch0 = mul_by_scalar(sub(scratch1, scratch2), EPI3_IM);

            let y = sub(f0[j], Complex::new(scratch3.re >> 1, scratch3.im >> 1));
            f0[j] = add(f0[j], scratch3);

            f1[j].re = y.re.wrapping_sub(scratch0.im);
            f1[j].im = y.im.wrapping_add(scratch0.re);
            f2[j].re = y.re.wrapping_add(scratch0.im);
            f2[j].im = y.im.wrapping_sub(scratch0.re);
        }
    }
}

// Upstream C: celt/kiss_fft.c:kf_bfly5
#[inline]
fn butterfly5(fout: &mut [Complex<i32>], fstride: usize, st: &FftState<'_>, m: usize) {
    const YA: Complex<i16> = Complex::new(
        qconst32(0.309_017_f32 as f64, 15) as i16,
        -qconst32(0.951_056_54_f32 as f64, 15) as i16,
    );
    const YB: Complex<i16> = Complex::new(
        -qconst32(0.809_017_f32 as f64, 15) as i16,
        -qconst32(0.587_785_24_f32 as f64, 15) as i16,
    );
    let tw = st.twiddles;
    for chunk in fout.chunks_exact_mut(5 * m) {
        let (f0, rest) = chunk.split_at_mut(m);
        let (f1, rest) = rest.split_at_mut(m);
        let (f2, rest) = rest.split_at_mut(m);
        let (f3, f4) = rest.split_at_mut(m);
        for u in 0..m {
            let scratch0 = f0[u];

            let scratch1 = mul(f1[u], tw[u * fstride]);
            let scratch2 = mul(f2[u], tw[2 * u * fstride]);
            let scratch3 = mul(f3[u], tw[3 * u * fstride]);
            let scratch4 = mul(f4[u], tw[4 * u * fstride]);

            let scratch7 = add(scratch1, scratch4);
            let scratch10 = sub(scratch1, scratch4);
            let scratch8 = add(scratch2, scratch3);
            let scratch9 = sub(scratch2, scratch3);

            f0[u] = add(f0[u], add(scratch7, scratch8));

            let scratch5 = add(
                scratch0,
                add(
                    mul_by_scalar(scratch7, YA.re),
                    mul_by_scalar(scratch8, YB.re),
                ),
            );
            let scratch6 = Complex::new(
                mult16_32_q15(YA.im, scratch10.im).wrapping_add(mult16_32_q15(YB.im, scratch9.im)),
                mult16_32_q15(YA.im, scratch10.re)
                    .wrapping_add(mult16_32_q15(YB.im, scratch9.re))
                    .wrapping_neg(),
            );

            f1[u] = sub(scratch5, scratch6);
            f4[u] = add(scratch5, scratch6);

            let scratch11 = add(
                scratch0,
                add(
                    mul_by_scalar(scratch7, YB.re),
                    mul_by_scalar(scratch8, YA.re),
                ),
            );
            let scratch12 = Complex::new(
                mult16_32_q15(YA.im, scratch9.im).wrapping_sub(mult16_32_q15(YB.im, scratch10.im)),
                mult16_32_q15(YB.im, scratch10.re).wrapping_sub(mult16_32_q15(YA.im, scratch9.re)),
            );

            f2[u] = add(scratch11, scratch12);
            f3[u] = sub(scratch11, scratch12);
        }
    }
}
