//! FFT with stages of the radices 2 to 5.
// Upstream C: `celt/kiss_fft.c`

#![forbid(unsafe_code)]

#[cfg(target_arch = "arm")]
use core::ops::Index;
use core::{array, f32::consts::FRAC_1_SQRT_2};

use num_complex::Complex32;

/// Tables of a complex FFT with `nfft` points.
// Upstream C: celt/kiss_fft.h:kiss_fft_state
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FftState<'a> {
    pub nfft: usize,
    /// The factor `1 / nfft` applied by [`Self::transform`].
    pub scale: f32,
    /// How often `nfft` halves the length of the longest transform, or -1 for that transform.
    pub shift: i32,
    /// The radix of each stage, and the length of the transforms it combines. Ends at the length 1.
    pub factors: [(i32, i32); 8],
    /// The position of each input for [`Self::transform_in_place`].
    pub bitrev: &'a [i16],
    /// The twiddles of the longest transform.
    pub twiddles: &'a [Complex32],
}

/// The twiddles of a radix `R + 1` stage with up to `N` butterflies, by input and butterfly.
#[cfg(not(target_arch = "arm"))]
type StageTwiddles<'a, const R: usize, const N: usize> = [[Complex32; N]; R];
#[cfg(target_arch = "arm")]
type StageTwiddles<'a, const R: usize, const N: usize> = [TwiddleSteps<'a>; R];

/// Every `step`th twiddle of `table`.
#[cfg(target_arch = "arm")]
#[derive(Copy, Clone)]
struct TwiddleSteps<'a> {
    table: &'a [Complex32],
    step: usize,
}

#[cfg(target_arch = "arm")]
impl Index<usize> for TwiddleSteps<'_> {
    type Output = Complex32;

    #[inline(always)]
    fn index(&self, i: usize) -> &Complex32 {
        &self.table[i * self.step]
    }
}

/// Returns the first `m` twiddles of an input.
#[cfg(not(target_arch = "arm"))]
#[inline(always)]
fn first(tw: &[Complex32], m: usize) -> &[Complex32] {
    &tw[..m]
}

/// Returns the twiddles of an input.
#[cfg(target_arch = "arm")]
#[inline(always)]
fn first<'a>(tw: &TwiddleSteps<'a>, _m: usize) -> TwiddleSteps<'a> {
    *tw
}

impl FftState<'_> {
    /// Returns the twiddles of a radix `R + 1` stage, without copying them.
    // LLVM does not vectorize the butterflies for 32-bit ARM.
    #[cfg(target_arch = "arm")]
    #[inline]
    fn stage_twiddles<const R: usize, const N: usize>(
        &self,
        fstride: usize,
        _m: usize,
    ) -> StageTwiddles<'_, R, N> {
        array::from_fn(|k| TwiddleSteps {
            table: self.twiddles,
            step: (k + 1) * fstride,
        })
    }

    /// Copies the twiddles of a radix `R + 1` stage with `m` butterflies into one array per input.
    // Contiguous twiddles let LLVM vectorize the butterflies.
    #[cfg(not(target_arch = "arm"))]
    #[inline]
    fn stage_twiddles<const R: usize, const N: usize>(
        &self,
        fstride: usize,
        m: usize,
    ) -> StageTwiddles<'_, R, N> {
        let mut tw = [[Complex32::ZERO; N]; R];
        for (k, input_tw) in tw.iter_mut().enumerate() {
            let steps = self.twiddles.chunks_exact((k + 1) * fstride);
            for (tw, step) in input_tw[..m].iter_mut().zip(steps) {
                *tw = step[0];
            }
        }
        tw
    }

    /// Transforms inputs in the order of [`Self::bitrev`], without scaling.
    // Upstream C: celt/kiss_fft.c:opus_fft_impl
    #[inline]
    pub fn transform_in_place(&self, fout: &mut [Complex32]) {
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
                2 => butterfly2(fout, m, n),
                3 if m <= SHORT_M => butterfly3::<SHORT_M>(fout, fstride, self, m),
                3 => butterfly3::<MAX_M3>(fout, fstride, self, m),
                4 => butterfly4(fout, fstride, self, m),
                5 if m <= SHORT_M => butterfly5::<SHORT_M>(fout, fstride, self, m),
                5 => butterfly5::<MAX_M5>(fout, fstride, self, m),
                _ => {}
            }
        }
    }

    /// Performs an FFT on the complex input buffer `fin`, and scales by `1 / nfft`.
    ///
    /// `fin` should be `f[0], f[1], ..., f[nfft-1]`, and `fout` will be
    /// `F[0], F[1], ..., F[nfft-1]`.
    // Upstream C: celt/kiss_fft.c:opus_fft_c
    #[inline]
    pub fn transform(&self, fin: &[Complex32], fout: &mut [Complex32]) {
        let scale: f32 = self.scale;
        debug_assert_eq!(fin.len(), self.nfft);
        debug_assert_eq!(fout.len(), self.nfft);
        for (&x, &i) in fin.iter().zip(self.bitrev) {
            fout[i as usize] = scale * x;
        }
        self.transform_in_place(fout);
    }
}

/// Largest `m` of a radix-3 stage.
const MAX_M3: usize = if cfg!(feature = "qext") { 64 } else { 32 };
/// Largest `m` of a radix-4 stage.
const MAX_M4: usize = 16;
/// Largest `m` of a radix-5 stage.
const MAX_M5: usize = if cfg!(feature = "qext") { 192 } else { 96 };
/// Largest `m` of the radix-3 and radix-5 stages in a 60-point transform.
const SHORT_M: usize = 12;

// Upstream C: celt/kiss_fft.c:kf_bfly2
#[inline]
fn butterfly2(fout: &mut [Complex32], m: usize, n: i32) {
    let tw: f32 = FRAC_1_SQRT_2;
    /* We know that m==4 here because the radix-2 is just after a radix-4 */
    debug_assert_eq!(m, 4);
    debug_assert_eq!(fout.len(), n as usize * 8);
    for chunk in fout.chunks_exact_mut(8) {
        let (fout, fout2) = chunk.split_at_mut(4);

        let t = fout2[0];
        fout2[0] = fout[0] - t;
        fout[0] += t;

        let t = Complex32::new(
            (fout2[1].re + fout2[1].im) * tw,
            (fout2[1].im - fout2[1].re) * tw,
        );
        fout2[1] = fout[1] - t;
        fout[1] += t;

        let t = Complex32::new(fout2[2].im, -fout2[2].re);
        fout2[2] = fout[2] - t;
        fout[2] += t;

        let t = Complex32::new(
            (fout2[3].im - fout2[3].re) * tw,
            -(fout2[3].im + fout2[3].re) * tw,
        );
        fout2[3] = fout[3] - t;
        fout[3] += t;
    }
}
// Upstream C: celt/kiss_fft.c:kf_bfly4
#[inline]
fn butterfly4(fout: &mut [Complex32], fstride: usize, st: &FftState<'_>, m: usize) {
    if m == 1 {
        /* Degenerate case where all the twiddles are 1. */
        for chunk in fout.chunks_exact_mut(4) {
            let scratch0 = chunk[0] - chunk[2];
            chunk[0] += chunk[2];
            let scratch1 = chunk[1] + chunk[3];
            chunk[2] = chunk[0] - scratch1;
            chunk[0] += scratch1;
            let scratch1 = chunk[1] - chunk[3];

            chunk[1].re = scratch0.re + scratch1.im;
            chunk[1].im = scratch0.im - scratch1.re;
            chunk[3].re = scratch0.re - scratch1.im;
            chunk[3].im = scratch0.im + scratch1.re;
        }
    } else {
        let tw = st.stage_twiddles::<3, MAX_M4>(fstride, m);
        for chunk in fout.chunks_exact_mut(4 * m) {
            let (f0, rest) = chunk.split_at_mut(m);
            let (f1, rest) = rest.split_at_mut(m);
            let (f2, f3) = rest.split_at_mut(m);
            butterfly4_group(f0, f1, f2, f3, &tw);
        }
    }
}

// The `_group` functions take every part as an argument of its own. This tells LLVM that the parts
// do not alias, and without it the loops are not vectorized.
// `map` is not inlined in every build, and the loops would then check every twiddle index.
#[inline]
fn butterfly4_group(
    f0: &mut [Complex32],
    f1: &mut [Complex32],
    f2: &mut [Complex32],
    f3: &mut [Complex32],
    tw: &StageTwiddles<'_, 3, MAX_M4>,
) {
    let m = f0.len();
    let (f1, f2, f3) = (&mut f1[..m], &mut f2[..m], &mut f3[..m]);
    let [tw1, tw2, tw3] = array::from_fn(|k| first(&tw[k], m));
    for j in 0..m {
        let scratch0 = f1[j] * tw1[j];
        let scratch1 = f2[j] * tw2[j];
        let scratch2 = f3[j] * tw3[j];

        let scratch5 = f0[j] - scratch1;
        let sum = f0[j] + scratch1;
        let scratch3 = scratch0 + scratch2;
        let scratch4 = scratch0 - scratch2;
        f2[j] = sum - scratch3;
        f0[j] = sum + scratch3;

        f1[j] = Complex32::new(scratch5.re + scratch4.im, scratch5.im - scratch4.re);
        f3[j] = Complex32::new(scratch5.re - scratch4.im, scratch5.im + scratch4.re);
    }
}

// Upstream C: celt/kiss_fft.c:kf_bfly3
#[inline]
fn butterfly3<const N: usize>(fout: &mut [Complex32], fstride: usize, st: &FftState<'_>, m: usize) {
    let epi3 = st.twiddles[fstride * m];
    let tw = st.stage_twiddles::<2, N>(fstride, m);
    for chunk in fout.chunks_exact_mut(3 * m) {
        let (f0, rest) = chunk.split_at_mut(m);
        let (f1, f2) = rest.split_at_mut(m);
        butterfly3_group::<N>(f0, f1, f2, &tw, epi3);
    }
}

#[inline]
fn butterfly3_group<const N: usize>(
    f0: &mut [Complex32],
    f1: &mut [Complex32],
    f2: &mut [Complex32],
    tw: &StageTwiddles<'_, 2, N>,
    epi3: Complex32,
) {
    let m = f0.len();
    let (f1, f2) = (&mut f1[..m], &mut f2[..m]);
    let [tw1, tw2] = array::from_fn(|k| first(&tw[k], m));
    for j in 0..m {
        let scratch1 = f1[j] * tw1[j];
        let scratch2 = f2[j] * tw2[j];

        let scratch3 = scratch1 + scratch2;
        let scratch0 = (scratch1 - scratch2) * epi3.im;

        let y = f0[j] - scratch3 * 0.5f32;
        f0[j] += scratch3;

        f1[j] = Complex32::new(y.re - scratch0.im, y.im + scratch0.re);
        f2[j] = Complex32::new(y.re + scratch0.im, y.im - scratch0.re);
    }
}

// Upstream C: celt/kiss_fft.c:kf_bfly5
#[inline]
fn butterfly5<const N: usize>(fout: &mut [Complex32], fstride: usize, st: &FftState<'_>, m: usize) {
    let ya = st.twiddles[fstride * m];
    let yb = st.twiddles[fstride * m * 2];
    let tw = st.stage_twiddles::<4, N>(fstride, m);
    for chunk in fout.chunks_exact_mut(5 * m) {
        let (f0, rest) = chunk.split_at_mut(m);
        let (f1, rest) = rest.split_at_mut(m);
        let (f2, rest) = rest.split_at_mut(m);
        let (f3, f4) = rest.split_at_mut(m);
        butterfly5_group::<N>(f0, f1, f2, f3, f4, &tw, [ya, yb]);
    }
}

#[inline]
fn butterfly5_group<const N: usize>(
    f0: &mut [Complex32],
    f1: &mut [Complex32],
    f2: &mut [Complex32],
    f3: &mut [Complex32],
    f4: &mut [Complex32],
    tw: &StageTwiddles<'_, 4, N>,
    [ya, yb]: [Complex32; 2],
) {
    let m = f0.len();
    let (f1, f2) = (&mut f1[..m], &mut f2[..m]);
    let (f3, f4) = (&mut f3[..m], &mut f4[..m]);
    let [tw1, tw2, tw3, tw4] = array::from_fn(|k| first(&tw[k], m));
    for u in 0..m {
        let scratch0 = f0[u];

        let scratch1 = f1[u] * tw1[u];
        let scratch2 = f2[u] * tw2[u];
        let scratch3 = f3[u] * tw3[u];
        let scratch4 = f4[u] * tw4[u];

        let scratch7 = scratch1 + scratch4;
        let scratch10 = scratch1 - scratch4;
        let scratch8 = scratch2 + scratch3;
        let scratch9 = scratch2 - scratch3;

        f0[u] += scratch7 + scratch8;

        let scratch5 = scratch0 + (scratch7 * ya.re + scratch8 * yb.re);
        let scratch6 = Complex32::new(
            scratch10.im * ya.im + scratch9.im * yb.im,
            -(scratch10.re * ya.im + scratch9.re * yb.im),
        );

        f1[u] = scratch5 - scratch6;
        f4[u] = scratch5 + scratch6;

        let scratch11 = scratch0 + (scratch7 * yb.re + scratch8 * ya.re);
        let scratch12 = Complex32::new(
            scratch9.im * ya.im - scratch10.im * yb.im,
            scratch10.re * yb.im - scratch9.re * ya.im,
        );

        f2[u] = scratch11 + scratch12;
        f3[u] = scratch11 - scratch12;
    }
}
