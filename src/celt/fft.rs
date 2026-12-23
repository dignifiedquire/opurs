//! Split-radix FFT implementation.
//!
//! Upstream C: `celt/kiss_fft.c`

#![forbid(unsafe_code)]

use std::{array, f32::consts::FRAC_1_SQRT_2};
/// Upstream C: celt/kiss_fft.h:kiss_fft_cpx
pub type KissFftCpx = num_complex::Complex32;
/// Upstream C: celt/kiss_fft.h:kiss_twiddle_cpx
pub(crate) type KissTwiddleCpx = num_complex::Complex32;

/// Upstream C: celt/kiss_fft.h:kiss_fft_state
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct KissFftState<'a> {
    pub nfft: usize,
    pub scale: f32,
    pub shift: i32,
    pub factors: [(i32, i32); 8],
    pub bitrev: &'a [i16],
    pub twiddles: &'a [KissTwiddleCpx],
}

/// Largest `m` of a radix-3 stage.
const MAX_M3: usize = if cfg!(feature = "qext") { 64 } else { 32 };
/// Largest `m` of a radix-4 stage.
const MAX_M4: usize = 16;
/// Largest `m` of a radix-5 stage.
const MAX_M5: usize = if cfg!(feature = "qext") { 192 } else { 96 };
/// Largest `m` of the radix-3 and radix-5 stages in a 60-point transform.
const SHORT_M: usize = 12;

/// Copies the twiddles of a radix `R + 1` stage with `m` butterflies into one array per input.
// Contiguous twiddles let LLVM vectorize the butterflies.
#[inline]
fn stage_twiddles<const R: usize, const N: usize>(
    st: &KissFftState<'_>,
    fstride: usize,
    m: usize,
) -> [[KissTwiddleCpx; N]; R] {
    let mut tw = [[KissTwiddleCpx::ZERO; N]; R];
    for (k, input_tw) in tw.iter_mut().enumerate() {
        let steps = st.twiddles.chunks_exact((k + 1) * fstride);
        for (tw, step) in input_tw[..m].iter_mut().zip(steps) {
            *tw = step[0];
        }
    }
    tw
}

/// Upstream C: celt/kiss_fft.c:kf_bfly2
#[inline]
fn kf_bfly2(fout: &mut [KissFftCpx], m: usize, n: i32) {
    let tw: f32 = FRAC_1_SQRT_2;
    /* We know that m==4 here because the radix-2 is just after a radix-4 */
    debug_assert_eq!(m, 4);
    debug_assert_eq!(fout.len(), n as usize * 8);
    for chunk in fout.chunks_exact_mut(8) {
        let (fout, fout2) = chunk.split_at_mut(4);

        let t = fout2[0];
        fout2[0] = fout[0] - t;
        fout[0] += t;

        let t = KissFftCpx::new(
            (fout2[1].re + fout2[1].im) * tw,
            (fout2[1].im - fout2[1].re) * tw,
        );
        fout2[1] = fout[1] - t;
        fout[1] += t;

        let t = KissFftCpx::new(fout2[2].im, -fout2[2].re);
        fout2[2] = fout[2] - t;
        fout[2] += t;

        let t = KissFftCpx::new(
            (fout2[3].im - fout2[3].re) * tw,
            -(fout2[3].im + fout2[3].re) * tw,
        );
        fout2[3] = fout[3] - t;
        fout[3] += t;
    }
}
/// Upstream C: celt/kiss_fft.c:kf_bfly4
#[inline]
fn kf_bfly4(fout: &mut [KissFftCpx], fstride: usize, st: &KissFftState<'_>, m: usize) {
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
        let tw = stage_twiddles::<3, MAX_M4>(st, fstride, m);
        for chunk in fout.chunks_exact_mut(4 * m) {
            let (f0, rest) = chunk.split_at_mut(m);
            let (f1, rest) = rest.split_at_mut(m);
            let (f2, f3) = rest.split_at_mut(m);
            kf_bfly4_group(f0, f1, f2, f3, &tw);
        }
    }
}

// The `_group` functions take every part as an argument of its own. This tells LLVM that the parts
// do not alias, and without it the loops are not vectorized.
// `map` is not inlined in every build, and the loops would then check every twiddle index.
#[inline]
fn kf_bfly4_group(
    f0: &mut [KissFftCpx],
    f1: &mut [KissFftCpx],
    f2: &mut [KissFftCpx],
    f3: &mut [KissFftCpx],
    tw: &[[KissTwiddleCpx; MAX_M4]; 3],
) {
    let m = f0.len();
    let (f1, f2, f3) = (&mut f1[..m], &mut f2[..m], &mut f3[..m]);
    let [tw1, tw2, tw3]: [&[KissTwiddleCpx]; 3] = array::from_fn(|k| &tw[k][..m]);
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

        f1[j] = KissFftCpx::new(scratch5.re + scratch4.im, scratch5.im - scratch4.re);
        f3[j] = KissFftCpx::new(scratch5.re - scratch4.im, scratch5.im + scratch4.re);
    }
}

/// Upstream C: celt/kiss_fft.c:kf_bfly3
#[inline]
fn kf_bfly3<const N: usize>(
    fout: &mut [KissFftCpx],
    fstride: usize,
    st: &KissFftState<'_>,
    m: usize,
) {
    let epi3 = st.twiddles[fstride * m];
    let tw = stage_twiddles::<2, N>(st, fstride, m);
    for chunk in fout.chunks_exact_mut(3 * m) {
        let (f0, rest) = chunk.split_at_mut(m);
        let (f1, f2) = rest.split_at_mut(m);
        kf_bfly3_group(f0, f1, f2, &tw, epi3);
    }
}

#[inline]
fn kf_bfly3_group<const N: usize>(
    f0: &mut [KissFftCpx],
    f1: &mut [KissFftCpx],
    f2: &mut [KissFftCpx],
    tw: &[[KissTwiddleCpx; N]; 2],
    epi3: KissTwiddleCpx,
) {
    let m = f0.len();
    let (f1, f2) = (&mut f1[..m], &mut f2[..m]);
    let [tw1, tw2]: [&[KissTwiddleCpx]; 2] = array::from_fn(|k| &tw[k][..m]);
    for j in 0..m {
        let scratch1 = f1[j] * tw1[j];
        let scratch2 = f2[j] * tw2[j];

        let scratch3 = scratch1 + scratch2;
        let scratch0 = (scratch1 - scratch2) * epi3.im;

        let y = f0[j] - scratch3 * 0.5f32;
        f0[j] += scratch3;

        f1[j] = KissFftCpx::new(y.re - scratch0.im, y.im + scratch0.re);
        f2[j] = KissFftCpx::new(y.re + scratch0.im, y.im - scratch0.re);
    }
}

/// Upstream C: celt/kiss_fft.c:kf_bfly5
#[inline]
fn kf_bfly5<const N: usize>(
    fout: &mut [KissFftCpx],
    fstride: usize,
    st: &KissFftState<'_>,
    m: usize,
) {
    let ya = st.twiddles[fstride * m];
    let yb = st.twiddles[fstride * m * 2];
    let tw = stage_twiddles::<4, N>(st, fstride, m);
    for chunk in fout.chunks_exact_mut(5 * m) {
        let (f0, rest) = chunk.split_at_mut(m);
        let (f1, rest) = rest.split_at_mut(m);
        let (f2, rest) = rest.split_at_mut(m);
        let (f3, f4) = rest.split_at_mut(m);
        kf_bfly5_group(f0, f1, f2, f3, f4, &tw, [ya, yb]);
    }
}

#[inline]
fn kf_bfly5_group<const N: usize>(
    f0: &mut [KissFftCpx],
    f1: &mut [KissFftCpx],
    f2: &mut [KissFftCpx],
    f3: &mut [KissFftCpx],
    f4: &mut [KissFftCpx],
    tw: &[[KissTwiddleCpx; N]; 4],
    [ya, yb]: [KissTwiddleCpx; 2],
) {
    let m = f0.len();
    let (f1, f2) = (&mut f1[..m], &mut f2[..m]);
    let (f3, f4) = (&mut f3[..m], &mut f4[..m]);
    let [tw1, tw2, tw3, tw4]: [&[KissTwiddleCpx]; 4] = array::from_fn(|k| &tw[k][..m]);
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
        let scratch6 = KissFftCpx::new(
            scratch10.im * ya.im + scratch9.im * yb.im,
            -(scratch10.re * ya.im + scratch9.re * yb.im),
        );

        f1[u] = scratch5 - scratch6;
        f4[u] = scratch5 + scratch6;

        let scratch11 = scratch0 + (scratch7 * yb.re + scratch8 * ya.re);
        let scratch12 = KissFftCpx::new(
            scratch9.im * ya.im - scratch10.im * yb.im,
            scratch10.re * yb.im - scratch9.re * ya.im,
        );

        f2[u] = scratch11 + scratch12;
        f3[u] = scratch11 - scratch12;
    }
}

/// Upstream C: celt/kiss_fft.c:opus_fft_impl
#[inline]
pub fn opus_fft_impl(st: &KissFftState<'_>, fout: &mut [KissFftCpx]) {
    debug_assert_eq!(st.nfft, fout.len());
    let shift = st.shift.max(0);

    let mut fstride: [i32; 8] = [0; 8];
    fstride[0] = 1;

    let mut levels = 0_usize;
    loop {
        let (p, m) = st.factors[levels];
        fstride[levels + 1] = fstride[levels] * p;
        levels += 1;
        if m == 1 {
            break;
        }
    }

    for i in (0..levels).rev() {
        let (p, m) = st.factors[i];
        let n = fstride[i];
        debug_assert_eq!(fout.len(), (n * p * m) as usize);
        let fstride = (n << shift) as usize;
        let m = m as usize;
        match p {
            2 => kf_bfly2(fout, m, n),
            3 if m <= SHORT_M => kf_bfly3::<SHORT_M>(fout, fstride, st, m),
            3 => kf_bfly3::<MAX_M3>(fout, fstride, st, m),
            4 => kf_bfly4(fout, fstride, st, m),
            5 if m <= SHORT_M => kf_bfly5::<SHORT_M>(fout, fstride, st, m),
            5 => kf_bfly5::<MAX_M5>(fout, fstride, st, m),
            _ => {}
        }
    }
}

/// Upstream C: celt/kiss_fft.c:opus_fft_c
#[inline]
pub fn opus_fft_c(st: &KissFftState<'_>, fin: &[KissFftCpx], fout: &mut [KissFftCpx]) {
    let scale: f32 = st.scale;
    debug_assert_eq!(fin.len(), st.nfft);
    debug_assert_eq!(fout.len(), st.nfft);
    for (&x, &i) in fin.iter().zip(st.bitrev) {
        fout[i as usize] = scale * x;
    }
    opus_fft_impl(st, fout);
}
