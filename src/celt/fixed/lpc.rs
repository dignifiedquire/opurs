//! Linear prediction coefficient computation in fixed point.
// Upstream C: `celt/celt_lpc.c`

use super::{
    FAST_INT64, SIG_SHIFT,
    math::{
        frac_div32, ilog2, mult16_16, mult16_16_q15, mult32_32_q16, mult32_32_q31, pshr32,
        qconst32, sround16, vshr32,
    },
    pitch::{pitch_xcorr, xcorr_kernel},
};
use crate::celt::lpc::LPC_ORDER;

/// Computes the LPC coefficients in Q12 of a whitening filter for [`fir`].
///
/// This is the Levinson-Durbin recursion. `ac` holds the autocorrelation values
/// at the lags 0 to `lpc.len()`. The recursion bails out once the prediction
/// error drops to `min_error * ac[0]`, and leaves the other coefficients at 0.
/// `min_error` is in Q31.
// Upstream C: celt/celt_lpc.c:_celt_lpc
pub fn compute_lpc(lpc: &mut [i16], ac: &[i32], min_error: i32) {
    let p = lpc.len();
    debug_assert!(ac.len() > p);
    // The coefficients in Q25.
    let mut lpc_q25 = [0i32; LPC_ORDER];
    let lpc_q25 = &mut lpc_q25[..p];
    if ac[0] != 0 {
        let mut error = ac[0];
        let error_thresh = mult32_32_q31(min_error, ac[0]);
        for i in 0..p {
            // Sum up this iteration's reflection coefficient.
            let products = lpc_q25[..i].iter().zip(ac[1..=i].iter().rev());
            let mut rr = if FAST_INT64 {
                let sum: i64 = products.map(|(&a, &b)| i64::from(a) * i64::from(b)).sum();
                (sum >> 31) as i32
            } else {
                products.map(|(&a, &b)| mult32_32_q31(a, b)).sum()
            };
            rr += ac[i + 1] >> 6;
            let r = -frac_div32(rr << 6, error);
            // Update the coefficients and the total error.
            lpc_q25[i] = r >> 6;
            for j in 0..(i + 1) >> 1 {
                let tmp1 = lpc_q25[j];
                let tmp2 = lpc_q25[i - 1 - j];
                lpc_q25[j] = tmp1 + mult32_32_q31(r, tmp2);
                lpc_q25[i - 1 - j] = tmp2 + mult32_32_q31(r, tmp1);
            }
            error -= mult32_32_q31(mult32_32_q31(r, r), error);
            if error <= error_thresh {
                break;
            }
        }
    }

    // Convert the coefficients to 16 bits and ensure there are no wrap-arounds.
    for _ in 0..10 {
        let (mut maxabs, mut idx) = (0, 0);
        for (i, lpc) in lpc_q25.iter().enumerate() {
            if lpc.abs() > maxabs {
                (maxabs, idx) = (lpc.abs(), i);
            }
        }
        let maxabs = pshr32(maxabs, 13);
        if maxabs <= 32767 {
            for (lpc, &lpc_q25) in lpc.iter_mut().zip(&*lpc_q25) {
                *lpc = pshr32(lpc_q25, 13) as i16;
            }
            return;
        }

        // Apply bandwidth expansion.
        let maxabs = maxabs.min(163_838);
        let mut chirp_q16 = const { qconst32(0.999, 16) }
            - ((maxabs - 32767) << 14) / ((maxabs * (idx as i32 + 1)) >> 2);
        let chirp_minus_one_q16 = chirp_q16 - 65536;
        for (i, lpc) in lpc_q25.iter_mut().enumerate() {
            *lpc = mult32_32_q16(chirp_q16, *lpc);
            if i < p - 1 {
                chirp_q16 += pshr32(chirp_q16 * chirp_minus_one_q16, 16);
            }
        }
    }
    // The coefficients still do not fit, and A(z) = 1 takes their place.
    lpc.fill(0);
}

/// Writes the sum of each sample and its `ORDER` predecessors, weighted by `num`, to `y`.
///
/// `x` holds at least `ORDER + y.len()` samples, and the first `ORDER` of them only
/// serve as predecessors. `num[0]` is the weight of the nearest one. The weights are in Q12.
// Upstream C: celt/celt_lpc.c:celt_fir_c
pub fn fir<const ORDER: usize>(x: &[i16], num: &[i16], y: &mut [i16]) {
    let n = y.len();
    debug_assert!(x.len() >= n + ORDER);
    debug_assert!(num.len() >= ORDER);

    // Reverse the numerator coefficients
    let mut rnum = [0i16; ORDER];
    for i in 0..ORDER {
        rnum[i] = num[ORDER - i - 1];
    }

    let x = &x[..n + ORDER];
    let (y4, rest) = y.as_chunks_mut::<4>();
    for (y, x) in y4.iter_mut().zip(x.windows(ORDER + 4).step_by(4)) {
        let mut sum = [0i32; 4];
        for (sum, &x) in sum.iter_mut().zip(&x[ORDER..]) {
            *sum = i32::from(x) << SIG_SHIFT;
        }
        xcorr_kernel(&rnum, x, &mut sum, ORDER);
        *y = sum.map(|sum| sround16(sum, SIG_SHIFT));
    }
    for (y, x) in rest.iter_mut().zip(x[n & !3..].windows(ORDER + 1)) {
        let mut sum = i32::from(x[ORDER]) << SIG_SHIFT;
        for (&num, &x) in rnum.iter().zip(x) {
            sum += mult16_16(num, x);
        }
        *y = sround16(sum, SIG_SHIFT);
    }
}

/// Subtracts the `ORDER` preceding outputs, weighted by `den`, from each of `n` samples in place.
///
/// `n` and `ORDER` are multiples of 4, and `n` is at least `ORDER`. `mem` holds the
/// last `ORDER` outputs, the latest first, and receives the new ones. `yy` is
/// scratch of at least `n + ORDER` values. The samples have [`SIG_SHIFT`] more
/// fractional bits than the outputs in `mem`, and the weights are in Q12.
// Upstream C: celt/celt_lpc.c:celt_iir
pub fn iir<const ORDER: usize>(
    buf: &mut [i32],
    n: usize,
    den: &[i16],
    mem: &mut [i16],
    yy: &mut [i16],
) {
    debug_assert!(buf.len() >= n);
    debug_assert!(den.len() >= ORDER);
    debug_assert!(mem.len() >= ORDER);
    debug_assert!(n & 3 == 0);
    debug_assert!(ORDER & 3 == 0);

    // Reverse the denominator coefficients
    let mut rden = [0i16; ORDER];
    for i in 0..ORDER {
        rden[i] = den[ORDER - i - 1];
    }

    let yy = &mut yy[..n + ORDER];
    for i in 0..ORDER {
        // C keeps the low 16 bits, so -32768 stays as it is.
        yy[i] = -i32::from(mem[ORDER - i - 1]) as i16;
    }
    // The unrolled loop reads up to three values past the ones it has written.
    yy[ORDER..].fill(0);

    for (i, sum) in buf[..n].as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let yy = &mut yy[4 * i..][..ORDER + 4];
        xcorr_kernel(&rden, yy, sum, ORDER);
        // The kernel read zeros for the outputs of this step, so their products are added here.
        let out = &mut yy[ORDER..];
        out[0] = -sround16(sum[0], SIG_SHIFT);
        sum[1] += mult16_16(out[0], den[0]);
        out[1] = -sround16(sum[1], SIG_SHIFT);
        sum[2] += mult16_16(out[1], den[0]);
        sum[2] += mult16_16(out[0], den[1]);
        out[2] = -sround16(sum[2], SIG_SHIFT);
        sum[3] += mult16_16(out[2], den[0]);
        sum[3] += mult16_16(out[1], den[1]);
        sum[3] += mult16_16(out[0], den[2]);
        out[3] = -sround16(sum[3], SIG_SHIFT);
    }
    for i in 0..ORDER {
        // C keeps the low 16 bits of a sample with SIG_SHIFT fractional bits.
        mem[i] = buf[n - i - 1] as i16;
    }
}

/// Computes the autocorrelation of `x` at the lags 0 to `lag`, and returns its scale.
///
/// `ac` is the autocorrelation shifted right by the returned number of bits, or
/// left if it is negative, so that `ac[0]` has 29 bits. A `window` fades in the
/// first `overlap` samples, and fades out the last ones. `xx` is scratch of
/// `x.len()` values.
// Upstream C: celt/celt_lpc.c:_celt_autocorr
pub fn autocorrelation(
    x: &[i16],
    ac: &mut [i32],
    window: Option<&[i16]>,
    overlap: usize,
    lag: usize,
    xx: &mut [i16],
) -> i32 {
    let n = x.len();
    let fast_n = n - lag;
    debug_assert!(n > 0);
    let ac = &mut ac[..=lag];

    let xx = &mut xx[..n];
    xx.copy_from_slice(x);
    if let Some(window) = window {
        for (i, &w) in window[..overlap].iter().enumerate() {
            xx[i] = mult16_16_q15(x[i], w) as i16;
            xx[n - i - 1] = mult16_16_q15(x[n - i - 1], w) as i16;
        }
    }

    let ac0_shift = ilog2((n + (n >> 4)) as i32);
    let mut ac0 = 1 + ((n as i32) << 7);
    for &x in &*xx {
        ac0 += mult16_16(x, x) >> ac0_shift;
    }
    // Consider the effect of rounding-to-nearest when scaling the signal.
    ac0 += ac0 >> 7;
    let shift = ((ilog2(ac0) - 30 + ac0_shift + 1) / 2).max(0);
    if shift > 0 {
        for x in &mut *xx {
            *x = pshr32(i32::from(*x), shift) as i16;
        }
    }

    pitch_xcorr(xx, xx, ac, fast_n);
    for (k, ac) in ac.iter_mut().enumerate() {
        let mut d = 0;
        for (&x, &delayed) in xx[k + fast_n..].iter().zip(&xx[fast_n..]) {
            d += mult16_16(x, delayed);
        }
        *ac += d;
    }

    let shift = 2 * shift;
    if shift == 0 {
        ac[0] += 1;
    }
    // This shift leaves `ac[0]` with 29 bits.
    let normalize = ilog2(ac[0]) - 28;
    for ac in ac {
        *ac = vshr32(*ac, normalize);
    }
    shift + normalize
}
