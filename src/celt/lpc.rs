//! Linear prediction coefficient computation.
//!
//! Upstream C: `celt/celt_lpc.c`

use crate::{
    arch::Arch,
    celt::pitch::{pitch_xcorr, xcorr_kernel},
};

/// Upstream C: celt/celt_lpc.h:CELT_LPC_ORDER
pub(crate) const LPC_ORDER: usize = 24;

/// Computes the coefficients of a whitening filter for [`fir`] with the Levinson-Durbin recursion.
///
/// `ac` holds the autocorrelation at the lags 0 to `lpc.len()`. The recursion
/// stops when the prediction error has at most `min_error` times the energy of
/// the signal, and leaves the other coefficients at 0.
///
/// Upstream C: celt/celt_lpc.c:_celt_lpc
#[inline]
pub(crate) fn compute_lpc(lpc: &mut [f32], ac: &[f32], min_error: f32) {
    let p = lpc.len();
    debug_assert!(ac.len() > p);
    lpc.fill(0.0);
    if ac[0] > 1e-10f32 {
        let mut error = ac[0];
        for i in 0..p {
            let mut rr = 0.0f32;
            for j in 0..i {
                rr += lpc[j] * ac[i - j];
            }
            rr += ac[i + 1];
            let r = -(rr / error);
            lpc[i] = r;
            for j in 0..((i + 1) >> 1) {
                let tmp1 = lpc[j];
                let tmp2 = lpc[i - 1 - j];
                lpc[j] = tmp1 + r * tmp2;
                lpc[i - 1 - j] = tmp2 + r * tmp1;
            }
            error -= r * r * error;
            if error <= min_error * ac[0] {
                break;
            }
        }
    }
}

/// Writes the sum of each sample and its `ord` predecessors, weighted by `num`, to `y`.
///
/// `x` holds at least `ord + y.len()` samples, and the first `ord` of them only
/// serve as predecessors. `num[0]` is the weight of the nearest one.
///
/// Upstream C: celt/celt_lpc.c:celt_fir_c
#[inline]
pub(crate) fn fir(x: &[f32], num: &[f32], y: &mut [f32], ord: usize, arch: Arch) {
    let n = y.len();
    debug_assert!(x.len() >= n + ord);
    debug_assert!(num.len() >= ord);

    // Reverse the numerator coefficients
    let mut rnum = [0.0f32; LPC_ORDER];
    for i in 0..ord {
        rnum[i] = num[ord - i - 1];
    }

    let mut i = 0i32;
    while i < n as i32 - 3 {
        let ix = i as usize;
        let mut sum = [0.0f32; 4];
        // x is indexed with ord offset: x[ord + ix] is the "current" sample
        sum[0] = x[ord + ix];
        sum[1] = x[ord + ix + 1];
        sum[2] = x[ord + ix + 2];
        sum[3] = x[ord + ix + 3];
        xcorr_kernel(&rnum, &x[ix..], &mut sum, ord, arch);
        y[ix] = sum[0];
        y[ix + 1] = sum[1];
        y[ix + 2] = sum[2];
        y[ix + 3] = sum[3];
        i += 4;
    }
    while (i as usize) < n {
        let ix = i as usize;
        let mut sum = x[ord + ix];
        for j in 0..ord {
            sum += rnum[j] * x[ix + j];
        }
        y[ix] = sum;
        i += 1;
    }
}

/// Subtracts the `ord` preceding outputs, weighted by `den`, from each of `n` samples in place.
///
/// `n` and `ord` are multiples of 4, and `n` is at least `ord`. `mem` holds the
/// last `ord` outputs, the latest first, and receives the new ones. `yy` is
/// scratch of at least `n + ord` values.
///
/// Upstream C: celt/celt_lpc.c:celt_iir
#[inline]
pub(crate) fn iir(
    buf: &mut [f32],
    n: usize,
    den: &[f32],
    ord: usize,
    mem: &mut [f32],
    yy: &mut [f32],
    arch: Arch,
) {
    debug_assert!(buf.len() >= n);
    debug_assert!(den.len() >= ord);
    debug_assert!(mem.len() >= ord);
    debug_assert!(ord & 3 == 0);

    // Reverse the denominator coefficients
    let mut rden = [0.0f32; LPC_ORDER];
    for i in 0..ord {
        rden[i] = den[ord - i - 1];
    }

    let yy = &mut yy[..n + ord];
    for i in 0..ord {
        yy[i] = -mem[ord - i - 1];
    }
    // The unrolled loop reads up to three values past the ones it has written.
    yy[ord..].fill(0.0);

    let mut i = 0i32;
    while i < n as i32 - 3 {
        let ix = i as usize;
        let mut sum = [0.0f32; 4];
        sum[0] = buf[ix];
        sum[1] = buf[ix + 1];
        sum[2] = buf[ix + 2];
        sum[3] = buf[ix + 3];
        xcorr_kernel(&rden, &yy[ix..], &mut sum, ord, arch);
        yy[ix + ord] = -sum[0];
        buf[ix] = sum[0];
        // The kernel read zeros for the outputs of this step, so their products are added here.
        sum[1] += yy[ix + ord] * den[0];
        yy[ix + ord + 1] = -sum[1];
        buf[ix + 1] = sum[1];
        sum[2] += yy[ix + ord + 1] * den[0];
        sum[2] += yy[ix + ord] * den[1];
        yy[ix + ord + 2] = -sum[2];
        buf[ix + 2] = sum[2];
        sum[3] += yy[ix + ord + 2] * den[0];
        sum[3] += yy[ix + ord + 1] * den[1];
        sum[3] += yy[ix + ord] * den[2];
        yy[ix + ord + 3] = -sum[3];
        buf[ix + 3] = sum[3];
        i += 4;
    }
    while (i as usize) < n {
        let ix = i as usize;
        let mut sum = buf[ix];
        for j in 0..ord {
            sum -= rden[j] * yy[ix + j];
        }
        yy[ix + ord] = sum;
        buf[ix] = sum;
        i += 1;
    }
    for i in 0..ord {
        mem[i] = buf[n - i - 1];
    }
}

/// Computes the autocorrelation of `x` at the lags 0 to `lag`.
///
/// A `window` fades in the first `overlap` samples, and fades out the last
/// ones. It needs `x.len()` values of scratch in `xx`.
///
/// Upstream C: celt/celt_lpc.c:_celt_autocorr
#[inline]
pub(crate) fn autocorrelation(
    x: &[f32],
    ac: &mut [f32],
    window: Option<&[f32]>,
    overlap: usize,
    lag: usize,
    xx: &mut [f32],
    arch: Arch,
) {
    let n = x.len();
    let fast_n = n - lag;
    debug_assert!(n > 0);
    debug_assert!(ac.len() > lag);

    let xptr: &[f32] = if let Some(win) = window {
        debug_assert!(win.len() >= overlap);
        let xx = &mut xx[..n];
        xx.copy_from_slice(x);
        for i in 0..overlap {
            xx[i] = x[i] * win[i];
            xx[n - i - 1] = x[n - i - 1] * win[i];
        }
        xx
    } else {
        x
    };

    pitch_xcorr(xptr, xptr, &mut ac[..lag + 1], fast_n, arch);

    for k in 0..=lag {
        let mut d = 0.0f32;
        for i in (k + fast_n)..n {
            d += xptr[i] * xptr[i - k];
        }
        ac[k] += d;
    }
}
