//! Linear prediction coefficient computation.
//!
//! Upstream C: `celt/celt_lpc.c`

use crate::{
    arch::Arch,
    celt::pitch::{pitch_xcorr, xcorr_kernel, xcorr_kernel_scalar},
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

/// Writes the sum of each sample and its `ORDER` predecessors, weighted by `num`, to `y`.
///
/// `x` holds at least `ORDER + y.len()` samples, and the first `ORDER` of them only
/// serve as predecessors. `num[0]` is the weight of the nearest one.
///
/// Upstream C: celt/celt_lpc.c:celt_fir_c
#[inline]
pub(crate) fn fir<const ORDER: usize>(x: &[f32], num: &[f32], y: &mut [f32], arch: Arch) {
    let n = y.len();
    debug_assert!(x.len() >= n + ORDER);
    debug_assert!(num.len() >= ORDER);

    // Reverse the numerator coefficients
    let mut rnum = [0.0f32; ORDER];
    for i in 0..ORDER {
        rnum[i] = num[ORDER - i - 1];
    }

    let x = &x[..n + ORDER];
    let (y4, rest) = y.as_chunks_mut::<4>();
    for (sum, x) in y4.iter_mut().zip(x.windows(ORDER + 4).step_by(4)) {
        sum.copy_from_slice(&x[ORDER..]);
        xcorr_kernel_of_len(&rnum, x, sum, arch);
    }
    for (y, x) in rest.iter_mut().zip(x[n & !3..].windows(ORDER + 1)) {
        *y = x[ORDER];
        for (num, x) in rnum.iter().zip(x) {
            *y += num * x;
        }
    }
}

/// Adds the correlations of `x` and `y` at the lags 0 to 3 to `sum`.
#[inline(always)]
fn xcorr_kernel_of_len<const LEN: usize>(
    x: &[f32; LEN],
    y: &[f32],
    sum: &mut [f32; 4],
    arch: Arch,
) {
    if cfg!(all(
        feature = "simd",
        any(target_arch = "x86", target_arch = "x86_64")
    )) {
        xcorr_kernel(x, y, sum, LEN, arch);
    } else {
        xcorr_kernel_of_len_scalar(x, y, sum);
    }
}

/// Adds the correlations of `x` and `y` at the lags 0 to 3 to `sum`.
// This stays a function of its own per length, because the compiler vectorizes it badly inside
// `iir`. On 32-bit ARM it vectorizes nothing, and keeps `x` in registers if it inlines the call.
#[cfg_attr(not(target_arch = "arm"), inline(never))]
#[cfg_attr(target_arch = "arm", inline)]
fn xcorr_kernel_of_len_scalar<const LEN: usize>(x: &[f32; LEN], y: &[f32], sum: &mut [f32; 4]) {
    xcorr_kernel_scalar(x, y, sum, LEN);
}

/// Subtracts the `ORDER` preceding outputs, weighted by `den`, from each of `n` samples in place.
///
/// `n` and `ORDER` are multiples of 4, and `n` is at least `ORDER`. `mem` holds the
/// last `ORDER` outputs, the latest first, and receives the new ones. `yy` is
/// scratch of at least `n + ORDER` values.
///
/// Upstream C: celt/celt_lpc.c:celt_iir
#[inline]
pub(crate) fn iir<const ORDER: usize>(
    buf: &mut [f32],
    n: usize,
    den: &[f32],
    mem: &mut [f32],
    yy: &mut [f32],
    arch: Arch,
) {
    debug_assert!(buf.len() >= n);
    debug_assert!(den.len() >= ORDER);
    debug_assert!(mem.len() >= ORDER);
    debug_assert!(n & 3 == 0);
    debug_assert!(ORDER & 3 == 0);

    // Reverse the denominator coefficients
    let mut rden = [0.0f32; ORDER];
    for i in 0..ORDER {
        rden[i] = den[ORDER - i - 1];
    }

    let yy = &mut yy[..n + ORDER];
    for i in 0..ORDER {
        yy[i] = -mem[ORDER - i - 1];
    }
    // The unrolled loop reads up to three values past the ones it has written.
    yy[ORDER..].fill(0.0);

    for (i, sum) in buf[..n].as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let yy = &mut yy[4 * i..][..ORDER + 4];
        xcorr_kernel_of_len(&rden, yy, sum, arch);
        // The kernel read zeros for the outputs of this step, so their products are added here.
        let out = &mut yy[ORDER..];
        out[0] = -sum[0];
        sum[1] += out[0] * den[0];
        out[1] = -sum[1];
        sum[2] += out[1] * den[0];
        sum[2] += out[0] * den[1];
        out[2] = -sum[2];
        sum[3] += out[2] * den[0];
        sum[3] += out[1] * den[1];
        sum[3] += out[0] * den[2];
        out[3] = -sum[3];
    }
    for i in 0..ORDER {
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
