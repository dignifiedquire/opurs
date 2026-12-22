//! Shared CELT constants, type aliases, comb filter, and utility functions.
//!
//! Upstream C: `celt/celt.c`, `celt/celt.h`

#[cfg(feature = "qext")]
use std::ptr;

use crate::{arch::Arch, celt::modes::OpusCustomMode};

pub(crate) const TRIM_ICDF: [u8; 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0];
pub(crate) const SPREAD_ICDF: [u8; 4] = [25, 23, 2, 0];
pub(crate) const TAPSET_ICDF: [u8; 3] = [2, 1, 0];
pub(crate) const TF_SELECT_TABLE: [[i8; 8]; 4] = [
    [0, -1, 0, -1, 0, -1, 0, -1],
    [0, -1, 0, -2, 1, 0, 1, -1],
    [0, -2, 0, -3, 2, 0, 1, -1],
    [0, -2, 0, -3, 3, 0, 1, -1],
];

pub(crate) const COMBFILTER_MAXPERIOD: i32 = 1024;
pub(crate) const COMBFILTER_MINPERIOD: i32 = 15;

/// Half of QEXT's 240-sample overlap.
#[cfg(feature = "qext")]
const QEXT_MAX_OVERLAP2: usize = 120;
/// Half of QEXT's longest frame.
#[cfg(feature = "qext")]
const QEXT_MAX_N2: usize = 960;

const GAINS: [[f32; 3]; 3] = [
    [0.306_640_63_f32, 0.217_041_02_f32, 0.129_638_67_f32],
    [0.463_867_2_f32, 0.268_066_4_f32, 0.0f32],
    [0.799_804_7_f32, 0.100_097_656_f32, 0.0f32],
];

/// Returns `x` unchanged, as upstream's float `SATURATE` does.
#[inline]
fn saturate_sig(x: f32) -> f32 {
    x
}

#[cfg(feature = "qext")]
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn comb_filter_qext_inplace(
    buf: &mut [f32],
    start: usize,
    t0: i32,
    t1: i32,
    n: i32,
    g0: f32,
    g1: f32,
    tapset0: i32,
    tapset1: i32,
    window: &[f32],
    overlap: i32,
    arch: Arch,
) {
    let n2 = (n / 2) as usize;
    let overlap2 = (overlap / 2) as usize;
    let mut new_window = [0.0f32; QEXT_MAX_OVERLAP2];
    let new_window = &mut new_window[..overlap2];
    let mut mem_buf = [0.0f32; COMBFILTER_MAXPERIOD as usize + QEXT_MAX_N2];
    let mem_buf = &mut mem_buf[..COMBFILTER_MAXPERIOD as usize + n2];
    for s in 0..2usize {
        for i in 0..overlap2 {
            new_window[i] = window[2 * i + s];
        }
        for (i, mem) in mem_buf.iter_mut().enumerate() {
            let src_idx = start as isize + (2 * i + s) as isize - 2 * COMBFILTER_MAXPERIOD as isize;
            *mem = buf[src_idx as usize];
        }
        let cf_start = COMBFILTER_MAXPERIOD as usize;
        comb_filter_inplace(
            mem_buf,
            cf_start,
            t0,
            t1,
            n2 as i32,
            g0,
            g1,
            tapset0,
            tapset1,
            new_window,
            overlap2 as i32,
            arch,
        );
        for i in 0..n2 {
            buf[start + 2 * i + s] = mem_buf[cf_start + i];
        }
    }
}

pub(crate) fn resampling_factor(rate: i32) -> i32 {
    match rate {
        #[cfg(feature = "qext")]
        96000 => 1,
        48000 => 1,
        24000 => 2,
        16000 => 3,
        12000 => 4,
        8000 => 6,
        _ => 0,
    }
}

///
/// Constant-coefficient comb filter inner loop.
/// `x` must contain at least `T+2` samples before `x_start` for lookback.
/// Upstream C: celt/celt.c:comb_filter_const_c
#[inline]
pub fn comb_filter_const_c(
    y: &mut [f32],
    y_start: usize,
    x: &[f32],
    x_start: usize,
    t: i32,
    n: i32,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    let t = t as usize;
    let mut x4 = x[x_start - t - 2];
    let mut x3 = x[x_start - t - 1];
    let mut x2 = x[x_start - t];
    let mut x1 = x[x_start - t + 1];
    for i in 0..n as usize {
        let x0 = x[x_start + i - t + 2];
        y[y_start + i] =
            saturate_sig(x[x_start + i] + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4));
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

///
/// Comb filter with separate input/output buffers. The input buffer `x`
/// must have lookback data: `x[x_start - T - 2]` through `x[x_start + N - 1]`
/// must be valid. Output is written to `y[y_start..y_start + N]`.
/// `window` may be empty if `overlap` is 0.
/// Upstream C: celt/celt.c:comb_filter
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub fn comb_filter(
    y: &mut [f32],
    y_start: usize,
    x: &[f32],
    x_start: usize,
    mut t0: i32,
    mut t1: i32,
    n: i32,
    g0: f32,
    g1: f32,
    tapset0: i32,
    tapset1: i32,
    window: &[f32],
    mut overlap: i32,
    _arch: Arch,
) {
    #[cfg(feature = "qext")]
    if overlap == 240 {
        comb_filter_qext(
            y, y_start, x, x_start, t0, t1, n, g0, g1, tapset0, tapset1, window, overlap, _arch,
        );
        return;
    }
    if g0 == 0.0f32 && g1 == 0.0f32 {
        y[y_start..y_start + n as usize].copy_from_slice(&x[x_start..x_start + n as usize]);
        return;
    }
    t0 = if t0 > 15 { t0 } else { 15 };
    t1 = if t1 > 15 { t1 } else { 15 };
    let g00 = g0 * GAINS[tapset0 as usize][0];
    let g01 = g0 * GAINS[tapset0 as usize][1];
    let g02 = g0 * GAINS[tapset0 as usize][2];
    let g10 = g1 * GAINS[tapset1 as usize][0];
    let g11 = g1 * GAINS[tapset1 as usize][1];
    let g12 = g1 * GAINS[tapset1 as usize][2];
    let mut x1 = x[x_start - t1 as usize + 1];
    let mut x2 = x[x_start - t1 as usize];
    let mut x3 = x[x_start - t1 as usize - 1];
    let mut x4 = x[x_start - t1 as usize - 2];
    if g0 == g1 && t0 == t1 && tapset0 == tapset1 {
        overlap = 0;
    }
    let mut i = 0;
    while i < overlap {
        let iu = i as usize;
        let x0 = x[x_start + iu - t1 as usize + 2];
        let f = window[iu] * window[iu];
        y[y_start + iu] = saturate_sig(
            x[x_start + iu]
                + (1.0f32 - f) * g00 * x[x_start + iu - t0 as usize]
                + (1.0f32 - f)
                    * g01
                    * (x[x_start + iu - t0 as usize + 1] + x[x_start + iu - t0 as usize - 1])
                + (1.0f32 - f)
                    * g02
                    * (x[x_start + iu - t0 as usize + 2] + x[x_start + iu - t0 as usize - 2])
                + f * g10 * x2
                + f * g11 * (x1 + x3)
                + f * g12 * (x0 + x4),
        );
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
        i += 1;
    }
    if g1 == 0.0f32 {
        let ov = overlap as usize;
        y[y_start + ov..y_start + n as usize]
            .copy_from_slice(&x[x_start + ov..x_start + n as usize]);
        return;
    }
    #[cfg(feature = "simd")]
    {
        super::simd::comb_filter_const(
            y,
            y_start + i as usize,
            x,
            x_start + i as usize,
            t1,
            n - i,
            g10,
            g11,
            g12,
            _arch,
        );
    }
    #[cfg(not(feature = "simd"))]
    {
        comb_filter_const_c(
            y,
            y_start + i as usize,
            x,
            x_start + i as usize,
            t1,
            n - i,
            g10,
            g11,
            g12,
        );
    }
    let tail_start = y_start + i as usize;
    y[tail_start..y_start + n as usize]
        .iter_mut()
        .for_each(|v| *v = saturate_sig(*v));
}

///
/// In-place comb filter where input and output are in the same buffer.
/// The buffer must have lookback data before `start`. Reads from
/// `buf[start - T - 2..]` and writes to `buf[start..start + N]`.
/// Upstream C: celt/celt.c:comb_filter (in-place variant)
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn comb_filter_inplace(
    buf: &mut [f32],
    start: usize,
    mut t0: i32,
    mut t1: i32,
    n: i32,
    g0: f32,
    g1: f32,
    tapset0: i32,
    tapset1: i32,
    window: &[f32],
    mut overlap: i32,
    _arch: Arch,
) {
    #[cfg(feature = "qext")]
    if overlap == 240 {
        comb_filter_qext_inplace(
            buf, start, t0, t1, n, g0, g1, tapset0, tapset1, window, overlap, _arch,
        );
        return;
    }
    if g0 == 0.0f32 && g1 == 0.0f32 {
        // In-place with no filtering: nothing to do
        return;
    }
    t0 = if t0 > 15 { t0 } else { 15 };
    t1 = if t1 > 15 { t1 } else { 15 };
    let g00 = g0 * GAINS[tapset0 as usize][0];
    let g01 = g0 * GAINS[tapset0 as usize][1];
    let g02 = g0 * GAINS[tapset0 as usize][2];
    let g10 = g1 * GAINS[tapset1 as usize][0];
    let g11 = g1 * GAINS[tapset1 as usize][1];
    let g12 = g1 * GAINS[tapset1 as usize][2];
    let mut x1 = buf[start - t1 as usize + 1];
    let mut x2 = buf[start - t1 as usize];
    let mut x3 = buf[start - t1 as usize - 1];
    let mut x4 = buf[start - t1 as usize - 2];
    if g0 == g1 && t0 == t1 && tapset0 == tapset1 {
        overlap = 0;
    }
    let mut i: usize = 0;
    while i < overlap as usize {
        let x0 = buf[start + i - t1 as usize + 2];
        let f = window[i] * window[i];
        // Since T >= 15, reads at [start + i - T] are always before writes at [start + i]
        buf[start + i] = saturate_sig(
            buf[start + i]
                + (1.0f32 - f) * g00 * buf[start + i - t0 as usize]
                + (1.0f32 - f)
                    * g01
                    * (buf[start + i - t0 as usize + 1] + buf[start + i - t0 as usize - 1])
                + (1.0f32 - f)
                    * g02
                    * (buf[start + i - t0 as usize + 2] + buf[start + i - t0 as usize - 2])
                + f * g10 * x2
                + f * g11 * (x1 + x3)
                + f * g12 * (x0 + x4),
        );
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
        i += 1;
    }
    if g1 == 0.0f32 {
        // In-place with no g1: nothing left to do after overlap
        return;
    }
    // Constant-coefficient section: T >= 15 guarantees reads are always behind writes.
    // SIMD dispatch handles in-place aliasing internally.
    #[cfg(feature = "simd")]
    {
        let pos = start + i;
        let remain = (n as usize) - i;
        super::simd::comb_filter_const_inplace(buf, pos, t1, remain as i32, g10, g11, g12, _arch);
    }
    #[cfg(not(feature = "simd"))]
    {
        let t = t1 as usize;
        let pos = start + i;
        let remain = (n as usize) - i;
        let mut xv4 = buf[pos - t - 2];
        let mut xv3 = buf[pos - t - 1];
        let mut xv2 = buf[pos - t];
        let mut xv1 = buf[pos - t + 1];
        for j in 0..remain {
            let xv0 = buf[pos + j - t + 2];
            buf[pos + j] = buf[pos + j] + g10 * xv2 + g11 * (xv1 + xv3) + g12 * (xv0 + xv4);
            xv4 = xv3;
            xv3 = xv2;
            xv2 = xv1;
            xv1 = xv0;
        }
    }
    let tail_start = start + i;
    buf[tail_start..start + n as usize]
        .iter_mut()
        .for_each(|v| *v = saturate_sig(*v));
}

/// Comb filter for 96 kHz QEXT operation.
///
/// At 96 kHz, we double the period and the spacing between taps, which is equivalent
/// to creating a mirror image of the filter around 24 kHz. Even and odd samples
/// are processed completely independently.
///
/// Upstream C: celt/celt.c:comb_filter_qext
#[cfg(feature = "qext")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn comb_filter_qext(
    y: &mut [f32],
    y_start: usize,
    x: &[f32],
    x_start: usize,
    t0: i32,
    t1: i32,
    n: i32,
    g0: f32,
    g1: f32,
    tapset0: i32,
    tapset1: i32,
    window: &[f32],
    overlap: i32,
    arch: Arch,
) {
    let n2 = (n / 2) as usize;
    let overlap2 = (overlap / 2) as usize;
    let mut new_window = [0.0f32; QEXT_MAX_OVERLAP2];
    let new_window = &mut new_window[..overlap2];
    let mut mem_buf = [0.0f32; COMBFILTER_MAXPERIOD as usize + QEXT_MAX_N2];
    let mem_buf = &mut mem_buf[..COMBFILTER_MAXPERIOD as usize + n2];
    let mut buf = [0.0f32; QEXT_MAX_N2];
    let buf = &mut buf[..n2];

    // Process even (s=0) and odd (s=1) samples independently.
    for s in 0..2usize {
        for i in 0..overlap2 {
            new_window[i] = window[2 * i + s];
        }

        // Build deinterleaved memory buffer: mem_buf[0..COMBFILTER_MAXPERIOD + N2]
        for (i, mem) in mem_buf.iter_mut().enumerate() {
            // x[x_start + 2*i + s - 2*COMBFILTER_MAXPERIOD]
            let src_idx =
                x_start as isize + (2 * i + s) as isize - 2 * COMBFILTER_MAXPERIOD as isize;
            *mem = x[src_idx as usize];
        }

        let in_place = ptr::eq(
            y.as_ptr().wrapping_add(y_start),
            x.as_ptr().wrapping_add(x_start),
        );

        if in_place {
            // In-place: work in mem_buf directly, matching x==y C behavior.
            let cf_start = COMBFILTER_MAXPERIOD as usize;
            comb_filter_inplace(
                mem_buf,
                cf_start,
                t0,
                t1,
                n2 as i32,
                g0,
                g1,
                tapset0,
                tapset1,
                new_window,
                overlap2 as i32,
                arch,
            );
            // Write back interleaved
            for i in 0..n2 {
                y[y_start + 2 * i + s] = mem_buf[cf_start + i];
            }
        } else {
            // Separate output: deinterleave y into buf, apply filter, reinterleave
            for i in 0..n2 {
                buf[i] = y[y_start + 2 * i + s];
            }
            let cf_start = COMBFILTER_MAXPERIOD as usize;
            comb_filter(
                buf,
                0,
                mem_buf,
                cf_start,
                t0,
                t1,
                n2 as i32,
                g0,
                g1,
                tapset0,
                tapset1,
                new_window,
                overlap2 as i32,
                arch,
            );
            for i in 0..n2 {
                y[y_start + 2 * i + s] = buf[i];
            }
        }
    }
}

/// Upstream C: celt/celt.c:init_caps
pub(crate) fn init_caps(m: &OpusCustomMode, cap: &mut [i32], lm: i32, c: i32) {
    for (i, cap_i) in cap.iter_mut().enumerate().take(m.nb_ebands) {
        let n = (m.e_bands[i + 1] as i32 - m.e_bands[i] as i32) << lm;
        *cap_i = ((m.cache.caps[m.nb_ebands * (2 * lm as usize + c as usize - 1) + i] as i32 + 64)
            * c
            * n)
            >> 2;
    }
}

#[cfg_attr(
    not(feature = "internals"),
    allow(dead_code, reason = "used through `internals`")
)]
pub fn opus_strerror(error: i32) -> &'static str {
    const ERROR_STRINGS: [&str; 8] = [
        "success",
        "invalid argument",
        "buffer too small",
        "internal error",
        "corrupted stream",
        "request not implemented",
        "invalid state",
        "memory allocation failed",
    ];
    if !(-7..=0).contains(&error) {
        "unknown error"
    } else {
        ERROR_STRINGS[-error as usize]
    }
}

/// Returns the library name and version, such as `opurs 0.3.0`.
#[must_use]
pub fn opus_get_version_string() -> &'static str {
    use std::sync::OnceLock;

    static VERSION: OnceLock<String> = OnceLock::new();
    VERSION
        .get_or_init(|| {
            format!(
                "opurs {}",
                option_env!("CARGO_PKG_VERSION").unwrap_or("unknown")
            )
        })
        .as_str()
}
