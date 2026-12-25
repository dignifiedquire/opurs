//! Comb filter of the pitch prefilter and postfilter.
//!
//! Upstream C: `celt/celt.c`
//! Upstream C: `celt/celt.h`

use crate::arch::Arch;

/// Upstream C: celt/celt.h:tapset_icdf
pub(crate) const TAPSET_ICDF: [u8; 3] = [2, 1, 0];

/// Upstream C: celt/celt.h:COMBFILTER_MAXPERIOD
pub(crate) const COMBFILTER_MAXPERIOD: usize = 1024;

/// Upstream C: celt/celt.h:COMBFILTER_MINPERIOD
pub(crate) const COMBFILTER_MINPERIOD: usize = 15;

/// Half of QEXT's 240-sample overlap.
#[cfg(feature = "qext")]
const QEXT_MAX_OVERLAP2: usize = 120;

/// Half of QEXT's longest frame.
#[cfg(feature = "qext")]
const QEXT_MAX_N2: usize = 960;

/// Gains of the taps for each [`Tapset`].
///
/// Upstream C: celt/celt.c:gains
const GAINS: [[f32; 3]; 3] = [
    [0.306_640_63_f32, 0.217_041_02_f32, 0.129_638_67_f32],
    [0.463_867_2_f32, 0.268_066_4_f32, 0.0f32],
    [0.799_804_7_f32, 0.100_097_656_f32, 0.0f32],
];

/// Tap shape of a comb filter.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Tapset {
    /// Five taps.
    Wide,
    /// Three taps with about half of the gain in the center tap.
    Medium,
    /// Three taps with most of the gain in the center tap.
    Narrow,
}

impl Tapset {
    /// Returns the tap shape for a symbol of [`TAPSET_ICDF`].
    #[must_use]
    pub(crate) fn from_symbol(symbol: i32) -> Self {
        match symbol {
            0 => Self::Wide,
            1 => Self::Medium,
            _ => Self::Narrow,
        }
    }
}

/// Distance between neighboring taps of a comb filter.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TapSpacing {
    /// One sample, for a signal at 48 kHz.
    Single,
    /// Two samples, for a signal at 96 kHz.
    #[cfg(feature = "qext")]
    Double,
}

/// Period, gain and tap shape of a comb filter.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CombTaps {
    /// Distance between a sample and the center tap, in samples or in pairs of samples at 96 kHz.
    pub period: usize,
    pub gain: f32,
    pub tapset: Tapset,
}

impl CombTaps {
    /// Limits the period to the range the filters support.
    // A filter without gain can come with a period of 0. The upper limit lets the compiler
    // vectorize the loops.
    fn clamp_period(self) -> Self {
        let period = self
            .period
            .clamp(COMBFILTER_MINPERIOD, COMBFILTER_MAXPERIOD);
        Self { period, ..self }
    }

    /// Returns the gains of the center tap and of the pairs one and two samples away from it.
    fn gains(self) -> [f32; 3] {
        GAINS[self.tapset as usize].map(|tap| self.gain * tap)
    }
}

/// Filters the even and the odd samples of a 96 kHz signal in place, each as a signal of 48 kHz.
#[cfg(feature = "qext")]
#[inline]
fn comb_filter_qext_inplace(
    buf: &mut [f32],
    start: usize,
    old: CombTaps,
    new: CombTaps,
    window: &[f32],
    arch: Arch,
) {
    let n2 = (buf.len() - start) / 2;
    let overlap2 = window.len() / 2;
    let mut new_window = [0.0f32; QEXT_MAX_OVERLAP2];
    let new_window = &mut new_window[..overlap2];
    let mut mem_buf = [0.0f32; COMBFILTER_MAXPERIOD + QEXT_MAX_N2];
    let mem_buf = &mut mem_buf[..COMBFILTER_MAXPERIOD + n2];
    for s in 0..2usize {
        for i in 0..overlap2 {
            new_window[i] = window[2 * i + s];
        }
        for (i, mem) in mem_buf.iter_mut().enumerate() {
            *mem = buf[start + 2 * i + s - 2 * COMBFILTER_MAXPERIOD];
        }
        comb_filter_inplace(
            mem_buf,
            COMBFILTER_MAXPERIOD,
            old,
            new,
            new_window,
            arch,
            TapSpacing::Single,
        );
        for i in 0..n2 {
            buf[start + 2 * i + s] = mem_buf[COMBFILTER_MAXPERIOD + i];
        }
    }
}

/// Filters `x` from `x_start` on with constant gains into `y`, one sample at a time.
///
/// `x` holds at least `t + 2` samples before `x_start`.
///
/// Upstream C: celt/celt.c:comb_filter_const_c
#[inline]
pub fn comb_filter_const_scalar(
    y: &mut [f32],
    x: &[f32],
    x_start: usize,
    t: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    let mut x4 = x[x_start - t - 2];
    let mut x3 = x[x_start - t - 1];
    let mut x2 = x[x_start - t];
    let mut x1 = x[x_start - t + 1];
    for (i, y) in y.iter_mut().enumerate() {
        let x0 = x[x_start + i - t + 2];
        *y = x[x_start + i] + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

/// Filters `x` from `x_start` on into `y`, and fades from `old` to `new` over the length of
/// `window`.
///
/// `x` holds at least the longer period plus 2 samples before `x_start`. An empty `window` applies
/// `new` from the first sample on.
///
/// Upstream C: celt/celt.c:comb_filter
#[inline]
pub fn comb_filter(
    y: &mut [f32],
    x: &[f32],
    x_start: usize,
    old: CombTaps,
    new: CombTaps,
    mut window: &[f32],
    arch: Arch,
    spacing: TapSpacing,
) {
    #[cfg(not(feature = "qext"))]
    let _ = spacing;
    #[cfg(feature = "qext")]
    if spacing == TapSpacing::Double {
        comb_filter_qext(y, x, x_start, old, new, window, arch);
        return;
    }
    if old.gain == 0.0f32 && new.gain == 0.0f32 {
        y.copy_from_slice(&x[x_start..x_start + y.len()]);
        return;
    }
    let old = old.clamp_period();
    let new = new.clamp_period();
    let (t0, t1) = (old.period, new.period);
    let [g00, g01, g02] = old.gains();
    let [g10, g11, g12] = new.gains();
    let mut x1 = x[x_start - t1 + 1];
    let mut x2 = x[x_start - t1];
    let mut x3 = x[x_start - t1 - 1];
    let mut x4 = x[x_start - t1 - 2];
    if old == new {
        window = &[];
    }
    let overlap = window.len();
    for (i, w) in window.iter().enumerate() {
        let x0 = x[x_start + i - t1 + 2];
        let f = w * w;
        let p = &x[x_start + i - t0 - 2..][..5];
        y[i] = x[x_start + i]
            + (1.0f32 - f) * g00 * p[2]
            + (1.0f32 - f) * g01 * (p[3] + p[1])
            + (1.0f32 - f) * g02 * (p[4] + p[0])
            + f * g10 * x2
            + f * g11 * (x1 + x3)
            + f * g12 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
    if new.gain == 0.0f32 {
        let n = y.len();
        y[overlap..].copy_from_slice(&x[x_start + overlap..x_start + n]);
        return;
    }
    #[cfg(feature = "simd")]
    {
        super::simd::comb_filter_const(
            &mut y[overlap..],
            x,
            x_start + overlap,
            t1,
            g10,
            g11,
            g12,
            arch,
        );
    }
    #[cfg(not(feature = "simd"))]
    {
        let _ = arch;
        comb_filter_const_scalar(&mut y[overlap..], x, x_start + overlap, t1, g10, g11, g12);
    }
}

/// Filters in place with constant gains, one sample at a time.
///
/// Upstream C: celt/celt.c:comb_filter_const_c
#[inline]
pub(crate) fn comb_filter_const_inplace_scalar(
    buf: &mut [f32],
    start: usize,
    t: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    let mut x4 = buf[start - t - 2];
    let mut x3 = buf[start - t - 1];
    let mut x2 = buf[start - t];
    let mut x1 = buf[start - t + 1];
    for i in start..buf.len() {
        let x0 = buf[i - t + 2];
        buf[i] = buf[i] + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

/// Filters `buf` from `start` on in place, and fades from `old` to `new` over the length of
/// `window`.
///
/// `buf` holds at least the longer period plus 2 samples before `start`.
///
/// Upstream C: celt/celt.c:comb_filter
#[inline]
pub(crate) fn comb_filter_inplace(
    buf: &mut [f32],
    start: usize,
    old: CombTaps,
    new: CombTaps,
    mut window: &[f32],
    arch: Arch,
    spacing: TapSpacing,
) {
    #[cfg(not(feature = "qext"))]
    let _ = spacing;
    #[cfg(feature = "qext")]
    if spacing == TapSpacing::Double {
        comb_filter_qext_inplace(buf, start, old, new, window, arch);
        return;
    }
    if old.gain == 0.0f32 && new.gain == 0.0f32 {
        // In-place with no filtering: nothing to do
        return;
    }
    let old = old.clamp_period();
    let new = new.clamp_period();
    let (t0, t1) = (old.period, new.period);
    let [g00, g01, g02] = old.gains();
    let [g10, g11, g12] = new.gains();
    let mut x1 = buf[start - t1 + 1];
    let mut x2 = buf[start - t1];
    let mut x3 = buf[start - t1 - 1];
    let mut x4 = buf[start - t1 - 2];
    if old == new {
        window = &[];
    }
    let overlap = window.len();
    for (i, w) in window.iter().enumerate() {
        let x0 = buf[start + i - t1 + 2];
        let f = w * w;
        let p = &buf[start + i - t0 - 2..][..5];
        // The filter is recursive, because its taps read samples already written. The periods are
        // at least 15, so every tap lies before the current sample.
        buf[start + i] = buf[start + i]
            + (1.0f32 - f) * g00 * p[2]
            + (1.0f32 - f) * g01 * (p[3] + p[1])
            + (1.0f32 - f) * g02 * (p[4] + p[0])
            + f * g10 * x2
            + f * g11 * (x1 + x3)
            + f * g12 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
    if new.gain == 0.0f32 {
        // In-place with no g1: nothing left to do after overlap
        return;
    }
    #[cfg(feature = "simd")]
    {
        super::simd::comb_filter_const_inplace(buf, start + overlap, t1, g10, g11, g12, arch);
    }
    #[cfg(not(feature = "simd"))]
    {
        let _ = arch;
        comb_filter_const_inplace_scalar(buf, start + overlap, t1, g10, g11, g12);
    }
}

/// Filters the even and the odd samples of a 96 kHz signal, each as a signal of 48 kHz.
///
/// This doubles the distance between the taps and mirrors the frequency response around 24 kHz.
///
/// Upstream C: celt/celt.c:comb_filter_qext
#[cfg(feature = "qext")]
fn comb_filter_qext(
    y: &mut [f32],
    x: &[f32],
    x_start: usize,
    old: CombTaps,
    new: CombTaps,
    window: &[f32],
    arch: Arch,
) {
    let n2 = y.len() / 2;
    let overlap2 = window.len() / 2;
    let mut new_window = [0.0f32; QEXT_MAX_OVERLAP2];
    let new_window = &mut new_window[..overlap2];
    let mut mem_buf = [0.0f32; COMBFILTER_MAXPERIOD + QEXT_MAX_N2];
    let mem_buf = &mut mem_buf[..COMBFILTER_MAXPERIOD + n2];
    let mut buf = [0.0f32; QEXT_MAX_N2];
    let buf = &mut buf[..n2];

    for s in 0..2usize {
        for i in 0..overlap2 {
            new_window[i] = window[2 * i + s];
        }
        for (i, mem) in mem_buf.iter_mut().enumerate() {
            *mem = x[x_start + 2 * i + s - 2 * COMBFILTER_MAXPERIOD];
        }
        for i in 0..n2 {
            buf[i] = y[2 * i + s];
        }
        comb_filter(
            buf,
            mem_buf,
            COMBFILTER_MAXPERIOD,
            old,
            new,
            new_window,
            arch,
            TapSpacing::Single,
        );
        for i in 0..n2 {
            y[2 * i + s] = buf[i];
        }
    }
}
