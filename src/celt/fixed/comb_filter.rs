//! Comb filter of the pitch prefilter and postfilter in fixed point.
// Upstream C: `celt/celt.c`

use super::{
    Q15ONE, SIG_SAT,
    math::{mult16_16_p15, mult16_16_q15, mult16_32_q15, qconst16},
};
use crate::celt::comb_filter::{COMBFILTER_MAXPERIOD, COMBFILTER_MINPERIOD, Tapset};

/// Gains of the taps for each [`Tapset`], in Q15.
// Upstream C: celt/celt.c:gains
const GAINS: [[i16; 3]; 3] = [
    [
        qconst16(0.306_640_63_f32 as f64, 15),
        qconst16(0.217_041_02_f32 as f64, 15),
        qconst16(0.129_638_67_f32 as f64, 15),
    ],
    [
        qconst16(0.463_867_2_f32 as f64, 15),
        qconst16(0.268_066_4_f32 as f64, 15),
        0,
    ],
    [
        qconst16(0.799_804_7_f32 as f64, 15),
        qconst16(0.100_097_656_f32 as f64, 15),
        0,
    ],
];

/// Period, gain and tap shape of a comb filter.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CombTaps {
    /// Distance between a sample and the center tap, in samples.
    pub period: usize,
    /// The gain in Q15.
    pub gain: i16,
    pub tapset: Tapset,
}

impl CombTaps {
    /// Limits the period to the range the filters support.
    // A filter without gain can come with a period of 0.
    fn clamp_period(self) -> Self {
        let period = self
            .period
            .clamp(COMBFILTER_MINPERIOD, COMBFILTER_MAXPERIOD);
        Self { period, ..self }
    }

    /// Returns the gains of the center tap and of the pairs one and two samples away from it.
    fn gains(self) -> [i16; 3] {
        GAINS[self.tapset as usize].map(|tap| mult16_16_p15(self.gain, tap) as i16)
    }
}

/// Returns the sum of five samples, weighted by the gains of the center tap and of both pairs.
#[inline(always)]
fn sum_taps(x: &[i32], [g0, g1, g2]: [i16; 3]) -> i32 {
    mult16_32_q15(g0, x[2]) + mult16_32_q15(g1, x[3] + x[1]) + mult16_32_q15(g2, x[4] + x[0])
}

/// Filters the sample `x` with constant gains.
#[inline(always)]
fn filter_constant(x: i32, taps: &[i32], gains: [i16; 3]) -> i32 {
    // A bit of bias seems to help here.
    (x + sum_taps(taps, gains) - 1).clamp(-SIG_SAT, SIG_SAT)
}

/// Filters the sample `x` with the gains for the value `w` of the window.
#[inline(always)]
fn filter_fading(
    x: i32,
    old_taps: &[i32],
    new_taps: &[i32],
    old_gains: [i16; 3],
    new_gains: [i16; 3],
    w: i16,
) -> i32 {
    let f = mult16_16_q15(w, w) as i16;
    let old_gains = old_gains.map(|g| mult16_16_q15(Q15ONE - f, g) as i16);
    let new_gains = new_gains.map(|g| mult16_16_q15(f, g) as i16);
    // A bit of bias seems to help here.
    (x + sum_taps(old_taps, old_gains) + sum_taps(new_taps, new_gains) - 3).clamp(-SIG_SAT, SIG_SAT)
}

/// Filters `x` from `x_start` on into `y`, with a fade from `old` to `new`.
///
/// The fade has the length of `window`, and an empty `window` applies `new`
/// from the first sample on. `x` holds at least the longer period plus 2
/// samples before `x_start`.
// Upstream C: celt/celt.c:comb_filter
pub fn comb_filter(
    y: &mut [i32],
    x: &[i32],
    x_start: usize,
    old: CombTaps,
    new: CombTaps,
    mut window: &[i16],
) {
    let input = &x[x_start..][..y.len()];
    if old.gain == 0 && new.gain == 0 {
        y.copy_from_slice(input);
        return;
    }
    let old = old.clamp_period();
    let new = new.clamp_period();
    if old == new {
        window = &[];
    }
    let (old_gains, new_gains) = (old.gains(), new.gains());
    let old_taps = x[x_start - old.period - 2..].windows(5);
    let new_taps = x[x_start - new.period - 2..].windows(5);

    let overlap = window.len();
    let (faded, constant) = y.split_at_mut(overlap);
    let (faded_input, constant_input) = input.split_at(overlap);
    for (((y, &x), &w), (old_taps, new_taps)) in faded
        .iter_mut()
        .zip(faded_input)
        .zip(window)
        .zip(old_taps.zip(new_taps.clone()))
    {
        *y = filter_fading(x, old_taps, new_taps, old_gains, new_gains, w);
    }
    if new.gain == 0 {
        constant.copy_from_slice(constant_input);
        return;
    }
    // Upstream C: celt/celt.c:comb_filter_const_c
    for ((y, &x), taps) in constant
        .iter_mut()
        .zip(constant_input)
        .zip(new_taps.skip(overlap))
    {
        *y = filter_constant(x, taps, new_gains);
    }
}

/// Filters `buf` from `start` on in place, with a fade from `old` to `new`.
///
/// The fade has the length of `window`. `buf` holds at least the longer period
/// plus 2 samples before `start`.
// Upstream C: celt/celt.c:comb_filter
pub fn comb_filter_inplace(
    buf: &mut [i32],
    start: usize,
    old: CombTaps,
    new: CombTaps,
    mut window: &[i16],
) {
    if old.gain == 0 && new.gain == 0 {
        return;
    }
    let old = old.clamp_period();
    let new = new.clamp_period();
    if old == new {
        window = &[];
    }
    let (old_gains, new_gains) = (old.gains(), new.gains());
    // The filter is recursive, because its taps read samples already written. The periods are at
    // least 15, so every tap lies before the current sample.
    let constant_start = start + window.len();
    for (i, &w) in (start..).zip(window) {
        let old_taps = &buf[i - old.period - 2..][..5];
        let new_taps = &buf[i - new.period - 2..][..5];
        buf[i] = filter_fading(buf[i], old_taps, new_taps, old_gains, new_gains, w);
    }
    if new.gain == 0 {
        return;
    }
    // Upstream C: celt/celt.c:comb_filter_const_c
    for i in constant_start..buf.len() {
        let taps = &buf[i - new.period - 2..][..5];
        buf[i] = filter_constant(buf[i], taps, new_gains);
    }
}
