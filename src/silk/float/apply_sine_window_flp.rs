//! Floating-point sine window application.
//!
//! Upstream C: `silk/float/apply_sine_window_FLP.c`

use std::{array, f32::consts::PI, iter};
/// The longest slope of a window, 6 ms at 16 kHz.
const MAX_LENGTH: usize = 96;

/// Half of a sine window, for any number of signals.
#[derive(derive_more::Debug)]
pub(super) struct SineSlope {
    /// Each sample is multiplied by one of these first.
    #[debug(skip)]
    scales: [f32; MAX_LENGTH],
    #[debug(skip)]
    sines: [f32; MAX_LENGTH],
    length: usize,
}

impl SineSlope {
    /// Computes a slope from 0 to 1 for `win_type` 1, and from 1 to 0 for `win_type` 2.
    #[must_use]
    pub(super) fn new(win_type: i32, length: usize) -> Self {
        debug_assert!(win_type == 1 || win_type == 2);
        debug_assert!(length & 3 == 0);
        let freq: f32 = PI / (length + 1) as f32;
        let c: f32 = 2.0f32 - freq * freq;
        let (mut s0, mut s1) = if win_type < 2 {
            (0.0f32, freq)
        } else {
            (1.0f32, 0.5f32 * c)
        };
        let mut sines = [0.0; MAX_LENGTH];
        for sines in sines[..length].chunks_exact_mut(4) {
            sines[0] = s0 + s1;
            sines[1] = s1;
            s0 = c * s1 - s0;
            sines[2] = s1 + s0;
            sines[3] = s0;
            s1 = c * s0 - s1;
        }
        // Every other sine is a sum of two.
        let scales = array::from_fn(|k| if k % 2 == 0 { 0.5 } else { 1.0 });
        Self {
            scales,
            sines,
            length,
        }
    }

    /// Writes the windowed `px` to `px_win`.
    pub(super) fn apply(&self, px_win: &mut [f32], px: &[f32]) {
        let weights = iter::zip(&self.scales[..self.length], &self.sines[..self.length]);
        for ((px_win, &px), (&scale, &sine)) in px_win.iter_mut().zip(px).zip(weights) {
            *px_win = px * scale * sine;
        }
    }
}

/// Upstream C: silk/float/apply_sine_window_FLP.c:silk_apply_sine_window_FLP
pub(crate) fn silk_apply_sine_window_flp(
    px_win: &mut [f32],
    px: &[f32],
    win_type: i32,
    length: i32,
) {
    SineSlope::new(win_type, length as usize).apply(px_win, px);
}
