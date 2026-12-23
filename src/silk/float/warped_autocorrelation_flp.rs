//! Floating-point warped autocorrelation.
//!
//! Upstream c: `silk/float/warped_autocorrelation_FLP.c`

use std::{
    array, mem,
    ops::{Add, Mul, Sub},
};

use crate::silk::define::{MAX_SHAPE_LPC_ORDER, SHAPE_LPC_WIN_MAX};

/// The number of samples filtered in each pass over the allpass sections.
const SAMPLES_PER_PASS: usize = 4;

/// A value for each of two windows.
#[derive(Clone, Copy, Debug, Default)]
struct Pair([f64; 2]);

impl Add for Pair {
    type Output = Self;
    #[inline]
    fn add(self, other: Self) -> Self {
        Self([self.0[0] + other.0[0], self.0[1] + other.0[1]])
    }
}

impl Sub for Pair {
    type Output = Self;
    #[inline]
    fn sub(self, other: Self) -> Self {
        Self([self.0[0] - other.0[0], self.0[1] - other.0[1]])
    }
}

impl Mul for Pair {
    type Output = Self;
    #[inline]
    fn mul(self, other: Self) -> Self {
        Self([self.0[0] * other.0[0], self.0[1] * other.0[1]])
    }
}

/// Computes the first `order + 1` autocorrelations of two windows.
///
/// Upstream c: silk/float/warped_autocorrelation_FLP.c:silk_warped_autocorrelation_FLP
pub fn silk_warped_autocorrelation_flp(
    corr: &mut [[f32; MAX_SHAPE_LPC_ORDER as usize + 1]; 2],
    windows: &[[f32; SHAPE_LPC_WIN_MAX]; 2],
    warping: f32,
    length: usize,
    order: usize,
) {
    // Zeros fill up the last pass, and add nothing to the sums.
    let samples: [_; SHAPE_LPC_WIN_MAX] = array::from_fn(|n| {
        let sample = |window: &[f32; SHAPE_LPC_WIN_MAX]| {
            if n < length {
                f64::from(window[n])
            } else {
                0.0
            }
        };
        Pair(windows.each_ref().map(sample))
    });
    let (samples, _) = samples.as_chunks::<SAMPLES_PER_PASS>();

    let warping = Pair([f64::from(warping); 2]);
    let mut last_input = Pair::default();
    let mut energy = Pair::default();
    let mut state = [Pair::default(); MAX_SHAPE_LPC_ORDER as usize];
    let mut sums = [Pair::default(); MAX_SHAPE_LPC_ORDER as usize];
    for samples in &samples[..length.div_ceil(SAMPLES_PER_PASS)] {
        for &sample in samples {
            energy = energy + sample * sample;
        }
        // Each section filters the outputs of the section before it for all samples of the pass.
        let mut outputs = *samples;
        let mut warped = samples.map(|sample| warping * sample);
        let mut last = mem::replace(&mut last_input, samples[SAMPLES_PER_PASS - 1]);
        for (state, sum) in state[..order].iter_mut().zip(&mut sums[..order]) {
            let mut input = last;
            last = *state;
            let mut warped_output = warping * last;
            for ((output, warped), &sample) in outputs.iter_mut().zip(&mut warped).zip(samples) {
                let next = input + warped_output - *warped;
                *sum = *sum + sample * next;
                input = mem::replace(output, next);
                warped_output = warping * next;
                *warped = warped_output;
            }
            *state = outputs[SAMPLES_PER_PASS - 1];
        }
    }

    for (i, corr) in corr.iter_mut().enumerate() {
        corr[0] = energy.0[i] as f32;
        for (corr, sum) in corr[1..=order].iter_mut().zip(&sums) {
            *corr = sum.0[i] as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn autocorrelate_by_sample(window: &[f32], warping: f32, order: usize) -> Vec<f32> {
        let warping = f64::from(warping);
        let mut state = vec![0.0; order + 1];
        let mut corr = vec![0.0; order + 1];
        for &sample in window {
            let mut output = f64::from(sample);
            for i in 0..=order {
                let input = mem::replace(&mut state[i], output);
                corr[i] += state[0] * output;
                if i < order {
                    output = input + warping * state[i + 1] - warping * output;
                }
            }
        }
        corr.into_iter().map(|corr| corr as f32).collect()
    }

    #[test]
    fn sums_are_added_in_sample_order() {
        let mut seed = 1u32;
        let windows = [(); 2].map(|()| {
            [(); SHAPE_LPC_WIN_MAX].map(|()| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 >> 8) as f32 / 256.0
            })
        });
        for order in (12..=MAX_SHAPE_LPC_ORDER as usize).step_by(2) {
            for length in [88, 120, 180, 239, SHAPE_LPC_WIN_MAX] {
                let mut corr = [[0.0; MAX_SHAPE_LPC_ORDER as usize + 1]; 2];
                silk_warped_autocorrelation_flp(&mut corr, &windows, 0.2438, length, order);
                for (corr, window) in corr.iter().zip(&windows) {
                    let expected = autocorrelate_by_sample(&window[..length], 0.2438, order);
                    assert_eq!(corr[..=order], expected, "{order}, {length}");
                }
            }
        }
    }
}
