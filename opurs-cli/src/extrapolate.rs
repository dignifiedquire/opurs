//! Continues audio after its end.

use std::array;

/// The samples after the end, 2.5 ms.
const ADDED: usize = 120;
/// The samples before the end that decide about them, 10 ms.
const USED: usize = 480;
const ORDER: usize = 24;
/// This is `2 * cos(PI / ADDED)`.
const STEP: f32 = 1.999_314_7;

/// Adds samples that fade out, so that the encoder has no sudden end to encode.
// Upstream C: libopusenc/src/opusenc.c:extend_signal
pub(crate) fn extrapolate(pcm: &mut Vec<f32>, channels: usize) {
    let start = pcm.len();
    pcm.resize(start + ADDED * channels, 0.0);
    let used = (start / channels).min(USED);
    if used < 4 * ORDER {
        return;
    }
    let window = window();
    for channel in 0..channels {
        let first = start - used * channels + channel;
        let samples = pcm.iter().skip(first).step_by(channels).copied();
        let mut samples = samples.take(used).collect::<Vec<_>>();
        let filter = predict(&samples);
        for _ in 0..ADDED {
            let last = samples.iter().rev().zip(&filter);
            samples.push(last.fold(0.0, |sum, (sample, factor)| sum - sample * factor));
        }
        let added = samples.iter().skip(used).zip(&window);
        let places = pcm.iter_mut().skip(start + channel).step_by(channels);
        for (place, (sample, factor)) in places.zip(added) {
            *place = sample * factor;
        }
    }
}

/// Returns the factors that fade out. The recursion decides about their rounding.
fn window() -> [f32; ADDED] {
    let (mut last, mut before) = (1.0, 0.5 * STEP);
    let mut window = [1.0; ADDED];
    for value in window.iter_mut().skip(1) {
        *value = STEP * last - before;
        (last, before) = (*value, last);
    }
    window.map(|value| (0.5 + 0.5 * f64::from(value)) as f32)
}

/// Returns the factors that predict a sample from the ones before it.
// Upstream C: libopusenc/src/opusenc.c:vorbis_lpc_from_data
fn predict(samples: &[f32]) -> [f32; ORDER] {
    let correlation = |lag: usize| {
        let pairs = samples.iter().skip(lag).zip(samples);
        let products = pairs.map(|(&a, &b)| f64::from(a) * f64::from(b));
        let sum = products.fold(0.0, |sum, product| sum + product);
        let lag = lag as f64;
        // This is close to a Gaussian window.
        sum - sum * f64::from(0.008f32 * 0.008) * lag * lag
    };
    let correlations: [f64; ORDER + 1] = array::from_fn(correlation);
    let [energy, correlations @ ..] = correlations;
    // The noise floor is about -100 dB.
    let mut error = energy * (1.0 + 1e-7);
    let min_error = 1e-6 * energy + 1e-7;
    let mut factors = Vec::with_capacity(ORDER);
    for (i, correlation) in correlations.iter().enumerate() {
        if error < min_error {
            break;
        }
        let before = correlations.iter().take(i).rev();
        let sum = factors.iter().zip(before);
        let sum = sum.fold(-correlation, |sum, (factor, value)| sum - factor * value);
        let reflection = sum / error;
        let reversed = factors.iter().rev().copied().collect::<Vec<f64>>();
        for (factor, other) in factors.iter_mut().zip(reversed) {
            *factor += reflection * other;
        }
        factors.push(reflection);
        error *= 1.0 - reflection * reflection;
    }
    factors.resize(ORDER, 0.0);
    let mut damping = 1.0;
    array::from_fn(|i| {
        damping *= 0.999;
        factors
            .get(i)
            .map_or(0.0, |factor| (factor * damping) as f32)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signal::{hash, noise};

    fn extrapolate_end(mut pcm: Vec<f32>, channels: usize) -> Vec<f32> {
        let len = pcm.len();
        extrapolate(&mut pcm, channels);
        pcm.split_off(len)
    }

    #[test]
    fn the_samples_equal_those_of_libopusenc() {
        for (channels, frames, expected) in [
            (1, 96, 0x9bde_029d_51a9_9931),
            (1, 479, 0xcdc6_d398_eba1_2a43),
            (1, 1000, 0x0730_b781_a677_132c),
            (2, 480, 0xba52_92d8_5653_d223),
            (6, 100, 0x393e_585f_20bd_c8b0),
        ] {
            let pcm = noise(&mut 1, 0.5, frames * channels);
            let bytes = extrapolate_end(pcm, channels)
                .into_iter()
                .flat_map(f32::to_le_bytes);
            let bytes = bytes.collect::<Vec<_>>();
            assert_eq!(
                hash(&bytes),
                expected,
                "{frames} frames, {channels} channels"
            );
        }
    }

    #[test]
    fn short_input_and_silence_end_with_silence() {
        assert_eq!(
            extrapolate_end(noise(&mut 1, 0.5, 2 * 95), 2),
            [0.0; 2 * ADDED]
        );
        assert_eq!(extrapolate_end(vec![0.0; 1000], 1), [0.0; ADDED]);
    }
}
