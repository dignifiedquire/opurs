//! Converts samples to 16 bits with dither.

/// The filters for 48 kHz, 44.1 kHz and all other rates. The first half is for the errors of the
/// last samples, the second half for the last output of the filter.
const FILTERS: [[[f32; 4]; 2]; 3] = [
    [
        [2.2374, -0.7339, -0.1251, -0.6033],
        [0.9030, 0.0116, -0.5853, -0.2571],
    ],
    [
        [2.2061, -0.4706, -0.2534, -0.6214],
        [1.0587, 0.0676, -0.6054, -0.2738],
    ],
    [[1.0, 0.0, 0.0, 0.0], [0.0; 4]],
];

/// The values of a filter, the last one first.
#[derive(Clone, Debug, Default)]
struct Memory {
    errors: [f32; 4],
    outputs: [f32; 4],
}

/// Adds triangular noise before the rounding, and moves the error to frequencies where it is hard to
/// hear.
#[derive(Debug)]
pub(crate) struct Dither {
    filter: &'static [[f32; 4]; 2],
    gain: f32,
    channels: Vec<Memory>,
    /// The number of silent frames in a row.
    silent_frames: u32,
    seed: u32,
}

impl Dither {
    pub(crate) fn new(rate: u32, channels: usize) -> Self {
        let (filter, headroom) = match rate {
            48_000 => (&FILTERS[0], 15.0),
            44_100 => (&FILTERS[1], 15.0),
            _ => (&FILTERS[2], 3.0),
        };
        Self {
            filter,
            // The noise can raise the peaks, and clipping would make the error worse.
            gain: 32_768.0 - headroom,
            channels: vec![Memory::default(); channels],
            silent_frames: 960,
            seed: 22_222,
        }
    }

    /// Converts interleaved samples. The noise stops during silence.
    // Upstream C: opus-tools/src/opusdec.c:shape_dither_toshort
    pub(crate) fn convert(&mut self, pcm: &[f32]) -> Vec<i16> {
        if self.silent_frames > 64 {
            for memory in &mut self.channels {
                memory.outputs = [0.0; 4];
            }
        }
        let [error_filter, output_filter] = self.filter;
        let mut out = Vec::with_capacity(pcm.len());
        for frame in pcm.chunks_exact(self.channels.len()) {
            let is_muted = self.silent_frames > 16;
            for (&sample, memory) in frame.iter().zip(&mut self.channels) {
                let mut shaped = 0.0;
                for i in 0..4 {
                    shaped +=
                        error_filter[i] * memory.errors[i] - output_filter[i] * memory.outputs[i];
                }
                memory.outputs.rotate_right(1);
                memory.outputs[0] = shaped;
                let value = sample * self.gain - shaped;
                let noise = random(&mut self.seed) - random(&mut self.seed);
                let noise = if is_muted { 0.0 } else { noise };
                let rounded = (value + noise).clamp(-32_768.0, 32_767.0).round_ties_even();
                out.push(rounded as i16);
                memory.errors.rotate_right(1);
                // The error of clipping stays out of the filter, except for small amounts.
                memory.errors[0] = if is_muted {
                    0.0
                } else {
                    (rounded - value).clamp(-1.5, 1.5)
                };
            }
            if frame.iter().all(|&sample| sample == 0.0) {
                self.silent_frames += 1;
            } else {
                self.silent_frames = 0;
            }
        }
        self.silent_frames = self.silent_frames.min(960);
        out
    }
}

/// Returns a number from 0 to 1.
// Upstream C: opus-tools/src/opusdec.c:fast_rand
fn random(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(96_314_165).wrapping_add(907_633_515);
    *seed as f32 * (1.0 / u32::MAX as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signal::{hash, noise};

    #[test]
    fn the_samples_equal_those_of_opusdec() {
        for (rate, channels, expected) in [
            (48_000, 1, 0x3dca_47a3_0998_14ad),
            (48_000, 2, 0x7e3c_ea08_0072_2763),
            (44_100, 1, 0x8c61_831b_5f47_62b9),
            (44_100, 2, 0xe615_8626_4b77_6baf),
            (16_000, 1, 0x4b2a_e002_701c_5eca),
            (16_000, 2, 0xe7cd_5e81_826b_ec1b),
        ] {
            let mut dither = Dither::new(rate, channels);
            let mut seed = 1;
            let mut bytes = Vec::new();
            // Silence of different lengths, quiet and loud noise, and noise above full scale.
            for (frames, gain) in [
                (100, 0.0),
                (1000, 0.001),
                (90, 0.0),
                (30, 0.0),
                (500, 0.5),
                (10, 0.0),
                (700, 1.5),
            ] {
                let pcm = if gain == 0.0 {
                    vec![0.0; frames * channels]
                } else {
                    noise(&mut seed, gain, frames * channels)
                };
                bytes.extend(dither.convert(&pcm).into_iter().flat_map(i16::to_le_bytes));
            }
            assert_eq!(hash(&bytes), expected, "{rate} Hz, {channels} channels");
        }
    }
}
