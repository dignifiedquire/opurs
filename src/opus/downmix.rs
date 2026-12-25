//! Mono downmix of the input for the tonality analysis.
//!
//! Upstream C: `src/analysis.c`
//! Upstream C: `src/opus_encoder.c`

use crate::{celt::float_cast::SIG_SCALE, opus::analysis::ANALYSIS_BUF_SIZE};

/// The scratch values [`AnalysisInput::downmix_and_resample`] needs.
///
/// A call produces at most `ANALYSIS_BUF_SIZE` samples at 24 kHz. Input at 48 kHz has twice as
/// many, and so has input at 16 kHz after its samples are tripled.
pub(crate) const DOWNMIX_BUF_SIZE: usize = 2 * ANALYSIS_BUF_SIZE;

/// Interleaved PCM samples in one of the formats of the API.
#[derive(Clone, Copy, derive_more::Debug)]
pub enum DownmixInput<'a> {
    Float(#[debug(skip)] &'a [f32]),
    Int(#[debug(skip)] &'a [i16]),
    Int24(#[debug(skip)] &'a [i32]),
    /// 24-bit samples read as 16-bit samples in memory order, two per sample.
    Int24AsInt(#[debug(skip)] &'a [i32]),
}

impl DownmixInput<'_> {
    /// Returns the bit depth of the format.
    #[must_use]
    pub(crate) fn lsb_depth(&self) -> u8 {
        match self {
            DownmixInput::Int(_) => 16,
            DownmixInput::Float(_) | DownmixInput::Int24(_) | DownmixInput::Int24AsInt(_) => 24,
        }
    }

    /// Returns the number of samples in all channels.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        match self {
            DownmixInput::Float(x) => x.len(),
            DownmixInput::Int(x) => x.len(),
            DownmixInput::Int24(x) | DownmixInput::Int24AsInt(x) => x.len(),
        }
    }
}

/// A choice of channels for the downmix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MixedChannels {
    All,
    One(usize),
    Two(usize, usize),
}

/// The input of the tonality analysis.
#[derive(Clone, Copy, Debug)]
pub struct AnalysisInput<'a> {
    pub samples: DownmixInput<'a>,
    /// The number of interleaved channels in `samples`.
    pub channels: usize,
    pub mixed: MixedChannels,
}

impl AnalysisInput<'_> {
    /// Returns the number of samples per channel.
    #[must_use]
    pub(crate) fn frame_size(&self) -> usize {
        self.samples.len() / self.channels
    }

    /// Fills `y` with the sum of the mixed channels, starting at sample `offset` of each channel.
    ///
    /// The sum has the scale of `i16` samples.
    pub fn downmix(&self, y: &mut [f32], offset: usize) {
        let (mixed, channels) = (self.mixed, self.channels);
        match self.samples {
            DownmixInput::Float(x) => {
                mix(|i| x[i] * SIG_SCALE, y, offset, mixed, channels);
                // A sum above +6 dBFS or a NaN would cause problems in the analysis.
                for sample in y.iter_mut() {
                    *sample = sample.clamp(-65536.0, 65536.0);
                    if sample.is_nan() {
                        *sample = 0.0;
                    }
                }
            }
            DownmixInput::Int(x) => mix(|i| f32::from(x[i]), y, offset, mixed, channels),
            DownmixInput::Int24AsInt(x) => {
                let x = |i: usize| {
                    let [b0, b1, b2, b3] = x[i / 2].to_ne_bytes();
                    let half = if i.is_multiple_of(2) {
                        [b0, b1]
                    } else {
                        [b2, b3]
                    };
                    f32::from(i16::from_ne_bytes(half))
                };
                mix(x, y, offset, mixed, channels);
            }
            DownmixInput::Int24(x) => mix(|i| x[i] as f32 / 256.0, y, offset, mixed, channels),
        }
    }

    /// Fills `y` with the mono downmix at 24 kHz, and returns the energy above 12 kHz.
    ///
    /// The energy is 0 for input below 48 kHz. `offset` counts samples at 24 kHz, and `s` is the
    /// state of the resampler. `buf` is scratch of at least [`DOWNMIX_BUF_SIZE`] values, and its
    /// contents on entry do not matter.
    ///
    /// Upstream C: src/analysis.c:downmix_and_resample
    pub fn downmix_and_resample(
        &self,
        y: &mut [f32],
        s: &mut [f32; 3],
        buf: &mut [f32],
        mut offset: usize,
        fs: u32,
    ) -> f32 {
        let mut ret: f32 = 0 as f32;
        let mut subframe = y.len();
        if subframe == 0 {
            return 0 as f32;
        }
        debug_assert!(
            matches!(fs, 16000 | 24000 | 48000),
            "libopus: assert(fs == 48000 || fs == 24000 || fs == 16000) called"
        );
        if fs == 48000 {
            subframe *= 2;
            offset *= 2;
        } else if fs == 16000 {
            subframe = subframe * 2 / 3;
            offset = offset * 2 / 3;
        }
        let tmp = &mut buf[..subframe];
        self.downmix(tmp, offset);
        let mixes_two = match self.mixed {
            MixedChannels::All => self.channels == 2,
            MixedChannels::One(_) => false,
            MixedChannels::Two(..) => true,
        };
        if mixes_two {
            for x in tmp.iter_mut() {
                *x *= 0.5f32;
            }
        }
        if fs == 48000 {
            ret = resampler_down2_hp(s, y, tmp);
        } else if fs == 24000 {
            y.copy_from_slice(tmp);
        } else if fs == 16000 {
            // The repeats alias between 8 and 12 kHz, so the result is only good enough for the
            // analysis. C copies each sample three times into a second buffer. This triples them in
            // place, from the end, so every sample is read before it is overwritten.
            let n = subframe;
            for j in (0..n).rev() {
                let v = buf[j];
                buf[3 * j..3 * j + 3].fill(v);
            }
            resampler_down2_hp(s, y, &buf[..3 * n]);
        }
        ret *= 1.0f32 / 32768.0 / 32768.0;
        ret
    }
}

/// Mixes interleaved input, reading sample `i` as `x(i)`.
///
/// Upstream C: src/opus_encoder.c:downmix_int
fn mix(
    x: impl Fn(usize) -> f32,
    y: &mut [f32],
    offset: usize,
    mixed: MixedChannels,
    channels: usize,
) {
    let (first, rest) = match mixed {
        MixedChannels::All => (0, 1..channels),
        MixedChannels::One(c) => (c, 0..0),
        MixedChannels::Two(c1, c2) => (c1, c2..c2 + 1),
    };
    for (j, y) in y.iter_mut().enumerate() {
        *y = x((j + offset) * channels + first);
    }
    for c in rest {
        for (j, y) in y.iter_mut().enumerate() {
            *y += x((j + offset) * channels + c);
        }
    }
}

/// Halves the sample rate of `in_0` into `out`, and returns the energy of the upper half band.
///
/// The energy is measured at a gain of 2. `s` is the state of the three all-pass filters.
///
/// Upstream C: src/analysis.c:silk_resampler_down2_hp
fn resampler_down2_hp(s: &mut [f32; 3], out: &mut [f32], in_0: &[f32]) -> f32 {
    let len2 = in_0.len() / 2;
    let mut in32: f32;
    let mut out32: f32;
    let mut out32_hp: f32;
    let mut y: f32;
    let mut x: f32;
    let mut hp_ener: f32 = 0 as f32;
    let mut k = 0;
    while k < len2 {
        in32 = in_0[2 * k];
        y = in32 - s[0];
        x = 0.6074371f32 * y;
        out32 = s[0] + x;
        s[0] = in32 + x;
        out32_hp = out32;
        in32 = in_0[2 * k + 1];
        y = in32 - s[1];
        x = 0.15063f32 * y;
        out32 += s[1];
        out32 += x;
        s[1] = in32 + x;
        y = -in32 - s[2];
        x = 0.15063f32 * y;
        out32_hp += s[2];
        out32_hp += x;
        s[2] = -in32 + x;
        hp_ener += out32_hp * out32_hp;
        out[k] = 0.5f32 * out32;
        k += 1;
    }
    hp_ener
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn downmix_and_resample_24k_passthrough_matches_downmix_scale() {
        let input_pcm = vec![0.25f32; 16];
        let input = AnalysisInput {
            samples: DownmixInput::Float(&input_pcm),
            channels: 1,
            mixed: MixedChannels::All,
        };
        let mut y = vec![0.0f32; 8];
        let mut s = [0.0f32; 3];

        let hp = input.downmix_and_resample(&mut y, &mut s, &mut [0.0; DOWNMIX_BUF_SIZE], 0, 24000);
        assert_eq!(hp, 0.0);
        for &v in &y {
            assert!((v - 8192.0).abs() < 1e-3, "unexpected sample {v}");
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic]
    fn downmix_and_resample_unsupported_fs_triggers_debug_assert() {
        let input_pcm = vec![0.25f32; 8];
        let input = AnalysisInput {
            samples: DownmixInput::Float(&input_pcm),
            channels: 1,
            mixed: MixedChannels::All,
        };
        let mut y = vec![0.0f32; 4];
        let mut s = [0.0f32; 3];
        let _ = input.downmix_and_resample(&mut y, &mut s, &mut [0.0; DOWNMIX_BUF_SIZE], 0, 44100);
    }
}
