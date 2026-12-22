//! The signals the benchmarks run on.

use opurs::internals::hot_functions::{
    ResamplerState, celt_preemphasis, silk_resampler, silk_resampler_init,
};

use crate::clip::{mix_down, read_clip};

/// The 20 ms frames each benchmark cycles through, so that branches do not see one frame only.
pub(crate) const FRAMES: usize = 32;
/// The samples per channel of a 20 ms frame at 48 kHz.
pub(crate) const FRAME_SIZE: usize = 960;
/// The pre-emphasis filter of the 48 kHz mode.
pub(crate) const PREEMPHASIS: [f32; 4] = [0.850_006_1, 0.0, 1.0, 1.0];

const CLIP_START_MS: usize = 4900;
const CLIP_LEN_MS: usize = 800;

/// A clip of 48 kHz audio.
pub(crate) struct Signal {
    pub label: &'static str,
    pub channels: usize,
    /// The interleaved samples.
    pub pcm: Vec<i16>,
}

impl Signal {
    /// Reads a clip of stereo music.
    pub(crate) fn read_music() -> Signal {
        Signal {
            label: "stereo",
            channels: 2,
            pcm: read_clip("testvector01.dec", CLIP_START_MS, CLIP_LEN_MS).into_flattened(),
        }
    }

    /// Reads a clip of mono speech.
    pub(crate) fn read_speech() -> Signal {
        Signal {
            label: "mono",
            channels: 1,
            pcm: mix_down(&read_clip("testvector06.dec", CLIP_START_MS, CLIP_LEN_MS)),
        }
    }

    /// Returns the interleaved samples scaled to `[-1, 1]`.
    pub(crate) fn to_float(&self) -> Vec<f32> {
        self.pcm.iter().map(|&x| f32::from(x) / 32768.0).collect()
    }

    /// Splits interleaved samples of the clip's length into 20 ms frames.
    pub(crate) fn frames<'a, T>(&self, samples: &'a [T]) -> Vec<&'a [T]> {
        samples
            .chunks_exact(FRAME_SIZE * self.channels)
            .take(FRAMES)
            .collect()
    }

    /// Returns each channel as the CELT encoder sees it, after pre-emphasis.
    pub(crate) fn preemphasize(&self) -> Vec<Vec<f32>> {
        let pcm = self.to_float();
        let n = pcm.len() / self.channels;
        (0..self.channels)
            .map(|c| {
                let mut out = vec![0.0; n];
                let channels = self.channels as i32;
                celt_preemphasis(
                    &pcm[c..],
                    &mut out,
                    n as i32,
                    channels,
                    1,
                    &PREEMPHASIS,
                    &mut 0.0,
                    0,
                );
                out
            })
            .collect()
    }

    /// Returns the clip resampled to the 16 kHz of wideband SILK.
    pub(crate) fn resample_to_wideband(&self) -> Vec<i16> {
        assert_eq!(self.channels, 1);
        let mut resampler = ResamplerState::default();
        assert_eq!(silk_resampler_init(&mut resampler, 48000, 16000, 1), 0);
        let mut out = vec![0; self.pcm.len() / 3];
        for (pcm, out) in self
            .pcm
            .chunks_exact(FRAME_SIZE)
            .zip(out.chunks_exact_mut(FRAME_SIZE / 3))
        {
            silk_resampler(&mut resampler, out, pcm);
        }
        out
    }
}
