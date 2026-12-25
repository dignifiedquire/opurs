//! Cross-fades between modes, gains and stereo widths.
//!
//! Upstream C: `src/opus_encoder.c`
//! Upstream C: `src/opus_decoder.c`

use crate::{
    celt::math::Q15ONE,
    enums::{Channels, SampleRate},
};

/// Upstream C: src/opus_encoder.c:stereo_fade
#[cold]
#[inline(never)]
pub(crate) fn stereo_fade(buf: &mut [f32], mut g1: f32, mut g2: f32, window: &[f32], fs: u32) {
    let inc = (48000 / fs).max(1) as usize;
    g1 = Q15ONE - g1;
    g2 = Q15ONE - g2;
    let (frames, _) = buf.as_chunks_mut::<2>();
    let (start, rest) = frames.split_at_mut(window.len() / inc);
    for ([x0, x1], w) in start.iter_mut().zip(window.iter().step_by(inc)) {
        let w: f32 = w * w;
        let g: f32 = w * g2 + (1.0f32 - w) * g1;
        let mut diff: f32 = 0.5f32 * (*x0 - *x1);
        diff *= g;
        *x0 -= diff;
        *x1 += diff;
    }
    for [x0, x1] in rest {
        let mut diff_0: f32 = 0.5f32 * (*x0 - *x1);
        diff_0 *= g2;
        *x0 -= diff_0;
        *x1 += diff_0;
    }
}

/// Upstream C: src/opus_encoder.c:gain_fade
#[inline(never)]
pub(crate) fn gain_fade(
    buf: &mut [f32],
    g1: f32,
    g2: f32,
    channels: usize,
    window: &[f32],
    fs: u32,
) {
    let inc = (48000 / fs).max(1) as usize;
    let (start, rest) = buf.split_at_mut(window.len() / inc * channels);
    for (frame, w) in start
        .chunks_exact_mut(channels)
        .zip(window.iter().step_by(inc))
    {
        let w: f32 = w * w;
        let g: f32 = w * g2 + (1.0f32 - w) * g1;
        for x in frame {
            *x *= g;
        }
    }
    for x in rest {
        *x *= g2;
    }
}

/// Blend two overlapping signal segments using the CELT overlap window.
///
/// Upstream C: src/opus_decoder.c:smooth_fade
pub(crate) fn smooth_fade(
    in1: &[f32],
    in2: &[f32],
    out: &mut [f32],
    channels: Channels,
    window: &[f32],
    fs: SampleRate,
) {
    let channels = channels as usize;
    let inc = (48000 / fs as u32).max(1) as usize;
    let frames = out
        .chunks_exact_mut(channels)
        .zip(in1.chunks_exact(channels).zip(in2.chunks_exact(channels)));
    for (i, (out, (in1, in2))) in frames.enumerate() {
        let w: f32 = window[i * inc] * window[i * inc];
        for (out, (x1, x2)) in out.iter_mut().zip(in1.iter().zip(in2)) {
            *out = w * x2 + (1.0f32 - w) * x1;
        }
    }
}
