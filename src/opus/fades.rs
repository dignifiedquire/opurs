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
pub(crate) fn stereo_fade(
    buf: &mut [f32],
    mut g1: f32,
    mut g2: f32,
    overlap48: i32,
    frame_size: i32,
    window: &[f32],
    fs: i32,
) {
    let mut i: i32;

    let inc: i32 = (48000 / fs).max(1);
    let overlap: i32 = overlap48 / inc;
    g1 = Q15ONE - g1;
    g2 = Q15ONE - g2;
    i = 0;
    while i < overlap {
        let w: f32 = window[(i * inc) as usize] * window[(i * inc) as usize];
        let g: f32 = w * g2 + (1.0f32 - w) * g1;
        let mut diff: f32 = 0.5f32 * (buf[(i * 2) as usize] - buf[(i * 2 + 1) as usize]);
        diff *= g;
        buf[(i * 2) as usize] -= diff;
        buf[(i * 2 + 1) as usize] += diff;
        i += 1;
    }
    while i < frame_size {
        let mut diff_0: f32 = 0.5f32 * (buf[(i * 2) as usize] - buf[(i * 2 + 1) as usize]);
        diff_0 *= g2;
        buf[(i * 2) as usize] -= diff_0;
        buf[(i * 2 + 1) as usize] += diff_0;
        i += 1;
    }
}

/// Upstream C: src/opus_encoder.c:gain_fade
#[inline(never)]
pub(crate) fn gain_fade(
    buf: &mut [f32],
    g1: f32,
    g2: f32,
    overlap48: i32,
    frame_size: i32,
    channels: i32,
    window: &[f32],
    fs: i32,
) {
    let mut i: i32;
    let inc: i32 = (48000 / fs).max(1);
    let overlap: i32 = overlap48 / inc;
    if channels == 1 {
        i = 0;
        while i < overlap {
            let w: f32 = window[(i * inc) as usize] * window[(i * inc) as usize];
            let g: f32 = w * g2 + (1.0f32 - w) * g1;
            buf[i as usize] *= g;
            i += 1;
        }
    } else {
        i = 0;
        while i < overlap {
            let w_0: f32 = window[(i * inc) as usize] * window[(i * inc) as usize];
            let g_0: f32 = w_0 * g2 + (1.0f32 - w_0) * g1;
            buf[(i * 2) as usize] *= g_0;
            buf[(i * 2 + 1) as usize] *= g_0;
            i += 1;
        }
    }
    for x in &mut buf[(overlap * channels) as usize..(frame_size * channels) as usize] {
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
    overlap: i32,
    channels: Channels,
    window: &[f32],
    fs: SampleRate,
) {
    let channels = i32::from(channels);
    let inc: i32 = 48000 / i32::from(fs);
    let mut c: i32 = 0;
    while c < channels {
        let mut i: i32 = 0;
        while i < overlap {
            let w: f32 = window[(i * inc) as usize] * window[(i * inc) as usize];
            out[(i * channels + c) as usize] = w * in2[(i * channels + c) as usize]
                + (1.0f32 - w) * in1[(i * channels + c) as usize];
            i += 1;
        }
        c += 1;
    }
}
