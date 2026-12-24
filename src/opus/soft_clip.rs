//! Soft clipping of float PCM.
//!
//! Upstream C: `src/opus.c`

use crate::arch::Arch;

/// Applies soft-clipping to bring a float signal within `[-1, 1]`.
///
/// Upstream behavior notes (ported from `src/opus.c`):
/// - Input is first clamped to `[-2, 2]`, the domain supported by the
///   non-linearity.
/// - The previous-frame `declip_mem` state is continued first to avoid
///   derivative discontinuities between frames.
/// - When clipping is needed, coefficient `a` is chosen so
///   `maxval + a*maxval^2 = 1`, with a tiny safety boost to keep outputs
///   within range under aggressive math optimizations.
/// - A startup ramp is applied in the special no-initial-zero-crossing case to
///   avoid a boundary discontinuity.
///
/// - `pcm`: Input PCM and modified PCM
/// - `frame_size`: Number of samples per channel to process
/// - `channels`: Number of channels
/// - `softclip_mem`: State memory for the soft clipping process (one float per channel, initialized to zero)
///
/// Upstream C: src/opus.c:opus_pcm_soft_clip_impl
pub(crate) fn soft_clip(
    pcm: &mut [f32],
    frame_size: usize,
    channels: usize,
    softclip_mem: &mut [f32],
    arch: Arch,
) {
    let _ = arch;

    if channels < 1 || frame_size < 1 {
        return;
    }

    let pcm = &mut pcm[..frame_size * channels];
    // The maximum of the samples would let a NaN sample hide a peak.
    let has_peaks = pcm
        .chunks(64)
        .any(|chunk| chunk.iter().fold(false, |found, x| found | (x.abs() > 1.)));
    if has_peaks {
        // First thing: saturate everything to +/- 2 which is the highest level our
        // non-linearity can handle. At the point where the signal reaches +/-2,
        // the derivative will be zero anyway, so this doesn't introduce any
        // discontinuity in the derivative.
        // Upstream's FMAX and FMIN are comparisons that keep a NaN sample. `f32::max` and
        // `f32::min` would replace it with a bound.
        for sample in pcm.iter_mut() {
            let floored = if -2.0f32 > *sample { -2.0 } else { *sample };
            *sample = if 2.0f32 < floored { 2.0 } else { floored };
        }
    }

    for c in 0..channels {
        let x = &mut pcm[c..];
        let mut a = softclip_mem[c];

        // Continue applying the non-linearity from the previous frame to avoid
        // any discontinuity.
        for i in 0..frame_size {
            if x[i * channels] * a >= 0. {
                break;
            }
            x[i * channels] = x[i * channels] + a * x[i * channels] * x[i * channels];
        }
        if !has_peaks {
            softclip_mem[c] = 0.;
            continue;
        }

        let mut curr = 0;
        let x0 = x[0];
        loop {
            let mut i = curr;
            while i < frame_size {
                if x[i * channels] > 1. || x[i * channels] < -1. {
                    break;
                }
                i += 1;
            }
            if i == frame_size {
                a = 0.;
                break;
            }
            let mut peak_pos = i;
            let mut end = i;
            let mut start = end;
            let mut maxval = x[i * channels].abs();

            // Look for first zero crossing before clipping
            while start > 0 && x[i * channels] * x[(start - 1) * channels] >= 0. {
                start -= 1;
            }
            // Look for first zero crossing after clipping
            while end < frame_size && x[i * channels] * x[end * channels] >= 0. {
                if x[end * channels].abs() > maxval {
                    maxval = x[end * channels].abs();
                    peak_pos = end;
                }
                end += 1;
            }
            // Detect the special case where we clip before the first zero crossing
            let special = i32::from(start == 0 && x[i * channels] * x[0] >= 0.);
            // Compute a such that maxval + a*maxval^2 = 1
            a = (maxval - 1.) / (maxval * maxval);
            // Slightly boost "a" by 2^-22. This is just enough to ensure -ffast-math
            // does not cause output values larger than +/-1, but small enough not
            // to matter even for 24-bit output.
            a += a * 2.4e-7f32;
            if x[i * channels] > 0. {
                a = -a;
            }
            // Apply soft clipping
            for i in start..end {
                x[i * channels] = x[i * channels] + a * x[i * channels] * x[i * channels];
            }

            if special != 0 && peak_pos >= 2 {
                // Add a linear ramp from the first sample to the signal peak.
                // This avoids a discontinuity at the beginning of the frame.
                let mut offset = x0 - x[0];
                let delta = offset / peak_pos as f32;

                for i in curr..peak_pos {
                    offset -= delta;
                    x[i * channels] += offset;
                    x[i * channels] = (-1.0f32).max((1.0f32).min(x[i * channels]));
                }
            }
            curr = end;
            if curr == frame_size {
                break;
            }
        }
        softclip_mem[c] = a;
    }
}

/// A smooth limiter keeping interleaved float PCM within `[-1, 1]`.
///
/// It bends the signal around each peak, with less distortion than a hard limit. Decoded audio can
/// exceed the range, so the output of [`Decoder::decode_float`](crate::Decoder::decode_float) needs
/// it before a conversion to integers. [`Decoder::decode`](crate::Decoder::decode) already applies
/// it.
///
/// Each channel's curve carries over from one [`SoftClip::apply`] call to the next, so
/// consecutive frames join without a discontinuity. Each stream needs a clipper of its own.
#[derive(Clone, Debug)]
pub struct SoftClip {
    // The clipping coefficient of each channel at the end of the last frame, C's `softclip_mem`.
    mem: Vec<f32>,
}

impl SoftClip {
    /// Creates a soft clipper for PCM of `channels` interleaved channels.
    #[must_use]
    pub fn new(channels: usize) -> Self {
        Self {
            mem: vec![0.0; channels],
        }
    }

    /// Clips the whole frames in `pcm` in place, leaving any trailing partial frame unchanged.
    ///
    /// A signal within the range stays as it is, once the curve of the last call has ended. The
    /// clipper limits samples to `[-2, 2]` first, so louder peaks are distorted.
    ///
    /// Upstream C: include/opus.h:opus_pcm_soft_clip
    pub fn apply(&mut self, pcm: &mut [f32]) {
        let channels = self.mem.len();
        let frame_size = pcm.len().checked_div(channels).unwrap_or(0);
        soft_clip(pcm, frame_size, channels, &mut self.mem, Arch::default());
    }
}
