//! Soft clipping of float PCM.
// Upstream C: `src/opus.c`

use alloc::{vec, vec::Vec};

use crate::{
    arch::Arch,
    celt::math::{Peaks, limit_and_find_peaks},
};

/// Applies soft-clipping to bring a float signal within the [-1,1] range.
///
/// `pcm` has `frame_size` samples per channel, interleaved. `softclip_mem` is
/// the state memory for the soft clipping process (one float per channel,
/// initialized to zero).
// Upstream C: src/opus.c:opus_pcm_soft_clip_impl
pub(crate) fn soft_clip(
    pcm: &mut [f32],
    frame_size: usize,
    channels: usize,
    softclip_mem: &mut [f32],
    arch: Arch,
) {
    if channels < 1 || frame_size < 1 {
        return;
    }

    let pcm = &mut pcm[..frame_size * channels];
    // First thing: saturate everything to +/- 2 which is the highest level our
    // non-linearity can handle. At the point where the signal reaches +/-2,
    // the derivative will be zero anyway, so this doesn't introduce any
    // discontinuity in the derivative.
    let peaks = limit_and_find_peaks(pcm, arch);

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
        if peaks == Peaks::Absent {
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

/// Applies soft-clipping to bring a float signal within the [-1,1] range.
///
/// If the signal is already in that range, nothing is done. If there are values
/// outside of [-1,1], then the signal is clipped as smoothly as possible to both
/// fit in the range and avoid creating excessive distortion in the process.
///
/// Decoded audio can exceed the range, so the output of
/// [`Decoder::decode_float`](crate::Decoder::decode_float) needs it before a
/// conversion to integers. [`Decoder::decode`](crate::Decoder::decode) already
/// applies it.
///
/// The state memory for the soft clipping process carries over from one
/// [`SoftClip::apply`] call to the next, so consecutive frames join without a
/// discontinuity. Each stream needs a clipper of its own.
#[doc(alias = "opus_pcm_soft_clip")]
#[derive(Clone, Debug)]
pub struct SoftClip {
    // The clipping coefficient of each channel at the end of the last frame, C's `softclip_mem`.
    mem: Vec<f32>,
}

impl SoftClip {
    /// Creates the state memory for the soft clipping process, for `channels` channels.
    #[must_use]
    pub fn new(channels: usize) -> Self {
        Self {
            mem: vec![0.0; channels],
        }
    }

    /// Applies soft-clipping to `pcm` in place.
    ///
    /// `pcm` holds interleaved samples for the channels given to [`SoftClip::new`]. A
    /// trailing partial frame stays unchanged. A curve at the end of the last call goes
    /// on in this one, also if the signal is already within the range. Samples are
    /// limited to [-2,2] first, so louder peaks are distorted.
    // Upstream C: include/opus.h:opus_pcm_soft_clip
    #[doc(alias = "opus_pcm_soft_clip")]
    pub fn apply(&mut self, pcm: &mut [f32]) {
        let channels = self.mem.len();
        let frame_size = pcm.len().checked_div(channels).unwrap_or(0);
        soft_clip(pcm, frame_size, channels, &mut self.mem, Arch::default());
    }
}
