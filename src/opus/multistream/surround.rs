//! Surround masking analysis of the multistream encoder.
//!
//! Upstream C: `src/opus_multistream_encoder.c`

use crate::{
    arch::Arch,
    celt::{
        bands::compute_band_energies,
        encoder::{InputClipping, preemphasis},
        energy_quantizer::amp2_log2,
        math::log2,
        mode::{CustomMode, resampling_factor},
        pitch::{inner_prod, max32},
    },
    error::Error,
    float,
    opus::multistream::encoder::{ChannelSource, Encoder},
};

/// The longest CELT overlap.
///
/// Upstream C: src/opus_multistream_encoder.c:MAX_OVERLAP
#[cfg(not(feature = "qext"))]
pub(crate) const MAX_OVERLAP: usize = 120;

/// Upstream C: src/opus_multistream_encoder.c:MAX_OVERLAP
#[cfg(feature = "qext")]
pub(crate) const MAX_OVERLAP: usize = 240;

/// The position of a channel in a surround mix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Position {
    /// The LFE, left out of the masking.
    Unmixed,
    Left,
    Center,
    Right,
}

/// Returns the position of each of `channels` channels.
///
/// Upstream C: src/opus_multistream_encoder.c:channel_pos
fn channel_positions(channels: usize) -> [Position; 8] {
    use Position::{Center as C, Left as L, Right as R, Unmixed as U};
    match channels {
        4 => [L, R, L, R, U, U, U, U],
        3 | 5 | 6 => [L, C, R, L, R, U, U, U],
        7 => [L, C, R, L, R, C, U, U],
        8 => [L, C, R, L, R, L, R, U],
        _ => [U; 8],
    }
}

/// Returns an approximation of `log2(4^a + 4^b) / 2`, the sum of two energies.
///
/// `a` and `b` are the log2 of amplitudes, and the error is below 0.011.
///
/// Upstream C: src/opus_multistream_encoder.c:logSum
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
fn log_sum(a: f32, b: f32) -> f32 {
    const DIFF_TABLE: [f32; 17] = [
        0.5000000, 0.2924813, 0.1609640, 0.0849625, 0.0437314, 0.0221971, 0.0111839, 0.0056136,
        0.0028123, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let (max, diff) = if a > b { (a, a - b) } else { (b, b - a) };
    if diff.is_nan() || diff >= 8.0 {
        return max;
    }
    #[expect(
        clippy::cast_sign_loss,
        reason = "`diff` is at least 0 and below 8 here"
    )]
    let low = float::floorf(2.0 * diff) as usize;
    let frac = 2.0 * diff - low as f32;
    max + DIFF_TABLE[low] + frac * (DIFF_TABLE[low + 1] - DIFF_TABLE[low])
}

impl Encoder {
    /// Computes each channel's band energies relative to the masking of its side.
    ///
    /// `band_log_e` holds 21 bands per channel, in log2 of the amplitude. The LFE gets 0. A side is
    /// masked by its channels and the center at -3 dB, and the center by the weaker side.
    ///
    /// Upstream C: src/opus_multistream_encoder.c:surround_analysis
    pub(super) fn surround_analysis(
        &mut self,
        mode: &CustomMode,
        pcm: &ChannelSource<'_>,
        frame_size: usize,
        band_log_e: &mut [f32],
    ) -> Result<(), Error> {
        let channels = self.layout.channels();
        let overlap = mode.overlap;
        let upsample = resampling_factor(self.sample_rate as u32);
        let frame_len = frame_size * upsample;

        // Frames longer than 20 ms take several MDCTs of 20 ms.
        let mut lm = 0;
        while lm < mode.max_lm {
            if mode.short_mdct_size << lm == frame_len {
                break;
            }
            lm += 1;
        }
        let freq_size = mode.short_mdct_size << lm;

        let (input, scratch) = self.surround_buf.split_at_mut(frame_len + overlap);
        let (x, scratch) = scratch.split_at_mut(frame_size);
        let freq = &mut scratch[..freq_size];

        let positions = channel_positions(channels);
        let mut mask_log_e = [[-28.0f32; 21]; 3];

        for c in 0..channels {
            let nb_frames = frame_len / freq_size;
            input[..overlap].copy_from_slice(&self.window_mem[c * overlap..c * overlap + overlap]);
            pcm.copy_channel_in(x, 1, channels, c, frame_size)?;
            preemphasis(
                x,
                &mut input[overlap..],
                1,
                upsample,
                &mode.preemph,
                &mut self.preemph_mem[c],
                InputClipping::Pass,
            );
            // Upstream passes arch 0 here, selecting the C kernel on every target.
            let sum = inner_prod(input, input, frame_len + overlap, Arch::Scalar);
            // NaNs and signals large enough to cause them further down are dropped.
            if sum.is_nan() || sum >= 1e18 {
                input.fill(0.0);
                self.preemph_mem[c] = 0.0;
            }
            let mut band_e = [0f32; 21];
            for frame in 0..nb_frames {
                let mut tmp_e = [0f32; 21];
                let start = freq_size * frame;
                mode.mdct.forward(
                    &input[start..start + freq_size + overlap],
                    freq,
                    mode.window,
                    overlap,
                    mode.max_lm - lm,
                    1,
                );
                // The zeros inserted by the upsampling lower the level, and repeat the spectrum
                // above `bound`.
                if upsample != 1 {
                    let bound = freq_size / upsample;
                    for f in &mut freq[..bound] {
                        *f *= upsample as f32;
                    }
                    freq[bound..].fill(0.0);
                }
                compute_band_energies(mode, freq, &mut tmp_e, 21, 1, lm as i32, self.arch);
                // Of several MDCTs, each band keeps the highest energy.
                for (e, &t) in band_e.iter_mut().zip(&tmp_e) {
                    *e = max32(*e, t);
                }
            }
            let log_e = &mut band_log_e[21 * c..21 * c + 21];
            amp2_log2(mode, 21, 21, &band_e, log_e, 1);
            // Spread by -6 dB per band going up and -12 dB per band going down.
            for i in 1..21 {
                log_e[i] = max32(log_e[i], log_e[i - 1] - 1.0);
            }
            for i in (0..20).rev() {
                log_e[i] = max32(log_e[i], log_e[i + 1] - 2.0);
            }
            match positions[c] {
                Position::Left => {
                    for (m, &e) in mask_log_e[0].iter_mut().zip(log_e.iter()) {
                        *m = log_sum(*m, e);
                    }
                }
                Position::Right => {
                    for (m, &e) in mask_log_e[2].iter_mut().zip(log_e.iter()) {
                        *m = log_sum(*m, e);
                    }
                }
                Position::Center => {
                    for (i, &e) in log_e.iter().enumerate() {
                        mask_log_e[0][i] = log_sum(mask_log_e[0][i], e - 0.5);
                        mask_log_e[2][i] = log_sum(mask_log_e[2][i], e - 0.5);
                    }
                }
                Position::Unmixed => {}
            }
            self.window_mem[c * overlap..c * overlap + overlap]
                .copy_from_slice(&input[frame_len..frame_len + overlap]);
        }
        for i in 0..21 {
            let (left, right) = (mask_log_e[0][i], mask_log_e[2][i]);
            mask_log_e[1][i] = if left < right { left } else { right };
        }
        // This turns the sum of a side into the mean of `(channels - 1) / 2` channels.
        let channel_offset = 0.5f32 * log2(2.0f32 / (channels - 1) as f32);
        for mask in &mut mask_log_e {
            for m in mask.iter_mut() {
                *m += channel_offset;
            }
        }
        for c in 0..channels {
            let log_e = &mut band_log_e[21 * c..21 * c + 21];
            let mask = match positions[c] {
                Position::Unmixed => {
                    log_e.fill(0.0);
                    continue;
                }
                Position::Left => &mask_log_e[0],
                Position::Center => &mask_log_e[1],
                Position::Right => &mask_log_e[2],
            };
            for (e, &m) in log_e.iter_mut().zip(mask) {
                *e -= m;
            }
        }
        Ok(())
    }
}
