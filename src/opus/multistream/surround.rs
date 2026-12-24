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
    opus::multistream::encoder::ChannelSource,
};

/// The longest CELT overlap.
///
/// Upstream C: src/opus_multistream_encoder.c:MAX_OVERLAP
#[cfg(not(feature = "qext"))]
pub(crate) const MAX_OVERLAP: usize = 120;

/// Upstream C: src/opus_multistream_encoder.c:MAX_OVERLAP
#[cfg(feature = "qext")]
pub(crate) const MAX_OVERLAP: usize = 240;

/// Returns each channel's position in a surround mix: 0 not mixed, 1 left, 2 center, 3 right.
///
/// Upstream C: src/opus_multistream_encoder.c:channel_pos
fn channel_pos(channels: i32) -> [i32; 8] {
    match channels {
        4 => [1, 3, 1, 3, 0, 0, 0, 0],
        3 | 5 | 6 => [1, 2, 3, 1, 3, 0, 0, 0],
        7 => [1, 2, 3, 1, 3, 2, 0, 0],
        8 => [1, 2, 3, 1, 3, 1, 3, 0],
        _ => [0; 8],
    }
}

/// Returns a rough approximation of `log2(2^a + 2^b)`.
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
    let low = (2.0 * diff).floor() as i32;
    let frac = 2.0 * diff - low as f32;
    let low = low as usize;
    max + DIFF_TABLE[low] + frac * (DIFF_TABLE[low + 1] - DIFF_TABLE[low])
}

/// Computes each channel's band energies relative to the masking of the other channels.
///
/// Upstream C: src/opus_multistream_encoder.c:surround_analysis
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn surround_analysis(
    mode: &CustomMode,
    pcm: &ChannelSource<'_>,
    band_log_e: &mut [f32],
    mem: &mut [f32],
    preemph_mem: &mut [f32],
    scratch: &mut [f32],
    len: i32,
    overlap: usize,
    channels: i32,
    rate: i32,
    arch: Arch,
) -> Result<(), Error> {
    let upsample = resampling_factor(rate);
    let frame_size = len * upsample;

    // LM = log2(frame_size / 120)
    let mut lm = 0;
    while lm < mode.max_lm {
        if mode.short_mdct_size << lm == frame_size {
            break;
        }
        lm += 1;
    }
    let freq_size = (mode.short_mdct_size << lm) as usize;
    let frame_len = frame_size as usize;

    let (input, scratch) = scratch.split_at_mut(frame_len + overlap);
    let (x, scratch) = scratch.split_at_mut(len as usize);
    let freq = &mut scratch[..freq_size];

    let pos = channel_pos(channels);
    let mut mask_log_e = [[-28.0f32; 21]; 3];

    for c in 0..channels as usize {
        let nb_frames = frame_len / freq_size;
        input[..overlap].copy_from_slice(&mem[c * overlap..c * overlap + overlap]);
        pcm.copy_channel_in(x, 1, channels as usize, c, len as usize)?;
        preemphasis(
            x,
            &mut input[overlap..],
            frame_size,
            1,
            upsample,
            &mode.preemph,
            &mut preemph_mem[c],
            InputClipping::Pass,
        );
        // Upstream passes arch 0 here, selecting the C kernel on every target.
        let sum = inner_prod(input, input, frame_len + overlap, Arch::Scalar);
        // NaNs and signals large enough to cause them further down are dropped.
        if sum.is_nan() || sum >= 1e18 {
            input.fill(0.0);
            preemph_mem[c] = 0.0;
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
                (mode.max_lm - lm) as usize,
                1,
            );
            if upsample != 1 {
                let bound = freq_size / upsample as usize;
                for f in &mut freq[..bound] {
                    *f *= upsample as f32;
                }
                freq[bound..].fill(0.0);
            }
            compute_band_energies(mode, freq, &mut tmp_e, 21, 1, lm, arch);
            // With several frames, take the highest energy.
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
        match pos[c] {
            1 => {
                for (m, &e) in mask_log_e[0].iter_mut().zip(log_e.iter()) {
                    *m = log_sum(*m, e);
                }
            }
            3 => {
                for (m, &e) in mask_log_e[2].iter_mut().zip(log_e.iter()) {
                    *m = log_sum(*m, e);
                }
            }
            2 => {
                for (i, &e) in log_e.iter().enumerate() {
                    mask_log_e[0][i] = log_sum(mask_log_e[0][i], e - 0.5);
                    mask_log_e[2][i] = log_sum(mask_log_e[2][i], e - 0.5);
                }
            }
            _ => {}
        }
        mem[c * overlap..c * overlap + overlap]
            .copy_from_slice(&input[frame_len..frame_len + overlap]);
    }
    for i in 0..21 {
        let (left, right) = (mask_log_e[0][i], mask_log_e[2][i]);
        mask_log_e[1][i] = if left < right { left } else { right };
    }
    let channel_offset = 0.5f32 * log2(2.0f32 / (channels - 1) as f32);
    for mask in &mut mask_log_e {
        for m in mask.iter_mut() {
            *m += channel_offset;
        }
    }
    for c in 0..channels as usize {
        let log_e = &mut band_log_e[21 * c..21 * c + 21];
        if pos[c] != 0 {
            let mask = &mask_log_e[(pos[c] - 1) as usize];
            for (e, &m) in log_e.iter_mut().zip(mask) {
                *e -= m;
            }
        } else {
            log_e.fill(0.0);
        }
    }
    Ok(())
}
