//! Redundant CELT frames between modes.
//!
//! Upstream C: `src/opus_encoder.c`

use crate::{celt, celt::range_coder::RangeCoder, enums::Mode, error::Error};

/// The most bytes of a redundant CELT frame.
///
/// Upstream C: src/opus_encoder.c:compute_redundancy_bytes
pub(crate) const MAX_REDUNDANCY_BYTES: usize = 257;

/// Upstream C: src/opus_encoder.c:compute_redundancy_bytes
#[must_use]
pub(crate) fn compute_redundancy_bytes(
    max_data_bytes: i32,
    bitrate_bps: i32,
    frame_rate: i32,
    channels: i32,
) -> i32 {
    let base_bits: i32 = 40 * channels + 20;
    let mut redundancy_rate: i32 = bitrate_bps + base_bits * (200 - frame_rate);
    redundancy_rate = 3 * redundancy_rate / 2;
    let available_bits: i32 = max_data_bytes * 8 - 2 * base_bits;
    let redundancy_bytes_cap: i32 =
        (available_bits * 240 / (240 + 48000 / frame_rate) + base_bits) / 8;
    let mut redundancy_bytes: i32 = redundancy_rate / 1600;
    redundancy_bytes = if redundancy_bytes < redundancy_bytes_cap {
        redundancy_bytes
    } else {
        redundancy_bytes_cap
    };
    if redundancy_bytes > 4 + 8 * channels {
        redundancy_bytes = if (257) < redundancy_bytes {
            257
        } else {
            redundancy_bytes
        };
    } else {
        redundancy_bytes = 0;
    }
    redundancy_bytes
}

/// Cold path: encode the redundant frame of a switch from SILK to CELT.
///
/// Upstream C: src/opus_encoder.c:opus_encode_frame_native
#[cold]
#[inline(never)]
pub(crate) fn encode_silk_to_celt_redundancy(
    celt_enc: &mut celt::Encoder,
    pcm_buf: &[f32],
    redundancy_tmp: &mut [u8],
    redundancy_bytes: i32,
    nb_compr_bytes: i32,
    fs: i32,
) -> Result<(u32, usize), Error> {
    celt_enc.start = 0;
    celt_enc.vbr = false;
    celt_enc.bitrate = -1;
    let result = celt_enc.encode(
        pcm_buf,
        fs / 200,
        redundancy_tmp,
        redundancy_bytes,
        None,
        #[cfg(feature = "qext")]
        None,
    );
    result.map_err(|_| Error::InternalError)?;
    let redundant_rng = celt_enc.rng;
    celt_enc.reset();
    Ok((redundant_rng, 1 + nb_compr_bytes as usize))
}

/// Cold path: encode the redundant frame of a switch from CELT to SILK (two CELT encode calls).
///
/// Upstream C: src/opus_encoder.c:opus_encode_frame_native
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn encode_celt_to_silk_redundancy(
    celt_enc: &mut celt::Encoder,
    pcm_buf: &[f32],
    redundancy_tmp: &mut [u8],
    redundancy_bytes: i32,
    enc: &mut RangeCoder<'_>,
    nb_compr_bytes: &mut i32,
    ret: i32,
    frame_size: i32,
    channels: i32,
    fs: i32,
    mode: Mode,
) -> Result<(u32, usize), Error> {
    let mut dummy_1: [u8; 2] = [0; 2];
    let n2 = fs / 200;
    let n4 = fs / 400;
    celt_enc.reset();
    celt_enc.start = 0;
    celt_enc.disable_pf = true;
    celt_enc.force_intra = true;
    celt_enc.vbr = false;
    celt_enc.bitrate = -1;
    if mode == Mode::Hybrid {
        *nb_compr_bytes = ret;
        enc.shrink(*nb_compr_bytes as u32);
    }
    // Upstream ignores the result of the prefill.
    let _ = celt_enc.encode(
        &pcm_buf[(channels * (frame_size - n2 - n4)) as usize..],
        n4,
        &mut dummy_1,
        2,
        None,
        #[cfg(feature = "qext")]
        None,
    );
    let result = celt_enc.encode(
        &pcm_buf[(channels * (frame_size - n2)) as usize..],
        n2,
        redundancy_tmp,
        redundancy_bytes,
        None,
        #[cfg(feature = "qext")]
        None,
    );
    result.map_err(|_| Error::InternalError)?;
    let redundant_rng = celt_enc.rng;
    Ok((redundant_rng, 1 + *nb_compr_bytes as usize))
}
