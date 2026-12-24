//! Redundant CELT frames between modes.
//!
//! Upstream C: `src/opus_encoder.c`

use crate::{celt, error::Error, opus::encoder::Encoder};

/// The most bytes of a redundant CELT frame.
///
/// Upstream C: src/opus_encoder.c:compute_redundancy_bytes
pub(crate) const MAX_REDUNDANCY_BYTES: usize = 257;

impl Encoder {
    /// Returns the size of a redundant CELT frame, or 0 if the bitrate is too low.
    ///
    /// Upstream C: src/opus_encoder.c:compute_redundancy_bytes
    #[must_use]
    pub(crate) fn compute_redundancy_bytes(&self, max_data_bytes: usize, frame_rate: u32) -> usize {
        let channels = self.stream_channels as i32;
        let frame_rate = frame_rate as i32;
        let base_bits: i32 = 40 * channels + 20;
        let mut redundancy_rate: i32 = self.bitrate_bps as i32 + base_bits * (200 - frame_rate);
        redundancy_rate = 3 * redundancy_rate / 2;
        let available_bits: i32 = max_data_bytes as i32 * 8 - 2 * base_bits;
        let redundancy_bytes_cap: i32 =
            (available_bits * 240 / (240 + 48000 / frame_rate) + base_bits) / 8;
        let redundancy_bytes = (redundancy_rate / 1600).min(redundancy_bytes_cap);
        if redundancy_bytes > 4 + 8 * channels {
            (redundancy_bytes as usize).min(MAX_REDUNDANCY_BYTES)
        } else {
            0
        }
    }
}

/// Encodes the redundant frame of a switch from CELT to SILK into `data`, and returns its final
/// range.
///
/// Upstream C: src/opus_encoder.c:opus_encode_frame_native
#[cold]
#[inline(never)]
pub(crate) fn encode_celt_to_silk_redundancy(
    celt_enc: &mut celt::Encoder,
    pcm: &[f32],
    data: &mut [u8],
    fs: u32,
) -> Result<u32, Error> {
    celt_enc.start = 0;
    celt_enc.vbr = false;
    celt_enc.bitrate = -1;
    let result = celt_enc.encode(
        pcm,
        fs as i32 / 200,
        data,
        data.len() as i32,
        None,
        #[cfg(feature = "qext")]
        None,
    );
    result.map_err(|_| Error::InternalError)?;
    let redundant_rng = celt_enc.rng;
    celt_enc.reset();
    Ok(redundant_rng)
}

/// Encodes the redundant frame of a switch from SILK to CELT into `data`, and returns its final
/// range.
///
/// `pcm` starts with 2.5 ms for the prefill.
///
/// Upstream C: src/opus_encoder.c:opus_encode_frame_native
#[cold]
#[inline(never)]
pub(crate) fn encode_silk_to_celt_redundancy(
    celt_enc: &mut celt::Encoder,
    pcm: &[f32],
    data: &mut [u8],
    channels: usize,
    fs: u32,
) -> Result<u32, Error> {
    let mut dummy_1: [u8; 2] = [0; 2];
    let n2 = fs as i32 / 200;
    let n4 = fs as i32 / 400;
    celt_enc.reset();
    celt_enc.start = 0;
    celt_enc.disable_pf = true;
    celt_enc.force_intra = true;
    celt_enc.vbr = false;
    celt_enc.bitrate = -1;
    // Upstream ignores the result of the prefill.
    let _ = celt_enc.encode(
        pcm,
        n4,
        &mut dummy_1,
        2,
        None,
        #[cfg(feature = "qext")]
        None,
    );
    let result = celt_enc.encode(
        &pcm[channels * n4 as usize..],
        n2,
        data,
        data.len() as i32,
        None,
        #[cfg(feature = "qext")]
        None,
    );
    result.map_err(|_| Error::InternalError)?;
    Ok(celt_enc.rng)
}
