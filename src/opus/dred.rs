//! DRED in Opus packets.
//!
//! Upstream C: `src/opus_encoder.c`
//! Upstream C: `src/opus_decoder.c`

use crate::{
    celt::{
        float_cast::double_to_int,
        rate_control::{bitrate_to_bits, bits_to_bitrate},
    },
    dnn::dred::{
        config::{
            DRED_EXPERIMENTAL_BYTES, DRED_EXPERIMENTAL_VERSION, DRED_EXTENSION_ID,
            DRED_NUM_FEATURES, DRED_NUM_REDUNDANCY_FRAMES,
        },
        decoder::{Dred, DredDecoder, DredSpan, DredStage, Processing},
    },
    enums::SampleRate,
    error::Error,
    opus::{
        decoder::Decoder,
        encoder::Encoder,
        packet::{Framing, MAX_FRAMES, Toc, parse_frames},
    },
};

/// Upstream C: src/opus_encoder.c:dred_bits_table
const DRED_BITS_TABLE: [f32; 16] = [
    73.2, 68.1, 62.5, 57.0, 51.5, 45.7, 39.9, 32.4, 26.4, 20.4, 16.3, 13.0, 9.3, 8.2, 7.2, 6.4,
];

/// Upstream C: src/opus_encoder.c:estimate_dred_bitrate
fn estimate_dred_bitrate(
    q0: i32,
    dq: i32,
    qmax: i32,
    duration: i32,
    target_bits: i32,
    target_chunks: &mut i32,
) -> i32 {
    use crate::dnn::dred::{
        config::{DRED_EXPERIMENTAL_BYTES, DRED_NUM_REDUNDANCY_FRAMES},
        quantizer::compute_quantizer,
    };

    // Signaling DRED costs 3 bytes.
    let mut bits: f32 = 8.0 * (3 + DRED_EXPERIMENTAL_BYTES) as f32;
    // Approximation for the size of the IS.
    bits += 50.0 + DRED_BITS_TABLE[q0 as usize];
    let dred_chunks = ((duration + 5) / 4).min(DRED_NUM_REDUNDANCY_FRAMES as i32 / 2);
    *target_chunks = 0;
    for i in 0..dred_chunks {
        let q = compute_quantizer(q0, dq, qmax, i);
        bits += DRED_BITS_TABLE[q as usize];
        if (bits as i32) < target_bits {
            *target_chunks = i + 1;
        }
    }
    (0.5 + bits).floor() as i32
}

impl Encoder {
    /// Upstream C: src/opus_encoder.c:compute_dred_bitrate
    pub(crate) fn compute_dred_bitrate(&mut self, bitrate_bps: i32, frame_size: i32) -> i32 {
        use crate::celt::math::ilog;

        let bitrate_offset: i32;
        let mut dred_frac: f32;

        if self.silk_mode.use_in_band_fec {
            dred_frac =
                (0.7f32).min(3.0 * f32::from(self.silk_mode.packet_loss_percentage) / 100.0);
            bitrate_offset = 20000;
        } else {
            if self.silk_mode.packet_loss_percentage > 5 {
                dred_frac =
                    (0.8f32).min(0.55 + f32::from(self.silk_mode.packet_loss_percentage) / 100.0);
            } else {
                dred_frac = 12.0 * f32::from(self.silk_mode.packet_loss_percentage) / 100.0;
            }
            bitrate_offset = 12000;
        }
        // Account for the fact that longer packets require less redundancy.
        dred_frac = dred_frac
            / (dred_frac + (1.0 - dred_frac) * (frame_size as f32 * 50.0) / self.fs as f32);
        // Approximate fit based on a few experiments.
        let q0 = 15.min(4.max(51 - 3 * ilog(1.max(bitrate_bps - bitrate_offset) as u32)));
        let dq = if bitrate_bps - bitrate_offset > 36000 {
            3
        } else {
            5
        };
        let qmax = 15;
        let target_dred_bitrate = 0.max((dred_frac * (bitrate_bps - bitrate_offset) as f32) as i32);
        let mut target_chunks: i32 = 0;
        let max_dred_bits: i32;
        if self.dred_duration > 0 {
            let target_bits = bitrate_to_bits(target_dred_bitrate, self.fs, frame_size);
            max_dred_bits = estimate_dred_bitrate(
                q0,
                dq,
                qmax,
                self.dred_duration,
                target_bits,
                &mut target_chunks,
            );
        } else {
            max_dred_bits = 0;
            target_chunks = 0;
        }
        let mut dred_bitrate =
            target_dred_bitrate.min(bits_to_bitrate(max_dred_bits, self.fs, frame_size));
        // If we can't afford enough bits, don't bother with DRED at all.
        if target_chunks < 2 {
            dred_bitrate = 0;
        }
        self.dred_q0 = q0;
        self.dred_d_q = dq;
        self.dred_qmax = qmax;
        self.dred_target_chunks = target_chunks;
        dred_bitrate
    }
}

impl Decoder {
    /// Queue DRED features for decode-time PLC/FEC synthesis.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decode_native
    pub(crate) fn stage_dred_features(&mut self, frame_size: i32, dred: &Dred, dred_offset: i32) {
        // Upstream C: src/opus_decoder.c:opus_decode_native (ENABLE_DRED block)
        if dred.process_stage != DredStage::Processed {
            return;
        }

        self.lpcnet.clear_fec();
        let f10 = i32::from(self.fs) / 100;
        let init_frames = if !self.lpcnet.blend { 2 } else { 0 };
        let features_per_frame = 1.max(frame_size / f10);
        let needed_feature_frames = init_frames + features_per_frame;
        // Upstream adds in float, so offsets beyond 2^24 samples round.
        let dred_shift = (dred_offset as f32 + (dred.dred_offset * f10 / 4) as f32) / f10 as f32;
        let dred_frame_shift = double_to_int(f64::from(dred_shift).floor());

        for i in 0..needed_feature_frames {
            // Floor matches upstream. The 5 ms overlap compensates for the 0.5 rounding.
            let feature_offset = init_frames - i - 2 + dred_frame_shift;
            if feature_offset >= 0 && feature_offset < 4 * dred.nb_latents as i32 {
                let start = feature_offset as usize * DRED_NUM_FEATURES;
                let end = start + DRED_NUM_FEATURES;
                if end <= dred.fec_features.len() {
                    self.lpcnet.add_fec(Some(&dred.fec_features[start..end]));
                } else {
                    debug_assert!(
                        false,
                        "libopus: DRED feature buffer bounds mismatch (start={start}, end={end}, len={})",
                        dred.fec_features.len()
                    );
                    self.lpcnet.add_fec(None);
                }
            } else if feature_offset >= 0 {
                self.lpcnet.add_fec(None);
            }
        }
    }
}

/// Upstream C: src/opus_decoder.c:dred_find_payload
fn dred_find_payload(data: &[u8]) -> Result<Option<(usize, usize, i32)>, Error> {
    let mut sizes = [0i16; MAX_FRAMES];
    let mut packet_offset = 0i32;
    let mut padding_len = 0i32;
    let nb_frames = parse_frames(
        data,
        Framing::Standard,
        None,
        None,
        &mut sizes,
        None,
        Some(&mut packet_offset),
        Some(&mut padding_len),
    )?;
    if padding_len <= 0 {
        return Ok(None);
    }

    let packet_len = if packet_offset > 0 {
        packet_offset as usize
    } else {
        data.len()
    };
    if packet_len > data.len() || packet_len < padding_len as usize {
        return Err(Error::InvalidPacket);
    }
    let padding_start = packet_len - padding_len as usize;
    let padding = &data[padding_start..packet_len];
    let frame_size = Toc(data[0]).samples_per_frame(48_000);
    let mut iter = crate::opus::extensions::ExtensionIterator::new(padding, nb_frames);

    loop {
        match iter.find(DRED_EXTENSION_ID)? {
            None => return Ok(None),
            Some(ext) => {
                let payload_start = ext.data_offset;
                let payload_end = payload_start + ext.len;
                let payload = &padding[payload_start..payload_end];
                if payload.len() > DRED_EXPERIMENTAL_BYTES
                    && payload[0] == b'D'
                    && payload[1] == DRED_EXPERIMENTAL_VERSION as u8
                {
                    let dred_frame_offset = ext.frame * frame_size / 120;
                    return Ok(Some((
                        padding_start + payload_start + DRED_EXPERIMENTAL_BYTES,
                        payload.len() - DRED_EXPERIMENTAL_BYTES,
                        dred_frame_offset,
                    )));
                }
            }
        }
    }
}

impl DredDecoder {
    /// Parses the DRED extension of `packet` into `dred`, and returns the audio it covers.
    ///
    /// `max_samples` and the returned span count samples at `rate`, independent of any decoder's
    /// rate. The parse decodes no more redundancy than `max_samples` needs, and a packet without
    /// DRED returns an empty span. A `max_samples` above `i32::MAX` returns [`Error::BadArg`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unimplemented`] if no model is loaded, and [`Error::InvalidPacket`] if
    /// `packet` is malformed.
    ///
    /// Upstream C: src/opus_decoder.c:opus_dred_parse
    pub fn parse(
        &self,
        packet: &[u8],
        max_samples: usize,
        rate: SampleRate,
        processing: Processing,
        dred: &mut Dred,
    ) -> Result<DredSpan, Error> {
        let max_dred_samples = i32::try_from(max_samples).map_err(|_| Error::BadArg)?;
        if !self.loaded {
            return Err(Error::Unimplemented);
        }
        let sampling_rate = i32::from(rate);

        dred.process_stage = DredStage::Empty;
        let Some((start, payload_len, dred_frame_offset)) = dred_find_payload(packet)? else {
            return Ok(DredSpan::default());
        };

        // Upstream's int arithmetic wraps on extreme arguments.
        let offset = 100i32.wrapping_mul(max_dred_samples) / sampling_rate;
        let min_feature_frames = 2i32
            .wrapping_add(offset)
            .min((2 * DRED_NUM_REDUNDANCY_FRAMES) as i32)
            .max(0) as usize;
        dred.decode_payload(
            &packet[start..start + payload_len],
            payload_len,
            min_feature_frames,
            dred_frame_offset,
        );
        if processing == Processing::Now {
            if dred.process_stage == DredStage::Parsed {
                self.decode_features(dred);
            } else if dred.process_stage != DredStage::Processed {
                return Err(Error::BadArg);
            }
        }
        let end = 0.max(dred.dred_offset.wrapping_neg().wrapping_mul(sampling_rate) / 400);
        let latent_samples = (dred.nb_latents as i32).wrapping_mul(sampling_rate) / 25;
        let offset_samples = dred.dred_offset.wrapping_mul(sampling_rate) / 400;
        let available = 0.max(latent_samples.wrapping_sub(offset_samples));
        Ok(DredSpan {
            available: available as usize,
            end: end as usize,
        })
    }

    /// Decodes the features of a parse made with [`Processing::Deferred`].
    ///
    /// A `dred` already processed stays unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `dred` holds no parse, and [`Error::Unimplemented`] if no
    /// model is loaded.
    ///
    /// Upstream C: src/opus_decoder.c:opus_dred_process
    pub fn process(&self, dred: &mut Dred) -> Result<(), Error> {
        if dred.process_stage == DredStage::Empty {
            return Err(Error::BadArg);
        }
        if !self.loaded {
            return Err(Error::Unimplemented);
        }
        self.decode_features(dred);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{dnn::dred::config::DRED_MAX_LATENTS, enums::Channels};

    #[test]
    fn stage_dred_features_blend_zero_queues_expected_frames() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        dec.lpcnet.blend = false;

        let mut dred = Dred::new();
        dred.process_stage = DredStage::Processed;
        dred.nb_latents = 1;
        for frame_idx in 0..4 {
            let start = frame_idx * DRED_NUM_FEATURES;
            dred.fec_features[start] = frame_idx as f32;
        }

        dec.stage_dred_features(960, &dred, 960);

        assert_eq!(dec.lpcnet.fec_fill_pos, 3);
        assert_eq!(dec.lpcnet.fec_skip, 0);
        assert_eq!(dec.lpcnet.fec[0][0], 2.0);
        assert_eq!(dec.lpcnet.fec[1][0], 1.0);
        assert_eq!(dec.lpcnet.fec[2][0], 0.0);
    }

    #[test]
    fn stage_dred_features_queues_every_frame_of_a_full_packet() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        dec.lpcnet.blend = false;

        let mut dred = Dred::new();
        dred.process_stage = DredStage::Processed;
        dred.nb_latents = DRED_MAX_LATENTS;
        for frame_idx in 0..4 * DRED_MAX_LATENTS {
            dred.fec_features[frame_idx * DRED_NUM_FEATURES] = frame_idx as f32;
        }

        dec.stage_dred_features(102 * 480, &dred, 103 * 480);

        assert_eq!(dec.lpcnet.fec_fill_pos, 4 * DRED_MAX_LATENTS);
        assert_eq!(dec.lpcnet.fec[0][0], 103.0);
        assert_eq!(dec.lpcnet.fec[103][0], 0.0);
    }

    #[test]
    fn stage_dred_features_non_processed_noop() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        dec.lpcnet.fec_fill_pos = 2;
        dec.lpcnet.fec_skip = 7;

        let dred = Dred::new();
        dec.stage_dred_features(960, &dred, 0);

        assert_eq!(dec.lpcnet.fec_fill_pos, 2);
        assert_eq!(dec.lpcnet.fec_skip, 7);
    }

    #[test]
    fn dred_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DredDecoder>();
        assert_send_sync::<Dred>();
    }

    #[test]
    fn decode_dred_rejects_an_offset_above_i32_max() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        let dred = Dred::new();
        let offset = i32::MAX as usize + 1;
        assert_eq!(
            dec.decode_dred(&dred, offset, &mut [0; 960]),
            Err(Error::BadArg)
        );
        assert_eq!(
            dec.decode_dred24(&dred, offset, &mut [0; 960]),
            Err(Error::BadArg)
        );
        assert_eq!(
            dec.decode_dred_float(&dred, offset, &mut [0.0; 960]),
            Err(Error::BadArg)
        );
    }

    #[test]
    fn dred_parse_rejects_max_samples_above_i32_max() {
        let dred_dec = DredDecoder::new().expect("dred decoder");
        let mut dred = Dred::new();
        let ret = dred_dec.parse(
            &[],
            i32::MAX as usize + 1,
            SampleRate::Hz48000,
            Processing::Now,
            &mut dred,
        );
        assert_eq!(ret, Err(Error::BadArg));
    }

    #[test]
    fn dred_process_rejects_invalid_stage() {
        let dred_dec = DredDecoder::new().expect("dred decoder");
        let mut dred = Dred::new();
        assert_eq!(dred_dec.process(&mut dred), Err(Error::BadArg));
    }

    #[test]
    fn dred_process_requires_loaded_decoder() {
        let dred_dec = DredDecoder {
            model: Arc::default(),
            loaded: false,
        };
        let mut dred = Dred::new();
        dred.process_stage = DredStage::Processed;
        assert_eq!(dred_dec.process(&mut dred), Err(Error::Unimplemented));
    }

    #[cfg(feature = "builtin-weights")]
    #[test]
    fn dred_parse_empty_packet_is_invalid() {
        let dred_dec = DredDecoder::new().expect("dred decoder");
        let mut dred = Dred::new();
        let ret = dred_dec.parse(&[], 960, SampleRate::Hz48000, Processing::Now, &mut dred);
        assert_eq!(ret, Err(Error::InvalidPacket));
    }

    #[cfg(feature = "builtin-weights")]
    #[test]
    fn dred_process_keeps_a_processed_state() {
        let dred_dec = DredDecoder::new().expect("dred decoder");
        let mut dred = Dred::new();
        dred.process_stage = DredStage::Processed;
        dred.nb_latents = 3;
        dred.dred_offset = -7;
        dred.fec_features[0] = 1.5;
        dred.state[0] = -2.0;

        assert_eq!(dred_dec.process(&mut dred), Ok(()));
        assert_eq!(dred.process_stage, DredStage::Processed);
        assert_eq!(dred.nb_latents, 3);
        assert_eq!(dred.dred_offset, -7);
        assert_eq!(dred.fec_features[0], 1.5);
        assert_eq!(dred.state[0], -2.0);
    }
}
