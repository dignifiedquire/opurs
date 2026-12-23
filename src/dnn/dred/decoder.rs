//! DRED decoder: parses and decodes DRED data from packet extensions.
//!
//! Upstream C: `dnn/dred_decoder.c`, `dnn/dred_decoder.h`

use std::{fmt, sync::Arc};

use super::{config::*, quantizer::compute_quantizer, rdovae_dec::RdovaeDec, stats::*};
use crate::{
    arch::opus_select_arch,
    celt::{
        entcode::ec_tell,
        entdec::{EcDec, ec_dec_init, ec_dec_uint, ec_dec_update, ec_decode},
        laplace::ec_laplace_decode_p0,
    },
    dnn::weights::parse_weights,
    error::{Error, Result},
};

/// Neural redundancy parsed from a packet, for concealing the audio lost before it.
///
/// Upstream C: dnn/dred_decoder.h:OpusDRED
#[derive(Clone)]
pub struct Dred {
    pub(crate) fec_features: [f32; 2 * DRED_NUM_REDUNDANCY_FRAMES * DRED_NUM_FEATURES],
    pub(crate) state: [f32; DRED_STATE_DIM],
    pub(crate) latents: [f32; (DRED_NUM_REDUNDANCY_FRAMES / 2) * (DRED_LATENT_DIM + 1)],
    pub(crate) nb_latents: i32,
    pub(crate) process_stage: i32, // 0=empty, 1=parsed, 2=processed
    pub(crate) dred_offset: i32,
}

impl fmt::Debug for Dred {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dred").finish_non_exhaustive()
    }
}

impl Default for Dred {
    fn default() -> Self {
        Self::new()
    }
}

impl Dred {
    /// Creates a state without redundancy.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fec_features: [0.0; 2 * DRED_NUM_REDUNDANCY_FRAMES * DRED_NUM_FEATURES],
            state: [0.0; DRED_STATE_DIM],
            latents: [0.0; (DRED_NUM_REDUNDANCY_FRAMES / 2) * (DRED_LATENT_DIM + 1)],
            nb_latents: 0,
            process_stage: 0,
            dred_offset: 0,
        }
    }
}

/// The RDOVAE model, and the parser for the redundancy in packet extensions.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "builtin-weights")]
/// # {
/// use opurs::{
///     Application, Bitrate, Channels, Decoder, DredDuration, Encoder, PacketLoss, SampleRate,
///     dred::{Dred, DredDecoder, Processing},
/// };
///
/// let rate = SampleRate::Hz16000;
/// let mut encoder = Encoder::new(rate, Channels::Mono, Application::Voip)?;
/// encoder.set_bitrate(Bitrate::try_from(32_000)?);
/// encoder.set_dred_duration(DredDuration::try_from(10)?);
/// encoder.set_packet_loss(PacketLoss::try_from(20)?);
///
/// // Encodes 500 ms of a tone in 20 ms frames, keeping the last packet.
/// let tone: Vec<i16> = (0..8000)
///     .map(|i| ((i as f32 * 0.1).sin() * 8000.0) as i16)
///     .collect();
/// let mut packet = [0u8; 1500];
/// let mut len = 0;
/// for frame in tone.chunks(320) {
///     len = encoder.encode(frame, &mut packet)?;
/// }
///
/// // The packet carries up to 100 ms of redundancy for the audio before it.
/// let mut dred = Dred::new();
/// let span = DredDecoder::new()?.parse(&packet[..len], 1600, rate, Processing::Now, &mut dred)?;
/// assert!(span.available >= 320);
///
/// // Conceals the lost 20 ms right before the packet.
/// let mut decoder = Decoder::new(rate, Channels::Mono)?;
/// let mut pcm = [0i16; 320];
/// assert_eq!(decoder.decode_dred(&dred, 320, &mut pcm)?, 320);
/// # }
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// Upstream C: src/opus_decoder.c:OpusDREDDecoder
pub struct DredDecoder {
    pub(crate) model: Arc<RdovaeDec>,
    pub(crate) loaded: bool,
}

impl fmt::Debug for DredDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DredDecoder")
            .field("loaded", &self.loaded)
            .finish_non_exhaustive()
    }
}

impl DredDecoder {
    /// Creates a decoder with the built-in model.
    ///
    /// Without the `builtin-weights` feature the decoder has no model until
    /// [`set_dnn_blob`](Self::set_dnn_blob) loads one.
    ///
    /// Upstream C: src/opus_decoder.c:opus_dred_decoder_create
    pub fn new() -> Result<Self> {
        #[cfg(feature = "builtin-weights")]
        let decoder = Self {
            model: RdovaeDec::builtin().ok_or(Error::InternalError)?,
            loaded: true,
        };
        #[cfg(not(feature = "builtin-weights"))]
        let decoder = Self {
            model: Arc::default(),
            loaded: false,
        };
        Ok(decoder)
    }

    /// Loads the model from a weight blob in the upstream "DNNw" format.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `blob` holds no valid model, and the loaded model stays.
    ///
    /// Upstream C: src/opus_decoder.c:dred_decoder_load_model
    pub fn set_dnn_blob(&mut self, blob: &[u8]) -> Result<()> {
        let arrays = parse_weights(blob).ok_or(Error::BadArg)?;
        let model = RdovaeDec::from_weights(&arrays).ok_or(Error::BadArg)?;
        self.model = Arc::new(model);
        self.loaded = true;
        Ok(())
    }
}

/// The step decoding the features of a DRED parse.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Processing {
    /// The parse decodes them.
    Now,
    /// [`DredDecoder::process`] decodes them later.
    Deferred,
}

/// The audio a DRED parse covers, in samples before the start of its packet.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct DredSpan {
    /// The offset of the oldest audio covered, zero for a packet without DRED.
    pub available: usize,
    /// The offset of the newest audio covered.
    pub end: usize,
}

/// Decode latents from entropy-coded bytes.
///
/// Upstream C: dnn/dred_decoder.c:dred_decode_latents
fn decode_latents(
    ec: &mut EcDec<'_>,
    x: &mut [f32],
    scale: &[u8],
    r: &[u8],
    p0: &[u8],
    dim: usize,
) {
    for i in 0..dim {
        let q = if r[i] == 0 || p0[i] == 255 {
            0
        } else {
            ec_laplace_decode_p0(ec, (p0[i] as u16) << 7, (r[i] as u16) << 7)
        };
        x[i] = q as f32 * 256.0 / (if scale[i] == 0 { 1 } else { scale[i] }) as f32;
    }
}

impl Dred {
    /// Parse and decode DRED data from entropy-coded bytes.
    ///
    /// Returns number of latent frames decoded.
    ///
    /// Upstream C: dnn/dred_decoder.c:dred_ec_decode
    pub(crate) fn decode_payload(
        &mut self,
        bytes: &[u8],
        num_bytes: usize,
        min_feature_frames: usize,
        dred_frame_offset: i32,
    ) -> i32 {
        const { assert!(DRED_NUM_REDUNDANCY_FRAMES.is_multiple_of(2)) };

        // The encoder writes at most DRED_MAX_DATA_SIZE bytes, so only longer payloads need the heap.
        let mut stack_buf = [0u8; DRED_MAX_DATA_SIZE];
        let mut heap_buf;
        let bytes_buf = if num_bytes <= DRED_MAX_DATA_SIZE {
            stack_buf[..num_bytes].copy_from_slice(&bytes[..num_bytes]);
            &mut stack_buf[..num_bytes]
        } else {
            heap_buf = bytes[..num_bytes].to_vec();
            &mut heap_buf[..]
        };
        let mut ec = ec_dec_init(bytes_buf);
        let q0 = ec_dec_uint(&mut ec, 16) as i32;
        let dq = ec_dec_uint(&mut ec, 8) as i32;
        let extra_offset = if ec_dec_uint(&mut ec, 2) != 0 {
            32 * ec_dec_uint(&mut ec, 256) as i32
        } else {
            0
        };
        self.dred_offset = 16 - ec_dec_uint(&mut ec, 32) as i32 - extra_offset + dred_frame_offset;

        let mut qmax = 15i32;
        if q0 < 14 && dq > 0 {
            let nvals = (15 - (q0 + 1)) as u32;
            let ft = 2 * nvals;
            let s = ec_decode(&mut ec, ft);
            if s >= nvals {
                qmax = q0 + (s as i32 - nvals as i32) + 1;
                ec_dec_update(&mut ec, s, s + 1, ft);
            } else {
                ec_dec_update(&mut ec, 0, nvals, ft);
            }
        }

        // Decode initial state
        let state_qoffset = q0 as usize * DRED_STATE_DIM;
        decode_latents(
            &mut ec,
            &mut self.state,
            &DRED_STATE_QUANT_SCALES_Q8[state_qoffset..],
            &DRED_STATE_R_Q8[state_qoffset..],
            &DRED_STATE_P0_Q8[state_qoffset..],
            DRED_STATE_DIM,
        );

        // Decode latent frames (newest to oldest, stored oldest to newest)
        let limit = DRED_NUM_REDUNDANCY_FRAMES.min(min_feature_frames.div_ceil(2));
        let mut i = 0;
        while i < limit {
            if 8 * num_bytes as i32 - ec_tell(&ec) <= 7 {
                break;
            }
            let q_level = compute_quantizer(q0, dq, qmax, (i / 2) as i32);
            let offset = q_level as usize * DRED_LATENT_DIM;
            let latent_offset = (i / 2) * (DRED_LATENT_DIM + 1);
            decode_latents(
                &mut ec,
                &mut self.latents[latent_offset..],
                &DRED_LATENT_QUANT_SCALES_Q8[offset..],
                &DRED_LATENT_R_Q8[offset..],
                &DRED_LATENT_P0_Q8[offset..],
                DRED_LATENT_DIM,
            );
            self.latents[latent_offset + DRED_LATENT_DIM] = q_level as f32 * 0.125 - 1.0;
            i += 2;
        }
        self.process_stage = 1;
        self.nb_latents = (i / 2) as i32;
        (i / 2) as i32
    }
}

impl DredDecoder {
    /// Process parsed DRED data: run RDOVAE decoder to reconstruct features.
    ///
    /// Upstream C: src/opus_decoder.c:opus_dred_process
    pub(crate) fn decode_features(&self, dred: &mut Dred) {
        debug_assert!(self.loaded, "libopus: assert(dec->loaded) called");
        if dred.process_stage != 1 {
            return;
        }
        self.model.decode_all(
            &mut dred.fec_features,
            &dred.state,
            &dred.latents,
            dred.nb_latents as usize,
            opus_select_arch(),
        );
        dred.process_stage = 2;
    }
}
