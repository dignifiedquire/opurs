//! DRED decoder: parses and decodes DRED data from packet extensions.
// Upstream C: `dnn/dred_decoder.c`, `dnn/dred_decoder.h`

use alloc::sync::Arc;

use super::{config::*, quantizer::compute_quantizer, rdovae_dec::RdovaeDec, stats::*};
use crate::{
    arch::select_arch,
    celt::range_coder::RangeCoder,
    dnn::weights::parse_weights,
    error::{Error, Result},
};

/// Progress of a [`Dred`] from the packet to the features.
// Upstream C: dnn/dred_decoder.h:OpusDRED
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DredStage {
    Empty,
    Parsed,
    Processed,
}

/// Contains the complete state of an Opus DRED packet.
///
/// It can be freely copied.
// Upstream C: dnn/dred_decoder.h:OpusDRED
#[doc(alias = "OpusDRED")]
#[derive(Clone, derive_more::Debug)]
pub struct Dred {
    #[debug(skip)]
    pub(crate) fec_features: [f32; 2 * DRED_NUM_REDUNDANCY_FRAMES * DRED_NUM_FEATURES],
    #[debug(skip)]
    pub(crate) state: [f32; DRED_STATE_DIM],
    #[debug(skip)]
    pub(crate) latents: [f32; (DRED_NUM_REDUNDANCY_FRAMES / 2) * (DRED_LATENT_DIM + 1)],
    pub(crate) nb_latents: usize,
    pub(crate) process_stage: DredStage,
    pub(crate) dred_offset: i32,
}

impl Dred {
    /// Creates and initializes a DRED state, without redundancy.
    #[doc(alias = "opus_dred_alloc")]
    #[must_use]
    pub fn new() -> Self {
        Self {
            fec_features: [0.0; 2 * DRED_NUM_REDUNDANCY_FRAMES * DRED_NUM_FEATURES],
            state: [0.0; DRED_STATE_DIM],
            latents: [0.0; (DRED_NUM_REDUNDANCY_FRAMES / 2) * (DRED_LATENT_DIM + 1)],
            nb_latents: 0,
            process_stage: DredStage::Empty,
            dred_offset: 0,
        }
    }

    /// Decodes the DRED data in `bytes`, and returns the number of latent vectors.
    ///
    /// `dred_frame_offset` is in 2.5 ms units, and `max_dred_features` is in 10
    /// ms units.
    // Upstream C: dnn/dred_decoder.c:dred_ec_decode
    pub(crate) fn decode_payload(
        &mut self,
        bytes: &[u8],
        num_bytes: usize,
        max_dred_features: i32,
        dred_frame_offset: i32,
    ) -> usize {
        // Each latent vector covers two of these frames.
        const { assert!(DRED_NUM_REDUNDANCY_FRAMES.is_multiple_of(2)) };

        let mut ec = RangeCoder::new_decoder(&bytes[..num_bytes]);
        let q0 = ec.decode_uint(16) as usize;
        let dq = ec.decode_uint(8) as usize;
        let extra_offset = if ec.decode_uint(2) != 0 {
            32 * ec.decode_uint(256) as i32
        } else {
            0
        };
        self.dred_offset = 16 - ec.decode_uint(32) as i32 - extra_offset + dred_frame_offset;

        // These frames cover the requested duration and the offset. `dred_offset` is in units of
        // 2.5 ms, and `max_dred_features` in units of 10 ms.
        let min_feature_frames =
            usize::try_from((4 * max_dred_features + self.dred_offset + 3) / 4).unwrap_or(0);

        // Half of the probability goes to a `qmax` of 15, and the rest evenly to `q0 + 1..15`.
        let mut qmax = 15;
        if q0 < 14 && dq > 0 {
            let nvals = (15 - (q0 + 1)) as u32;
            let ft = 2 * nvals;
            let s = ec.decode(ft);
            if s >= nvals {
                qmax = q0 + (s - nvals) as usize + 1;
                ec.update_decoder(s, s + 1, ft);
            } else {
                ec.update_decoder(0, nvals, ft);
            }
        }

        // Decode initial state
        let state_qoffset = q0 * DRED_STATE_DIM;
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
            // A last latent vector coded in fewer than 8 bits is lost.
            if 8 * num_bytes as i32 - ec.tell() <= 7 {
                break;
            }
            let q_level = compute_quantizer(q0, dq, qmax, i / 2);
            let offset = q_level * DRED_LATENT_DIM;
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
        self.process_stage = DredStage::Parsed;
        self.nb_latents = i / 2;
        self.nb_latents
    }
}

impl Default for Dred {
    fn default() -> Self {
        Self::new()
    }
}

/// Contains the complete state of an Opus DRED decoder.
///
/// It holds the model, and keeps nothing between packets. A single one can
/// therefore serve several streams.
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
// Upstream C: src/opus_decoder.c:OpusDREDDecoder
#[doc(alias = "OpusDREDDecoder")]
#[derive(derive_more::Debug)]
pub struct DredDecoder {
    #[debug(skip)]
    pub(crate) model: Arc<RdovaeDec>,
    pub(crate) loaded: bool,
}

impl DredDecoder {
    /// Creates and initializes a DRED decoder state, with the built-in model.
    ///
    /// Without the `builtin-weights` feature the decoder has no model until
    /// [`set_dnn_blob`](Self::set_dnn_blob) loads one.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InternalError`] if the built-in model does not load.
    // Upstream C: src/opus_decoder.c:opus_dred_decoder_create
    #[doc(alias = "opus_dred_decoder_create")]
    #[doc(alias = "opus_dred_decoder_init")]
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

    /// Provides external DNN weights from a binary object.
    ///
    /// The object has the upstream "DNNw" format. It also replaces a built-in model.
    ///
    /// The files in the `data` folder of
    /// [opurs-weights](https://crates.io/crates/opurs-weights) form such an object
    /// when joined into one file.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `blob` holds no valid model, and the loaded model
    /// stays.
    // Upstream C: src/opus_decoder.c:dred_decoder_load_model
    #[doc(alias = "OPUS_SET_DNN_BLOB")]
    pub fn set_dnn_blob(&mut self, blob: &[u8]) -> Result<()> {
        let arrays = parse_weights(blob).ok_or(Error::BadArg)?;
        let model = RdovaeDec::from_weights(&arrays).ok_or(Error::BadArg)?;
        self.model = Arc::new(model);
        self.loaded = true;
        Ok(())
    }

    /// Decodes the features of `dred`, unless it is empty or already has them.
    // Upstream C: src/opus_decoder.c:opus_dred_process
    pub(crate) fn decode_features(&self, dred: &mut Dred) {
        debug_assert!(self.loaded, "libopus: assert(dec->loaded) called");
        if dred.process_stage != DredStage::Parsed {
            return;
        }
        self.model.decode_all(
            &mut dred.fec_features,
            &dred.state,
            &dred.latents,
            dred.nb_latents,
            select_arch(),
        );
        dred.process_stage = DredStage::Processed;
    }
}

/// The time of the CPU-intensive part of the DRED decoding.
///
/// A receiver that defers it saves the time for all packets without a loss before
/// them.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Processing {
    /// [`DredDecoder::parse`] does all of the decoding.
    Now,
    /// The CPU-intensive part of the DRED decoding is deferred until [`DredDecoder::process`] is
    /// called.
    Deferred,
}

/// The audio a DRED parse covers, in samples before the start of its packet.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct DredSpan {
    /// The offset (positive) of the first decoded DRED samples, zero if no DRED is present.
    ///
    /// This is the oldest audio covered.
    pub available: usize,
    /// The number of non-encoded (silence) samples between the DRED timestamp and the last DRED
    /// sample.
    ///
    /// This is the offset of the newest audio covered.
    pub end: usize,
}

/// Decodes latents from entropy-coded bytes.
// Upstream C: dnn/dred_decoder.c:dred_decode_latents
fn decode_latents(
    ec: &mut RangeCoder<'_>,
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
            ec.decode_laplace_p0(u16::from(p0[i]) << 7, u16::from(r[i]) << 7)
        };
        // The encoder never writes values anywhere near these limits. They bound what a malicious
        // packet can inject into the decoder network.
        let q = q.clamp(-1024, 1024);
        x[i] = q as f32 * 256.0 / f32::from(if scale[i] == 0 { 1 } else { scale[i] });
    }
}
