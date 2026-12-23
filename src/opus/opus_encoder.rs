//! Opus encoder.
//!
//! Upstream C: `src/opus_encoder.c`

use std::mem;
#[cfg(feature = "dred")]
use std::slice;

#[cfg(feature = "qext")]
use crate::celt::modes::data_96000::QEXT_PACKET_SIZE_CAP;
#[cfg(feature = "dred")]
use crate::dnn::{
    dred::encoder::{DREDEnc, dred_compute_latents},
    nnet::{WeightArray, parse_weights},
};
use crate::{
    celt::modes::OpusCustomMode,
    enums::{
        Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, FrameDuration, InbandFec, Lfe,
        LsbDepth, Mode, PacketLoss, PhaseInversion, Prediction, RateControl, SampleRate, Signal,
    },
    error::Error,
};

const Q15ONE: f32 = 1.0;
const EPSILON: f32 = 1e-15;
const VERY_SMALL: f32 = 1e-30;
/// The most bytes of a redundant CELT frame.
const MAX_REDUNDANCY_BYTES: usize = 257;
/// The largest packet a single frame can take.
#[cfg(not(feature = "qext"))]
const MAX_FRAME_PACKET: usize = 1276;
#[cfg(feature = "qext")]
const MAX_FRAME_PACKET: usize = QEXT_PACKET_SIZE_CAP as usize;
/// The extensions of a packet padded without any.
const NO_EXTENSIONS: &[OpusExtensionData] = &[];
#[cfg(feature = "dred")]
use crate::dnn::dred::config::DRED_MAX_FRAMES;
#[cfg(feature = "dred")]
use crate::enums::DredDuration;
#[cfg(feature = "qext")]
use crate::enums::Qext;
use crate::{
    arch::{Arch, opus_select_arch},
    celt::{
        celt_encoder::{OpusCustomEncoder, SILKInfo, celt_encode_with_ec},
        entcode::ec_tell,
        entenc::{EcEnc, ec_enc_bit_logp, ec_enc_done, ec_enc_init, ec_enc_shrink, ec_enc_uint},
        mathops::{celt_exp2, celt_maxabs16, celt_sqrt},
        pitch::celt_inner_prod,
    },
    opus::{
        analysis::{AnalysisInfo, DownmixInput, TonalityAnalysisState},
        extensions::OpusExtensionData,
        repacketizer::{Fill, Repacketizer},
    },
    silk::{
        define::{
            DTX_ACTIVITY_THRESHOLD, MAX_CONSECUTIVE_DTX, NB_SPEECH_FRAMES_BEFORE_DTX,
            TYPE_NO_VOICE_ACTIVITY, VAD_NO_DECISION,
        },
        enc_api::{silk_EncControlStruct, silk_encode_api, silk_init_encoder_api},
        float::structs_flp::silk_encoder,
        lin2log::silk_lin2log,
        log2lin::silk_log2lin,
        tuning_parameters::{VARIABLE_HP_MIN_CUTOFF_HZ, VARIABLE_HP_SMTH_COEF2},
    },
};

#[derive(Clone, derive_more::Debug)]
#[repr(C)]
/// A codec state compressing mono or stereo audio into Opus packets.
///
/// # Examples
///
/// ```
/// use opurs::{Application, Bitrate, Channels, Encoder, InbandFec, PacketLoss, SampleRate};
///
/// let mut encoder = Encoder::new(SampleRate::Hz16000, Channels::Mono, Application::Voip)?;
/// encoder.set_bitrate(Bitrate::try_from(16_000)?);
/// encoder.set_inband_fec(InbandFec::Enabled);
/// encoder.set_packet_loss(PacketLoss::try_from(10)?);
///
/// // A 20 ms frame is 320 samples per channel at 16 kHz.
/// let mut packet = [0u8; 1500];
/// let len = encoder.encode(&[0i16; 320], &mut packet)?;
/// assert!(len > 0);
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// Upstream C: include/opus.h:OpusEncoder
pub struct Encoder {
    pub(crate) silk_enc: silk_encoder,
    pub(crate) celt_enc: OpusCustomEncoder,
    pub(crate) silk_mode: silk_EncControlStruct,
    pub(crate) application: Application,
    pub(crate) channels: Channels,
    pub(crate) delay_compensation: i32,
    pub(crate) force_channels: Option<Channels>,
    pub(crate) signal_type: Option<Signal>,
    pub(crate) user_bandwidth: Option<Bandwidth>,
    pub(crate) max_bandwidth: Bandwidth,
    pub(crate) user_forced_mode: Option<Mode>,
    pub(crate) voice_ratio: Option<u8>,
    pub(crate) fs: i32,
    pub(crate) use_vbr: bool,
    pub(crate) vbr_constraint: bool,
    pub(crate) variable_duration: Option<FrameDuration>,
    pub(crate) bitrate_bps: i32,
    pub(crate) user_bitrate_bps: Bitrate,
    pub(crate) lsb_depth: i32,
    pub(crate) encoder_buffer: i32,
    pub(crate) lfe: bool,
    pub(crate) arch: Arch,
    pub(crate) use_dtx: bool,
    pub(crate) fec_config: InbandFec,
    pub(crate) analysis: TonalityAnalysisState,
    pub(crate) stream_channels: Channels,
    pub(crate) hybrid_stereo_width_q14: i16,
    pub(crate) variable_hp_smth2_q15: i32,
    pub(crate) prev_hb_gain: f32,
    #[debug(skip)]
    pub(crate) hp_mem: [f32; 4],
    pub(crate) mode: Mode,
    pub(crate) prev_mode: Option<Mode>,
    pub(crate) prev_channels: Option<Channels>,
    pub(crate) prev_framesize: i32,
    pub(crate) bandwidth: Bandwidth,
    pub(crate) auto_bandwidth: Option<Bandwidth>,
    pub(crate) silk_bw_switch: bool,
    pub(crate) first: bool,
    /// Whether the next inactive frame would be dropped by DTX.
    pub(crate) in_dtx: bool,
    /// Energy mask for surround encoding (set by multistream encoder).
    /// `energy_masking_len == 0` means no mask is active.
    #[debug(skip)]
    pub(crate) energy_masking: [f32; 2 * 21],
    pub(crate) energy_masking_len: usize,
    pub(crate) width_mem: StereoWidthState,
    #[debug(skip)]
    pub(crate) delay_buffer: [f32; 1920],
    pub(crate) detected_bandwidth: Option<Bandwidth>,
    pub(crate) nb_no_activity_ms_q1: i32,
    pub(crate) peak_signal_energy: f32,
    pub(crate) nonfinal_frame: bool,
    pub(crate) range_final: u32,
    #[cfg(feature = "dred")]
    #[debug(skip)]
    pub(crate) dred_encoder: DREDEnc,
    #[cfg(feature = "dred")]
    pub(crate) dred_duration: i32,
    #[cfg(feature = "dred")]
    pub(crate) dred_q0: i32,
    #[cfg(feature = "dred")]
    pub(crate) dred_d_q: i32,
    #[cfg(feature = "dred")]
    pub(crate) dred_qmax: i32,
    #[cfg(feature = "dred")]
    pub(crate) dred_target_chunks: i32,
    /// Activity memory for DRED encoder (2.5ms resolution).
    /// Size: DRED_MAX_FRAMES * 4 = 416 bytes.
    #[cfg(feature = "dred")]
    #[debug(skip)]
    pub(crate) activity_mem: [u8; DRED_MAX_FRAMES * 4],
    #[cfg(feature = "qext")]
    pub(crate) enable_qext: bool,
    /// The input of an integer encode call, converted to float.
    #[debug(skip)]
    pcm_in: Vec<f32>,
    /// The delayed and filtered input of a single frame.
    #[debug(skip)]
    pcm_buf: Vec<f32>,
    /// The start of the delay buffer, kept for the CELT prefill.
    #[debug(skip)]
    tmp_prefill: Vec<f32>,
    /// The frames of a packet coded as several frames.
    #[debug(skip)]
    tmp_data: Vec<u8>,
    /// The repacketizer merging those frames.
    #[debug(skip)]
    rp: Repacketizer,
    /// The repacketizer padding the packet of a single frame, with room for the largest one.
    #[debug(skip)]
    pad_rp: Repacketizer,
}
#[derive(Copy, Clone, Debug)]
#[repr(C)]
/// Helper state for stereo width tracking during analysis.
///
/// Upstream C: src/opus_encoder.c:StereoWidthState
pub(crate) struct StereoWidthState {
    pub xx: f32,
    pub xy: f32,
    pub yy: f32,
    pub smoothed_width: f32,
    pub max_follower: f32,
}
pub(crate) const PSEUDO_SNR_THRESHOLD: f32 = 316.23f32;
const MONO_VOICE_BANDWIDTH_THRESHOLDS: [i32; 8] = [9000, 700, 9000, 700, 13500, 1000, 14000, 2000];
const MONO_MUSIC_BANDWIDTH_THRESHOLDS: [i32; 8] = [9000, 700, 9000, 700, 11000, 1000, 12000, 2000];
const STEREO_VOICE_BANDWIDTH_THRESHOLDS: [i32; 8] =
    [9000, 700, 9000, 700, 13500, 1000, 14000, 2000];
const STEREO_MUSIC_BANDWIDTH_THRESHOLDS: [i32; 8] =
    [9000, 700, 9000, 700, 11000, 1000, 12000, 2000];
const STEREO_VOICE_THRESHOLD: i32 = 19000;
const STEREO_MUSIC_THRESHOLD: i32 = 17000;
const MODE_THRESHOLDS: [[i32; 2]; 2] = [[64000, 10000], [44000, 10000]];
const FEC_THRESHOLDS: [i32; 10] = [
    12000, 1000, 14000, 1000, 16000, 1000, 20000, 1000, 22000, 1000,
];

/// Grows `buf` to exactly `len` elements if it is shorter.
fn grow<T: Copy + Default>(buf: &mut Vec<T>, len: usize) {
    if buf.len() < len {
        buf.reserve_exact(len - buf.len());
        buf.resize(len, T::default());
    }
}

/// Sets the CELT bitrate unless upstream's `OPUS_SET_BITRATE` rejects it.
fn set_celt_bitrate(celt_enc: &mut OpusCustomEncoder, bitrate: i32) {
    // Upstream ignores the status of the request.
    let _ = Bitrate::try_from(bitrate).and_then(|bitrate| celt_enc.set_bitrate(bitrate));
}

impl Encoder {
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[inline]
    fn sync_celt_controls(&mut self) {
        self.celt_enc.lfe = i32::from(self.lfe);
        self.celt_enc.energy_mask_len = self.energy_masking_len;
        if self.energy_masking_len > 0 {
            self.celt_enc.energy_mask[..self.energy_masking_len]
                .copy_from_slice(&self.energy_masking[..self.energy_masking_len]);
        }
    }

    /// Creates an encoder for audio at `sample_rate`, tuned for `application`.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_init
    pub fn new(
        sample_rate: SampleRate,
        channels: Channels,
        application: Application,
    ) -> Result<Self, Error> {
        let fs: i32 = sample_rate.into();
        let arch = opus_select_arch();
        // Build silk encoder state
        let mut silk_enc = silk_encoder::default();
        let mut silk_mode = silk_EncControlStruct::default();
        let ret = silk_init_encoder_api(&mut silk_enc, arch, &mut silk_mode);
        if ret != 0 {
            return Err(Error::InternalError);
        }
        silk_mode.n_channels_api = channels as i32;
        silk_mode.n_channels_internal = channels as i32;
        silk_mode.api_sample_rate = fs;
        silk_mode.max_internal_sample_rate = 16000;
        silk_mode.min_internal_sample_rate = 8000;
        silk_mode.desired_internal_sample_rate = 16000;
        silk_mode.payload_size_ms = 20;
        silk_mode.bit_rate = 25000;
        silk_mode.packet_loss_percentage = 0;
        silk_mode.complexity = 9;
        silk_mode.use_in_band_fec = 0;
        silk_mode.use_dred = 0;
        silk_mode.use_dtx = 0;
        silk_mode.use_cbr = 0;
        silk_mode.reduced_dependency = 0;

        // Build CELT encoder state
        let mut celt_enc =
            OpusCustomEncoder::new(fs, channels as i32, arch).map_err(Error::from_code)?;
        celt_enc.signalling = 0;
        celt_enc.complexity = silk_mode.complexity;

        // Build analysis state
        let mut analysis = TonalityAnalysisState::default();
        analysis.init(fs);
        analysis.application = application as i32;

        let st = Self {
            silk_enc,
            celt_enc,
            silk_mode,
            application,
            channels,
            delay_compensation: fs / 250,
            force_channels: None,
            signal_type: None,
            user_bandwidth: None,
            max_bandwidth: Bandwidth::Fullband,
            user_forced_mode: None,
            voice_ratio: None,
            fs,
            use_vbr: true,
            vbr_constraint: true,
            variable_duration: None,
            bitrate_bps: 3000 + fs * channels as i32,
            user_bitrate_bps: Bitrate::Auto,
            lsb_depth: 24,
            encoder_buffer: if application != Application::RestrictedCelt
                && application != Application::RestrictedSilk
            {
                fs / 100
            } else {
                0
            },
            lfe: false,
            arch,
            use_dtx: false,
            fec_config: InbandFec::Disabled,
            analysis,
            stream_channels: channels,
            hybrid_stereo_width_q14: ((1) << 14) as i16,
            variable_hp_smth2_q15: ((silk_lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) as u32) << 8) as i32,
            prev_hb_gain: Q15ONE,
            hp_mem: [0.0; 4],
            mode: Mode::Hybrid,
            prev_mode: None,
            prev_channels: None,
            prev_framesize: 0,
            bandwidth: Bandwidth::Fullband,
            auto_bandwidth: None,
            silk_bw_switch: false,
            first: true,
            in_dtx: false,
            energy_masking: [0.0; 2 * 21],
            energy_masking_len: 0,
            width_mem: StereoWidthState {
                xx: 0.0,
                xy: 0.0,
                yy: 0.0,
                smoothed_width: 0.0,
                max_follower: 0.0,
            },
            delay_buffer: [0.0; 1920],
            detected_bandwidth: None,
            nb_no_activity_ms_q1: 0,
            peak_signal_energy: 0.0,
            nonfinal_frame: false,
            range_final: 0,
            #[cfg(feature = "dred")]
            dred_encoder: DREDEnc::new(),
            #[cfg(feature = "dred")]
            dred_duration: 0,
            #[cfg(feature = "dred")]
            dred_q0: 0,
            #[cfg(feature = "dred")]
            dred_d_q: 0,
            #[cfg(feature = "dred")]
            dred_qmax: 0,
            #[cfg(feature = "dred")]
            dred_target_chunks: 0,
            #[cfg(feature = "dred")]
            activity_mem: [0u8; DRED_MAX_FRAMES * 4],
            #[cfg(feature = "qext")]
            enable_qext: false,
            // C keeps these buffers on the stack. Each one grows to the largest frame or packet
            // coded, and the prefill always holds 2.5 ms.
            pcm_in: Vec::new(),
            pcm_buf: Vec::new(),
            tmp_prefill: vec![0.0; (fs / 400 * channels as i32) as usize],
            tmp_data: Vec::new(),
            rp: Repacketizer::default(),
            pad_rp: Repacketizer::default(),
        };
        #[cfg(feature = "dred")]
        let st = {
            let mut st = st;
            st.dred_encoder.init(fs, channels as i32);
            st
        };
        Ok(st)
    }

    /// Encodes a frame of interleaved `i16` samples into `output`, and returns the bytes written.
    ///
    /// The frame size is `pcm.len()` divided by the channel count, and must be a valid Opus frame
    /// size at the encoder's sample rate.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encode
    pub fn encode(&mut self, pcm: &[i16], output: &mut [u8]) -> Result<usize, Error> {
        let frame_size = self.channels.frame_size(pcm.len())?;
        let len = opus_encode(self, pcm, frame_size, output)?;
        Ok(len as usize)
    }

    /// Encodes a frame of interleaved `f32` samples into `output`, and returns the bytes written.
    ///
    /// The frame size is as for [`encode`](Self::encode). Samples are nominally in `[-1.0, 1.0]`,
    /// and the decoder clips louder ones.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encode_float
    pub fn encode_float(&mut self, pcm: &[f32], output: &mut [u8]) -> Result<usize, Error> {
        let frame_size = self.channels.frame_size(pcm.len())?;
        let len = opus_encode_float(self, pcm, frame_size, output)?;
        Ok(len as usize)
    }

    /// Encodes a frame of interleaved 24-bit samples in `i32` into `output`, and returns the bytes
    /// written.
    ///
    /// The frame size is as for [`encode`](Self::encode).
    ///
    /// Upstream C: src/opus_encoder.c:opus_encode24
    pub fn encode24(&mut self, pcm: &[i32], output: &mut [u8]) -> Result<usize, Error> {
        let frame_size = self.channels.frame_size(pcm.len())?;
        let len = opus_encode24(self, pcm, frame_size, output)?;
        Ok(len as usize)
    }

    // -- Type-safe CTL getters and setters --

    /// Sets the application the encoder tunes its mode choices for.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Application::RestrictedSilk`] and
    /// [`Application::RestrictedCelt`], on an encoder created with either, and for a change after
    /// the first frame.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_application(&mut self, app: Application) -> Result<(), Error> {
        if self.application == Application::RestrictedSilk
            || self.application == Application::RestrictedCelt
        {
            return Err(Error::BadArg);
        }
        if (app != Application::Voip
            && app != Application::Audio
            && app != Application::RestrictedLowDelay)
            || (!self.first && self.application != app)
        {
            return Err(Error::BadArg);
        }
        self.application = app;
        self.analysis.application = app as i32;
        Ok(())
    }

    /// Returns the application.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn application(&self) -> Application {
        self.application
    }

    /// Sets the target bitrate.
    ///
    /// Explicit rates are clamped to at least 500 b/s and at most 750 kb/s per channel.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        self.user_bitrate_bps = bitrate.clamp_rate(500, 750_000 * self.channels as u32);
    }

    /// Returns the bitrate the encoder targets, in bits per second.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn bitrate(&self) -> u32 {
        // Every bitrate setting gives a positive rate.
        user_bitrate_to_bitrate(self, self.prev_framesize, 1276) as u32
    }

    /// Sets the complexity, trading CPU time for quality.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        let complexity = i32::from(complexity.get());
        self.silk_mode.complexity = complexity;
        self.celt_enc.complexity = complexity;
    }

    /// Returns the complexity.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        Complexity::saturating_from(self.silk_mode.complexity)
    }

    /// Sets the signal type hint, or lets the encoder detect it with `None`.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        self.signal_type = signal;
    }

    /// Returns the signal type hint.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn signal(&self) -> Option<Signal> {
        self.signal_type
    }

    /// Sets the coded bandwidth, or lets the encoder choose with `None`.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_bandwidth(&mut self, bw: Option<Bandwidth>) {
        self.user_bandwidth = bw;
        self.silk_mode.max_internal_sample_rate = match bw {
            Some(Bandwidth::Narrowband) => 8000,
            Some(Bandwidth::Mediumband) => 12000,
            _ => 16000,
        };
    }

    /// Upstream C: src/opus_encoder.c:OPUS_SET_LFE_REQUEST
    pub(crate) fn set_lfe(&mut self, lfe: Lfe) {
        self.lfe = lfe == Lfe::Enabled;
        self.sync_celt_controls();
    }

    /// Upstream C: src/opus_encoder.c:OPUS_SET_ENERGY_MASK_REQUEST
    pub(crate) fn set_energy_mask(&mut self, mask: Option<&[f32]>) -> Result<(), Error> {
        if let Some(mask) = mask {
            let expected = self.channels as usize * 21;
            if mask.len() != expected {
                return Err(Error::BadArg);
            }
            self.energy_masking.fill(0.0);
            self.energy_masking[..expected].copy_from_slice(mask);
            self.energy_masking_len = expected;
        } else {
            self.energy_masking.fill(0.0);
            self.energy_masking_len = 0;
        }
        self.sync_celt_controls();
        Ok(())
    }

    /// Returns the bandwidth of the last frame, or fullband before the first frame.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn bandwidth(&self) -> Bandwidth {
        self.bandwidth
    }

    /// Sets the widest bandwidth the encoder may choose.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_max_bandwidth(&mut self, bw: Bandwidth) {
        self.max_bandwidth = bw;
        match bw {
            Bandwidth::Narrowband => self.silk_mode.max_internal_sample_rate = 8000,
            Bandwidth::Mediumband => self.silk_mode.max_internal_sample_rate = 12000,
            _ => self.silk_mode.max_internal_sample_rate = 16000,
        }
    }

    /// Returns the widest bandwidth the encoder may choose.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.max_bandwidth
    }

    /// Sets the bitrate control mode.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        let (use_vbr, vbr_constraint) = match rate_control {
            RateControl::Cbr => (false, self.vbr_constraint),
            RateControl::Vbr => (true, false),
            RateControl::ConstrainedVbr => (true, true),
        };
        self.use_vbr = use_vbr;
        self.silk_mode.use_cbr = i32::from(!use_vbr);
        self.vbr_constraint = vbr_constraint;
    }

    /// Returns the bitrate control mode.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn rate_control(&self) -> RateControl {
        if !self.use_vbr {
            RateControl::Cbr
        } else if !self.vbr_constraint {
            RateControl::Vbr
        } else {
            RateControl::ConstrainedVbr
        }
    }

    /// Forces mono or stereo coding, or lets the encoder choose with `None`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Channels::Stereo`] on a mono encoder.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        if channels == Some(Channels::Stereo) && self.channels == Channels::Mono {
            return Err(Error::BadArg);
        }
        self.force_channels = channels;
        Ok(())
    }

    /// Returns the forced channel count, or `None` if the encoder chooses.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn force_channels(&self) -> Option<Channels> {
        self.force_channels
    }

    /// Sets in-band forward error correction.
    ///
    /// SILK frames carry FEC data only while the expected packet loss is above zero.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        self.fec_config = fec;
        self.silk_mode.use_in_band_fec = i32::from(fec != InbandFec::Disabled);
    }

    /// Returns the in-band FEC setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn inband_fec(&self) -> InbandFec {
        self.fec_config
    }

    /// Sets the expected packet loss percentage.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_packet_loss(&mut self, loss: PacketLoss) {
        let pct = i32::from(loss.get());
        self.silk_mode.packet_loss_percentage = pct;
        self.celt_enc.loss_rate = pct;
    }

    /// Returns the expected packet loss percentage.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn packet_loss(&self) -> PacketLoss {
        PacketLoss::saturating_from(self.silk_mode.packet_loss_percentage)
    }

    /// Sets discontinuous transmission.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_dtx(&mut self, dtx: Dtx) {
        self.use_dtx = dtx == Dtx::Enabled;
    }

    /// Returns the discontinuous transmission setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn dtx(&self) -> Dtx {
        if self.use_dtx {
            Dtx::Enabled
        } else {
            Dtx::Disabled
        }
    }

    /// Sets the bit depth of the input signal.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        self.lsb_depth = i32::from(depth.get());
    }

    /// Returns the bit depth of the input signal.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn lsb_depth(&self) -> LsbDepth {
        LsbDepth::saturating_from(self.lsb_depth)
    }

    /// Sets the duration of each coded frame, or follows the input with `None`.
    ///
    /// The default `None` suits most callers. With a duration set, [`encode`](Self::encode) codes
    /// that much from the start of its input, and the input must be at least as long.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_frame_duration(&mut self, duration: Option<FrameDuration>) {
        self.variable_duration = duration;
    }

    /// Returns the frame duration setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn frame_duration(&self) -> Option<FrameDuration> {
        self.variable_duration
    }

    /// Sets whether frames may depend on earlier frames.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_prediction(&mut self, prediction: Prediction) {
        self.silk_mode.reduced_dependency = i32::from(prediction);
    }

    /// Returns the inter-frame prediction setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn prediction(&self) -> Prediction {
        if self.silk_mode.reduced_dependency != 0 {
            Prediction::Disabled
        } else {
            Prediction::Enabled
        }
    }

    /// Sets whether intensity stereo may invert the phase of a channel.
    ///
    /// An encoder created with [`Application::RestrictedSilk`] ignores the setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        if self.application != Application::RestrictedSilk {
            self.celt_enc.disable_inv = i32::from(phase_inversion);
        }
    }

    /// Returns the phase inversion setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        if self.application != Application::RestrictedSilk && self.celt_enc.disable_inv != 0 {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        }
    }

    /// Sets whether packets use the quality extension (Opus HD).
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        self.enable_qext = qext == Qext::Enabled;
    }

    /// Returns the quality extension setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "qext")]
    #[must_use]
    pub fn qext(&self) -> Qext {
        if self.enable_qext {
            Qext::Enabled
        } else {
            Qext::Disabled
        }
    }

    /// Forces the coding mode of every frame, or lets the encoder choose with `None`.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub(crate) fn set_force_mode(&mut self, mode: Option<Mode>) {
        self.user_forced_mode = mode;
    }

    /// Returns the channel count of the input.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn channels(&self) -> Channels {
        self.channels
    }

    /// Returns the sample rate of the input.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        // `new` takes a `SampleRate`, so the fallback is never used.
        SampleRate::try_from(self.fs).unwrap_or(SampleRate::Hz48000)
    }

    /// Returns the samples per channel the encoder delays its input by.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn lookahead(&self) -> usize {
        let mut la = self.fs / 400;
        if self.application != Application::RestrictedLowDelay
            && self.application != Application::RestrictedCelt
        {
            la += self.delay_compensation;
        }
        la as usize
    }

    /// Returns the range coder state after the last packet.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.range_final
    }

    /// Returns whether DTX reduced the last frame to comfort noise or dropped it.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn in_dtx(&self) -> bool {
        if self.silk_mode.use_dtx != 0
            && (self.prev_mode == Some(Mode::SilkOnly) || self.prev_mode == Some(Mode::Hybrid))
        {
            let silk_enc = &self.silk_enc;
            if silk_enc.state_fxx[0].s_cmn.no_speech_counter < NB_SPEECH_FRAMES_BEFORE_DTX {
                return false;
            }
            if self.silk_mode.n_channels_internal == 2
                && silk_enc.prev_decode_only_middle == 0
                && silk_enc.state_fxx[1].s_cmn.no_speech_counter < NB_SPEECH_FRAMES_BEFORE_DTX
            {
                return false;
            }
            true
        } else if self.use_dtx {
            self.in_dtx
        } else {
            false
        }
    }

    /// Sets how many 10 ms frames of DRED redundancy each packet carries, or none with 0.
    ///
    /// Packets carry it only while a model is loaded and the expected packet loss is above zero.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "dred")]
    pub fn set_dred_duration(&mut self, duration: DredDuration) {
        let value = i32::from(duration.get());
        self.dred_duration = value;
        self.silk_mode.use_dred = if value != 0 { 1 } else { 0 };
    }

    /// Returns the DRED duration.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "dred")]
    #[must_use]
    pub fn dred_duration(&self) -> DredDuration {
        DredDuration::saturating_from(self.dred_duration)
    }

    /// Loads the built-in DRED model, replacing any loaded from a blob.
    ///
    /// [`Encoder::new`] already loads it.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(all(feature = "dred", feature = "builtin-weights"))]
    pub fn load_dnn_weights(&mut self) -> Result<(), Error> {
        if !self.dred_encoder.load_builtin() {
            return Err(Error::InternalError);
        }
        Ok(())
    }

    /// Loads the DRED model from a weight blob in the upstream "DNNw" format.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `data` is not a weight blob or holds no DRED model.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "dred")]
    pub fn set_dnn_blob(&mut self, data: &[u8]) -> Result<(), Error> {
        let arrays = parse_weights(data).ok_or(Error::BadArg)?;
        self.load_dnn_from_arrays(&arrays)
    }

    #[cfg(feature = "dred")]
    fn load_dnn_from_arrays(&mut self, arrays: &[WeightArray]) -> Result<(), Error> {
        if !self.dred_encoder.load_model(arrays) {
            return Err(Error::BadArg);
        }
        Ok(())
    }

    /// Clears the state carried between frames and the DRED duration, keeping the other settings.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn reset(&mut self) {
        let mut dummy = silk_EncControlStruct::default();
        self.analysis.reset();
        // Zero from stream_channels to end of struct (matches C OPUS_RESET_STATE)
        self.hybrid_stereo_width_q14 = 0;
        self.variable_hp_smth2_q15 = 0;
        self.prev_hb_gain = 0.0;
        self.hp_mem = [0.0; 4];
        self.prev_mode = None;
        self.prev_channels = None;
        self.prev_framesize = 0;
        self.auto_bandwidth = None;
        self.silk_bw_switch = false;
        self.first = false;
        self.in_dtx = false;
        self.energy_masking = [0.0; 2 * 21];
        self.energy_masking_len = 0;
        self.width_mem = StereoWidthState {
            xx: 0.0,
            xy: 0.0,
            yy: 0.0,
            smoothed_width: 0.0,
            max_follower: 0.0,
        };
        self.delay_buffer = [0.0; 1920];
        self.detected_bandwidth = None;
        self.nb_no_activity_ms_q1 = 0;
        self.peak_signal_energy = 0.0;
        // Upstream clears the DRED settings too, but not `silk_mode.use_dred`.
        #[cfg(feature = "dred")]
        {
            self.dred_duration = 0;
            self.dred_q0 = 0;
            self.dred_d_q = 0;
            self.dred_qmax = 0;
            self.dred_target_chunks = 0;
            self.activity_mem.fill(0);
        }
        self.nonfinal_frame = false;
        self.range_final = 0;

        self.celt_enc.reset();
        self.sync_celt_controls();
        silk_init_encoder_api(&mut self.silk_enc, self.arch, &mut dummy);
        self.stream_channels = self.channels;
        self.hybrid_stereo_width_q14 = ((1) << 14) as i16;
        self.prev_hb_gain = Q15ONE;
        self.first = true;
        self.mode = Mode::Hybrid;
        self.bandwidth = Bandwidth::Fullband;
        self.variable_hp_smth2_q15 = ((silk_lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) as u32) << 8) as i32;
        #[cfg(feature = "dred")]
        self.dred_encoder.reset();
    }
}
/// Upstream C: src/opus_encoder.c:gen_toc
fn gen_toc(mode: Mode, mut framerate: i32, bandwidth: Bandwidth, channels: Channels) -> u8 {
    let mut period: i32 = 0;
    let mut toc: u8;
    while framerate < 400 {
        framerate <<= 1;
        period += 1;
    }
    if mode == Mode::SilkOnly {
        toc = ((bandwidth as i32 - Bandwidth::Narrowband as i32) << 5) as u8;
        toc = (i32::from(toc) | (period - 2) << 3) as u8;
    } else if mode == Mode::CeltOnly {
        let mut tmp: i32 = bandwidth as i32 - Bandwidth::Mediumband as i32;
        if tmp < 0 {
            tmp = 0;
        }
        toc = 0x80;
        toc = (i32::from(toc) | tmp << 5) as u8;
        toc = (i32::from(toc) | period << 3) as u8;
    } else {
        toc = 0x60;
        toc = (i32::from(toc) | (bandwidth as i32 - Bandwidth::Superwideband as i32) << 4) as u8;
        toc = (i32::from(toc) | (period - 2) << 3) as u8;
    }
    toc = (i32::from(toc) | i32::from(channels == Channels::Stereo) << 2) as u8;
    toc
}
/// Upstream C: src/opus_encoder.c:silk_biquad_res
fn silk_biquad_float(
    in_0: &[f32],
    b_q28: &[i32],
    a_q28: &[i32],
    s: &mut [f32],
    out: &mut [f32],
    len: i32,
    stride: i32,
) {
    let mut k: i32;
    let mut vout: f32;
    let mut inval: f32;
    let mut a: [f32; 2] = [0.; 2];
    let mut b: [f32; 3] = [0.; 3];
    a[0_usize] = a_q28[0] as f32 * (1.0f32 / ((1) << 28) as f32);
    a[1_usize] = a_q28[1] as f32 * (1.0f32 / ((1) << 28) as f32);
    b[0_usize] = b_q28[0] as f32 * (1.0f32 / ((1) << 28) as f32);
    b[1_usize] = b_q28[1] as f32 * (1.0f32 / ((1) << 28) as f32);
    b[2_usize] = b_q28[2] as f32 * (1.0f32 / ((1) << 28) as f32);
    k = 0;
    while k < len {
        inval = in_0[(k * stride) as usize];
        vout = s[0] + b[0_usize] * inval;
        s[0] = s[1] - vout * a[0_usize] + b[1_usize] * inval;
        s[1] = -vout * a[1_usize] + b[2_usize] * inval + VERY_SMALL;
        out[(k * stride) as usize] = vout;
        k += 1;
    }
}
/// Upstream C: src/opus_encoder.c:hp_cutoff
pub fn hp_cutoff(
    in_0: &[f32],
    cutoff_hz: i32,
    out: &mut [f32],
    hp_mem: &mut [f32],
    len: i32,
    channels: i32,
    fs: i32,
    _arch: Arch,
) {
    let mut b_q28: [i32; 3] = [0; 3];
    let mut a_q28: [i32; 2] = [0; 2];
    #[allow(clippy::approx_constant, reason = "C writes pi as 3.14159")]
    let pi_approx = 3.14159f64;
    let fc_q19: i32 =
        i32::from((1.5f64 * pi_approx / 1000_f64 * f64::from((1) << 19) + 0.5f64) as i32 as i16)
            * i32::from(cutoff_hz as i16)
            / (fs / 1000);
    let r_q28: i32 = (1.0f64 * f64::from((1) << 28) + 0.5f64) as i32
        - (0.92f64 * f64::from((1) << 9) + 0.5f64) as i32 * fc_q19;
    b_q28[0_usize] = r_q28;
    b_q28[1_usize] = ((-r_q28 as u32) << 1) as i32;
    b_q28[2_usize] = r_q28;
    let r_q22: i32 = r_q28 >> 6;
    a_q28[0_usize] = ((i64::from(r_q22)
        * i64::from(
            ((i64::from(fc_q19) * i64::from(fc_q19)) >> 16) as i32
                - (2.0f64 * f64::from((1) << 22) + 0.5f64) as i32,
        ))
        >> 16) as i32;
    a_q28[1_usize] = ((i64::from(r_q22) * i64::from(r_q22)) >> 16) as i32;
    silk_biquad_float(in_0, &b_q28, &a_q28, hp_mem, out, len, channels);
    if channels == 2 {
        silk_biquad_float(
            &in_0[1..],
            &b_q28,
            &a_q28,
            &mut hp_mem[2..],
            &mut out[1..],
            len,
            channels,
        );
    }
}
/// Upstream C: src/opus_encoder.c:dc_reject
pub fn dc_reject(
    in_0: &[f32],
    cutoff_hz: i32,
    out: &mut [f32],
    hp_mem: &mut [f32],
    len: i32,
    channels: i32,
    fs: i32,
) {
    let coef: f32 = 6.3f32 * cutoff_hz as f32 / fs as f32;
    let coef2: f32 = 1_f32 - coef;
    if channels == 2 {
        let mut m0: f32;
        let mut m2: f32;
        m0 = hp_mem[0];
        m2 = hp_mem[2];
        let (in_0, _) = in_0[..2 * len as usize].as_chunks::<2>();
        let (out, _) = out[..2 * len as usize].as_chunks_mut::<2>();
        for (out, &[x0, x1]) in out.iter_mut().zip(in_0) {
            *out = [x0 - m0, x1 - m2];
            m0 = coef * x0 + VERY_SMALL + coef2 * m0;
            m2 = coef * x1 + VERY_SMALL + coef2 * m2;
        }
        hp_mem[0] = m0;
        hp_mem[2] = m2;
    } else {
        let mut m0_0: f32 = hp_mem[0];
        for (out, &x) in out[..len as usize].iter_mut().zip(&in_0[..len as usize]) {
            *out = x - m0_0;
            m0_0 = coef * x + VERY_SMALL + coef2 * m0_0;
        }
        hp_mem[0] = m0_0;
    };
}
/// Upstream C: src/opus_encoder.c:stereo_fade
fn stereo_fade(
    buf: &mut [f32],
    mut g1: f32,
    mut g2: f32,
    overlap48: i32,
    frame_size: i32,
    channels: i32,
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
        let mut diff: f32 =
            0.5f32 * (buf[(i * channels) as usize] - buf[(i * channels + 1) as usize]);
        diff *= g;
        buf[(i * channels) as usize] -= diff;
        buf[(i * channels + 1) as usize] += diff;
        i += 1;
    }
    while i < frame_size {
        let mut diff_0: f32 =
            0.5f32 * (buf[(i * channels) as usize] - buf[(i * channels + 1) as usize]);
        diff_0 *= g2;
        buf[(i * channels) as usize] -= diff_0;
        buf[(i * channels + 1) as usize] += diff_0;
        i += 1;
    }
}
/// Upstream C: src/opus_encoder.c:gain_fade
fn gain_fade(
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
    let mut c: i32;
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
    c = 0;
    loop {
        i = overlap;
        while i < frame_size {
            buf[(i * channels + c) as usize] *= g2;
            i += 1;
        }
        c += 1;
        if c >= channels {
            break;
        }
    }
}

/// Upstream C: celt/celt.h:bits_to_bitrate
#[inline]
#[must_use]
pub(crate) fn bits_to_bitrate(bits: i32, fs: i32, frame_size: i32) -> i32 {
    bits * (6 * fs / frame_size) / 6
}

/// Upstream C: celt/celt.h:bitrate_to_bits
#[inline]
#[must_use]
pub(crate) fn bitrate_to_bits(bitrate: i32, fs: i32, frame_size: i32) -> i32 {
    bitrate * 6 / (6 * fs / frame_size)
}

/// Upstream C: src/opus_encoder.c:user_bitrate_to_bitrate
fn user_bitrate_to_bitrate(st: &Encoder, mut frame_size: i32, max_data_bytes: i32) -> i32 {
    if frame_size == 0 {
        frame_size = st.fs / 400;
    }
    let max_bitrate = bits_to_bitrate(max_data_bytes * 8, st.fs, frame_size);
    let user_bitrate = match st.user_bitrate_bps {
        Bitrate::Auto => 60 * st.fs / frame_size + st.fs * st.channels as i32,
        Bitrate::Max => 1_500_000,
        bitrate @ Bitrate::BitsPerSecond(_) => i32::from(bitrate),
    };
    user_bitrate.min(max_bitrate)
}

/// Upstream C: src/opus_encoder.c:frame_size_select
pub(crate) fn frame_size_select(
    application: Application,
    frame_size: i32,
    variable_duration: Option<FrameDuration>,
    fs: i32,
) -> Result<i32, Error> {
    if frame_size < fs / 400 {
        return Err(Error::BadArg);
    }
    let new_size = match variable_duration {
        None => frame_size,
        Some(duration) => {
            let steps = duration as i32 - FrameDuration::Ms2_5 as i32;
            match duration {
                FrameDuration::Ms2_5
                | FrameDuration::Ms5
                | FrameDuration::Ms10
                | FrameDuration::Ms20
                | FrameDuration::Ms40 => (fs / 400) << steps,
                FrameDuration::Ms60
                | FrameDuration::Ms80
                | FrameDuration::Ms100
                | FrameDuration::Ms120 => (steps - 2) * fs / 50,
            }
        }
    };
    if new_size > frame_size {
        return Err(Error::BadArg);
    }
    // A size above `fs` is never valid and would overflow the checks below.
    if new_size > fs {
        return Err(Error::BadArg);
    }
    if 400 * new_size != fs
        && 200 * new_size != fs
        && 100 * new_size != fs
        && 50 * new_size != fs
        && 25 * new_size != fs
        && 50 * new_size != 3 * fs
        && 50 * new_size != 4 * fs
        && 50 * new_size != 5 * fs
        && 50 * new_size != 6 * fs
    {
        return Err(Error::BadArg);
    }
    if application == Application::RestrictedSilk && new_size < fs / 100 {
        return Err(Error::BadArg);
    }
    Ok(new_size)
}

/// Upstream C: src/opus_encoder.c:compute_stereo_width
#[inline(never)]
pub(crate) fn compute_stereo_width(
    pcm: &[f32],
    frame_size: i32,
    fs: i32,
    mem: &mut StereoWidthState,
) -> f32 {
    let mut xx: f32;
    let mut xy: f32;
    let mut yy: f32;
    let sqrt_xx: f32;
    let sqrt_yy: f32;
    let qrrt_xx: f32;
    let qrrt_yy: f32;
    let frame_rate: i32 = fs / frame_size;
    let short_alpha: f32 = 25_f32 * 1.0f32 / (if 50 > frame_rate { 50 } else { frame_rate }) as f32;
    yy = 0 as f32;
    xy = yy;
    xx = xy;
    let mut i: i32 = 0;
    while i < frame_size - 3 {
        let mut x: f32 = pcm[(2 * i) as usize];
        let mut y: f32 = pcm[(2 * i + 1) as usize];
        let mut pxx: f32 = x * x;
        let mut pxy: f32 = x * y;
        let mut pyy: f32 = y * y;
        x = pcm[(2 * i + 2) as usize];
        y = pcm[(2 * i + 3) as usize];
        pxx += x * x;
        pxy += x * y;
        pyy += y * y;
        x = pcm[(2 * i + 4) as usize];
        y = pcm[(2 * i + 5) as usize];
        pxx += x * x;
        pxy += x * y;
        pyy += y * y;
        x = pcm[(2 * i + 6) as usize];
        y = pcm[(2 * i + 7) as usize];
        pxx += x * x;
        pxy += x * y;
        pyy += y * y;
        xx += pxx;
        xy += pxy;
        yy += pyy;
        i += 4;
    }
    if xx >= 1e9f32 || xx.is_nan() || yy >= 1e9f32 || yy.is_nan() {
        yy = 0 as f32;
        xx = yy;
        xy = xx;
    }
    mem.xx += short_alpha * (xx - mem.xx);
    // Rewritten to avoid overflows on abrupt sign change.
    mem.xy = (Q15ONE - short_alpha) * mem.xy + short_alpha * xy;
    mem.yy += short_alpha * (yy - mem.yy);
    mem.xx = if 0 as f32 > mem.xx { 0 as f32 } else { mem.xx };
    mem.xy = if 0 as f32 > mem.xy { 0 as f32 } else { mem.xy };
    mem.yy = if 0 as f32 > mem.yy { 0 as f32 } else { mem.yy };
    if (if mem.xx > mem.yy { mem.xx } else { mem.yy }) > 8e-4f32 {
        sqrt_xx = celt_sqrt(mem.xx);
        sqrt_yy = celt_sqrt(mem.yy);
        qrrt_xx = celt_sqrt(sqrt_xx);
        qrrt_yy = celt_sqrt(sqrt_yy);
        mem.xy = if mem.xy < sqrt_xx * sqrt_yy {
            mem.xy
        } else {
            sqrt_xx * sqrt_yy
        };
        let corr: f32 = mem.xy / (1e-15f32 + sqrt_xx * sqrt_yy);
        let ldiff: f32 = 1.0f32 * (qrrt_xx - qrrt_yy).abs() / (EPSILON + qrrt_xx + qrrt_yy);
        let width: f32 = celt_sqrt(1.0f32 - corr * corr).min(Q15ONE) * ldiff;
        mem.smoothed_width += (width - mem.smoothed_width) / frame_rate as f32;
        mem.max_follower = if mem.max_follower - 0.02f32 / frame_rate as f32 > mem.smoothed_width {
            mem.max_follower - 0.02f32 / frame_rate as f32
        } else {
            mem.smoothed_width
        };
    }
    if 1.0f32 < 20_f32 * mem.max_follower {
        1.0f32
    } else {
        20_f32 * mem.max_follower
    }
}
/// Upstream C: src/opus_encoder.c:decide_fec
#[inline(never)]
fn decide_fec(
    use_in_band_fec: i32,
    packet_loss_perc: i32,
    last_fec: i32,
    mode: Mode,
    bandwidth: &mut Bandwidth,
    rate: i32,
) -> i32 {
    if use_in_band_fec == 0 || packet_loss_perc == 0 || mode == Mode::CeltOnly {
        return 0;
    }
    let orig_bandwidth = *bandwidth;
    loop {
        let hysteresis: i32 =
            FEC_THRESHOLDS[(2 * (*bandwidth as i32 - Bandwidth::Narrowband as i32) + 1) as usize];
        let mut lbrr_rate_thres_bps: i32 =
            FEC_THRESHOLDS[(2 * (*bandwidth as i32 - Bandwidth::Narrowband as i32)) as usize];
        if last_fec == 1 {
            lbrr_rate_thres_bps -= hysteresis;
        }
        if last_fec == 0 {
            lbrr_rate_thres_bps += hysteresis;
        }
        lbrr_rate_thres_bps = ((i64::from(
            lbrr_rate_thres_bps
                * (125
                    - (if packet_loss_perc < 25 {
                        packet_loss_perc
                    } else {
                        25
                    })),
        ) * i64::from(
            (0.01f64 * f64::from((1) << 16) + 0.5f64) as i32 as i16,
        )) >> 16) as i32;
        if rate > lbrr_rate_thres_bps {
            return 1;
        } else if packet_loss_perc <= 5 {
            return 0;
        } else if let Some(narrower_bandwidth) = bandwidth.narrow() {
            *bandwidth = narrower_bandwidth;
        } else {
            break;
        }
    }
    *bandwidth = orig_bandwidth;
    0
}
/// Upstream C: src/opus_encoder.c:compute_silk_rate_for_hybrid
fn compute_silk_rate_for_hybrid(
    mut rate: i32,
    bandwidth: Bandwidth,
    frame20ms: i32,
    vbr: i32,
    fec: i32,
    channels: i32,
) -> i32 {
    let mut i: i32;

    let mut silk_rate: i32;
    const RATE_TABLE: [[i32; 5]; 7] = [
        [0, 0, 0, 0, 0],
        [12000, 10000, 10000, 11000, 11000],
        [16000, 13500, 13500, 15000, 15000],
        [20000, 16000, 16000, 18000, 18000],
        [24000, 18000, 18000, 21000, 21000],
        [32000, 22000, 22000, 28000, 28000],
        [64000, 38000, 38000, 50000, 50000],
    ];
    rate /= channels;
    let entry: i32 = 1 + frame20ms + 2 * fec;
    let n: i32 =
        (size_of::<[[i32; 5]; 7]>() as u64).wrapping_div(size_of::<[i32; 5]>() as u64) as i32;
    i = 1;
    while i < n {
        if RATE_TABLE[i as usize][0_usize] > rate {
            break;
        }
        i += 1;
    }
    if i == n {
        silk_rate = RATE_TABLE[(i - 1) as usize][entry as usize]
            + (rate - RATE_TABLE[(i - 1) as usize][0_usize]) / 2;
    } else {
        let lo: i32 = RATE_TABLE[(i - 1) as usize][entry as usize];
        let hi: i32 = RATE_TABLE[i as usize][entry as usize];
        let x0: i32 = RATE_TABLE[(i - 1) as usize][0_usize];
        let x1: i32 = RATE_TABLE[i as usize][0_usize];
        silk_rate = (lo * (x1 - rate) + hi * (rate - x0)) / (x1 - x0);
    }
    if vbr == 0 {
        silk_rate += 100;
    }
    if bandwidth == Bandwidth::Superwideband {
        silk_rate += 300;
    }
    silk_rate *= channels;
    if channels == 2 && rate >= 12000 {
        silk_rate -= 1000;
    }
    silk_rate
}
/// Upstream C: src/opus_encoder.c:compute_equiv_rate
#[inline(never)]
fn compute_equiv_rate(
    bitrate: i32,
    channels: i32,
    frame_rate: i32,
    vbr: i32,
    mode: Option<Mode>,
    complexity: i32,
    loss: i32,
) -> i32 {
    let mut equiv: i32 = bitrate;
    if frame_rate > 50 {
        equiv -= (40 * channels + 20) * (frame_rate - 50);
    }
    if vbr == 0 {
        equiv -= equiv / 12;
    }
    equiv = equiv * (90 + complexity) / 100;
    match mode {
        Some(Mode::SilkOnly | Mode::Hybrid) => {
            if complexity < 2 {
                equiv = equiv * 4 / 5;
            }
            equiv -= equiv * loss / (6 * loss + 10);
        }
        Some(Mode::CeltOnly) => {
            if complexity < 5 {
                equiv = equiv * 9 / 10;
            }
        }
        None => {
            equiv -= equiv * loss / (12 * loss + 20);
        }
    }
    equiv
}
/// Upstream C: src/analysis.c:is_digital_silence
#[must_use]
pub(crate) fn is_digital_silence(
    pcm: &[f32],
    frame_size: i32,
    channels: i32,
    lsb_depth: i32,
) -> i32 {
    let sample_max = celt_maxabs16(&pcm[..(frame_size * channels) as usize]);
    i32::from(sample_max <= 1_f32 / ((1) << lsb_depth) as f32)
}
/// Upstream C: src/opus_encoder.c:compute_frame_energy
#[inline(never)]
fn compute_frame_energy(pcm: &[f32], frame_size: i32, channels: i32, _arch: Arch) -> f32 {
    let len = (frame_size * channels) as usize;
    let s = &pcm[..len];
    celt_inner_prod(s, s, len, _arch) / len as f32
}
/// Upstream C: src/opus_encoder.c:decide_dtx_mode
fn decide_dtx_mode(
    activity: i32,
    nb_no_activity_ms_q1: &mut i32,
    frame_size_ms_q1: i32,
    in_dtx: &mut bool,
) -> i32 {
    let mut dtx_drop = 0;
    if activity == 0 {
        *nb_no_activity_ms_q1 += frame_size_ms_q1;
        if *nb_no_activity_ms_q1 > NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2 {
            if *nb_no_activity_ms_q1 <= (NB_SPEECH_FRAMES_BEFORE_DTX + MAX_CONSECUTIVE_DTX) * 20 * 2
            {
                dtx_drop = 1;
            } else {
                *nb_no_activity_ms_q1 = NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2;
            }
        }
    } else {
        *nb_no_activity_ms_q1 = 0;
    }
    // `in_dtx` is also set on frames sent during DTX, since the next inactive frame would be dropped.
    *in_dtx = *nb_no_activity_ms_q1 >= NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2;
    dtx_drop
}
/// Upstream C: src/opus_encoder.c:dred_bits_table
#[cfg(feature = "dred")]
const DRED_BITS_TABLE: [f32; 16] = [
    73.2, 68.1, 62.5, 57.0, 51.5, 45.7, 39.9, 32.4, 26.4, 20.4, 16.3, 13.0, 9.3, 8.2, 7.2, 6.4,
];

/// Upstream C: src/opus_encoder.c:estimate_dred_bitrate
#[cfg(feature = "dred")]
fn estimate_dred_bitrate(
    q0: i32,
    dq: i32,
    qmax: i32,
    duration: i32,
    target_bits: i32,
    target_chunks: &mut i32,
) -> i32 {
    use crate::dnn::dred::{
        coding::compute_quantizer,
        config::{DRED_EXPERIMENTAL_BYTES, DRED_NUM_REDUNDANCY_FRAMES},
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

/// Upstream C: src/opus_encoder.c:compute_dred_bitrate
#[cfg(feature = "dred")]
fn compute_dred_bitrate(st: &mut Encoder, bitrate_bps: i32, frame_size: i32) -> i32 {
    use crate::silk::macros::EC_CLZ0;

    let bitrate_offset: i32;
    let mut dred_frac: f32;

    if st.silk_mode.use_in_band_fec != 0 {
        dred_frac = (0.7f32).min(3.0 * st.silk_mode.packet_loss_percentage as f32 / 100.0);
        bitrate_offset = 20000;
    } else {
        if st.silk_mode.packet_loss_percentage > 5 {
            dred_frac = (0.8f32).min(0.55 + st.silk_mode.packet_loss_percentage as f32 / 100.0);
        } else {
            dred_frac = 12.0 * st.silk_mode.packet_loss_percentage as f32 / 100.0;
        }
        bitrate_offset = 12000;
    }
    // Account for the fact that longer packets require less redundancy.
    dred_frac =
        dred_frac / (dred_frac + (1.0 - dred_frac) * (frame_size as f32 * 50.0) / st.fs as f32);
    // Approximate fit based on a few experiments.
    let q0 = 15.min(4.max(
        51 - 3 * (EC_CLZ0 - (1.max(bitrate_bps - bitrate_offset) as u32).leading_zeros() as i32),
    ));
    let dq = if bitrate_bps - bitrate_offset > 36000 {
        3
    } else {
        5
    };
    let qmax = 15;
    let target_dred_bitrate = 0.max((dred_frac * (bitrate_bps - bitrate_offset) as f32) as i32);
    let mut target_chunks: i32 = 0;
    let max_dred_bits: i32;
    if st.dred_duration > 0 {
        let target_bits = bitrate_to_bits(target_dred_bitrate, st.fs, frame_size);
        max_dred_bits = estimate_dred_bitrate(
            q0,
            dq,
            qmax,
            st.dred_duration,
            target_bits,
            &mut target_chunks,
        );
    } else {
        max_dred_bits = 0;
        target_chunks = 0;
    }
    let mut dred_bitrate =
        target_dred_bitrate.min(bits_to_bitrate(max_dred_bits, st.fs, frame_size));
    // If we can't afford enough bits, don't bother with DRED at all.
    if target_chunks < 2 {
        dred_bitrate = 0;
    }
    st.dred_q0 = q0;
    st.dred_d_q = dq;
    st.dred_qmax = qmax;
    st.dred_target_chunks = target_chunks;
    dred_bitrate
}

/// Upstream C: src/opus_encoder.c:compute_redundancy_bytes
fn compute_redundancy_bytes(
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

/// Cold path: produce a minimal packet when bitrate is too low to encode.
/// Upstream C: src/opus_encoder.c:opus_encode_native
#[cold]
#[inline(never)]
fn encode_low_bitrate_frame(
    st: &mut Encoder,
    data: &mut [u8],
    max_data_bytes: i32,
    mut frame_rate: i32,
    out_data_bytes: i32,
) -> Result<i32, Error> {
    // Upstream also maps a mode and bandwidth of 0 here. Neither typed field can hold 0.
    let mut tocmode = st.mode;
    let mut bw = st.bandwidth;
    let mut packet_code: i32 = 0;
    let mut num_multiframes: i32 = 0;
    if frame_rate > 100 {
        tocmode = Mode::CeltOnly;
    }
    if frame_rate == 25 && tocmode != Mode::SilkOnly {
        frame_rate = 50;
        packet_code = 1;
    }
    if frame_rate <= 16 {
        if out_data_bytes == 1 || tocmode == Mode::SilkOnly && frame_rate != 10 {
            tocmode = Mode::SilkOnly;
            packet_code = i32::from(frame_rate <= 12);
            frame_rate = if frame_rate == 12 { 25 } else { 16 };
        } else {
            num_multiframes = 50 / frame_rate;
            frame_rate = 50;
            packet_code = 3;
        }
    }
    if tocmode == Mode::SilkOnly && bw as i32 > Bandwidth::Wideband as i32 {
        bw = Bandwidth::Wideband;
    } else if tocmode == Mode::CeltOnly && bw == Bandwidth::Mediumband {
        bw = Bandwidth::Narrowband;
    } else if tocmode == Mode::Hybrid && bw as i32 <= Bandwidth::Superwideband as i32 {
        bw = Bandwidth::Superwideband;
    }
    data[0] = gen_toc(tocmode, frame_rate, bw, st.stream_channels);
    data[0] = (i32::from(data[0]) | packet_code) as u8;
    let mut ret = if packet_code <= 1 { 1 } else { 2 };
    let max_data_bytes = if max_data_bytes > ret {
        max_data_bytes
    } else {
        ret
    };
    if packet_code == 3 {
        data[1] = num_multiframes as u8;
    }
    if !st.use_vbr {
        if st.pad_rp.pad_packet(
            &mut data[..max_data_bytes as usize],
            ret,
            max_data_bytes,
            Fill::Length,
            NO_EXTENSIONS,
        ) < 0
        {
            return Err(Error::InternalError);
        }
        ret = max_data_bytes;
    }
    Ok(ret)
}

/// Cold path: reinitialize SILK encoder after switching from CELT-only mode.
/// Upstream C: src/opus_encoder.c:opus_encode_native
#[cold]
#[inline(never)]
fn init_silk_after_celt(st: &mut Encoder) {
    let mut dummy: silk_EncControlStruct = silk_EncControlStruct {
        n_channels_api: 0,
        n_channels_internal: 0,
        api_sample_rate: 0,
        max_internal_sample_rate: 0,
        min_internal_sample_rate: 0,
        desired_internal_sample_rate: 0,
        payload_size_ms: 0,
        bit_rate: 0,
        packet_loss_percentage: 0,
        complexity: 0,
        use_in_band_fec: 0,
        use_dred: 0,
        lbrr_coded: 0,
        use_dtx: 0,
        use_cbr: 0,
        max_bits: 0,
        to_mono: 0,
        opus_can_switch: 0,
        reduced_dependency: 0,
        internal_sample_rate: 0,
        allow_bandwidth_switch: 0,
        in_wbmode_without_variable_lp: 0,
        stereo_width_q14: 0,
        switch_ready: 0,
        signal_type: 0,
        offset: 0,
    };
    silk_init_encoder_api(&mut st.silk_enc, st.arch, &mut dummy);
}

/// Cold path: apply HB gain fade when gain is changing.
/// Upstream C: src/opus_encoder.c:opus_encode_frame_native
#[cold]
#[inline(never)]
fn apply_hb_gain_fade(
    pcm_buf: &mut [f32],
    prev_hb_gain: f32,
    hb_gain: f32,
    celt_mode: &OpusCustomMode,
    frame_size: i32,
    channels: i32,
    fs: i32,
) {
    gain_fade(
        pcm_buf,
        prev_hb_gain,
        hb_gain,
        celt_mode.overlap as i32,
        frame_size,
        channels,
        celt_mode.window,
        fs,
    );
}

/// Cold path: apply stereo fade when stereo width is changing.
/// Upstream C: src/opus_encoder.c:opus_encode_frame_native
#[cold]
#[inline(never)]
fn apply_stereo_fade(
    pcm_buf: &mut [f32],
    g1: f32,
    g2: f32,
    celt_mode: &OpusCustomMode,
    frame_size: i32,
    channels: i32,
    fs: i32,
) {
    stereo_fade(
        pcm_buf,
        g1,
        g2,
        celt_mode.overlap as i32,
        frame_size,
        channels,
        celt_mode.window,
        fs,
    );
}

/// Cold path: encode SILK→CELT redundancy frame.
/// Upstream C: src/opus_encoder.c:opus_encode_frame_native
#[cold]
#[inline(never)]
fn encode_silk_to_celt_redundancy(
    celt_enc: &mut OpusCustomEncoder,
    pcm_buf: &[f32],
    redundancy_tmp: &mut [u8],
    redundancy_bytes: i32,
    nb_compr_bytes: i32,
    fs: i32,
) -> Result<(u32, usize), Error> {
    celt_enc.start = 0;
    celt_enc.vbr = 0;
    celt_enc.bitrate = -1;
    let err = celt_encode_with_ec(
        celt_enc,
        pcm_buf,
        fs / 200,
        redundancy_tmp,
        redundancy_bytes,
        None,
        #[cfg(feature = "qext")]
        None,
    );
    if err < 0 {
        return Err(Error::InternalError);
    }
    let redundant_rng = celt_enc.rng;
    celt_enc.reset();
    Ok((redundant_rng, 1 + nb_compr_bytes as usize))
}

/// Cold path: encode CELT→SILK redundancy frame (two CELT encode calls).
/// Upstream C: src/opus_encoder.c:opus_encode_frame_native
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn encode_celt_to_silk_redundancy(
    celt_enc: &mut OpusCustomEncoder,
    pcm_buf: &[f32],
    redundancy_tmp: &mut [u8],
    redundancy_bytes: i32,
    enc: &mut EcEnc<'_>,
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
    celt_enc.disable_pf = 1;
    celt_enc.force_intra = 1;
    celt_enc.vbr = 0;
    celt_enc.bitrate = -1;
    if mode == Mode::Hybrid {
        *nb_compr_bytes = ret;
        ec_enc_shrink(enc, *nb_compr_bytes as u32);
    }
    celt_encode_with_ec(
        celt_enc,
        &pcm_buf[(channels * (frame_size - n2 - n4)) as usize..],
        n4,
        &mut dummy_1,
        2,
        None,
        #[cfg(feature = "qext")]
        None,
    );
    let err_0 = celt_encode_with_ec(
        celt_enc,
        &pcm_buf[(channels * (frame_size - n2)) as usize..],
        n2,
        redundancy_tmp,
        redundancy_bytes,
        None,
        #[cfg(feature = "qext")]
        None,
    );
    if err_0 < 0 {
        return Err(Error::InternalError);
    }
    let redundant_rng = celt_enc.rng;
    Ok((redundant_rng, 1 + *nb_compr_bytes as usize))
}

impl Encoder {
    /// Grows the scratch to what a call of `frame_size` samples per channel can need in any mode,
    /// so later calls of that size never allocate.
    fn reserve_scratch(&mut self, frame_size: i32, out_data_bytes: i32) {
        let channels = self.channels as usize;
        // A single frame lasts at most 60 ms.
        let frame = frame_size.min(self.fs / 50 * 3);
        grow(
            &mut self.pcm_buf,
            (self.delay_compensation + frame) as usize * channels,
        );
        // A call over 20 ms can code several frames. At any bitrate they fit in the output buffer
        // and in `6 * MAX_FRAME_PACKET` bytes.
        if frame_size > self.fs / 50 {
            let budget = (out_data_bytes as usize).min(6 * MAX_FRAME_PACKET);
            grow(&mut self.tmp_data, budget);
            self.rp.reserve(budget);
        }
        #[cfg(feature = "dred")]
        let pads_dred = self.dred_duration > 0;
        #[cfg(not(feature = "dred"))]
        let pads_dred = false;
        if !self.use_vbr || pads_dred {
            self.pad_rp.reserve(MAX_FRAME_PACKET);
        }
    }

    /// Upstream C: src/opus_encoder.c:opus_encode_native
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    pub(crate) fn encode_native(
        &mut self,
        pcm: &[f32],
        frame_size: i32,
        data: &mut [u8],
        out_data_bytes: i32,
        mut lsb_depth: i32,
        analysis_pcm: Option<&DownmixInput<'_>>,
        analysis_size: i32,
        c1: i32,
        c2: i32,
        analysis_channels: i32,
        float_api: i32,
    ) -> Result<i32, Error> {
        let mut i: i32;
        let mut prefill: i32 = 0;
        let mut redundancy: i32 = 0;
        let mut celt_to_silk: i32 = 0;
        let mut to_celt: i32 = 0;
        let mut voice_est: i32;
        let mut equiv_rate: i32;
        let mut curr_bandwidth: Bandwidth;
        let mut max_data_bytes: i32;
        let mut cbr_bytes: i32 = -1;
        let mut analysis_info = AnalysisInfo::default();
        let mut analysis_read_pos_bak: i32 = -1;
        let mut analysis_read_subframe_bak: i32 = -1;

        #[cfg(feature = "qext")]
        let packet_size_cap = if self.enable_qext {
            QEXT_PACKET_SIZE_CAP
        } else {
            1276
        };
        #[cfg(not(feature = "qext"))]
        let packet_size_cap = 1276;
        max_data_bytes = (packet_size_cap * 6).min(out_data_bytes);
        self.range_final = 0;
        if frame_size <= 0 || max_data_bytes <= 0 {
            return Err(Error::BadArg);
        }
        if max_data_bytes == 1 && self.fs == frame_size * 10 {
            return Err(Error::BufferTooSmall);
        }
        self.reserve_scratch(frame_size, out_data_bytes);
        lsb_depth = if lsb_depth < self.lsb_depth {
            lsb_depth
        } else {
            self.lsb_depth
        };
        let celt_mode = self.celt_enc.mode;
        let mut is_silence: i32 = is_digital_silence(
            &pcm[..(frame_size * self.channels as i32) as usize],
            frame_size,
            self.channels as i32,
            lsb_depth,
        );
        if self.silk_mode.complexity >= 7
            && self.fs >= 16000
            && self.fs <= 48000
            && self.application != Application::RestrictedSilk
        {
            analysis_read_pos_bak = self.analysis.read_pos;
            analysis_read_subframe_bak = self.analysis.read_subframe;
            self.analysis.run_analysis(
                celt_mode,
                analysis_pcm,
                analysis_size,
                frame_size,
                c1,
                c2,
                analysis_channels,
                self.fs,
                lsb_depth,
                &mut analysis_info,
            );
        } else if self.analysis.initialized != 0 {
            self.analysis.reset();
        }
        // Reset voice_ratio if this frame is not silent or if analysis is disabled.
        // Otherwise, preserve voice_ratio from the last non-silent frame.
        if is_silence == 0 {
            self.voice_ratio = None;
        }
        self.detected_bandwidth = None;
        if analysis_info.valid != 0 {
            if self.signal_type.is_none() {
                let prob: f32 = if self.prev_mode.is_none() {
                    analysis_info.music_prob
                } else if self.prev_mode == Some(Mode::CeltOnly) {
                    analysis_info.music_prob_max
                } else {
                    analysis_info.music_prob_min
                };
                // Upstream reads a negative ratio as unknown. `prob` is a probability, so the
                // ratio is at most 100.
                self.voice_ratio = u8::try_from((0.5 + (100.0 * (1.0 - prob))).floor() as i32).ok();
            }
            let analysis_bandwidth: i32 = analysis_info.bandwidth;
            if analysis_bandwidth <= 12 {
                self.detected_bandwidth = Some(Bandwidth::Narrowband);
            } else if analysis_bandwidth <= 14 {
                self.detected_bandwidth = Some(Bandwidth::Mediumband);
            } else if analysis_bandwidth <= 16 {
                self.detected_bandwidth = Some(Bandwidth::Wideband);
            } else if analysis_bandwidth <= 18 {
                self.detected_bandwidth = Some(Bandwidth::Superwideband);
            } else {
                self.detected_bandwidth = Some(Bandwidth::Fullband);
            }
        }
        // Track the peak signal energy
        if (analysis_info.valid == 0 || analysis_info.activity_probability > DTX_ACTIVITY_THRESHOLD)
            && is_silence == 0
        {
            let pcm_slice = &pcm[..(frame_size * self.channels as i32) as usize];
            let energy =
                compute_frame_energy(pcm_slice, frame_size, self.channels as i32, self.arch);
            let decayed = 0.999f32 * self.peak_signal_energy;
            self.peak_signal_energy = if decayed > energy { decayed } else { energy };
        }
        let stereo_width: f32 =
            if self.channels == Channels::Stereo && self.force_channels != Some(Channels::Mono) {
                compute_stereo_width(
                    &pcm[..(frame_size * 2) as usize],
                    frame_size,
                    self.fs,
                    &mut self.width_mem,
                )
            } else {
                0 as f32
            };
        self.bitrate_bps = user_bitrate_to_bitrate(&*self, frame_size, max_data_bytes);
        let frame_rate: i32 = self.fs / frame_size;
        if !self.use_vbr {
            cbr_bytes = ((bitrate_to_bits(self.bitrate_bps, self.fs, frame_size) + 4) / 8)
                .min(max_data_bytes);
            self.bitrate_bps = bits_to_bitrate(cbr_bytes * 8, self.fs, frame_size);
            max_data_bytes = if 1 > cbr_bytes { 1 } else { cbr_bytes };
        }
        // Allocate some of the bits to DRED if needed.
        #[cfg(feature = "dred")]
        let dred_bitrate_bps = {
            let dbr = compute_dred_bitrate(self, self.bitrate_bps, frame_size);
            self.bitrate_bps -= dbr;
            dbr
        };
        if max_data_bytes < 3
            || self.bitrate_bps < 3 * frame_rate * 8
            || frame_rate < 50 && (max_data_bytes * frame_rate < 300 || self.bitrate_bps < 2400)
        {
            return encode_low_bitrate_frame(
                self,
                data,
                max_data_bytes,
                frame_rate,
                out_data_bytes,
            );
        }
        let max_rate: i32 = bits_to_bitrate(max_data_bytes * 8, self.fs, frame_size);
        equiv_rate = compute_equiv_rate(
            self.bitrate_bps,
            self.channels as i32,
            self.fs / frame_size,
            i32::from(self.use_vbr),
            None,
            self.silk_mode.complexity,
            self.silk_mode.packet_loss_percentage,
        );
        if self.signal_type == Some(Signal::Voice) {
            voice_est = 127;
        } else if self.signal_type == Some(Signal::Music) {
            voice_est = 0;
        } else if let Some(voice_ratio) = self.voice_ratio {
            voice_est = (i32::from(voice_ratio) * 327) >> 8;
            if self.application == Application::Audio {
                voice_est = if voice_est < 115 { voice_est } else { 115 };
            }
        } else if self.application == Application::Voip {
            voice_est = 115;
        } else {
            voice_est = 48;
        }
        if let Some(force_channels) = self.force_channels
            && self.channels == Channels::Stereo
        {
            self.stream_channels = force_channels;
        } else if self.channels == Channels::Stereo {
            let mut stereo_threshold: i32 = STEREO_MUSIC_THRESHOLD
                + ((voice_est * voice_est * (STEREO_VOICE_THRESHOLD - STEREO_MUSIC_THRESHOLD))
                    >> 14);
            if self.stream_channels == Channels::Stereo {
                stereo_threshold -= 1000;
            } else {
                stereo_threshold += 1000;
            }
            self.stream_channels = if equiv_rate > stereo_threshold {
                Channels::Stereo
            } else {
                Channels::Mono
            };
        } else {
            self.stream_channels = self.channels;
        }
        equiv_rate = compute_equiv_rate(
            self.bitrate_bps,
            self.stream_channels as i32,
            self.fs / frame_size,
            i32::from(self.use_vbr),
            None,
            self.silk_mode.complexity,
            self.silk_mode.packet_loss_percentage,
        );
        self.silk_mode.use_dtx =
            i32::from(self.use_dtx && !(analysis_info.valid != 0 || is_silence != 0));
        if self.application == Application::RestrictedSilk {
            self.mode = Mode::SilkOnly;
        } else if self.application == Application::RestrictedLowDelay
            || self.application == Application::RestrictedCelt
        {
            self.mode = Mode::CeltOnly;
        } else if let Some(mode) = self.user_forced_mode {
            self.mode = mode;
        } else {
            let mode_voice: i32 = ((1.0f32 - stereo_width) * MODE_THRESHOLDS[0][0] as f32
                + stereo_width * MODE_THRESHOLDS[1][0] as f32)
                as i32;
            let mode_music: i32 = ((1.0f32 - stereo_width) * MODE_THRESHOLDS[1][1] as f32
                + stereo_width * MODE_THRESHOLDS[1][1] as f32)
                as i32;
            let mut threshold: i32 =
                mode_music + ((voice_est * voice_est * (mode_voice - mode_music)) >> 14);
            if self.application == Application::Voip {
                threshold += 8000;
            }
            if self.prev_mode == Some(Mode::CeltOnly) {
                threshold -= 4000;
            } else if self.prev_mode.is_some() {
                threshold += 4000;
            }
            self.mode = if equiv_rate >= threshold {
                Mode::CeltOnly
            } else {
                Mode::SilkOnly
            };
            if self.silk_mode.use_in_band_fec != 0
                && self.silk_mode.packet_loss_percentage > (128 - voice_est) >> 4
                && (self.fec_config != InbandFec::EnabledWithoutSilkSwitch || voice_est > 25)
            {
                self.mode = Mode::SilkOnly;
            }
            if self.silk_mode.use_dtx != 0 && voice_est > 100 {
                self.mode = Mode::SilkOnly;
            }
            if max_data_bytes
                < bitrate_to_bits(
                    if frame_rate > 50 { 9000 } else { 6000 },
                    self.fs,
                    frame_size,
                ) / 8
            {
                self.mode = Mode::CeltOnly;
            }
        }
        if self.mode != Mode::CeltOnly && frame_size < self.fs / 100 {
            self.mode = Mode::CeltOnly;
        }
        if self.lfe && self.application != Application::RestrictedSilk {
            self.mode = Mode::CeltOnly;
        }
        if let Some(prev_mode) = self.prev_mode
            && (self.mode != Mode::CeltOnly && prev_mode == Mode::CeltOnly
                || self.mode == Mode::CeltOnly && prev_mode != Mode::CeltOnly)
        {
            redundancy = 1;
            celt_to_silk = i32::from(self.mode != Mode::CeltOnly);
            if celt_to_silk == 0 {
                if frame_size >= self.fs / 100 {
                    self.mode = prev_mode;
                    to_celt = 1;
                } else {
                    redundancy = 0;
                }
            }
        }
        if self.stream_channels == Channels::Mono
            && self.prev_channels == Some(Channels::Stereo)
            && self.silk_mode.to_mono == 0
            && self.mode != Mode::CeltOnly
            && self.prev_mode != Some(Mode::CeltOnly)
        {
            self.silk_mode.to_mono = 1;
            self.stream_channels = Channels::Stereo;
        } else {
            self.silk_mode.to_mono = 0;
        }
        equiv_rate = compute_equiv_rate(
            self.bitrate_bps,
            self.stream_channels as i32,
            self.fs / frame_size,
            i32::from(self.use_vbr),
            Some(self.mode),
            self.silk_mode.complexity,
            self.silk_mode.packet_loss_percentage,
        );
        if self.mode != Mode::CeltOnly && self.prev_mode == Some(Mode::CeltOnly) {
            init_silk_after_celt(self);
            prefill = 1;
        }
        if self.mode == Mode::CeltOnly || self.first || self.silk_mode.allow_bandwidth_switch != 0 {
            let voice_bandwidth_thresholds: &[i32];
            let music_bandwidth_thresholds: &[i32];
            let mut bandwidth_thresholds: [i32; 8] = [0; 8];
            let mut bandwidth = Bandwidth::Fullband;
            if self.channels == Channels::Stereo && self.force_channels != Some(Channels::Mono) {
                voice_bandwidth_thresholds = &STEREO_VOICE_BANDWIDTH_THRESHOLDS;
                music_bandwidth_thresholds = &STEREO_MUSIC_BANDWIDTH_THRESHOLDS;
            } else {
                voice_bandwidth_thresholds = &MONO_VOICE_BANDWIDTH_THRESHOLDS;
                music_bandwidth_thresholds = &MONO_MUSIC_BANDWIDTH_THRESHOLDS;
            }
            i = 0;
            while i < 8 {
                bandwidth_thresholds[i as usize] = music_bandwidth_thresholds[i as usize]
                    + ((voice_est
                        * voice_est
                        * (voice_bandwidth_thresholds[i as usize]
                            - music_bandwidth_thresholds[i as usize]))
                        >> 14);
                i += 1;
            }
            loop {
                let mut threshold_0: i32 = bandwidth_thresholds
                    [(2 * (bandwidth as i32 - Bandwidth::Mediumband as i32)) as usize];
                let hysteresis: i32 = bandwidth_thresholds
                    [(2 * (bandwidth as i32 - Bandwidth::Mediumband as i32) + 1) as usize];
                if !self.first {
                    if self
                        .auto_bandwidth
                        .is_some_and(|auto_bandwidth| auto_bandwidth as i32 >= bandwidth as i32)
                    {
                        threshold_0 -= hysteresis;
                    } else {
                        threshold_0 += hysteresis;
                    }
                }
                if equiv_rate >= threshold_0 {
                    break;
                }
                let Some(narrower_bandwidth) = bandwidth.narrow() else {
                    break;
                };
                bandwidth = narrower_bandwidth;
                if bandwidth == Bandwidth::Narrowband {
                    break;
                }
            }
            if bandwidth == Bandwidth::Mediumband {
                bandwidth = Bandwidth::Wideband;
            }
            self.auto_bandwidth = Some(bandwidth);
            self.bandwidth = bandwidth;
            if !self.first
                && self.mode != Mode::CeltOnly
                && self.silk_mode.in_wbmode_without_variable_lp == 0
                && self.bandwidth as i32 > Bandwidth::Wideband as i32
            {
                self.bandwidth = Bandwidth::Wideband;
            }
        }
        if self.bandwidth as i32 > self.max_bandwidth as i32 {
            self.bandwidth = self.max_bandwidth;
        }
        if let Some(user_bandwidth) = self.user_bandwidth {
            self.bandwidth = user_bandwidth;
        }
        if self.mode != Mode::CeltOnly && max_rate < 15000 {
            self.bandwidth = if (self.bandwidth as i32) < Bandwidth::Wideband as i32 {
                self.bandwidth
            } else {
                Bandwidth::Wideband
            };
        }
        if self.fs <= 24000 && self.bandwidth as i32 > Bandwidth::Superwideband as i32 {
            self.bandwidth = Bandwidth::Superwideband;
        }
        if self.fs <= 16000 && self.bandwidth as i32 > Bandwidth::Wideband as i32 {
            self.bandwidth = Bandwidth::Wideband;
        }
        if self.fs <= 12000 && self.bandwidth as i32 > Bandwidth::Mediumband as i32 {
            self.bandwidth = Bandwidth::Mediumband;
        }
        if self.fs <= 8000 && self.bandwidth as i32 > Bandwidth::Narrowband as i32 {
            self.bandwidth = Bandwidth::Narrowband;
        }
        if let Some(detected_bandwidth) = self.detected_bandwidth
            && self.user_bandwidth.is_none()
        {
            let min_detected_bandwidth = if equiv_rate <= 18000 * self.stream_channels as i32
                && self.mode == Mode::CeltOnly
            {
                Bandwidth::Narrowband
            } else if equiv_rate <= 24000 * self.stream_channels as i32
                && self.mode == Mode::CeltOnly
            {
                Bandwidth::Mediumband
            } else if equiv_rate <= 30000 * self.stream_channels as i32 {
                Bandwidth::Wideband
            } else if equiv_rate <= 44000 * self.stream_channels as i32 {
                Bandwidth::Superwideband
            } else {
                Bandwidth::Fullband
            };
            let detected_bandwidth = if detected_bandwidth as i32 > min_detected_bandwidth as i32 {
                detected_bandwidth
            } else {
                min_detected_bandwidth
            };
            self.detected_bandwidth = Some(detected_bandwidth);
            self.bandwidth = if (self.bandwidth as i32) < detected_bandwidth as i32 {
                self.bandwidth
            } else {
                detected_bandwidth
            };
        }
        self.silk_mode.lbrr_coded = decide_fec(
            self.silk_mode.use_in_band_fec,
            self.silk_mode.packet_loss_percentage,
            self.silk_mode.lbrr_coded,
            self.mode,
            &mut self.bandwidth,
            equiv_rate,
        );
        if self.application != Application::RestrictedSilk {
            self.celt_enc.lsb_depth = lsb_depth;
        }
        if self.mode == Mode::CeltOnly && self.bandwidth == Bandwidth::Mediumband {
            self.bandwidth = Bandwidth::Wideband;
        }
        if self.lfe {
            self.bandwidth = Bandwidth::Narrowband;
        }
        curr_bandwidth = self.bandwidth;
        if self.application == Application::RestrictedSilk
            && curr_bandwidth as i32 > Bandwidth::Wideband as i32
        {
            self.bandwidth = Bandwidth::Wideband;
            curr_bandwidth = Bandwidth::Wideband;
        }
        if self.mode == Mode::SilkOnly && curr_bandwidth as i32 > Bandwidth::Wideband as i32 {
            self.mode = Mode::Hybrid;
        }
        if self.mode == Mode::Hybrid && curr_bandwidth as i32 <= Bandwidth::Wideband as i32 {
            self.mode = Mode::SilkOnly;
        }
        // Frames over 60 ms, and hybrid or CELT frames over 20 ms, are coded as several frames.
        if frame_size > self.fs / 50 && self.mode != Mode::SilkOnly || frame_size > 3 * self.fs / 50
        {
            let enc_frame_size: i32 = if self.mode == Mode::SilkOnly {
                if frame_size == 2 * self.fs / 25 {
                    self.fs / 25
                } else if frame_size == 3 * self.fs / 25 {
                    3 * self.fs / 50
                } else {
                    self.fs / 50
                }
            } else {
                self.fs / 50
            };
            let nb_frames: i32 = frame_size / enc_frame_size;
            if analysis_read_pos_bak != -1 {
                // Rewind the analysis to the first frame, so it is read one frame at a time.
                self.analysis.read_pos = analysis_read_pos_bak;
                self.analysis.read_subframe = analysis_read_subframe_bak;
            }
            // The worst cases are code 2 with different sizes for 2 frames, and code 3 VBR.
            let max_header_bytes: i32 = if nb_frames == 2 {
                3
            } else {
                2 + (nb_frames - 1) * 2
            };
            // Extensions add separators, and can add one padding-length byte.
            #[cfg(feature = "qext")]
            let max_header_bytes = if self.enable_qext {
                max_header_bytes + (nb_frames - 1) + 1
            } else {
                max_header_bytes
            };
            let repacketize_len: i32 = if self.use_vbr || self.user_bitrate_bps == Bitrate::Max {
                out_data_bytes
            } else {
                cbr_bytes.min(out_data_bytes)
            };
            let max_len_sum: i32 = nb_frames + repacketize_len - max_header_bytes;
            let Ok(tmp_data_len) = usize::try_from(max_len_sum) else {
                return Err(Error::InternalError);
            };
            let mut scratch = mem::take(&mut self.tmp_data);
            let tmp_data_len = tmp_data_len.min(scratch.len());
            let tmp_data = &mut scratch[..tmp_data_len];
            self.rp.clear();
            let bak_to_mono = self.silk_mode.to_mono;
            // C never restores force_channels after a multiframe packet.
            if bak_to_mono != 0 {
                self.force_channels = Some(Channels::Mono);
            } else {
                self.prev_channels = Some(self.stream_channels);
            }
            let mut tot_size: i32 = 0;
            let mut dtx_count: i32 = 0;
            // The scratch returns to the encoder on every exit from the loop.
            let frames = 'frames: {
                for i in 0..nb_frames {
                    // DRED goes into the first non-DTX frame.
                    let first_frame = i32::from(i == 0 || i == dtx_count);
                    self.silk_mode.to_mono = 0;
                    self.nonfinal_frame = i < nb_frames - 1;
                    // A switch from SILK or hybrid to CELT happens on the last frame.
                    let frame_to_celt = i32::from(to_celt != 0 && i == nb_frames - 1);
                    let frame_redundancy = i32::from(
                        redundancy != 0 && (frame_to_celt != 0 || (to_celt == 0 && i == 0)),
                    );
                    let mut curr_max = (bitrate_to_bits(self.bitrate_bps, self.fs, enc_frame_size)
                        / 8)
                    .min(max_len_sum / nb_frames);
                    #[cfg(feature = "dred")]
                    {
                        let dred_bytes = bitrate_to_bits(dred_bitrate_bps, self.fs, frame_size) / 8;
                        curr_max = curr_max.min((max_len_sum - dred_bytes) / nb_frames);
                        if first_frame != 0 {
                            curr_max += dred_bytes;
                        }
                    }
                    // Leave room to signal the extension size after repacketizing.
                    #[cfg(feature = "qext")]
                    if self.enable_qext {
                        curr_max -= curr_max / 254;
                    }
                    curr_max = curr_max.min(max_len_sum - tot_size);
                    // C has no defined behavior for a budget below one byte.
                    if curr_max < 1 {
                        break 'frames Err(Error::InternalError);
                    }
                    if analysis_read_pos_bak != -1 {
                        self.analysis.get_info(&mut analysis_info, enc_frame_size);
                    }
                    let frame_pcm = &pcm[(i * self.channels as i32 * enc_frame_size) as usize..];
                    is_silence = is_digital_silence(
                        frame_pcm,
                        enc_frame_size,
                        self.channels as i32,
                        lsb_depth,
                    );
                    let curr_data =
                        &mut tmp_data[tot_size as usize..(tot_size + curr_max) as usize];
                    let Ok(tmp_len) = self.encode_frame_native(
                        frame_pcm,
                        enc_frame_size,
                        curr_data,
                        curr_max,
                        float_api,
                        first_frame,
                        #[cfg(feature = "dred")]
                        dred_bitrate_bps,
                        &analysis_info,
                        is_silence,
                        frame_redundancy,
                        celt_to_silk,
                        prefill,
                        equiv_rate,
                        frame_to_celt,
                    ) else {
                        // Upstream reports any failure of a single frame as an internal error.
                        break 'frames Err(Error::InternalError);
                    };
                    if tmp_len == 1 {
                        dtx_count += 1;
                    }
                    let frame = &tmp_data[tot_size as usize..(tot_size + tmp_len) as usize];
                    if self.rp.cat_impl(frame, false) < 0 {
                        break 'frames Err(Error::InternalError);
                    }
                    tot_size += tmp_len;
                }
                Ok(())
            };
            self.tmp_data = scratch;
            frames?;
            let ret = self.rp.out_range_impl(
                0,
                nb_frames,
                &mut data[..repacketize_len as usize],
                false,
                !self.use_vbr && dtx_count != nb_frames,
            );
            self.silk_mode.to_mono = bak_to_mono;
            if ret < 0 {
                return Err(Error::InternalError);
            }
            Ok(ret)
        } else {
            self.encode_frame_native(
                pcm,
                frame_size,
                data,
                max_data_bytes,
                float_api,
                1,
                #[cfg(feature = "dred")]
                dred_bitrate_bps,
                &analysis_info,
                is_silence,
                redundancy,
                celt_to_silk,
                prefill,
                equiv_rate,
                to_celt,
            )
        }
    }

    /// Upstream C: src/opus_encoder.c:opus_encode_frame_native
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    fn encode_frame_native(
        &mut self,
        pcm: &[f32],
        frame_size: i32,
        data: &mut [u8],
        orig_max_data_bytes: i32,
        float_api: i32,
        first_frame: i32,
        #[cfg(feature = "dred")] dred_bitrate_bps: i32,
        analysis_info: &AnalysisInfo,
        is_silence: i32,
        mut redundancy: i32,
        mut celt_to_silk: i32,
        mut prefill: i32,
        equiv_rate: i32,
        to_celt: i32,
    ) -> Result<i32, Error> {
        #[cfg(not(feature = "dred"))]
        let _ = first_frame;
        let mut i: i32;
        let mut ret: i32 = 0;
        let mut n_bytes: i32 = 0;
        let mut start_band: i32 = 0;
        let mut redundancy_bytes: i32 = 0;
        let mut nb_compr_bytes: i32;
        let mut redundant_rng: u32 = 0;
        let mut hb_gain: f32;
        let max_data_bytes: i32 = orig_max_data_bytes.min(1276);
        self.range_final = 0;
        let celt_mode = self.celt_enc.mode;
        let mut curr_bandwidth = self.bandwidth;
        let delay_compensation: i32 = if self.application == Application::RestrictedLowDelay
            || self.application == Application::RestrictedCelt
            || self.application == Application::RestrictedSilk
        {
            0
        } else {
            self.delay_compensation
        };
        let total_buffer: i32 = delay_compensation;
        let frame_rate: i32 = self.fs / frame_size;
        let mut activity: i32 = VAD_NO_DECISION;
        if is_silence != 0 {
            activity = i32::from(is_silence == 0);
        } else if analysis_info.valid != 0 {
            activity = i32::from(analysis_info.activity_probability >= DTX_ACTIVITY_THRESHOLD);
            if activity == 0 {
                let noise_energy =
                    compute_frame_energy(pcm, frame_size, self.channels as i32, self.arch);
                activity = i32::from(self.peak_signal_energy < PSEUDO_SNR_THRESHOLD * noise_energy);
            }
        } else if self.mode == Mode::CeltOnly {
            let noise_energy =
                compute_frame_energy(pcm, frame_size, self.channels as i32, self.arch);
            // Boosting peak energy a bit because we didn't just average the active frames.
            activity =
                i32::from(self.peak_signal_energy < PSEUDO_SNR_THRESHOLD * 0.5 * noise_energy);
        }
        if self.silk_bw_switch {
            redundancy = 1;
            celt_to_silk = 1;
            self.silk_bw_switch = false;
            prefill = 2;
        }
        if self.mode == Mode::CeltOnly {
            redundancy = 0;
        }
        if redundancy != 0 {
            redundancy_bytes = compute_redundancy_bytes(
                max_data_bytes,
                self.bitrate_bps,
                frame_rate,
                self.stream_channels as i32,
            );
            if redundancy_bytes == 0 {
                redundancy = 0;
            }
        }
        if self.application == Application::RestrictedSilk {
            redundancy = 0;
            redundancy_bytes = 0;
        }
        let bits_target: i32 = (8 * (max_data_bytes - redundancy_bytes)).min(bitrate_to_bits(
            self.bitrate_bps,
            self.fs,
            frame_size,
        )) - 8;
        // CELT sets the code 3 bits of the TOC byte when it adds QEXT data.
        let (toc, payload) = data[..orig_max_data_bytes as usize].split_at_mut(1);
        toc[0] = 0;
        let mut enc = ec_enc_init(payload);
        let vla = ((total_buffer + frame_size) * self.channels as i32) as usize;
        let pcm_buf = &mut self.pcm_buf[..vla];
        {
            let src_off = ((self.encoder_buffer - total_buffer) * self.channels as i32) as usize;
            let len = (total_buffer * self.channels as i32) as usize;
            pcm_buf[..len].copy_from_slice(&self.delay_buffer[src_off..src_off + len]);
        }
        let hp_freq_smth1: i32 = if self.mode == Mode::CeltOnly {
            ((silk_lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) as u32) << 8) as i32
        } else {
            self.silk_enc.state_fxx[0].s_cmn.variable_hp_smth1_q15
        };
        self.variable_hp_smth2_q15 = (i64::from(self.variable_hp_smth2_q15)
            + ((i64::from(hp_freq_smth1 - self.variable_hp_smth2_q15)
                * i64::from(
                    (f64::from(VARIABLE_HP_SMTH_COEF2 * ((1) << 16) as f32) + 0.5f64) as i32 as i16,
                ))
                >> 16)) as i32;
        let cutoff_hz: i32 = silk_log2lin(self.variable_hp_smth2_q15 >> 8);
        {
            let pcm_slice = &pcm[..(frame_size * self.channels as i32) as usize];
            let out_off = (total_buffer * self.channels as i32) as usize;
            #[cfg(feature = "qext")]
            let skip_hp = self.enable_qext;
            #[cfg(not(feature = "qext"))]
            let skip_hp = false;
            if self.application == Application::Voip {
                hp_cutoff(
                    pcm_slice,
                    cutoff_hz,
                    &mut pcm_buf[out_off..],
                    &mut self.hp_mem,
                    frame_size,
                    self.channels as i32,
                    self.fs,
                    self.arch,
                );
            } else if skip_hp {
                // At 96 kHz with QEXT, skip DC rejection and copy directly.
                let len = (frame_size * self.channels as i32) as usize;
                pcm_buf[out_off..out_off + len].copy_from_slice(&pcm_slice[..len]);
            } else {
                dc_reject(
                    pcm_slice,
                    3,
                    &mut pcm_buf[out_off..],
                    &mut self.hp_mem,
                    frame_size,
                    self.channels as i32,
                    self.fs,
                );
            }
        }
        if float_api != 0 {
            let sum: f32;
            {
                let off = (total_buffer * self.channels as i32) as usize;
                let n = (frame_size * self.channels as i32) as usize;
                sum = celt_inner_prod(&pcm_buf[off..], &pcm_buf[off..], n, self.arch);
            }
            if sum >= 1e9f32 || sum.is_nan() {
                {
                    let off = (total_buffer * self.channels as i32) as usize;
                    let len = (frame_size * self.channels as i32) as usize;
                    pcm_buf[off..off + len].fill(0.0);
                }
                self.hp_mem[3_usize] = 0 as f32;
                self.hp_mem[2_usize] = self.hp_mem[3_usize];
                self.hp_mem[1_usize] = self.hp_mem[2_usize];
                self.hp_mem[0_usize] = self.hp_mem[1_usize];
            }
        }
        // DRED encoder: compute latents from HP-filtered PCM
        #[cfg(feature = "dred")]
        {
            if self.dred_duration > 0 && self.dred_encoder.loaded {
                let frame_size_400hz = (frame_size * 400 / self.fs) as usize;
                dred_compute_latents(
                    &mut self.dred_encoder,
                    &pcm_buf[(total_buffer * self.channels as i32) as usize..],
                    frame_size as usize,
                    total_buffer as usize,
                    self.arch,
                );
                // Shift activity memory and fill with current activity
                self.activity_mem
                    .copy_within(..DRED_MAX_FRAMES * 4 - frame_size_400hz, frame_size_400hz);
                for i in 0..frame_size_400hz {
                    self.activity_mem[i] = activity as u8;
                }
            } else {
                self.dred_encoder.latents_buffer_fill = 0;
                self.activity_mem.fill(0);
            }
        }
        hb_gain = Q15ONE;
        if self.mode != Mode::CeltOnly {
            let celt_rate: i32;
            let total_bit_rate: i32 = bits_to_bitrate(bits_target, self.fs, frame_size);
            if self.mode == Mode::Hybrid {
                self.silk_mode.bit_rate = compute_silk_rate_for_hybrid(
                    total_bit_rate,
                    curr_bandwidth,
                    i32::from(self.fs == 50 * frame_size),
                    i32::from(self.use_vbr),
                    self.silk_mode.lbrr_coded,
                    self.stream_channels as i32,
                );
                if self.energy_masking_len == 0 {
                    celt_rate = total_bit_rate - self.silk_mode.bit_rate;
                    hb_gain = Q15ONE - celt_exp2(-celt_rate as f32 * (1.0f32 / 1024f32));
                }
            } else {
                self.silk_mode.bit_rate = total_bit_rate;
            }
            if self.energy_masking_len > 0 && self.use_vbr && !self.lfe {
                let mut mask_sum: f32 = 0 as f32;
                let mut masking_depth: f32;
                let mut rate_offset: i32;
                let mut c: i32;
                let mut end: i32 = 17;
                let mut srate: i16 = 16000;
                if self.bandwidth == Bandwidth::Narrowband {
                    end = 13;
                    srate = 8000;
                } else if self.bandwidth == Bandwidth::Mediumband {
                    end = 15;
                    srate = 12000;
                }
                c = 0;
                while c < self.channels as i32 {
                    i = 0;
                    while i < end {
                        let em_val = self.energy_masking[(21 * c + i) as usize];
                        let mut mask: f32 =
                            if (if em_val < 0.5f32 { em_val } else { 0.5f32 }) > -2.0f32 {
                                if em_val < 0.5f32 { em_val } else { 0.5f32 }
                            } else {
                                -2.0f32
                            };
                        if mask > 0 as f32 {
                            mask *= 0.5f32;
                        }
                        mask_sum += mask;
                        i += 1;
                    }
                    c += 1;
                }
                masking_depth = mask_sum / end as f32 * self.channels as i32 as f32;
                masking_depth += 0.2f32;
                rate_offset = (f32::from(srate) * masking_depth) as i32;
                rate_offset = if rate_offset > -(2) * self.silk_mode.bit_rate / 3 {
                    rate_offset
                } else {
                    -(2) * self.silk_mode.bit_rate / 3
                };
                if self.bandwidth == Bandwidth::Superwideband
                    || self.bandwidth == Bandwidth::Fullband
                {
                    self.silk_mode.bit_rate += 3 * rate_offset / 5;
                } else {
                    self.silk_mode.bit_rate += rate_offset;
                }
            }
            self.silk_mode.payload_size_ms = 1000 * frame_size / self.fs;
            self.silk_mode.n_channels_api = self.channels as i32;
            self.silk_mode.n_channels_internal = self.stream_channels as i32;
            if curr_bandwidth == Bandwidth::Narrowband {
                self.silk_mode.desired_internal_sample_rate = 8000;
            } else if curr_bandwidth == Bandwidth::Mediumband {
                self.silk_mode.desired_internal_sample_rate = 12000;
            } else {
                debug_assert!(self.mode == Mode::Hybrid || curr_bandwidth == Bandwidth::Wideband);
                self.silk_mode.desired_internal_sample_rate = 16000;
            }
            if self.mode == Mode::Hybrid {
                self.silk_mode.min_internal_sample_rate = 16000;
            } else {
                self.silk_mode.min_internal_sample_rate = 8000;
            }
            self.silk_mode.max_internal_sample_rate = 16000;
            if self.mode == Mode::SilkOnly {
                let mut effective_max_rate: i32 =
                    bits_to_bitrate(max_data_bytes * 8, self.fs, frame_size);
                if frame_rate > 50 {
                    effective_max_rate = effective_max_rate * 2 / 3;
                }
                if effective_max_rate < 8000 {
                    self.silk_mode.max_internal_sample_rate = 12000;
                    self.silk_mode.desired_internal_sample_rate =
                        if (12000) < self.silk_mode.desired_internal_sample_rate {
                            12000
                        } else {
                            self.silk_mode.desired_internal_sample_rate
                        };
                }
                if effective_max_rate < 7000 {
                    self.silk_mode.max_internal_sample_rate = 8000;
                    self.silk_mode.desired_internal_sample_rate =
                        if (8000) < self.silk_mode.desired_internal_sample_rate {
                            8000
                        } else {
                            self.silk_mode.desired_internal_sample_rate
                        };
                }
                // At 96 kHz, force SILK to 16 kHz since we don't have 8/12 kHz resamplers for 96 kHz.
                #[cfg(feature = "qext")]
                if self.fs == 96000 {
                    self.silk_mode.max_internal_sample_rate = 16000;
                    self.silk_mode.desired_internal_sample_rate = 16000;
                }
            }
            self.silk_mode.use_cbr = i32::from(!self.use_vbr);
            self.silk_mode.max_bits = (max_data_bytes - 1) * 8;
            if redundancy != 0 && redundancy_bytes >= 2 {
                self.silk_mode.max_bits -= redundancy_bytes * 8 + 1;
                if self.mode == Mode::Hybrid {
                    self.silk_mode.max_bits -= 20;
                }
            }
            if self.silk_mode.use_cbr != 0 {
                #[cfg(feature = "dred")]
                let switch_silk_to_vbr = self.mode == Mode::Hybrid || dred_bitrate_bps > 0;
                #[cfg(not(feature = "dred"))]
                let switch_silk_to_vbr = self.mode == Mode::Hybrid;
                if switch_silk_to_vbr {
                    // When we have non-SILK data to encode, switch SILK to VBR with cap.
                    // Any variations will be absorbed by CELT and/or DRED.
                    let other_bits = 0.max(
                        self.silk_mode.max_bits - self.silk_mode.bit_rate * frame_size / self.fs,
                    );
                    self.silk_mode.max_bits = 0.max(self.silk_mode.max_bits - other_bits * 3 / 4);
                    self.silk_mode.use_cbr = 0;
                }
            } else if self.mode == Mode::Hybrid {
                let max_bit_rate: i32 = compute_silk_rate_for_hybrid(
                    self.silk_mode.max_bits * self.fs / frame_size,
                    curr_bandwidth,
                    i32::from(self.fs == 50 * frame_size),
                    i32::from(self.use_vbr),
                    self.silk_mode.lbrr_coded,
                    self.stream_channels as i32,
                );
                self.silk_mode.max_bits = bitrate_to_bits(max_bit_rate, self.fs, frame_size);
            }
            if prefill != 0 && self.application != Application::RestrictedSilk {
                let mut zero: i32 = 0;
                let prefill_offset: i32 = self.channels as i32
                    * (self.encoder_buffer - self.delay_compensation - self.fs / 400);
                {
                    let off = prefill_offset as usize;
                    gain_fade(
                        &mut self.delay_buffer[off..],
                        0 as f32,
                        Q15ONE,
                        celt_mode.overlap as i32,
                        self.fs / 400,
                        self.channels as i32,
                        celt_mode.window,
                        self.fs,
                    );
                }
                self.delay_buffer[..prefill_offset as usize].fill(0.0);
                silk_encode_api(
                    &mut self.silk_enc,
                    &mut self.silk_mode,
                    &self.delay_buffer,
                    self.encoder_buffer,
                    None,
                    &mut zero,
                    prefill,
                    activity,
                );
                self.silk_mode.opus_can_switch = 0;
            }
            ret = silk_encode_api(
                &mut self.silk_enc,
                &mut self.silk_mode,
                &pcm_buf[(total_buffer * self.channels as i32) as usize..],
                frame_size,
                Some(&mut enc),
                &mut n_bytes,
                0,
                activity,
            );
            if ret != 0 {
                return Err(Error::InternalError);
            }
            if self.mode == Mode::SilkOnly {
                if self.silk_mode.internal_sample_rate == 8000 {
                    curr_bandwidth = Bandwidth::Narrowband;
                } else if self.silk_mode.internal_sample_rate == 12000 {
                    curr_bandwidth = Bandwidth::Mediumband;
                } else if self.silk_mode.internal_sample_rate == 16000 {
                    curr_bandwidth = Bandwidth::Wideband;
                }
            } else {
                debug_assert!(self.silk_mode.internal_sample_rate == 16000);
            };
            self.silk_mode.opus_can_switch =
                i32::from(self.silk_mode.switch_ready != 0 && !self.nonfinal_frame);

            if activity == VAD_NO_DECISION {
                activity = i32::from(self.silk_mode.signal_type != TYPE_NO_VOICE_ACTIVITY);
                #[cfg(feature = "dred")]
                for i in 0..(frame_size * 400 / self.fs) as usize {
                    self.activity_mem[i] = activity as u8;
                }
            }
            if n_bytes == 0 {
                self.range_final = 0;
                data[0] = gen_toc(
                    self.mode,
                    self.fs / frame_size,
                    curr_bandwidth,
                    self.stream_channels,
                );
                return Ok(1);
            }
            if self.silk_mode.opus_can_switch != 0 {
                if self.application != Application::RestrictedSilk {
                    redundancy_bytes = compute_redundancy_bytes(
                        max_data_bytes,
                        self.bitrate_bps,
                        frame_rate,
                        self.stream_channels as i32,
                    );
                    redundancy = i32::from(redundancy_bytes != 0);
                }
                celt_to_silk = 0;
                self.silk_bw_switch = true;
            }
        }
        let endband: i32 = match curr_bandwidth {
            Bandwidth::Narrowband => 13,
            Bandwidth::Mediumband | Bandwidth::Wideband => 17,
            Bandwidth::Superwideband => 19,
            Bandwidth::Fullband => 21,
        };
        self.celt_enc.end = endband;
        self.celt_enc.stream_channels = self.stream_channels as i32;
        self.celt_enc.bitrate = -1;
        if self.mode != Mode::SilkOnly {
            let mut celt_pred: f32 = 2_f32;
            if self.silk_mode.reduced_dependency != 0 {
                celt_pred = 0 as f32;
            }
            let celt_pred_i = celt_pred as i32;
            self.celt_enc.disable_pf = i32::from(celt_pred_i <= 1);
            self.celt_enc.force_intra = i32::from(celt_pred_i == 0);
        }
        let vla_1 = (self.channels as i32 * self.fs / 400) as usize;
        let tmp_prefill = &mut self.tmp_prefill[..vla_1];
        if self.mode != Mode::SilkOnly
            && self
                .prev_mode
                .is_some_and(|prev_mode| prev_mode != self.mode)
        {
            {
                let src_off = ((self.encoder_buffer - total_buffer - self.fs / 400)
                    * self.channels as i32) as usize;
                let len = (self.channels as i32 * self.fs / 400) as usize;
                tmp_prefill[..len].copy_from_slice(&self.delay_buffer[src_off..src_off + len]);
            }
        }
        if self.channels as i32 * (self.encoder_buffer - (frame_size + total_buffer)) > 0 {
            {
                let src_off = (self.channels as i32 * frame_size) as usize;
                let len = (self.channels as i32 * (self.encoder_buffer - frame_size - total_buffer))
                    as usize;
                self.delay_buffer.copy_within(src_off..src_off + len, 0);
            }
            {
                let dst_off = (self.channels as i32
                    * (self.encoder_buffer - frame_size - total_buffer))
                    as usize;
                let len = ((frame_size + total_buffer) * self.channels as i32) as usize;
                self.delay_buffer[dst_off..dst_off + len].copy_from_slice(&pcm_buf[..len]);
            }
        } else {
            {
                let src_off = ((frame_size + total_buffer - self.encoder_buffer)
                    * self.channels as i32) as usize;
                let len = (self.encoder_buffer * self.channels as i32) as usize;
                self.delay_buffer[..len].copy_from_slice(&pcm_buf[src_off..src_off + len]);
            }
        }
        if self.prev_hb_gain < Q15ONE || hb_gain < Q15ONE {
            apply_hb_gain_fade(
                pcm_buf,
                self.prev_hb_gain,
                hb_gain,
                celt_mode,
                frame_size,
                self.channels as i32,
                self.fs,
            );
        }
        self.prev_hb_gain = hb_gain;
        if self.mode != Mode::Hybrid || self.stream_channels == Channels::Mono {
            if equiv_rate > 32000 {
                self.silk_mode.stereo_width_q14 = 16384;
            } else if equiv_rate < 16000 {
                self.silk_mode.stereo_width_q14 = 0;
            } else {
                self.silk_mode.stereo_width_q14 =
                    16384 - 2048 * (32000 - equiv_rate) / (equiv_rate - 14000);
            }
        }
        if self.energy_masking_len == 0
            && self.channels == Channels::Stereo
            && (i32::from(self.hybrid_stereo_width_q14) < (1) << 14
                || self.silk_mode.stereo_width_q14 < (1) << 14)
        {
            let g1 = f32::from(self.hybrid_stereo_width_q14) * (1.0f32 / 16384_f32);
            let g2 = self.silk_mode.stereo_width_q14 as f32 * (1.0f32 / 16384_f32);
            apply_stereo_fade(
                pcm_buf,
                g1,
                g2,
                celt_mode,
                frame_size,
                self.channels as i32,
                self.fs,
            );
            self.hybrid_stereo_width_q14 = self.silk_mode.stereo_width_q14 as i16;
        }
        if self.mode != Mode::CeltOnly
            && ec_tell(&enc) + 17 + 20 * i32::from(self.mode == Mode::Hybrid)
                <= 8 * (max_data_bytes - 1)
        {
            if self.mode == Mode::Hybrid {
                ec_enc_bit_logp(&mut enc, redundancy, 12);
            }
            if redundancy != 0 {
                ec_enc_bit_logp(&mut enc, celt_to_silk, 1);
                let max_redundancy: i32 = if self.mode == Mode::Hybrid {
                    max_data_bytes - 1 - ((ec_tell(&enc) + 8 + 3 + 7) >> 3)
                } else {
                    max_data_bytes - 1 - ((ec_tell(&enc) + 7) >> 3)
                };
                redundancy_bytes = if max_redundancy < redundancy_bytes {
                    max_redundancy
                } else {
                    redundancy_bytes
                };
                redundancy_bytes = if (257)
                    < (if 2 > redundancy_bytes {
                        2
                    } else {
                        redundancy_bytes
                    }) {
                    257
                } else if 2 > redundancy_bytes {
                    2
                } else {
                    redundancy_bytes
                };
                if self.mode == Mode::Hybrid {
                    ec_enc_uint(&mut enc, (redundancy_bytes - 2) as u32, 256);
                }
            }
        } else {
            redundancy = 0;
        }
        if redundancy == 0 {
            self.silk_bw_switch = false;
            redundancy_bytes = 0;
        }
        if self.mode != Mode::CeltOnly {
            start_band = 17;
        }
        if self.mode == Mode::SilkOnly {
            ret = (ec_tell(&enc) + 7) >> 3;
            ec_enc_done(&mut enc);
            nb_compr_bytes = ret;
        } else {
            nb_compr_bytes = max_data_bytes - 1 - redundancy_bytes;
            #[cfg(feature = "qext")]
            if self.mode == Mode::CeltOnly && self.enable_qext {
                debug_assert!(redundancy_bytes == 0);
                nb_compr_bytes = orig_max_data_bytes - 1;
            }
            #[cfg(feature = "dred")]
            if self.dred_duration > 0 {
                let dred_bytes = bitrate_to_bits(dred_bitrate_bps, self.fs, frame_size) / 8;
                // Allow CELT to steal up to 25% of the remaining bits.
                let mut max_celt_bytes = nb_compr_bytes - dred_bytes * 3 / 4;
                // But try to give CELT at least 5 bytes to prevent a mismatch with
                // the redundancy signaling.
                max_celt_bytes = max_celt_bytes.max((ec_tell(&enc) + 7) / 8 + 5);
                // Subject to the original max.
                nb_compr_bytes = nb_compr_bytes.min(max_celt_bytes);
            }
            ec_enc_shrink(&mut enc, nb_compr_bytes as u32);
        }
        if redundancy != 0 || self.mode != Mode::SilkOnly {
            self.celt_enc.analysis = *analysis_info;
        }
        if self.mode == Mode::Hybrid {
            let mut info: SILKInfo = SILKInfo {
                signal_type: 0,
                offset: 0,
            };
            info.signal_type = self.silk_mode.signal_type;
            info.offset = self.silk_mode.offset;
            self.celt_enc.silk_info = info;
        }
        // Temporary buffer for redundancy data, written back into data[] after enc is dropped.
        let mut redundancy_tmp = [0u8; MAX_REDUNDANCY_BYTES];
        let redundancy_tmp = &mut redundancy_tmp[..redundancy_bytes.max(0) as usize];
        // Where to copy redundancy_tmp into data[] (offset from data start). 0 = no copy needed.
        let mut redundancy_copy_off: usize = 0;
        if redundancy != 0 && celt_to_silk != 0 {
            (redundant_rng, redundancy_copy_off) = encode_silk_to_celt_redundancy(
                &mut self.celt_enc,
                pcm_buf,
                redundancy_tmp,
                redundancy_bytes,
                nb_compr_bytes,
                self.fs,
            )?;
        }
        self.celt_enc.start = start_band;
        if self.mode != Mode::SilkOnly {
            // C configures VBR before the prefill, so the prefill updates the VBR state.
            self.celt_enc.vbr = i32::from(self.use_vbr);
            if self.mode == Mode::Hybrid {
                if self.use_vbr {
                    set_celt_bitrate(
                        &mut self.celt_enc,
                        self.bitrate_bps - self.silk_mode.bit_rate,
                    );
                    self.celt_enc.constrained_vbr = 0;
                }
            } else if self.use_vbr {
                self.celt_enc.vbr = 1;
                self.celt_enc.constrained_vbr = i32::from(self.vbr_constraint);
                set_celt_bitrate(&mut self.celt_enc, self.bitrate_bps);
            }
            // With DRED in CBR mode, CELT runs VBR and DRED fills the remaining bytes.
            #[cfg(feature = "dred")]
            if !self.use_vbr && self.dred_duration > 0 {
                let mut celt_bitrate = self.bitrate_bps;
                self.celt_enc.vbr = 1;
                self.celt_enc.constrained_vbr = 0;
                if self.mode == Mode::Hybrid {
                    celt_bitrate -= self.silk_mode.bit_rate;
                }
                set_celt_bitrate(&mut self.celt_enc, celt_bitrate);
            }
            if self
                .prev_mode
                .is_some_and(|prev_mode| prev_mode != self.mode)
            {
                let mut dummy_0: [u8; 2] = [0; 2];
                self.celt_enc.reset();
                celt_encode_with_ec(
                    &mut self.celt_enc,
                    tmp_prefill,
                    self.fs / 400,
                    &mut dummy_0,
                    2,
                    None,
                    #[cfg(feature = "qext")]
                    None,
                );
                self.celt_enc.disable_pf = 1;
                self.celt_enc.force_intra = 1;
            }
            if ec_tell(&enc) <= 8 * nb_compr_bytes {
                #[cfg(feature = "qext")]
                if self.mode == Mode::CeltOnly {
                    self.celt_enc.enable_qext = i32::from(self.enable_qext);
                }
                ret = celt_encode_with_ec(
                    &mut self.celt_enc,
                    pcm_buf,
                    frame_size,
                    &mut [],
                    nb_compr_bytes,
                    Some(&mut enc),
                    #[cfg(feature = "qext")]
                    Some(&mut toc[0]),
                );
                #[cfg(feature = "qext")]
                {
                    self.celt_enc.enable_qext = 0;
                }
                if ret < 0 {
                    return Err(Error::InternalError);
                }
                if redundancy != 0
                    && celt_to_silk != 0
                    && self.mode == Mode::Hybrid
                    && nb_compr_bytes != ret
                {
                    // Redundancy data will be copied from redundancy_tmp to data[1+ret..]
                    // after enc is dropped.
                    redundancy_copy_off = 1 + ret as usize;
                    nb_compr_bytes = ret + redundancy_bytes;
                }
            }
        }
        // Outside the SILK-only mode upstream reports CELT's final range, with the QEXT coder's
        // range folded in. It keeps CELT's previous range when no budget was left for CELT.
        let frame_rng = if self.mode == Mode::SilkOnly {
            enc.rng
        } else {
            self.celt_enc.rng
        };
        if redundancy != 0 && celt_to_silk == 0 {
            (redundant_rng, redundancy_copy_off) = encode_celt_to_silk_redundancy(
                &mut self.celt_enc,
                pcm_buf,
                redundancy_tmp,
                redundancy_bytes,
                &mut enc,
                &mut nb_compr_bytes,
                ret,
                frame_size,
                self.channels as i32,
                self.fs,
                self.mode,
            )?;
        }
        // Save enc state and drop it so we can write to data[] directly.
        let enc_tell = ec_tell(&enc);
        // Move `enc` to a throwaway binding so it is dropped now, releasing
        // the mutable borrow of `data[1..]` before direct writes below.
        let _ = enc;
        // Write redundancy data into the output buffer now that enc's borrow is released.
        if redundancy_copy_off > 0 {
            let rb = redundancy_bytes as usize;
            data[redundancy_copy_off..redundancy_copy_off + rb]
                .copy_from_slice(&redundancy_tmp[..rb]);
        }
        data[0] |= gen_toc(
            self.mode,
            self.fs / frame_size,
            curr_bandwidth,
            self.stream_channels,
        );
        self.range_final = frame_rng ^ redundant_rng;
        if to_celt != 0 {
            self.prev_mode = Some(Mode::CeltOnly);
        } else {
            self.prev_mode = Some(self.mode);
        }
        self.prev_channels = Some(self.stream_channels);
        self.prev_framesize = frame_size;
        self.first = false;
        if self.use_dtx && self.silk_mode.use_dtx == 0 {
            if decide_dtx_mode(
                activity,
                &mut self.nb_no_activity_ms_q1,
                2 * 1000 * frame_size / self.fs,
                &mut self.in_dtx,
            ) != 0
            {
                self.range_final = 0;
                data[0] = gen_toc(
                    self.mode,
                    self.fs / frame_size,
                    curr_bandwidth,
                    self.stream_channels,
                );
                return Ok(1);
            }
        } else {
            self.nb_no_activity_ms_q1 = 0;
            self.in_dtx = false;
        }
        if enc_tell > (max_data_bytes - 1) * 8 {
            if max_data_bytes < 2 {
                return Err(Error::BufferTooSmall);
            }
            data[1] = 0;
            ret = 1;
            self.range_final = 0;
        } else if self.mode == Mode::SilkOnly && redundancy == 0 {
            // ret is relative to data+1 (the body), so data.offset(ret) when data was
            // at +1 means data[1 + ret] in the original buffer. But after data.offset(-1),
            // data.offset(ret) = original data[ret]. We need to check data[ret] for trailing zeros.
            while ret > 2 && i32::from(data[ret as usize]) == 0 {
                ret -= 1;
            }
        }
        ret += 1 + redundancy_bytes;
        #[cfg(feature = "dred")]
        let mut apply_padding = !self.use_vbr;
        #[cfg(not(feature = "dred"))]
        let apply_padding = !self.use_vbr;
        #[cfg(feature = "dred")]
        {
            use crate::dnn::dred::{
                config::{
                    DRED_EXPERIMENTAL_BYTES, DRED_EXPERIMENTAL_VERSION, DRED_EXTENSION_ID,
                    DRED_MAX_DATA_SIZE, DRED_MIN_BYTES, DRED_NUM_REDUNDANCY_FRAMES,
                },
                encoder::dred_encode_silk_frame,
            };

            if self.dred_duration > 0 && self.dred_encoder.loaded && first_frame != 0 {
                let mut buf = [0u8; DRED_MAX_DATA_SIZE];
                let mut dred_chunks =
                    ((self.dred_duration + 5) / 4).min(DRED_NUM_REDUNDANCY_FRAMES as i32 / 2);
                if self.use_vbr {
                    dred_chunks = dred_chunks.min(self.dred_target_chunks);
                }
                // Remaining space for DRED, accounting for 3 extra bytes for code 3,
                // padding length, and extension number.
                let mut dred_bytes_left =
                    (DRED_MAX_DATA_SIZE as i32).min(orig_max_data_bytes - ret - 3);
                // Account for the extra bytes required to signal large padding length.
                dred_bytes_left -= (dred_bytes_left + 1 + DRED_EXPERIMENTAL_BYTES as i32) / 255;
                // Check whether we actually have something to encode.
                if dred_chunks >= 1
                    && dred_bytes_left >= (DRED_MIN_BYTES + DRED_EXPERIMENTAL_BYTES) as i32
                {
                    // Add temporary extension type and version bytes.
                    buf[0] = b'D';
                    buf[1] = DRED_EXPERIMENTAL_VERSION as u8;
                    // Upstream's activity scan can read 8 bytes past `activity_mem`, into the
                    // `nonfinal_frame` and `rangeFinal` fields that follow it in memory.
                    let len = self.activity_mem.len();
                    let mut activity = [0u8; DRED_MAX_FRAMES * 4 + 8];
                    activity[..len].copy_from_slice(&self.activity_mem);
                    activity[len..len + 4]
                        .copy_from_slice(&i32::from(self.nonfinal_frame).to_ne_bytes());
                    activity[len + 4..].copy_from_slice(&self.range_final.to_ne_bytes());
                    let dred_bytes = dred_encode_silk_frame(
                        &mut self.dred_encoder,
                        &mut buf[DRED_EXPERIMENTAL_BYTES..],
                        dred_chunks as usize,
                        (dred_bytes_left - DRED_EXPERIMENTAL_BYTES as i32) as usize,
                        self.dred_q0,
                        self.dred_d_q,
                        self.dred_qmax,
                        &activity,
                        self.arch,
                    );
                    if dred_bytes > 0 {
                        let total_dred_bytes = dred_bytes + DRED_EXPERIMENTAL_BYTES;
                        debug_assert!(total_dred_bytes <= dred_bytes_left as usize);
                        let extension = OpusExtensionData {
                            id: DRED_EXTENSION_ID,
                            frame: 0,
                            data: &buf[..total_dred_bytes],
                        };
                        let fill = if self.use_vbr {
                            Fill::Extensions
                        } else {
                            Fill::Length
                        };
                        ret = self.pad_rp.pad_packet(
                            data,
                            ret,
                            orig_max_data_bytes,
                            fill,
                            slice::from_ref(&extension),
                        );
                        if ret < 0 {
                            return Err(Error::InternalError);
                        }
                        apply_padding = false;
                    }
                }
            }
        }
        if apply_padding {
            if self.pad_rp.pad_packet(
                &mut data[..orig_max_data_bytes as usize],
                ret,
                orig_max_data_bytes,
                Fill::Length,
                NO_EXTENSIONS,
            ) < 0
            {
                return Err(Error::InternalError);
            }
            ret = orig_max_data_bytes;
        }
        Ok(ret)
    }
}
/// Upstream C: src/opus_encoder.c:opus_encode
fn opus_encode(
    st: &mut Encoder,
    pcm: &[i16],
    analysis_frame_size: i32,
    data: &mut [u8],
) -> Result<i32, Error> {
    let frame_size = frame_size_select(
        st.application,
        analysis_frame_size,
        st.variable_duration,
        st.fs,
    )?;
    let vla = (frame_size * st.channels as i32) as usize;
    // The scratch leaves the encoder while the encoder reads it.
    let mut in_0 = mem::take(&mut st.pcm_in);
    grow(&mut in_0, vla);
    for i in 0..(frame_size * st.channels as i32) as usize {
        in_0[i] = 1.0f32 / 32768.0f32 * i32::from(pcm[i]) as f32;
    }
    let ret = st.encode_native(
        &in_0[..vla],
        frame_size,
        data,
        data.len() as i32,
        16,
        Some(&DownmixInput::Int(pcm)),
        analysis_frame_size,
        0,
        -2,
        st.channels as i32,
        0,
    );
    st.pcm_in = in_0;
    ret
}
/// Upstream C: src/opus_encoder.c:opus_encode_float
fn opus_encode_float(
    st: &mut Encoder,
    pcm: &[f32],
    analysis_frame_size: i32,
    data: &mut [u8],
) -> Result<i32, Error> {
    let Ok(frame_size) = frame_size_select(
        st.application,
        analysis_frame_size,
        st.variable_duration,
        st.fs,
    ) else {
        // Upstream's native encode clears the final range before it rejects the frame size.
        st.range_final = 0;
        return Err(Error::BadArg);
    };
    st.encode_native(
        pcm,
        frame_size,
        data,
        data.len() as i32,
        24,
        Some(&DownmixInput::Float(pcm)),
        analysis_frame_size,
        0,
        -2,
        st.channels as i32,
        1,
    )
}

/// Upstream C: src/opus_encoder.c:opus_encode24
fn opus_encode24(
    st: &mut Encoder,
    pcm: &[i32],
    analysis_frame_size: i32,
    data: &mut [u8],
) -> Result<i32, Error> {
    let frame_size = frame_size_select(
        st.application,
        analysis_frame_size,
        st.variable_duration,
        st.fs,
    )?;
    let vla = (frame_size * st.channels as i32) as usize;
    // The scratch leaves the encoder while the encoder reads it.
    let mut in_0 = mem::take(&mut st.pcm_in);
    grow(&mut in_0, vla);
    for i in 0..(frame_size * st.channels as i32) as usize {
        in_0[i] = 1.0f32 / 32768.0f32 / 256.0f32 * pcm[i] as f32;
    }
    let ret = st.encode_native(
        &in_0[..vla],
        frame_size,
        data,
        data.len() as i32,
        24,
        Some(&DownmixInput::Int24(pcm)),
        analysis_frame_size,
        0,
        -2,
        st.channels as i32,
        1,
    );
    st.pcm_in = in_0;
    ret
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;
    use crate::celt::bands::celt_lcg_rand;

    #[test]
    fn debug_output_holds_no_buffers() {
        let mut encoder =
            Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio).unwrap();
        encoder.encode(&[12_345; 960], &mut [0; 1500]).unwrap();
        let output = format!("{encoder:?}");
        let longest_list = output
            .split('[')
            .map(|rest| {
                rest.split([',', ']'])
                    .take_while(|item| item.trim().parse::<f64>().is_ok())
                    .count()
            })
            .max();

        assert!(output.starts_with("Encoder { "));
        assert!(longest_list <= Some(20), "{output}");
    }

    #[test]
    fn frame_size_select_restricted_silk_rejects_sub_10ms() {
        assert_eq!(
            frame_size_select(
                Application::RestrictedSilk,
                960,
                Some(FrameDuration::Ms5),
                48000,
            ),
            Err(Error::BadArg)
        );
        assert_eq!(
            frame_size_select(Application::Voip, 960, Some(FrameDuration::Ms5), 48000),
            Ok(240)
        );
        assert_eq!(
            frame_size_select(
                Application::RestrictedSilk,
                960,
                Some(FrameDuration::Ms10),
                48000,
            ),
            Ok(480)
        );
    }

    #[test]
    fn frame_size_select_maps_each_duration_to_its_samples() {
        let durations = [
            (FrameDuration::Ms2_5, 120),
            (FrameDuration::Ms5, 240),
            (FrameDuration::Ms10, 480),
            (FrameDuration::Ms20, 960),
            (FrameDuration::Ms40, 1920),
            (FrameDuration::Ms60, 2880),
            (FrameDuration::Ms80, 3840),
            (FrameDuration::Ms100, 4800),
            (FrameDuration::Ms120, 5760),
        ];
        for (duration, samples) in durations {
            assert_eq!(
                frame_size_select(Application::Audio, 5760, Some(duration), 48000),
                Ok(samples)
            );
        }
        assert_eq!(
            frame_size_select(Application::Audio, 960, None, 48000),
            Ok(960)
        );
    }

    #[test]
    fn frame_size_select_rejects_a_size_whose_duration_check_wraps() {
        assert_eq!(
            frame_size_select(Application::Audio, 1_073_741_864, None, 8000),
            Err(Error::BadArg)
        );
    }

    #[test]
    fn restricted_applications_set_expected_buffer_and_lookahead() {
        let enc_silk = Encoder::new(
            SampleRate::Hz48000,
            Channels::Stereo,
            Application::RestrictedSilk,
        )
        .unwrap();
        assert_eq!(enc_silk.encoder_buffer, 0);
        assert_eq!(enc_silk.lookahead(), 48000 / 400 + 48000 / 250);

        let enc_celt = Encoder::new(
            SampleRate::Hz48000,
            Channels::Stereo,
            Application::RestrictedCelt,
        )
        .unwrap();
        assert_eq!(enc_celt.encoder_buffer, 0);
        assert_eq!(enc_celt.lookahead(), 48000 / 400);

        let enc_audio =
            Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio).unwrap();
        assert_eq!(enc_audio.encoder_buffer, 48000 / 100);
        assert_eq!(enc_audio.lookahead(), 48000 / 400 + 48000 / 250);
    }

    #[test]
    fn set_bandwidth_auto_resets_silk_internal_rate_to_16k() {
        let mut enc =
            Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio).unwrap();
        enc.set_max_bandwidth(Bandwidth::Narrowband);
        assert_eq!(enc.silk_mode.max_internal_sample_rate, 8000);

        enc.set_bandwidth(None);
        assert_eq!(enc.silk_mode.max_internal_sample_rate, 16000);
    }

    #[test]
    fn set_application_rejects_restricted_modes_and_restricted_instances() {
        let mut enc =
            Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio).unwrap();
        assert_eq!(
            enc.set_application(Application::RestrictedSilk),
            Err(Error::BadArg)
        );
        assert_eq!(
            enc.set_application(Application::RestrictedCelt),
            Err(Error::BadArg)
        );

        let mut enc_restricted = Encoder::new(
            SampleRate::Hz48000,
            Channels::Stereo,
            Application::RestrictedSilk,
        )
        .unwrap();
        assert_eq!(
            enc_restricted.set_application(Application::Audio),
            Err(Error::BadArg)
        );
    }

    #[test]
    fn encoder_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Encoder>();
    }

    #[test]
    fn encode_rejects_a_partial_frame() {
        let mut enc =
            Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        assert_eq!(enc.encode(&[0; 961], &mut packet), Err(Error::BadArg));
        assert_eq!(
            enc.encode_float(&[0.0; 961], &mut packet),
            Err(Error::BadArg)
        );
        assert_eq!(enc.encode24(&[0; 961], &mut packet), Err(Error::BadArg));
        assert!(enc.encode(&[0; 960], &mut packet).is_ok());
    }

    #[test]
    fn encode_ignores_stale_scratch() {
        for (rate, channels, frame_size, complexity) in [
            (SampleRate::Hz48000, Channels::Stereo, 960, 10),
            (SampleRate::Hz48000, Channels::Stereo, 960, 5),
            (SampleRate::Hz48000, Channels::Stereo, 480, 8),
            (SampleRate::Hz48000, Channels::Stereo, 120, 10),
            (SampleRate::Hz48000, Channels::Mono, 960, 10),
            (SampleRate::Hz24000, Channels::Stereo, 240, 0),
            (SampleRate::Hz16000, Channels::Mono, 320, 5),
            #[cfg(feature = "qext")]
            (SampleRate::Hz96000, Channels::Stereo, 1920, 10),
        ] {
            let new_encoder = || {
                let mut enc = Encoder::new(rate, channels, Application::Audio).expect("encoder");
                enc.set_complexity(Complexity::try_from(complexity).expect("complexity"));
                #[cfg(feature = "qext")]
                enc.set_qext(Qext::Enabled);
                enc
            };
            let (mut clean, mut stale) = (new_encoder(), new_encoder());
            let mut seed = 1;
            let mut modes = Vec::new();
            for i in 0..80 {
                let bitrate = [400_000, 12_000, 36_000, 64_000][i / 5 % 4];
                let bitrate = Bitrate::try_from(bitrate).expect("bitrate");
                let input: Vec<f32> = (0..frame_size * channels as usize)
                    .map(|j| {
                        seed = celt_lcg_rand(seed);
                        let noise = seed as i32 as f32 / 2.0f32.powi(31);
                        let phase = (i * frame_size + j / channels as usize) % 200;
                        let pulses = phase as f32 / 400.0 - 0.25;
                        let burst = if i % 9 == 4 && j > frame_size / 2 {
                            0.5
                        } else {
                            0.01
                        };
                        let tone = (phase as f32 * TAU / 50.0).sin() / 4.0;
                        if i % 40 < 20 {
                            burst * noise + pulses
                        } else {
                            tone
                        }
                    })
                    .collect();
                let (mut expected, mut actual) = ([0; 1500], [0; 1500]);
                stale.celt_enc.scratch.fill(f32::NAN);
                clean.set_bitrate(bitrate);
                stale.set_bitrate(bitrate);
                assert_eq!(
                    stale.encode_float(&input, &mut actual),
                    clean.encode_float(&input, &mut expected)
                );
                assert_eq!(
                    actual, expected,
                    "frame {i} at {rate:?}, {frame_size} samples"
                );
                modes.push(stale.prev_mode);
            }
            assert!(
                modes.contains(&Some(Mode::CeltOnly)),
                "no CELT frame at {rate:?}"
            );
        }
    }

    #[cfg(feature = "dred")]
    #[test]
    fn dred_encoder_init_tracks_encoder_rate_and_channels() {
        let enc = Encoder::new(SampleRate::Hz24000, Channels::Stereo, Application::Audio).unwrap();
        assert_eq!(enc.dred_encoder.fs, 24000);
        assert_eq!(enc.dred_encoder.channels, 2);
    }

    #[cfg(all(feature = "dred", feature = "builtin-weights"))]
    #[test]
    fn dred_encoder_init_auto_loads_builtin_model() {
        let enc = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio).unwrap();
        assert!(enc.dred_encoder.loaded);
    }
}
