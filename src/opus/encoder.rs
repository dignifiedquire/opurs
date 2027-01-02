//! Opus encoder.
// Upstream C: `src/opus_encoder.c`

mod controls;

use alloc::{boxed::Box, vec, vec::Vec};
#[cfg(feature = "dred")]
use core::slice;
use core::{
    marker::PhantomData,
    mem,
    ops::{Deref, DerefMut},
};

use bytemuck::{Zeroable, zeroed_box};

#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_PACKET_SIZE_CAP;
#[cfg(feature = "dred")]
use crate::dnn::dred::config::DRED_MAX_FRAMES;
#[cfg(feature = "dred")]
use crate::dnn::dred::encoder::DredEncoder;
#[cfg(feature = "dred")]
use crate::opus::extensions::ExtensionData;
use crate::{
    arch::{Arch, select_arch},
    arithmetic::{Arithmetic, Float},
    celt,
    celt::{
        encoder::{AnalysisInfo, SilkInfo},
        math::{Q15ONE, exp2},
        pitch::inner_prod,
        range_coder::RangeCoder,
        rate_control::{bitrate_to_bits, bits_to_bitrate},
    },
    enums::{
        Application, Bandwidth, Bitrate, Channels, FrameDuration, InbandFec, Mode, SampleRate,
        Signal,
    },
    error::Error,
    float,
    opus::{
        activity::{PSEUDO_SNR_THRESHOLD, compute_frame_energy, is_digital_silence},
        analysis::TonalityAnalysisState,
        downmix::{AnalysisInput, DownmixInput, MixedChannels},
        fades::{gain_fade, stereo_fade},
        filters::{dc_reject, hp_cutoff},
        packet::{Framing, Toc},
        redundancy::{
            MAX_REDUNDANCY_BYTES, encode_celt_to_silk_redundancy, encode_silk_to_celt_redundancy,
        },
        repacketizer::{Fill, NO_EXTENSIONS, merge_packets, pad_packet},
        stereo_width::StereoWidthState,
    },
    silk,
    silk::{
        constants::DTX_ACTIVITY_THRESHOLD,
        encoder::{EncoderControl, Prefill},
        fixed_point::{fix_const, lin2log, log2lin},
        float::encoder_state::EncoderState,
        indices::SignalType,
        tuning_parameters::{VARIABLE_HP_MIN_CUTOFF_HZ, VARIABLE_HP_SMTH_COEF2},
        vad::OpusActivity,
    },
};

/// The largest packet a single frame can take.
// Upstream C: src/opus_encoder.c:packet_size_cap
#[cfg(not(feature = "qext"))]
pub(super) const MAX_FRAME_PACKET: usize = 1276;

// Upstream C: src/opus_encoder.c:packet_size_cap
#[cfg(feature = "qext")]
pub(super) const MAX_FRAME_PACKET: usize = QEXT_PACKET_SIZE_CAP as usize;

/// The most frames a call codes on their own, for 120 ms in frames of 20 ms.
const MAX_CODED_FRAMES: usize = 6;

/// Transition table for mono voice, in equivalent bitrates.
///
/// The first value of each pair is the middle (memoryless) threshold. The second
/// one is the hysteresis (difference with the middle). The first pair is between
/// narrowband and mediumband, the last one between superwideband and fullband.
// Upstream C: src/opus_encoder.c:mono_voice_bandwidth_thresholds
const MONO_VOICE_BANDWIDTH_THRESHOLDS: [i32; 8] = [9000, 700, 9000, 700, 13500, 1000, 14000, 2000];

/// The counterpart of [`MONO_VOICE_BANDWIDTH_THRESHOLDS`] for mono music.
// Upstream C: src/opus_encoder.c:mono_music_bandwidth_thresholds
const MONO_MUSIC_BANDWIDTH_THRESHOLDS: [i32; 8] = [9000, 700, 9000, 700, 11000, 1000, 12000, 2000];

/// The counterpart of [`MONO_VOICE_BANDWIDTH_THRESHOLDS`] for stereo voice.
// Upstream C: src/opus_encoder.c:stereo_voice_bandwidth_thresholds
const STEREO_VOICE_BANDWIDTH_THRESHOLDS: [i32; 8] =
    [9000, 700, 9000, 700, 13500, 1000, 14000, 2000];

/// The counterpart of [`MONO_VOICE_BANDWIDTH_THRESHOLDS`] for stereo music.
// Upstream C: src/opus_encoder.c:stereo_music_bandwidth_thresholds
const STEREO_MUSIC_BANDWIDTH_THRESHOLDS: [i32; 8] =
    [9000, 700, 9000, 700, 11000, 1000, 12000, 2000];

/// Threshold bitrate for switching between mono and stereo with voice, as an equivalent bitrate.
// Upstream C: src/opus_encoder.c:stereo_voice_threshold
const STEREO_VOICE_THRESHOLD: i32 = 19000;

/// Threshold bitrate for switching between mono and stereo with music, as an equivalent bitrate.
// Upstream C: src/opus_encoder.c:stereo_music_threshold
const STEREO_MUSIC_THRESHOLD: i32 = 17000;

/// Threshold bitrate for switching between SILK/hybrid and CELT-only, as an equivalent bitrate.
///
/// The rows are for mono and stereo, the columns for voice and music.
// Upstream C: src/opus_encoder.c:mode_thresholds
const MODE_THRESHOLDS: [[i32; 2]; 2] = [[64000, 10000], [44000, 10000]];

/// Whether a frame with NaN or an energy of 1e9 or more is coded as it is, or as silence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LoudInput {
    Keep,
    Silence,
}

/// A switch between SILK and CELT, coded with a redundant CELT frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ModeSwitch {
    None,
    FromCelt,
    ToCelt,
}

/// Whether a frame takes the DRED data of its packet.
#[cfg(feature = "dred")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DredData {
    Attach,
    Omit,
}

/// The large parts of the encoder state.
///
/// The struct lives in a single block on the heap, and [`Encoder::new`] fills it there.
#[derive(Clone, Copy, Debug, Zeroable)]
pub(crate) struct State<C = [EncoderState]>
where
    C: ?Sized,
{
    pub(crate) analysis: TonalityAnalysisState,
    pub(crate) silk_enc: silk::Encoder<C>,
}

// `Box::clone` copies from heap to heap only for a `Copy` type without type parameters. Any other
// type has the state on the stack in a debug build.
#[derive(Clone, Copy, Debug, Zeroable)]
pub(crate) struct MonoState(State<[EncoderState; 1]>);

#[derive(Clone, Copy, Debug, Zeroable)]
pub(crate) struct StereoState(State<[EncoderState; 2]>);

/// A block on the heap with the [`State`] for the channels of the input.
#[derive(Clone, Debug)]
pub(crate) enum StateBox {
    Mono(Box<MonoState>),
    Stereo(Box<StereoState>),
}

impl StateBox {
    fn new(channels: Channels) -> Self {
        match channels {
            Channels::Mono => Self::Mono(zeroed_box()),
            Channels::Stereo => Self::Stereo(zeroed_box()),
        }
    }
}

impl Deref for StateBox {
    type Target = State;

    fn deref(&self) -> &State {
        match self {
            Self::Mono(state) => &state.0,
            Self::Stereo(state) => &state.0,
        }
    }
}

impl DerefMut for StateBox {
    fn deref_mut(&mut self) -> &mut State {
        match self {
            Self::Mono(state) => &mut state.0,
            Self::Stereo(state) => &mut state.0,
        }
    }
}

#[derive(Clone, derive_more::Debug)]
#[repr(C)]
/// Contains the complete state of an Opus encoder.
///
/// It can be freely copied with `clone`.
///
/// # Creating an encoder
///
/// Since Opus is a stateful codec, the encoding process starts with creating an
/// encoder state. This can be done with [`Encoder::new`].
///
/// From this point, the encoder can be used for encoding an audio stream. An
/// encoder state **must not** be used for more than one stream at the same time.
/// Similarly, the encoder state **must not** be re-initialized for each frame.
/// [`Encoder::reset`] prepares it for another stream.
///
/// # Settings
///
/// It is possible to change some of the encoder's settings. All these settings
/// already default to the recommended value, so they should only be changed when
/// necessary. The most common settings one may want to change are:
///
/// ```
/// use opurs::{Application, Bitrate, Channels, Complexity, Encoder, SampleRate, Signal};
///
/// # let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip)?;
/// encoder.set_bitrate(Bitrate::try_from(32_000)?);
/// encoder.set_complexity(Complexity::try_from(10)?);
/// encoder.set_signal(Some(Signal::Voice));
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// where
///
/// - the bitrate is in bits per second (b/s)
/// - the complexity is a value from 0 to 10, where 0 is the lowest complexity and
///   10 is the highest
/// - the signal type is either `None` (default), [`Signal::Voice`], or
///   [`Signal::Music`]
///
/// This is the complete list of settings. Most settings can be changed at any time
/// during a stream. Only [`Encoder::set_application`] has to come before the first
/// frame.
///
/// | Setting | Default |
/// |---|---|
/// | [Bitrate](Encoder::set_bitrate) | 51 kb/s for mono and 99 kb/s for stereo, at 48 kHz with 20 ms frames |
/// | [Complexity](Encoder::set_complexity) | 9 of 10 |
/// | [Signal type](Encoder::set_signal) | Detected |
/// | [Rate control](Encoder::set_rate_control) | Variable bitrate with a constraint |
/// | [In-band FEC](Encoder::set_inband_fec) | Off |
/// | [Expected packet loss](Encoder::set_packet_loss) | 0 percent |
/// | [Discontinuous transmission](Encoder::set_dtx) | Off |
/// | [Widest bandwidth](Encoder::set_max_bandwidth) | 20 kHz |
/// | [Fixed bandwidth](Encoder::set_bandwidth) | None, the encoder chooses |
/// | [Fixed channel count](Encoder::set_force_channels) | None, the encoder chooses |
/// | [Frame duration](Encoder::set_frame_duration) | That of the input |
/// | [Input bit depth](Encoder::set_lsb_depth) | 24 bits |
/// | [Prediction between frames](Encoder::set_prediction) | On |
/// | [Phase inversion](Encoder::set_phase_inversion) | On |
/// | Quality extension (feature `qext`) | Off |
/// | DRED duration (feature `dred`) | 0, without DRED |
///
/// Calls over a network with losses need two settings together, the expected
/// packet loss and in-band forward error correction (FEC). A packet of speech then
/// also holds a second copy of the packet before it.
///
/// # Encoding
///
/// To encode a frame, [`Encoder::encode`], [`Encoder::encode24`] or
/// [`Encoder::encode_float`] must be called with exactly one frame (2.5, 5, 10,
/// 20, 40, 60, 80, 100 or 120 ms) of audio data:
///
/// ```
/// # use opurs::{Application, Channels, Encoder, SampleRate};
/// # let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)?;
/// # let audio_frame = [0i16; 2 * 960];
/// # let mut packet = [0u8; 4000];
/// let len = encoder.encode(&audio_frame, &mut packet)?;
/// # assert!(len <= packet.len());
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// where
///
/// - `audio_frame` is the audio data in `i16` (24-bit values in `i32` for
///   `encode24`, or `f32` for `encode_float`). Its length is the duration of the
///   frame in samples (per channel), times the number of channels
/// - `packet` is the byte array to which the compressed data is written. Its
///   length is the maximum number of bytes that can be written in the packet (4000
///   bytes is recommended). Do not use it to control VBR target bitrate, instead
///   use [`Encoder::set_bitrate`]
///
/// The calls return the number of bytes actually written to the packet. If the
/// return value is 2 bytes or less, then the packet does not need to be
/// transmitted (DTX).
///
/// A frame has one of these sizes:
///
/// | Duration in ms | 2.5 | 5 | 10 | 20 | 40 | 60 | 80 | 100 | 120 |
/// |---|---|---|---|---|---|---|---|---|---|
/// | Samples per channel at 48 kHz | 120 | 240 | 480 | 960 | 1920 | 2880 | 3840 | 4800 | 5760 |
///
/// 20 ms suits most uses. The samples of a stereo frame are interleaved, with the
/// left one first.
///
/// 4000 bytes have room for 60 ms at any bitrate, except with the quality
/// extension. The encoder lowers the quality to fit a shorter array.
///
/// The receiver needs the length of each packet, and the packets in their order.
/// It fills the time of a packet that was not transmitted with
/// [`Input::Lost`](crate::Input::Lost).
///
/// # The end of a stream
///
/// The codec delays the audio by [`Encoder::lookahead`] samples per channel. A
/// recording therefore needs as many samples of silence after its end, and then
/// zeros up to a full frame.
///
/// # Examples
///
/// This example encodes a recording, with silence after its end:
///
/// ```
/// use opurs::{Application, Bitrate, Channels, Encoder, SampleRate};
///
/// let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)?;
/// encoder.set_bitrate(Bitrate::try_from(96_000)?);
///
/// // A second of audio, with the left sample before the right one.
/// let mut pcm = vec![0i16; 2 * 48_000];
/// pcm.resize(pcm.len() + 2 * encoder.lookahead(), 0);
/// pcm.resize(pcm.len().next_multiple_of(2 * 960), 0);
///
/// let mut packets = Vec::new();
/// let mut output = [0u8; 4000];
/// for frame in pcm.chunks_exact(2 * 960) {
///     let len = encoder.encode(frame, &mut output)?;
///     packets.push(output[..len].to_vec());
/// }
/// assert_eq!(packets.len(), 51);
/// # Ok::<(), opurs::Error>(())
/// ```
// Upstream C: include/opus.h:OpusEncoder
#[doc(alias = "OpusEncoder")]
pub struct Encoder<A: Arithmetic = Float> {
    #[debug(skip)]
    arithmetic: PhantomData<A>,
    #[debug(skip)]
    pub(crate) state: StateBox,
    #[debug(skip)]
    pub(crate) celt_enc: celt::Encoder,
    #[debug(skip)]
    pub(crate) silk_mode: EncoderControl,
    pub(crate) application: Application,
    pub(crate) channels: Channels,
    /// Delay compensation of 4 ms, in samples per channel.
    ///
    /// It has 2.5 ms for SILK's extra look-ahead, and 1.5 ms for SILK resamplers and
    /// stereo prediction.
    pub(crate) delay_compensation: usize,
    pub(crate) force_channels: Option<Channels>,
    pub(crate) signal_type: Option<Signal>,
    pub(crate) user_bandwidth: Option<Bandwidth>,
    pub(crate) max_bandwidth: Bandwidth,
    pub(crate) user_forced_mode: Option<Mode>,
    pub(crate) voice_ratio: Option<u8>,
    pub(crate) fs: u32,
    pub(crate) use_vbr: bool,
    pub(crate) vbr_constraint: bool,
    pub(crate) variable_duration: Option<FrameDuration>,
    pub(crate) bitrate_bps: u32,
    pub(crate) user_bitrate_bps: Bitrate,
    pub(crate) lsb_depth: u8,
    pub(crate) encoder_buffer: usize,
    pub(crate) lfe: bool,
    pub(crate) arch: Arch,
    /// General DTX for both SILK and CELT.
    pub(crate) use_dtx: bool,
    pub(crate) fec_config: InbandFec,
    pub(crate) stream_channels: Channels,
    pub(crate) hybrid_stereo_width_q14: i16,
    pub(crate) variable_hp_smth2_q15: i32,
    pub(crate) prev_hb_gain: f32,
    #[debug(skip)]
    pub(crate) hp_mem: [f32; 4],
    pub(crate) mode: Mode,
    pub(crate) prev_mode: Option<Mode>,
    pub(crate) prev_channels: Option<Channels>,
    pub(crate) prev_framesize: usize,
    pub(crate) bandwidth: Bandwidth,
    /// Bandwidth determined automatically from the rate (before any other adjustment).
    pub(crate) auto_bandwidth: Option<Bandwidth>,
    pub(crate) silk_bw_switch: bool,
    pub(crate) first: bool,
    /// DTX is in progress: the next inactive frame would be dropped.
    pub(crate) in_dtx: bool,
    /// Previous frame was dropped by DTX.
    pub(crate) prev_dtx: bool,
    /// Energy mask for surround encoding (set by multistream encoder).
    /// `energy_masking_len == 0` means no mask is active.
    #[debug(skip)]
    pub(crate) energy_masking: [f32; 2 * 21],
    pub(crate) energy_masking_len: usize,
    #[debug(skip)]
    pub(crate) width_mem: StereoWidthState,
    pub(crate) detected_bandwidth: Option<Bandwidth>,
    pub(crate) nb_no_activity_ms_q1: u32,
    pub(crate) peak_signal_energy: f32,
    pub(crate) nonfinal_frame: bool,
    pub(crate) range_final: u32,
    #[cfg(feature = "dred")]
    #[debug(skip)]
    pub(crate) dred_encoder: DredEncoder,
    #[cfg(feature = "dred")]
    pub(crate) dred_duration: usize,
    #[cfg(feature = "dred")]
    pub(crate) dred_q0: usize,
    #[cfg(feature = "dred")]
    pub(crate) dred_d_q: usize,
    #[cfg(feature = "dred")]
    pub(crate) dred_qmax: usize,
    #[cfg(feature = "dred")]
    pub(crate) dred_target_chunks: usize,
    /// Activity memory for DRED encoder (2.5ms resolution).
    /// Size: DRED_MAX_FRAMES * 4 = 416 bytes.
    #[cfg(feature = "dred")]
    #[debug(skip)]
    pub(crate) activity_mem: [u8; DRED_MAX_FRAMES * 4],
    #[cfg(feature = "qext")]
    pub(crate) enable_qext: bool,
    /// The last `encoder_buffer` samples of each channel after the high-pass filter, and room for
    /// the 2.5 ms of the CELT prefill.
    #[debug(skip)]
    pub(crate) delay_buffer: Vec<f32>,
    /// The input of an integer encode call, converted to float.
    #[debug(skip)]
    pcm_in: Vec<f32>,
    /// The delayed and filtered input of a single frame.
    #[debug(skip)]
    pcm_buf: Vec<f32>,
    /// The frames of a packet coded as several frames.
    #[debug(skip)]
    tmp_data: Vec<u8>,
    /// A copy of the packet that gets padding.
    #[debug(skip)]
    pad_data: Vec<u8>,
}

/// Grows `buf` to exactly `len` elements if it is shorter.
fn grow<T: Copy + Default>(buf: &mut Vec<T>, len: usize) {
    if buf.len() < len {
        buf.reserve_exact(len - buf.len());
        buf.resize(len, T::default());
    }
}

/// Returns the activity of a frame before its analysis, with digital silence as inactive.
fn initial_activity(pcm: &[f32], lsb_depth: u8) -> OpusActivity {
    if is_digital_silence(pcm, lsb_depth) {
        OpusActivity::Inactive
    } else {
        OpusActivity::Undecided
    }
}

/// Keeps the end of the (delay-compensated) input for the next frame.
///
/// `pcm_buf` has the delay, and then the `frame_len` new samples of all channels.
// Upstream C: src/opus_encoder.c:update_delay_buffer
fn update_delay_buffer(delay_buffer: &mut [f32], pcm_buf: &[f32], frame_len: usize) {
    if let Some(kept) = delay_buffer.len().checked_sub(pcm_buf.len()) {
        delay_buffer.copy_within(frame_len..frame_len + kept, 0);
        delay_buffer[kept..].copy_from_slice(pcm_buf);
    } else {
        delay_buffer.copy_from_slice(&pcm_buf[pcm_buf.len() - delay_buffer.len()..]);
    }
}

/// Sets the CELT bitrate, unless it is invalid.
fn set_celt_bitrate(celt_enc: &mut celt::Encoder, bitrate: i32) {
    // Upstream ignores the status of the request.
    let _ = Bitrate::try_from(bitrate).and_then(|bitrate| celt_enc.set_bitrate(bitrate));
}

impl Encoder {
    /// Creates an encoder state.
    ///
    /// - `sample_rate`: Sampling rate of the input signal.
    /// - `channels`: Number of channels (1 or 2) in the input signal.
    /// - `application`: Coding mode.
    ///
    /// There are three coding modes, and [`Application`] describes two more for experts:
    ///
    /// - [`Application::Voip`] gives best quality at a given bitrate for voice signals.
    ///   It enhances the input signal by high-pass filtering. Optionally it includes
    ///   in-band forward error correction to protect against packet loss. Use this mode
    ///   for typical VoIP applications. Because of the enhancement, even at high
    ///   bitrates the output may sound different from the input.
    /// - [`Application::Audio`] gives best quality at a given bitrate for most
    ///   non-voice signals like music. Use this mode for music and mixed (music/voice)
    ///   content, broadcast, and applications requiring less than 15 ms of coding
    ///   delay.
    /// - [`Application::RestrictedLowDelay`] configures low-delay mode that disables the
    ///   speech-optimized mode in exchange for slightly reduced delay. This mode can
    ///   only be set on a newly initialized or freshly reset encoder because it changes
    ///   the codec delay. This is useful when the caller knows that the
    ///   speech-optimized modes will not be needed (use with caution).
    ///
    /// Regardless of the sampling rate and number of channels selected, the Opus
    /// encoder can switch to a lower audio bandwidth or number of channels if the
    /// bitrate selected is too low. This also means that it is safe to always use
    /// 48 kHz stereo input and let the encoder optimize the encoding.
    ///
    /// The decoder can use another sampling rate and number of channels.
    ///
    /// # Errors
    ///
    /// Returns no error today, because every combination of arguments is valid.
    // Upstream C: src/opus_encoder.c:opus_encoder_init
    #[doc(alias = "opus_encoder_create")]
    #[doc(alias = "opus_encoder_init")]
    pub fn new(
        sample_rate: SampleRate,
        channels: Channels,
        application: Application,
    ) -> Result<Self, Error> {
        Self::with_arithmetic(Float, sample_rate, channels, application)
    }
}

impl<A: Arithmetic> Encoder<A> {
    /// Creates an encoder state that computes with `arithmetic`.
    ///
    /// The other arguments and the errors are as for [`new`](Encoder::new).
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        channels: Channels,
        application: Application,
    ) -> Result<Self, Error> {
        let _ = arithmetic;
        let fs = sample_rate as u32;
        let arch = select_arch();
        let encoder_buffer = if application != Application::RestrictedCelt
            && application != Application::RestrictedSilk
        {
            fs as usize / 100
        } else {
            0
        };
        let mut state = StateBox::new(channels);
        // Build silk encoder state
        let mut silk_mode = EncoderControl::default();
        state.silk_enc.reset(arch, &mut silk_mode);
        silk_mode.n_channels_api = channels as usize;
        silk_mode.n_channels_internal = channels as usize;
        silk_mode.api_sample_rate = fs;
        silk_mode.max_internal_sample_rate = 16000;
        silk_mode.min_internal_sample_rate = 8000;
        silk_mode.desired_internal_sample_rate = 16000;
        silk_mode.payload_size_ms = 20;
        silk_mode.bit_rate = 25000;
        silk_mode.packet_loss_percentage = 0;
        silk_mode.complexity = 9;
        silk_mode.use_in_band_fec = false;
        silk_mode.use_dred = false;
        silk_mode.use_dtx = false;
        silk_mode.use_cbr = false;
        silk_mode.reduced_dependency = false;

        // Build CELT encoder state
        let mut celt_enc = celt::Encoder::new(fs, channels as usize, arch)?;
        celt_enc.signalling = false;
        celt_enc.complexity = silk_mode.complexity;

        // Build analysis state
        state.analysis.init(fs);

        let st = Self {
            arithmetic: PhantomData,
            state,
            celt_enc,
            silk_mode,
            application,
            channels,
            delay_compensation: fs as usize / 250,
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
            bitrate_bps: 3000 + fs * channels as u32,
            user_bitrate_bps: Bitrate::Auto,
            lsb_depth: 24,
            encoder_buffer,
            lfe: false,
            arch,
            use_dtx: false,
            fec_config: InbandFec::Disabled,
            stream_channels: channels,
            hybrid_stereo_width_q14: ((1) << 14) as i16,
            variable_hp_smth2_q15: lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) << 8,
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
            prev_dtx: false,
            energy_masking: [0.0; 2 * 21],
            energy_masking_len: 0,
            width_mem: StereoWidthState::default(),
            detected_bandwidth: None,
            nb_no_activity_ms_q1: 0,
            peak_signal_energy: 0.0,
            nonfinal_frame: false,
            range_final: 0,
            #[cfg(feature = "dred")]
            dred_encoder: DredEncoder::new(),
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
            delay_buffer: vec![0.0; (encoder_buffer + fs as usize / 400) * channels as usize],
            // C keeps these buffers on the stack. Each one grows to the largest frame or packet
            // coded.
            pcm_in: Vec::new(),
            pcm_buf: Vec::new(),
            tmp_data: Vec::new(),
            pad_data: Vec::new(),
        };
        #[cfg(feature = "dred")]
        let st = {
            let mut st = st;
            st.dred_encoder.init(fs, channels as usize);
            st
        };
        Ok(st)
    }

    /// Encodes an Opus frame, and returns the length of the encoded packet in bytes.
    ///
    /// - `pcm`: Input signal (interleaved if 2 channels). This must contain
    ///   `frame_size * channels` samples, where `channels` is the number of channels
    ///   of the encoder. `frame_size` is the number of samples per channel in the
    ///   input signal, and must be an Opus frame size for the encoder's sampling
    ///   rate. For example, at 48 kHz the permitted values are 120, 240, 480, 960,
    ///   1920, 2880, 3840, 4800 and 5760. Passing in a duration of less than 10 ms
    ///   (480 samples at 48 kHz) will prevent the encoder from using the LPC or
    ///   hybrid modes.
    /// - `output`: Output payload. Its length may be used to impose an upper limit on
    ///   the instant bitrate, but should not be used as the only bitrate control. Use
    ///   [`Encoder::set_bitrate`] to control the bitrate.
    ///
    /// A frame with a sum of squares of 1e9 or more after the high-pass filter, with
    /// full scale as 1.0, is coded as silence. `i16` samples reach this only after
    /// samples far above full scale in [`encode_float`](Self::encode_float), because
    /// the filter continues from frame to frame.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `pcm` holds no valid frame or `output` is
    /// empty, and [`Error::BufferTooSmall`] for a 100 ms frame with a single
    /// byte of `output`.
    ///
    /// The length of `pcm` has to be a multiple of the channel count.
    // Upstream C: src/opus_encoder.c:opus_encode
    #[doc(alias = "opus_encode")]
    pub fn encode(&mut self, pcm: &[i16], output: &mut [u8]) -> Result<usize, Error> {
        A::encode(self, pcm, output)
    }

    /// Encodes an Opus frame from floating point input, and returns the packet length in bytes.
    ///
    /// - `pcm`: Input in float format (interleaved if 2 channels), with a normal range
    ///   of +/-1.0. Samples with a range beyond +/-1.0 are supported but will be
    ///   clipped by decoders using the integer API and should only be used if it is
    ///   known that the far end supports extended dynamic range. The number of samples
    ///   is as for [`encode`](Self::encode).
    /// - `output`: Output payload, as for [`encode`](Self::encode).
    ///
    /// The LPC and hybrid modes clip samples beyond +/-1.0 in the encoder. A frame
    /// with a NaN, or with a sum of squares of 1e9 or more after the high-pass
    /// filter, is coded as silence.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`encode`](Self::encode).
    // Upstream C: src/opus_encoder.c:opus_encode_float
    #[doc(alias = "opus_encode_float")]
    pub fn encode_float(&mut self, pcm: &[f32], output: &mut [u8]) -> Result<usize, Error> {
        A::encode_float(self, pcm, output)
    }

    /// Encodes an Opus frame from 24-bit input, and returns the packet length in bytes.
    ///
    /// - `pcm`: Input signal (interleaved if 2 channels) representing (or slightly
    ///   exceeding) 24-bit values, as [`Decoder::decode24`](crate::Decoder::decode24)
    ///   returns them. The number of samples is as for [`encode`](Self::encode).
    /// - `output`: Output payload, as for [`encode`](Self::encode).
    ///
    /// The rule for silence is that of [`encode`](Self::encode). At up to 48 kHz,
    /// `i32` samples alone do not reach its limit.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`encode`](Self::encode).
    // Upstream C: src/opus_encoder.c:opus_encode24
    #[doc(alias = "opus_encode24")]
    pub fn encode24(&mut self, pcm: &[i32], output: &mut [u8]) -> Result<usize, Error> {
        A::encode24(self, pcm, output)
    }

    /// Resets the codec state to be equivalent to a freshly initialized state.
    ///
    /// This should be called when switching streams in order to prevent the back to
    /// back decoding from giving different results from one at a time decoding. The
    /// settings stay, except the DRED duration, which goes back to 0.
    /// [`Encoder::set_application`] can change the application again.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_RESET_STATE")]
    pub fn reset(&mut self) {
        let mut dummy = EncoderControl::default();
        self.state.analysis.reset();
        self.hp_mem = [0.0; 4];
        self.prev_mode = None;
        self.prev_channels = None;
        self.prev_framesize = 0;
        self.auto_bandwidth = None;
        self.silk_bw_switch = false;
        self.in_dtx = false;
        self.prev_dtx = false;
        self.energy_masking = [0.0; 2 * 21];
        self.energy_masking_len = 0;
        self.width_mem = StereoWidthState::default();
        self.delay_buffer.fill(0.0);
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
        self.state.silk_enc.reset(self.arch, &mut dummy);
        self.stream_channels = self.channels;
        self.hybrid_stereo_width_q14 = ((1) << 14) as i16;
        self.prev_hb_gain = Q15ONE;
        self.first = true;
        self.mode = Mode::Hybrid;
        self.bandwidth = Bandwidth::Fullband;
        self.variable_hp_smth2_q15 = lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) << 8;
        #[cfg(feature = "dred")]
        self.dred_encoder.reset();
    }
}

impl Encoder {
    pub(crate) fn encode_i16(&mut self, pcm: &[i16], output: &mut [u8]) -> Result<usize, Error> {
        let analysis_frame_size = self.channels.frame_size(pcm.len())?;
        let frame_size = frame_size_select(
            self.application,
            analysis_frame_size,
            self.variable_duration,
            self.fs,
        )?;
        let vla = frame_size * self.channels as usize;
        // The scratch leaves the encoder while the encoder reads it.
        let mut in_0 = mem::take(&mut self.pcm_in);
        grow(&mut in_0, vla);
        for (y, &x) in in_0[..vla].iter_mut().zip(&pcm[..vla]) {
            *y = 1.0f32 / 32768.0f32 * i32::from(x) as f32;
        }
        let ret = self.encode_native(
            &in_0[..vla],
            output,
            &AnalysisInput {
                samples: DownmixInput::Int(pcm),
                channels: self.channels as usize,
                mixed: MixedChannels::All,
            },
            LoudInput::Silence,
        );
        self.pcm_in = in_0;
        ret
    }

    pub(crate) fn encode_f32(&mut self, pcm: &[f32], output: &mut [u8]) -> Result<usize, Error> {
        let analysis_frame_size = self.channels.frame_size(pcm.len())?;
        let Ok(frame_size) = frame_size_select(
            self.application,
            analysis_frame_size,
            self.variable_duration,
            self.fs,
        ) else {
            // Upstream's native encode clears the final range before it rejects the frame size.
            self.range_final = 0;
            return Err(Error::BadArg);
        };
        self.encode_native(
            &pcm[..frame_size * self.channels as usize],
            output,
            &AnalysisInput {
                samples: DownmixInput::Float(pcm),
                channels: self.channels as usize,
                mixed: MixedChannels::All,
            },
            LoudInput::Silence,
        )
    }

    pub(crate) fn encode_i24(&mut self, pcm: &[i32], output: &mut [u8]) -> Result<usize, Error> {
        let analysis_frame_size = self.channels.frame_size(pcm.len())?;
        let frame_size = frame_size_select(
            self.application,
            analysis_frame_size,
            self.variable_duration,
            self.fs,
        )?;
        let vla = frame_size * self.channels as usize;
        // The scratch leaves the encoder while the encoder reads it.
        let mut in_0 = mem::take(&mut self.pcm_in);
        grow(&mut in_0, vla);
        for (y, &x) in in_0[..vla].iter_mut().zip(&pcm[..vla]) {
            *y = 1.0f32 / 32768.0f32 / 256.0f32 * x as f32;
        }
        let ret = self.encode_native(
            &in_0[..vla],
            output,
            &AnalysisInput {
                samples: DownmixInput::Int24(pcm),
                channels: self.channels as usize,
                mixed: MixedChannels::All,
            },
            LoudInput::Silence,
        );
        self.pcm_in = in_0;
        ret
    }

    /// Emits 'PLC' frames, because the space is too low to do something useful.
    ///
    /// The packet has no audio, and the decoder conceals it.
    // Upstream C: src/opus_encoder.c:opus_encode_native
    #[cold]
    #[inline(never)]
    fn encode_low_bitrate_frame(
        &mut self,
        data: &mut [u8],
        max_data_bytes: usize,
        mut frame_rate: u32,
    ) -> Result<usize, Error> {
        // Upstream also maps a mode and bandwidth of 0 here. Neither typed field can hold 0.
        let mut tocmode = self.mode;
        let mut bw = self.bandwidth;
        let mut packet_code: u8 = 0;
        let mut num_multiframes: u8 = 0;
        if frame_rate > 100 {
            tocmode = Mode::CeltOnly;
        }
        if frame_rate == 25 && tocmode != Mode::SilkOnly {
            frame_rate = 50;
            packet_code = 1;
        }
        if frame_rate <= 16 {
            // SILK takes a frame of 60 ms, two of 40 ms or two of 60 ms. Any other packet takes
            // frames of 20 ms.
            if data.len() == 1 || tocmode == Mode::SilkOnly && frame_rate != 10 {
                tocmode = Mode::SilkOnly;
                packet_code = u8::from(frame_rate <= 12);
                frame_rate = if frame_rate == 12 { 25 } else { 16 };
            } else {
                num_multiframes = (50 / frame_rate) as u8;
                frame_rate = 50;
                packet_code = 3;
            }
        }
        if tocmode == Mode::SilkOnly && bw > Bandwidth::Wideband {
            bw = Bandwidth::Wideband;
        } else if tocmode == Mode::CeltOnly && bw == Bandwidth::Mediumband {
            bw = Bandwidth::Narrowband;
        } else if tocmode == Mode::Hybrid && bw <= Bandwidth::Superwideband {
            bw = Bandwidth::Superwideband;
        }
        data[0] = Toc::new(tocmode, frame_rate, bw, self.stream_channels).0 | packet_code;
        let mut ret = if packet_code <= 1 { 1 } else { 2 };
        let max_data_bytes = max_data_bytes.max(ret);
        if packet_code == 3 {
            data[1] = num_multiframes;
        }
        if !self.use_vbr {
            pad_packet(
                &mut data[..max_data_bytes],
                ret,
                max_data_bytes,
                Fill::Length,
                NO_EXTENSIONS,
                &mut self.pad_data,
            )
            .map_err(|_| Error::InternalError)?;
            ret = max_data_bytes;
        }
        Ok(ret)
    }

    /// Resets SILK for a switch from CELT.
    // Upstream C: src/opus_encoder.c:opus_encode_native
    #[cold]
    #[inline(never)]
    fn init_silk_after_celt(&mut self) {
        self.state
            .silk_enc
            .reset(self.arch, &mut EncoderControl::default());
    }

    /// Grows the scratch for a call of `frame_size` samples per channel, in any mode.
    ///
    /// `out_data_bytes` is the length of the output. Later calls with the same sizes
    /// and settings never allocate.
    fn reserve_scratch(&mut self, frame_size: usize, out_data_bytes: usize) {
        let channels = self.channels as usize;
        let fs = self.fs as usize;
        // A single frame lasts at most 60 ms.
        let frame = frame_size.min(fs / 50 * 3);
        grow(
            &mut self.pcm_buf,
            (self.delay_compensation + frame) * channels,
        );
        // A call over 20 ms can code several frames. At any bitrate they fit in the output buffer
        // and in `6 * MAX_FRAME_PACKET` bytes.
        if frame_size > fs / 50 {
            let budget = out_data_bytes.min(6 * MAX_FRAME_PACKET);
            grow(&mut self.tmp_data, budget);
        }
        #[cfg(feature = "dred")]
        let pads_dred = self.dred_duration > 0;
        #[cfg(not(feature = "dred"))]
        let pads_dred = false;
        if !self.use_vbr || pads_dred {
            self.pad_data
                .reserve_exact(MAX_FRAME_PACKET.saturating_sub(self.pad_data.len()));
        }
    }

    // Upstream C: src/opus_encoder.c:opus_encode_native
    pub(crate) fn encode_native(
        &mut self,
        pcm: &[f32],
        data: &mut [u8],
        analysis_input: &AnalysisInput<'_>,
        loud_input: LoudInput,
    ) -> Result<usize, Error> {
        let channels = self.channels as usize;
        let frame_size = pcm.len() / channels;
        let fs = self.fs as usize;
        let mut prefill = Prefill::Off;
        let mut switch = ModeSwitch::None;
        // The probability of voice in Q7.
        let mut voice_est: i32;
        let mut equiv_rate: i32;
        let mut curr_bandwidth: Bandwidth;
        let mut max_data_bytes: usize;
        let mut analysis_info = AnalysisInfo::default();
        let mut analysis_read_bak = None;

        #[cfg(feature = "qext")]
        let packet_size_cap = if self.enable_qext {
            MAX_FRAME_PACKET
        } else {
            1276
        };
        #[cfg(not(feature = "qext"))]
        let packet_size_cap = MAX_FRAME_PACKET;
        // A call codes at most 6 frames.
        max_data_bytes = (packet_size_cap * 6).min(data.len());
        self.range_final = 0;
        if frame_size == 0 || max_data_bytes == 0 {
            return Err(Error::BadArg);
        }
        // Only a packet with a frame count in its second byte can hold 100 ms.
        if max_data_bytes == 1 && fs == frame_size * 10 {
            return Err(Error::BufferTooSmall);
        }
        self.reserve_scratch(frame_size, data.len());
        let lsb_depth = analysis_input.samples.lsb_depth().min(self.lsb_depth);
        let celt_mode = self.celt_enc.mode;
        let activity = initial_activity(pcm, lsb_depth);
        let is_silence = activity == OpusActivity::Inactive;
        if self.silk_mode.complexity >= 7
            && self.fs >= 16000
            && self.fs <= 48000
            && self.application != Application::RestrictedSilk
        {
            analysis_read_bak = Some((
                self.state.analysis.read_pos,
                self.state.analysis.read_subframe,
            ));
            // The scratch belongs to the CELT encoder, which starts no frame before the analysis
            // ends and reads nothing from before its own call.
            analysis_info = self.state.analysis.run(
                celt_mode,
                analysis_input,
                frame_size,
                lsb_depth,
                &mut self.celt_enc.scratch,
            );
        } else if self.state.analysis.initialized {
            self.state.analysis.reset();
        }
        // A silent frame keeps the ratio of the last frame, unless the analysis has a new one.
        if !is_silence {
            self.voice_ratio = None;
        }
        self.detected_bandwidth = None;
        if analysis_info.valid {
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
                self.voice_ratio =
                    u8::try_from(float::floorf(0.5 + (100.0 * (1.0 - prob))) as i32).ok();
            }
            let analysis_bandwidth = analysis_info.bandwidth;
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
        if (!analysis_info.valid || analysis_info.activity_probability > DTX_ACTIVITY_THRESHOLD)
            && !is_silence
        {
            let energy = compute_frame_energy(pcm, self.arch);
            let decayed = 0.999f32 * self.peak_signal_energy;
            self.peak_signal_energy = if decayed > energy { decayed } else { energy };
        }
        let stereo_width: f32 =
            if self.channels == Channels::Stereo && self.force_channels != Some(Channels::Mono) {
                self.width_mem.update(pcm, self.fs)
            } else {
                0 as f32
            };
        self.bitrate_bps = self.user_bitrate(frame_size, max_data_bytes);
        let frame_rate = self.fs / frame_size as u32;
        if !self.use_vbr {
            let bits = bitrate_to_bits(self.bitrate_bps, self.fs, frame_size);
            let bytes = ((bits + 4) as usize / 8).min(max_data_bytes);
            self.bitrate_bps = bits_to_bitrate(8 * bytes as u32, self.fs, frame_size);
            // A rate below one byte per packet still gets a packet.
            max_data_bytes = bytes.max(1);
        }
        // Allocate some of the bits to DRED if needed.
        #[cfg(feature = "dred")]
        let dred_bitrate_bps = {
            let dbr = self.compute_dred_bitrate(frame_size);
            self.bitrate_bps -= dbr;
            dbr
        };
        if max_data_bytes < 3
            || self.bitrate_bps < 3 * frame_rate * 8
            || frame_rate < 50
                && (max_data_bytes as u32 * frame_rate < 300 || self.bitrate_bps < 2400)
        {
            return self.encode_low_bitrate_frame(data, max_data_bytes, frame_rate);
        }
        let max_rate = bits_to_bitrate(8 * max_data_bytes as u32, self.fs, frame_size);
        equiv_rate = self.compute_equiv_rate(self.channels, frame_rate, None);
        if self.signal_type == Some(Signal::Voice) {
            voice_est = 127;
        } else if self.signal_type == Some(Signal::Music) {
            voice_est = 0;
        } else if let Some(voice_ratio) = self.voice_ratio {
            voice_est = (i32::from(voice_ratio) * 327) >> 8;
            // `Audio` is never more than 90 percent sure of voice.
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
        equiv_rate = self.compute_equiv_rate(self.stream_channels, frame_rate, None);
        // SILK decides on DTX if the encoder cannot, because its complexity or sample rate rules
        // out the analysis.
        self.silk_mode.use_dtx = self.use_dtx && !(analysis_info.valid || is_silence);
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
            // SILK has useful features for calls, such as in-band FEC.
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
            // FEC needs SILK, and so does its DTX below.
            if self.silk_mode.use_in_band_fec
                && i32::from(self.silk_mode.packet_loss_percentage) > (128 - voice_est) >> 4
                && (self.fec_config != InbandFec::EnabledWithoutSilkSwitch || voice_est > 25)
            {
                self.mode = Mode::SilkOnly;
            }
            if self.silk_mode.use_dtx && voice_est > 100 {
                self.mode = Mode::SilkOnly;
            }
            // DTX would drop the frame that switches the mode.
            if let Some(prev_mode) = self.prev_mode
                && self.in_dtx
            {
                self.mode = if prev_mode == Mode::CeltOnly {
                    Mode::CeltOnly
                } else {
                    Mode::SilkOnly
                };
            }
            let min_rate = if frame_rate > 50 { 9000 } else { 6000 };
            if max_data_bytes < bitrate_to_bits(min_rate, self.fs, frame_size) as usize / 8 {
                self.mode = Mode::CeltOnly;
            }
        }
        // SILK has no frames below 10 ms.
        if self.mode != Mode::CeltOnly && frame_size < fs / 100 {
            self.mode = Mode::CeltOnly;
        }
        if self.lfe && self.application != Application::RestrictedSilk {
            self.mode = Mode::CeltOnly;
        }
        if let Some(prev_mode) = self.prev_mode
            && (self.mode != Mode::CeltOnly && prev_mode == Mode::CeltOnly
                || self.mode == Mode::CeltOnly && prev_mode != Mode::CeltOnly)
        {
            if self.mode != Mode::CeltOnly {
                switch = ModeSwitch::FromCelt;
            } else if frame_size >= fs / 100
                && self.compute_redundancy_bytes(max_data_bytes, frame_rate) != 0
            {
                // The frame stays in its old mode, and its redundant part starts CELT.
                self.mode = prev_mode;
                switch = ModeSwitch::ToCelt;
            }
        }
        if self.stream_channels == Channels::Mono
            && self.prev_channels == Some(Channels::Stereo)
            && !self.silk_mode.to_mono
            && self.mode != Mode::CeltOnly
            && self.prev_mode != Some(Mode::CeltOnly)
        {
            // A last stereo frame lets SILK fade to mono smoothly.
            self.silk_mode.to_mono = true;
            self.stream_channels = Channels::Stereo;
        } else {
            self.silk_mode.to_mono = false;
        }
        equiv_rate = self.compute_equiv_rate(self.stream_channels, frame_rate, Some(self.mode));
        if self.mode != Mode::CeltOnly && self.prev_mode == Some(Mode::CeltOnly) {
            self.init_silk_after_celt();
            prefill = Prefill::On;
        }
        if self.mode == Mode::CeltOnly || self.first || self.silk_mode.allow_bandwidth_switch {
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
            for i in 0..8 {
                bandwidth_thresholds[i] = music_bandwidth_thresholds[i]
                    + ((voice_est
                        * voice_est
                        * (voice_bandwidth_thresholds[i] - music_bandwidth_thresholds[i]))
                        >> 14);
            }
            loop {
                let entry = 2 * (bandwidth as usize - Bandwidth::Mediumband as usize);
                let mut threshold_0: i32 = bandwidth_thresholds[entry];
                let hysteresis: i32 = bandwidth_thresholds[entry + 1];
                if !self.first {
                    if self
                        .auto_bandwidth
                        .is_some_and(|auto_bandwidth| auto_bandwidth >= bandwidth)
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
            // The bitrate alone never selects mediumband.
            if bandwidth == Bandwidth::Mediumband {
                bandwidth = Bandwidth::Wideband;
            }
            self.auto_bandwidth = Some(bandwidth);
            self.bandwidth = bandwidth;
            // Hybrid frames wait until SILK is in wideband and its variable low-pass is off.
            if !self.first
                && self.mode != Mode::CeltOnly
                && !self.silk_mode.in_wb_mode_without_variable_lp
                && self.bandwidth > Bandwidth::Wideband
            {
                self.bandwidth = Bandwidth::Wideband;
            }
        }
        self.bandwidth = self.bandwidth.min(self.max_bandwidth);
        if let Some(user_bandwidth) = self.user_bandwidth {
            self.bandwidth = user_bandwidth;
        }
        // Hybrid frames are not safe at such a low maximum rate.
        if self.mode != Mode::CeltOnly && max_rate < 15000 {
            self.bandwidth = self.bandwidth.min(Bandwidth::Wideband);
        }
        // The input has no frequencies above half its sample rate.
        if self.fs <= 24000 && self.bandwidth > Bandwidth::Superwideband {
            self.bandwidth = Bandwidth::Superwideband;
        }
        if self.fs <= 16000 && self.bandwidth > Bandwidth::Wideband {
            self.bandwidth = Bandwidth::Wideband;
        }
        if self.fs <= 12000 && self.bandwidth > Bandwidth::Mediumband {
            self.bandwidth = Bandwidth::Mediumband;
        }
        if self.fs <= 8000 && self.bandwidth > Bandwidth::Narrowband {
            self.bandwidth = Bandwidth::Narrowband;
        }
        if let Some(detected_bandwidth) = self.detected_bandwidth
            && self.user_bandwidth.is_none()
        {
            // The detection can be wrong, so it limits the bandwidth less at higher rates. SILK
            // does not go below wideband here, because such switches need redundant frames.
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
            let detected_bandwidth = detected_bandwidth.max(min_detected_bandwidth);
            self.detected_bandwidth = Some(detected_bandwidth);
            self.bandwidth = self.bandwidth.min(detected_bandwidth);
        }
        self.silk_mode.lbrr_coded = self.decide_fec(equiv_rate);
        if self.application != Application::RestrictedSilk {
            self.celt_enc.lsb_depth = lsb_depth;
        }
        // CELT has no mediumband.
        if self.mode == Mode::CeltOnly && self.bandwidth == Bandwidth::Mediumband {
            self.bandwidth = Bandwidth::Wideband;
        }
        if self.lfe {
            self.bandwidth = Bandwidth::Narrowband;
        }
        curr_bandwidth = self.bandwidth;
        if self.application == Application::RestrictedSilk && curr_bandwidth > Bandwidth::Wideband {
            self.bandwidth = Bandwidth::Wideband;
            curr_bandwidth = Bandwidth::Wideband;
        }
        // This must not switch to or from CELT, because the code above depends on that choice.
        if self.mode == Mode::SilkOnly && curr_bandwidth > Bandwidth::Wideband {
            self.mode = Mode::Hybrid;
        }
        if self.mode == Mode::Hybrid && curr_bandwidth <= Bandwidth::Wideband {
            self.mode = Mode::SilkOnly;
        }
        // CELT rejects a bitrate of 500 or less.
        if self.mode == Mode::Hybrid {
            let bitrate = self.bitrate_bps as i32;
            if bitrate - self.compute_silk_rate_for_hybrid(bitrate, frame_size) <= 500 {
                self.mode = Mode::SilkOnly;
                self.bandwidth = Bandwidth::Wideband;
            }
        }
        // Frames over 60 ms, and hybrid or CELT frames over 20 ms, are coded as several frames.
        if frame_size > fs / 50 && self.mode != Mode::SilkOnly || frame_size > 3 * fs / 50 {
            // SILK codes 80 ms as 2 frames of 40 ms, 120 ms as 2 of 60 ms and 100 ms as 5 of 20 ms.
            let enc_frame_size = if self.mode == Mode::SilkOnly {
                if frame_size == 2 * fs / 25 {
                    fs / 25
                } else if frame_size == 3 * fs / 25 {
                    3 * fs / 50
                } else {
                    fs / 50
                }
            } else {
                fs / 50
            };
            let nb_frames = frame_size / enc_frame_size;
            if let Some(bak) = analysis_read_bak {
                // Rewind the analysis to the first frame, so it is read one frame at a time.
                (
                    self.state.analysis.read_pos,
                    self.state.analysis.read_subframe,
                ) = bak;
            }
            // The worst cases are code 2 with different sizes for 2 frames, and code 3 VBR.
            let max_header_bytes = if nb_frames == 2 {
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
            let Some(max_len_sum) = (nb_frames + max_data_bytes).checked_sub(max_header_bytes)
            else {
                return Err(Error::InternalError);
            };
            let mut scratch = mem::take(&mut self.tmp_data);
            let tmp_data_len = max_len_sum.min(scratch.len());
            let tmp_data = &mut scratch[..tmp_data_len];
            let bak_to_mono = self.silk_mode.to_mono;
            // C never restores force_channels after a multiframe packet.
            if bak_to_mono {
                self.force_channels = Some(Channels::Mono);
            } else {
                self.prev_channels = Some(self.stream_channels);
            }
            let mut tot_size = 0;
            let mut dtx_count = 0;
            let mut frame_lens = [0; MAX_CODED_FRAMES];
            // The scratch returns to the encoder on every exit from the loop.
            let frames = 'frames: {
                for i in 0..nb_frames {
                    // DRED goes into the first non-DTX frame.
                    #[cfg(feature = "dred")]
                    let dred_data = if i == 0 || i == dtx_count {
                        DredData::Attach
                    } else {
                        DredData::Omit
                    };
                    self.silk_mode.to_mono = false;
                    self.nonfinal_frame = i < nb_frames - 1;
                    // A switch from CELT happens on the first frame, and one to CELT on the last.
                    let frame_switch = match switch {
                        ModeSwitch::FromCelt if i == 0 => switch,
                        ModeSwitch::ToCelt if i == nb_frames - 1 => switch,
                        _ => ModeSwitch::None,
                    };
                    let bits = bitrate_to_bits(self.bitrate_bps, self.fs, enc_frame_size);
                    let mut curr_max = (bits as usize / 8).min(max_len_sum / nb_frames);
                    #[cfg(feature = "dred")]
                    {
                        let dred_bits = bitrate_to_bits(dred_bitrate_bps, self.fs, frame_size);
                        let dred_bytes = dred_bits as usize / 8;
                        curr_max = curr_max.min(max_len_sum.saturating_sub(dred_bytes) / nb_frames);
                        if dred_data == DredData::Attach {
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
                    if curr_max == 0 {
                        break 'frames Err(Error::InternalError);
                    }
                    if analysis_read_bak.is_some() {
                        analysis_info = self.state.analysis.get_info(enc_frame_size);
                    }
                    let frame_len = enc_frame_size * channels;
                    let frame_pcm = &pcm[i * frame_len..(i + 1) * frame_len];
                    let Ok(tmp_len) = self.encode_frame_native(
                        frame_pcm,
                        &mut tmp_data[tot_size..tot_size + curr_max],
                        loud_input,
                        #[cfg(feature = "dred")]
                        dred_data,
                        #[cfg(feature = "dred")]
                        dred_bitrate_bps,
                        &analysis_info,
                        initial_activity(frame_pcm, lsb_depth),
                        frame_switch,
                        prefill,
                        equiv_rate,
                    ) else {
                        // Upstream reports any failure of a single frame as an internal error.
                        break 'frames Err(Error::InternalError);
                    };
                    if tmp_len == 1 {
                        dtx_count += 1;
                    }
                    frame_lens[i] = tmp_len;
                    tot_size += tmp_len;
                }
                Ok(())
            };
            self.tmp_data = scratch;
            frames?;
            let ret = merge_packets(
                &self.tmp_data,
                &frame_lens[..nb_frames],
                &mut data[..max_data_bytes],
                Framing::Standard,
                if !self.use_vbr && dtx_count != nb_frames {
                    Fill::Length
                } else {
                    Fill::Extensions
                },
            );
            self.silk_mode.to_mono = bak_to_mono;
            ret.map_err(|_| Error::InternalError)
        } else {
            self.encode_frame_native(
                pcm,
                &mut data[..max_data_bytes],
                loud_input,
                #[cfg(feature = "dred")]
                DredData::Attach,
                #[cfg(feature = "dred")]
                dred_bitrate_bps,
                &analysis_info,
                activity,
                switch,
                prefill,
                equiv_rate,
            )
        }
    }

    // Upstream C: src/opus_encoder.c:opus_encode_frame_native
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    fn encode_frame_native(
        &mut self,
        pcm: &[f32],
        data: &mut [u8],
        loud_input: LoudInput,
        #[cfg(feature = "dred")] dred_data: DredData,
        #[cfg(feature = "dred")] dred_bitrate_bps: u32,
        analysis_info: &AnalysisInfo,
        mut activity: OpusActivity,
        switch: ModeSwitch,
        mut prefill: Prefill,
        equiv_rate: i32,
    ) -> Result<usize, Error> {
        let channels = self.channels as usize;
        let frame_size = pcm.len() / channels;
        let fs = self.fs as usize;
        let mut redundancy = switch != ModeSwitch::None;
        let mut celt_to_silk = switch == ModeSwitch::FromCelt;
        let mut ret = 0;
        let mut start_band = 0;
        let mut redundancy_bytes = 0;
        let mut nb_compr_bytes: usize;
        let mut redundant_rng: u32 = 0;
        let mut hb_gain: f32;
        let orig_max_data_bytes = data.len();
        let max_data_bytes = orig_max_data_bytes.min(1276);
        self.range_final = 0;
        let celt_mode = self.celt_enc.mode;
        let mut curr_bandwidth = self.bandwidth;
        let delay_compensation = if self.application == Application::RestrictedLowDelay
            || self.application == Application::RestrictedCelt
            || self.application == Application::RestrictedSilk
        {
            0
        } else {
            self.delay_compensation
        };
        let total_buffer = delay_compensation;
        let frame_rate = self.fs / frame_size as u32;
        // Digital silence is inactive already.
        if activity == OpusActivity::Undecided {
            if analysis_info.valid {
                activity = OpusActivity::from(
                    analysis_info.activity_probability >= DTX_ACTIVITY_THRESHOLD,
                );
                if activity == OpusActivity::Inactive {
                    let noise_energy = compute_frame_energy(pcm, self.arch);
                    activity = OpusActivity::from(
                        self.peak_signal_energy < PSEUDO_SNR_THRESHOLD * noise_energy,
                    );
                }
            } else if self.mode == Mode::CeltOnly {
                let noise_energy = compute_frame_energy(pcm, self.arch);
                // Boosting peak energy a bit because we didn't just average the active frames.
                activity = OpusActivity::from(
                    self.peak_signal_energy < PSEUDO_SNR_THRESHOLD * 0.5 * noise_energy,
                );
            }
        }
        // The last frame switched the bandwidth of SILK, so CELT covers the start of this one.
        if self.silk_bw_switch {
            redundancy = true;
            celt_to_silk = true;
            self.silk_bw_switch = false;
            prefill = Prefill::KeepLowPass;
        }
        if self.mode == Mode::CeltOnly {
            redundancy = false;
        }
        if redundancy {
            redundancy_bytes = self.compute_redundancy_bytes(max_data_bytes, frame_rate);
            redundancy = redundancy_bytes != 0;
        }
        if self.application == Application::RestrictedSilk {
            redundancy = false;
            redundancy_bytes = 0;
        }
        // This cannot go below 0. Every accepted bitrate gives a frame 24 bits or more, and a
        // redundant frame leaves at least 19 bytes of the packet.
        let bits_target = (8 * (max_data_bytes - redundancy_bytes) as u32).min(bitrate_to_bits(
            self.bitrate_bps,
            self.fs,
            frame_size,
        )) - 8;
        // CELT sets the code 3 bits of the TOC byte when it adds QEXT data.
        let (toc, payload) = data.split_at_mut(1);
        toc[0] = 0;
        let mut enc = RangeCoder::new_encoder(payload);
        let pcm_buf_len = (total_buffer + frame_size) * channels;
        // The filtered input follows the samples of the delay buffer.
        let out_off = total_buffer * channels;
        let pcm_buf = &mut self.pcm_buf[..pcm_buf_len];
        {
            let src_off = (self.encoder_buffer - total_buffer) * channels;
            pcm_buf[..out_off].copy_from_slice(&self.delay_buffer[src_off..src_off + out_off]);
        }
        let hp_freq_smth1: i32 = if self.mode == Mode::CeltOnly {
            lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) << 8
        } else {
            self.state.silk_enc.channel_state[0]
                .common
                .variable_hp_smth1_q15
        };
        self.variable_hp_smth2_q15 = (i64::from(self.variable_hp_smth2_q15)
            + ((i64::from(hp_freq_smth1 - self.variable_hp_smth2_q15)
                * i64::from(fix_const!(f64::from(VARIABLE_HP_SMTH_COEF2), 16) as i16))
                >> 16)) as i32;
        let cutoff_hz: i32 = log2lin(self.variable_hp_smth2_q15 >> 8);
        {
            #[cfg(feature = "qext")]
            let skip_hp = self.enable_qext;
            #[cfg(not(feature = "qext"))]
            let skip_hp = false;
            if self.application == Application::Voip {
                hp_cutoff(
                    pcm,
                    cutoff_hz,
                    &mut pcm_buf[out_off..],
                    &mut self.hp_mem,
                    channels,
                    self.fs,
                );
            } else if skip_hp {
                // A change of the QEXT setting between frames can cause a glitch here.
                pcm_buf[out_off..].copy_from_slice(pcm);
            } else {
                dc_reject(
                    pcm,
                    3,
                    &mut pcm_buf[out_off..],
                    &mut self.hp_mem,
                    channels,
                    self.fs,
                );
            }
        }
        if loud_input == LoudInput::Silence {
            let filtered = &mut pcm_buf[out_off..];
            let sum: f32 = inner_prod(filtered, filtered, filtered.len(), self.arch);
            if sum >= 1e9f32 || sum.is_nan() {
                filtered.fill(0.0);
                self.hp_mem[3_usize] = 0 as f32;
                self.hp_mem[2_usize] = self.hp_mem[3_usize];
                self.hp_mem[1_usize] = self.hp_mem[2_usize];
                self.hp_mem[0_usize] = self.hp_mem[1_usize];
            }
        }
        // DRED takes the input before SILK runs, because DTX can end the frame there.
        #[cfg(feature = "dred")]
        {
            if self.dred_duration > 0 && self.dred_encoder.loaded {
                let frame_size_400hz = frame_size * 400 / fs;
                self.dred_encoder.compute_latents(
                    &pcm_buf[out_off..],
                    frame_size,
                    total_buffer,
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
            let total_bit_rate = bits_to_bitrate(bits_target, self.fs, frame_size) as i32;
            if self.mode == Mode::Hybrid {
                self.silk_mode.bit_rate =
                    self.compute_silk_rate_for_hybrid(total_bit_rate, frame_size);
                // The high band fades out as its bitrate falls.
                if self.energy_masking_len == 0 {
                    celt_rate = total_bit_rate - self.silk_mode.bit_rate;
                    hb_gain = Q15ONE - exp2(-celt_rate as f32 * (1.0f32 / 1024f32));
                }
            } else {
                self.silk_mode.bit_rate = total_bit_rate;
            }
            if self.energy_masking_len > 0 && self.use_vbr && !self.lfe {
                let mut mask_sum: f32 = 0 as f32;
                let mut masking_depth: f32;
                let mut rate_offset: i32;
                let mut end = 17;
                let mut srate: i16 = 16000;
                if self.bandwidth == Bandwidth::Narrowband {
                    end = 13;
                    srate = 8000;
                } else if self.bandwidth == Bandwidth::Mediumband {
                    end = 15;
                    srate = 12000;
                }
                for c in 0..channels {
                    for i in 0..end {
                        let em_val = self.energy_masking[21 * c + i];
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
                    }
                }
                masking_depth = mask_sum / end as f32 * channels as f32;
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
            self.silk_mode.payload_size_ms = 1000 * frame_size as u32 / self.fs;
            self.silk_mode.n_channels_api = channels;
            self.silk_mode.n_channels_internal = self.stream_channels as usize;
            if curr_bandwidth == Bandwidth::Narrowband {
                self.silk_mode.desired_internal_sample_rate = 8000;
            } else if curr_bandwidth == Bandwidth::Mediumband {
                self.silk_mode.desired_internal_sample_rate = 12000;
            } else {
                debug_assert!(self.mode == Mode::Hybrid || curr_bandwidth == Bandwidth::Wideband);
                self.silk_mode.desired_internal_sample_rate = 16000;
            }
            // In hybrid frames, SILK stays in wideband at any bitrate.
            if self.mode == Mode::Hybrid {
                self.silk_mode.min_internal_sample_rate = 16000;
            } else {
                self.silk_mode.min_internal_sample_rate = 8000;
            }
            self.silk_mode.max_internal_sample_rate = 16000;
            if self.mode == Mode::SilkOnly {
                let mut effective_max_rate =
                    bits_to_bitrate(8 * max_data_bytes as u32, self.fs, frame_size);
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
            self.silk_mode.use_cbr = !self.use_vbr;
            self.silk_mode.max_bits = (max_data_bytes - 1) as i32 * 8;
            // The position of the redundant frame takes a bit, and in hybrid frames its flag and
            // size take at most 20 more.
            if redundancy && redundancy_bytes >= 2 {
                self.silk_mode.max_bits -= redundancy_bytes as i32 * 8 + 1;
                if self.mode == Mode::Hybrid {
                    self.silk_mode.max_bits -= 20;
                }
            }
            if self.silk_mode.use_cbr {
                #[cfg(feature = "dred")]
                let switch_silk_to_vbr = self.mode == Mode::Hybrid || dred_bitrate_bps > 0;
                #[cfg(not(feature = "dred"))]
                let switch_silk_to_vbr = self.mode == Mode::Hybrid;
                if switch_silk_to_vbr {
                    // When we have non-SILK data to encode, switch SILK to VBR with cap.
                    // Any variations will be absorbed by CELT and/or DRED. SILK can take up to a
                    // quarter of their bits.
                    let silk_bits = self.silk_mode.bit_rate * frame_size as i32 / self.fs as i32;
                    let other_bits = 0.max(self.silk_mode.max_bits - silk_bits);
                    self.silk_mode.max_bits = 0.max(self.silk_mode.max_bits - other_bits * 3 / 4);
                    self.silk_mode.use_cbr = false;
                }
            } else if self.mode == Mode::Hybrid {
                let max_bit_rate = self.compute_silk_rate_for_hybrid(
                    self.silk_mode.max_bits * self.fs as i32 / frame_size as i32,
                    frame_size,
                );
                let max_bit_rate = u32::try_from(max_bit_rate).unwrap_or(0);
                self.silk_mode.max_bits = bitrate_to_bits(max_bit_rate, self.fs, frame_size) as i32;
            }
            if prefill != Prefill::Off && self.application != Application::RestrictedSilk {
                let prefill_offset =
                    channels * (self.encoder_buffer - self.delay_compensation - fs / 400);
                // The fade-in keeps SILK from coding a discontinuity. Its position leaves no gap
                // before the redundant CELT frame. Only the CELT prefill below reads `delay_buffer`
                // again before it is overwritten.
                gain_fade(
                    &mut self.delay_buffer[prefill_offset..prefill_offset + fs / 400 * channels],
                    0 as f32,
                    Q15ONE,
                    channels,
                    celt_mode.window,
                    self.fs,
                );
                self.delay_buffer[..prefill_offset].fill(0.0);
                // As in C, an error of the prefill has no effect.
                let _ = self.state.silk_enc.encode(
                    &mut self.silk_mode,
                    &self.delay_buffer[..self.encoder_buffer * channels],
                    self.encoder_buffer,
                    None,
                    prefill,
                    activity,
                );
                // The encode call below must not switch a second time.
                self.silk_mode.opus_can_switch = false;
            }
            let n_bytes = self
                .state
                .silk_enc
                .encode(
                    &mut self.silk_mode,
                    &self.pcm_buf[out_off..pcm_buf_len],
                    frame_size,
                    Some(&mut enc),
                    Prefill::Off,
                    activity,
                )
                .map_err(|_| Error::InternalError)?;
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
            // DTX would drop the frame that switches the bandwidth.
            self.silk_mode.opus_can_switch =
                self.silk_mode.switch_ready && !self.nonfinal_frame && !self.in_dtx;

            if activity == OpusActivity::Undecided {
                activity =
                    OpusActivity::from(self.silk_mode.signal_type != SignalType::NoVoiceActivity);
                #[cfg(feature = "dred")]
                for i in 0..frame_size * 400 / fs {
                    self.activity_mem[i] = activity as u8;
                }
            }
            if n_bytes == 0 {
                // CELT misses this frame, so the next one restarts it as after a SILK frame.
                update_delay_buffer(
                    &mut self.delay_buffer[..self.encoder_buffer * channels],
                    &self.pcm_buf[..pcm_buf_len],
                    frame_size * channels,
                );
                self.prev_mode = Some(Mode::SilkOnly);
                self.prev_dtx = true;
                self.range_final = 0;
                data[0] = Toc::new(self.mode, frame_rate, curr_bandwidth, self.stream_channels).0;
                return Ok(1);
            }
            if self.silk_mode.opus_can_switch {
                if self.application != Application::RestrictedSilk {
                    redundancy_bytes = self.compute_redundancy_bytes(max_data_bytes, frame_rate);
                    redundancy = redundancy_bytes != 0;
                }
                celt_to_silk = false;
                self.silk_bw_switch = true;
            }
        }
        let endband = match curr_bandwidth {
            Bandwidth::Narrowband => 13,
            Bandwidth::Mediumband | Bandwidth::Wideband => 17,
            Bandwidth::Superwideband => 19,
            Bandwidth::Fullband => 21,
        };
        self.celt_enc.end = endband;
        self.celt_enc.stream_channels = self.stream_channels as usize;
        self.celt_enc.bitrate = -1;
        if self.mode != Mode::SilkOnly {
            let mut celt_pred: f32 = 2_f32;
            // The decoder has no frame to predict from at the start and after a dropped frame.
            if self.silk_mode.reduced_dependency || self.first || self.prev_dtx {
                celt_pred = 0 as f32;
            }
            let celt_pred_i = celt_pred as i32;
            self.celt_enc.disable_pf = celt_pred_i <= 1;
            self.celt_enc.force_intra = celt_pred_i == 0;
        }
        let pcm_buf = &mut self.pcm_buf[..pcm_buf_len];
        let prefill_len = channels * fs / 400;
        let (delay_buffer, tmp_prefill) = self
            .delay_buffer
            .split_at_mut(self.encoder_buffer * channels);
        if self.mode != Mode::SilkOnly
            && self
                .prev_mode
                .is_some_and(|prev_mode| prev_mode != self.mode)
        {
            let src_off = (self.encoder_buffer - total_buffer - fs / 400) * channels;
            tmp_prefill.copy_from_slice(&delay_buffer[src_off..src_off + prefill_len]);
        }
        update_delay_buffer(delay_buffer, pcm_buf, frame_size * channels);
        // The fades come after the copy into `delay_buffer`, because they must not reach SILK.
        if self.prev_hb_gain < Q15ONE || hb_gain < Q15ONE {
            gain_fade(
                &mut pcm_buf[..frame_size * channels],
                self.prev_hb_gain,
                hb_gain,
                channels,
                celt_mode.window,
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
            stereo_fade(
                &mut pcm_buf[..2 * frame_size],
                g1,
                g2,
                celt_mode.window,
                self.fs,
            );
            self.hybrid_stereo_width_q14 = self.silk_mode.stereo_width_q14 as i16;
        }
        if self.mode != Mode::CeltOnly
            && enc.used_bits() + 17 + 20 * usize::from(self.mode == Mode::Hybrid)
                <= 8 * (max_data_bytes - 1)
        {
            // In SILK frames, the length of the packet implies the redundant frame.
            if self.mode == Mode::Hybrid {
                enc.encode_bit_logp(redundancy, 12);
            }
            if redundancy {
                enc.encode_bit_logp(celt_to_silk, 1);
                let tell = enc.used_bits();
                // The length takes 8 bits, and CELT needs a few as well.
                let max_redundancy = if self.mode == Mode::Hybrid {
                    max_data_bytes - 1 - ((tell + 8 + 3 + 7) >> 3)
                } else {
                    max_data_bytes - 1 - ((tell + 7) >> 3)
                };
                redundancy_bytes = redundancy_bytes
                    .min(max_redundancy)
                    .clamp(2, MAX_REDUNDANCY_BYTES);
                if self.mode == Mode::Hybrid {
                    enc.encode_uint((redundancy_bytes - 2) as u32, 256);
                }
            }
        } else {
            redundancy = false;
        }
        if !redundancy {
            self.silk_bw_switch = false;
            redundancy_bytes = 0;
        }
        if self.mode != Mode::CeltOnly {
            start_band = 17;
        }
        if self.mode == Mode::SilkOnly {
            ret = enc.used_bits().div_ceil(8);
            enc.finish();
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
                let dred_bits = bitrate_to_bits(dred_bitrate_bps, self.fs, frame_size);
                let dred_bytes = dred_bits as usize / 8;
                // Allow CELT to steal up to 25% of the remaining bits.
                let mut max_celt_bytes = nb_compr_bytes.saturating_sub(dred_bytes * 3 / 4);
                // But try to give CELT at least 5 bytes to prevent a mismatch with
                // the redundancy signaling.
                max_celt_bytes = max_celt_bytes.max(enc.used_bits().div_ceil(8) + 5);
                // Subject to the original max.
                nb_compr_bytes = nb_compr_bytes.min(max_celt_bytes);
            }
            enc.shrink(nb_compr_bytes);
        }
        if redundancy || self.mode != Mode::SilkOnly {
            self.celt_enc.analysis = *analysis_info;
        }
        if self.mode == Mode::Hybrid {
            self.celt_enc.silk_info = SilkInfo {
                signal_type: self.silk_mode.signal_type,
                offset: self.silk_mode.offset,
            };
        }
        // Temporary buffer for redundancy data, written back into data[] after enc is dropped.
        let mut redundancy_tmp = [0u8; MAX_REDUNDANCY_BYTES];
        let redundancy_tmp = &mut redundancy_tmp[..redundancy_bytes];
        // Where to copy redundancy_tmp into data[] (offset from data start). 0 = no copy needed.
        let mut redundancy_copy_off: usize = 0;
        if redundancy && celt_to_silk {
            redundant_rng = encode_celt_to_silk_redundancy(
                &mut self.celt_enc,
                pcm_buf,
                redundancy_tmp,
                self.fs,
            )?;
            redundancy_copy_off = 1 + nb_compr_bytes;
        }
        self.celt_enc.start = start_band;
        if self.mode != Mode::SilkOnly {
            // C configures VBR before the prefill, so the prefill updates the VBR state.
            self.celt_enc.vbr = self.use_vbr;
            if self.mode == Mode::Hybrid {
                if self.use_vbr {
                    set_celt_bitrate(
                        &mut self.celt_enc,
                        (self.bitrate_bps as i32 - self.silk_mode.bit_rate).max(501),
                    );
                    self.celt_enc.constrained_vbr = false;
                }
            } else if self.use_vbr {
                self.celt_enc.vbr = true;
                self.celt_enc.constrained_vbr = self.vbr_constraint;
                set_celt_bitrate(&mut self.celt_enc, self.bitrate_bps as i32);
            }
            // With DRED in CBR mode, CELT runs VBR and DRED fills the remaining bytes.
            #[cfg(feature = "dred")]
            if !self.use_vbr && self.dred_duration > 0 {
                let mut celt_bitrate = self.bitrate_bps as i32;
                self.celt_enc.vbr = true;
                self.celt_enc.constrained_vbr = false;
                if self.mode == Mode::Hybrid {
                    celt_bitrate = (celt_bitrate - self.silk_mode.bit_rate).max(501);
                }
                set_celt_bitrate(&mut self.celt_enc, celt_bitrate);
            }
            if self
                .prev_mode
                .is_some_and(|prev_mode| prev_mode != self.mode)
            {
                let mut dummy_0: [u8; 2] = [0; 2];
                self.celt_enc.reset();
                // Upstream ignores the result of the prefill.
                let _ = self.celt_enc.encode(
                    tmp_prefill,
                    fs / 400,
                    &mut dummy_0,
                    2,
                    None,
                    #[cfg(feature = "qext")]
                    None,
                );
                self.celt_enc.disable_pf = true;
                self.celt_enc.force_intra = true;
            }
            // Otherwise SILK has used up the packet, and the decoder only conceals the frame.
            if enc.used_bits() <= 8 * nb_compr_bytes {
                #[cfg(feature = "qext")]
                if self.mode == Mode::CeltOnly {
                    self.celt_enc.enable_qext = self.enable_qext;
                }
                let result = self.celt_enc.encode(
                    pcm_buf,
                    frame_size,
                    &mut [],
                    nb_compr_bytes as i32,
                    Some(&mut enc),
                    #[cfg(feature = "qext")]
                    Some(&mut toc[0]),
                );
                #[cfg(feature = "qext")]
                {
                    self.celt_enc.enable_qext = false;
                }
                ret = result.map_err(|_| Error::InternalError)?;
                if redundancy && celt_to_silk && self.mode == Mode::Hybrid && nb_compr_bytes != ret
                {
                    // Redundancy data will be copied from redundancy_tmp to data[1+ret..]
                    // after enc is dropped.
                    redundancy_copy_off = 1 + ret;
                }
            }
        }
        // Outside the SILK-only mode upstream reports CELT's final range, with the QEXT coder's
        // range folded in. It keeps CELT's previous range when no budget was left for CELT.
        let frame_rng = if self.mode == Mode::SilkOnly {
            enc.rng()
        } else {
            self.celt_enc.rng
        };
        if redundancy && !celt_to_silk {
            if self.mode == Mode::Hybrid {
                nb_compr_bytes = ret;
                enc.shrink(nb_compr_bytes);
            }
            redundant_rng = encode_silk_to_celt_redundancy(
                &mut self.celt_enc,
                &pcm_buf[channels * (frame_size - fs / 200 - fs / 400)..],
                redundancy_tmp,
                channels,
                self.fs,
            )?;
            redundancy_copy_off = 1 + nb_compr_bytes;
        }
        let enc_tell = enc.used_bits();
        // `enc` borrows `data` up to here, so the redundant frame is copied only now.
        if redundancy_copy_off > 0 {
            data[redundancy_copy_off..redundancy_copy_off + redundancy_bytes]
                .copy_from_slice(redundancy_tmp);
        }
        data[0] |= Toc::new(self.mode, frame_rate, curr_bandwidth, self.stream_channels).0;
        self.range_final = frame_rng ^ redundant_rng;
        if switch == ModeSwitch::ToCelt {
            self.prev_mode = Some(Mode::CeltOnly);
        } else {
            self.prev_mode = Some(self.mode);
        }
        self.prev_channels = Some(self.stream_channels);
        self.prev_framesize = frame_size;
        self.first = false;
        self.prev_dtx = false;
        if self.use_dtx && !self.silk_mode.use_dtx {
            if self.decide_dtx_mode(activity, 2 * 1000 * frame_size as u32 / self.fs) {
                self.prev_dtx = true;
                self.range_final = 0;
                data[0] = Toc::new(self.mode, frame_rate, curr_bandwidth, self.stream_channels).0;
                return Ok(1);
            }
        } else {
            self.nb_no_activity_ms_q1 = 0;
            self.in_dtx = false;
        }
        // SILK rarely uses more than its bits. A payload of one byte makes the decoder conceal the
        // frame.
        if enc_tell > (max_data_bytes - 1) * 8 {
            if max_data_bytes < 2 {
                return Err(Error::BufferTooSmall);
            }
            data[1] = 0;
            ret = 1;
            self.range_final = 0;
        } else if self.mode == Mode::SilkOnly && !redundancy {
            // The range decoder reads zeros past the end, so a SILK packet needs none there. CELT
            // needs the exact length for its bit allocation.
            while ret > 2 && data[ret] == 0 {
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
            use crate::dnn::dred::config::{
                DRED_EXPERIMENTAL_BYTES, DRED_EXPERIMENTAL_VERSION, DRED_EXTENSION_ID,
                DRED_MAX_DATA_SIZE, DRED_MIN_BYTES, DRED_NUM_REDUNDANCY_FRAMES,
            };

            if self.dred_duration > 0 && self.dred_encoder.loaded && dred_data == DredData::Attach {
                let mut buf = [0u8; DRED_MAX_DATA_SIZE];
                let mut dred_chunks =
                    ((self.dred_duration + 5) / 4).min(DRED_NUM_REDUNDANCY_FRAMES / 2);
                if self.use_vbr {
                    dred_chunks = dred_chunks.min(self.dred_target_chunks);
                }
                // Remaining space for DRED, accounting for 3 extra bytes for code 3,
                // padding length, and extension number.
                let mut dred_bytes_left =
                    DRED_MAX_DATA_SIZE.min(orig_max_data_bytes.saturating_sub(ret + 3));
                // Account for the extra bytes required to signal large padding length.
                dred_bytes_left -= (dred_bytes_left + 1 + DRED_EXPERIMENTAL_BYTES) / 255;
                // Check whether we actually have something to encode.
                if dred_chunks >= 1 && dred_bytes_left >= DRED_MIN_BYTES + DRED_EXPERIMENTAL_BYTES {
                    // Add temporary extension type and version bytes.
                    buf[0] = b'D';
                    buf[1] = DRED_EXPERIMENTAL_VERSION as u8;
                    let dred_bytes = self.dred_encoder.encode_payload(
                        &mut buf[DRED_EXPERIMENTAL_BYTES..],
                        dred_chunks,
                        dred_bytes_left - DRED_EXPERIMENTAL_BYTES,
                        self.dred_q0,
                        self.dred_d_q,
                        self.dred_qmax,
                        &self.activity_mem,
                        self.arch,
                    );
                    if dred_bytes > 0 {
                        let total_dred_bytes = dred_bytes + DRED_EXPERIMENTAL_BYTES;
                        debug_assert!(total_dred_bytes <= dred_bytes_left);
                        let extension = ExtensionData {
                            id: DRED_EXTENSION_ID,
                            frame: 0,
                            data: &buf[..total_dred_bytes],
                        };
                        let fill = if self.use_vbr {
                            Fill::Extensions
                        } else {
                            Fill::Length
                        };
                        ret = pad_packet(
                            data,
                            ret,
                            orig_max_data_bytes,
                            fill,
                            slice::from_ref(&extension),
                            &mut self.pad_data,
                        )
                        .map_err(|_| Error::InternalError)?;
                        apply_padding = false;
                    }
                }
            }
        }
        if apply_padding {
            pad_packet(
                data,
                ret,
                orig_max_data_bytes,
                Fill::Length,
                NO_EXTENSIONS,
                &mut self.pad_data,
            )
            .map_err(|_| Error::InternalError)?;
            ret = orig_max_data_bytes;
        }
        Ok(ret)
    }
}

// Upstream C: src/opus_encoder.c:frame_size_select
pub(crate) fn frame_size_select(
    application: Application,
    frame_size: usize,
    variable_duration: Option<FrameDuration>,
    fs: u32,
) -> Result<usize, Error> {
    let fs = fs as usize;
    if frame_size < fs / 400 {
        return Err(Error::BadArg);
    }
    let new_size = match variable_duration {
        None => frame_size,
        Some(duration) => {
            let steps = duration as usize - FrameDuration::Ms2_5 as usize;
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

#[cfg(test)]
mod tests {
    use core::f32::consts::TAU;

    use super::*;
    #[cfg(feature = "qext")]
    use crate::enums::Qext;
    use crate::{celt::math::lcg_rand, enums::Complexity, opus::downmix::DOWNMIX_BUF_SIZE};

    #[test]
    fn the_scratch_of_celt_has_room_for_the_downmix_of_the_analysis() {
        for fs in [8000, 12000, 16000, 24000, 48000, 96000] {
            let Ok(sample_rate) = SampleRate::try_from(fs) else {
                continue;
            };
            for channels in [Channels::Mono, Channels::Stereo] {
                let encoder = Encoder::new(sample_rate, channels, Application::Audio).unwrap();
                assert!(encoder.celt_enc.scratch.len() >= DOWNMIX_BUF_SIZE);
            }
        }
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
            (SampleRate::Hz48000, Channels::Stereo, 2880, 10),
            (SampleRate::Hz48000, Channels::Mono, 960, 10),
            (SampleRate::Hz24000, Channels::Stereo, 240, 0),
            (SampleRate::Hz16000, Channels::Mono, 320, 5),
            (SampleRate::Hz16000, Channels::Mono, 320, 10),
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
                        seed = lcg_rand(seed);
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
