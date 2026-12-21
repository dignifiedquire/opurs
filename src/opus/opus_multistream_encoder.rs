//! Multistream Opus encoder wrapper.
//!
//! Upstream C: `src/opus_multistream_encoder.c`

#[cfg(feature = "qext")]
use crate::enums::Qext;
use crate::{
    arch::{Arch, opus_select_arch},
    celt::{
        bands::compute_band_energies, celt_encoder::celt_preemphasis, common::resampling_factor,
        mathops::celt_log2, mdct::mdct_forward, modes::OpusCustomMode, pitch::celt_inner_prod,
        quant_bands::amp2_log2,
    },
    enums::{
        Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, FrameDuration, InbandFec,
        LsbDepth, Mode, PacketLoss, PhaseInversion, Prediction, RateControl, SampleRate, Signal,
    },
    error::Error,
    opus::{
        analysis::DownmixInput,
        mapping_matrix::MappingMatrix,
        opus_defines::OPUS_OK,
        opus_encoder::{OpusEncoder, bitrate_to_bits, bits_to_bitrate, frame_size_select},
        opus_multistream::{OpusMultistreamConfig, OpusMultistreamLayout},
        repacketizer::Repacketizer,
    },
};

/// The longest CELT overlap.
#[cfg(not(feature = "qext"))]
const MAX_OVERLAP: usize = 120;
#[cfg(feature = "qext")]
const MAX_OVERLAP: usize = 240;

/// Bytes of the largest packet a single stream can produce.
#[cfg(not(feature = "qext"))]
const MS_FRAME_TMP: i32 = 6 * 1275 + 12;
#[cfg(feature = "qext")]
const MS_FRAME_TMP: i32 = 6 * crate::celt::modes::data_96000::QEXT_PACKET_SIZE_CAP + 12;

/// The kind of channel mapping of a multistream encoder.
///
/// Upstream C: src/opus_private.h:MappingType
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MappingType {
    None,
    /// Vorbis surround channels masking each other.
    Surround,
    /// Ambisonics channels coded with CELT at equal rates.
    Ambisonics,
}

/// The interleaved samples a multistream encode reads its channels from.
pub(crate) enum ChannelSource<'a> {
    Int(&'a [i16]),
    Int24(&'a [i32]),
    Float(&'a [f32]),
    /// Channels mixed from the samples of another source by a matrix's rows.
    Mixed(&'a ChannelSource<'a>, &'a MappingMatrix),
}

impl ChannelSource<'_> {
    /// Copies `frame_size` samples of `src_channel` into every `dst_stride`-th entry of `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if a mixing matrix does not fit the samples.
    ///
    /// Upstream C: src/opus_multistream_encoder.c:opus_copy_channel_in_short, src/opus_multistream_encoder.c:opus_copy_channel_in_int24, src/opus_multistream_encoder.c:opus_copy_channel_in_float, src/opus_projection_encoder.c:opus_projection_copy_channel_in_short, src/opus_projection_encoder.c:opus_projection_copy_channel_in_int24, src/opus_projection_encoder.c:opus_projection_copy_channel_in_float
    fn copy_channel_in(
        &self,
        dst: &mut [f32],
        dst_stride: usize,
        src_stride: usize,
        src_channel: usize,
        frame_size: usize,
    ) -> Result<(), Error> {
        if let Self::Mixed(src, matrix) = self {
            return match src {
                Self::Int(pcm) => matrix.multiply_channel_in_short(
                    pcm,
                    src_stride,
                    dst,
                    src_channel,
                    dst_stride,
                    frame_size,
                ),
                Self::Int24(pcm) => matrix.multiply_channel_in_int24(
                    pcm,
                    src_stride,
                    dst,
                    src_channel,
                    dst_stride,
                    frame_size,
                ),
                Self::Float(pcm) => matrix.multiply_channel_in_float(
                    pcm,
                    src_stride,
                    dst,
                    src_channel,
                    dst_stride,
                    frame_size,
                ),
                Self::Mixed(..) => Err(Error::BadArg),
            };
        }
        let dst = dst.iter_mut().step_by(dst_stride).take(frame_size);
        match self {
            Self::Int(src) => {
                let src = src.iter().skip(src_channel).step_by(src_stride);
                for (d, &s) in dst.zip(src) {
                    *d = f32::from(s) * (1.0 / 32768.0);
                }
            }
            Self::Int24(src) => {
                let src = src.iter().skip(src_channel).step_by(src_stride);
                for (d, &s) in dst.zip(src) {
                    *d = (1.0 / 32768.0 / 256.0) * s as f32;
                }
            }
            Self::Float(src) => {
                let src = src.iter().skip(src_channel).step_by(src_stride);
                for (d, &s) in dst.zip(src) {
                    *d = s;
                }
            }
            Self::Mixed(..) => {}
        }
        Ok(())
    }
}

/// Multistream Opus encoder state.
///
/// This wraps the Opus multistream encoder API and stores one internal
/// encoder per coded stream.
///
/// Upstream C: include/opus_multistream.h:OpusMSEncoder
#[derive(Clone)]
pub struct OpusMSEncoder {
    config: OpusMultistreamConfig,
    encoders: Vec<OpusEncoder>,
    requested_bitrate: Bitrate,
    mapping_type: MappingType,
    /// The stream carrying the LFE channel, or -1.
    lfe_stream: i32,
    variable_duration: Option<FrameDuration>,
    arch: Arch,
    /// The MDCT overlap of each channel's surround analysis.
    window_mem: Vec<f32>,
    /// The pre-emphasis filter state of each channel's surround analysis.
    preemph_mem: Vec<f32>,
    /// Two channels of the longest frame, the input of a single stream.
    buf: Vec<f32>,
    /// The scratch of the surround analysis.
    surround_buf: Vec<f32>,
    /// The packet of a single stream.
    tmp_data: Vec<u8>,
    /// The repacketizer self-delimiting each stream's packet.
    rp: Repacketizer,
}

#[derive(Clone, Copy)]
struct VorbisLayout {
    streams: i32,
    coupled_streams: i32,
    mapping: [u8; 8],
}

// Index is channels-1.
const VORBIS_MAPPINGS: [VorbisLayout; 8] = [
    VorbisLayout {
        streams: 1,
        coupled_streams: 0,
        mapping: [0, 0, 0, 0, 0, 0, 0, 0],
    },
    VorbisLayout {
        streams: 1,
        coupled_streams: 1,
        mapping: [0, 1, 0, 0, 0, 0, 0, 0],
    },
    VorbisLayout {
        streams: 2,
        coupled_streams: 1,
        mapping: [0, 2, 1, 0, 0, 0, 0, 0],
    },
    VorbisLayout {
        streams: 2,
        coupled_streams: 2,
        mapping: [0, 1, 2, 3, 0, 0, 0, 0],
    },
    VorbisLayout {
        streams: 3,
        coupled_streams: 2,
        mapping: [0, 4, 1, 2, 3, 0, 0, 0],
    },
    VorbisLayout {
        streams: 4,
        coupled_streams: 2,
        mapping: [0, 4, 1, 2, 3, 5, 0, 0],
    },
    VorbisLayout {
        streams: 4,
        coupled_streams: 3,
        mapping: [0, 4, 1, 2, 3, 5, 6, 0],
    },
    VorbisLayout {
        streams: 5,
        coupled_streams: 3,
        mapping: [0, 6, 1, 2, 3, 4, 5, 7],
    },
];

impl OpusMSEncoder {
    /// Upstream-style sizing helper.
    ///
    /// Returns zero for invalid stream shapes, non-zero for valid shapes.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_get_size
    pub fn size(streams: i32, coupled_streams: i32) -> i32 {
        if streams < 1 || coupled_streams < 0 || coupled_streams > streams {
            0
        } else {
            // Rust struct sizing is not API-compatible with C byte layout.
            core::mem::size_of::<Self>() as i32
        }
    }

    /// Upstream-style surround sizing helper.
    ///
    /// Returns zero for invalid `(channels, mapping_family)` combinations.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_surround_encoder_get_size
    pub fn surround_size(channels: i32, mapping_family: i32) -> i32 {
        let mut streams = 0i32;
        let mut coupled_streams = 0i32;
        let mut mapping = vec![0u8; channels.max(0) as usize];
        if surround_layout(
            channels,
            mapping_family,
            &mut streams,
            &mut coupled_streams,
            &mut mapping,
        )
        .is_err()
        {
            return 0;
        }
        Self::size(streams, coupled_streams)
    }

    /// Create and initialize a multistream encoder.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_create
    pub fn new(
        sample_rate: SampleRate,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
        application: Application,
    ) -> Result<Self, Error> {
        Self::with_mapping_type(
            sample_rate,
            channels,
            streams,
            coupled_streams,
            mapping,
            application,
            MappingType::None,
            -1,
        )
    }

    /// Creates an encoder treating its channels as `mapping_type` says.
    ///
    /// Upstream C: src/opus_multistream_encoder.c:opus_multistream_encoder_init_impl
    #[allow(clippy::too_many_arguments)]
    fn with_mapping_type(
        sample_rate: SampleRate,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
        application: Application,
        mapping_type: MappingType,
        lfe_stream: i32,
    ) -> Result<Self, Error> {
        let layout = OpusMultistreamLayout::new(channels, streams, coupled_streams, mapping)?;
        if !layout.validate_for_encoder() {
            return Err(Error::BadArg);
        }
        let config =
            OpusMultistreamConfig::new(sample_rate.into(), application.into(), layout.clone())?;

        let mut encoders = Vec::with_capacity(streams as usize);
        for stream in 0..streams {
            let stream_channels = if stream < coupled_streams {
                Channels::Stereo
            } else {
                Channels::Mono
            };
            let mut encoder = OpusEncoder::new(sample_rate, stream_channels, application)?;
            if stream == lfe_stream {
                encoder.set_lfe(true);
            }
            encoders.push(encoder);
        }

        let surround_channels = if mapping_type == MappingType::Surround {
            channels as usize
        } else {
            0
        };
        let fs = i32::from(sample_rate);
        let max_frame = (fs / 25 * 3) as usize;
        let surround_len = match encoders.first() {
            Some(encoder) if surround_channels > 0 => {
                let mode = encoder.celt_enc.mode;
                let frame = max_frame * resampling_factor(fs) as usize;
                let freq = (mode.short_mdct_size << mode.max_lm) as usize;
                frame + mode.overlap + max_frame + freq
            }
            _ => 0,
        };
        Ok(Self {
            config,
            encoders,
            requested_bitrate: Bitrate::Auto,
            mapping_type,
            lfe_stream,
            variable_duration: None,
            arch: opus_select_arch(),
            window_mem: vec![0.0; surround_channels * MAX_OVERLAP],
            preemph_mem: vec![0.0; surround_channels],
            buf: vec![0.0; 2 * max_frame],
            surround_buf: vec![0.0; surround_len],
            tmp_data: vec![0; MS_FRAME_TMP as usize],
            rp: Repacketizer::with_capacity(MS_FRAME_TMP as usize),
        })
    }

    /// Reinitialize an existing multistream encoder instance.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_init
    pub fn init(
        &mut self,
        sample_rate: SampleRate,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
        application: Application,
    ) -> i32 {
        match Self::new(
            sample_rate,
            channels,
            streams,
            coupled_streams,
            mapping,
            application,
        ) {
            Ok(st) => {
                *self = st;
                OPUS_OK
            }
            Err(err) => err.code(),
        }
    }

    /// Initialize an existing encoder with a surround mapping family layout.
    ///
    /// Fills `streams`, `coupled_streams`, and `mapping` as part of layout
    /// selection, then initializes this encoder instance.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_surround_encoder_init
    pub fn init_surround(
        &mut self,
        sample_rate: SampleRate,
        channels: i32,
        mapping_family: i32,
        streams: &mut i32,
        coupled_streams: &mut i32,
        mapping: &mut [u8],
        application: Application,
    ) -> i32 {
        match Self::create_surround(
            sample_rate,
            channels,
            mapping_family,
            streams,
            coupled_streams,
            mapping,
            application,
        ) {
            Ok(st) => {
                *self = st;
                OPUS_OK
            }
            Err(err) => err.code(),
        }
    }

    /// Create a new surround multistream encoder and output the computed layout.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_surround_encoder_create
    pub fn create_surround(
        sample_rate: SampleRate,
        channels: i32,
        mapping_family: i32,
        streams: &mut i32,
        coupled_streams: &mut i32,
        mapping: &mut [u8],
        application: Application,
    ) -> Result<Self, Error> {
        surround_layout(channels, mapping_family, streams, coupled_streams, mapping)
            .map_err(Error::from_code)?;
        let lfe_stream = if mapping_family == 1 && channels >= 6 {
            *streams - 1
        } else {
            -1
        };
        let mapping_type = if channels > 2 && mapping_family == 1 {
            MappingType::Surround
        } else if mapping_family == 2 {
            MappingType::Ambisonics
        } else {
            MappingType::None
        };
        Self::with_mapping_type(
            sample_rate,
            channels,
            *streams,
            *coupled_streams,
            &mapping[..channels as usize],
            application,
            mapping_type,
            lfe_stream,
        )
    }

    /// Return the channel-to-stream mapping layout.
    ///
    /// Upstream C: include/opus_multistream.h:@ref opus_multistream
    #[inline]
    pub fn layout(&self) -> &OpusMultistreamLayout {
        self.config.layout()
    }

    /// Return encoder sample rate.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_init
    #[inline]
    pub fn sample_rate(&self) -> SampleRate {
        // The config holds the rate of a `SampleRate`, so the fallback is never used.
        SampleRate::try_from(self.config.sample_rate()).unwrap_or(SampleRate::Hz48000)
    }

    /// Returns the first stream's application mode.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[inline]
    pub fn application(&self) -> Application {
        let application = self
            .encoders
            .first()
            .map_or(self.config.application(), |encoder| {
                encoder.application as i32
            });
        // Every stream and the config hold the code of an `Application`, so the fallback is
        // never used.
        Application::try_from(application).unwrap_or(Application::Audio)
    }

    /// Resets every stream encoder and the surround analysis state.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn reset(&mut self) {
        self.window_mem.fill(0.0);
        self.preemph_mem.fill(0.0);
        for encoder in &mut self.encoders {
            encoder.reset();
        }
    }

    /// Borrow a specific child stream encoder by stream index.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn encoder_state(&self, stream_id: i32) -> Result<&OpusEncoder, Error> {
        if stream_id < 0 || stream_id >= self.layout().streams() {
            return Err(Error::BadArg);
        }
        self.encoders.get(stream_id as usize).ok_or(Error::BadArg)
    }

    /// Mutably borrow a specific child stream encoder by stream index.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn encoder_state_mut(&mut self, stream_id: i32) -> Result<&mut OpusEncoder, Error> {
        if stream_id < 0 || stream_id >= self.layout().streams() {
            return Err(Error::BadArg);
        }
        self.encoders
            .get_mut(stream_id as usize)
            .ok_or(Error::BadArg)
    }

    /// Sets the total bitrate the next encode splits across the streams.
    ///
    /// Clamps explicit bitrates to 500 to 750,000 bits per second per channel and ignores 0.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        let channels = self.layout().channels();
        self.requested_bitrate = match bitrate {
            Bitrate::BitsPerSecond(0) => return,
            Bitrate::BitsPerSecond(bps) => {
                let bps = i32::try_from(bps).unwrap_or(i32::MAX);
                Bitrate::BitsPerSecond(
                    bps.max(500 * channels)
                        .min(750_000 * channels)
                        .cast_unsigned(),
                )
            }
            other => other,
        };
    }

    /// Set encoder application mode for all child encoders.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_application(&mut self, application: Application) -> Result<(), Error> {
        for encoder in &mut self.encoders {
            encoder.set_application(application)?;
        }
        Ok(())
    }

    /// Set encoder complexity for all child encoders.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        for encoder in &mut self.encoders {
            encoder.set_complexity(complexity);
        }
    }

    /// Set the bitrate control mode for all child encoders.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        for encoder in &mut self.encoders {
            encoder.set_rate_control(rate_control);
        }
    }

    /// Set requested target bandwidth.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_bandwidth(&mut self, bandwidth: Option<Bandwidth>) {
        for encoder in &mut self.encoders {
            encoder.set_bandwidth(bandwidth);
        }
    }

    /// Set maximum allowed encoder bandwidth.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_max_bandwidth(&mut self, bandwidth: Bandwidth) {
        for encoder in &mut self.encoders {
            encoder.set_max_bandwidth(bandwidth);
        }
    }

    /// Hint signal type (voice/music/auto) for all child encoders.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        for encoder in &mut self.encoders {
            encoder.set_signal(signal);
        }
    }

    /// Enable or disable in-band FEC.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        for encoder in &mut self.encoders {
            encoder.set_inband_fec(fec);
        }
    }

    /// Set expected packet loss percentage.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_packet_loss_perc(&mut self, loss: PacketLoss) {
        for encoder in &mut self.encoders {
            encoder.set_packet_loss_perc(loss);
        }
    }

    /// Enable or disable discontinuous transmission (DTX).
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_dtx(&mut self, dtx: Dtx) {
        for encoder in &mut self.encoders {
            encoder.set_dtx(dtx);
        }
    }

    /// Set forced mono/stereo behavior.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        for encoder in &mut self.encoders {
            encoder.set_force_channels(channels)?;
        }
        Ok(())
    }

    /// Set input PCM bit depth hint.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        for encoder in &mut self.encoders {
            encoder.set_lsb_depth(depth);
        }
    }

    /// Set expert frame duration request.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_expert_frame_duration(&mut self, duration: Option<FrameDuration>) {
        // Upstream leaves the streams' durations unchanged.
        self.variable_duration = duration;
    }

    /// Enable or disable inter-frame prediction.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_prediction(&mut self, prediction: Prediction) {
        for encoder in &mut self.encoders {
            encoder.set_prediction(prediction);
        }
    }

    /// Enable or disable phase inversion in intensity stereo.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        for encoder in &mut self.encoders {
            encoder.set_phase_inversion(phase_inversion);
        }
    }

    /// Enable or disable QEXT encoding.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        for encoder in &mut self.encoders {
            encoder.set_qext(qext);
        }
    }

    /// Return the XOR of child encoder final ranges.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn final_range(&self) -> u32 {
        self.encoders
            .iter()
            .fold(0u32, |acc, enc| acc ^ enc.final_range())
    }

    /// Return the maximum lookahead across child encoders.
    /// Return total encoder lookahead in samples per channel.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn lookahead(&self) -> i32 {
        self.encoders
            .iter()
            .map(OpusEncoder::lookahead)
            .max()
            .unwrap_or(0)
    }

    /// Return current complexity setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn complexity(&self) -> Complexity {
        self.encoders
            .first()
            .map_or(Complexity::saturating_from(0), OpusEncoder::complexity)
    }

    /// Return the bitrate control mode.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn rate_control(&self) -> RateControl {
        self.encoders
            .first()
            .map_or(RateControl::Cbr, OpusEncoder::rate_control)
    }

    /// Return currently selected output bandwidth.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        self.encoders.first().and_then(OpusEncoder::bandwidth)
    }

    /// Return configured maximum bandwidth.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.encoders
            .first()
            .map(OpusEncoder::max_bandwidth)
            .unwrap_or(Bandwidth::Fullband)
    }

    /// Return configured signal hint.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn signal(&self) -> Option<Signal> {
        self.encoders.first().and_then(OpusEncoder::signal)
    }

    /// Return in-band FEC setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn inband_fec(&self) -> InbandFec {
        self.encoders
            .first()
            .map_or(InbandFec::Disabled, OpusEncoder::inband_fec)
    }

    /// Return expected packet loss percentage setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn packet_loss_perc(&self) -> PacketLoss {
        self.encoders.first().map_or(
            PacketLoss::saturating_from(0),
            OpusEncoder::packet_loss_perc,
        )
    }

    /// Return whether DTX is enabled.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn dtx(&self) -> Dtx {
        self.encoders
            .first()
            .map_or(Dtx::Disabled, OpusEncoder::dtx)
    }

    /// Return forced channel setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn force_channels(&self) -> Option<Channels> {
        self.encoders.first().and_then(OpusEncoder::force_channels)
    }

    /// Return input bit depth hint.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn lsb_depth(&self) -> LsbDepth {
        self.encoders
            .first()
            .map_or(LsbDepth::saturating_from(24), OpusEncoder::lsb_depth)
    }

    /// Return expert frame duration setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn expert_frame_duration(&self) -> Option<FrameDuration> {
        self.variable_duration
    }

    /// Return the inter-frame prediction setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn prediction(&self) -> Prediction {
        self.encoders
            .first()
            .map_or(Prediction::Enabled, OpusEncoder::prediction)
    }

    /// Return the phase inversion setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.encoders
            .first()
            .map_or(PhaseInversion::Enabled, OpusEncoder::phase_inversion)
    }

    /// Return whether QEXT is enabled.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[cfg(feature = "qext")]
    pub fn qext(&self) -> Qext {
        self.encoders
            .first()
            .map_or(Qext::Disabled, OpusEncoder::qext)
    }

    /// Return effective target bitrate for the stream set.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn bitrate(&self) -> i32 {
        self.encoders.iter().map(OpusEncoder::bitrate).sum()
    }

    /// Encode one interleaved `i16` frame across all streams.
    ///
    /// `pcm` must contain `frame_size * channels` samples.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encode
    pub fn encode(
        &mut self,
        pcm: &[i16],
        frame_size: i32,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let channels = self.layout().channels() as usize;
        if frame_size <= 0 || pcm.len() != frame_size as usize * channels {
            return Err(Error::BadArg);
        }
        let analysis = DownmixInput::Int(pcm);
        let ret = self.encode_native(
            &ChannelSource::Int(pcm),
            frame_size,
            output,
            16,
            &analysis,
            0,
        );
        usize::try_from(ret).map_err(|_| Error::from_code(ret))
    }

    /// Encode one interleaved `f32` frame across all streams.
    ///
    /// `pcm` must contain `frame_size * channels` samples.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encode_float
    pub fn encode_float(
        &mut self,
        pcm: &[f32],
        frame_size: i32,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let channels = self.layout().channels() as usize;
        if frame_size <= 0 || pcm.len() != frame_size as usize * channels {
            return Err(Error::BadArg);
        }
        let analysis = DownmixInput::Float(pcm);
        let ret = self.encode_native(
            &ChannelSource::Float(pcm),
            frame_size,
            output,
            24,
            &analysis,
            1,
        );
        usize::try_from(ret).map_err(|_| Error::from_code(ret))
    }

    /// Encode one interleaved 24-bit frame (`i32`) across all streams.
    ///
    /// `pcm` must contain `frame_size * channels` samples.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encode24
    pub fn encode24(
        &mut self,
        pcm: &[i32],
        frame_size: i32,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let channels = self.layout().channels() as usize;
        if frame_size <= 0 || pcm.len() != frame_size as usize * channels {
            return Err(Error::BadArg);
        }
        let analysis = DownmixInput::Int24(pcm);
        let ret = self.encode_native(
            &ChannelSource::Int24(pcm),
            frame_size,
            output,
            24,
            &analysis,
            0,
        );
        usize::try_from(ret).map_err(|_| Error::from_code(ret))
    }

    /// Splits the bitrate across the streams into `rates`, and returns their sum.
    ///
    /// Upstream C: src/opus_multistream_encoder.c:rate_allocation
    fn rate_allocation(&self, frame_size: i32, rates: &mut [i32]) -> i32 {
        let fs = self.config.sample_rate();
        let rates = &mut rates[..self.layout().streams() as usize];
        if self.mapping_type == MappingType::Ambisonics {
            self.ambisonics_rate_allocation(frame_size, fs, rates);
        } else {
            self.surround_rate_allocation(frame_size, fs, rates);
        }
        let mut rate_sum = 0i32;
        for rate in rates {
            *rate = (*rate).max(500);
            rate_sum = rate_sum.wrapping_add(*rate);
        }
        rate_sum
    }

    /// Upstream C: src/opus_multistream_encoder.c:surround_rate_allocation
    fn surround_rate_allocation(&self, frame_size: i32, fs: i32, rates: &mut [i32]) {
        let streams = self.layout().streams();
        let nb_lfe = i32::from(self.lfe_stream != -1);
        let nb_coupled = self.layout().coupled_streams();
        let nb_uncoupled = streams - nb_coupled - nb_lfe;
        let nb_normal = 2 * nb_coupled + nb_uncoupled;

        // Give each non-LFE channel enough bits per channel for coding band energy.
        let channel_offset = 40 * 50.max(fs / frame_size);

        let bitrate = match self.requested_bitrate {
            Bitrate::Auto => nb_normal * (channel_offset + fs + 10000) + 8000 * nb_lfe,
            Bitrate::Max => nb_normal * 750000 + nb_lfe * 128000,
            Bitrate::BitsPerSecond(bits) => i32::try_from(bits).unwrap_or(i32::MAX),
        };

        // The LFE gets a basic allocation, at most 1/20 of the rate beyond band energies.
        let lfe_offset = (bitrate / 20).min(3000) + 15 * 50.max(fs / frame_size);

        // A starting bitrate per stream models the saving of coupled channels.
        let stream_offset =
            ((bitrate - channel_offset * nb_normal - lfe_offset * nb_lfe) / nb_normal / 2)
                .clamp(0, 20000);

        // These Q8 ratios give coupled streams twice the mono rate and the LFE an eighth.
        let coupled_ratio = 512;
        let lfe_ratio = 32;

        let total = (nb_uncoupled << 8) + coupled_ratio * nb_coupled + nb_lfe * lfe_ratio;
        let remaining = bitrate
            - lfe_offset * nb_lfe
            - stream_offset * (nb_coupled + nb_uncoupled)
            - channel_offset * nb_normal;
        let channel_rate = (256 * i64::from(remaining) / i64::from(total)) as i32;

        for (i, rate) in (0..streams).zip(rates) {
            *rate = if i < nb_coupled {
                2 * channel_offset
                    + 0.max(stream_offset + (channel_rate.wrapping_mul(coupled_ratio) >> 8))
            } else if i != self.lfe_stream {
                channel_offset + 0.max(stream_offset + channel_rate)
            } else {
                0.max(lfe_offset + (channel_rate.wrapping_mul(lfe_ratio) >> 8))
            };
        }
    }

    /// Upstream C: src/opus_multistream_encoder.c:ambisonics_rate_allocation
    fn ambisonics_rate_allocation(&self, frame_size: i32, fs: i32, rates: &mut [i32]) {
        let streams = self.layout().streams();
        let coupled = self.layout().coupled_streams();
        let nb_channels = streams + coupled;
        let total_rate = match self.requested_bitrate {
            Bitrate::Auto => (coupled + streams) * (fs + 60 * fs / frame_size) + streams * 15000,
            Bitrate::Max => nb_channels * 750000,
            Bitrate::BitsPerSecond(bits) => i32::try_from(bits).unwrap_or(i32::MAX),
        };
        // Ambisonic (uncoupled) and non-diegetic (coupled) streams get equal rates.
        let per_stream_rate = total_rate / streams;
        rates.fill(per_stream_rate);
    }

    /// Encodes one frame of every stream and returns the packet length or an error code.
    ///
    /// `analysis` is the input of the streams' tonality analysis, and `float_api` is 1 when
    /// the caller passed floats.
    ///
    /// Upstream C: src/opus_multistream_encoder.c:opus_multistream_encode_native
    pub(crate) fn encode_native(
        &mut self,
        pcm: &ChannelSource<'_>,
        analysis_frame_size: i32,
        data: &mut [u8],
        lsb_depth: i32,
        analysis: &DownmixInput<'_>,
        float_api: i32,
    ) -> i32 {
        let streams = self.layout().streams();
        let coupled = self.layout().coupled_streams();
        let channels = self.layout().channels();
        let application = self.config.application();
        let mut max_data_bytes = i32::try_from(data.len()).unwrap_or(i32::MAX);
        let Some(first) = self.encoders.first() else {
            return Error::BadArg as i32;
        };
        let fs = first.fs;
        let vbr = first.use_vbr;
        let celt_mode = first.celt_enc.mode;

        let frame_size = frame_size_select(
            // The config holds the code of an `Application`, so the fallback is never used.
            Application::try_from(application).unwrap_or(Application::Audio),
            analysis_frame_size,
            self.variable_duration,
            fs,
        );
        if frame_size <= 0 {
            return Error::BadArg as i32;
        }

        // The smallest packet the encoder can produce, with an extra ToC byte per stream for
        // 100 ms.
        let mut smallest_packet = streams * 2 - 1;
        if fs / frame_size == 10 {
            smallest_packet += streams;
        }
        if max_data_bytes < smallest_packet {
            return Error::BufferTooSmall as i32;
        }
        let surround_masks = self.mapping_type == MappingType::Surround
            && application != Application::RestrictedSilk as i32;
        // Surround layouts have at most 8 channels.
        let mut band_smr = [0f32; 21 * VORBIS_MAPPINGS.len()];
        if surround_masks
            && let Err(error) = surround_analysis(
                celt_mode,
                pcm,
                &mut band_smr,
                &mut self.window_mem,
                &mut self.preemph_mem,
                &mut self.surround_buf,
                frame_size,
                celt_mode.overlap,
                channels,
                fs,
                self.arch,
            )
        {
            return error.code();
        }

        let mut bitrates = [0i32; 256];
        let rate_sum = self.rate_allocation(frame_size, &mut bitrates);

        if vbr == 0 {
            match self.requested_bitrate {
                Bitrate::Auto => {
                    max_data_bytes =
                        max_data_bytes.min((bitrate_to_bits(rate_sum, fs, frame_size) + 4) / 8);
                }
                Bitrate::Max => {}
                Bitrate::BitsPerSecond(bits) => {
                    let bits = i32::try_from(bits).unwrap_or(i32::MAX);
                    max_data_bytes = max_data_bytes
                        .min(smallest_packet.max((bitrate_to_bits(bits, fs, frame_size) + 4) / 8));
                }
            }
        }
        let bitrate_bps = i32::from(self.requested_bitrate);
        for (s, (encoder, &rate)) in self.encoders.iter_mut().zip(&bitrates).enumerate() {
            let s = s as i32;
            // Upstream passes the raw rate, and a rate of 0 or less leaves the stream unchanged.
            if let Ok(bitrate) = Bitrate::try_from(rate) {
                encoder.set_bitrate(bitrate);
            }
            match self.mapping_type {
                MappingType::Surround => {
                    // Upstream compares the raw setting, so `OPUS_AUTO` and
                    // `OPUS_BITRATE_MAX` select narrowband.
                    let mut equiv_rate = bitrate_bps;
                    if frame_size * 50 < fs {
                        equiv_rate -= 60 * (fs / frame_size - 50) * channels;
                    }
                    let bandwidth = if equiv_rate > 10000 * channels {
                        Bandwidth::Fullband
                    } else if equiv_rate > 7000 * channels {
                        Bandwidth::Superwideband
                    } else if equiv_rate > 5000 * channels {
                        Bandwidth::Wideband
                    } else {
                        Bandwidth::Narrowband
                    };
                    encoder.set_bandwidth(Some(bandwidth));
                    if s < coupled {
                        // Stereo CELT on coupled streams preserves the spatial image.
                        encoder.set_force_mode(Some(Mode::CeltOnly));
                        let _ = encoder.set_force_channels(Some(Channels::Stereo));
                    }
                }
                MappingType::Ambisonics => {
                    encoder.set_force_mode(Some(Mode::CeltOnly));
                }
                MappingType::None => {}
            }
        }

        let mut band_log_e = [0f32; 42];
        let mut tot_size = 0i32;
        for s in 0..streams {
            let (c1, c2) = if s < coupled {
                let (Some(left), Some(right)) = (
                    self.layout().left_channel(s, -1),
                    self.layout().right_channel(s, -1),
                ) else {
                    return Error::BadArg as i32;
                };
                let channel_count = channels as usize;
                let size = frame_size as usize;
                let copied = pcm
                    .copy_channel_in(&mut self.buf, 2, channel_count, left, size)
                    .and_then(|()| {
                        pcm.copy_channel_in(&mut self.buf[1..], 2, channel_count, right, size)
                    });
                if let Err(error) = copied {
                    return error.code();
                }
                if surround_masks {
                    band_log_e[..21].copy_from_slice(&band_smr[21 * left..21 * left + 21]);
                    band_log_e[21..].copy_from_slice(&band_smr[21 * right..21 * right + 21]);
                }
                (left as i32, right as i32)
            } else {
                let Some(chan) = self.layout().mono_channel(s, -1) else {
                    return Error::BadArg as i32;
                };
                let copied = pcm.copy_channel_in(
                    &mut self.buf,
                    1,
                    channels as usize,
                    chan,
                    frame_size as usize,
                );
                if let Err(error) = copied {
                    return error.code();
                }
                if surround_masks {
                    band_log_e[..21].copy_from_slice(&band_smr[21 * chan..21 * chan + 21]);
                }
                (chan as i32, -1)
            };
            let stream_channels: usize = if s < coupled { 2 } else { 1 };
            let encoder = &mut self.encoders[s as usize];
            if surround_masks {
                let _ = encoder.set_energy_mask(Some(&band_log_e[..21 * stream_channels]));
            }
            // Each later stream needs two bytes, and the last of them one.
            let mut curr_max = max_data_bytes - tot_size;
            curr_max -= 0.max(2 * (streams - s - 1) - 1);
            // 100 ms packets need an extra ToC byte per stream.
            if fs / frame_size == 10 {
                curr_max -= streams - s - 1;
            }
            curr_max = curr_max.min(MS_FRAME_TMP);
            // The repacketizer adds one or two bytes to self-delimit all but the last stream.
            if s != streams - 1 {
                curr_max -= if curr_max > 253 { 2 } else { 1 };
            }
            if vbr == 0
                && s == streams - 1
                && let Ok(bitrate) =
                    Bitrate::try_from(bits_to_bitrate(curr_max * 8, fs, frame_size))
            {
                encoder.set_bitrate(bitrate);
            }
            let len = match encoder.encode_native(
                &self.buf[..frame_size as usize * stream_channels],
                frame_size,
                &mut self.tmp_data,
                curr_max,
                lsb_depth,
                Some(analysis),
                analysis_frame_size,
                c1,
                c2,
                channels,
                float_api,
            ) {
                Ok(len) => len,
                Err(error) => return error.code(),
            };
            // A repacketizer handles packets of several frames, as 60 ms CELT produces.
            let rp = &mut self.rp;
            rp.clear();
            if rp.cat_impl(&self.tmp_data[..len as usize], false) != OPUS_OK {
                return Error::InternalError as i32;
            }
            let last = s == streams - 1;
            let len = rp.out_range_impl(
                0,
                rp.frame_count() as i32,
                &mut data[tot_size as usize..max_data_bytes as usize],
                !last,
                vbr == 0 && last,
            );
            // Upstream does not check this, since the budget above always leaves room.
            if len < 0 {
                return len;
            }
            tot_size += len;
        }
        tot_size
    }
}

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
#[allow(clippy::excessive_precision)]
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

/// Returns the greater of `a` and `b`, or `b` if either is NaN.
///
/// Upstream C: celt/arch.h:MAX32
fn max32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Computes each channel's band energies relative to the masking of the other channels.
///
/// Upstream C: src/opus_multistream_encoder.c:surround_analysis
#[allow(clippy::too_many_arguments)]
fn surround_analysis(
    mode: &OpusCustomMode,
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
        celt_preemphasis(
            x,
            &mut input[overlap..],
            frame_size,
            1,
            upsample,
            &mode.preemph,
            &mut preemph_mem[c],
            0,
        );
        // Upstream passes arch 0 here, selecting the C kernel on every target.
        let sum = celt_inner_prod(input, input, frame_len + overlap, Arch::Scalar);
        // NaNs and signals large enough to cause them further down are dropped.
        if sum.is_nan() || sum >= 1e18 {
            input.fill(0.0);
            preemph_mem[c] = 0.0;
        }
        let mut band_e = [0f32; 21];
        for frame in 0..nb_frames {
            let mut tmp_e = [0f32; 21];
            let start = freq_size * frame;
            mdct_forward(
                &mode.mdct,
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
    let channel_offset = 0.5f32 * celt_log2(2.0f32 / (channels - 1) as f32);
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

fn surround_layout(
    channels: i32,
    mapping_family: i32,
    streams: &mut i32,
    coupled_streams: &mut i32,
    mapping: &mut [u8],
) -> Result<(), i32> {
    if !(1..=255).contains(&channels) || mapping.len() < channels as usize {
        return Err(Error::BadArg as i32);
    }

    match mapping_family {
        0 => match channels {
            1 => {
                *streams = 1;
                *coupled_streams = 0;
                mapping[0] = 0;
                Ok(())
            }
            2 => {
                *streams = 1;
                *coupled_streams = 1;
                mapping[0] = 0;
                mapping[1] = 1;
                Ok(())
            }
            _ => Err(Error::Unimplemented as i32),
        },
        1 if channels <= 8 => {
            let layout = VORBIS_MAPPINGS[(channels - 1) as usize];
            *streams = layout.streams;
            *coupled_streams = layout.coupled_streams;
            mapping[..channels as usize].copy_from_slice(&layout.mapping[..channels as usize]);
            Ok(())
        }
        255 => {
            *streams = channels;
            *coupled_streams = 0;
            for (idx, v) in mapping[..channels as usize].iter_mut().enumerate() {
                *v = idx as u8;
            }
            Ok(())
        }
        2 => {
            let (s, c) = validate_ambisonics(channels).ok_or(Error::BadArg as i32)?;
            *streams = s;
            *coupled_streams = c;

            let mono_streams = (*streams - *coupled_streams) as usize;
            let coupled_channels = (*coupled_streams * 2) as u8;
            for (idx, slot) in mapping.iter_mut().take(mono_streams).enumerate() {
                *slot = coupled_channels + idx as u8;
            }
            for (idx, slot) in mapping
                .iter_mut()
                .skip(mono_streams)
                .take(coupled_channels as usize)
                .enumerate()
            {
                *slot = idx as u8;
            }
            Ok(())
        }
        _ => Err(Error::Unimplemented as i32),
    }
}

fn validate_ambisonics(channels: i32) -> Option<(i32, i32)> {
    if !(1..=227).contains(&channels) {
        return None;
    }

    let mut order_plus_one = 0i32;
    while (order_plus_one + 1) * (order_plus_one + 1) <= channels {
        order_plus_one += 1;
    }
    let acn_channels = order_plus_one * order_plus_one;
    let nondiegetic_channels = channels - acn_channels;
    if nondiegetic_channels != 0 && nondiegetic_channels != 2 {
        return None;
    }

    let coupled_streams = (nondiegetic_channels != 0) as i32;
    let streams = acn_channels + coupled_streams;
    Some((streams, coupled_streams))
}
