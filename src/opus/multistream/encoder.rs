//! Multistream Opus encoder wrapper.
//!
//! Upstream C: `src/opus_multistream_encoder.c`

#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_PACKET_SIZE_CAP;
#[cfg(feature = "qext")]
use crate::enums::Qext;
use crate::{
    arch::{Arch, select_arch},
    celt::{
        mode::resampling_factor,
        rate_control::{bitrate_to_bits, bits_to_bitrate},
    },
    enums::{
        Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, FrameDuration, InbandFec, Lfe,
        LsbDepth, Mode, PacketLoss, PhaseInversion, Prediction, RateControl, SampleRate, Signal,
    },
    error::Error,
    opus,
    opus::{
        downmix::DownmixInput,
        encoder::frame_size_select,
        multistream::{
            layout::{Layout, MappingFamily, VORBIS_MAPPINGS, frame_size, surround_layout},
            surround::{MAX_OVERLAP, surround_analysis},
        },
        projection::matrix::MappingMatrix,
        repacketizer::{OPUS_OK, Repacketizer},
    },
};

/// Bytes of the largest packet a single stream can produce.
///
/// Upstream C: src/opus_multistream_encoder.c:MS_FRAME_TMP
#[cfg(not(feature = "qext"))]
const MS_FRAME_TMP: i32 = 6 * 1275 + 12;

/// Upstream C: src/opus_multistream_encoder.c:MS_FRAME_TMP
#[cfg(feature = "qext")]
const MS_FRAME_TMP: i32 = 6 * QEXT_PACKET_SIZE_CAP + 12;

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
///
/// Upstream C: src/opus_private.h:opus_copy_channel_in_func
#[derive(derive_more::Debug)]
pub(crate) enum ChannelSource<'a> {
    Int(#[debug(skip)] &'a [i16]),
    Int24(#[debug(skip)] &'a [i32]),
    Float(#[debug(skip)] &'a [f32]),
    /// Channels mixed from the samples of another source by a matrix's rows.
    Mixed(&'a Self, &'a MappingMatrix),
}

impl ChannelSource<'_> {
    /// Copies `frame_size` samples of `src_channel` into every `dst_stride`-th entry of `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if a mixing matrix does not fit the samples.
    ///
    /// Upstream C: src/opus_multistream_encoder.c:opus_copy_channel_in_short, src/opus_multistream_encoder.c:opus_copy_channel_in_int24, src/opus_multistream_encoder.c:opus_copy_channel_in_float, src/opus_projection_encoder.c:opus_projection_copy_channel_in_short, src/opus_projection_encoder.c:opus_projection_copy_channel_in_int24, src/opus_projection_encoder.c:opus_projection_copy_channel_in_float
    pub(crate) fn copy_channel_in(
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
        // `for_each` needs one counter here, and a `for` loop two.
        let dst = dst.chunks_mut(dst_stride);
        match self {
            Self::Int(src) => {
                let frames = dst.zip(src.chunks_exact(src_stride)).take(frame_size);
                frames.for_each(|(d, s)| {
                    if let (Some(d), Some(&s)) = (d.first_mut(), s.get(src_channel)) {
                        *d = f32::from(s) * (1.0 / 32768.0);
                    }
                });
            }
            Self::Int24(src) => {
                let frames = dst.zip(src.chunks_exact(src_stride)).take(frame_size);
                frames.for_each(|(d, s)| {
                    if let (Some(d), Some(&s)) = (d.first_mut(), s.get(src_channel)) {
                        *d = (1.0 / 32768.0 / 256.0) * s as f32;
                    }
                });
            }
            Self::Float(src) => {
                let frames = dst.zip(src.chunks_exact(src_stride)).take(frame_size);
                frames.for_each(|(d, s)| {
                    if let (Some(d), Some(&s)) = (d.first_mut(), s.get(src_channel)) {
                        *d = s;
                    }
                });
            }
            Self::Mixed(..) => {}
        }
        Ok(())
    }
}

/// A codec state compressing the channels of a [`Layout`] into multistream Opus packets.
///
/// # Examples
///
/// ```
/// use opurs::{
///     Application, Input, SampleRate,
///     multistream::{Decoder, Encoder, MappingFamily},
/// };
///
/// // 5.1 surround in the Vorbis channel order.
/// let rate = SampleRate::Hz48000;
/// let mut encoder = Encoder::surround(rate, 6, MappingFamily::Vorbis, Application::Audio)?;
/// let mut decoder = Decoder::new(rate, encoder.layout())?;
///
/// let mut packet = [0u8; 4000];
/// let len = encoder.encode(&[0i16; 6 * 960], &mut packet)?;
/// let mut pcm = [0i16; 6 * 960];
/// let samples = decoder.decode(Input::Packet(&packet[..len]), &mut pcm)?;
/// assert_eq!(samples, 960);
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// Upstream C: include/opus_multistream.h:OpusMSEncoder
#[derive(Clone, derive_more::Debug)]
pub struct Encoder {
    layout: Layout,
    sample_rate: SampleRate,
    /// Frame sizes and surround masking follow the application given at creation.
    application: Application,
    #[debug(skip)]
    encoders: Vec<opus::Encoder>,
    requested_bitrate: Bitrate,
    mapping_type: MappingType,
    /// The stream carrying the LFE channel, or -1.
    lfe_stream: i32,
    variable_duration: Option<FrameDuration>,
    arch: Arch,
    /// The MDCT overlap of each channel's surround analysis.
    #[debug(skip)]
    window_mem: Vec<f32>,
    /// The pre-emphasis filter state of each channel's surround analysis.
    #[debug(skip)]
    preemph_mem: Vec<f32>,
    /// Two channels of the longest frame, the input of a single stream.
    #[debug(skip)]
    buf: Vec<f32>,
    /// The scratch of the surround analysis.
    #[debug(skip)]
    surround_buf: Vec<f32>,
    /// The packet of a single stream.
    #[debug(skip)]
    tmp_data: Vec<u8>,
    /// The repacketizer self-delimiting each stream's packet.
    #[debug(skip)]
    rp: Repacketizer,
}

impl Encoder {
    /// Creates an encoder for the channels and streams of `layout`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `layout` has more decoded channels than channels, or leaves
    /// a stream channel without an input channel.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_create
    pub fn new(
        sample_rate: SampleRate,
        layout: &Layout,
        application: Application,
    ) -> Result<Self, Error> {
        Self::with_mapping_type(
            sample_rate,
            layout.clone(),
            application,
            MappingType::None,
            -1,
        )
    }

    /// Creates an encoder for `channels` channels in the layout `family` defines for them.
    ///
    /// Vorbis layouts of three or more channels mask each channel by the others, and Ambisonics
    /// layouts code every stream with CELT at equal rates. [`Encoder::layout`] returns the
    /// streams and mapping a decoder needs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unimplemented`] if `family` defines no layout for `channels`, and
    /// [`Error::BadArg`] if `channels` is 0 or not an Ambisonics channel count.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_surround_encoder_create
    pub fn surround(
        sample_rate: SampleRate,
        channels: u8,
        family: MappingFamily,
        application: Application,
    ) -> Result<Self, Error> {
        let layout = surround_layout(channels, family)?;
        let lfe_stream = if family == MappingFamily::Vorbis && channels >= 6 {
            layout.streams() as i32 - 1
        } else {
            -1
        };
        let mapping_type = if channels > 2 && family == MappingFamily::Vorbis {
            MappingType::Surround
        } else if family == MappingFamily::Ambisonics {
            MappingType::Ambisonics
        } else {
            MappingType::None
        };
        Self::with_mapping_type(sample_rate, layout, application, mapping_type, lfe_stream)
    }

    /// Creates an encoder treating its channels as `mapping_type` says.
    ///
    /// Upstream C: src/opus_multistream_encoder.c:opus_multistream_encoder_init_impl
    fn with_mapping_type(
        sample_rate: SampleRate,
        layout: Layout,
        application: Application,
        mapping_type: MappingType,
        lfe_stream: i32,
    ) -> Result<Self, Error> {
        if !layout.validate_for_encoder() {
            return Err(Error::BadArg);
        }

        let mut encoders = Vec::with_capacity(layout.streams());
        for stream in 0..layout.streams() {
            let stream_channels = if stream < layout.coupled_streams() {
                Channels::Stereo
            } else {
                Channels::Mono
            };
            let mut encoder = opus::Encoder::new(sample_rate, stream_channels, application)?;
            if stream as i32 == lfe_stream {
                encoder.set_lfe(Lfe::Enabled);
            }
            encoders.push(encoder);
        }

        let surround_channels = if mapping_type == MappingType::Surround {
            layout.channels()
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
            layout,
            sample_rate,
            application,
            encoders,
            requested_bitrate: Bitrate::Auto,
            mapping_type,
            lfe_stream,
            variable_duration: None,
            arch: select_arch(),
            window_mem: vec![0.0; surround_channels * MAX_OVERLAP],
            preemph_mem: vec![0.0; surround_channels],
            buf: vec![0.0; 2 * max_frame],
            surround_buf: vec![0.0; surround_len],
            tmp_data: vec![0; MS_FRAME_TMP as usize],
            rp: Repacketizer::with_capacity(MS_FRAME_TMP as usize),
        })
    }

    /// Returns the channels and streams the encoder codes.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_surround_encoder_create
    #[inline]
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Returns the sample rate of the input.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_init
    #[inline]
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }

    /// Returns the application of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[inline]
    #[must_use]
    pub fn application(&self) -> Application {
        self.encoders
            .first()
            .map_or(self.application, opus::Encoder::application)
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

    /// Returns the encoder of stream `index`, or `None` past the last stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn stream(&self, index: usize) -> Option<&opus::Encoder> {
        self.encoders.get(index)
    }

    /// Returns the encoder of stream `index` to change, or `None` past the last stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn stream_mut(&mut self, index: usize) -> Option<&mut opus::Encoder> {
        self.encoders.get_mut(index)
    }

    /// Sets the total bitrate the next encode splits across the streams.
    ///
    /// Clamps explicit bitrates to 500 to 750,000 bits per second per channel.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        let channels = self.layout.channels() as u32;
        self.requested_bitrate = bitrate.clamp_rate(500 * channels, 750_000 * channels);
    }

    /// Sets the application of every stream.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] where [`crate::Encoder::set_application`] does.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_application(&mut self, application: Application) -> Result<(), Error> {
        for encoder in &mut self.encoders {
            encoder.set_application(application)?;
        }
        Ok(())
    }

    /// Sets the complexity of every stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        for encoder in &mut self.encoders {
            encoder.set_complexity(complexity);
        }
    }

    /// Sets the bitrate control mode of every stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        for encoder in &mut self.encoders {
            encoder.set_rate_control(rate_control);
        }
    }

    /// Sets the coded bandwidth of every stream, or lets each choose with `None`.
    ///
    /// A Vorbis [`Encoder::surround`] of three or more channels replaces it on every encode.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_bandwidth(&mut self, bandwidth: Option<Bandwidth>) {
        for encoder in &mut self.encoders {
            encoder.set_bandwidth(bandwidth);
        }
    }

    /// Sets the widest bandwidth every stream may choose.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_max_bandwidth(&mut self, bandwidth: Bandwidth) {
        for encoder in &mut self.encoders {
            encoder.set_max_bandwidth(bandwidth);
        }
    }

    /// Sets the signal type hint of every stream, or lets each detect it with `None`.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        for encoder in &mut self.encoders {
            encoder.set_signal(signal);
        }
    }

    /// Sets in-band forward error correction on every stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        for encoder in &mut self.encoders {
            encoder.set_inband_fec(fec);
        }
    }

    /// Sets the expected packet loss percentage of every stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_packet_loss(&mut self, loss: PacketLoss) {
        for encoder in &mut self.encoders {
            encoder.set_packet_loss(loss);
        }
    }

    /// Sets discontinuous transmission on every stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_dtx(&mut self, dtx: Dtx) {
        for encoder in &mut self.encoders {
            encoder.set_dtx(dtx);
        }
    }

    /// Forces mono or stereo coding on every stream, or lets each choose with `None`.
    ///
    /// A Vorbis [`Encoder::surround`] of three or more channels keeps coupled streams in stereo.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Channels::Stereo`] if a stream is mono.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        for encoder in &mut self.encoders {
            encoder.set_force_channels(channels)?;
        }
        Ok(())
    }

    /// Sets the bit depth of the input signal.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        for encoder in &mut self.encoders {
            encoder.set_lsb_depth(depth);
        }
    }

    /// Sets the duration of each coded frame, or follows the input with `None`.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_frame_duration(&mut self, duration: Option<FrameDuration>) {
        // Upstream leaves the streams' durations unchanged.
        self.variable_duration = duration;
    }

    /// Sets whether frames of every stream may depend on earlier frames.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_prediction(&mut self, prediction: Prediction) {
        for encoder in &mut self.encoders {
            encoder.set_prediction(prediction);
        }
    }

    /// Sets whether intensity stereo may invert the phase of a channel.
    ///
    /// An encoder created with [`Application::RestrictedSilk`] ignores the setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        for encoder in &mut self.encoders {
            encoder.set_phase_inversion(phase_inversion);
        }
    }

    /// Sets whether packets use the quality extension (Opus HD).
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        for encoder in &mut self.encoders {
            encoder.set_qext(qext);
        }
    }

    /// Returns the XOR of the streams' range coder states after the last packet.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.encoders
            .iter()
            .fold(0u32, |acc, enc| acc ^ enc.final_range())
    }

    /// Returns the samples per channel the encoder delays its input by.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn lookahead(&self) -> usize {
        self.encoders
            .iter()
            .map(opus::Encoder::lookahead)
            .max()
            .unwrap_or(0)
    }

    /// Returns the complexity of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        self.encoders
            .first()
            .map_or_else(|| Complexity::saturating_from(0), opus::Encoder::complexity)
    }

    /// Returns the bitrate control mode of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn rate_control(&self) -> RateControl {
        self.encoders
            .first()
            .map_or(RateControl::Cbr, opus::Encoder::rate_control)
    }

    /// Returns the first stream's bandwidth.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn bandwidth(&self) -> Bandwidth {
        self.encoders
            .first()
            .map_or(Bandwidth::Fullband, opus::Encoder::bandwidth)
    }

    /// Returns the widest bandwidth the first stream may choose.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.encoders
            .first()
            .map_or(Bandwidth::Fullband, opus::Encoder::max_bandwidth)
    }

    /// Returns the signal type hint of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn signal(&self) -> Option<Signal> {
        self.encoders.first().and_then(opus::Encoder::signal)
    }

    /// Returns the in-band FEC setting of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn inband_fec(&self) -> InbandFec {
        self.encoders
            .first()
            .map_or(InbandFec::Disabled, opus::Encoder::inband_fec)
    }

    /// Returns the expected packet loss percentage of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn packet_loss(&self) -> PacketLoss {
        self.encoders.first().map_or_else(
            || PacketLoss::saturating_from(0),
            opus::Encoder::packet_loss,
        )
    }

    /// Returns the discontinuous transmission setting of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn dtx(&self) -> Dtx {
        self.encoders
            .first()
            .map_or(Dtx::Disabled, opus::Encoder::dtx)
    }

    /// Returns the forced channel count of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn force_channels(&self) -> Option<Channels> {
        self.encoders
            .first()
            .and_then(opus::Encoder::force_channels)
    }

    /// Returns the input bit depth of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn lsb_depth(&self) -> LsbDepth {
        self.encoders
            .first()
            .map_or_else(|| LsbDepth::saturating_from(24), opus::Encoder::lsb_depth)
    }

    /// Returns the frame duration setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn frame_duration(&self) -> Option<FrameDuration> {
        self.variable_duration
    }

    /// Returns the inter-frame prediction setting of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn prediction(&self) -> Prediction {
        self.encoders
            .first()
            .map_or(Prediction::Enabled, opus::Encoder::prediction)
    }

    /// Returns the phase inversion setting of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.encoders
            .first()
            .map_or(PhaseInversion::Enabled, opus::Encoder::phase_inversion)
    }

    /// Returns the quality extension setting of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[cfg(feature = "qext")]
    #[must_use]
    pub fn qext(&self) -> Qext {
        self.encoders
            .first()
            .map_or(Qext::Disabled, opus::Encoder::qext)
    }

    /// Returns the sum of the streams' bitrates, in bits per second.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[must_use]
    pub fn bitrate(&self) -> u32 {
        self.encoders.iter().map(opus::Encoder::bitrate).sum()
    }

    /// Encodes a frame of interleaved `i16` samples into `output`, and returns the bytes written.
    ///
    /// The frame size is `pcm.len()` divided by the channel count, and must be a valid Opus frame
    /// size at the encoder's sample rate.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encode
    pub fn encode(&mut self, pcm: &[i16], output: &mut [u8]) -> Result<usize, Error> {
        let frame_size = frame_size(pcm.len(), self.layout.channels())?;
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

    /// Encodes a frame of interleaved `f32` samples into `output`, and returns the bytes written.
    ///
    /// The frame size is as for [`encode`](Self::encode).
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encode_float
    pub fn encode_float(&mut self, pcm: &[f32], output: &mut [u8]) -> Result<usize, Error> {
        let frame_size = frame_size(pcm.len(), self.layout.channels())?;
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

    /// Encodes a frame of interleaved 24-bit samples in `i32` into `output`, and returns the bytes
    /// written.
    ///
    /// The frame size is as for [`encode`](Self::encode).
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_encode24
    pub fn encode24(&mut self, pcm: &[i32], output: &mut [u8]) -> Result<usize, Error> {
        let frame_size = frame_size(pcm.len(), self.layout.channels())?;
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
        let fs = i32::from(self.sample_rate);
        let rates = &mut rates[..self.layout.streams()];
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
        let streams = self.layout.streams() as i32;
        let nb_lfe = i32::from(self.lfe_stream != -1);
        let nb_coupled = self.layout.coupled_streams() as i32;
        let nb_uncoupled = streams - nb_coupled - nb_lfe;
        let nb_normal = 2 * nb_coupled + nb_uncoupled;

        // Give each non-LFE channel enough bits per channel for coding band energy.
        let channel_offset = 40 * 50.max(fs / frame_size);

        let bitrate = match self.requested_bitrate {
            Bitrate::Auto => nb_normal * (channel_offset + fs + 10000) + 8000 * nb_lfe,
            Bitrate::Max => nb_normal * 750000 + nb_lfe * 128000,
            Bitrate::BitsPerSecond(bits) => i32::try_from(bits.get()).unwrap_or(i32::MAX),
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
        let streams = self.layout.streams() as i32;
        let coupled = self.layout.coupled_streams() as i32;
        let nb_channels = streams + coupled;
        let total_rate = match self.requested_bitrate {
            Bitrate::Auto => (coupled + streams) * (fs + 60 * fs / frame_size) + streams * 15000,
            Bitrate::Max => nb_channels * 750000,
            Bitrate::BitsPerSecond(bits) => i32::try_from(bits.get()).unwrap_or(i32::MAX),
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
        let streams = self.layout.streams() as i32;
        let coupled = self.layout.coupled_streams() as i32;
        let channels = self.layout.channels() as i32;
        let application = self.application;
        let mut max_data_bytes = i32::try_from(data.len()).unwrap_or(i32::MAX);
        let Some(first) = self.encoders.first() else {
            return Error::BadArg as i32;
        };
        let fs = first.fs;
        let vbr = i32::from(first.use_vbr);
        let celt_mode = first.celt_enc.mode;

        let Ok(frame_size) =
            frame_size_select(application, analysis_frame_size, self.variable_duration, fs)
        else {
            return Error::BadArg as i32;
        };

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
            && application != Application::RestrictedSilk;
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
                    let bits = i32::try_from(bits.get()).unwrap_or(i32::MAX);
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
                    self.layout.left_channel(s, -1),
                    self.layout.right_channel(s, -1),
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
                let Some(chan) = self.layout.mono_channel(s, -1) else {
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
            if rp.push_framed(&self.tmp_data[..len as usize], false) != OPUS_OK {
                return Error::InternalError as i32;
            }
            let last = s == streams - 1;
            let len = rp.emit_framed(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_channel_in_fills_a_buffer_ending_inside_a_frame() {
        let (channels, frame_size) = (3, 5);
        let int: Vec<i16> = (1..=21).collect();
        let int24: Vec<i32> = (1..=21).map(|x| x * 256).collect();
        let float: Vec<f32> = (1..=21).map(|x| x as f32 / 32768.0).collect();
        for source in [
            ChannelSource::Int(&int),
            ChannelSource::Int24(&int24),
            ChannelSource::Float(&float),
        ] {
            for (channel, stride) in [(0, 1), (1, 2), (2, 2), (2, 3)] {
                let mut dst = vec![-1.0; (frame_size - 1) * stride + 1];
                let mut expected = dst.clone();
                for i in 0..frame_size {
                    expected[i * stride] = float[i * channels + channel];
                }
                source
                    .copy_channel_in(&mut dst, stride, channels, channel, frame_size)
                    .unwrap();
                assert_eq!(dst, expected, "{source:?} {channel} {stride}");
            }
        }
    }
}
