//! Multistream Opus encoder wrapper.
// Upstream C: `src/opus_multistream_encoder.c`

use alloc::{vec, vec::Vec};

#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_PACKET_SIZE_CAP;
#[cfg(feature = "qext")]
use crate::enums::Qext;
use crate::{
    arch::{Arch, select_arch},
    arithmetic::{Arithmetic, Float},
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
        downmix::{AnalysisInput, DownmixInput, MixedChannels},
        encoder::{LoudInput, frame_size_select},
        multistream::{
            layout::{Layout, MappingFamily, VORBIS_MAPPINGS, frame_size, surround_layout},
            surround::MAX_OVERLAP,
        },
        packet::Framing,
        projection::matrix::MappingMatrix,
        repacketizer::{Fill, merge_packets},
    },
};

/// Max size of a packet in case the encoder decides to return six frames (6 x 20 ms = 120 ms).
// Upstream C: src/opus_multistream_encoder.c:MS_FRAME_TMP
#[cfg(not(feature = "qext"))]
const MS_FRAME_TMP: usize = 6 * 1275 + 12;

// Upstream C: src/opus_multistream_encoder.c:MS_FRAME_TMP
#[cfg(feature = "qext")]
const MS_FRAME_TMP: usize = 6 * QEXT_PACKET_SIZE_CAP as usize + 12;

/// The kind of channel mapping of a multistream encoder.
// Upstream C: src/opus_private.h:MappingType
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MappingType {
    None,
    /// Vorbis surround channels masking each other.
    Surround,
    /// Ambisonics channels coded with CELT at equal rates.
    Ambisonics,
}

/// The interleaved samples a multistream encode reads its channels from.
// Upstream C: src/opus_private.h:opus_copy_channel_in_func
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
    /// Full scale is 1.0 in `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if a mixing matrix does not fit the samples.
    // Upstream C: src/opus_multistream_encoder.c:opus_copy_channel_in_short, src/opus_multistream_encoder.c:opus_copy_channel_in_int24, src/opus_multistream_encoder.c:opus_copy_channel_in_float, src/opus_projection_encoder.c:opus_projection_copy_channel_in_short, src/opus_projection_encoder.c:opus_projection_copy_channel_in_int24, src/opus_projection_encoder.c:opus_projection_copy_channel_in_float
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

/// Contains the complete state of a multistream Opus encoder.
///
/// It can be freely copied. The page of [`multistream`](crate::multistream) has
/// a guide.
///
/// # Examples
///
/// ```
/// use opurs::{
///     Application, Bitrate, Input, SampleRate,
///     multistream::{Decoder, Encoder, MappingFamily},
/// };
///
/// // 5.1 surround in the Vorbis channel order.
/// let rate = SampleRate::Hz48000;
/// let mut encoder = Encoder::surround(rate, 6, MappingFamily::Vorbis, Application::Audio)?;
/// encoder.set_bitrate(Bitrate::try_from(256_000)?);
/// let mut decoder = Decoder::new(rate, encoder.layout())?;
///
/// let mut packet = [0u8; 4000];
/// let len = encoder.encode(&[0i16; 6 * 960], &mut packet)?;
/// let mut pcm = [0i16; 6 * 960];
/// let samples = decoder.decode(Input::Packet(&packet[..len]), &mut pcm)?;
/// assert_eq!(samples, 960);
/// # Ok::<(), opurs::Error>(())
/// ```
// Upstream C: include/opus_multistream.h:OpusMSEncoder
#[doc(alias = "OpusMSEncoder")]
#[derive(Clone, derive_more::Debug)]
pub struct Encoder<A: Arithmetic = Float> {
    pub(super) layout: Layout,
    pub(super) sample_rate: SampleRate,
    /// Frame sizes and surround masking follow the application given at creation.
    application: Application,
    #[debug(skip)]
    encoders: Vec<opus::Encoder<A>>,
    requested_bitrate: Bitrate,
    mapping_type: MappingType,
    /// The stream of the LFE channel.
    lfe_stream: Option<usize>,
    variable_duration: Option<FrameDuration>,
    pub(super) arch: Arch,
    /// The MDCT overlap of each channel's surround analysis.
    #[debug(skip)]
    pub(crate) window_mem: Vec<f32>,
    /// The pre-emphasis filter state of each channel's surround analysis.
    #[debug(skip)]
    pub(crate) preemph_mem: Vec<f32>,
    /// Two channels of the longest frame, the input of a single stream.
    #[debug(skip)]
    buf: Vec<f32>,
    /// The scratch of the surround analysis.
    #[debug(skip)]
    pub(super) surround_buf: Vec<f32>,
    /// The packet of a single stream.
    #[debug(skip)]
    tmp_data: Vec<u8>,
}

impl Encoder {
    /// Creates a multistream encoder for the channels and streams of `layout`.
    ///
    /// - `sample_rate`: Sampling rate of the input signal.
    /// - `layout`: The streams to encode from the input, and the mapping from encoded
    ///   channels to input channels. The number of channels in the input signal may
    ///   be greater than the number of coded channels
    ///   (`streams + coupled_streams` of the layout), but not less. As an extra
    ///   constraint, the multistream encoder does not allow encoding coupled streams
    ///   for which one channel is unused since this is never a good idea.
    /// - `application`: The target encoder application.
    ///   [`Application::Voip`] processes the signal for improved speech
    ///   intelligibility. [`Application::Audio`] favors faithfulness to the original
    ///   input. [`Application::RestrictedLowDelay`] configures the minimum possible
    ///   coding delay by disabling certain modes of operation.
    ///
    /// If several input channels have the same entry in the mapping, the encoder uses
    /// the first of them.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `layout` breaks one of these constraints, or if
    /// an uncoupled stream has no input channel.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_create
    #[doc(alias = "opus_multistream_encoder_create")]
    #[doc(alias = "opus_multistream_encoder_init")]
    pub fn new(
        sample_rate: SampleRate,
        layout: &Layout,
        application: Application,
    ) -> Result<Self, Error> {
        Self::with_arithmetic(Float, sample_rate, layout, application)
    }

    /// Creates a multistream encoder with the streams and mapping of a mapping family.
    ///
    /// - `sample_rate`: Sampling rate of the input signal.
    /// - `channels`: Number of channels in the input signal.
    /// - `family`: The mapping family. The [module
    ///   page](crate::multistream#choosing-the-streams) lists the channels each one
    ///   allows.
    /// - `application`: The target encoder application.
    ///   [`Application::Voip`] processes the signal for improved speech
    ///   intelligibility. [`Application::Audio`] favors faithfulness to the original
    ///   input. [`Application::RestrictedLowDelay`] configures the minimum possible
    ///   coding delay by disabling certain modes of operation.
    ///
    /// [`Encoder::layout`] returns the streams and the mapping for the decoder.
    ///
    /// Vorbis layouts of three or more channels mask each channel by the others, and Ambisonics
    /// layouts code every stream with CELT at equal rates.
    ///
    /// The Vorbis layouts with masking need an explicit bitrate from [`Encoder::set_bitrate`]. They
    /// code every channel in narrowband with [`Bitrate::Auto`] (default) and [`Bitrate::Max`].
    /// Above about 10 kb/s per channel, they code every channel except the LFE in fullband.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unimplemented`] if `family` defines no layout for `channels`, and
    /// [`Error::BadArg`] if `channels` is 0 or not an Ambisonics channel count.
    // Upstream C: include/opus_multistream.h:opus_multistream_surround_encoder_create
    #[doc(alias = "opus_multistream_surround_encoder_create")]
    #[doc(alias = "opus_multistream_surround_encoder_init")]
    pub fn surround(
        sample_rate: SampleRate,
        channels: u8,
        family: MappingFamily,
        application: Application,
    ) -> Result<Self, Error> {
        Self::surround_with_arithmetic(Float, sample_rate, channels, family, application)
    }
}

impl<A: Arithmetic> Encoder<A> {
    /// Creates a multistream encoder that computes with `arithmetic`.
    ///
    /// The other arguments and the errors are as for [`new`](Encoder::new).
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        layout: &Layout,
        application: Application,
    ) -> Result<Self, Error> {
        Self::with_mapping_type(
            arithmetic,
            sample_rate,
            layout.clone(),
            application,
            MappingType::None,
            None,
        )
    }

    /// Creates a surround encoder that computes with `arithmetic`.
    ///
    /// The other arguments and the errors are as for [`surround`](Encoder::surround).
    pub fn surround_with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        channels: u8,
        family: MappingFamily,
        application: Application,
    ) -> Result<Self, Error> {
        let layout = surround_layout(channels, family)?;
        let has_lfe = family == MappingFamily::Vorbis && channels >= 6;
        let lfe_stream = has_lfe.then(|| usize::from(layout.streams()) - 1);
        let mapping_type = if channels > 2 && family == MappingFamily::Vorbis {
            MappingType::Surround
        } else if family == MappingFamily::Ambisonics {
            MappingType::Ambisonics
        } else {
            MappingType::None
        };
        Self::with_mapping_type(
            arithmetic,
            sample_rate,
            layout,
            application,
            mapping_type,
            lfe_stream,
        )
    }

    /// Creates an encoder treating its channels as `mapping_type` says.
    // Upstream C: src/opus_multistream_encoder.c:opus_multistream_encoder_init_impl
    fn with_mapping_type(
        arithmetic: A,
        sample_rate: SampleRate,
        layout: Layout,
        application: Application,
        mapping_type: MappingType,
        lfe_stream: Option<usize>,
    ) -> Result<Self, Error> {
        if !layout.validate_for_encoder() {
            return Err(Error::BadArg);
        }

        let mut encoders = Vec::with_capacity(usize::from(layout.streams()));
        for stream in 0..usize::from(layout.streams()) {
            let stream_channels = if stream < usize::from(layout.coupled_streams()) {
                Channels::Stereo
            } else {
                Channels::Mono
            };
            let mut encoder = opus::Encoder::with_arithmetic(
                arithmetic,
                sample_rate,
                stream_channels,
                application,
            )?;
            if Some(stream) == lfe_stream {
                encoder.set_lfe(Lfe::Enabled);
            }
            encoders.push(encoder);
        }

        let surround_channels = if mapping_type == MappingType::Surround {
            layout.channels()
        } else {
            0
        };
        let max_frame = sample_rate as usize / 25 * 3;
        let surround_len = match encoders.first() {
            Some(encoder) if surround_channels > 0 => {
                let mode = encoder.celt_enc.mode;
                let frame = max_frame * resampling_factor(sample_rate as u32);
                let freq = mode.short_mdct_size << mode.max_lm;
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
            tmp_data: vec![0; MS_FRAME_TMP],
        })
    }

    /// Returns the channel configuration, as the decoder needs it.
    // Upstream C: include/opus_multistream.h:opus_multistream_surround_encoder_create
    #[inline]
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Returns the sampling rate the encoder was initialized with.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_init
    #[doc(alias = "OPUS_GET_SAMPLE_RATE")]
    #[inline]
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }

    /// Returns the configured application of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_APPLICATION")]
    #[inline]
    #[must_use]
    pub fn application(&self) -> Application {
        self.encoders
            .first()
            .map_or(self.application, opus::Encoder::application)
    }

    /// Resets the codec state to be equivalent to a freshly initialized state.
    ///
    /// This should be called when switching streams in order to prevent the back to
    /// back decoding from giving different results from one at a time decoding. The
    /// settings stay, except a DRED duration of a single stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_RESET_STATE")]
    pub fn reset(&mut self) {
        self.window_mem.fill(0.0);
        self.preemph_mem.fill(0.0);
        for encoder in &mut self.encoders {
            encoder.reset();
        }
    }

    /// Returns the encoder state for an individual stream of the multistream encoder.
    ///
    /// `index` is the index of the stream. This must be less than the number of
    /// streams, or the result is `None`.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_MULTISTREAM_GET_ENCODER_STATE")]
    #[must_use]
    pub fn stream(&self, index: usize) -> Option<&opus::Encoder<A>> {
        self.encoders.get(index)
    }

    /// Returns the encoder state for an individual stream, to apply settings to it.
    ///
    /// `index` is the index of the stream. This must be less than the number of
    /// streams, or the result is `None`.
    ///
    /// Each encode sets the bitrate of all streams again, and with a Vorbis
    /// [`Encoder::surround`] of three or more channels also their bandwidth.
    /// Other settings stay.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_MULTISTREAM_GET_ENCODER_STATE")]
    pub fn stream_mut(&mut self, index: usize) -> Option<&mut opus::Encoder<A>> {
        self.encoders.get_mut(index)
    }

    /// Configures the total bitrate of all streams in the encoder.
    ///
    /// Rates from 500 to 750000 bits per second for each channel are meaningful, as
    /// well as the special values [`Bitrate::Auto`] and [`Bitrate::Max`]. The value
    /// [`Bitrate::Max`] can be used to cause the codec to use as much rate as it can,
    /// which is useful for controlling the rate by adjusting the output buffer size.
    /// The default is determined based on the number of channels and the input
    /// sampling rate.
    ///
    /// Surround sound of three or more channels needs an explicit bitrate, as the
    /// [module page](crate::multistream#bitrate) explains.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_BITRATE")]
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        let channels = self.layout.channels() as u32;
        self.requested_bitrate = bitrate.clamp_rate(500 * channels, 750_000 * channels);
    }

    /// Configures the encoder's intended application.
    ///
    /// The initial value is a mandatory argument to [`Encoder::new`].
    /// [`crate::Encoder::set_application`] describes when it can change.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] where [`crate::Encoder::set_application`]
    /// does.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_APPLICATION")]
    pub fn set_application(&mut self, application: Application) -> Result<(), Error> {
        for encoder in &mut self.encoders {
            encoder.set_application(application)?;
        }
        Ok(())
    }

    /// Configures the encoder's computational complexity.
    ///
    /// The supported range is 0-10 inclusive with 10 representing the highest
    /// complexity. [`crate::Encoder::set_complexity`] lists what each value does.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_COMPLEXITY")]
    pub fn set_complexity(&mut self, complexity: Complexity) {
        for encoder in &mut self.encoders {
            encoder.set_complexity(complexity);
        }
    }

    /// Enables or disables variable bitrate (VBR) and constrained VBR in the encoder.
    ///
    /// [`crate::Encoder::set_rate_control`] describes when to use which. The
    /// configured bitrate may not be met exactly because frames must be an integer
    /// number of bytes in length. With [`RateControl::Cbr`], all packets have the
    /// same length. The last stream fills the bytes that the others leave.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_VBR")]
    #[doc(alias = "OPUS_SET_VBR_CONSTRAINT")]
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        for encoder in &mut self.encoders {
            encoder.set_rate_control(rate_control);
        }
    }

    /// Sets the encoder's bandpass to a specific value, or to automatic with `None` (default).
    ///
    /// This prevents the encoder from automatically selecting the bandpass based on
    /// the available bitrate. If an application knows the bandpass of the input audio
    /// it is providing, it should normally use [`Encoder::set_max_bandwidth`]
    /// instead, which still gives the encoder the freedom to reduce the bandpass when
    /// the bitrate becomes too low, for better overall quality.
    ///
    /// A Vorbis [`Encoder::surround`] of three or more channels ignores the setting,
    /// and takes the bandwidth from the bitrate.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_BANDWIDTH")]
    pub fn set_bandwidth(&mut self, bandwidth: Option<Bandwidth>) {
        for encoder in &mut self.encoders {
            encoder.set_bandwidth(bandwidth);
        }
    }

    /// Configures the maximum bandpass that the encoder will select automatically.
    ///
    /// Applications should normally use this instead of [`Encoder::set_bandwidth`]
    /// (leaving that set to the default, `None`). This allows the application to set
    /// an upper bound based on the type of input it is providing, but still gives the
    /// encoder the freedom to reduce the bandpass when the bitrate becomes too low,
    /// for better overall quality. The default is [`Bandwidth::Fullband`].
    ///
    /// A Vorbis [`Encoder::surround`] of three or more channels ignores the setting,
    /// and takes the bandwidth from the bitrate.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_MAX_BANDWIDTH")]
    pub fn set_max_bandwidth(&mut self, bandwidth: Bandwidth) {
        for encoder in &mut self.encoders {
            encoder.set_max_bandwidth(bandwidth);
        }
    }

    /// Configures the type of signal being encoded, or detects it with `None` (default).
    ///
    /// This is a hint which helps the encoder's mode selection.
    /// [`Signal::Voice`] biases thresholds towards choosing LPC or Hybrid modes, and
    /// [`Signal::Music`] towards choosing MDCT modes.
    ///
    /// [`Encoder::stream_mut`] can set another type for a single stream, such as
    /// speech for the center channel.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_SIGNAL")]
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        for encoder in &mut self.encoders {
            encoder.set_signal(signal);
        }
    }

    /// Configures the encoder's use of in-band forward error correction (FEC).
    ///
    /// This is only applicable to the LPC layer. [`crate::Encoder::set_inband_fec`]
    /// describes the bitrates it needs. The [module
    /// page](crate::multistream#lost-packets) lists the streams that never use it.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_INBAND_FEC")]
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        for encoder in &mut self.encoders {
            encoder.set_inband_fec(fec);
        }
    }

    /// Configures the encoder's expected packet loss percentage (default 0).
    ///
    /// Higher values trigger progressively more loss resistant behavior in the
    /// encoder at the expense of quality at a given bitrate in the absence of packet
    /// loss, but greater quality under loss.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_PACKET_LOSS_PERC")]
    pub fn set_packet_loss(&mut self, loss: PacketLoss) {
        for encoder in &mut self.encoders {
            encoder.set_packet_loss(loss);
        }
    }

    /// Configures the encoder's use of discontinuous transmission (DTX), off by default.
    ///
    /// [`crate::Encoder::set_dtx`] describes the packets of a stream. Each stream
    /// stops by itself, but the packet still has a part for it. With silence in all
    /// channels, a packet has about two bytes for each stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_DTX")]
    pub fn set_dtx(&mut self, dtx: Dtx) {
        for encoder in &mut self.encoders {
            encoder.set_dtx(dtx);
        }
    }

    /// Configures mono/stereo forcing in the encoder, or no forcing with `None` (default).
    ///
    /// This can force the encoder to produce packets encoded as either mono or
    /// stereo, regardless of the format of the input audio. This is useful when the
    /// caller knows that the input signal is currently a mono source embedded in a
    /// stereo stream.
    ///
    /// A Vorbis [`Encoder::surround`] of three or more channels always codes its
    /// coupled streams in stereo.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Channels::Stereo`] if a stream is uncoupled.
    /// The coupled streams have the new setting even then.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_FORCE_CHANNELS")]
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        for encoder in &mut self.encoders {
            encoder.set_force_channels(channels)?;
        }
        Ok(())
    }

    /// Configures the depth of signal being encoded, 24 bits by default.
    ///
    /// This is a hint which helps the encoder identify silence and near-silence. It
    /// represents the number of significant bits of linear intensity below which the
    /// signal contains ignorable quantization or other noise. For example, 14 would
    /// be an appropriate setting for G.711 u-law input, and 16 for 16-bit linear PCM
    /// input with [`encode_float`](Self::encode_float).
    ///
    /// When using [`encode`](Self::encode), the encoder uses the minimum of the value
    /// set here and the value 16.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_LSB_DEPTH")]
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        for encoder in &mut self.encoders {
            encoder.set_lsb_depth(depth);
        }
    }

    /// Configures the encoder's use of variable duration frames, off with `None` (default).
    ///
    /// With a duration set, the encoder uses a frame of exactly this duration, even if
    /// the input of the encode call is longer. It is then the user's responsibility to
    /// verify how much audio was encoded by checking the encoded packet with
    /// [`count_samples`](crate::packet::count_samples). The part of the audio that was
    /// not encoded needs to be resent to the encoder for the next call. Do not use this
    /// option unless you **really** know what you are doing.
    ///
    /// An encode call with a shorter input returns
    /// [`Error::BadArg`].
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_EXPERT_FRAME_DURATION")]
    pub fn set_frame_duration(&mut self, duration: Option<FrameDuration>) {
        // Upstream leaves the streams' durations unchanged.
        self.variable_duration = duration;
    }

    /// Enables or disables almost all use of prediction, enabled by default.
    ///
    /// Disabling it makes frames almost completely independent. This reduces quality.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_PREDICTION_DISABLED")]
    pub fn set_prediction(&mut self, prediction: Prediction) {
        for encoder in &mut self.encoders {
            encoder.set_prediction(prediction);
        }
    }

    /// Enables or disables the use of phase inversion for intensity stereo, enabled by default.
    ///
    /// Disabling it improves the quality of mono downmixes, but slightly reduces
    /// normal stereo quality. An encoder created with [`Application::RestrictedSilk`]
    /// ignores the setting.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_PHASE_INVERSION_DISABLED")]
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        for encoder in &mut self.encoders {
            encoder.set_phase_inversion(phase_inversion);
        }
    }

    /// Returns the final state of the codec's entropy coder, combined by XOR over the streams.
    ///
    /// This is used for testing purposes. The encoder and decoder state should be
    /// identical after coding a payload (assuming no data corruption or software
    /// bugs).
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_FINAL_RANGE")]
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.encoders
            .iter()
            .fold(0u32, |acc, enc| acc ^ enc.final_range())
    }

    /// Returns the total samples of delay added by the entire codec, for each channel.
    ///
    /// The provided number of samples can be skipped on from the start of the
    /// decoder's output to provide time aligned input and output. From the
    /// perspective of a decoding application the real data begins this many samples
    /// late.
    ///
    /// The decoder contribution to this delay is identical for all decoders, but the
    /// encoder portion of the delay may vary from implementation to implementation,
    /// version to version, or even depend on the encoder's initial configuration.
    /// Applications needing delay compensation should call this method rather than
    /// hard-coding a value.
    ///
    /// The value is that of the first stream. The other streams have the same delay
    /// unless their applications differ.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_LOOKAHEAD")]
    #[must_use]
    pub fn lookahead(&self) -> usize {
        self.encoders.first().map_or(0, opus::Encoder::lookahead)
    }

    /// Returns the complexity configuration of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_COMPLEXITY")]
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        self.encoders
            .first()
            .map_or_else(|| Complexity::saturating_from(0), opus::Encoder::complexity)
    }

    /// Returns the bitrate control mode of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_VBR")]
    #[doc(alias = "OPUS_GET_VBR_CONSTRAINT")]
    #[must_use]
    pub fn rate_control(&self) -> RateControl {
        self.encoders
            .first()
            .map_or(RateControl::Cbr, opus::Encoder::rate_control)
    }

    /// Returns the bandpass that the encoder chose for the last frame of the first stream, or
    /// fullband before the first frame.
    ///
    /// SILK frames can keep the bandpass of earlier frames for a while.
    /// [`Packet::bandwidth`](crate::packet::Packet::bandwidth) returns that of a
    /// packet.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_BANDWIDTH")]
    #[must_use]
    pub fn bandwidth(&self) -> Bandwidth {
        self.encoders
            .first()
            .map_or(Bandwidth::Fullband, opus::Encoder::bandwidth)
    }

    /// Returns the configured maximum allowed bandpass of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_MAX_BANDWIDTH")]
    #[must_use]
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.encoders
            .first()
            .map_or(Bandwidth::Fullband, opus::Encoder::max_bandwidth)
    }

    /// Returns the configured signal type of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_SIGNAL")]
    #[must_use]
    pub fn signal(&self) -> Option<Signal> {
        self.encoders.first().and_then(opus::Encoder::signal)
    }

    /// Returns the configured use of in-band forward error correction of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_INBAND_FEC")]
    #[must_use]
    pub fn inband_fec(&self) -> InbandFec {
        self.encoders
            .first()
            .map_or(InbandFec::Disabled, opus::Encoder::inband_fec)
    }

    /// Returns the configured packet loss percentage of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_PACKET_LOSS_PERC")]
    #[must_use]
    pub fn packet_loss(&self) -> PacketLoss {
        self.encoders.first().map_or_else(
            || PacketLoss::saturating_from(0),
            opus::Encoder::packet_loss,
        )
    }

    /// Returns the configured use of discontinuous transmission of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_DTX")]
    #[must_use]
    pub fn dtx(&self) -> Dtx {
        self.encoders
            .first()
            .map_or(Dtx::Disabled, opus::Encoder::dtx)
    }

    /// Returns the forced channel configuration of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_FORCE_CHANNELS")]
    #[must_use]
    pub fn force_channels(&self) -> Option<Channels> {
        self.encoders
            .first()
            .and_then(opus::Encoder::force_channels)
    }

    /// Returns the configured signal depth of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_LSB_DEPTH")]
    #[must_use]
    pub fn lsb_depth(&self) -> LsbDepth {
        self.encoders
            .first()
            .map_or_else(|| LsbDepth::saturating_from(24), opus::Encoder::lsb_depth)
    }

    /// Returns the configured use of variable duration frames.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_EXPERT_FRAME_DURATION")]
    #[must_use]
    pub fn frame_duration(&self) -> Option<FrameDuration> {
        self.variable_duration
    }

    /// Returns the configured prediction status of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_PREDICTION_DISABLED")]
    #[must_use]
    pub fn prediction(&self) -> Prediction {
        self.encoders
            .first()
            .map_or(Prediction::Enabled, opus::Encoder::prediction)
    }

    /// Returns the configured phase inversion status of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_PHASE_INVERSION_DISABLED")]
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.encoders
            .first()
            .map_or(PhaseInversion::Enabled, opus::Encoder::phase_inversion)
    }

    /// Returns the sum of the streams' bitrates, in bits per second.
    ///
    /// A new [`Encoder::set_bitrate`] shows only after the next encode.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_BITRATE")]
    #[must_use]
    pub fn bitrate(&self) -> u32 {
        self.encoders.iter().map(opus::Encoder::bitrate).sum()
    }

    /// Encodes a multistream Opus frame, and returns the length of the encoded packet in bytes.
    ///
    /// - `pcm`: The input signal as interleaved samples. This must contain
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
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `pcm` holds no valid frame, and [`Error::BufferTooSmall`] if
    /// `output` has less than about two bytes per stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encode
    #[doc(alias = "opus_multistream_encode")]
    pub fn encode(&mut self, pcm: &[i16], output: &mut [u8]) -> Result<usize, Error> {
        A::multistream_encode(self, pcm, output)
    }

    /// Encodes a multistream Opus frame from floating point input, and returns the length of the
    /// encoded packet in bytes.
    ///
    /// - `pcm`: The input signal as interleaved samples with a normal range of
    ///   +/-1.0. Samples with a range beyond +/-1.0 are supported but will be clipped
    ///   by decoders using the integer API and should only be used if it is known that
    ///   the far end supports extended dynamic range. The number of samples is as for
    ///   [`encode`](Self::encode).
    /// - `output`: Output payload, as for [`encode`](Self::encode).
    ///
    /// The LPC and hybrid modes clip samples beyond +/-1.0 in the encoder. A stream
    /// with a NaN, or with a sum of squares of 1e9 or more after the high-pass
    /// filter, is coded as silence.
    // Upstream C: include/opus_multistream.h:opus_multistream_encode_float
    #[doc(alias = "opus_multistream_encode_float")]
    pub fn encode_float(&mut self, pcm: &[f32], output: &mut [u8]) -> Result<usize, Error> {
        A::multistream_encode_float(self, pcm, output)
    }

    /// Encodes a multistream Opus frame from 24-bit input, and returns the length of the encoded
    /// packet in bytes.
    ///
    /// - `pcm`: The input signal as interleaved samples representing (or slightly
    ///   exceeding) 24-bit values. The number of samples is as for
    ///   [`encode`](Self::encode).
    /// - `output`: Output payload, as for [`encode`](Self::encode).
    // Upstream C: include/opus_multistream.h:opus_multistream_encode24
    #[doc(alias = "opus_multistream_encode24")]
    pub fn encode24(&mut self, pcm: &[i32], output: &mut [u8]) -> Result<usize, Error> {
        A::multistream_encode24(self, pcm, output)
    }
}

impl Encoder {
    /// Enables or disables the quality extension (QEXT), off by default.
    ///
    /// **Warning: This will hurt audio quality unless operating at a very high
    /// bitrate.** [`Qext`] describes the bitrates and the compatibility.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_SET_QEXT")]
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        for encoder in &mut self.encoders {
            encoder.set_qext(qext);
        }
    }

    /// Returns the configured quality extension (QEXT) of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_encoder_ctl
    #[doc(alias = "OPUS_GET_QEXT")]
    #[cfg(feature = "qext")]
    #[must_use]
    pub fn qext(&self) -> Qext {
        self.encoders
            .first()
            .map_or(Qext::Disabled, opus::Encoder::qext)
    }

    pub(crate) fn encode_i16(&mut self, pcm: &[i16], output: &mut [u8]) -> Result<usize, Error> {
        self.encode_native(
            &ChannelSource::Int(pcm),
            output,
            DownmixInput::Int(pcm),
            LoudInput::Keep,
        )
    }

    pub(crate) fn encode_f32(&mut self, pcm: &[f32], output: &mut [u8]) -> Result<usize, Error> {
        self.encode_native(
            &ChannelSource::Float(pcm),
            output,
            DownmixInput::Float(pcm),
            LoudInput::Silence,
        )
    }

    pub(crate) fn encode_i24(&mut self, pcm: &[i32], output: &mut [u8]) -> Result<usize, Error> {
        self.encode_native(
            &ChannelSource::Int24(pcm),
            output,
            DownmixInput::Int24(pcm),
            LoudInput::Keep,
        )
    }

    /// Splits the bitrate across the streams into `rates`, and returns their sum.
    ///
    /// Every stream gets at least 500 bits per second. The sum can exceed a low bitrate.
    // Upstream C: src/opus_multistream_encoder.c:rate_allocation
    fn rate_allocation(&self, frame_size: usize, rates: &mut [i32]) -> u32 {
        let rates = &mut rates[..usize::from(self.layout.streams())];
        if self.mapping_type == MappingType::Ambisonics {
            self.ambisonics_rate_allocation(frame_size, rates);
        } else {
            self.surround_rate_allocation(frame_size, rates);
        }
        let mut rate_sum = 0;
        for rate in rates {
            *rate = (*rate).max(500);
            rate_sum += rate.unsigned_abs();
        }
        rate_sum
    }

    /// Gives each stream a rate for its band energies, and splits the rest by the type of stream.
    // Upstream C: src/opus_multistream_encoder.c:surround_rate_allocation
    fn surround_rate_allocation(&self, frame_size: usize, rates: &mut [i32]) {
        let fs = i32::from(self.sample_rate);
        let frame_rate = fs / frame_size as i32;
        let streams = i32::from(self.layout.streams());
        let nb_lfe = i32::from(self.lfe_stream.is_some());
        let nb_coupled = i32::from(self.layout.coupled_streams());
        let nb_uncoupled = streams - nb_coupled - nb_lfe;
        let nb_normal = 2 * nb_coupled + nb_uncoupled;

        // Give each non-LFE channel enough bits per channel for coding band energy.
        let channel_offset = 40 * frame_rate.max(50);

        let bitrate = match self.requested_bitrate {
            Bitrate::Auto => nb_normal * (channel_offset + fs + 10000) + 8000 * nb_lfe,
            Bitrate::Max => nb_normal * 750000 + nb_lfe * 128000,
            Bitrate::BitsPerSecond(bits) => i32::try_from(bits.get()).unwrap_or(i32::MAX),
        };

        // The LFE gets a basic allocation beyond its band energies. The limit of 1/20 of the
        // bitrate avoids problems at very low rates.
        let lfe_offset = (bitrate / 20).min(3000) + 15 * frame_rate.max(50);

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

        // The products with `channel_rate` wrap if many channels share a stream at a high bitrate.
        for (i, rate) in rates.iter_mut().enumerate() {
            *rate = if i < usize::from(self.layout.coupled_streams()) {
                2 * channel_offset
                    + 0.max(stream_offset + (channel_rate.wrapping_mul(coupled_ratio) >> 8))
            } else if Some(i) != self.lfe_stream {
                channel_offset + 0.max(stream_offset + channel_rate)
            } else {
                0.max(lfe_offset + (channel_rate.wrapping_mul(lfe_ratio) >> 8))
            };
        }
    }

    /// Allocates an equal rate to Ambisonic (uncoupled) and non-diegetic (coupled) streams.
    // Upstream C: src/opus_multistream_encoder.c:ambisonics_rate_allocation
    fn ambisonics_rate_allocation(&self, frame_size: usize, rates: &mut [i32]) {
        let fs = i32::from(self.sample_rate);
        let streams = i32::from(self.layout.streams());
        let coupled = i32::from(self.layout.coupled_streams());
        let nb_channels = streams + coupled;
        let total_rate = match self.requested_bitrate {
            Bitrate::Auto => {
                (coupled + streams) * (fs + 60 * fs / frame_size as i32) + streams * 15000
            }
            Bitrate::Max => nb_channels * 750000,
            Bitrate::BitsPerSecond(bits) => i32::try_from(bits.get()).unwrap_or(i32::MAX),
        };
        let per_stream_rate = total_rate / streams;
        rates.fill(per_stream_rate);
    }

    /// Encodes one frame of every stream and returns the packet length.
    ///
    /// `samples` is the input of the streams' tonality analysis.
    // Upstream C: src/opus_multistream_encoder.c:opus_multistream_encode_native
    pub(crate) fn encode_native(
        &mut self,
        pcm: &ChannelSource<'_>,
        data: &mut [u8],
        samples: DownmixInput<'_>,
        loud_input: LoudInput,
    ) -> Result<usize, Error> {
        let streams = usize::from(self.layout.streams());
        let coupled = usize::from(self.layout.coupled_streams());
        let channels = self.layout.channels();
        let application = self.application;
        let analysis_frame_size = frame_size(samples.len(), channels)?;
        let mut max_data_bytes = data.len();
        let Some(first) = self.encoders.first() else {
            return Err(Error::BadArg);
        };
        let fs = first.fs;
        let vbr = first.use_vbr;
        let celt_mode = first.celt_enc.mode;

        let frame_size =
            frame_size_select(application, analysis_frame_size, self.variable_duration, fs)?;
        let frame_rate = fs / frame_size as u32;

        // The smallest packet the encoder can produce, with an extra ToC byte per stream for
        // 100 ms.
        let mut smallest_packet = streams * 2 - 1;
        if frame_rate == 10 {
            smallest_packet += streams;
        }
        if max_data_bytes < smallest_packet {
            return Err(Error::BufferTooSmall);
        }
        let surround_masks = self.mapping_type == MappingType::Surround
            && application != Application::RestrictedSilk;
        // Surround layouts have at most 8 channels.
        let mut band_smr = [0f32; 21 * VORBIS_MAPPINGS.len()];
        if surround_masks {
            self.surround_analysis(celt_mode, pcm, frame_size, &mut band_smr)?;
        }

        let mut bitrates = [0i32; 256];
        let rate_sum = self.rate_allocation(frame_size, &mut bitrates);

        if !vbr {
            match self.requested_bitrate {
                Bitrate::Auto => {
                    let bits = bitrate_to_bits(rate_sum, fs, frame_size);
                    max_data_bytes = max_data_bytes.min((bits as usize + 4) / 8);
                }
                Bitrate::Max => {}
                Bitrate::BitsPerSecond(rate) => {
                    let bits = bitrate_to_bits(rate.get(), fs, frame_size);
                    max_data_bytes =
                        max_data_bytes.min(smallest_packet.max((bits as usize + 4) / 8));
                }
            }
        }
        let bitrate_bps = i32::from(self.requested_bitrate);
        for (s, (encoder, &rate)) in self.encoders.iter_mut().zip(&bitrates).enumerate() {
            // Upstream passes the raw rate, and a rate of 0 or less leaves the stream unchanged.
            if let Ok(bitrate) = Bitrate::try_from(rate) {
                encoder.set_bitrate(bitrate);
            }
            match self.mapping_type {
                MappingType::Surround => {
                    // Upstream compares the raw setting, so `OPUS_AUTO` and
                    // `OPUS_BITRATE_MAX` select narrowband.
                    let mut equiv_rate = bitrate_bps;
                    let channels = channels as i32;
                    if frame_rate > 50 {
                        equiv_rate -= 60 * (frame_rate - 50) as i32 * channels;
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
        let mut tot_size = 0;
        for s in 0..streams {
            let mixed = if s < coupled {
                let (Some(left), Some(right)) = (
                    self.layout.left_channels(s).next(),
                    self.layout.right_channels(s).next(),
                ) else {
                    return Err(Error::BadArg);
                };
                pcm.copy_channel_in(&mut self.buf, 2, channels, left, frame_size)?;
                pcm.copy_channel_in(&mut self.buf[1..], 2, channels, right, frame_size)?;
                if surround_masks {
                    band_log_e[..21].copy_from_slice(&band_smr[21 * left..21 * left + 21]);
                    band_log_e[21..].copy_from_slice(&band_smr[21 * right..21 * right + 21]);
                }
                MixedChannels::Two(left, right)
            } else {
                let Some(chan) = self.layout.mono_channels(s).next() else {
                    return Err(Error::BadArg);
                };
                pcm.copy_channel_in(&mut self.buf, 1, channels, chan, frame_size)?;
                if surround_masks {
                    band_log_e[..21].copy_from_slice(&band_smr[21 * chan..21 * chan + 21]);
                }
                MixedChannels::One(chan)
            };
            let stream_channels = if s < coupled { 2 } else { 1 };
            let encoder = &mut self.encoders[s];
            if surround_masks {
                let _ = encoder.set_energy_mask(Some(&band_log_e[..21 * stream_channels]));
            }
            let later_streams = streams - s - 1;
            let last = later_streams == 0;
            // Each later stream needs two bytes, and the last of them one.
            let mut reserved = (2 * later_streams).saturating_sub(1);
            // 100 ms packets need an extra ToC byte per stream.
            if frame_rate == 10 {
                reserved += later_streams;
            }
            let mut curr_max = (max_data_bytes - tot_size)
                .saturating_sub(reserved)
                .min(MS_FRAME_TMP);
            // The repacketizer adds one or two bytes to self-delimit all but the last stream.
            if !last {
                curr_max = curr_max.saturating_sub(if curr_max > 253 { 2 } else { 1 });
            }
            if !vbr && last {
                let rate = bits_to_bitrate(8 * curr_max as u32, fs, frame_size);
                if let Ok(bitrate) = Bitrate::try_from(rate as i32) {
                    encoder.set_bitrate(bitrate);
                }
            }
            let len = encoder.encode_native(
                &self.buf[..frame_size * stream_channels],
                &mut self.tmp_data[..curr_max],
                &AnalysisInput {
                    samples,
                    channels,
                    mixed,
                },
                loud_input,
            )?;
            // The packet of a stream can have several frames, as 60 ms CELT produces.
            // Upstream does not check the result, since the budget above always leaves room.
            let len = merge_packets(
                &self.tmp_data,
                &[len],
                &mut data[tot_size..max_data_bytes],
                if last {
                    Framing::Standard
                } else {
                    Framing::SelfDelimited
                },
                if !vbr && last {
                    Fill::Length
                } else {
                    Fill::Extensions
                },
            )?;
            tot_size += len;
        }
        Ok(tot_size)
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
