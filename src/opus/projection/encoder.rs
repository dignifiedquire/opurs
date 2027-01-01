//! Projection Opus encoder wrapper.
// Upstream C: `src/opus_projection_encoder.c`

use alloc::vec::Vec;

#[cfg(feature = "qext")]
use crate::enums::Qext;
use crate::{
    arithmetic::{Arithmetic, Float},
    enums::{
        Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, FrameDuration, InbandFec,
        LsbDepth, PacketLoss, PhaseInversion, Prediction, RateControl, SampleRate, Signal,
    },
    error::Error,
    opus,
    opus::{
        downmix::DownmixInput,
        encoder::LoudInput,
        multistream,
        multistream::{
            encoder::ChannelSource,
            layout::{Layout, MappingFamily, ambisonics_order},
        },
        projection::{
            matrix::{DemixingMatrix, MappingMatrix},
            tables::mixing_matrix_def,
        },
    },
};

/// Contains the complete state of a projection Opus encoder.
///
/// It can be freely copied. The page of [`projection`](crate::projection) has a
/// guide.
// Upstream C: include/opus_projection.h:OpusProjectionEncoder
#[doc(alias = "OpusProjectionEncoder")]
#[derive(Clone, Debug)]
pub struct Encoder<A: Arithmetic = Float> {
    mixing_matrix: MappingMatrix,
    demixing_matrix: MappingMatrix,
    encoder: multistream::Encoder<A>,
}

/// Returns the stream count, the coupled stream count and the Ambisonics order plus one.
// Upstream C: src/opus_projection_encoder.c:get_streams_from_channels
fn streams_for_channels(channels: u8, family: MappingFamily) -> Result<(u8, u8, u8), Error> {
    if family != MappingFamily::AmbisonicsProjection {
        return Err(Error::BadArg);
    }
    let (order_plus_one, _) = ambisonics_order(channels).ok_or(Error::BadArg)?;
    Ok((channels.div_ceil(2), channels / 2, order_plus_one))
}

impl Encoder {
    /// Creates a projection encoder for `channels` Ambisonics channels.
    ///
    /// For mapping family 3 (ambisonics),
    /// [RFC 8486](https://www.rfc-editor.org/rfc/rfc8486) allows `(1 + n)^2` channels,
    /// optionally plus 2 non-diegetic channels, for ambisonic order `n` from 0 to 14.
    /// The encoder has built-in projection matrices only for orders 1 to 5.
    ///
    /// - `sample_rate`: Sampling rate of the input signal.
    /// - `channels`: Number of channels in the input signal.
    /// - `family`: The mapping family to use for selecting the appropriate
    ///   projection. This must be [`MappingFamily::AmbisonicsProjection`].
    /// - `application`: The target encoder application.
    ///   [`Application::Voip`] processes the signal for improved speech
    ///   intelligibility. [`Application::Audio`] favors faithfulness to the original
    ///   input. [`Application::RestrictedLowDelay`] configures the minimum possible
    ///   coding delay by disabling certain modes of operation.
    ///
    /// [`Encoder::layout`] returns the total number of streams and the number of
    /// coupled (2 channel) streams that will be encoded from the input.
    /// [`Encoder::demixing_matrix`] returns the matrix for the
    /// [`Decoder`](crate::projection::Decoder).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unimplemented`] if there is no built-in projection matrix for
    /// the ambisonic order, and [`Error::BadArg`] if `channels` belongs to no order or
    /// `family` is another one.
    // Upstream C: include/opus_projection.h:opus_projection_ambisonics_encoder_create
    #[doc(alias = "opus_projection_ambisonics_encoder_create")]
    #[doc(alias = "opus_projection_ambisonics_encoder_init")]
    pub fn new(
        sample_rate: SampleRate,
        channels: u8,
        family: MappingFamily,
        application: Application,
    ) -> Result<Self, Error> {
        Self::with_arithmetic(Float, sample_rate, channels, family, application)
    }
}

impl<A: Arithmetic> Encoder<A> {
    /// Creates a projection encoder that computes with `arithmetic`.
    ///
    /// The other arguments and the errors are as for [`new`](Encoder::new).
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        channels: u8,
        family: MappingFamily,
        application: Application,
    ) -> Result<Self, Error> {
        let (streams, coupled_streams, order_plus_one) = streams_for_channels(channels, family)?;
        let def = mixing_matrix_def(order_plus_one).ok_or(Error::Unimplemented)?;
        let mixing_matrix = MappingMatrix::new(def.rows, def.cols, def.gain, def.data)?;
        let demixing_matrix = mixing_matrix.transpose();

        let input_channels = usize::from(streams) + usize::from(coupled_streams);
        let channel_count = usize::from(channels);
        if input_channels > mixing_matrix.rows()
            || channel_count > mixing_matrix.cols()
            || channel_count > demixing_matrix.rows()
            || input_channels > demixing_matrix.cols()
        {
            return Err(Error::BadArg);
        }

        let mapping: Vec<u8> = (0..channels).collect();
        let layout = Layout::new(streams, coupled_streams, &mapping)?;
        let encoder =
            multistream::Encoder::with_arithmetic(arithmetic, sample_rate, &layout, application)?;

        Ok(Self {
            mixing_matrix,
            demixing_matrix,
            encoder,
        })
    }

    /// Returns the channel configuration, as the decoder needs it.
    ///
    /// It has as many channels as the streams decode to, in the same order.
    // Upstream C: include/opus_projection.h:opus_projection_ambisonics_encoder_create
    #[must_use]
    pub fn layout(&self) -> &Layout {
        self.encoder.layout()
    }

    /// Returns the demixing matrix from the encoder.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_PROJECTION_GET_DEMIXING_MATRIX")]
    #[must_use]
    pub fn demixing_matrix(&self) -> DemixingMatrix {
        let rows = self.demixing_matrix.rows();
        let data = self.demixing_matrix.data();
        let layout = self.layout();
        let input_channels = layout.decoded_channels();
        let output_channels = layout.channels();
        let mut bytes = Vec::with_capacity(2 * input_channels * output_channels);
        for i in 0..input_channels {
            for j in 0..output_channels {
                bytes.extend_from_slice(&data[rows * i + j].to_le_bytes());
            }
        }
        DemixingMatrix::new(&bytes, self.demixing_matrix.gain())
    }

    /// Encodes a projection Opus frame, and returns the length of the encoded packet in bytes.
    ///
    /// - `pcm`: The input signal as interleaved samples. This must contain
    ///   `frame_size * channels` samples, where `channels` is the number of channels
    ///   of the encoder. `frame_size` is the number of samples per channel in the
    ///   input signal, and must be an Opus frame size for the encoder's sampling
    ///   rate. For example, at 48 kHz the permitted values are 120, 240, 480, 960,
    ///   1920, 2880, 3840, 4800 and 5760. Passing in a duration of less than 10 ms
    ///   (480 samples at 48 kHz) will prevent the encoder from using the LPC or
    ///   hybrid modes.
    /// - `data`: Output payload. Its length may be used to impose an upper limit on
    ///   the instant bitrate, but should not be used as the only bitrate control. Use
    ///   [`Encoder::set_bitrate`] to control the bitrate.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `pcm` holds no valid frame, and [`Error::BufferTooSmall`] if
    /// `data` has less than about two bytes per stream.
    // Upstream C: include/opus_projection.h:opus_projection_encode
    #[doc(alias = "opus_projection_encode")]
    pub fn encode(&mut self, pcm: &[i16], data: &mut [u8]) -> Result<usize, Error> {
        A::projection_encode(self, pcm, data)
    }

    /// Encodes a projection Opus frame from floating point input, and returns the length of the
    /// encoded packet in bytes.
    ///
    /// - `pcm`: The input signal as interleaved samples with a normal range of
    ///   +/-1.0. Samples with a range beyond +/-1.0 are supported but will be clipped
    ///   by decoders using the integer API and should only be used if it is known that
    ///   the far end supports extended dynamic range. The number of samples is as for
    ///   [`encode`](Self::encode).
    /// - `data`: Output payload, as for [`encode`](Self::encode).
    ///
    /// The LPC and hybrid modes clip samples beyond +/-1.0 in the encoder. A stream
    /// with a NaN, or with a sum of squares of 1e9 or more after the high-pass
    /// filter, is coded as silence.
    // Upstream C: include/opus_projection.h:opus_projection_encode_float
    #[doc(alias = "opus_projection_encode_float")]
    pub fn encode_float(&mut self, pcm: &[f32], data: &mut [u8]) -> Result<usize, Error> {
        A::projection_encode_float(self, pcm, data)
    }

    /// Encodes a projection Opus frame from 24-bit input, and returns the length of the encoded
    /// packet in bytes.
    ///
    /// - `pcm`: The input signal as interleaved samples representing (or slightly
    ///   exceeding) 24-bit values. The number of samples is as for
    ///   [`encode`](Self::encode).
    /// - `data`: Output payload, as for [`encode`](Self::encode).
    // Upstream C: include/opus_projection.h:opus_projection_encode24
    #[doc(alias = "opus_projection_encode24")]
    pub fn encode24(&mut self, pcm: &[i32], data: &mut [u8]) -> Result<usize, Error> {
        A::projection_encode24(self, pcm, data)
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
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_APPLICATION")]
    pub fn set_application(&mut self, application: Application) -> Result<(), Error> {
        self.encoder.set_application(application)
    }

    /// Configures the total bitrate of all streams in the encoder.
    ///
    /// Rates from 500 to 750000 bits per second for each channel are meaningful, as
    /// well as the special values [`Bitrate::Auto`] and [`Bitrate::Max`]. The value
    /// [`Bitrate::Max`] can be used to cause the codec to use as much rate as it can,
    /// which is useful for controlling the rate by adjusting the output buffer size.
    /// The default is determined based on the number of channels and the input
    /// sampling rate.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_BITRATE")]
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        self.encoder.set_bitrate(bitrate);
    }

    /// Configures the encoder's computational complexity.
    ///
    /// The supported range is 0-10 inclusive with 10 representing the highest
    /// complexity. [`crate::Encoder::set_complexity`] lists what each value does.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_COMPLEXITY")]
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.encoder.set_complexity(complexity);
    }

    /// Enables or disables variable bitrate (VBR) and constrained VBR in the encoder.
    ///
    /// [`crate::Encoder::set_rate_control`] describes when to use which. The
    /// configured bitrate may not be met exactly because frames must be an integer
    /// number of bytes in length. With [`RateControl::Cbr`], all packets have the
    /// same length. The last stream fills the bytes that the others leave.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_VBR")]
    #[doc(alias = "OPUS_SET_VBR_CONSTRAINT")]
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        self.encoder.set_rate_control(rate_control);
    }

    /// Sets the encoder's bandpass to a specific value, or to automatic with `None` (default).
    ///
    /// This prevents the encoder from automatically selecting the bandpass based on
    /// the available bitrate. If an application knows the bandpass of the input audio
    /// it is providing, it should normally use [`Encoder::set_max_bandwidth`]
    /// instead, which still gives the encoder the freedom to reduce the bandpass when
    /// the bitrate becomes too low, for better overall quality.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_BANDWIDTH")]
    pub fn set_bandwidth(&mut self, bandwidth: Option<Bandwidth>) {
        self.encoder.set_bandwidth(bandwidth);
    }

    /// Configures the maximum bandpass that the encoder will select automatically.
    ///
    /// Applications should normally use this instead of [`Encoder::set_bandwidth`]
    /// (leaving that set to the default, `None`). This allows the application to set
    /// an upper bound based on the type of input it is providing, but still gives the
    /// encoder the freedom to reduce the bandpass when the bitrate becomes too low,
    /// for better overall quality. The default is [`Bandwidth::Fullband`].
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_MAX_BANDWIDTH")]
    pub fn set_max_bandwidth(&mut self, bandwidth: Bandwidth) {
        self.encoder.set_max_bandwidth(bandwidth);
    }

    /// Configures the type of signal being encoded, or detects it with `None` (default).
    ///
    /// This is a hint which helps the encoder's mode selection.
    /// [`Signal::Voice`] biases thresholds towards choosing LPC or Hybrid modes, and
    /// [`Signal::Music`] towards choosing MDCT modes.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_SIGNAL")]
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        self.encoder.set_signal(signal);
    }

    /// Configures the encoder's use of in-band forward error correction (FEC).
    ///
    /// This is only applicable to the LPC layer. [`crate::Encoder::set_inband_fec`]
    /// describes the bitrates it needs.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_INBAND_FEC")]
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        self.encoder.set_inband_fec(fec);
    }

    /// Configures the encoder's expected packet loss percentage (default 0).
    ///
    /// Higher values trigger progressively more loss resistant behavior in the
    /// encoder at the expense of quality at a given bitrate in the absence of packet
    /// loss, but greater quality under loss.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_PACKET_LOSS_PERC")]
    pub fn set_packet_loss(&mut self, loss: PacketLoss) {
        self.encoder.set_packet_loss(loss);
    }

    /// Configures the encoder's use of discontinuous transmission (DTX), off by default.
    ///
    /// [`crate::Encoder::set_dtx`] describes the packets of a stream. Each stream
    /// stops by itself, but the packet still has a part for it. With silence in all
    /// channels, a packet has about two bytes for each stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_DTX")]
    pub fn set_dtx(&mut self, dtx: Dtx) {
        self.encoder.set_dtx(dtx);
    }

    /// Configures mono/stereo forcing in the encoder, or no forcing with `None` (default).
    ///
    /// This can force the encoder to produce packets encoded as either mono or
    /// stereo, regardless of the format of the input audio. This is useful when the
    /// caller knows that the input signal is currently a mono source embedded in a
    /// stereo stream.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Channels::Stereo`] if a stream is uncoupled.
    /// The coupled streams have the new setting even then.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_FORCE_CHANNELS")]
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        self.encoder.set_force_channels(channels)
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
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_LSB_DEPTH")]
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        self.encoder.set_lsb_depth(depth);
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
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_EXPERT_FRAME_DURATION")]
    pub fn set_frame_duration(&mut self, duration: Option<FrameDuration>) {
        self.encoder.set_frame_duration(duration);
    }

    /// Enables or disables almost all use of prediction, enabled by default.
    ///
    /// Disabling it makes frames almost completely independent. This reduces quality.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_PREDICTION_DISABLED")]
    pub fn set_prediction(&mut self, prediction: Prediction) {
        self.encoder.set_prediction(prediction);
    }

    /// Enables or disables the use of phase inversion for intensity stereo, enabled by default.
    ///
    /// Disabling it improves the quality of mono downmixes, but slightly reduces
    /// normal stereo quality. An encoder created with [`Application::RestrictedSilk`]
    /// ignores the setting.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_PHASE_INVERSION_DISABLED")]
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.encoder.set_phase_inversion(phase_inversion);
    }

    /// Resets the codec state to be equivalent to a freshly initialized state.
    ///
    /// This should be called when switching streams in order to prevent the back to
    /// back decoding from giving different results from one at a time decoding. The
    /// settings stay, except a DRED duration of a single stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_RESET_STATE")]
    pub fn reset(&mut self) {
        self.encoder.reset();
    }

    /// Returns the encoder state for an individual stream of the projection encoder.
    ///
    /// `index` is the index of the stream. This must be less than the number of
    /// streams, or the result is `None`.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_MULTISTREAM_GET_ENCODER_STATE")]
    #[must_use]
    pub fn stream(&self, index: usize) -> Option<&opus::Encoder<A>> {
        self.encoder.stream(index)
    }

    /// Returns the encoder state for an individual stream, to apply settings to it.
    ///
    /// `index` is the index of the stream. This must be less than the number of
    /// streams, or the result is `None`.
    ///
    /// Each encode sets the bitrate of all streams again. Other settings stay.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_MULTISTREAM_GET_ENCODER_STATE")]
    pub fn stream_mut(&mut self, index: usize) -> Option<&mut opus::Encoder<A>> {
        self.encoder.stream_mut(index)
    }

    /// Returns the sampling rate the encoder was initialized with.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_SAMPLE_RATE")]
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.encoder.sample_rate()
    }

    /// Returns the configured application of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_APPLICATION")]
    #[must_use]
    pub fn application(&self) -> Application {
        self.encoder.application()
    }

    /// Returns the sum of the streams' bitrates, in bits per second.
    ///
    /// A new [`Encoder::set_bitrate`] shows only after the next encode.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_BITRATE")]
    #[must_use]
    pub fn bitrate(&self) -> u32 {
        self.encoder.bitrate()
    }

    /// Returns the complexity configuration of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_COMPLEXITY")]
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        self.encoder.complexity()
    }

    /// Returns the bitrate control mode of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_VBR")]
    #[doc(alias = "OPUS_GET_VBR_CONSTRAINT")]
    #[must_use]
    pub fn rate_control(&self) -> RateControl {
        self.encoder.rate_control()
    }

    /// Returns the bandpass that the encoder chose for the last frame of the first stream, or
    /// fullband before the first frame.
    ///
    /// SILK frames can keep the bandpass of earlier frames for a while.
    /// [`Packet::bandwidth`](crate::packet::Packet::bandwidth) returns that of a
    /// packet.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_BANDWIDTH")]
    #[must_use]
    pub fn bandwidth(&self) -> Bandwidth {
        self.encoder.bandwidth()
    }

    /// Returns the configured maximum allowed bandpass of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_MAX_BANDWIDTH")]
    #[must_use]
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.encoder.max_bandwidth()
    }

    /// Returns the configured signal type of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_SIGNAL")]
    #[must_use]
    pub fn signal(&self) -> Option<Signal> {
        self.encoder.signal()
    }

    /// Returns the configured use of in-band forward error correction of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_INBAND_FEC")]
    #[must_use]
    pub fn inband_fec(&self) -> InbandFec {
        self.encoder.inband_fec()
    }

    /// Returns the configured packet loss percentage of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_PACKET_LOSS_PERC")]
    #[must_use]
    pub fn packet_loss(&self) -> PacketLoss {
        self.encoder.packet_loss()
    }

    /// Returns the configured use of discontinuous transmission of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_DTX")]
    #[must_use]
    pub fn dtx(&self) -> Dtx {
        self.encoder.dtx()
    }

    /// Returns the forced channel configuration of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_FORCE_CHANNELS")]
    #[must_use]
    pub fn force_channels(&self) -> Option<Channels> {
        self.encoder.force_channels()
    }

    /// Returns the configured signal depth of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_LSB_DEPTH")]
    #[must_use]
    pub fn lsb_depth(&self) -> LsbDepth {
        self.encoder.lsb_depth()
    }

    /// Returns the configured use of variable duration frames.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_EXPERT_FRAME_DURATION")]
    #[must_use]
    pub fn frame_duration(&self) -> Option<FrameDuration> {
        self.encoder.frame_duration()
    }

    /// Returns the configured prediction status of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_PREDICTION_DISABLED")]
    #[must_use]
    pub fn prediction(&self) -> Prediction {
        self.encoder.prediction()
    }

    /// Returns the configured phase inversion status of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_PHASE_INVERSION_DISABLED")]
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.encoder.phase_inversion()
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
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_LOOKAHEAD")]
    #[must_use]
    pub fn lookahead(&self) -> usize {
        self.encoder.lookahead()
    }

    /// Returns the final state of the codec's entropy coder, combined by XOR over the streams.
    ///
    /// This is used for testing purposes. The encoder and decoder state should be
    /// identical after coding a payload (assuming no data corruption or software
    /// bugs).
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_FINAL_RANGE")]
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.encoder.final_range()
    }
}

impl Encoder {
    /// Enables or disables the quality extension (QEXT), off by default.
    ///
    /// **Warning: This will hurt audio quality unless operating at a very high
    /// bitrate.** [`Qext`] describes the bitrates and the compatibility.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_SET_QEXT")]
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        self.encoder.set_qext(qext);
    }

    /// Returns the configured quality extension (QEXT) of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[doc(alias = "OPUS_GET_QEXT")]
    #[cfg(feature = "qext")]
    #[must_use]
    pub fn qext(&self) -> Qext {
        self.encoder.qext()
    }

    pub(crate) fn encode_i16(&mut self, pcm: &[i16], data: &mut [u8]) -> Result<usize, Error> {
        self.encoder.encode_native(
            &ChannelSource::Mixed(&ChannelSource::Int(pcm), &self.mixing_matrix),
            data,
            DownmixInput::Int(pcm),
            LoudInput::Keep,
        )
    }

    pub(crate) fn encode_f32(&mut self, pcm: &[f32], data: &mut [u8]) -> Result<usize, Error> {
        self.encoder.encode_native(
            &ChannelSource::Mixed(&ChannelSource::Float(pcm), &self.mixing_matrix),
            data,
            DownmixInput::Float(pcm),
            LoudInput::Silence,
        )
    }

    pub(crate) fn encode_i24(&mut self, pcm: &[i32], data: &mut [u8]) -> Result<usize, Error> {
        // Upstream analyzes this input with `downmix_int`, reading the 32-bit samples as
        // 16-bit halves in memory order.
        let analysis_input = DownmixInput::Int24AsInt(pcm);
        self.encoder.encode_native(
            &ChannelSource::Mixed(&ChannelSource::Int24(pcm), &self.mixing_matrix),
            data,
            analysis_input,
            LoudInput::Keep,
        )
    }
}
