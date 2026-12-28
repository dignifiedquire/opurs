//! Projection Opus encoder wrapper.
// Upstream C: `src/opus_projection_encoder.c`

use alloc::vec::Vec;

#[cfg(feature = "qext")]
use crate::enums::Qext;
use crate::{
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

/// A codec state mixing Ambisonics channels into the streams of multistream Opus packets.
///
/// The page of [`projection`](crate::projection) has a guide.
// Upstream C: include/opus_projection.h:OpusProjectionEncoder
#[derive(Clone, Debug)]
pub struct Encoder {
    mixing_matrix: MappingMatrix,
    demixing_matrix: MappingMatrix,
    encoder: multistream::Encoder,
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
    /// Creates an encoder for `channels` Ambisonics channels.
    ///
    /// The encoder supports the orders 1 to 5. Order `n` has `(n + 1)^2` channels, and two
    /// non-diegetic channels can follow them.
    ///
    /// [`Encoder::layout`] and [`Encoder::demixing_matrix`] return what a
    /// [`Decoder`](crate::projection::Decoder) needs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unimplemented`] if `channels` belongs to order 0 or to an order from 6 to
    /// 14, and [`Error::BadArg`] if it belongs to no order or `family` is not
    /// [`MappingFamily::AmbisonicsProjection`].
    // Upstream C: include/opus_projection.h:opus_projection_ambisonics_encoder_create
    pub fn new(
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
        let encoder = multistream::Encoder::new(sample_rate, &layout, application)?;

        Ok(Self {
            mixing_matrix,
            demixing_matrix,
            encoder,
        })
    }

    /// Returns the streams the encoder codes, one channel per decoded channel.
    // Upstream C: include/opus_projection.h:opus_projection_ambisonics_encoder_create
    #[must_use]
    pub fn layout(&self) -> &Layout {
        self.encoder.layout()
    }

    /// Returns the matrix a decoder demixes the decoded channels with.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn demixing_matrix(&self) -> DemixingMatrix {
        let rows = self.demixing_matrix.rows();
        let data = self.demixing_matrix.data();
        let layout = self.layout();
        let input_channels = layout.streams() + layout.coupled_streams();
        let output_channels = layout.channels();
        let mut bytes = Vec::with_capacity(2 * input_channels * output_channels);
        for i in 0..input_channels {
            for j in 0..output_channels {
                bytes.extend_from_slice(&data[rows * i + j].to_le_bytes());
            }
        }
        DemixingMatrix::new(&bytes, self.demixing_matrix.gain())
    }

    /// Encodes a frame of interleaved `i16` samples into `data`, and returns the bytes written.
    ///
    /// The frame size is `pcm.len()` divided by the channel count, and must be a valid Opus frame
    /// size at the encoder's sample rate. The encoder fits the packet to `data`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `pcm` holds no valid frame, and [`Error::BufferTooSmall`] if
    /// `data` has less than about two bytes per stream.
    // Upstream C: include/opus_projection.h:opus_projection_encode
    pub fn encode(&mut self, pcm: &[i16], data: &mut [u8]) -> Result<usize, Error> {
        self.encoder.encode_native(
            &ChannelSource::Mixed(&ChannelSource::Int(pcm), &self.mixing_matrix),
            data,
            DownmixInput::Int(pcm),
            LoudInput::Keep,
        )
    }

    /// Encodes a frame of interleaved `f32` samples into `data`, and returns the bytes written.
    ///
    /// The frame size is as for [`encode`](Self::encode). Loud samples are treated as in
    /// [`crate::Encoder::encode_float`].
    // Upstream C: include/opus_projection.h:opus_projection_encode_float
    pub fn encode_float(&mut self, pcm: &[f32], data: &mut [u8]) -> Result<usize, Error> {
        self.encoder.encode_native(
            &ChannelSource::Mixed(&ChannelSource::Float(pcm), &self.mixing_matrix),
            data,
            DownmixInput::Float(pcm),
            LoudInput::Silence,
        )
    }

    /// Encodes a frame of interleaved 24-bit samples in `i32` into `data`, and returns the bytes
    /// written.
    ///
    /// The frame size is as for [`encode`](Self::encode).
    // Upstream C: include/opus_projection.h:opus_projection_encode24
    pub fn encode24(&mut self, pcm: &[i32], data: &mut [u8]) -> Result<usize, Error> {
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

    /// Sets the application of every stream, as [`crate::Encoder::set_application`] does.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] where [`crate::Encoder::set_application`]
    /// does.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_application(&mut self, application: Application) -> Result<(), Error> {
        self.encoder.set_application(application)
    }

    /// Sets the total bitrate the next encode splits across the streams.
    ///
    /// The default is [`Bitrate::Auto`]. Explicit bitrates are limited to at
    /// least 500 b/s and at most 750 kb/s for each channel.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        self.encoder.set_bitrate(bitrate);
    }

    /// Sets the complexity of every stream, as [`crate::Encoder::set_complexity`] does.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.encoder.set_complexity(complexity);
    }

    /// Sets the bitrate control mode of every stream, as [`crate::Encoder::set_rate_control`] does.
    ///
    /// With [`RateControl::Cbr`], all packets have the same length. The last
    /// stream fills the bytes that the others leave.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        self.encoder.set_rate_control(rate_control);
    }

    /// Sets the coded bandwidth of every stream, or lets each choose with `None` (default).
    ///
    /// [`crate::Encoder::set_bandwidth`] describes the effect on a stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_bandwidth(&mut self, bandwidth: Option<Bandwidth>) {
        self.encoder.set_bandwidth(bandwidth);
    }

    /// Sets the widest bandwidth every stream may choose, [`Bandwidth::Fullband`] by default.
    ///
    /// [`crate::Encoder::set_max_bandwidth`] describes the effect on a stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_max_bandwidth(&mut self, bandwidth: Bandwidth) {
        self.encoder.set_max_bandwidth(bandwidth);
    }

    /// Sets the signal type hint of every stream, or lets each detect it with `None` (default).
    ///
    /// [`crate::Encoder::set_signal`] describes the effect on a stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        self.encoder.set_signal(signal);
    }

    /// Sets in-band FEC on every stream, as [`crate::Encoder::set_inband_fec`] does.
    ///
    /// Only streams with speech carry FEC data.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        self.encoder.set_inband_fec(fec);
    }

    /// Sets the expected packet loss of every stream, as [`crate::Encoder::set_packet_loss`] does.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_packet_loss(&mut self, loss: PacketLoss) {
        self.encoder.set_packet_loss(loss);
    }

    /// Sets discontinuous transmission on every stream, as [`crate::Encoder::set_dtx`] does.
    ///
    /// Each stream stops by itself, but the packet still has a part for it.
    /// With silence in all channels, a packet has about two bytes for each
    /// stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_dtx(&mut self, dtx: Dtx) {
        self.encoder.set_dtx(dtx);
    }

    /// Forces mono or stereo coding on every stream, or lets each choose with `None` (default).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Channels::Stereo`] if a stream is mono.
    /// The coupled streams have the new setting even then.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        self.encoder.set_force_channels(channels)
    }

    /// Sets the bit depth of the input signal, as [`crate::Encoder::set_lsb_depth`] does.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        self.encoder.set_lsb_depth(depth);
    }

    /// Sets the duration of each coded frame, or follows the input with `None` (default).
    ///
    /// [`crate::Encoder::set_frame_duration`] describes how much input an
    /// encode then takes.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_frame_duration(&mut self, duration: Option<FrameDuration>) {
        self.encoder.set_frame_duration(duration);
    }

    /// Sets whether frames of every stream may depend on earlier frames, as they do by default.
    ///
    /// [`crate::Encoder::set_prediction`] describes the effect on losses and
    /// bitrate.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_prediction(&mut self, prediction: Prediction) {
        self.encoder.set_prediction(prediction);
    }

    /// Sets whether intensity stereo may invert the phase of a channel, as it does by default.
    ///
    /// [`crate::Encoder::set_phase_inversion`] describes when to switch it off.
    /// An encoder created with [`Application::RestrictedSilk`] ignores the
    /// setting.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.encoder.set_phase_inversion(phase_inversion);
    }

    /// Sets whether packets use the quality extension (Opus HD).
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        self.encoder.set_qext(qext);
    }

    /// Resets every stream, as [`crate::Encoder::reset`] does.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn reset(&mut self) {
        self.encoder.reset();
    }

    /// Returns the encoder of stream `index`, or `None` past the last stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn stream(&self, index: usize) -> Option<&opus::Encoder> {
        self.encoder.stream(index)
    }

    /// Returns the encoder of stream `index` to change, or `None` past the last stream.
    ///
    /// Each encode sets the bitrate of all streams again. Other settings stay.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn stream_mut(&mut self, index: usize) -> Option<&mut opus::Encoder> {
        self.encoder.stream_mut(index)
    }

    /// Returns the sample rate of the input.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.encoder.sample_rate()
    }

    /// Returns the application of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn application(&self) -> Application {
        self.encoder.application()
    }

    /// Returns the sum of the streams' bitrates, in bits per second.
    ///
    /// A new [`Encoder::set_bitrate`] shows only after the next encode.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn bitrate(&self) -> u32 {
        self.encoder.bitrate()
    }

    /// Returns the complexity of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        self.encoder.complexity()
    }

    /// Returns the bitrate control mode of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn rate_control(&self) -> RateControl {
        self.encoder.rate_control()
    }

    /// Returns the first stream's bandwidth.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn bandwidth(&self) -> Bandwidth {
        self.encoder.bandwidth()
    }

    /// Returns the widest bandwidth the first stream may choose.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.encoder.max_bandwidth()
    }

    /// Returns the signal type hint of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn signal(&self) -> Option<Signal> {
        self.encoder.signal()
    }

    /// Returns the in-band FEC setting of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn inband_fec(&self) -> InbandFec {
        self.encoder.inband_fec()
    }

    /// Returns the expected packet loss percentage of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn packet_loss(&self) -> PacketLoss {
        self.encoder.packet_loss()
    }

    /// Returns the discontinuous transmission setting of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn dtx(&self) -> Dtx {
        self.encoder.dtx()
    }

    /// Returns the forced channel count of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn force_channels(&self) -> Option<Channels> {
        self.encoder.force_channels()
    }

    /// Returns the input bit depth of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn lsb_depth(&self) -> LsbDepth {
        self.encoder.lsb_depth()
    }

    /// Returns the frame duration setting.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn frame_duration(&self) -> Option<FrameDuration> {
        self.encoder.frame_duration()
    }

    /// Returns the inter-frame prediction setting of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn prediction(&self) -> Prediction {
        self.encoder.prediction()
    }

    /// Returns the phase inversion setting of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.encoder.phase_inversion()
    }

    /// Returns the quality extension setting of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[cfg(feature = "qext")]
    #[must_use]
    pub fn qext(&self) -> Qext {
        self.encoder.qext()
    }

    /// Returns the samples per channel the first stream delays its input by.
    ///
    /// The other streams have the same delay, except after [`Encoder::set_application`] failed.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn lookahead(&self) -> usize {
        self.encoder.lookahead()
    }

    /// Returns the XOR of the streams' range coder states after the last packet.
    // Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.encoder.final_range()
    }
}
