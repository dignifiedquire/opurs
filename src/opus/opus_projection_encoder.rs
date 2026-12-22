//! Projection Opus encoder wrapper.
//!
//! Upstream C: `src/opus_projection_encoder.c`

#[cfg(feature = "qext")]
use crate::enums::Qext;
use crate::{
    enums::{
        Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, FrameDuration, InbandFec,
        LsbDepth, PacketLoss, PhaseInversion, Prediction, RateControl, SampleRate, Signal,
    },
    error::Error,
    opus::{
        analysis::DownmixInput,
        mapping_matrix::{DemixingMatrix, MappingMatrix},
        opus_encoder,
        opus_multistream::{Layout, MappingFamily, frame_size},
        opus_multistream_encoder::{self, ChannelSource},
        projection_matrices::projection_matrices_for_order_plus_one,
    },
};

/// A codec state mixing Ambisonics channels into the streams of multistream Opus packets.
///
/// Upstream C: include/opus_projection.h:OpusProjectionEncoder
#[derive(Clone)]
pub struct Encoder {
    channels: i32,
    streams: i32,
    coupled_streams: i32,
    mixing_matrix: MappingMatrix,
    demixing_matrix: MappingMatrix,
    encoder: opus_multistream_encoder::Encoder,
}

fn get_order_plus_one_from_channels(channels: i32) -> Result<i32, Error> {
    // Allowed: (1+n)^2 + 2j where n in [0,14], j in {0,1}.
    if !(1..=227).contains(&channels) {
        return Err(Error::BadArg);
    }
    let mut order_plus_one = 0i32;
    while (order_plus_one + 1) * (order_plus_one + 1) <= channels {
        order_plus_one += 1;
    }
    let acn_channels = order_plus_one * order_plus_one;
    let nondiegetic_channels = channels - acn_channels;
    if nondiegetic_channels != 0 && nondiegetic_channels != 2 {
        return Err(Error::BadArg);
    }
    Ok(order_plus_one)
}

fn get_streams_from_channels(channels: u8, family: MappingFamily) -> Result<(u8, u8, i32), Error> {
    if family != MappingFamily::AmbisonicsProjection {
        return Err(Error::BadArg);
    }
    let order_plus_one = get_order_plus_one_from_channels(i32::from(channels))?;
    Ok((channels.div_ceil(2), channels / 2, order_plus_one))
}

impl Encoder {
    /// Creates an encoder for `channels` Ambisonics channels.
    ///
    /// [`Encoder::layout`] and [`Encoder::demixing_matrix`] return what a
    /// [`Decoder`](crate::projection::Decoder) needs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocFail`] unless `family` is [`MappingFamily::AmbisonicsProjection`]
    /// and `channels` is an Ambisonics channel count of order 1 to 5.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_ambisonics_encoder_create
    pub fn new(
        sample_rate: SampleRate,
        channels: u8,
        family: MappingFamily,
        application: Application,
    ) -> Result<Encoder, Error> {
        // Upstream's create reports a layout its size calculation rejects as an allocation
        // failure.
        let (streams, coupled_streams, order_plus_one) =
            get_streams_from_channels(channels, family).map_err(|_| Error::AllocFail)?;
        let Some((mixing_matrix_def, demixing_matrix_def)) =
            projection_matrices_for_order_plus_one(order_plus_one)
        else {
            return Err(Error::AllocFail);
        };
        let mixing_matrix = MappingMatrix::new(
            mixing_matrix_def.rows,
            mixing_matrix_def.cols,
            mixing_matrix_def.gain,
            mixing_matrix_def.data,
        )?;
        let demixing_matrix = MappingMatrix::new(
            demixing_matrix_def.rows,
            demixing_matrix_def.cols,
            demixing_matrix_def.gain,
            demixing_matrix_def.data,
        )?;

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
        let encoder = opus_multistream_encoder::Encoder::new(sample_rate, &layout, application)?;

        Ok(Self {
            channels: i32::from(channels),
            streams: i32::from(streams),
            coupled_streams: i32::from(coupled_streams),
            mixing_matrix,
            demixing_matrix,
            encoder,
        })
    }

    /// Returns the streams the encoder codes, one channel per decoded channel.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_ambisonics_encoder_create
    pub fn layout(&self) -> &Layout {
        self.encoder.layout()
    }

    /// Returns the matrix a decoder demixes the decoded channels with.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn demixing_matrix(&self) -> DemixingMatrix {
        let rows = self.demixing_matrix.rows();
        let data = self.demixing_matrix.data();
        let input_channels = (self.streams + self.coupled_streams) as usize;
        let output_channels = self.channels as usize;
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
    /// size at the encoder's sample rate.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encode
    pub fn encode(&mut self, pcm: &[i16], data: &mut [u8]) -> Result<usize, Error> {
        let channels = self.channels as usize;
        let analysis_frame_size = frame_size(pcm.len(), channels)?;
        if analysis_frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let frame_size = analysis_frame_size as usize;
        let input_channels = (self.streams + self.coupled_streams) as usize;
        let mut mixed = vec![0f32; frame_size * input_channels];
        for row in 0..input_channels {
            self.mixing_matrix.multiply_channel_in_short(
                pcm,
                channels,
                &mut mixed[row..],
                row,
                input_channels,
                frame_size,
            )?;
        }
        let analysis_input = DownmixInput::Int(pcm);
        let ret = self.encoder.encode_native(
            &ChannelSource::Float(&mixed),
            analysis_frame_size,
            data,
            16,
            &analysis_input,
            0,
        );
        if ret < 0 {
            Err(Error::from_code(ret))
        } else {
            Ok(ret as usize)
        }
    }

    /// Encodes a frame of interleaved `f32` samples into `data`, and returns the bytes written.
    ///
    /// The frame size is as for [`encode`](Self::encode).
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encode_float
    pub fn encode_float(&mut self, pcm: &[f32], data: &mut [u8]) -> Result<usize, Error> {
        let channels = self.channels as usize;
        let analysis_frame_size = frame_size(pcm.len(), channels)?;
        if analysis_frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let frame_size = analysis_frame_size as usize;
        let input_channels = (self.streams + self.coupled_streams) as usize;
        let mut mixed = vec![0f32; frame_size * input_channels];
        for row in 0..input_channels {
            self.mixing_matrix.multiply_channel_in_float(
                pcm,
                channels,
                &mut mixed[row..],
                row,
                input_channels,
                frame_size,
            )?;
        }
        let analysis_input = DownmixInput::Float(pcm);
        let ret = self.encoder.encode_native(
            &ChannelSource::Float(&mixed),
            analysis_frame_size,
            data,
            24,
            &analysis_input,
            1,
        );
        if ret < 0 {
            Err(Error::from_code(ret))
        } else {
            Ok(ret as usize)
        }
    }

    /// Encodes a frame of interleaved 24-bit samples in `i32` into `data`, and returns the bytes
    /// written.
    ///
    /// The frame size is as for [`encode`](Self::encode).
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encode24
    pub fn encode24(&mut self, pcm: &[i32], data: &mut [u8]) -> Result<usize, Error> {
        let channels = self.channels as usize;
        let analysis_frame_size = frame_size(pcm.len(), channels)?;
        if analysis_frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let frame_size = analysis_frame_size as usize;
        let input_channels = (self.streams + self.coupled_streams) as usize;
        let mut mixed = vec![0f32; frame_size * input_channels];
        for row in 0..input_channels {
            self.mixing_matrix.multiply_channel_in_int24(
                pcm,
                channels,
                &mut mixed[row..],
                row,
                input_channels,
                frame_size,
            )?;
        }
        // Upstream analyzes this input with `downmix_int`, reading the 32-bit samples as
        // 16-bit halves in memory order.
        let halves: Vec<i16> = pcm
            .iter()
            .flat_map(|sample| {
                let [b0, b1, b2, b3] = sample.to_ne_bytes();
                [i16::from_ne_bytes([b0, b1]), i16::from_ne_bytes([b2, b3])]
            })
            .collect();
        let analysis_input = DownmixInput::Int(&halves);
        let ret = self.encoder.encode_native(
            &ChannelSource::Float(&mixed),
            analysis_frame_size,
            data,
            24,
            &analysis_input,
            0,
        );
        if ret < 0 {
            Err(Error::from_code(ret))
        } else {
            Ok(ret as usize)
        }
    }

    /// Sets the application of every stream.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] where [`crate::Encoder::set_application`] does.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_application(&mut self, application: Application) -> Result<(), Error> {
        self.encoder.set_application(application)
    }

    /// Sets the total bitrate the next encode splits across the streams.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        self.encoder.set_bitrate(bitrate);
    }

    /// Sets the complexity of every stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.encoder.set_complexity(complexity);
    }

    /// Sets the bitrate control mode of every stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        self.encoder.set_rate_control(rate_control);
    }

    /// Sets the coded bandwidth of every stream, or lets each choose with `None`.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_bandwidth(&mut self, bandwidth: Option<Bandwidth>) {
        self.encoder.set_bandwidth(bandwidth);
    }

    /// Sets the widest bandwidth every stream may choose.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_max_bandwidth(&mut self, bandwidth: Bandwidth) {
        self.encoder.set_max_bandwidth(bandwidth);
    }

    /// Sets the signal type hint of every stream, or lets each detect it with `None`.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        self.encoder.set_signal(signal);
    }

    /// Sets in-band forward error correction on every stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        self.encoder.set_inband_fec(fec);
    }

    /// Sets the expected packet loss percentage of every stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_packet_loss_perc(&mut self, loss: PacketLoss) {
        self.encoder.set_packet_loss_perc(loss);
    }

    /// Sets discontinuous transmission on every stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_dtx(&mut self, dtx: Dtx) {
        self.encoder.set_dtx(dtx);
    }

    /// Forces mono or stereo coding on every stream, or lets each choose with `None`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Channels::Stereo`] if a stream is mono.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        self.encoder.set_force_channels(channels)
    }

    /// Sets the bit depth of the input signal.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        self.encoder.set_lsb_depth(depth);
    }

    /// Sets the duration of each coded frame, or follows the input with `None`.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_expert_frame_duration(&mut self, duration: Option<FrameDuration>) {
        self.encoder.set_expert_frame_duration(duration);
    }

    /// Sets whether frames of every stream may depend on earlier frames.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_prediction(&mut self, prediction: Prediction) {
        self.encoder.set_prediction(prediction);
    }

    /// Sets whether intensity stereo may invert the phase of a channel.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.encoder.set_phase_inversion(phase_inversion);
    }

    /// Sets whether packets use the quality extension (Opus HD).
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        self.encoder.set_qext(qext);
    }

    /// Resets every stream encoder and the analysis state.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn reset(&mut self) {
        self.encoder.reset();
    }

    /// Returns the encoder of stream `index`, or `None` past the last stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn stream(&self, index: usize) -> Option<&opus_encoder::Encoder> {
        self.encoder.stream(index)
    }

    /// Returns the encoder of stream `index` to change, or `None` past the last stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn stream_mut(&mut self, index: usize) -> Option<&mut opus_encoder::Encoder> {
        self.encoder.stream_mut(index)
    }

    /// Returns the application of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn application(&self) -> Application {
        self.encoder.application()
    }

    /// Returns the sum of the streams' bitrates, in bits per second.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn bitrate(&self) -> u32 {
        self.encoder.bitrate()
    }

    /// Returns the complexity of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn complexity(&self) -> Complexity {
        self.encoder.complexity()
    }

    /// Returns the bitrate control mode of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn rate_control(&self) -> RateControl {
        self.encoder.rate_control()
    }

    /// Returns the first stream's bandwidth.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn bandwidth(&self) -> Bandwidth {
        self.encoder.bandwidth()
    }

    /// Returns the widest bandwidth the first stream may choose.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.encoder.max_bandwidth()
    }

    /// Returns the signal type hint of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn signal(&self) -> Option<Signal> {
        self.encoder.signal()
    }

    /// Returns the in-band FEC setting of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn inband_fec(&self) -> InbandFec {
        self.encoder.inband_fec()
    }

    /// Returns the expected packet loss percentage of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn packet_loss_perc(&self) -> PacketLoss {
        self.encoder.packet_loss_perc()
    }

    /// Returns the discontinuous transmission setting of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn dtx(&self) -> Dtx {
        self.encoder.dtx()
    }

    /// Returns the forced channel count of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn force_channels(&self) -> Option<Channels> {
        self.encoder.force_channels()
    }

    /// Returns the input bit depth of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn lsb_depth(&self) -> LsbDepth {
        self.encoder.lsb_depth()
    }

    /// Returns the frame duration setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn expert_frame_duration(&self) -> Option<FrameDuration> {
        self.encoder.expert_frame_duration()
    }

    /// Returns the inter-frame prediction setting of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn prediction(&self) -> Prediction {
        self.encoder.prediction()
    }

    /// Returns the phase inversion setting of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.encoder.phase_inversion()
    }

    /// Returns the quality extension setting of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[cfg(feature = "qext")]
    pub fn qext(&self) -> Qext {
        self.encoder.qext()
    }

    /// Returns the samples per channel the encoder delays its input by.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn lookahead(&self) -> usize {
        self.encoder.lookahead()
    }

    /// Returns the XOR of the streams' range coder states after the last packet.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn final_range(&self) -> u32 {
        self.encoder.final_range()
    }
}
