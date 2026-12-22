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

    /// Set encoder application mode.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_application(&mut self, application: Application) -> Result<(), Error> {
        self.encoder.set_application(application)
    }

    /// Set target bitrate.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        self.encoder.set_bitrate(bitrate);
    }

    /// Set encoder complexity.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.encoder.set_complexity(complexity);
    }

    /// Set the bitrate control mode.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        self.encoder.set_rate_control(rate_control);
    }

    /// Set requested target bandwidth.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_bandwidth(&mut self, bandwidth: Option<Bandwidth>) {
        self.encoder.set_bandwidth(bandwidth);
    }

    /// Set maximum allowed encoder bandwidth.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_max_bandwidth(&mut self, bandwidth: Bandwidth) {
        self.encoder.set_max_bandwidth(bandwidth);
    }

    /// Hint signal type (voice/music/auto).
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        self.encoder.set_signal(signal);
    }

    /// Enable or disable in-band FEC.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        self.encoder.set_inband_fec(fec);
    }

    /// Set expected packet loss percentage.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_packet_loss_perc(&mut self, loss: PacketLoss) {
        self.encoder.set_packet_loss_perc(loss);
    }

    /// Enable or disable discontinuous transmission (DTX).
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_dtx(&mut self, dtx: Dtx) {
        self.encoder.set_dtx(dtx);
    }

    /// Set forced mono/stereo behavior.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        self.encoder.set_force_channels(channels)
    }

    /// Set input PCM bit depth hint.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        self.encoder.set_lsb_depth(depth);
    }

    /// Set expert frame duration request.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_expert_frame_duration(&mut self, duration: Option<FrameDuration>) {
        self.encoder.set_expert_frame_duration(duration);
    }

    /// Enable or disable inter-frame prediction.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_prediction(&mut self, prediction: Prediction) {
        self.encoder.set_prediction(prediction);
    }

    /// Enable or disable phase inversion in intensity stereo.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.encoder.set_phase_inversion(phase_inversion);
    }

    /// Enable or disable QEXT encoding.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        self.encoder.set_qext(qext);
    }

    /// Reset encoder state.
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

    /// Return application mode.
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

    /// Return complexity setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn complexity(&self) -> Complexity {
        self.encoder.complexity()
    }

    /// Return the bitrate control mode.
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

    /// Return configured maximum bandwidth.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.encoder.max_bandwidth()
    }

    /// Return configured signal hint.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn signal(&self) -> Option<Signal> {
        self.encoder.signal()
    }

    /// Return in-band FEC setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn inband_fec(&self) -> InbandFec {
        self.encoder.inband_fec()
    }

    /// Return expected packet loss percentage setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn packet_loss_perc(&self) -> PacketLoss {
        self.encoder.packet_loss_perc()
    }

    /// Return whether DTX is enabled.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn dtx(&self) -> Dtx {
        self.encoder.dtx()
    }

    /// Return forced channel setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn force_channels(&self) -> Option<Channels> {
        self.encoder.force_channels()
    }

    /// Return input bit depth hint.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn lsb_depth(&self) -> LsbDepth {
        self.encoder.lsb_depth()
    }

    /// Return expert frame duration setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn expert_frame_duration(&self) -> Option<FrameDuration> {
        self.encoder.expert_frame_duration()
    }

    /// Return the inter-frame prediction setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn prediction(&self) -> Prediction {
        self.encoder.prediction()
    }

    /// Return the phase inversion setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.encoder.phase_inversion()
    }

    /// Return whether QEXT is enabled.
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

    /// Return final range value from the most recent encoded packet.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_encoder_ctl
    pub fn final_range(&self) -> u32 {
        self.encoder.final_range()
    }
}
