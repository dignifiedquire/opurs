//! Projection Opus decoder wrapper.
//!
//! Upstream C: `src/opus_projection_decoder.c`

#[cfg(feature = "osce")]
use crate::enums::OsceBwe;
use crate::{
    enums::{Bandwidth, Complexity, Extensions, PhaseInversion, SampleRate},
    error::Error,
    opus::{
        mapping_matrix::MappingMatrix, opus_decoder::OpusDecoder, opus_defines::OPUS_OK,
        opus_multistream_decoder::OpusMSDecoder,
    },
};

/// Projection Opus decoder state.
///
/// Holds demixing matrix data and an internal multistream decoder used to
/// decode coded streams prior to projection.
///
/// Upstream C: include/opus_projection.h:OpusProjectionDecoder
#[derive(Clone)]
pub struct OpusProjectionDecoder {
    channels: i32,
    demixing_matrix: MappingMatrix,
    decoder: OpusMSDecoder,
}

impl OpusProjectionDecoder {
    /// Upstream-style sizing helper.
    ///
    /// Returns zero for invalid stream shapes, non-zero for valid shapes.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_get_size
    pub fn size(channels: i32, streams: i32, coupled_streams: i32) -> i32 {
        let input_channels = streams + coupled_streams;
        if MappingMatrix::size(input_channels, channels) == 0
            || OpusMSDecoder::size(streams, coupled_streams) == 0
        {
            0
        } else {
            core::mem::size_of::<Self>() as i32
        }
    }

    /// Create and initialize a projection decoder.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_create
    pub fn new(
        sample_rate: SampleRate,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        demixing_matrix: &[u8],
    ) -> Result<Self, Error> {
        let input_channels = streams + coupled_streams;
        if channels <= 0 || input_channels <= 0 {
            return Err(Error::BadArg);
        }
        let expected_matrix_size = (input_channels as i64)
            .checked_mul(channels as i64)
            .and_then(|v| v.checked_mul(2))
            .ok_or(Error::BadArg)? as usize;
        if demixing_matrix.len() != expected_matrix_size {
            return Err(Error::BadArg);
        }

        let demixing_matrix =
            MappingMatrix::from_bytes_le(channels, input_channels, 0, demixing_matrix)?;

        // Decode to "input streams" channels first, then project to output channels.
        let mapping = (0..input_channels).map(|idx| idx as u8).collect::<Vec<_>>();
        let decoder = OpusMSDecoder::new(
            sample_rate,
            input_channels,
            streams,
            coupled_streams,
            &mapping,
        )?;

        Ok(Self {
            channels,
            demixing_matrix,
            decoder,
        })
    }

    /// Reinitialize an existing projection decoder instance.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_init
    pub fn init(
        &mut self,
        sample_rate: SampleRate,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        demixing_matrix: &[u8],
    ) -> i32 {
        match Self::new(
            sample_rate,
            channels,
            streams,
            coupled_streams,
            demixing_matrix,
        ) {
            Ok(st) => {
                *self = st;
                OPUS_OK
            }
            Err(err) => err.code(),
        }
    }

    /// Decode a projection packet to interleaved `i16` PCM.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decode
    pub fn decode(
        &mut self,
        data: &[u8],
        pcm: &mut [i16],
        frame_size: i32,
        decode_fec: bool,
    ) -> Result<usize, Error> {
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let frame_size = frame_size.min(self.decoder.max_decode_frame_size()) as usize;
        let output_channels = self.channels as usize;
        if pcm.len() < frame_size * output_channels {
            return Err(Error::BadArg);
        }

        let output = &mut pcm[..frame_size * output_channels];
        let matrix = &self.demixing_matrix;
        // Match upstream short-decode behavior: decode native streams with soft clipping enabled.
        self.decoder
            .decode_streams_native(
                data,
                frame_size as i32,
                decode_fec,
                1,
                |input_row, src, src_stride, frame_size| {
                    let output = &mut output[..frame_size * output_channels];
                    if input_row == 0 {
                        output.fill(0);
                    }
                    match src {
                        Some(src) => matrix.multiply_channel_out_short(
                            src,
                            input_row,
                            src_stride,
                            output,
                            output_channels,
                            frame_size,
                        ),
                        None => Ok(()),
                    }
                },
            )
            .map_err(Error::from_code)
    }

    /// Decode a projection packet to interleaved `f32` PCM.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decode_float
    pub fn decode_float(
        &mut self,
        data: &[u8],
        pcm: &mut [f32],
        frame_size: i32,
        decode_fec: bool,
    ) -> Result<usize, Error> {
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let frame_size = frame_size.min(self.decoder.max_decode_frame_size()) as usize;
        let output_channels = self.channels as usize;
        if pcm.len() < frame_size * output_channels {
            return Err(Error::BadArg);
        }

        let output = &mut pcm[..frame_size * output_channels];
        let matrix = &self.demixing_matrix;
        self.decoder
            .decode_streams_native(
                data,
                frame_size as i32,
                decode_fec,
                0,
                |input_row, src, src_stride, frame_size| {
                    let output = &mut output[..frame_size * output_channels];
                    if input_row == 0 {
                        output.fill(0.0);
                    }
                    match src {
                        Some(src) => matrix.multiply_channel_out_float(
                            src,
                            input_row,
                            src_stride,
                            output,
                            output_channels,
                            frame_size,
                        ),
                        None => Ok(()),
                    }
                },
            )
            .map_err(Error::from_code)
    }

    /// Decode a projection packet to interleaved 24-bit (`i32`) PCM.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decode24
    pub fn decode24(
        &mut self,
        data: &[u8],
        pcm: &mut [i32],
        frame_size: i32,
        decode_fec: bool,
    ) -> Result<usize, Error> {
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let frame_size = frame_size.min(self.decoder.max_decode_frame_size()) as usize;
        let output_channels = self.channels as usize;
        if pcm.len() < frame_size * output_channels {
            return Err(Error::BadArg);
        }

        let output = &mut pcm[..frame_size * output_channels];
        let matrix = &self.demixing_matrix;
        self.decoder
            .decode_streams_native(
                data,
                frame_size as i32,
                decode_fec,
                0,
                |input_row, src, src_stride, frame_size| {
                    let output = &mut output[..frame_size * output_channels];
                    if input_row == 0 {
                        output.fill(0);
                    }
                    match src {
                        Some(src) => matrix.multiply_channel_out_int24(
                            src,
                            input_row,
                            src_stride,
                            output,
                            output_channels,
                            frame_size,
                        ),
                        None => Ok(()),
                    }
                },
            )
            .map_err(Error::from_code)
    }

    /// Set decode gain.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn set_gain(&mut self, gain: i32) -> Result<(), Error> {
        self.decoder.set_gain(gain)
    }

    /// Set decoder complexity.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.decoder.set_complexity(complexity);
    }

    /// Enable or disable phase inversion in intensity stereo.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.decoder.set_phase_inversion(phase_inversion);
    }

    /// Enable or disable packet extension parsing.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn set_extensions(&mut self, extensions: Extensions) {
        self.decoder.set_extensions(extensions);
    }

    /// Enable or disable OSCE bandwidth extension.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[cfg(feature = "osce")]
    pub fn set_osce_bwe(&mut self, bwe: OsceBwe) {
        self.decoder.set_osce_bwe(bwe);
    }

    /// Reset decoder state.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn reset(&mut self) {
        self.decoder.reset();
    }

    /// Return final range value from the most recent decoded packet.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn final_range(&self) -> u32 {
        self.decoder.final_range()
    }

    /// Return current decode gain.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn gain(&self) -> i32 {
        self.decoder.gain()
    }

    /// Return decoder output sample rate.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn sample_rate(&self) -> SampleRate {
        self.decoder.sample_rate()
    }

    /// Return current complexity setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn complexity(&self) -> Complexity {
        self.decoder.complexity()
    }

    /// Return bandwidth of the last decoded packet.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        self.decoder.bandwidth()
    }

    /// Return the phase inversion setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.decoder.phase_inversion()
    }

    /// Return duration of last decoded packet in samples per channel.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn last_packet_duration(&self) -> i32 {
        self.decoder.last_packet_duration()
    }

    /// Return the packet extension setting.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn extensions(&self) -> Extensions {
        self.decoder.extensions()
    }

    /// Return whether OSCE BWE is enabled.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[cfg(feature = "osce")]
    pub fn osce_bwe(&self) -> OsceBwe {
        self.decoder.osce_bwe()
    }

    /// Borrow a child stream decoder by stream index.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn decoder_state(&self, stream_id: i32) -> Result<&OpusDecoder, Error> {
        self.decoder.decoder_state(stream_id)
    }

    /// Mutably borrow a child stream decoder by stream index.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn decoder_state_mut(&mut self, stream_id: i32) -> Result<&mut OpusDecoder, Error> {
        self.decoder.decoder_state_mut(stream_id)
    }
}
