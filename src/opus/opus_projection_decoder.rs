//! Projection Opus decoder wrapper.
//!
//! Upstream C: `src/opus_projection_decoder.c`

use std::fmt;

use crate::{
    enums::{Bandwidth, Complexity, PhaseInversion, SampleRate},
    error::Error,
    opus::{
        mapping_matrix::{DemixingMatrix, MappingMatrix},
        opus_decoder::{self, Clip, Input},
        opus_multistream::{Layout, frame_size},
        opus_multistream_decoder,
    },
};

/// A codec state decoding multistream Opus packets and demixing them into Ambisonics channels.
///
/// Upstream C: include/opus_projection.h:OpusProjectionDecoder
#[derive(Clone)]
pub struct Decoder {
    channels: i32,
    demixing_matrix: MappingMatrix,
    decoder: opus_multistream_decoder::Decoder,
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("sample_rate", &self.sample_rate())
            .field("layout", &self.decoder.layout())
            .finish_non_exhaustive()
    }
}

impl Decoder {
    /// Creates a decoder for the channels and streams of `layout`, demixed by `matrix`.
    ///
    /// Channel `i` of `layout` must map to decoded channel `i`, as the layout of
    /// [`Encoder::layout`](crate::projection::Encoder::layout) does.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if the mapping of `layout` is not `0..channels`, or `matrix`
    /// does not hold a coefficient per channel and decoded channel.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_create
    pub fn new(
        sample_rate: SampleRate,
        layout: &Layout,
        matrix: &DemixingMatrix,
    ) -> Result<Self, Error> {
        let channels = layout.channels() as i32;
        let streams = layout.streams() as i32;
        let coupled_streams = layout.coupled_streams() as i32;
        let input_channels = streams + coupled_streams;
        let expected_matrix_size = 2 * layout.channels() * (input_channels as usize);
        let is_identity = (0..)
            .zip(layout.mapping())
            .all(|(channel, &mapping)| channel == usize::from(mapping));
        if !is_identity || matrix.as_bytes().len() != expected_matrix_size {
            return Err(Error::BadArg);
        }

        let demixing_matrix =
            MappingMatrix::from_bytes_le(channels, input_channels, 0, matrix.as_bytes())?;

        // Decode to "input streams" channels first, then project to output channels.
        let decoder =
            opus_multistream_decoder::Decoder::new(sample_rate, &layout.decoded_channel_layout())?;

        Ok(Self {
            channels,
            demixing_matrix,
            decoder,
        })
    }

    /// Decodes `input` into interleaved `i16` samples, and returns the samples per channel written.
    ///
    /// The frame size is `pcm.len()` divided by the channel count, as for
    /// [`crate::Decoder::decode`].
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decode
    pub fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize, Error> {
        let output_channels = self.channels as usize;
        let frame_size = frame_size(pcm.len(), output_channels)?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let frame_size = frame_size.min(self.decoder.max_decode_frame_size()) as usize;
        let (data, part) = input.into_parts();
        let output = &mut pcm[..frame_size * output_channels];
        let matrix = &self.demixing_matrix;
        // Match upstream short-decode behavior: decode native streams with soft clipping enabled.
        self.decoder
            .decode_streams_native(
                data,
                frame_size as i32,
                part,
                Clip::Soft,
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

    /// Decodes `input` into interleaved `f32` samples, and returns the samples per channel written.
    ///
    /// The frame size is as for [`decode`](Self::decode).
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decode_float
    pub fn decode_float(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize, Error> {
        let output_channels = self.channels as usize;
        let frame_size = frame_size(pcm.len(), output_channels)?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let frame_size = frame_size.min(self.decoder.max_decode_frame_size()) as usize;
        let (data, part) = input.into_parts();
        let output = &mut pcm[..frame_size * output_channels];
        let matrix = &self.demixing_matrix;
        self.decoder
            .decode_streams_native(
                data,
                frame_size as i32,
                part,
                Clip::None,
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

    /// Decodes `input` into interleaved 24-bit samples in `i32`, and returns the samples per
    /// channel written.
    ///
    /// The frame size is as for [`decode`](Self::decode).
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decode24
    pub fn decode24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize, Error> {
        let output_channels = self.channels as usize;
        let frame_size = frame_size(pcm.len(), output_channels)?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let frame_size = frame_size.min(self.decoder.max_decode_frame_size()) as usize;
        let (data, part) = input.into_parts();
        let output = &mut pcm[..frame_size * output_channels];
        let matrix = &self.demixing_matrix;
        self.decoder
            .decode_streams_native(
                data,
                frame_size as i32,
                part,
                Clip::None,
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

    /// Sets the output gain of every stream in Q8 dB, as [`crate::Decoder::set_gain`] does.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn set_gain(&mut self, gain: i16) {
        self.decoder.set_gain(gain);
    }

    /// Sets the complexity of every stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.decoder.set_complexity(complexity);
    }

    /// Sets whether intensity stereo may invert the phase of a channel.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.decoder.set_phase_inversion(phase_inversion);
    }

    /// Clears the state of every stream, keeping the settings.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn reset(&mut self) {
        self.decoder.reset();
    }

    /// Returns the XOR of the streams' range coder states after the last packet.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.decoder.final_range()
    }

    /// Returns the output gain in Q8 dB.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[must_use]
    pub fn gain(&self) -> i16 {
        self.decoder.gain()
    }

    /// Returns the sample rate of the output.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.decoder.sample_rate()
    }

    /// Returns the complexity of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        self.decoder.complexity()
    }

    /// Returns the bandwidth of the last packet, or `None` before the first packet.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[must_use]
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        self.decoder.bandwidth()
    }

    /// Returns the phase inversion setting of the first stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.decoder.phase_inversion()
    }

    /// Returns the samples per channel of the last packet decoded or concealed.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[must_use]
    pub fn last_packet_duration(&self) -> usize {
        self.decoder.last_packet_duration()
    }

    /// Returns the decoder of stream `index`, or `None` past the last stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[must_use]
    pub fn stream(&self, index: usize) -> Option<&opus_decoder::Decoder> {
        self.decoder.stream(index)
    }

    /// Returns the decoder of stream `index` to change, or `None` past the last stream.
    ///
    /// Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    pub fn stream_mut(&mut self, index: usize) -> Option<&mut opus_decoder::Decoder> {
        self.decoder.stream_mut(index)
    }
}
