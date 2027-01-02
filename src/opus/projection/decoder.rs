//! Projection Opus decoder wrapper.
// Upstream C: `src/opus_projection_decoder.c`

use crate::{
    arithmetic::{Arithmetic, Float},
    enums::{Bandwidth, Complexity, PhaseInversion, SampleRate},
    error::Error,
    opus,
    opus::{
        decoder::{Clip, Input},
        multistream,
        multistream::layout::{Layout, frame_size},
        projection::matrix::{DemixingMatrix, MappingMatrix},
    },
};

/// Contains the complete state of a projection Opus decoder.
///
/// It can be freely copied. The page of [`projection`](crate::projection) has a
/// guide.
// Upstream C: include/opus_projection.h:OpusProjectionDecoder
#[doc(alias = "OpusProjectionDecoder")]
#[derive(Clone, Debug)]
pub struct Decoder<A: Arithmetic = Float> {
    channels: usize,
    demixing_matrix: MappingMatrix,
    decoder: multistream::Decoder<A>,
}

impl Decoder {
    /// Creates a projection decoder for the channels and streams of `layout`.
    ///
    /// - `sample_rate`: Sampling rate to decode at.
    /// - `layout`: The streams coded in the input, and the number of channels to
    ///   output. Channel `i` must map to coded channel `i`, as in
    ///   [`Encoder::layout`](crate::projection::Encoder::layout). The number of
    ///   channels to output may be different from the number of coded channels
    ///   (`streams + coupled_streams` of the layout), but not greater. With fewer
    ///   channels, the last coded channels are missing in all output channels.
    /// - `matrix`: Demixing matrix mapping from coded channels to output channels.
    ///   The decoder does not apply its gain. [`Decoder::set_gain`] takes the value
    ///   of [`DemixingMatrix::gain`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `layout` has another mapping, or if the size of
    /// `matrix` is not 2 bytes for each output channel and coded channel.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_create
    #[doc(alias = "opus_projection_decoder_create")]
    #[doc(alias = "opus_projection_decoder_init")]
    pub fn new(
        sample_rate: SampleRate,
        layout: &Layout,
        matrix: &DemixingMatrix,
    ) -> Result<Self, Error> {
        Self::with_arithmetic(Float, sample_rate, layout, matrix)
    }
}

impl<A: Arithmetic> Decoder<A> {
    /// Creates a projection decoder that computes with `arithmetic`.
    ///
    /// The other arguments and the errors are as for [`new`](Decoder::new).
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        layout: &Layout,
        matrix: &DemixingMatrix,
    ) -> Result<Self, Error> {
        let channels = layout.channels();
        let input_channels = layout.decoded_channels();
        let expected_matrix_size = 2 * channels * input_channels;
        let is_identity = (0..)
            .zip(layout.mapping())
            .all(|(channel, &mapping)| channel == usize::from(mapping));
        if !is_identity || matrix.as_bytes().len() != expected_matrix_size {
            return Err(Error::BadArg);
        }

        let demixing_matrix =
            MappingMatrix::from_bytes_le(channels, input_channels, 0, matrix.as_bytes())?;
        let decoder = multistream::Decoder::with_arithmetic(arithmetic, sample_rate, layout)?;

        Ok(Self {
            channels,
            demixing_matrix,
            decoder,
        })
    }

    /// Decodes a projection Opus packet, and returns the number of samples decoded per channel.
    ///
    /// - `input`: Input payload. Use [`Input::Lost`] to indicate packet loss.
    ///   [`Input::Fec`] requests that any in-band forward error correction data be
    ///   decoded. If no such data is available, the frame is decoded as if it were
    ///   lost.
    /// - `pcm`: Output signal, with interleaved samples. This must contain room for
    ///   `frame_size * channels` samples, where `channels` is the number of channels
    ///   of the decoder. `frame_size` is the number of samples per channel of
    ///   available space. If this is less than the maximum packet duration (120 ms,
    ///   or 5760 for 48 kHz), this function will not be capable of decoding some
    ///   packets. In the case of PLC ([`Input::Lost`]) or FEC ([`Input::Fec`]),
    ///   `frame_size` needs to be exactly the duration of audio that is missing,
    ///   otherwise the decoder will not be in the optimal state to decode the next
    ///   incoming packet. For the PLC and FEC cases, `frame_size` **must** be a
    ///   multiple of 2.5 ms.
    ///
    /// Samples beyond full scale wrap around, as the [module
    /// page](crate::projection#decoding) explains.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BufferTooSmall`] if the packet does not fit in `pcm`, also
    /// for FEC, [`Error::InvalidPacket`] if the packet is not valid for the layout,
    /// and [`Error::BadArg`] if `pcm` has another length than described.
    // Upstream C: include/opus_projection.h:opus_projection_decode
    #[doc(alias = "opus_projection_decode")]
    pub fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize, Error> {
        A::projection_decode(self, input, pcm)
    }

    /// Decodes a projection Opus packet with floating point output, and returns the number of
    /// samples decoded per channel.
    ///
    /// `input`, `pcm` and the errors are as for [`decode`](Self::decode). The samples
    /// have a normal range of +/-1.0, and louder ones are not clipped.
    // Upstream C: include/opus_projection.h:opus_projection_decode_float
    #[doc(alias = "opus_projection_decode_float")]
    pub fn decode_float(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize, Error> {
        A::projection_decode_float(self, input, pcm)
    }

    /// Decodes a projection Opus packet with 24-bit output, and returns the number of samples
    /// decoded per channel.
    ///
    /// The samples represent (or slightly exceed) 24-bit values. `input`, `pcm` and the
    /// errors are as for [`decode`](Self::decode).
    // Upstream C: include/opus_projection.h:opus_projection_decode24
    #[doc(alias = "opus_projection_decode24")]
    pub fn decode24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize, Error> {
        A::projection_decode24(self, input, pcm)
    }

    /// Configures decoder gain adjustment.
    ///
    /// Scales the decoded output by a factor specified in Q8 dB units. The default is
    /// zero indicating no adjustment. This setting survives decoder reset.
    ///
    /// The factor is `pow(10, gain / (20.0 * 256))`.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_SET_GAIN")]
    pub fn set_gain(&mut self, gain: i16) {
        self.decoder.set_gain(gain);
    }

    /// Configures the decoder's computational complexity (default 0).
    ///
    /// The supported range is 0-10 inclusive with 10 representing the highest
    /// complexity. [`crate::Decoder::set_complexity`] lists what each value does.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_SET_COMPLEXITY")]
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.decoder.set_complexity(complexity);
    }

    /// Enables or disables the use of phase inversion for intensity stereo.
    ///
    /// It is enabled by default in coupled streams. Disabling it improves the quality
    /// of mono downmixes, but slightly reduces normal stereo quality. Section 10 of
    /// [RFC 8251](https://www.rfc-editor.org/rfc/rfc8251) allows a decoder to disable
    /// it.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_SET_PHASE_INVERSION_DISABLED")]
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.decoder.set_phase_inversion(phase_inversion);
    }

    /// Resets the codec state to be equivalent to a freshly initialized state.
    ///
    /// This should be called when switching streams in order to prevent the back to
    /// back decoding from giving different results from one at a time decoding. The
    /// settings stay.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_RESET_STATE")]
    pub fn reset(&mut self) {
        self.decoder.reset();
    }

    /// Returns the final state of the codec's entropy coder, combined by XOR over the streams.
    ///
    /// This is used for testing purposes. The encoder and decoder state should be
    /// identical after coding a payload (assuming no data corruption or software
    /// bugs).
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_GET_FINAL_RANGE")]
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.decoder.final_range()
    }

    /// Returns the configured gain adjustment, in Q8 dB units.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_GET_GAIN")]
    #[must_use]
    pub fn gain(&self) -> i16 {
        self.decoder.gain()
    }

    /// Returns the sampling rate the decoder was initialized with.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_GET_SAMPLE_RATE")]
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.decoder.sample_rate()
    }

    /// Returns the complexity configuration of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_GET_COMPLEXITY")]
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        self.decoder.complexity()
    }

    /// Returns the last bandpass of the first stream, or `None` before the first packet.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_GET_BANDWIDTH")]
    #[must_use]
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        self.decoder.bandwidth()
    }

    /// Returns the configured phase inversion status of the first stream.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_GET_PHASE_INVERSION_DISABLED")]
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.decoder.phase_inversion()
    }

    /// Returns the duration (in samples) of the last packet successfully decoded or concealed.
    ///
    /// The samples are counted for each channel, at the current sampling rate.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_GET_LAST_PACKET_DURATION")]
    #[must_use]
    pub fn last_packet_duration(&self) -> usize {
        self.decoder.last_packet_duration()
    }

    /// Returns the decoder state for an individual stream of the projection decoder.
    ///
    /// `index` is the index of the stream. This must be less than the number of
    /// streams, or the result is `None`.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_MULTISTREAM_GET_DECODER_STATE")]
    #[must_use]
    pub fn stream(&self, index: usize) -> Option<&opus::Decoder<A>> {
        self.decoder.stream(index)
    }

    /// Returns the decoder state for an individual stream, to apply settings to it.
    ///
    /// `index` is the index of the stream. This must be less than the number of
    /// streams, or the result is `None`.
    // Upstream C: include/opus_projection.h:opus_projection_decoder_ctl
    #[doc(alias = "OPUS_MULTISTREAM_GET_DECODER_STATE")]
    pub fn stream_mut(&mut self, index: usize) -> Option<&mut opus::Decoder<A>> {
        self.decoder.stream_mut(index)
    }
}

impl Decoder {
    pub(crate) fn decode_i16(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize, Error> {
        let output_channels = self.channels;
        let frame_size = frame_size(pcm.len(), output_channels)?;
        let frame_size = frame_size.min(self.decoder.max_decode_frame_size());
        let (data, part) = input.into_parts()?;
        let output = &mut pcm[..frame_size * output_channels];
        let matrix = &self.demixing_matrix;
        // Upstream soft-clips the decoded channels before it demixes them.
        self.decoder.decode_streams_native(
            data,
            frame_size,
            part,
            Clip::Soft,
            |input_row, src, src_stride, frame_size| {
                let output = &mut output[..frame_size * output_channels];
                // Each decoded channel adds to the output, and channel 0 comes first.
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
    }

    pub(crate) fn decode_f32(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize, Error> {
        let output_channels = self.channels;
        let frame_size = frame_size(pcm.len(), output_channels)?;
        let frame_size = frame_size.min(self.decoder.max_decode_frame_size());
        let (data, part) = input.into_parts()?;
        let output = &mut pcm[..frame_size * output_channels];
        let matrix = &self.demixing_matrix;
        self.decoder.decode_streams_native(
            data,
            frame_size,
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
    }

    pub(crate) fn decode_i24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize, Error> {
        let output_channels = self.channels;
        let frame_size = frame_size(pcm.len(), output_channels)?;
        let frame_size = frame_size.min(self.decoder.max_decode_frame_size());
        let (data, part) = input.into_parts()?;
        let output = &mut pcm[..frame_size * output_channels];
        let matrix = &self.demixing_matrix;
        self.decoder.decode_streams_native(
            data,
            frame_size,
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
    }
}
