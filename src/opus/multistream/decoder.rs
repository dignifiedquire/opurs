//! Multistream Opus decoder wrapper.
// Upstream C: `src/opus_multistream_decoder.c`

use alloc::{vec, vec::Vec};

use crate::{
    arithmetic::{Arithmetic, Float},
    celt::float_cast::{float2int16, float2int24},
    enums::{Bandwidth, Channels, Complexity, PhaseInversion, SampleRate},
    error::Error,
    opus,
    opus::{
        decoder::{Clip, Input, PacketPart},
        multistream::layout::{Layout, frame_size},
        packet::{Framing, count_samples, parse_frames},
    },
};

/// Contains the complete state of a multistream Opus decoder.
///
/// It can be freely copied. The page of [`multistream`](crate::multistream) has
/// a guide.
// Upstream C: include/opus_multistream.h:OpusMSDecoder
#[doc(alias = "OpusMSDecoder")]
#[derive(Clone, derive_more::Debug)]
pub struct Decoder<A: Arithmetic = Float> {
    sample_rate: SampleRate,
    layout: Layout,
    #[debug(skip)]
    decoders: Vec<opus::Decoder<A>>,
    /// The audio of the stream being decoded, two channels of the longest frame.
    #[debug(skip)]
    buf: Vec<f32>,
}

impl Decoder {
    /// Creates a multistream decoder for the streams and channels of `layout`.
    ///
    /// - `sample_rate`: Sampling rate to decode at.
    /// - `layout`: The streams coded in the input, and the mapping from coded
    ///   channels to output channels. The number of channels to output may be
    ///   different from the number of coded channels (`streams + coupled_streams` of
    ///   the layout).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InternalError`] if a model of the feature `builtin-weights` does not load.
    /// Every combination of arguments is valid.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_create
    #[doc(alias = "opus_multistream_decoder_create")]
    #[doc(alias = "opus_multistream_decoder_init")]
    pub fn new(sample_rate: SampleRate, layout: &Layout) -> Result<Self, Error> {
        Self::with_arithmetic(Float, sample_rate, layout)
    }
}

impl<A: Arithmetic> Decoder<A> {
    /// Creates a multistream decoder that computes with `arithmetic`.
    ///
    /// The other arguments and the errors are as for [`new`](Decoder::new).
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        layout: &Layout,
    ) -> Result<Self, Error> {
        let mut decoders = Vec::with_capacity(usize::from(layout.streams()));
        for stream in 0..usize::from(layout.streams()) {
            let stream_channels = if stream < usize::from(layout.coupled_streams()) {
                Channels::Stereo
            } else {
                Channels::Mono
            };
            decoders.push(opus::Decoder::with_arithmetic(
                arithmetic,
                sample_rate,
                stream_channels,
            )?);
        }
        Ok(Self {
            sample_rate,
            layout: layout.clone(),
            decoders,
            buf: vec![0.0; 2 * max_frame_size(sample_rate)],
        })
    }

    /// Returns the sampling rate the decoder was initialized with.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_init
    #[doc(alias = "OPUS_GET_SAMPLE_RATE")]
    #[inline]
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }

    /// Returns the channel configuration the decoder was initialized with.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_create
    #[inline]
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Resets the codec state to be equivalent to a freshly initialized state.
    ///
    /// This should be called when switching streams in order to prevent the back to
    /// back decoding from giving different results from one at a time decoding. The
    /// settings stay.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_RESET_STATE")]
    pub fn reset(&mut self) {
        for decoder in &mut self.decoders {
            decoder.reset();
        }
    }

    /// Returns the final state of the codec's entropy coder, combined by XOR over the streams.
    ///
    /// This is used for testing purposes. The encoder and decoder state should be
    /// identical after coding a payload (assuming no data corruption or software
    /// bugs).
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_GET_FINAL_RANGE")]
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.decoders
            .iter()
            .fold(0u32, |acc, dec| acc ^ dec.final_range())
    }

    /// Decodes a multistream Opus packet, and returns the number of samples decoded per channel.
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
    /// # Errors
    ///
    /// Returns [`Error::BufferTooSmall`] if the packet does not fit in `pcm`, also
    /// for FEC, [`Error::InvalidPacket`] if the packet is not valid for the layout,
    /// and [`Error::BadArg`] if `pcm` has another length than described.
    // Upstream C: include/opus_multistream.h:opus_multistream_decode
    #[doc(alias = "opus_multistream_decode")]
    pub fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize, Error> {
        A::multistream_decode(self, input, pcm)
    }

    /// Decodes a multistream Opus packet with floating point output, and returns the number of
    /// samples decoded per channel.
    ///
    /// `input`, `pcm` and the errors are as for [`decode`](Self::decode). The samples
    /// have a normal range of +/-1.0, and louder ones are not clipped.
    // Upstream C: include/opus_multistream.h:opus_multistream_decode_float
    #[doc(alias = "opus_multistream_decode_float")]
    pub fn decode_float(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize, Error> {
        A::multistream_decode_float(self, input, pcm)
    }

    /// Decodes a multistream Opus packet with 24-bit output, and returns the number of samples
    /// decoded per channel.
    ///
    /// The samples represent (or slightly exceed) 24-bit values. `input`, `pcm` and the
    /// errors are as for [`decode`](Self::decode).
    // Upstream C: include/opus_multistream.h:opus_multistream_decode24
    #[doc(alias = "opus_multistream_decode24")]
    pub fn decode24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize, Error> {
        A::multistream_decode24(self, input, pcm)
    }

    /// Configures decoder gain adjustment.
    ///
    /// Scales the decoded output by a factor specified in Q8 dB units. The default is
    /// zero indicating no adjustment. This setting survives decoder reset.
    ///
    /// The factor is `pow(10, gain / (20.0 * 256))`.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_SET_GAIN")]
    pub fn set_gain(&mut self, gain: i16) {
        for decoder in &mut self.decoders {
            decoder.set_gain(gain);
        }
    }

    /// Configures the decoder's computational complexity (default 0).
    ///
    /// The supported range is 0-10 inclusive with 10 representing the highest
    /// complexity. [`crate::Decoder::set_complexity`] lists what each value does.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_SET_COMPLEXITY")]
    pub fn set_complexity(&mut self, complexity: Complexity) {
        for decoder in &mut self.decoders {
            decoder.set_complexity(complexity);
        }
    }

    /// Enables or disables the use of phase inversion for intensity stereo.
    ///
    /// It is enabled by default in coupled streams. Disabling it improves the quality
    /// of mono downmixes, but slightly reduces normal stereo quality. Section 10 of
    /// [RFC 8251](https://www.rfc-editor.org/rfc/rfc8251) allows a decoder to disable
    /// it.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_SET_PHASE_INVERSION_DISABLED")]
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        for decoder in &mut self.decoders {
            decoder.set_phase_inversion(phase_inversion);
        }
    }

    /// Returns the decoder state for an individual stream of the multistream decoder.
    ///
    /// `index` is the index of the stream. This must be less than the number of
    /// streams, or the result is `None`.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_MULTISTREAM_GET_DECODER_STATE")]
    #[must_use]
    pub fn stream(&self, index: usize) -> Option<&opus::Decoder<A>> {
        self.decoders.get(index)
    }

    /// Returns the decoder state for an individual stream, to apply settings to it.
    ///
    /// `index` is the index of the stream. This must be less than the number of
    /// streams, or the result is `None`.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_MULTISTREAM_GET_DECODER_STATE")]
    pub fn stream_mut(&mut self, index: usize) -> Option<&mut opus::Decoder<A>> {
        self.decoders.get_mut(index)
    }

    /// Returns the configured gain adjustment, in Q8 dB units.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_GET_GAIN")]
    #[must_use]
    pub fn gain(&self) -> i16 {
        self.decoders.first().map_or(0, opus::Decoder::gain)
    }

    /// Returns the last bandpass of the first stream, or `None` before the first packet.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_GET_BANDWIDTH")]
    #[must_use]
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        self.decoders.first().and_then(opus::Decoder::bandwidth)
    }

    /// Returns the complexity configuration of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_GET_COMPLEXITY")]
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        self.decoders
            .first()
            .map_or_else(|| Complexity::saturating_from(0), opus::Decoder::complexity)
    }

    /// Returns the configured phase inversion status of the first stream.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_GET_PHASE_INVERSION_DISABLED")]
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.decoders
            .first()
            .map_or(PhaseInversion::Enabled, opus::Decoder::phase_inversion)
    }

    /// Returns the duration (in samples) of the last packet successfully decoded or concealed.
    ///
    /// The samples are counted for each channel, at the current sampling rate.
    // Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[doc(alias = "OPUS_GET_LAST_PACKET_DURATION")]
    #[must_use]
    pub fn last_packet_duration(&self) -> usize {
        self.decoders
            .first()
            .map_or(0, opus::Decoder::last_packet_duration)
    }
}

impl Decoder {
    // Upstream C: src/opus_multistream_decoder.c:opus_multistream_decode_native
    #[inline]
    #[must_use]
    pub(crate) fn max_decode_frame_size(&self) -> usize {
        max_frame_size(self.sample_rate)
    }

    pub(crate) fn decode_i16(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize, Error> {
        let channels = self.layout.channels();
        let frame_size = frame_size(pcm.len(), channels)?;
        let (data, part) = input.into_parts()?;
        let effective_frame_size = frame_size.min(self.max_decode_frame_size());

        self.decode_streams_native(
            data,
            effective_frame_size,
            part,
            Clip::Soft,
            |dst_channel, src, src_stride, frame_size| {
                let dst = pcm.iter_mut().skip(dst_channel).step_by(channels);
                match src {
                    Some(src) => {
                        let src = src.iter().step_by(src_stride);
                        for (d, &s) in dst.take(frame_size).zip(src) {
                            *d = float2int16(s);
                        }
                    }
                    None => dst.take(frame_size).for_each(|d| *d = 0),
                }
                Ok(())
            },
        )
    }

    pub(crate) fn decode_f32(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize, Error> {
        let channels = self.layout.channels();
        let frame_size = frame_size(pcm.len(), channels)?;
        let (data, part) = input.into_parts()?;
        let effective_frame_size = frame_size.min(self.max_decode_frame_size());

        self.decode_streams_native(
            data,
            effective_frame_size,
            part,
            Clip::None,
            |dst_channel, src, src_stride, frame_size| {
                let dst = pcm.iter_mut().skip(dst_channel).step_by(channels);
                match src {
                    Some(src) => {
                        let src = src.iter().step_by(src_stride);
                        for (d, &s) in dst.take(frame_size).zip(src) {
                            *d = s;
                        }
                    }
                    None => dst.take(frame_size).for_each(|d| *d = 0.0),
                }
                Ok(())
            },
        )
    }

    pub(crate) fn decode_i24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize, Error> {
        let channels = self.layout.channels();
        let frame_size = frame_size(pcm.len(), channels)?;
        let (data, part) = input.into_parts()?;
        let effective_frame_size = frame_size.min(self.max_decode_frame_size());

        self.decode_streams_native(
            data,
            effective_frame_size,
            part,
            Clip::None,
            |dst_channel, src, src_stride, frame_size| {
                let dst = pcm.iter_mut().skip(dst_channel).step_by(channels);
                match src {
                    Some(src) => {
                        let src = src.iter().step_by(src_stride);
                        for (d, &s) in dst.take(frame_size).zip(src) {
                            *d = float2int24(s);
                        }
                    }
                    None => dst.take(frame_size).for_each(|d| *d = 0),
                }
                Ok(())
            },
        )
    }

    /// Decodes every stream in turn, and passes each output channel to `copy_channel_out`.
    ///
    /// `copy_channel_out` takes the output channel, the decoded samples of that channel with
    /// their stride, or `None` for a muted channel, and the frame size. Returns the frame size.
    // Upstream C: src/opus_multistream_decoder.c:opus_multistream_decode_native
    pub(crate) fn decode_streams_native(
        &mut self,
        data: &[u8],
        frame_size: usize,
        part: PacketPart,
        clip: Clip,
        mut copy_channel_out: impl FnMut(usize, Option<&[f32]>, usize, usize) -> Result<(), Error>,
    ) -> Result<usize, Error> {
        if frame_size == 0 {
            return Err(Error::BadArg);
        }

        let do_plc = data.is_empty();
        // Upstream limits the frame size to 120 ms before decoding any stream.
        let mut frame_size = frame_size.min(self.max_decode_frame_size());
        if !do_plc && data.len() < 2 * usize::from(self.layout.streams()) - 1 {
            return Err(Error::InvalidPacket);
        }
        if !do_plc {
            let samples =
                validate_packet(data, usize::from(self.layout.streams()), self.sample_rate)?;
            if samples > frame_size {
                return Err(Error::BufferTooSmall);
            }
        }

        let mut payload = data;
        let mut remaining = data.len();

        for stream_id in 0..usize::from(self.layout.streams()) {
            let stream_channels = if stream_id < usize::from(self.layout.coupled_streams()) {
                2usize
            } else {
                1usize
            };
            if !do_plc && remaining == 0 {
                return Err(Error::InternalError);
            }
            let buf = &mut self.buf[..frame_size * stream_channels];
            let framing = if stream_id + 1 == usize::from(self.layout.streams()) {
                Framing::Standard
            } else {
                Framing::SelfDelimited
            };
            let (samples, packet_len) = self.decoders[stream_id]
                .decode_native(payload, buf, frame_size, part, framing, clip, None)?;
            if samples == 0 {
                return Err(Error::InternalError);
            }

            if !do_plc {
                if packet_len == 0 || packet_len > remaining {
                    return Err(Error::InvalidPacket);
                }
                payload = &payload[packet_len..];
                remaining -= packet_len;
            }

            frame_size = samples;
            if stream_channels == 2 {
                for chan in self.layout.left_channels(stream_id) {
                    copy_channel_out(chan, Some(&self.buf), 2, frame_size)?;
                }
                for chan in self.layout.right_channels(stream_id) {
                    copy_channel_out(chan, Some(&self.buf[1..]), 2, frame_size)?;
                }
            } else {
                for chan in self.layout.mono_channels(stream_id) {
                    copy_channel_out(chan, Some(&self.buf), 1, frame_size)?;
                }
            }
        }
        for (chan, &mapping) in self.layout.mapping().iter().enumerate() {
            if mapping == 255 {
                copy_channel_out(chan, None, 0, frame_size)?;
            }
        }
        Ok(frame_size)
    }
}

/// Returns the samples of 120 ms, the longest packet.
fn max_frame_size(sample_rate: SampleRate) -> usize {
    sample_rate as usize / 25 * 3
}

/// Returns the samples per channel of a multistream packet.
///
/// # Errors
///
/// Returns [`Error::InvalidPacket`] if a stream is malformed or the streams differ in duration.
// Upstream C: src/opus_multistream_decoder.c:opus_multistream_packet_validate
pub(crate) fn validate_packet(
    data: &[u8],
    nb_streams: usize,
    rate: SampleRate,
) -> Result<usize, Error> {
    let mut payload = data;
    let mut samples = 0;

    for stream_idx in 0..nb_streams {
        let framing = if stream_idx + 1 == nb_streams {
            Framing::Standard
        } else {
            Framing::SelfDelimited
        };
        let (packet, rest) = payload.split_at(parse_frames(payload, framing)?.packet_len());

        let tmp_samples = count_samples(packet, rate)?;
        if stream_idx != 0 && samples != tmp_samples {
            return Err(Error::InvalidPacket);
        }
        samples = tmp_samples;
        payload = rest;
    }

    Ok(samples)
}
