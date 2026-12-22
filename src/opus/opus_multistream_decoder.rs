//! Multistream Opus decoder wrapper.
//!
//! Upstream C: `src/opus_multistream_decoder.c`

use std::fmt;

use crate::{
    celt::float_cast::{float2int, float2int16},
    enums::{Bandwidth, Channels, Complexity, PhaseInversion, SampleRate},
    error::Error,
    opus::{
        opus_decoder::{self, Clip, Input, PacketPart},
        opus_multistream::{Layout, frame_size},
        packet::{opus_packet_get_nb_samples_raw, opus_packet_parse_impl},
    },
};

/// A codec state decoding multistream Opus packets into the channels of a [`Layout`].
///
/// Upstream C: include/opus_multistream.h:OpusMSDecoder
#[derive(Clone)]
pub struct Decoder {
    sample_rate: i32,
    layout: Layout,
    decoders: Vec<opus_decoder::Decoder>,
    /// The audio of the stream being decoded, two channels of the longest frame.
    buf: Vec<f32>,
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("sample_rate", &self.sample_rate())
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

impl Decoder {
    #[inline]
    pub(crate) fn max_decode_frame_size(&self) -> i32 {
        self.sample_rate / 25 * 3
    }

    /// Creates a decoder for the streams and channels of `layout`.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_create
    pub fn new(sample_rate: SampleRate, layout: &Layout) -> Result<Self, Error> {
        let mut decoders = Vec::with_capacity(layout.streams());
        for stream in 0..layout.streams() {
            let stream_channels = if stream < layout.coupled_streams() {
                Channels::Stereo
            } else {
                Channels::Mono
            };
            decoders.push(opus_decoder::Decoder::new(sample_rate, stream_channels)?);
        }
        let fs: i32 = sample_rate.into();
        Ok(Self {
            sample_rate: fs,
            layout: layout.clone(),
            decoders,
            buf: vec![0.0; 2 * (fs / 25 * 3) as usize],
        })
    }

    /// Returns the sample rate of the output.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_init
    #[inline]
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        // `new` takes a `SampleRate`, so the fallback is never used.
        SampleRate::try_from(self.sample_rate).unwrap_or(SampleRate::Hz48000)
    }

    /// Returns the streams and channels the decoder decodes.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_create
    #[inline]
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Clears the state of every stream, keeping the settings.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn reset(&mut self) {
        for decoder in &mut self.decoders {
            decoder.reset();
        }
    }

    /// Returns the XOR of the streams' range coder states after the last packet.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.decoders
            .iter()
            .fold(0u32, |acc, dec| acc ^ dec.final_range())
    }

    /// Decodes `input` into interleaved `i16` samples, and returns the samples per channel written.
    ///
    /// The frame size is `pcm.len()` divided by the channel count, as for
    /// [`crate::Decoder::decode`].
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decode
    pub fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize, Error> {
        let channels = self.layout.channels();
        let frame_size = frame_size(pcm.len(), channels)?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let (data, part) = input.into_parts();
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
        .map_err(Error::from_code)
    }

    /// Decodes `input` into interleaved `f32` samples, and returns the samples per channel written.
    ///
    /// The frame size is as for [`decode`](Self::decode).
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decode_float
    pub fn decode_float(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize, Error> {
        let channels = self.layout.channels();
        let frame_size = frame_size(pcm.len(), channels)?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let (data, part) = input.into_parts();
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
        .map_err(Error::from_code)
    }

    /// Decodes `input` into interleaved 24-bit samples in `i32`, and returns the samples per
    /// channel written.
    ///
    /// The frame size is as for [`decode`](Self::decode).
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decode24
    pub fn decode24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize, Error> {
        let channels = self.layout.channels();
        let frame_size = frame_size(pcm.len(), channels)?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let (data, part) = input.into_parts();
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
                            *d = float2int(32768.0f32 * 256.0f32 * s);
                        }
                    }
                    None => dst.take(frame_size).for_each(|d| *d = 0),
                }
                Ok(())
            },
        )
        .map_err(Error::from_code)
    }

    /// Decodes every stream in turn, and passes each output channel to `copy_channel_out`.
    ///
    /// `copy_channel_out` takes the output channel, the decoded samples of that channel with
    /// their stride, or `None` for a muted channel, and the frame size. Returns the frame size.
    ///
    /// Upstream C: src/opus_multistream_decoder.c:opus_multistream_decode_native
    pub(crate) fn decode_streams_native(
        &mut self,
        data: &[u8],
        frame_size: i32,
        part: PacketPart,
        clip: Clip,
        mut copy_channel_out: impl FnMut(usize, Option<&[f32]>, usize, usize) -> Result<(), Error>,
    ) -> Result<usize, i32> {
        if frame_size <= 0 {
            return Err(Error::BadArg as i32);
        }

        let do_plc = data.is_empty();
        // Upstream limits the frame size to 120 ms before decoding any stream.
        let mut frame_size = frame_size.min(self.max_decode_frame_size());
        if !do_plc && data.len() < 2 * self.layout.streams() - 1 {
            return Err(Error::InvalidPacket as i32);
        }
        if !do_plc {
            let samples =
                multistream_packet_validate(data, self.layout.streams() as i32, self.sample_rate)?;
            if samples > frame_size {
                return Err(Error::BufferTooSmall as i32);
            }
        }

        let mut payload = data;
        let mut remaining = data.len() as i32;

        for stream_id in 0..self.layout.streams() {
            let stream_channels = if stream_id < self.layout.coupled_streams() {
                2usize
            } else {
                1usize
            };
            if !do_plc && remaining <= 0 {
                return Err(Error::InternalError as i32);
            }
            let buf = &mut self.buf[..frame_size as usize * stream_channels];
            let self_delimited = stream_id + 1 != self.layout.streams();
            let mut packet_offset = 0i32;
            let ret = match self.decoders[stream_id].decode_native(
                payload,
                buf,
                frame_size,
                part,
                self_delimited,
                if data.is_empty() {
                    None
                } else {
                    Some(&mut packet_offset)
                },
                clip,
                None,
                0,
            ) {
                Ok(ret) => ret,
                Err(err) => return Err(err.code()),
            };
            if ret <= 0 {
                return Err(ret);
            }

            if !do_plc {
                if packet_offset <= 0 || packet_offset > remaining {
                    return Err(Error::InvalidPacket as i32);
                }
                payload = &payload[packet_offset as usize..];
                remaining -= packet_offset;
            }

            frame_size = ret;
            let size = frame_size as usize;
            let stream = stream_id as i32;
            if stream_channels == 2 {
                let mut prev = -1;
                while let Some(chan) = self.layout.left_channel(stream, prev) {
                    copy_channel_out(chan, Some(&self.buf), 2, size).map_err(Error::code)?;
                    prev = chan as i32;
                }
                let mut prev = -1;
                while let Some(chan) = self.layout.right_channel(stream, prev) {
                    copy_channel_out(chan, Some(&self.buf[1..]), 2, size).map_err(Error::code)?;
                    prev = chan as i32;
                }
            } else {
                let mut prev = -1;
                while let Some(chan) = self.layout.mono_channel(stream, prev) {
                    copy_channel_out(chan, Some(&self.buf), 1, size).map_err(Error::code)?;
                    prev = chan as i32;
                }
            }
        }
        for (chan, &mapping) in self.layout.mapping().iter().enumerate() {
            if mapping == 255 {
                copy_channel_out(chan, None, 0, frame_size as usize).map_err(Error::code)?;
            }
        }
        Ok(frame_size as usize)
    }

    /// Sets the output gain of every stream in Q8 dB, as [`crate::Decoder::set_gain`] does.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn set_gain(&mut self, gain: i16) {
        for decoder in &mut self.decoders {
            decoder.set_gain(gain);
        }
    }

    /// Sets the complexity of every stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        for decoder in &mut self.decoders {
            decoder.set_complexity(complexity);
        }
    }

    /// Sets whether intensity stereo may invert the phase of a channel.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        for decoder in &mut self.decoders {
            decoder.set_phase_inversion(phase_inversion);
        }
    }

    /// Returns the decoder of stream `index`, or `None` past the last stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[must_use]
    pub fn stream(&self, index: usize) -> Option<&opus_decoder::Decoder> {
        self.decoders.get(index)
    }

    /// Returns the decoder of stream `index` to change, or `None` past the last stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn stream_mut(&mut self, index: usize) -> Option<&mut opus_decoder::Decoder> {
        self.decoders.get_mut(index)
    }

    /// Returns the output gain in Q8 dB.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[must_use]
    pub fn gain(&self) -> i16 {
        self.decoders.first().map_or(0, opus_decoder::Decoder::gain)
    }

    /// Returns the bandwidth of the last packet, or `None` before the first packet.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[must_use]
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        self.decoders
            .first()
            .and_then(opus_decoder::Decoder::bandwidth)
    }

    /// Returns the complexity of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        self.decoders.first().map_or_else(
            || Complexity::saturating_from(0),
            opus_decoder::Decoder::complexity,
        )
    }

    /// Returns the phase inversion setting of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.decoders.first().map_or(
            PhaseInversion::Enabled,
            opus_decoder::Decoder::phase_inversion,
        )
    }

    /// Returns the samples per channel of the last packet decoded or concealed.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[must_use]
    pub fn last_packet_duration(&self) -> usize {
        self.decoders
            .first()
            .map_or(0, opus_decoder::Decoder::last_packet_duration)
    }
}

fn multistream_packet_validate(data: &[u8], nb_streams: i32, fs: i32) -> Result<i32, i32> {
    let mut payload = data;
    let mut remaining = data.len() as i32;
    let mut samples = 0i32;

    for stream_idx in 0..nb_streams {
        if remaining <= 0 {
            return Err(Error::InvalidPacket as i32);
        }

        let mut toc = 0u8;
        let mut size = [0i16; 48];
        let mut packet_offset = 0i32;
        let count = opus_packet_parse_impl(
            payload,
            stream_idx != nb_streams - 1,
            Some(&mut toc),
            None,
            &mut size,
            None,
            Some(&mut packet_offset),
            None,
        );
        if count < 0 {
            return Err(count);
        }
        if packet_offset <= 0 || packet_offset > remaining {
            return Err(Error::InvalidPacket as i32);
        }

        let tmp_samples = opus_packet_get_nb_samples_raw(&payload[..packet_offset as usize], fs);
        if stream_idx != 0 && samples != tmp_samples {
            return Err(Error::InvalidPacket as i32);
        }
        samples = tmp_samples;
        payload = &payload[packet_offset as usize..];
        remaining -= packet_offset;
    }

    Ok(samples)
}
