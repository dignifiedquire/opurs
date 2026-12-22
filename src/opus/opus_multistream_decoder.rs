//! Multistream Opus decoder wrapper.
//!
//! Upstream C: `src/opus_multistream_decoder.c`

use crate::{
    celt::float_cast::{float2int, float2int16},
    enums::{Bandwidth, Channels, Complexity, PhaseInversion, SampleRate},
    error::Error,
    opus::{
        opus_decoder::{self, Input},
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
}

impl Decoder {
    #[inline]
    pub(crate) fn max_decode_frame_size(&self) -> i32 {
        self.sample_rate / 25 * 3
    }

    /// Creates a decoder for the streams and channels of `layout`.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_create
    pub fn new(sample_rate: SampleRate, layout: &Layout) -> Result<Decoder, Error> {
        let mut decoders = Vec::with_capacity(layout.streams());
        for stream in 0..layout.streams() {
            let stream_channels = if stream < layout.coupled_streams() {
                Channels::Stereo
            } else {
                Channels::Mono
            };
            decoders.push(opus_decoder::Decoder::new(sample_rate, stream_channels)?);
        }
        Ok(Self {
            sample_rate: sample_rate.into(),
            layout: layout.clone(),
            decoders,
        })
    }

    /// Returns the sample rate of the output.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_init
    #[inline]
    pub fn sample_rate(&self) -> SampleRate {
        // `new` takes a `SampleRate`, so the fallback is never used.
        SampleRate::try_from(self.sample_rate).unwrap_or(SampleRate::Hz48000)
    }

    /// Returns the streams and channels the decoder decodes.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_create
    #[inline]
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
        let frame_size = frame_size(pcm.len(), self.layout.channels())?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let (data, decode_fec) = input.into_parts();
        let effective_frame_size = frame_size.min(self.max_decode_frame_size());

        let (stream_pcm_f32, decoded_samples) = self
            .decode_streams_native(data, effective_frame_size, decode_fec != 0, 1)
            .map_err(Error::from_code)?;

        map_output_i16(&self.layout, &stream_pcm_f32, pcm, decoded_samples);
        Ok(decoded_samples)
    }

    /// Decodes `input` into interleaved `f32` samples, and returns the samples per channel written.
    ///
    /// The frame size is as for [`decode`](Self::decode).
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decode_float
    pub fn decode_float(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize, Error> {
        let frame_size = frame_size(pcm.len(), self.layout.channels())?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let (data, decode_fec) = input.into_parts();
        let effective_frame_size = frame_size.min(self.max_decode_frame_size());

        let (stream_pcm, decoded_samples) = self
            .decode_streams_native(data, effective_frame_size, decode_fec != 0, 0)
            .map_err(Error::from_code)?;

        map_output_f32(&self.layout, &stream_pcm, pcm, decoded_samples);
        Ok(decoded_samples)
    }

    /// Decodes `input` into interleaved 24-bit samples in `i32`, and returns the samples per
    /// channel written.
    ///
    /// The frame size is as for [`decode`](Self::decode).
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decode24
    pub fn decode24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize, Error> {
        let frame_size = frame_size(pcm.len(), self.layout.channels())?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let (data, decode_fec) = input.into_parts();
        let effective_frame_size = frame_size.min(self.max_decode_frame_size());

        let (stream_pcm, decoded_samples) = self
            .decode_streams_native(data, effective_frame_size, decode_fec != 0, 0)
            .map_err(Error::from_code)?;

        let mut stream_pcm_i32 = Vec::with_capacity(stream_pcm.len());
        for stream in stream_pcm {
            let mut out = vec![0i32; stream.len()];
            for (dst, src) in out.iter_mut().zip(stream.iter()) {
                *dst = float2int(32768.0f32 * 256.0f32 * *src);
            }
            stream_pcm_i32.push(out);
        }

        map_output_i32(&self.layout, &stream_pcm_i32, pcm, decoded_samples);
        Ok(decoded_samples)
    }

    pub(crate) fn decode_streams_native(
        &mut self,
        data: &[u8],
        frame_size: i32,
        decode_fec: bool,
        soft_clip: i32,
    ) -> Result<(Vec<Vec<f32>>, usize), i32> {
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

        let mut stream_pcm = Vec::with_capacity(self.layout.streams());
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
            let mut tmp = vec![0f32; frame_size as usize * stream_channels];
            let self_delimited = stream_id + 1 != self.layout.streams();
            let mut packet_offset = 0i32;
            let ret = match self.decoders[stream_id].decode_native(
                payload,
                &mut tmp,
                frame_size,
                decode_fec as i32,
                self_delimited,
                if data.is_empty() {
                    None
                } else {
                    Some(&mut packet_offset)
                },
                soft_clip,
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
            tmp.truncate(frame_size as usize * stream_channels);
            stream_pcm.push(tmp);
        }
        Ok((stream_pcm, frame_size as usize))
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
    pub fn gain(&self) -> i16 {
        self.decoders.first().map_or(0, opus_decoder::Decoder::gain)
    }

    /// Returns the bandwidth of the last packet, or `None` before the first packet.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        self.decoders
            .first()
            .and_then(opus_decoder::Decoder::bandwidth)
    }

    /// Returns the complexity of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn complexity(&self) -> Complexity {
        self.decoders.first().map_or(
            Complexity::saturating_from(0),
            opus_decoder::Decoder::complexity,
        )
    }

    /// Returns the phase inversion setting of the first stream.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.decoders.first().map_or(
            PhaseInversion::Enabled,
            opus_decoder::Decoder::phase_inversion,
        )
    }

    /// Returns the samples per channel of the last packet decoded or concealed.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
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

fn mapping_to_stream_channel(layout: &Layout, map_index: u8) -> Option<(usize, usize)> {
    if map_index == 255 {
        return None;
    }
    let map_index = map_index as i32;
    let coupled = layout.coupled_streams() as i32;
    if map_index < coupled * 2 {
        Some(((map_index / 2) as usize, (map_index & 1) as usize))
    } else {
        Some(((coupled + map_index - coupled * 2) as usize, 0))
    }
}

fn map_output_i16(
    layout: &Layout,
    stream_pcm: &[Vec<f32>],
    output: &mut [i16],
    decoded_samples: usize,
) {
    let channels = layout.channels();
    output[..decoded_samples * channels].fill(0);
    for out_channel in 0..channels {
        let mapping = layout.mapping()[out_channel];
        if let Some((stream_idx, stream_channel)) = mapping_to_stream_channel(layout, mapping) {
            let stream_channels = if stream_idx < layout.coupled_streams() {
                2
            } else {
                1
            };
            let source = &stream_pcm[stream_idx];
            for frame in 0..decoded_samples {
                output[frame * channels + out_channel] =
                    float2int16(source[frame * stream_channels + stream_channel]);
            }
        }
    }
}

fn map_output_f32(
    layout: &Layout,
    stream_pcm: &[Vec<f32>],
    output: &mut [f32],
    decoded_samples: usize,
) {
    let channels = layout.channels();
    output[..decoded_samples * channels].fill(0.);
    for out_channel in 0..channels {
        let mapping = layout.mapping()[out_channel];
        if let Some((stream_idx, stream_channel)) = mapping_to_stream_channel(layout, mapping) {
            let stream_channels = if stream_idx < layout.coupled_streams() {
                2
            } else {
                1
            };
            let source = &stream_pcm[stream_idx];
            for frame in 0..decoded_samples {
                output[frame * channels + out_channel] =
                    source[frame * stream_channels + stream_channel];
            }
        }
    }
}

fn map_output_i32(
    layout: &Layout,
    stream_pcm: &[Vec<i32>],
    output: &mut [i32],
    decoded_samples: usize,
) {
    let channels = layout.channels();
    output[..decoded_samples * channels].fill(0);
    for out_channel in 0..channels {
        let mapping = layout.mapping()[out_channel];
        if let Some((stream_idx, stream_channel)) = mapping_to_stream_channel(layout, mapping) {
            let stream_channels = if stream_idx < layout.coupled_streams() {
                2
            } else {
                1
            };
            let source = &stream_pcm[stream_idx];
            for frame in 0..decoded_samples {
                output[frame * channels + out_channel] =
                    source[frame * stream_channels + stream_channel];
            }
        }
    }
}
