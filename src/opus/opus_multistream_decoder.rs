//! Multistream Opus decoder wrapper.
//!
//! Upstream C: `src/opus_multistream_decoder.c`

#[cfg(feature = "osce")]
use crate::enums::OsceBwe;
use crate::{
    celt::float_cast::{float2int, float2int16},
    enums::{Bandwidth, Channels, Complexity, Extensions, PhaseInversion, SampleRate},
    error::Error,
    opus::{
        opus_decoder::{Clip, Decoder, PacketPart},
        opus_defines::OPUS_OK,
        opus_multistream::OpusMultistreamLayout,
        packet::{opus_packet_get_nb_samples_raw, opus_packet_parse_impl},
    },
};

/// Multistream Opus decoder state.
///
/// This wraps the Opus multistream decoder API and stores one child decoder
/// per coded stream.
///
/// Upstream C: include/opus_multistream.h:OpusMSDecoder
#[derive(Clone)]
pub struct OpusMSDecoder {
    sample_rate: i32,
    layout: OpusMultistreamLayout,
    decoders: Vec<Decoder>,
}

impl OpusMSDecoder {
    #[inline]
    pub(crate) fn max_decode_frame_size(&self) -> i32 {
        self.sample_rate / 25 * 3
    }

    /// Upstream-style sizing helper.
    ///
    /// Returns zero for invalid stream shapes, non-zero for valid shapes.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_get_size
    pub fn size(streams: i32, coupled_streams: i32) -> i32 {
        if streams < 1 || coupled_streams < 0 || coupled_streams > streams {
            0
        } else {
            core::mem::size_of::<Self>() as i32
        }
    }

    /// Create and initialize a multistream decoder.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_create
    pub fn new(
        sample_rate: SampleRate,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
    ) -> Result<Self, Error> {
        let layout = OpusMultistreamLayout::new(channels, streams, coupled_streams, mapping)?;
        if !layout.validate_for_decoder() {
            return Err(Error::BadArg);
        }

        let fs: i32 = sample_rate.into();
        let mut decoders = Vec::with_capacity(streams as usize);
        for stream in 0..streams {
            let stream_channels = if stream < coupled_streams {
                Channels::Stereo
            } else {
                Channels::Mono
            };
            decoders.push(Decoder::new(sample_rate, stream_channels)?);
        }
        Ok(Self {
            sample_rate: fs,
            layout,
            decoders,
        })
    }

    /// Reinitialize an existing multistream decoder instance.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_init
    pub fn init(
        &mut self,
        sample_rate: SampleRate,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
    ) -> i32 {
        match Self::new(sample_rate, channels, streams, coupled_streams, mapping) {
            Ok(st) => {
                *self = st;
                OPUS_OK
            }
            Err(err) => err.code(),
        }
    }

    /// Return decoder sample rate.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_init
    #[inline]
    pub fn sample_rate(&self) -> SampleRate {
        // `new` takes a `SampleRate`, so the fallback is never used.
        SampleRate::try_from(self.sample_rate).unwrap_or(SampleRate::Hz48000)
    }

    /// Return the channel mapping layout.
    ///
    /// Upstream C: include/opus_multistream.h:@ref opus_multistream
    #[inline]
    pub fn layout(&self) -> &OpusMultistreamLayout {
        &self.layout
    }

    /// Reset all child decoders.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn reset(&mut self) {
        for decoder in &mut self.decoders {
            decoder.reset();
        }
    }

    /// Return the XOR of child decoder final ranges.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn final_range(&self) -> u32 {
        self.decoders
            .iter()
            .fold(0u32, |acc, dec| acc ^ dec.final_range())
    }

    /// Decode multistream packet into interleaved i16 PCM.
    ///
    /// `frame_size` is output capacity per channel; for PLC/FEC paths it should
    /// match the missing duration.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decode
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
        let effective_frame_size = frame_size.min(self.max_decode_frame_size());
        let channels = self.layout.channels() as usize;
        if pcm.len() < effective_frame_size as usize * channels {
            return Err(Error::BadArg);
        }

        let (stream_pcm_f32, decoded_samples) = self
            .decode_streams_native(data, effective_frame_size, decode_fec, 1)
            .map_err(Error::from_code)?;

        map_output_i16(&self.layout, &stream_pcm_f32, pcm, decoded_samples);
        Ok(decoded_samples)
    }

    /// Decode multistream packet into interleaved f32 PCM.
    ///
    /// `frame_size` is output capacity per channel; for PLC/FEC paths it should
    /// match the missing duration.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decode_float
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
        let effective_frame_size = frame_size.min(self.max_decode_frame_size());
        let channels = self.layout.channels() as usize;
        if pcm.len() < effective_frame_size as usize * channels {
            return Err(Error::BadArg);
        }

        let (stream_pcm, decoded_samples) = self
            .decode_streams_native(data, effective_frame_size, decode_fec, 0)
            .map_err(Error::from_code)?;

        map_output_f32(&self.layout, &stream_pcm, pcm, decoded_samples);
        Ok(decoded_samples)
    }

    /// Decode multistream packet into 24-bit PCM (stored in i32).
    ///
    /// `frame_size` is output capacity per channel; for PLC/FEC paths it should
    /// match the missing duration.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decode24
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
        let effective_frame_size = frame_size.min(self.max_decode_frame_size());
        let channels = self.layout.channels() as usize;
        if pcm.len() < effective_frame_size as usize * channels {
            return Err(Error::BadArg);
        }

        let (stream_pcm, decoded_samples) = self
            .decode_streams_native(data, effective_frame_size, decode_fec, 0)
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
        if !do_plc && data.len() < (2 * self.layout.streams() - 1) as usize {
            return Err(Error::InvalidPacket as i32);
        }
        if !do_plc {
            let samples =
                multistream_packet_validate(data, self.layout.streams(), self.sample_rate)?;
            if samples > frame_size {
                return Err(Error::BufferTooSmall as i32);
            }
        }

        let mut stream_pcm = Vec::with_capacity(self.layout.streams() as usize);
        let mut payload = data;
        let mut remaining = data.len() as i32;

        for stream_id in 0..self.layout.streams() as usize {
            let stream_channels = if stream_id < self.layout.coupled_streams() as usize {
                2usize
            } else {
                1usize
            };
            if !do_plc && remaining <= 0 {
                return Err(Error::InternalError as i32);
            }
            let mut tmp = vec![0f32; frame_size as usize * stream_channels];
            let self_delimited = stream_id + 1 != self.layout.streams() as usize;
            let mut packet_offset = 0i32;
            let ret = match self.decoders[stream_id].decode_native(
                payload,
                &mut tmp,
                frame_size,
                if decode_fec {
                    PacketPart::Fec
                } else {
                    PacketPart::Audio
                },
                self_delimited,
                if data.is_empty() {
                    None
                } else {
                    Some(&mut packet_offset)
                },
                if soft_clip != 0 {
                    Clip::Soft
                } else {
                    Clip::None
                },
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

    /// Set decode gain for all child decoders.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn set_gain(&mut self, gain: i32) -> Result<(), Error> {
        let gain = i16::try_from(gain).map_err(|_| Error::BadArg)?;
        for decoder in &mut self.decoders {
            decoder.set_gain(gain);
        }
        Ok(())
    }

    /// Set complexity for all child decoders.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        for decoder in &mut self.decoders {
            decoder.set_complexity(complexity);
        }
    }

    /// Enable or disable packet extension parsing.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn set_extensions(&mut self, extensions: Extensions) {
        for decoder in &mut self.decoders {
            decoder.set_extensions(extensions);
        }
    }

    /// Enable or disable OSCE bandwidth extension.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[cfg(feature = "osce")]
    pub fn set_osce_bwe(&mut self, bwe: OsceBwe) {
        for decoder in &mut self.decoders {
            decoder.set_osce_bwe(bwe);
        }
    }

    /// Enable or disable phase inversion in intensity stereo.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        for decoder in &mut self.decoders {
            decoder.set_phase_inversion(phase_inversion);
        }
    }

    /// Borrow a child decoder by stream index.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn decoder_state(&self, stream_id: i32) -> Result<&Decoder, Error> {
        if stream_id < 0 || stream_id >= self.layout.streams() {
            return Err(Error::BadArg);
        }
        self.decoders.get(stream_id as usize).ok_or(Error::BadArg)
    }

    /// Mutably borrow a child decoder by stream index.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn decoder_state_mut(&mut self, stream_id: i32) -> Result<&mut Decoder, Error> {
        if stream_id < 0 || stream_id >= self.layout.streams() {
            return Err(Error::BadArg);
        }
        self.decoders
            .get_mut(stream_id as usize)
            .ok_or(Error::BadArg)
    }

    /// Return current decode gain.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn gain(&self) -> i32 {
        self.decoders
            .first()
            .map_or(0, |decoder| i32::from(decoder.gain()))
    }

    /// Return current packet bandwidth.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        self.decoders.first().and_then(Decoder::bandwidth)
    }

    /// Return current complexity setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn complexity(&self) -> Complexity {
        self.decoders
            .first()
            .map_or(Complexity::saturating_from(0), Decoder::complexity)
    }

    /// Return the phase inversion setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn phase_inversion(&self) -> PhaseInversion {
        self.decoders
            .first()
            .map_or(PhaseInversion::Enabled, Decoder::phase_inversion)
    }

    /// Return duration of last decoded packet in samples per channel.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn last_packet_duration(&self) -> i32 {
        self.decoders
            .first()
            .map_or(0, |decoder| decoder.last_packet_duration() as i32)
    }

    /// Return the packet extension setting.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    pub fn extensions(&self) -> Extensions {
        self.decoders
            .first()
            .map_or(Extensions::Enabled, Decoder::extensions)
    }

    /// Return whether OSCE BWE is enabled.
    ///
    /// Upstream C: include/opus_multistream.h:opus_multistream_decoder_ctl
    #[cfg(feature = "osce")]
    pub fn osce_bwe(&self) -> OsceBwe {
        self.decoders
            .first()
            .map_or(OsceBwe::Disabled, Decoder::osce_bwe)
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

fn mapping_to_stream_channel(
    layout: &OpusMultistreamLayout,
    map_index: u8,
) -> Option<(usize, usize)> {
    if map_index == 255 {
        return None;
    }
    let map_index = map_index as i32;
    let coupled = layout.coupled_streams();
    if map_index < coupled * 2 {
        Some(((map_index / 2) as usize, (map_index & 1) as usize))
    } else {
        Some(((coupled + map_index - coupled * 2) as usize, 0))
    }
}

fn map_output_i16(
    layout: &OpusMultistreamLayout,
    stream_pcm: &[Vec<f32>],
    output: &mut [i16],
    decoded_samples: usize,
) {
    let channels = layout.channels() as usize;
    output[..decoded_samples * channels].fill(0);
    for out_channel in 0..channels {
        let mapping = layout.mapping()[out_channel];
        if let Some((stream_idx, stream_channel)) = mapping_to_stream_channel(layout, mapping) {
            let stream_channels = if stream_idx < layout.coupled_streams() as usize {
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
    layout: &OpusMultistreamLayout,
    stream_pcm: &[Vec<f32>],
    output: &mut [f32],
    decoded_samples: usize,
) {
    let channels = layout.channels() as usize;
    output[..decoded_samples * channels].fill(0.);
    for out_channel in 0..channels {
        let mapping = layout.mapping()[out_channel];
        if let Some((stream_idx, stream_channel)) = mapping_to_stream_channel(layout, mapping) {
            let stream_channels = if stream_idx < layout.coupled_streams() as usize {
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
    layout: &OpusMultistreamLayout,
    stream_pcm: &[Vec<i32>],
    output: &mut [i32],
    decoded_samples: usize,
) {
    let channels = layout.channels() as usize;
    output[..decoded_samples * channels].fill(0);
    for out_channel in 0..channels {
        let mapping = layout.mapping()[out_channel];
        if let Some((stream_idx, stream_channel)) = mapping_to_stream_channel(layout, mapping) {
            let stream_channels = if stream_idx < layout.coupled_streams() as usize {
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
