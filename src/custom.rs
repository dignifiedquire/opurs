//! The Opus Custom codec: CELT frames without the Opus layer.

use alloc::{vec, vec::Vec};
#[cfg(feature = "internals")]
use core::mem;

#[cfg(feature = "qext")]
use crate::enums::Qext;
use crate::{
    arch::{Arch, select_arch},
    celt,
    celt::{
        decoder::OutputMode,
        float_cast::{float2int16, float2int24},
        mode::STATIC_MODE_LIST,
    },
    enums::{Bitrate, Channels, Complexity, LsbDepth, PacketLoss, RateControl, SampleRate},
    error::{Error, Result},
};

/// The samples in a stereo frame of the longest duration a static mode codes.
#[cfg(not(feature = "qext"))]
const MAX_FRAME_SAMPLES: usize = 2 * 960;
#[cfg(feature = "qext")]
const MAX_FRAME_SAMPLES: usize = 2 * 1920;

/// Packet header setting of a custom encoder or decoder.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Header {
    /// Each packet starts with an Opus TOC byte and decodes as an Opus packet (default).
    Enabled,
    /// Packets hold the CELT frame alone, so an Opus decoder cannot read them.
    ///
    /// The decoder needs the channel count and the frame size of the encoder.
    Disabled,
}

/// A CELT-only coder turning PCM into Opus Custom packets.
///
/// This type is for programs with a peer that uses Opus Custom. [`crate::Encoder`] suits others
/// better. Its [`RestrictedLowDelay`](crate::Application::RestrictedLowDelay) application adds the
/// same delay of 2.5 ms, and this type has no speech modes, FEC, DTX, adaptive bandwidth, frames
/// above 20 ms or custom frame sizes.
///
/// Both sides need the same sample rate and the same [`Header`] setting. Every packet holds a
/// single frame, and the transport has to deliver its length.
///
/// Upstream C: celt/celt_encoder.c:OpusCustomEncoder
#[derive(Clone, derive_more::Debug)]
pub struct Encoder {
    #[debug("{{ sample_rate: {}, channels: {} }}", celt.mode.fs, celt.channels)]
    celt: celt::Encoder,
    /// Scratch for samples converted to float.
    #[debug(skip)]
    buf: Vec<f32>,
}

impl Encoder {
    /// Creates an encoder for the static mode running at `rate`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] unless `rate` is 48 kHz, or 96 kHz with the `qext` feature.
    ///
    /// Upstream C: celt/celt_encoder.c:opus_custom_encoder_create
    pub fn new(rate: SampleRate, channels: Channels) -> Result<Self> {
        let celt = celt::Encoder::new(mode_rate(rate)? as u32, channels as usize, select_arch())?;
        Ok(Self {
            celt,
            buf: vec![0.0; MAX_FRAME_SAMPLES],
        })
    }

    /// Encodes the interleaved `i16` frame `pcm` into `out` and returns the bytes written.
    ///
    /// `pcm` holds a single frame of 2.5, 5, 10 or 20 ms. With the default settings, the packet
    /// fills `out` up to 1276 bytes.
    ///
    /// Upstream C: celt/celt_encoder.c:opus_custom_encode
    pub fn encode(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<usize> {
        // The encoder rejects a longer frame with the same error.
        let buf = self.buf.get_mut(..pcm.len()).ok_or(Error::BadArg)?;
        for (y, &x) in buf.iter_mut().zip(pcm) {
            *y = (1.0f32 / 32768.0f32) * f32::from(x);
        }
        Self::encode_native(&mut self.celt, buf, out)
    }

    /// Encodes an `f32` frame as [`Encoder::encode`] does.
    ///
    /// Samples are nominally in `[-1.0, 1.0]`. The encoder keeps louder ones, but
    /// [`Decoder::decode`] clips them.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `pcm` contains a NaN.
    ///
    /// Upstream C: celt/celt_encoder.c:opus_custom_encode_float
    pub fn encode_float(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<usize> {
        // The encoder asserts that its spectrum holds no NaN.
        if pcm.iter().any(|x| x.is_nan()) {
            return Err(Error::BadArg);
        }
        Self::encode_native(&mut self.celt, pcm, out)
    }

    /// Encodes a 24-bit `i32` frame as [`Encoder::encode`] does.
    ///
    /// Upstream C: celt/celt_encoder.c:opus_custom_encode24
    pub fn encode24(&mut self, pcm: &[i32], out: &mut [u8]) -> Result<usize> {
        // The encoder rejects a longer frame with the same error.
        let buf = self.buf.get_mut(..pcm.len()).ok_or(Error::BadArg)?;
        for (y, &x) in buf.iter_mut().zip(pcm) {
            *y = (1.0f32 / 32768.0f32 / 256.0f32) * x as f32;
        }
        Self::encode_native(&mut self.celt, buf, out)
    }

    fn encode_native(celt: &mut celt::Encoder, pcm: &[f32], out: &mut [u8]) -> Result<usize> {
        let frame_size = frame_size(pcm.len(), celt.channels)? as usize;
        let max_bytes = i32::try_from(out.len()).unwrap_or(i32::MAX);
        celt.encode(
            pcm,
            frame_size,
            out,
            max_bytes,
            None,
            #[cfg(feature = "qext")]
            None,
        )
    }

    /// Sets the bitrate, clamped to 750 kb/s per channel (default [`Bitrate::Max`]).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Bitrate::Auto`] and rates of 500 b/s or less.
    pub fn set_bitrate(&mut self, bitrate: Bitrate) -> Result<()> {
        self.celt.set_bitrate(bitrate)
    }

    /// Sets the bitrate control mode, [`RateControl::Cbr`] by default.
    ///
    /// [`RateControl::Cbr`] keeps the constraint of the previous mode, and QEXT reads it in CBR.
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        match rate_control {
            RateControl::Cbr => self.celt.vbr = false,
            RateControl::Vbr => {
                self.celt.vbr = true;
                self.celt.constrained_vbr = false;
            }
            RateControl::ConstrainedVbr => {
                self.celt.vbr = true;
                self.celt.constrained_vbr = true;
            }
        }
    }

    /// Sets the complexity, 5 by default.
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.celt.complexity = complexity.get();
    }

    /// Sets the expected packet loss.
    pub fn set_packet_loss(&mut self, loss: PacketLoss) {
        self.celt.loss_rate = loss.get();
    }

    /// Sets the input bit depth.
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        self.celt.lsb_depth = depth.get();
    }

    /// Returns the input bit depth.
    #[must_use]
    pub fn lsb_depth(&self) -> LsbDepth {
        LsbDepth::saturating_from(i32::from(self.celt.lsb_depth))
    }

    /// Enables or disables QEXT.
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        self.celt.enable_qext = qext == Qext::Enabled;
    }

    /// Sets whether packets start with an Opus TOC byte.
    pub fn set_header(&mut self, header: Header) {
        self.celt.signalling = header == Header::Enabled;
    }

    /// Returns the range coder state after the last packet.
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.celt.rng
    }

    /// Clears the state carried between packets, keeping the settings.
    pub fn reset(&mut self) {
        self.celt.reset();
    }

    #[cfg(feature = "internals")]
    #[doc(hidden)]
    #[must_use]
    pub fn disable_inv(&self) -> bool {
        self.celt.disable_inv
    }
}

/// A CELT-only coder turning Opus Custom packets into PCM.
///
/// Upstream C: celt/celt_decoder.c:OpusCustomDecoder
#[derive(Clone, derive_more::Debug)]
pub struct Decoder {
    #[debug("{{ sample_rate: {}, channels: {} }}", celt.mode.fs, celt.channels)]
    celt: celt::Decoder,
    /// Scratch for decoded float samples.
    #[debug(skip)]
    buf: Vec<f32>,
}

impl Decoder {
    /// Creates a decoder for the static mode running at `rate`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] unless `rate` is 48 kHz, or 96 kHz with the `qext` feature.
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decoder_create
    pub fn new(rate: SampleRate, channels: Channels) -> Result<Self> {
        let mut celt = celt::Decoder::new(mode_rate(rate)? as u32, channels as usize)?;
        // A libopus with custom decoders has no SIMD kernel for stereo.
        if channels == Channels::Stereo {
            celt.deemphasis_arch = Arch::Scalar;
        }
        Ok(Self {
            celt,
            buf: vec![0.0; MAX_FRAME_SAMPLES],
        })
    }

    /// Decodes `packet` into the interleaved `i16` PCM `pcm` and returns the samples per channel.
    ///
    /// `pcm` holds a single frame of 2.5, 5, 10 or 20 ms. With [`Header::Enabled`] the TOC byte
    /// of a received packet sets the duration instead, and `pcm` may be longer. An empty `packet`
    /// conceals a lost frame.
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decode
    pub fn decode(&mut self, packet: &[u8], pcm: &mut [i16]) -> Result<usize> {
        let frame_size = frame_size(pcm.len(), self.celt.channels)?;
        // The decoder writes a single frame, whatever length `pcm` has.
        let len = pcm.len().min(MAX_FRAME_SAMPLES);
        let samples =
            Self::decode_native(&mut self.celt, packet, frame_size, &mut self.buf[..len])?;
        let out = &self.buf;
        // C converts each sample with `RES2INT16`, never the SIMD batch conversion.
        let n = samples * self.celt.channels;
        for (sample, &x) in pcm.iter_mut().zip(out).take(n) {
            *sample = float2int16(x);
        }
        Ok(samples)
    }

    /// Decodes into `f32` PCM as [`Decoder::decode`] does.
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decode_float
    pub fn decode_float(&mut self, packet: &[u8], pcm: &mut [f32]) -> Result<usize> {
        let frame_size = frame_size(pcm.len(), self.celt.channels)?;
        Self::decode_native(&mut self.celt, packet, frame_size, pcm)
    }

    /// Decodes into 24-bit `i32` PCM as [`Decoder::decode`] does.
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decode24
    pub fn decode24(&mut self, packet: &[u8], pcm: &mut [i32]) -> Result<usize> {
        let frame_size = frame_size(pcm.len(), self.celt.channels)?;
        // The decoder writes a single frame, whatever length `pcm` has.
        let len = pcm.len().min(MAX_FRAME_SAMPLES);
        let samples =
            Self::decode_native(&mut self.celt, packet, frame_size, &mut self.buf[..len])?;
        let out = &self.buf;
        let n = samples * self.celt.channels;
        for (sample, &x) in pcm.iter_mut().zip(out).take(n) {
            *sample = float2int24(x);
        }
        Ok(samples)
    }

    fn decode_native(
        celt: &mut celt::Decoder,
        packet: &[u8],
        frame_size: i32,
        pcm: &mut [f32],
    ) -> Result<usize> {
        let packet = if packet.is_empty() {
            None
        } else {
            Some(packet)
        };
        celt.decode(
            packet,
            pcm,
            frame_size as usize,
            None,
            OutputMode::Overwrite,
            #[cfg(feature = "deep-plc")]
            None,
            #[cfg(feature = "qext")]
            None,
        )
    }

    /// Sets whether packets start with an Opus TOC byte.
    pub fn set_header(&mut self, header: Header) {
        self.celt.signalling = header == Header::Enabled;
    }

    /// Returns the range coder state after the last packet.
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.celt.rng
    }

    /// Clears the state carried between packets, keeping the settings.
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decoder_ctl
    pub fn reset(&mut self) {
        self.celt.reset();
    }

    #[cfg(feature = "internals")]
    #[doc(hidden)]
    #[must_use]
    pub fn complexity(&self) -> i32 {
        i32::from(self.celt.complexity)
    }

    #[cfg(feature = "internals")]
    #[doc(hidden)]
    #[must_use]
    pub fn overlap(&self) -> usize {
        self.celt.overlap
    }

    #[cfg(feature = "internals")]
    #[doc(hidden)]
    #[must_use]
    pub fn downsample(&self) -> i32 {
        self.celt.downsample as i32
    }

    #[cfg(feature = "internals")]
    #[doc(hidden)]
    #[must_use]
    pub fn postfilter_period(&self) -> i32 {
        self.celt.postfilter_period as i32
    }

    #[cfg(feature = "internals")]
    #[doc(hidden)]
    #[must_use]
    pub fn disable_inv(&self) -> bool {
        self.celt.disable_inv
    }

    /// Returns the error flag and clears it.
    #[cfg(feature = "internals")]
    #[doc(hidden)]
    pub fn take_error(&mut self) -> bool {
        mem::take(&mut self.celt.error)
    }
}

/// Returns `rate` in Hz if a static mode runs at it.
fn mode_rate(rate: SampleRate) -> Result<i32> {
    let fs = i32::from(rate);
    if STATIC_MODE_LIST.iter().any(|mode| mode.fs == fs) {
        Ok(fs)
    } else {
        Err(Error::BadArg)
    }
}

/// Returns the samples per channel in `len` interleaved samples, rejecting a partial frame.
fn frame_size(len: usize, channels: usize) -> Result<i32> {
    if len == 0 || !len.is_multiple_of(channels) {
        return Err(Error::BadArg);
    }
    i32::try_from(len / channels).map_err(|_| Error::BadArg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::celt::decoder::deemphasis_stereo_scalar;

    #[test]
    fn new_rejects_a_rate_without_a_static_mode() {
        for rate in [
            SampleRate::Hz8000,
            SampleRate::Hz12000,
            SampleRate::Hz16000,
            SampleRate::Hz24000,
        ] {
            assert_eq!(
                Encoder::new(rate, Channels::Mono).err(),
                Some(Error::BadArg)
            );
            assert_eq!(
                Decoder::new(rate, Channels::Mono).err(),
                Some(Error::BadArg)
            );
        }
    }

    #[test]
    fn stereo_output_comes_from_the_scalar_deemphasis() {
        let pcm: Vec<f32> = (0..2 * 960)
            .map(|i| 0.5 * (0.05 * i as f32).sin())
            .collect();
        let mut packet = [0; 1275];
        let len = Encoder::new(SampleRate::Hz48000, Channels::Stereo)
            .and_then(|mut encoder| encoder.encode_float(&pcm, &mut packet))
            .expect("valid frame");
        let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo).expect("48 kHz");
        let mut mem = [0.0; 2];
        for packet in [&packet[..len], &[]] {
            let mut decoded = vec![0.0; pcm.len()];
            decoder
                .decode_float(packet, &mut decoded)
                .expect("valid packet");

            let celt = &decoder.celt;
            let end = celt.buffer_size();
            let (ch0, ch1) = celt.decode_mem.split_at(end + celt.overlap);
            let mut expected = vec![0.0; pcm.len()];
            deemphasis_stereo_scalar(
                &ch0[end - 960..end],
                &ch1[end - 960..end],
                &mut expected,
                celt.mode.preemph[0],
                &mut mem,
            );
            assert_eq!(decoded, expected, "packet of {} bytes", packet.len());
        }
    }

    #[test]
    fn encode_float_rejects_nan_and_keeps_its_state() {
        fn encode(encoder: &mut Encoder, pcm: &[f32]) -> Vec<u8> {
            let mut out = [0; 1275];
            let len = encoder.encode_float(pcm, &mut out).expect("valid frame");
            out[..len].to_vec()
        }

        for channels in [Channels::Mono, Channels::Stereo] {
            let frame_len = 960 * i32::from(channels) as usize;
            let pcm: Vec<f32> = (0..2 * frame_len)
                .map(|i| 0.5 * (0.05 * i as f32).sin())
                .collect();
            let (first, second) = pcm.split_at(frame_len);
            for position in [0, frame_len / 2, frame_len - 1] {
                let mut encoder = Encoder::new(SampleRate::Hz48000, channels).expect("48 kHz");
                let mut reference = encoder.clone();
                assert_eq!(encode(&mut encoder, first), encode(&mut reference, first));

                let mut damaged = second.to_vec();
                damaged[position] = f32::NAN;
                assert_eq!(
                    encoder.encode_float(&damaged, &mut [0; 1275]),
                    Err(Error::BadArg)
                );
                assert_eq!(encode(&mut encoder, second), encode(&mut reference, second));
                assert_eq!(encoder.final_range(), reference.final_range());
            }
        }
    }

    #[test]
    fn encode_float_accepts_infinite_and_huge_samples() {
        for channels in [Channels::Mono, Channels::Stereo] {
            for sample in [f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN, 1e30] {
                let mut encoder = Encoder::new(SampleRate::Hz48000, channels).expect("48 kHz");
                let mut pcm = vec![0.0; 960 * i32::from(channels) as usize];
                pcm[480] = sample;
                assert!(encoder.encode_float(&pcm, &mut [0; 1275]).is_ok());
            }
        }
    }

    #[test]
    fn decode_rejects_a_partial_frame() {
        let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo).expect("48 kHz");
        let mut pcm = [0i16; 2 * 120 + 1];
        assert_eq!(decoder.decode(&[], &mut pcm), Err(Error::BadArg));
    }
}
