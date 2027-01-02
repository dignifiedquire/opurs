//! Encodes and decodes Opus Custom packets, for programs with a peer that uses
//! Opus Custom.
//!
//! Opus Custom is an optional part of the Opus specification and reference
//! implementation which uses a distinct API from the regular API. Use of Opus
//! Custom is discouraged for all but very special applications where
//! interoperability is less important. **All other programs are better off with
//! [`crate::Encoder`].**
//!
//! In addition to the interoperability limitations the use of Opus Custom
//! disables a substantial chunk of the codec and generally lowers the quality
//! available at a given bitrate. It uses only CELT, the part of Opus for music and
//! low delay. This module lacks the modes for speech, FEC, DTX, a bandwidth that
//! follows the bitrate, and frames above 20 ms. For low delay,
//! [`RestrictedLowDelay`](crate::Application::RestrictedLowDelay) of the regular
//! API uses CELT too, and has the same delay of 2.5 ms besides the frame.
//!
//! The Opus Custom API is similar to the regular API. Both the encoder and decoder
//! must use the same sample rate and frame size so these parameters must either be
//! signaled out of band or fixed in a particular implementation. With
//! [`Header::Enabled`], each packet signals its frame size. [Settings of both
//! sides](#settings-of-both-sides) lists all parameters.
//!
//! Similar to regular Opus the custom modes support on the fly frame size
//! switching. Frames have 2.5, 5, 10 or 20 ms.
//!
//! # Example
//!
//! ```
//! use opurs::{
//!     Bitrate, Channels, Input, SampleRate,
//!     custom::{Decoder, Encoder, Header},
//! };
//!
//! let rate = SampleRate::Hz48000;
//! let mut encoder = Encoder::new(rate, Channels::Mono)?;
//! encoder.set_header(Header::Disabled);
//! encoder.set_bitrate(Bitrate::try_from(64_000)?)?;
//! let mut decoder = Decoder::new(rate, Channels::Mono)?;
//! decoder.set_header(Header::Disabled);
//!
//! // 100 ms of a tone in frames of 5 ms, coded in 40 bytes each.
//! let tone: Vec<i16> = (0..4800)
//!     .map(|i| ((i as f32 * 0.05).sin() * 8000.0) as i16)
//!     .collect();
//! let mut packet = [0u8; 1500];
//! let mut output = Vec::new();
//! for frame in tone.chunks(240) {
//!     let len = encoder.encode(frame, &mut packet)?;
//!     assert_eq!(len, 40);
//!     let mut pcm = [0i16; 240];
//!     decoder.decode(Input::Packet(&packet[..len]), &mut pcm)?;
//!     output.extend_from_slice(&pcm);
//! }
//!
//! // The output starts with `lookahead` extra samples.
//! let delay = decoder.lookahead();
//! assert!(
//!     tone[2400..4000]
//!         .iter()
//!         .zip(&output[2400 + delay..])
//!         .all(|(a, b)| a.abs_diff(*b) < 1000)
//! );
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! # Settings of both sides
//!
//! With [`Header::Enabled`], the default, each packet starts with the first
//! byte of an Opus packet. Any Opus decoder plays these packets,
//! [`crate::Decoder`] too. With [`Header::Disabled`], packets lack this byte,
//! and say nothing about their settings.
//!
//! Both sides have to agree on these points:
//!
//! | | With header | Without header |
//! |---|---|---|
//! | Sample rate | Yes | Yes |
//! | [`Encoder::set_header`] and [`Decoder::set_header`] | Yes | Yes |
//! | Frame duration, the length of `pcm` | No | Yes |
//! | [`Encoder::set_stream_channels`] | No | Yes |
//! | [`Encoder::set_end_band`] | No, always 21 | Yes |
//!
//! **Without a header, the decoder cannot detect a difference.** It returns
//! noise without an error.
//!
//! # Packets
//!
//! With the default settings, each packet fills the whole output buffer, up to
//! 1276 bytes. [`Encoder::set_bitrate`] or a shorter buffer sets the size. The
//! transport has to deliver the length of each packet.
//!
//! [`Input::Lost`] conceals a lost frame, and the length of `pcm` sets the
//! duration of that frame.
//!
//! # Limits
//!
//! The sample rate has to be 48 kHz, or 96 kHz with the feature `qext`. Peers
//! with other rates or other frame sizes, such as 256 samples, use modes that
//! this module does not support.

use alloc::{vec, vec::Vec};
use core::marker::PhantomData;
#[cfg(feature = "__internals")]
use core::mem;

#[cfg(feature = "qext")]
use crate::enums::Qext;
use crate::{
    arch::{Arch, select_arch},
    arithmetic::{Arithmetic, Float},
    celt,
    celt::{
        decoder::OutputMode,
        float_cast::{float2int16, float2int24},
        mode::STATIC_MODE_LIST,
    },
    enums::{
        Bitrate, Channels, Complexity, LsbDepth, PacketLoss, PhaseInversion, RateControl,
        SampleRate, bounded_u8, c_enum,
    },
    error::{Error, Result},
    opus::decoder::{Input, PacketPart},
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

bounded_u8!(
    /// The number of frequency bands that frames code, from 13 to 21.
    ///
    /// The audio ends at 4 kHz with 13 bands, 4.8 kHz with 14, 5.6 kHz with 15, 6.8 kHz with 16,
    /// 8 kHz with 17, 9.6 kHz with 18, 12 kHz with 19, 15.6 kHz with 20 and 20 kHz with 21.
    ///
    /// The lower limit comes from the encoder. It analyzes the first 13 bands of every stereo
    /// stream, and it needs at least three bands to distribute the bits of any stream.
    EndBand in custom,
    13..=21
);

c_enum! {
    /// Controls the use of interframe prediction.
    ///
    /// After a lost packet, a stream with less prediction recovers faster.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum InterframePrediction {
        /// Independent frames.
        ///
        /// They use neither the energies nor the pitch of earlier frames.
        Independent = 0,
        /// Short term interframe prediction allowed.
        ///
        /// Frames may predict their energies from the previous frame.
        ShortTerm = 1,
        /// Long term prediction allowed (default).
        ///
        /// Frames may also filter their input with the pitch of earlier audio.
        LongTerm = 2,
    }
}

/// Contains the state of an Opus Custom encoder.
///
/// One encoder state is needed for each stream. It is initialized once at the
/// beginning of the stream. Do **not** re-initialize the state for every frame.
///
/// Every packet holds a single frame. The page of [`custom`](crate::custom) has a
/// guide, and lists the settings that both sides have to share.
// Upstream C: celt/celt_encoder.c:OpusCustomEncoder
#[doc(alias = "OpusCustomEncoder")]
#[derive(Clone, derive_more::Debug)]
pub struct Encoder<A: Arithmetic = Float> {
    #[debug(skip)]
    arithmetic: PhantomData<A>,
    #[debug("{{ sample_rate: {}, channels: {} }}", celt.mode.fs, celt.channels)]
    celt: celt::Encoder,
    /// Scratch for samples converted to float.
    #[debug(skip)]
    buf: Vec<f32>,
}

impl Encoder {
    /// Creates a new encoder state.
    ///
    /// Each stream needs its own encoder state (can't be shared across simultaneous
    /// streams).
    ///
    /// - `rate`: Sampling rate of the input signal. It must be the same as used for the
    ///   decoder.
    /// - `channels`: Number of channels.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] unless `rate` is 48 kHz, or 96 kHz with the `qext`
    /// feature.
    // Upstream C: celt/celt_encoder.c:opus_custom_encoder_create
    #[doc(alias = "opus_custom_encoder_create")]
    #[doc(alias = "opus_custom_encoder_init")]
    pub fn new(rate: SampleRate, channels: Channels) -> Result<Self> {
        Self::with_arithmetic(Float, rate, channels)
    }
}

impl<A: Arithmetic> Encoder<A> {
    /// Creates an encoder state that computes with `arithmetic`.
    ///
    /// The other arguments and the errors are as for [`new`](Encoder::new).
    pub fn with_arithmetic(arithmetic: A, rate: SampleRate, channels: Channels) -> Result<Self> {
        let _ = arithmetic;
        let celt = celt::Encoder::new(mode_rate(rate)? as u32, channels as usize, select_arch())?;
        Ok(Self {
            arithmetic: PhantomData,
            celt,
            buf: vec![0.0; MAX_FRAME_SAMPLES],
        })
    }

    /// Encodes a frame of audio, and returns the number of bytes written to `out`.
    ///
    /// - `pcm`: PCM audio in signed 16-bit format, with interleaved samples. There must
    ///   be exactly the samples of a frame of 2.5, 5, 10 or 20 ms.
    /// - `out`: The compressed data is written here. Its length is the maximum number of
    ///   bytes to use for compressing the frame (can change from one frame to another).
    ///   With the default settings, the packet fills `out` up to 1276 bytes.
    ///
    /// It is **important** that the length returned be somehow transmitted to the
    /// decoder. Otherwise, no decoding is possible.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `pcm` has another length than described, if `out` has
    /// less than 2 bytes, and for an [`EndBand`] below 21 with [`Header::Enabled`].
    // Upstream C: celt/celt_encoder.c:opus_custom_encode
    #[doc(alias = "opus_custom_encode")]
    pub fn encode(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<usize> {
        A::custom_encode(self, pcm, out)
    }

    /// Encodes a frame of audio in float format, and returns the number of bytes written to `out`.
    ///
    /// `pcm` and `out` are as for [`encode`](Self::encode). The samples have a normal
    /// range of +/-1.0. Samples with a range beyond +/-1.0 are supported but will be
    /// clipped by decoders using the integer API and should only be used if it is known
    /// that the far end supports extended dynamic range.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] as [`encode`](Self::encode) does, and if `pcm` contains
    /// a NaN.
    // Upstream C: celt/celt_encoder.c:opus_custom_encode_float
    #[doc(alias = "opus_custom_encode_float")]
    pub fn encode_float(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<usize> {
        A::custom_encode_float(self, pcm, out)
    }

    /// Encodes a frame of audio in 24-bit format, and returns the number of bytes written to `out`.
    ///
    /// `pcm` represents (or slightly exceeds) 24-bit values. `pcm`, `out` and the errors
    /// are otherwise as for [`encode`](Self::encode).
    // Upstream C: celt/celt_encoder.c:opus_custom_encode24
    #[doc(alias = "opus_custom_encode24")]
    pub fn encode24(&mut self, pcm: &[i32], out: &mut [u8]) -> Result<usize> {
        A::custom_encode24(self, pcm, out)
    }

    /// Configures the bitrate in the encoder, [`Bitrate::Max`] by default.
    ///
    /// Rates above 500 and up to 750000 bits per second for each channel are meaningful.
    /// The value [`Bitrate::Max`] can be used to cause the codec to use as much rate as
    /// it can, which is useful for controlling the rate by adjusting the output buffer
    /// size.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Bitrate::Auto`] and rates of 500 b/s or less.
    #[doc(alias = "OPUS_SET_BITRATE")]
    pub fn set_bitrate(&mut self, bitrate: Bitrate) -> Result<()> {
        self.celt.set_bitrate(bitrate)
    }

    /// Enables or disables variable bitrate (VBR) and constrained VBR in the encoder.
    ///
    /// The default is [`RateControl::Cbr`].
    /// The configured bitrate may not be met exactly because frames must be an integer
    /// number of bytes in length. [`RateControl::Cbr`] keeps the constraint of the
    /// previous mode, and QEXT reads it in CBR.
    #[doc(alias = "OPUS_SET_VBR")]
    #[doc(alias = "OPUS_SET_VBR_CONSTRAINT")]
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

    /// Configures the encoder's computational complexity (default 5).
    ///
    /// The supported range is 0-10 inclusive with 10 representing the highest
    /// complexity.
    #[doc(alias = "OPUS_SET_COMPLEXITY")]
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.celt.complexity = complexity.get();
    }

    /// Configures the encoder's expected packet loss percentage (default 0).
    ///
    /// Higher values trigger progressively more loss resistant behavior in the
    /// encoder at the expense of quality at a given bitrate in the absence of packet
    /// loss, but greater quality under loss.
    #[doc(alias = "OPUS_SET_PACKET_LOSS_PERC")]
    pub fn set_packet_loss(&mut self, loss: PacketLoss) {
        self.celt.loss_rate = loss.get();
    }

    /// Configures the depth of signal being encoded, 24 bits by default.
    ///
    /// This is a hint which helps the encoder identify silence and near-silence. It
    /// represents the number of significant bits of linear intensity below which the
    /// signal contains ignorable quantization or other noise. For example, 14 would
    /// be an appropriate setting for G.711 u-law input, and 16 for 16-bit linear PCM
    /// input.
    #[doc(alias = "OPUS_SET_LSB_DEPTH")]
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        self.celt.lsb_depth = depth.get();
    }

    /// Returns the encoder's configured signal depth.
    #[doc(alias = "OPUS_GET_LSB_DEPTH")]
    #[must_use]
    pub fn lsb_depth(&self) -> LsbDepth {
        LsbDepth::saturating_from(i32::from(self.celt.lsb_depth))
    }

    /// Enables or disables the use of phase inversion for intensity stereo, enabled by default.
    ///
    /// Disabling it improves the quality of mono downmixes, but slightly reduces
    /// normal stereo quality.
    #[doc(alias = "OPUS_SET_PHASE_INVERSION_DISABLED")]
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.celt.disable_inv = phase_inversion == PhaseInversion::Disabled;
    }

    /// Returns the encoder's configured phase inversion status.
    #[doc(alias = "OPUS_GET_PHASE_INVERSION_DISABLED")]
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        if self.celt.disable_inv {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        }
    }

    /// Sets the bands that frames code, 21 by default.
    ///
    /// Fewer than 21 need [`Header::Disabled`], and encoding fails otherwise. The decoder needs
    /// the same setting.
    pub fn set_end_band(&mut self, end_band: EndBand) {
        self.celt.end = usize::from(end_band.get());
    }

    /// Returns the bands that frames code.
    #[must_use]
    pub fn end_band(&self) -> EndBand {
        EndBand::saturating_from(self.celt.end as i32)
    }

    /// Controls the use of interframe prediction, [`InterframePrediction::LongTerm`] by default.
    pub fn set_prediction(&mut self, prediction: InterframePrediction) {
        self.celt.disable_pf = prediction != InterframePrediction::LongTerm;
        self.celt.force_intra = prediction == InterframePrediction::Independent;
    }

    /// Returns the encoder's configured use of interframe prediction.
    #[must_use]
    pub fn prediction(&self) -> InterframePrediction {
        if self.celt.force_intra {
            InterframePrediction::Independent
        } else if self.celt.disable_pf {
            InterframePrediction::ShortTerm
        } else {
            InterframePrediction::LongTerm
        }
    }

    /// Sets the channels that packets code, those of the encoder by default.
    ///
    /// A stereo encoder codes the mean of its channels for [`Channels::Mono`]. Without a header,
    /// the decoder needs the same setting.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Channels::Stereo`] on a mono encoder.
    pub fn set_stream_channels(&mut self, channels: Channels) -> Result<()> {
        if channels as usize > self.celt.channels {
            return Err(Error::BadArg);
        }
        self.celt.stream_channels = channels as usize;
        Ok(())
    }

    /// Returns the channels that packets code.
    #[must_use]
    pub fn stream_channels(&self) -> Channels {
        to_channels(self.celt.stream_channels)
    }

    /// Sets whether packets start with an Opus TOC byte.
    pub fn set_header(&mut self, header: Header) {
        self.celt.signalling = header == Header::Enabled;
    }

    /// Returns the final state of the codec's entropy coder.
    ///
    /// This is used for testing purposes. The encoder and decoder state should be
    /// identical after coding a payload (assuming no data corruption or software
    /// bugs).
    #[doc(alias = "OPUS_GET_FINAL_RANGE")]
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.celt.rng
    }

    /// Resets the codec state to be equivalent to a freshly initialized state.
    ///
    /// This should be called when switching streams in order to prevent the back to
    /// back decoding from giving different results from one at a time decoding. The
    /// settings stay.
    #[doc(alias = "OPUS_RESET_STATE")]
    pub fn reset(&mut self) {
        self.celt.reset();
    }
}

impl Encoder {
    /// Enables or disables the quality extension (QEXT), off by default.
    ///
    /// **Warning: This will hurt audio quality unless operating at a very high
    /// bitrate.** [`Qext`] describes the bitrates and the compatibility.
    #[doc(alias = "OPUS_SET_QEXT")]
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        self.celt.enable_qext = qext == Qext::Enabled;
    }

    /// Returns the encoder's configured quality extension (QEXT).
    #[doc(alias = "OPUS_GET_QEXT")]
    #[cfg(feature = "qext")]
    #[must_use]
    pub fn qext(&self) -> Qext {
        if self.celt.enable_qext {
            Qext::Enabled
        } else {
            Qext::Disabled
        }
    }

    pub(crate) fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<usize> {
        // The encoder rejects a longer frame with the same error.
        let buf = self.buf.get_mut(..pcm.len()).ok_or(Error::BadArg)?;
        for (y, &x) in buf.iter_mut().zip(pcm) {
            *y = (1.0f32 / 32768.0f32) * f32::from(x);
        }
        Self::encode_native(&mut self.celt, buf, out)
    }

    pub(crate) fn encode_f32(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<usize> {
        // The encoder asserts that its spectrum holds no NaN.
        if pcm.iter().any(|x| x.is_nan()) {
            return Err(Error::BadArg);
        }
        Self::encode_native(&mut self.celt, pcm, out)
    }

    pub(crate) fn encode_i24(&mut self, pcm: &[i32], out: &mut [u8]) -> Result<usize> {
        // The encoder rejects a longer frame with the same error.
        let buf = self.buf.get_mut(..pcm.len()).ok_or(Error::BadArg)?;
        for (y, &x) in buf.iter_mut().zip(pcm) {
            *y = (1.0f32 / 32768.0f32 / 256.0f32) * x as f32;
        }
        Self::encode_native(&mut self.celt, buf, out)
    }

    fn encode_native(celt: &mut celt::Encoder, pcm: &[f32], out: &mut [u8]) -> Result<usize> {
        if celt.signalling && celt.end != celt.mode.nb_ebands {
            return Err(Error::BadArg);
        }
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
}

/// Contains the state of an Opus Custom decoder.
///
/// One decoder state is needed for each stream. It is initialized once at the
/// beginning of the stream. Do **not** re-initialize the state for every frame.
// Upstream C: celt/celt_decoder.c:OpusCustomDecoder
#[doc(alias = "OpusCustomDecoder")]
#[derive(Clone, derive_more::Debug)]
pub struct Decoder<A: Arithmetic = Float> {
    #[debug(skip)]
    arithmetic: PhantomData<A>,
    #[debug("{{ sample_rate: {}, channels: {} }}", celt.mode.fs, celt.channels)]
    celt: celt::Decoder,
    /// Scratch for decoded float samples.
    #[debug(skip)]
    buf: Vec<f32>,
}

impl Decoder {
    /// Creates a new decoder state.
    ///
    /// Each stream needs its own decoder state (can't be shared across simultaneous
    /// streams).
    ///
    /// - `rate`: Sampling rate of the output signal. It must be the same as used for the
    ///   encoder.
    /// - `channels`: Number of channels.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] unless `rate` is 48 kHz, or 96 kHz with the `qext`
    /// feature.
    // Upstream C: celt/celt_decoder.c:opus_custom_decoder_create
    #[doc(alias = "opus_custom_decoder_create")]
    #[doc(alias = "opus_custom_decoder_init")]
    pub fn new(rate: SampleRate, channels: Channels) -> Result<Self> {
        Self::with_arithmetic(Float, rate, channels)
    }
}

impl<A: Arithmetic> Decoder<A> {
    /// Creates a decoder state that computes with `arithmetic`.
    ///
    /// The other arguments and the errors are as for [`new`](Decoder::new).
    pub fn with_arithmetic(arithmetic: A, rate: SampleRate, channels: Channels) -> Result<Self> {
        let _ = arithmetic;
        let mut celt = celt::Decoder::new(mode_rate(rate)? as u32, channels as usize)?;
        // A libopus with custom decoders has no SIMD kernel for stereo.
        if channels == Channels::Stereo {
            celt.deemphasis_arch = Arch::Scalar;
        }
        Ok(Self {
            arithmetic: PhantomData,
            celt,
            buf: vec![0.0; MAX_FRAME_SAMPLES],
        })
    }

    /// Decodes an Opus Custom frame, and returns the number of decoded samples per channel.
    ///
    /// - `input`: Input payload. Use [`Input::Lost`] to indicate packet loss. Opus Custom
    ///   has no FEC, so [`Input::Fec`] conceals the loss as [`Input::Lost`] does.
    /// - `pcm`: Output signal (interleaved if 2 channels). Its length must be that of a
    ///   frame of 2.5, 5, 10 or 20 ms. With [`Header::Enabled`], the first byte of a
    ///   received packet sets the duration instead, and `pcm` may be longer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPacket`] if the packet is empty or its header is malformed,
    /// [`Error::BufferTooSmall`] if the frame does not fit in `pcm`, and
    /// [`Error::BadArg`] if `pcm` has another length than described or the frame has more
    /// than 1275 bytes.
    // Upstream C: celt/celt_decoder.c:opus_custom_decode
    #[doc(alias = "opus_custom_decode")]
    pub fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize> {
        A::custom_decode(self, input, pcm)
    }

    /// Decodes an Opus Custom frame with floating point output, and returns the number of decoded
    /// samples per channel.
    ///
    /// `input`, `pcm` and the errors are as for [`decode`](Self::decode).
    // Upstream C: celt/celt_decoder.c:opus_custom_decode_float
    #[doc(alias = "opus_custom_decode_float")]
    pub fn decode_float(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize> {
        A::custom_decode_float(self, input, pcm)
    }

    /// Decodes an Opus Custom frame with 24-bit output, and returns the number of decoded samples
    /// per channel.
    ///
    /// The samples represent (or slightly exceed) 24-bit values. `input`, `pcm` and the
    /// errors are as for [`decode`](Self::decode).
    // Upstream C: celt/celt_decoder.c:opus_custom_decode24
    #[doc(alias = "opus_custom_decode24")]
    pub fn decode24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize> {
        A::custom_decode24(self, input, pcm)
    }

    /// Sets whether packets start with an Opus TOC byte.
    pub fn set_header(&mut self, header: Header) {
        self.celt.signalling = header == Header::Enabled;
    }

    /// Enables or disables the use of phase inversion for intensity stereo.
    ///
    /// It is enabled by default for a stereo decoder, and disabled for a mono one.
    /// Disabling it improves the quality of mono downmixes, but slightly reduces normal
    /// stereo quality. Section 10 of
    /// [RFC 8251](https://www.rfc-editor.org/rfc/rfc8251) allows a decoder to disable
    /// it.
    #[doc(alias = "OPUS_SET_PHASE_INVERSION_DISABLED")]
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.celt.disable_inv = phase_inversion == PhaseInversion::Disabled;
    }

    /// Returns the decoder's configured phase inversion status.
    #[doc(alias = "OPUS_GET_PHASE_INVERSION_DISABLED")]
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        if self.celt.disable_inv {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        }
    }

    /// Sets the bands that packets without a header code, 21 by default.
    ///
    /// With [`Header::Enabled`], each packet sets them.
    pub fn set_end_band(&mut self, end_band: EndBand) {
        self.celt.end = usize::from(end_band.get());
    }

    /// Returns the bands that packets code.
    #[must_use]
    pub fn end_band(&self) -> EndBand {
        EndBand::saturating_from(self.celt.end as i32)
    }

    /// Sets the channels that packets without a header code, those of the decoder by default.
    ///
    /// The output keeps the channels of the decoder. With [`Header::Enabled`], each packet has its
    /// own channels, and this setting has no effect.
    pub fn set_stream_channels(&mut self, channels: Channels) {
        self.celt.stream_channels = channels as usize;
    }

    /// Returns the channels that packets without a header code.
    #[must_use]
    pub fn stream_channels(&self) -> Channels {
        to_channels(self.celt.stream_channels)
    }

    /// Returns the total samples of delay added by the entire codec.
    ///
    /// This number of samples can be skipped on from the start of the decoder's output
    /// to provide time aligned input and output. The samples are counted for each
    /// channel, at the sampling rate of the decoder.
    #[doc(alias = "OPUS_GET_LOOKAHEAD")]
    #[must_use]
    pub fn lookahead(&self) -> usize {
        self.celt.overlap / self.celt.downsample
    }

    /// Returns the pitch of the last decoded frame, if available.
    ///
    /// This can be used for any post-processing algorithm requiring the use of pitch,
    /// e.g. time stretching/shortening. If the pitch was not coded in the frame, then
    /// zero is returned.
    ///
    /// The result is the pitch period at 48 kHz.
    #[doc(alias = "OPUS_GET_PITCH")]
    #[must_use]
    pub fn pitch(&self) -> usize {
        self.celt.postfilter_period
    }

    /// Returns the final state of the codec's entropy coder.
    ///
    /// This is used for testing purposes. The encoder and decoder state should be
    /// identical after coding a payload (assuming no data corruption or software
    /// bugs).
    #[doc(alias = "OPUS_GET_FINAL_RANGE")]
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.celt.rng
    }

    /// Resets the codec state to be equivalent to a freshly initialized state.
    ///
    /// This should be called when switching streams in order to prevent the back to
    /// back decoding from giving different results from one at a time decoding. The
    /// settings stay.
    // Upstream C: celt/celt_decoder.c:opus_custom_decoder_ctl
    #[doc(alias = "OPUS_RESET_STATE")]
    pub fn reset(&mut self) {
        self.celt.reset();
    }

    #[cfg(feature = "__internals")]
    #[doc(hidden)]
    #[must_use]
    pub fn complexity(&self) -> i32 {
        i32::from(self.celt.complexity)
    }

    /// Returns the error flag and clears it.
    #[cfg(feature = "__internals")]
    #[doc(hidden)]
    pub fn take_error(&mut self) -> bool {
        mem::take(&mut self.celt.error)
    }
}

impl Decoder {
    pub(crate) fn decode_i16(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize> {
        let frame_size = frame_size(pcm.len(), self.celt.channels)?;
        // The decoder writes a single frame, whatever length `pcm` has.
        let len = pcm.len().min(MAX_FRAME_SAMPLES);
        let samples = Self::decode_native(&mut self.celt, input, frame_size, &mut self.buf[..len])?;
        let out = &self.buf;
        // C converts each sample with `RES2INT16`, never the SIMD batch conversion.
        let n = samples * self.celt.channels;
        for (sample, &x) in pcm.iter_mut().zip(out).take(n) {
            *sample = float2int16(x);
        }
        Ok(samples)
    }

    pub(crate) fn decode_f32(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize> {
        let frame_size = frame_size(pcm.len(), self.celt.channels)?;
        Self::decode_native(&mut self.celt, input, frame_size, pcm)
    }

    pub(crate) fn decode_i24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize> {
        let frame_size = frame_size(pcm.len(), self.celt.channels)?;
        // The decoder writes a single frame, whatever length `pcm` has.
        let len = pcm.len().min(MAX_FRAME_SAMPLES);
        let samples = Self::decode_native(&mut self.celt, input, frame_size, &mut self.buf[..len])?;
        let out = &self.buf;
        let n = samples * self.celt.channels;
        for (sample, &x) in pcm.iter_mut().zip(out).take(n) {
            *sample = float2int24(x);
        }
        Ok(samples)
    }

    fn decode_native(
        celt: &mut celt::Decoder,
        input: Input<'_>,
        frame_size: i32,
        pcm: &mut [f32],
    ) -> Result<usize> {
        let packet = match input.into_parts()? {
            ([], _) | (_, PacketPart::Fec) => None,
            (data, PacketPart::Audio) => Some(data),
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

/// Returns the [`Channels`] of a stream with `count` channels.
fn to_channels(count: usize) -> Channels {
    if count == 1 {
        Channels::Mono
    } else {
        Channels::Stereo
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
        for input in [Input::Packet(&packet[..len]), Input::Lost] {
            let mut decoded = vec![0.0; pcm.len()];
            decoder
                .decode_float(input, &mut decoded)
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
    fn mono_encoder_rejects_stereo_packets() {
        let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono).expect("48 kHz");
        assert_eq!(
            encoder.set_stream_channels(Channels::Stereo),
            Err(Error::BadArg)
        );
        assert_eq!(encoder.stream_channels(), Channels::Mono);
    }

    #[test]
    fn packets_with_a_header_decode_as_opus_packets() {
        let rate = SampleRate::Hz48000;
        for (frame, bitrate, bytes) in [(960, None, 1276), (240, Some(64_000), 40)] {
            let mut encoder = Encoder::new(rate, Channels::Mono).unwrap();
            if let Some(bitrate) = bitrate {
                encoder
                    .set_bitrate(Bitrate::try_from(bitrate).unwrap())
                    .unwrap();
            }
            let mut decoder = Decoder::new(rate, Channels::Mono).unwrap();
            let mut opus = crate::Decoder::new(rate, Channels::Mono).unwrap();
            let pcm: Vec<i16> = (0..10 * frame).map(|i| 50 * (i % 320) as i16).collect();
            for pcm in pcm.chunks(frame) {
                let mut packet = [0; 4000];
                assert_eq!(encoder.encode(pcm, &mut packet), Ok(bytes));
                let (mut out, mut opus_out) = (vec![0.0; frame], vec![0.0; frame]);
                let input = Input::Packet(&packet[..bytes]);
                decoder.decode_float(input, &mut out).unwrap();
                opus.decode_float(input, &mut opus_out).unwrap();
                assert_eq!(out, opus_out);
            }
        }
    }

    #[test]
    fn decoder_accepts_wrong_settings_without_a_header() {
        let rate = SampleRate::Hz48000;
        let mut encoder = Encoder::new(rate, Channels::Mono).unwrap();
        encoder.set_header(Header::Disabled);
        encoder.set_end_band(EndBand(17));
        let mut decoder = Decoder::new(rate, Channels::Mono).unwrap();
        decoder.set_header(Header::Disabled);
        decoder.set_end_band(EndBand(17));
        let mut other_band = decoder.clone();
        other_band.set_end_band(EndBand(21));
        let mut other_channels = decoder.clone();
        other_channels.set_stream_channels(Channels::Stereo);
        let mut other_frame = decoder.clone();

        let pcm: Vec<i16> = (0..960).map(|i| 50 * (i % 320)).collect();
        let mut packet = [0; 160];
        encoder.encode(&pcm, &mut packet).unwrap();
        let input = Input::Packet(&packet);
        let mut expected = [0; 960];
        decoder.decode(input, &mut expected).unwrap();
        for mut decoder in [other_band, other_channels] {
            let mut out = [0; 960];
            assert_eq!(decoder.decode(input, &mut out), Ok(960));
            assert_ne!(out, expected);
        }
        let mut out = [0; 480];
        assert_eq!(other_frame.decode(input, &mut out), Ok(480));
        assert_ne!(out, expected[..480]);
    }

    #[test]
    fn header_needs_all_bands() {
        let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono).expect("48 kHz");
        let mut out = [0; 100];
        encoder.set_end_band(EndBand(20));
        assert_eq!(encoder.encode(&[0; 960], &mut out), Err(Error::BadArg));
        encoder.set_header(Header::Disabled);
        assert_eq!(encoder.encode(&[0; 960], &mut out), Ok(100));
        encoder.set_header(Header::Enabled);
        encoder.set_end_band(EndBand(21));
        assert_eq!(encoder.encode(&[0; 960], &mut out), Ok(100));
    }

    #[test]
    fn packets_without_a_header_decode_with_the_settings_of_the_encoder() {
        let pcm: Vec<i16> = (0..2 * 960).map(|i| (i * i % 8191 - 4096) as i16).collect();
        for end_band in (13..=21).map(EndBand) {
            for channels in [Channels::Mono, Channels::Stereo] {
                let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo).unwrap();
                encoder.set_header(Header::Disabled);
                encoder.set_end_band(end_band);
                encoder.set_stream_channels(channels).unwrap();
                let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Mono).unwrap();
                decoder.set_header(Header::Disabled);
                decoder.set_end_band(end_band);
                decoder.set_stream_channels(channels);
                for _ in 0..3 {
                    let mut packet = [0; 200];
                    let len = encoder.encode(&pcm, &mut packet).unwrap();
                    decoder
                        .decode(Input::Packet(&packet[..len]), &mut [0; 960])
                        .unwrap();
                    assert_eq!(decoder.final_range(), encoder.final_range());
                    encoder.reset();
                    decoder.reset();
                }
                assert_eq!(
                    (encoder.end_band(), decoder.end_band()),
                    (end_band, end_band)
                );
                assert_eq!(encoder.stream_channels(), channels);
                assert_eq!(decoder.stream_channels(), channels);
            }
        }
    }

    #[test]
    fn prediction_survives_a_reset() {
        let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono).expect("48 kHz");
        assert_eq!(encoder.prediction(), InterframePrediction::LongTerm);
        for prediction in [
            InterframePrediction::Independent,
            InterframePrediction::ShortTerm,
            InterframePrediction::LongTerm,
        ] {
            encoder.set_prediction(prediction);
            encoder.reset();
            assert_eq!(encoder.prediction(), prediction);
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
        assert_eq!(decoder.decode(Input::Lost, &mut pcm), Err(Error::BadArg));
    }

    #[test]
    fn decode_rejects_an_empty_packet_and_conceals_a_lost_one() {
        let (rate, channels) = (SampleRate::Hz48000, Channels::Mono);
        let pcm: Vec<i16> = (0..960).map(|i| 50 * (i % 320)).collect();
        let mut packet = [0; 160];
        let len = Encoder::new(rate, channels)
            .and_then(|mut encoder| encoder.encode(&pcm, &mut packet))
            .expect("valid frame");
        let packet = &packet[..len];
        let mut decoder = Decoder::new(rate, channels).expect("48 kHz");
        decoder
            .decode(Input::Packet(packet), &mut [0; 960])
            .expect("valid packet");
        let mut without_error = decoder.clone();

        for input in [Input::Packet(&[]), Input::Fec(&[])] {
            let result = decoder.decode(input, &mut [0; 960]);
            assert_eq!(result, Err(Error::InvalidPacket));
        }

        let (mut lost, mut fec) = ([0; 960], [0; 960]);
        assert_eq!(without_error.decode(Input::Lost, &mut lost), Ok(960));
        assert_eq!(decoder.decode(Input::Fec(packet), &mut fec), Ok(960));
        assert_ne!(lost, [0; 960]);
        assert_eq!(fec, lost);
    }
}
