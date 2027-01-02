//! Opus decoder.
// Upstream C: `src/opus_decoder.c`

use alloc::{boxed::Box, vec::Vec};
use core::{marker::PhantomData, mem};

use bytemuck::zeroed_box;

#[cfg(feature = "dred")]
use crate::celt::float_cast::float2int16;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_EXTENSION_ID;
#[cfg(feature = "dred")]
use crate::dnn::dred::decoder::{Dred, DredStage};
#[cfg(feature = "osce")]
use crate::dnn::osce::{Enhancement, OsceMethod, OsceMode};
#[cfg(feature = "deep-plc")]
use crate::dnn::plc::PlcState;
#[cfg(any(feature = "deep-plc", feature = "osce"))]
use crate::dnn::weights::{WeightArray, parse_weights};
#[cfg(feature = "osce")]
use crate::enums::OsceBwe;
#[cfg(feature = "qext")]
use crate::opus::extensions::ExtensionIterator;
use crate::{
    arch::select_arch,
    arithmetic::{Arithmetic, Float},
    celt,
    celt::{
        decoder::OutputMode,
        float_cast::{float2int16_slice, float2int24},
        math::exp2,
        range_coder::RangeCoder,
    },
    enums::{Bandwidth, Channels, Complexity, Extensions, Mode, PhaseInversion, SampleRate},
    error::Error,
    opus::{
        fades::smooth_fade,
        packet::{Framing, Toc, count_samples, parse_frames},
        soft_clip::soft_clip,
    },
    silk,
    silk::decoder::{DecodeMode, DecoderControl, FramePosition},
};

/// The input of a decode call.
///
/// A decoder needs an input for every packet of the stream, also for the lost
/// ones. The page of [`Decoder`] describes the choice after a loss.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Input<'a> {
    /// A received packet of compressed audio data.
    ///
    /// The slice needs the exact number of bytes contained in the packet, because
    /// the last frame ends with the slice. An empty slice is malformed, because a
    /// packet has at least one byte.
    Packet(&'a [u8]),
    /// A lost packet, replaced with loss concealment for the duration of the output.
    Lost,
    /// A lost packet, decoded from in-band forward error correction data of the packet after it.
    ///
    /// If no such data is available, the frame is decoded as if it were lost. The
    /// packet holding the data still needs its own call, as [`Input::Packet`].
    Fec(&'a [u8]),
}

impl<'a> Input<'a> {
    /// Returns the packet bytes, empty for a loss, and the part of the packet to decode.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidPacket`] if the input is a packet without bytes.
    pub(crate) fn into_parts(self) -> Result<(&'a [u8], PacketPart), Error> {
        match self {
            Input::Packet([]) | Input::Fec([]) => Err(Error::InvalidPacket),
            Input::Packet(data) => Ok((data, PacketPart::Audio)),
            Input::Lost => Ok((&[], PacketPart::Audio)),
            Input::Fec(data) => Ok((data, PacketPart::Fec)),
        }
    }
}

/// The part of a packet a decode reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PacketPart {
    /// The packet's own frames.
    Audio,
    /// The in-band FEC data for the frame before the packet.
    Fec,
}

/// The clipping a decode applies to its float output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Clip {
    /// The output is left as decoded.
    None,
    /// The output passes through the soft clipper.
    Soft,
}

#[derive(Clone, derive_more::Debug)]
#[repr(C)]
/// Contains the complete state of an Opus decoder.
///
/// It can be freely copied.
///
/// The decoding process starts with creating a decoder state with
/// [`Decoder::new`]. To decode a frame, [`Decoder::decode`] or
/// [`Decoder::decode_float`] must be called with a packet of compressed audio
/// data:
///
/// ```
/// use opurs::{Application, Channels, Decoder, Encoder, Input, SampleRate};
///
/// let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)?;
/// let mut packet = [0u8; 4000];
/// let len = encoder.encode(&[0i16; 2 * 960], &mut packet)?;
///
/// let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo)?;
/// let mut decoded = [0i16; 2 * 5760];
/// let samples = decoder.decode(Input::Packet(&packet[..len]), &mut decoded)?;
/// assert_eq!(samples, 960);
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// where
///
/// - `packet` is the byte array containing the compressed data.
/// - `len` is the exact number of bytes contained in the packet.
/// - `decoded` is the decoded audio data in `i16` (or `f32` for
///   [`Decoder::decode_float`]).
/// - 5760 is the max duration of the frame in samples (per channel) that can fit
///   into the `decoded` array.
///
/// [`Decoder::decode`] and [`Decoder::decode_float`] return the number of samples
/// (per channel) decoded from the packet. An error can occur if the packet is
/// corrupted or if the audio buffer is too small to hold the decoded audio.
/// [`Decoder::decode24`] writes 24-bit samples in the same way.
///
/// Opus is a stateful codec with overlapping blocks and as a result Opus packets
/// are not coded independently of each other. Packets must be passed into the
/// decoder serially and in the correct order for a correct decode. Lost packets
/// can be replaced with loss concealment by calling the decoder with
/// [`Input::Lost`] for the missing packet.
///
/// Separate streams must be decoded with separate decoder states and can be
/// decoded in parallel. After [`Decoder::reset`], a decoder can take another
/// stream.
///
/// # Duration of packets
///
/// The encoder can change the duration of its packets at any time. Output for
/// 120 ms has room for each of them:
///
/// | Sample rate in kHz | 8 | 12 | 16 | 24 | 48 |
/// |---|---|---|---|---|---|
/// | Samples per channel in 120 ms | 960 | 1440 | 1920 | 2880 | 5760 |
///
/// With shorter output, a longer packet returns
/// [`Error::BufferTooSmall`], and the call can be
/// repeated with more room. [`Packet::samples`](crate::packet::Packet::samples)
/// returns the size before the call.
///
/// # Lost packets
///
/// Each lost packet needs a call too, or the audio after it comes too early. The
/// call fills its whole output. This needs to be exactly the duration of audio
/// that is missing, otherwise the decoder will not be in the optimal state to
/// decode the next incoming packet. [`Decoder::last_packet_duration`] is a good
/// estimate, because most streams keep their packet duration. It is 0 before the
/// first packet, so a loss at the start of a stream needs another estimate.
///
/// ```
/// # use opurs::{Application, Channels, Decoder, Encoder, Input, SampleRate};
/// # let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)?;
/// # let mut packet = [0u8; 4000];
/// # let len = encoder.encode(&[0i16; 2 * 960], &mut packet)?;
/// # let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo)?;
/// # let mut decoded = [0i16; 2 * 5760];
/// # decoder.decode(Input::Packet(&packet[..len]), &mut decoded)?;
/// let missing = 2 * decoder.last_packet_duration();
/// let samples = decoder.decode(Input::Lost, &mut decoded[..missing])?;
/// assert_eq!(samples, 960);
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// - [`Input::Lost`] continues the sound before the loss. Its level falls for up
///   to half a second, down to the background noise of the recording. This noise
///   goes on without an end, and after music it stays clearly audible. A program
///   that wants silence after a long loss has to mute the output itself.
/// - [`Input::Fec`] takes the packet after the lost one, and requests that any
///   in-band forward error correction data be decoded. The same packet then
///   follows as [`Input::Packet`].
/// - `Decoder::decode_dred` (feature `dred`) restores up to a second of speech
///   from the packet after the loss.
///
/// FEC covers only the packet directly before, and only the last frame of a
/// packet with several. After several lost packets, the earlier ones need
/// [`Input::Lost`] or DRED.
///
/// Packets left out by [`Dtx::Enabled`](crate::Dtx::Enabled) are filled with
/// [`Input::Lost`] in the same way.
///
/// # Settings
///
/// | Setting | Default |
/// |---|---|
/// | [Gain](Decoder::set_gain) | 0 dB |
/// | [Complexity](Decoder::set_complexity) | 0, without neural enhancements |
/// | [Phase inversion](Decoder::set_phase_inversion) | On for stereo output, off for mono |
/// | [Packet extensions](Decoder::set_extensions) | On |
/// | Bandwidth extension (feature `osce`) | Off |
///
/// Other functions tell about the last packet. Some usage examples:
///
/// ```
/// # use opurs::{Application, Channels, Decoder, Encoder, Input, SampleRate, packet::Packet};
/// # let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)?;
/// # let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Mono)?;
/// # let mut packet = [0u8; 4000];
/// # let input: Vec<f32> = (0..960).map(|i| (i % 240) as f32 / 480.0 - 0.25).collect();
/// # let mut len = 0;
/// # for _ in 0..2 {
/// #     len = encoder.encode_float(&input, &mut packet)?;
/// #     decoder.decode_float(Input::Packet(&packet[..len]), &mut [0.0; 960])?;
/// # }
/// // The packet holds a tone of 200 Hz, with a period of 240 samples.
/// assert_eq!(decoder.pitch(), 240);
///
/// assert_eq!(decoder.bandwidth(), Some(Packet::parse(&packet[..len])?.bandwidth()));
/// assert_eq!(decoder.final_range(), encoder.final_range());
///
/// encoder.reset();
/// decoder.reset();
/// assert_eq!(decoder.last_packet_duration(), 0);
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// # Starting and seeking
///
/// The codec delays the audio, so the output starts with
/// [`Encoder::lookahead`](crate::Encoder::lookahead) samples per channel from
/// before the recording. A player drops them. They count at the sample rate of
/// the encoder, so a decoder at another rate has to convert the number.
///
/// After a jump in a recording, the first packets can sound wrong, because the
/// decoder lacks the ones before them. RFC 7845 recommends starting 80 ms
/// before the target, and dropping the audio up to it.
// Upstream C: include/opus.h:OpusDecoder
#[doc(alias = "OpusDecoder")]
pub struct Decoder<A: Arithmetic = Float> {
    #[debug(skip)]
    arithmetic: PhantomData<A>,
    #[debug(skip)]
    pub(crate) celt_dec: celt::Decoder,
    #[debug(skip)]
    pub(crate) silk_dec: Box<silk::Decoder>,
    pub(crate) channels: Channels,
    pub(crate) fs: SampleRate,
    #[debug(skip)]
    pub(crate) dec_control: DecoderControl,
    pub(crate) decode_gain: i32,
    pub(crate) complexity: Complexity,
    #[cfg(feature = "deep-plc")]
    #[debug(skip)]
    pub(crate) lpcnet: PlcState,
    #[cfg(feature = "osce")]
    #[debug(skip)]
    pub(crate) osce: Enhancement,
    pub(crate) stream_channels: Channels,
    pub(crate) bandwidth: Option<Bandwidth>,
    pub(crate) mode: Option<Mode>,
    pub(crate) prev_mode: Option<Mode>,
    pub(crate) frame_size: usize,
    pub(crate) prev_redundancy: bool,
    pub(crate) last_packet_duration: usize,
    #[debug(skip)]
    pub(crate) softclip_mem: [f32; 2],
    pub(crate) range_final: u32,
    pub(crate) ignore_extensions: bool,
    /// The float output of the integer decode calls.
    #[debug(skip)]
    pcm_out: Vec<f32>,
}

impl Decoder {
    /// Creates a decoder state.
    ///
    /// - `sample_rate`: Sample rate to decode at. This must be one of 8, 12, 16, 24 or
    ///   48 kHz, and with the feature `qext` also 96 kHz.
    /// - `channels`: Number of channels (1 or 2) to decode.
    ///
    /// Internally Opus stores data at up to 48 kHz, so that should be the default value
    /// for `sample_rate`. However, the decoder can efficiently decode to buffers at 8,
    /// 12, 16, and 24 kHz so if for some reason the caller cannot use data at the full
    /// sample rate, or knows the compressed data doesn't use the full frequency range,
    /// it can request decoding at a reduced rate. Likewise, the decoder is capable of
    /// filling in either mono or interleaved stereo buffers, at the caller's request.
    ///
    /// Both arguments can differ from those of the encoder. A mono decoder mixes the
    /// channels of stereo packets, and a stereo decoder plays mono packets on both
    /// channels.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InternalError`] if a model of the feature
    /// `builtin-weights` does not load. Every combination of arguments is valid.
    // Upstream C: src/opus_decoder.c:opus_decoder_init
    #[doc(alias = "opus_decoder_create")]
    #[doc(alias = "opus_decoder_init")]
    pub fn new(sample_rate: SampleRate, channels: Channels) -> Result<Self, Error> {
        Self::with_arithmetic(Float, sample_rate, channels)
    }
}

impl<A: Arithmetic> Decoder<A> {
    /// Creates a decoder state that computes with `arithmetic`.
    ///
    /// The other arguments and the errors are as for [`new`](Decoder::new).
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        channels: Channels,
    ) -> Result<Self, Error> {
        let _ = arithmetic;
        let fs = sample_rate as u32;

        let mut silk_dec: Box<silk::Decoder> = zeroed_box();
        silk_dec.reset();
        let mut st = Self {
            arithmetic: PhantomData,
            celt_dec: celt::Decoder::new(fs, channels as usize)?,
            silk_dec,
            channels,
            fs: sample_rate,
            dec_control: DecoderControl {
                n_channels_api: channels as usize,
                n_channels_internal: 0,
                api_sample_rate: fs,
                internal_sample_rate: 0,
                payload_size_ms: 0,
                prev_pitch_lag: 0,
                enable_deep_plc: false,
                #[cfg(feature = "osce")]
                osce_method: OsceMethod::None,
                #[cfg(feature = "osce")]
                enable_osce_bwe: false,
                #[cfg(feature = "osce")]
                osce_extended_mode: None,
                #[cfg(feature = "osce")]
                prev_osce_extended_mode: None,
            },
            decode_gain: 0,
            complexity: Complexity::saturating_from(0),
            #[cfg(feature = "deep-plc")]
            lpcnet: PlcState::new(),
            #[cfg(feature = "osce")]
            osce: Enhancement::default(),
            stream_channels: channels,
            bandwidth: None,
            mode: None,
            prev_mode: None,
            frame_size: sample_rate as usize / 400,
            prev_redundancy: false,
            last_packet_duration: 0,
            softclip_mem: [0.0; 2],
            range_final: 0,
            ignore_extensions: false,
            // C keeps this buffer on the stack.
            pcm_out: Vec::new(),
        };

        st.celt_dec.signalling = false;
        st.celt_dec.arch = select_arch();
        // Upstream's init loads the built-in OSCE models in `silk_InitDecoder` and the PLC,
        // FARGAN and PitchDNN models in `lpcnet_plc_init`.
        #[cfg(all(
            feature = "builtin-weights",
            any(feature = "deep-plc", feature = "osce")
        ))]
        st.load_builtin_models()?;

        Ok(st)
    }

    #[cfg(all(
        feature = "builtin-weights",
        any(feature = "deep-plc", feature = "osce")
    ))]
    fn load_builtin_models(&mut self) -> Result<(), Error> {
        #[cfg(feature = "deep-plc")]
        if !self.lpcnet.load_builtin() {
            return Err(Error::InternalError);
        }
        #[cfg(feature = "osce")]
        if !self.osce.model.load_builtin() {
            return Err(Error::InternalError);
        }
        Ok(())
    }

    /// Returns the number of channels the decoder was initialized with.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn channels(&self) -> Channels {
        self.channels
    }

    /// Decodes an Opus packet, and returns the number of decoded samples per channel.
    ///
    /// - `input`: Input payload. Use [`Input::Lost`] to indicate packet loss.
    ///   [`Input::Fec`] requests that any in-band forward error correction data be
    ///   decoded. If no such data is available, the frame is decoded as if it were
    ///   lost.
    /// - `pcm`: Output signal (interleaved if 2 channels). This must contain room for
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
    /// Loud audio is clipped as by [`SoftClip`](crate::packet::SoftClip).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPacket`] if the packet is empty or otherwise
    /// malformed, [`Error::BufferTooSmall`] if it does not fit in `pcm`, and
    /// [`Error::BadArg`] if `pcm` has another length than described. The decoder can
    /// then go on, and conceal a malformed packet with [`Input::Lost`].
    // Upstream C: src/opus_decoder.c:opus_decode
    #[doc(alias = "opus_decode")]
    pub fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize, Error> {
        A::decode(self, input, pcm)
    }

    /// Decodes an Opus packet with floating point output, and returns the number of decoded samples
    /// per channel.
    ///
    /// `input`, `pcm` and the errors are as for [`decode`](Self::decode). The samples
    /// have a normal range of +/-1.0. Louder ones are not clipped, and
    /// [`SoftClip`](crate::packet::SoftClip) limits them.
    // Upstream C: src/opus_decoder.c:opus_decode_float
    #[doc(alias = "opus_decode_float")]
    pub fn decode_float(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize, Error> {
        A::decode_float(self, input, pcm)
    }

    /// Decodes an Opus packet with 24-bit output, and returns the number of decoded samples per
    /// channel.
    ///
    /// The samples represent (or slightly exceed) 24-bit values. They are limited to
    /// twice full scale, -16777216 to 16777216. `input`, `pcm` and the errors are as
    /// for [`decode`](Self::decode).
    // Upstream C: src/opus_decoder.c:opus_decode24
    #[doc(alias = "opus_decode24")]
    pub fn decode24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize, Error> {
        A::decode24(self, input, pcm)
    }

    /// Configures decoder gain adjustment.
    ///
    /// Scales the decoded output by a factor specified in Q8 dB units. The default is
    /// zero indicating no adjustment. This setting survives decoder reset.
    ///
    /// The factor is `pow(10, gain / (20.0 * 256))`. A `gain` of 256 raises the output
    /// by 1 dB, and the range is -128 to 128 dB. The output gain in the header of an
    /// Ogg Opus file has the same unit, and can be passed on. The gain comes before
    /// the clipping of [`decode`](Self::decode).
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_SET_GAIN")]
    pub fn set_gain(&mut self, gain: i16) {
        self.decode_gain = i32::from(gain);
    }

    /// Returns the decoder's configured gain adjustment, in Q8 dB units.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_GET_GAIN")]
    #[must_use]
    pub fn gain(&self) -> i16 {
        // `set_gain` is the only writer, so the gain fits `i16`.
        self.decode_gain as i16
    }

    /// Returns the decoder's last bandpass, or `None` before the first packet.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_GET_BANDWIDTH")]
    #[must_use]
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        self.bandwidth
    }

    /// Returns the sampling rate the decoder was initialized with.
    ///
    /// This simply returns the `sample_rate` value passed to [`Decoder::new`].
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_GET_SAMPLE_RATE")]
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.fs
    }

    /// Returns the final state of the codec's entropy coder.
    ///
    /// This is used for testing purposes. The encoder and decoder state should be
    /// identical after coding a payload (assuming no data corruption or software
    /// bugs). [`Encoder::final_range`](crate::Encoder::final_range) returns the state
    /// of the encoder.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_GET_FINAL_RANGE")]
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.range_final
    }

    /// Returns the pitch of the last decoded frame, if available.
    ///
    /// This can be used for any post-processing algorithm requiring the use of pitch,
    /// e.g. time stretching/shortening. If the last frame was not voiced, or if the
    /// pitch was not coded in the frame, then zero is returned.
    ///
    /// The result is the pitch period at 48 kHz.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_GET_PITCH")]
    #[must_use]
    pub fn pitch(&self) -> usize {
        if self.prev_mode == Some(Mode::CeltOnly) {
            self.celt_dec.postfilter_period
        } else {
            self.dec_control.prev_pitch_lag
        }
    }

    /// Returns the duration (in samples) of the last packet successfully decoded or concealed.
    ///
    /// The samples are counted for each channel, at the current sampling rate. The
    /// duration is 0 before the first packet. It tells how long the output for a lost
    /// packet should be.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_GET_LAST_PACKET_DURATION")]
    #[must_use]
    pub fn last_packet_duration(&self) -> usize {
        self.last_packet_duration
    }

    /// Enables or disables the use of phase inversion for intensity stereo.
    ///
    /// It is enabled by default for a stereo decoder, and disabled for a mono one.
    /// Disabling it improves the quality of mono downmixes, but slightly reduces normal
    /// stereo quality. Section 10 of
    /// [RFC 8251](https://www.rfc-editor.org/rfc/rfc8251) allows a decoder to disable
    /// it.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_SET_PHASE_INVERSION_DISABLED")]
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.celt_dec.disable_inv = phase_inversion == PhaseInversion::Disabled;
    }

    /// Returns the decoder's configured phase inversion status.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_GET_PHASE_INVERSION_DISABLED")]
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        if self.celt_dec.disable_inv {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        }
    }

    /// Configures the decoder's computational complexity (default 0).
    ///
    /// The supported range is 0-10 inclusive with 10 representing the highest
    /// complexity. Each value adds to the ones below it, and costs CPU time:
    ///
    /// | From | Feature | Adds |
    /// |---|---|---|
    /// | 4 | `osce` | Allows the bandwidth extension of `Decoder::set_osce_bwe` |
    /// | 5 | `deep-plc` | Conceals lost speech with a neural network |
    /// | 6 | `osce` | Enhances decoded speech with LACE |
    /// | 7 | `osce` | Replaces LACE with the stronger NoLACE |
    ///
    /// LACE and NoLACE work on packets of the two speech modes,
    /// [`Mode::SilkOnly`] and [`Mode::Hybrid`], with frames of at least 20 ms and
    /// a bandwidth of at least 8 kHz. The models have to be loaded too, by the
    /// feature `builtin-weights` or by `Decoder::set_dnn_blob`. Without these
    /// features, the setting has no effect.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_SET_COMPLEXITY")]
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.complexity = complexity;
        self.celt_dec.complexity = complexity.get();
    }

    /// Returns the decoder's complexity configuration.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_GET_COMPLEXITY")]
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        self.complexity
    }

    /// Sets whether the decoder reads or ignores the extensions found in the padding area.
    ///
    /// [`Extensions`] describes the two settings.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_SET_IGNORE_EXTENSIONS")]
    pub fn set_extensions(&mut self, extensions: Extensions) {
        self.ignore_extensions = extensions == Extensions::Disabled;
    }

    /// Returns whether the decoder is ignoring extensions.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_GET_IGNORE_EXTENSIONS")]
    #[must_use]
    pub fn extensions(&self) -> Extensions {
        if self.ignore_extensions {
            Extensions::Disabled
        } else {
            Extensions::Enabled
        }
    }

    /// Resets the codec state to be equivalent to a freshly initialized state.
    ///
    /// This should be called when switching streams in order to prevent the back to
    /// back decoding from giving different results from one at a time decoding. The
    /// settings stay.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_RESET_STATE")]
    pub fn reset(&mut self) {
        self.celt_dec.reset();
        self.silk_dec.reset();
        #[cfg(feature = "deep-plc")]
        self.lpcnet.reset();
        self.stream_channels = self.channels;
        self.bandwidth = None;
        self.mode = None;
        self.prev_mode = None;
        self.frame_size = self.fs as usize / 400;
        // The bandwidth extension starts anew, as after a CELT frame.
        #[cfg(feature = "osce")]
        {
            self.dec_control.prev_osce_extended_mode = Some(OsceMode::CeltOnly);
        }
        self.prev_redundancy = false;
        self.last_packet_duration = 0;
        self.softclip_mem = [0.0; 2];
        self.range_final = 0;
    }
}

impl Decoder {
    /// Decodes audio from an Opus DRED packet with 16-bit output, and returns the number of decoded
    /// samples per channel.
    ///
    /// - `dred`: DRED state.
    /// - `offset`: Position of the redundancy to decode (in samples before the beginning
    ///   of the real audio data in the packet).
    /// - `pcm`: Output signal (interleaved if 2 channels). This must contain room for
    ///   `frame_size * channels` samples, where `channels` is the number of channels
    ///   of the decoder. `frame_size` is the number of samples per channel to decode,
    ///   and **must** be a multiple of 2.5 ms.
    ///
    /// Several lost packets take a call each, from the oldest to the newest. DRED works
    /// at every complexity. Audio outside its span is concealed as for
    /// [`Input::Lost`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `pcm` has another length than described, `offset` is
    /// above `i32::MAX`, or `dred` has no processed DRED data. That is a new one, one
    /// parsed with [`Processing::Deferred`](crate::dred::Processing::Deferred) and not
    /// processed, and one parsed from a packet without DRED.
    // Upstream C: src/opus_decoder.c:opus_decoder_dred_decode
    #[doc(alias = "opus_decoder_dred_decode")]
    #[cfg(feature = "dred")]
    pub fn decode_dred(
        &mut self,
        dred: &Dred,
        offset: usize,
        pcm: &mut [i16],
    ) -> Result<usize, Error> {
        let dred_offset = i32::try_from(offset).map_err(|_| Error::BadArg)?;
        let frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size == 0 {
            return Err(Error::BadArg);
        }
        let channels = self.channels as usize;
        self.decode_through_scratch(
            frame_size * channels,
            |st, out| {
                st.decode_native(
                    &[],
                    out,
                    frame_size,
                    PacketPart::Audio,
                    Framing::Standard,
                    Clip::Soft,
                    Some((dred, dred_offset)),
                )
            },
            |out, samples| {
                // Upstream converts each sample with `RES2INT16`, never the SIMD batch conversion.
                let n = samples * channels;
                for (sample, &x) in pcm[..n].iter_mut().zip(&out[..n]) {
                    *sample = float2int16(x);
                }
            },
        )
    }

    /// Decodes audio from an Opus DRED packet with 24-bit output, and returns the number of decoded
    /// samples per channel.
    ///
    /// `dred`, `offset`, `pcm` and the errors are as for
    /// [`decode_dred`](Self::decode_dred).
    // Upstream C: src/opus_decoder.c:opus_decoder_dred_decode24
    #[doc(alias = "opus_decoder_dred_decode24")]
    #[cfg(feature = "dred")]
    pub fn decode_dred24(
        &mut self,
        dred: &Dred,
        offset: usize,
        pcm: &mut [i32],
    ) -> Result<usize, Error> {
        let dred_offset = i32::try_from(offset).map_err(|_| Error::BadArg)?;
        let frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size == 0 {
            return Err(Error::BadArg);
        }
        let channels = self.channels as usize;
        self.decode_through_scratch(
            frame_size * channels,
            |st, out| {
                st.decode_native(
                    &[],
                    out,
                    frame_size,
                    PacketPart::Audio,
                    Framing::Standard,
                    Clip::Soft,
                    Some((dred, dred_offset)),
                )
            },
            |out, samples| {
                let n = samples * channels;
                for (sample, &x) in pcm[..n].iter_mut().zip(&out[..n]) {
                    *sample = float2int24(x);
                }
            },
        )
    }

    /// Decodes audio from an Opus DRED packet with floating point output, and returns the number of
    /// decoded samples per channel.
    ///
    /// `dred`, `offset`, `pcm` and the errors are as for
    /// [`decode_dred`](Self::decode_dred).
    // Upstream C: src/opus_decoder.c:opus_decoder_dred_decode_float
    #[doc(alias = "opus_decoder_dred_decode_float")]
    #[cfg(feature = "dred")]
    pub fn decode_dred_float(
        &mut self,
        dred: &Dred,
        offset: usize,
        pcm: &mut [f32],
    ) -> Result<usize, Error> {
        let dred_offset = i32::try_from(offset).map_err(|_| Error::BadArg)?;
        let frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size == 0 {
            return Err(Error::BadArg);
        }
        let (samples, _) = self.decode_native(
            &[],
            pcm,
            frame_size,
            PacketPart::Audio,
            Framing::Standard,
            Clip::None,
            Some((dred, dred_offset)),
        )?;
        Ok(samples)
    }

    /// Enables blind bandwidth extension for wideband signals if decoding sampling rate is 48 kHz.
    ///
    /// The default is [`OsceBwe::Disabled`]. The extension runs only at complexity 4
    /// and above.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_SET_OSCE_BWE")]
    #[cfg(feature = "osce")]
    pub fn set_osce_bwe(&mut self, bwe: OsceBwe) {
        self.dec_control.enable_osce_bwe = bwe == OsceBwe::Enabled;
    }

    /// Returns the blind bandwidth extension setting.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_GET_OSCE_BWE")]
    #[cfg(feature = "osce")]
    #[must_use]
    pub fn osce_bwe(&self) -> OsceBwe {
        if self.dec_control.enable_osce_bwe {
            OsceBwe::Enabled
        } else {
            OsceBwe::Disabled
        }
    }

    /// Loads the built-in deep PLC and OSCE models, replacing any loaded from a blob.
    ///
    /// [`Decoder::new`] already loads them, as upstream's decoder init does.
    // Upstream C: src/opus_decoder.c:opus_decoder_init
    #[cfg(all(
        feature = "builtin-weights",
        any(feature = "deep-plc", feature = "osce")
    ))]
    pub fn load_dnn_weights(&mut self) -> Result<(), Error> {
        self.load_builtin_models()
    }

    /// Provides external DNN weights from a binary object.
    ///
    /// The object has the upstream "DNNw" format, and holds the deep PLC and OSCE
    /// models. It also replaces built-in weights.
    ///
    /// The files in the `data` folder of
    /// [opurs-weights](https://crates.io/crates/opurs-weights) form such an object
    /// when joined into one file.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `data` is not a weight blob or lacks a model of `deep-plc` or
    /// `osce`, where enabled. Deep PLC then keeps the models loaded before, and OSCE is off unless
    /// `data` holds all of its models.
    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[doc(alias = "OPUS_SET_DNN_BLOB")]
    #[cfg(any(feature = "deep-plc", feature = "osce"))]
    pub fn set_dnn_blob(&mut self, data: &[u8]) -> Result<(), Error> {
        let Some(arrays) = parse_weights(data) else {
            #[cfg(feature = "osce")]
            {
                self.osce.model.loaded = false;
            }
            return Err(Error::BadArg);
        };
        self.load_dnn_from_arrays(&arrays)
    }

    // Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[cfg(any(feature = "deep-plc", feature = "osce"))]
    fn load_dnn_from_arrays(&mut self, arrays: &[WeightArray]) -> Result<(), Error> {
        #[cfg(feature = "deep-plc")]
        let plc_loaded = self.lpcnet.load_model(arrays);
        #[cfg(not(feature = "deep-plc"))]
        let plc_loaded = true;
        // Upstream loads the OSCE models even after the PLC models fail, and a failed OSCE load
        // disables OSCE.
        #[cfg(feature = "osce")]
        let osce_loaded = self.osce.model.load_model(arrays);
        #[cfg(not(feature = "osce"))]
        let osce_loaded = true;
        // Upstream signals this failure with 1, a value outside the Opus error codes.
        if plc_loaded && osce_loaded {
            Ok(())
        } else {
            Err(Error::BadArg)
        }
    }

    pub(crate) fn decode_i16(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize, Error> {
        let mut frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size == 0 {
            return Err(Error::BadArg);
        }
        let (data, part) = input.into_parts()?;
        if !data.is_empty() && part == PacketPart::Audio {
            match count_samples(data, self.fs) {
                Ok(samples) if samples > 0 => frame_size = frame_size.min(samples),
                _ => return Err(Error::InvalidPacket),
            }
        }
        let channels = self.channels as usize;
        let arch = self.celt_dec.arch;
        self.decode_through_scratch(
            frame_size * channels,
            |st, out| {
                st.decode_native(
                    data,
                    out,
                    frame_size,
                    part,
                    Framing::Standard,
                    Clip::Soft,
                    None,
                )
            },
            |out, samples| float2int16_slice(out, pcm, samples * channels, arch),
        )
    }

    pub(crate) fn decode_f32(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize, Error> {
        let frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size == 0 {
            return Err(Error::BadArg);
        }
        let (data, part) = input.into_parts()?;
        let (samples, _) = self.decode_native(
            data,
            pcm,
            frame_size,
            part,
            Framing::Standard,
            Clip::None,
            None,
        )?;
        Ok(samples)
    }

    pub(crate) fn decode_i24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize, Error> {
        let mut frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size == 0 {
            return Err(Error::BadArg);
        }
        let (data, part) = input.into_parts()?;
        if !data.is_empty() && part == PacketPart::Audio {
            match count_samples(data, self.fs) {
                Ok(samples) if samples > 0 => frame_size = frame_size.min(samples),
                _ => return Err(Error::InvalidPacket),
            }
        }
        let channels = self.channels as usize;
        self.decode_through_scratch(
            frame_size * channels,
            |st, out| {
                st.decode_native(
                    data,
                    out,
                    frame_size,
                    part,
                    Framing::Standard,
                    Clip::None,
                    None,
                )
            },
            |out, samples| {
                let n = samples * channels;
                for (sample, &x) in pcm[..n].iter_mut().zip(&out[..n]) {
                    *sample = float2int24(x);
                }
            },
        )
    }

    /// Decodes `samples` floats into the output scratch with `decode`, and passes them to
    /// `convert` with the samples per channel decoded.
    fn decode_through_scratch(
        &mut self,
        samples: usize,
        decode: impl FnOnce(&mut Self, &mut [f32]) -> Result<(usize, usize), Error>,
        convert: impl FnOnce(&[f32], usize),
    ) -> Result<usize, Error> {
        // The scratch leaves the decoder while the decoder writes it, and grows to the largest
        // frame decoded.
        let mut out = mem::take(&mut self.pcm_out);
        if out.len() < samples {
            out.reserve_exact(samples - out.len());
            out.resize(samples, 0.0);
        }
        let result = decode(self, &mut out[..samples]);
        if let Ok((decoded, _)) = result {
            convert(&out[..samples], decoded);
        }
        self.pcm_out = out;
        result.map(|(decoded, _)| decoded)
    }

    /// Checks the invariants of the decoder in debug builds.
    // Upstream C: src/opus_decoder.c:validate_opus_decoder
    fn validate(&self) {
        debug_assert!(self.dec_control.api_sample_rate == self.fs as u32);
        debug_assert!(
            self.dec_control.internal_sample_rate == 0
                || self.dec_control.internal_sample_rate == 16000
                || self.dec_control.internal_sample_rate == 12000
                || self.dec_control.internal_sample_rate == 8000
        );
        debug_assert!(self.dec_control.n_channels_api == self.channels as usize);
        debug_assert!(
            self.dec_control.n_channels_internal == 0
                || self.dec_control.n_channels_internal == 1
                || self.dec_control.n_channels_internal == 2
        );
        debug_assert!(
            self.dec_control.payload_size_ms == 0
                || self.dec_control.payload_size_ms == 10
                || self.dec_control.payload_size_ms == 20
                || self.dec_control.payload_size_ms == 40
                || self.dec_control.payload_size_ms == 60
        );
    }

    // Upstream C: src/opus_decoder.c:opus_decode_frame
    fn decode_frame(
        &mut self,
        data: Option<&[u8]>,
        pcm: &mut [f32],
        mut frame_size: usize,
        part: PacketPart,
        #[cfg(feature = "qext")] qext_payload: Option<&[u8]>,
    ) -> Result<usize, Error> {
        let mut celt_ret = Ok(0);
        // The longest frames are 96 kHz stereo with QEXT, and 48 kHz stereo without it.
        #[cfg(feature = "qext")]
        const MAX_F2_5_CH: usize = 480;
        #[cfg(not(feature = "qext"))]
        const MAX_F2_5_CH: usize = 240;
        const MAX_F5_CH: usize = 2 * MAX_F2_5_CH;
        const MAX_F10_CH: usize = 4 * MAX_F2_5_CH;
        let mut dec = RangeCoder::new_decoder(data.unwrap_or_default());

        let mut audiosize: usize;
        let mode: Option<Mode>;
        let bandwidth: Option<Bandwidth>;
        let mut transition = false;
        let mut start_band: usize;
        let mut redundancy = false;
        let mut redundancy_bytes = 0;
        let mut celt_to_silk = false;

        let mut redundant_rng: u32 = 0;

        let mut len = data.map_or(0, <[u8]>::len);
        // A payload of at most one byte is a lost frame or DTX.
        let data = if len <= 1 { None } else { data };
        let channels = self.channels as usize;
        let fs = self.fs as usize;
        let f20 = fs / 50;
        let f10 = f20 >> 1;
        let f5 = f10 >> 1;
        let f2_5 = f5 >> 1;
        if frame_size < f2_5 {
            return Err(Error::BufferTooSmall);
        }
        frame_size = if frame_size < fs / 25 * 3 {
            frame_size
        } else {
            fs / 25 * 3
        };
        // Concealment covers at most a frame of the last packet's size.
        if data.is_none() {
            frame_size = if frame_size < self.frame_size {
                frame_size
            } else {
                self.frame_size
            };
        }
        if data.is_some() {
            audiosize = self.frame_size;
            mode = self.mode;
            bandwidth = self.bandwidth;
        } else {
            audiosize = frame_size;
            mode = if self.prev_redundancy {
                Some(Mode::CeltOnly)
            } else {
                self.prev_mode
            };
            bandwidth = None;
            if mode.is_none() {
                pcm[..audiosize * channels].fill(0.0);
                return Ok(audiosize);
            }
            if audiosize > f20 {
                let mut pcm_off = 0;
                loop {
                    let samples = self.decode_frame(
                        None,
                        &mut pcm[pcm_off..],
                        if audiosize < f20 { audiosize } else { f20 },
                        PacketPart::Audio,
                        #[cfg(feature = "qext")]
                        None,
                    )?;
                    pcm_off += samples * channels;
                    audiosize -= samples;
                    if audiosize == 0 {
                        break;
                    }
                }
                return Ok(frame_size);
            } else if audiosize < f20 {
                // Concealment works on 10 and 20 ms, and with CELT also on 2.5 and 5 ms.
                if audiosize > f10 {
                    audiosize = f10;
                } else if mode != Some(Mode::SilkOnly) && audiosize > f5 && audiosize < f10 {
                    audiosize = f5;
                }
            }
        }
        let celt_output_mode = if mode == Some(Mode::CeltOnly) {
            OutputMode::Overwrite
        } else {
            OutputMode::Add
        };
        if data.is_some()
            && self.prev_mode.is_some()
            && (mode == Some(Mode::CeltOnly)
                && self.prev_mode != Some(Mode::CeltOnly)
                && !self.prev_redundancy
                || mode != Some(Mode::CeltOnly) && self.prev_mode == Some(Mode::CeltOnly))
        {
            transition = true;
        }
        let mut pcm_transition = None;
        if transition && mode == Some(Mode::CeltOnly) {
            // Upstream ignores the result of the transition frame.
            let _ = self.decode_frame(
                None,
                pcm_transition.insert([0.0f32; MAX_F5_CH]),
                if f5 < audiosize { f5 } else { audiosize },
                PacketPart::Audio,
                #[cfg(feature = "qext")]
                None,
            );
        }
        if audiosize > frame_size {
            return Err(Error::BadArg);
        } else {
            frame_size = audiosize;
        }
        // In hybrid/SILK mode, SILK decodes directly into pcm (float).
        // If frame_size < f10, we need a temp buffer since SILK needs at least f10.
        let pcm_too_small = frame_size < f10;
        if mode != Some(Mode::CeltOnly) {
            let mut pcm_silk = if pcm_too_small {
                Some([0.0f32; MAX_F10_CH])
            } else {
                None
            };
            let mut decoded_samples: usize;
            let mut pcm_ptr_off: usize = 0;
            if self.prev_mode == Some(Mode::CeltOnly) {
                self.silk_dec.reset();
            }
            self.dec_control.payload_size_ms = (1000 * audiosize / fs).max(10) as u32;
            if data.is_some() {
                self.dec_control.n_channels_internal = self.stream_channels as usize;
                if mode == Some(Mode::SilkOnly) {
                    self.dec_control.internal_sample_rate = match bandwidth {
                        Some(Bandwidth::Narrowband) => 8000,
                        Some(Bandwidth::Mediumband) => 12000,
                        Some(Bandwidth::Wideband) => 16000,
                        _ => {
                            debug_assert!(false, "libopus: assert(0) called");
                            16000
                        }
                    };
                } else {
                    self.dec_control.internal_sample_rate = 16000;
                }
            }
            // Set DNN control parameters based on complexity
            self.dec_control.enable_deep_plc = self.complexity.get() >= 5;
            #[cfg(feature = "osce")]
            {
                self.dec_control.osce_method = match self.complexity.get() {
                    0..=5 => OsceMethod::None,
                    6 => OsceMethod::Lace,
                    _ => OsceMethod::NoLace,
                };

                // BWE mode selection
                if self.complexity.get() >= 4
                    && self.dec_control.enable_osce_bwe
                    && fs == 48000
                    && self.dec_control.internal_sample_rate == 16000
                    && (mode == Some(Mode::SilkOnly) || data.is_none())
                {
                    // Request WB -> FB signal extension
                    self.dec_control.osce_extended_mode = Some(OsceMode::SilkBbwe);
                } else {
                    // At this point, mode can only be Mode::SilkOnly or Mode::Hybrid
                    self.dec_control.osce_extended_mode = Some(if mode == Some(Mode::SilkOnly) {
                        OsceMode::SilkOnly
                    } else {
                        OsceMode::Hybrid
                    });
                }
                if self.prev_mode == Some(Mode::CeltOnly) {
                    // Update extended mode for CELT->SILK transition
                    self.dec_control.prev_osce_extended_mode = Some(OsceMode::CeltOnly);
                }
            }

            let decode_mode = if data.is_none() {
                DecodeMode::PacketLost
            } else if part == PacketPart::Fec {
                DecodeMode::Lbrr
            } else {
                DecodeMode::Normal
            };
            decoded_samples = 0;
            loop {
                let position = if decoded_samples == 0 {
                    FramePosition::First
                } else {
                    FramePosition::Later
                };
                // SILK decodes into pcm directly, or pcm_silk if frame is too small
                let silk_out: &mut [f32] = match &mut pcm_silk {
                    Some(pcm_silk) => &mut pcm_silk[pcm_ptr_off..],
                    None => &mut pcm[pcm_ptr_off..],
                };
                let decoded = self.silk_dec.decode(
                    &mut self.dec_control,
                    decode_mode,
                    position,
                    &mut dec,
                    silk_out,
                    #[cfg(feature = "deep-plc")]
                    Some(&mut self.lpcnet),
                    #[cfg(feature = "osce")]
                    &mut self.osce,
                    self.celt_dec.arch,
                );
                let silk_frame_size = match decoded {
                    Ok(silk_frame_size) => silk_frame_size,
                    Err(_) if decode_mode != DecodeMode::Normal => {
                        // A failed concealment is not an error, and gives silence. Earlier
                        // sub-frames already filled the start of the frame.
                        let silk_frame_size = frame_size - decoded_samples;
                        let silk_out: &mut [f32] = match &mut pcm_silk {
                            Some(pcm_silk) => &mut pcm_silk[pcm_ptr_off..],
                            None => &mut pcm[pcm_ptr_off..],
                        };
                        silk_out[..silk_frame_size * channels].fill(0.0);
                        silk_frame_size
                    }
                    Err(_) => return Err(Error::InternalError),
                };
                pcm_ptr_off += silk_frame_size * channels;
                decoded_samples += silk_frame_size;
                if decoded_samples >= frame_size {
                    break;
                }
            }
            if let Some(pcm_silk) = &pcm_silk {
                pcm[..frame_size * channels].copy_from_slice(&pcm_silk[..frame_size * channels]);
            }
        }
        // The mode of an earlier SILK frame would skip the CELT decode below.
        #[cfg(feature = "osce")]
        if mode == Some(Mode::CeltOnly) {
            self.dec_control.osce_extended_mode = Some(OsceMode::CeltOnly);
        }
        start_band = 0;
        if part == PacketPart::Audio
            && mode != Some(Mode::CeltOnly)
            && data.is_some()
            && dec.tell() + 17 + 20 * i32::from(mode == Some(Mode::Hybrid)) <= 8 * len as i32
        {
            if mode == Some(Mode::Hybrid) {
                redundancy = dec.decode_bit_logp(12);
            } else {
                redundancy = true;
            }
            if redundancy {
                celt_to_silk = dec.decode_bit_logp(1);
                // At least 2 bytes, because the check above leaves at least 16 bits.
                redundancy_bytes = if mode == Some(Mode::Hybrid) {
                    dec.decode_uint(256) as usize + 2
                } else {
                    len - dec.used_bits().div_ceil(8)
                };
                // A damaged packet can claim more redundancy than it has bytes.
                match len.checked_sub(redundancy_bytes) {
                    Some(rest) if 8 * rest as i32 >= dec.tell() => {
                        len = rest;
                        dec.truncate(len);
                    }
                    _ => {
                        len = 0;
                        redundancy_bytes = 0;
                        redundancy = false;
                    }
                }
            }
        }
        if mode != Some(Mode::CeltOnly) {
            start_band = 17;
        }
        if redundancy {
            transition = false;
        }
        if transition && mode != Some(Mode::CeltOnly) {
            // Upstream ignores the result of the transition frame.
            let _ = self.decode_frame(
                None,
                pcm_transition.insert([0.0f32; MAX_F5_CH]),
                if f5 < audiosize { f5 } else { audiosize },
                PacketPart::Audio,
                #[cfg(feature = "qext")]
                None,
            );
        }

        let celt_dec = &mut self.celt_dec;

        if let Some(bandwidth) = bandwidth {
            celt_dec.end = match bandwidth {
                Bandwidth::Narrowband => 13,
                Bandwidth::Mediumband | Bandwidth::Wideband => 17,
                Bandwidth::Superwideband => 19,
                Bandwidth::Fullband => 21,
            };
        }
        celt_dec.stream_channels = self.stream_channels as usize;
        let mut redundant_audio = if redundancy {
            Some([0.0f32; MAX_F5_CH])
        } else {
            None
        };
        // The final range needs this frame even if its audio is not used below.
        if let Some(redundant_audio) = &mut redundant_audio
            && celt_to_silk
        {
            celt_dec.start = 0;
            // Upstream ignores the result of the redundant frame.
            let _ = celt_dec.decode(
                data.map(|data| &data[len..len + redundancy_bytes]),
                redundant_audio,
                f5,
                None,
                OutputMode::Overwrite,
                #[cfg(feature = "deep-plc")]
                None,
                #[cfg(feature = "qext")]
                None,
            );
            redundant_rng = celt_dec.rng;
        }
        // The concealment of the transition above changes this field.
        celt_dec.start = start_band;
        #[cfg(feature = "osce")]
        let celt_decode_enabled = mode != Some(Mode::SilkOnly)
            && self.dec_control.osce_extended_mode != Some(OsceMode::SilkBbwe);
        #[cfg(not(feature = "osce"))]
        let celt_decode_enabled = mode != Some(Mode::SilkOnly);
        if celt_decode_enabled {
            let celt_frame_size = if f20 < frame_size { f20 } else { frame_size };
            if mode != self.prev_mode && self.prev_mode.is_some() && !self.prev_redundancy {
                celt_dec.reset();
            }
            celt_ret = celt_dec.decode(
                if part == PacketPart::Fec {
                    None
                } else {
                    data.as_ref().map(|d| &d[..len])
                },
                &mut pcm[..celt_frame_size * channels],
                celt_frame_size,
                Some(&mut dec),
                celt_output_mode,
                #[cfg(feature = "deep-plc")]
                Some(&mut self.lpcnet),
                #[cfg(feature = "qext")]
                qext_payload,
            );
            self.range_final = celt_dec.rng;
        } else {
            let silence: [u8; 2] = [0xff, 0xff];
            if celt_output_mode == OutputMode::Overwrite {
                pcm[..frame_size * channels].fill(0.0);
            }
            // After a hybrid frame, a silent CELT frame fades out the high band.
            if self.prev_mode == Some(Mode::Hybrid)
                && !(redundancy && celt_to_silk && self.prev_redundancy)
            {
                celt_dec.start = 0;
                // Upstream ignores the result of the silent frame.
                let _ = celt_dec.decode(
                    Some(&silence[..2]),
                    &mut pcm[..f2_5 * channels],
                    f2_5,
                    None,
                    celt_output_mode,
                    #[cfg(feature = "deep-plc")]
                    None,
                    #[cfg(feature = "qext")]
                    None,
                );
            }
            self.range_final = dec.rng();
        }
        // SILK decodes into `pcm` and CELT accumulates on top of it, so nothing is mixed here.
        let celt_mode = celt_dec.mode;
        let window = &celt_mode.window;
        if let Some(redundant_audio) = &mut redundant_audio
            && !celt_to_silk
        {
            celt_dec.reset();
            celt_dec.start = 0;
            // Upstream ignores the result of the redundant frame.
            let _ = celt_dec.decode(
                data.map(|data| &data[len..len + redundancy_bytes]),
                redundant_audio,
                f5,
                None,
                OutputMode::Overwrite,
                #[cfg(feature = "deep-plc")]
                None,
                #[cfg(feature = "qext")]
                None,
            );
            redundant_rng = celt_dec.rng;
            let fade_off = channels * (frame_size - f2_5);
            let red_off = channels * f2_5;
            // Need a temporary copy for the in1 argument since pcm is also out
            let copy_len = f2_5 * channels;
            debug_assert!(copy_len <= MAX_F2_5_CH);
            let mut in1_copy = [0.0f32; MAX_F2_5_CH];
            in1_copy[..copy_len].copy_from_slice(&pcm[fade_off..fade_off + copy_len]);
            smooth_fade(
                &in1_copy,
                &redundant_audio[red_off..],
                &mut pcm[fade_off..fade_off + copy_len],
                self.channels,
                window,
                self.fs,
            );
        }
        // If the last frame had no CELT part, CELT had stale state, and the audio is not usable.
        if let Some(redundant_audio) = &redundant_audio
            && celt_to_silk
            && (self.prev_mode != Some(Mode::SilkOnly) || self.prev_redundancy)
        {
            let red_off = channels * f2_5;
            pcm[..red_off].copy_from_slice(&redundant_audio[..red_off]);
            // Need a temporary copy for the in2 argument since pcm is also out
            let copy_len2 = f2_5 * channels;
            debug_assert!(copy_len2 <= MAX_F2_5_CH);
            let mut in2_copy = [0.0f32; MAX_F2_5_CH];
            in2_copy[..copy_len2].copy_from_slice(&pcm[red_off..red_off + copy_len2]);
            smooth_fade(
                &redundant_audio[red_off..],
                &in2_copy[..copy_len2],
                &mut pcm[red_off..red_off + copy_len2],
                self.channels,
                window,
                self.fs,
            );
        }
        if let Some(pcm_transition) = &pcm_transition {
            if audiosize >= f5 {
                let ch_f2_5 = channels * f2_5;
                pcm[..ch_f2_5].copy_from_slice(&pcm_transition[..ch_f2_5]);
                // Need a temporary copy for the in2 argument since pcm is also out
                debug_assert!(ch_f2_5 <= MAX_F2_5_CH);
                let mut in2_copy = [0.0f32; MAX_F2_5_CH];
                in2_copy[..ch_f2_5].copy_from_slice(&pcm[ch_f2_5..ch_f2_5 * 2]);
                smooth_fade(
                    &pcm_transition[ch_f2_5..],
                    &in2_copy,
                    &mut pcm[ch_f2_5..ch_f2_5 * 2],
                    self.channels,
                    window,
                    self.fs,
                );
            } else {
                // This is too short for a clean transition. It changes the amplitude a little, and
                // can cause some aliasing.
                // Need a temporary copy since pcm is both in2 and out
                let fade_len = f2_5 * channels;
                debug_assert!(fade_len <= MAX_F2_5_CH);
                let mut in2_copy = [0.0f32; MAX_F2_5_CH];
                in2_copy[..fade_len].copy_from_slice(&pcm[..fade_len]);
                smooth_fade(
                    pcm_transition,
                    &in2_copy[..fade_len],
                    &mut pcm[..fade_len],
                    self.channels,
                    window,
                    self.fs,
                );
            }
        }
        if self.decode_gain != 0 {
            let gain: f32 = exp2(6.488_141e-4_f32 * self.decode_gain as f32);
            for sample in &mut pcm[..frame_size * channels] {
                *sample *= gain;
            }
        }
        if len <= 1 {
            self.range_final = 0;
        } else {
            self.range_final ^= redundant_rng;
        }
        self.prev_mode = mode;
        self.prev_redundancy = redundancy && !celt_to_silk;
        celt_ret.map(|_| audiosize)
    }

    /// Decodes a packet for all public decode functions, or conceals a loss if `data` is empty.
    ///
    /// For FEC/PLC, `frame_size` has to be a multiple of 2.5 ms. Returns the
    /// samples per channel, and the bytes of `data` that the packet takes.
    // Upstream C: src/opus_decoder.c:opus_decode_native
    pub(crate) fn decode_native(
        &mut self,
        data: &[u8],
        pcm: &mut [f32],
        frame_size: usize,
        part: PacketPart,
        framing: Framing,
        clip: Clip,
        #[cfg(feature = "dred")] dred: Option<(&Dred, i32)>,
        #[cfg(not(feature = "dred"))] _dred: Option<()>,
    ) -> Result<(usize, usize), Error> {
        let mut nb_samples = 0;
        self.validate();
        let channels = self.channels as usize;
        let fs = self.fs as usize;
        if (part == PacketPart::Fec || data.is_empty()) && !frame_size.is_multiple_of(fs / 400) {
            return Err(Error::BadArg);
        }
        #[cfg(feature = "dred")]
        {
            if dred.is_some_and(|(dred, _)| dred.process_stage != DredStage::Processed) {
                return Err(Error::BadArg);
            }
            self.lpcnet.clear_fec();
            if let Some((dred, dred_offset)) = dred {
                self.stage_dred_features(frame_size, dred, dred_offset);
            }
        }

        if data.is_empty() {
            let mut pcm_count = 0;
            loop {
                pcm_count += self.decode_frame(
                    None,
                    &mut pcm[pcm_count * channels..],
                    frame_size - pcm_count,
                    PacketPart::Audio,
                    #[cfg(feature = "qext")]
                    None,
                )?;
                if pcm_count >= frame_size {
                    break;
                }
            }
            debug_assert_eq!(pcm_count, frame_size);
            self.last_packet_duration = pcm_count;
            return Ok((pcm_count, 0));
        }

        let toc = Toc(data[0]);
        let packet_mode = toc.mode();
        let packet_bandwidth = toc.bandwidth();
        let packet_frame_size = toc.samples_per_frame(self.fs as u32);
        let packet_stream_channels = toc.channels();
        let layout = parse_frames(data, framing)?;
        if part == PacketPart::Fec {
            let duration_copy = self.last_packet_duration;
            if frame_size < packet_frame_size
                || packet_mode == Mode::CeltOnly
                || self.mode == Some(Mode::CeltOnly)
            {
                let (samples, _) = self.decode_native(
                    &[][..],
                    pcm,
                    frame_size,
                    PacketPart::Audio,
                    Framing::Standard,
                    clip,
                    None,
                )?;
                return Ok((samples, layout.packet_len()));
            }
            if frame_size != packet_frame_size {
                let samples = match self.decode_native(
                    &[][..],
                    pcm,
                    frame_size - packet_frame_size,
                    PacketPart::Audio,
                    Framing::Standard,
                    clip,
                    None,
                ) {
                    Ok((samples, _)) => samples,
                    Err(err) => {
                        self.last_packet_duration = duration_copy;
                        return Err(err);
                    }
                };
                debug_assert_eq!(samples, frame_size - packet_frame_size);
            }
            self.mode = Some(packet_mode);
            self.bandwidth = Some(packet_bandwidth);
            self.frame_size = packet_frame_size;
            self.stream_channels = packet_stream_channels;
            self.decode_frame(
                layout.frames().next().map(|frame| &data[frame]),
                &mut pcm[channels * (frame_size - packet_frame_size)..],
                packet_frame_size,
                PacketPart::Fec,
                #[cfg(feature = "qext")]
                None,
            )?;
            self.last_packet_duration = frame_size;
            return Ok((frame_size, layout.packet_len()));
        }
        if layout.count() * packet_frame_size > frame_size {
            return Err(Error::BufferTooSmall);
        }
        // The checks come first, so a rejected packet leaves the state as it was.
        self.mode = Some(packet_mode);
        self.bandwidth = Some(packet_bandwidth);
        self.frame_size = packet_frame_size;
        self.stream_channels = packet_stream_channels;
        #[cfg(feature = "qext")]
        let mut iter = (!self.ignore_extensions)
            .then(|| ExtensionIterator::new(&data[layout.padding()], layout.count()));
        for (i, frame) in layout.frames().enumerate() {
            #[cfg(not(feature = "qext"))]
            let _ = i;
            // Per-frame QEXT extension lookup
            #[cfg(feature = "qext")]
            let mut qext_payload = None;
            #[cfg(feature = "qext")]
            if let Some(iter) = &mut iter {
                while qext_payload.is_none() {
                    let saved = iter.clone();
                    match iter.find(QEXT_EXTENSION_ID as u8) {
                        Ok(Some(ext)) if ext.frame < i => {}
                        Ok(Some(ext)) if ext.frame == i => qext_payload = Some(ext.data),
                        Ok(Some(_)) => {
                            // A later frame has to find this extension again.
                            *iter = saved;
                            break;
                        }
                        _ => break,
                    }
                }
            }
            let samples = self.decode_frame(
                Some(&data[frame]),
                &mut pcm[nb_samples * channels..],
                frame_size - nb_samples,
                PacketPart::Audio,
                #[cfg(feature = "qext")]
                qext_payload,
            )?;
            debug_assert_eq!(samples, packet_frame_size);
            nb_samples += samples;
        }
        self.last_packet_duration = nb_samples;
        if clip == Clip::Soft {
            soft_clip(
                pcm,
                nb_samples,
                channels,
                &mut self.softclip_mem,
                self.celt_dec.arch,
            );
        } else {
            self.softclip_mem[1_usize] = 0 as f32;
            self.softclip_mem[0_usize] = self.softclip_mem[1_usize];
        }
        Ok((nb_samples, layout.packet_len()))
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::{Application, Bitrate, Encoder, celt::math::lcg_rand};

    #[test]
    fn decoder_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Decoder>();
    }

    #[test]
    fn decode_rejects_a_partial_frame() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Stereo).expect("decoder");
        assert_eq!(dec.decode(Input::Lost, &mut [0; 961]), Err(Error::BadArg));
        assert_eq!(
            dec.decode_float(Input::Lost, &mut [0.0; 961]),
            Err(Error::BadArg)
        );
        assert_eq!(dec.decode24(Input::Lost, &mut [0; 961]), Err(Error::BadArg));
        #[cfg(feature = "dred")]
        {
            let mut dred = Dred::new();
            dred.process_stage = DredStage::Processed;
            assert_eq!(dec.decode_dred(&dred, 0, &mut [0; 961]), Err(Error::BadArg));
            assert_eq!(
                dec.decode_dred24(&dred, 0, &mut [0; 961]),
                Err(Error::BadArg)
            );
            assert_eq!(
                dec.decode_dred_float(&dred, 0, &mut [0.0; 961]),
                Err(Error::BadArg)
            );
        }
    }

    #[test]
    fn decode_lost_conceals_the_duration_of_the_output() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Stereo).expect("decoder");
        assert_eq!(dec.decode(Input::Lost, &mut [0; 2 * 240]), Ok(240));
        assert_eq!(
            dec.decode(Input::Lost, &mut [0; 2 * 100]),
            Err(Error::BadArg)
        );
    }

    #[test]
    fn decode_ignores_stale_scratch() {
        for (coded, rate, channels, frame_size) in [
            (Channels::Stereo, SampleRate::Hz48000, Channels::Stereo, 960),
            (Channels::Stereo, SampleRate::Hz48000, Channels::Stereo, 480),
            (Channels::Stereo, SampleRate::Hz48000, Channels::Stereo, 120),
            (Channels::Stereo, SampleRate::Hz16000, Channels::Mono, 960),
            (Channels::Mono, SampleRate::Hz24000, Channels::Stereo, 960),
            (Channels::Mono, SampleRate::Hz48000, Channels::Mono, 240),
        ] {
            let mut enc =
                Encoder::new(SampleRate::Hz48000, coded, Application::Voip).expect("encoder");
            let mut clean = Decoder::new(rate, channels).expect("decoder");
            let mut stale = Decoder::new(rate, channels).expect("decoder");
            let mut seed = 1;
            let mut modes = Vec::new();
            for i in 0..60 {
                let bitrate = [12_000, 36_000, 128_000][i / 5 % 3];
                enc.set_bitrate(Bitrate::try_from(bitrate).expect("bitrate"));
                let input: Vec<f32> = (0..frame_size * coded as usize)
                    .map(|_| {
                        seed = lcg_rand(seed);
                        seed as i32 as f32 / 2.0f32.powi(33)
                    })
                    .collect();
                let mut packet = [0; 1500];
                let len = enc.encode_float(&input, &mut packet).expect("packet");
                let input = if i % 7 == 6 {
                    Input::Lost
                } else {
                    Input::Packet(&packet[..len])
                };
                let samples = frame_size * rate as usize / 48_000 * channels as usize;
                let mut expected = vec![0.0; samples];
                let mut actual = vec![0.0; samples];
                stale.celt_dec.scratch.fill(f32::NAN);
                assert_eq!(
                    stale.decode_float(input, &mut actual),
                    clean.decode_float(input, &mut expected)
                );
                assert_eq!(actual, expected, "packet {i} at {rate:?}");
                modes.push(stale.mode);
            }
            if frame_size == 960 {
                for mode in [Mode::SilkOnly, Mode::Hybrid, Mode::CeltOnly] {
                    assert!(modes.contains(&Some(mode)), "no {mode:?} packet");
                }
            }
        }
    }

    #[cfg(all(feature = "osce", feature = "builtin-weights"))]
    #[test]
    fn decode_ignores_stale_osce_scratch() {
        for (complexity, bwe, channels, frame_size) in [
            (6, OsceBwe::Disabled, Channels::Mono, 960),
            (7, OsceBwe::Disabled, Channels::Stereo, 960),
            (7, OsceBwe::Enabled, Channels::Mono, 960),
            (7, OsceBwe::Enabled, Channels::Stereo, 480),
        ] {
            let mut enc =
                Encoder::new(SampleRate::Hz48000, channels, Application::Voip).expect("encoder");
            enc.set_max_bandwidth(Bandwidth::Wideband);
            enc.set_bitrate(Bitrate::try_from(24_000).expect("bitrate"));
            let [mut clean, mut stale] = [(); 2].map(|()| {
                let mut dec = Decoder::new(SampleRate::Hz48000, channels).expect("decoder");
                dec.set_complexity(Complexity::try_from(complexity).expect("complexity"));
                dec.set_osce_bwe(bwe);
                dec
            });
            let mut seed = 1;
            for i in 0..30 {
                let input: Vec<f32> = (0..frame_size * channels as usize)
                    .map(|_| {
                        seed = lcg_rand(seed);
                        seed as i32 as f32 / 2.0f32.powi(33)
                    })
                    .collect();
                let mut packet = [0; 1500];
                let len = enc.encode_float(&input, &mut packet).expect("packet");
                let mut expected = vec![0.0; input.len()];
                let mut actual = vec![0.0; input.len()];
                stale.osce.scratch.fill(f32::NAN);
                stale.osce.bwe_scratch.fill(f32::NAN);
                for (dec, pcm) in [(&mut clean, &mut expected), (&mut stale, &mut actual)] {
                    dec.decode_float(Input::Packet(&packet[..len]), pcm)
                        .expect("samples");
                }
                assert_eq!(actual, expected, "packet {i} at complexity {complexity}");
            }
            assert!(!stale.osce.scratch.is_empty());
            assert_eq!(stale.osce.bwe_scratch.is_empty(), bwe == OsceBwe::Disabled);
        }
    }

    #[cfg(all(feature = "osce", feature = "builtin-weights"))]
    #[test]
    fn set_dnn_blob_without_every_osce_model_unloads_osce() {
        for blob in [opurs_weights::LACE, &[0; 64], &[]] {
            let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
            assert!(dec.osce.model.loaded);
            assert_eq!(dec.set_dnn_blob(blob), Err(Error::BadArg));
            assert!(!dec.osce.model.loaded);
        }
    }

    #[cfg(all(feature = "osce", feature = "builtin-weights"))]
    #[test]
    fn set_dnn_blob_needs_the_deep_plc_models_only_with_deep_plc() {
        let blob = [
            opurs_weights::LACE,
            opurs_weights::NOLACE,
            opurs_weights::BBWENET,
        ]
        .concat();
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        assert_eq!(dec.set_dnn_blob(&[]), Err(Error::BadArg));
        let expected = if cfg!(feature = "deep-plc") {
            Err(Error::BadArg)
        } else {
            Ok(())
        };
        assert_eq!(dec.set_dnn_blob(&blob), expected);
        assert!(dec.osce.model.loaded);
    }
}
