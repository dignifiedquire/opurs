//! Lockstep comparison of opurs against the C reference library.

#![allow(unsafe_code, reason = "calls the C reference library")]

#[cfg(any(
    feature = "deep-plc",
    feature = "dred",
    feature = "osce",
    feature = "qext",
    feature = "hot-functions"
))]
use std::any::Any;
use std::ptr::{self, NonNull};

use libopus_sys as c;

mod custom;
#[cfg(feature = "hot-functions")]
mod encoder_state;
mod library;
mod multistream;

pub use custom::{
    CCustomEncoder, CustomDecoderOp, CustomDecoderPair, CustomDecoderState, CustomEncoderControl,
    CustomEncoderOp, CustomEncoderPair, CustomEncoderState, compare_custom_creation,
};
#[cfg(all(
    any(feature = "deep-plc", feature = "osce"),
    not(feature = "builtin-weights")
))]
use libopus_sys::OPUS_SET_DNN_BLOB_REQUEST;
#[cfg(any(feature = "dred", feature = "osce", feature = "qext"))]
use libopus_sys::OPUS_UNIMPLEMENTED;
use libopus_sys::{
    OPUS_ALLOC_FAIL, OPUS_AUTO, OPUS_BAD_ARG, OPUS_FRAMESIZE_ARG, OPUS_GET_APPLICATION_REQUEST,
    OPUS_GET_BANDWIDTH_REQUEST, OPUS_GET_BITRATE_REQUEST, OPUS_GET_COMPLEXITY_REQUEST,
    OPUS_GET_DTX_REQUEST, OPUS_GET_EXPERT_FRAME_DURATION_REQUEST, OPUS_GET_FINAL_RANGE_REQUEST,
    OPUS_GET_FORCE_CHANNELS_REQUEST, OPUS_GET_GAIN_REQUEST, OPUS_GET_IGNORE_EXTENSIONS_REQUEST,
    OPUS_GET_IN_DTX_REQUEST, OPUS_GET_INBAND_FEC_REQUEST, OPUS_GET_LAST_PACKET_DURATION_REQUEST,
    OPUS_GET_LOOKAHEAD_REQUEST, OPUS_GET_LSB_DEPTH_REQUEST, OPUS_GET_MAX_BANDWIDTH_REQUEST,
    OPUS_GET_PACKET_LOSS_PERC_REQUEST, OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
    OPUS_GET_PITCH_REQUEST, OPUS_GET_PREDICTION_DISABLED_REQUEST, OPUS_GET_SAMPLE_RATE_REQUEST,
    OPUS_GET_SIGNAL_REQUEST, OPUS_GET_VBR_CONSTRAINT_REQUEST, OPUS_GET_VBR_REQUEST,
    OPUS_INVALID_PACKET, OPUS_OK, OPUS_RESET_STATE, OPUS_SET_APPLICATION_REQUEST,
    OPUS_SET_BANDWIDTH_REQUEST, OPUS_SET_BITRATE_REQUEST, OPUS_SET_COMPLEXITY_REQUEST,
    OPUS_SET_DRED_DURATION_REQUEST, OPUS_SET_DTX_REQUEST, OPUS_SET_EXPERT_FRAME_DURATION_REQUEST,
    OPUS_SET_FORCE_CHANNELS_REQUEST, OPUS_SET_FORCE_MODE_REQUEST, OPUS_SET_GAIN_REQUEST,
    OPUS_SET_IGNORE_EXTENSIONS_REQUEST, OPUS_SET_INBAND_FEC_REQUEST, OPUS_SET_LSB_DEPTH_REQUEST,
    OPUS_SET_MAX_BANDWIDTH_REQUEST, OPUS_SET_PACKET_LOSS_PERC_REQUEST,
    OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, OPUS_SET_PREDICTION_DISABLED_REQUEST,
    OPUS_SET_QEXT_REQUEST, OPUS_SET_SIGNAL_REQUEST, OPUS_SET_VBR_CONSTRAINT_REQUEST,
    OPUS_SET_VBR_REQUEST, OPUS_SET_VOICE_RATIO_REQUEST,
};
#[cfg(feature = "osce")]
use libopus_sys::{OPUS_GET_OSCE_BWE_REQUEST, OPUS_SET_OSCE_BWE_REQUEST};
pub use library::{CustomLibrary, Library, Reference};
pub use multistream::{
    CMultistreamEncoder, ChannelMap, EncoderLayout, MultistreamDecoderPair,
    MultistreamDecoderState, MultistreamEncoderPair, MultistreamEncoderState, StreamLayout,
};
#[cfg(feature = "osce")]
use opurs::OsceBwe;
#[cfg(feature = "qext")]
use opurs::Qext;
#[cfg(feature = "dred")]
use opurs::dred::{Dred, DredDecoder, Processing};
use opurs::{
    Application, Bandwidth, Bitrate, Channels, Complexity, Decoder, Dtx, Encoder, Error,
    Extensions, Float, FrameDuration, InbandFec, Input, LsbDepth, Mode, PacketLoss, PhaseInversion,
    Prediction, RateControl, SampleRate, Signal, internals,
    internals::{
        ExtensionData, Fill, Framing, count_extensions, count_extensions_per_frame,
        generate_extensions, pad_with_extensions, parse_extensions, parse_extensions_by_frame,
        parse_frames,
    },
    packet::{
        Extension, Packet, Repacketizer, add_extensions, count_samples, pad, pad_multistream,
        split_multistream, unpad, unpad_multistream,
    },
};

#[cfg(all(feature = "libm", not(feature = "std")))]
const _: () = assert!(
    !internals::HAS_STD,
    "another feature turned on std in opurs"
);

/// Bytes reserved for one encoded packet.
const MAX_PACKET: usize = 4000;

/// Encoder requests whose C handler reads exactly one `opus_int32` argument.
const ENCODER_INT_REQUESTS: [i32; 20] = [
    OPUS_SET_APPLICATION_REQUEST,
    OPUS_SET_BITRATE_REQUEST,
    OPUS_SET_FORCE_CHANNELS_REQUEST,
    OPUS_SET_MAX_BANDWIDTH_REQUEST,
    OPUS_SET_BANDWIDTH_REQUEST,
    OPUS_SET_DTX_REQUEST,
    OPUS_SET_COMPLEXITY_REQUEST,
    OPUS_SET_INBAND_FEC_REQUEST,
    OPUS_SET_PACKET_LOSS_PERC_REQUEST,
    OPUS_SET_VBR_REQUEST,
    OPUS_SET_VOICE_RATIO_REQUEST,
    OPUS_SET_VBR_CONSTRAINT_REQUEST,
    OPUS_SET_SIGNAL_REQUEST,
    OPUS_SET_LSB_DEPTH_REQUEST,
    OPUS_SET_EXPERT_FRAME_DURATION_REQUEST,
    OPUS_SET_PREDICTION_DISABLED_REQUEST,
    OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST,
    OPUS_SET_DRED_DURATION_REQUEST,
    OPUS_SET_QEXT_REQUEST,
    OPUS_SET_FORCE_MODE_REQUEST,
];

/// Sample rates the packet queries are compared at.
const QUERY_RATES: [i32; 6] = [8000, 12000, 16000, 24000, 48000, 96000];

/// A sample format of the decode API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    /// 16-bit integers as `decode` and `opus_decode` write them.
    I16,
    /// 24-bit integers in `i32` as `decode24` and `opus_decode24` write them.
    I24,
    /// Floats as `decode_float` and `opus_decode_float` write them.
    F32,
}

/// The part of a packet a decode call reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketPart {
    /// The packet's own frames.
    Audio,
    /// The in-band FEC data for the frame before the packet.
    Fec,
}

/// An operation on a decoder.
#[derive(Clone, Debug)]
pub enum DecoderOp {
    /// Decodes `packet`, or conceals a lost packet when it is empty.
    Decode {
        /// The packet, empty for a lost one.
        packet: Vec<u8>,
        /// The part of `packet` to decode.
        part: PacketPart,
        /// The output sample format.
        format: SampleFormat,
        /// The most samples per channel to decode, or to conceal for a lost packet.
        frame_size: u16,
    },
    /// Sets the output gain in Q8 dB.
    SetGain(i32),
    /// Sets the decoder complexity.
    SetComplexity(i32),
    /// Sets C's flag that disables stereo phase inversion.
    SetPhaseInversionDisabled(i32),
    /// Sets C's flag that ignores packet extensions.
    SetIgnoreExtensions(i32),
    /// Sets C's flag that enables the OSCE bandwidth extension.
    #[cfg(feature = "osce")]
    SetOsceBwe(i32),
    /// Resets the decoder state.
    Reset,
    /// Parses the DRED data of `packet` into the pair's DRED state.
    #[cfg(feature = "dred")]
    DredParse {
        /// The packet carrying the DRED extension.
        packet: Vec<u8>,
        /// The most DRED samples needed at `sampling_rate`, at most `i32::MAX`.
        max_dred_samples: usize,
        /// The rate of `max_dred_samples` and of the returned offsets.
        sampling_rate: SampleRate,
        /// The step decoding the DRED features.
        processing: Processing,
    },
    /// Decodes the DRED features of a deferred parse.
    #[cfg(feature = "dred")]
    DredProcess,
    /// Conceals lost audio from the pair's DRED state.
    #[cfg(feature = "dred")]
    DredDecode {
        /// Samples from the start of the concealed audio to the start of the DRED packet, at most
        /// `i32::MAX`.
        dred_offset: usize,
        /// The output sample format.
        format: SampleFormat,
        /// The samples per channel to conceal.
        frame_size: u16,
    },
}

/// The decisions of an encoder that a packet shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PacketShape {
    /// The coding mode.
    pub mode: Mode,
    /// The audio bandwidth.
    pub bandwidth: Bandwidth,
    /// The coded channels.
    pub channels: Channels,
    /// The bytes of each frame.
    pub frame_lens: Vec<usize>,
}

impl PacketShape {
    /// Returns the shape of `packet`, or `None` if it is malformed.
    #[must_use]
    pub fn parse(packet: &[u8]) -> Option<Self> {
        let packet = Packet::parse(packet).ok()?;
        Some(Self {
            mode: packet.mode(),
            bandwidth: packet.bandwidth(),
            channels: packet.channels(),
            frame_lens: packet.frames().map(<[u8]>::len).collect(),
        })
    }
}

/// A decoder's state as its getters report it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderState {
    /// The range coder state after the last decode.
    pub final_range: u32,
    /// The duration of the last packet, in samples per channel.
    pub last_packet_duration: i32,
    /// The bandwidth of the last packet.
    pub bandwidth: i32,
    /// The pitch period of the last frame.
    pub pitch: i32,
    /// The output gain in Q8 dB.
    pub gain: i32,
    /// The output sample rate.
    pub sample_rate: i32,
    /// The decoder complexity.
    pub complexity: i32,
    /// 1 if stereo phase inversion is disabled.
    pub phase_inversion_disabled: i32,
    /// 1 if packet extensions are ignored.
    pub ignore_extensions: i32,
    /// 1 if the OSCE bandwidth extension is enabled.
    #[cfg(feature = "osce")]
    pub osce_bwe: i32,
}

impl DecoderState {
    fn from_rust<A: Reference>(decoder: &Decoder<A>) -> Self {
        Self {
            final_range: decoder.final_range(),
            last_packet_duration: saturate(decoder.last_packet_duration()),
            bandwidth: decoder.bandwidth().map_or(0, i32::from),
            pitch: saturate(decoder.pitch()),
            gain: i32::from(decoder.gain()),
            sample_rate: i32::from(decoder.sample_rate()),
            complexity: i32::from(decoder.complexity().get()),
            phase_inversion_disabled: i32::from(decoder.phase_inversion()),
            ignore_extensions: i32::from(decoder.extensions()),
            #[cfg(feature = "osce")]
            osce_bwe: as_float(decoder)
                .map_or(i32::MIN, |decoder: &Decoder| i32::from(decoder.osce_bwe())),
        }
    }

    fn from_c(decoder: &mut CDecoder) -> Self {
        Self {
            final_range: decoder.final_range(),
            last_packet_duration: decoder.get(OPUS_GET_LAST_PACKET_DURATION_REQUEST),
            bandwidth: decoder.get(OPUS_GET_BANDWIDTH_REQUEST),
            pitch: decoder.get(OPUS_GET_PITCH_REQUEST),
            gain: decoder.get(OPUS_GET_GAIN_REQUEST),
            sample_rate: decoder.get(OPUS_GET_SAMPLE_RATE_REQUEST),
            complexity: decoder.get(OPUS_GET_COMPLEXITY_REQUEST),
            phase_inversion_disabled: decoder.get(OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST),
            ignore_extensions: decoder.get(OPUS_GET_IGNORE_EXTENSIONS_REQUEST),
            #[cfg(feature = "osce")]
            osce_bwe: decoder.get(OPUS_GET_OSCE_BWE_REQUEST),
        }
    }
}

/// A difference between opurs and C.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Divergence {
    /// Creation returned different status codes on the two sides.
    Creation {
        /// The opurs status code.
        rust: i32,
        /// The C status code.
        c: i32,
    },
    /// An operation returned different values or error codes.
    ReturnCode {
        /// The opurs return value.
        rust: i32,
        /// The C return value.
        c: i32,
    },
    /// The first differing output sample, as raw bits.
    Sample {
        /// The interleaved sample index.
        index: usize,
        /// The opurs sample bits.
        rust: u32,
        /// The C sample bits.
        c: u32,
    },
    /// The first differing byte of an encoded packet.
    Byte {
        /// The byte index.
        index: usize,
        /// The opurs byte.
        rust: u8,
        /// The C byte.
        c: u8,
    },
    /// Two encoders returned different packets.
    Packet {
        /// The opurs packet.
        rust: PacketShape,
        /// The C packet.
        c: PacketShape,
    },
    /// The decoder getters reported different state after an operation.
    DecoderState {
        /// The opurs state.
        rust: DecoderState,
        /// The C state.
        c: DecoderState,
    },
    /// The encoder getters reported different state after an operation.
    EncoderState {
        /// The opurs state.
        rust: Box<EncoderState>,
        /// The C state.
        c: Box<EncoderState>,
    },
    /// The first differing value of the state an encoder keeps between packets, as raw bits.
    #[cfg(feature = "hot-functions")]
    PrivateEncoderState {
        /// The field.
        field: &'static str,
        /// The index in the field.
        index: usize,
        /// The opurs value.
        rust: u32,
        /// The C value.
        c: u32,
    },
    /// A packet query returned different values.
    Query {
        /// The query.
        query: Query,
        /// The opurs value.
        rust: i32,
        /// The C value.
        c: i32,
    },
    /// A parser reported different layouts or error codes.
    Parse {
        /// The parser.
        parser: Parser,
        /// The opurs layout or error code.
        rust: Result<PacketLayout, i32>,
        /// The C layout or error code.
        c: Result<PacketLayout, i32>,
    },
    /// The encoders chose different stream layouts.
    StreamLayout {
        /// The opurs layout.
        rust: Box<StreamLayout>,
        /// The C layout.
        c: Box<StreamLayout>,
    },
    /// The multistream or projection encoder getters reported different state.
    MultistreamEncoderState {
        /// The opurs state.
        rust: Box<MultistreamEncoderState>,
        /// The C state.
        c: Box<MultistreamEncoderState>,
    },
    /// The multistream or projection decoder getters reported different state.
    MultistreamDecoderState {
        /// The opurs state.
        rust: MultistreamDecoderState,
        /// The C state.
        c: MultistreamDecoderState,
    },
    /// The custom encoder getters reported different state.
    CustomEncoderState {
        /// The opurs state.
        rust: CustomEncoderState,
        /// The C state.
        c: CustomEncoderState,
    },
    /// The custom decoder getters reported different state.
    CustomDecoderState {
        /// The opurs state.
        rust: CustomDecoderState,
        /// The C state.
        c: CustomDecoderState,
    },
    /// A DRED parse reported different `dred_end` values.
    DredEnd {
        /// The opurs value.
        rust: i32,
        /// The C value.
        c: i32,
    },
    /// opurs has the operation only with [`Float`].
    #[cfg(feature = "dred")]
    NeedsFloat,
    /// The extension parser returned different extensions or error codes.
    Extensions {
        /// The opurs extensions or error code.
        rust: Result<Vec<ExtensionData>, i32>,
        /// The C extensions or error code.
        c: Result<Vec<ExtensionData>, i32>,
    },
}

/// An opurs decoder and a C decoder fed the same operations.
#[derive(Debug)]
pub struct DecoderPair<A: Reference = Float> {
    rust: Box<Decoder<A>>,
    c: CDecoder,
    channels: usize,
    #[cfg(feature = "dred")]
    dred: DredPair,
    /// The blobs given to C, which reads the weights in place.
    #[cfg(all(
        any(feature = "deep-plc", feature = "osce"),
        not(feature = "builtin-weights")
    ))]
    dnn_blobs: Vec<Vec<u8>>,
}

impl DecoderPair {
    /// Creates both decoders with floating-point arithmetic.
    pub fn new(sample_rate: SampleRate, channels: Channels) -> Result<Self, Divergence> {
        Self::with_arithmetic(Float, sample_rate, channels)
    }

    /// Loads the models of `blob` on both sides and compares the results.
    #[cfg(all(
        any(feature = "deep-plc", feature = "osce"),
        not(feature = "builtin-weights")
    ))]
    pub fn set_dnn_blob(&mut self, blob: Vec<u8>) -> Result<(), Divergence> {
        assert!(blob.is_empty() || blob.as_ptr().cast::<f32>().is_aligned());
        let rust = self.rust.set_dnn_blob(&blob);
        // SAFETY: the decoder belongs to the library and lives until drop. This request's handler
        // reads a pointer and a length, and `blob` holds that many bytes, is aligned for the floats
        // in it, and stays in `self.dnn_blobs` as long as the decoder keeps pointers into it.
        let c = unsafe {
            (self.c.library.opus_decoder_ctl)(
                self.c.decoder.as_ptr(),
                OPUS_SET_DNN_BLOB_REQUEST,
                blob.as_ptr(),
                saturate(blob.len()),
            )
        };
        self.dnn_blobs.push(blob);
        compare_codes(rust.map_or_else(i32::from, |()| OPUS_OK), c)
    }

    /// Loads the DRED decoder model of `blob` on both sides and compares the results.
    #[cfg(all(feature = "dred", not(feature = "builtin-weights")))]
    pub fn set_dred_dnn_blob(&mut self, blob: Vec<u8>) -> Result<(), Divergence> {
        self.dred.set_dnn_blob(blob)
    }
}

impl<A: Reference> DecoderPair<A> {
    /// Creates both decoders.
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        channels: Channels,
    ) -> Result<Self, Divergence> {
        let rust = Decoder::with_arithmetic(arithmetic, sample_rate, channels).map(Box::new);
        let c = CDecoder::new(A::C, sample_rate.into(), channels.into());
        match (rust, c) {
            (Ok(rust), Ok(c)) => Ok(Self {
                rust,
                c,
                channels: if channels == Channels::Mono { 1 } else { 2 },
                #[cfg(feature = "dred")]
                dred: DredPair::new()?,
                #[cfg(all(
                    any(feature = "deep-plc", feature = "osce"),
                    not(feature = "builtin-weights")
                ))]
                dnn_blobs: Vec::new(),
            }),
            (rust, c) => Err(Divergence::Creation {
                rust: rust.map_or_else(i32::from, |_| OPUS_OK),
                c: c.map_or_else(|code| code, |_| OPUS_OK),
            }),
        }
    }

    /// Applies `op` to both decoders and compares results and state.
    pub fn apply(&mut self, op: &DecoderOp) -> Result<(), Divergence> {
        Self::apply_to_both(
            &mut self.rust,
            &mut self.c,
            self.channels,
            #[cfg(feature = "dred")]
            &mut self.dred,
            op,
        )?;
        let rust = DecoderState::from_rust(&self.rust);
        let c = DecoderState::from_c(&mut self.c);
        if rust == c {
            Ok(())
        } else {
            Err(Divergence::DecoderState { rust, c })
        }
    }

    /// Returns the duration of the last packet in samples per channel.
    ///
    /// [`apply`](Self::apply) compares this value on both sides, so it is read from opurs.
    #[must_use]
    pub fn last_packet_duration(&self) -> i32 {
        saturate(self.rust.last_packet_duration())
    }

    /// Applies `op` to both decoders and compares the results.
    fn apply_to_both(
        rust: &mut Decoder<A>,
        c: &mut CDecoder,
        channels: usize,
        #[cfg(feature = "dred")] dred: &mut DredPair,
        op: &DecoderOp,
    ) -> Result<(), Divergence> {
        match op {
            DecoderOp::Decode {
                packet,
                part,
                format,
                frame_size,
            } => Self::decode(rust, c, channels, packet, *part, *format, *frame_size),
            #[cfg(feature = "dred")]
            DecoderOp::DredParse {
                packet,
                max_dred_samples,
                sampling_rate,
                processing,
            } => dred.parse(packet, *max_dred_samples, *sampling_rate, *processing),
            #[cfg(feature = "dred")]
            DecoderOp::DredProcess => dred.process(),
            #[cfg(feature = "dred")]
            DecoderOp::DredDecode {
                dred_offset,
                format,
                frame_size,
            } => {
                let rust = as_float_mut(rust).ok_or(Divergence::NeedsFloat)?;
                DecoderPair::dred_decode(
                    rust,
                    c,
                    channels,
                    dred,
                    *dred_offset,
                    *format,
                    *frame_size,
                )
            }
            control => control_decoder(rust, c, control),
        }
    }

    /// Decodes on both sides and compares return values and output samples.
    ///
    /// Also compares the number of samples each side counts in the packet.
    ///
    /// The C decoder writes up to `frame_size * channels` samples, so every output buffer
    /// holds that many.
    fn decode(
        rust_decoder: &mut Decoder<A>,
        c_decoder: &mut CDecoder,
        channels: usize,
        packet: &[u8],
        part: PacketPart,
        format: SampleFormat,
        frame_size: u16,
    ) -> Result<(), Divergence> {
        let len = usize::from(frame_size) * channels;
        let frame_size = i32::from(frame_size);
        let data = if packet.is_empty() {
            ptr::null()
        } else {
            packet.as_ptr()
        };
        let data_len = i32::try_from(packet.len()).unwrap_or(i32::MAX);
        let decode_fec = i32::from(part == PacketPart::Fec);
        let input = match part {
            _ if packet.is_empty() => Input::Lost,
            PacketPart::Fec => Input::Fec(packet),
            PacketPart::Audio => Input::Packet(packet),
        };
        let decoder = c_decoder.decoder.as_ptr();
        let counted = to_status(count_samples(packet, rust_decoder.sample_rate()));
        // SAFETY: `decoder` belongs to the library and is live as long as `c_decoder` is borrowed,
        // and `data` is null or covers `data_len` bytes of `packet`. C reads no byte if `data_len`
        // is 0, as it is where `data` is null.
        let c_counted =
            unsafe { (c_decoder.library.opus_decoder_get_nb_samples)(decoder, data, data_len) };
        compare_query(Query::DecoderSampleCount, counted, c_counted)?;
        match format {
            SampleFormat::I16 => {
                let mut rust = vec![0i16; len];
                let mut c = vec![0i16; len];
                let rust_ret = to_status(rust_decoder.decode(input, &mut rust));
                // SAFETY: `decoder` belongs to the library and is live as long as `c_decoder` is
                // borrowed, `data` is null or covers `data_len` bytes of `packet`, and `c` holds
                // the `frame_size * channels` samples C may write.
                let c_ret = unsafe {
                    (c_decoder.library.opus_decode)(
                        decoder,
                        data,
                        data_len,
                        c.as_mut_ptr(),
                        frame_size,
                        decode_fec,
                    )
                };
                compare_output(rust_ret, c_ret, &rust, &c, channels, |s| {
                    u32::from(s.cast_unsigned())
                })
            }
            SampleFormat::I24 => {
                let mut rust = vec![0i32; len];
                let mut c = vec![0i32; len];
                let rust_ret = to_status(rust_decoder.decode24(input, &mut rust));
                // SAFETY: `decoder` belongs to the library and is live as long as `c_decoder` is
                // borrowed, `data` is null or covers `data_len` bytes of `packet`, and `c` holds
                // the `frame_size * channels` samples C may write.
                let c_ret = unsafe {
                    (c_decoder.library.opus_decode24)(
                        decoder,
                        data,
                        data_len,
                        c.as_mut_ptr(),
                        frame_size,
                        decode_fec,
                    )
                };
                compare_output(rust_ret, c_ret, &rust, &c, channels, i32::cast_unsigned)
            }
            SampleFormat::F32 => {
                let mut rust = vec![0f32; len];
                let mut c = vec![0f32; len];
                let rust_ret = to_status(rust_decoder.decode_float(input, &mut rust));
                // SAFETY: `decoder` belongs to the library and is live as long as `c_decoder` is
                // borrowed, `data` is null or covers `data_len` bytes of `packet`, and `c` holds
                // the `frame_size * channels` samples C may write.
                let c_ret = unsafe {
                    (c_decoder.library.opus_decode_float)(
                        decoder,
                        data,
                        data_len,
                        c.as_mut_ptr(),
                        frame_size,
                        decode_fec,
                    )
                };
                compare_output(rust_ret, c_ret, &rust, &c, channels, f32::to_bits)
            }
        }
    }
}

/// Applies the control or reset `op` to both decoders and compares the results.
///
/// Does nothing for an operation that decodes or parses.
fn control_decoder<A: Reference>(
    rust: &mut Decoder<A>,
    c: &mut CDecoder,
    op: &DecoderOp,
) -> Result<(), Divergence> {
    match op {
        DecoderOp::SetGain(gain) => compare_codes(
            set_or_reject(i16::try_from(*gain).map_err(|_| Error::BadArg), |gain| {
                rust.set_gain(gain);
            }),
            c.set(OPUS_SET_GAIN_REQUEST, *gain),
        ),
        DecoderOp::SetComplexity(complexity) => compare_codes(
            set_or_reject(narrow::<Complexity>(*complexity), |complexity| {
                rust.set_complexity(complexity);
            }),
            c.set(OPUS_SET_COMPLEXITY_REQUEST, *complexity),
        ),
        DecoderOp::SetPhaseInversionDisabled(flag) => compare_codes(
            set_or_reject(PhaseInversion::try_from(*flag), |phase_inversion| {
                rust.set_phase_inversion(phase_inversion);
            }),
            c.set(OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, *flag),
        ),
        DecoderOp::SetIgnoreExtensions(flag) => compare_codes(
            set_or_reject(Extensions::try_from(*flag), |extensions| {
                rust.set_extensions(extensions);
            }),
            c.set(OPUS_SET_IGNORE_EXTENSIONS_REQUEST, *flag),
        ),
        #[cfg(feature = "osce")]
        DecoderOp::SetOsceBwe(flag) => compare_codes(
            as_float_mut(rust).map_or(OPUS_UNIMPLEMENTED, |rust: &mut Decoder| {
                set_or_reject(OsceBwe::try_from(*flag), |bwe| rust.set_osce_bwe(bwe))
            }),
            c.set(OPUS_SET_OSCE_BWE_REQUEST, *flag),
        ),
        DecoderOp::Reset => {
            rust.reset();
            compare_codes(OPUS_OK, c.reset())
        }
        DecoderOp::Decode { .. } => Ok(()),
        #[cfg(feature = "dred")]
        DecoderOp::DredParse { .. } | DecoderOp::DredProcess | DecoderOp::DredDecode { .. } => {
            Ok(())
        }
    }
}

#[cfg(feature = "dred")]
impl DecoderPair {
    /// Conceals from the DRED state on both sides and compares return values and samples.
    fn dred_decode(
        rust_decoder: &mut Decoder,
        c_decoder: &mut CDecoder,
        channels: usize,
        dred: &DredPair,
        offset: usize,
        format: SampleFormat,
        frame_size: u16,
    ) -> Result<(), Divergence> {
        let len = usize::from(frame_size) * channels;
        let frame_size = i32::from(frame_size);
        let decoder = c_decoder.decoder.as_ptr();
        let rust_dred = &dred.rust;
        let dred = dred.c.dred.as_ptr();
        let dred_offset = saturate(offset);
        match format {
            SampleFormat::I16 => {
                let mut rust = vec![0i16; len];
                let mut c = vec![0i16; len];
                let rust_ret = to_status(rust_decoder.decode_dred(rust_dred, offset, &mut rust));
                // SAFETY: `decoder` and `dred` belong to the library with `Float`, as
                // `rust_decoder` has it, and are live as long as their owners are borrowed, and `c`
                // holds the `frame_size * channels` samples C may write.
                let c_ret = unsafe {
                    c::opus_decoder_dred_decode(
                        decoder,
                        dred,
                        dred_offset,
                        c.as_mut_ptr(),
                        frame_size,
                    )
                };
                compare_output(rust_ret, c_ret, &rust, &c, channels, |s| {
                    u32::from(s.cast_unsigned())
                })
            }
            SampleFormat::I24 => {
                let mut rust = vec![0i32; len];
                let mut c = vec![0i32; len];
                let rust_ret = to_status(rust_decoder.decode_dred24(rust_dred, offset, &mut rust));
                // SAFETY: `decoder` and `dred` belong to the library with `Float`, as
                // `rust_decoder` has it, and are live as long as their owners are borrowed, and `c`
                // holds the `frame_size * channels` samples C may write.
                let c_ret = unsafe {
                    c::opus_decoder_dred_decode24(
                        decoder,
                        dred,
                        dred_offset,
                        c.as_mut_ptr(),
                        frame_size,
                    )
                };
                compare_output(rust_ret, c_ret, &rust, &c, channels, i32::cast_unsigned)
            }
            SampleFormat::F32 => {
                let mut rust = vec![0f32; len];
                let mut c = vec![0f32; len];
                let rust_ret =
                    to_status(rust_decoder.decode_dred_float(rust_dred, offset, &mut rust));
                // SAFETY: `decoder` and `dred` belong to the library with `Float`, as
                // `rust_decoder` has it, and are live as long as their owners are borrowed, and `c`
                // holds the `frame_size * channels` samples C may write.
                let c_ret = unsafe {
                    c::opus_decoder_dred_decode_float(
                        decoder,
                        dred,
                        dred_offset,
                        c.as_mut_ptr(),
                        frame_size,
                    )
                };
                compare_output(rust_ret, c_ret, &rust, &c, channels, f32::to_bits)
            }
        }
    }
}

/// An opurs DRED decoder and state, and their C counterparts.
#[cfg(feature = "dred")]
#[derive(Debug)]
struct DredPair {
    rust_decoder: DredDecoder,
    rust: Dred,
    c: CDredDecoder,
    /// The blobs given to C, which reads the weights in place.
    #[cfg(not(feature = "builtin-weights"))]
    dnn_blobs: Vec<Vec<u8>>,
}

#[cfg(feature = "dred")]
impl DredPair {
    /// Creates both DRED decoders, each loading its built-in model when it has one.
    fn new() -> Result<Self, Divergence> {
        let rust_decoder = DredDecoder::new().map_err(|error| Divergence::Creation {
            rust: i32::from(error),
            c: OPUS_OK,
        })?;
        let c = CDredDecoder::new().map_err(|code| Divergence::Creation {
            rust: OPUS_OK,
            c: code,
        })?;
        Ok(Self {
            rust_decoder,
            rust: Dred::new(),
            c,
            #[cfg(not(feature = "builtin-weights"))]
            dnn_blobs: Vec::new(),
        })
    }

    #[cfg(not(feature = "builtin-weights"))]
    fn set_dnn_blob(&mut self, blob: Vec<u8>) -> Result<(), Divergence> {
        assert!(blob.is_empty() || blob.as_ptr().cast::<f32>().is_aligned());
        let rust = to_status(self.rust_decoder.set_dnn_blob(&blob).map(|()| OPUS_OK));
        // SAFETY: the DRED decoder lives until drop. This request's handler reads a pointer and a
        // length, and `blob` holds that many bytes, is aligned for the floats in it, and stays in
        // `self.dnn_blobs` as long as the decoder keeps pointers into it.
        let c = unsafe {
            c::opus_dred_decoder_ctl(
                self.c.decoder.as_ptr(),
                OPUS_SET_DNN_BLOB_REQUEST,
                blob.as_ptr(),
                c_len(&blob),
            )
        };
        self.dnn_blobs.push(blob);
        compare_codes(rust, c)
    }

    fn parse(
        &mut self,
        packet: &[u8],
        max_dred_samples: usize,
        sampling_rate: SampleRate,
        processing: Processing,
    ) -> Result<(), Divergence> {
        let rust = self.rust_decoder.parse(
            packet,
            max_dred_samples,
            sampling_rate,
            processing,
            &mut self.rust,
        );
        let (rust, rust_end) = match rust {
            Ok(span) => (saturate(span.available), saturate(span.end)),
            Err(error) => (i32::from(error), i32::MIN),
        };
        let mut c_end = i32::MIN;
        let len = i32::try_from(packet.len()).unwrap_or(i32::MAX);
        // SAFETY: both C objects live until drop, `packet` covers `len` bytes, and `c_end` is a
        // live `int` the call may write.
        let c = unsafe {
            c::opus_dred_parse(
                self.c.decoder.as_ptr(),
                self.c.dred.as_ptr(),
                packet.as_ptr(),
                len,
                saturate(max_dred_samples),
                i32::from(sampling_rate),
                &raw mut c_end,
                i32::from(processing == Processing::Deferred),
            )
        };
        compare_codes(rust, c)?;
        if rust_end == c_end {
            Ok(())
        } else {
            Err(Divergence::DredEnd {
                rust: rust_end,
                c: c_end,
            })
        }
    }

    fn process(&mut self) -> Result<(), Divergence> {
        let rust = to_status(self.rust_decoder.process(&mut self.rust).map(|()| OPUS_OK));
        let dred = self.c.dred.as_ptr();
        // SAFETY: both C objects live until drop, and C permits the same state as source and
        // destination.
        let c = unsafe { c::opus_dred_process(self.c.decoder.as_ptr(), dred, dred) };
        compare_codes(rust, c)
    }
}

/// A C DRED decoder with its DRED state, freed on drop.
#[cfg(feature = "dred")]
#[derive(Debug)]
struct CDredDecoder {
    decoder: NonNull<c::OpusDREDDecoder>,
    dred: NonNull<c::OpusDRED>,
}

#[cfg(feature = "dred")]
impl CDredDecoder {
    fn new() -> Result<Self, i32> {
        let mut error = OPUS_OK;
        // SAFETY: `error` is a live `i32` the call writes its status into.
        let decoder = unsafe { c::opus_dred_decoder_create(&raw mut error) };
        let decoder = NonNull::new(decoder).ok_or(error)?;
        // SAFETY: `error` is a live `i32` the call writes its status into.
        let dred = unsafe { c::opus_dred_alloc(&raw mut error) };
        let Some(dred) = NonNull::new(dred) else {
            // SAFETY: `decoder` comes from `opus_dred_decoder_create` and is not used again.
            unsafe { c::opus_dred_decoder_destroy(decoder.as_ptr()) };
            return Err(error);
        };
        // SAFETY: `opus_dred_get_size` reports the size of the allocation `dred` points to.
        // C leaves the state uninitialized, so zeroing it matches `Dred::new`.
        unsafe {
            let size = usize::try_from(c::opus_dred_get_size()).unwrap_or(0);
            ptr::write_bytes(dred.as_ptr().cast::<u8>(), 0, size);
        }
        Ok(Self { decoder, dred })
    }
}

#[cfg(feature = "dred")]
impl Drop for CDredDecoder {
    fn drop(&mut self) {
        // SAFETY: both pointers come from their C allocators, and `drop` runs once, so each is
        // freed exactly once and never used afterwards.
        unsafe {
            c::opus_dred_free(self.dred.as_ptr());
            c::opus_dred_decoder_destroy(self.decoder.as_ptr());
        }
    }
}

/// A C decoder, destroyed on drop.
#[derive(Debug)]
struct CDecoder {
    library: &'static Library,
    decoder: NonNull<c::OpusDecoder>,
}

impl CDecoder {
    fn new(library: &'static Library, sample_rate: i32, channels: i32) -> Result<Self, i32> {
        let mut error = OPUS_OK;
        // SAFETY: `error` is a live `i32` the call writes its status into.
        let decoder =
            unsafe { (library.opus_decoder_create)(sample_rate, channels, &raw mut error) };
        let decoder = NonNull::new(decoder).ok_or(error)?;
        Ok(Self { library, decoder })
    }

    /// Applies a decoder control whose C handler reads one `opus_int32`.
    fn set(&mut self, request: i32, value: i32) -> i32 {
        // SAFETY: the decoder belongs to the library and lives until drop, and every caller passes
        // a request with a handler reading exactly one `opus_int32`, given as `value`.
        unsafe { (self.library.opus_decoder_ctl)(self.decoder.as_ptr(), request, value) }
    }

    /// Returns a decoder control value, or `i32::MIN` if the control fails.
    ///
    /// The C handler of `request` must write one `opus_int32` through its pointer argument.
    fn get(&mut self, request: i32) -> i32 {
        let mut value = i32::MIN;
        // SAFETY: the decoder belongs to the library and lives until drop, and every caller passes
        // a request with a handler writing exactly one `opus_int32` through the pointer to the
        // local `value`.
        unsafe { (self.library.opus_decoder_ctl)(self.decoder.as_ptr(), request, &raw mut value) };
        value
    }

    fn final_range(&mut self) -> u32 {
        let mut value = 0u32;
        // SAFETY: the decoder belongs to the library and lives until drop, and this request's
        // handler writes exactly one `opus_uint32` through the pointer to the local `value`.
        unsafe {
            (self.library.opus_decoder_ctl)(
                self.decoder.as_ptr(),
                OPUS_GET_FINAL_RANGE_REQUEST,
                &raw mut value,
            )
        };
        value
    }

    fn reset(&mut self) -> i32 {
        // SAFETY: the decoder belongs to the library and lives until drop, and this request's
        // handler reads no argument.
        unsafe { (self.library.opus_decoder_ctl)(self.decoder.as_ptr(), OPUS_RESET_STATE) }
    }
}

impl Drop for CDecoder {
    fn drop(&mut self) {
        // SAFETY: the pointer comes from `opus_decoder_create` of the same library, and `drop` runs
        // once, so the decoder is destroyed exactly once and never used afterwards.
        unsafe { (self.library.opus_decoder_destroy)(self.decoder.as_ptr()) };
    }
}

/// An encoder control with the raw value C receives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderControl {
    /// The `OPUS_SET_APPLICATION` request.
    Application(i32),
    /// The `OPUS_SET_BITRATE` request.
    Bitrate(i32),
    /// The `OPUS_SET_COMPLEXITY` request.
    Complexity(i32),
    /// The `OPUS_SET_SIGNAL` request.
    Signal(i32),
    /// The `OPUS_SET_BANDWIDTH` request.
    Bandwidth(i32),
    /// The `OPUS_SET_MAX_BANDWIDTH` request.
    MaxBandwidth(i32),
    /// The `OPUS_SET_VBR` request.
    Vbr(i32),
    /// The `OPUS_SET_VBR_CONSTRAINT` request.
    VbrConstraint(i32),
    /// The `OPUS_SET_FORCE_CHANNELS` request.
    ForceChannels(i32),
    /// The `OPUS_SET_INBAND_FEC` request.
    InbandFec(i32),
    /// The `OPUS_SET_PACKET_LOSS_PERC` request.
    PacketLossPerc(i32),
    /// The `OPUS_SET_DTX` request.
    Dtx(i32),
    /// The `OPUS_SET_LSB_DEPTH` request.
    LsbDepth(i32),
    /// The `OPUS_SET_EXPERT_FRAME_DURATION` request.
    ExpertFrameDuration(i32),
    /// The `OPUS_SET_PREDICTION_DISABLED` request.
    PredictionDisabled(i32),
    /// The `OPUS_SET_PHASE_INVERSION_DISABLED` request.
    PhaseInversionDisabled(i32),
    /// The private `OPUS_SET_FORCE_MODE` request.
    ForceMode(i32),
    /// The `OPUS_SET_DRED_DURATION` request.
    #[cfg(feature = "dred")]
    DredDuration(i32),
    /// The `OPUS_SET_QEXT` request.
    #[cfg(feature = "qext")]
    Qext(i32),
}

impl EncoderControl {
    /// Returns the C request and its value.
    fn request(self) -> (i32, i32) {
        match self {
            Self::Application(v) => (OPUS_SET_APPLICATION_REQUEST, v),
            Self::Bitrate(v) => (OPUS_SET_BITRATE_REQUEST, v),
            Self::Complexity(v) => (OPUS_SET_COMPLEXITY_REQUEST, v),
            Self::Signal(v) => (OPUS_SET_SIGNAL_REQUEST, v),
            Self::Bandwidth(v) => (OPUS_SET_BANDWIDTH_REQUEST, v),
            Self::MaxBandwidth(v) => (OPUS_SET_MAX_BANDWIDTH_REQUEST, v),
            Self::Vbr(v) => (OPUS_SET_VBR_REQUEST, v),
            Self::VbrConstraint(v) => (OPUS_SET_VBR_CONSTRAINT_REQUEST, v),
            Self::ForceChannels(v) => (OPUS_SET_FORCE_CHANNELS_REQUEST, v),
            Self::InbandFec(v) => (OPUS_SET_INBAND_FEC_REQUEST, v),
            Self::PacketLossPerc(v) => (OPUS_SET_PACKET_LOSS_PERC_REQUEST, v),
            Self::Dtx(v) => (OPUS_SET_DTX_REQUEST, v),
            Self::LsbDepth(v) => (OPUS_SET_LSB_DEPTH_REQUEST, v),
            Self::ExpertFrameDuration(v) => (OPUS_SET_EXPERT_FRAME_DURATION_REQUEST, v),
            Self::PredictionDisabled(v) => (OPUS_SET_PREDICTION_DISABLED_REQUEST, v),
            Self::PhaseInversionDisabled(v) => (OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, v),
            Self::ForceMode(v) => (OPUS_SET_FORCE_MODE_REQUEST, v),
            #[cfg(feature = "dred")]
            Self::DredDuration(v) => (OPUS_SET_DRED_DURATION_REQUEST, v),
            #[cfg(feature = "qext")]
            Self::Qext(v) => (OPUS_SET_QEXT_REQUEST, v),
        }
    }
}

/// A buffer of interleaved samples in one of the encode API's formats.
#[derive(Clone, Debug)]
pub enum Pcm {
    /// 16-bit integers for `encode` and `opus_encode`.
    I16(Vec<i16>),
    /// 24-bit integers in `i32` for `encode24` and `opus_encode24`.
    I24(Vec<i32>),
    /// Floats for `encode_float` and `opus_encode_float`.
    F32(Vec<f32>),
}

impl Pcm {
    /// Returns the number of interleaved samples.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::I16(samples) => samples.len(),
            Self::I24(samples) => samples.len(),
            Self::F32(samples) => samples.len(),
        }
    }

    /// Returns whether there are no samples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Replaces the sample at `index` with the one of `bits`, or does nothing past the end.
    ///
    /// 16-bit samples take the low half of `bits`.
    pub fn set_bits(&mut self, index: usize, bits: u32) {
        match self {
            Self::I16(samples) => {
                if let Some(sample) = samples.get_mut(index) {
                    *sample = bits as i16;
                }
            }
            Self::I24(samples) => {
                if let Some(sample) = samples.get_mut(index) {
                    *sample = bits.cast_signed();
                }
            }
            Self::F32(samples) => {
                if let Some(sample) = samples.get_mut(index) {
                    *sample = f32::from_bits(bits);
                }
            }
        }
    }
}

/// An operation on an encoder.
#[derive(Clone, Debug)]
pub enum EncoderOp {
    /// Encodes `pcm` into at most `max_bytes` bytes. The length of `pcm` sets the frame size.
    Encode {
        /// The input samples.
        pcm: Pcm,
        /// The size of the output buffer.
        max_bytes: u16,
    },
    /// Applies an encoder control.
    Set(EncoderControl),
    /// Resets the encoder state.
    Reset,
}

/// An encoder's state as its getters report it, with C's integer encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderState {
    /// The application.
    pub application: i32,
    /// The input sample rate.
    pub sample_rate: i32,
    /// The bitrate in bits per second.
    pub bitrate: i32,
    /// The complexity.
    pub complexity: i32,
    /// The signal type, or `OPUS_AUTO`.
    pub signal: i32,
    /// The bandwidth of the last packet.
    pub bandwidth: i32,
    /// The maximum bandwidth.
    pub max_bandwidth: i32,
    /// 1 if VBR is on.
    pub vbr: i32,
    /// 1 if VBR is constrained.
    pub vbr_constraint: i32,
    /// The forced channel count, or `OPUS_AUTO`.
    pub force_channels: i32,
    /// The in-band FEC setting.
    pub inband_fec: i32,
    /// The expected packet loss in percent.
    pub packet_loss_perc: i32,
    /// 1 if DTX is on.
    pub dtx: i32,
    /// The input bit depth.
    pub lsb_depth: i32,
    /// The expert frame duration setting.
    pub expert_frame_duration: i32,
    /// 1 if prediction is disabled.
    pub prediction_disabled: i32,
    /// 1 if stereo phase inversion is disabled.
    pub phase_inversion_disabled: i32,
    /// The lookahead in samples.
    pub lookahead: i32,
    /// 1 if the last packet was a DTX frame.
    pub in_dtx: i32,
    /// The range coder state after the last encode.
    pub final_range: u32,
    /// The DRED duration in 10 ms frames.
    #[cfg(feature = "dred")]
    pub dred_duration: i32,
    /// 1 if QEXT is enabled.
    #[cfg(feature = "qext")]
    pub qext: i32,
}

impl EncoderState {
    fn from_rust<A: Reference>(encoder: &Encoder<A>, vbr: VbrFlags) -> Self {
        let rate_control = encoder.rate_control();
        #[cfg(any(feature = "dred", feature = "qext"))]
        let float: Option<&Encoder> = as_float(encoder);
        Self {
            application: i32::from(encoder.application()),
            sample_rate: i32::from(encoder.sample_rate()),
            bitrate: saturate(encoder.bitrate()),
            complexity: i32::from(encoder.complexity().get()),
            signal: encoder.signal().map_or(OPUS_AUTO, i32::from),
            bandwidth: i32::from(encoder.bandwidth()),
            max_bandwidth: i32::from(encoder.max_bandwidth()),
            vbr: i32::from(rate_control != RateControl::Cbr),
            vbr_constraint: vbr.constraint_of(rate_control),
            force_channels: encoder.force_channels().map_or(OPUS_AUTO, i32::from),
            inband_fec: i32::from(encoder.inband_fec()),
            packet_loss_perc: i32::from(encoder.packet_loss().get()),
            dtx: i32::from(encoder.dtx()),
            lsb_depth: i32::from(encoder.lsb_depth().get()),
            expert_frame_duration: encoder
                .frame_duration()
                .map_or(OPUS_FRAMESIZE_ARG, i32::from),
            prediction_disabled: i32::from(encoder.prediction()),
            phase_inversion_disabled: i32::from(encoder.phase_inversion()),
            lookahead: saturate(encoder.lookahead()),
            in_dtx: i32::from(encoder.in_dtx()),
            final_range: encoder.final_range(),
            #[cfg(feature = "dred")]
            dred_duration: float.map_or(i32::MIN, |encoder| encoder.dred_duration().get().into()),
            #[cfg(feature = "qext")]
            qext: float.map_or(i32::MIN, |encoder| encoder.qext().into()),
        }
    }

    fn from_c(encoder: &mut CEncoder) -> Self {
        Self {
            application: encoder.get(OPUS_GET_APPLICATION_REQUEST),
            sample_rate: encoder.get(OPUS_GET_SAMPLE_RATE_REQUEST),
            bitrate: encoder.get(OPUS_GET_BITRATE_REQUEST),
            complexity: encoder.get(OPUS_GET_COMPLEXITY_REQUEST),
            signal: encoder.get(OPUS_GET_SIGNAL_REQUEST),
            bandwidth: encoder.get(OPUS_GET_BANDWIDTH_REQUEST),
            max_bandwidth: encoder.get(OPUS_GET_MAX_BANDWIDTH_REQUEST),
            vbr: encoder.get(OPUS_GET_VBR_REQUEST),
            vbr_constraint: encoder.get(OPUS_GET_VBR_CONSTRAINT_REQUEST),
            force_channels: encoder.get(OPUS_GET_FORCE_CHANNELS_REQUEST),
            inband_fec: encoder.get(OPUS_GET_INBAND_FEC_REQUEST),
            packet_loss_perc: encoder.get(OPUS_GET_PACKET_LOSS_PERC_REQUEST),
            dtx: encoder.get(OPUS_GET_DTX_REQUEST),
            lsb_depth: encoder.get(OPUS_GET_LSB_DEPTH_REQUEST),
            expert_frame_duration: encoder.get(OPUS_GET_EXPERT_FRAME_DURATION_REQUEST),
            prediction_disabled: encoder.get(OPUS_GET_PREDICTION_DISABLED_REQUEST),
            phase_inversion_disabled: encoder.get(OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST),
            lookahead: encoder.get(OPUS_GET_LOOKAHEAD_REQUEST),
            in_dtx: encoder.get(OPUS_GET_IN_DTX_REQUEST),
            final_range: encoder.final_range(),
            #[cfg(feature = "dred")]
            dred_duration: encoder.get(c::OPUS_GET_DRED_DURATION_REQUEST),
            #[cfg(feature = "qext")]
            qext: encoder.get(c::OPUS_GET_QEXT_REQUEST),
        }
    }
}

/// An opurs encoder and a C encoder fed the same operations.
#[derive(Debug)]
pub struct EncoderPair<A: Reference = Float> {
    rust: Box<Encoder<A>>,
    c: CEncoder,
    vbr: VbrFlags,
    last_packet: Vec<u8>,
    /// The blobs given to C, which reads the weights in place.
    #[cfg(all(feature = "dred", not(feature = "builtin-weights")))]
    dnn_blobs: Vec<Vec<u8>>,
}

impl EncoderPair {
    /// Creates both encoders with floating-point arithmetic and compares their state.
    pub fn new(
        sample_rate: SampleRate,
        channels: Channels,
        application: Application,
    ) -> Result<Self, Divergence> {
        Self::with_arithmetic(Float, sample_rate, channels, application)
    }

    /// Loads the DRED encoder model of `blob` on both sides and compares the results.
    #[cfg(all(feature = "dred", not(feature = "builtin-weights")))]
    pub fn set_dnn_blob(&mut self, blob: Vec<u8>) -> Result<(), Divergence> {
        assert!(blob.is_empty() || blob.as_ptr().cast::<f32>().is_aligned());
        let rust = to_status(self.rust.set_dnn_blob(&blob).map(|()| OPUS_OK));
        // SAFETY: the encoder belongs to the library and lives until drop. This request's handler
        // reads a pointer and a length, and `blob` holds that many bytes, is aligned for the floats
        // in it, and stays in `self.dnn_blobs` as long as the encoder keeps pointers into it.
        let c = unsafe {
            (self.c.library.opus_encoder_ctl)(
                self.c.encoder.as_ptr(),
                OPUS_SET_DNN_BLOB_REQUEST,
                blob.as_ptr(),
                c_len(&blob),
            )
        };
        self.dnn_blobs.push(blob);
        compare_codes(rust, c)
    }
}

impl<A: Reference> EncoderPair<A> {
    /// Creates both encoders and compares their state.
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        channels: Channels,
        application: Application,
    ) -> Result<Self, Divergence> {
        let rust = Encoder::with_arithmetic(arithmetic, sample_rate, channels, application);
        let rust = rust.map(Box::new);
        let (rate, app) = (sample_rate.into(), application.into());
        let c = CEncoder::with_library(A::C, rate, channels.into(), app);
        match (rust, c) {
            (Ok(rust), Ok(c)) => {
                let mut pair = Self {
                    rust,
                    c,
                    vbr: VbrFlags::new(1),
                    last_packet: Vec::new(),
                    #[cfg(all(feature = "dred", not(feature = "builtin-weights")))]
                    dnn_blobs: Vec::new(),
                };
                pair.compare_state()?;
                Ok(pair)
            }
            (rust, c) => Err(Divergence::Creation {
                rust: rust.map_or_else(i32::from, |_| OPUS_OK),
                c: c.map_or_else(|code| code, |_| OPUS_OK),
            }),
        }
    }

    /// Returns the last packet, empty before the first and after a failed encode.
    #[must_use]
    pub fn last_packet(&self) -> &[u8] {
        &self.last_packet
    }

    /// Applies `op` to both encoders and compares results and state.
    pub fn apply(&mut self, op: &EncoderOp) -> Result<(), Divergence> {
        let (rust, c) = (&mut self.rust, &mut self.c);
        Self::apply_to_both(rust, c, &mut self.vbr, &mut self.last_packet, op)?;
        self.compare_state()
    }

    /// Applies `op` to both encoders and compares the results.
    ///
    /// An encode replaces `last_packet`, by an empty one if it fails.
    fn apply_to_both(
        rust: &mut Encoder<A>,
        c: &mut CEncoder,
        vbr: &mut VbrFlags,
        last_packet: &mut Vec<u8>,
        op: &EncoderOp,
    ) -> Result<(), Divergence> {
        match op {
            EncoderOp::Encode { pcm, max_bytes } => {
                *last_packet = Self::encode(rust, c, pcm, *max_bytes)?;
                Ok(())
            }
            EncoderOp::Set(control) => {
                let (request, value) = control.request();
                let c = c.set(request, value);
                compare_codes(Self::set_rust(rust, vbr, *control), c)
            }
            EncoderOp::Reset => {
                rust.reset();
                compare_codes(OPUS_OK, c.reset())
            }
        }
    }

    /// Compares the state as the getters report it, and with `Float` any accessible private state.
    fn compare_state(&mut self) -> Result<(), Divergence> {
        #[cfg(feature = "hot-functions")]
        if let Some(rust) = as_float(&*self.rust) {
            // SAFETY: the encoder belongs to the library with `Float` and lives until drop, and
            // nothing changes it during the call.
            unsafe { encoder_state::compare(rust, self.c.encoder) }?;
        }
        let rust = EncoderState::from_rust(&self.rust, self.vbr);
        let c = EncoderState::from_c(&mut self.c);
        if rust == c {
            Ok(())
        } else {
            Err(Divergence::EncoderState {
                rust: Box::new(rust),
                c: Box::new(c),
            })
        }
    }

    /// Applies `control` to the opurs encoder and returns its C status.
    ///
    /// A value without an opurs representation counts as `OPUS_BAD_ARG`.
    fn set_rust(rust: &mut Encoder<A>, vbr: &mut VbrFlags, control: EncoderControl) -> i32 {
        match control {
            EncoderControl::Application(v) => match Application::try_from(v) {
                Ok(application) => to_status(rust.set_application(application).map(|()| OPUS_OK)),
                Err(code) => i32::from(code),
            },
            EncoderControl::Bitrate(v) => {
                set_or_reject(Bitrate::try_from(v), |bitrate| rust.set_bitrate(bitrate))
            }
            EncoderControl::Complexity(v) => set_or_reject(narrow::<Complexity>(v), |complexity| {
                rust.set_complexity(complexity);
            }),
            EncoderControl::Signal(v) if v == OPUS_AUTO => {
                rust.set_signal(None);
                OPUS_OK
            }
            EncoderControl::Signal(v) => match Signal::try_from(v) {
                Ok(signal) => {
                    rust.set_signal(Some(signal));
                    OPUS_OK
                }
                Err(code) => i32::from(code),
            },
            EncoderControl::Bandwidth(v) if v == OPUS_AUTO => {
                rust.set_bandwidth(None);
                OPUS_OK
            }
            EncoderControl::Bandwidth(v) => match Bandwidth::try_from(v) {
                Ok(bandwidth) => {
                    rust.set_bandwidth(Some(bandwidth));
                    OPUS_OK
                }
                Err(code) => i32::from(code),
            },
            EncoderControl::MaxBandwidth(v) => match Bandwidth::try_from(v) {
                Ok(bandwidth) => {
                    rust.set_max_bandwidth(bandwidth);
                    OPUS_OK
                }
                Err(code) => i32::from(code),
            },
            EncoderControl::Vbr(v) => vbr.set_vbr(v, |mode| rust.set_rate_control(mode)),
            EncoderControl::VbrConstraint(v) => {
                vbr.set_constraint(v, |mode| rust.set_rate_control(mode))
            }
            EncoderControl::ForceChannels(v) if v == OPUS_AUTO => {
                to_status(rust.set_force_channels(None).map(|()| OPUS_OK))
            }
            EncoderControl::ForceChannels(v) => match Channels::try_from(v) {
                Ok(channels) => {
                    to_status(rust.set_force_channels(Some(channels)).map(|()| OPUS_OK))
                }
                Err(code) => i32::from(code),
            },
            EncoderControl::InbandFec(v) => {
                set_or_reject(InbandFec::try_from(v), |fec| rust.set_inband_fec(fec))
            }
            EncoderControl::PacketLossPerc(v) => {
                set_or_reject(narrow::<PacketLoss>(v), |loss| rust.set_packet_loss(loss))
            }
            EncoderControl::Dtx(v) => set_or_reject(Dtx::try_from(v), |dtx| rust.set_dtx(dtx)),
            EncoderControl::LsbDepth(v) => {
                set_or_reject(narrow::<LsbDepth>(v), |depth| rust.set_lsb_depth(depth))
            }
            EncoderControl::ExpertFrameDuration(v) => set_or_reject(
                to_option::<FrameDuration>(v, OPUS_FRAMESIZE_ARG),
                |duration| rust.set_frame_duration(duration),
            ),
            EncoderControl::PredictionDisabled(v) => {
                set_or_reject(Prediction::try_from(v), |prediction| {
                    rust.set_prediction(prediction);
                })
            }
            EncoderControl::PhaseInversionDisabled(v) => {
                set_or_reject(PhaseInversion::try_from(v), |phase_inversion| {
                    rust.set_phase_inversion(phase_inversion);
                })
            }
            EncoderControl::ForceMode(v) => {
                set_or_reject(to_option::<Mode>(v, OPUS_AUTO), |mode| {
                    internals::set_force_mode(rust, mode);
                })
            }
            #[cfg(feature = "dred")]
            EncoderControl::DredDuration(v) => {
                as_float_mut(rust).map_or(OPUS_UNIMPLEMENTED, |rust: &mut Encoder| {
                    set_or_reject(narrow::<opurs::DredDuration>(v), |duration| {
                        rust.set_dred_duration(duration);
                    })
                })
            }
            #[cfg(feature = "qext")]
            EncoderControl::Qext(v) => as_float_mut(rust)
                .map_or(OPUS_UNIMPLEMENTED, |rust: &mut Encoder| {
                    set_or_reject(Qext::try_from(v), |qext| rust.set_qext(qext))
                }),
        }
    }

    /// Encodes on both sides, compares return values and packet bytes, and returns the packet.
    fn encode(
        rust_encoder: &mut Encoder<A>,
        c_encoder: &mut CEncoder,
        pcm: &Pcm,
        max_bytes: u16,
    ) -> Result<Vec<u8>, Divergence> {
        let mut rust = vec![0u8; usize::from(max_bytes)];
        let mut c = vec![0u8; usize::from(max_bytes)];
        let rust_ret = match pcm {
            Pcm::I16(samples) => to_status(rust_encoder.encode(samples, &mut rust)),
            Pcm::I24(samples) => to_status(rust_encoder.encode24(samples, &mut rust)),
            Pcm::F32(samples) => to_status(rust_encoder.encode_float(samples, &mut rust)),
        };
        let c_ret = c_encoder.encode_into(pcm, &mut c);
        let shape = |packet: &[u8], len: i32| {
            let len = usize::try_from(len).ok()?;
            PacketShape::parse(&packet[..len])
        };
        if let (Some(rust), Some(c)) = (shape(&rust, rust_ret), shape(&c, c_ret))
            && rust != c
        {
            return Err(Divergence::Packet { rust, c });
        }
        compare_codes(rust_ret, c_ret)?;
        let len = usize::try_from(c_ret).unwrap_or(0);
        compare_bytes(&rust, &c, len)?;
        rust.truncate(len);
        Ok(rust)
    }
}

/// A C encoder producing reference packets.
#[derive(Debug)]
pub struct CEncoder {
    library: &'static Library,
    encoder: NonNull<c::OpusEncoder>,
    channels: usize,
}

impl CEncoder {
    /// Creates an encoder with floating-point arithmetic, or returns the C error code.
    pub fn new(sample_rate: i32, channels: i32, application: i32) -> Result<Self, i32> {
        Self::with_library(Float::C, sample_rate, channels, application)
    }

    /// Creates an encoder of `library`, or returns the C error code.
    fn with_library(
        library: &'static Library,
        sample_rate: i32,
        channels: i32,
        application: i32,
    ) -> Result<Self, i32> {
        let mut error = OPUS_OK;
        // SAFETY: `error` is a live `i32` the call writes its status into.
        let encoder = unsafe {
            (library.opus_encoder_create)(sample_rate, channels, application, &raw mut error)
        };
        let encoder = NonNull::new(encoder).ok_or(error)?;
        let channels = usize::try_from(channels).map_err(|_| OPUS_BAD_ARG)?;
        Ok(Self {
            library,
            encoder,
            channels,
        })
    }

    /// Applies an encoder control taking one integer and returns the C status code.
    ///
    /// A request whose C handler takes anything but one `opus_int32` returns `OPUS_BAD_ARG`
    /// without reaching C.
    pub fn set(&mut self, request: i32, value: i32) -> i32 {
        if !ENCODER_INT_REQUESTS.contains(&request) {
            return OPUS_BAD_ARG;
        }
        // SAFETY: the encoder belongs to the library and lives until drop, and every request in
        // `ENCODER_INT_REQUESTS` has a handler reading exactly one `opus_int32`, given as `value`.
        unsafe { (self.library.opus_encoder_ctl)(self.encoder.as_ptr(), request, value) }
    }

    /// Returns an encoder control value, or `i32::MIN` if the control fails.
    ///
    /// The C handler of `request` must write one `opus_int32` through its pointer argument.
    fn get(&mut self, request: i32) -> i32 {
        let mut value = i32::MIN;
        // SAFETY: the encoder belongs to the library and lives until drop, and every caller passes
        // a request with a handler writing exactly one `opus_int32` through the pointer to the
        // local `value`.
        unsafe { (self.library.opus_encoder_ctl)(self.encoder.as_ptr(), request, &raw mut value) };
        value
    }

    fn final_range(&mut self) -> u32 {
        let mut value = 0u32;
        // SAFETY: the encoder belongs to the library and lives until drop, and this request's
        // handler writes exactly one `opus_uint32` through the pointer to the local `value`.
        unsafe {
            (self.library.opus_encoder_ctl)(
                self.encoder.as_ptr(),
                OPUS_GET_FINAL_RANGE_REQUEST,
                &raw mut value,
            )
        };
        value
    }

    fn reset(&mut self) -> i32 {
        // SAFETY: the encoder belongs to the library and lives until drop, and this request's
        // handler reads no argument.
        unsafe { (self.library.opus_encoder_ctl)(self.encoder.as_ptr(), OPUS_RESET_STATE) }
    }

    /// Encodes `pcm` into `output` and returns the C return value.
    ///
    /// The frame size is `pcm.len() / channels`, as opurs derives it.
    fn encode_into(&mut self, pcm: &Pcm, output: &mut [u8]) -> i32 {
        let frame_size = i32::try_from(pcm.len() / self.channels).unwrap_or(i32::MAX);
        let max_bytes = i32::try_from(output.len()).unwrap_or(i32::MAX);
        let encoder = self.encoder.as_ptr();
        match pcm {
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds at
            // least the `frame_size * channels` samples C reads, and `output` holds `max_bytes`
            // bytes.
            Pcm::I16(samples) => unsafe {
                (self.library.opus_encode)(
                    encoder,
                    samples.as_ptr(),
                    frame_size,
                    output.as_mut_ptr(),
                    max_bytes,
                )
            },
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds at
            // least the `frame_size * channels` samples C reads, and `output` holds `max_bytes`
            // bytes.
            Pcm::I24(samples) => unsafe {
                (self.library.opus_encode24)(
                    encoder,
                    samples.as_ptr(),
                    frame_size,
                    output.as_mut_ptr(),
                    max_bytes,
                )
            },
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds at
            // least the `frame_size * channels` samples C reads, and `output` holds `max_bytes`
            // bytes.
            Pcm::F32(samples) => unsafe {
                (self.library.opus_encode_float)(
                    encoder,
                    samples.as_ptr(),
                    frame_size,
                    output.as_mut_ptr(),
                    max_bytes,
                )
            },
        }
    }

    /// Encodes one frame of interleaved `pcm`, or returns the C error code.
    pub fn encode(&mut self, pcm: &[i16], frame_size: i32) -> Result<Vec<u8>, i32> {
        let samples = usize::try_from(frame_size).map_err(|_| OPUS_BAD_ARG)? * self.channels;
        if pcm.len() < samples {
            return Err(OPUS_BAD_ARG);
        }
        let mut packet = vec![0u8; MAX_PACKET];
        let max_bytes = i32::try_from(packet.len()).unwrap_or(i32::MAX);
        // SAFETY: the encoder belongs to the library and lives until drop, `pcm` holds the
        // `frame_size * channels` samples C reads, and `packet` holds the `max_bytes` bytes C may
        // write.
        let ret = unsafe {
            (self.library.opus_encode)(
                self.encoder.as_ptr(),
                pcm.as_ptr(),
                frame_size,
                packet.as_mut_ptr(),
                max_bytes,
            )
        };
        let len = usize::try_from(ret).map_err(|_| ret)?;
        packet.truncate(len);
        Ok(packet)
    }
}

impl Drop for CEncoder {
    fn drop(&mut self) {
        // SAFETY: the pointer comes from `opus_encoder_create` of the same library, and `drop` runs
        // once, so the encoder is destroyed exactly once and never used afterwards.
        unsafe { (self.library.opus_encoder_destroy)(self.encoder.as_ptr()) };
    }
}

/// A value a packet or repacketizer query returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Query {
    /// `count_frames`.
    NbFrames,
    /// `opus_packet_get_nb_samples` at the given sample rate, from a parsed packet.
    NbSamples(i32),
    /// `opus_packet_get_nb_samples` at the given sample rate, from the packet bytes.
    SampleCount(i32),
    /// `opus_decoder_get_nb_samples` at the sample rate of the decoder.
    DecoderSampleCount,
    /// `opus_packet_get_samples_per_frame` at the given sample rate.
    SamplesPerFrame(i32),
    /// `opus_packet_get_bandwidth`.
    Bandwidth,
    /// `opus_packet_get_nb_channels`.
    Channels,
    /// `opus_packet_has_lbrr`.
    HasLbrr,
    /// The offset just past the padding, as `parse_frames` reports it.
    PaddingEnd,
    /// The padding length, as `parse_frames` reports it.
    PaddingLen,
    /// `count_extensions` on the packet's padding.
    ExtensionCount,
    /// The count `count_extensions_per_frame` reports for the given frame.
    FrameExtensionCount(usize),
    /// `opus_repacketizer_get_nb_frames`.
    QueuedFrames,
}

/// A packet parser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parser {
    /// `opus_packet_parse`.
    Public,
    /// `parse_frames` on a packet ending where its buffer ends.
    Undelimited,
    /// `parse_frames` on a self-delimited packet, as multistream packets carry them.
    SelfDelimited,
}

/// A packet's layout as a parser reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PacketLayout {
    /// The TOC byte.
    pub toc: u8,
    /// The offset and size of each frame.
    pub frames: Vec<(usize, i32)>,
    /// The offset of the first frame.
    pub payload_offset: i32,
    /// The offset just past the padding, zero for [`Parser::Public`].
    pub packet_offset: i32,
    /// The padding length, zero for [`Parser::Public`].
    pub padding_len: i32,
}

/// The padding `pad_with_extensions` or `generate_extensions` adds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadMode {
    /// Pads to the requested length, as CBR encoding does.
    Fill,
    /// Adds only the padding the extensions need.
    Extensions,
}

/// An operation on a repacketizer.
#[derive(Clone, Debug)]
pub enum RepacketizerOp {
    /// Drops the queued frames.
    Init,
    /// Queues the frames of a packet.
    Cat(Vec<u8>),
    /// Writes queued frames `begin..end` as one packet into a buffer of `max_len` bytes.
    OutRange {
        /// The first frame.
        begin: i32,
        /// The end of the frame range, exclusive.
        end: i32,
        /// The output buffer size.
        max_len: u16,
    },
    /// Writes every queued frame as one packet into a buffer of `max_len` bytes.
    Out {
        /// The output buffer size.
        max_len: u16,
    },
}

/// An opurs repacketizer and a C repacketizer fed the same operations.
#[derive(Debug)]
pub struct RepacketizerPair {
    rust: Repacketizer,
    c: CRepacketizer,
    last_packet: Vec<u8>,
}

impl RepacketizerPair {
    /// Creates both repacketizers.
    pub fn new() -> Result<Self, Divergence> {
        let c = CRepacketizer::new().ok_or(Divergence::Creation {
            rust: OPUS_OK,
            c: OPUS_ALLOC_FAIL,
        })?;
        Ok(Self {
            rust: Repacketizer::new(),
            c,
            last_packet: Vec::new(),
        })
    }

    /// Returns the last packet written, empty before the first and after a failed write.
    #[must_use]
    pub fn last_packet(&self) -> &[u8] {
        &self.last_packet
    }

    /// Applies `op` to both repacketizers, compares results and queued frame counts, and returns
    /// C's return code.
    pub fn apply(&mut self, op: &RepacketizerOp) -> Result<i32, Divergence> {
        let ret = match op {
            RepacketizerOp::Init => {
                self.rust.clear();
                self.c.init();
                OPUS_OK
            }
            RepacketizerOp::Cat(packet) => {
                let rust = to_status(self.rust.push(packet).map(|()| OPUS_OK));
                let c = self.c.cat(packet);
                compare_codes(rust, c)?;
                c
            }
            RepacketizerOp::OutRange {
                begin,
                end,
                max_len,
            } => {
                let mut rust = vec![0u8; usize::from(*max_len)];
                let mut c = rust.clone();
                let rust_ret = match (usize::try_from(*begin), usize::try_from(*end)) {
                    (Ok(begin), Ok(end)) => to_status(self.rust.emit(begin..end, &mut rust)),
                    // A negative bound has no `Range<usize>`, and C rejects it as a bad range.
                    _ => i32::from(Error::BadArg),
                };
                let c_ret = self.c.out_range(*begin, *end, &mut c);
                compare_codes(rust_ret, c_ret)?;
                let len = usize::try_from(c_ret).unwrap_or(0);
                compare_bytes(&rust, &c, len)?;
                c.truncate(len);
                self.last_packet = c;
                c_ret
            }
            RepacketizerOp::Out { max_len } => {
                let mut rust = vec![0u8; usize::from(*max_len)];
                let mut c = rust.clone();
                let rust_ret = to_status(self.rust.emit(0..self.rust.frame_count(), &mut rust));
                let c_ret = self.c.out(&mut c);
                compare_codes(rust_ret, c_ret)?;
                let len = usize::try_from(c_ret).unwrap_or(0);
                compare_bytes(&rust, &c, len)?;
                c.truncate(len);
                self.last_packet = c;
                c_ret
            }
        };
        compare_query(
            Query::QueuedFrames,
            c_count(self.rust.frame_count()),
            self.c.nb_frames(),
        )?;
        Ok(ret)
    }
}

/// A C repacketizer, with the packets its queued frames point into.
#[derive(Debug)]
struct CRepacketizer {
    repacketizer: NonNull<c::OpusRepacketizer>,
    // C keeps pointers into each packet given to `cat` and reads them when writing output, so
    // the packets live here until the next `init`. Moving a `Box` does not move its bytes.
    packets: Vec<Box<[u8]>>,
}

impl CRepacketizer {
    fn new() -> Option<Self> {
        // SAFETY: the call takes no arguments and returns null or a new repacketizer.
        let repacketizer = NonNull::new(unsafe { c::opus_repacketizer_create() })?;
        Some(Self {
            repacketizer,
            packets: Vec::new(),
        })
    }

    fn init(&mut self) {
        // SAFETY: the repacketizer lives until drop.
        unsafe { c::opus_repacketizer_init(self.repacketizer.as_ptr()) };
        self.packets.clear();
    }

    fn cat(&mut self, packet: &[u8]) -> i32 {
        let packet: Box<[u8]> = packet.into();
        // SAFETY: the repacketizer lives until drop, and `packet` holds the `len` bytes C reads.
        // C keeps pointers into `packet`, and `self.packets` keeps it unchanged until `init`.
        let ret = unsafe {
            c::opus_repacketizer_cat(self.repacketizer.as_ptr(), packet.as_ptr(), c_len(&packet))
        };
        self.packets.push(packet);
        ret
    }

    fn nb_frames(&mut self) -> i32 {
        // SAFETY: the repacketizer lives until drop.
        unsafe { c::opus_repacketizer_get_nb_frames(self.repacketizer.as_ptr()) }
    }

    fn out_range(&mut self, begin: i32, end: i32, output: &mut [u8]) -> i32 {
        // SAFETY: the repacketizer lives until drop, every queued frame points into a packet
        // `self.packets` keeps unchanged until `init`, and `output` holds the bytes C may write.
        unsafe {
            c::opus_repacketizer_out_range(
                self.repacketizer.as_ptr(),
                begin,
                end,
                output.as_mut_ptr(),
                c_len(output),
            )
        }
    }

    /// Writes every queued frame with `framing`, and with `extensions` in the padding.
    fn out_impl(
        &mut self,
        output: &mut [u8],
        framing: Framing,
        extensions: &[ExtensionData],
    ) -> i32 {
        let extensions: Vec<CExtension> = extensions.iter().map(CExtension::from).collect();
        let nb_frames = self.nb_frames();
        // SAFETY: the repacketizer lives until drop, every queued frame points into a packet
        // `self.packets` keeps unchanged until `init`, `output` holds the bytes C may write, and
        // each entry of `extensions` points to the `len` bytes of an extension of the caller.
        unsafe {
            c_repacketizer_out_range_impl(
                self.repacketizer.as_ptr(),
                0,
                nb_frames,
                output.as_mut_ptr(),
                c_len(output),
                i32::from(framing == Framing::SelfDelimited),
                0,
                extensions.as_ptr(),
                c_len(&extensions),
            )
        }
    }

    fn out(&mut self, output: &mut [u8]) -> i32 {
        // SAFETY: the repacketizer lives until drop, every queued frame points into a packet
        // `self.packets` keeps unchanged until `init`, and `output` holds the bytes C may write.
        unsafe {
            c::opus_repacketizer_out(
                self.repacketizer.as_ptr(),
                output.as_mut_ptr(),
                c_len(output),
            )
        }
    }
}

impl Drop for CRepacketizer {
    fn drop(&mut self) {
        // SAFETY: the pointer comes from `opus_repacketizer_create`, and `drop` runs once, so
        // the repacketizer is destroyed exactly once and never used afterwards.
        unsafe { c::opus_repacketizer_destroy(self.repacketizer.as_ptr()) };
    }
}

/// A single extension as C's `opus_extension_data` lays it out.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CExtension {
    id: i16,
    frame: i16,
    len: i32,
    data: *const u8,
}

impl CExtension {
    const EMPTY: Self = Self {
        id: 0,
        frame: 0,
        len: 0,
        data: ptr::null(),
    };
}

/// Points at the extension's data, so the result is valid only while `extension` lives.
impl From<&ExtensionData> for CExtension {
    fn from(extension: &ExtensionData) -> Self {
        Self {
            id: i16::from(extension.id),
            frame: i16::try_from(extension.frame).unwrap_or(i16::MAX),
            len: c_len(&extension.data),
            data: extension.data.as_ptr(),
        }
    }
}

// These functions are internal to libopus and declared in its `src/opus_private.h`.
unsafe extern "C" {
    #[link_name = "opus_packet_parse_impl"]
    fn c_packet_parse_impl(
        data: *const u8,
        len: i32,
        self_delimited: i32,
        out_toc: *mut u8,
        frames: *mut *const u8,
        size: *mut i16,
        payload_offset: *mut i32,
        packet_offset: *mut i32,
        padding: *mut *const u8,
        padding_len: *mut i32,
    ) -> i32;
    #[link_name = "opus_repacketizer_out_range_impl"]
    fn c_repacketizer_out_range_impl(
        rp: *mut c::OpusRepacketizer,
        begin: i32,
        end: i32,
        data: *mut u8,
        maxlen: i32,
        self_delimited: i32,
        pad: i32,
        extensions: *const CExtension,
        nb_extensions: i32,
    ) -> i32;
    #[link_name = "opus_packet_pad_impl"]
    fn c_packet_pad_impl(
        data: *mut u8,
        len: i32,
        new_len: i32,
        pad: i32,
        extensions: *const CExtension,
        nb_extensions: i32,
    ) -> i32;
    #[link_name = "opus_packet_extensions_count"]
    fn c_packet_extensions_count(data: *const u8, len: i32, nb_frames: i32) -> i32;
    #[link_name = "opus_packet_extensions_parse"]
    fn c_packet_extensions_parse(
        data: *const u8,
        len: i32,
        extensions: *mut CExtension,
        nb_extensions: *mut i32,
        nb_frames: i32,
    ) -> i32;
    #[link_name = "opus_packet_extensions_count_ext"]
    fn c_packet_extensions_count_ext(
        data: *const u8,
        len: i32,
        nb_frame_exts: *mut i32,
        nb_frames: i32,
    ) -> i32;
    #[link_name = "opus_packet_extensions_parse_ext"]
    fn c_packet_extensions_parse_ext(
        data: *const u8,
        len: i32,
        extensions: *mut CExtension,
        nb_extensions: *mut i32,
        nb_frame_exts: *const i32,
        nb_frames: i32,
    ) -> i32;
    #[link_name = "opus_packet_extensions_generate"]
    fn c_packet_extensions_generate(
        data: *mut u8,
        len: i32,
        extensions: *const CExtension,
        nb_extensions: i32,
        nb_frames: i32,
        pad: i32,
    ) -> i32;
}

/// Caps the SIMD tier of encoders and decoders created afterwards at a C arch level, on both sides.
///
/// A negative level removes the cap. The cap is process-wide, so tests setting it must each run
/// in their own process, as nextest runs them.
pub fn set_arch_cap(level: i32) {
    internals::set_arch_cap(level);
    // SAFETY: the call stores `level` in a C global and reads nothing.
    unsafe { c::opurs_set_arch_cap(level) };
}

/// Returns the C arch levels opurs and C select for encoders and decoders created now.
#[must_use]
pub fn selected_arch_levels() -> (i32, i32) {
    // SAFETY: the call takes no arguments and only reads CPU features and the cap.
    #[cfg(feature = "simd")]
    let c = unsafe { c::opus_select_arch() };
    // Without SIMD, the C build has no runtime detection, and `select_arch` returns 0.
    #[cfg(not(feature = "simd"))]
    let c = 0;
    (internals::select_arch().level(), c)
}

/// Returns the C arch levels both sides can run on this machine, lowest first.
#[must_use]
pub fn arch_levels() -> Vec<i32> {
    let detected = internals::detect_arch().level();
    // The C build presumes NEON on aarch64, so C runs NEON kernels at every level below 3.
    let lowest = if cfg!(target_arch = "aarch64") { 3 } else { 0 };
    (lowest.min(detected)..=detected).collect()
}

/// Compares the packet parsers, the packet queries and the extension parser on `packet`.
pub fn compare_queries(packet: &[u8]) -> Result<(), Divergence> {
    for parser in [Parser::Public, Parser::Undelimited, Parser::SelfDelimited] {
        let rust = rust_layout(packet, parser);
        let c = c_layout(packet, parser);
        if rust != c {
            return Err(Divergence::Parse { parser, rust, c });
        }
    }
    compare_sample_counts(packet)?;
    // Queries need a parsed packet, and the layouts above show C rejects the packets opurs does.
    if let Ok(parsed) = Packet::parse(packet) {
        compare_packet_queries(packet, &parsed)?;
    }
    compare_extensions(packet)
}

/// Compares `count_samples` on the bytes of `packet` at every sample rate.
pub fn compare_sample_counts(packet: &[u8]) -> Result<(), Divergence> {
    for rate in QUERY_RATES {
        let Ok(sample_rate) = SampleRate::try_from(rate) else {
            continue;
        };
        let rust = to_status(count_samples(packet, sample_rate));
        // SAFETY: `packet` holds the `c_len(packet)` bytes C reads, and C reads none of an empty
        // packet.
        let c = unsafe { c::opus_packet_get_nb_samples(packet.as_ptr(), c_len(packet), rate) };
        compare_query(Query::SampleCount(rate), rust, c)?;
    }
    Ok(())
}

/// Compares the queries on `parsed`, parsed from `packet`, with C's on `packet`.
fn compare_packet_queries(packet: &[u8], parsed: &Packet<'_>) -> Result<(), Divergence> {
    let data = packet.as_ptr();
    let len = c_len(packet);
    // SAFETY: `packet` holds the `len` bytes C reads.
    let c_frames = unsafe { c::opus_packet_get_nb_frames(data, len) };
    compare_query(Query::NbFrames, c_count(parsed.frames().len()), c_frames)?;
    for rate in QUERY_RATES {
        let Ok(sample_rate) = SampleRate::try_from(rate) else {
            continue;
        };
        // SAFETY: `packet` holds the `len` bytes C reads.
        let c_samples = unsafe { c::opus_packet_get_nb_samples(data, len, rate) };
        let rust_samples = c_count(parsed.samples(sample_rate));
        compare_query(Query::NbSamples(rate), rust_samples, c_samples)?;
        // SAFETY: `packet` holds the TOC byte C reads.
        let c_samples = unsafe { c::opus_packet_get_samples_per_frame(data, rate) };
        let rust_samples = c_count(parsed.samples_per_frame(sample_rate));
        compare_query(Query::SamplesPerFrame(rate), rust_samples, c_samples)?;
    }
    // SAFETY: `packet` holds the `len` bytes C reads.
    let c_lbrr = unsafe { c::opus_packet_has_lbrr(data, len) };
    compare_query(Query::HasLbrr, i32::from(parsed.has_lbrr()), c_lbrr)?;
    // SAFETY: `packet` holds the TOC byte C reads.
    let c_bandwidth = unsafe { c::opus_packet_get_bandwidth(data) };
    compare_query(Query::Bandwidth, i32::from(parsed.bandwidth()), c_bandwidth)?;
    // SAFETY: `packet` holds the TOC byte C reads.
    let c_channels = unsafe { c::opus_packet_get_nb_channels(data) };
    compare_query(Query::Channels, i32::from(parsed.channels()), c_channels)?;
    let (c_end, c_padding_len) = match c_layout(packet, Parser::Undelimited) {
        Ok(layout) => (layout.packet_offset, layout.padding_len),
        Err(code) => (code, code),
    };
    let padding = parsed.padding();
    let end = padding.as_ptr().addr() - data.addr() + padding.len();
    compare_query(Query::PaddingEnd, c_count(end), c_end)?;
    compare_query(Query::PaddingLen, c_count(padding.len()), c_padding_len)?;
    compare_packet_extensions(parsed)
}

/// Compares the extensions of `packet` in both orders, also those before a malformed one.
fn compare_packet_extensions(packet: &Packet<'_>) -> Result<(), Divergence> {
    let (padding, nb_frames) = (packet.padding(), packet.frames().len());
    let data = padding.as_ptr();
    let len = c_len(padding);
    // SAFETY: `padding` holds the `len` bytes C reads.
    let mut nb_parsed = unsafe { c_packet_extensions_count(data, len, c_count(nb_frames)) };
    let capacity = usize::try_from(nb_parsed).unwrap_or(0);
    let mut parsed = vec![CExtension::EMPTY; capacity];
    // SAFETY: `padding` holds the `len` bytes C reads, and `parsed` holds the `nb_parsed`
    // entries C may write.
    let c_ret = unsafe {
        c_packet_extensions_parse(
            data,
            len,
            parsed.as_mut_ptr(),
            &raw mut nb_parsed,
            c_count(nb_frames),
        )
    };
    let mut rust = Vec::new();
    let mut rust_ret = OPUS_OK;
    for extension in packet.extensions() {
        match extension {
            Ok(extension) => rust.push(ExtensionData {
                id: extension.id(),
                frame: extension.frame(),
                data: extension.data().to_vec(),
            }),
            Err(error) => rust_ret = i32::from(error),
        }
    }
    compare_codes(rust_ret, c_ret)?;
    let c = copy_c_extensions(padding, OPUS_OK, &parsed, nb_parsed);
    compare_extension_lists(Ok(rust.clone()), c)?;
    if c_ret != OPUS_OK {
        return Ok(());
    }

    let mut frame_counts = vec![0; nb_frames];
    count_extensions_per_frame(padding, &mut frame_counts);
    let by_frame = parse_extensions_by_frame(padding, capacity, &frame_counts);
    rust.sort_by_key(|extension| extension.frame);
    compare_extension_lists(Ok(rust), by_frame.map_err(i32::from))
}

/// Compares `opus_packet_pad` growing `packet` to `new_len` bytes.
pub fn compare_pad(packet: &[u8], new_len: i32) -> Result<(), Divergence> {
    let len = c_len(packet);
    let mut rust = buffer_with(packet, new_len);
    let mut c = rust.clone();
    let rust_ret = match usize::try_from(new_len) {
        Ok(new_len) => to_status(pad(&mut rust[..new_len], packet.len()).map(|()| OPUS_OK)),
        // A negative length has no buffer, and C rejects it as shorter than the packet.
        Err(_) => i32::from(Error::BadArg),
    };
    // SAFETY: `c` holds `max(len, new_len)` bytes, all C reads or writes.
    let c_ret = unsafe { c::opus_packet_pad(c.as_mut_ptr(), len, new_len) };
    compare_codes(rust_ret, c_ret)?;
    let written = if c_ret == OPUS_OK { c.len() } else { 0 };
    compare_bytes(&rust, &c, written)
}

/// Compares `pad_with_extensions` growing `packet` to `new_len` bytes with `extensions`, and
/// returns C's return code.
pub fn compare_pad_with_extensions(
    packet: &[u8],
    new_len: i32,
    mode: PadMode,
    extensions: &[ExtensionData],
) -> Result<i32, Divergence> {
    let len = c_len(packet);
    let mut rust = buffer_with(packet, new_len);
    let mut c = rust.clone();
    let fill = if mode == PadMode::Fill {
        Fill::Length
    } else {
        Fill::Extensions
    };
    let rust_ret = match usize::try_from(new_len) {
        Ok(new_len) => to_status(pad_with_extensions(
            &mut rust,
            packet.len(),
            new_len,
            fill,
            extensions,
        )),
        // C rejects a negative length as shorter than the packet.
        Err(_) => i32::from(Error::BadArg),
    };
    let c_extensions: Vec<CExtension> = extensions.iter().map(CExtension::from).collect();
    // SAFETY: `c` holds `max(len, new_len)` bytes, all C reads or writes, and each entry of
    // `c_extensions` points to the `len` bytes of an extension in `extensions`.
    let c_ret = unsafe {
        c_packet_pad_impl(
            c.as_mut_ptr(),
            len,
            new_len,
            i32::from(mode == PadMode::Fill),
            c_extensions.as_ptr(),
            c_len(&c_extensions),
        )
    };
    compare_codes(rust_ret, c_ret)?;
    let written = if c_ret == OPUS_OK {
        c.len()
    } else {
        usize::try_from(c_ret).unwrap_or(0)
    };
    compare_bytes(&rust, &c, written)?;
    Ok(c_ret)
}

/// Compares `add_extensions` in a buffer of `max_len` bytes, or the length of `packet` if that is
/// more, and returns C's return code.
pub fn compare_add_extensions(
    packet: &[u8],
    max_len: i32,
    extensions: &[ExtensionData],
) -> Result<i32, Divergence> {
    if packet.is_empty() {
        return Ok(i32::from(Error::BadArg));
    }
    let mut rust = buffer_with(packet, max_len);
    let mut c = rust.clone();
    // C's `opus_packet_pad_impl` ignores the extensions if both lengths are equal.
    let mut repacketizer = CRepacketizer::new().ok_or(Divergence::Creation {
        rust: OPUS_OK,
        c: OPUS_ALLOC_FAIL,
    })?;
    let mut c_ret = repacketizer.cat(packet);
    if c_ret == OPUS_OK {
        c_ret = repacketizer.out_impl(&mut c, Framing::Standard, extensions);
    }
    let valid: Result<Vec<Extension<'_>>, Error> = extensions
        .iter()
        .map(|extension| Extension::new(extension.id, extension.frame, &extension.data))
        .collect();
    let Ok(extensions) = valid else {
        // C can find another error first, such as a malformed packet.
        return if c_ret < 0 {
            Ok(c_ret)
        } else {
            Err(Divergence::ReturnCode {
                rust: i32::from(Error::BadArg),
                c: c_ret,
            })
        };
    };
    let rust_ret = to_status(add_extensions(&mut rust, packet.len(), &extensions));
    compare_codes(rust_ret, c_ret)?;
    match usize::try_from(c_ret) {
        Ok(written) => compare_bytes(&rust, &c, written)?,
        Err(_) => compare_bytes(&rust, packet, packet.len())?,
    }
    Ok(c_ret)
}

/// Compares `opus_packet_unpad` on `packet`.
pub fn compare_unpad(packet: &[u8]) -> Result<(), Divergence> {
    let mut rust = packet.to_vec();
    let mut c = packet.to_vec();
    let rust_ret = to_status(unpad(&mut rust));
    // SAFETY: `c` holds the `len` bytes C reads and rewrites in place.
    let c_ret = unsafe { c::opus_packet_unpad(c.as_mut_ptr(), c_len(packet)) };
    compare_codes(rust_ret, c_ret)?;
    compare_bytes(&rust, &c, usize::try_from(c_ret).unwrap_or(0))
}

/// Compares `opus_multistream_packet_pad` growing the last of `streams` packets in `packet`.
pub fn compare_multistream_pad(
    packet: &[u8],
    new_len: i32,
    streams: usize,
) -> Result<(), Divergence> {
    let len = c_len(packet);
    let mut rust = buffer_with(packet, new_len);
    let mut c = rust.clone();
    let rust_ret = match usize::try_from(new_len) {
        Ok(new_len) => to_status(
            pad_multistream(&mut rust[..new_len], packet.len(), streams).map(|()| OPUS_OK),
        ),
        // A negative length has no buffer, and C rejects it as shorter than the packet.
        Err(_) => i32::from(Error::BadArg),
    };
    let c_streams = c_count(streams);
    // SAFETY: `c` holds `max(len, new_len)` bytes, all C reads or writes.
    let c_ret = unsafe { c::opus_multistream_packet_pad(c.as_mut_ptr(), len, new_len, c_streams) };
    compare_codes(rust_ret, c_ret)?;
    let written = if c_ret == OPUS_OK { c.len() } else { 0 };
    compare_bytes(&rust, &c, written)
}

/// Compares `opus_multistream_packet_unpad` on a packet of `streams` streams.
pub fn compare_multistream_unpad(packet: &[u8], streams: usize) -> Result<(), Divergence> {
    let len = c_len(packet);
    let mut rust = packet.to_vec();
    let mut c = packet.to_vec();
    let rust_ret = to_status(unpad_multistream(&mut rust, streams));
    let c_streams = c_count(streams);
    // SAFETY: `c` holds the `len` bytes C reads and rewrites in place.
    let c_ret = unsafe { c::opus_multistream_packet_unpad(c.as_mut_ptr(), len, c_streams) };
    compare_codes(rust_ret, c_ret)?;
    compare_bytes(&rust, &c, usize::try_from(c_ret).unwrap_or(0))
}

/// Compares `split_multistream` with the checks of C's multistream decoder, and the packets that
/// both repacketizers write from the streams.
pub fn compare_multistream_split(packet: &[u8], streams: usize) -> Result<(), Divergence> {
    // C cannot create a decoder for a packet without streams.
    if streams == 0 {
        return Ok(());
    }
    let rust = split_multistream(packet, streams).map_err(i32::from);
    let c = c_split(packet, streams);
    let (rust, c) = match (rust, c) {
        (Ok(rust), Ok(c)) => (rust.collect::<Vec<_>>(), c),
        (rust, c) => {
            let status = |error: Option<i32>| error.unwrap_or(OPUS_OK);
            return compare_codes(status(rust.err()), status(c.err()));
        }
    };
    compare_codes(c_len(&rust), c_len(&c))?;
    let mut pair = RepacketizerPair::new()?;
    for (rust, stream) in rust.iter().zip(&c) {
        let layout = &stream.layout;
        let offset = |bytes: &[u8]| bytes.as_ptr().addr() - stream.data.as_ptr().addr();
        let padding = rust.padding();
        // `Packet` reports no TOC byte or payload offset.
        let rust_layout = PacketLayout {
            frames: rust.frames().map(|f| (offset(f), c_len(f))).collect(),
            packet_offset: c_count(offset(padding) + padding.len()),
            padding_len: c_len(padding),
            ..*layout
        };
        if rust_layout != *layout {
            return Err(Divergence::Parse {
                parser: stream.parser,
                rust: Ok(rust_layout),
                c: Ok(layout.clone()),
            });
        }

        let single = match stream.parser {
            Parser::SelfDelimited => without_last_size(stream.data, layout),
            Parser::Public | Parser::Undelimited => stream.data.to_vec(),
        };
        let push = |pair: &mut RepacketizerPair| {
            let c = pair.c.cat(&single);
            compare_codes(to_status(pair.rust.push_packet(rust).map(|()| OPUS_OK)), c)?;
            Ok(c)
        };
        // Streams with the same configuration merge.
        if push(&mut pair)? != OPUS_OK {
            pair.apply(&RepacketizerOp::Init)?;
            compare_codes(push(&mut pair)?, OPUS_OK)?;
        }
        pair.apply(&RepacketizerOp::Out { max_len: u16::MAX })?;
    }
    Ok(())
}

/// The packet of a single stream in a multistream packet, as C parses it.
struct CStream<'a> {
    data: &'a [u8],
    parser: Parser,
    layout: PacketLayout,
}

/// Returns the packets of the streams, with the checks of C's internal
/// `opus_multistream_packet_validate`.
fn c_split(packet: &[u8], streams: usize) -> Result<Vec<CStream<'_>>, i32> {
    let mut split = Vec::new();
    let mut rest = packet;
    let mut samples = 0;
    for stream in 1..=streams {
        if rest.is_empty() {
            return Err(OPUS_INVALID_PACKET);
        }
        let parser = if stream == streams {
            Parser::Undelimited
        } else {
            Parser::SelfDelimited
        };
        let layout = c_layout(rest, parser)?;
        let (data, after) = rest.split_at(usize::try_from(layout.packet_offset).unwrap_or(0));
        // SAFETY: `data` holds the `c_len(data)` bytes C reads.
        let stream_samples =
            unsafe { c::opus_packet_get_nb_samples(data.as_ptr(), c_len(data), 48_000) };
        if stream > 1 && stream_samples != samples {
            return Err(OPUS_INVALID_PACKET);
        }
        samples = stream_samples;
        split.push(CStream {
            data,
            parser,
            layout,
        });
        rest = after;
    }
    Ok(split)
}

/// Converts a self-delimited packet to a normal one, by removing the size of its last frame.
fn without_last_size(packet: &[u8], layout: &PacketLayout) -> Vec<u8> {
    let last = layout.frames.last().map_or(0, |&(_, size)| size);
    let size_len = if last < 252 { 1 } else { 2 };
    let (header, frames) = packet.split_at(usize::try_from(layout.payload_offset).unwrap_or(0));
    [&header[..header.len() - size_len], frames].concat()
}

/// Joins a packet for each stream to a multistream packet, as C's multistream encoder does, or
/// returns C's error code.
pub fn join_streams(packets: &[Vec<u8>]) -> Result<Vec<u8>, i32> {
    let mut joined = Vec::new();
    for (index, packet) in packets.iter().enumerate() {
        let framing = if index + 1 == packets.len() {
            Framing::Standard
        } else {
            Framing::SelfDelimited
        };
        let mut repacketizer = CRepacketizer::new().ok_or(OPUS_ALLOC_FAIL)?;
        let ret = repacketizer.cat(packet);
        if ret != OPUS_OK {
            return Err(ret);
        }
        let mut output = vec![0; packet.len() + 2];
        let ret = repacketizer.out_impl(&mut output, framing, &[]);
        output.truncate(usize::try_from(ret).map_err(|_| ret)?);
        joined.extend(output);
    }
    Ok(joined)
}

fn rust_layout(packet: &[u8], parser: Parser) -> Result<PacketLayout, i32> {
    if parser == Parser::Public {
        let parsed = Packet::parse(packet).map_err(i32::from)?;
        let frames: Vec<(usize, i32)> = parsed
            .frames()
            .map(|frame| {
                (
                    frame.as_ptr().addr() - packet.as_ptr().addr(),
                    c_count(frame.len()),
                )
            })
            .collect();
        // `Packet` reports no TOC byte or payload offset. C's are the first input byte and the
        // first frame's offset.
        return Ok(PacketLayout {
            toc: packet.first().copied().unwrap_or_default(),
            payload_offset: frames.first().map_or(0, |&(offset, _)| c_count(offset)),
            frames,
            packet_offset: 0,
            padding_len: 0,
        });
    }
    let framing = if parser == Parser::SelfDelimited {
        Framing::SelfDelimited
    } else {
        Framing::Standard
    };
    let layout = parse_frames(packet, framing).map_err(i32::from)?;
    let frames: Vec<(usize, i32)> = layout
        .frames()
        .map(|frame| (frame.start, c_count(frame.len())))
        .collect();
    Ok(PacketLayout {
        toc: packet[0],
        payload_offset: frames.first().map_or(0, |&(offset, _)| c_count(offset)),
        frames,
        packet_offset: c_count(layout.packet_len()),
        padding_len: c_count(layout.padding().len()),
    })
}

fn c_layout(packet: &[u8], parser: Parser) -> Result<PacketLayout, i32> {
    let data = packet.as_ptr();
    let len = c_len(packet);
    let mut toc = 0u8;
    let mut frames = [ptr::null::<u8>(); 48];
    let mut sizes = [0i16; 48];
    let mut payload_offset = 0;
    let mut packet_offset = 0;
    let mut padding = ptr::null::<u8>();
    let mut padding_len = 0;
    let count = match parser {
        // SAFETY: `packet` holds the `len` bytes C reads, `frames` and `sizes` hold the 48
        // entries C may write, and every other pointer is to a live local C writes once.
        Parser::Public => unsafe {
            c::opus_packet_parse(
                data,
                len,
                &raw mut toc,
                frames.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &raw mut payload_offset,
            )
        },
        // SAFETY: `packet` holds the `len` bytes C reads, `frames` and `sizes` hold the 48
        // entries C may write, and every other pointer is to a live local C writes once.
        Parser::Undelimited | Parser::SelfDelimited => unsafe {
            c_packet_parse_impl(
                data,
                len,
                i32::from(parser == Parser::SelfDelimited),
                &raw mut toc,
                frames.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &raw mut payload_offset,
                &raw mut packet_offset,
                &raw mut padding,
                &raw mut padding_len,
            )
        },
    };
    let count = usize::try_from(count).map_err(|_| count)?;
    Ok(PacketLayout {
        toc,
        frames: frames
            .iter()
            .zip(sizes)
            .take(count)
            .map(|(frame, size)| (frame.addr().wrapping_sub(data.addr()), i32::from(size)))
            .collect(),
        payload_offset,
        packet_offset,
        padding_len,
    })
}

/// Compares the extension counters, parsers and generator on `packet`'s padding.
fn compare_extensions(packet: &[u8]) -> Result<(), Divergence> {
    let Ok(layout) = rust_layout(packet, Parser::Undelimited) else {
        return Ok(());
    };
    let end = usize::try_from(layout.packet_offset).unwrap_or(0);
    let start = end.saturating_sub(usize::try_from(layout.padding_len).unwrap_or(0));
    let padding = packet.get(start..end).unwrap_or_default();
    compare_extension_payload(padding, layout.frames.len())
}

/// Compares the extension counters, parsers and generator on the extensions of `nb_frames` frames.
///
/// C asserts that `nb_frames` is at most 48, so this compares nothing above that.
pub fn compare_extension_payload(payload: &[u8], nb_frames: usize) -> Result<(), Divergence> {
    if nb_frames > 48 {
        return Ok(());
    }
    let c_nb_frames = c_count(nb_frames);
    let data = payload.as_ptr();
    let len = c_len(payload);
    let rust_count = c_count(count_extensions(payload, nb_frames));
    // SAFETY: `payload` holds the `len` bytes C reads.
    let c_total = unsafe { c_packet_extensions_count(data, len, c_nb_frames) };
    compare_query(Query::ExtensionCount, rust_count, c_total)?;

    let mut rust_frame_counts = vec![0; nb_frames];
    let mut frame_counts = [0i32; 48];
    let rust_count = c_count(count_extensions_per_frame(payload, &mut rust_frame_counts));
    // SAFETY: `payload` holds the `len` bytes C reads, and `frame_counts` holds 48 counts, of
    // which C writes only the first `nb_frames`.
    let c_total =
        unsafe { c_packet_extensions_count_ext(data, len, frame_counts.as_mut_ptr(), c_nb_frames) };
    compare_query(Query::ExtensionCount, rust_count, c_total)?;
    for (frame, (&rust, &c)) in rust_frame_counts.iter().zip(&frame_counts).enumerate() {
        compare_query(Query::FrameExtensionCount(frame), c_count(rust), c)?;
    }

    let capacity = usize::try_from(c_total).unwrap_or(0);
    let rust = parse_extensions(payload, capacity, nb_frames).map_err(i32::from);
    let mut parsed = vec![CExtension::EMPTY; capacity];
    let mut nb_parsed = c_count(capacity);
    // SAFETY: `payload` holds the `len` bytes C reads, and `parsed` holds the `nb_parsed`
    // entries C may write.
    let c_ret = unsafe {
        c_packet_extensions_parse(
            data,
            len,
            parsed.as_mut_ptr(),
            &raw mut nb_parsed,
            c_nb_frames,
        )
    };
    compare_extension_lists(rust, copy_c_extensions(payload, c_ret, &parsed, nb_parsed))?;

    let rust = parse_extensions_by_frame(payload, capacity, &rust_frame_counts).map_err(i32::from);
    let mut parsed = vec![CExtension::EMPTY; capacity];
    let mut nb_parsed = c_count(capacity);
    // SAFETY: `payload` holds the `len` bytes C reads, `parsed` the `nb_parsed` entries C may
    // write, and `frame_counts` the counts of all `nb_frames` frames C reads.
    let c_ret = unsafe {
        c_packet_extensions_parse_ext(
            data,
            len,
            parsed.as_mut_ptr(),
            &raw mut nb_parsed,
            frame_counts.as_ptr(),
            c_nb_frames,
        )
    };
    let c = copy_c_extensions(payload, c_ret, &parsed, nb_parsed);
    compare_extension_lists(rust, c.clone())?;

    let Ok(extensions) = c else {
        return Ok(());
    };
    for mode in [PadMode::Extensions, PadMode::Fill] {
        compare_generate(&extensions, nb_frames, payload.len(), mode)?;
    }
    Ok(())
}

/// Compares `generate_extensions` writing `extensions` into `len` bytes.
fn compare_generate(
    extensions: &[ExtensionData],
    nb_frames: usize,
    len: usize,
    mode: PadMode,
) -> Result<(), Divergence> {
    let pad = mode == PadMode::Fill;
    let mut rust = vec![0u8; len];
    let mut c = vec![0u8; len];
    let rust_ret = to_status(generate_extensions(
        &mut rust,
        extensions,
        nb_frames,
        if pad { Fill::Length } else { Fill::Extensions },
    ));
    let c_extensions: Vec<CExtension> = extensions.iter().map(CExtension::from).collect();
    // SAFETY: `c` holds the `len` bytes C may write, and each entry of `c_extensions` points to
    // the `len` bytes of an extension in `extensions`.
    let c_ret = unsafe {
        c_packet_extensions_generate(
            c.as_mut_ptr(),
            c_len(&c),
            c_extensions.as_ptr(),
            c_len(&c_extensions),
            c_count(nb_frames),
            i32::from(pad),
        )
    };
    compare_codes(rust_ret, c_ret)?;
    compare_bytes(&rust, &c, usize::try_from(c_ret).unwrap_or(0))
}

/// Copies the first `count` extensions C parsed out of `payload`, or returns C's error code.
fn copy_c_extensions(
    payload: &[u8],
    c_ret: i32,
    parsed: &[CExtension],
    count: i32,
) -> Result<Vec<ExtensionData>, i32> {
    if c_ret < 0 {
        return Err(c_ret);
    }
    let extensions = parsed
        .iter()
        .take(usize::try_from(count).unwrap_or(0))
        .map(|extension| {
            // C points each extension's data into `payload`.
            let offset = extension.data.addr().wrapping_sub(payload.as_ptr().addr());
            let len = usize::try_from(extension.len).unwrap_or(0);
            let data = offset
                .checked_add(len)
                .and_then(|end| payload.get(offset..end))
                .map_or_else(Vec::new, <[u8]>::to_vec);
            // The parsers accept only smaller ids and frames, so the defaults never match.
            ExtensionData {
                id: u8::try_from(extension.id).unwrap_or(u8::MAX),
                frame: usize::try_from(extension.frame).unwrap_or(usize::MAX),
                data,
            }
        })
        .collect();
    Ok(extensions)
}

fn compare_extension_lists(
    rust: Result<Vec<ExtensionData>, i32>,
    c: Result<Vec<ExtensionData>, i32>,
) -> Result<(), Divergence> {
    if rust == c {
        Ok(())
    } else {
        Err(Divergence::Extensions { rust, c })
    }
}

/// Returns `packet` in a zeroed buffer of `max(packet.len(), new_len)` bytes.
fn buffer_with(packet: &[u8], new_len: i32) -> Vec<u8> {
    let mut buffer = packet.to_vec();
    buffer.resize(packet.len().max(usize::try_from(new_len).unwrap_or(0)), 0);
    buffer
}

/// Returns a slice's length as the `opus_int32` C takes.
fn c_len<T>(items: &[T]) -> i32 {
    c_count(items.len())
}

/// Returns a count as the `int` C takes or returns.
fn c_count(count: usize) -> i32 {
    i32::try_from(count).unwrap_or(i32::MAX)
}

/// Converts an opurs result to the matching C return value.
fn to_status<T: TryInto<i32>>(result: Result<T, Error>) -> i32 {
    match result {
        Ok(value) => value.try_into().unwrap_or(i32::MAX),
        Err(code) => i32::from(code),
    }
}

/// Converts a value opurs reports to C's `int`, saturating at `i32::MAX`.
fn saturate(value: impl TryInto<i32>) -> i32 {
    value.try_into().unwrap_or(i32::MAX)
}

/// Converts a C control value to a `u8` value type, rejecting values outside `u8` as C does.
fn narrow<T: TryFrom<u8, Error = Error>>(value: i32) -> Result<T, Error> {
    u8::try_from(value)
        .map_err(|_| Error::BadArg)
        .and_then(T::try_from)
}

/// Converts a C control value to an optional value type, where `auto` selects `None`.
fn to_option<T: TryFrom<i32, Error = Error>>(value: i32, auto: i32) -> Result<Option<T>, Error> {
    if value == auto {
        Ok(None)
    } else {
        T::try_from(value).map(Some)
    }
}

/// Applies a converted control value through `set`, or returns the C status of its rejection.
fn set_or_reject<T>(value: Result<T, Error>, set: impl FnOnce(T)) -> i32 {
    match value {
        Ok(value) => {
            set(value);
            OPUS_OK
        }
        Err(error) => i32::from(error),
    }
}

/// Returns `codec` as the type with [`Float`], or `None` for another arithmetic.
#[cfg(any(
    feature = "dred",
    feature = "osce",
    feature = "qext",
    feature = "hot-functions"
))]
fn as_float<T: Any>(codec: &impl Any) -> Option<&T> {
    let codec: &dyn Any = codec;
    codec.downcast_ref()
}

/// Returns `codec` as the type with [`Float`], or `None` for another arithmetic.
#[cfg(any(
    feature = "deep-plc",
    feature = "dred",
    feature = "osce",
    feature = "qext"
))]
pub(crate) fn as_float_mut<T: Any>(codec: &mut impl Any) -> Option<&mut T> {
    let codec: &mut dyn Any = codec;
    codec.downcast_mut()
}

/// The flags of C's `OPUS_SET_VBR` and `OPUS_SET_VBR_CONSTRAINT` requests, combined in one
/// [`RateControl`].
#[derive(Clone, Copy, Debug)]
struct VbrFlags {
    vbr: i32,
    constraint: i32,
}

impl VbrFlags {
    /// Returns the flags of a new encoder whose VBR flag is `vbr`.
    fn new(vbr: i32) -> Self {
        Self { vbr, constraint: 1 }
    }

    /// Applies an `OPUS_SET_VBR` value through `set` and returns its C status.
    fn set_vbr(&mut self, value: i32, set: impl FnMut(RateControl)) -> i32 {
        if !(0..=1).contains(&value) {
            return OPUS_BAD_ARG;
        }
        self.vbr = value;
        self.apply(set);
        OPUS_OK
    }

    /// Applies an `OPUS_SET_VBR_CONSTRAINT` value through `set` and returns its C status.
    fn set_constraint(&mut self, value: i32, set: impl FnMut(RateControl)) -> i32 {
        if !(0..=1).contains(&value) {
            return OPUS_BAD_ARG;
        }
        self.constraint = value;
        self.apply(set);
        OPUS_OK
    }

    /// Sets both flags through `set`, as the VBR mode carrying the constraint and then `Cbr` if
    /// VBR is off, since `Cbr` keeps the constraint.
    fn apply(self, mut set: impl FnMut(RateControl)) {
        set(if self.constraint == 0 {
            RateControl::Vbr
        } else {
            RateControl::ConstrainedVbr
        });
        if self.vbr == 0 {
            set(RateControl::Cbr);
        }
    }

    /// Returns C's `OPUS_GET_VBR_CONSTRAINT` value for an encoder in `rate_control`.
    ///
    /// A CBR encoder keeps a constraint no [`RateControl`] reports, so this returns the flag.
    fn constraint_of(self, rate_control: RateControl) -> i32 {
        match rate_control {
            RateControl::Cbr => self.constraint,
            RateControl::Vbr => 0,
            RateControl::ConstrainedVbr => 1,
        }
    }
}

fn compare_codes(rust: i32, c: i32) -> Result<(), Divergence> {
    if rust == c {
        Ok(())
    } else {
        Err(Divergence::ReturnCode { rust, c })
    }
}

fn compare_query(query: Query, rust: i32, c: i32) -> Result<(), Divergence> {
    if rust == c {
        Ok(())
    } else {
        Err(Divergence::Query { query, rust, c })
    }
}

/// Compares the first `len` bytes of two outputs.
fn compare_bytes(rust: &[u8], c: &[u8], len: usize) -> Result<(), Divergence> {
    let first = rust
        .iter()
        .zip(c)
        .take(len)
        .enumerate()
        .find(|(_, (r, c))| r != c);
    match first {
        Some((index, (&rust, &c))) => Err(Divergence::Byte { index, rust, c }),
        None => Ok(()),
    }
}

/// Compares return values, then the returned samples bit for bit.
fn compare_output<T: Copy>(
    rust_ret: i32,
    c_ret: i32,
    rust: &[T],
    c: &[T],
    channels: usize,
    bits: impl Fn(T) -> u32,
) -> Result<(), Divergence> {
    compare_codes(rust_ret, c_ret)?;
    let samples = usize::try_from(c_ret).unwrap_or(0) * channels;
    let first = rust
        .iter()
        .zip(c)
        .take(samples)
        .map(|(&r, &c)| (bits(r), bits(c)))
        .enumerate()
        .find(|(_, (r, c))| r != c);
    match first {
        Some((index, (rust, c))) => Err(Divergence::Sample { index, rust, c }),
        None => Ok(()),
    }
}
