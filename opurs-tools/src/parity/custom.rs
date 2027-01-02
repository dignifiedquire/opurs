//! Lockstep comparison of the custom codec API with C.

use std::{
    ops::RangeInclusive,
    ptr::{self, NonNull},
};

use libopus_sys::{
    OPUS_BAD_ARG, OPUS_GET_COMPLEXITY_REQUEST, OPUS_GET_FINAL_RANGE_REQUEST,
    OPUS_GET_LOOKAHEAD_REQUEST, OPUS_GET_LSB_DEPTH_REQUEST,
    OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST, OPUS_GET_PITCH_REQUEST, OPUS_OK, OPUS_RESET_STATE,
    OPUS_SET_BITRATE_REQUEST, OPUS_SET_COMPLEXITY_REQUEST, OPUS_SET_LSB_DEPTH_REQUEST,
    OPUS_SET_PACKET_LOSS_PERC_REQUEST, OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST,
    OPUS_SET_QEXT_REQUEST, OPUS_SET_VBR_CONSTRAINT_REQUEST, OPUS_SET_VBR_REQUEST,
    OpusCustomDecoder, OpusCustomEncoder, OpusCustomMode,
};
#[cfg(feature = "qext")]
use libopus_sys::{OPUS_GET_QEXT_REQUEST, OPUS_UNIMPLEMENTED};
#[cfg(feature = "qext")]
use opurs::Qext;
use opurs::{
    Bitrate, Channels, Complexity, Error, Float, Input, LsbDepth, PacketLoss, PhaseInversion,
    SampleRate,
    custom::{self, EndBand, Header, InterframePrediction},
    internals::CustomMode,
};

use super::{
    CustomLibrary, Divergence, Pcm, Reference, SampleFormat, VbrFlags, compare_bytes,
    compare_codes, compare_output, narrow, saturate, set_or_reject, to_status,
};
#[cfg(feature = "qext")]
use super::{as_float, as_float_mut};

// Upstream C: celt/celt.h:CELT_SET_PREDICTION_REQUEST
const CELT_SET_PREDICTION_REQUEST: i32 = 10002;
// Upstream C: celt/celt.h:CELT_SET_CHANNELS_REQUEST
const CELT_SET_CHANNELS_REQUEST: i32 = 10008;
// Upstream C: celt/celt.h:CELT_SET_END_BAND_REQUEST
const CELT_SET_END_BAND_REQUEST: i32 = 10012;
// Upstream C: celt/celt.h:CELT_GET_AND_CLEAR_ERROR_REQUEST
const CELT_GET_AND_CLEAR_ERROR_REQUEST: i32 = 10007;
// Upstream C: celt/celt.h:CELT_SET_SIGNALLING_REQUEST
const CELT_SET_SIGNALLING_REQUEST: i32 = 10016;

/// Custom encoder requests whose C handler reads one `opus_int32` argument, or none when C
/// does not implement the request.
const ENCODER_INT_REQUESTS: [i32; 12] = [
    OPUS_SET_COMPLEXITY_REQUEST,
    OPUS_SET_BITRATE_REQUEST,
    OPUS_SET_VBR_REQUEST,
    OPUS_SET_VBR_CONSTRAINT_REQUEST,
    OPUS_SET_PACKET_LOSS_PERC_REQUEST,
    OPUS_SET_LSB_DEPTH_REQUEST,
    CELT_SET_SIGNALLING_REQUEST,
    OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST,
    OPUS_SET_QEXT_REQUEST,
    CELT_SET_END_BAND_REQUEST,
    CELT_SET_PREDICTION_REQUEST,
    CELT_SET_CHANNELS_REQUEST,
];

/// Custom decoder requests whose C handler reads one `opus_int32` argument.
const DECODER_INT_REQUESTS: [i32; 4] = [
    CELT_SET_SIGNALLING_REQUEST,
    OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST,
    CELT_SET_END_BAND_REQUEST,
    CELT_SET_CHANNELS_REQUEST,
];

/// The end bands that C takes and [`EndBand`] does not hold.
const LOW_END_BANDS: RangeInclusive<i32> = 1..=12;

/// A custom encoder control with an opurs setter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CustomEncoderControl {
    /// `OPUS_SET_COMPLEXITY`.
    Complexity(i32),
    /// `OPUS_SET_BITRATE`.
    Bitrate(i32),
    /// `OPUS_SET_VBR`.
    Vbr(i32),
    /// `OPUS_SET_VBR_CONSTRAINT`.
    VbrConstraint(i32),
    /// `OPUS_SET_PACKET_LOSS_PERC`.
    PacketLossPerc(i32),
    /// `OPUS_SET_LSB_DEPTH`.
    LsbDepth(i32),
    /// `CELT_SET_SIGNALLING`.
    Signalling(i32),
    /// `OPUS_SET_PHASE_INVERSION_DISABLED`.
    PhaseInversionDisabled(i32),
    /// `OPUS_SET_QEXT`.
    #[cfg(feature = "qext")]
    Qext(i32),
    /// `CELT_SET_END_BAND`.
    EndBand(i32),
    /// `CELT_SET_PREDICTION`.
    Prediction(i32),
    /// `CELT_SET_CHANNELS`.
    StreamChannels(i32),
}

impl CustomEncoderControl {
    /// Returns the C request and its value.
    #[must_use]
    pub fn request(self) -> (i32, i32) {
        match self {
            Self::Complexity(v) => (OPUS_SET_COMPLEXITY_REQUEST, v),
            Self::Bitrate(v) => (OPUS_SET_BITRATE_REQUEST, v),
            Self::Vbr(v) => (OPUS_SET_VBR_REQUEST, v),
            Self::VbrConstraint(v) => (OPUS_SET_VBR_CONSTRAINT_REQUEST, v),
            Self::PacketLossPerc(v) => (OPUS_SET_PACKET_LOSS_PERC_REQUEST, v),
            Self::LsbDepth(v) => (OPUS_SET_LSB_DEPTH_REQUEST, v),
            Self::Signalling(v) => (CELT_SET_SIGNALLING_REQUEST, v),
            Self::PhaseInversionDisabled(v) => (OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, v),
            #[cfg(feature = "qext")]
            Self::Qext(v) => (OPUS_SET_QEXT_REQUEST, v),
            Self::EndBand(v) => (CELT_SET_END_BAND_REQUEST, v),
            Self::Prediction(v) => (CELT_SET_PREDICTION_REQUEST, v),
            Self::StreamChannels(v) => (CELT_SET_CHANNELS_REQUEST, v),
        }
    }
}

/// An operation on a custom encoder.
#[derive(Clone, Debug)]
pub enum CustomEncoderOp {
    /// Encodes `pcm` into at most `max_bytes` bytes. The length of `pcm` sets the frame size.
    Encode {
        /// The input samples.
        pcm: Pcm,
        /// The size of the output buffer.
        max_bytes: u16,
    },
    /// Applies an encoder control.
    Set(CustomEncoderControl),
    /// Resets the encoder state.
    Reset,
}

/// A custom encoder's state as C's custom getters report it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CustomEncoderState {
    /// The input bit depth.
    pub lsb_depth: i32,
    /// 1 if stereo phase inversion is disabled.
    pub phase_inversion_disabled: i32,
    /// The range coder state after the last encode.
    pub final_range: u32,
    /// 1 if QEXT is enabled.
    #[cfg(feature = "qext")]
    pub qext: i32,
}

/// An operation on a custom decoder.
#[derive(Clone, Debug)]
pub enum CustomDecoderOp {
    /// Decodes `packet`, or conceals a lost frame when it is empty.
    Decode {
        /// The packet bytes.
        packet: Vec<u8>,
        /// The output sample format.
        format: SampleFormat,
        /// The samples per channel the output buffer holds.
        frame_size: u16,
    },
    /// Applies `CELT_SET_SIGNALLING`.
    Signalling(i32),
    /// Applies `OPUS_SET_PHASE_INVERSION_DISABLED`.
    PhaseInversionDisabled(i32),
    /// Applies `CELT_SET_END_BAND`.
    EndBand(i32),
    /// Applies `CELT_SET_CHANNELS`.
    StreamChannels(i32),
    /// Resets the decoder state.
    Reset,
}

/// A custom decoder's state as C's custom getters report it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CustomDecoderState {
    /// The complexity.
    pub complexity: i32,
    /// The lookahead in samples.
    pub lookahead: i32,
    /// The postfilter pitch period.
    pub pitch: i32,
    /// The range coder state after the last decode.
    pub final_range: u32,
    /// 1 if stereo phase inversion is disabled.
    pub phase_inversion_disabled: i32,
    /// 1 if a decode hit a range coder error since the previous state read cleared the flag.
    pub error: i32,
}

/// Compares the status codes of creating a custom mode, encoder and decoder.
pub fn compare_custom_creation<A: Reference>(
    arithmetic: A,
    sample_rate: i32,
    frame_size: i32,
    channels: i32,
) -> Result<(), Divergence> {
    let rust = CustomMode::find(sample_rate, frame_size).map_err(i32::from);
    let c = CMode::new(A::CUSTOM_C, sample_rate, frame_size);
    let (rust_mode, c_mode) = match (rust, c) {
        (Ok(rust), Ok(c)) => (rust, c),
        (rust, c) => return creation_codes(rust.err(), c.err()),
    };
    // C also creates a codec with no channels, and `Channels` cannot express one.
    if channels == 0 {
        creation_codes(None, CCustomEncoder::with_mode(c_mode, channels).err())?;
        return creation_codes(None, CCustomDecoder::with_mode(c_mode, channels).err());
    }
    let rust = Channels::try_from(channels)
        .and_then(|channels| {
            custom::Encoder::with_arithmetic(arithmetic, mode_rate(rust_mode)?, channels)
        })
        .err()
        .map(i32::from);
    let c = CCustomEncoder::with_mode(c_mode, channels).err();
    creation_codes(rust, c)?;
    let rust = Channels::try_from(channels)
        .and_then(|channels| {
            custom::Decoder::with_arithmetic(arithmetic, mode_rate(rust_mode)?, channels)
        })
        .err()
        .map(i32::from);
    let c = CCustomDecoder::with_mode(c_mode, channels).err();
    creation_codes(rust, c)
}

/// Returns the sample rate of `mode`.
fn mode_rate(mode: &CustomMode) -> Result<SampleRate, Error> {
    SampleRate::try_from(mode.fs())
}

/// Returns the [`Header`] of a `CELT_SET_SIGNALLING` value, as C reads any nonzero value as enabled.
fn to_header(value: i32) -> Header {
    if value == 0 {
        Header::Disabled
    } else {
        Header::Enabled
    }
}

/// Compares two creation results, given as their error codes.
fn creation_codes(rust: Option<i32>, c: Option<i32>) -> Result<(), Divergence> {
    let rust = rust.unwrap_or(OPUS_OK);
    let c = c.unwrap_or(OPUS_OK);
    if rust == c {
        Ok(())
    } else {
        Err(Divergence::Creation { rust, c })
    }
}

/// An opurs custom encoder and a C custom encoder fed the same operations.
#[derive(Debug)]
pub struct CustomEncoderPair<A: Reference = Float> {
    rust: Box<custom::Encoder<A>>,
    c: CCustomEncoder,
    vbr: VbrFlags,
    header: Header,
    bitrate: Bitrate,
}

impl CustomEncoderPair {
    /// Creates both encoders with floating-point arithmetic for the mode
    /// `CustomMode::find(sample_rate, frame_size)` returns.
    pub fn new(sample_rate: i32, frame_size: i32, channels: Channels) -> Result<Self, Divergence> {
        Self::with_arithmetic(Float, sample_rate, frame_size, channels)
    }
}

impl<A: Reference> CustomEncoderPair<A> {
    /// Creates both encoders for the mode `CustomMode::find(sample_rate, frame_size)`
    /// returns.
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: i32,
        frame_size: i32,
        channels: Channels,
    ) -> Result<Self, Divergence> {
        let rust = CustomMode::find(sample_rate, frame_size)
            .and_then(|mode| {
                custom::Encoder::with_arithmetic(arithmetic, mode_rate(mode)?, channels)
            })
            .map_err(i32::from);
        let c = CMode::new(A::CUSTOM_C, sample_rate, frame_size)
            .and_then(|mode| CCustomEncoder::with_mode(mode, i32::from(channels)));
        match (rust, c) {
            (Ok(rust), Ok(c)) => Ok(Self {
                rust: Box::new(rust),
                c,
                vbr: VbrFlags::new(0),
                header: Header::Enabled,
                bitrate: Bitrate::Max,
            }),
            (rust, c) => Err(Divergence::Creation {
                rust: rust.map_or_else(|code| code, |_| OPUS_OK),
                c: c.map_or_else(|code| code, |_| OPUS_OK),
            }),
        }
    }

    /// Returns whether C now writes past an output of `max_bytes` bytes.
    ///
    /// This is the case for two bytes in CBR with a header and a bitrate.
    #[must_use]
    pub fn is_overflow(&self, max_bytes: u16) -> bool {
        let is_cbr = self.vbr.vbr == 0 && self.bitrate != Bitrate::Max;
        max_bytes == 2 && self.header == Header::Enabled && is_cbr
    }

    /// Applies `op` to both encoders and compares results and state.
    pub fn apply(&mut self, op: &CustomEncoderOp) -> Result<(), Divergence> {
        match op {
            CustomEncoderOp::Encode { pcm, max_bytes } => {
                return self.encode(pcm, *max_bytes).map(drop);
            }
            CustomEncoderOp::Set(control) => {
                let (request, value) = control.request();
                let c = self.c.set(request, value);
                compare_codes(self.set_rust(*control), c)?;
            }
            CustomEncoderOp::Reset => {
                self.rust.reset();
                compare_codes(OPUS_OK, self.c.reset())?;
            }
        }
        self.compare_state()
    }

    /// Compares the state as the getters report it.
    fn compare_state(&mut self) -> Result<(), Divergence> {
        let rust = CustomEncoderState {
            lsb_depth: i32::from(self.rust.lsb_depth().get()),
            phase_inversion_disabled: i32::from(self.rust.phase_inversion()),
            final_range: self.rust.final_range(),
            #[cfg(feature = "qext")]
            qext: as_float(&*self.rust)
                .map_or(i32::MIN, |rust: &custom::Encoder| rust.qext().into()),
        };
        let c = self.c.state();
        if rust == c {
            Ok(())
        } else {
            Err(Divergence::CustomEncoderState { rust, c })
        }
    }

    /// Encodes `pcm` on both sides into at most `max_bytes` bytes, compares results and state, and
    /// returns the packet, which is empty after an error.
    ///
    /// opurs rejects a header with fewer than 21 bands and a NaN, which C aborts on. C then encodes
    /// nothing.
    pub fn encode(&mut self, pcm: &Pcm, max_bytes: u16) -> Result<Vec<u8>, Divergence> {
        let mut rust = vec![0u8; usize::from(max_bytes)];
        let mut c = vec![0u8; usize::from(max_bytes)];
        let rust_ret = match pcm {
            Pcm::I16(samples) => to_status(self.rust.encode(samples, &mut rust)),
            Pcm::I24(samples) => to_status(self.rust.encode24(samples, &mut rust)),
            Pcm::F32(samples) => to_status(self.rust.encode_float(samples, &mut rust)),
        };
        let has_nan = matches!(pcm, Pcm::F32(samples) if samples.iter().any(|s| s.is_nan()));
        let is_rejected = self.header == Header::Enabled && self.rust.end_band().get() < 21;
        let c_ret = if has_nan || is_rejected {
            OPUS_BAD_ARG
        } else {
            self.c.encode_into(pcm, &mut c)
        };
        compare_codes(rust_ret, c_ret)?;
        let len = usize::try_from(c_ret).unwrap_or(0);
        compare_bytes(&rust, &c, len)?;
        c.truncate(len);
        self.compare_state()?;
        Ok(c)
    }
}

impl<A: Reference> CustomEncoderPair<A> {
    /// Applies `control` to the opurs encoder and returns its C status.
    fn set_rust(&mut self, control: CustomEncoderControl) -> i32 {
        let rust = &mut self.rust;
        // C takes any VBR value and reads it as a flag.
        let flag = |value: i32| i32::from(value != 0);
        match control {
            CustomEncoderControl::Complexity(v) => {
                set_or_reject(narrow::<Complexity>(v), |complexity| {
                    rust.set_complexity(complexity);
                })
            }
            CustomEncoderControl::Bitrate(v) => {
                let bitrate = Bitrate::try_from(v)
                    .and_then(|bitrate| rust.set_bitrate(bitrate).map(|()| bitrate));
                if let Ok(bitrate) = bitrate {
                    self.bitrate = bitrate;
                }
                to_status(bitrate.map(|_| OPUS_OK))
            }
            CustomEncoderControl::Vbr(v) => self
                .vbr
                .set_vbr(flag(v), |mode| rust.set_rate_control(mode)),
            CustomEncoderControl::VbrConstraint(v) => self
                .vbr
                .set_constraint(flag(v), |mode| rust.set_rate_control(mode)),
            CustomEncoderControl::PacketLossPerc(v) => {
                set_or_reject(narrow::<PacketLoss>(v), |loss| rust.set_packet_loss(loss))
            }
            CustomEncoderControl::LsbDepth(v) => {
                set_or_reject(narrow::<LsbDepth>(v), |depth| rust.set_lsb_depth(depth))
            }
            CustomEncoderControl::Signalling(v) => {
                self.header = to_header(v);
                rust.set_header(self.header);
                OPUS_OK
            }
            CustomEncoderControl::PhaseInversionDisabled(v) => {
                set_or_reject(PhaseInversion::try_from(v), |phase_inversion| {
                    rust.set_phase_inversion(phase_inversion);
                })
            }
            #[cfg(feature = "qext")]
            CustomEncoderControl::Qext(v) => as_float_mut(&mut **rust).map_or(
                OPUS_UNIMPLEMENTED,
                |rust: &mut custom::Encoder| {
                    set_or_reject(Qext::try_from(v), |qext| rust.set_qext(qext))
                },
            ),
            CustomEncoderControl::EndBand(v) => {
                set_or_reject(narrow::<EndBand>(v), |end_band| rust.set_end_band(end_band))
            }
            CustomEncoderControl::Prediction(v) => {
                set_or_reject(InterframePrediction::try_from(v), |prediction| {
                    rust.set_prediction(prediction);
                })
            }
            CustomEncoderControl::StreamChannels(v) => to_status(
                Channels::try_from(v)
                    .and_then(|channels| rust.set_stream_channels(channels))
                    .map(|()| OPUS_OK),
            ),
        }
    }
}

/// An opurs custom decoder and a C custom decoder fed the same operations.
#[derive(Debug)]
pub struct CustomDecoderPair<A: Reference = Float> {
    rust: Box<custom::Decoder<A>>,
    c: CCustomDecoder,
    channels: usize,
}

impl CustomDecoderPair {
    /// Creates both decoders with floating-point arithmetic for the mode
    /// `CustomMode::find(sample_rate, frame_size)` returns.
    pub fn new(sample_rate: i32, frame_size: i32, channels: Channels) -> Result<Self, Divergence> {
        Self::with_arithmetic(Float, sample_rate, frame_size, channels)
    }
}

impl<A: Reference> CustomDecoderPair<A> {
    /// Creates both decoders for the mode `CustomMode::find(sample_rate, frame_size)`
    /// returns.
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: i32,
        frame_size: i32,
        channels: Channels,
    ) -> Result<Self, Divergence> {
        let count = if channels == Channels::Mono { 1 } else { 2 };
        let rust = CustomMode::find(sample_rate, frame_size)
            .and_then(|mode| {
                custom::Decoder::with_arithmetic(arithmetic, mode_rate(mode)?, channels)
            })
            .map_err(i32::from);
        let c = CMode::new(A::CUSTOM_C, sample_rate, frame_size)
            .and_then(|mode| CCustomDecoder::with_mode(mode, i32::from(channels)));
        match (rust, c) {
            (Ok(rust), Ok(c)) => Ok(Self {
                rust: Box::new(rust),
                c,
                channels: count,
            }),
            (rust, c) => Err(Divergence::Creation {
                rust: rust.map_or_else(|code| code, |_| OPUS_OK),
                c: c.map_or_else(|code| code, |_| OPUS_OK),
            }),
        }
    }

    /// Applies `op` to both decoders and compares results, samples and state.
    pub fn apply(&mut self, op: &CustomDecoderOp) -> Result<(), Divergence> {
        match op {
            CustomDecoderOp::Decode {
                packet,
                format,
                frame_size,
            } => self.decode(packet, *format, *frame_size)?,
            CustomDecoderOp::Signalling(value) => {
                self.rust.set_header(to_header(*value));
                compare_codes(OPUS_OK, self.c.set(CELT_SET_SIGNALLING_REQUEST, *value))?;
            }
            CustomDecoderOp::PhaseInversionDisabled(value) => {
                let rust = set_or_reject(PhaseInversion::try_from(*value), |phase_inversion| {
                    self.rust.set_phase_inversion(phase_inversion);
                });
                let request = OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST;
                compare_codes(rust, self.c.set(request, *value))?;
            }
            CustomDecoderOp::EndBand(value) => {
                let rust = set_or_reject(narrow::<EndBand>(*value), |end_band| {
                    self.rust.set_end_band(end_band);
                });
                compare_codes(rust, self.c.set(CELT_SET_END_BAND_REQUEST, *value))?;
            }
            CustomDecoderOp::StreamChannels(value) => {
                let rust = set_or_reject(Channels::try_from(*value), |channels| {
                    self.rust.set_stream_channels(channels);
                });
                compare_codes(rust, self.c.set(CELT_SET_CHANNELS_REQUEST, *value))?;
            }
            CustomDecoderOp::Reset => {
                self.rust.reset();
                compare_codes(OPUS_OK, self.c.reset())?;
            }
        }
        let rust = &mut self.rust;
        let rust = CustomDecoderState {
            complexity: rust.complexity(),
            lookahead: saturate(rust.lookahead()),
            pitch: saturate(rust.pitch()),
            final_range: rust.final_range(),
            phase_inversion_disabled: i32::from(rust.phase_inversion()),
            error: i32::from(rust.take_error()),
        };
        let c = self.c.state();
        if rust == c {
            Ok(())
        } else {
            Err(Divergence::CustomDecoderState { rust, c })
        }
    }

    /// Decodes on both sides and compares return values and samples.
    fn decode(
        &mut self,
        packet: &[u8],
        format: SampleFormat,
        frame_size: u16,
    ) -> Result<(), Divergence> {
        let len = usize::from(frame_size) * self.channels;
        let frame_size = i32::from(frame_size);
        let input = if packet.is_empty() {
            Input::Lost
        } else {
            Input::Packet(packet)
        };
        match format {
            SampleFormat::I16 => {
                let mut rust = vec![0i16; len];
                let mut c = vec![0i16; len];
                let rust_ret = to_status(self.rust.decode(input, &mut rust));
                let c_ret = self.c.decode16(packet, &mut c, frame_size);
                compare_output(rust_ret, c_ret, &rust, &c, self.channels, |s| {
                    u32::from(s.cast_unsigned())
                })
            }
            SampleFormat::I24 => {
                let mut rust = vec![0i32; len];
                let mut c = vec![0i32; len];
                let rust_ret = to_status(self.rust.decode24(input, &mut rust));
                let c_ret = self.c.decode24(packet, &mut c, frame_size);
                compare_output(
                    rust_ret,
                    c_ret,
                    &rust,
                    &c,
                    self.channels,
                    i32::cast_unsigned,
                )
            }
            SampleFormat::F32 => {
                let mut rust = vec![0f32; len];
                let mut c = vec![0f32; len];
                let rust_ret = to_status(self.rust.decode_float(input, &mut rust));
                let c_ret = self.c.decode_float(packet, &mut c, frame_size);
                compare_output(rust_ret, c_ret, &rust, &c, self.channels, f32::to_bits)
            }
        }
    }
}

/// A static C custom mode. C never frees static modes.
#[derive(Clone, Copy, Debug)]
struct CMode {
    library: &'static CustomLibrary,
    mode: NonNull<OpusCustomMode>,
}

impl CMode {
    fn new(
        library: &'static CustomLibrary,
        sample_rate: i32,
        frame_size: i32,
    ) -> Result<Self, i32> {
        let mut error = OPUS_OK;
        // SAFETY: `error` is a live `int` the call writes its status into.
        let mode =
            unsafe { (library.opus_custom_mode_create)(sample_rate, frame_size, &raw mut error) };
        let mode = NonNull::new(mode).ok_or(error)?;
        Ok(Self { library, mode })
    }
}

/// A C custom encoder producing reference packets, destroyed on drop.
#[derive(Debug)]
pub struct CCustomEncoder {
    library: &'static CustomLibrary,
    encoder: NonNull<OpusCustomEncoder>,
    channels: usize,
}

impl CCustomEncoder {
    /// Creates an encoder with floating-point arithmetic for the mode
    /// `CustomMode::find(sample_rate, frame_size)` returns, or returns the C error code.
    pub fn new(sample_rate: i32, frame_size: i32, channels: i32) -> Result<Self, i32> {
        Self::with_mode(
            CMode::new(Float::CUSTOM_C, sample_rate, frame_size)?,
            channels,
        )
    }

    fn with_mode(CMode { library, mode }: CMode, channels: i32) -> Result<Self, i32> {
        let mut error = OPUS_OK;
        // SAFETY: `mode` points to a static mode of the same library, and `error` is a live `int`
        // the call writes its status into. C checks `channels` before it initializes the state.
        let encoder = unsafe {
            (library.opus_custom_encoder_create)(mode.as_ptr(), channels, &raw mut error)
        };
        let encoder = NonNull::new(encoder).ok_or(error)?;
        let channels = usize::try_from(channels).unwrap_or(0);
        Ok(Self {
            library,
            encoder,
            channels,
        })
    }

    /// Applies an encoder control taking one integer and returns the C status code.
    ///
    /// A request whose C handler takes anything but one `opus_int32` returns `OPUS_BAD_ARG`
    /// without reaching C, as do the values that only opurs rejects.
    pub fn set(&mut self, request: i32, value: i32) -> i32 {
        let is_rejected = match request {
            CELT_SET_END_BAND_REQUEST => LOW_END_BANDS.contains(&value),
            CELT_SET_CHANNELS_REQUEST => value == 2 && self.channels == 1,
            _ => !ENCODER_INT_REQUESTS.contains(&request),
        };
        if is_rejected {
            return OPUS_BAD_ARG;
        }
        // SAFETY: the encoder belongs to the library and lives until drop, and every request in
        // `ENCODER_INT_REQUESTS` has a handler reading at most one `opus_int32`, given as `value`.
        // The stream keeps at least 13 bands and at most the channels of the encoder, as the encode
        // functions of C need.
        unsafe { (self.library.opus_custom_encoder_ctl)(self.encoder.as_ptr(), request, value) }
    }

    fn reset(&mut self) -> i32 {
        // SAFETY: the encoder belongs to the library and lives until drop, and this request's
        // handler reads no argument.
        unsafe { (self.library.opus_custom_encoder_ctl)(self.encoder.as_ptr(), OPUS_RESET_STATE) }
    }

    /// Returns an encoder control value, or `i32::MIN` if the control fails.
    ///
    /// The C handler of `request` must write one `opus_int32` through its pointer argument.
    fn get(&mut self, request: i32) -> i32 {
        let mut value = i32::MIN;
        // SAFETY: the encoder belongs to the library and lives until drop, and every caller passes
        // a request with a handler writing exactly one `opus_int32` through the pointer to the
        // local `value`.
        unsafe {
            (self.library.opus_custom_encoder_ctl)(self.encoder.as_ptr(), request, &raw mut value)
        };
        value
    }

    fn state(&mut self) -> CustomEncoderState {
        let mut final_range = 0u32;
        // SAFETY: the encoder belongs to the library and lives until drop, and this request's
        // handler writes exactly one `opus_uint32` through the pointer to the local `final_range`.
        unsafe {
            (self.library.opus_custom_encoder_ctl)(
                self.encoder.as_ptr(),
                OPUS_GET_FINAL_RANGE_REQUEST,
                &raw mut final_range,
            )
        };
        CustomEncoderState {
            lsb_depth: self.get(OPUS_GET_LSB_DEPTH_REQUEST),
            phase_inversion_disabled: self.get(OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST),
            final_range,
            #[cfg(feature = "qext")]
            qext: self.get(OPUS_GET_QEXT_REQUEST),
        }
    }

    /// Encodes `pcm` into `output` and returns the C return value.
    ///
    /// The frame size is `pcm.len() / channels`. C may write one byte before `output` and one
    /// past a 2-byte `output`, and both bytes are dropped.
    pub fn encode_into(&mut self, pcm: &Pcm, output: &mut [u8]) -> i32 {
        let mut buffer = vec![0u8; output.len() + 2];
        let ret = self.encode_with_spare_bytes(pcm, &mut buffer);
        output.copy_from_slice(&buffer[1..=output.len()]);
        ret
    }

    /// Encodes into `buffer` without its first and last bytes.
    // With QEXT and no signalling, upstream sets the code 3 bits in the byte before its output
    // (`compressed[-1] |= 0x03`), and CBR can write one byte past a 2-byte output.
    fn encode_with_spare_bytes(&mut self, pcm: &Pcm, buffer: &mut [u8]) -> i32 {
        let frame_size = i32::try_from(pcm.len() / self.channels.max(1)).unwrap_or(i32::MAX);
        let max_bytes = i32::try_from(buffer.len().saturating_sub(2)).unwrap_or(i32::MAX);
        // Derived from the whole buffer, so C's writes to either spare byte stay inside it.
        let output = buffer.as_mut_ptr().wrapping_add(1);
        let encoder = self.encoder.as_ptr();
        match pcm {
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds the
            // `frame_size * channels` samples C reads, and `output` points one byte into `buffer`,
            // which holds the byte before it, `max_bytes` bytes and one byte past them.
            Pcm::I16(samples) => unsafe {
                (self.library.opus_custom_encode)(
                    encoder,
                    samples.as_ptr(),
                    frame_size,
                    output,
                    max_bytes,
                )
            },
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds the
            // `frame_size * channels` samples C reads, and `output` points one byte into `buffer`,
            // which holds the byte before it, `max_bytes` bytes and one byte past them.
            Pcm::I24(samples) => unsafe {
                (self.library.opus_custom_encode24)(
                    encoder,
                    samples.as_ptr(),
                    frame_size,
                    output,
                    max_bytes,
                )
            },
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds the
            // `frame_size * channels` samples C reads, and `output` points one byte into `buffer`,
            // which holds the byte before it, `max_bytes` bytes and one byte past them.
            Pcm::F32(samples) => unsafe {
                (self.library.opus_custom_encode_float)(
                    encoder,
                    samples.as_ptr(),
                    frame_size,
                    output,
                    max_bytes,
                )
            },
        }
    }
}

impl Drop for CCustomEncoder {
    fn drop(&mut self) {
        // SAFETY: the pointer comes from `opus_custom_encoder_create` of the same library, and
        // `drop` runs once, so it is freed exactly once and never used afterwards.
        unsafe { (self.library.opus_custom_encoder_destroy)(self.encoder.as_ptr()) };
    }
}

/// A C custom decoder, destroyed on drop.
#[derive(Debug)]
struct CCustomDecoder {
    library: &'static CustomLibrary,
    decoder: NonNull<OpusCustomDecoder>,
}

impl CCustomDecoder {
    fn with_mode(CMode { library, mode }: CMode, channels: i32) -> Result<Self, i32> {
        let mut error = OPUS_OK;
        // SAFETY: `mode` points to a static mode of the same library, and `error` is a live `int`
        // the call writes its status into. C checks `channels` before it initializes the state.
        let decoder = unsafe {
            (library.opus_custom_decoder_create)(mode.as_ptr(), channels, &raw mut error)
        };
        let decoder = NonNull::new(decoder).ok_or(error)?;
        Ok(Self { library, decoder })
    }

    /// Applies a decoder control taking one integer and returns the C status code.
    ///
    /// A request missing in `DECODER_INT_REQUESTS` returns `OPUS_BAD_ARG` without reaching C, as
    /// do the end bands that only opurs rejects.
    fn set(&mut self, request: i32, value: i32) -> i32 {
        let is_low = request == CELT_SET_END_BAND_REQUEST && LOW_END_BANDS.contains(&value);
        if is_low || !DECODER_INT_REQUESTS.contains(&request) {
            return OPUS_BAD_ARG;
        }
        // SAFETY: the decoder belongs to the library and lives until drop, and every request in
        // `DECODER_INT_REQUESTS` has a handler reading exactly one `opus_int32`, given as `value`.
        unsafe { (self.library.opus_custom_decoder_ctl)(self.decoder.as_ptr(), request, value) }
    }

    fn reset(&mut self) -> i32 {
        // SAFETY: the decoder belongs to the library and lives until drop, and this request's
        // handler reads no argument.
        unsafe { (self.library.opus_custom_decoder_ctl)(self.decoder.as_ptr(), OPUS_RESET_STATE) }
    }

    /// Returns a decoder control value, or `i32::MIN` if the control fails.
    ///
    /// The C handler of `request` must write one `opus_int32` through its pointer argument.
    fn get(&mut self, request: i32) -> i32 {
        let mut value = i32::MIN;
        // SAFETY: the decoder belongs to the library and lives until drop, and every caller passes
        // a request with a handler writing exactly one `opus_int32` through the pointer to the
        // local `value`.
        unsafe {
            (self.library.opus_custom_decoder_ctl)(self.decoder.as_ptr(), request, &raw mut value)
        };
        value
    }

    fn state(&mut self) -> CustomDecoderState {
        let mut final_range = 0u32;
        // SAFETY: the decoder belongs to the library and lives until drop, and this request's
        // handler writes exactly one `opus_uint32` through the pointer to the local `final_range`.
        unsafe {
            (self.library.opus_custom_decoder_ctl)(
                self.decoder.as_ptr(),
                OPUS_GET_FINAL_RANGE_REQUEST,
                &raw mut final_range,
            )
        };
        CustomDecoderState {
            complexity: self.get(OPUS_GET_COMPLEXITY_REQUEST),
            lookahead: self.get(OPUS_GET_LOOKAHEAD_REQUEST),
            pitch: self.get(OPUS_GET_PITCH_REQUEST),
            final_range,
            phase_inversion_disabled: self.get(OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST),
            error: self.get(CELT_GET_AND_CLEAR_ERROR_REQUEST),
        }
    }

    /// Returns the packet pointer and length C takes, with a null pointer for a lost frame.
    fn packet_args(packet: &[u8]) -> (*const u8, i32) {
        if packet.is_empty() {
            (ptr::null(), 0)
        } else {
            (
                packet.as_ptr(),
                i32::try_from(packet.len()).unwrap_or(i32::MAX),
            )
        }
    }

    fn decode16(&mut self, packet: &[u8], pcm: &mut [i16], frame_size: i32) -> i32 {
        let (data, len) = Self::packet_args(packet);
        // SAFETY: the decoder belongs to the library and lives until drop, `data` is null or covers
        // `len` bytes, and `pcm` holds the `frame_size * channels` samples C may write.
        unsafe {
            (self.library.opus_custom_decode)(
                self.decoder.as_ptr(),
                data,
                len,
                pcm.as_mut_ptr(),
                frame_size,
            )
        }
    }

    fn decode24(&mut self, packet: &[u8], pcm: &mut [i32], frame_size: i32) -> i32 {
        let (data, len) = Self::packet_args(packet);
        // SAFETY: the decoder belongs to the library and lives until drop, `data` is null or covers
        // `len` bytes, and `pcm` holds the `frame_size * channels` samples C may write.
        unsafe {
            (self.library.opus_custom_decode24)(
                self.decoder.as_ptr(),
                data,
                len,
                pcm.as_mut_ptr(),
                frame_size,
            )
        }
    }

    fn decode_float(&mut self, packet: &[u8], pcm: &mut [f32], frame_size: i32) -> i32 {
        let (data, len) = Self::packet_args(packet);
        // SAFETY: the decoder belongs to the library and lives until drop, `data` is null or covers
        // `len` bytes, and `pcm` holds the `frame_size * channels` samples C may write.
        unsafe {
            (self.library.opus_custom_decode_float)(
                self.decoder.as_ptr(),
                data,
                len,
                pcm.as_mut_ptr(),
                frame_size,
            )
        }
    }
}

impl Drop for CCustomDecoder {
    fn drop(&mut self) {
        // SAFETY: the pointer comes from `opus_custom_decoder_create` of the same library, and
        // `drop` runs once, so it is freed exactly once and never used afterwards.
        unsafe { (self.library.opus_custom_decoder_destroy)(self.decoder.as_ptr()) };
    }
}
