//! Lockstep comparison of opurs against the C reference library.

use std::ptr::{self, NonNull};

use libopus_sys as c;

use crate::opus::opus_defines::{
    OPUS_BAD_ARG, OPUS_GET_BANDWIDTH_REQUEST, OPUS_GET_COMPLEXITY_REQUEST,
    OPUS_GET_FINAL_RANGE_REQUEST, OPUS_GET_GAIN_REQUEST, OPUS_GET_IGNORE_EXTENSIONS_REQUEST,
    OPUS_GET_LAST_PACKET_DURATION_REQUEST, OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
    OPUS_GET_PITCH_REQUEST, OPUS_GET_SAMPLE_RATE_REQUEST, OPUS_OK, OPUS_RESET_STATE,
    OPUS_SET_COMPLEXITY_REQUEST, OPUS_SET_GAIN_REQUEST, OPUS_SET_IGNORE_EXTENSIONS_REQUEST,
    OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST,
};
use crate::{Channels, ErrorCode, OpusDecoder, SampleRate};

const MAX_PACKET: usize = 4000;

/// A sample format of the decode API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    I16,
    I24,
    F32,
}

/// An operation on a decoder.
#[derive(Clone, Debug)]
pub enum DecoderOp {
    /// Decodes `packet`, or conceals a lost packet when it is empty.
    Decode {
        packet: Vec<u8>,
        format: SampleFormat,
        frame_size: u16,
        fec: bool,
    },
    SetGain(i32),
    SetComplexity(i32),
    SetPhaseInversionDisabled(bool),
    SetIgnoreExtensions(bool),
    Reset,
}

/// A decoder's state as its getters report it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderState {
    pub final_range: u32,
    pub last_packet_duration: i32,
    pub bandwidth: i32,
    pub pitch: i32,
    pub gain: i32,
    pub sample_rate: i32,
    pub complexity: i32,
    pub phase_inversion_disabled: i32,
    pub ignore_extensions: i32,
}

impl DecoderState {
    fn from_rust(decoder: &mut OpusDecoder) -> Self {
        Self {
            final_range: decoder.final_range(),
            last_packet_duration: decoder.last_packet_duration(),
            bandwidth: decoder.bandwidth(),
            pitch: decoder.pitch(),
            gain: decoder.gain(),
            sample_rate: decoder.sample_rate(),
            complexity: decoder.complexity(),
            phase_inversion_disabled: i32::from(decoder.phase_inversion_disabled()),
            ignore_extensions: i32::from(decoder.ignore_extensions()),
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
        }
    }
}

/// A difference between opurs and C.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Divergence {
    Creation {
        rust: i32,
        c: i32,
    },
    ReturnCode {
        rust: i32,
        c: i32,
    },
    /// The first differing output sample, as raw bits.
    Sample {
        index: usize,
        rust: u32,
        c: u32,
    },
    State {
        rust: DecoderState,
        c: DecoderState,
    },
}

/// An opurs decoder and a C decoder fed the same operations.
pub struct DecoderPair {
    rust: Box<OpusDecoder>,
    c: CDecoder,
    channels: usize,
}

impl DecoderPair {
    /// Creates both decoders.
    pub fn new(sample_rate: SampleRate, channels: Channels) -> Result<Self, Divergence> {
        let rust = OpusDecoder::new(sample_rate, channels).map(Box::new);
        let c = CDecoder::new(sample_rate.into(), channels.into());
        match (rust, c) {
            (Ok(rust), Ok(c)) => Ok(Self {
                rust,
                c,
                channels: if channels == Channels::Mono { 1 } else { 2 },
            }),
            (rust, c) => Err(Divergence::Creation {
                rust: rust.map_or_else(i32::from, |_| OPUS_OK),
                c: c.map_or_else(|code| code, |_| OPUS_OK),
            }),
        }
    }

    /// Applies `op` to both decoders and compares results and state.
    pub fn apply(&mut self, op: &DecoderOp) -> Result<(), Divergence> {
        match op {
            DecoderOp::Decode {
                packet,
                format,
                frame_size,
                fec,
            } => self.decode(packet, *format, *frame_size, *fec)?,
            DecoderOp::SetGain(gain) => compare_codes(
                to_status(self.rust.set_gain(*gain).map(|()| OPUS_OK)),
                self.c.set(OPUS_SET_GAIN_REQUEST, *gain),
            )?,
            DecoderOp::SetComplexity(complexity) => compare_codes(
                to_status(self.rust.set_complexity(*complexity).map(|()| OPUS_OK)),
                self.c.set(OPUS_SET_COMPLEXITY_REQUEST, *complexity),
            )?,
            DecoderOp::SetPhaseInversionDisabled(disabled) => {
                self.rust.set_phase_inversion_disabled(*disabled);
                let c = self.c.set(
                    OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST,
                    i32::from(*disabled),
                );
                compare_codes(OPUS_OK, c)?;
            }
            DecoderOp::SetIgnoreExtensions(ignore) => {
                self.rust.set_ignore_extensions(*ignore);
                let c = self
                    .c
                    .set(OPUS_SET_IGNORE_EXTENSIONS_REQUEST, i32::from(*ignore));
                compare_codes(OPUS_OK, c)?;
            }
            DecoderOp::Reset => {
                self.rust.reset();
                compare_codes(OPUS_OK, self.c.reset())?;
            }
        }
        let rust = DecoderState::from_rust(&mut self.rust);
        let c = DecoderState::from_c(&mut self.c);
        if rust == c {
            Ok(())
        } else {
            Err(Divergence::State { rust, c })
        }
    }

    fn decode(
        &mut self,
        packet: &[u8],
        format: SampleFormat,
        frame_size: u16,
        fec: bool,
    ) -> Result<(), Divergence> {
        let len = usize::from(frame_size) * self.channels;
        let frame_size = i32::from(frame_size);
        let data = if packet.is_empty() {
            ptr::null()
        } else {
            packet.as_ptr()
        };
        let data_len = i32::try_from(packet.len()).unwrap_or(i32::MAX);
        let decode_fec = i32::from(fec);
        let decoder = self.c.0.as_ptr();
        // The C decoder writes up to `frame_size * channels` samples, so every
        // output buffer below must hold `len` samples.
        match format {
            SampleFormat::I16 => {
                let mut rust = vec![0i16; len];
                let mut c = vec![0i16; len];
                let rust_ret = to_status(self.rust.decode(packet, &mut rust, frame_size, fec));
                let c_ret = unsafe {
                    c::opus_decode(
                        decoder,
                        data,
                        data_len,
                        c.as_mut_ptr(),
                        frame_size,
                        decode_fec,
                    )
                };
                compare_output(rust_ret, c_ret, &rust, &c, self.channels, |s| {
                    u32::from(s.cast_unsigned())
                })
            }
            SampleFormat::I24 => {
                let mut rust = vec![0i32; len];
                let mut c = vec![0i32; len];
                let rust_ret = to_status(self.rust.decode24(packet, &mut rust, frame_size, fec));
                let c_ret = unsafe {
                    c::opus_decode24(
                        decoder,
                        data,
                        data_len,
                        c.as_mut_ptr(),
                        frame_size,
                        decode_fec,
                    )
                };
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
                let rust_ret =
                    to_status(self.rust.decode_float(packet, &mut rust, frame_size, fec));
                let c_ret = unsafe {
                    c::opus_decode_float(
                        decoder,
                        data,
                        data_len,
                        c.as_mut_ptr(),
                        frame_size,
                        decode_fec,
                    )
                };
                compare_output(rust_ret, c_ret, &rust, &c, self.channels, f32::to_bits)
            }
        }
    }
}

struct CDecoder(NonNull<c::OpusDecoder>);

impl CDecoder {
    fn new(sample_rate: i32, channels: i32) -> Result<Self, i32> {
        let mut error = OPUS_OK;
        let decoder = unsafe { c::opus_decoder_create(sample_rate, channels, &mut error) };
        NonNull::new(decoder).map(Self).ok_or(error)
    }

    fn set(&mut self, request: i32, value: i32) -> i32 {
        unsafe { c::opus_decoder_ctl(self.0.as_ptr(), request, value) }
    }

    fn get(&mut self, request: i32) -> i32 {
        let mut value = i32::MIN;
        unsafe { c::opus_decoder_ctl(self.0.as_ptr(), request, &mut value as *mut i32) };
        value
    }

    fn final_range(&mut self) -> u32 {
        let mut value = 0u32;
        unsafe {
            c::opus_decoder_ctl(
                self.0.as_ptr(),
                OPUS_GET_FINAL_RANGE_REQUEST,
                &mut value as *mut u32,
            )
        };
        value
    }

    fn reset(&mut self) -> i32 {
        unsafe { c::opus_decoder_ctl(self.0.as_ptr(), OPUS_RESET_STATE) }
    }
}

impl Drop for CDecoder {
    fn drop(&mut self) {
        unsafe { c::opus_decoder_destroy(self.0.as_ptr()) };
    }
}

/// A C encoder producing reference packets.
pub struct CEncoder {
    encoder: NonNull<c::OpusEncoder>,
    channels: usize,
}

impl CEncoder {
    /// Creates an encoder, or returns the C error code.
    pub fn new(sample_rate: i32, channels: i32, application: i32) -> Result<Self, i32> {
        let mut error = OPUS_OK;
        let encoder =
            unsafe { c::opus_encoder_create(sample_rate, channels, application, &mut error) };
        let encoder = NonNull::new(encoder).ok_or(error)?;
        let channels = usize::try_from(channels).map_err(|_| OPUS_BAD_ARG)?;
        Ok(Self { encoder, channels })
    }

    /// Applies an integer encoder control and returns the C status code.
    pub fn set(&mut self, request: i32, value: i32) -> i32 {
        unsafe { c::opus_encoder_ctl(self.encoder.as_ptr(), request, value) }
    }

    /// Encodes one frame of interleaved `pcm`, or returns the C error code.
    pub fn encode(&mut self, pcm: &[i16], frame_size: i32) -> Result<Vec<u8>, i32> {
        let samples = usize::try_from(frame_size).map_err(|_| OPUS_BAD_ARG)? * self.channels;
        if pcm.len() < samples {
            return Err(OPUS_BAD_ARG);
        }
        let mut packet = vec![0u8; MAX_PACKET];
        let ret = unsafe {
            c::opus_encode(
                self.encoder.as_ptr(),
                pcm.as_ptr(),
                frame_size,
                packet.as_mut_ptr(),
                MAX_PACKET as i32,
            )
        };
        let len = usize::try_from(ret).map_err(|_| ret)?;
        packet.truncate(len);
        Ok(packet)
    }
}

impl Drop for CEncoder {
    fn drop(&mut self) {
        unsafe { c::opus_encoder_destroy(self.encoder.as_ptr()) };
    }
}

fn to_status<T: TryInto<i32>>(result: Result<T, ErrorCode>) -> i32 {
    match result {
        Ok(value) => value.try_into().unwrap_or(i32::MAX),
        Err(code) => i32::from(code),
    }
}

fn compare_codes(rust: i32, c: i32) -> Result<(), Divergence> {
    if rust == c {
        Ok(())
    } else {
        Err(Divergence::ReturnCode { rust, c })
    }
}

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
