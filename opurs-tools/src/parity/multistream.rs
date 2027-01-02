//! Lockstep comparison of the multistream and projection codecs with C.

use std::{
    ffi::c_void,
    mem::ManuallyDrop,
    ptr::{self, NonNull},
};

#[cfg(feature = "qext")]
use libopus_sys::OPUS_GET_QEXT_REQUEST;
#[cfg(feature = "osce")]
use libopus_sys::OPUS_SET_OSCE_BWE_REQUEST;
use libopus_sys::{
    OPUS_ALLOC_FAIL, OPUS_AUTO, OPUS_BAD_ARG, OPUS_FRAMESIZE_ARG, OPUS_GET_APPLICATION_REQUEST,
    OPUS_GET_BANDWIDTH_REQUEST, OPUS_GET_BITRATE_REQUEST, OPUS_GET_COMPLEXITY_REQUEST,
    OPUS_GET_DTX_REQUEST, OPUS_GET_EXPERT_FRAME_DURATION_REQUEST, OPUS_GET_FINAL_RANGE_REQUEST,
    OPUS_GET_FORCE_CHANNELS_REQUEST, OPUS_GET_GAIN_REQUEST, OPUS_GET_INBAND_FEC_REQUEST,
    OPUS_GET_LAST_PACKET_DURATION_REQUEST, OPUS_GET_LOOKAHEAD_REQUEST, OPUS_GET_LSB_DEPTH_REQUEST,
    OPUS_GET_MAX_BANDWIDTH_REQUEST, OPUS_GET_PACKET_LOSS_PERC_REQUEST,
    OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST, OPUS_GET_PREDICTION_DISABLED_REQUEST,
    OPUS_GET_SAMPLE_RATE_REQUEST, OPUS_GET_SIGNAL_REQUEST, OPUS_GET_VBR_CONSTRAINT_REQUEST,
    OPUS_GET_VBR_REQUEST, OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST,
    OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST, OPUS_OK,
    OPUS_PROJECTION_GET_DEMIXING_MATRIX_GAIN_REQUEST, OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
    OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST, OPUS_RESET_STATE,
    OPUS_SET_COMPLEXITY_REQUEST, OPUS_SET_GAIN_REQUEST, OPUS_SET_IGNORE_EXTENSIONS_REQUEST,
    OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, OPUS_UNIMPLEMENTED, OpusDecoder, OpusEncoder,
    OpusMSDecoder, OpusMSEncoder,
};
#[cfg(feature = "qext")]
use opurs::Qext;
use opurs::{
    Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, Error, Float, FrameDuration,
    InbandFec, Input, LsbDepth, Mode, PacketLoss, PhaseInversion, Prediction, RateControl,
    SampleRate, Signal, internals,
    multistream::{self, Layout, MappingFamily},
    packet::count_samples,
    projection::{self, DemixingMatrix},
};

#[cfg(feature = "dred")]
use super::DredPair;
#[cfg(any(feature = "qext", feature = "hot-functions"))]
use super::as_float;
#[cfg(feature = "qext")]
use super::as_float_mut;
use super::{
    DecoderOp, DecoderPair, DecoderState, Divergence, ENCODER_INT_REQUESTS, EncoderControl,
    EncoderOp, EncoderPair, EncoderState, Library, PacketPart, Pcm, Query, Reference, SampleFormat,
    VbrFlags, compare_bytes, compare_codes, compare_output, compare_query, narrow, saturate,
    set_or_reject, to_option, to_status,
};

/// The mapping family of an ambisonics projection.
const PROJECTION_FAMILY: i32 = 3;
/// C's private request for the surround mask of an encoder.
const OPUS_SET_ENERGY_MASK_REQUEST: i32 = 10026;

/// How a multistream or projection encoder assigns channels to streams.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncoderLayout {
    /// Streams and a channel table given directly, as `opus_multistream_encoder_create` takes
    /// them.
    Explicit {
        /// The input channel count.
        channels: i32,
        /// The stream count.
        streams: i32,
        /// The number of streams carrying two channels.
        coupled_streams: i32,
        /// The stream channel for each input channel, or 255 to drop it.
        mapping: Vec<u8>,
    },
    /// The streams `opus_multistream_surround_encoder_create` picks for a mapping family.
    Surround {
        /// The input channel count.
        channels: i32,
        /// The mapping family.
        mapping_family: i32,
    },
    /// The ambisonics projection `opus_projection_ambisonics_encoder_create` sets up.
    Projection {
        /// The input channel count.
        channels: i32,
    },
}

/// The streams of a multistream packet and the output channels they decode to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamLayout {
    /// The output channel count.
    pub channels: i32,
    /// The stream count.
    pub streams: i32,
    /// The number of streams carrying two channels.
    pub coupled_streams: i32,
    /// How decoded streams become output channels.
    pub mapping: ChannelMap,
}

impl StreamLayout {
    /// Returns the counts of an opurs layout with `mapping`.
    fn from_rust(layout: &Layout, mapping: ChannelMap) -> Self {
        Self {
            channels: saturate(layout.channels()),
            streams: saturate(layout.streams()),
            coupled_streams: saturate(layout.coupled_streams()),
            mapping,
        }
    }

    /// Returns the channel count of a stream.
    #[must_use]
    pub fn stream_channels(&self, stream: u8) -> usize {
        if i32::from(stream) < self.coupled_streams {
            2
        } else {
            1
        }
    }
}

/// How decoded streams become output channels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChannelMap {
    /// The decoded channel for each output channel, or 255 for silence.
    Table(Vec<u8>),
    /// A demixing matrix, as `OPUS_PROJECTION_GET_DEMIXING_MATRIX` returns it.
    Demixing {
        /// The serialized matrix.
        matrix: Vec<u8>,
        /// The matrix gain in Q8 dB.
        gain: i32,
    },
}

/// A multistream or projection encoder's state as its getters report it.
///
/// C reads every setting but the bitrate and the frame duration from the first stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultistreamEncoderState {
    /// The range coder states of the last packet's streams, combined.
    pub final_range: u32,
    /// The bitrate in bits per second.
    pub bitrate: i32,
    /// The lookahead in samples.
    pub lookahead: i32,
    /// The application.
    pub application: i32,
    /// The input sample rate.
    pub sample_rate: i32,
    /// The complexity.
    pub complexity: i32,
    /// The signal type, or `OPUS_AUTO`.
    pub signal: i32,
    /// The bandwidth.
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
    /// 1 if QEXT is enabled.
    #[cfg(feature = "qext")]
    pub qext: i32,
}

/// A multistream or projection decoder's state as its getters report it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultistreamDecoderState {
    /// The range coder states of the last packet's streams, combined.
    pub final_range: u32,
    /// The duration of the last packet, in samples per channel.
    pub last_packet_duration: i32,
    /// The output gain in Q8 dB.
    pub gain: i32,
    /// The output sample rate.
    pub sample_rate: i32,
    /// The first stream's bandwidth.
    pub bandwidth: i32,
    /// The decoder complexity.
    pub complexity: i32,
    /// 1 if stereo phase inversion is disabled.
    pub phase_inversion_disabled: i32,
}

/// An opurs multistream or projection encoder and its C counterpart fed the same operations.
#[derive(Debug)]
pub struct MultistreamEncoderPair<A: Reference = Float> {
    rust: RustEncoder<A>,
    c: CEncoder,
    channels: usize,
    layout: StreamLayout,
    vbr: VbrFlags,
    last_packet: Vec<u8>,
}

impl MultistreamEncoderPair {
    /// Creates both encoders with floating-point arithmetic and compares their state, or returns
    /// `None` if both reject the configuration alike.
    pub fn new(
        sample_rate: SampleRate,
        layout: &EncoderLayout,
        application: Application,
    ) -> Result<Option<Self>, Divergence> {
        Self::with_arithmetic(Float, sample_rate, layout, application)
    }
}

impl<A: Reference> MultistreamEncoderPair<A> {
    /// Creates both encoders and compares their state, or returns `None` if both reject the
    /// configuration alike.
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        layout: &EncoderLayout,
        application: Application,
    ) -> Result<Option<Self>, Divergence> {
        let rate = i32::from(sample_rate);
        let app = i32::from(application);
        let rust = match layout {
            EncoderLayout::Explicit {
                channels,
                streams,
                coupled_streams,
                mapping,
            } => rust_layout(*channels, *streams, *coupled_streams, mapping)
                .and_then(|layout| {
                    multistream::Encoder::with_arithmetic(
                        arithmetic,
                        sample_rate,
                        &layout,
                        application,
                    )
                })
                .map(|encoder| {
                    let mapping = ChannelMap::Table(encoder.layout().mapping().to_vec());
                    let layout = StreamLayout::from_rust(encoder.layout(), mapping);
                    (RustEncoder::Multistream(Box::new(encoder)), layout)
                }),
            EncoderLayout::Surround {
                channels,
                mapping_family,
            } => rust_surround(
                arithmetic,
                sample_rate,
                *channels,
                *mapping_family,
                application,
            )
            .map(|encoder| {
                let mapping = ChannelMap::Table(encoder.layout().mapping().to_vec());
                let layout = StreamLayout::from_rust(encoder.layout(), mapping);
                (RustEncoder::Multistream(Box::new(encoder)), layout)
            }),
            EncoderLayout::Projection { channels } => u8::try_from(*channels)
                .map_err(|_| Error::BadArg)
                .and_then(|channels| {
                    let family = MappingFamily::AmbisonicsProjection;
                    projection::Encoder::with_arithmetic(
                        arithmetic,
                        sample_rate,
                        channels,
                        family,
                        application,
                    )
                })
                .map(|encoder| {
                    let matrix = encoder.demixing_matrix();
                    let mapping = ChannelMap::Demixing {
                        matrix: matrix.as_bytes().to_vec(),
                        gain: i32::from(matrix.gain()),
                    };
                    let layout = StreamLayout::from_rust(encoder.layout(), mapping);
                    (RustEncoder::Projection(Box::new(encoder)), layout)
                }),
        };
        let c = CEncoder::new(A::C, rate, layout, app);
        match (rust, c) {
            (Ok((rust, rust_layout)), Ok((c, c_layout))) => {
                if rust_layout != c_layout {
                    return Err(Divergence::StreamLayout {
                        rust: Box::new(rust_layout),
                        c: Box::new(c_layout),
                    });
                }
                let mut pair = Self {
                    rust,
                    c,
                    channels: usize::try_from(c_layout.channels).unwrap_or(0),
                    layout: c_layout,
                    vbr: VbrFlags::new(1),
                    last_packet: Vec::new(),
                };
                pair.compare_state()?;
                Ok(Some(pair))
            }
            (Err(rust), Err(c)) if i32::from(rust) == c => Ok(None),
            (rust, c) => Err(Divergence::Creation {
                rust: rust.map_or_else(i32::from, |_| OPUS_OK),
                c: c.map_or_else(|code| code, |_| OPUS_OK),
            }),
        }
    }

    /// Returns the stream layout both encoders chose.
    #[must_use]
    pub fn layout(&self) -> &StreamLayout {
        &self.layout
    }

    /// Returns the last packet, empty before the first and after a failed encode.
    #[must_use]
    pub fn last_packet(&self) -> &[u8] {
        &self.last_packet
    }

    /// Applies `op` to both encoders and compares results and state.
    pub fn apply(&mut self, op: &EncoderOp) -> Result<(), Divergence> {
        match op {
            EncoderOp::Encode { pcm, max_bytes } => self.encode(pcm, *max_bytes)?,
            EncoderOp::Set(control) => {
                let (request, value) = control.request();
                let c = self.c.set(request, value);
                compare_codes(self.rust.set(*control, &mut self.vbr), c)?;
            }
            EncoderOp::Reset => {
                self.rust.reset();
                compare_codes(OPUS_OK, self.c.reset())?;
            }
        }
        self.compare_state()
    }

    /// Applies `op` to one stream on both sides, and compares results and state.
    ///
    /// After an encode, [`last_packet`](Self::last_packet) is the packet of the stream.
    ///
    /// Does nothing for the two VBR flags. C sets one flag of all streams and opurs both, so the
    /// streams must keep the same flags.
    pub fn apply_to_stream(&mut self, stream: u8, op: &EncoderOp) -> Result<(), Divergence> {
        if matches!(
            op,
            EncoderOp::Set(EncoderControl::Vbr(_) | EncoderControl::VbrConstraint(_))
        ) {
            return Ok(());
        }
        match (
            self.rust.stream_mut(stream.into()),
            self.c.stream(stream.into()),
        ) {
            (Some(rust), Some(mut c)) => {
                c.channels = self.layout.stream_channels(stream);
                if matches!(op, EncoderOp::Encode { .. }) {
                    clear_surround_mask(rust, &mut c)?;
                }
                EncoderPair::apply_to_both(rust, &mut c, &mut self.vbr, &mut self.last_packet, op)?;
            }
            (rust, c) => compare_codes(stream_status(rust), stream_status(c))?,
        }
        self.compare_state()
    }

    /// Compares the state that the getters report, also of every stream, and with [`Float`] any
    /// accessible private state.
    fn compare_state(&mut self) -> Result<(), Divergence> {
        for stream in 0..self.layout.streams {
            let index = usize::try_from(stream).unwrap_or(usize::MAX);
            if let (Some(rust), Some(mut c)) = (self.rust.stream(index), self.c.stream(stream)) {
                #[cfg(feature = "hot-functions")]
                if let Some(rust) = as_float(rust) {
                    // SAFETY: `c` is a stream's encoder in `self.c`, which belongs to the library
                    // with `Float` and lives until drop, and nothing changes it during the call.
                    unsafe { super::encoder_state::compare(rust, c.encoder) }?;
                }
                let rust = EncoderState::from_rust(rust, self.vbr);
                let c = EncoderState::from_c(&mut c);
                if rust != c {
                    return Err(Divergence::EncoderState {
                        rust: Box::new(rust),
                        c: Box::new(c),
                    });
                }
            }
        }
        #[cfg(feature = "hot-functions")]
        if let (RustEncoder::Multistream(rust), CEncoder::Multistream(_, c)) = (&self.rust, &self.c)
            && let Some(rust) = as_float(&**rust)
        {
            // SAFETY: the encoder belongs to the library with `Float` and lives until drop, and
            // nothing changes it during the call.
            unsafe { super::encoder_state::compare_surround(rust, *c) }?;
        }
        let rust = self.rust.state(self.vbr);
        let c = self.c.state();
        if rust == c {
            Ok(())
        } else {
            Err(Divergence::MultistreamEncoderState {
                rust: Box::new(rust),
                c: Box::new(c),
            })
        }
    }

    /// Encodes on both sides and compares return values and packet bytes.
    fn encode(&mut self, pcm: &Pcm, max_bytes: u16) -> Result<(), Divergence> {
        let frame_size = i32::try_from(pcm.len() / self.channels.max(1)).unwrap_or(i32::MAX);
        let mut rust = vec![0u8; usize::from(max_bytes)];
        let mut c = vec![0u8; usize::from(max_bytes)];
        let rust_ret = self.rust.encode(pcm, &mut rust);
        let c_ret = self.c.encode(pcm, frame_size, &mut c);
        compare_codes(rust_ret, c_ret)?;
        let len = usize::try_from(c_ret).unwrap_or(0);
        compare_bytes(&rust, &c, len)?;
        c.truncate(len);
        self.last_packet = c;
        Ok(())
    }
}

/// Returns the C status of a request for the codec of a stream.
fn stream_status<T>(codec: Option<T>) -> i32 {
    codec.map_or(OPUS_BAD_ARG, |_| OPUS_OK)
}

/// Clears the surround mask of one stream's encoder on both sides.
fn clear_surround_mask<A: Reference>(
    rust: &mut opurs::Encoder<A>,
    c: &mut super::CEncoder,
) -> Result<(), Divergence> {
    // C has the mask only during an encode of all streams.
    let mask = ptr::null::<f32>();
    // SAFETY: the encoder belongs to the library and is live as long as `c` is borrowed, and this
    // request's handler reads one pointer. A null pointer stands for no mask.
    let c = unsafe {
        (c.library.opus_encoder_ctl)(c.encoder.as_ptr(), OPUS_SET_ENERGY_MASK_REQUEST, mask)
    };
    let rust = internals::set_energy_mask(rust, None).map(|()| OPUS_OK);
    compare_codes(to_status(rust), c)
}

/// An opurs multistream or projection decoder and its C counterpart fed the same operations.
#[derive(Debug)]
pub struct MultistreamDecoderPair<A: Reference = Float> {
    rust: RustDecoder<A>,
    c: CDecoder,
    sample_rate: SampleRate,
    layout: StreamLayout,
    channels: usize,
    streams: u8,
    /// The DRED data for the decoders of single streams.
    #[cfg(feature = "dred")]
    dred: DredPair,
}

impl MultistreamDecoderPair {
    /// Creates both decoders with floating-point arithmetic, or returns `None` if both reject the
    /// layout alike.
    pub fn new(sample_rate: SampleRate, layout: &StreamLayout) -> Result<Option<Self>, Divergence> {
        Self::with_arithmetic(Float, sample_rate, layout)
    }
}

impl<A: Reference> MultistreamDecoderPair<A> {
    /// Creates both decoders, or returns `None` if both reject the layout alike.
    pub fn with_arithmetic(
        arithmetic: A,
        sample_rate: SampleRate,
        layout: &StreamLayout,
    ) -> Result<Option<Self>, Divergence> {
        let rate = i32::from(sample_rate);
        let rust = match &layout.mapping {
            ChannelMap::Table(mapping) => rust_layout(
                layout.channels,
                layout.streams,
                layout.coupled_streams,
                mapping,
            )
            .and_then(|layout| {
                multistream::Decoder::with_arithmetic(arithmetic, sample_rate, &layout)
            })
            .map(|decoder| RustDecoder::Multistream(Box::new(decoder))),
            // C's projection decoder maps channel `i` to decoded channel `i`, and never takes the
            // gain.
            ChannelMap::Demixing { matrix, .. } => {
                let identity: Vec<u8> = (0..=u8::MAX).collect();
                let matrix = DemixingMatrix::new(matrix, 0);
                rust_layout(
                    layout.channels,
                    layout.streams,
                    layout.coupled_streams,
                    &identity,
                )
                .and_then(|layout| {
                    projection::Decoder::with_arithmetic(arithmetic, sample_rate, &layout, &matrix)
                })
                .map(|decoder| RustDecoder::Projection(Box::new(decoder)))
            }
        };
        let c = CDecoder::new(A::C, rate, layout);
        match (rust, c) {
            (Ok(rust), Ok(c)) => Ok(Some(Self {
                rust,
                c,
                sample_rate,
                layout: layout.clone(),
                channels: usize::try_from(layout.channels).unwrap_or(0),
                streams: u8::try_from(layout.streams).unwrap_or(0),
                #[cfg(feature = "dred")]
                dred: DredPair::new()?,
            })),
            (Err(rust), Err(c)) if i32::from(rust) == c => Ok(None),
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
                part,
                format,
                frame_size,
            } => self.decode(packet, *part, *format, *frame_size)?,
            DecoderOp::SetGain(gain) => {
                let rust = set_or_reject(i16::try_from(*gain).map_err(|_| Error::BadArg), |gain| {
                    self.rust.set_gain(gain);
                });
                compare_codes(rust, self.c.set(OPUS_SET_GAIN_REQUEST, *gain))?;
            }
            DecoderOp::SetComplexity(complexity) => {
                let rust = set_or_reject(narrow::<Complexity>(*complexity), |complexity| {
                    self.rust.set_complexity(complexity);
                });
                compare_codes(rust, self.c.set(OPUS_SET_COMPLEXITY_REQUEST, *complexity))?;
            }
            DecoderOp::SetPhaseInversionDisabled(flag) => {
                let rust = set_or_reject(PhaseInversion::try_from(*flag), |phase_inversion| {
                    self.rust.set_phase_inversion(phase_inversion);
                });
                let request = OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST;
                compare_codes(rust, self.c.set(request, *flag))?;
            }
            // C's multistream decoders do not implement this request, so only C sees it.
            DecoderOp::SetIgnoreExtensions(flag) => {
                let request = OPUS_SET_IGNORE_EXTENSIONS_REQUEST;
                compare_codes(OPUS_UNIMPLEMENTED, self.c.set(request, *flag))?;
            }
            // C's multistream decoders do not implement this request, so only C sees it.
            #[cfg(feature = "osce")]
            DecoderOp::SetOsceBwe(flag) => {
                let c = self.c.set(OPUS_SET_OSCE_BWE_REQUEST, *flag);
                compare_codes(OPUS_UNIMPLEMENTED, c)?;
            }
            DecoderOp::Reset => {
                self.rust.reset();
                compare_codes(OPUS_OK, self.c.reset())?;
            }
            // Multistream and projection decoders have no DRED API.
            #[cfg(feature = "dred")]
            DecoderOp::DredParse { .. } | DecoderOp::DredProcess | DecoderOp::DredDecode { .. } => {
            }
        }
        self.compare_state()
    }

    /// Applies `op` to one stream on both sides, and compares results and state.
    pub fn apply_to_stream(&mut self, stream: u8, op: &DecoderOp) -> Result<(), Divergence> {
        match (
            self.rust.stream_mut(stream.into()),
            self.c.stream(stream.into()),
        ) {
            (Some(rust), Some(mut c)) => DecoderPair::apply_to_both(
                rust,
                &mut c,
                self.layout.stream_channels(stream),
                #[cfg(feature = "dred")]
                &mut self.dred,
                op,
            )?,
            (rust, c) => compare_codes(stream_status(rust), stream_status(c))?,
        }
        self.compare_state()
    }

    /// Compares the state as the getters report it, also of every stream.
    fn compare_state(&self) -> Result<(), Divergence> {
        for stream in 0..self.streams {
            if let (Some(rust), Some(mut c)) = (
                self.rust.stream(stream.into()),
                self.c.stream(stream.into()),
            ) {
                let rust = DecoderState::from_rust(rust);
                let c = DecoderState::from_c(&mut c);
                if rust != c {
                    return Err(Divergence::DecoderState { rust, c });
                }
            }
        }
        let rust = self.rust.state();
        let c = self.c.state();
        if rust == c {
            Ok(())
        } else {
            Err(Divergence::MultistreamDecoderState { rust, c })
        }
    }

    /// Decodes on both sides and compares return values and output samples.
    ///
    /// Also compares the samples decoded from a packet with `count_samples`.
    ///
    /// The C decoder writes up to `frame_size * channels` samples, so every output buffer
    /// holds that many. They start at one, so a silent channel left unwritten differs from C.
    fn decode(
        &mut self,
        packet: &[u8],
        part: PacketPart,
        format: SampleFormat,
        frame_size: u16,
    ) -> Result<(), Divergence> {
        let len = usize::from(frame_size) * self.channels;
        let frame_size = i32::from(frame_size);
        let fec = part == PacketPart::Fec;
        let input = match part {
            _ if packet.is_empty() => Input::Lost,
            PacketPart::Fec => Input::Fec(packet),
            PacketPart::Audio => Input::Packet(packet),
        };
        let channels = self.channels;
        let samples = match format {
            SampleFormat::I16 => {
                let mut rust = vec![1i16; len];
                let mut c = vec![1i16; len];
                let rust_ret = self.rust.decode_i16(input, &mut rust);
                let c_ret = self.c.decode_i16(packet, &mut c, frame_size, fec);
                compare_output(rust_ret, c_ret, &rust, &c, channels, |s| {
                    u32::from(s.cast_unsigned())
                })?;
                rust_ret
            }
            SampleFormat::I24 => {
                let mut rust = vec![1i32; len];
                let mut c = vec![1i32; len];
                let rust_ret = self.rust.decode_i24(input, &mut rust);
                let c_ret = self.c.decode_i24(packet, &mut c, frame_size, fec);
                compare_output(rust_ret, c_ret, &rust, &c, channels, i32::cast_unsigned)?;
                rust_ret
            }
            SampleFormat::F32 => {
                let mut rust = vec![1f32; len];
                let mut c = vec![1f32; len];
                let rust_ret = self.rust.decode_f32(input, &mut rust);
                let c_ret = self.c.decode_f32(packet, &mut c, frame_size, fec);
                compare_output(rust_ret, c_ret, &rust, &c, channels, f32::to_bits)?;
                rust_ret
            }
        };
        if samples > 0 && matches!(input, Input::Packet(_)) {
            let query = Query::SampleCount(i32::from(self.sample_rate));
            let counted = to_status(count_samples(packet, self.sample_rate));
            compare_query(query, counted, samples)?;
        }
        Ok(())
    }
}

#[derive(Debug)]
enum RustEncoder<A: Reference> {
    Multistream(Box<multistream::Encoder<A>>),
    Projection(Box<projection::Encoder<A>>),
}

/// Applies an [`EncoderControl`] to an opurs multistream or projection encoder.
///
/// Both types have the same setters, and `$float` is the one with [`Float`]. Evaluates to the status
/// C would return.
macro_rules! set_control {
    ($encoder:expr, $float:ty, $control:expr, $vbr:expr) => {{
        let rust = $encoder;
        match $control {
            EncoderControl::Application(v) => match Application::try_from(v) {
                Ok(application) => to_status(rust.set_application(application).map(|()| OPUS_OK)),
                Err(code) => i32::from(code),
            },
            EncoderControl::Bitrate(v) => {
                set_or_reject(Bitrate::try_from(v), |bitrate| rust.set_bitrate(bitrate))
            }
            EncoderControl::Complexity(v) => set_or_reject(narrow::<Complexity>(v), |complexity| {
                rust.set_complexity(complexity)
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
            EncoderControl::Vbr(v) => $vbr.set_vbr(v, |mode| rust.set_rate_control(mode)),
            EncoderControl::VbrConstraint(v) => {
                $vbr.set_constraint(v, |mode| rust.set_rate_control(mode))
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
                    rust.set_prediction(prediction)
                })
            }
            EncoderControl::PhaseInversionDisabled(v) => {
                set_or_reject(PhaseInversion::try_from(v), |phase_inversion| {
                    rust.set_phase_inversion(phase_inversion)
                })
            }
            // C forwards this private request to every stream, and every stream rejects alike.
            EncoderControl::ForceMode(v) => {
                set_or_reject(to_option::<Mode>(v, OPUS_AUTO), |mode| {
                    let mut stream = 0;
                    while let Some(encoder) = rust.stream_mut(stream) {
                        internals::set_force_mode(encoder, mode);
                        stream += 1;
                    }
                })
            }
            // C's multistream and projection encoders have no DRED request.
            #[cfg(feature = "dred")]
            EncoderControl::DredDuration(_) => OPUS_UNIMPLEMENTED,
            // C forwards this request to every stream.
            #[cfg(feature = "qext")]
            EncoderControl::Qext(v) => as_float_mut(rust)
                .map_or(OPUS_UNIMPLEMENTED, |rust: &mut $float| {
                    set_or_reject(Qext::try_from(v), |qext| rust.set_qext(qext))
                }),
        }
    }};
}

/// Reads the state of an opurs multistream or projection encoder.
///
/// Both types have the same getters, and `$float` is the one with [`Float`].
macro_rules! encoder_state {
    ($encoder:expr, $float:ty, $vbr:expr) => {{
        let rust = $encoder;
        let rate_control = rust.rate_control();
        MultistreamEncoderState {
            final_range: rust.final_range(),
            bitrate: saturate(rust.bitrate()),
            lookahead: saturate(rust.lookahead()),
            application: i32::from(rust.application()),
            sample_rate: i32::from(rust.sample_rate()),
            complexity: i32::from(rust.complexity().get()),
            signal: rust.signal().map_or(OPUS_AUTO, i32::from),
            bandwidth: i32::from(rust.bandwidth()),
            max_bandwidth: i32::from(rust.max_bandwidth()),
            vbr: i32::from(rate_control != RateControl::Cbr),
            vbr_constraint: $vbr.constraint_of(rate_control),
            force_channels: rust.force_channels().map_or(OPUS_AUTO, i32::from),
            inband_fec: i32::from(rust.inband_fec()),
            packet_loss_perc: i32::from(rust.packet_loss().get()),
            dtx: i32::from(rust.dtx()),
            lsb_depth: i32::from(rust.lsb_depth().get()),
            expert_frame_duration: rust.frame_duration().map_or(OPUS_FRAMESIZE_ARG, i32::from),
            prediction_disabled: i32::from(rust.prediction()),
            phase_inversion_disabled: i32::from(rust.phase_inversion()),
            #[cfg(feature = "qext")]
            qext: as_float(rust).map_or(i32::MIN, |rust: &$float| rust.qext().into()),
        }
    }};
}

impl<A: Reference> RustEncoder<A> {
    fn set(&mut self, control: EncoderControl, vbr: &mut VbrFlags) -> i32 {
        match self {
            Self::Multistream(encoder) => {
                set_control!(encoder.as_mut(), multistream::Encoder, control, vbr)
            }
            Self::Projection(encoder) => {
                set_control!(encoder.as_mut(), projection::Encoder, control, vbr)
            }
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Multistream(encoder) => encoder.reset(),
            Self::Projection(encoder) => encoder.reset(),
        }
    }

    fn encode(&mut self, pcm: &Pcm, output: &mut [u8]) -> i32 {
        match (self, pcm) {
            (Self::Multistream(encoder), Pcm::I16(samples)) => {
                to_status(encoder.encode(samples, output))
            }
            (Self::Multistream(encoder), Pcm::I24(samples)) => {
                to_status(encoder.encode24(samples, output))
            }
            (Self::Multistream(encoder), Pcm::F32(samples)) => {
                to_status(encoder.encode_float(samples, output))
            }
            (Self::Projection(encoder), Pcm::I16(samples)) => {
                to_status(encoder.encode(samples, output))
            }
            (Self::Projection(encoder), Pcm::I24(samples)) => {
                to_status(encoder.encode24(samples, output))
            }
            (Self::Projection(encoder), Pcm::F32(samples)) => {
                to_status(encoder.encode_float(samples, output))
            }
        }
    }

    fn stream(&self, stream: usize) -> Option<&opurs::Encoder<A>> {
        match self {
            Self::Multistream(encoder) => encoder.stream(stream),
            Self::Projection(encoder) => encoder.stream(stream),
        }
    }

    fn stream_mut(&mut self, stream: usize) -> Option<&mut opurs::Encoder<A>> {
        match self {
            Self::Multistream(encoder) => encoder.stream_mut(stream),
            Self::Projection(encoder) => encoder.stream_mut(stream),
        }
    }

    fn state(&self, vbr: VbrFlags) -> MultistreamEncoderState {
        match self {
            Self::Multistream(encoder) => encoder_state!(&**encoder, multistream::Encoder, vbr),
            Self::Projection(encoder) => encoder_state!(&**encoder, projection::Encoder, vbr),
        }
    }
}

/// A C multistream or projection encoder, destroyed on drop.
#[derive(Debug)]
enum CEncoder {
    Multistream(&'static Library, NonNull<OpusMSEncoder>),
    Projection(&'static Library, NonNull<c_void>),
}

impl CEncoder {
    fn new(
        library: &'static Library,
        rate: i32,
        layout: &EncoderLayout,
        application: i32,
    ) -> Result<(Self, StreamLayout), i32> {
        match layout {
            EncoderLayout::Explicit {
                channels,
                streams,
                coupled_streams,
                mapping,
            } => Self::multistream(
                library,
                rate,
                *channels,
                *streams,
                *coupled_streams,
                mapping,
                application,
            ),
            EncoderLayout::Surround {
                channels,
                mapping_family,
            } => Self::surround(library, rate, *channels, *mapping_family, application),
            EncoderLayout::Projection { channels } => {
                Self::projection(library, rate, *channels, application)
            }
        }
    }

    fn multistream(
        library: &'static Library,
        rate: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
        application: i32,
    ) -> Result<(Self, StreamLayout), i32> {
        // C reads one mapping entry per channel.
        if usize::try_from(channels).map_or(true, |channels| mapping.len() < channels) {
            return Err(OPUS_BAD_ARG);
        }
        let mut error = OPUS_OK;
        // SAFETY: `mapping` holds the `channels` entries C reads, and `error` is a live local C
        // writes once.
        let encoder = unsafe {
            (library.opus_multistream_encoder_create)(
                rate,
                channels,
                streams,
                coupled_streams,
                mapping.as_ptr(),
                application,
                &raw mut error,
            )
        };
        let encoder = NonNull::new(encoder).ok_or(error)?;
        let layout = StreamLayout {
            channels,
            streams,
            coupled_streams,
            mapping: ChannelMap::Table(mapping.to_vec()),
        };
        Ok((Self::Multistream(library, encoder), layout))
    }

    fn surround(
        library: &'static Library,
        rate: i32,
        channels: i32,
        mapping_family: i32,
        application: i32,
    ) -> Result<(Self, StreamLayout), i32> {
        // C writes one mapping entry per channel and accepts at most 255 channels.
        let Some(len) = usize::try_from(channels)
            .ok()
            .filter(|&len| (1..=255).contains(&len))
        else {
            return Err(OPUS_BAD_ARG);
        };
        let mut streams = 0;
        let mut coupled_streams = 0;
        let mut mapping = vec![0u8; len];
        let mut error = OPUS_OK;
        // SAFETY: `mapping` holds the `channels` entries C writes, and the other pointers are to
        // live locals C writes once.
        let encoder = unsafe {
            (library.opus_multistream_surround_encoder_create)(
                rate,
                channels,
                mapping_family,
                &raw mut streams,
                &raw mut coupled_streams,
                mapping.as_mut_ptr(),
                application,
                &raw mut error,
            )
        };
        let encoder = NonNull::new(encoder).ok_or(error)?;
        let layout = StreamLayout {
            channels,
            streams,
            coupled_streams,
            mapping: ChannelMap::Table(mapping),
        };
        Ok((Self::Multistream(library, encoder), layout))
    }

    fn projection(
        library: &'static Library,
        rate: i32,
        channels: i32,
        application: i32,
    ) -> Result<(Self, StreamLayout), i32> {
        let mut streams = 0;
        let mut coupled_streams = 0;
        let mut error = OPUS_OK;
        // SAFETY: the pointers are to live locals C writes once.
        let encoder = unsafe {
            (library.opus_projection_ambisonics_encoder_create)(
                rate,
                channels,
                PROJECTION_FAMILY,
                &raw mut streams,
                &raw mut coupled_streams,
                application,
                &raw mut error,
            )
        };
        let encoder = Self::Projection(library, NonNull::new(encoder).ok_or(error)?);
        let size = encoder.get(OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST);
        let mut matrix = vec![0u8; usize::try_from(size).unwrap_or(0)];
        if let Self::Projection(library, state) = &encoder {
            // SAFETY: the encoder belongs to the library and lives until drop, and `matrix` holds
            // the `size` bytes this request's handler writes.
            unsafe {
                (library.opus_projection_encoder_ctl)(
                    state.as_ptr(),
                    OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
                    matrix.as_mut_ptr(),
                    size,
                )
            };
        }
        let gain = encoder.get(OPUS_PROJECTION_GET_DEMIXING_MATRIX_GAIN_REQUEST);
        let layout = StreamLayout {
            channels,
            streams,
            coupled_streams,
            mapping: ChannelMap::Demixing { matrix, gain },
        };
        Ok((encoder, layout))
    }

    /// Applies an encoder control taking one integer and returns the C status code.
    ///
    /// A request whose C handler takes anything but one `opus_int32` returns `OPUS_BAD_ARG`
    /// without reaching C.
    fn set(&mut self, request: i32, value: i32) -> i32 {
        if !ENCODER_INT_REQUESTS.contains(&request) {
            return OPUS_BAD_ARG;
        }
        match self {
            // SAFETY: the encoder belongs to the library and lives until drop, and every request in
            // `ENCODER_INT_REQUESTS` has a handler reading exactly one `opus_int32`.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_encoder_ctl)(state.as_ptr(), request, value)
            },
            // SAFETY: the encoder belongs to the library and lives until drop, and every request in
            // `ENCODER_INT_REQUESTS` has a handler reading exactly one `opus_int32`.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_encoder_ctl)(state.as_ptr(), request, value)
            },
        }
    }

    /// Returns an encoder control value, or `i32::MIN` if the control fails.
    ///
    /// The C handler of `request` must write one `opus_int32` through its pointer argument.
    fn get(&self, request: i32) -> i32 {
        let mut value = i32::MIN;
        match self {
            // SAFETY: the encoder belongs to the library and lives until drop, and every caller
            // passes a request with a handler writing exactly one `opus_int32` through the pointer
            // to `value`.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_encoder_ctl)(state.as_ptr(), request, &raw mut value)
            },
            // SAFETY: the encoder belongs to the library and lives until drop, and every caller
            // passes a request with a handler writing exactly one `opus_int32` through the pointer
            // to `value`.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_encoder_ctl)(state.as_ptr(), request, &raw mut value)
            },
        };
        value
    }

    fn reset(&mut self) -> i32 {
        match self {
            // SAFETY: the encoder belongs to the library and lives until drop, and this request's
            // handler reads no argument.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_encoder_ctl)(state.as_ptr(), OPUS_RESET_STATE)
            },
            // SAFETY: the encoder belongs to the library and lives until drop, and this request's
            // handler reads no argument.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_encoder_ctl)(state.as_ptr(), OPUS_RESET_STATE)
            },
        }
    }

    fn state(&self) -> MultistreamEncoderState {
        // The final range handler writes an `opus_uint32`, the same size as the `i32` read here.
        let final_range = self.get(OPUS_GET_FINAL_RANGE_REQUEST).cast_unsigned();
        MultistreamEncoderState {
            final_range,
            bitrate: self.get(OPUS_GET_BITRATE_REQUEST),
            lookahead: self.get(OPUS_GET_LOOKAHEAD_REQUEST),
            application: self.get(OPUS_GET_APPLICATION_REQUEST),
            sample_rate: self.get(OPUS_GET_SAMPLE_RATE_REQUEST),
            complexity: self.get(OPUS_GET_COMPLEXITY_REQUEST),
            signal: self.get(OPUS_GET_SIGNAL_REQUEST),
            bandwidth: self.get(OPUS_GET_BANDWIDTH_REQUEST),
            // C has no multistream request for it, so this asks the encoder of the first stream.
            max_bandwidth: self.stream(0).map_or(i32::MIN, |mut encoder| {
                encoder.get(OPUS_GET_MAX_BANDWIDTH_REQUEST)
            }),
            vbr: self.get(OPUS_GET_VBR_REQUEST),
            vbr_constraint: self.get(OPUS_GET_VBR_CONSTRAINT_REQUEST),
            force_channels: self.get(OPUS_GET_FORCE_CHANNELS_REQUEST),
            inband_fec: self.get(OPUS_GET_INBAND_FEC_REQUEST),
            packet_loss_perc: self.get(OPUS_GET_PACKET_LOSS_PERC_REQUEST),
            dtx: self.get(OPUS_GET_DTX_REQUEST),
            lsb_depth: self.get(OPUS_GET_LSB_DEPTH_REQUEST),
            expert_frame_duration: self.get(OPUS_GET_EXPERT_FRAME_DURATION_REQUEST),
            prediction_disabled: self.get(OPUS_GET_PREDICTION_DISABLED_REQUEST),
            phase_inversion_disabled: self.get(OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST),
            #[cfg(feature = "qext")]
            qext: self.get(OPUS_GET_QEXT_REQUEST),
        }
    }

    /// Returns the encoder of `stream`, or `None` if the control fails.
    ///
    /// It belongs to this encoder, so it must not be destroyed or outlive it.
    fn stream(&self, stream: i32) -> Option<ManuallyDrop<super::CEncoder>> {
        let request = OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST;
        let mut encoder = ptr::null_mut::<OpusEncoder>();
        match self {
            // SAFETY: the encoder belongs to the library and lives until drop, and this request's
            // handler reads a stream index and writes one pointer through the pointer to `encoder`.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_encoder_ctl)(
                    state.as_ptr(),
                    request,
                    stream,
                    &raw mut encoder,
                )
            },
            // SAFETY: the encoder belongs to the library and lives until drop, and this request's
            // handler reads a stream index and writes one pointer through the pointer to `encoder`.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_encoder_ctl)(
                    state.as_ptr(),
                    request,
                    stream,
                    &raw mut encoder,
                )
            },
        };
        let encoder = NonNull::new(encoder)?;
        let (Self::Multistream(library, _) | Self::Projection(library, _)) = *self;
        Some(ManuallyDrop::new(super::CEncoder {
            library,
            encoder,
            // Only an encode reads the channel count, and `apply_to_stream` sets it before.
            channels: 0,
        }))
    }

    /// Encodes `pcm` into `output` and returns the C return value.
    fn encode(&mut self, pcm: &Pcm, frame_size: i32, output: &mut [u8]) -> i32 {
        let max_bytes = i32::try_from(output.len()).unwrap_or(i32::MAX);
        let data = output.as_mut_ptr();
        match (self, pcm) {
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds the
            // `frame_size * channels` samples C reads, and `output` holds the `max_bytes` bytes C
            // may write.
            (Self::Multistream(library, state), Pcm::I16(samples)) => unsafe {
                (library.opus_multistream_encode)(
                    state.as_ptr(),
                    samples.as_ptr(),
                    frame_size,
                    data,
                    max_bytes,
                )
            },
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds the
            // `frame_size * channels` samples C reads, and `output` holds the `max_bytes` bytes C
            // may write.
            (Self::Multistream(library, state), Pcm::I24(samples)) => unsafe {
                (library.opus_multistream_encode24)(
                    state.as_ptr(),
                    samples.as_ptr(),
                    frame_size,
                    data,
                    max_bytes,
                )
            },
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds the
            // `frame_size * channels` samples C reads, and `output` holds the `max_bytes` bytes C
            // may write.
            (Self::Multistream(library, state), Pcm::F32(samples)) => unsafe {
                (library.opus_multistream_encode_float)(
                    state.as_ptr(),
                    samples.as_ptr(),
                    frame_size,
                    data,
                    max_bytes,
                )
            },
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds the
            // `frame_size * channels` samples C reads, and `output` holds the `max_bytes` bytes C
            // may write.
            (Self::Projection(library, state), Pcm::I16(samples)) => unsafe {
                (library.opus_projection_encode)(
                    state.as_ptr(),
                    samples.as_ptr(),
                    frame_size,
                    data,
                    max_bytes,
                )
            },
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds the
            // `frame_size * channels` samples C reads, and `output` holds the `max_bytes` bytes C
            // may write.
            (Self::Projection(library, state), Pcm::I24(samples)) => unsafe {
                (library.opus_projection_encode24)(
                    state.as_ptr(),
                    samples.as_ptr(),
                    frame_size,
                    data,
                    max_bytes,
                )
            },
            // SAFETY: the encoder belongs to the library and lives until drop, `samples` holds the
            // `frame_size * channels` samples C reads, and `output` holds the `max_bytes` bytes C
            // may write.
            (Self::Projection(library, state), Pcm::F32(samples)) => unsafe {
                (library.opus_projection_encode_float)(
                    state.as_ptr(),
                    samples.as_ptr(),
                    frame_size,
                    data,
                    max_bytes,
                )
            },
        }
    }
}

impl Drop for CEncoder {
    fn drop(&mut self) {
        match self {
            // SAFETY: the pointer comes from the matching create call of the same library, and
            // `drop` runs once, so the encoder is destroyed exactly once and never used afterwards.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_encoder_destroy)(state.as_ptr());
            },
            // SAFETY: the pointer comes from the matching create call of the same library, and
            // `drop` runs once, so the encoder is destroyed exactly once and never used afterwards.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_encoder_destroy)(state.as_ptr());
            },
        }
    }
}

/// A C multistream or projection encoder producing reference packets.
#[derive(Debug)]
pub struct CMultistreamEncoder {
    encoder: CEncoder,
    layout: StreamLayout,
    channels: usize,
}

impl CMultistreamEncoder {
    /// Creates an encoder with floating-point arithmetic, or returns the C error code.
    pub fn new(sample_rate: i32, layout: &EncoderLayout, application: i32) -> Result<Self, i32> {
        Self::with_library(Float::C, sample_rate, layout, application)
    }

    /// Creates an encoder of `library`, or returns the C error code.
    pub fn with_library(
        library: &'static Library,
        sample_rate: i32,
        layout: &EncoderLayout,
        application: i32,
    ) -> Result<Self, i32> {
        let (encoder, layout) = CEncoder::new(library, sample_rate, layout, application)?;
        let channels = usize::try_from(layout.channels).unwrap_or(0);
        Ok(Self {
            encoder,
            layout,
            channels,
        })
    }

    /// Returns the stream layout the encoder chose.
    #[must_use]
    pub fn layout(&self) -> &StreamLayout {
        &self.layout
    }

    /// Applies an encoder control and returns the C status code.
    pub fn set(&mut self, control: EncoderControl) -> i32 {
        let (request, value) = control.request();
        self.encoder.set(request, value)
    }

    /// Encodes `pcm` into a packet of at most `max_bytes` bytes, or returns the C error code.
    ///
    /// The frame size is `pcm.len() / channels`.
    pub fn encode(&mut self, pcm: &Pcm, max_bytes: u16) -> Result<Vec<u8>, i32> {
        let frame_size = i32::try_from(pcm.len() / self.channels.max(1)).unwrap_or(i32::MAX);
        let mut packet = vec![0u8; usize::from(max_bytes)];
        let ret = self.encoder.encode(pcm, frame_size, &mut packet);
        let len = usize::try_from(ret).map_err(|_| ret)?;
        packet.truncate(len);
        Ok(packet)
    }
}

#[derive(Debug)]
enum RustDecoder<A: Reference> {
    Multistream(Box<multistream::Decoder<A>>),
    Projection(Box<projection::Decoder<A>>),
}

/// Calls the same method on either kind of opurs decoder.
macro_rules! on_decoder {
    ($decoder:expr, $name:ident => $call:expr) => {
        match $decoder {
            RustDecoder::Multistream($name) => $call,
            RustDecoder::Projection($name) => $call,
        }
    };
}

impl<A: Reference> RustDecoder<A> {
    fn set_gain(&mut self, gain: i16) {
        on_decoder!(self, decoder => decoder.set_gain(gain));
    }

    fn set_complexity(&mut self, complexity: Complexity) {
        on_decoder!(self, decoder => decoder.set_complexity(complexity));
    }

    fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        on_decoder!(self, decoder => decoder.set_phase_inversion(phase_inversion));
    }

    fn reset(&mut self) {
        on_decoder!(self, decoder => decoder.reset());
    }

    fn decode_i16(&mut self, input: Input<'_>, pcm: &mut [i16]) -> i32 {
        on_decoder!(self, decoder => to_status(decoder.decode(input, pcm)))
    }

    fn decode_i24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> i32 {
        on_decoder!(self, decoder => to_status(decoder.decode24(input, pcm)))
    }

    fn decode_f32(&mut self, input: Input<'_>, pcm: &mut [f32]) -> i32 {
        on_decoder!(self, decoder => to_status(decoder.decode_float(input, pcm)))
    }

    fn stream(&self, stream: usize) -> Option<&opurs::Decoder<A>> {
        on_decoder!(self, decoder => decoder.stream(stream))
    }

    fn stream_mut(&mut self, stream: usize) -> Option<&mut opurs::Decoder<A>> {
        on_decoder!(self, decoder => decoder.stream_mut(stream))
    }

    fn state(&self) -> MultistreamDecoderState {
        on_decoder!(self, decoder => MultistreamDecoderState {
            final_range: decoder.final_range(),
            last_packet_duration: saturate(decoder.last_packet_duration()),
            gain: i32::from(decoder.gain()),
            sample_rate: i32::from(decoder.sample_rate()),
            bandwidth: decoder.bandwidth().map_or(0, i32::from),
            complexity: i32::from(decoder.complexity().get()),
            phase_inversion_disabled: i32::from(decoder.phase_inversion()),
        })
    }
}

/// A C multistream or projection decoder, destroyed on drop.
#[derive(Debug)]
enum CDecoder {
    Multistream(&'static Library, NonNull<OpusMSDecoder>),
    Projection(&'static Library, NonNull<c_void>),
}

impl CDecoder {
    fn new(library: &'static Library, rate: i32, layout: &StreamLayout) -> Result<Self, i32> {
        let mut error = OPUS_OK;
        match &layout.mapping {
            ChannelMap::Table(mapping) => {
                // C reads one mapping entry per channel.
                if usize::try_from(layout.channels).map_or(true, |len| mapping.len() < len) {
                    return Err(OPUS_BAD_ARG);
                }
                // SAFETY: `mapping` holds the `channels` entries C reads, and `error` is a live
                // local C writes once.
                let decoder = unsafe {
                    (library.opus_multistream_decoder_create)(
                        rate,
                        layout.channels,
                        layout.streams,
                        layout.coupled_streams,
                        mapping.as_ptr(),
                        &raw mut error,
                    )
                };
                let decoder = NonNull::new(decoder).ok_or(error)?;
                Ok(Self::Multistream(library, decoder))
            }
            ChannelMap::Demixing { matrix, .. } => {
                let mut matrix = matrix.clone();
                let size = i32::try_from(matrix.len()).unwrap_or(i32::MAX);
                // SAFETY: `matrix` holds the `size` bytes C reads, and `error` is a live local C
                // writes once.
                let decoder = unsafe {
                    (library.opus_projection_decoder_create)(
                        rate,
                        layout.channels,
                        layout.streams,
                        layout.coupled_streams,
                        matrix.as_mut_ptr(),
                        size,
                        &raw mut error,
                    )
                };
                // C has no size for some counts and then reports a failed allocation, where opurs
                // reports a bad argument.
                let error = if error == OPUS_ALLOC_FAIL {
                    OPUS_BAD_ARG
                } else {
                    error
                };
                let decoder = NonNull::new(decoder).ok_or(error)?;
                Ok(Self::Projection(library, decoder))
            }
        }
    }

    /// Applies a decoder control taking one integer and returns the C status code.
    ///
    /// The C handler of `request` must read exactly one `opus_int32`.
    fn set(&mut self, request: i32, value: i32) -> i32 {
        match self {
            // SAFETY: the decoder belongs to the library and lives until drop, and every caller
            // passes a request with a handler reading exactly one `opus_int32`.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_decoder_ctl)(state.as_ptr(), request, value)
            },
            // SAFETY: the decoder belongs to the library and lives until drop, and every caller
            // passes a request with a handler reading exactly one `opus_int32`.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_decoder_ctl)(state.as_ptr(), request, value)
            },
        }
    }

    /// Returns a decoder control value, or `i32::MIN` if the control fails.
    ///
    /// The C handler of `request` must write one `opus_int32` through its pointer argument.
    fn get(&self, request: i32) -> i32 {
        let mut value = i32::MIN;
        match self {
            // SAFETY: the decoder belongs to the library and lives until drop, and every caller
            // passes a request with a handler writing exactly one `opus_int32` through the pointer
            // to `value`.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_decoder_ctl)(state.as_ptr(), request, &raw mut value)
            },
            // SAFETY: the decoder belongs to the library and lives until drop, and every caller
            // passes a request with a handler writing exactly one `opus_int32` through the pointer
            // to `value`.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_decoder_ctl)(state.as_ptr(), request, &raw mut value)
            },
        };
        value
    }

    fn reset(&mut self) -> i32 {
        match self {
            // SAFETY: the decoder belongs to the library and lives until drop, and this request's
            // handler reads no argument.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_decoder_ctl)(state.as_ptr(), OPUS_RESET_STATE)
            },
            // SAFETY: the decoder belongs to the library and lives until drop, and this request's
            // handler reads no argument.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_decoder_ctl)(state.as_ptr(), OPUS_RESET_STATE)
            },
        }
    }

    /// Returns the decoder of `stream`, or `None` if the control fails.
    ///
    /// It belongs to this decoder, so it must not be destroyed or outlive it.
    fn stream(&self, stream: i32) -> Option<ManuallyDrop<super::CDecoder>> {
        let request = OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST;
        let mut decoder = ptr::null_mut::<OpusDecoder>();
        match self {
            // SAFETY: the decoder belongs to the library and lives until drop, and this request's
            // handler reads a stream index and writes one pointer through the pointer to `decoder`.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_decoder_ctl)(
                    state.as_ptr(),
                    request,
                    stream,
                    &raw mut decoder,
                )
            },
            // SAFETY: the decoder belongs to the library and lives until drop, and this request's
            // handler reads a stream index and writes one pointer through the pointer to `decoder`.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_decoder_ctl)(
                    state.as_ptr(),
                    request,
                    stream,
                    &raw mut decoder,
                )
            },
        };
        let decoder = NonNull::new(decoder)?;
        let (Self::Multistream(library, _) | Self::Projection(library, _)) = *self;
        Some(ManuallyDrop::new(super::CDecoder { library, decoder }))
    }

    fn state(&self) -> MultistreamDecoderState {
        // The final range handler writes an `opus_uint32`, the same size as the `i32` read here.
        let final_range = self.get(OPUS_GET_FINAL_RANGE_REQUEST).cast_unsigned();
        MultistreamDecoderState {
            final_range,
            last_packet_duration: self.get(OPUS_GET_LAST_PACKET_DURATION_REQUEST),
            gain: self.get(OPUS_GET_GAIN_REQUEST),
            sample_rate: self.get(OPUS_GET_SAMPLE_RATE_REQUEST),
            bandwidth: self.get(OPUS_GET_BANDWIDTH_REQUEST),
            complexity: self.get(OPUS_GET_COMPLEXITY_REQUEST),
            phase_inversion_disabled: self.get(OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST),
        }
    }

    fn decode_i16(&mut self, packet: &[u8], pcm: &mut [i16], frame_size: i32, fec: bool) -> i32 {
        let (data, len) = c_packet(packet);
        let fec = i32::from(fec);
        match self {
            // SAFETY: the decoder belongs to the library and lives until drop, `data` is null or
            // covers `len` bytes of `packet`, and `pcm` holds the `frame_size * channels` samples C
            // may write.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_decode)(
                    state.as_ptr(),
                    data,
                    len,
                    pcm.as_mut_ptr(),
                    frame_size,
                    fec,
                )
            },
            // SAFETY: the decoder belongs to the library and lives until drop, `data` is null or
            // covers `len` bytes of `packet`, and `pcm` holds the `frame_size * channels` samples C
            // may write.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_decode)(
                    state.as_ptr(),
                    data,
                    len,
                    pcm.as_mut_ptr(),
                    frame_size,
                    fec,
                )
            },
        }
    }

    fn decode_i24(&mut self, packet: &[u8], pcm: &mut [i32], frame_size: i32, fec: bool) -> i32 {
        let (data, len) = c_packet(packet);
        let fec = i32::from(fec);
        match self {
            // SAFETY: the decoder belongs to the library and lives until drop, `data` is null or
            // covers `len` bytes of `packet`, and `pcm` holds the `frame_size * channels` samples C
            // may write.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_decode24)(
                    state.as_ptr(),
                    data,
                    len,
                    pcm.as_mut_ptr(),
                    frame_size,
                    fec,
                )
            },
            // SAFETY: the decoder belongs to the library and lives until drop, `data` is null or
            // covers `len` bytes of `packet`, and `pcm` holds the `frame_size * channels` samples C
            // may write.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_decode24)(
                    state.as_ptr(),
                    data,
                    len,
                    pcm.as_mut_ptr(),
                    frame_size,
                    fec,
                )
            },
        }
    }

    fn decode_f32(&mut self, packet: &[u8], pcm: &mut [f32], frame_size: i32, fec: bool) -> i32 {
        let (data, len) = c_packet(packet);
        let fec = i32::from(fec);
        match self {
            // SAFETY: the decoder belongs to the library and lives until drop, `data` is null or
            // covers `len` bytes of `packet`, and `pcm` holds the `frame_size * channels` samples C
            // may write.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_decode_float)(
                    state.as_ptr(),
                    data,
                    len,
                    pcm.as_mut_ptr(),
                    frame_size,
                    fec,
                )
            },
            // SAFETY: the decoder belongs to the library and lives until drop, `data` is null or
            // covers `len` bytes of `packet`, and `pcm` holds the `frame_size * channels` samples C
            // may write.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_decode_float)(
                    state.as_ptr(),
                    data,
                    len,
                    pcm.as_mut_ptr(),
                    frame_size,
                    fec,
                )
            },
        }
    }
}

impl Drop for CDecoder {
    fn drop(&mut self) {
        match self {
            // SAFETY: the pointer comes from the matching create call of the same library, and
            // `drop` runs once, so the decoder is destroyed exactly once and never used afterwards.
            Self::Multistream(library, state) => unsafe {
                (library.opus_multistream_decoder_destroy)(state.as_ptr());
            },
            // SAFETY: the pointer comes from the matching create call of the same library, and
            // `drop` runs once, so the decoder is destroyed exactly once and never used afterwards.
            Self::Projection(library, state) => unsafe {
                (library.opus_projection_decoder_destroy)(state.as_ptr());
            },
        }
    }
}

/// Returns the pointer and length C takes for `packet`, null for a lost packet.
fn c_packet(packet: &[u8]) -> (*const u8, i32) {
    let data = if packet.is_empty() {
        ptr::null()
    } else {
        packet.as_ptr()
    };
    (data, i32::try_from(packet.len()).unwrap_or(i32::MAX))
}

/// Returns the opurs layout of C's layout arguments, or the error C returns for them.
///
/// C reads one mapping entry per channel and rejects counts outside the ranges these types hold.
fn rust_layout(
    channels: i32,
    streams: i32,
    coupled_streams: i32,
    mapping: &[u8],
) -> Result<Layout, Error> {
    let (Ok(channels), Ok(streams), Ok(coupled_streams)) = (
        usize::try_from(channels),
        u8::try_from(streams),
        u8::try_from(coupled_streams),
    ) else {
        return Err(Error::BadArg);
    };
    let mapping = mapping.get(..channels).ok_or(Error::BadArg)?;
    Layout::new(streams, coupled_streams, mapping)
}

/// Creates an opurs surround encoder from C's arguments, or returns the error C returns for them.
///
/// C rejects a channel count outside 1 to 255 before it looks at the family.
fn rust_surround<A: Reference>(
    arithmetic: A,
    sample_rate: SampleRate,
    channels: i32,
    mapping_family: i32,
    application: Application,
) -> Result<multistream::Encoder<A>, Error> {
    let channels = u8::try_from(channels)
        .ok()
        .filter(|&channels| channels > 0)
        .ok_or(Error::BadArg)?;
    let family = MappingFamily::try_from(mapping_family).map_err(|_| Error::Unimplemented)?;
    multistream::Encoder::surround_with_arithmetic(
        arithmetic,
        sample_rate,
        channels,
        family,
        application,
    )
}
