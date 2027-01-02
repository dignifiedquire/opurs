//! Compares opurs with C encoding and decoding multistream packets, also with surround layouts and
//! projected ambisonics.
//!
//! The input feeds an `arbitrary::Unstructured`: the codec, the arch level, the decoder rate and
//! the encoder or the stream counts come first, then up to `MAX_OPS` controls, resets, encodes and
//! decodes, for all streams or a single one. A third of the inputs has no encoder and decodes only
//! packets from the input.
//!
//! `scripts/make_fuzz_seeds.py` writes seeds in this format.
#![no_main]

use libfuzzer_sys::{
    arbitrary::{Result, Unstructured},
    fuzz_target,
};
use libopus_sys::{OPUS_FRAMESIZE_120_MS, OPUS_FRAMESIZE_ARG};
use opurs::{Float, SampleRate, packet::count_samples};
#[cfg(feature = "dnn")]
use opurs_fuzz::draw_dred_op;
use opurs_fuzz::{
    APPLICATIONS, FRAME_UNITS, Signal, check, damage, describe, draw_arch_cap, draw_buffer_size,
    draw_bytes, draw_config, draw_decoder_control, draw_encoder_control, draw_multistream_packet,
    draw_packet, draw_raw_packet, draw_sample_format, sample_rates,
};
use opurs_tools::parity::{
    ChannelMap, DecoderOp, EncoderControl, EncoderLayout, EncoderOp, MultistreamDecoderPair,
    MultistreamEncoderPair, PacketPart, Pcm, Reference, StreamLayout, compare_multistream_unpad,
};

const MAX_OPS: usize = 32;
/// The highest kind of an operation, one more with DRED.
const LAST_KIND: u8 = 17 + cfg!(feature = "dnn") as u8;
/// Bytes of the largest output buffer.
const MAX_PACKET: u16 = 20_000;
/// The most streams that code audio. More of them only test the creation.
const MAX_STREAMS: i32 = 19;
/// The most input bytes that a frame takes as samples.
const MAX_FRAME_INPUT: usize = 512;
/// The length of a pause in units of 2.5 ms. DTX starts after 80 of them.
const PAUSE_UNITS: usize = 120;
/// The codec time of an input, in units of 2.5 ms for each stream. It ends slow inputs.
const MAX_WORK: usize = 300;
/// The entry of a channel table for a silent channel.
const SILENT: u8 = 255;
/// Channel counts of the surround encoder for ambisonics. The last two are invalid.
const AMBISONICS_CHANNELS: [i32; 9] = [1, 3, 4, 6, 9, 11, 16, 2, 5];
/// Channel counts of the projection encoder, from order 1 to 5. The last three are invalid.
const PROJECTION_CHANNELS: [i32; 15] = [4, 4, 4, 6, 6, 9, 9, 11, 16, 18, 25, 36, 1, 3, 5];

fuzz_target!(|data: &[u8]| {
    // `run` returns an error only when the input runs out.
    let _ = run(Float, &mut Unstructured::new(data));
});

/// The codec that an input drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamKind {
    /// The multistream encoder and decoder, also with surround layouts.
    Multistream,
    /// The projection encoder and decoder.
    Projection,
}

fn run<A: Reference>(arithmetic: A, u: &mut Unstructured<'_>) -> Result<()> {
    let kind = *u.choose(&[StreamKind::Multistream, StreamKind::Projection])?;
    draw_arch_cap(u)?;
    let decoder_rate = *u.choose(&sample_rates::<A>())?;
    let mut encoder = None;
    let decoder_layout = if u.ratio(2, 3)? {
        let sample_rate = *u.choose(&sample_rates::<A>())?;
        let layout = draw_encoder_layout(u, kind)?;
        let application = *u.choose(&APPLICATIONS)?;
        let pair =
            MultistreamEncoderPair::with_arithmetic(arithmetic, sample_rate, &layout, application);
        let Some(pair) = check(format_args!("creation of {layout:?}"), pair) else {
            return Ok(());
        };
        let layout = pair.layout().clone();
        let channels = usize::try_from(layout.channels).unwrap_or(0);
        let signal = Signal::new(sample_rate, channels, MAX_FRAME_INPUT);
        encoder = Some((pair, signal));
        if u.ratio(2, 3)? {
            layout
        } else {
            draw_output_layout(u, kind, layout.streams, layout.coupled_streams)?
        }
    } else if u.ratio(1, 16)? {
        draw_raw_layout(u, kind)?
    } else {
        let streams = u.int_in_range(1..=4)?;
        let coupled_streams = u.int_in_range(0..=streams)?;
        draw_output_layout(u, kind, streams, coupled_streams)?
    };
    let decoder = check(
        format_args!("creation of {decoder_layout:?}"),
        MultistreamDecoderPair::with_arithmetic(arithmetic, decoder_rate, &decoder_layout),
    );
    let Some(decoder) = decoder else {
        return Ok(());
    };
    if decoder_layout.streams > MAX_STREAMS {
        return Ok(());
    }
    let mut session = Session {
        encoder,
        decoder,
        decoder_rate,
        streams: u8::try_from(decoder_layout.streams).unwrap_or(0),
        packet: Vec::new(),
        lost_size: 0,
        work: 0,
    };
    for _ in 0..MAX_OPS {
        if u.is_empty() || session.work > MAX_WORK {
            break;
        }
        session.step(u)?;
    }
    Ok(())
}

/// The codecs of an input.
struct Session<A: Reference> {
    encoder: Option<(MultistreamEncoderPair<A>, Signal)>,
    decoder: MultistreamDecoderPair<A>,
    decoder_rate: SampleRate,
    streams: u8,
    /// The last packet that the decoder should have received.
    packet: Vec<u8>,
    /// The samples per channel of that packet, for the concealment of a loss.
    lost_size: u16,
    /// The codec time used, in units of `MAX_WORK`.
    work: usize,
}

impl<A: Reference> Session<A> {
    fn step(&mut self, u: &mut Unstructured<'_>) -> Result<()> {
        // The values above the last kind repeat the first 16 kinds, which keeps old corpora useful.
        let kind = match u.int_in_range(0..=31)? {
            kind @ 0..=LAST_KIND => kind,
            kind => kind % 16,
        };
        let Some((encoder, signal)) = &mut self.encoder else {
            return self.step_decoder(u, kind);
        };
        match kind {
            0..=5 => {
                let pcm = signal.next_frame(u, &FRAME_UNITS)?;
                let max_bytes = draw_buffer_size(u, 600, MAX_PACKET)?;
                self.encode(pcm, max_bytes);
                self.receive(u, None)
            }
            6 => self.pause(u),
            7 => {
                let op = EncoderOp::Set(draw_shared_control(u)?);
                check(describe(&op), encoder.apply(&op));
                Ok(())
            }
            8 => {
                // One index above the last stream is invalid.
                let stream = u.int_in_range(0..=self.streams)?;
                let control = draw_encoder_control(u)?;
                check(
                    format_args!("{control:?} of stream {stream}"),
                    encoder.apply_to_stream(stream, &EncoderOp::Set(control)),
                );
                Ok(())
            }
            9 => {
                check("encoder reset", encoder.apply(&EncoderOp::Reset));
                Ok(())
            }
            16 => {
                let stream = u.int_in_range(0..=self.streams)?;
                if u.ratio(1, 8)? {
                    let reset = encoder.apply_to_stream(stream, &EncoderOp::Reset);
                    check(format_args!("reset of stream {stream}"), reset);
                    return Ok(());
                }
                let channels = encoder.layout().stream_channels(stream);
                let mut signal = signal.with_channels(channels);
                let pcm = signal.next_frame(u, &FRAME_UNITS)?;
                self.work += pcm.len() / (signal.frame_size(1) * channels).max(1);
                let encode = EncoderOp::Encode {
                    pcm,
                    max_bytes: draw_buffer_size(u, 600, MAX_PACKET)?,
                };
                check(
                    format_args!("{} of stream {stream}", describe(&encode)),
                    encoder.apply_to_stream(stream, &encode),
                );
                self.packet = encoder.last_packet().to_vec();
                self.receive(u, Some(stream))
            }
            _ => self.step_decoder(u, kind),
        }
    }

    fn step_decoder(&mut self, u: &mut Unstructured<'_>, kind: u8) -> Result<()> {
        match kind {
            10 => {
                let op = draw_decoder_control(u)?;
                check(format_args!("{op:?}"), self.decoder.apply(&op));
                Ok(())
            }
            11 => {
                let stream = u.int_in_range(0..=self.streams)?;
                let op = draw_decoder_control(u)?;
                check(
                    format_args!("{op:?} of stream {stream}"),
                    self.decoder.apply_to_stream(stream, &op),
                );
                Ok(())
            }
            12 => self.decode(u, None, Vec::new(), PacketPart::Audio),
            13 => {
                self.packet = draw_raw_packet(u)?;
                self.receive(u, None)
            }
            16 | 17 => {
                let stream = u.int_in_range(0..=self.streams)?;
                self.packet = if u.arbitrary()? {
                    let config = draw_config(u)?;
                    draw_packet(u, config)?
                } else {
                    draw_raw_packet(u)?
                };
                self.receive(u, Some(stream))
            }
            #[cfg(feature = "dnn")]
            18 if A::HAS_NEURAL => {
                let stream = u.int_in_range(0..=self.streams)?;
                let kind = u.int_in_range(0..=4)?;
                let unit = self.decoder_unit();
                let op = draw_dred_op(u, kind, &self.packet, unit)?;
                if let DecoderOp::DredDecode { frame_size, .. } = &op {
                    self.work += usize::from(frame_size / unit.max(1));
                }
                check(
                    format_args!("{op:?} of stream {stream}"),
                    self.decoder.apply_to_stream(stream, &op),
                );
                Ok(())
            }
            _ => {
                self.packet = draw_multistream_packet(u, self.streams.into())?;
                self.receive(u, None)
            }
        }
    }

    /// Enables DTX, and encodes and decodes silence for longer than DTX needs to start.
    fn pause(&mut self, u: &mut Unstructured<'_>) -> Result<()> {
        let units = *u.choose(&FRAME_UNITS[2..])?;
        let Some((encoder, signal)) = &mut self.encoder else {
            return Ok(());
        };
        let enable = EncoderOp::Set(EncoderControl::Dtx(1));
        check(describe(&enable), encoder.apply(&enable));
        let channels = usize::try_from(encoder.layout().channels).unwrap_or(0);
        let samples = signal.frame_size(units) * channels;
        for _ in 0..PAUSE_UNITS.div_ceil(units) {
            self.encode(Pcm::I16(vec![0; samples]), MAX_PACKET);
            self.receive(u, None)?;
        }
        Ok(())
    }

    fn encode(&mut self, pcm: Pcm, max_bytes: u16) {
        let Some((encoder, signal)) = &mut self.encoder else {
            return;
        };
        let channels = usize::try_from(encoder.layout().channels).unwrap_or(0);
        let units = pcm.len() / (signal.frame_size(1) * channels).max(1);
        self.work += units * usize::from(self.streams);
        let encode = EncoderOp::Encode { pcm, max_bytes };
        check(describe(&encode), encoder.apply(&encode));
        self.packet = encoder.last_packet().to_vec();
    }

    /// Unpads the packet of all streams or of `stream`, and decodes it as it arrives: whole,
    /// damaged, late or never.
    ///
    /// A failed encode leaves no packet, which the decoder takes as a loss.
    fn receive(&mut self, u: &mut Unstructured<'_>, stream: Option<u8>) -> Result<()> {
        let packet = self.packet.clone();
        if !packet.is_empty() {
            let streams = stream.map_or(self.streams, |_| 1);
            check(
                format_args!("unpad of {packet:?}"),
                compare_multistream_unpad(&packet, streams.into()),
            );
        }
        if let Ok(samples) = count_samples(&packet, self.decoder_rate) {
            self.lost_size = u16::try_from(samples).unwrap_or(u16::MAX);
        }
        match u.int_in_range(0..=9)? {
            0..=5 => self.decode(u, stream, packet, PacketPart::Audio),
            6 => {
                let mut packet = packet;
                damage(u, &mut packet)?;
                self.decode(u, stream, packet, PacketPart::Audio)
            }
            7 => self.decode(u, stream, Vec::new(), PacketPart::Audio),
            8 => {
                self.decode(u, stream, packet.clone(), PacketPart::Fec)?;
                self.decode(u, stream, packet, PacketPart::Audio)
            }
            _ => Ok(()),
        }
    }

    fn decode(
        &mut self,
        u: &mut Unstructured<'_>,
        stream: Option<u8>,
        packet: Vec<u8>,
        part: PacketPart,
    ) -> Result<()> {
        let format = draw_sample_format(u)?;
        let unit = self.decoder_unit();
        let frame_size = match u.int_in_range(0..=9)? {
            0..=6 => self.lost_size,
            7 => 48 * unit,
            8 => u.int_in_range(1..=49)? * unit,
            _ => u.int_in_range(0..=6_000)?,
        };
        let streams = stream.map_or(self.streams, |_| 1);
        self.work += usize::from(frame_size / unit.max(1)) * usize::from(streams);
        let op = DecoderOp::Decode {
            packet,
            part,
            format,
            frame_size,
        };
        match stream {
            Some(stream) => check(
                format_args!("{op:?} of stream {stream}"),
                self.decoder.apply_to_stream(stream, &op),
            ),
            None => check(format_args!("{op:?}"), self.decoder.apply(&op)),
        }
        Ok(())
    }

    /// Returns the samples per channel of 2.5 ms of decoded audio.
    fn decoder_unit(&self) -> u16 {
        u16::try_from(i32::from(self.decoder_rate) / 400).unwrap_or(0)
    }
}

/// Returns a control for all streams.
///
/// Leaves out invalid frame durations. C stores them and fails at the next encode, while opurs
/// rejects them at once.
fn draw_shared_control(u: &mut Unstructured<'_>) -> Result<EncoderControl> {
    Ok(match draw_encoder_control(u)? {
        EncoderControl::ExpertFrameDuration(duration) => EncoderControl::ExpertFrameDuration(
            duration.clamp(OPUS_FRAMESIZE_ARG, OPUS_FRAMESIZE_120_MS),
        ),
        control => control,
    })
}

/// Returns an encoder layout, some with invalid counts.
fn draw_encoder_layout(u: &mut Unstructured<'_>, kind: StreamKind) -> Result<EncoderLayout> {
    let is_raw = u.ratio(1, 16)?;
    if kind == StreamKind::Projection {
        let channels = if is_raw {
            draw_raw_count(u)?
        } else {
            *u.choose(&PROJECTION_CHANNELS)?
        };
        return Ok(EncoderLayout::Projection { channels });
    }
    if is_raw {
        if u.arbitrary()? {
            return Ok(EncoderLayout::Surround {
                channels: draw_raw_count(u)?,
                mapping_family: draw_raw_count(u)?,
            });
        }
        let channels = draw_raw_count(u)?;
        return Ok(EncoderLayout::Explicit {
            channels,
            streams: draw_raw_count(u)?,
            coupled_streams: draw_raw_count(u)?,
            mapping: draw_bytes(u, usize::try_from(channels).unwrap_or(0))?,
        });
    }
    let (channels, mapping_family) = match u.int_in_range(0..=7)? {
        0 => (u.int_in_range(1..=2)?, 0),
        1..=3 => (u.int_in_range(1..=8)?, 1),
        4 => (*u.choose(&AMBISONICS_CHANNELS)?, 2),
        5 => (u.int_in_range(1..=6)?, 255),
        _ => {
            let streams = u.int_in_range(1..=3)?;
            let coupled_streams = u.int_in_range(0..=streams)?;
            let decoded = streams + coupled_streams;
            let channels = decoded + u.int_in_range(0..=2)?;
            // The encoder needs an input for each channel of a stream, so the first entries hold
            // all of them.
            let shift = u.int_in_range(0..=decoded - 1)?;
            let mut mapping: Vec<u8> = (0..decoded).map(|i| (i + shift) % decoded).collect();
            for _ in decoded..channels {
                mapping.push(draw_table_entry(u, decoded)?);
            }
            return Ok(EncoderLayout::Explicit {
                channels: channels.into(),
                streams: streams.into(),
                coupled_streams: coupled_streams.into(),
                mapping,
            });
        }
    };
    Ok(EncoderLayout::Surround {
        channels,
        mapping_family,
    })
}

/// Returns a decoder layout for the given streams with a drawn channel table or matrix.
fn draw_output_layout(
    u: &mut Unstructured<'_>,
    kind: StreamKind,
    streams: i32,
    coupled_streams: i32,
) -> Result<StreamLayout> {
    let decoded = u8::try_from(streams + coupled_streams).unwrap_or(u8::MAX);
    let (channels, mapping) = match kind {
        StreamKind::Multistream => {
            let channels = u.int_in_range(1..=decoded.saturating_add(2))?;
            let mut table = Vec::new();
            for _ in 0..channels {
                table.push(draw_table_entry(u, decoded)?);
            }
            (channels, ChannelMap::Table(table))
        }
        StreamKind::Projection => {
            let channels = u.int_in_range(1..=decoded)?;
            let mut len = 2 * usize::from(channels) * usize::from(decoded);
            if u.ratio(1, 32)? {
                len -= 1;
            }
            let matrix = draw_bytes(u, len)?;
            (channels, ChannelMap::Demixing { matrix, gain: 0 })
        }
    };
    Ok(StreamLayout {
        channels: channels.into(),
        streams,
        coupled_streams,
        mapping,
    })
}

/// Returns a decoder layout with any counts, which are mostly invalid.
fn draw_raw_layout(u: &mut Unstructured<'_>, kind: StreamKind) -> Result<StreamLayout> {
    let channels = draw_raw_count(u)?;
    let streams = draw_raw_count(u)?;
    let coupled_streams = draw_raw_count(u)?;
    let mapping = match kind {
        StreamKind::Multistream => {
            let len = usize::try_from(channels).unwrap_or(0);
            ChannelMap::Table(draw_bytes(u, len)?)
        }
        StreamKind::Projection => {
            let len = usize::try_from(2 * channels * (streams + coupled_streams)).unwrap_or(0);
            let matrix = draw_bytes(u, len)?;
            ChannelMap::Demixing { matrix, gain: 0 }
        }
    };
    Ok(StreamLayout {
        channels,
        streams,
        coupled_streams,
        mapping,
    })
}

/// Returns a count from -1 to 256, one more than the valid counts at both ends.
fn draw_raw_count(u: &mut Unstructured<'_>) -> Result<i32> {
    u.int_in_range(-1..=256)
}

/// Returns the entry of an output channel: one of `decoded` channels, or silence.
fn draw_table_entry(u: &mut Unstructured<'_>, decoded: u8) -> Result<u8> {
    let entry = u.int_in_range(0..=decoded)?;
    Ok(if entry == decoded { SILENT } else { entry })
}
