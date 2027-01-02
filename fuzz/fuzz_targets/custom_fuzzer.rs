//! Compares opurs with C encoding and decoding with the custom codec.
//!
//! The input feeds an `arbitrary::Unstructured`: raw creation arguments come first, then the arch
//! level, the mode, the channels of both sides and the header setting, then up to `MAX_OPS`
//! controls, resets, encodes and decodes.
//!
//! `scripts/make_fuzz_seeds.py` writes seeds in this format.
//!
//! On aarch64, C has the custom codec only with the feature `qext`.
#![no_main]

use libfuzzer_sys::{
    arbitrary::{Result, Unstructured},
    fuzz_target,
};
use libopus_sys::OPUS_BITRATE_MAX;
use opurs::{Channels, Float, SampleRate};
use opurs_fuzz::{
    Signal, check, damage, draw_arch_cap, draw_buffer_size, draw_bytes, draw_channels, draw_config,
    draw_flag, draw_raw_packet, draw_sample_format,
};
use opurs_tools::parity::{
    CustomDecoderOp, CustomDecoderPair, CustomEncoderControl, CustomEncoderOp, CustomEncoderPair,
    Reference, compare_custom_creation,
};

const MAX_OPS: usize = 32;
/// The static modes as their rate and short MDCT size.
const MODES: &[(SampleRate, i32)] = &[
    (SampleRate::Hz48000, 120),
    #[cfg(feature = "qext")]
    (SampleRate::Hz96000, 240),
];
/// Valid frame durations, in units of 2.5 ms.
const FRAME_UNITS: [usize; 4] = [1, 2, 4, 8];
/// Bytes of the largest output buffer, more than a packet with QEXT can have.
const MAX_PACKET: u16 = 4000;
/// The most input bytes that a frame takes as samples.
const MAX_FRAME_INPUT: usize = 1024;
/// The first configuration of CELT in the TOC byte of a packet, with the stereo bit.
const FIRST_CELT_CONFIG: u8 = 32;
/// The highest kind that `draw_control` draws, one more with QEXT.
const LAST_CONTROL: u8 = 10 + cfg!(feature = "qext") as u8;

fuzz_target!(|data: &[u8]| {
    // `run` returns an error only when the input runs out.
    let _ = run(Float, &mut Unstructured::new(data));
});

fn run<A: Reference>(arithmetic: A, u: &mut Unstructured<'_>) -> Result<()> {
    if u.ratio(1, 16)? {
        let sample_rate = *u.choose(&[8_000, 48_000, 96_000, 44_100, 0, -1])?;
        let frame_size = *u.choose(&[120, 240, 480, 960, 1_920, 64, 256, 0, -1])?;
        // C asks for memory of a negative size for a negative count, before it checks the count.
        let channels = u.int_in_range(0..=3)?;
        check(
            format_args!(
                "creation for {sample_rate} Hz, {frame_size} samples, {channels} channels"
            ),
            compare_custom_creation(arithmetic, sample_rate, frame_size, channels),
        );
    }
    draw_arch_cap(u)?;
    // The seeds have this byte also for a build with a single mode.
    let mode = u.int_in_range(0..=1)?;
    let modes = if A::SAMPLE_RATES.contains(&96_000) {
        MODES
    } else {
        &MODES[..1]
    };
    let (sample_rate, short_mdct_size) = modes[mode % modes.len()];
    let rate = i32::from(sample_rate);
    let channels = draw_channels(u)?;
    let decoder_channels = draw_channels(u)?;
    let mut session = Session {
        encoder: check(
            "encoder creation",
            CustomEncoderPair::with_arithmetic(arithmetic, rate, short_mdct_size, channels),
        ),
        decoder: check(
            "decoder creation",
            CustomDecoderPair::with_arithmetic(arithmetic, rate, short_mdct_size, decoder_channels),
        ),
        channels: if channels == Channels::Stereo { 2 } else { 1 },
        unit: u16::try_from(short_mdct_size).unwrap_or(0),
        packet: Vec::new(),
        frame_size: 0,
    };
    let signal_channels = usize::from(session.channels);
    let mut signal = Signal::new(sample_rate, signal_channels, MAX_FRAME_INPUT);
    session.set_shared(
        CustomEncoderControl::Signalling(u.int_in_range(0..=1)?),
        true,
    );
    for _ in 0..MAX_OPS {
        if u.is_empty() {
            break;
        }
        session.step(u, &mut signal)?;
    }
    Ok(())
}

/// The codecs of an input.
struct Session<A: Reference> {
    encoder: CustomEncoderPair<A>,
    decoder: CustomDecoderPair<A>,
    channels: u16,
    /// The samples per channel of 2.5 ms.
    unit: u16,
    /// The last packet that the decoder should have received.
    packet: Vec<u8>,
    /// The samples per channel of that packet.
    frame_size: u16,
}

impl<A: Reference> Session<A> {
    fn step(&mut self, u: &mut Unstructured<'_>, signal: &mut Signal) -> Result<()> {
        match u.int_in_range(0..=15)? {
            0..=2 => {
                let control = draw_control(u)?;
                // Without a header, both sides need the same bands and channels.
                self.set_shared(control, u.ratio(7, 8)?);
                Ok(())
            }
            3 => {
                check("encoder reset", self.encoder.apply(&CustomEncoderOp::Reset));
                Ok(())
            }
            4 => {
                let op = draw_decoder_control(u)?;
                check(format_args!("{op:?}"), self.decoder.apply(&op));
                Ok(())
            }
            5 => self.decode(u, Vec::new()),
            6 => {
                // The TOC byte of a CELT packet with a single frame, for a decoder with header.
                let config = draw_config(u)? | FIRST_CELT_CONFIG;
                // The shortest frames run out of bits inside their header.
                let max_len = if u.arbitrary()? { 8 } else { 300 };
                let len = u.int_in_range(0..=max_len)?;
                self.packet = vec![config << 2];
                self.packet.extend(draw_bytes(u, len)?);
                self.frame_size = self.unit << (config >> 1 & 3);
                self.receive(u)
            }
            7 => {
                self.packet = draw_raw_packet(u)?;
                self.receive(u)
            }
            _ => {
                let pcm = signal.next_frame(u, &FRAME_UNITS)?;
                let mut max_bytes = draw_buffer_size(u, 200, MAX_PACKET)?;
                // This avoids two bytes in CBR with a header and a bitrate, where C writes past the
                // output.
                if self.encoder.is_overflow(max_bytes) {
                    max_bytes += 1;
                }
                // C makes an array without elements for an empty frame.
                if pcm.is_empty() {
                    return Ok(());
                }
                self.frame_size =
                    u16::try_from(pcm.len() / usize::from(self.channels)).unwrap_or(u16::MAX);
                self.packet = check(
                    format_args!("encode of {} samples into {max_bytes} bytes", pcm.len()),
                    self.encoder.encode(&pcm, max_bytes),
                );
                self.receive(u)
            }
        }
    }

    /// Applies `control` to the encoder, and to the decoder if it has the control and `is_shared`.
    fn set_shared(&mut self, control: CustomEncoderControl, is_shared: bool) {
        check(
            format_args!("encoder {control:?}"),
            self.encoder.apply(&CustomEncoderOp::Set(control)),
        );
        let op = match control {
            CustomEncoderControl::Signalling(value) => CustomDecoderOp::Signalling(value),
            CustomEncoderControl::EndBand(value) => CustomDecoderOp::EndBand(value),
            CustomEncoderControl::StreamChannels(value) => CustomDecoderOp::StreamChannels(value),
            _ => return,
        };
        if is_shared {
            check(format_args!("decoder {op:?}"), self.decoder.apply(&op));
        }
    }

    /// Decodes the packet as it arrives: whole, damaged or never.
    ///
    /// A failed encode leaves no packet, which the decoder takes as a loss.
    fn receive(&mut self, u: &mut Unstructured<'_>) -> Result<()> {
        let mut packet = self.packet.clone();
        match u.int_in_range(0..=9)? {
            0 => damage(u, &mut packet)?,
            1 => packet.clear(),
            2 => return Ok(()),
            _ => {}
        }
        self.decode(u, packet)
    }

    fn decode(&mut self, u: &mut Unstructured<'_>, packet: Vec<u8>) -> Result<()> {
        let format = draw_sample_format(u)?;
        let frame_size = match u.int_in_range(0..=9)? {
            0 => self.unit << u.int_in_range(0..=3u16)?,
            // C makes an array without elements for an empty output.
            1 => u.int_in_range(1..=2_100)?,
            _ => self.frame_size.max(1),
        };
        let op = CustomDecoderOp::Decode {
            packet,
            format,
            frame_size,
        };
        check(format_args!("{op:?}"), self.decoder.apply(&op));
        Ok(())
    }
}

/// Returns an encoder control, some with an invalid value.
fn draw_control(u: &mut Unstructured<'_>) -> Result<CustomEncoderControl> {
    let kind = u.int_in_range(0..=LAST_CONTROL)?;
    #[cfg(feature = "qext")]
    if kind == LAST_CONTROL {
        return Ok(CustomEncoderControl::Qext(draw_flag(u)?));
    }
    let control = match kind {
        0 => CustomEncoderControl::Complexity(u.int_in_range(-1..=11)?),
        1 => CustomEncoderControl::Bitrate(match u.int_in_range(0..=4)? {
            0 => OPUS_BITRATE_MAX,
            1 => u.int_in_range(-10..=600)?,
            // Low rates code the high bands in intensity stereo.
            2 => u.int_in_range(500..=64_000)?,
            3 => u.int_in_range(500..=1_600_000)?,
            _ => u.int_in_range(1..=i32::MAX)?,
        }),
        2 => CustomEncoderControl::Vbr(draw_flag(u)?),
        3 => CustomEncoderControl::VbrConstraint(draw_flag(u)?),
        4 => CustomEncoderControl::PacketLossPerc(u.int_in_range(-1..=101)?),
        5 => CustomEncoderControl::LsbDepth(u.int_in_range(7..=25)?),
        6 => CustomEncoderControl::Signalling(draw_flag(u)?),
        7 => CustomEncoderControl::PhaseInversionDisabled(draw_flag(u)?),
        8 => CustomEncoderControl::EndBand(draw_end_band(u)?),
        9 => CustomEncoderControl::Prediction(u.int_in_range(-1..=3)?),
        _ => CustomEncoderControl::StreamChannels(u.int_in_range(0..=3)?),
    };
    Ok(control)
}

fn draw_decoder_control(u: &mut Unstructured<'_>) -> Result<CustomDecoderOp> {
    let control = match u.int_in_range(0..=4)? {
        0 => CustomDecoderOp::Signalling(draw_flag(u)?),
        1 => CustomDecoderOp::PhaseInversionDisabled(draw_flag(u)?),
        2 => CustomDecoderOp::EndBand(draw_end_band(u)?),
        3 => CustomDecoderOp::StreamChannels(u.int_in_range(0..=3)?),
        _ => CustomDecoderOp::Reset,
    };
    Ok(control)
}

/// Returns an end band, half of the time all 21 bands, which an encoder with a header needs.
fn draw_end_band(u: &mut Unstructured<'_>) -> Result<i32> {
    if u.arbitrary()? {
        Ok(21)
    } else {
        u.int_in_range(0..=22)
    }
}
