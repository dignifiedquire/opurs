//! Compares opurs with C decoding the input format of upstream's opus_decode_fuzzer.c.
//!
//! The input is a sequence of records as opus_demo writes them:
//!   bytes 0..3: packet length (big-endian), 0 for a lost packet
//!   bytes 4..7: encoder final range, reused as below
//!   bytes 8+  : Opus packet including ToC, up to 4000 bytes (1500 upstream)
//!
//! Byte 4 holds the FEC flag in bit 0, as upstream, the sample format in bits 1-2 and the frame
//! size in bits 3-7. Bytes 5..7 of the first record select the arch level, decoder rate and
//! channels. Those of later records select a control applied before the decode.
//!
//! `scripts/make_fuzz_seeds.py` writes seeds in this format.
//!
//! Run with: cargo +nightly fuzz run decode_fuzzer
#![no_main]

use libfuzzer_sys::fuzz_target;
#[cfg(feature = "dnn")]
use opurs::OsceBwe;
use opurs::{Bandwidth, Channels, Extensions, PhaseInversion, SampleRate, packet::Packet};
use opurs_tools::parity::{self, DecoderOp, DecoderPair, PacketPart, SampleFormat};

const MAX_PACKET: usize = 4000;
/// 4 bytes packet length + 4 bytes encoder final range
const SETUP_BYTE_COUNT: usize = 8;
const MAX_DECODES: usize = 12;
/// Decoder rates for byte 6 of the first record, after 0 for the first packet's bandwidth.
const SAMPLE_RATES: [SampleRate; 6] = [
    SampleRate::Hz8000,
    SampleRate::Hz12000,
    SampleRate::Hz16000,
    SampleRate::Hz24000,
    SampleRate::Hz48000,
    SampleRate::Hz96000,
];
/// Frame sizes in 2.5 ms units for frame size values 16..=31. Lower values select 120 ms for a
/// packet and the last packet's duration for a loss, as upstream.
const FRAME_UNITS: [i32; 16] = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 49];

fuzz_target!(|data: &[u8]| {
    let (Some(setup), Some(&toc)) = (data.get(..SETUP_BYTE_COUNT), data.get(SETUP_BYTE_COUNT))
    else {
        return;
    };
    // A TOC byte alone is a valid code 0 packet, so the first packet's configuration parses on
    // any input.
    let toc = [toc & 0xfc];
    let Ok(config) = Packet::parse(&toc) else {
        return;
    };
    let levels = parity::arch_levels();
    parity::set_arch_cap(levels[usize::from(setup[5]) % levels.len()]);
    let sample_rate = match usize::from(setup[6]) % (SAMPLE_RATES.len() + 1) {
        0 => pick_rate(config.bandwidth()),
        n => SAMPLE_RATES[n - 1],
    };
    let channels = match setup[7] % 3 {
        0 => config.channels(),
        1 => Channels::Mono,
        _ => Channels::Stereo,
    };
    let mut pair = DecoderPair::new(sample_rate, channels)
        .unwrap_or_else(|divergence| panic!("decoder creation diverged: {divergence:?}"));
    let unit = i32::from(sample_rate) / 400;

    let mut i = 0;
    for record in 0..MAX_DECODES {
        if i + SETUP_BYTE_COUNT >= data.len() {
            break;
        }
        let header = &data[i..i + SETUP_BYTE_COUNT];
        let len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let start = i + SETUP_BYTE_COUNT;
        let Some(packet) = usize::try_from(len)
            .ok()
            .filter(|&len| len <= MAX_PACKET)
            .and_then(|len| data.get(start..start + len))
        else {
            break;
        };
        if record > 0
            && let Some(op) = select_control(header[5], header[6], header[7])
        {
            apply(&mut pair, &op);
        }
        let part = if header[4] & 1 == 1 {
            PacketPart::Fec
        } else {
            PacketPart::Audio
        };
        let format = match (header[4] >> 1) & 3 {
            1 => SampleFormat::I24,
            2 => SampleFormat::F32,
            _ => SampleFormat::I16,
        };
        let frame_size = match usize::from(header[4] >> 3).checked_sub(16) {
            Some(index) => FRAME_UNITS[index] * unit,
            None if packet.is_empty() => pair.last_packet_duration(),
            None => 48 * unit,
        };
        let op = DecoderOp::Decode {
            packet: packet.to_vec(),
            part,
            format,
            frame_size: u16::try_from(frame_size).unwrap_or(u16::MAX),
        };
        apply(&mut pair, &op);
        i = start + packet.len();
    }
});

/// Returns the decoder rate upstream's fuzzer picks for a packet's bandwidth.
fn pick_rate(bandwidth: Bandwidth) -> SampleRate {
    match bandwidth {
        Bandwidth::Narrowband => SampleRate::Hz8000,
        Bandwidth::Mediumband => SampleRate::Hz12000,
        Bandwidth::Wideband => SampleRate::Hz16000,
        Bandwidth::Superwideband => SampleRate::Hz24000,
        Bandwidth::Fullband => SampleRate::Hz48000,
    }
}

/// Returns the control bytes 5..7 of a record select, or `None` for no control.
fn select_control(kind: u8, value: u8, low: u8) -> Option<DecoderOp> {
    match kind % 8 {
        0 => Some(DecoderOp::SetGain(i32::from(i16::from_be_bytes([
            value, low,
        ])))),
        1 => Some(DecoderOp::SetComplexity(i32::from(value % 13) - 1)),
        2 => Some(DecoderOp::SetPhaseInversion(if value & 1 == 1 {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        })),
        3 => Some(DecoderOp::SetExtensions(if value & 1 == 1 {
            Extensions::Disabled
        } else {
            Extensions::Enabled
        })),
        4 => Some(DecoderOp::Reset),
        #[cfg(feature = "dnn")]
        5 => Some(DecoderOp::SetOsceBwe(if value & 1 == 1 {
            OsceBwe::Enabled
        } else {
            OsceBwe::Disabled
        })),
        _ => None,
    }
}

fn apply(pair: &mut DecoderPair, op: &DecoderOp) {
    if let Err(divergence) = pair.apply(op) {
        panic!("{op:?} diverged: {divergence:?}");
    }
}
