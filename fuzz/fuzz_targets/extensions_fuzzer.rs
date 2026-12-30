//! Compares opurs with C on malformed and edge-case padding extension payloads.
//!
//! Input layout:
//! - byte 0: frame count (byte % 48 + 1) and arch level (byte / 48)
//! - byte 1..: extension payload, also decoded as a packet
//!
//! `scripts/make_fuzz_seeds.py` writes seeds in this format.
#![no_main]

use libfuzzer_sys::fuzz_target;
use opurs::{Channels, SampleRate, packet::unpad};
use opurs_fuzz::check;
use opurs_tools::parity::{self, DecoderOp, DecoderPair, PacketPart, SampleFormat};

const MAX_FRAMES: u8 = 48;
const MAX_DECODE_FRAME_SIZE: u16 = 1920;
#[cfg(feature = "qext")]
const SAMPLE_RATE: SampleRate = SampleRate::Hz96000;
#[cfg(not(feature = "qext"))]
const SAMPLE_RATE: SampleRate = SampleRate::Hz48000;

fuzz_target!(|data: &[u8]| {
    let Some((&first, payload)) = data.split_first() else {
        return;
    };
    let nb_frames = usize::from(first % MAX_FRAMES + 1);
    check(
        "extension payload",
        parity::compare_extension_payload(payload, nb_frames),
    );
    if payload.is_empty() {
        return;
    }
    check("packet queries", parity::compare_queries(payload));
    check("unpad", parity::compare_unpad(payload));

    let mut unpadded = payload.to_vec();
    if let Ok(unpadded_len) = unpad(&mut unpadded) {
        unpadded.truncate(unpadded_len);
    }
    let levels = parity::arch_levels();
    parity::set_arch_cap(levels[usize::from(first / MAX_FRAMES) % levels.len()]);
    for candidate in [payload, &unpadded[..]] {
        for ignored in [0, 1] {
            let mut pair = check(
                "decoder creation",
                DecoderPair::new(SAMPLE_RATE, Channels::Stereo),
            );
            for op in [
                DecoderOp::SetIgnoreExtensions(ignored),
                DecoderOp::Decode {
                    packet: candidate.to_vec(),
                    part: PacketPart::Audio,
                    format: SampleFormat::I16,
                    frame_size: MAX_DECODE_FRAME_SIZE,
                },
            ] {
                check("decode", pair.apply(&op));
            }
        }
    }
});
