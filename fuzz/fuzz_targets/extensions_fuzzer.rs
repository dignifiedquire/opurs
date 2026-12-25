//! Compares opurs with C on malformed and edge-case padding extension payloads.
//!
//! Input layout:
//! - byte 0: frame count (byte % 48 + 1) and arch level (byte / 48)
//! - byte 1..: extension payload, also decoded as a packet
//!
//! `scripts/make_fuzz_seeds.py` writes seeds in this format.
#![no_main]

use libfuzzer_sys::fuzz_target;
use opurs::{Channels, Extensions, SampleRate, packet::unpad};
use opurs_tools::parity::{self, DecoderOp, DecoderPair, Divergence, PacketPart, SampleFormat};

const MAX_FRAMES: u8 = 48;
const MAX_DECODE_FRAME_SIZE: u16 = 1920;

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
        for extensions in [Extensions::Enabled, Extensions::Disabled] {
            let mut pair = DecoderPair::new(SampleRate::Hz96000, Channels::Stereo)
                .unwrap_or_else(|divergence| panic!("decoder creation diverged: {divergence:?}"));
            for op in [
                DecoderOp::SetExtensions(extensions),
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

fn check(context: &str, result: Result<(), Divergence>) {
    if let Err(divergence) = result {
        panic!("{context} diverged: {divergence:?}");
    }
}
