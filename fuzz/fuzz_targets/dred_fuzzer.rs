//! Compares opurs with C parsing, processing and decoding fuzzer-chosen DRED payloads.
//!
//! The input feeds an `arbitrary::Unstructured`: the arch level, decoder rate and channels come
//! first, then a packet carrying the DRED payload in its padding, then up to `MAX_OPS` decoder
//! operations on that packet.
//!
//! Run with: cargo +nightly fuzz run --features dnn dred_fuzzer
#![no_main]

use libfuzzer_sys::arbitrary::{Result, Unstructured};
use libfuzzer_sys::fuzz_target;
use opurs::internals::{opus_packet_pad_impl, OpusExtensionData};
use opurs::tools::parity::{
    self, DecoderOp, DecoderPair, DredFeatureDecode, PacketPart, SampleFormat,
};
use opurs::{Channels, SampleRate};

const SAMPLE_RATES: [SampleRate; 6] = [
    SampleRate::Hz8000,
    SampleRate::Hz12000,
    SampleRate::Hz16000,
    SampleRate::Hz24000,
    SampleRate::Hz48000,
    SampleRate::Hz96000,
];
/// Rates of `max_dred_samples` and of the offsets a parse returns.
const DRED_RATES: [i32; 5] = [8_000, 16_000, 44_100, 48_000, 96_000];
const FORMATS: [SampleFormat; 3] = [SampleFormat::I16, SampleFormat::I24, SampleFormat::F32];
const MAX_OPS: usize = 16;
const MAX_FRAME_BYTES: usize = 120;
const MAX_DRED_BYTES: usize = 600;
// The extension id and header of DRED in libopus 1.6.1, from dnn/dred_config.h.
const DRED_EXTENSION_ID: i32 = 126;
const DRED_HEADER: [u8; 2] = [b'D', 12];

fuzz_target!(|data: &[u8]| {
    // `run` returns an error only when the input runs out.
    let _ = run(&mut Unstructured::new(data));
});

fn run(u: &mut Unstructured) -> Result<()> {
    let levels = parity::arch_levels();
    parity::set_arch_cap(*u.choose(&levels)?);
    let sample_rate = *u.choose(&SAMPLE_RATES)?;
    let channels = if u.arbitrary()? {
        Channels::Stereo
    } else {
        Channels::Mono
    };
    let mut pair = DecoderPair::new(sample_rate, channels)
        .unwrap_or_else(|divergence| panic!("decoder creation diverged: {divergence:?}"));
    let Some(packet) = build_carrier(u)? else {
        return Ok(());
    };
    let unit = i32::from(sample_rate) / 400;
    for _ in 0..MAX_OPS {
        if u.is_empty() {
            break;
        }
        let op = match u.int_in_range(0..=7)? {
            0 => DecoderOp::Decode {
                packet: packet.clone(),
                part: PacketPart::Audio,
                format: *u.choose(&FORMATS)?,
                frame_size: clamp_to_u16(48 * unit),
            },
            1 => DecoderOp::Decode {
                packet: Vec::new(),
                part: PacketPart::Audio,
                format: *u.choose(&FORMATS)?,
                frame_size: clamp_to_u16(u.int_in_range(1..=48)? * unit),
            },
            2 => DecoderOp::SetComplexity(u.int_in_range(0..=10)?),
            3 | 4 => DecoderOp::DredParse {
                packet: packet.clone(),
                max_dred_samples: if u.ratio(1, 8)? {
                    u.arbitrary()?
                } else {
                    u.int_in_range(-1_000..=200_000)?
                },
                sampling_rate: *u.choose(&DRED_RATES)?,
                feature_decode: if u.arbitrary()? {
                    DredFeatureDecode::Later
                } else {
                    DredFeatureDecode::AtParse
                },
            },
            5 => DecoderOp::DredProcess,
            _ => DecoderOp::DredDecode {
                dred_offset: if u.ratio(1, 8)? {
                    u.arbitrary()?
                } else {
                    u.int_in_range(-100_000..=200_000)?
                },
                format: *u.choose(&FORMATS)?,
                frame_size: clamp_to_u16(u.int_in_range(1..=48)? * unit),
            },
        };
        if let Err(divergence) = pair.apply(&op) {
            panic!("{op:?} diverged: {divergence:?}");
        }
    }
    Ok(())
}

/// Returns a packet of one or two frames with a DRED extension in its padding.
///
/// Returns `None` if `opus_packet_pad_impl` rejects the packet or the extension.
fn build_carrier(u: &mut Unstructured) -> Result<Option<Vec<u8>>> {
    let frames: u8 = u.int_in_range(1..=2)?;
    let config: u8 = u.int_in_range(0..=31)?;
    let stereo = u8::from(u.arbitrary::<bool>()?);
    let frame_len = u.int_in_range(0..=MAX_FRAME_BYTES)?;
    let mut packet = vec![config << 3 | stereo << 2 | (frames - 1)];
    packet.extend_from_slice(u.bytes(frame_len * usize::from(frames))?);

    let mut dred = if u.ratio(1, 16)? {
        u.arbitrary::<[u8; 2]>()?.to_vec()
    } else {
        DRED_HEADER.to_vec()
    };
    let dred_len = u.int_in_range(0..=MAX_DRED_BYTES)?;
    dred.extend_from_slice(u.bytes(dred_len)?);
    let extension = OpusExtensionData {
        id: DRED_EXTENSION_ID,
        frame: u.int_in_range(0..=i32::from(frames) - 1)?,
        data: dred,
    };

    let len = i32::try_from(packet.len()).unwrap_or(i32::MAX);
    packet.resize(packet.len() + MAX_DRED_BYTES + 16, 0);
    let capacity = i32::try_from(packet.len()).unwrap_or(i32::MAX);
    let ret = opus_packet_pad_impl(&mut packet, len, capacity, false, &[extension]);
    let Ok(padded_len) = usize::try_from(ret) else {
        return Ok(None);
    };
    packet.truncate(padded_len);
    Ok(Some(packet))
}

fn clamp_to_u16(samples: i32) -> u16 {
    u16::try_from(samples).unwrap_or(u16::MAX)
}
