//! Compares the streams of `tests/output_digests.rs` with C at arch level 0.
//!
//! The digests in that test then hold for C, also where it runs without C.

// C has no scalar build for aarch64 with SIMD.
#![cfg(not(all(feature = "simd", target_arch = "aarch64")))]

#[path = "../../tests/test_common/streams.rs"]
mod streams;

use opurs::{RateControl, multistream::MappingFamily};
use opurs_tools::parity::{
    self, CMultistreamEncoder, DecoderOp, DecoderPair, EncoderControl, EncoderLayout, EncoderOp,
    EncoderPair, MultistreamDecoderPair, PacketPart, SampleFormat, set_arch_cap,
};
use streams::{Call, Coding, Format, Group, MAX_PACKET, Part, Pcm, Setting, Stream, digest};

fn controls(setting: Setting) -> Vec<EncoderControl> {
    match setting {
        Setting::Bitrate(bitrate) => vec![EncoderControl::Bitrate(bitrate)],
        Setting::Complexity(complexity) => vec![EncoderControl::Complexity(complexity.into())],
        Setting::RateControl(rate_control) => vec![
            EncoderControl::Vbr((rate_control != RateControl::Cbr).into()),
            EncoderControl::VbrConstraint((rate_control == RateControl::ConstrainedVbr).into()),
        ],
        Setting::InbandFec(fec) => vec![EncoderControl::InbandFec(fec.into())],
        Setting::PacketLoss(percent) => vec![EncoderControl::PacketLossPerc(percent.into())],
        Setting::Dtx(dtx) => vec![EncoderControl::Dtx(dtx.into())],
        Setting::MaxBandwidth(bandwidth) => vec![EncoderControl::MaxBandwidth(bandwidth.into())],
        Setting::Mode(mode) => vec![EncoderControl::ForceMode(mode.into())],
        #[cfg(feature = "qext")]
        Setting::Qext(qext) => vec![EncoderControl::Qext(qext.into())],
    }
}

fn convert(pcm: &Pcm) -> parity::Pcm {
    match pcm.clone() {
        Pcm::I16(samples) => parity::Pcm::I16(samples),
        Pcm::I24(samples) => parity::Pcm::I24(samples),
        Pcm::F32(samples) => parity::Pcm::F32(samples),
    }
}

/// Returns the operation of a decode call, and `None` for other calls.
fn decoder_op(call: &Call) -> Option<DecoderOp> {
    let Call::Decode {
        packet,
        part,
        format,
        frame_len,
        ..
    } = call
    else {
        return None;
    };
    Some(DecoderOp::Decode {
        packet: packet.clone(),
        part: match part {
            Part::Audio => PacketPart::Audio,
            Part::Fec => PacketPart::Fec,
        },
        format: match format {
            Format::I16 => SampleFormat::I16,
            Format::I24 => SampleFormat::I24,
            Format::F32 => SampleFormat::F32,
        },
        frame_size: u16::try_from(*frame_len).unwrap(),
    })
}

/// Repeats the calls of a stream with C.
fn compare(stream: &Stream, calls: &[Call]) {
    match stream.coding {
        Coding::Single(channels) => {
            let mut encoder =
                EncoderPair::new(stream.input_rate, channels, stream.application).unwrap();
            let mut decoder = DecoderPair::new(stream.output_rate, stream.output_channels).unwrap();
            for call in calls {
                match call {
                    Call::Set(setting) => {
                        for control in controls(*setting) {
                            encoder.apply(&EncoderOp::Set(control)).unwrap();
                        }
                    }
                    Call::Encode { pcm, packet } => {
                        let pcm = convert(pcm);
                        let max_bytes = MAX_PACKET;
                        encoder
                            .apply(&EncoderOp::Encode { pcm, max_bytes })
                            .unwrap();
                        assert_eq!(encoder.last_packet(), packet);
                    }
                    Call::Decode { .. } => {}
                }
            }
            for op in calls.iter().filter_map(decoder_op) {
                decoder.apply(&op).unwrap();
            }
        }
        Coding::Multistream(channels, family) => {
            let layout = match family {
                MappingFamily::AmbisonicsProjection => EncoderLayout::Projection {
                    channels: channels.into(),
                },
                _ => EncoderLayout::Surround {
                    channels: channels.into(),
                    mapping_family: family.into(),
                },
            };
            let rate = stream.input_rate.into();
            let mut encoder =
                CMultistreamEncoder::new(rate, &layout, stream.application.into()).unwrap();
            for call in calls {
                match call {
                    Call::Set(setting) => {
                        for control in controls(*setting) {
                            assert_eq!(encoder.set(control), 0);
                        }
                    }
                    Call::Encode { pcm, packet } => {
                        let from_c = encoder.encode(&convert(pcm), MAX_PACKET).unwrap();
                        assert_eq!(from_c, *packet);
                    }
                    Call::Decode { .. } => {}
                }
            }
            let mut decoder = MultistreamDecoderPair::new(stream.output_rate, encoder.layout())
                .unwrap()
                .unwrap();
            for op in calls.iter().filter_map(decoder_op) {
                decoder.apply(&op).unwrap();
            }
        }
    }
}

fn check(group: &Group) {
    set_arch_cap(0);
    let digests: Vec<_> = group
        .streams
        .iter()
        .map(|stream| {
            let calls = stream.run();
            compare(stream, &calls);
            digest(&calls)
        })
        .collect();
    // These features change the concealment, and the digests are those without them.
    if !cfg!(any(feature = "deep-plc", feature = "osce")) {
        assert_eq!(digests, group.digests);
    }
}

#[test]
fn silk_streams_match_c() {
    check(&streams::silk());
}

#[test]
fn hybrid_streams_match_c() {
    check(&streams::hybrid());
}

#[test]
fn celt_streams_match_c() {
    check(&streams::celt());
}

#[test]
fn mode_changes_match_c() {
    check(&streams::mode_changes());
}

#[test]
fn applications_match_c() {
    check(&streams::applications());
}

#[test]
fn multichannel_streams_match_c() {
    check(&streams::multichannel());
}

#[cfg(feature = "qext")]
#[test]
fn qext_streams_match_c() {
    check(&streams::qext());
}
