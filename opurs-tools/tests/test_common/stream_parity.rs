//! Codes the fixed streams of `tests/test_common/streams.rs` with C.

#[path = "../../../tests/test_common/streams.rs"]
pub(crate) mod streams;

#[cfg(feature = "dred")]
use opurs::dred::Processing;
use opurs::{
    self as codec, Arithmetic, Encoder, Mode, RateControl, internals, multistream::MappingFamily,
};
use opurs_tools::parity::{
    self, CMultistreamEncoder, DecoderOp, DecoderPair, EncoderControl, EncoderLayout, EncoderOp,
    EncoderPair, MultistreamDecoderPair, PacketPart, Reference, SampleFormat,
};
use streams::{Call, Coding, Format, MAX_PACKET, Part, Pcm, Setting, Stream};

fn force_mode<A: Arithmetic>(encoder: &mut Encoder<A>, mode: Mode) {
    internals::set_force_mode(encoder, Some(mode));
}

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
        #[cfg(feature = "dred")]
        Setting::DredDuration(duration) => vec![EncoderControl::DredDuration(duration.into())],
    }
}

fn convert(pcm: &Pcm) -> parity::Pcm {
    match pcm.clone() {
        Pcm::I16(samples) => parity::Pcm::I16(samples),
        Pcm::I24(samples) => parity::Pcm::I24(samples),
        Pcm::F32(samples) => parity::Pcm::F32(samples),
    }
}

/// Returns the operations of a decode call, and none for other calls.
fn decoder_ops(call: &Call) -> Vec<DecoderOp> {
    let Call::Decode {
        packet,
        part,
        format,
        frame_len,
        ..
    } = call
    else {
        return Vec::new();
    };
    let packet = packet.clone();
    let format = match format {
        Format::I16 => SampleFormat::I16,
        Format::I24 => SampleFormat::I24,
        Format::F32 => SampleFormat::F32,
    };
    let frame_size = u16::try_from(*frame_len).unwrap();
    let part = match part {
        Part::Audio => PacketPart::Audio,
        Part::Fec => PacketPart::Fec,
        #[cfg(feature = "dred")]
        Part::Dred(rate) => {
            return vec![
                DecoderOp::DredParse {
                    packet,
                    max_dred_samples: *frame_len,
                    sampling_rate: *rate,
                    processing: Processing::Now,
                },
                DecoderOp::DredDecode {
                    dred_offset: *frame_len,
                    format,
                    frame_size,
                },
            ];
        }
    };
    vec![DecoderOp::Decode {
        packet,
        part,
        format,
        frame_size,
    }]
}

/// Repeats the calls of a stream with C.
pub(crate) fn compare<A: Reference>(arithmetic: A, stream: &Stream, calls: &[Call]) {
    match stream.coding {
        Coding::Single(channels) => {
            let mut encoder = EncoderPair::with_arithmetic(
                arithmetic,
                stream.input_rate,
                channels,
                stream.application,
            )
            .unwrap();
            let mut decoder = DecoderPair::with_arithmetic(
                arithmetic,
                stream.output_rate,
                stream.output_channels,
            )
            .unwrap();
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
            let complexity = stream.decoder_complexity.into();
            decoder
                .apply(&DecoderOp::SetComplexity(complexity))
                .unwrap();
            #[cfg(feature = "osce")]
            decoder
                .apply(&DecoderOp::SetOsceBwe(stream.osce_bwe.into()))
                .unwrap();
            for op in calls.iter().flat_map(decoder_ops) {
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
                CMultistreamEncoder::with_library(A::C, rate, &layout, stream.application.into())
                    .unwrap();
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
            let mut decoder = MultistreamDecoderPair::with_arithmetic(
                arithmetic,
                stream.output_rate,
                encoder.layout(),
            )
            .unwrap()
            .unwrap();
            for op in calls.iter().flat_map(decoder_ops) {
                decoder.apply(&op).unwrap();
            }
        }
    }
}
