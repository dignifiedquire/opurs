// C takes a blob only if it is built without weights.
#![cfg(all(feature = "dred", not(feature = "builtin-weights")))]

mod test_common;

use opurs::{
    Application, Channels, SampleRate, dred::Processing, internals::write_weights, packet::Packet,
};
use opurs_tools::parity::{
    self, DecoderOp, DecoderPair, EncoderControl, EncoderOp, EncoderPair, PacketPart, Pcm,
    SampleFormat,
};
use test_common::{
    blob_without, read_c_weights,
    signal::{Signal, render},
};

/// Frames of 20 ms coded after each blob.
const FRAMES: usize = 30;

fn setup_encoder() -> EncoderPair {
    let mut pair = EncoderPair::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)
        .expect("valid encoder");
    for control in [
        EncoderControl::Bitrate(96_000),
        EncoderControl::PacketLossPerc(20),
        EncoderControl::DredDuration(50),
    ] {
        pair.apply(&EncoderOp::Set(control)).expect("valid control");
    }
    pair
}

/// Codes `FRAMES` frames of a square wave, advancing the sample clock `t`, and compares them with C.
fn encode(pair: &mut EncoderPair, t: &mut u64) -> Vec<Vec<u8>> {
    let voice = Signal::Square {
        hz: 170,
        amplitude: 8000,
    };
    (0..FRAMES)
        .map(|_| {
            pair.apply(&EncoderOp::Encode {
                pcm: Pcm::I16(render(&voice, 960, 1, 48_000, t)),
                max_bytes: 4000,
            })
            .expect("matches C");
            pair.last_packet().to_vec()
        })
        .collect()
}

/// Returns whether `packet` holds DRED. The encoder adds no other extension here.
fn has_dred(packet: &[u8]) -> bool {
    !Packet::parse(packet)
        .expect("valid packet")
        .padding()
        .is_empty()
}

#[test]
fn dred_encoding_starts_with_a_complete_model_as_in_c() {
    let weights = write_weights(&read_c_weights());
    let truncated = weights[..weights.len() - 1].to_vec();
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair = setup_encoder();
        let mut t = 0;
        assert!(!encode(&mut pair, &mut t).iter().any(|p| has_dred(p)));
        // A refused blob after a complete one overwrites a part of C's model.
        for blob in [
            Vec::new(),
            truncated.clone(),
            blob_without("enc_"),
            blob_without("dense_if_upsampler"),
        ] {
            pair.set_dnn_blob(blob).expect("same result as C");
            assert!(!encode(&mut pair, &mut t).iter().any(|p| has_dred(p)));
        }
        for _ in 0..2 {
            pair.set_dnn_blob(weights.clone())
                .expect("same result as C");
            assert!(encode(&mut pair, &mut t).iter().any(|p| has_dred(p)));
        }
    }
}

#[test]
fn dred_decoding_starts_with_a_complete_model_as_in_c() {
    let weights = write_weights(&read_c_weights());
    let truncated = weights[..weights.len() - 1].to_vec();
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut encoder = setup_encoder();
        encoder
            .set_dnn_blob(weights.clone())
            .expect("same result as C");
        let packets = encode(&mut encoder, &mut 0);
        assert!(has_dred(&packets[FRAMES - 1]));
        let mut pair =
            DecoderPair::new(SampleRate::Hz48000, Channels::Mono).expect("valid decoder");
        // The concealment from DRED needs the models of deep PLC.
        pair.set_dnn_blob(weights.clone())
            .expect("same result as C");
        // A refused blob after a complete one overwrites a part of C's model.
        for blob in [
            None,
            Some(Vec::new()),
            Some(truncated.clone()),
            Some(blob_without("dec_")),
            Some(weights.clone()),
            Some(weights.clone()),
        ] {
            if let Some(blob) = blob {
                pair.set_dred_dnn_blob(blob).expect("same result as C");
            }
            for (index, packet) in packets.iter().enumerate() {
                for op in [
                    DecoderOp::DredParse {
                        packet: packet.clone(),
                        max_dred_samples: 48_000,
                        sampling_rate: SampleRate::Hz48000,
                        processing: if index % 2 == 0 {
                            Processing::Now
                        } else {
                            Processing::Deferred
                        },
                    },
                    DecoderOp::DredProcess,
                    DecoderOp::DredDecode {
                        dred_offset: 1920,
                        format: SampleFormat::F32,
                        frame_size: 960,
                    },
                    DecoderOp::Decode {
                        packet: packet.clone(),
                        part: PacketPart::Audio,
                        format: SampleFormat::F32,
                        frame_size: 960,
                    },
                ] {
                    pair.apply(&op).expect("matches C");
                }
            }
        }
    }
}
