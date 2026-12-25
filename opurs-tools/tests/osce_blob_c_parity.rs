// The decoder of a C build with weights compiled in takes no blob.
#![cfg(all(feature = "osce", not(feature = "builtin-weights")))]

mod test_common;

use libopus_sys::{
    MODE_SILK_ONLY, OPUS_APPLICATION_VOIP, OPUS_BANDWIDTH_WIDEBAND, OPUS_SET_BANDWIDTH_REQUEST,
    OPUS_SET_FORCE_MODE_REQUEST,
};
use opurs::{Channels, OsceBwe, SampleRate, internals::write_weights};
use opurs_tools::parity::{
    self, CEncoder, DecoderOp, DecoderPair, Divergence, PacketPart, SampleFormat,
};
use test_common::{
    read_c_weights,
    signal::{Signal, render},
};

/// Returns 100 ms of a square wave in SILK packets of 20 ms at 16 kHz.
fn encode_wideband_silk() -> Vec<Vec<u8>> {
    let mut encoder = CEncoder::new(16_000, 1, OPUS_APPLICATION_VOIP).expect("valid encoder");
    encoder.set(OPUS_SET_FORCE_MODE_REQUEST, MODE_SILK_ONLY);
    encoder.set(OPUS_SET_BANDWIDTH_REQUEST, OPUS_BANDWIDTH_WIDEBAND);
    let voice = Signal::Square {
        hz: 170,
        amplitude: 8000,
    };
    let mut t = 0;
    (0..5)
        .map(|_| {
            let pcm = render(&voice, 320, 1, 16_000, &mut t);
            encoder.encode(&pcm, 320).expect("packet")
        })
        .collect()
}

/// Returns a blob with C's weights except those of the layers that start with `prefix`.
fn blob_without(prefix: &str) -> Vec<u8> {
    let mut arrays = read_c_weights();
    let all = arrays.len();
    arrays.retain(|array| !array.name.starts_with(prefix));
    assert_ne!(arrays.len(), all);
    write_weights(&arrays)
}

fn decode(pair: &mut DecoderPair, packet: &[u8]) -> Result<(), Divergence> {
    pair.apply(&DecoderOp::Decode {
        packet: packet.to_vec(),
        part: PacketPart::Audio,
        format: SampleFormat::F32,
        frame_size: 960,
    })
}

#[test]
fn bandwidth_extension_runs_only_while_models_are_loaded_as_in_c() {
    let packets = encode_wideband_silk();
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair =
            DecoderPair::new(SampleRate::Hz48000, Channels::Mono).expect("valid decoder");
        pair.apply(&DecoderOp::SetOsceBwe(OsceBwe::Enabled))
            .expect("valid control");
        pair.apply(&DecoderOp::SetComplexity(4))
            .expect("valid complexity");
        for blob in [
            None,
            Some(write_weights(&read_c_weights())),
            Some(blob_without("bbwenet")),
            Some(write_weights(&read_c_weights())),
        ] {
            if let Some(blob) = blob {
                pair.set_dnn_blob(blob).expect("same result as C");
            }
            for packet in &packets {
                decode(&mut pair, packet).expect("matches C");
            }
        }
    }
}

#[test]
fn a_blob_without_models_turns_osce_off_as_in_c() {
    let packets = encode_wideband_silk();
    let weights = write_weights(&read_c_weights());
    let truncated = weights[..weights.len() - 1].to_vec();
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        for complexity in [5, 6, 7] {
            for bwe in [OsceBwe::Disabled, OsceBwe::Enabled] {
                let mut pair =
                    DecoderPair::new(SampleRate::Hz48000, Channels::Mono).expect("valid decoder");
                pair.apply(&DecoderOp::SetComplexity(complexity))
                    .expect("valid complexity");
                pair.apply(&DecoderOp::SetOsceBwe(bwe))
                    .expect("valid control");
                // With deep PLC, C conceals with damaged models after an empty blob.
                let losses_after_empty = usize::from(!cfg!(feature = "deep-plc"));
                for (blob, losses) in [
                    (&weights, 1),
                    (&truncated, 1),
                    (&weights, 1),
                    (&Vec::new(), losses_after_empty),
                ] {
                    pair.set_dnn_blob(blob.clone()).expect("same result as C");
                    for packet in &packets {
                        decode(&mut pair, packet).expect("matches C");
                    }
                    for _ in 0..losses {
                        decode(&mut pair, &[]).expect("matches C");
                    }
                }
            }
        }
    }
}

#[cfg(feature = "deep-plc")]
#[test]
fn classic_concealment_continues_enhanced_speech_as_in_c() {
    let packets = encode_wideband_silk();
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        for complexity in [6, 7] {
            let mut pair =
                DecoderPair::new(SampleRate::Hz48000, Channels::Mono).expect("valid decoder");
            pair.apply(&DecoderOp::SetComplexity(complexity))
                .expect("valid complexity");
            // Without these layers, deep PLC does not replace the concealed frame.
            pair.set_dnn_blob(blob_without("plc_"))
                .expect("same result as C");
            // Enhancement fades in after the first packet.
            for packet in &packets {
                decode(&mut pair, packet).expect("matches C");
            }
            decode(&mut pair, &[]).expect("matches C");
        }
    }
}
