//! DNN integration tests: verify models load and encoder/decoder use them.
//!
//! Requires `dnn` + `builtin-weights` features.

#![cfg(all(feature = "dnn", feature = "builtin-weights"))]

use opurs::{
    dred::{Dred, DredDecoder, Processing},
    internals::{
        Arch, FARGAN_CONT_SAMPLES, FARGAN_FRAME_SIZE, FarganState, Lace, NB_FEATURES, NoLace,
        OsceModel, PitchDnn, PlcModel, PlcState, RdovaeDec, RdovaeEnc, WEIGHT_TYPE_FLOAT,
        WeightArray, builtin_weights, parse_weights, write_weights,
    },
};

fn get_weights() -> Vec<WeightArray> {
    builtin_weights()
}

fn get_model(blob: &[u8]) -> Vec<WeightArray> {
    parse_weights(blob).unwrap()
}

// ---- Model loading tests ----

#[test]
fn pitchdnn_model_loads() {
    let arrays = get_weights();
    let model = PitchDnn::from_weights(&arrays);
    assert!(model.is_some(), "PitchDNN model failed to load");
}

#[test]
fn fargan_model_loads() {
    let arrays = get_weights();
    let mut state = FarganState::new();
    assert!(state.load_model(&arrays), "FARGAN model failed to load");
}

#[test]
fn fargan_new_matches_builtin_init_entrypoint() {
    let arrays = get_weights();
    let mut from_new = FarganState::new();
    let mut from_arrays = FarganState::new();
    assert!(from_arrays.load_model(&arrays));

    let mut pcm0 = vec![0.0f32; FARGAN_CONT_SAMPLES];
    for (i, sample) in pcm0.iter_mut().enumerate() {
        *sample = ((i as f32) * 0.019).sin() * 0.02;
    }
    let mut cont_features = vec![0.0f32; 5 * NB_FEATURES];
    for (i, feature) in cont_features.iter_mut().enumerate() {
        *feature = ((i as f32) * 0.011).cos() * 0.03;
    }
    let mut features = vec![0.0f32; NB_FEATURES];
    for (i, feature) in features.iter_mut().enumerate() {
        *feature = ((i as f32) * 0.015).sin() * 0.02;
    }

    let arch = Arch::default();
    from_new.continue_from(&pcm0, &cont_features, arch);
    from_arrays.continue_from(&pcm0, &cont_features, arch);

    let mut out_new = vec![0i16; FARGAN_FRAME_SIZE];
    let mut out_arrays = vec![0i16; FARGAN_FRAME_SIZE];
    from_new.synthesize_i16(&mut out_new, &features, arch);
    from_arrays.synthesize_i16(&mut out_arrays, &features, arch);
    assert_eq!(out_new, out_arrays);
}

#[test]
fn plcmodel_loads() {
    let arrays = get_weights();
    let model = PlcModel::from_weights(&arrays);
    assert!(model.is_some(), "PlcModel failed to load");
}

#[test]
fn lpcnet_plc_full_load() {
    let arrays = get_weights();
    let mut plc = PlcState::new();
    assert!(plc.load_model(&arrays), "PlcState full load failed");
    assert!(plc.loaded, "PlcState.loaded should be true");
}

#[test]
fn lpcnet_plc_load_rejects_partial_weights() {
    let mut arrays = get_weights();
    arrays.retain(|w| !w.name.starts_with("dense_if_upsampler_1_"));

    let mut plc = PlcState::new();
    assert!(
        !plc.load_model(&arrays),
        "PlcState load should fail when encoder weights are missing"
    );
    assert!(
        !plc.loaded,
        "PlcState.loaded should remain false on partial load"
    );
}

#[cfg(feature = "dred")]
mod dred_tests {
    use opurs::{
        dred::DredDecoder,
        internals::{DredEncoder, RdovaeDec, RdovaeEnc},
    };

    use super::*;

    #[test]
    fn rdovaeenc_model_loads() {
        let arrays = get_weights();
        let model = RdovaeEnc::from_weights(&arrays);
        assert!(model.is_some(), "RdovaeEnc model failed to load");
    }

    #[test]
    fn rdovaedec_model_loads() {
        let arrays = get_weights();
        let model = RdovaeDec::from_weights(&arrays);
        assert!(model.is_some(), "RdovaeDec model failed to load");
    }

    #[test]
    fn dred_encoder_full_load() {
        let arrays = get_weights();
        let mut enc = DredEncoder::new();
        assert!(enc.load_model(&arrays), "DredEncoder full load failed");
        assert!(enc.loaded, "DredEncoder.loaded should be true");
    }

    fn setup_blob_with_negative_sparse_position(index_name: &str) -> Vec<u8> {
        let mut arrays = get_weights();
        let index = arrays
            .iter_mut()
            .find(|a| a.name == index_name)
            .expect("sparse index array");
        let mut offset = 0;
        loop {
            let entry: [u8; 4] = index.data[offset..offset + 4].try_into().unwrap();
            if i32::from_le_bytes(entry) > 0 {
                break;
            }
            offset += 4;
        }
        index.data[offset + 4..offset + 8].copy_from_slice(&(-4i32).to_le_bytes());
        write_weights(&arrays)
    }

    #[test]
    fn dred_decoder_rejects_a_blob_with_a_negative_sparse_position() {
        let blob = setup_blob_with_negative_sparse_position("dec_output_weights_idx");
        let mut dec = DredDecoder::new().unwrap();
        assert_eq!(dec.set_dnn_blob(&blob), Err(opurs::Error::BadArg));
        assert_eq!(dec.set_dnn_blob(&write_weights(&get_weights())), Ok(()));
    }

    #[test]
    fn encoder_rejects_a_blob_missing_a_layer_with_bad_arg() {
        let mut arrays = get_weights();
        arrays.retain(|array| array.name != "enc_dense1_bias");
        let mut enc = opurs::Encoder::new(
            opurs::SampleRate::Hz48000,
            opurs::Channels::Mono,
            opurs::Application::Audio,
        )
        .unwrap();
        assert_eq!(
            enc.set_dnn_blob(&write_weights(&arrays)),
            Err(opurs::Error::BadArg)
        );
    }

    #[test]
    fn encoder_rejects_a_blob_with_a_negative_sparse_position() {
        let blob = setup_blob_with_negative_sparse_position("gdense1_weights_idx");
        let mut enc = opurs::Encoder::new(
            opurs::SampleRate::Hz48000,
            opurs::Channels::Mono,
            opurs::Application::Audio,
        )
        .unwrap();
        assert!(enc.set_dnn_blob(&blob).is_err());
        assert!(enc.set_dnn_blob(&write_weights(&get_weights())).is_ok());
    }
}

#[cfg(feature = "osce")]
mod osce_tests {
    use opurs::internals::{Lace, NoLace, OsceModel};

    use super::*;

    #[test]
    fn lace_model_loads() {
        let arrays = get_weights();
        let model = Lace::from_weights(&arrays);
        assert!(model.is_some(), "LACE model failed to load");
    }

    #[test]
    fn nolace_model_loads() {
        let arrays = get_weights();
        let model = NoLace::from_weights(&arrays);
        assert!(model.is_some(), "NoLACE model failed to load");
    }

    #[test]
    fn osce_model_full_load() {
        let arrays = get_weights();
        let mut model = OsceModel::default();
        assert!(model.load_model(&arrays), "OsceModel full load failed");
        assert!(model.loaded, "OsceModel.loaded should be true");
    }

    #[test]
    fn osce_model_load_rejects_partial_weights() {
        let mut arrays = get_weights();
        arrays.retain(|w| !w.name.starts_with("bbwenet_"));

        let mut model = OsceModel::default();
        assert!(
            !model.load_model(&arrays),
            "OsceModel load should fail when BBWENet weights are missing"
        );
        assert!(!model.loaded, "OsceModel.loaded should be false");
        assert!(
            model.lace.is_some(),
            "LACE should still parse from provided weights"
        );
        assert!(
            model.nolace.is_some(),
            "NoLACE should still parse from provided weights"
        );
        assert!(
            model.bbwenet.is_none(),
            "BBWENet should be absent when its weights are removed"
        );
    }
}

// ---- Encoder/Decoder integration ----

#[cfg(feature = "dred")]
#[test]
fn encoder_load_dnn_weights() {
    let mut enc = opurs::Encoder::new(
        opurs::SampleRate::Hz48000,
        opurs::Channels::Mono,
        opurs::Application::Audio,
    )
    .unwrap();
    assert!(
        enc.load_dnn_weights().is_ok(),
        "Encoder DNN weight load failed"
    );
}

#[test]
fn decoder_rejects_a_blob_missing_a_layer_with_bad_arg() {
    let mut arrays = get_weights();
    arrays.retain(|array| array.name != "plc_dense_in_bias");
    let mut dec = opurs::Decoder::new(opurs::SampleRate::Hz48000, opurs::Channels::Mono).unwrap();
    assert_eq!(
        dec.set_dnn_blob(&write_weights(&arrays)),
        Err(opurs::Error::BadArg)
    );
}

#[test]
fn decoder_load_dnn_weights() {
    let mut dec = opurs::Decoder::new(opurs::SampleRate::Hz48000, opurs::Channels::Mono).unwrap();
    assert!(
        dec.load_dnn_weights().is_ok(),
        "Decoder DNN weight load failed"
    );
}

/// Decodes eight packets of a tone at 16 kHz with the sixth lost.
fn play(mut decoder: opurs::Decoder, complexity: u8) -> Vec<i16> {
    let mut encoder = opurs::Encoder::new(
        opurs::SampleRate::Hz16000,
        opurs::Channels::Mono,
        opurs::Application::Voip,
    )
    .unwrap();
    decoder.set_complexity(opurs::Complexity::try_from(complexity).unwrap());
    let mut played = Vec::new();
    for frame in 0..8 {
        let tone: Vec<i16> = (frame * 320..(frame + 1) * 320)
            .map(|i| ((i as f32 * 0.1).sin() * 8000.0) as i16)
            .collect();
        let mut packet = vec![0; 1500];
        let len = encoder.encode(&tone, &mut packet).unwrap();
        let input = if frame == 5 {
            opurs::Input::Lost
        } else {
            opurs::Input::Packet(&packet[..len])
        };
        let mut pcm = [0i16; 320];
        decoder.decode(input, &mut pcm).unwrap();
        played.extend(pcm);
    }
    played
}

/// Creates a decoder at 16 kHz that loads `blob`.
fn decoder_with(blob: &[u8]) -> opurs::Decoder {
    let mut decoder =
        opurs::Decoder::new(opurs::SampleRate::Hz16000, opurs::Channels::Mono).unwrap();
    decoder.set_dnn_blob(blob).unwrap();
    decoder
}

#[test]
fn decoder_conceals_the_same_with_the_built_in_weights_from_a_blob() {
    let built_in = opurs::Decoder::new(opurs::SampleRate::Hz16000, opurs::Channels::Mono).unwrap();
    let from_blob = decoder_with(&write_weights(&get_weights()));
    assert_eq!(play(from_blob, 7), play(built_in, 7));
}

#[test]
fn decoder_replaces_all_deep_plc_models_or_none() {
    let mut arrays = get_weights();
    let before = write_weights(&arrays);
    for array in arrays.iter_mut().filter(|a| a.type_id == WEIGHT_TYPE_FLOAT) {
        for value in array.data.as_chunks_mut().0 {
            *value = (f32::from_ne_bytes(*value) / 2.0).to_ne_bytes();
        }
    }
    let expected = play(decoder_with(&before), 5);
    let replaced = play(decoder_with(&write_weights(&arrays)), 5);
    assert_ne!(replaced, expected);

    for missing in [
        "plc_dense_in_bias",
        "sig_net_gain_dense_out_bias",
        "dense_downsampler_bias",
    ] {
        let mut arrays = arrays.clone();
        arrays.retain(|array| array.name != missing);
        let mut decoder = decoder_with(&before);
        assert_eq!(
            decoder.set_dnn_blob(&write_weights(&arrays)),
            Err(opurs::Error::BadArg)
        );
        assert_eq!(play(decoder, 5), expected, "without {missing}");
    }
}

fn new_encoder() -> opurs::Encoder {
    let mut encoder = opurs::Encoder::new(
        opurs::SampleRate::Hz16000,
        opurs::Channels::Mono,
        opurs::Application::Voip,
    )
    .unwrap();
    encoder.set_bitrate(opurs::Bitrate::try_from(32_000).unwrap());
    encoder.set_packet_loss(opurs::PacketLoss::try_from(20).unwrap());
    encoder.set_dred_duration(opurs::DredDuration::try_from(100).unwrap());
    encoder
}

fn new_decoder() -> opurs::Decoder {
    let mut decoder =
        opurs::Decoder::new(opurs::SampleRate::Hz48000, opurs::Channels::Mono).unwrap();
    decoder.set_osce_bwe(opurs::OsceBwe::Enabled);
    decoder
}

/// Codes the 20 ms of a tone at index `frame`.
fn encode_tone(encoder: &mut opurs::Encoder, frame: usize) -> Vec<u8> {
    let tone: Vec<i16> = (frame * 320..(frame + 1) * 320)
        .map(|i| ((i as f32 * 0.1).sin() * 8000.0) as i16)
        .collect();
    let mut packet = vec![0; 1500];
    let len = encoder.encode(&tone, &mut packet).unwrap();
    packet.truncate(len);
    packet
}

/// Codes a tone, conceals one of eight packets and recovers one with DRED, once for each decoder
/// complexity that selects other models.
fn run_all_models(
    encoder: &mut opurs::Encoder,
    decoder: &mut opurs::Decoder,
    dred_decoder: &DredDecoder,
) -> (Vec<Vec<u8>>, Vec<i16>) {
    let mut dred = Dred::new();
    let (mut packets, mut played) = (Vec::new(), Vec::new());
    for (frame, complexity) in [4, 5, 6, 7].into_iter().flat_map(|c| [c; 8]).enumerate() {
        let packet = encode_tone(encoder, frame);
        decoder.set_complexity(opurs::Complexity::try_from(complexity).unwrap());
        let mut pcm = [0i16; 960];
        match frame % 8 {
            5 => decoder.decode(opurs::Input::Lost, &mut pcm).unwrap(),
            6 => {
                let span = dred_decoder
                    .parse(
                        &packet,
                        48_000,
                        opurs::SampleRate::Hz48000,
                        Processing::Now,
                        &mut dred,
                    )
                    .unwrap();
                assert!(span.available >= 960);
                decoder.decode_dred(&dred, 960, &mut pcm).unwrap()
            }
            _ => decoder
                .decode(opurs::Input::Packet(&packet), &mut pcm)
                .unwrap(),
        };
        packets.push(packet);
        played.extend(pcm);
    }
    (packets, played)
}

/// Returns blobs of the built-in weights with all floats halved, the first of them complete and each
/// of the others without a single layer of `model`.
fn setup_halved_blobs(model: &[WeightArray]) -> (Vec<u8>, Vec<(String, Vec<u8>)>) {
    let mut halved = get_weights();
    for array in halved.iter_mut().filter(|a| a.type_id == WEIGHT_TYPE_FLOAT) {
        for value in array.data.as_chunks_mut().0 {
            *value = (f32::from_ne_bytes(*value) / 2.0).to_ne_bytes();
        }
    }
    let incomplete = model
        .iter()
        .filter_map(|array| array.name.strip_suffix("bias")?.strip_suffix('_'))
        .map(|layer| {
            let mut arrays = halved.clone();
            arrays.retain(|array| !array.name.starts_with(&format!("{layer}_")));
            (layer.to_string(), write_weights(&arrays))
        })
        .collect();
    (write_weights(&halved), incomplete)
}

#[test]
fn encoder_replaces_all_dred_models_or_none() {
    let encode = |mut encoder| -> Vec<_> {
        (0..8)
            .map(|frame| encode_tone(&mut encoder, frame))
            .collect()
    };
    let expected = encode(new_encoder());
    let models = get_model(&[opurs_weights::RDOVAE_ENC, opurs_weights::PITCHDNN].concat());
    let (complete, incomplete) = setup_halved_blobs(&models);
    assert_eq!(incomplete.len(), 32);
    let mut replaced = new_encoder();
    replaced.set_dnn_blob(&complete).unwrap();
    assert_ne!(encode(replaced), expected);

    let mut changed = Vec::new();
    for (layer, blob) in incomplete {
        let mut encoder = new_encoder();
        assert_eq!(
            encoder.set_dnn_blob(&blob),
            Err(opurs::Error::BadArg),
            "without {layer}"
        );
        if encode(encoder) != expected {
            changed.push(layer);
        }
    }
    assert_eq!(changed, [""; 0], "missing layers that change the packets");
}

#[test]
fn dred_decoder_replaces_the_whole_model_or_nothing() {
    let mut encoder = new_encoder();
    let packets: Vec<_> = (0..8)
        .map(|frame| encode_tone(&mut encoder, frame))
        .collect();
    let play = |dred_decoder: DredDecoder| {
        let mut decoder = new_decoder();
        let mut pcm = [0i16; 960];
        decoder
            .decode(opurs::Input::Packet(&packets[5]), &mut pcm)
            .unwrap();
        let mut dred = Dred::new();
        dred_decoder
            .parse(
                &packets[7],
                48_000,
                opurs::SampleRate::Hz48000,
                Processing::Now,
                &mut dred,
            )
            .unwrap();
        decoder.decode_dred(&dred, 960, &mut pcm).unwrap();
        pcm
    };
    let expected = play(DredDecoder::new().unwrap());
    let (complete, incomplete) = setup_halved_blobs(&get_model(opurs_weights::RDOVAE_DEC));
    assert_eq!(incomplete.len(), 29);
    let mut replaced = DredDecoder::new().unwrap();
    replaced.set_dnn_blob(&complete).unwrap();
    assert_ne!(play(replaced), expected);

    let mut changed = Vec::new();
    for (layer, blob) in incomplete {
        let mut dred_decoder = DredDecoder::new().unwrap();
        assert_eq!(
            dred_decoder.set_dnn_blob(&blob),
            Err(opurs::Error::BadArg),
            "without {layer}"
        );
        if play(dred_decoder) != expected {
            changed.push(layer);
        }
    }
    assert_eq!(changed, [""; 0], "missing layers that change the audio");
}

/// Drops the arrays that `load` does not require, and checks that it rejects the others at half
/// their length.
fn retain_required(
    mut arrays: Vec<WeightArray>,
    load: impl Fn(&[WeightArray]) -> bool,
) -> Vec<WeightArray> {
    let mut i = 0;
    while i < arrays.len() {
        let array = arrays.remove(i);
        if load(&arrays) {
            continue;
        }
        let mut short = array.clone();
        short.size /= 2;
        short.data.truncate(short.size);
        arrays.insert(i, short);
        assert!(!load(&arrays), "half of {}", array.name);
        arrays[i] = array;
        i += 1;
    }
    arrays
}

#[test]
fn arrays_that_loading_does_not_require_have_no_effect() {
    let mut required = [
        retain_required(get_model(opurs_weights::PITCHDNN), |a| {
            PitchDnn::from_weights(a).is_some()
        }),
        retain_required(get_model(opurs_weights::FARGAN), |a| {
            FarganState::new().load_model(a)
        }),
        retain_required(get_model(opurs_weights::PLC), |a| {
            PlcModel::from_weights(a).is_some()
        }),
        retain_required(get_model(opurs_weights::RDOVAE_ENC), |a| {
            RdovaeEnc::from_weights(a).is_some()
        }),
        retain_required(get_model(opurs_weights::RDOVAE_DEC), |a| {
            RdovaeDec::from_weights(a).is_some()
        }),
        retain_required(get_model(opurs_weights::LACE), |a| {
            Lace::from_weights(a).is_some()
        }),
        retain_required(get_model(opurs_weights::NOLACE), |a| {
            NoLace::from_weights(a).is_some()
        }),
        retain_required(get_model(opurs_weights::BBWENET), |a| {
            let mut model = OsceModel::default();
            model.load_model(a);
            model.bbwenet.is_some()
        }),
    ]
    .concat();
    // As in C, loading ignores the type.
    for array in &mut required {
        array.type_id = -1;
    }
    let blob = write_weights(&required);

    let expected = run_all_models(
        &mut new_encoder(),
        &mut new_decoder(),
        &DredDecoder::new().unwrap(),
    );
    let mut encoder = new_encoder();
    encoder.set_dnn_blob(&blob).unwrap();
    let mut decoder = new_decoder();
    decoder.set_dnn_blob(&blob).unwrap();
    let mut dred_decoder = DredDecoder::new().unwrap();
    dred_decoder.set_dnn_blob(&blob).unwrap();
    assert_eq!(
        run_all_models(&mut encoder, &mut decoder, &dred_decoder),
        expected
    );
}
