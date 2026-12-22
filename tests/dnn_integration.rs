//! DNN integration tests: verify models load and encoder/decoder use them.
//!
//! Requires `dnn` + `builtin-weights` features.

#![cfg(all(feature = "dnn", feature = "builtin-weights"))]

use opurs::dnn::{
    nnet::{WeightArray, write_weights},
    weights::compiled_weights,
};

fn get_weights() -> Vec<WeightArray> {
    compiled_weights()
}

// ---- Model loading tests ----

#[test]
fn pitchdnn_model_loads() {
    let arrays = get_weights();
    let model = opurs::dnn::pitchdnn::init_pitchdnn(&arrays);
    assert!(model.is_some(), "PitchDNN model failed to load");
}

#[test]
fn pitchdnn_blob_loader_matches_array_init() {
    let arrays = get_weights();
    let blob = write_weights(&arrays);

    let mut from_arrays = opurs::dnn::pitchdnn::PitchDNNState::new();
    assert!(from_arrays.init(&arrays));

    let mut from_blob = opurs::dnn::pitchdnn::PitchDNNState::new();
    assert!(from_blob.load_model(&blob));

    let if_features = vec![0.01f32; 88];
    let xcorr_features = vec![0.02f32; opurs::dnn::pitchdnn::NB_XCORR_FEATURES];
    let out_arrays = opurs::dnn::pitchdnn::compute_pitchdnn(
        &mut from_arrays,
        &if_features,
        &xcorr_features,
        opurs::arch::Arch::default(),
    );
    let out_blob = opurs::dnn::pitchdnn::compute_pitchdnn(
        &mut from_blob,
        &if_features,
        &xcorr_features,
        opurs::arch::Arch::default(),
    );
    assert!((out_arrays - out_blob).abs() < 1e-6);
}

#[test]
fn pitchdnn_blob_loader_rejects_invalid_blob() {
    let mut st = opurs::dnn::pitchdnn::PitchDNNState::new();
    assert!(!st.load_model(&[0x00, 0x01, 0x02, 0x03]));
}

#[test]
fn fargan_model_loads() {
    let arrays = get_weights();
    let mut state = opurs::dnn::fargan::FARGANState::new();
    assert!(state.init(&arrays), "FARGAN model failed to load");
}

#[test]
fn fargan_blob_loader_matches_array_init() {
    let arrays = get_weights();
    let blob = write_weights(&arrays);

    let mut from_arrays = opurs::dnn::fargan::FARGANState::new();
    assert!(from_arrays.init(&arrays));

    let mut from_blob = opurs::dnn::fargan::FARGANState::new();
    assert!(from_blob.load_model(&blob));

    let mut pcm0 = vec![0.0f32; opurs::dnn::fargan::FARGAN_CONT_SAMPLES];
    for (i, sample) in pcm0.iter_mut().enumerate() {
        *sample = ((i as f32) * 0.013).sin() * 0.03;
    }
    let mut cont_features = vec![0.0f32; 5 * opurs::dnn::freq::NB_FEATURES];
    for (i, feature) in cont_features.iter_mut().enumerate() {
        *feature = ((i as f32) * 0.021).cos() * 0.05;
    }
    let mut features = vec![0.0f32; opurs::dnn::freq::NB_FEATURES];
    for (i, feature) in features.iter_mut().enumerate() {
        *feature = ((i as f32) * 0.017).sin() * 0.04;
    }

    let arch = opurs::arch::Arch::default();
    opurs::dnn::fargan::fargan_cont(&mut from_arrays, &pcm0, &cont_features, arch);
    opurs::dnn::fargan::fargan_cont(&mut from_blob, &pcm0, &cont_features, arch);

    let mut out_arrays = vec![0i16; opurs::dnn::fargan::FARGAN_FRAME_SIZE];
    let mut out_blob = vec![0i16; opurs::dnn::fargan::FARGAN_FRAME_SIZE];
    opurs::dnn::fargan::fargan_synthesize_int(&mut from_arrays, &mut out_arrays, &features, arch);
    opurs::dnn::fargan::fargan_synthesize_int(&mut from_blob, &mut out_blob, &features, arch);
    assert_eq!(out_arrays, out_blob);
}

#[test]
fn fargan_new_matches_builtin_init_entrypoint() {
    let arrays = get_weights();
    let mut from_new = opurs::dnn::fargan::FARGANState::new();
    let mut from_arrays = opurs::dnn::fargan::FARGANState::new();
    assert!(from_arrays.init(&arrays));

    let mut pcm0 = vec![0.0f32; opurs::dnn::fargan::FARGAN_CONT_SAMPLES];
    for (i, sample) in pcm0.iter_mut().enumerate() {
        *sample = ((i as f32) * 0.019).sin() * 0.02;
    }
    let mut cont_features = vec![0.0f32; 5 * opurs::dnn::freq::NB_FEATURES];
    for (i, feature) in cont_features.iter_mut().enumerate() {
        *feature = ((i as f32) * 0.011).cos() * 0.03;
    }
    let mut features = vec![0.0f32; opurs::dnn::freq::NB_FEATURES];
    for (i, feature) in features.iter_mut().enumerate() {
        *feature = ((i as f32) * 0.015).sin() * 0.02;
    }

    let arch = opurs::arch::Arch::default();
    opurs::dnn::fargan::fargan_cont(&mut from_new, &pcm0, &cont_features, arch);
    opurs::dnn::fargan::fargan_cont(&mut from_arrays, &pcm0, &cont_features, arch);

    let mut out_new = vec![0i16; opurs::dnn::fargan::FARGAN_FRAME_SIZE];
    let mut out_arrays = vec![0i16; opurs::dnn::fargan::FARGAN_FRAME_SIZE];
    opurs::dnn::fargan::fargan_synthesize_int(&mut from_new, &mut out_new, &features, arch);
    opurs::dnn::fargan::fargan_synthesize_int(&mut from_arrays, &mut out_arrays, &features, arch);
    assert_eq!(out_new, out_arrays);
}

#[test]
fn fargan_blob_loader_rejects_invalid_blob() {
    let mut st = opurs::dnn::fargan::FARGANState::new();
    assert!(!st.load_model(&[0x00, 0x01, 0x02, 0x03]));
}

#[test]
fn plcmodel_loads() {
    let arrays = get_weights();
    let model = opurs::dnn::lpcnet::init_plcmodel(&arrays);
    assert!(model.is_some(), "PLCModel failed to load");
}

#[test]
fn lpcnet_plc_full_load() {
    let arrays = get_weights();
    let mut plc = opurs::dnn::lpcnet::LPCNetPLCState::new();
    assert!(plc.load_model(&arrays), "LPCNetPLCState full load failed");
    assert!(plc.loaded, "LPCNetPLCState.loaded should be true");
}

#[test]
fn lpcnet_plc_init_rejects_partial_weights() {
    let mut arrays = get_weights();
    arrays.retain(|w| !w.name.starts_with("dense_if_upsampler_1_"));

    let mut plc = opurs::dnn::lpcnet::LPCNetPLCState::new();
    assert!(
        !plc.init(&arrays),
        "LPCNetPLCState init should fail when encoder weights are missing"
    );
    assert!(
        !plc.loaded,
        "LPCNetPLCState.loaded should remain false on partial init"
    );
}

#[test]
fn lpcnet_blob_loaders_match_array_init() {
    let arrays = get_weights();
    let blob = write_weights(&arrays);

    let mut enc_from_arrays = opurs::dnn::lpcnet::LPCNetEncState::new();
    assert!(enc_from_arrays.load_model(&arrays));

    let mut enc_from_blob = opurs::dnn::lpcnet::LPCNetEncState::new();
    assert!(opurs::dnn::lpcnet::lpcnet_encoder_load_model(
        &mut enc_from_blob,
        &blob
    ));

    let mut plc_from_arrays = opurs::dnn::lpcnet::LPCNetPLCState::new();
    assert!(plc_from_arrays.load_model(&arrays));

    let mut plc_from_blob = opurs::dnn::lpcnet::LPCNetPLCState::new();
    assert!(opurs::dnn::lpcnet::lpcnet_plc_load_model(
        &mut plc_from_blob,
        &blob
    ));

    assert!(plc_from_arrays.loaded);
    assert!(plc_from_blob.loaded);
}

#[cfg(feature = "dred")]
mod dred_tests {
    use super::*;

    #[test]
    fn rdovaeenc_model_loads() {
        let arrays = get_weights();
        let model = opurs::dnn::dred::rdovae_enc::init_rdovaeenc(&arrays);
        assert!(model.is_some(), "RDOVAEEnc model failed to load");
    }

    #[test]
    fn rdovaedec_model_loads() {
        let arrays = get_weights();
        let model = opurs::dnn::dred::rdovae_dec::init_rdovaedec(&arrays);
        assert!(model.is_some(), "RDOVAEDec model failed to load");
    }

    #[test]
    fn dred_encoder_full_load() {
        let arrays = get_weights();
        let mut enc = opurs::dnn::dred::encoder::DREDEnc::new();
        assert!(enc.load_model(&arrays), "DREDEnc full load failed");
        assert!(enc.loaded, "DREDEnc.loaded should be true");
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
        let mut dec = opurs::dred::DredDecoder::new().unwrap();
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
    use super::*;

    #[test]
    fn lace_model_loads() {
        let arrays = get_weights();
        let model = opurs::dnn::osce::init_lace(&arrays);
        assert!(model.is_some(), "LACE model failed to load");
    }

    #[test]
    fn nolace_model_loads() {
        let arrays = get_weights();
        let model = opurs::dnn::osce::init_nolace(&arrays);
        assert!(model.is_some(), "NoLACE model failed to load");
    }

    #[test]
    fn osce_model_full_load() {
        let arrays = get_weights();
        let mut model = opurs::dnn::osce::OSCEModel::default();
        assert!(
            opurs::dnn::osce::osce_load_models_from_arrays(&mut model, &arrays),
            "OSCEModel full load failed"
        );
        assert!(model.loaded, "OSCEModel.loaded should be true");
    }

    #[test]
    fn osce_model_load_rejects_partial_weights() {
        let mut arrays = get_weights();
        arrays.retain(|w| !w.name.starts_with("bbwenet_"));

        let mut model = opurs::dnn::osce::OSCEModel::default();
        assert!(
            !opurs::dnn::osce::osce_load_models_from_arrays(&mut model, &arrays),
            "OSCEModel load should fail when BBWENet weights are missing"
        );
        assert!(!model.loaded, "OSCEModel.loaded should be false");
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

    #[test]
    fn osce_model_blob_loader_matches_array_init() {
        let arrays = get_weights();
        let blob = write_weights(&arrays);

        let mut from_arrays = opurs::dnn::osce::OSCEModel::default();
        assert!(opurs::dnn::osce::osce_load_models_from_arrays(
            &mut from_arrays,
            &arrays
        ));

        let mut from_blob = opurs::dnn::osce::OSCEModel::default();
        assert!(opurs::dnn::osce::osce_load_models(&mut from_blob, &blob));

        assert_eq!(from_arrays.loaded, from_blob.loaded);
        assert_eq!(from_arrays.lace.is_some(), from_blob.lace.is_some());
        assert_eq!(from_arrays.nolace.is_some(), from_blob.nolace.is_some());
        assert_eq!(from_arrays.bbwenet.is_some(), from_blob.bbwenet.is_some());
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
