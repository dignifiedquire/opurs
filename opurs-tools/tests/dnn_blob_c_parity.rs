#![cfg(feature = "deep-plc")]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{array, f32::consts::TAU, ptr};

use opurs::internals::{
    Arch, LinearLayer, PlcState, SparseIndex, WEIGHT_TYPE_FLOAT, WeightArray, parse_weights,
    select_arch, write_weights,
};
use test_common::TestRng;

mod c {
    use std::ffi::{c_int, c_void};

    pub(crate) use libopus_sys::{
        opus_dnn_compute_float_layer, opus_dnn_plc_state_size, opus_dnn_weights_blob_size,
        opus_dnn_write_weights_blob,
    };

    unsafe extern "C" {
        pub(crate) fn lpcnet_plc_init(st: *mut c_void) -> c_int;
        pub(crate) fn lpcnet_plc_load_model(
            st: *mut c_void,
            data: *const c_void,
            len: c_int,
        ) -> c_int;
        pub(crate) fn lpcnet_plc_update(st: *mut c_void, pcm: *mut i16) -> c_int;
        pub(crate) fn lpcnet_plc_conceal(st: *mut c_void, pcm: *mut i16) -> c_int;
    }
}

/// 10 ms at 16 kHz, the frame of the PLC models.
const FRAME_SIZE: usize = 160;
const FRAMES: usize = 60;

fn is_lost(frame: usize) -> bool {
    frame % 20 >= 14
}

fn generate_frame(frame: usize) -> [i16; FRAME_SIZE] {
    array::from_fn(|i| {
        let t = (frame * FRAME_SIZE + i) as f32 / 16000.0;
        let pitch = 140.0 + 30.0 * (4.0 * t).sin();
        let voiced: f32 = (1..12)
            .map(|k| (TAU * pitch * k as f32 * t).sin() / k as f32)
            .sum();
        (6000.0 * (0.6 + 0.4 * (9.0 * t).sin()) * voiced) as i16
    })
}

/// The weights opurs loads. C has only the blob.
#[derive(Clone, Copy)]
enum Weights<'a> {
    Blob(&'a [u8]),
    #[cfg(feature = "builtin-weights")]
    Builtin,
}

fn read_c_weights() -> Vec<WeightArray> {
    // SAFETY: the size function takes no arguments, and the write function fills exactly that many
    // bytes, the length of `blob`.
    let blob = unsafe {
        let mut blob = vec![0u8; c::opus_dnn_weights_blob_size() as usize];
        c::opus_dnn_write_weights_blob(blob.as_mut_ptr());
        blob
    };
    parse_weights(&blob).expect("C's own blob")
}

/// Adds a float copy of every quantized layer, as C's tables hold without `DISABLE_DEBUG_FLOAT`.
fn add_float_copies(arrays: &mut Vec<WeightArray>) {
    let copies: Vec<_> = arrays
        .iter()
        .filter_map(|array| {
            let layer = array.name.strip_suffix("_weights_int8")?;
            let weights = array.data[..array.size].iter();
            Some(WeightArray {
                name: format!("{layer}_weights_float"),
                type_id: WEIGHT_TYPE_FLOAT,
                size: 4 * array.size,
                data: weights
                    .flat_map(|&w| (f32::from(w as i8) / 128.0).to_ne_bytes())
                    .collect(),
            })
        })
        .collect();
    assert!(!copies.is_empty());
    arrays.extend(copies);
}

/// Conceals with opurs, loading `weights` before each frame of `loads`.
fn conceal_with_rust(weights: Weights<'_>, loads: &[usize]) -> Vec<i16> {
    let mut st = PlcState::new();
    let mut concealed = Vec::new();
    for frame in 0..FRAMES {
        if loads.contains(&frame) {
            let loaded = match weights {
                Weights::Blob(blob) => st.load_model(&parse_weights(blob).unwrap()),
                #[cfg(feature = "builtin-weights")]
                Weights::Builtin => st.load_builtin(),
            };
            assert!(loaded);
        }
        let mut pcm = generate_frame(frame);
        if is_lost(frame) {
            st.conceal(&mut pcm, select_arch());
            concealed.extend(pcm);
        } else {
            st.update(&pcm);
        }
    }
    concealed
}

/// Conceals with C, loading `blob` before each frame of `loads`.
fn conceal_with_c(blob: &[u8], loads: &[usize]) -> Vec<i16> {
    // C reads the weights in place.
    assert!(blob.as_ptr().cast::<f32>().is_aligned());
    // SAFETY: the function takes no arguments.
    let size = unsafe { c::opus_dnn_plc_state_size() } as usize;
    let mut state = vec![0u64; size.div_ceil(8)];
    let st = state.as_mut_ptr().cast();
    // SAFETY: `st` points to a live allocation of at least the size of C's PLC state, aligned for
    // its pointers, and `init` sets it up before any other use.
    assert_eq!(unsafe { c::lpcnet_plc_init(st) }, 0);
    let mut concealed = Vec::new();
    for frame in 0..FRAMES {
        if loads.contains(&frame) {
            // SAFETY: `st` is an initialized PLC state. `blob` holds the length passed, is aligned
            // for the floats in it, and outlives the state that keeps pointers into it.
            let ret =
                unsafe { c::lpcnet_plc_load_model(st, blob.as_ptr().cast(), blob.len() as i32) };
            assert_eq!(ret, 0);
        }
        let mut pcm = generate_frame(frame);
        if is_lost(frame) {
            // SAFETY: `st` is an initialized PLC state with its models loaded, and `pcm` has room
            // for the `FRAME_SIZE` samples C writes.
            unsafe { c::lpcnet_plc_conceal(st, pcm.as_mut_ptr()) };
            concealed.extend(pcm);
        } else {
            // SAFETY: `st` is an initialized PLC state, and `pcm` holds the `FRAME_SIZE` samples C
            // reads.
            unsafe { c::lpcnet_plc_update(st, pcm.as_mut_ptr()) };
        }
    }
    concealed
}

#[test]
fn caller_blob_conceals_like_c() {
    let blob = write_weights(&read_c_weights());
    assert_eq!(
        conceal_with_rust(Weights::Blob(&blob), &[0]),
        conceal_with_c(&blob, &[0])
    );
}

#[test]
fn caller_blob_with_float_copies_conceals_like_c() {
    let mut arrays = read_c_weights();
    let quantized = conceal_with_c(&write_weights(&arrays), &[0]);
    add_float_copies(&mut arrays);
    let blob = write_weights(&arrays);

    let expected = conceal_with_c(&blob, &[0]);
    assert_ne!(expected, quantized, "C uses the float copies");
    assert_eq!(conceal_with_rust(Weights::Blob(&blob), &[0]), expected);
}

#[test]
fn loading_weights_keeps_the_concealment_state_like_c() {
    const FIRST: usize = 0;
    const BETWEEN_RECEIVED: usize = 27;
    const BETWEEN_LOST: usize = 37;
    const { assert!(FRAMES > BETWEEN_LOST) };
    assert!(!is_lost(BETWEEN_RECEIVED - 1) && !is_lost(BETWEEN_RECEIVED));
    assert!(is_lost(BETWEEN_LOST - 1) && is_lost(BETWEEN_LOST));

    let blob = write_weights(&read_c_weights());
    for loads in [[FIRST, BETWEEN_RECEIVED], [FIRST, BETWEEN_LOST]] {
        let expected = conceal_with_c(&blob, &loads);
        assert_eq!(
            conceal_with_rust(Weights::Blob(&blob), &loads),
            expected,
            "blob before frames {loads:?}"
        );
        #[cfg(feature = "builtin-weights")]
        assert_eq!(
            conceal_with_rust(Weights::Builtin, &loads),
            expected,
            "built-in weights before frames {loads:?}"
        );
    }
}

#[cfg(feature = "dred")]
mod dred {
    use std::ffi::{c_int, c_uchar, c_void};

    use libopus_sys::opus_dnn_dred_encoder_size;
    use opurs::internals::DredEncoder;

    use super::*;

    unsafe extern "C" {
        fn dred_encoder_init(enc: *mut c_void, fs: i32, channels: c_int);
        fn dred_encoder_load_model(enc: *mut c_void, data: *const c_void, len: c_int) -> c_int;
        fn dred_compute_latents(
            enc: *mut c_void,
            pcm: *const f32,
            frame_size: c_int,
            extra_delay: c_int,
            arch: c_int,
        );
        fn dred_encode_silk_frame(
            enc: *mut c_void,
            buf: *mut c_uchar,
            max_chunks: c_int,
            max_bytes: c_int,
            q0: c_int,
            dq: c_int,
            qmax: c_int,
            activity_mem: *mut c_uchar,
            arch: c_int,
        ) -> c_int;
    }

    const MAX_CHUNKS: usize = 8;
    const MAX_BYTES: usize = 500;
    /// More voice activity flags than a payload of `MAX_CHUNKS` chunks covers.
    const ACTIVITY: [u8; 512] = [1; 512];

    /// The quantizer of the initial state, its growth per latent, and its largest value.
    #[derive(Clone, Copy, Debug)]
    struct Quantizer {
        q0: usize,
        dq: usize,
        qmax: usize,
    }

    fn generate_float_frame(frame: usize) -> [f32; FRAME_SIZE] {
        generate_frame(frame).map(|x| f32::from(x) / 32768.0)
    }

    fn encode_with_rust(
        weights: Weights<'_>,
        loads: &[usize],
        quantizer: Quantizer,
    ) -> Vec<Vec<u8>> {
        let arch = select_arch();
        let mut enc = DredEncoder::new();
        enc.init(16000, 1);
        let encode = |frame| {
            if loads.contains(&frame) {
                let loaded = match weights {
                    Weights::Blob(blob) => enc.load_model(&parse_weights(blob).unwrap()),
                    #[cfg(feature = "builtin-weights")]
                    Weights::Builtin => enc.load_builtin(),
                };
                assert!(loaded);
            }
            enc.compute_latents(&generate_float_frame(frame), FRAME_SIZE, 0, arch);
            let mut payload = vec![0; MAX_BYTES];
            let len = enc.encode_payload(
                &mut payload,
                MAX_CHUNKS,
                MAX_BYTES,
                quantizer.q0,
                quantizer.dq,
                quantizer.qmax,
                &ACTIVITY,
                arch,
            );
            payload.truncate(len);
            payload
        };
        (0..FRAMES).map(encode).collect()
    }

    fn encode_with_c(blob: &[u8], loads: &[usize], quantizer: Quantizer) -> Vec<Vec<u8>> {
        // C reads the weights in place.
        assert!(blob.as_ptr().cast::<f32>().is_aligned());
        let arch = select_arch().level();
        // SAFETY: the function takes no arguments.
        let size = unsafe { opus_dnn_dred_encoder_size() } as usize;
        let mut state = vec![0u64; size.div_ceil(8)];
        let enc = state.as_mut_ptr().cast();
        // SAFETY: `enc` points to a live allocation of at least the size of C's DRED encoder,
        // aligned for its pointers.
        unsafe { dred_encoder_init(enc, 16000, 1) };
        let encode = |frame| {
            if loads.contains(&frame) {
                // SAFETY: `enc` is an initialized encoder. `blob` holds the length passed, is
                // aligned for the floats in it, and outlives the encoder that keeps pointers into
                // it.
                let ret = unsafe {
                    dred_encoder_load_model(enc, blob.as_ptr().cast(), blob.len() as i32)
                };
                assert_eq!(ret, 0);
            }
            let pcm = generate_float_frame(frame);
            let mut activity = ACTIVITY;
            let mut payload = vec![0; MAX_BYTES];
            // SAFETY: `enc` is an initialized encoder with its models loaded, and `pcm` holds the
            // `FRAME_SIZE` samples C reads. `payload` has room for the `MAX_BYTES` bytes C writes,
            // and `activity` holds the 16 flags from flag `8 * i` on that C reads for each latent
            // `i` up to `MAX_CHUNKS` past the current one. This CPU supports `arch`.
            let len = unsafe {
                dred_compute_latents(enc, pcm.as_ptr(), FRAME_SIZE as i32, 0, arch);
                dred_encode_silk_frame(
                    enc,
                    payload.as_mut_ptr(),
                    MAX_CHUNKS as i32,
                    MAX_BYTES as i32,
                    quantizer.q0 as i32,
                    quantizer.dq as i32,
                    quantizer.qmax as i32,
                    activity.as_mut_ptr(),
                    arch,
                )
            };
            payload.truncate(len as usize);
            payload
        };
        (0..FRAMES).map(encode).collect()
    }

    #[test]
    fn loading_weights_keeps_the_dred_encoder_state_like_c() {
        let blob = write_weights(&read_c_weights());
        let loads = [0, FRAMES / 2];
        let quantizer = Quantizer {
            q0: 4,
            dq: 3,
            qmax: 15,
        };
        let expected = encode_with_c(&blob, &loads, quantizer);
        assert!(
            expected[FRAMES / 2..]
                .iter()
                .all(|payload| !payload.is_empty())
        );
        assert_eq!(
            encode_with_rust(Weights::Blob(&blob), &loads, quantizer),
            expected
        );
        #[cfg(feature = "builtin-weights")]
        assert_eq!(
            encode_with_rust(Weights::Builtin, &loads, quantizer),
            expected
        );
    }

    #[test]
    fn every_quantizer_limit_encodes_like_c() {
        let blob = write_weights(&read_c_weights());
        // With `dq` 7 the quantizer grows by 1 per latent, so the last of `MAX_CHUNKS` reaches 15.
        const { assert!(MAX_CHUNKS == 8) };
        for qmax in 9..=15 {
            let quantizer = Quantizer { q0: 8, dq: 7, qmax };
            let expected = encode_with_c(&blob, &[0], quantizer);
            assert!(!expected[FRAMES - 1].is_empty());
            assert_eq!(
                encode_with_rust(Weights::Blob(&blob), &[0], quantizer),
                expected,
                "{quantizer:?}"
            );
        }
    }
}

// The decoder of a C build with weights compiled in takes no blob.
#[cfg(all(feature = "osce", not(feature = "builtin-weights")))]
mod osce {
    use libopus_sys::{
        MODE_SILK_ONLY, OPUS_APPLICATION_VOIP, OPUS_BANDWIDTH_WIDEBAND, OPUS_SET_BANDWIDTH_REQUEST,
        OPUS_SET_FORCE_MODE_REQUEST,
    };
    use opurs::{Channels, OsceBwe, SampleRate};
    use opurs_tools::parity::{
        self, CEncoder, DecoderOp, DecoderPair, Divergence, PacketPart, SampleFormat,
    };

    use super::*;

    /// Returns 100 ms of speech in SILK packets of 20 ms at 16 kHz.
    fn encode_wideband_silk() -> Vec<Vec<u8>> {
        let mut encoder = CEncoder::new(16_000, 1, OPUS_APPLICATION_VOIP).expect("valid encoder");
        encoder.set(OPUS_SET_FORCE_MODE_REQUEST, MODE_SILK_ONLY);
        encoder.set(OPUS_SET_BANDWIDTH_REQUEST, OPUS_BANDWIDTH_WIDEBAND);
        (0..5)
            .map(|frame| {
                let pcm = [generate_frame(2 * frame), generate_frame(2 * frame + 1)].concat();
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
                    let mut pair = DecoderPair::new(SampleRate::Hz48000, Channels::Mono)
                        .expect("valid decoder");
                    pair.apply(&DecoderOp::SetComplexity(complexity))
                        .expect("valid complexity");
                    pair.apply(&DecoderOp::SetOsceBwe(bwe))
                        .expect("valid control");
                    // C conceals with damaged models after an empty blob, so no loss follows it.
                    for (blob, losses) in [
                        (&weights, 1),
                        (&truncated, 1),
                        (&weights, 1),
                        (&Vec::new(), 0),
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
}

fn detect_tiers() -> Vec<Arch> {
    let detected = select_arch();
    (0..=detected.level())
        .map(|level| detected.capped(level))
        .collect()
}

fn random_floats(rng: &mut TestRng, len: usize) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32()).collect()
}

/// Compares a dense layer, or a sparse one if `idx` lists its blocks.
fn assert_float_layer_matches_c(
    weights: Vec<f32>,
    idx: Option<Vec<i32>>,
    input: &[f32],
    outputs: usize,
    arch: Arch,
) {
    let inputs = input.len();
    let c_idx = idx.as_ref().map_or(ptr::null(), Vec::as_ptr);
    let weights_idx = idx.clone().map_or_else(SparseIndex::default, |idx| {
        SparseIndex::new(idx, outputs, inputs).expect("a valid index")
    });
    let nb_weights = match &idx {
        Some(_) => 32 * weights_idx.blocks(),
        None => inputs * outputs,
    };
    assert_eq!(weights.len(), nb_weights);

    let mut expected = vec![0.0f32; outputs];
    // SAFETY: `SparseIndex::new` accepted the index, so its blocks lie within `inputs` and
    // `outputs`, and a null index makes the layer dense. The assertion above confirms that
    // `weights` holds every weight C reads for either form. `input` holds `inputs` values,
    // `expected` holds `outputs`, and this CPU supports `arch`'s level.
    unsafe {
        c::opus_dnn_compute_float_layer(
            expected.as_mut_ptr(),
            weights.as_ptr(),
            c_idx,
            input.as_ptr(),
            inputs as i32,
            outputs as i32,
            arch.level(),
        );
    };
    let layer = LinearLayer {
        float_weights: weights.as_slice().into(),
        weights_idx,
        nb_inputs: inputs,
        nb_outputs: outputs,
        ..Default::default()
    };
    let mut actual = vec![0.0f32; outputs];
    layer.compute(&mut actual, input, arch);
    assert_eq!(actual, expected, "{outputs} outputs, {arch:?}");
}

// C chooses the dense kernel, and the block sizes within it, by the number of rows.
#[test]
fn dense_float_layers_match_c_at_every_tier() {
    const INPUTS: usize = 37;
    let mut rng = TestRng::from_iseed(0xde45e);
    for arch in detect_tiers() {
        for outputs in 1..=64 {
            for _ in 0..20 {
                let weights = random_floats(&mut rng, INPUTS * outputs);
                let input = random_floats(&mut rng, INPUTS);
                assert_float_layer_matches_c(weights, None, &input, outputs, arch);
            }
        }
    }
}

// Only the DRED models have sparse layers, so the PLC tests above never reach these kernels.
#[test]
fn sparse_float_layers_match_c_at_every_tier() {
    const INPUTS: usize = 64;
    const OUTPUTS: usize = 48;
    let mut rng = TestRng::from_iseed(0xd4ed);
    for arch in detect_tiers() {
        for _ in 0..200 {
            let mut idx = Vec::new();
            let mut blocks = 0;
            for _ in 0..OUTPUTS / 8 {
                let used: Vec<i32> = (0..INPUTS as i32)
                    .step_by(4)
                    .filter(|_| rng.next_f32() > 0.0)
                    .collect();
                idx.push(used.len() as i32);
                blocks += used.len();
                idx.extend(used);
            }
            let weights = random_floats(&mut rng, 32 * blocks);
            let input = random_floats(&mut rng, INPUTS);
            assert_float_layer_matches_c(weights, Some(idx), &input, OUTPUTS, arch);
        }
    }
}
