#![cfg(feature = "deep-plc")]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{array, f32::consts::TAU, ptr};

use opurs::internals::{
    Arch, LPCNetPLCState, LinearLayer, SparseIndex, WEIGHT_TYPE_FLOAT, WeightArray, compute_linear,
    lpcnet_plc_conceal, lpcnet_plc_load_model, lpcnet_plc_update, opus_select_arch, parse_weights,
    write_weights,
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

fn conceal_with_rust(blob: &[u8]) -> Vec<i16> {
    let mut st = LPCNetPLCState::new();
    assert!(lpcnet_plc_load_model(&mut st, blob));
    let mut concealed = Vec::new();
    for frame in 0..FRAMES {
        let mut pcm = generate_frame(frame);
        if is_lost(frame) {
            lpcnet_plc_conceal(&mut st, &mut pcm, opus_select_arch());
            concealed.extend(pcm);
        } else {
            lpcnet_plc_update(&mut st, &pcm);
        }
    }
    concealed
}

fn conceal_with_c(blob: &[u8]) -> Vec<i16> {
    // C reads the weights in place.
    assert!(blob.as_ptr().cast::<f32>().is_aligned());
    // SAFETY: the function takes no arguments.
    let size = unsafe { c::opus_dnn_plc_state_size() } as usize;
    let mut state = vec![0u64; size.div_ceil(8)];
    let st = state.as_mut_ptr().cast();
    // SAFETY: `st` points to a live allocation of at least the size of C's PLC state, aligned for
    // its pointers, and `init` sets it up before any other use.
    assert_eq!(unsafe { c::lpcnet_plc_init(st) }, 0);
    // SAFETY: `st` is an initialized PLC state. `blob` holds the length passed, is aligned for the
    // floats in it, and outlives the state that keeps pointers into it.
    let ret = unsafe { c::lpcnet_plc_load_model(st, blob.as_ptr().cast(), blob.len() as i32) };
    assert_eq!(ret, 0);
    let mut concealed = Vec::new();
    for frame in 0..FRAMES {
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
    assert_eq!(conceal_with_rust(&blob), conceal_with_c(&blob));
}

#[test]
fn caller_blob_with_float_copies_conceals_like_c() {
    let mut arrays = read_c_weights();
    let quantized = conceal_with_c(&write_weights(&arrays));
    add_float_copies(&mut arrays);
    let blob = write_weights(&arrays);

    let expected = conceal_with_c(&blob);
    assert_ne!(expected, quantized, "C uses the float copies");
    assert_eq!(conceal_with_rust(&blob), expected);
}

fn detect_tiers() -> Vec<Arch> {
    let detected = opus_select_arch();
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
    let c_idx = idx.as_ref().map_or(ptr::null(), |idx| idx.as_ptr());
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
        )
    };
    let layer = LinearLayer {
        float_weights: weights,
        weights_idx,
        nb_inputs: inputs,
        nb_outputs: outputs,
        ..Default::default()
    };
    let mut actual = vec![0.0f32; outputs];
    compute_linear(&layer, &mut actual, input, arch);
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
