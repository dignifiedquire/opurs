#![cfg(feature = "deep-plc")]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use opurs::internals::{
    LPCNetPLCState, LinearLayer, SparseIndex, WEIGHT_TYPE_FLOAT, WeightArray, compute_linear,
    lpcnet_plc_conceal, lpcnet_plc_load_model, lpcnet_plc_update, opus_select_arch, parse_weights,
    write_weights,
};
use test_common::TestRng;

mod c {
    use std::ffi::{c_int, c_void};

    pub use libopus_sys::{
        opus_dnn_compute_sparse_float, opus_dnn_plc_state_size, opus_dnn_weights_blob_size,
        opus_dnn_write_weights_blob,
    };

    unsafe extern "C" {
        pub fn lpcnet_plc_init(st: *mut c_void) -> c_int;
        pub fn lpcnet_plc_load_model(st: *mut c_void, data: *const c_void, len: c_int) -> c_int;
        pub fn lpcnet_plc_update(st: *mut c_void, pcm: *mut i16) -> c_int;
        pub fn lpcnet_plc_conceal(st: *mut c_void, pcm: *mut i16) -> c_int;
    }
}

/// 10 ms at 16 kHz, the frame of the PLC models.
const FRAME_SIZE: usize = 160;
const FRAMES: usize = 60;

fn is_lost(frame: usize) -> bool {
    frame % 20 >= 14
}

fn generate_frame(frame: usize) -> [i16; FRAME_SIZE] {
    std::array::from_fn(|i| {
        let t = (frame * FRAME_SIZE + i) as f32 / 16000.0;
        let pitch = 140.0 + 30.0 * (4.0 * t).sin();
        let voiced: f32 = (1..12)
            .map(|k| (std::f32::consts::TAU * pitch * k as f32 * t).sin() / k as f32)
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

// Only the DRED models have sparse layers, so the PLC tests above never reach this kernel.
#[test]
fn sparse_float_layers_match_c_at_every_tier() {
    const INPUTS: usize = 64;
    const OUTPUTS: usize = 48;
    let mut rng = TestRng::from_iseed(0xd4ed);
    let detected = opus_select_arch();
    for level in 0..=detected.level() {
        let arch = detected.capped(level);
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
            let weights: Vec<f32> = (0..32 * blocks).map(|_| rng.next_f32()).collect();
            let input: Vec<f32> = (0..INPUTS).map(|_| rng.next_f32()).collect();

            let mut expected = [0.0f32; OUTPUTS];
            // SAFETY: `idx` lists `blocks` blocks for the `OUTPUTS` outputs, each at a position
            // whose 4 inputs lie within `input`. `weights` holds the 32 weights of every block,
            // `expected` holds `OUTPUTS` values, and this CPU supports `arch`'s level.
            unsafe {
                c::opus_dnn_compute_sparse_float(
                    expected.as_mut_ptr(),
                    weights.as_ptr(),
                    idx.as_ptr(),
                    input.as_ptr(),
                    INPUTS as i32,
                    OUTPUTS as i32,
                    arch.level(),
                )
            };
            let layer = LinearLayer {
                float_weights: weights,
                weights_idx: SparseIndex::new(idx, OUTPUTS, INPUTS).expect("a valid index"),
                nb_inputs: INPUTS,
                nb_outputs: OUTPUTS,
                ..Default::default()
            };
            let mut actual = [0.0f32; OUTPUTS];
            compute_linear(&layer, &mut actual, &input, arch);
            assert_eq!(
                actual.map(f32::to_bits),
                expected.map(f32::to_bits),
                "{arch:?}"
            );
        }
    }
}
