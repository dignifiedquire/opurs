//! OSCE nndsp building block tests: compare Rust vs C with deterministic inputs.
//!
//! Ports the logic from upstream `dnn/adaconvtest.c` — exercises adaconv, adacomb,
//! and adashape with compiled-in LACE/NoLACE weights and deterministic PRNG inputs,
//! then verifies bit-exact match between the Rust and C implementations.
//!
//! **Important**: these tests require `--release` (or `--cargo-profile=release`).
//! In debug mode the `cc` crate compiles libopus-sys with `-O0`, which changes C's
//! floating-point evaluation order enough to break bit-exact parity with Rust.
//! CI runs release-mode only; local `cargo test` without `--release` will see
//! spurious failures in multi-frame tests (adaconv, adacomb, GRU) due to FP
//! divergence compounding across frames.

#![cfg(all(feature = "osce", feature = "builtin-weights"))]
#![allow(unsafe_code, reason = "calls the C reference library")]

use std::{array, f64::consts::PI, ptr};

use opurs::internals::{
    ADACOMB_MAX_FRAME_SIZE, ADACOMB_MAX_KERNEL_SIZE, ADACOMB_MAX_LAG, ADACONV_MAX_KERNEL_SIZE,
    Activation, AdaCombState, AdaConvState, AdaShapeState, Arch, FILTER_SCRATCH_SIZE,
    LACE_AF1_FILTER_GAIN_A, LACE_AF1_FILTER_GAIN_B, LACE_AF1_IN_CHANNELS, LACE_AF1_KERNEL_SIZE,
    LACE_AF1_LEFT_PADDING, LACE_AF1_OUT_CHANNELS, LACE_AF1_SHAPE_GAIN, LACE_CF1_FILTER_GAIN_A,
    LACE_CF1_FILTER_GAIN_B, LACE_CF1_KERNEL_SIZE, LACE_CF1_LEFT_PADDING, LACE_CF1_LOG_GAIN_LIMIT,
    LACE_COND_DIM, LACE_FRAME_SIZE, LACE_OVERLAP_SIZE, Lace, NOLACE_AF1_FILTER_GAIN_A,
    NOLACE_AF1_FILTER_GAIN_B, NOLACE_AF1_IN_CHANNELS, NOLACE_AF1_KERNEL_SIZE,
    NOLACE_AF1_LEFT_PADDING, NOLACE_AF1_OUT_CHANNELS, NOLACE_AF1_SHAPE_GAIN,
    NOLACE_AF2_FILTER_GAIN_A, NOLACE_AF2_FILTER_GAIN_B, NOLACE_AF2_IN_CHANNELS,
    NOLACE_AF2_KERNEL_SIZE, NOLACE_AF2_LEFT_PADDING, NOLACE_AF2_OUT_CHANNELS,
    NOLACE_AF2_SHAPE_GAIN, NOLACE_AF4_FILTER_GAIN_A, NOLACE_AF4_FILTER_GAIN_B,
    NOLACE_AF4_IN_CHANNELS, NOLACE_AF4_KERNEL_SIZE, NOLACE_AF4_LEFT_PADDING,
    NOLACE_AF4_OUT_CHANNELS, NOLACE_AF4_SHAPE_GAIN, NOLACE_COND_DIM, NOLACE_FRAME_SIZE,
    NOLACE_OVERLAP_SIZE, NOLACE_TDSHAPE1_AVG_POOL_K, NOLACE_TDSHAPE1_FEATURE_DIM,
    NOLACE_TDSHAPE1_FRAME_SIZE, NoLace, builtin_weights, compute_overlap_window, scale_kernel,
    select_arch,
};

/// Same xorshift32 PRNG as the C test harness.
struct Prng(u32);

impl Prng {
    fn new(seed: u32) -> Self {
        Self(seed)
    }

    fn next_float(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        ((self.0 & 0xFFFF) as f32 / 32768.0) - 1.0
    }
}

/// Get C libm values for cos/exp/ln comparison.
fn c_libm_values() -> Vec<f32> {
    let mut out = vec![0.0f32; 56];
    // SAFETY: C writes 56 floats, the length of `out`.
    unsafe {
        libopus_sys::osce_test_libm_values(out.as_mut_ptr());
    }
    out
}

/// Get C reference output for adaconv.
fn c_adaconv(use_nolace: i32, num_frames: i32, seed: u32, out_size: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_size];
    // SAFETY: C writes one frame of every output channel for each of `num_frames` frames, and every
    // caller passes that product as `out_size`, the length of `out`.
    unsafe {
        libopus_sys::osce_test_adaconv(out.as_mut_ptr(), use_nolace, num_frames, seed);
    }
    out
}

/// Get C reference output for adacomb.
fn c_adacomb(use_nolace: i32, num_frames: i32, seed: u32, out_size: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_size];
    // SAFETY: C writes one frame for each of `num_frames` frames, and every caller passes that
    // product as `out_size`, the length of `out`.
    unsafe {
        libopus_sys::osce_test_adacomb(out.as_mut_ptr(), use_nolace, num_frames, seed);
    }
    out
}

/// Get C reference output for adashape.
fn c_adashape(num_frames: i32, seed: u32, out_size: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_size];
    // SAFETY: C writes one frame for each of `num_frames` frames, and every caller passes that
    // product as `out_size`, the length of `out`.
    unsafe {
        libopus_sys::osce_test_adashape(out.as_mut_ptr(), num_frames, seed);
    }
    out
}

/// Run Rust adaconv with same PRNG inputs as C harness.
fn rust_adaconv(
    lace: Option<&Lace>,
    nolace: Option<&NoLace>,
    use_nolace: i32,
    num_frames: usize,
    seed: u32,
) -> Vec<f32> {
    let (
        kernel_layer,
        gain_layer,
        feature_dim,
        frame_size,
        overlap_size,
        in_channels,
        out_channels,
        kernel_size,
        left_padding,
        filter_gain_a,
        filter_gain_b,
        shape_gain,
        window,
    ) = match use_nolace {
        0 => {
            let l = lace.unwrap();
            (
                &l.layers.af1_kernel,
                &l.layers.af1_gain,
                LACE_COND_DIM,
                LACE_FRAME_SIZE,
                LACE_OVERLAP_SIZE,
                LACE_AF1_IN_CHANNELS,
                LACE_AF1_OUT_CHANNELS,
                LACE_AF1_KERNEL_SIZE,
                LACE_AF1_LEFT_PADDING,
                LACE_AF1_FILTER_GAIN_A,
                LACE_AF1_FILTER_GAIN_B,
                LACE_AF1_SHAPE_GAIN,
                lace.unwrap().window.as_slice(),
            )
        }
        1 => {
            let n = nolace.unwrap();
            (
                &n.layers.af1_kernel,
                &n.layers.af1_gain,
                NOLACE_COND_DIM,
                NOLACE_FRAME_SIZE,
                NOLACE_OVERLAP_SIZE,
                NOLACE_AF1_IN_CHANNELS,
                NOLACE_AF1_OUT_CHANNELS,
                NOLACE_AF1_KERNEL_SIZE,
                NOLACE_AF1_LEFT_PADDING,
                NOLACE_AF1_FILTER_GAIN_A,
                NOLACE_AF1_FILTER_GAIN_B,
                NOLACE_AF1_SHAPE_GAIN,
                nolace.unwrap().window.as_slice(),
            )
        }
        2 => {
            let n = nolace.unwrap();
            (
                &n.layers.af2_kernel,
                &n.layers.af2_gain,
                NOLACE_COND_DIM,
                NOLACE_FRAME_SIZE,
                NOLACE_OVERLAP_SIZE,
                NOLACE_AF2_IN_CHANNELS,
                NOLACE_AF2_OUT_CHANNELS,
                NOLACE_AF2_KERNEL_SIZE,
                NOLACE_AF2_LEFT_PADDING,
                NOLACE_AF2_FILTER_GAIN_A,
                NOLACE_AF2_FILTER_GAIN_B,
                NOLACE_AF2_SHAPE_GAIN,
                nolace.unwrap().window.as_slice(),
            )
        }
        3 => {
            let n = nolace.unwrap();
            (
                &n.layers.af4_kernel,
                &n.layers.af4_gain,
                NOLACE_COND_DIM,
                NOLACE_FRAME_SIZE,
                NOLACE_OVERLAP_SIZE,
                NOLACE_AF4_IN_CHANNELS,
                NOLACE_AF4_OUT_CHANNELS,
                NOLACE_AF4_KERNEL_SIZE,
                NOLACE_AF4_LEFT_PADDING,
                NOLACE_AF4_FILTER_GAIN_A,
                NOLACE_AF4_FILTER_GAIN_B,
                NOLACE_AF4_SHAPE_GAIN,
                nolace.unwrap().window.as_slice(),
            )
        }
        _ => panic!("invalid use_nolace"),
    };

    let arch = select_arch();
    let mut state = AdaConvState::default();
    let mut prng = Prng::new(seed);
    let mut all_out = Vec::with_capacity(num_frames * frame_size * out_channels);

    for _ in 0..num_frames {
        let features: Vec<f32> = (0..feature_dim).map(|_| prng.next_float() * 0.1).collect();
        let x_in: Vec<f32> = (0..frame_size * in_channels)
            .map(|_| prng.next_float() * 0.5)
            .collect();

        let mut x_out = vec![0.0f32; frame_size * out_channels];
        state.process_frame(
            &mut x_out,
            &x_in,
            &features,
            kernel_layer,
            gain_layer,
            feature_dim,
            frame_size,
            overlap_size,
            in_channels,
            out_channels,
            kernel_size,
            left_padding,
            filter_gain_a,
            filter_gain_b,
            shape_gain,
            window,
            &mut [f32::NAN; FILTER_SCRATCH_SIZE],
            arch,
        );
        all_out.extend_from_slice(&x_out);
    }
    all_out
}

/// Run Rust adacomb with same PRNG inputs as C harness.
fn rust_adacomb(lace: &Lace, num_frames: usize, seed: u32) -> Vec<f32> {
    let arch = select_arch();
    let mut state = AdaCombState::default();
    let mut prng = Prng::new(seed);
    let frame_size = LACE_FRAME_SIZE;
    let feature_dim = LACE_COND_DIM;
    let mut all_out = Vec::with_capacity(num_frames * frame_size);

    for _ in 0..num_frames {
        let features: Vec<f32> = (0..feature_dim).map(|_| prng.next_float() * 0.1).collect();
        let mut x: Vec<f32> = (0..frame_size).map(|_| prng.next_float() * 0.5).collect();
        let pitch_lag = {
            let v = prng.next_float() * 32768.0 + 32768.0;
            LACE_CF1_KERNEL_SIZE + v as usize % (250 - LACE_CF1_KERNEL_SIZE)
        };

        state.process_frame(
            &mut x,
            &features,
            &lace.layers.cf1_kernel,
            &lace.layers.cf1_gain,
            &lace.layers.cf1_global_gain,
            pitch_lag,
            feature_dim,
            frame_size,
            LACE_OVERLAP_SIZE,
            LACE_CF1_KERNEL_SIZE,
            LACE_CF1_LEFT_PADDING,
            LACE_CF1_FILTER_GAIN_A,
            LACE_CF1_FILTER_GAIN_B,
            LACE_CF1_LOG_GAIN_LIMIT,
            &lace.window,
            &mut [f32::NAN; FILTER_SCRATCH_SIZE],
            arch,
        );
        all_out.extend_from_slice(&x);
    }
    all_out
}

/// Run Rust adashape with same PRNG inputs as C harness.
fn rust_adashape(nolace: &NoLace, num_frames: usize, seed: u32) -> Vec<f32> {
    let arch = select_arch();
    let mut state = AdaShapeState::default();
    let mut prng = Prng::new(seed);
    let frame_size = NOLACE_TDSHAPE1_FRAME_SIZE;
    let feature_dim = NOLACE_TDSHAPE1_FEATURE_DIM;
    let mut all_out = Vec::with_capacity(num_frames * frame_size);

    for _ in 0..num_frames {
        let features: Vec<f32> = (0..feature_dim).map(|_| prng.next_float() * 0.1).collect();
        let mut x: Vec<f32> = (0..frame_size).map(|_| prng.next_float() * 0.5).collect();

        state.process_frame(
            &mut x,
            &features,
            &nolace.layers.tdshape1_alpha1_f,
            &nolace.layers.tdshape1_alpha1_t,
            &nolace.layers.tdshape1_alpha2,
            feature_dim,
            frame_size,
            NOLACE_TDSHAPE1_AVG_POOL_K,
            1,
            &mut [f32::NAN; FILTER_SCRATCH_SIZE],
            arch,
        );
        all_out.extend_from_slice(&x);
    }
    all_out
}

fn compare_outputs(name: &str, rust: &[f32], c: &[f32]) {
    assert_eq!(
        rust.len(),
        c.len(),
        "{name}: output length mismatch: rust={} c={}",
        rust.len(),
        c.len()
    );

    for (i, (&r, &c_val)) in rust.iter().zip(c.iter()).enumerate() {
        assert_eq!(
            r.to_bits(),
            c_val.to_bits(),
            "{name}: MISMATCH at sample {i}: rust={r} (0x{:08x}) c={c_val} (0x{:08x})",
            r.to_bits(),
            c_val.to_bits(),
        );
    }
}

const NUM_FRAMES: usize = 5;
const SEED: u32 = 12345;

#[test]
fn test_adaconv_lace_af1() {
    let arrays = builtin_weights();
    let lace = Lace::from_weights(&arrays).expect("LACE init failed");
    let frame_size = LACE_FRAME_SIZE;
    let out_channels = LACE_AF1_OUT_CHANNELS;
    let out_size = NUM_FRAMES * frame_size * out_channels;

    let c_out = c_adaconv(0, NUM_FRAMES as i32, SEED, out_size);
    let rust_out = rust_adaconv(Some(&lace), None, 0, NUM_FRAMES, SEED);
    compare_outputs("lace_af1", &rust_out, &c_out);
}

#[test]
fn test_adaconv_nolace_af1() {
    let arrays = builtin_weights();
    let nolace = NoLace::from_weights(&arrays).expect("NoLACE init failed");
    let out_size = NUM_FRAMES * NOLACE_FRAME_SIZE * NOLACE_AF1_OUT_CHANNELS;

    let c_out = c_adaconv(1, NUM_FRAMES as i32, SEED, out_size);
    let rust_out = rust_adaconv(None, Some(&nolace), 1, NUM_FRAMES, SEED);
    compare_outputs("nolace_af1", &rust_out, &c_out);
}

#[test]
fn test_adaconv_nolace_af2() {
    let arrays = builtin_weights();
    let nolace = NoLace::from_weights(&arrays).expect("NoLACE init failed");
    let out_size = NUM_FRAMES * NOLACE_FRAME_SIZE * NOLACE_AF2_OUT_CHANNELS;

    let c_out = c_adaconv(2, NUM_FRAMES as i32, SEED, out_size);
    let rust_out = rust_adaconv(None, Some(&nolace), 2, NUM_FRAMES, SEED);
    compare_outputs("nolace_af2", &rust_out, &c_out);
}

#[test]
fn test_adaconv_nolace_af4() {
    let arrays = builtin_weights();
    let nolace = NoLace::from_weights(&arrays).expect("NoLACE init failed");
    let out_size = NUM_FRAMES * NOLACE_FRAME_SIZE * NOLACE_AF4_OUT_CHANNELS;

    let c_out = c_adaconv(3, NUM_FRAMES as i32, SEED, out_size);
    let rust_out = rust_adaconv(None, Some(&nolace), 3, NUM_FRAMES, SEED);
    compare_outputs("nolace_af4", &rust_out, &c_out);
}

/// Compares one frame of the adaptive convolution with C at every tier.
fn compare_adaconv_kernel(name: &str, kernel: &[f32], x_in: &[f32; 80]) {
    use opurs::internals::LinearLayer;

    let layer = |bias: &[f32]| LinearLayer {
        bias: bias.to_vec(),
        nb_inputs: 1,
        nb_outputs: bias.len(),
        ..Default::default()
    };
    for (arch, c_arch, tier) in detected_tiers() {
        let mut c_out = [0.0f32; 80];
        // SAFETY: C reads `kernel.len()` and 80 floats and writes 80, the lengths of the three
        // slices, and `detected_tiers` only returns a `c_arch` this CPU supports.
        unsafe {
            libopus_sys::osce_test_adaconv_kernel(
                c_out.as_mut_ptr(),
                kernel.as_ptr(),
                kernel.len() as i32,
                x_in.as_ptr(),
                80,
                c_arch,
            );
        }

        let mut rust_out = [0.0f32; 80];
        AdaConvState::default().process_frame(
            &mut rust_out,
            x_in,
            &[0.0],
            &layer(kernel),
            &layer(&[0.0]),
            1,
            80,
            40,
            1,
            1,
            kernel.len(),
            kernel.len() - 1,
            1.0,
            0.0,
            1.0,
            &[0.0; 40],
            &mut [f32::NAN; FILTER_SCRATCH_SIZE],
            arch,
        );
        compare_outputs(&format!("{name}, {tier}"), &rust_out, &c_out);
    }
}

#[test]
fn adaconv_scales_small_kernels_like_c() {
    let mut prng = Prng::new(SEED);
    let x_in: [f32; 80] = array::from_fn(|_| prng.next_float());
    for step in 0..400 {
        let amplitude = 1e-8 * 1.01f32.powi(step);
        let kernel: [f32; 16] = array::from_fn(|_| prng.next_float() * amplitude);
        compare_adaconv_kernel(&format!("amplitude {amplitude}"), &kernel, &x_in);
    }
}

#[test]
fn adaconv_matches_c_for_every_kernel_length() {
    let mut prng = Prng::new(SEED);
    // The smallest amplitude makes products that round to negative zero.
    for amplitude in [1.0, 1e-20, 1e-38, 1e-44] {
        for zeros in [1, 2, 80] {
            let mut x_in: [f32; 80] = array::from_fn(|_| prng.next_float() * amplitude);
            x_in.iter_mut().step_by(zeros).for_each(|x| *x = -0.0);
            for len in [16, 32] {
                let kernel: Vec<f32> = (0..len).map(|_| prng.next_float()).collect();
                let label = format!("length {len}, amplitude {amplitude}, zeros {zeros}");
                compare_adaconv_kernel(&label, &kernel, &x_in);
            }
        }
    }
}

#[test]
fn test_adacomb_lace_cf1() {
    let arrays = builtin_weights();
    let lace = Lace::from_weights(&arrays).expect("LACE init failed");
    let out_size = NUM_FRAMES * LACE_FRAME_SIZE;

    let c_out = c_adacomb(0, NUM_FRAMES as i32, SEED, out_size);
    let rust_out = rust_adacomb(&lace, NUM_FRAMES, SEED);
    compare_outputs("lace_cf1", &rust_out, &c_out);
}

#[test]
fn test_adashape_nolace_tdshape1() {
    let arrays = builtin_weights();
    let nolace = NoLace::from_weights(&arrays).expect("NoLACE init failed");
    let frame_size = NOLACE_TDSHAPE1_FRAME_SIZE;

    // Test 1 frame first
    let c_out_1 = c_adashape(1, SEED, frame_size);
    let rust_out_1 = rust_adashape(&nolace, 1, SEED);
    compare_outputs("nolace_tdshape1_1frame", &rust_out_1, &c_out_1);

    // Then test all frames
    let out_size = NUM_FRAMES * frame_size;
    let c_out = c_adashape(NUM_FRAMES as i32, SEED, out_size);
    let rust_out = rust_adashape(&nolace, NUM_FRAMES, SEED);
    compare_outputs("nolace_tdshape1", &rust_out, &c_out);
}

/// Test compute_linear in isolation on the LACE af1_kernel layer.
#[test]
fn test_compute_linear_lace_af1_kernel() {
    let arch = select_arch();
    let arrays = builtin_weights();
    let lace = Lace::from_weights(&arrays).expect("LACE init failed");

    // Get C reference
    let mut c_out = vec![0.0f32; 512];
    let nb_inputs =
        // SAFETY: C writes one float per output of the layer, 16 in all, and `c_out` holds 512.
        unsafe { libopus_sys::osce_test_compute_linear(c_out.as_mut_ptr(), SEED) } as usize;
    let nb_outputs = lace.layers.af1_kernel.nb_outputs;
    c_out.truncate(nb_outputs);

    // Generate same PRNG inputs
    let mut prng = Prng::new(SEED);
    let input: Vec<f32> = (0..nb_inputs).map(|_| prng.next_float() * 0.1).collect();

    // Run `LinearLayer::compute`
    let mut rust_out = vec![0.0f32; nb_outputs];
    lace.layers.af1_kernel.compute(&mut rust_out, &input, arch);

    compare_outputs("compute_linear_lace_af1_kernel", &rust_out, &c_out);
}

/// Test compute_generic_dense with a tanh on LACE af1_gain layer.
#[test]
fn test_dense_tanh_lace_af1_gain() {
    let arch = select_arch();
    let arrays = builtin_weights();
    let lace = Lace::from_weights(&arrays).expect("LACE init failed");

    let mut c_out = vec![0.0f32; 512];
    // SAFETY: C writes one float per output of the layer, 1 in all, and `c_out` holds 512.
    let nb_inputs = unsafe { libopus_sys::osce_test_dense_tanh(c_out.as_mut_ptr(), SEED) } as usize;
    let nb_outputs = lace.layers.af1_gain.nb_outputs;
    c_out.truncate(nb_outputs);

    let mut prng = Prng::new(SEED);
    let input: Vec<f32> = (0..nb_inputs).map(|_| prng.next_float() * 0.1).collect();

    let mut rust_out = vec![0.0f32; nb_outputs];
    lace.layers
        .af1_gain
        .compute_dense(&mut rust_out, &input, Activation::Tanh, arch);

    compare_outputs("dense_tanh_lace_af1_gain", &rust_out, &c_out);
}

/// Test pitch_xcorr in isolation to check for NEON bit-exactness.
/// Uses same PRNG-generated kernel and signal data, len=16 (ADACONV_MAX_KERNEL_SIZE).
#[test]
fn test_celt_pitch_xcorr_neon() {
    use opurs::internals::pitch_xcorr;

    let max_pitch = 40; // typical overlap_size
    let len = ADACONV_MAX_KERNEL_SIZE;

    // C reference
    let mut c_out = vec![0.0f32; max_pitch];
    // SAFETY: C writes `max_pitch` floats, the length of `c_out`, and 40 fits in the signal buffer
    // it builds.
    unsafe {
        libopus_sys::osce_test_celt_pitch_xcorr(c_out.as_mut_ptr(), max_pitch as i32, SEED);
    }

    // Rust: generate same PRNG inputs
    let mut prng = Prng::new(SEED);
    let kernel: Vec<f32> = (0..len).map(|_| prng.next_float() * 0.1).collect();
    let signal: Vec<f32> = (0..max_pitch + len)
        .map(|_| prng.next_float() * 0.5)
        .collect();

    let arch = select_arch();
    let mut rust_out = vec![0.0f32; max_pitch];
    pitch_xcorr(&kernel, &signal, &mut rust_out, len, arch);

    compare_outputs("celt_pitch_xcorr_neon", &rust_out, &c_out);
}

/// Test compute_linear on NoLACE tdshape1_alpha1_f layer.
/// Isolates whether the divergence in nolace_tdshape1 starts at the linear layer.
#[test]
fn test_compute_linear_nolace_tdshape() {
    let arch = select_arch();
    let arrays = builtin_weights();
    let nolace = NoLace::from_weights(&arrays).expect("NoLACE init failed");

    let layer = &nolace.layers.tdshape1_alpha1_f;
    let nb_inputs = layer.nb_inputs;
    let nb_outputs = layer.nb_outputs;

    // C reference
    let mut c_out = vec![0.0f32; 2048];
    let c_nb_inputs =
        // SAFETY: C writes one float per output of the layer, 80 in all, and `c_out` holds 2048.
        unsafe { libopus_sys::osce_test_compute_linear_nolace_tdshape(c_out.as_mut_ptr(), SEED) }
            as usize;
    assert_eq!(c_nb_inputs, nb_inputs);
    c_out.truncate(nb_outputs);

    // Rust
    let mut prng = Prng::new(SEED);
    let input: Vec<f32> = (0..nb_inputs).map(|_| prng.next_float() * 0.1).collect();
    let mut rust_out = vec![0.0f32; nb_outputs];
    layer.compute(&mut rust_out, &input, arch);

    compare_outputs("compute_linear_nolace_tdshape", &rust_out, &c_out);
}

/// Test compute_linear on NoLACE af2_kernel layer.
/// Isolates whether the divergence in nolace_af2 starts at the linear layer.
#[test]
fn test_compute_linear_nolace_af2() {
    let arch = select_arch();
    let arrays = builtin_weights();
    let nolace = NoLace::from_weights(&arrays).expect("NoLACE init failed");

    let layer = &nolace.layers.af2_kernel;
    let nb_inputs = layer.nb_inputs;
    let nb_outputs = layer.nb_outputs;

    // C reference
    let mut c_out = vec![0.0f32; 2048];
    let c_nb_inputs =
        // SAFETY: C writes one float per output of the layer, 64 in all, and `c_out` holds 2048.
        unsafe { libopus_sys::osce_test_compute_linear_nolace_af2(c_out.as_mut_ptr(), SEED) }
            as usize;
    assert_eq!(c_nb_inputs, nb_inputs);
    c_out.truncate(nb_outputs);

    // Rust
    let mut prng = Prng::new(SEED);
    let input: Vec<f32> = (0..nb_inputs).map(|_| prng.next_float() * 0.1).collect();
    let mut rust_out = vec![0.0f32; nb_outputs];
    layer.compute(&mut rust_out, &input, arch);

    compare_outputs("compute_linear_nolace_af2", &rust_out, &c_out);
}

/// Verify tanh_approx is bit-exact between Rust and C.
#[cfg(feature = "simd")]
#[test]
fn test_tanh_approx() {
    use opurs::internals::vec_tanh;

    let arch = select_arch();
    let arrays = builtin_weights();
    let lace = Lace::from_weights(&arrays).expect("LACE init failed");

    // Generate input from the gain layer's compute_linear output
    let nb_inputs = lace.layers.af1_gain.nb_inputs;
    let mut prng = Prng::new(SEED);
    let input: Vec<f32> = (0..nb_inputs).map(|_| prng.next_float() * 0.1).collect();
    let mut linear_out = vec![0.0f32; lace.layers.af1_gain.nb_outputs];
    lace.layers.af1_gain.compute(&mut linear_out, &input, arch);

    // Compare Rust vec_tanh against C tanh_approx for the computed value
    let exact_val = linear_out[0];
    let mut c_tanh = [0.0f32; 2];
    // SAFETY: C writes 2 floats, the length of `c_tanh`.
    unsafe { libopus_sys::osce_test_tanh_approx(c_tanh.as_mut_ptr(), exact_val) };
    // On 32-bit ARM, the C function above comes from a file without NEON.
    #[cfg(target_arch = "arm")]
    let arch = arch.capped(0);
    // A full vector holds the value of C's `tanh_approx`. The tail of `vec_tanh` differs on aarch64.
    let mut rust_tanh = [exact_val; 8];
    vec_tanh(&mut rust_tanh, arch);
    let rust_tanh = rust_tanh[0];

    assert_eq!(
        rust_tanh.to_bits(),
        c_tanh[0].to_bits(),
        "tanh_approx mismatch: rust={rust_tanh} (0x{:08x}) c={} (0x{:08x})",
        rust_tanh.to_bits(),
        c_tanh[0],
        c_tanh[0].to_bits(),
    );
}

/// Test compute_linear on LACE fnet_conv2 layer (int8 weights, exercises cgemv8x4).
#[test]
fn test_compute_linear_int8_lace_fnet_conv2() {
    let arch = select_arch();
    let arrays = builtin_weights();
    let lace = Lace::from_weights(&arrays).expect("LACE init failed");

    let mut c_out = vec![0.0f32; 512];
    let nb_inputs =
        // SAFETY: C writes one float per output of the layer, 128 in all, and `c_out` holds 512.
        unsafe { libopus_sys::osce_test_compute_linear_int8(c_out.as_mut_ptr(), SEED) } as usize;
    let nb_outputs = lace.layers.fnet_conv2.nb_outputs;
    c_out.truncate(nb_outputs);

    let mut prng = Prng::new(SEED);
    let input: Vec<f32> = (0..nb_inputs).map(|_| prng.next_float() * 0.1).collect();

    let mut rust_out = vec![0.0f32; nb_outputs];
    lace.layers.fnet_conv2.compute(&mut rust_out, &input, arch);

    compare_outputs("compute_linear_int8_lace_fnet_conv2", &rust_out, &c_out);
}

/// Verify compute_linear int8 path respects forced arch tiers like upstream RTCD.
#[test]
fn test_compute_linear_int8_arch_tiers_match_c() {
    let arrays = builtin_weights();
    let lace = Lace::from_weights(&arrays).expect("LACE init failed");
    let layer = &lace.layers.fnet_conv2;
    let nb_inputs = layer.nb_inputs;
    let nb_outputs = layer.nb_outputs;

    let mut prng = Prng::new(SEED);
    let input: Vec<f32> = (0..nb_inputs).map(|_| prng.next_float() * 0.1).collect();

    for (arch, c_arch, name) in detected_tiers() {
        let mut c_out = vec![0.0f32; nb_outputs];
        // SAFETY: C writes one float per output of the layer, the length of `c_out`, and
        // `detected_tiers` only returns a `c_arch` this CPU supports.
        let c_nb_inputs = unsafe {
            libopus_sys::osce_test_compute_linear_int8_arch(c_out.as_mut_ptr(), SEED, c_arch)
        } as usize;
        assert_eq!(c_nb_inputs, nb_inputs);

        let mut rust_out = vec![0.0f32; nb_outputs];
        layer.compute(&mut rust_out, &input, arch);

        let label = format!("compute_linear_int8_arch_tier_{name}");
        compare_outputs(&label, &rust_out, &c_out);
    }
}

/// Returns each arch tier this CPU supports, with its C arch level and a label.
fn detected_tiers() -> Vec<(Arch, i32, &'static str)> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let levels = [
        (0, "scalar"),
        (1, "sse"),
        (2, "sse2"),
        (3, "sse4_1"),
        (4, "avx2"),
    ];
    #[cfg(target_arch = "aarch64")]
    let levels = [(0, "scalar"), (3, "neon"), (4, "dotprod")];
    #[cfg(target_arch = "arm")]
    let levels = [(0, "scalar"), (3, "neon")];
    #[cfg(not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "arm"
    )))]
    let levels = [(0, "scalar")];
    let detected = select_arch();
    levels
        .into_iter()
        .filter_map(|(level, name)| {
            let arch = detected.capped(level);
            (arch.level() == level).then_some((arch, level, name))
        })
        .collect()
}

#[test]
fn output_conversion_matches_c_for_ties_and_special_values() {
    use opurs::internals::osce_float2int16;

    let quarter_steps = (-4 * 33_000..=4 * 33_000).map(|i| i as f32 / 4.0 / 32768.0);
    let special = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        -0.0,
        65_536.0,
        -65_536.0,
    ];
    let input: Vec<f32> = quarter_steps.chain(special).collect();
    let mut c_out = vec![1i16; input.len()];
    // SAFETY: C reads `input.len()` floats of `input` and writes as many values of `c_out`, which
    // has the same length.
    unsafe {
        libopus_sys::osce_test_float2int16(c_out.as_mut_ptr(), input.as_ptr(), input.len() as i32);
    };
    let mut rust_out = vec![1i16; input.len()];
    osce_float2int16(&input, &mut rust_out);
    for ((x, rust), c) in input.iter().zip(&rust_out).zip(&c_out) {
        assert_eq!(rust, c, "input {x}");
    }
}

#[test]
fn test_compute_activation_softmax_tiers_match_c() {
    use opurs::internals::{Activation, compute_activation};

    let n = 23usize;
    let mut prng = Prng::new(SEED);
    let input: Vec<f32> = (0..n).map(|_| prng.next_float() * 8.0).collect();

    for (arch, c_arch, name) in detected_tiers() {
        let mut c_out = vec![0.0f32; n];
        // SAFETY: C reads n floats of `input` and writes n floats of `c_out`, and both hold n.
        unsafe {
            libopus_sys::osce_test_compute_activation_input_arch(
                c_out.as_mut_ptr(),
                input.as_ptr(),
                n as i32,
                Activation::Softmax as i32,
                c_arch,
            );
        };

        let mut rust_out = input.clone();
        compute_activation(&mut rust_out, Activation::Softmax, arch);

        let label = format!("compute_activation_softmax_tier_{name}");
        compare_outputs(&label, &rust_out, &c_out);
    }
}

/// Verify compute_activation EXP path respects forced arch tiers like upstream RTCD.
#[test]
fn test_compute_activation_exp_arch_tiers_match_c() {
    use opurs::internals::{Activation, compute_activation};

    let n = 23usize;
    let mut prng = Prng::new(SEED);
    let input: Vec<f32> = (0..n).map(|_| prng.next_float() * 8.0).collect();

    for (arch, c_arch, name) in detected_tiers() {
        let mut c_out = vec![0.0f32; n];
        // SAFETY: C writes 23 floats, the length of `c_out`, and `detected_tiers` only returns a
        // `c_arch` this CPU supports.
        let c_n = unsafe {
            libopus_sys::osce_test_compute_activation_exp_arch(c_out.as_mut_ptr(), SEED, c_arch)
        } as usize;
        assert_eq!(c_n, n);

        let mut rust_out = input.clone();
        compute_activation(&mut rust_out, Activation::Exp, arch);

        let label = format!("compute_activation_exp_arch_tier_{name}");
        compare_outputs(&label, &rust_out, &c_out);
    }
}

#[test]
fn test_compute_linear_int8_pair_overflow_tiers_match_c() {
    use opurs::internals::{LinearLayer, SparseIndex};

    const ROWS: usize = 16;
    const COLS: usize = 20;
    // The first two rows of each 8-row block meet inputs quantized to 254 in each block's first
    // byte pair. SSSE3 saturates these pair sums to 16 bits, and SSE2 keeps them exact.
    let mut prng = Prng::new(SEED);
    // C's AVX2 and NEON kernels read the inputs in blocks of 8.
    let input: Vec<f32> = (0..COLS.next_multiple_of(8))
        .map(|j| {
            if j % 4 < 2 {
                1.0
            } else {
                prng.next_float() * 1.2
            }
        })
        .collect();
    let weights: Vec<i8> = (0..ROWS * COLS)
        .map(|i| match (i / 4) % 8 {
            0 => 127,
            1 => -128,
            _ => (prng.next_float() * 127.0) as i8,
        })
        .collect();
    let scale: Vec<f32> = (0..ROWS).map(|i| 0.001 * (i + 1) as f32).collect();
    let idx = vec![3, 0, 8, 16, 5, 0, 4, 8, 12, 16];
    let dense = LinearLayer {
        weights: weights.as_slice().into(),
        scale: scale.clone(),
        nb_inputs: COLS,
        nb_outputs: ROWS,
        ..Default::default()
    };
    let sparse = LinearLayer {
        weights: weights[..32 * 8].into(),
        weights_idx: SparseIndex::new(idx.clone(), ROWS, COLS).expect("valid index"),
        ..dense.clone()
    };

    let mut c_outputs = Vec::new();
    for (arch, c_arch, name) in detected_tiers() {
        for (kind, layer, c_idx) in [
            ("dense", &dense, ptr::null()),
            ("sparse", &sparse, idx.as_ptr()),
        ] {
            let mut c_out = vec![0.0f32; ROWS];
            // SAFETY: C reads 32 weights per block of the layer, ROWS scales, the inputs up to the
            // next multiple of 8 and `idx`, and writes ROWS outputs. The vectors hold all of them.
            unsafe {
                libopus_sys::osce_test_compute_linear_int8_layer(
                    c_out.as_mut_ptr(),
                    layer.weights.as_ptr(),
                    c_idx,
                    scale.as_ptr(),
                    COLS as i32,
                    ROWS as i32,
                    input.as_ptr(),
                    c_arch,
                );
            };

            let mut rust_out = vec![0.0f32; ROWS];
            layer.compute(&mut rust_out, &input[..COLS], arch);

            let label = format!("compute_linear_int8_{kind}_pair_overflow_tier_{name}");
            compare_outputs(&label, &rust_out, &c_out);
            c_outputs.push((c_arch, kind, c_out));
        }
    }

    for kind in ["dense", "sparse"] {
        let at = |level| {
            c_outputs
                .iter()
                .find(|(c_arch, k, _)| *c_arch == level && *k == kind)
                .map(|(_, _, out)| out)
        };
        if let (Some(sse2), Some(sse4_1)) = (at(2), at(3)) {
            // C also saturates at the SSE2 tier where the whole build has SSE4.1, as on x86_64 Macs.
            assert_eq!(
                sse2 == sse4_1,
                cfg!(target_feature = "sse4.1"),
                "{kind}: the input must reach the saturation"
            );
        }
    }
}

#[test]
fn quantized_inputs_round_like_c_at_every_tier() {
    use opurs::internals::{LinearLayer, SparseIndex};

    const ROWS: usize = 8;
    const COLS: usize = 12;
    // The kernels multiply an input by 127 and round it. These are all ties and integers, and
    // values close to them on both sides.
    let mut values: Vec<f32> = (-254..=254)
        .flat_map(|i| {
            let x = i as f32 / 254.0;
            let step = 1.0 / (127.0 * 256.0);
            [
                x,
                x.next_up(),
                x.next_down(),
                x - step,
                x + step,
                x - step / 2.0,
            ]
        })
        .collect();
    // These do not fit into 8 bits, and those from 2^31 / 127 on not into 32 bits either.
    let i32_limit = 2_147_483_648.0f32 / 127.0;
    for x in [
        127.5 / 127.0,
        128.0 / 127.0,
        2.0,
        32768.5 / 127.0,
        1.0e6,
        i32_limit.next_down(),
        i32_limit,
        1.0e10,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ] {
        values.extend([x, 0.25, -x, -0.5].map(|x| [x; 3]).concat());
    }
    let mut prng = Prng::new(SEED);
    let weights: Vec<i8> = (0..ROWS * COLS)
        .map(|_| (prng.next_float() * 127.0) as i8)
        .collect();
    let scale = vec![1.0; ROWS];
    let idx = vec![3, 0, 4, 8];
    let dense = LinearLayer {
        weights: weights.as_slice().into(),
        scale: scale.clone(),
        nb_inputs: COLS,
        nb_outputs: ROWS,
        ..Default::default()
    };
    let sparse = LinearLayer {
        weights_idx: SparseIndex::new(idx.clone(), ROWS, COLS).expect("valid index"),
        ..dense.clone()
    };

    for (arch, c_arch, name) in detected_tiers() {
        // For a positive input beyond 32 bits, the scalar code of C for 32-bit ARM stores -1, not 0.
        let is_scalar_arm = cfg!(target_arch = "arm") && c_arch == 0;
        let is_comparable = |x: &f32| !(is_scalar_arm && 127.0 * x >= 2_147_483_648.0);
        // C's AVX2 and NEON kernels read the inputs in blocks of 8.
        let inputs = values.windows(COLS.next_multiple_of(8));
        for input in inputs.filter(|input| input.iter().all(is_comparable)) {
            for (layer, c_idx) in [(&dense, ptr::null()), (&sparse, idx.as_ptr())] {
                let mut c_out = [0.0f32; ROWS];
                // SAFETY: C reads the 32 weights of each of the 3 blocks, ROWS scales, the inputs
                // up to the next multiple of 8 and `idx`, and writes ROWS outputs. The arrays hold
                // all of them.
                unsafe {
                    libopus_sys::osce_test_compute_linear_int8_layer(
                        c_out.as_mut_ptr(),
                        weights.as_ptr(),
                        c_idx,
                        scale.as_ptr(),
                        COLS as i32,
                        ROWS as i32,
                        input.as_ptr(),
                        c_arch,
                    );
                };
                let mut rust_out = [0.0f32; ROWS];
                layer.compute(&mut rust_out, &input[..COLS], arch);
                compare_outputs(&format!("{input:?}, tier {name}"), &rust_out, &c_out);
            }
        }
    }
}

#[test]
fn activations_match_c_for_numbers_of_every_size_and_nan_at_every_tier() {
    use opurs::internals::compute_activation;

    // Steps through all exponents, from those of subnormal numbers to those of NaN.
    let input: Vec<f32> = (0..=f32::NAN.to_bits())
        .step_by(19_997)
        .chain([f32::MAX, f32::INFINITY, f32::NAN].map(f32::to_bits))
        .flat_map(|bits| [f32::from_bits(bits), -f32::from_bits(bits)])
        .collect();
    for activation in [
        Activation::Linear,
        Activation::Sigmoid,
        Activation::Tanh,
        Activation::Relu,
        Activation::Swish,
        Activation::Exp,
    ] {
        for (arch, c_arch, name) in detected_tiers() {
            // Each length puts other values into the scalar tail.
            for input in input.chunks(37).chain(input.chunks(8)) {
                let mut c_out = vec![0.0f32; input.len()];
                // SAFETY: C reads `input.len()` floats of `input` and writes as many floats of
                // `c_out`, which has the same length.
                unsafe {
                    libopus_sys::osce_test_compute_activation_input_arch(
                        c_out.as_mut_ptr(),
                        input.as_ptr(),
                        input.len() as i32,
                        activation as i32,
                        c_arch,
                    );
                };
                let mut rust_out = input.to_vec();
                compute_activation(&mut rust_out, activation, arch);
                if cfg!(target_arch = "arm") {
                    // The bits of a NaN can differ from those in C here.
                    let outputs = rust_out.iter_mut().chain(&mut c_out);
                    outputs.filter(|x| x.is_nan()).for_each(|x| *x = f32::NAN);
                }
                compare_outputs(&format!("{activation:?}, tier {name}"), &rust_out, &c_out);
            }
        }
    }
}

#[test]
fn test_compute_activation_edge_inputs_tiers_match_c() {
    use std::f32::consts::LN_2;

    use opurs::internals::{Activation, compute_activation};

    // C's SSE exponential computes floor(x) by rounding `x - 0.5`. A true floor differs from it
    // where `x` is a tiny negative value or an odd integer. Multiples of ln 2 make odd integers.
    let mut input = vec![
        -1e-10,
        -1e-30,
        -0.0,
        0.0,
        LN_2,
        3.0 * LN_2,
        -LN_2,
        -3.0 * LN_2,
        60.0,
        -60.0,
    ];
    let mut prng = Prng::new(SEED);
    input.extend((0..13).map(|_| prng.next_float() * 8.0));
    let n = input.len();

    for activation in [
        Activation::Sigmoid,
        Activation::Tanh,
        Activation::Swish,
        Activation::Exp,
    ] {
        for (arch, c_arch, name) in detected_tiers() {
            let mut c_out = vec![0.0f32; n];
            // SAFETY: C reads n floats of `input` and writes n floats of `c_out`, and both hold n.
            unsafe {
                libopus_sys::osce_test_compute_activation_input_arch(
                    c_out.as_mut_ptr(),
                    input.as_ptr(),
                    n as i32,
                    activation as i32,
                    c_arch,
                );
            };

            let mut rust_out = input.clone();
            compute_activation(&mut rust_out, activation, arch);

            let label = format!("compute_activation_{activation:?}_edge_inputs_tier_{name}");
            compare_outputs(&label, &rust_out, &c_out);
        }
    }
}

#[test]
fn test_compute_activation_exp_beyond_its_limits_tiers_match_c() {
    use std::f32::consts::LOG2_E;

    use opurs::internals::compute_activation;

    // The x86 kernels limit the base 2 exponent to 50, and the NEON kernel limits the input to 88.
    let mut values: Vec<f32> = (-200..=200).map(|x| x as f32).collect();
    for limit in [50.0 / LOG2_E, 88.0f32] {
        for x in [limit.next_down(), limit, limit.next_up()] {
            values.extend([x, -x]);
        }
    }
    values.extend([f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);

    for (arch, c_arch, name) in detected_tiers() {
        for &x in &values {
            // Fills a vector of every width and leaves a tail.
            let input = [x; 13];
            let mut c_out = [0.0f32; 13];
            // SAFETY: C reads 13 floats of `input` and writes 13 floats of `c_out`, and both hold
            // 13.
            unsafe {
                libopus_sys::osce_test_compute_activation_input_arch(
                    c_out.as_mut_ptr(),
                    input.as_ptr(),
                    13,
                    Activation::Exp as i32,
                    c_arch,
                );
            };
            let mut rust_out = input;
            compute_activation(&mut rust_out, Activation::Exp, arch);
            compare_outputs(&format!("exp of {x}, tier {name}"), &rust_out, &c_out);
        }
    }
}

/// Test compute_generic_gru on LACE fnet GRU (int8 weights, 2 steps).
#[test]
fn test_gru_lace_fnet() {
    use opurs::internals::{LACE_COND_DIM, compute_gru};

    let arch = select_arch();
    let arrays = builtin_weights();
    let lace = Lace::from_weights(&arrays).expect("LACE init failed");

    let mut c_out = vec![0.0f32; 2 * LACE_COND_DIM];
    // SAFETY: C writes the 128 state values after each of 2 steps, which is the length of `c_out`.
    unsafe { libopus_sys::osce_test_gru_lace_fnet(c_out.as_mut_ptr(), SEED) };

    let mut prng = Prng::new(SEED);
    let mut state = vec![0.0f32; LACE_COND_DIM];

    // Step 1
    let input1: Vec<f32> = (0..LACE_COND_DIM)
        .map(|_| prng.next_float() * 0.1)
        .collect();
    compute_gru(
        &lace.layers.fnet_gru_input,
        &lace.layers.fnet_gru_recurrent,
        &mut state,
        &input1,
        arch,
    );
    compare_outputs("gru_lace_fnet_step1", &state, &c_out[..LACE_COND_DIM]);

    // Step 2
    let input2: Vec<f32> = (0..LACE_COND_DIM)
        .map(|_| prng.next_float() * 0.1)
        .collect();
    compute_gru(
        &lace.layers.fnet_gru_input,
        &lace.layers.fnet_gru_recurrent,
        &mut state,
        &input2,
        arch,
    );
    compare_outputs("gru_lace_fnet_step2", &state, &c_out[LACE_COND_DIM..]);
}

/// Test compute_generic_dense with a tanh on LACE fnet_tconv (int8 weights, 128->512).
#[test]
fn test_dense_tanh_lace_tconv() {
    use opurs::internals::Activation;

    let arch = select_arch();
    let arrays = builtin_weights();
    let lace = Lace::from_weights(&arrays).expect("LACE init failed");

    let mut c_out = vec![0.0f32; 512];
    let nb_inputs =
        // SAFETY: C writes one float per output of the layer, 512 in all, and `c_out` holds 512.
        unsafe { libopus_sys::osce_test_dense_tanh_lace_tconv(c_out.as_mut_ptr(), SEED) } as usize;
    let nb_outputs = lace.layers.fnet_tconv.nb_outputs;
    c_out.truncate(nb_outputs);

    let mut prng = Prng::new(SEED);
    let input: Vec<f32> = (0..nb_inputs).map(|_| prng.next_float() * 0.1).collect();

    let mut rust_out = vec![0.0f32; nb_outputs];
    lace.layers
        .fnet_tconv
        .compute_dense(&mut rust_out, &input, Activation::Tanh, arch);

    compare_outputs("dense_tanh_lace_tconv", &rust_out, &c_out);
}

/// Test compute_conv2d on 3x3 setups at every arch tier against upstream C.
#[cfg(feature = "deep-plc")]
#[test]
fn test_compute_conv2d_3x3_arch_tiers_match_c() {
    for (arch, c_arch, name) in detected_tiers() {
        // One input does not show every change in the order of the sums.
        for seed in SEED..SEED + 100 {
            assert_conv2d_3x3_matches_c(seed, arch, c_arch, name);
        }
    }
}

#[cfg(feature = "deep-plc")]
fn assert_conv2d_3x3_matches_c(seed: u32, arch: Arch, c_arch: i32, tier: &str) {
    use opurs::internals::{Activation, Conv2dLayer};

    const IN_CHANNELS: usize = 3;
    const OUT_CHANNELS: usize = 2;
    const KTIME: usize = 3;
    const KHEIGHT: usize = 3;
    const HEIGHT: usize = 17;
    const HSTRIDE: usize = 17;

    let time_stride = IN_CHANNELS * (HEIGHT + KHEIGHT - 1);
    let hist_size = (KTIME - 1) * time_stride;
    let w_size = OUT_CHANNELS * IN_CHANNELS * KTIME * KHEIGHT;

    let mut prng = Prng::new(seed);
    let weights: Vec<f32> = (0..w_size).map(|_| prng.next_float() * 0.25).collect();
    let bias: Vec<f32> = (0..OUT_CHANNELS).map(|_| prng.next_float() * 0.1).collect();
    let mem_init: Vec<f32> = (0..hist_size).map(|_| prng.next_float() * 0.05).collect();
    let input: Vec<f32> = (0..time_stride).map(|_| prng.next_float() * 0.5).collect();

    let conv = Conv2dLayer {
        bias,
        float_weights: weights,
        in_channels: IN_CHANNELS,
        out_channels: OUT_CHANNELS,
    };

    let mut rust_mem = mem_init;
    let mut rust_out = vec![0.0f32; OUT_CHANNELS * HSTRIDE];
    let mut in_buf = vec![0.0f32; KTIME * time_stride];
    conv.compute(
        &mut rust_out,
        &mut rust_mem,
        &input,
        HEIGHT,
        HSTRIDE,
        Activation::Tanh,
        &mut in_buf,
        arch,
    );

    let mut c_out = vec![0.0f32; OUT_CHANNELS * HSTRIDE];
    // SAFETY: C writes 17 floats for each of 2 output channels, which is the length of `c_out`, and
    // `detected_tiers` only returns a `c_arch` this CPU supports.
    let c_len =
        unsafe { libopus_sys::osce_test_compute_conv2d_3x3(c_out.as_mut_ptr(), seed, c_arch) }
            as usize;
    c_out.truncate(c_len);

    compare_outputs(
        &format!("compute_conv2d_3x3 at {tier}, seed {seed}"),
        &rust_out,
        &c_out,
    );
}

/// Step-by-step bit-exact comparison of adacomb intermediates between Rust and C.
#[test]
fn test_adacomb_intermediates() {
    use opurs::internals::{Activation, pitch_xcorr};

    let arch = select_arch();
    let arrays = builtin_weights();
    let lace = Lace::from_weights(&arrays).expect("LACE init failed");

    // C intermediates layout (452 floats):
    //   [0..15]=kernel, [16]=gain, [17]=global_gain, [18]=gain_exp, [19]=ggain_exp,
    //   [20..35]=scaled_kernel, [36..115]=xcorr(80), [116..155]=window(40),
    //   [156..235]=x_in(80), [236..315]=overlap_add(80), [316..395]=full_output(80),
    //   [396]=pitch_lag, [397]=last_global_gain
    let mut c_buf = vec![0.0f32; 512];
    // SAFETY: C writes the first 398 floats at most, and `c_buf` holds 512.
    unsafe { libopus_sys::osce_test_adacomb_intermediates(c_buf.as_mut_ptr(), SEED) };

    let frame_size = LACE_FRAME_SIZE; // 80
    let overlap_size = LACE_OVERLAP_SIZE; // 40
    let kernel_size = LACE_CF1_KERNEL_SIZE; // 16
    let feature_dim = LACE_COND_DIM; // 128

    // Generate PRNG inputs matching C
    let mut prng = Prng::new(SEED);
    let features: Vec<f32> = (0..feature_dim).map(|_| prng.next_float() * 0.1).collect();
    let x_in: Vec<f32> = (0..frame_size).map(|_| prng.next_float() * 0.5).collect();
    let pitch_lag = {
        let v = prng.next_float() * 32768.0 + 32768.0;
        kernel_size + v as usize % (250 - kernel_size)
    };

    let mut diffs = Vec::new();

    // Verify pitch_lag matches
    let c_pitch_lag = c_buf[396] as usize;
    if pitch_lag != c_pitch_lag {
        diffs.push(format!("  pitch_lag: rust={pitch_lag} c={c_pitch_lag}"));
    }

    // Step 1: kernel
    let mut rust_kernel = vec![0.0f32; 16];
    lace.layers
        .cf1_kernel
        .compute_dense(&mut rust_kernel, &features, Activation::Linear, arch);
    for i in 0..16 {
        if rust_kernel[i] != c_buf[i] {
            diffs.push(format!(
                "  kernel[{i}]: rust=0x{:08x} c=0x{:08x}",
                rust_kernel[i].to_bits(),
                c_buf[i].to_bits()
            ));
        }
    }

    // Step 2: gain (RELU)
    let mut rust_gain = [0.0f32; 1];
    lace.layers
        .cf1_gain
        .compute_dense(&mut rust_gain, &features, Activation::Relu, arch);
    if rust_gain[0] != c_buf[16] {
        diffs.push(format!(
            "  gain: rust=0x{:08x} c=0x{:08x}",
            rust_gain[0].to_bits(),
            c_buf[16].to_bits()
        ));
    }

    // Step 3: global_gain (TANH)
    let mut rust_ggain = [0.0f32; 1];
    lace.layers
        .cf1_global_gain
        .compute_dense(&mut rust_ggain, &features, Activation::Tanh, arch);
    if rust_ggain[0] != c_buf[17] {
        diffs.push(format!(
            "  global_gain: rust=0x{:08x} c=0x{:08x}",
            rust_ggain[0].to_bits(),
            c_buf[17].to_bits()
        ));
    }

    // Step 4: transformed gains
    let gain_exp = f64::from(LACE_CF1_LOG_GAIN_LIMIT - rust_gain[0]).exp() as f32;
    let ggain_exp =
        f64::from(LACE_CF1_FILTER_GAIN_A * rust_ggain[0] + LACE_CF1_FILTER_GAIN_B).exp() as f32;
    if gain_exp != c_buf[18] {
        diffs.push(format!(
            "  gain_exp: rust=0x{:08x} c=0x{:08x}",
            gain_exp.to_bits(),
            c_buf[18].to_bits()
        ));
    }
    if ggain_exp != c_buf[19] {
        diffs.push(format!(
            "  ggain_exp: rust=0x{:08x} c=0x{:08x}",
            ggain_exp.to_bits(),
            c_buf[19].to_bits()
        ));
    }

    // Step 5: scaled kernel
    let mut scaled = rust_kernel.clone();
    scale_kernel(&mut scaled, 1, 1, kernel_size, &[gain_exp]);
    for i in 0..16 {
        if scaled[i] != c_buf[20 + i] {
            diffs.push(format!(
                "  scaled_kernel[{i}]: rust=0x{:08x} c=0x{:08x}",
                scaled[i].to_bits(),
                c_buf[20 + i].to_bits()
            ));
        }
    }

    // Step 6: window comparison
    let c_window = &c_buf[116..116 + overlap_size];
    let mut rust_window = vec![0.0f32; overlap_size];
    compute_overlap_window(&mut rust_window, overlap_size);
    for i in 0..overlap_size {
        if rust_window[i] != c_window[i] {
            diffs.push(format!(
                "  window[{i}]: rust=0x{:08x} c=0x{:08x}",
                rust_window[i].to_bits(),
                c_window[i].to_bits()
            ));
        }
    }

    // Step 7: x_in comparison
    let c_x_in = &c_buf[156..156 + frame_size];
    for i in 0..frame_size {
        if x_in[i] != c_x_in[i] {
            diffs.push(format!(
                "  x_in[{i}]: rust=0x{:08x} c=0x{:08x}",
                x_in[i].to_bits(),
                c_x_in[i].to_bits()
            ));
        }
    }

    // Step 8: xcorr comparison
    // Replicate input_buffer setup from adacomb_process_frame
    let hist_len = kernel_size + ADACOMB_MAX_LAG;
    let mut input_buffer =
        vec![0.0f32; ADACOMB_MAX_FRAME_SIZE + ADACOMB_MAX_LAG + ADACOMB_MAX_KERNEL_SIZE];
    // history is zeros for frame 0
    input_buffer[hist_len..hist_len + frame_size].copy_from_slice(&x_in);
    let p_offset = hist_len; // p_input = &input_buffer[p_offset]
    let left_padding = kernel_size - 1;

    let mut kernel_padded = [0.0f32; ADACOMB_MAX_KERNEL_SIZE];
    kernel_padded[..kernel_size].copy_from_slice(&scaled[..kernel_size]);

    let xcorr_start = p_offset - left_padding - pitch_lag;
    let arch = select_arch();
    let mut rust_xcorr = vec![0.0f32; frame_size];
    pitch_xcorr(
        &kernel_padded,
        &input_buffer[xcorr_start..],
        &mut rust_xcorr,
        ADACOMB_MAX_KERNEL_SIZE,
        arch,
    );

    let c_xcorr = &c_buf[36..36 + frame_size];
    for i in 0..frame_size {
        if rust_xcorr[i] != c_xcorr[i] {
            diffs.push(format!(
                "  xcorr[{i}]: rust={:e} (0x{:08x}) c={:e} (0x{:08x}) diff={:e}",
                rust_xcorr[i],
                rust_xcorr[i].to_bits(),
                c_xcorr[i],
                c_xcorr[i].to_bits(),
                (rust_xcorr[i] - c_xcorr[i]).abs()
            ));
        }
    }

    // Step 9: overlap-add comparison
    // Replicate the three overlap-add loops from adacomb_process_frame
    let last_global_gain = 0.0f32; // frame 0
    let mut output = rust_xcorr.clone();
    // Loop 1: crossfade (last_global_gain=0, so first term vanishes)
    for i in 0..overlap_size {
        output[i] = last_global_gain * rust_window[i] * 0.0 // output_buffer_last[i] = 0
            + ggain_exp * (1.0 - rust_window[i]) * output[i];
    }
    // Loop 2: add direct signal (overlap)
    for i in 0..overlap_size {
        output[i] += (rust_window[i] * last_global_gain + (1.0 - rust_window[i]) * ggain_exp)
            * input_buffer[p_offset + i];
    }
    // Loop 3: add direct signal (non-overlap)
    for i in overlap_size..frame_size {
        output[i] = ggain_exp * (output[i] + input_buffer[p_offset + i]);
    }

    let c_overlap = &c_buf[236..236 + frame_size];
    for i in 0..frame_size {
        if output[i] != c_overlap[i] {
            diffs.push(format!(
                "  overlap[{i}]: rust={:e} (0x{:08x}) c={:e} (0x{:08x}) diff={:e}",
                output[i],
                output[i].to_bits(),
                c_overlap[i],
                c_overlap[i].to_bits(),
                (output[i] - c_overlap[i]).abs()
            ));
        }
    }

    // Step 10: full adacomb_process_frame output cross-check
    let rust_full = rust_adacomb(&lace, 1, SEED);
    let c_full = &c_buf[316..316 + frame_size];
    for i in 0..frame_size {
        if rust_full[i] != c_full[i] {
            diffs.push(format!(
                "  full_output[{i}]: rust={:e} (0x{:08x}) c={:e} (0x{:08x}) diff={:e}",
                rust_full[i],
                rust_full[i].to_bits(),
                c_full[i],
                c_full[i].to_bits(),
                (rust_full[i] - c_full[i]).abs()
            ));
        }
    }

    assert!(
        diffs.is_empty(),
        "adacomb intermediates mismatches:\n{}",
        diffs.join("\n")
    );
}

/// Verify Rust cos/exp/ln match C libm for values used in OSCE.
#[test]
fn test_libm_comparison() {
    let c_vals = c_libm_values();

    // cos values for overlap window angles
    for (i, &c_val) in c_vals[..40].iter().enumerate() {
        let angle = PI * (i as f64 + 0.5) / 40.0;
        let rust_val = (0.5 + 0.5 * angle.cos()) as f32;
        assert_eq!(
            rust_val.to_bits(),
            c_val.to_bits(),
            "cos window[{i}]: rust=0x{:08x} c=0x{:08x}",
            rust_val.to_bits(),
            c_val.to_bits(),
        );
    }

    // exp values
    let test_exp: &[f64] = &[-0.5, -1.0, -2.0, -3.5, 0.1, 0.5, 1.0, 2.0];
    for (j, &v) in test_exp.iter().enumerate() {
        let rust_val = v.exp() as f32;
        let c_val = c_vals[40 + j];
        assert_eq!(
            rust_val.to_bits(),
            c_val.to_bits(),
            "exp({v}): rust=0x{:08x} c=0x{:08x}",
            rust_val.to_bits(),
            c_val.to_bits(),
        );
    }

    // ln values
    let test_ln: &[f64] = &[0.001, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0, 0.000015258789];
    for (j, &v) in test_ln.iter().enumerate() {
        let rust_val = v.ln() as f32;
        let c_val = c_vals[48 + j];
        assert_eq!(
            rust_val.to_bits(),
            c_val.to_bits(),
            "ln({v}): rust=0x{:08x} c=0x{:08x}",
            rust_val.to_bits(),
            c_val.to_bits(),
        );
    }
}
