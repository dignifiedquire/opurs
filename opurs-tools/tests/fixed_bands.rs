//! Compares the fixed-point PVQ and band functions of CELT with both libraries of C.
#![allow(unsafe_code, reason = "calls the C reference libraries")]

use std::{f64::consts::FRAC_PI_2, ffi::c_void, iter, ptr, slice};

use libopus_sys as _;
use opurs::internals::{
    BandRange, CustomMode, PVQ_SEARCH_SCRATCH_LEN, Rotation, Split, Spread,
    fixed::{self, E_MEANS, NORM_SHIFT, Q31ONE},
};
use proptest::{
    prelude::Rng,
    test_runner::{RngAlgorithm, TestRng},
};

/// Bins of the widest band in a frame of 20 ms.
const MAX_WIDTH: usize = 176;
const BANDS: usize = 21;
/// The most pulses that a packet has for a vector.
const MAX_PULSES: i32 = 128;
/// The norm at which the sum of squares in `renormalise_vector` nearly overflows.
const MAX_NORM: f64 = 2.828;
/// A limit for the absolute log gain of a decoded band, including its mean.
const MAX_LOG_GAIN: i32 = 36 << 24;

/// A limit for the norm of a band in the encoder.
const MAX_ENCODER_NORM: f64 = 1.5;
/// A limit for the amplitude of a band in the encoder.
const MAX_AMPLITUDE: i32 = i32::MAX / 2;

/// Declares functions of C for the libraries with both prefixes.
macro_rules! c_libraries {
    ($(fn $function:ident = $symbol:literal($($argument:ident: $type:ty),*) $(-> $result:ty)?;)*) => {
        struct Library {
            $($function: unsafe extern "C" fn($($type),*) $(-> $result)?,)*
        }

        static LIBRARIES: [Library; 2] = [
            c_libraries!(@library "fixed24_", $(fn $function = $symbol($($argument: $type),*) $(-> $result)?;)*),
            c_libraries!(@library "fixed16_", $(fn $function = $symbol($($argument: $type),*) $(-> $result)?;)*),
        ];
    };
    (@library $prefix:literal, $(fn $function:ident = $symbol:literal($($argument:ident: $type:ty),*) $(-> $result:ty)?;)*) => {{
        unsafe extern "C" {
            $(
                #[link_name = concat!($prefix, $symbol)]
                fn $function($($argument: $type),*) $(-> $result)?;
            )*
        }
        Library { $($function,)* }
    }};
}

c_libraries! {
    fn mode = "harness_mode"() -> *const c_void;
    fn e_means = "harness_e_means"() -> *const i8;
    fn inner_prod_norm = "celt_inner_prod_norm"(x: *const i32, y: *const i32, len: i32, arch: i32) -> i32;
    fn inner_prod_norm_shift = "celt_inner_prod_norm_shift"(x: *const i32, y: *const i32, len: i32, arch: i32) -> i32;
    fn exp_rotation = "exp_rotation"(x: *mut i32, len: i32, dir: i32, stride: i32, k: i32, spread: i32);
    fn normalise_residual = "harness_normalise_residual"(iy: *mut i32, x: *mut i32, n: i32, ryy: i32, gain: i32);
    fn renormalise_vector = "renormalise_vector"(x: *mut i32, n: i32, gain: i32, arch: i32);
    fn haar1 = "haar1"(x: *mut i32, n0: i32, stride: i32);
    fn stereo_merge = "harness_stereo_merge"(x: *mut i32, y: *mut i32, mid: i32, n: i32);
    fn merge_pair = "harness_merge_pair"(data: *mut u8, size: i32, merged: *mut i32, separate: *mut i32, gains: *mut i32);
    fn fill_band = "harness_fill_band"(x: *mut i32, n: i32, lowband: *mut i32, gain: i32, seed: u32) -> u32;
    fn scale_folding = "harness_scale_folding"(x: *mut i32, n: i32, lowband_out: *mut i32, gain: i32);
    fn pvq_search = "op_pvq_search_c"(x: *mut i32, iy: *mut i32, k: i32, n: i32, arch: i32) -> i16;
    fn stereo_itheta = "stereo_itheta"(x: *const i32, y: *const i32, stereo: i32, n: i32, arch: i32) -> i32;
    fn compute_channel_weights = "harness_compute_channel_weights"(ex: i32, ey: i32, w: *mut i16);
    fn weighted_product = "harness_weighted_product"(w: i16, x: *const i32, y: *const i32, n: i32) -> i32;
    fn intensity_stereo = "harness_intensity_stereo"(x: *mut i32, y: *const i32, band_e: *const i32, band: i32, n: i32);
    fn stereo_split = "harness_stereo_split"(x: *mut i32, y: *mut i32, n: i32);
    fn denormalise_bands = "denormalise_bands"(
        m: *const c_void, x: *const i32, freq: *mut i32, band_log_e: *const i32, start: i32, end: i32,
        blocks: i32, downsample: i32, silence: i32
    );
    fn anti_collapse = "anti_collapse"(
        m: *const c_void, x: *mut i32, collapse_masks: *mut u8, lm: i32, channels: i32, size: i32,
        start: i32, end: i32, log_e: *const i32, prev1log_e: *const i32, prev2log_e: *const i32,
        pulses: *const i32, seed: u32, encode: i32, arch: i32
    );
}

fn setup_rng() -> TestRng {
    TestRng::deterministic_rng(RngAlgorithm::ChaCha)
}

/// Returns a random number in the range `0..1`.
fn random(rng: &mut TestRng) -> f64 {
    f64::from(rng.next_u32()) / 2f64.powi(32)
}

/// Returns a random number in the range `-limit..=limit`.
fn random_up_to(rng: &mut TestRng, limit: i32) -> i32 {
    ((rng.next_u64() % (2 * limit as u64 + 1)) as i64 - i64::from(limit)) as i32
}

/// Returns an amplitude with a random count of bits.
fn random_amplitude(rng: &mut TestRng, limit: i32) -> i32 {
    ((rng.next_u32() >> 1).cast_signed() >> (rng.next_u32() % 31)).min(limit)
}

/// Returns a gain in Q31, often one of the limits.
fn random_gain(rng: &mut TestRng) -> i32 {
    match rng.next_u32() % 8 {
        0 => 0,
        1 | 2 => Q31ONE,
        3 => (rng.next_u32() >> 1 >> (rng.next_u32() % 31)).cast_signed(),
        _ => (rng.next_u32() >> 1).cast_signed(),
    }
}

/// Returns normalized coefficients with about this `norm`.
fn random_vector(rng: &mut TestRng, len: usize, norm: f64) -> Vec<i32> {
    let spike = rng.next_u32() as usize % len;
    let shape = rng.next_u32() % 4;
    let mut x: Vec<f64> = (0..len)
        .map(|_| match shape {
            0 => 2.0 * random(rng) - 1.0,
            1 => (2.0 * random(rng) - 1.0).powi(9),
            2 if rng.next_u32() & 1 == 0 => -1.0,
            2 => 1.0,
            _ => 0.0,
        })
        .collect();
    if shape == 3 {
        x[spike] = 1.0;
    }
    let energy: f64 = x.iter().map(|x| x * x).sum();
    let scale = norm / energy.sqrt().max(1e-9) * f64::from(1 << NORM_SHIFT);
    x.iter().map(|x| (x * scale) as i32).collect()
}

/// Returns the lengths of bands, up to [`MAX_WIDTH`].
fn lengths() -> impl Iterator<Item = usize> {
    (1..=24).chain([30, 32, 36, 44, 48, 64, 72, 88, 96, 100, 144, 175, MAX_WIDTH])
}

#[test]
fn means_match_c() {
    for library in &LIBRARIES {
        // SAFETY: the C table has the same 25 entries as the one of opurs.
        let c = unsafe { slice::from_raw_parts((library.e_means)(), E_MEANS.len()) };
        assert_eq!(E_MEANS, c);
    }
}

#[test]
fn inner_products_match_c() {
    let mut rng = setup_rng();
    for len in lengths() {
        for _ in 0..200 {
            let norm = MAX_NORM * random(&mut rng);
            let (x, y) = (
                random_vector(&mut rng, len, norm),
                random_vector(&mut rng, len, norm),
            );
            // The result of `inner_prod_norm_shift` is cut to 32 bits.
            let large: Vec<i32> = iter::repeat_with(|| random_up_to(&mut rng, 1 << 27))
                .take(len)
                .collect();
            let x14: Vec<i32> = x.iter().map(|x| x >> (NORM_SHIFT - 14)).collect();
            let y14: Vec<i32> = y.iter().map(|y| y >> (NORM_SHIFT - 14)).collect();
            let n = len as i32;
            for library in &LIBRARIES {
                // SAFETY: both arrays have `n` values, which C only reads.
                unsafe {
                    assert_eq!(
                        fixed::inner_prod_norm(&x14, &y14),
                        (library.inner_prod_norm)(x14.as_ptr(), y14.as_ptr(), n, 0)
                    );
                    for (x, y) in [(&x, &y), (&x, &x), (&large, &large), (&large, &x)] {
                        assert_eq!(
                            fixed::inner_prod_norm_shift(x, y),
                            (library.inner_prod_norm_shift)(x.as_ptr(), y.as_ptr(), n, 0)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn rotation_matches_c() {
    let spreads = [
        Spread::None,
        Spread::Light,
        Spread::Normal,
        Spread::Aggressive,
    ];
    let mut rng = setup_rng();
    for blocks in [1, 2, 4, 8, 16] {
        for len in lengths()
            .map(|width| width * blocks)
            .filter(|&len| len <= MAX_WIDTH)
        {
            for k in (1..=len as i32 / 2 + 1).step_by(1 + len / 32) {
                for spread in spreads {
                    for (rotation, dir) in [(Rotation::Forward, 1), (Rotation::Inverse, -1)] {
                        // Products take the low 16 bits, and the rounding must not overflow.
                        let large = iter::repeat_with(|| random_up_to(&mut rng, i32::MAX - 512));
                        let large = large.take(len).collect();
                        for input in [random_vector(&mut rng, len, 1.0), large] {
                            let mut rust = input.clone();
                            fixed::exp_rotation(&mut rust, rotation, blocks, k, spread);
                            for library in &LIBRARIES {
                                let mut c = input.clone();
                                // SAFETY: the array has `len` values, and `blocks` divides `len`.
                                unsafe {
                                    (library.exp_rotation)(
                                        c.as_mut_ptr(),
                                        len as i32,
                                        dir,
                                        blocks as i32,
                                        k,
                                        spread as i32,
                                    );
                                }
                                assert_eq!(rust, c, "{blocks} {len} {k} {spread:?} {rotation:?}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn residual_matches_c() {
    let mut rng = setup_rng();
    for len in lengths() {
        for k in 1..=MAX_PULSES {
            let positions = [1, 1 + rng.next_u32() as usize % len, len];
            for positions in positions {
                let mut iy = vec![0; len];
                let signs = rng.next_u64();
                for _ in 0..k {
                    let position = rng.next_u32() as usize % positions;
                    iy[position] += if signs >> (position % 64) & 1 == 0 {
                        1
                    } else {
                        -1
                    };
                }
                let ryy = iy.iter().map(|iy| iy * iy).sum();
                let gain = random_gain(&mut rng);
                let mut rust = vec![1; len];
                fixed::normalise_residual(&iy, &mut rust, ryy, gain);
                for library in &LIBRARIES {
                    let mut c = vec![2; len];
                    // SAFETY: both arrays have `len` values.
                    unsafe {
                        (library.normalise_residual)(
                            iy.as_mut_ptr(),
                            c.as_mut_ptr(),
                            len as i32,
                            ryy,
                            gain,
                        );
                    }
                    assert_eq!(rust, c, "{iy:?} {gain}");
                }
            }
        }
    }
}

#[test]
fn renormalization_matches_c() {
    let mut rng = setup_rng();
    for len in lengths() {
        for i in 0..2000 {
            let norm = match i % 4 {
                0 => 0.0,
                1 => 2f64.powf(-24.0 * random(&mut rng)),
                _ => MAX_NORM * random(&mut rng),
            };
            let input = random_vector(&mut rng, len, norm);
            let gain = random_gain(&mut rng);
            let mut rust = input.clone();
            fixed::renormalise_vector(&mut rust, gain);
            for library in &LIBRARIES {
                let mut c = input.clone();
                // SAFETY: the array has `len` values.
                unsafe { (library.renormalise_vector)(c.as_mut_ptr(), len as i32, gain, 0) };
                assert_eq!(rust, c, "{input:?} {gain}");
            }
        }
    }
}

#[test]
fn haar_transform_matches_c() {
    let mut rng = setup_rng();
    for stride in [1, 2, 3, 4, 8, 16] {
        for n in (1..=MAX_WIDTH / stride).chain([MAX_WIDTH / stride]) {
            for _ in 0..20 {
                let norm = MAX_NORM * random(&mut rng);
                let input = random_vector(&mut rng, n * stride, norm);
                let mut rust = input.clone();
                fixed::haar1(&mut rust, stride);
                for library in &LIBRARIES {
                    let mut c = input.clone();
                    // SAFETY: the array has `n * stride` values.
                    unsafe { (library.haar1)(c.as_mut_ptr(), n as i32, stride as i32) };
                    assert_eq!(rust, c, "{stride} {input:?}");
                }
            }
        }
    }
}

#[test]
fn stereo_merge_matches_c() {
    let mut rng = setup_rng();
    let mut copies = 0;
    for len in lengths() {
        for i in 0..2000 {
            let angle = match i % 8 {
                0 => 0.0,
                1 => 1.0,
                2 => 0.5,
                _ => random(&mut rng),
            };
            let (side, mid) = (angle * FRAC_PI_2).sin_cos();
            let mid = ((mid * 32767.0) as i32) << 16;
            let x = random_vector(&mut rng, len, 1.0);
            // One channel has nearly no energy, if mid and side are equal or opposite.
            let y: Vec<i32> = if i % 3 == 0 {
                let sign = if i % 2 == 0 { side } else { -side };
                x.iter().map(|&x| (f64::from(x) * sign) as i32).collect()
            } else {
                random_vector(&mut rng, len, side)
            };
            let (mut rust_x, mut rust_y) = (x.clone(), y.clone());
            fixed::stereo_merge(&mut rust_x, &mut rust_y, mid);
            copies += i32::from(rust_x == x && rust_y == x);
            for library in &LIBRARIES {
                let (mut c_x, mut c_y) = (x.clone(), y.clone());
                // SAFETY: both arrays have `len` values.
                unsafe {
                    (library.stereo_merge)(c_x.as_mut_ptr(), c_y.as_mut_ptr(), mid, len as i32);
                }
                assert_eq!((&rust_x, &rust_y), (&c_x, &c_y), "{x:?} {y:?} {mid}");
            }
        }
    }
    assert!(copies > 1000, "{copies}");
}

#[test]
fn merge_of_two_bins_matches_c() {
    let mut rng = setup_rng();
    for _ in 0..100_000 {
        let mut packet = [0; 32];
        rng.fill_bytes(&mut packet);
        for library in &LIBRARIES {
            let (mut merged, mut bins, mut gains) = ([0; 4], [0; 4], [0; 2]);
            // SAFETY: C reads the packet with its length, and writes two bins for each of two
            // channels and two gains.
            unsafe {
                (library.merge_pair)(
                    packet.as_mut_ptr(),
                    packet.len() as i32,
                    merged.as_mut_ptr(),
                    bins.as_mut_ptr(),
                    gains.as_mut_ptr(),
                );
            }
            let (x, y) = bins.split_at_mut(2);
            fixed::merge_pair(x, y, gains[0], gains[1]);
            assert_eq!(bins, merged, "{packet:?}");
        }
    }
}

#[test]
fn noise_and_folding_match_c() {
    let mut rng = setup_rng();
    for len in lengths() {
        for i in 0..1000 {
            let (gain, seed) = (random_gain(&mut rng), rng.next_u32());
            // The folding data has an RMS of up to 1 in Q20.
            let norm = (len as f64).sqrt() / 16.0 * random(&mut rng);
            let mut lowband = (i % 2 == 0).then(|| random_vector(&mut rng, len, norm));
            let mut rust = vec![0; len];
            let rust_seed = match &lowband {
                Some(lowband) => fixed::fold(&mut rust, lowband, seed),
                None => fixed::fill_noise(&mut rust, seed),
            };
            fixed::renormalise_vector(&mut rust, gain);
            for library in &LIBRARIES {
                let mut c = vec![0; len];
                let lowband = lowband.as_mut().map_or(ptr::null_mut(), Vec::as_mut_ptr);
                // SAFETY: both arrays have `len` values, and the lower band can be null.
                let c_seed =
                    unsafe { (library.fill_band)(c.as_mut_ptr(), len as i32, lowband, gain, seed) };
                assert_eq!((&rust, rust_seed), (&c, c_seed), "{len} {gain} {seed}");
            }
        }
    }
}

#[test]
fn folding_data_matches_c() {
    let mut rng = setup_rng();
    // A band with one bin has its own code in C.
    for len in 2..=MAX_WIDTH {
        for _ in 0..100 {
            let gain = random_gain(&mut rng);
            for library in &LIBRARIES {
                let (mut x, mut c) = (vec![0; len], vec![0; len]);
                // SAFETY: both arrays have `len` values.
                unsafe {
                    (library.scale_folding)(x.as_mut_ptr(), len as i32, c.as_mut_ptr(), gain);
                }
                let mut rust = vec![0; len];
                fixed::scale_folding(&mut rust, &x);
                assert_eq!(rust, c, "{x:?}");
            }
        }
    }
}

#[test]
fn pulse_search_matches_c() {
    let mut rng = setup_rng();
    let mut scratch = [7; PVQ_SEARCH_SCRATCH_LEN];
    for len in lengths().filter(|&len| len > 1) {
        for k in 1..=MAX_PULSES {
            for i in 0..12 {
                let norm = match i {
                    0 => 0.0,
                    1..=3 => 2f64.powf(-24.0 * random(&mut rng)),
                    4..=6 => MAX_ENCODER_NORM * random(&mut rng),
                    _ => 1.0,
                };
                let input = random_vector(&mut rng, len, norm);
                let mut iy = vec![9; len + 3];
                let yy = fixed::pvq_search(&mut input.clone(), &mut iy, k, &mut scratch);
                assert_eq!(iy[..len].iter().map(|iy| iy.abs()).sum::<i32>(), k);
                for library in &LIBRARIES {
                    let (mut x, mut c) = (input.clone(), vec![0; len]);
                    // SAFETY: both arrays have `len` values, which are at least 2.
                    let c_yy = unsafe {
                        (library.pvq_search)(x.as_mut_ptr(), c.as_mut_ptr(), k, len as i32, 0)
                    };
                    assert_eq!((yy, &iy[..len]), (c_yy.into(), &c[..]), "{input:?} {k}");
                }
            }
        }
    }
}

#[test]
fn angles_match_c() {
    let mut rng = setup_rng();
    for len in lengths() {
        for i in 0..2000 {
            let x_norm = MAX_ENCODER_NORM * random(&mut rng);
            let y_norm = if i % 8 == 0 {
                0.0
            } else {
                MAX_ENCODER_NORM * random(&mut rng)
            };
            let x = random_vector(&mut rng, len, x_norm);
            let y = random_vector(&mut rng, len, y_norm);
            for (x, y) in [(&x, &y), (&y, &x), (&x, &x)] {
                for (split, stereo) in [(Split::Halves, 0), (Split::Stereo, 1)] {
                    let rust = fixed::stereo_itheta(x, y, split);
                    for library in &LIBRARIES {
                        // SAFETY: both arrays have `len` values, which C only reads.
                        let c = unsafe {
                            (library.stereo_itheta)(x.as_ptr(), y.as_ptr(), stereo, len as i32, 0)
                        };
                        assert_eq!(rust, c, "{x:?} {y:?} {split:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn mid_and_side_match_c() {
    let mut rng = setup_rng();
    for len in lengths() {
        for _ in 0..500 {
            let norm = MAX_ENCODER_NORM * random(&mut rng);
            let x = random_vector(&mut rng, len, norm);
            let y = random_vector(&mut rng, len, norm);
            let (mut rust_x, mut rust_y) = (x.clone(), y.clone());
            fixed::stereo_split(&mut rust_x, &mut rust_y);
            for library in &LIBRARIES {
                let (mut c_x, mut c_y) = (x.clone(), y.clone());
                // SAFETY: both arrays have `len` values.
                unsafe { (library.stereo_split)(c_x.as_mut_ptr(), c_y.as_mut_ptr(), len as i32) };
                assert_eq!((&rust_x, &rust_y), (&c_x, &c_y), "{x:?} {y:?}");
            }
        }
    }
}

#[test]
fn intensity_stereo_matches_c() {
    let mode = CustomMode::find(48000, 960).unwrap();
    let mut rng = setup_rng();
    for len in lengths() {
        for _ in 0..2000 {
            let band = rng.next_u32() as usize % BANDS;
            let band_e: Vec<i32> = iter::repeat_with(|| random_amplitude(&mut rng, MAX_AMPLITUDE))
                .take(2 * BANDS)
                .collect();
            let input = random_vector(&mut rng, len, MAX_ENCODER_NORM);
            let y = random_vector(&mut rng, len, MAX_ENCODER_NORM);
            let mut rust = input.clone();
            fixed::intensity_stereo(mode, &mut rust, &y, &band_e, band);
            for library in &LIBRARIES {
                let mut c = input.clone();
                // SAFETY: both arrays have `len` values, and the amplitudes two channels.
                unsafe {
                    (library.intensity_stereo)(
                        c.as_mut_ptr(),
                        y.as_ptr(),
                        band_e.as_ptr(),
                        band as i32,
                        len as i32,
                    );
                }
                assert_eq!(rust, c, "{input:?} {y:?} {band_e:?} {band}");
            }
        }
    }
}

#[test]
fn distortion_matches_c() {
    let mut rng = setup_rng();
    for len in lengths() {
        for i in 0..2000 {
            let ex = random_amplitude(&mut rng, MAX_AMPLITUDE);
            let ey = match i % 8 {
                0 => ex,
                1 => 0,
                _ => random_amplitude(&mut rng, MAX_AMPLITUDE),
            };
            let x = random_vector(&mut rng, len, MAX_ENCODER_NORM);
            let y = random_vector(&mut rng, len, MAX_ENCODER_NORM);
            let mut w = [0; 2];
            fixed::compute_channel_weights(ex, ey, &mut w);
            let product = fixed::weighted_product(w[0], &x, &y);
            for library in &LIBRARIES {
                let mut c_w = [0; 2];
                // SAFETY: C writes two weights, and both arrays have `len` values.
                let c_product = unsafe {
                    (library.compute_channel_weights)(ex, ey, c_w.as_mut_ptr());
                    (library.weighted_product)(w[0], x.as_ptr(), y.as_ptr(), len as i32)
                };
                assert_eq!((w, product), (c_w, c_product), "{ex} {ey} {x:?} {y:?}");
            }
        }
    }
}

#[test]
fn average_rounds_down() {
    let mut norm = [3, 3, -3, 1 << 24, 0];
    fixed::average_norms(&mut norm, &[4, 5, 2, 1 << 24, -1]);
    assert_eq!(norm, [3, 4, -1, 1 << 24, -1]);
}

#[test]
fn denormalization_matches_c() {
    let mode = CustomMode::find(48000, 960).unwrap();
    let mut rng = setup_rng();
    for lm in 0..4 {
        let blocks = 1 << lm;
        let len = blocks * 120;
        for downsample in [1, 2, 3, 4, 6] {
            for bands in [0..0, 0..13, 0..17, 0..19, 0..BANDS, 17..19, 17..BANDS] {
                for i in 0..100 {
                    // A rotation or a product can exceed a norm of 1 by rounding.
                    let limit = (1 << NORM_SHIFT) + 2048;
                    let x: Vec<i32> = iter::repeat_with(|| random_up_to(&mut rng, limit))
                        .take(len)
                        .collect();
                    let limit = if i % 2 == 0 { MAX_LOG_GAIN } else { 100 << 24 };
                    let band_log_e: Vec<i32> = iter::repeat_with(|| random_up_to(&mut rng, limit))
                        .take(BANDS)
                        .collect();
                    let mut rust = x.clone();
                    fixed::denormalise_bands(
                        mode,
                        &mut rust,
                        &band_log_e,
                        bands.clone(),
                        blocks,
                        downsample,
                    );
                    for library in &LIBRARIES {
                        let mut c = vec![1; len];
                        // SAFETY: the mode is the one for 48 kHz, which has `BANDS` bands and
                        // `len` bins in a frame of `blocks` blocks.
                        unsafe {
                            (library.denormalise_bands)(
                                (library.mode)(),
                                x.as_ptr(),
                                c.as_mut_ptr(),
                                band_log_e.as_ptr(),
                                bands.start as i32,
                                bands.end as i32,
                                blocks as i32,
                                downsample as i32,
                                0,
                            );
                        }
                        assert!(
                            rust == c,
                            "{lm} {downsample} {bands:?} {band_log_e:?} {x:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn anti_collapse_matches_c() {
    let mode = CustomMode::find(48000, 960).unwrap();
    let widths = [
        1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 6, 6, 8, 12, 18, 22,
    ];
    let mut rng = setup_rng();
    for lm in 0..4 {
        let size = 120 << lm;
        for channels in [1, 2] {
            for bands in [0..13, 0..BANDS, 17..BANDS] {
                for i in 0..300 {
                    let mut input = vec![0; channels * size];
                    for channel in input.chunks_exact_mut(size) {
                        let mut rest = channel;
                        for width in widths {
                            let (band, next) = rest.split_at_mut(width << lm);
                            band.copy_from_slice(&random_vector(&mut rng, width << lm, 1.0));
                            rest = next;
                        }
                    }
                    let mut masks: Vec<u8> = (0..BANDS * channels)
                        .map(|_| rng.next_u32() as u8 | rng.next_u32() as u8)
                        .collect();
                    let limit = if i % 2 == 0 { MAX_LOG_GAIN } else { 4 << 24 };
                    let mut energies = || -> Vec<i32> {
                        iter::repeat_with(|| random_up_to(&mut rng, limit))
                            .take(2 * BANDS)
                            .collect()
                    };
                    let (log_e, prev1, prev2) = (energies(), energies(), energies());
                    let mut pulses = [0; BANDS];
                    for (pulses, width) in pulses.iter_mut().zip(widths) {
                        let limit = (width as u32) << (lm + 7) >> (rng.next_u32() % 8);
                        *pulses = (rng.next_u32() % limit).cast_signed();
                    }
                    let seed = rng.next_u32();

                    let mut rust = input.clone();
                    let range = BandRange {
                        mode,
                        start: bands.start,
                        end: bands.end,
                        lm,
                        channels,
                    };
                    fixed::anti_collapse(
                        &range, &mut rust, &masks, &log_e, &prev1, &prev2, &pulses, seed,
                    );
                    for library in &LIBRARIES {
                        let mut c = input.clone();
                        // SAFETY: the mode is the one for 48 kHz, which has `BANDS` bands. The
                        // energies have two channels, as C reads them with one channel too.
                        unsafe {
                            (library.anti_collapse)(
                                (library.mode)(),
                                c.as_mut_ptr(),
                                masks.as_mut_ptr(),
                                lm,
                                channels as i32,
                                size as i32,
                                bands.start as i32,
                                bands.end as i32,
                                log_e.as_ptr(),
                                prev1.as_ptr(),
                                prev2.as_ptr(),
                                pulses.as_ptr(),
                                seed,
                                0,
                                0,
                            );
                        }
                        assert!(
                            rust == c,
                            "{lm} {channels} {masks:?} {log_e:?} {prev1:?} {prev2:?} {pulses:?}"
                        );
                    }
                }
            }
        }
    }
}
