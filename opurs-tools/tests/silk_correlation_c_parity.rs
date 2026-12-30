#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
use libopus_sys::SILK_INNER_PRODUCT_FLP_IMPL;
use libopus_sys::silk_inner_product_FLP_c;
use opurs::internals::{
    Arch, burg_modified, corr_matrix, corr_vector, inner_product, select_arch, vector_energy,
};
use test_common::TestRng;

unsafe extern "C" {
    fn silk_energy_FLP(data: *const f32, data_size: i32) -> f64;
    fn silk_burg_modified_FLP(
        a: *mut f32,
        x: *const f32,
        min_inv_gain: f32,
        subfr_length: i32,
        nb_subfr: i32,
        d: i32,
        arch: i32,
    ) -> f32;
    fn silk_corrVector_FLP(
        x: *const f32,
        t: *const f32,
        l: i32,
        order: i32,
        xt: *mut f32,
        arch: i32,
    );
    fn silk_corrMatrix_FLP(x: *const f32, l: i32, order: i32, xx: *mut f32, arch: i32);
}

fn detect_tiers() -> Vec<Arch> {
    let detected = select_arch();
    (0..=4)
        .map(|level| (level, detected.capped(level)))
        .filter(|(level, arch)| arch.level() == *level)
        .map(|(_, arch)| arch)
        .collect()
}

/// Returns noise through a resonant filter, with the uneven spectrum of voiced speech.
fn generate_speech(rng: &mut TestRng, len: usize) -> Vec<f32> {
    let (mut y1, mut y2) = (0.0f32, 0.0f32);
    (0..len)
        .map(|_| {
            let y = 1.6 * y1 - 0.8 * y2 + 800.0 * rng.next_f32();
            (y2, y1) = (y1, y);
            y
        })
        .collect()
}

fn scale(values: &[f32], factor: f32) -> Vec<f32> {
    values.iter().map(|v| v * factor).collect()
}

fn to_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Returns C's inner product at `arch`'s level.
fn c_inner_product(x: &[f32], y: &[f32], arch: Arch) -> f64 {
    assert_eq!(x.len(), y.len());
    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    if arch.level() > 0 {
        // SAFETY: C defines the table as a constant array that nothing writes.
        let kernel = unsafe { SILK_INNER_PRODUCT_FLP_IMPL[arch.level() as usize] };
        // SAFETY: both slices hold the length passed, and this CPU supports `arch`'s level.
        return unsafe { kernel.expect("a C kernel")(x.as_ptr(), y.as_ptr(), x.len() as i32) };
    }
    let _ = arch;
    // SAFETY: both slices hold the length passed.
    unsafe { silk_inner_product_FLP_c(x.as_ptr(), y.as_ptr(), x.len() as i32) }
}

#[test]
fn sums_match_c_at_every_tier() {
    let mut rng = TestRng::from_iseed(0xacc0);
    for len in 0..200 {
        let x = generate_speech(&mut rng, len);
        let y = generate_speech(&mut rng, len);
        // SAFETY: `x` holds the length passed.
        let c_energy = unsafe { silk_energy_FLP(x.as_ptr(), len as i32) };
        assert_eq!(
            vector_energy(&x).to_bits(),
            c_energy.to_bits(),
            "energy, {len}"
        );
        for arch in detect_tiers() {
            assert_eq!(
                inner_product(&x, &y, arch).to_bits(),
                c_inner_product(&x, &y, arch).to_bits(),
                "{arch:?} inner product, {len}"
            );
        }
    }
}

#[test]
fn sums_of_subnormal_samples_match_c_at_every_tier() {
    let mut rng = TestRng::from_iseed(0x50b);
    for len in 1..200 {
        let x = scale(&generate_speech(&mut rng, len), 1e-43);
        let y = scale(&generate_speech(&mut rng, len), 1e-43);
        assert!(x.iter().chain(&y).all(|v| v.is_subnormal()));
        for arch in detect_tiers() {
            assert_eq!(
                inner_product(&x, &y, arch).to_bits(),
                c_inner_product(&x, &y, arch).to_bits(),
                "{arch:?} inner product, {len}"
            );
        }
    }
}

/// Compares Burg's method with C, and returns the coefficients.
fn assert_burg_modified_matches_c(
    x: &[f32],
    subfr_length: usize,
    nb_subfr: usize,
    d: usize,
    arch: Arch,
) -> [f32; 24] {
    assert_eq!(x.len(), subfr_length * nb_subfr);
    let (mut rust, mut c) = ([0.0f32; 24], [0.0f32; 24]);
    let rust_nrg = burg_modified(&mut rust, x, 1e-4, subfr_length, nb_subfr, d, arch);
    // SAFETY: `x` holds `subfr_length * nb_subfr` samples, `c` holds more than the `d`
    // coefficients written, and `arch` is a level this CPU supports.
    let c_nrg = unsafe {
        silk_burg_modified_FLP(
            c.as_mut_ptr(),
            x.as_ptr(),
            1e-4,
            subfr_length as i32,
            nb_subfr as i32,
            d as i32,
            arch.level(),
        )
    };
    assert_eq!(rust_nrg.to_bits(), c_nrg.to_bits(), "{arch:?} energy");
    assert_eq!(to_bits(&rust), to_bits(&c), "{arch:?} coefficients");
    rust
}

#[test]
fn burg_modified_matches_c_at_every_tier() {
    let mut rng = TestRng::from_iseed(0x5eed);
    for arch in detect_tiers() {
        for (subfr_length, nb_subfr, d) in [(96, 2, 16), (96, 4, 16), (50, 4, 10), (56, 2, 10)] {
            for _ in 0..500 {
                let x = generate_speech(&mut rng, subfr_length * nb_subfr);
                assert_burg_modified_matches_c(&x, subfr_length, nb_subfr, d, arch);
            }
        }
    }
}

#[test]
fn burg_modified_matches_c_with_subnormal_coefficients() {
    let mut rng = TestRng::from_iseed(0x50b);
    for arch in detect_tiers() {
        for _ in 0..500 {
            let x = scale(&generate_speech(&mut rng, 4 * 96), 1e-24);
            let a = assert_burg_modified_matches_c(&x, 96, 4, 16, arch);
            assert!(a[..16].iter().any(|a| a.is_subnormal()));
        }
    }
}

#[test]
fn correlations_match_c_at_every_tier() {
    const ORDER: usize = 5;
    let mut rng = TestRng::from_iseed(0xc0de);
    for arch in detect_tiers() {
        for len in [40, 60, 80, 81, 82, 83, 87] {
            for _ in 0..500 {
                let x = generate_speech(&mut rng, len + ORDER - 1);
                let t = generate_speech(&mut rng, len);
                let (mut rust_xt, mut c_xt) = ([0.0f32; ORDER], [0.0f32; ORDER]);
                let mut rust_xx = [0.0f32; ORDER * ORDER];
                let mut c_xx = [0.0f32; ORDER * ORDER];
                corr_vector(&x, &t, &mut rust_xt, arch);
                corr_matrix(&x, len, &mut rust_xx, ORDER, arch);
                // SAFETY: `x` holds `len + ORDER - 1` samples and `t` holds `len`, the outputs hold
                // `ORDER` and `ORDER * ORDER` values, and `arch` is a level this CPU supports.
                unsafe {
                    silk_corrVector_FLP(
                        x.as_ptr(),
                        t.as_ptr(),
                        len as i32,
                        ORDER as i32,
                        c_xt.as_mut_ptr(),
                        arch.level(),
                    );
                    silk_corrMatrix_FLP(
                        x.as_ptr(),
                        len as i32,
                        ORDER as i32,
                        c_xx.as_mut_ptr(),
                        arch.level(),
                    );
                }
                assert_eq!(to_bits(&rust_xt), to_bits(&c_xt), "{arch:?} vector, {len}");
                assert_eq!(to_bits(&rust_xx), to_bits(&c_xx), "{arch:?} matrix, {len}");
            }
        }
    }
}
