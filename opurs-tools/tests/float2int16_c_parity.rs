#![allow(unsafe_code, reason = "calls the C reference library")]

use libopus_sys as _;
use opurs::internals::{Arch, float2int16_slice, select_arch};

type Float2Int16Fn = unsafe extern "C" fn(input: *const f32, output: *mut i16, cnt: i32);

#[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "arm"))))]
unsafe extern "C" {
    fn celt_float2int16_c(input: *const f32, output: *mut i16, cnt: i32);
}
#[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "arm")))]
unsafe extern "C" {
    static CELT_FLOAT2INT16_IMPL: [Float2Int16Fn; 5];
}

fn setup_tiers() -> Vec<(Arch, Float2Int16Fn)> {
    let detected = select_arch();
    (0..=detected.level())
        .map(|level| {
            #[cfg(not(all(feature = "simd", any(target_arch = "aarch64", target_arch = "arm"))))]
            let convert: Float2Int16Fn = celt_float2int16_c;
            // SAFETY: C defines the table as a constant array of 8 entries that nothing writes. Its
            // first 5 entries are functions, and `level` is at most 4.
            #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "arm")))]
            let convert = unsafe { CELT_FLOAT2INT16_IMPL[level as usize] };
            (detected.capped(level), convert)
        })
        .collect()
}

fn assert_matches_c(input: &[f32]) {
    let mut expected = vec![0i16; input.len()];
    let mut actual = vec![0i16; input.len()];
    for (arch, convert) in setup_tiers() {
        // SAFETY: both buffers hold `input.len()` samples, and the CPU has the features of `arch`.
        unsafe { convert(input.as_ptr(), expected.as_mut_ptr(), input.len() as i32) };
        float2int16_slice(input, &mut actual, input.len(), arch);
        for ((x, expected), actual) in input.iter().zip(&expected).zip(&actual) {
            assert_eq!(actual, expected, "{arch:?} converts {x:?}");
        }
    }
}

// The conversion only changes its result at the points halfway between two integers, so these
// inputs and the ones around them cover it.
#[test]
fn float2int16_matches_c_around_every_rounding_point() {
    let mut input = Vec::new();
    for half_steps in -65600..=65600 {
        let x = half_steps as f32 / 65536.0;
        input.extend([x.next_down(), x, x.next_up()]);
    }
    assert_matches_c(&input);
}

#[test]
fn float2int16_matches_c_over_all_exponents() {
    let input: Vec<f32> = (0..=u32::MAX).step_by(4099).map(f32::from_bits).collect();
    assert_matches_c(&input);
    let special = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
    ];
    assert_matches_c(&special.repeat(8));
}

#[test]
fn float2int16_matches_c_for_every_tail_length() {
    let input: Vec<f32> = (0..64).map(|i| (i * 7 - 200) as f32 / 65536.0).collect();
    for len in 0..=input.len() {
        assert_matches_c(&input[..len]);
    }
}
