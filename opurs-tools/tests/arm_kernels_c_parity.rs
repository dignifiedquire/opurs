//! The kernels that C selects at run time on aarch64 and on 32-bit ARM, compared one by one.
#![cfg(all(
    feature = "simd",
    any(target_arch = "aarch64", all(target_arch = "arm", feature = "nightly"))
))]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::iter;

use libopus_sys as _;
use opurs::internals::{
    Arch, MAX_FILTER_ORDER, Peaks, dual_inner_prod, inner_prod, limit_and_find_peaks,
    lpc_inverse_pred_gain, nsq_noise_shape_feedback_loop, pitch_xcorr, select_arch,
};
use rand_core::Rng;
use test_common::TestRng;

type PitchXcorrFn = unsafe extern "C" fn(
    x: *const f32,
    y: *const f32,
    xcorr: *mut f32,
    len: i32,
    max_pitch: i32,
    arch: i32,
);
type InnerProdFn = unsafe extern "C" fn(x: *const f32, y: *const f32, n: i32) -> f32;
type DualInnerProdFn = unsafe extern "C" fn(
    x: *const f32,
    y01: *const f32,
    y02: *const f32,
    n: i32,
    xy1: *mut f32,
    xy2: *mut f32,
);
type LimitFn = unsafe extern "C" fn(samples: *mut f32, cnt: i32) -> i32;
type InversePredGainFn = unsafe extern "C" fn(a_q12: *const i16, order: i32) -> i32;
type FeedbackLoopFn =
    unsafe extern "C" fn(data0: *const i32, data1: *mut i32, coef: *const i16, order: i32) -> i32;

unsafe extern "C" {
    static CELT_PITCH_XCORR_IMPL: [PitchXcorrFn; 5];
    static CELT_INNER_PROD_IMPL: [InnerProdFn; 5];
    static DUAL_INNER_PROD_IMPL: [DualInnerProdFn; 5];
    static OPUS_LIMIT2_CHECKWITHIN1_IMPL: [LimitFn; 5];
    static SILK_LPC_INVERSE_PRED_GAIN_IMPL: [InversePredGainFn; 5];
    static SILK_NSQ_NOISE_SHAPE_FEEDBACK_LOOP_IMPL: [FeedbackLoopFn; 5];
}

type Value = fn(u32) -> f32;

const VALUES: [(&str, Value); 4] = [
    ("audio", |bits| bits as f32 / u32::MAX as f32 * 2.0 - 1.0),
    ("subnormal products", |bits| {
        with_exponent(bits, 50 + bits % 24)
    }),
    ("subnormal values", |bits| {
        with_exponent(bits, (bits >> 8) % 4)
    }),
    ("any bits", f32::from_bits),
];

fn with_exponent(bits: u32, exponent: u32) -> f32 {
    f32::from_bits((bits & 0x807f_ffff) | (exponent << 23))
}

fn draw(rng: &mut TestRng, len: usize, value: Value) -> Vec<f32> {
    iter::repeat_with(|| value(rng.next_u32()))
        .take(len)
        .collect()
}

fn setup_tiers() -> Vec<(Arch, usize)> {
    let detected = select_arch();
    (0..=detected.level())
        .map(|level| (detected.capped(level), level as usize))
        .collect()
}

fn assert_same_values(actual: &[f32], expected: &[f32], context: &str) {
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.to_bits() == e.to_bits() || a.is_nan() && e.is_nan(),
            "{context}: value {i} is {a:e}, and C has {e:e}"
        );
    }
}

#[test]
fn correlations_match_c_for_every_length() {
    let mut rng = TestRng::from_iseed(0xc0_44e1);
    for (kind, value) in VALUES {
        // C's scalar kernel needs 3 values.
        for len in 3..=200 {
            for lags in [1, 4, 5 + len % 10] {
                let x = draw(&mut rng, len, value);
                let y = draw(&mut rng, len + lags + 3, value);
                for (arch, level) in setup_tiers() {
                    let mut expected = vec![0.0; lags];
                    // SAFETY: C defines the table as a constant array that nothing writes. The
                    // kernel reads `len` values of `x` and at most `len + lags + 3` of `y`, and
                    // writes the `lags` values of `expected`.
                    unsafe {
                        CELT_PITCH_XCORR_IMPL[level](
                            x.as_ptr(),
                            y.as_ptr(),
                            expected.as_mut_ptr(),
                            len as i32,
                            lags as i32,
                            level as i32,
                        );
                    }
                    let mut actual = vec![0.0; lags];
                    pitch_xcorr(&x, &y, &mut actual, len, arch);
                    let context = format!("{arch:?}, {kind}, {len} values, {lags} lags");
                    assert_same_values(&actual, &expected, &context);
                }
            }
        }
    }
}

#[test]
fn inner_products_match_c_for_every_length() {
    let mut rng = TestRng::from_iseed(0xc0_44e2);
    for (kind, value) in VALUES {
        for len in 0..=200 {
            let [x, y1, y2] = [(); 3].map(|()| draw(&mut rng, len, value));
            for (arch, level) in setup_tiers() {
                let mut expected = [0.0; 3];
                let [single, first, second] = &mut expected;
                // SAFETY: C defines the tables as constant arrays that nothing writes. The kernels
                // read `len` values of each input, and write one value to each output.
                unsafe {
                    *single = CELT_INNER_PROD_IMPL[level](x.as_ptr(), y1.as_ptr(), len as i32);
                    DUAL_INNER_PROD_IMPL[level](
                        x.as_ptr(),
                        y1.as_ptr(),
                        y2.as_ptr(),
                        len as i32,
                        first,
                        second,
                    );
                }
                let (first, second) = dual_inner_prod(&x, &y1, &y2, len, arch);
                let actual = [inner_prod(&x, &y1, len, arch), first, second];
                assert_same_values(
                    &actual,
                    &expected,
                    &format!("{arch:?}, {kind}, {len} values"),
                );
            }
        }
    }
}

fn assert_limit_matches_c(samples: &[f32], arch: Arch, level: usize) -> Peaks {
    let mut expected = samples.to_vec();
    // SAFETY: C defines the table as a constant array that nothing writes. The kernel reads and
    // writes the samples of `expected`.
    let is_within_1 = unsafe {
        OPUS_LIMIT2_CHECKWITHIN1_IMPL[level](expected.as_mut_ptr(), expected.len() as i32)
    };
    let mut actual = samples.to_vec();
    let peaks = limit_and_find_peaks(&mut actual, arch);
    let context = format!("{arch:?}, {} samples", samples.len());
    assert_same_values(&actual, &expected, &context);
    // C's scalar kernel does not look for peaks.
    if level >= 3 {
        assert_eq!(peaks == Peaks::Absent, is_within_1 != 0, "{context}");
    }
    peaks
}

#[test]
fn limit_matches_c_for_every_length_and_peak() {
    let mut rng = TestRng::from_iseed(0xc0_44e3);
    let peaks = [
        1.0,
        1.0f32.next_up(),
        2.0,
        2.0f32.next_up(),
        f32::MAX,
        f32::INFINITY,
    ];
    for len in 1..=66 {
        for (_, value) in &VALUES[..3] {
            let samples = draw(&mut rng, len, *value);
            for (arch, level) in setup_tiers() {
                let found = assert_limit_matches_c(&samples, arch, level);
                assert_eq!(found, Peaks::Absent);
                for (i, peak) in peaks.iter().flat_map(|peak| [*peak, -peak]).enumerate() {
                    for position in [(i * 5 + len / 2) % len, len - 1] {
                        let mut samples = samples.clone();
                        samples[position] = peak;
                        let found = assert_limit_matches_c(&samples, arch, level);
                        assert_eq!(found == Peaks::Found, peak.abs() > 1.0);
                    }
                }
            }
        }
    }
}

// C's NEON kernel compares the maximum of the samples, and a NaN sample hides a peak from it.
#[test]
fn limit_finds_a_peak_beside_nan_like_the_scalar_c_kernel() {
    let mut rng = TestRng::from_iseed(0xc0_44e4);
    let (_, audio) = VALUES[0];
    for len in 2..=66 {
        let mut samples = draw(&mut rng, len, audio);
        samples[len / 2] = f32::NAN;
        for (arch, _) in setup_tiers() {
            assert_eq!(assert_limit_matches_c(&samples, arch, 0), Peaks::Absent);
            for position in (0..len).filter(|position| *position != len / 2) {
                let mut samples = samples.clone();
                samples[position] = 2.5;
                assert_eq!(assert_limit_matches_c(&samples, arch, 0), Peaks::Found);
            }
        }
    }
}

#[test]
fn inverse_prediction_gains_match_c_for_every_order() {
    let mut rng = TestRng::from_iseed(0xc0_44e5);
    let mut stable = 0;
    for order in (2..=MAX_FILTER_ORDER).step_by(2) {
        for i in 0..4000 {
            let a_q12: Vec<i16> = iter::repeat_with(|| rng.next_u32() as i16 >> (i % 8))
                .take(order)
                .collect();
            for (arch, level) in setup_tiers() {
                // SAFETY: C defines the table as a constant array that nothing writes. The kernel
                // reads the `order` coefficients of `a_q12`.
                let expected =
                    unsafe { SILK_LPC_INVERSE_PRED_GAIN_IMPL[level](a_q12.as_ptr(), order as i32) };
                assert_eq!(
                    lpc_inverse_pred_gain(&a_q12, arch),
                    expected,
                    "{arch:?}, {a_q12:?}"
                );
                stable += i32::from(expected != 0);
            }
        }
    }
    assert!(stable > 1000);
}

#[test]
fn noise_shape_feedback_matches_c_for_every_order() {
    let mut rng = TestRng::from_iseed(0xc0_44e6);
    for order in (2..=24).step_by(2) {
        for (arch, level) in setup_tiers() {
            // Only the NEON kernel for order 8 adds the products in 64 bits.
            let shift = if order == 8 && level >= 3 { 0 } else { 5 };
            for _ in 0..1000 {
                let data0 = rng.next_u32() as i32 >> shift;
                let mut actual: Vec<i32> = iter::repeat_with(|| rng.next_u32() as i32 >> shift)
                    .take(order)
                    .collect();
                let coef: Vec<i16> = iter::repeat_with(|| rng.next_u32() as i16)
                    .take(order)
                    .collect();
                let mut expected = actual.clone();
                // SAFETY: C defines the table as a constant array that nothing writes. The kernel
                // reads `data0` and the `order` values of `coef`, and it reads and writes the
                // `order` values of `expected`.
                let expected_sum = unsafe {
                    SILK_NSQ_NOISE_SHAPE_FEEDBACK_LOOP_IMPL[level](
                        &raw const data0,
                        expected.as_mut_ptr(),
                        coef.as_ptr(),
                        order as i32,
                    )
                };
                let sum = nsq_noise_shape_feedback_loop(data0, &mut actual, &coef, order, arch);
                assert_eq!(sum, expected_sum, "{arch:?}, order {order}");
                assert_eq!(actual, expected, "{arch:?}, order {order}");
            }
        }
    }
}
