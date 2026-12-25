#![cfg(all(feature = "simd", target_arch = "aarch64"))]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use libopus_sys as _;
#[cfg(not(feature = "qext"))]
use opurs::internals::deemphasis_stereo;
use opurs::internals::{
    Arch, comb_filter_const, comb_filter_const_inplace, deemphasis_mono, select_arch,
};
use test_common::TestRng;

type CombFilterConstFn =
    unsafe extern "C" fn(y: *mut f32, x: *mut f32, t: i32, n: i32, g10: f32, g11: f32, g12: f32);
type DeemphasisFn =
    unsafe extern "C" fn(y: *mut f32, x: *const f32, coef0: f32, m: f32, n: i32) -> f32;
#[cfg(not(feature = "qext"))]
type StereoDeemphasisFn = unsafe extern "C" fn(
    channels: *const *const f32,
    pcm: *mut f32,
    n: i32,
    coef0: f32,
    mem: *mut f32,
);

unsafe extern "C" {
    static COMB_FILTER_CONST_IMPL: [CombFilterConstFn; 5];
    static CELT_DEEMPHASIS_IMPL: [DeemphasisFn; 5];
    #[cfg(not(feature = "qext"))]
    static DEEMPHASIS_STEREO_SIMPLE_IMPL: [StereoDeemphasisFn; 5];
}

// The codec filters multiples of 8 samples, so only the lengths up to 40 leave a rest after the
// vector loops.
const FRAME_LENGTHS: [usize; 9] = [60, 120, 240, 360, 480, 720, 840, 960, 1920];

const TAP_GAINS: [[f32; 3]; 3] = [
    [0.306_640_63, 0.217_041_02, 0.129_638_67],
    [0.463_867_2, 0.268_066_4, 0.0],
    [0.799_804_7, 0.100_097_656, 0.0],
];

fn setup_tiers() -> Vec<(Arch, usize)> {
    let detected = select_arch();
    (0..=detected.level())
        .map(|level| (detected.capped(level), level as usize))
        .collect()
}

fn draw_signal(rng: &mut TestRng, len: usize, peak: f32) -> Vec<f32> {
    (0..len)
        .map(|_| peak * (2.0 * rng.next_f32() - 1.0))
        .collect()
}

fn assert_same_samples(actual: &[f32], expected: &[f32], context: &str) {
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.to_bits() == e.to_bits() || a.is_nan() && e.is_nan(),
            "{context}: sample {i} is {a:?}, and C has {e:?}"
        );
    }
}

fn assert_comb_filter_matches_c(
    signal: &[f32],
    start: usize,
    n: usize,
    t: usize,
    [g10, g11, g12]: [f32; 3],
) {
    for (arch, level) in setup_tiers() {
        // SAFETY: C defines the table as a constant array that nothing writes.
        let c_filter = unsafe { COMB_FILTER_CONST_IMPL[level] };
        let context = format!("{arch:?}, {n} samples from {start}, period {t}");

        let mut input = signal.to_vec();
        let mut expected = vec![0.0; n];
        // SAFETY: C reads from `t + 2` samples before `start` to sample `start + n`, because `t`
        // is at least 15, and `input` holds all of them. It writes the `n` samples of `expected`.
        unsafe {
            c_filter(
                expected.as_mut_ptr(),
                input.as_mut_ptr().add(start),
                t as i32,
                n as i32,
                g10,
                g11,
                g12,
            );
        }
        let mut actual = vec![0.0; n];
        comb_filter_const(&mut actual, signal, start, t, g10, g11, g12, arch);
        assert_same_samples(&actual, &expected, &context);

        // SAFETY: C reads the same samples as above, and writes `n` samples from `start` on, all
        // inside of `input`. Both kernels allow the output to replace the input.
        unsafe {
            let y = input.as_mut_ptr().add(start);
            c_filter(y, y, t as i32, n as i32, g10, g11, g12);
        }
        let mut actual = signal.to_vec();
        comb_filter_const_inplace(&mut actual[..start + n], start, t, g10, g11, g12, arch);
        assert_same_samples(&actual, &input, &format!("{context}, in place"));
    }
}

fn assert_deemphasis_matches_c(signal: &[f32], coef: f32, state: f32) {
    let n = signal.len();
    for (arch, level) in setup_tiers() {
        // SAFETY: C defines the table as a constant array that nothing writes.
        let c_deemphasis = unsafe { CELT_DEEMPHASIS_IMPL[level] };
        let mut expected = vec![0.0; n + 1];
        // SAFETY: C reads the `n` samples of `signal` and writes `n` samples of `expected`.
        expected[n] = unsafe {
            c_deemphasis(
                expected.as_mut_ptr(),
                signal.as_ptr(),
                coef,
                state,
                n as i32,
            )
        };
        let mut actual = vec![0.0; n + 1];
        actual[n] = deemphasis_mono(signal, &mut actual[..n], coef, state, arch);
        assert_same_samples(&actual, &expected, &format!("{arch:?}, {n} samples"));
    }
}

#[cfg(not(feature = "qext"))]
fn assert_stereo_deemphasis_matches_c(channels: [&[f32]; 2], coef: f32, state: [f32; 2]) {
    let n = channels[0].len();
    assert_eq!(channels[1].len(), n);
    for (arch, level) in setup_tiers() {
        // SAFETY: C defines the table as a constant array that nothing writes.
        let c_deemphasis = unsafe { DEEMPHASIS_STEREO_SIMPLE_IMPL[level] };
        let mut expected = vec![0.0; 2 * n];
        let mut expected_state = state;
        // SAFETY: C reads the `n` samples of both channels, writes the `2 * n` samples of
        // `expected`, and reads and writes the 2 values of `expected_state`.
        unsafe {
            c_deemphasis(
                channels.map(<[f32]>::as_ptr).as_ptr(),
                expected.as_mut_ptr(),
                n as i32,
                coef,
                expected_state.as_mut_ptr(),
            );
        }
        let mut actual = vec![0.0; 2 * n];
        let mut actual_state = state;
        let [ch0, ch1] = channels;
        deemphasis_stereo(ch0, ch1, &mut actual, coef, &mut actual_state, arch);
        let context = format!("{arch:?}, {n} samples of 2 channels");
        assert_same_samples(&actual, &expected, &context);
        assert_same_samples(&actual_state, &expected_state, &format!("{context}, state"));
    }
}

#[test]
fn comb_filter_matches_c_for_every_length_and_offset() {
    let mut rng = TestRng::from_iseed(0xc0_3bf1);
    for n in (0..=40).chain(FRAME_LENGTHS) {
        for t in [15, 16, 17, 18, 19, 100, 1023, 1024] {
            for offset in 0..4 {
                let start = t + 2 + offset;
                let signal = draw_signal(&mut rng, start + n + 1, 32768.0);
                for tapset in TAP_GAINS {
                    let gain = 0.9 * rng.next_f32();
                    let gains = tapset.map(|tap| gain * tap);
                    assert_comb_filter_matches_c(&signal, start, n, t, gains);
                }
            }
        }
    }
}

#[test]
fn comb_filter_matches_c_for_every_period() {
    let mut rng = TestRng::from_iseed(0xc0_3bf2);
    for t in 15..=1024 {
        let signal = draw_signal(&mut rng, t + 2 + 240 + 1, 32768.0);
        // The encoder subtracts the filter, so the gains can be negative.
        let gain = 1.8 * rng.next_f32() - 0.9;
        let gains = TAP_GAINS[t % 3].map(|tap| gain * tap);
        assert_comb_filter_matches_c(&signal, t + 2, 240, t, gains);
    }
}

#[test]
fn comb_filter_matches_c_for_tiny_and_huge_samples() {
    let mut rng = TestRng::from_iseed(0xc0_3bf3);
    for peak in [f32::from_bits(200), 1e-38, 1e-15, 1e30, f32::MAX] {
        let signal = draw_signal(&mut rng, 32 + 123, peak);
        for tapset in TAP_GAINS {
            assert_comb_filter_matches_c(&signal, 32, 122, 21, tapset);
        }
    }
}

#[test]
fn deemphasis_matches_c_for_every_length() {
    let mut rng = TestRng::from_iseed(0xdee_3701);
    for n in (0..=40).chain(FRAME_LENGTHS) {
        for coef in [0.85, rng.next_f32()] {
            let signal = draw_signal(&mut rng, n + 1, 32768.0);
            let state = 32768.0 * rng.next_f32();
            assert_deemphasis_matches_c(&signal[..n], coef, state);
            assert_deemphasis_matches_c(&signal[1..], coef, -state);
        }
    }
}

#[test]
fn deemphasis_matches_c_for_tiny_and_huge_samples() {
    let mut rng = TestRng::from_iseed(0xdee_3702);
    for peak in [0.0, f32::from_bits(200), 1e-38, 1e-15, 1e30, f32::MAX] {
        for state in [0.0, 1e-30, 1e-38, 0.5 * peak] {
            assert_deemphasis_matches_c(&draw_signal(&mut rng, 126, peak), 0.85, state);
        }
    }
}

#[cfg(not(feature = "qext"))]
#[test]
fn stereo_deemphasis_matches_c_for_every_length_and_offset() {
    let mut rng = TestRng::from_iseed(0xdee_3703);
    for n in (0..=40).chain(FRAME_LENGTHS) {
        for coef in [0.85, rng.next_f32()] {
            for (start0, start1) in [(0, 0), (1, 2), (3, 1)] {
                let ch0 = draw_signal(&mut rng, start0 + n, 32768.0);
                let ch1 = draw_signal(&mut rng, start1 + n, 32768.0);
                let state = [32768.0 * rng.next_f32(), -32768.0 * rng.next_f32()];
                assert_stereo_deemphasis_matches_c([&ch0[start0..], &ch1[start1..]], coef, state);
            }
        }
    }
}

#[cfg(not(feature = "qext"))]
#[test]
fn stereo_deemphasis_matches_c_for_tiny_and_huge_samples() {
    let mut rng = TestRng::from_iseed(0xdee_3704);
    let peaks = [0.0, f32::from_bits(200), 1e-38, 1e-15, 1e30, f32::MAX];
    for (peak0, peak1) in peaks.into_iter().zip(peaks.into_iter().rev()) {
        for state in [0.0, 1e-30, 1e-38] {
            let ch0 = draw_signal(&mut rng, 126, peak0);
            let ch1 = draw_signal(&mut rng, 126, peak1);
            let states = [state, 0.5 * peak1];
            assert_stereo_deemphasis_matches_c([&ch0, &ch1], 0.85, states);
        }
    }
}
