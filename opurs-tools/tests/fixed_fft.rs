//! Compares the fixed-point FFT and MDCT of CELT with both libraries of C.
#![allow(unsafe_code, reason = "calls the C reference libraries")]

use std::{f64::consts::PI, iter};

use libopus_sys as _;
use opurs::internals::fixed::{Complex, MDCT48000_960, WINDOW120};
use proptest::{
    prelude::Rng,
    test_runner::{RngAlgorithm, TestRng},
};

const OVERLAP: usize = WINDOW120.len();
const STRIDES: [usize; 4] = [1, 2, 4, 8];
/// The largest shift of an FFT in the inverse MDCT, for silence.
const MAX_DOWNSHIFT: i32 = 19;
/// The limit of a decoded signal, 12 dB above full scale.
// Upstream C: celt/arch.h:SIG_SAT
const SIG_SAT: i32 = 536_870_911;

struct Library {
    bits: u32,
    fft_impl: unsafe extern "C" fn(shift: i32, fout: *mut Complex<i32>, downshift: i32),
    fft: unsafe extern "C" fn(shift: i32, fin: *const Complex<i32>, fout: *mut Complex<i32>),
    mdct_forward: unsafe extern "C" fn(input: *mut i32, out: *mut i32, shift: i32, stride: i32),
    mdct_backward: unsafe extern "C" fn(input: *mut i32, out: *mut i32, shift: i32, stride: i32),
}

macro_rules! library {
    ($prefix:literal, $bits:literal) => {{
        unsafe extern "C" {
            #[link_name = concat!($prefix, "harness_fft_impl")]
            fn fft_impl(shift: i32, fout: *mut Complex<i32>, downshift: i32);
            #[link_name = concat!($prefix, "harness_fft")]
            fn fft(shift: i32, fin: *const Complex<i32>, fout: *mut Complex<i32>);
            #[link_name = concat!($prefix, "harness_mdct_forward")]
            fn mdct_forward(input: *mut i32, out: *mut i32, shift: i32, stride: i32);
            #[link_name = concat!($prefix, "harness_mdct_backward")]
            fn mdct_backward(input: *mut i32, out: *mut i32, shift: i32, stride: i32);
        }
        Library {
            bits: $bits,
            fft_impl,
            fft,
            mdct_forward,
            mdct_backward,
        }
    }};
}

static LIBRARIES: [Library; 2] = [library!("fixed24_", 24), library!("fixed16_", 16)];

fn setup_rng() -> TestRng {
    TestRng::deterministic_rng(RngAlgorithm::ChaCha)
}

/// Returns a random number in the range `-limit..=limit`.
fn random(rng: &mut TestRng, limit: i32) -> i32 {
    ((i64::from(rng.next_u32().cast_signed()) * (i64::from(limit) + 1)) >> 31)
        .max(-i64::from(limit)) as i32
}

fn noise(rng: &mut TestRng, len: usize, limit: i32) -> Vec<i32> {
    iter::repeat_with(|| random(rng, limit)).take(len).collect()
}

/// Passes silence, single impulses, noise and signals at the limit to `check`.
fn for_each_signal(len: usize, [min, max]: [i32; 2], mut check: impl FnMut(&[i32])) {
    let mut rng = setup_rng();
    check(&vec![0; len]);

    for position in 0..len {
        let small = max >> (rng.next_u32() % 31);
        for value in [min, max, random(&mut rng, small)] {
            let mut signal = vec![0; len];
            signal[position] = value;
            check(&signal);
        }
    }

    for shift in 0..31 {
        // Sparse noise has a small sum for its peak, and the inverse MDCT then scales otherwise.
        for distance in [1, 8, 64] {
            let mut signal = noise(&mut rng, len, max >> shift);
            for x in &mut signal {
                if !rng.next_u32().is_multiple_of(distance) {
                    *x = 0;
                }
            }
            check(&signal);
        }
    }

    let at_limit = |is_negative| if is_negative { min } else { max };
    check(&vec![min; len]);
    check(&vec![max; len]);
    for _ in 0..8 {
        let signal: Vec<i32> = (0..len)
            .map(|_| at_limit(rng.next_u32() & 1 == 0))
            .collect();
        check(&signal);
    }
    // A square wave adds up at one frequency.
    for period in 0..64 {
        let step = PI * (f64::from(period) + 0.5) / 64.0;
        let signal: Vec<i32> = (0..len)
            .map(|i| at_limit(((i as f64 + 0.5) * step).cos() < 0.0))
            .collect();
        check(&signal);
    }
}

/// Returns a windowed tone that the forward MDCT with `n2` coefficients turns into coefficient `k`.
fn tone(n2: usize, k: usize, level: i32) -> Vec<i32> {
    let len = n2 + OVERLAP;
    let window = |i| {
        let value = WINDOW120.get(i);
        value.map_or(1.0, |&x| f64::from(x) / 32768.0)
    };
    let sample = |i| {
        let time = (i + n2) as f64 + (1.0 - OVERLAP as f64) / 2.0;
        let phase = PI / n2 as f64 * time * (k as f64 + 0.5);
        f64::from(level) * window(i) * window(len - 1 - i) * phase.cos()
    };
    (0..len).map(|i| sample(i).round() as i32).collect()
}

fn complex(x: &[i32]) -> Vec<Complex<i32>> {
    x.chunks_exact(2)
        .map(|x| Complex::new(x[0], x[1]))
        .collect()
}

#[test]
fn fft_in_place_matches_c() {
    for (shift, fft) in MDCT48000_960.kfft.iter().enumerate() {
        for downshift in 0..=MAX_DOWNSHIFT {
            // The MDCT shifts only numbers up to the modulus of two parts at this limit. Larger ones
            // can overflow when they are rounded.
            let limits = if downshift == 0 {
                [i32::MIN, i32::MAX]
            } else {
                [-(1 << 30), 1 << 30]
            };
            for_each_signal(2 * fft.nfft, limits, |signal| {
                let signal = complex(signal);
                let mut out = signal.clone();
                fft.transform_in_place(&mut out, downshift);
                for library in &LIBRARIES {
                    let mut c_out = signal.clone();
                    // SAFETY: `c_out` holds one value for each point of the transform.
                    unsafe { (library.fft_impl)(shift as i32, c_out.as_mut_ptr(), downshift) };
                    assert_eq!(out, c_out, "{} points, {} bits", fft.nfft, library.bits);
                }
            });
        }
    }
}

#[test]
fn fft_matches_c() {
    for (shift, fft) in MDCT48000_960.kfft.iter().enumerate() {
        for_each_signal(2 * fft.nfft, [i32::MIN, i32::MAX], |signal| {
            let signal = complex(signal);
            let mut out = vec![Complex::new(0, 0); fft.nfft];
            fft.transform(&signal, &mut out);
            for library in &LIBRARIES {
                let mut c_out = vec![Complex::new(0, 0); fft.nfft];
                // SAFETY: both buffers hold one value for each point of the transform.
                unsafe { (library.fft)(shift as i32, signal.as_ptr(), c_out.as_mut_ptr()) };
                assert_eq!(out, c_out, "{} points, {} bits", fft.nfft, library.bits);
            }
        });
    }
}

/// Compares the forward MDCT of `signal` with C, and returns it in a copy of `initial`.
fn forward_as_in_c(signal: &[i32], initial: &[i32], shift: usize, stride: usize) -> Vec<i32> {
    let mut out = initial.to_vec();
    MDCT48000_960.forward(signal, &mut out, &WINDOW120, OVERLAP, shift, stride);
    for library in &LIBRARIES {
        let mut input = signal.to_vec();
        let mut c_out = initial.to_vec();
        // SAFETY: `input` holds the samples of one block and the overlap, and `c_out` holds one
        // coefficient for each sample of the block, with a distance of `stride`.
        unsafe {
            (library.mdct_forward)(
                input.as_mut_ptr(),
                c_out.as_mut_ptr(),
                shift as i32,
                stride as i32,
            );
        }
        let n2 = signal.len() - OVERLAP;
        assert_eq!(out, c_out, "{n2} / {stride}, {} bits", library.bits);
    }
    out
}

fn compare_forward_with_c(limit: i32) {
    let mut rng = setup_rng();
    for shift in 0..MDCT48000_960.kfft.len() {
        let n2 = MDCT48000_960.n >> (shift + 1);
        for stride in STRIDES {
            let initial = noise(&mut rng, n2 * stride, i32::MAX);
            for_each_signal(n2 + OVERLAP, [-limit, limit], |signal| {
                forward_as_in_c(signal, &initial, shift, stride);
            });
        }
    }
}

fn compare_backward_with_c(limit: i32) {
    let mut rng = setup_rng();
    for shift in 0..MDCT48000_960.kfft.len() {
        let n2 = MDCT48000_960.n >> (shift + 1);
        for stride in STRIDES {
            // The coefficients of other blocks are between those of this block.
            let mut input = noise(&mut rng, n2 * stride, i32::MAX);
            let initial = noise(&mut rng, n2 + OVERLAP, i32::MAX);
            for_each_signal(n2, [-limit, limit], |signal| {
                for (x, &value) in input.iter_mut().step_by(stride).zip(signal) {
                    *x = value;
                }
                let mut out = initial.clone();
                MDCT48000_960.backward(&input, &mut out, &WINDOW120, OVERLAP, shift, stride);
                for library in &LIBRARIES {
                    let mut c_out = initial.clone();
                    // SAFETY: `input` holds `n2` coefficients with a distance of `stride`, and
                    // `c_out` holds `n2` samples and the overlap.
                    unsafe {
                        (library.mdct_backward)(
                            input.as_mut_ptr(),
                            c_out.as_mut_ptr(),
                            shift as i32,
                            stride as i32,
                        );
                    }
                    assert_eq!(out, c_out, "{n2} / {stride}, {} bits", library.bits);
                }
            });
        }
    }
}

#[test]
fn forward_mdct_matches_c() {
    compare_forward_with_c(SIG_SAT);
}

#[test]
fn forward_mdct_without_headroom_matches_c() {
    // A larger sample can overflow the sums before the FFT.
    compare_forward_with_c((1 << 30) - 1);
}

#[test]
fn forward_mdct_of_tones_that_wrap_matches_c() {
    for shift in 0..MDCT48000_960.kfft.len() {
        let n2 = MDCT48000_960.n >> (shift + 1);
        // C computes even and odd coefficients with different sums.
        for k in [n2 / 2, n2 / 2 - 1] {
            // The sum after the FFT passes 2^31 within these levels, and the coefficient then has
            // the wrong sign.
            let coefficients: Vec<i32> = (0..1200)
                .map(|i| tone(n2, k, (1 << (24 + shift)) + i))
                .map(|signal| forward_as_in_c(&signal, &vec![0; n2], shift, 1)[k])
                .collect();
            let is_positive = |x: &i32| *x > 0;
            assert_eq!(coefficients.first().map(is_positive), Some(true));
            assert_eq!(coefficients.last().map(is_positive), Some(false));
        }
    }
}

#[test]
fn backward_mdct_matches_c() {
    compare_backward_with_c(SIG_SAT);
}

#[test]
fn backward_mdct_of_values_that_wrap_matches_c() {
    compare_backward_with_c(i32::MAX - 1);
}
