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

fn complex(x: &[i32]) -> Vec<Complex<i32>> {
    x.chunks_exact(2)
        .map(|x| Complex::new(x[0], x[1]))
        .collect()
}

#[test]
fn fft_in_place_matches_c() {
    for (shift, fft) in MDCT48000_960.kfft.iter().enumerate() {
        for downshift in 0..=MAX_DOWNSHIFT {
            // The MDCT shifts no numbers with a larger modulus, and their rounding can overflow.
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

fn compare_forward_with_c(limit: i32) {
    let mut rng = setup_rng();
    for shift in 0..MDCT48000_960.kfft.len() {
        let n2 = MDCT48000_960.n >> (shift + 1);
        for stride in STRIDES {
            let initial = noise(&mut rng, n2 * stride, i32::MAX);
            for_each_signal(n2 + OVERLAP, [-limit, limit], |signal| {
                let mut out = initial.clone();
                MDCT48000_960.forward(signal, &mut out, &WINDOW120, OVERLAP, shift, stride);
                for library in &LIBRARIES {
                    let mut input = signal.to_vec();
                    let mut c_out = initial.clone();
                    // SAFETY: `input` holds `n2` samples and the overlap, and `c_out` holds `n2`
                    // coefficients with a distance of `stride`.
                    unsafe {
                        (library.mdct_forward)(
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
fn backward_mdct_matches_c() {
    compare_backward_with_c(SIG_SAT);
}

#[test]
fn backward_mdct_of_values_that_wrap_matches_c() {
    compare_backward_with_c(i32::MAX - 1);
}
