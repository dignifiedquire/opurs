//! Compares the fixed-point arithmetic, math functions and tables of CELT with both libraries of C.
#![allow(unsafe_code, reason = "calls the C reference libraries")]

use std::{fmt::Debug, iter, ops::RangeInclusive, slice};

use libopus_sys as _;
use opurs::internals::fixed::{self, FAST_INT64, MDCT48000_960, PREEMPH48000, WINDOW120};
use proptest::{
    prelude::Rng,
    test_runner::{RngAlgorithm, TestRng},
};

/// A prime, so the inputs reach all values of the low bits.
const STEP: usize = 20_011;
const RANDOM_INPUTS: usize = 1_000_000;

/// Declares functions of C for the libraries with both prefixes.
macro_rules! c_libraries {
    ($(fn $function:ident($($argument:ident: $type:ty),*) -> $result:ty;)*) => {
        struct Library {
            bits: u32,
            $($function: unsafe extern "C" fn($($type),*) -> $result,)*
        }

        static LIBRARIES: [Library; 2] = [
            {
                unsafe extern "C" {
                    $(
                        #[link_name = concat!("fixed24_harness_", stringify!($function))]
                        fn $function($($argument: $type),*) -> $result;
                    )*
                }
                Library { bits: 24, $($function,)* }
            },
            {
                unsafe extern "C" {
                    $(
                        #[link_name = concat!("fixed16_harness_", stringify!($function))]
                        fn $function($($argument: $type),*) -> $result;
                    )*
                }
                Library { bits: 16, $($function,)* }
            },
        ];
    };
}

c_libraries! {
    fn fast_int64() -> i32;
    fn sig_shift() -> i32;
    fn norm_shift() -> i32;
    fn db_shift() -> i32;
    fn epsilon() -> i32;
    fn q15one() -> i16;
    fn q31one() -> i32;
    fn qconst16_float(x: f32, bits: i32) -> i16;
    fn qconst16_double(x: f64, bits: i32) -> i16;
    fn qconst32_float(x: f32, bits: i32) -> i32;
    fn qconst32_double(x: f64, bits: i32) -> i32;
    fn gconst_float(x: f32) -> i32;
    fn pshr32(a: i32, shift: i32) -> i32;
    fn pshr32_ovflw(a: i32, shift: i32) -> i32;
    fn vshr32(a: i32, shift: i32) -> i32;
    fn sround16(a: i32, shift: i32) -> i16;
    fn mult16_16(a: i16, b: i16) -> i32;
    fn mult16_16_q14(a: i16, b: i16) -> i32;
    fn mult16_16_q15(a: i16, b: i16) -> i32;
    fn mult16_16_p15(a: i16, b: i16) -> i32;
    fn mult16_32_q15(a: i16, b: i32) -> i32;
    fn mult16_32_q16(a: i16, b: i32) -> i32;
    fn mult16_32_p16(a: i16, b: i32) -> i32;
    fn mult32_32_q16(a: i32, b: i32) -> i32;
    fn mult32_32_q31(a: i32, b: i32) -> i32;
    fn mac16_32_q15(a: i32, b: i16, c: i32) -> i32;
    fn maxabs16(x: *const i16, len: i32) -> i32;
    fn maxabs32(x: *const i32, len: i32) -> i32;
    fn maxabs_res(x: *const u8, len: i32) -> i32;
    fn ilog2(x: i32) -> i32;
    fn zlog2(x: i32) -> i32;
    fn log2(x: i32) -> i16;
    fn log2_db(x: i32) -> i32;
    fn exp2_frac(x: i16) -> i32;
    fn exp2_db_frac(x: i32) -> i32;
    fn exp2(x: i16) -> i32;
    fn exp2_db(x: i32) -> i32;
    fn celt_frac_div32_q29(a: i32, b: i32) -> i32;
    fn celt_frac_div32(a: i32, b: i32) -> i32;
    fn rsqrt_norm(x: i32) -> i16;
    fn rsqrt_norm32(x: i32) -> i32;
    fn sqrt(x: i32) -> i32;
    fn sqrt32(x: i32) -> i32;
    fn cos_norm(x: i32) -> i16;
    fn rcp(x: i32) -> i32;
    fn rcp_norm32(x: i32) -> i32;
    fn atan_norm(x: i32) -> i32;
    fn atan2p_norm(y: i32, x: i32) -> i32;
    fn preemph() -> *const i16;
    fn window() -> *const i16;
    fn mdct_trig() -> *const i16;
    fn mdct_n() -> i32;
    fn mdct_maxshift() -> i32;
    fn fft_nfft(shift: i32) -> i32;
    fn fft_scale(shift: i32) -> i32;
    fn fft_scale_shift(shift: i32) -> i32;
    fn fft_shift(shift: i32) -> i32;
    fn fft_factors(shift: i32) -> *const i16;
    fn fft_bitrev(shift: i32) -> *const i16;
    fn fft_twiddles(shift: i32) -> *const i16;
}

/// Calls a function of both libraries, and compares the results with the one of opurs.
macro_rules! assert_matches_c {
    ($rust:expr, $function:ident($($argument:expr),*)) => {
        for library in &LIBRARIES {
            // SAFETY: the function takes numbers only. The library is complete and has no state.
            let c = unsafe { (library.$function)($($argument),*) };
            assert_eq!(
                $rust,
                c,
                "{} of {:?} with {} bits",
                stringify!($function),
                ($($argument,)*),
                library.bits
            );
        }
    };
}

fn setup_rng() -> TestRng {
    TestRng::deterministic_rng(RngAlgorithm::ChaCha)
}

/// Returns a random number with a random count of significant bits.
fn random32(rng: &mut TestRng) -> i32 {
    rng.next_u32().cast_signed() >> (rng.next_u32() % 32)
}

fn random16(rng: &mut TestRng) -> i16 {
    (rng.next_u32() as i16) >> (rng.next_u32() % 16)
}

fn limits32() -> Vec<i32> {
    let powers = (0..31).flat_map(|bit| {
        [-2, -1, 0, 1, 2]
            .into_iter()
            .flat_map(move |offset| [(1 << bit) + offset, -(1 << bit) + offset])
    });
    let ends = [i32::MIN, i32::MIN + 1, i32::MAX - 1, i32::MAX];
    powers.chain(ends).collect()
}

fn limits16() -> Vec<i16> {
    let limits = limits32().into_iter();
    limits.filter_map(|x| i16::try_from(x).ok()).collect()
}

/// Returns both ends of a range, every [`STEP`]th number, and limits and random numbers in it.
fn inputs32(range: RangeInclusive<i32>) -> Vec<i32> {
    const EDGE: usize = 1 << 16;
    let mut rng = setup_rng();
    let mut inputs: Vec<i32> = range.clone().take(EDGE).collect();
    inputs.extend(range.clone().rev().take(EDGE));
    inputs.extend(limits32().into_iter().filter(|x| range.contains(x)));
    inputs.extend(range.clone().step_by(STEP));
    let random = iter::repeat_with(|| random32(&mut rng)).take(RANDOM_INPUTS);
    inputs.extend(random.filter(|x| range.contains(x)));
    inputs
}

fn pairs<A: Copy, B: Copy>(
    a: &[A],
    b: &[B],
    mut random: impl FnMut(&mut TestRng) -> (A, B),
) -> Vec<(A, B)> {
    let mut rng = setup_rng();
    let limits = a.iter().flat_map(|&a| b.iter().map(move |&b| (a, b)));
    let mut pairs: Vec<_> = limits.collect();
    pairs.extend(iter::repeat_with(|| random(&mut rng)).take(RANDOM_INPUTS));
    pairs
}

fn pairs32() -> Vec<(i32, i32)> {
    pairs(&limits32(), &limits32(), |rng| {
        (random32(rng), random32(rng))
    })
}

fn fits<T: Into<i128>>(x: T) -> bool {
    i32::try_from(x.into()).is_ok()
}

fn assert_equal<T: PartialEq + Debug>(rust: &[T], c: *const T, table: &str) {
    // SAFETY: the C table has as many entries as the one of opurs. Both belong to the same mode.
    let c = unsafe { slice::from_raw_parts(c, rust.len()) };
    assert_eq!(rust, c, "{table}");
}

#[test]
fn width_matches_c() {
    assert_matches_c!(i32::from(FAST_INT64), fast_int64());
}

#[test]
fn formats_match_c() {
    assert_matches_c!(fixed::SIG_SHIFT, sig_shift());
    assert_matches_c!(fixed::NORM_SHIFT, norm_shift());
    assert_matches_c!(fixed::DB_SHIFT, db_shift());
    assert_matches_c!(fixed::EPSILON, epsilon());
    assert_matches_c!(fixed::Q15ONE, q15one());
    assert_matches_c!(fixed::Q31ONE, q31one());
}

#[test]
fn constants_match_c() {
    // C rounds constants with the suffix `f` to 24 bits first.
    const DOUBLE: i32 = fixed::qconst32(3.999999, 29);
    const FLOAT: i32 = fixed::qconst32(3.999999f32 as f64, 29);
    assert_ne!(DOUBLE, FLOAT);
    assert_matches_c!(DOUBLE, qconst32_double(3.999999, 29));
    assert_matches_c!(FLOAT, qconst32_float(3.999999, 29));
    for x in [-0.7, 0.0, 0.0069, 0.139, 0.25, 0.7, 0.85, 0.99, 0.999_96] {
        for bits in 0..=15 {
            assert_matches_c!(fixed::qconst16(x, bits as u32), qconst16_double(x, bits));
            let float = f64::from(x as f32);
            assert_matches_c!(
                fixed::qconst16(float, bits as u32),
                qconst16_float(x as f32, bits)
            );
        }
        for bits in 0..=31 {
            assert_matches_c!(fixed::qconst32(x, bits as u32), qconst32_double(x, bits));
            let float = f64::from(x as f32);
            assert_matches_c!(
                fixed::qconst32(float, bits as u32),
                qconst32_float(x as f32, bits)
            );
        }
        let gain = 100.0 * x as f32;
        assert_matches_c!(fixed::gconst(f64::from(gain)), gconst_float(gain));
    }
}

#[test]
fn shifts_match_c() {
    let mut inputs = limits32();
    let mut rng = setup_rng();
    inputs.extend(iter::repeat_with(|| random32(&mut rng)).take(10_000));
    for a in inputs {
        for shift in 0..31 {
            assert_matches_c!(fixed::pshr32_wrapping(a, shift), pshr32_ovflw(a, shift));
            if fits(i64::from(a) + (1i64 << shift >> 1)) {
                assert_matches_c!(fixed::pshr32(a, shift), pshr32(a, shift));
                assert_matches_c!(fixed::sround16(a, shift), sround16(a, shift));
            }
        }
        for shift in -31..32 {
            assert_matches_c!(fixed::vshr32(a, shift), vshr32(a, shift));
        }
    }
}

#[test]
fn products_of_16_bits_match_c() {
    let all: Vec<i16> = (i16::MIN..=i16::MAX).collect();
    for (a, b) in pairs(&all, &limits16(), |rng| (random16(rng), random16(rng))) {
        assert_matches_c!(fixed::mult16_16(a, b), mult16_16(a, b));
        assert_matches_c!(fixed::mult16_16_q14(a, b), mult16_16_q14(a, b));
        assert_matches_c!(fixed::mult16_16_q15(a, b), mult16_16_q15(a, b));
        assert_matches_c!(fixed::mult16_16_p15(a, b), mult16_16_p15(a, b));
    }
}

#[test]
fn products_of_16_and_32_bits_match_c() {
    for (a, b) in pairs(&limits16(), &limits32(), |rng| {
        (random16(rng), random32(rng))
    }) {
        let product = i64::from(a) * i64::from(b);
        if fits(product >> 15) {
            assert_matches_c!(fixed::mult16_32_q15(a, b), mult16_32_q15(a, b));
        }
        assert_matches_c!(fixed::mult16_32_q16(a, b), mult16_32_q16(a, b));
        assert_matches_c!(fixed::mult16_32_p16(a, b), mult16_32_p16(a, b));
        // C takes 31 bits for the second factor.
        let b = b >> 1;
        for sum in [0, 1, -1, 1 << 29, -(1 << 29), a.into(), b] {
            if fits(i64::from(sum) + (product >> 1 >> 15)) {
                assert_matches_c!(fixed::mac16_32_q15(sum, a, b), mac16_32_q15(sum, a, b));
            }
        }
    }
}

#[test]
fn products_of_32_bits_match_c() {
    for (a, b) in pairs32() {
        let product = i64::from(a) * i64::from(b);
        if fits(product >> 16) {
            assert_matches_c!(fixed::mult32_32_q16(a, b), mult32_32_q16(a, b));
        }
        // For a 32-bit CPU, C adds to twice this product in 32 bits.
        let is_defined = FAST_INT64 || fits(2 * i64::from(a >> 16) * i64::from(b >> 16));
        if fits(product >> 31) && is_defined {
            assert_matches_c!(fixed::mult32_32_q31(a, b), mult32_32_q31(a, b));
        }
    }
}

#[test]
fn maximums_match_c() {
    let mut rng = setup_rng();
    for len in (0..200).chain([960, 1920]) {
        for _ in 0..50 {
            let shift = rng.next_u32() % 16;
            let x16: Vec<i16> = (0..len).map(|_| rng.next_u32() as i16 >> shift).collect();
            // C does not define the absolute value of `i32::MIN`.
            let x32: Vec<i32> = (0..len)
                .map(|_| (rng.next_u32().cast_signed() >> (2 * shift)).max(-i32::MAX))
                .collect();
            for library in &LIBRARIES {
                let len = x16.len() as i32;
                let (max16, max32) = (fixed::maxabs16(&x16), fixed::maxabs32(&x32));
                // SAFETY: both arrays have `len` samples, and `maxabs_res` takes those of 32 bits
                // in the library with 24 bits, and those of 16 bits in the other one.
                unsafe {
                    assert_eq!(max16, (library.maxabs16)(x16.as_ptr(), len));
                    assert_eq!(max32, (library.maxabs32)(x32.as_ptr(), len));
                    let (max, res) = match library.bits {
                        24 => (max32, x32.as_ptr().cast()),
                        _ => (max16, x16.as_ptr().cast()),
                    };
                    assert_eq!(max, (library.maxabs_res)(res, len));
                }
            }
        }
    }
    assert_eq!(fixed::maxabs16(&[i16::MIN]), 32768);
}

#[test]
fn logarithms_match_c() {
    for x in inputs32(i32::MIN..=i32::MAX) {
        // C does not define the number of leading zeros of 0.
        if x != 0 {
            assert_matches_c!(fixed::ilog2(x), ilog2(x));
        }
        assert_matches_c!(fixed::zlog2(x), zlog2(x));
        assert_matches_c!(fixed::log2(x), log2(x));
        assert_matches_c!(fixed::log2_db(x), log2_db(x));
    }
}

#[test]
fn powers_match_c() {
    for x in 0..=1 << 24 {
        assert_matches_c!(fixed::exp2_db_frac(x), exp2_db_frac(x));
    }
    for x in i16::MIN..=i16::MAX {
        assert_matches_c!(i32::from(fixed::exp2_frac(x)), exp2_frac(x));
        assert_matches_c!(fixed::exp2(x), exp2(x));
    }
    // C overflows if it rounds larger numbers.
    for x in inputs32(i32::MIN..=i32::MAX - (1 << 13)) {
        assert_matches_c!(fixed::exp2_db_frac(x), exp2_db_frac(x));
        assert_matches_c!(fixed::exp2_db(x), exp2_db(x));
    }
}

#[test]
fn roots_match_c() {
    for x in 0..1 << 16 {
        assert_matches_c!(fixed::rsqrt_norm(x), rsqrt_norm(x));
    }
    // C overflows if it subtracts 32768 from smaller numbers.
    for x in inputs32(i32::MIN + 32768..=i32::MAX) {
        assert_matches_c!(fixed::rsqrt_norm(x), rsqrt_norm(x));
    }
    for x in inputs32(i32::MIN..=i32::MAX) {
        assert_matches_c!(fixed::rsqrt_norm32(x), rsqrt_norm32(x));
        assert_matches_c!(fixed::sqrt(x), sqrt(x));
        assert_matches_c!(fixed::sqrt32(x), sqrt32(x));
    }
}

#[test]
fn cosines_match_c() {
    for x in -(1 << 17)..=1 << 17 {
        assert_matches_c!(fixed::cos_norm(x), cos_norm(x));
    }
    for x in inputs32(i32::MIN..=i32::MAX) {
        assert_matches_c!(fixed::cos_norm(x), cos_norm(x));
    }
}

#[test]
fn reciprocals_match_c() {
    for range in [i32::MIN..=-1, 1..=i32::MAX] {
        for x in inputs32(range) {
            assert_matches_c!(fixed::rcp(x), rcp(x));
        }
    }
    // For the other numbers, a sum of 32 bits overflows in C.
    let end = if FAST_INT64 { 1 << 30 } else { 1_073_709_056 };
    for range in [
        i32::MIN..=-629_014_529,
        0..=852_067_440,
        931_004_416..=end - 1,
        1 << 30..=i32::MAX,
    ] {
        for x in inputs32(range) {
            assert_matches_c!(fixed::rcp_norm32(x), rcp_norm32(x));
        }
    }
}

#[test]
fn quotients_match_c() {
    for (a, b) in pairs32() {
        // C shifts `a` as `b`, which then has 30 bits, and overflows if it rounds a larger `a`.
        if b > 0 && fixed::vshr32(a, fixed::ilog2(b) - 29) <= i32::MAX - 2 {
            assert_matches_c!(fixed::frac_div32_q29(a, b), celt_frac_div32_q29(a, b));
            assert_matches_c!(fixed::frac_div32(a, b), celt_frac_div32(a, b));
        }
    }
}

#[test]
fn arctangents_match_c() {
    // For the other numbers, a sum of 32 bits overflows in C.
    let first = if FAST_INT64 {
        2_035_477_610
    } else {
        2_035_477_611
    };
    for range in [
        i32::MIN..=-2_035_477_610,
        -(1 << 30)..=1 << 30,
        first..=i32::MAX,
    ] {
        for x in inputs32(range) {
            assert_matches_c!(fixed::atan_norm(x), atan_norm(x));
        }
    }
    for (y, x) in pairs32() {
        if y >= 0 && x >= 0 {
            assert_matches_c!(fixed::atan2p_norm(y, x), atan2p_norm(y, x));
        }
    }
}

#[test]
fn tables_match_c() {
    let mdct = &MDCT48000_960;
    let trig = mdct.trig.concat();
    assert_eq!(trig.len(), 1800);
    assert_matches_c!(mdct.n as i32, mdct_n());
    assert_matches_c!(mdct.maxshift, mdct_maxshift());
    for library in &LIBRARIES {
        // SAFETY: these functions only return tables of the mode for 48 kHz.
        let (preemph, window, mdct_trig) = unsafe {
            (
                (library.preemph)(),
                (library.window)(),
                (library.mdct_trig)(),
            )
        };
        assert_equal(&PREEMPH48000, preemph, "pre-emphasis");
        assert_equal(&WINDOW120, window, "window");
        assert_equal(&trig, mdct_trig, "twiddles of the MDCT");
    }
    for (shift, fft) in (0..).zip(mdct.kfft) {
        assert_matches_c!(fft.nfft as i32, fft_nfft(shift));
        assert_matches_c!(i32::from(fft.scale), fft_scale(shift));
        assert_matches_c!(fft.scale_shift, fft_scale_shift(shift));
        assert_matches_c!(fft.shift, fft_shift(shift));
        let factors: Vec<_> = fft
            .factors
            .iter()
            .flat_map(|&(p, m)| [p as i16, m as i16])
            .collect();
        let twiddles: Vec<_> = fft.twiddles.iter().flat_map(|c| [c.re, c.im]).collect();
        assert_eq!((fft.bitrev.len(), twiddles.len()), (fft.nfft, 960));
        for library in &LIBRARIES {
            // SAFETY: `shift` is one of the four transforms of the mode.
            let (c_factors, bitrev, c_twiddles) = unsafe {
                (
                    (library.fft_factors)(shift),
                    (library.fft_bitrev)(shift),
                    (library.fft_twiddles)(shift),
                )
            };
            assert_equal(&factors, c_factors, "factors");
            assert_equal(fft.bitrev, bitrev, "bit reversal");
            assert_equal(&twiddles, c_twiddles, "twiddles of the FFT");
        }
    }
}
