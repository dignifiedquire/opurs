//! Compares the fixed-point pitch search, LPC and comb filter of CELT with both libraries of C.
#![allow(unsafe_code, reason = "calls the C reference libraries")]

use std::{
    array,
    f64::consts::{PI, TAU},
};

use libopus_sys as _;
use opurs::internals::{
    Tapset,
    fixed::{self, CombTaps, Q15ONE, SIG_SAT, WINDOW120},
};
use proptest::{
    prelude::Rng,
    test_runner::{RngAlgorithm, TestRng},
};

// Upstream C: celt/celt_lpc.h:CELT_LPC_ORDER
const LPC_ORDER: usize = 24;
// Upstream C: celt/celt.h:COMBFILTER_MAXPERIOD
const MAX_PERIOD: usize = 1024;
// Upstream C: celt/celt.h:COMBFILTER_MINPERIOD
const MIN_PERIOD: usize = 15;
const OVERLAP: usize = WINDOW120.len();
const FRAMES: [usize; 4] = [120, 240, 480, 960];
/// The length of the input and the longest lag of each pitch search of the codec.
///
/// The first one is that of the concealment, and the others belong to the sizes of a frame.
const PITCH_SEARCHES: [(usize, usize); 5] =
    [(1328, 620), (120, 979), (240, 979), (480, 979), (960, 979)];
/// The prediction error at which the codec stops to refine the LPC coefficients, in Q31.
const MIN_ERROR: i32 = fixed::qconst32(0.001f32 as f64, 31);
/// The value of outputs and scratch memory before a call.
const STALE: i32 = 0x5a5a_a5a5;

struct Library {
    bits: u32,
    xcorr_kernel: unsafe extern "C" fn(x: *const i16, y: *const i16, sum: *mut i32, len: i32),
    inner_prod: unsafe extern "C" fn(x: *const i16, y: *const i16, n: i32) -> i32,
    dual_inner_prod: unsafe extern "C" fn(
        x: *const i16,
        y01: *const i16,
        y02: *const i16,
        n: i32,
        xy1: *mut i32,
        xy2: *mut i32,
    ),
    pitch_xcorr: unsafe extern "C" fn(
        x: *const i16,
        y: *const i16,
        xcorr: *mut i32,
        len: i32,
        max_pitch: i32,
        arch: i32,
    ) -> i32,
    pitch_downsample: unsafe extern "C" fn(
        x: *const *mut i32,
        x_lp: *mut i16,
        len: i32,
        channels: i32,
        factor: i32,
        arch: i32,
    ),
    pitch_search: unsafe extern "C" fn(
        x_lp: *const i16,
        y: *mut i16,
        len: i32,
        max_pitch: i32,
        pitch: *mut i32,
        arch: i32,
    ),
    remove_doubling: unsafe extern "C" fn(
        x: *mut i16,
        maxperiod: i32,
        minperiod: i32,
        n: i32,
        t0: *mut i32,
        prev_period: i32,
        prev_gain: i16,
        arch: i32,
    ) -> i16,
    lpc: unsafe extern "C" fn(lpc: *mut i16, ac: *const i32, p: i32, min_error: i32),
    fir: unsafe extern "C" fn(
        x: *const i16,
        num: *const i16,
        y: *mut i16,
        n: i32,
        ord: i32,
        arch: i32,
    ),
    iir: unsafe extern "C" fn(
        x: *const i32,
        den: *const i16,
        y: *mut i32,
        n: i32,
        ord: i32,
        mem: *mut i16,
        arch: i32,
    ),
    autocorr: unsafe extern "C" fn(
        x: *const i16,
        ac: *mut i32,
        window: *const i16,
        overlap: i32,
        lag: i32,
        n: i32,
        arch: i32,
    ) -> i32,
    comb_filter: unsafe extern "C" fn(
        y: *mut i32,
        x: *mut i32,
        t0: i32,
        t1: i32,
        n: i32,
        g0: i16,
        g1: i16,
        tapset0: i32,
        tapset1: i32,
        window: *const i16,
        overlap: i32,
        arch: i32,
    ),
}

macro_rules! library {
    ($prefix:literal, $bits:literal) => {{
        unsafe extern "C" {
            #[link_name = concat!($prefix, "harness_xcorr_kernel")]
            fn xcorr_kernel(x: *const i16, y: *const i16, sum: *mut i32, len: i32);
            #[link_name = concat!($prefix, "harness_inner_prod")]
            fn inner_prod(x: *const i16, y: *const i16, n: i32) -> i32;
            #[link_name = concat!($prefix, "harness_dual_inner_prod")]
            fn dual_inner_prod(
                x: *const i16,
                y01: *const i16,
                y02: *const i16,
                n: i32,
                xy1: *mut i32,
                xy2: *mut i32,
            );
            #[link_name = concat!($prefix, "celt_pitch_xcorr_c")]
            fn pitch_xcorr(
                x: *const i16,
                y: *const i16,
                xcorr: *mut i32,
                len: i32,
                max_pitch: i32,
                arch: i32,
            ) -> i32;
            #[link_name = concat!($prefix, "pitch_downsample")]
            fn pitch_downsample(
                x: *const *mut i32,
                x_lp: *mut i16,
                len: i32,
                channels: i32,
                factor: i32,
                arch: i32,
            );
            #[link_name = concat!($prefix, "pitch_search")]
            fn pitch_search(
                x_lp: *const i16,
                y: *mut i16,
                len: i32,
                max_pitch: i32,
                pitch: *mut i32,
                arch: i32,
            );
            #[link_name = concat!($prefix, "remove_doubling")]
            fn remove_doubling(
                x: *mut i16,
                maxperiod: i32,
                minperiod: i32,
                n: i32,
                t0: *mut i32,
                prev_period: i32,
                prev_gain: i16,
                arch: i32,
            ) -> i16;
            #[link_name = concat!($prefix, "_celt_lpc")]
            fn lpc(lpc: *mut i16, ac: *const i32, p: i32, min_error: i32);
            #[link_name = concat!($prefix, "celt_fir_c")]
            fn fir(x: *const i16, num: *const i16, y: *mut i16, n: i32, ord: i32, arch: i32);
            #[link_name = concat!($prefix, "celt_iir")]
            fn iir(
                x: *const i32,
                den: *const i16,
                y: *mut i32,
                n: i32,
                ord: i32,
                mem: *mut i16,
                arch: i32,
            );
            #[link_name = concat!($prefix, "_celt_autocorr")]
            fn autocorr(
                x: *const i16,
                ac: *mut i32,
                window: *const i16,
                overlap: i32,
                lag: i32,
                n: i32,
                arch: i32,
            ) -> i32;
            #[link_name = concat!($prefix, "comb_filter")]
            fn comb_filter(
                y: *mut i32,
                x: *mut i32,
                t0: i32,
                t1: i32,
                n: i32,
                g0: i16,
                g1: i16,
                tapset0: i32,
                tapset1: i32,
                window: *const i16,
                overlap: i32,
                arch: i32,
            );
        }
        Library {
            bits: $bits,
            xcorr_kernel,
            inner_prod,
            dual_inner_prod,
            pitch_xcorr,
            pitch_downsample,
            pitch_search,
            remove_doubling,
            lpc,
            fir,
            iir,
            autocorr,
            comb_filter,
        }
    }};
}

static LIBRARIES: [Library; 2] = [library!("fixed24_", 24), library!("fixed16_", 16)];

fn setup_rng() -> TestRng {
    TestRng::deterministic_rng(RngAlgorithm::ChaCha)
}

/// Returns a random number in the range `0..n`.
fn below(rng: &mut TestRng, n: usize) -> usize {
    ((u64::from(rng.next_u32()) * n as u64) >> 32) as usize
}

fn pick<T: Copy>(rng: &mut TestRng, values: &[T]) -> T {
    values[below(rng, values.len())]
}

/// Returns a random number in the range `-1.0..1.0`.
fn random(rng: &mut TestRng) -> f64 {
    f64::from(rng.next_u32().cast_signed()) / 2f64.powi(31)
}

/// Returns a random level from 1 to `limit`, with each power of 2 as likely as the others.
fn level(rng: &mut TestRng, limit: f64) -> f64 {
    match below(rng, 4) {
        0 => limit,
        _ => limit.powf(f64::from(rng.next_u32()) / f64::from(u32::MAX)),
    }
}

/// Returns a random signal of one of several kinds, with a magnitude of at most 1.
fn random_shape(rng: &mut TestRng, len: usize) -> Vec<f64> {
    let period = 2.0 * 600f64.powf(random(rng).abs());
    let phase = random(rng);
    let position = move |i: usize| (i as f64 / period + phase).rem_euclid(1.0);
    let sine = move |i: usize| (TAU * position(i)).sin();
    let noise = 10f64.powf(-5.0 * random(rng).abs());
    match below(rng, 11) {
        0 => vec![0.0; len],
        1 => vec![random(rng).signum(); len],
        2 => {
            let mut impulses = vec![0.0; len];
            for _ in 0..1 + below(rng, 3) {
                impulses[below(rng, len)] = random(rng).signum();
            }
            impulses
        }
        3 => (0..len).map(|_| random(rng)).collect(),
        4 => (0..len).map(|_| random(rng).signum()).collect(),
        5 => (0..len).map(sine).collect(),
        6 => (0..len).map(|i| sine(i).signum()).collect(),
        7 => (0..len).map(|i| (-8.0 * position(i)).exp()).collect(),
        8 => (0..len)
            .map(|i| 0.4 * sine(i) + 0.3 * sine(2 * i) + 0.2 * sine(3 * i) + 0.1 * random(rng))
            .collect(),
        9 => (0..len)
            .map(|i| {
                0.5 * sine(i) + 0.4 * (TAU * 0.003 * i as f64).cos() + 0.1 * noise * random(rng)
            })
            .collect(),
        _ => {
            let mut low = 0.0;
            (0..len)
                .map(|i| {
                    low += 0.05 * (random(rng) - low);
                    if i < len / 2 { 0.01 * low } else { low }
                })
                .collect()
        }
    }
}

fn random_i16(rng: &mut TestRng, len: usize, limit: i32) -> Vec<i16> {
    let level = level(rng, f64::from(limit));
    let shape = random_shape(rng, len);
    shape.iter().map(|x| (level * x).round() as i16).collect()
}

fn random_i32(rng: &mut TestRng, len: usize, limit: i32) -> Vec<i32> {
    let level = level(rng, f64::from(limit));
    let shape = random_shape(rng, len);
    shape.iter().map(|x| (level * x).round() as i32).collect()
}

/// Returns the largest magnitude whose inner product over `len` values fits in 32 bits.
fn inner_prod_limit(len: usize) -> i32 {
    (f64::from(i32::MAX) / len.max(1) as f64)
        .sqrt()
        .min(32767.0) as i32
}

#[test]
fn inner_products_match_c() {
    let mut rng = setup_rng();
    let lengths = (0..70).chain([120, 240, 332, 480, 664, 960, 1000, 1024]);
    for n in lengths {
        for _ in 0..30 {
            let limit = inner_prod_limit(n);
            let [x, y01, y02] = array::from_fn(|_| random_i16(&mut rng, n.max(1), limit));
            let xy = fixed::inner_prod(&x, &y01, n);
            let dual = fixed::dual_inner_prod(&x, &y01, &y02, n);
            for library in &LIBRARIES {
                let mut dual_c = (STALE, STALE);
                // SAFETY: each vector holds `n` values, and the two outputs are live locals.
                let c = unsafe {
                    (library.dual_inner_prod)(
                        x.as_ptr(),
                        y01.as_ptr(),
                        y02.as_ptr(),
                        n as i32,
                        &raw mut dual_c.0,
                        &raw mut dual_c.1,
                    );
                    (library.inner_prod)(x.as_ptr(), y01.as_ptr(), n as i32)
                };
                assert_eq!((xy, dual), (c, dual_c), "{n} values, {} bits", library.bits);
            }
        }
    }
}

#[test]
fn xcorr_kernel_matches_c() {
    let mut rng = setup_rng();
    for len in (3..70).chain([240, 332, 480, 664, 1000, 1024]) {
        for _ in 0..30 {
            // The sums start with a value of their own, and one more product keeps them in range.
            let limit = inner_prod_limit(len + 1);
            let x = random_i16(&mut rng, len, limit);
            let y = random_i16(&mut rng, len + 3, limit);
            let start: [i32; 4] =
                array::from_fn(|_| (random(&mut rng) * f64::from(limit * limit)) as i32);
            let mut sum = start;
            fixed::xcorr_kernel(&x, &y, &mut sum, len);
            for library in &LIBRARIES {
                let mut sum_c = start;
                // SAFETY: `x` holds `len` values, `y` three more, and `sum_c` four.
                unsafe {
                    (library.xcorr_kernel)(x.as_ptr(), y.as_ptr(), sum_c.as_mut_ptr(), len as i32);
                }
                assert_eq!(sum, sum_c, "{len} values, {} bits", library.bits);
            }
        }
    }
}

#[test]
fn pitch_xcorr_matches_c() {
    let mut rng = setup_rng();
    let searches = PITCH_SEARCHES.map(|(len, max_pitch)| (len >> 2, max_pitch >> 2));
    let small = (1..14).flat_map(|max_pitch| [3, 4, 5, 30, 97].map(|len| (len, max_pitch)));
    for (len, max_pitch) in searches.into_iter().chain(small) {
        for _ in 0..30 {
            let limit = inner_prod_limit(len);
            let x = random_i16(&mut rng, len, limit);
            let y = random_i16(&mut rng, len + max_pitch - 1, limit);
            let mut xcorr = vec![STALE; max_pitch];
            let max = fixed::pitch_xcorr(&x, &y, &mut xcorr, len);
            for library in &LIBRARIES {
                let mut xcorr_c = vec![STALE; max_pitch];
                // SAFETY: `x` holds `len` values, `y` one less than `len + max_pitch`, and
                // `xcorr_c` holds `max_pitch`.
                let max_c = unsafe {
                    (library.pitch_xcorr)(
                        x.as_ptr(),
                        y.as_ptr(),
                        xcorr_c.as_mut_ptr(),
                        len as i32,
                        max_pitch as i32,
                        0,
                    )
                };
                assert_eq!(max, max_c, "{len} values, {} bits", library.bits);
                assert_eq!(xcorr, xcorr_c, "{len} values, {} bits", library.bits);
            }
        }
    }
}

/// Returns the autocorrelation of `x` and its scale, after checking that C finds the same.
fn autocorrelation_like_c(x: &[i16], overlap: usize, lag: usize) -> (Vec<i32>, i32) {
    let n = x.len();
    let mut ac = vec![STALE; lag + 1];
    let mut scratch = vec![STALE as i16; n];
    let window = (overlap > 0).then_some(&WINDOW120[..]);
    let shift = fixed::autocorrelation(x, &mut ac, window, overlap, lag, &mut scratch);
    for library in &LIBRARIES {
        let mut ac_c = vec![STALE; lag + 1];
        // SAFETY: `x` holds `n` samples, the window has at least `overlap` values, and `ac_c`
        // holds `lag + 1`.
        let shift_c = unsafe {
            (library.autocorr)(
                x.as_ptr(),
                ac_c.as_mut_ptr(),
                WINDOW120.as_ptr(),
                overlap as i32,
                lag as i32,
                n as i32,
                0,
            )
        };
        let case = format!("{n} samples, lag {lag}, {} bits", library.bits);
        assert_eq!((&ac, shift), (&ac_c, shift_c), "{case}");
    }
    (ac, shift)
}

/// Returns the LPC coefficients for `ac`, after checking that C finds the same.
fn lpc_like_c(ac: &[i32], order: usize, min_error: i32) -> Vec<i16> {
    let mut lpc = vec![STALE as i16; order];
    fixed::compute_lpc(&mut lpc, ac, min_error);
    for library in &LIBRARIES {
        let mut lpc_c = vec![STALE as i16; order];
        // SAFETY: `ac` holds `order + 1` values, and `lpc_c` holds `order`.
        unsafe { (library.lpc)(lpc_c.as_mut_ptr(), ac.as_ptr(), order as i32, min_error) };
        assert_eq!(lpc, lpc_c, "{ac:?}, {} bits", library.bits);
    }
    lpc
}

/// Adds the noise floor and the lag window of the concealment.
// Upstream C: celt/celt_decoder.c:celt_decode_lost
fn stabilize(ac: &mut [i32]) {
    ac[0] += ac[0] >> 13;
    for (i, ac) in (0i32..).zip(ac).skip(1) {
        *ac -= fixed::mult16_32_q15((2 * i * i) as i16, *ac);
    }
}

#[test]
fn autocorrelation_and_lpc_match_c() {
    let mut rng = setup_rng();
    let mut scales = vec![];
    for round in 0..6000 {
        let (n, overlap, lag) = match round % 3 {
            // The concealment.
            0 => (MAX_PERIOD, OVERLAP, LPC_ORDER),
            // The downsampled input of the pitch search.
            1 => (pick(&mut rng, &[1024, 992, 752, 632, 572]), 0, 4),
            _ => {
                let lag = below(&mut rng, LPC_ORDER + 1);
                let n = 2 * OVERLAP + below(&mut rng, 800);
                (n, pick(&mut rng, &[0, 8, 60, OVERLAP]), lag)
            }
        };
        let x = random_i16(&mut rng, n, 32768);
        let (mut ac, scale) = autocorrelation_like_c(&x, overlap, lag);
        scales.push(scale);
        if lag == 0 {
            continue;
        }
        // Without this, a constant signal overflows the 32-bit products.
        stabilize(&mut ac);
        for min_error in [MIN_ERROR, 0] {
            lpc_like_c(&ac, lag, min_error);
        }
    }
    assert_eq!(scales.iter().min(), Some(&-28));
    assert!(
        scales.iter().max() >= Some(&10),
        "{:?}",
        scales.iter().max()
    );
}

/// Returns the autocorrelation of noise in a few bands, over a noise floor of -48 or -54 dB.
///
/// The bands keep away from 0 Hz, where the prediction would be good enough to overflow the 32-bit
/// products. The codec prevents that with a floor of -39 dB.
fn band_limited_autocorrelation(rng: &mut TestRng, order: usize) -> Vec<i32> {
    let mut ac = vec![0.0; order + 1];
    for _ in 0..1 + below(rng, 3) {
        let center = PI * (0.1 + 0.9 * random(rng).abs());
        let width = 0.5 * PI * random(rng).powi(2);
        let level = level(rng, 1e4);
        for (lag, ac) in ac.iter_mut().enumerate() {
            let x = lag as f64 * width;
            let smoothing = if lag == 0 { 1.0 } else { x.sin() / x };
            *ac += level * smoothing * (lag as f64 * center).cos();
        }
    }
    let scale = f64::from((1 << 28) + below(rng, (1 << 28) - (1 << 16)) as i32) / ac[0];
    let mut ac: Vec<i32> = ac.iter().map(|x| (scale * x) as i32).collect();
    ac[0] += ac[0] >> if fixed::FAST_INT64 { 18 } else { 16 };
    ac
}

#[test]
fn lpc_with_large_coefficients_matches_c() {
    let mut rng = setup_rng();
    let mut expanded = 0;
    for _ in 0..20_000 {
        let any = 1 + below(&mut rng, LPC_ORDER);
        let order = pick(&mut rng, &[4, LPC_ORDER, any]);
        let ac = band_limited_autocorrelation(&mut rng, order);
        let lpc = lpc_like_c(&ac, order, MIN_ERROR);
        // The bandwidth expansion ends just below the limit of 16 bits.
        expanded += i32::from(lpc.iter().any(|x| x.unsigned_abs() > 32_000));
    }
    assert!(expanded > 100, "{expanded}");
}

/// Returns LPC coefficients that cannot overflow a filter, as the concealment guarantees.
fn random_lpc(rng: &mut TestRng) -> [i16; LPC_ORDER] {
    let lpc: [i16; LPC_ORDER] = if below(rng, 2) == 0 {
        array::from_fn(|_| (32767.0 * random(rng)) as i16)
    } else {
        let mut lpc = [0; LPC_ORDER];
        let x = random_i16(rng, MAX_PERIOD, 32767);
        let mut ac = [0; LPC_ORDER + 1];
        let mut scratch = [0; MAX_PERIOD];
        fixed::autocorrelation(&x, &mut ac, None, 0, LPC_ORDER, &mut scratch);
        fixed::compute_lpc(&mut lpc, &ac, MIN_ERROR);
        lpc
    };
    // The sum with the weight of the sample itself, 1 in Q12, is below 65535.
    let sum: i32 = lpc.iter().map(|&x| i32::from(x).abs()).sum();
    let scale = f64::from(65_535 - 4096 - LPC_ORDER as i32) / f64::from(sum.max(1));
    lpc.map(|x| (f64::from(x) * scale.min(1.0)) as i16)
}

#[test]
fn fir_matches_c() {
    let mut rng = setup_rng();
    for round in 0..3000 {
        let n = match round % 3 {
            0 => MAX_PERIOD,
            1 => below(&mut rng, 32),
            _ => below(&mut rng, MAX_PERIOD),
        };
        let x = random_i16(&mut rng, LPC_ORDER + n, 32768);
        let num = random_lpc(&mut rng);
        let mut y = vec![STALE as i16; n];
        fixed::fir::<LPC_ORDER>(&x, &num, &mut y);
        for library in &LIBRARIES {
            let mut y_c = vec![STALE as i16; n];
            // SAFETY: `x` holds `LPC_ORDER` samples before the first one of `n`, `num` holds
            // `LPC_ORDER` weights, and `y_c` holds `n` samples.
            unsafe {
                (library.fir)(
                    x[LPC_ORDER..].as_ptr(),
                    num.as_ptr(),
                    y_c.as_mut_ptr(),
                    n as i32,
                    LPC_ORDER as i32,
                    0,
                );
            }
            assert_eq!(y, y_c, "{n} samples, {} bits", library.bits);
        }
    }
}

#[test]
fn iir_matches_c() {
    // Upstream C: celt/arch.h:SIG_SHIFT
    const LIMIT: i32 = 32767 << fixed::SIG_SHIFT;
    let mut rng = setup_rng();
    let (mut is_saturated, mut is_cut) = (false, false);
    for round in 0..3000 {
        let n = match round % 2 {
            0 => pick(&mut rng, &FRAMES) + OVERLAP,
            _ => LPC_ORDER + 4 * below(&mut rng, 10),
        };
        let x = random_i32(&mut rng, n, LIMIT);
        let den = random_lpc(&mut rng);
        let mut start: [i16; LPC_ORDER] =
            random_i16(&mut rng, LPC_ORDER, 32768).try_into().unwrap();
        start[below(&mut rng, LPC_ORDER)] = pick(&mut rng, &[0, i16::MIN, i16::MAX]);

        let (mut out, mut mem) = (x.clone(), start);
        let mut scratch = vec![STALE as i16; n + LPC_ORDER];
        fixed::iir::<LPC_ORDER>(&mut out, n, &den, &mut mem, &mut scratch);
        is_saturated |= out
            .iter()
            .any(|x| x.abs() > LIMIT + (1 << fixed::SIG_SHIFT));
        is_cut |= (out.iter().rev().zip(mem)).any(|(&x, mem)| x != i32::from(mem));
        for library in &LIBRARIES {
            let (mut out_c, mut mem_c) = (x.clone(), start);
            // SAFETY: `out_c` holds `n` samples, and C reads each of them before it writes it.
            // `den` and `mem_c` hold `LPC_ORDER` values.
            unsafe {
                (library.iir)(
                    out_c.as_ptr(),
                    den.as_ptr(),
                    out_c.as_mut_ptr(),
                    n as i32,
                    LPC_ORDER as i32,
                    mem_c.as_mut_ptr(),
                    0,
                );
            }
            let case = format!("{n} samples, {} bits", library.bits);
            assert_eq!((&out, mem), (&out_c, mem_c), "{case}");
        }
    }
    assert!(is_saturated && is_cut);
}

/// Returns the downsampled mix of the channels, after checking that C finds the same.
fn pitch_downsample_like_c(x: &[Vec<i32>], len: usize, factor: usize) -> Vec<i16> {
    let channels: Vec<&[i32]> = x.iter().map(Vec::as_slice).collect();
    let mut x_lp = vec![STALE as i16; len];
    let mut scratch = vec![STALE; len.div_ceil(2)];
    fixed::pitch_downsample(&channels, &mut x_lp, len, factor, &mut scratch);
    for library in &LIBRARIES {
        let mut x_lp_c = vec![STALE as i16; len];
        let channels: Vec<*mut i32> = x.iter().map(|x| x.as_ptr().cast_mut()).collect();
        // SAFETY: each channel holds `len * factor` samples, which C only reads, and `x_lp_c`
        // holds `len`.
        unsafe {
            (library.pitch_downsample)(
                channels.as_ptr(),
                x_lp_c.as_mut_ptr(),
                len as i32,
                channels.len() as i32,
                factor as i32,
                0,
            );
        }
        let case = format!("{} channels, {} bits", x.len(), library.bits);
        assert_eq!(x_lp, x_lp_c, "{case}");
    }
    x_lp
}

/// Returns one or two channels, related or independent.
fn random_channels(rng: &mut TestRng, len: usize) -> Vec<Vec<i32>> {
    let first = random_i32(rng, len, SIG_SAT);
    match below(rng, 4) {
        0 | 1 => vec![first],
        2 => {
            let second = first.iter().map(|x| -(x / 2)).collect();
            vec![first, second]
        }
        _ => {
            let second = random_i32(rng, len, SIG_SAT);
            vec![first, second]
        }
    }
}

#[test]
fn pitch_downsample_matches_c() {
    let mut rng = setup_rng();
    for round in 0..3000 {
        let len = match round % 2 {
            0 => pick(&mut rng, &[1024, 992, 752, 632, 572]),
            _ => 7 + below(&mut rng, 300),
        };
        let factor = pick(&mut rng, &[2, 4]);
        let x = random_channels(&mut rng, len * factor);
        pitch_downsample_like_c(&x, len, factor);
    }
}

/// Returns the lag with the best correlation, after checking that C finds the same.
fn pitch_search_like_c(x_lp: &[i16], y: &[i16], len: usize, max_pitch: usize) -> usize {
    let mut scratch = vec![STALE; (len >> 2) + ((len + max_pitch) >> 2) + (max_pitch >> 1)];
    let pitch = fixed::pitch_search(x_lp, y, len, max_pitch, &mut scratch);
    for library in &LIBRARIES {
        let (mut y_c, mut pitch_c) = (y.to_vec(), -1);
        // SAFETY: `x_lp` holds `len / 2` samples, and `y_c` holds `(len + max_pitch) / 2`.
        // `pitch_c` is a live local.
        unsafe {
            (library.pitch_search)(
                x_lp.as_ptr(),
                y_c.as_mut_ptr(),
                len as i32,
                max_pitch as i32,
                &raw mut pitch_c,
                0,
            );
        }
        let case = format!("{len} samples, {} bits", library.bits);
        assert_eq!(pitch as i32, pitch_c, "{case}");
    }
    pitch
}

#[test]
fn pitch_search_matches_c() {
    let mut rng = setup_rng();
    for round in 0..3000 {
        let (len, max_pitch) = pick(&mut rng, &PITCH_SEARCHES);
        let samples = (len + max_pitch).div_ceil(2);
        if round % 2 == 0 {
            let x = random_channels(&mut rng, 2 * samples);
            let y = pitch_downsample_like_c(&x, samples, 2);
            pitch_search_like_c(&y[samples - len / 2..], &y, len, max_pitch);
            continue;
        }
        // The search scales by the largest value it finds in the even samples.
        let mut x = random_i16(&mut rng, len / 2, 32767);
        let mut y = random_i16(&mut rng, samples, 32767);
        let max = x.iter().chain(&y).map(|x| x.abs()).max().unwrap();
        (x[0], y[0]) = (max, max);
        pitch_search_like_c(&x, &y, len, max_pitch);
    }
}

/// Returns the gain and the period, after checking that C finds the same.
fn remove_doubling_like_c(
    x: &[i16],
    n: usize,
    t0: usize,
    prev_period: usize,
    prev_gain: i16,
) -> (i16, usize) {
    assert_eq!(x.len(), (MAX_PERIOD + n) / 2);
    let mut scratch = [STALE; MAX_PERIOD / 2 + 1];
    let (gain, period) = fixed::remove_doubling(
        x,
        MAX_PERIOD,
        MIN_PERIOD,
        n,
        t0,
        prev_period,
        prev_gain,
        &mut scratch,
    );
    for library in &LIBRARIES {
        let (mut x_c, mut t0_c) = (x.to_vec(), t0 as i32);
        // SAFETY: C reads `(MAX_PERIOD + n) / 2` samples of `x_c`, which is its length. `t0_c` is
        // a live local.
        let gain_c = unsafe {
            (library.remove_doubling)(
                x_c.as_mut_ptr(),
                MAX_PERIOD as i32,
                MIN_PERIOD as i32,
                n as i32,
                &raw mut t0_c,
                prev_period as i32,
                prev_gain,
                0,
            )
        };
        let case = format!("{n} samples, {} bits", library.bits);
        assert_eq!((gain, period as i32), (gain_c, t0_c), "{case}");
    }
    (gain, period)
}

#[test]
fn remove_doubling_at_limits_of_the_period_matches_c() {
    // `t0 / 2` is 5 times the square of a divisor, or `t0 / 2` and its half add up to the maximum.
    const PERIODS: [usize; 11] = [40, 90, 160, 250, 360, 490, 640, 682, 683, 810, 1000];
    let mut rng = setup_rng();
    for _ in 0..1000 {
        for t0 in PERIODS {
            let n = pick(&mut rng, &FRAMES);
            let len = (MAX_PERIOD + n) / 2;
            let divisor = 2 + below(&mut rng, 9);
            let period = (t0 / divisor).max(MIN_PERIOD);
            let noise = random(&mut rng).abs();
            let shape = random_i32(&mut rng, period, SIG_SAT / 2);
            let x: Vec<i32> = (0..2 * len)
                .map(|i| shape[i % period] + (noise * random(&mut rng) * 2e8) as i32)
                .collect();
            let x = pitch_downsample_like_c(&[x], len, 2);
            let prev_period = (period + below(&mut rng, 13)).saturating_sub(6);
            let prev_gain = 3072 * below(&mut rng, 9) as i16;
            remove_doubling_like_c(&x, n, t0, prev_period, prev_gain);
        }
    }
}

#[test]
fn remove_doubling_matches_c() {
    const SHORTEST: usize = 3 * MIN_PERIOD;
    let mut rng = setup_rng();
    let (mut is_shorter, mut is_rejected, mut is_periodic) = (0, 0, 0);
    for _ in 0..4000 {
        let n = pick(&mut rng, &FRAMES);
        let len = (MAX_PERIOD + n) / 2;
        let x = random_channels(&mut rng, 2 * len);
        let x = pitch_downsample_like_c(&x, len, 2);
        let t0 = match below(&mut rng, 2) {
            0 => {
                let max_pitch = MAX_PERIOD - SHORTEST;
                MAX_PERIOD - pitch_search_like_c(&x[MAX_PERIOD / 2..], &x, n, max_pitch)
            }
            _ => SHORTEST + below(&mut rng, MAX_PERIOD - SHORTEST + 1),
        };
        // The last period is often close to a fraction of the new one.
        let prev_period = (t0 / (1 + below(&mut rng, 15)) + below(&mut rng, 13)).saturating_sub(6);
        // Upstream C: celt/celt_encoder.c:run_prefilter
        let prev_gain = 3072 * below(&mut rng, 9) as i16;
        let (gain, period) = remove_doubling_like_c(&x, n, t0, prev_period, prev_gain);
        is_shorter += i32::from(2 * period < t0);
        is_rejected += i32::from(gain == 0);
        is_periodic += i32::from(gain > Q15ONE / 2);
    }
    let counts = [is_shorter, is_rejected, is_periodic];
    assert!(counts.iter().all(|&count| count > 10), "{counts:?}");
}

/// The signs of full-scale input with the largest energy of a frame that a search found.
const LOUDEST_FRAME: [u64; 31] = [
    0x738c_738c_738c_738e,
    0x639c_639c_638c_738c,
    0x639c_639c_639c_639c,
    0x639c_639c_639c_639c,
    0x631c_639c_639c_639c,
    0x3f07_f07e_039c_639c,
    0x83f0_3f07_e07f_03f0,
    0x3f03_f07e_0fc1_f83f,
    0x03f0_7f03_f07e_07f0,
    0xf07f_07f0_3f03_f03f,
    0x0fc0_fc0f_c0fc_1f83,
    0xf07e_0fc1_fc0f_c1fc,
    0x1fc0_fc1f_c0fc_1f83,
    0x7e0f_c1f8_3f07_e0fc,
    0x03f0_7e07_f03f_03f0,
    0xffff_c1f8_3f83_f03f,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0x18e7_18e7_10fe_0fc0,
    0x1ce3_1ce3_1ce3_18e7,
    0x9c63_9ce3_1ce3_1ce3,
    0x9c63_9c63_9c63_9c63,
    0x1ce3_1c63_9c63_9c63,
    0x1ce3_1ce3_1ce3_1ce3,
    0x1ce3_1ce3_1ce3_1ce3,
    0x18e7_18e3_1ce3_1ce3,
    0x18e7_18e7_18e7_18e7,
    0x18e7_18e7_18e7_18e7,
    0x38c7_38c7_38c7_38c7,
];
/// The signs of full-scale input with the largest sum in `pitch_search` that a search found.
const LOUDEST_SEARCH: [u64; 31] = [
    0xeeee_eeee_eeee_eeeb,
    0xeeee_eeee_eeee_eeee,
    0xeeee_eeee_eeee_eeee,
    0xeeee_eeee_eeee_eeee,
    0x71c7_1cee_eeee_eeee,
    0xeeee_eeee_fbb9_c71c,
    0xeeee_eeee_eeee_eeee,
    0xeeee_eeee_eeee_eeee,
    0xeeee_eeee_eeee_eeee,
    0xeeee_eeee_eeee_eeee,
    0xeeee_eeee_eeee_eeee,
    0xeeee_eeee_eeee_eeee,
    0xeeee_eeee_eeee_eeee,
    0xeeee_eeee_eeee_eeee,
    0xeeee_eeee_eeee_eeee,
    0xef8e_f8ef_9efa_eeee,
    0x8ef8_ef8e_f8ef_9efa,
    0xf8ef_8ef8_ef0e_f8ef,
    0xef0e_f8ef_0ef8_ef0e,
    0x0ef0_ef0e_f0ef_0ef0,
    0xf0ef_0ef0_ef0e_f0ef,
    0xef0e_f0ef_0ef0_ef0e,
    0x0ef0_ef0e_f0ef_0ef0,
    0xf0ef_0ef0_ef0e_f0ef,
    0xef0e_f0ef_0ef0_ef0e,
    0x0ef0_ef0e_f0ef_0ef0,
    0xf0ef_0ef0_ef0e_f0ef,
    0xef0e_f0ef_0ef0_ef0e,
    0x0ef0_ef0e_f0ef_0ef0,
    0xf0ef_0ef0_ef0e_f0ef,
    0xef0e_70e7_0ef0_ef0e,
];

/// Returns full-scale input with the signs in `words`, lowest bit first, and a few changes.
fn from_signs(rng: &mut TestRng, words: &[u64]) -> Vec<i32> {
    let bits = words
        .iter()
        .flat_map(|word| (0..64).map(move |i| word >> i & 1));
    let mut x: Vec<i32> = bits
        .map(|bit| if bit == 0 { SIG_SAT } else { -SIG_SAT })
        .collect();
    for _ in 0..below(rng, 8) {
        let i = below(rng, x.len());
        x[i] = -x[i];
    }
    x
}

/// Returns whether five values in `remove_doubling` exceed 32 bits.
///
/// They are the energy of the frame, that of any lag, two sums over the lags that the first step
/// checks, and a difference of two correlations around the final period.
fn exceed_32_bits(x: &[i16], n: usize, t0: usize, period: usize) -> [bool; 5] {
    let (start, n, t0) = (MAX_PERIOD / 2, n / 2, (t0 / 2).min(MAX_PERIOD / 2 - 1));
    let exceeds = |sum: i64| i32::try_from(sum).is_err();
    let mut squares = vec![0];
    for &x in x {
        squares.push(squares.last().unwrap() + i64::from(x).pow(2));
    }
    let energy = |lag: usize| squares[start - lag + n] - squares[start - lag];
    let correlation = |lag: usize| -> i64 {
        let products = x[start..][..n].iter().zip(&x[start - lag..]);
        products.map(|(&x, &y)| i64::from(x) * i64::from(y)).sum()
    };
    let wrap = |sum: i64| i64::from(sum as i32);

    let t1 = t0.div_ceil(2);
    let t2 = if t0 + t1 > start { t0 } else { t0 + t1 };
    let is_checked = t1 >= MIN_PERIOD / 2;
    let [xy, yy] = [
        wrap(correlation(t1)) + wrap(correlation(t2)),
        wrap(energy(t1)).max(0) + wrap(energy(t2)).max(0),
    ];
    // An odd period does not tell around which lag the correlations were compared.
    let [a, b, c] = [period / 2 - 1, period / 2, period / 2 + 1].map(|lag| wrap(correlation(lag)));
    let differences = [c - a, b - a, b - c];
    [
        exceeds(energy(0)),
        (1..=start).any(|lag| exceeds(energy(lag))),
        is_checked && exceeds(xy),
        is_checked && exceeds(yy),
        period.is_multiple_of(2) && differences.into_iter().any(exceeds),
    ]
}

/// Returns noise of random signs, which repeat after a while.
fn periodic_signs(rng: &mut TestRng, len: usize) -> Vec<i32> {
    let period = 2 * (25 + below(rng, 145));
    let signs: Vec<i32> = (0..period)
        .map(|_| if random(rng) < 0.0 { -SIG_SAT } else { SIG_SAT })
        .collect();
    signs.into_iter().cycle().take(len).collect()
}

/// Returns a square wave, which contains a part of another frequency and a constant part.
fn square_waves(rng: &mut TestRng, len: usize) -> Vec<i32> {
    let outer_period = 5.2 + 0.4 * random(rng).abs();
    let inner_period = 11.0 + random(rng).abs();
    let constant_len = 150 + below(rng, 250);
    let inner_len = constant_len + below(rng, 600);
    let inner_start = below(rng, len - inner_len);
    let constant_start = inner_start + below(rng, inner_len - constant_len + 1);
    let wave = |i: usize| {
        let period = if (constant_start..constant_start + constant_len).contains(&i) {
            return SIG_SAT;
        } else if (inner_start..inner_start + inner_len).contains(&i) {
            inner_period
        } else {
            outer_period
        };
        if i as f64 % period < period / 2.0 {
            SIG_SAT
        } else {
            -SIG_SAT
        }
    };
    (0..len).map(wave).collect()
}

#[test]
fn remove_doubling_of_loud_input_matches_c() {
    let mut rng = setup_rng();
    let mut counts = [0; 5];
    for round in 0..3000 {
        let n = pick(&mut rng, &[960, 960, 480, 240, 120]);
        let n = if round < 500 { 960 } else { n };
        let len = MAX_PERIOD + n;
        let x = match round {
            0..500 => from_signs(&mut rng, &LOUDEST_FRAME),
            500..1000 => periodic_signs(&mut rng, len),
            _ => square_waves(&mut rng, len),
        };
        let x = pitch_downsample_like_c(&[x], len / 2, 2);
        let max_lag = MAX_PERIOD - 3 * MIN_PERIOD;
        let lag = pitch_search_like_c(&x[MAX_PERIOD / 2..], &x, n, max_lag);
        let any_period = MIN_PERIOD + below(&mut rng, MAX_PERIOD - MIN_PERIOD);
        for t0 in [MAX_PERIOD - lag, any_period] {
            let (_, period) = remove_doubling_like_c(&x, n, t0, 100, 0);
            for (count, exceeds) in counts.iter_mut().zip(exceed_32_bits(&x, n, t0, period)) {
                *count += i32::from(exceeds);
            }
        }
    }
    assert!(counts.iter().all(|&count| count > 10), "{counts:?}");
}

#[test]
fn remove_doubling_of_the_largest_energy_matches_c() {
    let mut rng = setup_rng();
    for _ in 0..1000 {
        // The squares of these numbers add up to `i32::MAX`.
        let mut x = vec![0; (MAX_PERIOD + 960) / 2];
        x[1..7].copy_from_slice(&[32767, 32767, 362, 5, 0, 0]);
        for x in &mut x[MAX_PERIOD / 2..][..2] {
            *x = (random(&mut rng).powi(3) * 32767.0) as i16;
        }
        let energy: i32 = x[1..][..480].iter().map(|&x| i32::from(x).pow(2)).sum();
        assert_eq!(energy, i32::MAX);
        remove_doubling_like_c(&x, 960, MAX_PERIOD - 2, 100, 0);
    }
}

#[test]
fn pitch_search_of_loud_input_matches_c() {
    const FRAME: usize = 960;
    const MAX_LAG: usize = MAX_PERIOD - 3 * MIN_PERIOD;
    let mut rng = setup_rng();
    let mut count = 0;
    for _ in 0..300 {
        let x = from_signs(&mut rng, &LOUDEST_SEARCH);
        let y = pitch_downsample_like_c(&[x], (MAX_PERIOD + FRAME) / 2, 2);
        let x = &y[MAX_PERIOD / 2..];
        pitch_search_like_c(x, &y, FRAME, MAX_LAG);

        // The search scales by the largest even sample, and the odd ones can be larger.
        let even = x.iter().chain(&y[..(FRAME + MAX_LAG) / 2]).step_by(2);
        let max = even.map(|x| x.unsigned_abs()).max().unwrap();
        let shift = 2 * (max.ilog2() + FRAME.ilog2() / 2 - 14);
        count += i32::from((0..MAX_LAG / 2).any(|lag| {
            let products = x[..FRAME / 2].iter().zip(&y[lag..]);
            let sum: i64 = products
                .map(|(&x, &y)| i64::from((i32::from(x) * i32::from(y)) >> shift))
                .sum();
            i32::try_from(sum).is_err()
        }));
    }
    assert!(count > 100, "{count}");
}

#[test]
fn comb_filter_matches_c() {
    const START: usize = MAX_PERIOD + 2;
    const TAPSETS: [Tapset; 3] = [Tapset::Wide, Tapset::Medium, Tapset::Narrow];
    let mut rng = setup_rng();
    let mut is_saturated = false;
    for round in 0..20_000 {
        let n = match round % 2 {
            0 => pick(&mut rng, &FRAMES),
            _ => OVERLAP + below(&mut rng, 20),
        };
        // A filter without gain can have a period of 0.
        let mut taps = || CombTaps {
            period: match below(&mut rng, 4) {
                0 => pick(
                    &mut rng,
                    &[
                        0,
                        1,
                        MIN_PERIOD - 1,
                        MIN_PERIOD,
                        MIN_PERIOD + 1,
                        MAX_PERIOD - 2,
                        MAX_PERIOD,
                    ],
                ),
                _ => MIN_PERIOD + below(&mut rng, MAX_PERIOD - MIN_PERIOD),
            },
            gain: match below(&mut rng, 8) {
                0 => 0,
                1 => pick(&mut rng, &[1, -1, Q15ONE, -Q15ONE, i16::MIN]),
                2 => (rng.next_u32() >> 16) as i16,
                // Upstream C: celt/celt_decoder.c:celt_decode_with_ec_dred
                _ => 3072 * (1 + below(&mut rng, 8) as i16) * pick(&mut rng, &[1, -1]),
            },
            tapset: pick(&mut rng, &TAPSETS),
        };
        let old = taps();
        let new = match round % 8 {
            0 => old,
            1 => CombTaps {
                gain: old.gain,
                ..taps()
            },
            2 => CombTaps { gain: 0, ..old },
            _ => taps(),
        };
        let window: &[i16] = if below(&mut rng, 4) == 0 {
            &[]
        } else {
            &WINDOW120
        };
        let x = random_i32(&mut rng, START + n, SIG_SAT);

        let mut y = vec![STALE; n];
        fixed::comb_filter(&mut y, &x, START, old, new, window);
        let mut in_place = x.clone();
        fixed::comb_filter_inplace(&mut in_place, START, old, new, window);
        is_saturated |= y
            .iter()
            .zip(&x[START..])
            .any(|(y, x)| y.abs() == SIG_SAT && x != y);

        for library in &LIBRARIES {
            let mut x_c = x.clone();
            let mut y_c = vec![STALE; n];
            let filter = |y: *mut i32, x: *mut i32| {
                // SAFETY: `x` points to `n` samples with `START` more before them, as many as the
                // longest period needs. `y` is the same pointer or one to `n` other samples.
                unsafe {
                    (library.comb_filter)(
                        y,
                        x,
                        old.period as i32,
                        new.period as i32,
                        n as i32,
                        old.gain,
                        new.gain,
                        old.tapset as i32,
                        new.tapset as i32,
                        WINDOW120.as_ptr(),
                        window.len() as i32,
                        0,
                    );
                }
            };
            let start = x_c[START..].as_mut_ptr();
            filter(y_c.as_mut_ptr(), start);
            let case = format!("{old:?} to {new:?}, {n} samples, {} bits", library.bits);
            assert_eq!(y, y_c, "{case}");
            filter(start, start);
            assert_eq!(in_place, x_c, "in place, {case}");
        }
    }
    assert!(is_saturated);
}
