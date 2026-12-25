//! The NEON kernels of 32-bit ARM, compared with C one by one.
#![cfg(all(feature = "simd", target_arch = "arm"))]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use libopus_sys as _;
use opurs::internals::{dual_inner_prod, float2int16_slice, inner_prod, pitch_xcorr, select_arch};
use rand_core::Rng;
use test_common::TestRng;

type PitchXcorrFn =
    unsafe extern "C" fn(x: *const f32, y: *const f32, xcorr: *mut f32, len: i32, max_pitch: i32, arch: i32);
type InnerProdFn = unsafe extern "C" fn(x: *const f32, y: *const f32, n: i32) -> f32;
type DualInnerProdFn = unsafe extern "C" fn(*const f32, *const f32, *const f32, i32, *mut f32, *mut f32);
type Float2Int16Fn = unsafe extern "C" fn(input: *const f32, output: *mut i16, cnt: i32);

unsafe extern "C" {
    static CELT_PITCH_XCORR_IMPL: [PitchXcorrFn; 8];
    static CELT_INNER_PROD_IMPL: [InnerProdFn; 8];
    static DUAL_INNER_PROD_IMPL: [DualInnerProdFn; 8];
    static CELT_FLOAT2INT16_IMPL: [Float2Int16Fn; 8];
}

fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()
}

/// Draws values whose products are often subnormal, and with `special` also any bit pattern.
fn draw(rng: &mut TestRng, len: usize, kind: u32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            let bits = rng.next_u32();
            match kind {
                0 => (bits as f32 / u32::MAX as f32) * 2.0 - 1.0,
                1 => f32::from_bits(bits & 0x807f_ffff | (50 + bits % 24) << 23),
                2 => f32::from_bits(bits & 0x807f_ffff | (bits >> 8 & 3) << 23),
                3 => f32::from_bits(bits & 0x807f_ffff | (bits >> 8 & 127) << 23),
                _ => f32::from_bits(bits),
            }
        })
        .collect()
}

#[test]
fn correlations_match_c_at_every_length() {
    let arch = select_arch();
    let level = arch.level() as usize;
    assert_eq!(level, 3);
    let mut rng = TestRng::from_iseed(7);
    let mut subnormal_inputs = 0usize;
    for round in 0..40 {
        for len in 1..=200 {
            let lags = 1 + rng.next_u32() as usize % 14;
            let kind = (round % 5) as u32;
            let x = draw(&mut rng, len, kind);
            let y = draw(&mut rng, len + lags + 3, if round % 2 == 0 { kind } else { 0 });
            subnormal_inputs += x.iter().filter(|x| x.is_subnormal()).count();
            let (mut expected, mut actual) = (vec![0.0; lags], vec![0.0; lags]);
            unsafe {
                CELT_PITCH_XCORR_IMPL[level](x.as_ptr(), y.as_ptr(), expected.as_mut_ptr(), len as i32, lags as i32, level as i32);
            }
            pitch_xcorr(&x, &y, &mut actual, len, arch);
            for (lag, (&e, &a)) in expected.iter().zip(&actual).enumerate() {
                assert!(same(e, a), "round {round} len {len} lag {lag}/{lags}: C {e:e}, opurs {a:e}");
            }
            let e = unsafe { CELT_INNER_PROD_IMPL[level](x.as_ptr(), y.as_ptr(), len as i32) };
            let a = inner_prod(&x, &y, len, arch);
            assert!(same(e, a), "inner round {round} len {len}: C {e:e}, opurs {a:e}");
            let (mut e1, mut e2) = (0.0, 0.0);
            unsafe { DUAL_INNER_PROD_IMPL[level](x.as_ptr(), y.as_ptr(), y[1..].as_ptr(), len as i32, &mut e1, &mut e2) };
            let (a1, a2) = dual_inner_prod(&x, &y, &y[1..], len, arch);
            assert!(same(e1, a1) && same(e2, a2), "dual round {round} len {len}");
        }
    }
    println!("{subnormal_inputs} subnormal inputs");
    assert!(subnormal_inputs > 1000);
}

/// Every one of the 2^32 inputs, in blocks that run the vector loop.
#[test]
#[ignore = "takes long under QEMU"]
fn every_sample_converts_like_c() {
    let arch = select_arch();
    let level = arch.level() as usize;
    assert_eq!(level, 3);
    let mut input = vec![0f32; 1 << 16];
    let (mut expected, mut actual) = (vec![0i16; 1 << 16], vec![0i16; 1 << 16]);
    for high in 0..=u16::MAX {
        for (low, x) in input.iter_mut().enumerate() {
            *x = f32::from_bits(u32::from(high) << 16 | low as u32);
        }
        for len in [1 << 16, 15] {
            unsafe { CELT_FLOAT2INT16_IMPL[level](input.as_ptr(), expected.as_mut_ptr(), len) };
            float2int16_slice(&input, &mut actual, len as usize, arch);
            assert_eq!(expected[..len as usize], actual[..len as usize], "high bits {high:#x}, {len} samples");
        }
    }
}

#[test]
fn conversions_match_c_at_every_length() {
    let arch = select_arch();
    let mut rng = TestRng::from_iseed(9);
    for round in 0..200 {
        for len in 0..=66 {
            let x = draw(&mut rng, len, round % 5);
            let (mut expected, mut actual) = (vec![0i16; len], vec![0i16; len]);
            unsafe { CELT_FLOAT2INT16_IMPL[arch.level() as usize](x.as_ptr(), expected.as_mut_ptr(), len as i32) };
            float2int16_slice(&x, &mut actual, len, arch);
            assert_eq!(expected, actual, "round {round} len {len}");
        }
    }
}
