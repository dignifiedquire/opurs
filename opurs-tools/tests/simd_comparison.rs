//! Direct comparison of Rust vs C SIMD implementations.
//!
//! Run with: cargo test --release -p opurs-tools --test simd_comparison

#![cfg(all(feature = "simd", target_arch = "x86_64"))]
#![allow(non_snake_case, reason = "mirrors the C parameters")]
#![allow(unsafe_code, reason = "calls the C reference library")]

extern crate opurs;

mod test_common;

use libopus_sys::{
    celt_inner_prod_sse, celt_pitch_xcorr_avx2, comb_filter_const_sse, dual_inner_prod_sse,
    op_pvq_search_sse2, opus_select_arch, xcorr_kernel_sse,
};
use opurs::internals::{
    self, Arch, celt_inner_prod, celt_pitch_xcorr, comb_filter_const, dual_inner_prod,
    op_pvq_search, xcorr_kernel,
};
use test_common::TestRng;

/// Returns the detected arch tier, lowered to a C arch level.
fn tier(level: i32) -> Arch {
    internals::opus_select_arch().capped(level)
}

#[test]
fn check_arch_level() {
    // SAFETY: the call takes no arguments and only probes the CPU.
    let arch = unsafe { opus_select_arch() };
    eprintln!("C opus_select_arch() = {arch} (0=none, 1=SSE, 2=SSE2, 3=SSE4.1, 4=AVX2)");
    eprintln!(
        "Rust: SSE={} SSE2={} SSE4.1={} AVX2={} FMA={}",
        is_x86_feature_detected!("sse"),
        is_x86_feature_detected!("sse2"),
        is_x86_feature_detected!("sse4.1"),
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("fma"),
    );
    // Both should detect the same CPU features
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        assert_eq!(arch, 4, "C should detect AVX2 when Rust does");
    }
}

#[test]
fn compare_celt_inner_prod_sse() {
    if !is_x86_feature_detected!("sse") {
        return;
    }
    let mut rng = TestRng::from_iseed(42);
    let mut mismatches = 0;

    for n in [
        4, 8, 12, 16, 17, 20, 24, 32, 48, 64, 100, 128, 240, 256, 480, 960,
    ] {
        for trial in 0..100 {
            let x: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
            let y: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();

            let rust_result = celt_inner_prod(&x, &y, n, tier(1));
            // SAFETY: the test returned early unless the CPU has SSE. `x` and `y` each hold the `n`
            // samples C reads.
            let c_result = unsafe { celt_inner_prod_sse(x.as_ptr(), y.as_ptr(), n as i32) };

            if rust_result.to_bits() != c_result.to_bits() {
                if mismatches < 10 {
                    eprintln!(
                        "celt_inner_prod_sse MISMATCH: n={n} trial={trial} rust={rust_result:.10e} ({:#010x}) c={c_result:.10e} ({:#010x}) diff={:.2e}",
                        rust_result.to_bits(),
                        c_result.to_bits(),
                        (rust_result - c_result).abs()
                    );
                }
                mismatches += 1;
            }
        }
    }
    assert!(
        mismatches == 0,
        "celt_inner_prod_sse: {mismatches} mismatches out of 1600 tests"
    );
}

#[test]
fn compare_dual_inner_prod_sse() {
    if !is_x86_feature_detected!("sse") {
        return;
    }
    let mut rng = TestRng::from_iseed(123);
    let mut mismatches = 0;

    for n in [4, 8, 12, 16, 17, 20, 24, 32, 48, 64, 100, 240, 960] {
        for trial in 0..100 {
            let x: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
            let y01: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
            let y02: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();

            let (rust_xy1, rust_xy2) = dual_inner_prod(&x, &y01, &y02, n, tier(1));
            let (mut c_xy1, mut c_xy2) = (0.0f32, 0.0f32);
            // SAFETY: the test returned early unless the CPU has SSE. `x`, `y01` and `y02` each
            // hold the `n` samples C reads, and the results go to live locals.
            unsafe {
                dual_inner_prod_sse(
                    x.as_ptr(),
                    y01.as_ptr(),
                    y02.as_ptr(),
                    n as i32,
                    &raw mut c_xy1,
                    &raw mut c_xy2,
                );
            }

            if rust_xy1.to_bits() != c_xy1.to_bits() || rust_xy2.to_bits() != c_xy2.to_bits() {
                if mismatches < 10 {
                    eprintln!(
                        "dual_inner_prod_sse MISMATCH: n={n} trial={trial} rust=({rust_xy1:.10e}, {rust_xy2:.10e}) c=({c_xy1:.10e}, {c_xy2:.10e})"
                    );
                }
                mismatches += 1;
            }
        }
    }
    assert!(
        mismatches == 0,
        "dual_inner_prod_sse: {mismatches} mismatches out of 1300 tests"
    );
}

#[test]
fn compare_xcorr_kernel_sse() {
    if !is_x86_feature_detected!("sse") {
        return;
    }
    let mut rng = TestRng::from_iseed(456);
    let mut mismatches = 0;

    for len in [4, 8, 12, 16, 17, 20, 24, 32, 48, 64, 100, 240] {
        for trial in 0..100 {
            let x: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let y: Vec<f32> = (0..len + 3).map(|_| rng.next_f32()).collect();
            let init_sum: [f32; 4] = [
                rng.next_f32(),
                rng.next_f32(),
                rng.next_f32(),
                rng.next_f32(),
            ];

            let mut rust_sum = init_sum;
            xcorr_kernel(&x, &y, &mut rust_sum, len, tier(1));
            let mut c_sum = init_sum;
            // SAFETY: the test returned early unless the CPU has SSE. `x` holds the `len` samples C
            // reads, `y` holds `len + 3`, and `c_sum` holds the 4 sums.
            unsafe {
                xcorr_kernel_sse(x.as_ptr(), y.as_ptr(), c_sum.as_mut_ptr(), len as i32);
            }

            let any_diff = (0..4).any(|i| rust_sum[i].to_bits() != c_sum[i].to_bits());
            if any_diff {
                if mismatches < 10 {
                    eprintln!(
                        "xcorr_kernel_sse MISMATCH: len={len} trial={trial}\n  rust={rust_sum:?}\n  c   ={c_sum:?}"
                    );
                }
                mismatches += 1;
            }
        }
    }
    assert!(
        mismatches == 0,
        "xcorr_kernel_sse: {mismatches} mismatches out of 1200 tests"
    );
}

#[test]
fn compare_comb_filter_const_sse() {
    if !is_x86_feature_detected!("sse") {
        return;
    }
    let mut rng = TestRng::from_iseed(789);
    let mut mismatches = 0;

    for T in [18, 24, 36, 48, 64, 120] {
        for N in [4, 8, 16, 32, 64, 120, 240] {
            let total = N + T + 4;
            let x_start = T + 2; // enough room for x[x_start - T - 2]

            let x: Vec<f32> = (0..total).map(|_| rng.next_f32()).collect();
            let g10 = rng.next_f32() * 0.5;
            let g11 = rng.next_f32() * 0.3;
            let g12 = rng.next_f32() * 0.2;

            // Rust version
            let mut rust_y = vec![0.0f32; total];
            comb_filter_const(
                &mut rust_y,
                x_start,
                &x,
                x_start,
                T as i32,
                N as i32,
                g10,
                g11,
                g12,
                tier(1),
            );

            // C version: x pointer is at x_start, uses negative indexing for x[-T-2..]
            let mut c_y = vec![0.0f32; total];
            // SAFETY: the test returned early unless the CPU has SSE. C writes `N` samples from
            // `x_start` on, and it only reads `x`, from `x_start - T - 2` to `x_start + N`. Both
            // buffers hold `N + T + 4` samples, and `x_start` is `T + 2`.
            unsafe {
                comb_filter_const_sse(
                    c_y.as_mut_ptr().add(x_start),
                    x.as_ptr().add(x_start) as *mut f32,
                    T as i32,
                    N as i32,
                    g10,
                    g11,
                    g12,
                );
            }

            let any_diff =
                (0..N).any(|i| rust_y[x_start + i].to_bits() != c_y[x_start + i].to_bits());
            if any_diff {
                if mismatches < 5 {
                    let first_diff = (0..N)
                        .find(|&i| rust_y[x_start + i].to_bits() != c_y[x_start + i].to_bits())
                        .unwrap();
                    eprintln!(
                        "comb_filter_const_sse MISMATCH: T={T} N={N} first_diff_at={first_diff}\n  rust[{first_diff}]={:.10e} ({:#010x})\n  c   [{first_diff}]={:.10e} ({:#010x})",
                        rust_y[x_start + first_diff],
                        rust_y[x_start + first_diff].to_bits(),
                        c_y[x_start + first_diff],
                        c_y[x_start + first_diff].to_bits(),
                    );
                }
                mismatches += 1;
            }
        }
    }
    assert!(
        mismatches == 0,
        "comb_filter_const_sse: {mismatches} mismatches out of 42 tests"
    );
}

#[test]
fn compare_op_pvq_search_sse2() {
    if !is_x86_feature_detected!("sse2") {
        return;
    }
    let mut rng = TestRng::from_iseed(999);
    let mut mismatches = 0;

    for N in [4, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96, 120, 160, 192, 240] {
        for K in [1, 2, 4, 8, 16, 32, 48, 64, 96, 120] {
            for trial in 0..10 {
                let mut rust_X: Vec<f32> = (0..N).map(|_| rng.next_f32()).collect();
                let mut c_X = rust_X.clone();
                let mut rust_iy = vec![0i32; N];
                let mut c_iy = vec![0i32; N];

                let rust_yy = op_pvq_search(&mut rust_X, &mut rust_iy, K, N as i32, tier(2));
                // SAFETY: the test returned early unless the CPU has SSE2. C reads the `N` values
                // of `c_X` and writes the `N` entries of `c_iy`, and `N` is a multiple of 4, its
                // block size.
                let c_yy = unsafe {
                    op_pvq_search_sse2(c_X.as_mut_ptr(), c_iy.as_mut_ptr(), K, N as i32, 4)
                };

                let yy_diff = rust_yy.to_bits() != c_yy.to_bits();
                let iy_diff = rust_iy != c_iy;
                if yy_diff || iy_diff {
                    if mismatches < 5 {
                        eprintln!(
                            "op_pvq_search_sse2 MISMATCH: N={N} K={K} trial={trial}\n  rust_yy={rust_yy:.6} c_yy={c_yy:.6}\n  rust_iy={rust_iy:?}\n  c_iy   ={c_iy:?}"
                        );
                    }
                    mismatches += 1;
                }
            }
        }
    }
    assert!(
        mismatches == 0,
        "op_pvq_search_sse2: {mismatches} mismatches"
    );
}

#[test]
fn compare_celt_pitch_xcorr_avx2() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        return;
    }
    let mut rng = TestRng::from_iseed(777);
    let mut mismatches = 0;

    for len in [18, 24, 48, 64, 120, 240, 480, 960] {
        for max_pitch in [4, 8, 16, 24, 32, 64, 120, 240] {
            let x: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
            let y: Vec<f32> = (0..len + max_pitch).map(|_| rng.next_f32()).collect();

            let mut rust_xcorr = vec![0.0f32; max_pitch];
            celt_pitch_xcorr(&x, &y, &mut rust_xcorr, len, tier(4));

            let mut c_xcorr = vec![0.0f32; max_pitch];
            // SAFETY: the test returned early unless the CPU has AVX2 and FMA. `x` holds the `len`
            // samples C reads, `y` holds `len + max_pitch`, and `c_xcorr` holds the `max_pitch`
            // results.
            unsafe {
                celt_pitch_xcorr_avx2(
                    x.as_ptr(),
                    y.as_ptr(),
                    c_xcorr.as_mut_ptr(),
                    len as i32,
                    max_pitch as i32,
                    4,
                );
            }

            let any_diff = (0..max_pitch).any(|i| rust_xcorr[i].to_bits() != c_xcorr[i].to_bits());
            if any_diff {
                if mismatches < 5 {
                    let diffs: Vec<usize> = (0..max_pitch)
                        .filter(|&i| rust_xcorr[i].to_bits() != c_xcorr[i].to_bits())
                        .collect();
                    eprintln!(
                        "celt_pitch_xcorr_avx2 MISMATCH: len={len} max_pitch={max_pitch} diff_indices={diffs:?}\n  first: rust={:.10e} c={:.10e}",
                        rust_xcorr[diffs[0]], c_xcorr[diffs[0]],
                    );
                }
                mismatches += 1;
            }
        }
    }
    assert!(
        mismatches == 0,
        "celt_pitch_xcorr_avx2: {mismatches} mismatches out of 64 tests"
    );
}
