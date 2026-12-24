#![cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use libopus_sys as _;
use opurs::internals::{
    Arch, comb_filter_const, comb_filter_const_inplace, dual_inner_prod, inner_prod, pitch_xcorr,
    pvq_search, select_arch, xcorr_kernel,
};
use rand_core::Rng;
use test_common::TestRng;

// The scalar PVQ search sizes its scratch for CELT's largest band. Only the SSE2 kernel takes any
// length.
const MAX_SCALAR_PVQ_N: usize = 176;

type OpPvqSearchFn =
    unsafe extern "C" fn(x: *mut f32, iy: *mut i32, k: i32, n: i32, arch: i32) -> f32;
type XcorrKernelFn = unsafe extern "C" fn(x: *const f32, y: *const f32, sum: *mut f32, len: i32);
type CeltInnerProdFn = unsafe extern "C" fn(x: *const f32, y: *const f32, n: i32) -> f32;
type DualInnerProdFn = unsafe extern "C" fn(
    x: *const f32,
    y01: *const f32,
    y02: *const f32,
    n: i32,
    xy1: *mut f32,
    xy2: *mut f32,
);
type CombFilterConstFn =
    unsafe extern "C" fn(y: *mut f32, x: *mut f32, t: i32, n: i32, g10: f32, g11: f32, g12: f32);
type PitchXcorrFn = unsafe extern "C" fn(
    x: *const f32,
    y: *const f32,
    xcorr: *mut f32,
    len: i32,
    max_pitch: i32,
    arch: i32,
);

unsafe extern "C" {
    #[link_name = "opus_select_arch"]
    fn c_opus_select_arch() -> i32;
    static OP_PVQ_SEARCH_IMPL: [Option<OpPvqSearchFn>; 5];
    static XCORR_KERNEL_IMPL: [Option<XcorrKernelFn>; 5];
    static CELT_INNER_PROD_IMPL: [Option<CeltInnerProdFn>; 5];
    static DUAL_INNER_PROD_IMPL: [Option<DualInnerProdFn>; 5];
    static COMB_FILTER_CONST_IMPL: [Option<CombFilterConstFn>; 5];
    static PITCH_XCORR_IMPL: [Option<PitchXcorrFn>; 5];
}

fn draw_signal(rng: &mut TestRng, len: usize) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32()).collect()
}

fn setup_tiers() -> Vec<(Arch, usize)> {
    // SAFETY: opus_select_arch takes no arguments and only reads CPUID.
    let c_level = unsafe { c_opus_select_arch() };
    let detected = select_arch();
    assert_eq!(detected.level(), c_level);
    (0..=c_level)
        .map(|level| (detected.capped(level), level as usize))
        .collect()
}

#[test]
fn pvq_search_matches_c_at_every_tier() {
    let mut rng = TestRng::from_iseed(0xdead_beef);
    let tiers = setup_tiers();

    for n in 4..=1024 {
        for _ in 0..24 {
            let k = 1 + (rng.next_u32() % 220) as i32;
            let x = draw_signal(&mut rng, n);
            for &(arch, level) in &tiers {
                if n > MAX_SCALAR_PVQ_N && !arch.has_sse2() {
                    continue;
                }
                let mut x_c = x.clone();
                let mut x_r = x.clone();
                let mut iy_c = vec![0i32; n + 4];
                let mut iy_r = vec![0i32; n + 4];

                // SAFETY: C defines the table as a constant array that nothing writes.
                let c_fn = unsafe { OP_PVQ_SEARCH_IMPL[level] }.expect("C pvq fn");
                // SAFETY: x_c holds n samples and iy_c n + 4 pulses, and the CPU has every
                // feature of tier `level`, which is at most the level C detected.
                let yy_c = unsafe {
                    c_fn(
                        x_c.as_mut_ptr(),
                        iy_c.as_mut_ptr(),
                        k,
                        n as i32,
                        level as i32,
                    )
                };
                let yy_r = pvq_search(&mut x_r, &mut iy_r, k, arch);

                assert_eq!(
                    yy_r.to_bits(),
                    yy_c.to_bits(),
                    "yy level={level} n={n} k={k}"
                );
                assert_eq!(&iy_r[..n], &iy_c[..n], "iy level={level} n={n} k={k}");
            }
        }
    }
}

#[test]
fn xcorr_inner_dual_comb_match_c_at_every_tier() {
    let mut rng = TestRng::from_iseed(0xf00d_beef);
    let tiers = setup_tiers();
    let t = 17;
    let x_start = t as usize + 8;

    for len in 4..=1536 {
        let x = draw_signal(&mut rng, len + 64);
        let y = draw_signal(&mut rng, len + 128);
        let y2 = draw_signal(&mut rng, len + 128);
        let sum = [
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
        ];
        let n = len as i32 - 8;
        let src = draw_signal(&mut rng, x_start + len);
        let g10 = 0.75 * rng.next_f32();
        let g11 = 0.75 * rng.next_f32();
        let g12 = 0.75 * rng.next_f32();
        let buf = draw_signal(&mut rng, x_start + len);

        for &(arch, level) in &tiers {
            // SAFETY: C defines these tables as constant arrays that nothing writes.
            let (c_xcorr, c_inner, c_dual, c_comb) = unsafe {
                (
                    XCORR_KERNEL_IMPL[level].expect("C xcorr impl"),
                    CELT_INNER_PROD_IMPL[level].expect("C inner impl"),
                    DUAL_INNER_PROD_IMPL[level].expect("C dual impl"),
                    COMB_FILTER_CONST_IMPL[level].expect("C comb impl"),
                )
            };

            let mut sum_c = sum;
            let mut sum_r = sum;
            // SAFETY: x holds len + 64 samples and y len + 128, more than the len + 3 the
            // kernel reads, and the CPU has every feature of tier `level`, which is at most the
            // level C detected.
            unsafe { c_xcorr(x.as_ptr(), y.as_ptr(), sum_c.as_mut_ptr(), len as i32) };
            xcorr_kernel(&x[..len], &y, &mut sum_r, len, arch);
            for i in 0..4 {
                assert_eq!(
                    sum_r[i].to_bits(),
                    sum_c[i].to_bits(),
                    "xcorr level={level} len={len} lane={i}"
                );
            }

            // SAFETY: x and y hold more than len samples, and the CPU has every feature of tier
            // `level`, which is at most the level C detected.
            let in_c = unsafe { c_inner(x.as_ptr(), y.as_ptr(), len as i32) };
            let in_r = inner_prod(&x, &y, len, arch);
            assert_eq!(
                in_r.to_bits(),
                in_c.to_bits(),
                "inner level={level} len={len}"
            );

            let mut d1_c = 0.0f32;
            let mut d2_c = 0.0f32;
            // SAFETY: x, y and y2 hold more than len samples, d1_c and d2_c are valid outputs,
            // and the CPU has every feature of tier `level`, which is at most the level C
            // detected.
            unsafe {
                c_dual(
                    x.as_ptr(),
                    y.as_ptr(),
                    y2.as_ptr(),
                    len as i32,
                    &raw mut d1_c,
                    &raw mut d2_c,
                );
            };
            let (d1_r, d2_r) = dual_inner_prod(&x, &y, &y2, len, arch);
            assert_eq!(
                d1_r.to_bits(),
                d1_c.to_bits(),
                "dual1 level={level} len={len}"
            );
            assert_eq!(
                d2_r.to_bits(),
                d2_c.to_bits(),
                "dual2 level={level} len={len}"
            );

            if len < 24 {
                continue;
            }

            let mut src_c = src.clone();
            let mut out_c = vec![0.0f32; len];
            let mut out_r = vec![0.0f32; len];
            // SAFETY: the kernel reads src_c[x_start - t - 2..x_start + n], inside its
            // x_start + len samples, and writes n of the len samples of out_c. The CPU has every
            // feature of tier `level`, which is at most the level C detected.
            unsafe {
                c_comb(
                    out_c.as_mut_ptr(),
                    src_c.as_mut_ptr().add(x_start),
                    t,
                    n,
                    g10,
                    g11,
                    g12,
                );
            };
            comb_filter_const(
                &mut out_r[..n as usize],
                &src,
                x_start,
                t as usize,
                g10,
                g11,
                g12,
                arch,
            );
            for i in 0..n as usize {
                assert_eq!(
                    out_r[i].to_bits(),
                    out_c[i].to_bits(),
                    "comb level={level} len={len} i={i}"
                );
            }

            let mut buf_c = buf.clone();
            let mut buf_r = buf.clone();
            // SAFETY: input and output alias at x_start, as in comb_filter_inplace. The kernel
            // reads buf_c[x_start - t - 2..x_start + n] and writes buf_c[x_start..x_start + n],
            // inside its x_start + len samples. The CPU has every feature of tier `level`, which
            // is at most the level C detected.
            unsafe {
                c_comb(
                    buf_c.as_mut_ptr().add(x_start),
                    buf_c.as_mut_ptr().add(x_start),
                    t,
                    n,
                    g10,
                    g11,
                    g12,
                );
            };
            comb_filter_const_inplace(
                &mut buf_r[..x_start + n as usize],
                x_start,
                t as usize,
                g10,
                g11,
                g12,
                arch,
            );
            for i in x_start..x_start + n as usize {
                assert_eq!(
                    buf_r[i].to_bits(),
                    buf_c[i].to_bits(),
                    "comb-inplace level={level} len={len} i={i}"
                );
            }
        }
    }
}

#[test]
fn pitch_xcorr_matches_c_at_every_tier() {
    let mut rng = TestRng::from_iseed(0x1234_5678);
    let tiers = setup_tiers();

    for len in [16usize, 32, 64, 96, 120, 240, 320, 480, 640, 960] {
        for max_pitch in [32usize, 64, 96, 128, 192, 256, 512] {
            let x = draw_signal(&mut rng, len);
            let y = draw_signal(&mut rng, len + max_pitch + 8);
            for &(arch, level) in &tiers {
                // SAFETY: C defines the table as a constant array that nothing writes.
                let c_pitch = unsafe { PITCH_XCORR_IMPL[level] }.expect("C pitch xcorr impl");
                let mut out_c = vec![0.0f32; max_pitch];
                let mut out_r = vec![0.0f32; max_pitch];
                // SAFETY: x holds len samples, y len + max_pitch + 8 and out_c max_pitch, and
                // the CPU has every feature of tier `level`, which is at most the level C
                // detected.
                unsafe {
                    c_pitch(
                        x.as_ptr(),
                        y.as_ptr(),
                        out_c.as_mut_ptr(),
                        len as i32,
                        max_pitch as i32,
                        level as i32,
                    );
                };
                pitch_xcorr(&x, &y, &mut out_r, len, arch);
                for i in 0..max_pitch {
                    assert_eq!(
                        out_r[i].to_bits(),
                        out_c[i].to_bits(),
                        "pitch_xcorr level={level} len={len} max_pitch={max_pitch} i={i}"
                    );
                }
            }
        }
    }
}
