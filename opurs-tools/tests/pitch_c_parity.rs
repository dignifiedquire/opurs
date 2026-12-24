#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::ptr;

use opurs::internals::{
    pitch_downsample as rust_pitch_downsample, pitch_search as rust_pitch_search,
    remove_doubling as rust_remove_doubling,
};
use rand_core::Rng;
use test_common::TestRng;

#[test]
fn pitch_primitives_match_c_scalar() {
    use opurs::internals::Arch;

    let mut rng = TestRng::from_iseed(0xdecafbad);
    let c_arch = 0;
    let arch = Arch::Scalar;
    // NaN, and later stale values, must never reach a result.
    let mut scratch = vec![f32::NAN; 4096];

    for _ in 0..200 {
        let c = if (rng.next_u32() & 1) == 0 {
            1usize
        } else {
            2usize
        };
        let len = 2048usize;
        let half = len / 2;
        let maxperiod = 1024i32;
        let minperiod = 15i32;
        let n = 960i32;
        let lag = (n + maxperiod) as usize / 2;
        let max_pitch = maxperiod - 3 * minperiod;

        let mut ch0 = vec![0.0f32; len];
        let mut ch1 = vec![0.0f32; len];
        for i in 0..len {
            ch0[i] = rng.next_f32();
            ch1[i] = rng.next_f32();
        }

        let mut x_lp_r = vec![0.0f32; half];
        if c == 2 {
            rust_pitch_downsample(&[&ch0, &ch1], &mut x_lp_r, half, 2, arch);
        } else {
            rust_pitch_downsample(&[&ch0], &mut x_lp_r, half, 2, arch);
        }

        let mut x_lp_c = vec![0.0f32; half];
        // SAFETY: C reads the `c` first channel pointers, each to `len` samples, and writes
        // `len / 2` samples, the length of `x_lp_c`. `c_arch` is 0, the scalar tier.
        unsafe {
            let mut ptrs = [ch0.as_mut_ptr(), ch1.as_mut_ptr()];
            libopus_sys::pitch_downsample(
                ptrs.as_mut_ptr(),
                x_lp_c.as_mut_ptr(),
                (len >> 1) as i32,
                c as i32,
                2,
                c_arch,
            );
        }

        for i in 0..half {
            assert!(
                x_lp_r[i].to_bits() == x_lp_c[i].to_bits(),
                "pitch_downsample mismatch at {i}: rust={} (0x{:08x}) c={} (0x{:08x})",
                x_lp_r[i],
                x_lp_r[i].to_bits(),
                x_lp_c[i],
                x_lp_c[i].to_bits()
            );
        }

        let y_r = x_lp_r.clone();
        let mut y_c = x_lp_c.clone();
        let mut pitch_c = 0i32;
        let pitch_r = rust_pitch_search(
            &x_lp_r[(maxperiod as usize / 2)..(maxperiod as usize / 2 + (n / 2) as usize)],
            &y_r[..lag],
            n as usize,
            max_pitch as usize,
            &mut scratch,
            arch,
        ) as i32;
        // SAFETY: C reads `n / 2` samples from index `maxperiod / 2` of `x_lp_c` and
        // `(n + max_pitch) / 2` samples of `y_c`, and both hold 1024. `pitch_c` is a live local,
        // and `c_arch` is 0, the scalar tier.
        unsafe {
            libopus_sys::pitch_search(
                x_lp_c[(maxperiod as usize / 2)..].as_ptr(),
                y_c.as_mut_ptr(),
                n,
                max_pitch,
                &raw mut pitch_c,
                c_arch,
            );
        }
        assert_eq!(
            pitch_r, pitch_c,
            "pitch_search mismatch rust={pitch_r} c={pitch_c}"
        );

        let t0 = maxperiod - pitch_r;
        let mut t0_c = t0;
        let prev_period = 120 + (rng.next_u32() % 200) as i32;
        let prev_gain = (rng.next_u32() as f32 / u32::MAX as f32).min(1.0);

        let (g_r, t0_r) = rust_remove_doubling(
            &x_lp_r[..lag],
            maxperiod as usize,
            minperiod as usize,
            n as usize,
            t0 as usize,
            prev_period as usize,
            prev_gain,
            &mut scratch,
            arch,
        );
        // SAFETY: C reads `(maxperiod + n) / 2` samples of `y_c`, which holds 1024. `t0_c` is a
        // live local, and `c_arch` is 0, the scalar tier.
        let g_c = unsafe {
            libopus_sys::remove_doubling(
                y_c.as_mut_ptr(),
                maxperiod,
                minperiod,
                n,
                &raw mut t0_c,
                prev_period,
                prev_gain,
                c_arch,
            )
        };

        assert_eq!(
            g_r.to_bits(),
            g_c.to_bits(),
            "remove_doubling gain mismatch rust={} (0x{:08x}) c={} (0x{:08x})",
            g_r,
            g_r.to_bits(),
            g_c,
            g_c.to_bits()
        );
        assert_eq!(
            t0_r as i32, t0_c,
            "remove_doubling T0 mismatch rust={t0_r} c={t0_c}"
        );
    }
}

#[test]
fn comb_filter_matches_c_scalar() {
    use opurs::internals::{Arch, CombTaps, Tapset, comb_filter as rust_comb_filter};

    let mut rng = TestRng::from_iseed(0x9abc_def0);
    let c_arch = 0;
    for _ in 0..500 {
        let n = 60 + (rng.next_u32() % 120) as i32;
        let overlap = (rng.next_u32() % 60) as i32;
        let t0 = 15 + (rng.next_u32() % 120) as i32;
        let t1 = 15 + (rng.next_u32() % 120) as i32;
        // Tap shapes and their index in C.
        let tapsets = [(Tapset::Wide, 0), (Tapset::Medium, 1), (Tapset::Narrow, 2)];
        let (tapset0, c_tapset0) = tapsets[rng.next_u32() as usize % 3];
        let (tapset1, c_tapset1) = tapsets[rng.next_u32() as usize % 3];
        let g0 = 0.95 * rng.next_f32();
        let g1 = 0.95 * rng.next_f32();

        // Provide enough lookback for x[-T-2] reads.
        let lookback = (t0.max(t1) + 4) as usize;
        let x_len = lookback + n as usize + 8;
        let x_start = lookback;

        let mut x = vec![0.0f32; x_len];
        for v in &mut x {
            *v = rng.next_f32();
        }
        let mut y_r = vec![0.0f32; n as usize];
        let mut y_c = vec![0.0f32; n as usize];
        let mut window = vec![0.0f32; overlap as usize];
        for w in &mut window {
            *w = (rng.next_u32() as f32 / u32::MAX as f32).clamp(0.0, 1.0);
        }

        rust_comb_filter(
            &mut y_r,
            &x,
            x_start,
            CombTaps {
                period: t0 as usize,
                gain: g0,
                tapset: tapset0,
            },
            CombTaps {
                period: t1 as usize,
                gain: g1,
                tapset: tapset1,
            },
            &window,
            Arch::Scalar,
        );

        // SAFETY: C writes `n` samples of `y_c`, its length. It reads `x` from `max(t0, t1) + 2`
        // before `x_start` to 2 past its `n` samples, and `x` holds `max(t0, t1) + 4` before and
        // `n + 8` after. `window` has `overlap` entries, at most `n`, and `c_arch` is 0, the scalar
        // tier.
        unsafe {
            libopus_sys::comb_filter(
                y_c.as_mut_ptr(),
                x.as_mut_ptr().add(x_start),
                t0,
                t1,
                n,
                g0,
                g1,
                c_tapset0,
                c_tapset1,
                if overlap > 0 {
                    window.as_ptr()
                } else {
                    ptr::null()
                },
                overlap,
                c_arch,
            );
        }

        for i in 0..n as usize {
            assert!(
                y_r[i].to_bits() == y_c[i].to_bits(),
                "comb_filter mismatch at {i}: rust={} (0x{:08x}) c={} (0x{:08x}) params n={n} overlap={overlap} t0={t0} t1={t1} g0={g0} g1={g1} tap0={c_tapset0} tap1={c_tapset1}",
                y_r[i],
                y_r[i].to_bits(),
                y_c[i],
                y_c[i].to_bits()
            );
        }
    }
}
