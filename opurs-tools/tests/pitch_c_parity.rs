#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{f32::consts::TAU, ptr};

use opurs::internals::{
    Arch, pitch_downsample as rust_pitch_downsample, pitch_search as rust_pitch_search,
    pitch_xcorr_scalar, remove_doubling as rust_remove_doubling,
};
use rand_core::Rng;
use test_common::TestRng;

const MAX_PERIOD: usize = 1024;
const MIN_PERIOD: usize = 15;
const FRAME: usize = 960;

/// Returns the gain of the pitch period near `t0`, after checking that C finds the same.
fn remove_doubling_like_c(x: &[f32], t0: usize, prev_period: usize, prev_gain: f32) -> f32 {
    assert_eq!(x.len(), (MAX_PERIOD + FRAME) / 2);
    let mut x_c = x.to_vec();
    let mut t0_c = t0 as i32;
    let (gain, period) = rust_remove_doubling(
        x,
        MAX_PERIOD,
        MIN_PERIOD,
        FRAME,
        t0,
        prev_period,
        prev_gain,
        // NaN must never reach a result.
        &mut [f32::NAN; 4096],
        Arch::Scalar,
    );
    // SAFETY: C reads `(MAX_PERIOD + FRAME) / 2` samples of `x_c`, which is its length. `t0_c` is
    // a live local, and arch 0 is the scalar tier.
    let gain_c = unsafe {
        libopus_sys::remove_doubling(
            x_c.as_mut_ptr(),
            MAX_PERIOD as i32,
            MIN_PERIOD as i32,
            FRAME as i32,
            &raw mut t0_c,
            prev_period as i32,
            prev_gain,
            0,
        )
    };
    assert_eq!(gain.to_bits(), gain_c.to_bits(), "gain {gain}, C {gain_c}");
    assert_eq!(period as i32, t0_c);
    gain
}

#[test]
fn pitch_primitives_match_c_scalar() {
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
        let maxperiod = MAX_PERIOD as i32;
        let minperiod = MIN_PERIOD as i32;
        let n = FRAME as i32;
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

        let t0 = (maxperiod - pitch_r) as usize;
        let prev_period = 120 + rng.next_u32() % 200;
        let prev_gain = (rng.next_u32() as f32 / u32::MAX as f32).min(1.0);
        remove_doubling_like_c(&x_lp_r[..lag], t0, prev_period as usize, prev_gain);
    }
}

#[test]
fn only_a_real_short_period_has_a_gain_as_in_c() {
    let mut rng = TestRng::from_iseed(0xdecafbad);
    for period in [10, 11, 12, 13] {
        let tone: Vec<f32> = (0..992)
            .map(|i| (TAU * i as f32 / period as f32).sin())
            .collect();
        assert!(
            remove_doubling_like_c(&tone, 8 * period, 0, 0.0) > 0.9,
            "period {period}"
        );

        let mut last = 0.0;
        let noise: Vec<f32> = (0..992)
            .map(|_| {
                last = 0.99 * last + rng.next_u32() as f32 / u32::MAX as f32 - 0.5;
                last
            })
            .collect();
        assert_eq!(remove_doubling_like_c(&noise, 8 * period, 0, 0.0), 0.0);
    }
}

#[test]
fn pitch_xcorr_matches_c_scalar_at_every_length() {
    let mut rng = TestRng::from_iseed(0x5ca1_ab1e);
    // The products of the second signal are subnormal, and sums of the third overflow.
    let signals = [
        (1.0, None),
        (1e-20, None),
        (1e19, None),
        (1.0, Some(f32::NAN)),
        (1.0, Some(f32::INFINITY)),
    ];
    for len in 3..=512 {
        for (scale, special) in signals {
            let mut draw = |n: usize| -> Vec<f32> {
                let mut signal: Vec<f32> = (0..n).map(|_| scale * rng.next_f32()).collect();
                if let Some(special) = special {
                    signal[rng.next_u32() as usize % n] = special;
                }
                signal
            };
            let x = draw(len + 3);
            let y = draw(len + 3 + 8);
            for offsets in 0..16 {
                let x = &x[offsets % 4..][..len];
                let y = &y[offsets / 4..][..len + 8];
                let mut xcorr = [0.0; 7];
                let mut xcorr_c = [0.0; 7];
                pitch_xcorr_scalar(x, y, &mut xcorr, len);
                // SAFETY: C reads `len` samples of `x` and `len + 6` of `y`, which holds `len + 8`,
                // and writes the 7 values of `xcorr_c`. Arch 0 is the scalar tier.
                unsafe {
                    libopus_sys::celt_pitch_xcorr_c(
                        x.as_ptr(),
                        y.as_ptr(),
                        xcorr_c.as_mut_ptr(),
                        len as i32,
                        xcorr_c.len() as i32,
                        0,
                    );
                }
                for (lag, (rust, c)) in xcorr.iter().zip(&xcorr_c).enumerate() {
                    assert!(
                        rust.to_bits() == c.to_bits() || rust.is_nan() && c.is_nan(),
                        "len {len}, scale {scale}, offsets {offsets}, lag {lag}: {rust}, C {c}"
                    );
                }
            }
        }
    }
}

#[test]
fn comb_filter_matches_c_scalar() {
    use opurs::internals::{Arch, CombTaps, TapSpacing, Tapset, comb_filter as rust_comb_filter};

    let mut rng = TestRng::from_iseed(0x9abc_def0);
    let c_arch = 0;
    for _ in 0..500 {
        let n = 60 + (rng.next_u32() % 120) as i32;
        let overlap = (rng.next_u32() % 60) as i32;
        let t0 = 15 + (rng.next_u32() % 120) as i32;
        let t1 = 15 + (rng.next_u32() % 120) as i32;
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
            TapSpacing::Single,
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
                #[cfg(feature = "qext")]
                1,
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
