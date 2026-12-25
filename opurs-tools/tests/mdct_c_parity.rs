#![cfg(all(feature = "simd", target_arch = "aarch64"))]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::ptr;

use libopus_sys as _;
use opurs::internals::{Arch, CustomMode, select_arch};
use rand_core::Rng;
use test_common::TestRng;

/// Upstream C: celt/mdct.h:mdct_lookup
#[repr(C)]
struct CMdct {
    n: i32,
    maxshift: i32,
    kfft: [*const (); 4],
    trig: *const f32,
}

unsafe extern "C" {
    fn clt_mdct_backward_tx(
        l: *const CMdct,
        input: *mut f32,
        out: *mut f32,
        window: *const f32,
        overlap: i32,
        shift: i32,
        stride: i32,
        arch: i32,
    );
}

/// Returns C's twiddles, which hold the negated sine and the cosine of each point side by side.
fn interleave_twiddles(mode: &CustomMode) -> Vec<f32> {
    mode.mdct
        .trig
        .iter()
        .flat_map(|trig| {
            let (cos, sin) = trig.split_at(trig.len() / 2);
            sin.iter().zip(cos).flat_map(|(&sin, &cos)| [sin, cos])
        })
        .collect()
}

/// Checks every block of a frame of `blocks` short transforms against C.
fn compare_frame_with_c(mode: &CustomMode, shift: usize, blocks: usize, coefficients: &[f32]) {
    let trig = interleave_twiddles(mode);
    let c_mdct = CMdct {
        n: mode.mdct.n as i32,
        maxshift: mode.mdct.maxshift,
        kfft: [ptr::null(); 4],
        trig: trig.as_ptr(),
    };
    let overlap = mode.window.len();
    let n2 = mode.mdct.n >> (shift + 1);
    let mut c_input = coefficients.to_vec();
    let mut c_out = vec![0.25f32; n2 * blocks + overlap];
    let mut out = c_out.clone();
    let arch = select_arch();
    assert_ne!(arch, Arch::Scalar);
    for block in 0..blocks {
        // SAFETY: C reads `n2` coefficients that are `blocks` apart, and writes `n2 + overlap`
        // samples. Both buffers hold them, and `trig` holds the twiddles of every shift. The
        // kernel does not read `kfft` for the lengths of these modes.
        unsafe {
            clt_mdct_backward_tx(
                &raw const c_mdct,
                c_input[block..].as_mut_ptr(),
                c_out[block * n2..].as_mut_ptr(),
                mode.window.as_ptr(),
                overlap as i32,
                shift as i32,
                blocks as i32,
                arch.level(),
            );
        }
        mode.mdct.backward(
            &coefficients[block..][..n2 * blocks],
            &mut out[block * n2..][..n2 + overlap],
            mode.window,
            overlap,
            shift,
            blocks,
            arch,
        );
    }
    for (i, (&x, &c)) in out.iter().zip(&c_out).enumerate() {
        assert!(
            x.to_bits() == c.to_bits() || (x.is_nan() && c.is_nan()),
            "{n2} coefficients, {blocks} blocks, sample {i}: {x} ({:08x}), C {c} ({:08x})",
            x.to_bits(),
            c.to_bits(),
        );
    }
}

fn compare_all_sizes_with_c(mut coefficient: impl FnMut(usize) -> f32) {
    let modes = [
        (48_000, 960),
        #[cfg(feature = "qext")]
        (96_000, 1920),
    ];
    for (rate, frame_size) in modes {
        let mode = CustomMode::find(rate, frame_size).expect("valid mode");
        for shift in 0..=mode.mdct.maxshift as usize {
            for blocks in [1, 2, 4, 8] {
                let len = (mode.mdct.n >> (shift + 1)) * blocks;
                // The last blocks start `blocks - 1` values later.
                let input: Vec<f32> = (0..len + blocks - 1).map(&mut coefficient).collect();
                compare_frame_with_c(mode, shift, blocks, &input);
            }
        }
    }
}

#[test]
fn the_inverse_mdct_of_noise_matches_c() {
    let mut rng = TestRng::from_iseed(0x15b);
    for amplitude in [1.0e-42, 1.0e-20, 1.0, 32768.0, 1.0e20] {
        for _ in 0..4 {
            compare_all_sizes_with_c(|_| (rng.next_f32() - 0.5) * amplitude);
        }
    }
}

#[test]
fn the_inverse_mdct_of_single_lines_matches_c() {
    for line in [0, 1, 7, 59, 119] {
        for value in [1.0, -32768.0] {
            compare_all_sizes_with_c(|i| if i == line { value } else { 0.0 });
            compare_all_sizes_with_c(|i| if i == line { value } else { -0.0 });
        }
    }
}

#[test]
fn the_inverse_mdct_of_values_that_overflow_matches_c() {
    let mut rng = TestRng::from_iseed(0x15b0);
    for share in [1, 16, 1024] {
        compare_all_sizes_with_c(|_| {
            let sign = if rng.next_u32() & 1 == 0 { 1.0 } else { -1.0 };
            match rng.next_u32() % (3 * share) {
                0 => sign * f32::MAX,
                1 => sign * f32::INFINITY,
                2 => f32::NAN,
                _ => sign,
            }
        });
    }
}
