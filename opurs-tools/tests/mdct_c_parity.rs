#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{array, ptr};

use libopus_sys as _;
use opurs::internals::{CustomMode, select_arch};
use opurs_tools::parity::arch_levels;
use rand_core::Rng;
use test_common::TestRng;

/// Upstream C: celt/kiss_fft.h:kiss_fft_state
#[repr(C)]
struct CFftState {
    nfft: i32,
    scale: f32,
    shift: i32,
    factors: [[i16; 2]; 8],
    bitrev: *const i16,
    twiddles: *const f32,
    arch_fft: *const (),
}

/// Upstream C: celt/mdct.h:mdct_lookup
#[repr(C)]
struct CMdct {
    n: i32,
    maxshift: i32,
    kfft: [*const CFftState; 4],
    trig: *const f32,
}

type CTransform = unsafe extern "C" fn(
    l: *const CMdct,
    input: *mut f32,
    out: *mut f32,
    window: *const f32,
    overlap: i32,
    shift: i32,
    stride: i32,
    arch: i32,
);

unsafe extern "C" {
    fn clt_mdct_forward_c(
        l: *const CMdct,
        input: *mut f32,
        out: *mut f32,
        window: *const f32,
        overlap: i32,
        shift: i32,
        stride: i32,
        arch: i32,
    );
    #[cfg_attr(
        all(feature = "simd", target_arch = "aarch64"),
        link_name = "clt_mdct_backward_tx"
    )]
    fn clt_mdct_backward_c(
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

#[derive(Copy, Clone)]
enum Direction {
    Forward,
    Inverse,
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

/// Transforms every block of a frame with C.
///
/// `starts` returns where a block starts in `x` and in `out`.
fn transform_with_c(
    transform: CTransform,
    mode: &CustomMode,
    shift: usize,
    blocks: usize,
    x: &[f32],
    out: &mut [f32],
    starts: impl Fn(usize) -> (usize, usize),
) {
    let trig = interleave_twiddles(mode);
    let ffts: [CFftState; 4] = array::from_fn(|k| {
        let fft = mode.mdct.kfft[k];
        CFftState {
            nfft: fft.nfft as i32,
            scale: fft.scale,
            shift: fft.shift,
            factors: fft.factors.map(|(radix, len)| [radix as i16, len as i16]),
            bitrev: fft.bitrev.as_ptr(),
            twiddles: fft.twiddles.as_ptr().cast(),
            arch_fft: ptr::null(),
        }
    });
    let mdct = CMdct {
        n: mode.mdct.n as i32,
        maxshift: mode.mdct.maxshift,
        kfft: array::from_fn(|k| &raw const ffts[k]),
        trig: trig.as_ptr(),
    };
    let mut x = x.to_vec();
    for block in 0..blocks {
        let (x_start, out_start) = starts(block);
        // SAFETY: with `n2` the coefficients of a block, one buffer holds them `blocks` apart from
        // the start of the block, and the other holds `n2` samples and the overlap from there.
        // `mdct` holds the tables of `mode` in C's layout, and `ffts` and `trig` outlive the call.
        unsafe {
            transform(
                &raw const mdct,
                x[x_start..].as_mut_ptr(),
                out[out_start..].as_mut_ptr(),
                mode.window.as_ptr(),
                mode.window.len() as i32,
                shift as i32,
                blocks as i32,
                select_arch().level(),
            );
        }
    }
}

fn assert_equal(out: &[f32], c_out: &[f32], transform: &str) {
    for (i, (&x, &c)) in out.iter().zip(c_out).enumerate() {
        assert!(
            x.to_bits() == c.to_bits() || (x.is_nan() && c.is_nan()),
            "{transform}, value {i}: {x} ({:08x}), C {c} ({:08x})",
            x.to_bits(),
            c.to_bits(),
        );
    }
}

fn compare_forward_with_c(mode: &CustomMode, shift: usize, blocks: usize, x: &[f32]) {
    let overlap = mode.window.len();
    let n2 = mode.mdct.n >> (shift + 1);
    // The last block starts `blocks - 1` coefficients later.
    let mut c_out = vec![0.25f32; n2 * blocks + blocks - 1];
    let mut out = c_out.clone();
    let starts = |block| (block * n2, block);
    transform_with_c(
        clt_mdct_forward_c,
        mode,
        shift,
        blocks,
        x,
        &mut c_out,
        starts,
    );
    for block in 0..blocks {
        mode.mdct.forward(
            &x[block * n2..][..n2 + overlap],
            &mut out[block..][..n2 * blocks],
            mode.window,
            overlap,
            shift,
            blocks,
        );
    }
    assert_equal(&out, &c_out, &format!("{blocks} blocks of {n2}"));
}

/// Checks the inverse MDCT at every level.
fn compare_inverse_with_c(mode: &CustomMode, shift: usize, blocks: usize, x: &[f32]) {
    let overlap = mode.window.len();
    let n2 = mode.mdct.n >> (shift + 1);
    let mut c_out = vec![0.25f32; n2 * blocks + overlap];
    let initial = c_out.clone();
    let starts = |block| (block, block * n2);
    transform_with_c(
        clt_mdct_backward_c,
        mode,
        shift,
        blocks,
        x,
        &mut c_out,
        starts,
    );
    for level in arch_levels() {
        let arch = select_arch().capped(level);
        let mut out = initial.clone();
        for block in 0..blocks {
            mode.mdct.backward(
                &x[block..][..n2 * blocks],
                &mut out[block * n2..][..n2 + overlap],
                mode.window,
                overlap,
                shift,
                blocks,
                arch,
            );
        }
        assert_equal(&out, &c_out, &format!("{arch:?}, {blocks} blocks of {n2}"));
    }
}

fn compare_all_sizes_with_c(direction: Direction, mut value: impl FnMut(usize) -> f32) {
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
                let x: Vec<f32> = (0..len + mode.window.len()).map(&mut value).collect();
                match direction {
                    Direction::Forward => compare_forward_with_c(mode, shift, blocks, &x),
                    Direction::Inverse => compare_inverse_with_c(mode, shift, blocks, &x),
                }
            }
        }
    }
}

fn compare_noise_with_c(direction: Direction) {
    let mut rng = TestRng::from_iseed(0x15b);
    for amplitude in [1.0e-42, 1.0e-20, 1.0, 32768.0, 1.0e20] {
        for _ in 0..4 {
            compare_all_sizes_with_c(direction, |_| (rng.next_f32() - 0.5) * amplitude);
        }
    }
}

fn compare_single_values_with_c(direction: Direction) {
    for position in [0, 1, 7, 59, 119] {
        for value in [1.0, -32768.0] {
            for rest in [0.0, -0.0] {
                compare_all_sizes_with_c(direction, |i| if i == position { value } else { rest });
            }
        }
    }
}

fn compare_overflows_with_c(direction: Direction) {
    let mut rng = TestRng::from_iseed(0x15b0);
    for share in [1, 16, 1024] {
        compare_all_sizes_with_c(direction, |_| {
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

#[test]
fn the_forward_mdct_of_noise_matches_c() {
    compare_noise_with_c(Direction::Forward);
}

#[test]
fn the_forward_mdct_of_single_samples_matches_c() {
    compare_single_values_with_c(Direction::Forward);
}

#[test]
fn the_forward_mdct_of_values_that_overflow_matches_c() {
    compare_overflows_with_c(Direction::Forward);
}

#[test]
fn the_inverse_mdct_of_noise_matches_c() {
    compare_noise_with_c(Direction::Inverse);
}

#[test]
fn the_inverse_mdct_of_single_lines_matches_c() {
    compare_single_values_with_c(Direction::Inverse);
}

#[test]
fn the_inverse_mdct_of_values_that_overflow_matches_c() {
    compare_overflows_with_c(Direction::Inverse);
}
