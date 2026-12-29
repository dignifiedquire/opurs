//! aarch64 DOTPROD implementations of the int8 DNN kernels.
// Upstream C: `dnn/vec_neon.h` (__ARM_FEATURE_DOTPROD path)

use core::arch::{aarch64::*, asm};

use super::neon::{dup_s8x4, ld1q_f32, ld1q_s8, quantize_inputs, st1q_f32};
use crate::dnn::kernels::MAX_INPUTS;

/// Adds the dot product of each 4 bytes of `a` and `b` to `acc`, with DOTPROD.
// Upstream C: dnn/vec_neon.h:vdotprod (__ARM_FEATURE_DOTPROD path)
#[inline]
#[target_feature(enable = "dotprod")]
fn vdotprod_native(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut out = acc;
    // SAFETY: this function enables `dotprod`, so `sdot` exists, and the instruction reads and
    // writes only the three vector registers given here.
    unsafe {
        asm!(
            "sdot {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack)
        );
    }
    out
}

/// Multiplies like [`cgemv8x4_neon`](super::neon::cgemv8x4_neon), with the `sdot` instruction.
#[target_feature(enable = "dotprod")]
pub(super) fn cgemv8x4_dotprod(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    // Most layers have at most 384 inputs, and clearing the large buffer takes time.
    let (mut small, mut large);
    let xq: &mut [i8] = if cols <= 384 {
        small = [0; 384];
        &mut small[..cols]
    } else {
        large = [0; MAX_INPUTS];
        &mut large[..cols]
    };
    quantize_inputs(xq, &_x[..cols]);

    let mut w = w;
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let (wrow, rest) = w.split_at(8 * cols);
        w = rest;
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);

        // Unrolled by 2
        let xs = xq.chunks_exact(8);
        let ws = wrow.chunks_exact(64);
        let (xr, wr) = (xs.remainder(), ws.remainder());
        for (x8, w64) in xs.zip(ws) {
            let vx0 = dup_s8x4(x8, 0);
            acc0 = vdotprod_native(acc0, ld1q_s8(w64, 0), vx0);
            acc1 = vdotprod_native(acc1, ld1q_s8(w64, 16), vx0);

            let vx1 = dup_s8x4(x8, 4);
            acc2 = vdotprod_native(acc2, ld1q_s8(w64, 32), vx1);
            acc3 = vdotprod_native(acc3, ld1q_s8(w64, 48), vx1);
        }

        acc0 = vaddq_s32(acc0, acc2);
        acc1 = vaddq_s32(acc1, acc3);

        for (x4, w32) in xr.chunks_exact(4).zip(wr.chunks_exact(32)) {
            let vx = dup_s8x4(x4, 0);
            acc0 = vdotprod_native(acc0, ld1q_s8(w32, 0), vx);
            acc1 = vdotprod_native(acc1, ld1q_s8(w32, 16), vx);
        }

        st1q_f32(out8, 0, vmulq_f32(ld1q_f32(scale8, 0), vcvtq_f32_s32(acc0)));
        st1q_f32(out8, 4, vmulq_f32(ld1q_f32(scale8, 4), vcvtq_f32_s32(acc1)));
    }
}

/// Multiplies like [`sparse_cgemv8x4_neon`](super::neon::sparse_cgemv8x4_neon), with the `sdot` instruction.
#[target_feature(enable = "dotprod")]
pub(super) fn sparse_cgemv8x4_dotprod(
    out: &mut [f32],
    w: &[i8],
    idx: &[i32],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    // The 4 spare bytes let a position masked to MAX_INPUTS - 1 read 4 bytes in bounds. The
    // SparseIndex keeps every position below cols, so the mask never changes one.
    let mut x = [0i8; MAX_INPUTS + 4];
    quantize_inputs(&mut x, &_x[..cols]);
    let at = |pos: i32| pos as usize & (MAX_INPUTS - 1);

    let (mut idx, mut w) = (idx, w);
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let Some((&colblocks, rest)) = idx.split_first() else {
            break;
        };
        let (ids, rest) = rest.split_at(colblocks as usize);
        let (wg, wrest) = w.split_at(32 * colblocks as usize);
        (idx, w) = (rest, wrest);
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);

        for (&pos, w32) in ids.iter().zip(wg.chunks_exact(32)) {
            let vx = dup_s8x4(&x, at(pos));
            acc0 = vdotprod_native(acc0, ld1q_s8(w32, 0), vx);
            acc1 = vdotprod_native(acc1, ld1q_s8(w32, 16), vx);
        }

        st1q_f32(out8, 0, vmulq_f32(ld1q_f32(scale8, 0), vcvtq_f32_s32(acc0)));
        st1q_f32(out8, 4, vmulq_f32(ld1q_f32(scale8, 4), vcvtq_f32_s32(acc1)));
    }
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use rand_core::Rng;

    use super::*;
    use crate::{dnn::kernels, test_rng::TestRng};

    fn gen_f32(len: usize, seed: u32) -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        let mut rng = TestRng::from_iseed(seed);
        for _ in 0..len {
            v.push(rng.next_f32());
        }
        v
    }

    fn gen_i8(len: usize, seed: u32) -> Vec<i8> {
        let mut v = Vec::with_capacity(len);
        let mut rng = TestRng::from_iseed(seed);
        for _ in 0..len {
            v.push(((rng.next_u32() >> 16) as i8).wrapping_sub(64));
        }
        v
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn dotprod_dense_matches_scalar_reference() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }

        let rows = 16usize;
        let cols = 24usize;
        let w = gen_i8(rows * cols, 1);
        let scale = gen_f32(rows, 2);
        let x = gen_f32(cols, 3);

        let mut out_scalar = vec![0.0f32; rows];
        let mut out_dotprod = vec![0.0f32; rows];

        kernels::cgemv8x4_scalar(&mut out_scalar, &w, &scale, rows, cols, &x);
        // SAFETY: the test returned early unless runtime detection found DOTPROD.
        unsafe {
            cgemv8x4_dotprod(&mut out_dotprod, &w, &scale, rows, cols, &x);
        }

        for i in 0..rows {
            assert!(
                (out_scalar[i] - out_dotprod[i]).abs() <= 1e-3,
                "dense mismatch at {i}: scalar={} dotprod={}",
                out_scalar[i],
                out_dotprod[i]
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn dotprod_sparse_matches_scalar_reference() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }

        let rows = 16usize;
        let cols = 24usize;
        let idx = vec![3, 0, 4, 8, 3, 4, 12, 16];
        let w = gen_i8(3 * 32 * 2, 11);
        let scale = gen_f32(rows, 12);
        let x = gen_f32(cols, 13);

        let mut out_scalar = vec![0.0f32; rows];
        let mut out_dotprod = vec![0.0f32; rows];

        kernels::sparse_cgemv8x4_scalar(&mut out_scalar, &w, &idx, &scale, rows, cols, &x);
        // SAFETY: the test returned early unless runtime detection found DOTPROD.
        unsafe {
            sparse_cgemv8x4_dotprod(&mut out_dotprod, &w, &idx, &scale, rows, cols, &x);
        }

        for i in 0..rows {
            assert!(
                (out_scalar[i] - out_dotprod[i]).abs() <= 1e-3,
                "sparse mismatch at {i}: scalar={} dotprod={}",
                out_scalar[i],
                out_dotprod[i]
            );
        }
    }
}
