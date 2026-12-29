//! Vector math primitives for neural network inference.
//!
//! The scalar functions are the generic fallback functions from `dnn/vec.h`,
//! such as sgemv, cgemv and the tanh approximation. The functions with an
//! `arch` parameter run a SIMD kernel with the feature `simd`, and the scalar
//! one without it.
// Upstream C: `dnn/vec.h` (generic/no-optimization path)

use alloc::vec::Vec;

use crate::{arch::Arch, float};

pub(crate) const MAX_INPUTS: usize = 2048;

/// The most input columns the int8 kernels accept.
///
/// The AVX2 input quantizer stores 32 bytes for each full block of 8 columns,
/// so it writes up to byte `8 * (cols / 8) + 23` of its `MAX_INPUTS`-byte
/// buffer.
#[cfg(feature = "simd")]
pub(crate) const MAX_INT8_COLS: usize = MAX_INPUTS - 20;

/// A validated block index of an 8x4 block-sparse matrix.
///
/// For each group of 8 output rows the index lists the group's block count, then the first input
/// column of each block. Every column is a multiple of 4 with 4 columns in range, so the sparse
/// kernels can read inputs and weights without checking each block.
#[derive(Clone, Default, derive_more::Debug)]
pub struct SparseIndex {
    #[debug(skip)]
    idx: Vec<i32>,
    rows: usize,
    cols: usize,
    blocks: usize,
}

impl SparseIndex {
    /// Returns the index if it describes a matrix of `rows` outputs and `cols` inputs.
    // The sparse kernels would read out of bounds at a negative position.
    #[must_use]
    pub fn new(idx: Vec<i32>, rows: usize, cols: usize) -> Option<Self> {
        let nb_inputs = i32::try_from(cols).ok()?;
        let mut remain = i32::try_from(idx.len()).ok()?;
        let mut out_remain = i32::try_from(rows).ok()?;
        let mut pos_idx = 0usize;
        let mut blocks = 0usize;
        while remain > 0 {
            // Each group of 8 outputs lists at most one block per 4 inputs.
            if out_remain < 8 {
                return None;
            }
            let nb_blocks = *idx.get(pos_idx)?;
            if nb_blocks < 0 || nb_blocks >= remain || nb_blocks > nb_inputs / 4 {
                return None;
            }
            pos_idx += 1;
            for _ in 0..nb_blocks as usize {
                let pos = *idx.get(pos_idx)?;
                pos_idx += 1;
                if pos < 0 || pos > nb_inputs - 4 || (pos & 0x3) != 0 {
                    return None;
                }
            }
            out_remain -= 8;
            remain -= nb_blocks + 1;
            blocks += nb_blocks as usize;
        }
        if out_remain != 0 {
            return None;
        }
        Some(Self {
            idx,
            rows,
            cols,
            blocks,
        })
    }

    /// Returns the raw index stream.
    #[must_use]
    pub fn as_slice(&self) -> &[i32] {
        &self.idx
    }

    /// Returns the number of output rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of input columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the number of 8x4 blocks.
    ///
    /// The weights hold 32 values for each one.
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// Returns true when the index lists no groups.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.idx.is_empty()
    }
}

/// Returns `(int)v` as x86 computes it, with `i32::MIN` for NaN and values out of range.
#[inline]
fn x86_f64_to_i32(v: f64) -> i32 {
    if v.is_nan() || v >= 2_147_483_648.0 || v < -2_147_483_648.0 {
        i32::MIN
    } else {
        v as i32
    }
}

/// Quantizes an input as `vec.h` does: `(int)floor(.5+127*x)`, with `127*x` in float.
#[inline]
fn quantize_to_i8(x: f32) -> i8 {
    x86_f64_to_i32(float::floor(0.5f64 + f64::from(127.0f32 * x))) as i8
}

/// Quantizes an input as `vec_avx.h` does without AVX2: `127+(int)floor(.5+127*x)`.
///
/// `127*x` is computed in float, and the sum wraps into an `unsigned char`.
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
#[must_use]
pub(super) fn quantize_to_u8(x: f32) -> u8 {
    127i32.wrapping_add(x86_f64_to_i32(float::floor(
        0.5f64 + f64::from(127.0f32 * x),
    ))) as u8
}

// Keep float literals aligned with upstream C constants.
/// Approximates 2^x via IEEE 754 bit manipulation.
///
/// Returns 0 for NaN and for inputs up to -50. Inputs above 50 give the result
/// of 50.
// Upstream C: dnn/vec.h:lpcnet_exp2
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
#[must_use]
pub(crate) fn exp2_approx(x: f32) -> f32 {
    if x <= -50.0 || x.is_nan() {
        return 0.0;
    }
    let x = x.min(50.0);
    let integer = float::floorf(x) as i32;
    let frac = x - integer as f32;
    // K0 = 1, K1 = log(2), K2 = 3-4*log(2), K3 = 3*log(2) - 2
    let mut f = 0.99992522f32 + frac * (0.69583354 + frac * (0.22606716 + 0.078024523 * frac));
    let bits = f.to_bits();
    let bits = (bits.wrapping_add((integer as u32) << 23)) & 0x7fffffff;
    f = f32::from_bits(bits);
    f
}

/// Approximates e^x as `exp2_approx(x * 1.44269504)`.
// Upstream C: dnn/vec.h:lpcnet_exp
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "keeps the C literals"
)]
#[must_use]
pub(crate) fn exp_approx(x: f32) -> f32 {
    exp2_approx(x * 1.44269504)
}

/// Approximates tanh() using a Pade-like rational function.
///
/// `tanh(x) ~= x * (N0 + N1*x^2 + N2*x^4)/(D0 + D1*x^2 + D2*x^4)`, subject to
/// the +/- 1 bounds. The max error is around 6e-5.
// Upstream C: dnn/vec.h:tanh_approx
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
#[must_use]
pub(crate) fn tanh_approx(x: f32) -> f32 {
    const N0: f32 = 952.52801514;
    const N1: f32 = 96.39235687;
    const N2: f32 = 0.60863042;
    const D0: f32 = 952.72399902;
    const D1: f32 = 413.36801147;
    const D2: f32 = 11.88600922;

    let x2 = x * x;
    let num = (N2 * x2 + N1) * x2 + N0;
    let den = (D2 * x2 + D1) * x2 + D0;
    let result = num * x / den;
    result.clamp(-1.0, 1.0)
}

/// Approximates the sigmoid function as `0.5 + 0.5 * tanh(0.5 * x)`.
// Upstream C: dnn/vec.h:sigmoid_approx
#[must_use]
pub(crate) fn sigmoid_approx(x: f32) -> f32 {
    0.5 + 0.5 * tanh_approx(0.5 * x)
}

/// Computes the unnormalized softmax of a slice, exp() of each value, in scalar code.
// Upstream C: dnn/vec.h:softmax
#[cfg_attr(
    all(feature = "simd", target_arch = "aarch64"),
    allow(dead_code, reason = "the NEON kernel replaces it")
)]
pub fn softmax_scalar(x: &mut [f32]) {
    for v in x {
        *v = exp_approx(*v);
    }
}

/// Approximates tanh() for a slice, in scalar code.
// Upstream C: dnn/vec.h:vec_tanh
#[cfg_attr(
    all(feature = "simd", target_arch = "aarch64"),
    allow(dead_code, reason = "the NEON kernel replaces it")
)]
pub fn vec_tanh_scalar(x: &mut [f32]) {
    for v in x {
        *v = tanh_approx(*v);
    }
}

/// Approximates the sigmoid function for a slice, in scalar code.
// Upstream C: dnn/vec.h:vec_sigmoid
#[cfg_attr(
    all(feature = "simd", target_arch = "aarch64"),
    allow(dead_code, reason = "the NEON kernel replaces it")
)]
pub fn vec_sigmoid_scalar(x: &mut [f32]) {
    for v in x {
        *v = sigmoid_approx(*v);
    }
}

// -- Dispatch wrappers --

/// Returns `true` when the active int8 GEMV path uses unsigned u8 quantization.
///
/// The int8 layers then use `subias` instead of `bias`. Upstream C defines
/// `USE_SU_BIAS` for all x86 `vec_avx.h` variants (AVX2 and SSE2/SSE4 emulation
/// paths), not just AVX2.
// Upstream C: dnn/vec_avx.h:USE_SU_BIAS
#[cfg(feature = "simd")]
#[inline]
#[must_use]
pub(crate) fn has_su_kernels(arch: Arch) -> bool {
    super::simd::has_su_kernels(arch)
}

/// Returns `false`, because [`cgemv8x4_scalar`] quantizes to `i8`.
#[cfg(not(feature = "simd"))]
#[inline]
#[must_use]
pub(crate) fn has_su_kernels(_arch: Arch) -> bool {
    false
}

/// Dispatches [`softmax_scalar`] to the best kernel for `arch`.
#[cfg(feature = "simd")]
#[inline]
pub fn softmax(x: &mut [f32], arch: Arch) {
    super::simd::softmax(x, arch);
}

/// Runs [`softmax_scalar`], the only kernel without the feature `simd`.
#[cfg(not(feature = "simd"))]
#[inline]
pub fn softmax(x: &mut [f32], _arch: Arch) {
    softmax_scalar(x);
}

/// Dispatches [`vec_tanh_scalar`] to the best kernel for `arch`.
#[cfg(feature = "simd")]
#[inline]
pub fn vec_tanh(x: &mut [f32], arch: Arch) {
    super::simd::vec_tanh(x, arch);
}

/// Runs [`vec_tanh_scalar`], the only kernel without the feature `simd`.
#[cfg(not(feature = "simd"))]
#[inline]
pub fn vec_tanh(x: &mut [f32], _arch: Arch) {
    vec_tanh_scalar(x);
}

/// Dispatches [`vec_sigmoid_scalar`] to the best kernel for `arch`.
#[cfg(feature = "simd")]
#[inline]
pub fn vec_sigmoid(x: &mut [f32], arch: Arch) {
    super::simd::vec_sigmoid(x, arch);
}

/// Runs [`vec_sigmoid_scalar`], the only kernel without the feature `simd`.
#[cfg(not(feature = "simd"))]
#[inline]
pub fn vec_sigmoid(x: &mut [f32], _arch: Arch) {
    vec_sigmoid_scalar(x);
}

/// Dispatches [`sgemv_scalar`] to the best kernel for `arch`.
#[cfg(feature = "simd")]
#[inline]
pub fn sgemv(
    out: &mut [f32],
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
    arch: Arch,
) {
    super::simd::sgemv(out, weights, rows, cols, col_stride, x, arch);
}

/// Runs [`sgemv_scalar`], the only kernel without the feature `simd`.
#[cfg(not(feature = "simd"))]
#[inline]
pub fn sgemv(
    out: &mut [f32],
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
    _arch: Arch,
) {
    sgemv_scalar(out, weights, rows, cols, col_stride, x);
}

/// Dispatches [`sparse_sgemv8x4_scalar`] to the best kernel for `arch`.
#[cfg(feature = "simd")]
#[inline]
pub fn sparse_sgemv8x4(out: &mut [f32], w: &[f32], idx: &SparseIndex, x: &[f32], arch: Arch) {
    super::simd::sparse_sgemv8x4(out, w, idx, x, arch);
}

/// Runs [`sparse_sgemv8x4_scalar`], the only kernel without the feature `simd`.
#[cfg(not(feature = "simd"))]
#[inline]
pub fn sparse_sgemv8x4(out: &mut [f32], w: &[f32], idx: &SparseIndex, x: &[f32], _arch: Arch) {
    sparse_sgemv8x4_scalar(out, w, idx.as_slice(), idx.rows(), x);
}

/// Dispatches [`cgemv8x4_scalar`] to the best kernel for `arch`.
///
/// The kernels for x86 quantize to `u8`, so the caller adds `subias` instead of
/// `bias`.
#[cfg(feature = "simd")]
#[inline]
pub fn cgemv8x4(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    arch: Arch,
) {
    super::simd::cgemv8x4(out, w, scale, rows, cols, x, arch);
}

/// Runs [`cgemv8x4_scalar`], the only kernel without the feature `simd`.
#[cfg(not(feature = "simd"))]
#[inline]
pub fn cgemv8x4(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    _arch: Arch,
) {
    cgemv8x4_scalar(out, w, scale, rows, cols, x);
}

/// Dispatches [`sparse_cgemv8x4_scalar`] to the best kernel for `arch`.
///
/// The kernels for x86 quantize to `u8`, so the caller adds `subias` instead of
/// `bias`.
#[cfg(feature = "simd")]
#[inline]
pub fn sparse_cgemv8x4(
    out: &mut [f32],
    w: &[i8],
    idx: &SparseIndex,
    scale: &[f32],
    x: &[f32],
    arch: Arch,
) {
    super::simd::sparse_cgemv8x4(out, w, idx, scale, x, arch);
}

/// Runs [`sparse_cgemv8x4_scalar`], the only kernel without the feature `simd`.
#[cfg(not(feature = "simd"))]
#[inline]
pub fn sparse_cgemv8x4(
    out: &mut [f32],
    w: &[i8],
    idx: &SparseIndex,
    scale: &[f32],
    x: &[f32],
    _arch: Arch,
) {
    sparse_cgemv8x4_scalar(out, w, idx.as_slice(), scale, idx.rows(), idx.cols(), x);
}

/// Multiplies a dense float matrix with a vector: `out = weights * x`, in scalar code.
///
/// Weights are stored column-major with `col_stride` elements per column.
/// `out` has `rows` elements, `x` has `cols` elements.
// Upstream C: dnn/vec.h:sgemv
#[cfg_attr(
    all(feature = "simd", target_arch = "aarch64"),
    allow(dead_code, reason = "the NEON kernel replaces it")
)]
pub fn sgemv_scalar(
    out: &mut [f32],
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
) {
    out[..rows].fill(0.0);
    // Process in blocks of 8 when possible for better cache behavior
    if rows & 0xf == 0 {
        // 16-aligned rows
        for i in (0..rows).step_by(16) {
            for j in 0..cols {
                let w = &weights[j * col_stride + i..];
                let xj = x[j];
                for k in 0..16 {
                    out[i + k] += w[k] * xj;
                }
            }
        }
    } else if rows & 0x7 == 0 {
        // 8-aligned rows
        for i in (0..rows).step_by(8) {
            for j in 0..cols {
                let w = &weights[j * col_stride + i..];
                let xj = x[j];
                for k in 0..8 {
                    out[i + k] += w[k] * xj;
                }
            }
        }
    } else {
        for i in 0..rows {
            for j in 0..cols {
                out[i] += weights[j * col_stride + i] * x[j];
            }
        }
    }
}

/// Multiplies an 8x4 block-sparse float matrix with a vector, in scalar code.
///
/// `idx` contains: for each 8-row block, first the number of column-blocks,
/// then for each column-block, the starting column position.
/// `w` contains the 8x4 weight blocks packed sequentially.
// Upstream C: dnn/vec.h:sparse_sgemv8x4
#[cfg_attr(
    all(feature = "simd", target_arch = "aarch64"),
    allow(dead_code, reason = "the NEON kernel replaces it")
)]
pub fn sparse_sgemv8x4_scalar(out: &mut [f32], w: &[f32], idx: &[i32], rows: usize, x: &[f32]) {
    out[..rows].fill(0.0);
    let mut w_pos = 0;
    let mut idx_pos = 0;
    for i in (0..rows).step_by(8) {
        let cols = idx[idx_pos] as usize;
        idx_pos += 1;
        for _j in 0..cols {
            let pos = idx[idx_pos] as usize;
            idx_pos += 1;
            let xj0 = x[pos];
            let xj1 = x[pos + 1];
            let xj2 = x[pos + 2];
            let xj3 = x[pos + 3];
            for k in 0..8 {
                // C adds the four products one after another. One sum of them rounds differently.
                out[i + k] += w[w_pos + k] * xj0;
                out[i + k] += w[w_pos + 8 + k] * xj1;
                out[i + k] += w[w_pos + 16 + k] * xj2;
                out[i + k] += w[w_pos + 24 + k] * xj3;
            }
            w_pos += 32;
        }
    }
}

/// Multiplies a dense int8 matrix, stored in 8x4 blocks, with a vector, in scalar code.
///
/// Input `_x` is quantized to int8 via `floor(0.5 + 127*x)`, dotted with int8
/// weights, then scaled per-output by `scale[i]`.
// Upstream C: dnn/vec.h:cgemv8x4 (non-USE_SU_BIAS path)
#[cfg_attr(
    all(
        feature = "simd",
        any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")
    ),
    allow(dead_code, reason = "the NEON and x86 kernels replace it")
)]
pub fn cgemv8x4_scalar(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    // Quantize input to int8
    let mut x = [0i8; MAX_INPUTS];
    for i in 0..cols {
        x[i] = quantize_to_i8(_x[i]);
    }
    out[..rows].fill(0.0);
    let mut w_pos = 0;
    for i in (0..rows).step_by(8) {
        for j in (0..cols).step_by(4) {
            let xj0 = f32::from(x[j]);
            let xj1 = f32::from(x[j + 1]);
            let xj2 = f32::from(x[j + 2]);
            let xj3 = f32::from(x[j + 3]);
            for k in 0..8 {
                out[i + k] += f32::from(w[w_pos + k * 4]) * xj0
                    + f32::from(w[w_pos + k * 4 + 1]) * xj1
                    + f32::from(w[w_pos + k * 4 + 2]) * xj2
                    + f32::from(w[w_pos + k * 4 + 3]) * xj3;
            }
            w_pos += 32;
        }
    }
    for (out_i, &scale_i) in out.iter_mut().zip(scale.iter()).take(rows) {
        *out_i *= scale_i;
    }
}

/// Multiplies a dense int8 matrix, stored in 8x4 blocks, with a vector, as the SU-bias variant.
///
/// Input `_x` is quantized to unsigned u8 via `127 + floor(0.5 + 127*x)`,
/// matching x86 `USE_SU_BIAS` behavior in upstream C (`vec_avx.h` and `vec.h`).
// Upstream C: dnn/vec.h:cgemv8x4 (USE_SU_BIAS path)
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) fn cgemv8x4_scalar_su(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    let mut x = [0u8; MAX_INPUTS];
    for i in 0..cols {
        x[i] = quantize_to_u8(_x[i]);
    }
    let mut w_pos = 0;
    for i in (0..rows).step_by(8) {
        let mut acc = [0i32; 8];
        for j in (0..cols).step_by(4) {
            let xj0 = i32::from(x[j]);
            let xj1 = i32::from(x[j + 1]);
            let xj2 = i32::from(x[j + 2]);
            let xj3 = i32::from(x[j + 3]);
            for k in 0..8 {
                acc[k] += i32::from(w[w_pos + k * 4]) * xj0
                    + i32::from(w[w_pos + k * 4 + 1]) * xj1
                    + i32::from(w[w_pos + k * 4 + 2]) * xj2
                    + i32::from(w[w_pos + k * 4 + 3]) * xj3;
            }
            w_pos += 32;
        }
        for k in 0..8 {
            out[i + k] = acc[k] as f32 * scale[i + k];
        }
    }
}

/// Multiplies an 8x4 block-sparse int8 matrix with a vector, in scalar code.
///
/// Same quantization as `cgemv8x4` but with sparse block indices.
// Upstream C: dnn/vec.h:sparse_cgemv8x4 (non-USE_SU_BIAS path)
#[cfg_attr(
    all(
        feature = "simd",
        any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")
    ),
    allow(dead_code, reason = "the NEON and x86 kernels replace it")
)]
pub fn sparse_cgemv8x4_scalar(
    out: &mut [f32],
    w: &[i8],
    idx: &[i32],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    // Quantize input to int8
    let mut x = [0i8; MAX_INPUTS];
    for i in 0..cols {
        x[i] = quantize_to_i8(_x[i]);
    }
    out[..rows].fill(0.0);
    let mut w_pos = 0;
    let mut idx_pos = 0;
    for i in (0..rows).step_by(8) {
        let colblocks = idx[idx_pos] as usize;
        idx_pos += 1;
        for _j in 0..colblocks {
            let pos = idx[idx_pos] as usize;
            idx_pos += 1;
            let xj0 = i32::from(x[pos]);
            let xj1 = i32::from(x[pos + 1]);
            let xj2 = i32::from(x[pos + 2]);
            let xj3 = i32::from(x[pos + 3]);
            for k in 0..8 {
                out[i + k] += (i32::from(w[w_pos + k * 4]) * xj0
                    + i32::from(w[w_pos + k * 4 + 1]) * xj1
                    + i32::from(w[w_pos + k * 4 + 2]) * xj2
                    + i32::from(w[w_pos + k * 4 + 3]) * xj3) as f32;
            }
            w_pos += 32;
        }
    }
    for i in 0..rows {
        out[i] *= scale[i];
    }
}

/// Multiplies an 8x4 block-sparse int8 matrix with a vector, as the SU-bias variant.
///
/// Input `_x` is quantized to unsigned u8 via `127 + floor(0.5 + 127*x)`,
/// matching x86 `USE_SU_BIAS` behavior in upstream C.
// Upstream C: dnn/vec.h:sparse_cgemv8x4 (USE_SU_BIAS path)
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) fn sparse_cgemv8x4_scalar_su(
    out: &mut [f32],
    w: &[i8],
    idx: &[i32],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    let mut x = [0u8; MAX_INPUTS];
    for i in 0..cols {
        x[i] = quantize_to_u8(_x[i]);
    }
    let mut w_pos = 0;
    let mut idx_pos = 0;
    for i in (0..rows).step_by(8) {
        let mut acc = [0i32; 8];
        let colblocks = idx[idx_pos] as usize;
        idx_pos += 1;
        for _j in 0..colblocks {
            let pos = idx[idx_pos] as usize;
            idx_pos += 1;
            let xj0 = i32::from(x[pos]);
            let xj1 = i32::from(x[pos + 1]);
            let xj2 = i32::from(x[pos + 2]);
            let xj3 = i32::from(x[pos + 3]);
            for k in 0..8 {
                acc[k] += i32::from(w[w_pos + k * 4]) * xj0
                    + i32::from(w[w_pos + k * 4 + 1]) * xj1
                    + i32::from(w[w_pos + k * 4 + 2]) * xj2
                    + i32::from(w[w_pos + k * 4 + 3]) * xj3;
            }
            w_pos += 32;
        }
        for k in 0..8 {
            out[i + k] = acc[k] as f32 * scale[i + k];
        }
    }
}

/// Adds `x` to `out`.
#[cfg(feature = "simd")]
#[inline]
pub(crate) fn add_assign(out: &mut [f32], x: &[f32], arch: Arch) {
    super::simd::add_assign(out, x, arch);
}

/// Adds `x` to `out`.
#[cfg(not(feature = "simd"))]
#[inline]
pub(crate) fn add_assign(out: &mut [f32], x: &[f32], _arch: Arch) {
    add_assign_scalar(out, x);
}

/// Adds `x` to `out`.
#[inline(always)]
pub(crate) fn add_assign_scalar(out: &mut [f32], x: &[f32]) {
    for (out, &x) in out.iter_mut().zip(x) {
        *out += x;
    }
}

#[cfg(all(feature = "simd", feature = "deep-plc"))]
#[inline]
pub(crate) fn conv2d_3x3(
    out: &mut [f32],
    weights: &[f32],
    in_channels: usize,
    out_channels: usize,
    input: &[f32],
    height: usize,
    hstride: usize,
    arch: Arch,
) {
    super::simd::conv2d_3x3(
        out,
        weights,
        in_channels,
        out_channels,
        input,
        height,
        hstride,
        arch,
    );
}

#[cfg(all(not(feature = "simd"), feature = "deep-plc"))]
#[inline]
pub(crate) fn conv2d_3x3(
    out: &mut [f32],
    weights: &[f32],
    in_channels: usize,
    out_channels: usize,
    input: &[f32],
    height: usize,
    hstride: usize,
    _arch: Arch,
) {
    conv2d_3x3_scalar(
        out,
        weights,
        in_channels,
        out_channels,
        input,
        height,
        hstride,
    );
}

/// Computes non-padded convolution with 3x3 kernels, processing one frame at a time.
///
/// `input` is `[3 x in_channels x (height + 2)]` and `weights` is
/// `[out_channels x in_channels x 3 x 3]`. The output is stored as
/// `[out_channels x height]`, with `hstride` values from one channel to the
/// next.
// Upstream C: dnn/nnet_arch.h:conv2d_3x3_float
#[cfg(feature = "deep-plc")]
#[inline(always)]
pub(crate) fn conv2d_3x3_scalar(
    out: &mut [f32],
    weights: &[f32],
    in_channels: usize,
    out_channels: usize,
    input: &[f32],
    height: usize,
    hstride: usize,
) {
    let in_stride = height + 2;
    let time_stride = in_channels * in_stride;
    for i in 0..out_channels {
        let out = &mut out[i * hstride..][..height];
        out.fill(0.0);
        for m in 0..in_channels {
            let w = &weights[(i * in_channels + m) * 9..][..9];
            let triples =
                |t: usize| input[t * time_stride + m * in_stride..][..in_stride].windows(3);
            let frames = triples(0).zip(triples(1)).zip(triples(2));
            for (out, ((x0, x1), x2)) in out.iter_mut().zip(frames) {
                *out += w[0] * x0[0]
                    + w[1] * x0[1]
                    + w[2] * x0[2]
                    + w[3] * x1[0]
                    + w[4] * x1[1]
                    + w[5] * x1[2]
                    + w[6] * x2[0]
                    + w[7] * x2[1]
                    + w[8] * x2[2];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use rand_core::Rng;

    use super::*;
    use crate::{arch::select_arch, test_rng::TestRng};

    fn gen_signal(len: usize, seed: u32) -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        let mut rng = TestRng::from_iseed(seed);
        for _ in 0..len {
            v.push(rng.next_f32());
        }
        v
    }

    fn gen_weights_f32(n: usize, seed: u32) -> Vec<f32> {
        gen_signal(n, seed)
    }

    fn gen_weights_i8(n: usize, seed: u32) -> Vec<i8> {
        let mut v = Vec::with_capacity(n);
        let mut rng = TestRng::from_iseed(seed);
        for _ in 0..n {
            v.push((rng.next_u32() % 128) as i8);
        }
        v
    }

    #[test]
    fn cgemv8x4_output_is_independent_of_the_row_count() {
        let arch = select_arch();
        let mut rng = TestRng::from_iseed(7);
        for rows in [8, 16, 24, 40, 64] {
            for cols in [4, 12, 16, 20, 60, 128, 260] {
                let w: Vec<i8> = (0..rows * cols).map(|_| rng.next_u32() as i8).collect();
                let scale = gen_signal(rows, rng.next_u32());
                let x = gen_signal(cols, rng.next_u32());
                let mut out = vec![0.0; rows];
                cgemv8x4(&mut out, &w, &scale, rows, cols, &x, arch);

                let mut by_block = vec![0.0; rows];
                for (i, w) in w.chunks_exact(8 * cols).enumerate() {
                    let block = 8 * i..8 * i + 8;
                    let out = &mut by_block[block.clone()];
                    cgemv8x4(out, w, &scale[block], 8, cols, &x, arch);
                }
                assert_eq!(out, by_block, "rows {rows}, cols {cols}");
            }
        }
    }

    #[test]
    fn test_vec_tanh_scalar_approx() {
        // Scalar Padé approximation with true division: max error ~6e-5 vs f64 tanh.
        for &n in &[1, 4, 7, 8, 15, 16, 64, 256] {
            let x = gen_signal(n, 42);
            let mut y_scalar = x.clone();
            vec_tanh_scalar(&mut y_scalar);
            for i in 0..n {
                let reference = f64::from(x[i]).tanh() as f32;
                assert!(
                    (y_scalar[i] - reference).abs() < 1e-4,
                    "vec_tanh_scalar vs f64 tanh at [{}]: scalar={} ref={} (n={})",
                    i,
                    y_scalar[i],
                    reference,
                    n
                );
            }
        }
    }

    #[test]
    fn test_vec_tanh_dispatch_approx() {
        // SIMD paths use approximate reciprocal (vrecpe/rcp_ps) instead of
        // true division. x86 _mm256_rcp_ps gives ~12-bit precision (max err ~3e-4),
        // ARM vrecpeq_f32 gives ~8-bit precision (max err ~2e-3).
        for &n in &[1, 4, 7, 8, 15, 16, 64, 256] {
            let arch = select_arch();
            let x = gen_signal(n, 42);
            let mut y_dispatch = x.clone();
            vec_tanh(&mut y_dispatch, arch);
            for i in 0..n {
                let reference = f64::from(x[i]).tanh() as f32;
                assert!(
                    (y_dispatch[i] - reference).abs() < 2e-3,
                    "vec_tanh dispatch vs f64 tanh at [{}]: dispatch={} ref={} (n={})",
                    i,
                    y_dispatch[i],
                    reference,
                    n
                );
            }
        }
    }

    #[test]
    fn test_vec_sigmoid_scalar_approx() {
        // Scalar sigmoid = 0.5 + 0.5 * tanh(0.5*x): max error ~3e-5.
        for &n in &[1, 4, 7, 8, 15, 16, 64, 256] {
            let x = gen_signal(n, 123);
            let mut y_scalar = x.clone();
            vec_sigmoid_scalar(&mut y_scalar);
            for i in 0..n {
                let reference = (1.0 / (1.0 + (-f64::from(x[i])).exp())) as f32;
                assert!(
                    (y_scalar[i] - reference).abs() < 1e-4,
                    "vec_sigmoid_scalar vs f64 sigmoid at [{}]: scalar={} ref={} (n={})",
                    i,
                    y_scalar[i],
                    reference,
                    n
                );
            }
        }
    }

    #[test]
    fn test_vec_sigmoid_dispatch_approx() {
        // SIMD sigmoid uses approximate reciprocal: max error ~2e-4 (x86),
        // ~1e-3 (ARM vrecpeq_f32 with ~8-bit precision).
        for &n in &[1, 4, 7, 8, 15, 16, 64, 256] {
            let arch = select_arch();
            let x = gen_signal(n, 123);
            let mut y_dispatch = x.clone();
            vec_sigmoid(&mut y_dispatch, arch);
            for i in 0..n {
                let reference = (1.0 / (1.0 + (-f64::from(x[i])).exp())) as f32;
                assert!(
                    (y_dispatch[i] - reference).abs() < 2e-3,
                    "vec_sigmoid dispatch vs f64 sigmoid at [{}]: dispatch={} ref={} (n={})",
                    i,
                    y_dispatch[i],
                    reference,
                    n
                );
            }
        }
    }

    #[test]
    fn test_softmax_dispatch_matches_scalar() {
        for &n in &[1, 4, 7, 8, 15, 16, 64, 256] {
            let arch = select_arch();
            let x = gen_signal(n, 77);
            let mut y_scalar = x.clone();
            let mut y_dispatch = x.clone();
            softmax_scalar(&mut y_scalar);
            softmax(&mut y_dispatch, arch);
            for i in 0..n {
                let tol = y_scalar[i].abs() * 1e-4 + 1e-6;
                assert!(
                    (y_scalar[i] - y_dispatch[i]).abs() < tol,
                    "softmax mismatch at [{}]: scalar={} dispatch={} (n={})",
                    i,
                    y_scalar[i],
                    y_dispatch[i],
                    n
                );
            }
        }
    }

    #[test]
    fn test_sgemv_dispatch_matches_scalar() {
        for &(rows, cols) in &[(8, 8), (16, 8), (16, 16), (64, 32), (128, 64)] {
            let arch = select_arch();
            let weights = gen_weights_f32(rows * cols, 42);
            let x = gen_signal(cols, 123);
            let mut out_scalar = vec![0.0f32; rows];
            let mut out_dispatch = vec![0.0f32; rows];
            sgemv_scalar(&mut out_scalar, &weights, rows, cols, rows, &x);
            sgemv(&mut out_dispatch, &weights, rows, cols, rows, &x, arch);
            for i in 0..rows {
                let tol = out_scalar[i].abs() * 1e-4 + 1e-4;
                assert!(
                    (out_scalar[i] - out_dispatch[i]).abs() < tol,
                    "sgemv mismatch at [{}]: scalar={} dispatch={} ({}x{})",
                    i,
                    out_scalar[i],
                    out_dispatch[i],
                    rows,
                    cols
                );
            }
        }
    }

    #[test]
    fn test_cgemv8x4_dispatch_runs_without_error() {
        // NOTE: SIMD cgemv8x4 uses unsigned u8 quantization (127 + round(127*x))
        // while scalar uses signed i8 (round(0.5 + 127*x)). These produce different
        // results intentionally — the subias in LinearLayer compensates at the bias step.
        // Here we just verify the dispatch runs without error and produces finite results.
        for &(rows, cols) in &[(8, 8), (16, 16), (64, 32)] {
            let arch = select_arch();
            let w = gen_weights_i8(rows * cols, 42);
            let scale: Vec<f32> = (0..rows).map(|i| 0.01 + 0.001 * i as f32).collect();
            let x = gen_signal(cols, 99);
            let mut out = vec![0.0f32; rows];
            cgemv8x4(&mut out, &w, &scale, rows, cols, &x, arch);
            for (i, out_i) in out.iter().enumerate().take(rows) {
                assert!(
                    out_i.is_finite(),
                    "cgemv8x4 non-finite at [{}]: {} ({}x{})",
                    i,
                    out_i,
                    rows,
                    cols
                );
            }
        }
    }

    #[test]
    fn test_sparse_sgemv8x4_dispatch_matches_scalar() {
        // 16 output rows, 2 blocks of 8. Each block has 2 column-blocks of 4 cols.
        let arch = select_arch();
        let rows = 16;
        let idx = vec![
            2i32, 0, 4, // block 0: 2 col-blocks at positions 0, 4
            2, 0, 4, // block 1: 2 col-blocks at positions 0, 4
        ];
        let w = gen_weights_f32(32 * 4, 42); // 4 col-blocks * 32 floats each
        let x = gen_signal(8, 123);
        let mut out_scalar = vec![0.0f32; rows];
        let mut out_dispatch = vec![0.0f32; rows];
        sparse_sgemv8x4_scalar(&mut out_scalar, &w, &idx, rows, &x);
        let sparse = SparseIndex::new(idx.clone(), rows, 8).expect("valid index");
        sparse_sgemv8x4(&mut out_dispatch, &w, &sparse, &x, arch);
        for i in 0..rows {
            let tol = out_scalar[i].abs() * 1e-4 + 1e-4;
            assert!(
                (out_scalar[i] - out_dispatch[i]).abs() < tol,
                "sparse_sgemv8x4 mismatch at [{}]: scalar={} dispatch={}",
                i,
                out_scalar[i],
                out_dispatch[i]
            );
        }
    }

    #[test]
    fn test_sparse_cgemv8x4_dispatch_runs_without_error() {
        // Same note as cgemv8x4: SIMD uses u8 quantization, scalar uses i8.
        // Just verify the dispatch runs and produces finite results.
        let arch = select_arch();
        let rows = 8;
        let cols = 8;
        let idx = vec![2i32, 0, 4]; // 2 col-blocks at positions 0 and 4
        let w = gen_weights_i8(32 * 2, 42); // 2 col-blocks * 32 bytes each
        let scale: Vec<f32> = (0..rows).map(|i| 0.01 + 0.001 * i as f32).collect();
        let x = gen_signal(cols, 99);
        let mut out = vec![0.0f32; rows];
        let sparse = SparseIndex::new(idx, rows, cols).expect("valid index");
        sparse_cgemv8x4(&mut out, &w, &sparse, &scale, &x, arch);
        for (i, out_i) in out.iter().enumerate().take(rows) {
            assert!(
                out_i.is_finite(),
                "sparse_cgemv8x4 non-finite at [{}]: {}",
                i,
                out_i
            );
        }
    }
}
