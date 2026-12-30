//! Neural network of the tonality analysis.
// Upstream C: `src/mlp.c`

use crate::opus::analysis::mlp_weights::{LAYER0, LAYER1, LAYER2};

// Upstream C: src/mlp.h:WEIGHTS_SCALE
pub(super) const WEIGHTS_SCALE: f32 = 1.0f32 / 128f32;

/// Adds the product of an `n` by `m` matrix and `x` to `out`.
///
/// `weights` holds the element of row `i` and column `j` at `i + j * col_stride`. The products are
/// added to `out` one by one, because the order of the additions decides the rounding.
// Upstream C: src/mlp.c:gemm_accum
#[inline(never)] // Inlined, the network would contain 8 copies.
fn gemm_accum(out: &mut [f32], weights: &[i8], n: usize, m: usize, col_stride: usize, x: &[f32]) {
    debug_assert_eq!(out.len(), n);
    debug_assert_eq!(x.len(), m);
    debug_assert!(m == 0 || weights.len() >= n + (m - 1) * col_stride);
    // C computes row after row. Several rows at once give the same sums, and the compiler uses SIMD.
    let (blocks, tail) = out.as_chunks_mut::<8>();
    let mut rows = weights;
    for block in blocks {
        let mut sums = *block;
        for (column, &x) in rows.windows(8).step_by(col_stride).zip(x) {
            for (sum, &weight) in sums.iter_mut().zip(column) {
                *sum += f32::from(weight) * x;
            }
        }
        *block = sums;
        rows = &rows[8..];
    }
    for (i, out) in tail.iter_mut().enumerate() {
        for (&weight, &x) in rows[i..].iter().step_by(col_stride).zip(x) {
            *out += f32::from(weight) * x;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ActivationFunction {
    Tansig,
    Sigmoid,
}

// Upstream C: src/mlp.h:AnalysisDenseLayer
#[derive(Clone, Copy, derive_more::Debug)]
pub(super) struct DenseLayer {
    #[debug(skip)]
    pub bias: &'static [i8],
    #[debug(skip)]
    pub input_weights: &'static [i8],
    pub activation: ActivationFunction,
}

impl DenseLayer {
    #[must_use]
    pub(super) fn nb_inputs(&self) -> usize {
        self.input_weights.len() / self.nb_neurons()
    }

    #[must_use]
    pub(super) fn nb_neurons(&self) -> usize {
        self.bias.len()
    }

    // Upstream C: src/mlp.c:analysis_compute_dense
    #[inline]
    pub(super) fn compute(&self, out: &mut [f32], input: &[f32]) {
        let n = self.nb_neurons();
        let m = self.nb_inputs();
        assert_eq!(n, out.len());
        assert_eq!(m, input.len());

        for (out, &bias) in out.iter_mut().zip(self.bias.iter()) {
            *out = f32::from(bias);
        }

        gemm_accum(out, self.input_weights, n, m, n, input);

        for out in out.iter_mut() {
            *out *= WEIGHTS_SCALE;
        }

        match self.activation {
            ActivationFunction::Tansig => {
                for out in out.iter_mut() {
                    *out = tansig_approx(*out);
                }
            }
            ActivationFunction::Sigmoid => {
                for out in out.iter_mut() {
                    *out = sigmoid_approx(*out);
                }
            }
        }
    }
}

// Upstream C: src/mlp.h:AnalysisGRULayer
#[derive(Clone, Copy, derive_more::Debug)]
pub(super) struct GruLayer {
    // `bias`, `input_weights` and `recurrent_weights` are three concatenated matrices for update, reset and output components
    #[debug(skip)]
    pub bias: &'static [i8],
    #[debug(skip)]
    pub input_weights: &'static [i8],
    #[debug(skip)]
    pub recurrent_weights: &'static [i8],
}

impl GruLayer {
    #[must_use]
    pub(super) fn nb_inputs(&self) -> usize {
        self.input_weights.len() / self.nb_neurons() / 3
    }

    #[must_use]
    pub(super) fn nb_neurons(&self) -> usize {
        self.bias.len() / 3
    }

    // Upstream C: src/mlp.c:analysis_compute_gru
    #[inline]
    pub(super) fn compute(&self, state: &mut [f32], input: &[f32]) {
        const MAX_NEURONS: usize = 32;

        let n = self.nb_neurons();
        let m = self.nb_inputs();
        assert_eq!(n, state.len());
        assert_eq!(m, input.len());

        assert!(n <= MAX_NEURONS);

        let col_stride = 3 * n;

        // Bias sub-slices (3 concatenated vectors of length n)
        let bias0 = &self.bias[..n];
        let bias1 = &self.bias[n..2 * n];
        let bias2 = &self.bias[2 * n..3 * n];

        // Weight sub-slices: each sub-matrix starts at offset 0, n, or 2*n within the interleaved layout
        let iw0 = self.input_weights;
        let iw1 = &self.input_weights[n..];
        let iw2 = &self.input_weights[2 * n..];
        let rw0 = self.recurrent_weights;
        let rw1 = &self.recurrent_weights[n..];
        let rw2 = &self.recurrent_weights[2 * n..];

        let mut z: [f32; MAX_NEURONS] = [0.; MAX_NEURONS];
        let mut r: [f32; MAX_NEURONS] = [0.; MAX_NEURONS];
        let mut h: [f32; MAX_NEURONS] = [0.; MAX_NEURONS];
        let z = &mut z[..n];
        let r = &mut r[..n];
        let h = &mut h[..n];

        /* Compute update gate. */
        for (z, &bias) in z.iter_mut().zip(bias0.iter()) {
            *z = f32::from(bias);
        }
        gemm_accum(z, iw0, n, m, col_stride, input);
        gemm_accum(z, rw0, n, n, col_stride, state);
        for z in z.iter_mut() {
            *z = sigmoid_approx(WEIGHTS_SCALE * *z);
        }

        /* Compute reset gate. */
        for (r, &bias) in r.iter_mut().zip(bias1.iter()) {
            *r = f32::from(bias);
        }
        gemm_accum(r, iw1, n, m, col_stride, input);
        gemm_accum(r, rw1, n, n, col_stride, state);
        for r in r.iter_mut() {
            *r = sigmoid_approx(WEIGHTS_SCALE * *r);
        }

        /* Compute output. */
        for (h, &bias) in h.iter_mut().zip(bias2.iter()) {
            *h = f32::from(bias);
        }
        let mut tmp: [f32; MAX_NEURONS] = [0.; MAX_NEURONS];
        let tmp = &mut tmp[..n];
        for ((tmp, &s), &r) in tmp.iter_mut().zip(state.iter()).zip(r.iter()) {
            *tmp = s * r;
        }
        gemm_accum(h, iw2, n, m, col_stride, input);
        gemm_accum(h, rw2, n, n, col_stride, tmp);
        for ((h, &s), &z) in h.iter_mut().zip(state.iter()).zip(z.iter()) {
            *h = z * s + (1.0 - z) * tansig_approx(WEIGHTS_SCALE * *h);
        }
        for (state, &h) in state.iter_mut().zip(h.iter()) {
            *state = h;
        }
    }
}

/// Returns a rational approximation of tanh(x).
// Upstream C: src/mlp.c:tansig_approx
#[inline]
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
#[must_use]
pub(super) fn tansig_approx(x: f32) -> f32 {
    const N0: f32 = 952.528_015_14;
    const N1: f32 = 96.392_356_87;
    const N2: f32 = 0.608_630_4;
    const D0: f32 = 952.723_999_02;
    const D1: f32 = 413.368_011_47;
    const D2: f32 = 11.886_009_22;

    let x2 = x * x;
    // fmadd(a, b, c) = a*b + c
    let num = (N2 * x2 + N1) * x2 + N0;
    let den = (D2 * x2 + D1) * x2 + D0;
    let num = num * x / den;
    (-1.0f32).max(1.0f32.min(num))
}

// Upstream C: src/mlp.c:sigmoid_approx
#[inline]
#[must_use]
pub(super) fn sigmoid_approx(x: f32) -> f32 {
    0.5 + 0.5 * tansig_approx(0.5 * x)
}

pub(crate) fn run_mlp(features: &[f32; 25], rnn_state: &mut [f32; 24]) -> [f32; 2] {
    let mut layer_out: [f32; 32] = [0.0; 32];
    let mut frame_probs: [f32; 2] = [0.0; 2];

    LAYER0.compute(&mut layer_out, features);
    LAYER1.compute(rnn_state, &layer_out);
    LAYER2.compute(&mut frame_probs, rnn_state);

    frame_probs
}

#[cfg(test)]
mod tests {
    use alloc::{boxed::Box, vec};

    use super::*;

    #[test]
    fn analysis_gru_allows_max_neurons() {
        const N: usize = 32;
        const M: usize = 1;

        let bias = Box::leak(vec![0i8; 3 * N].into_boxed_slice());
        let input_weights = Box::leak(vec![0i8; 3 * N * M].into_boxed_slice());
        let recurrent_weights = Box::leak(vec![0i8; 3 * N * N].into_boxed_slice());

        let layer = GruLayer {
            bias,
            input_weights,
            recurrent_weights,
        };
        let mut state = vec![0.0f32; N];
        let input = vec![0.0f32; M];

        layer.compute(&mut state, &input);
        assert_eq!(state, vec![0.0; N]);
    }
}
