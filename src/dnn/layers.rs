//! Neural network layer types and operations.
//!
//! Core inference engine for all DNN models. Provides `LinearLayer` and
//! `Conv2dLayer` types plus compute functions for dense, GRU, Conv1D, and GLU.
//!
//! Upstream C: `dnn/nnet.h`, `dnn/nnet.c`, `dnn/nnet_arch.h`, `dnn/parse_lpcnet_weights.c`

use alloc::vec::Vec;

use super::kernels::*;
use crate::{
    arch::Arch,
    dnn::weights::{
        AlignedVec, WeightArray, bytes_as_f32, bytes_as_i8, find_array_check, find_idx_check,
        opt_array_check,
    },
};

// --- Activation types ---

/// Function applied to the output of a layer.
///
/// Upstream C: dnn/nnet.h:ACTIVATION_LINEAR
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
#[cfg_attr(
    not(feature = "internals"),
    allow(dead_code, reason = "no model uses softmax or swish")
)]
pub enum Activation {
    Linear,
    Sigmoid,
    Tanh,
    Relu,
    Softmax,
    Swish,
    Exp,
}

// --- Layer types ---

/// Generic sparse/dense affine layer.
///
/// Used for dense layers, GRU gates, Conv1D, and GLU layers.
/// Weights can be either int8-quantized (with scale) or float32.
///
/// Upstream C: dnn/nnet.h:LinearLayer
#[derive(Clone, Default, derive_more::Debug)]
pub struct LinearLayer {
    #[debug(skip)]
    pub bias: Vec<f32>,
    #[debug(skip)]
    pub subias: Vec<f32>,
    #[debug(skip)]
    pub weights: AlignedVec<i8>,
    #[debug(skip)]
    pub float_weights: AlignedVec<f32>,
    pub weights_idx: SparseIndex,
    #[debug(skip)]
    pub diag: Vec<f32>,
    #[debug(skip)]
    pub scale: Vec<f32>,
    pub nb_inputs: usize,
    pub nb_outputs: usize,
}

impl LinearLayer {
    /// Compute affine transform: out = W*in + bias + diag*in
    ///
    /// Dispatches to float sgemv or int8 cgemv depending on which weights are present.
    ///
    /// Upstream C: dnn/nnet_arch.h:compute_linear_
    pub fn compute(&self, out: &mut [f32], input: &[f32], arch: Arch) {
        let m = self.nb_inputs;
        let n = self.nb_outputs;
        let mut used_int8_path = false;

        if !self.float_weights.is_empty() {
            if !self.weights_idx.is_empty() {
                sparse_sgemv8x4(out, &self.float_weights, &self.weights_idx, input, arch);
            } else {
                sgemv(out, &self.float_weights, n, m, n, input, arch);
            }
        } else if !self.weights.is_empty() {
            used_int8_path = true;
            if !self.weights_idx.is_empty() {
                sparse_cgemv8x4(
                    out,
                    &self.weights,
                    &self.weights_idx,
                    &self.scale,
                    input,
                    arch,
                );
            } else {
                cgemv8x4(out, &self.weights, &self.scale, n, m, input, arch);
            }
        } else {
            for out_i in out.iter_mut().take(n) {
                *out_i = 0.0;
            }
        }

        let bias = if used_int8_path && has_su_kernels(arch) && !self.subias.is_empty() {
            // These kernels add 127 to the quantized input, and `subias` compensates for it.
            &self.subias
        } else {
            &self.bias
        };
        if !bias.is_empty() {
            for (out, &bias) in out[..n].iter_mut().zip(&bias[..n]) {
                *out += bias;
            }
        }

        if !self.diag.is_empty() {
            // Diag is only used for GRU recurrent weights: 3*M == N
            debug_assert!(3 * m == n);
            for i in 0..m {
                out[i] += self.diag[i] * input[i];
                out[i + m] += self.diag[i + m] * input[i];
                out[i + 2 * m] += self.diag[i + 2 * m] * input[i];
            }
        }
    }

    /// Dense layer: linear transform + activation.
    ///
    /// Upstream C: dnn/nnet.c:compute_generic_dense
    pub fn compute_dense(
        &self,
        output: &mut [f32],
        input: &[f32],
        activation: Activation,
        arch: Arch,
    ) {
        self.compute(output, input, arch);
        compute_activation(&mut output[..self.nb_outputs], activation, arch);
    }

    /// Gated Linear Unit: out = input * sigmoid(W*input)
    ///
    /// Upstream C: dnn/nnet.c:compute_glu
    #[cfg(feature = "deep-plc")]
    pub(crate) fn compute_glu(&self, output: &mut [f32], input: &[f32], arch: Arch) {
        debug_assert!(self.nb_inputs == self.nb_outputs);
        let n = self.nb_outputs;
        // The gate goes into `output` first. The product is commutative, so this matches C.
        self.compute(output, input, arch);
        compute_activation(&mut output[..n], Activation::Sigmoid, arch);
        for i in 0..n {
            output[i] *= input[i];
        }
    }

    /// Causal 1D convolution: linear(concat(mem, input)) + activation.
    ///
    /// `mem` stores the history from previous frames.
    ///
    /// Upstream C: dnn/nnet.c:compute_generic_conv1d
    pub(crate) fn compute_conv1d(
        &self,
        output: &mut [f32],
        mem: &mut [f32],
        input: &[f32],
        input_size: usize,
        activation: Activation,
        arch: Arch,
    ) {
        let hist_size = self.nb_inputs - input_size;
        if hist_size == 0 {
            self.compute_dense(output, input, activation, arch);
            return;
        }
        // Only one layer of LACE and one of NoLACE need the large buffer.
        let (mut small, mut large);
        let tmp: &mut [f32] = if self.nb_inputs <= 384 {
            small = [0.0; 384];
            &mut small[..self.nb_inputs]
        } else {
            large = [0.0; MAX_CONV_INPUTS_ALL];
            &mut large[..self.nb_inputs]
        };
        tmp[..hist_size].copy_from_slice(&mem[..hist_size]);
        tmp[hist_size..].copy_from_slice(&input[..input_size]);
        self.compute_dense(output, tmp, activation, arch);
        mem[..hist_size].copy_from_slice(&tmp[input_size..]);
    }

    /// Dilated causal 1D convolution.
    ///
    /// Upstream C: dnn/nnet.c:compute_generic_conv1d_dilation
    #[cfg(feature = "dred")]
    pub(crate) fn compute_dilated_conv1d(
        &self,
        output: &mut [f32],
        mem: &mut [f32],
        input: &[f32],
        input_size: usize,
        dilation: usize,
        activation: Activation,
        arch: Arch,
    ) {
        let mut tmp = [0.0f32; MAX_DILATED_INPUTS];
        let ksize = self.nb_inputs / input_size;

        if dilation == 1 {
            let hist_size = self.nb_inputs - input_size;
            tmp[..hist_size].copy_from_slice(&mem[..hist_size]);
        } else {
            for i in 0..ksize - 1 {
                tmp[i * input_size..(i + 1) * input_size].copy_from_slice(
                    &mem[i * input_size * dilation..i * input_size * dilation + input_size],
                );
            }
        }
        tmp[(ksize - 1) * input_size..ksize * input_size].copy_from_slice(&input[..input_size]);

        self.compute(output, &tmp, arch);
        compute_activation(&mut output[..self.nb_outputs], activation, arch);

        if dilation == 1 {
            let hist_size = self.nb_inputs - input_size;
            mem[..hist_size].copy_from_slice(&tmp[input_size..input_size + hist_size]);
        } else {
            let mem_len = input_size * dilation * (ksize - 1);
            mem.copy_within(input_size..mem_len, 0);
            mem[mem_len - input_size..mem_len].copy_from_slice(&input[..input_size]);
        }
    }

    /// Initialize a LinearLayer from named weight arrays.
    ///
    /// Names can be empty strings to skip optional fields.
    ///
    /// Upstream C: dnn/parse_lpcnet_weights.c:linear_init
    #[must_use]
    pub(crate) fn from_weights(
        arrays: &[WeightArray],
        bias_name: &str,
        subias_name: &str,
        weights_name: &str,
        float_weights_name: &str,
        weights_idx_name: &str,
        diag_name: &str,
        scale_name: &str,
        nb_inputs: usize,
        nb_outputs: usize,
    ) -> Option<Self> {
        if nb_inputs > MAX_INPUTS {
            return None;
        }
        let mut layer = Self {
            nb_inputs,
            nb_outputs,
            ..Default::default()
        };

        if !bias_name.is_empty() {
            let data = find_array_check(arrays, bias_name, nb_outputs * 4)?;
            layer.bias = bytes_as_f32(data);
        }
        if !subias_name.is_empty() {
            let data = find_array_check(arrays, subias_name, nb_outputs * 4)?;
            layer.subias = bytes_as_f32(data);
        }
        if !weights_idx_name.is_empty() {
            let idx = find_idx_check(arrays, weights_idx_name, nb_inputs, nb_outputs)?;
            let total_blocks = idx.blocks();
            layer.weights_idx = idx;

            if !weights_name.is_empty() {
                let data = find_array_check(arrays, weights_name, 32 * total_blocks)?;
                layer.weights = bytes_as_i8(data).as_slice().into();
            }
            if !float_weights_name.is_empty()
                && let Some(data) =
                    opt_array_check(arrays, float_weights_name, 32 * total_blocks * 4)?
            {
                layer.float_weights = bytes_as_f32(data).as_slice().into();
            }
        } else {
            if !weights_name.is_empty() {
                let data = find_array_check(arrays, weights_name, nb_inputs * nb_outputs)?;
                layer.weights = bytes_as_i8(data).as_slice().into();
            }
            if !float_weights_name.is_empty()
                && let Some(data) =
                    opt_array_check(arrays, float_weights_name, nb_inputs * nb_outputs * 4)?
            {
                layer.float_weights = bytes_as_f32(data).as_slice().into();
            }
        }
        if !diag_name.is_empty() {
            let data = find_array_check(arrays, diag_name, nb_outputs * 4)?;
            layer.diag = bytes_as_f32(data);
        }
        if !weights_name.is_empty() && !scale_name.is_empty() {
            let data = find_array_check(arrays, scale_name, nb_outputs * 4)?;
            layer.scale = bytes_as_f32(data);
        }

        Some(layer)
    }
}

/// 2D convolution layer.
///
/// Used only by PitchDNN. Weights are always float32.
///
/// Upstream C: dnn/nnet.h:Conv2dLayer
#[cfg(feature = "deep-plc")]
#[derive(Clone, Default, derive_more::Debug)]
pub struct Conv2dLayer {
    #[debug(skip)]
    pub bias: Vec<f32>,
    #[debug(skip)]
    pub float_weights: Vec<f32>,
    pub in_channels: usize,
    pub out_channels: usize,
    pub ktime: usize,
    pub kheight: usize,
}

#[cfg(feature = "deep-plc")]
impl Conv2dLayer {
    /// Compute Conv2D layer with temporal memory.
    ///
    /// `in_buf` holds the layer's input history while it runs, `ktime` frames of
    /// `in_channels * (height + kheight - 1)` values.
    ///
    /// Upstream C: dnn/nnet_arch.h:compute_conv2d_
    pub fn compute(
        &self,
        out: &mut [f32],
        mem: &mut [f32],
        input: &[f32],
        height: usize,
        hstride: usize,
        activation: Activation,
        in_buf: &mut [f32],
        arch: Arch,
    ) {
        let time_stride = self.in_channels * (height + self.kheight - 1);
        debug_assert!(self.ktime * time_stride <= MAX_CONV2D_INPUTS);
        debug_assert!(self.ktime * time_stride <= in_buf.len());

        // Copy history from mem, then current input
        let hist_size = self.ktime.saturating_sub(1) * time_stride;
        in_buf[..hist_size].copy_from_slice(&mem[..hist_size]);
        in_buf[hist_size..hist_size + time_stride].copy_from_slice(&input[..time_stride]);
        // Shift memory
        mem[..hist_size].copy_from_slice(&in_buf[time_stride..time_stride + hist_size]);

        if self.kheight == 3 && self.ktime == 3 {
            conv2d_3x3(
                out,
                &self.float_weights,
                self.in_channels,
                self.out_channels,
                in_buf,
                height,
                hstride,
            );
        } else {
            conv2d(
                out,
                &self.float_weights,
                self.in_channels,
                self.out_channels,
                self.ktime,
                self.kheight,
                in_buf,
                height,
                hstride,
            );
        }

        if !self.bias.is_empty() {
            for i in 0..self.out_channels {
                for j in 0..height {
                    out[i * hstride + j] += self.bias[i];
                }
            }
        }

        for i in 0..self.out_channels {
            compute_activation(&mut out[i * hstride..][..height], activation, arch);
        }
    }

    /// Initialize a Conv2dLayer from named weight arrays.
    ///
    /// Upstream C: dnn/parse_lpcnet_weights.c:conv2d_init
    #[must_use]
    pub(crate) fn from_weights(
        arrays: &[WeightArray],
        bias_name: &str,
        float_weights_name: &str,
        in_channels: usize,
        out_channels: usize,
        ktime: usize,
        kheight: usize,
    ) -> Option<Self> {
        let mut layer = Self {
            in_channels,
            out_channels,
            ktime,
            kheight,
            ..Default::default()
        };

        if !bias_name.is_empty() {
            let data = find_array_check(arrays, bias_name, out_channels * 4)?;
            layer.bias = bytes_as_f32(data);
        }
        if !float_weights_name.is_empty() {
            let size = in_channels * out_channels * ktime * kheight * 4;
            if let Some(data) = opt_array_check(arrays, float_weights_name, size)? {
                layer.float_weights = bytes_as_f32(data);
            }
        }

        Some(layer)
    }
}

// --- Activation ---

fn vec_swish(x: &mut [f32], arch: Arch) {
    // The sigmoid kernels map runs of 4 or 8 values and finish with a scalar tail, so chunks of a
    // multiple of 8 values give the same output as a single pass.
    const CHUNK: usize = 256;
    let mut tmp = [0.0f32; CHUNK];
    for x in x.chunks_mut(CHUNK) {
        let tmp = &mut tmp[..x.len()];
        tmp.copy_from_slice(x);
        vec_sigmoid(tmp, arch);
        for (x, &sigmoid) in x.iter_mut().zip(&*tmp) {
            *x *= sigmoid;
        }
    }
}

/// Applies an activation to `x` in place.
///
/// Upstream C: dnn/nnet_arch.h:compute_activation_
pub fn compute_activation(x: &mut [f32], activation: Activation, arch: Arch) {
    match activation {
        Activation::Sigmoid => vec_sigmoid(x, arch),
        Activation::Tanh => vec_tanh(x, arch),
        Activation::Swish => vec_swish(x, arch),
        Activation::Relu => {
            for v in x {
                *v = if *v < 0.0 { 0.0 } else { *v };
            }
        }
        Activation::Softmax => {
            softmax(x, arch);
            normalize_softmax(x);
        }
        Activation::Exp => softmax(x, arch),
        Activation::Linear => {}
    }
}

/// Scales the exponentials `y` of a softmax to sum to one.
fn normalize_softmax(y: &mut [f32]) {
    let mut sum = 0.0f32;
    for &v in y.iter() {
        sum += v;
    }
    // C adds a double literal, so the reciprocal is taken in double.
    let scale = (1.0 / (f64::from(sum) + 1e-30)) as f32;
    for v in y {
        *v *= scale;
    }
}

// --- High-level layer operations ---

/// GRU layer: standard z/r/h gated recurrent unit.
///
/// `state` is both input (previous state) and output (new state).
///
/// Upstream C: dnn/nnet.c:compute_generic_gru
pub fn compute_gru(
    input_weights: &LinearLayer,
    recurrent_weights: &LinearLayer,
    state: &mut [f32],
    input: &[f32],
    arch: Arch,
) {
    debug_assert!(3 * recurrent_weights.nb_inputs == recurrent_weights.nb_outputs);
    debug_assert!(input_weights.nb_outputs == recurrent_weights.nb_outputs);

    let n = recurrent_weights.nb_inputs;
    debug_assert!(n <= MAX_RNN_NEURONS_ALL);
    let mut zrh = [0.0f32; 3 * MAX_RNN_NEURONS_ALL];
    let zrh = &mut zrh[..3 * n];
    let mut recur = [0.0f32; 3 * MAX_RNN_NEURONS_ALL];
    let recur = &mut recur[..3 * n];

    input_weights.compute(zrh, input, arch);
    recurrent_weights.compute(recur, state, arch);

    // z and r: add recurrent, then sigmoid
    for i in 0..2 * n {
        zrh[i] += recur[i];
    }
    compute_activation(&mut zrh[..2 * n], Activation::Sigmoid, arch);

    // h: add r-gated recurrent, then tanh
    for i in 0..n {
        zrh[2 * n + i] += recur[2 * n + i] * zrh[n + i]; // r[i] gates recurrent
    }
    compute_activation(&mut zrh[2 * n..], Activation::Tanh, arch);

    // state = z*state + (1-z)*h
    for i in 0..n {
        state[i] = zrh[i] * state[i] + (1.0 - zrh[i]) * zrh[2 * n + i];
    }
}

/// The most inputs of a convolution, in LACE and NoLACE.
const MAX_CONV_INPUTS_ALL: usize = 768;

/// The most inputs of a dilated convolution, in the DRED encoder.
#[cfg(feature = "dred")]
const MAX_DILATED_INPUTS: usize = 128;

/// The widest GRU, the PLC model's.
const MAX_RNN_NEURONS_ALL: usize = 192;

// --- Conv2D ---

#[cfg(feature = "deep-plc")]
const MAX_CONV2D_INPUTS: usize = 8192;

/// Convolves `input` with `weights` without padding, and writes one frame.
///
/// `input` holds `ktime` frames with `height + kheight - 1` values for each input
/// channel. `weights` holds a kernel of `ktime * kheight` values for each pair of
/// an output and an input channel. The output channels are `hstride` values apart.
///
/// Upstream C: dnn/nnet_arch.h:conv2d_float
#[cfg(feature = "deep-plc")]
fn conv2d(
    out: &mut [f32],
    weights: &[f32],
    in_channels: usize,
    out_channels: usize,
    ktime: usize,
    kheight: usize,
    input: &[f32],
    height: usize,
    hstride: usize,
) {
    let in_stride = height + kheight - 1;
    for i in 0..out_channels {
        for j in 0..height {
            out[i * hstride + j] = 0.0;
        }
        for m in 0..in_channels {
            for t in 0..ktime {
                for h in 0..kheight {
                    for j in 0..height {
                        out[i * hstride + j] += weights[i * in_channels * ktime * kheight
                            + m * ktime * kheight
                            + t * kheight
                            + h]
                            * input[t * in_channels * in_stride + m * in_stride + j + h];
                    }
                }
            }
        }
    }
}

/// 3x3 specialized convolution used by upstream for common PitchDNN kernels.
///
/// Upstream C: dnn/nnet_arch.h:conv2d_3x3_float
#[cfg(feature = "deep-plc")]
fn conv2d_3x3(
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

    use super::*;
    use crate::dnn::weights::{WEIGHT_TYPE_FLOAT, WEIGHT_TYPE_INT, WEIGHT_TYPE_INT8};

    fn i32_bytes(values: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn setup_sparse_index(values: &[i32]) -> Vec<WeightArray> {
        let data = i32_bytes(values);
        vec![WeightArray {
            name: "layer_weights_idx".into(),
            type_id: WEIGHT_TYPE_INT,
            size: data.len(),
            data,
        }]
    }

    #[test]
    fn sparse_index_accepts_aligned_positions_inside_the_input() {
        let arrays = setup_sparse_index(&[2, 0, 12]);
        let idx = find_idx_check(&arrays, "layer_weights_idx", 16, 8).unwrap();
        assert_eq!(idx.blocks(), 2);
    }

    #[test]
    fn sparse_index_rejects_negative_positions() {
        let arrays = setup_sparse_index(&[1, -4]);
        assert!(find_idx_check(&arrays, "layer_weights_idx", 16, 8).is_none());
    }

    #[test]
    fn sparse_index_rejects_positions_past_the_input() {
        let arrays = setup_sparse_index(&[1, 16]);
        assert!(find_idx_check(&arrays, "layer_weights_idx", 16, 8).is_none());
    }

    #[test]
    fn sparse_index_rejects_huge_values_without_overflow() {
        let huge_position = setup_sparse_index(&[1, i32::MAX]);
        assert!(find_idx_check(&huge_position, "layer_weights_idx", 16, 8).is_none());
        let huge_count = setup_sparse_index(&[i32::MAX]);
        assert!(find_idx_check(&huge_count, "layer_weights_idx", 16, 8).is_none());
    }

    #[test]
    fn sparse_index_rejects_more_blocks_than_the_input_holds() {
        let arrays = setup_sparse_index(&[5, 0, 4, 8, 12, 0]);
        assert!(find_idx_check(&arrays, "layer_weights_idx", 16, 8).is_none());
    }

    #[test]
    fn sparse_index_rejects_groups_past_the_outputs() {
        let arrays = setup_sparse_index(&[1, 0, 1, 4]);
        assert!(find_idx_check(&arrays, "layer_weights_idx", 16, 8).is_none());
    }

    #[test]
    fn linear_init_rejects_sparse_idx_with_short_block_stream() {
        // nb_blocks=2 but only one block index present.
        let arrays = vec![WeightArray {
            name: "idx".into(),
            type_id: WEIGHT_TYPE_INT,
            size: 2 * 4,
            data: i32_bytes(&[2, 0]),
        }];
        let layer = LinearLayer::from_weights(&arrays, "", "", "", "", "idx", "", "", 16, 8);
        assert!(layer.is_none());
    }

    #[test]
    fn linear_init_rejects_sparse_idx_with_unaligned_pos() {
        let arrays = vec![WeightArray {
            name: "idx".into(),
            type_id: WEIGHT_TYPE_INT,
            size: 2 * 4,
            data: i32_bytes(&[1, 2]),
        }];
        let layer = LinearLayer::from_weights(&arrays, "", "", "", "", "idx", "", "", 16, 8);
        assert!(layer.is_none());
    }

    #[test]
    fn linear_init_rejects_sparse_idx_with_oob_pos() {
        // pos+3 >= nb_inputs should fail.
        let arrays = vec![WeightArray {
            name: "idx".into(),
            type_id: WEIGHT_TYPE_INT,
            size: 2 * 4,
            data: i32_bytes(&[1, 13]),
        }];
        let layer = LinearLayer::from_weights(&arrays, "", "", "", "", "idx", "", "", 16, 8);
        assert!(layer.is_none());
    }

    fn setup_int8_weights(nb_inputs: usize) -> Vec<WeightArray> {
        vec![WeightArray {
            name: "w".into(),
            type_id: WEIGHT_TYPE_INT8,
            size: nb_inputs * 8,
            data: vec![0; nb_inputs * 8],
        }]
    }

    #[test]
    fn linear_init_rejects_more_inputs_than_max_inputs() {
        let fits = LinearLayer::from_weights(
            &setup_int8_weights(2048),
            "",
            "",
            "w",
            "",
            "",
            "",
            "",
            2048,
            8,
        );
        assert!(fits.is_some());
        let too_wide = LinearLayer::from_weights(
            &setup_int8_weights(2049),
            "",
            "",
            "w",
            "",
            "",
            "",
            "",
            2049,
            8,
        );
        assert!(too_wide.is_none());
    }

    #[test]
    fn linear_init_accepts_valid_sparse_idx_shape() {
        let arrays = vec![WeightArray {
            name: "idx".into(),
            type_id: WEIGHT_TYPE_INT,
            size: 3 * 4,
            data: i32_bytes(&[2, 0, 4]),
        }];
        let layer = LinearLayer::from_weights(&arrays, "", "", "", "", "idx", "", "", 16, 8)
            .expect("valid sparse index stream should be accepted");
        assert_eq!(layer.weights_idx.as_slice(), &[2, 0, 4]);
        assert_eq!(layer.nb_inputs, 16);
        assert_eq!(layer.nb_outputs, 8);
    }

    #[test]
    fn linear_init_rejects_dense_optional_float_weight_size_mismatch() {
        let arrays = vec![
            WeightArray {
                name: "w".into(),
                type_id: WEIGHT_TYPE_INT8,
                size: 16 * 8,
                data: vec![0; 16 * 8],
            },
            WeightArray {
                name: "fw".into(),
                type_id: WEIGHT_TYPE_FLOAT,
                size: 4,
                data: vec![0; 4],
            },
        ];
        let layer = LinearLayer::from_weights(&arrays, "", "", "w", "fw", "", "", "", 16, 8);
        assert!(layer.is_none());
    }

    #[test]
    fn linear_init_rejects_sparse_optional_float_weight_size_mismatch() {
        let arrays = vec![
            WeightArray {
                name: "idx".into(),
                type_id: WEIGHT_TYPE_INT,
                size: 2 * 4,
                data: i32_bytes(&[1, 0]),
            },
            WeightArray {
                name: "w".into(),
                type_id: WEIGHT_TYPE_INT8,
                size: 32,
                data: vec![0; 32],
            },
            WeightArray {
                name: "fw".into(),
                type_id: WEIGHT_TYPE_FLOAT,
                size: 4,
                data: vec![0; 4],
            },
        ];
        let layer = LinearLayer::from_weights(&arrays, "", "", "w", "fw", "idx", "", "", 16, 8);
        assert!(layer.is_none());
    }

    #[cfg(feature = "deep-plc")]
    #[test]
    fn conv2d_init_rejects_optional_float_weight_size_mismatch() {
        let arrays = vec![WeightArray {
            name: "fw".into(),
            type_id: WEIGHT_TYPE_FLOAT,
            size: 4,
            data: vec![0; 4],
        }];
        let layer = Conv2dLayer::from_weights(&arrays, "", "fw", 2, 3, 3, 3);
        assert!(layer.is_none());
    }
}
