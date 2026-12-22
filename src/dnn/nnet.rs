//! Neural network layer types and operations.
//!
//! Core inference engine for all DNN models. Provides `LinearLayer` and
//! `Conv2dLayer` types plus compute functions for dense, GRU, Conv1D, and GLU.
//!
//! Upstream C: `dnn/nnet.h`, `dnn/nnet.c`, `dnn/nnet_arch.h`, `dnn/parse_lpcnet_weights.c`

use std::ptr;

use super::vec::*;
use crate::arch::Arch;

// --- Activation types ---

pub const ACTIVATION_LINEAR: i32 = 0;
pub const ACTIVATION_SIGMOID: i32 = 1;
pub const ACTIVATION_TANH: i32 = 2;
pub const ACTIVATION_RELU: i32 = 3;
pub const ACTIVATION_SOFTMAX: i32 = 4;
pub const ACTIVATION_SWISH: i32 = 5;
pub const ACTIVATION_EXP: i32 = 6;

// --- Weight array types ---

pub const WEIGHT_TYPE_FLOAT: i32 = 0;
pub const WEIGHT_TYPE_INT: i32 = 1;
pub const WEIGHT_TYPE_QWEIGHT: i32 = 2;
pub const WEIGHT_TYPE_INT8: i32 = 3;

pub(crate) const WEIGHT_BLOB_VERSION: i32 = 0;
pub(crate) const WEIGHT_BLOCK_SIZE: usize = 64;

// --- Weight data ---

/// A named array of weight data from a model file.
///
/// Upstream C: dnn/nnet.h:WeightArray
#[derive(Clone, Debug)]
pub struct WeightArray {
    pub name: String,
    pub type_id: i32,
    pub size: usize,
    pub data: Vec<u8>,
}

// --- Layer types ---

/// Generic sparse/dense affine layer.
///
/// Used for dense layers, GRU gates, Conv1D, and GLU layers.
/// Weights can be either int8-quantized (with scale) or float32.
///
/// Upstream C: dnn/nnet.h:LinearLayer
#[derive(Clone, Debug, Default)]
pub struct LinearLayer {
    pub bias: Vec<f32>,
    pub subias: Vec<f32>,
    pub weights: Vec<i8>,
    pub float_weights: Vec<f32>,
    pub weights_idx: SparseIndex,
    pub diag: Vec<f32>,
    pub scale: Vec<f32>,
    pub nb_inputs: usize,
    pub nb_outputs: usize,
}

/// 2D convolution layer.
///
/// Used only by PitchDNN. Weights are always float32.
///
/// Upstream C: dnn/nnet.h:Conv2dLayer
#[derive(Clone, Debug, Default)]
pub struct Conv2dLayer {
    pub bias: Vec<f32>,
    pub float_weights: Vec<f32>,
    pub in_channels: usize,
    pub out_channels: usize,
    pub ktime: usize,
    pub kheight: usize,
}

// --- Activation ---

const MAX_ACTIVATIONS: usize = 4096;

fn vec_swish(y: &mut [f32], x: &[f32], n: usize, arch: Arch) {
    debug_assert!(n <= MAX_ACTIVATIONS);
    // The sigmoid kernels map runs of 4 or 8 values and finish with a scalar tail, so chunks of a
    // multiple of 8 values give the same output as a single pass.
    const CHUNK: usize = 256;
    let mut tmp = [0.0f32; CHUNK];
    for (y, x) in y[..n].chunks_mut(CHUNK).zip(x[..n].chunks(CHUNK)) {
        let tmp = &mut tmp[..x.len()];
        vec_sigmoid(tmp, x, arch);
        for i in 0..x.len() {
            y[i] = x[i] * tmp[i];
        }
    }
}

/// Apply activation function in-place or from input to output.
///
/// Upstream C: dnn/nnet_arch.h:compute_activation_
fn compute_activation_c(output: &mut [f32], input: &[f32], n: usize, activation: i32, arch: Arch) {
    match activation {
        ACTIVATION_SIGMOID => vec_sigmoid(&mut output[..n], &input[..n], arch),
        ACTIVATION_TANH => vec_tanh(&mut output[..n], &input[..n], arch),
        ACTIVATION_SWISH => vec_swish(&mut output[..n], &input[..n], n, arch),
        ACTIVATION_RELU => {
            for i in 0..n {
                output[i] = if input[i] < 0.0 { 0.0 } else { input[i] };
            }
        }
        ACTIVATION_SOFTMAX => {
            softmax(&mut output[..n], &input[..n], arch);
            normalize_softmax(&mut output[..n]);
        }
        ACTIVATION_EXP => softmax(&mut output[..n], &input[..n], arch),
        ACTIVATION_LINEAR => {
            if !ptr::eq(output.as_ptr(), input.as_ptr()) {
                output[..n].copy_from_slice(&input[..n]);
            }
        }
        _ => {
            if !ptr::eq(output.as_ptr(), input.as_ptr()) {
                output[..n].copy_from_slice(&input[..n]);
            }
        }
    }
}

/// Apply activation function with RTCD backend dispatch.
///
/// Upstream C RTCD tables:
/// - dnn/x86/x86_dnn_map.c:DNN_COMPUTE_ACTIVATION_IMPL
/// - dnn/arm/arm_dnn_map.c:DNN_COMPUTE_ACTIVATION_IMPL
pub fn compute_activation(
    output: &mut [f32],
    input: &[f32],
    n: usize,
    activation: i32,
    arch: Arch,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if arch.has_avx2() {
            return x86_rtcd::compute_activation_avx2(output, input, n, activation, arch);
        }
        if arch.has_sse4_1() {
            return x86_rtcd::compute_activation_sse4_1(output, input, n, activation, arch);
        }
        if arch.has_sse2() {
            return x86_rtcd::compute_activation_sse2(output, input, n, activation, arch);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if arch.has_dotprod() {
            return arm_rtcd::compute_activation_dotprod(output, input, n, activation, arch);
        }
        if arch.has_neon() {
            return arm_rtcd::compute_activation_neon(output, input, n, activation, arch);
        }
    }

    compute_activation_c(output, input, n, activation, arch);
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

/// Applies an activation to `x[..n]` in place.
fn compute_activation_inplace(x: &mut [f32], n: usize, activation: i32, arch: Arch) {
    if activation == ACTIVATION_SOFTMAX {
        // The normalization spans all `n` values, so only the exponentials go by chunks.
        compute_activation_inplace(x, n, ACTIVATION_EXP, arch);
        normalize_softmax(&mut x[..n]);
        return;
    }
    // Every kernel maps runs of 4 or 8 values independently and finishes with a scalar tail,
    // so chunks of a multiple of 8 values give the same output as a single pass.
    const CHUNK: usize = 256;
    let mut tmp = [0.0f32; CHUNK];
    for chunk in x[..n].chunks_mut(CHUNK) {
        let len = chunk.len();
        tmp[..len].copy_from_slice(chunk);
        compute_activation(chunk, &tmp[..len], len, activation, arch);
    }
}

// --- Linear computation ---

/// Compute affine transform: out = W*in + bias + diag*in
///
/// Dispatches to float sgemv or int8 cgemv depending on which weights are present.
///
/// Upstream C: dnn/nnet_arch.h:compute_linear_
fn compute_linear_c(linear: &LinearLayer, out: &mut [f32], input: &[f32], arch: Arch) {
    let m = linear.nb_inputs;
    let n = linear.nb_outputs;
    let mut used_int8_path = false;

    if !linear.float_weights.is_empty() {
        if !linear.weights_idx.is_empty() {
            sparse_sgemv8x4(out, &linear.float_weights, &linear.weights_idx, input, arch);
        } else {
            sgemv(out, &linear.float_weights, n, m, n, input, arch);
        }
    } else if !linear.weights.is_empty() {
        used_int8_path = true;
        if !linear.weights_idx.is_empty() {
            sparse_cgemv8x4(
                out,
                &linear.weights,
                &linear.weights_idx,
                &linear.scale,
                input,
                arch,
            );
        } else {
            cgemv8x4(out, &linear.weights, &linear.scale, n, m, input, arch);
        }
    } else {
        for out_i in out.iter_mut().take(n) {
            *out_i = 0.0;
        }
    }

    let bias = if used_int8_path && use_su_bias(arch) && !linear.subias.is_empty() {
        // USE_SU_BIAS: x86 AVX2 cgemv8x4 uses unsigned u8 quantization,
        // so subias compensates for the +127 offset. NEON and scalar use
        // signed i8 quantization and need regular bias.
        &linear.subias
    } else {
        &linear.bias
    };
    if !bias.is_empty() {
        for i in 0..n {
            out[i] += bias[i];
        }
    }

    if !linear.diag.is_empty() {
        // Diag is only used for GRU recurrent weights: 3*M == N
        debug_assert!(3 * m == n);
        for i in 0..m {
            out[i] += linear.diag[i] * input[i];
            out[i + m] += linear.diag[i + m] * input[i];
            out[i + 2 * m] += linear.diag[i + 2 * m] * input[i];
        }
    }
}

/// Compute affine transform with RTCD backend dispatch.
///
/// Upstream C RTCD tables:
/// - dnn/x86/x86_dnn_map.c:DNN_COMPUTE_LINEAR_IMPL
/// - dnn/arm/arm_dnn_map.c:DNN_COMPUTE_LINEAR_IMPL
pub fn compute_linear(linear: &LinearLayer, out: &mut [f32], input: &[f32], arch: Arch) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if arch.has_avx2() {
            return x86_rtcd::compute_linear_avx2(linear, out, input, arch);
        }
        if arch.has_sse4_1() {
            return x86_rtcd::compute_linear_sse4_1(linear, out, input, arch);
        }
        if arch.has_sse2() {
            return x86_rtcd::compute_linear_sse2(linear, out, input, arch);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if arch.has_dotprod() {
            return arm_rtcd::compute_linear_dotprod(linear, out, input, arch);
        }
        if arch.has_neon() {
            return arm_rtcd::compute_linear_neon(linear, out, input, arch);
        }
    }

    compute_linear_c(linear, out, input, arch);
}

// --- High-level layer operations ---

/// Dense layer: linear transform + activation.
///
/// Upstream C: dnn/nnet.c:compute_generic_dense
pub fn compute_generic_dense(
    layer: &LinearLayer,
    output: &mut [f32],
    input: &[f32],
    activation: i32,
    arch: Arch,
) {
    compute_linear(layer, output, input, arch);
    compute_activation_inplace(output, layer.nb_outputs, activation, arch);
}

/// GRU layer: standard z/r/h gated recurrent unit.
///
/// `state` is both input (previous state) and output (new state).
///
/// Upstream C: dnn/nnet.c:compute_generic_gru
pub fn compute_generic_gru(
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

    compute_linear(input_weights, zrh, input, arch);
    compute_linear(recurrent_weights, recur, state, arch);

    // z and r: add recurrent, then sigmoid
    for i in 0..2 * n {
        zrh[i] += recur[i];
    }
    compute_activation_inplace(zrh, 2 * n, ACTIVATION_SIGMOID, arch);

    // h: add r-gated recurrent, then tanh
    for i in 0..n {
        zrh[2 * n + i] += recur[2 * n + i] * zrh[n + i]; // r[i] gates recurrent
    }
    compute_activation_inplace(&mut zrh[2 * n..], n, ACTIVATION_TANH, arch);

    // state = z*state + (1-z)*h
    for i in 0..n {
        state[i] = zrh[i] * state[i] + (1.0 - zrh[i]) * zrh[2 * n + i];
    }
}

/// Gated Linear Unit: out = input * sigmoid(W*input)
///
/// Upstream C: dnn/nnet.c:compute_glu
pub(crate) fn compute_glu(layer: &LinearLayer, output: &mut [f32], input: &[f32], arch: Arch) {
    debug_assert!(layer.nb_inputs == layer.nb_outputs);
    let n = layer.nb_outputs;
    // The gate goes into `output` first. The product is commutative, so this matches C.
    compute_linear(layer, output, input, arch);
    compute_activation_inplace(output, n, ACTIVATION_SIGMOID, arch);
    for i in 0..n {
        output[i] *= input[i];
    }
}

/// Gated activation: out = input * activation(W*input).
///
/// Upstream C: dnn/nnet.h:compute_gated_activation
pub(crate) fn compute_gated_activation(
    layer: &LinearLayer,
    output: &mut [f32],
    input: &[f32],
    activation: i32,
    arch: Arch,
) {
    debug_assert!(layer.nb_inputs == layer.nb_outputs);
    let n = layer.nb_outputs;
    // The gate goes into `output` first. The product is commutative, so this matches C.
    compute_linear(layer, output, input, arch);
    compute_activation_inplace(output, n, activation, arch);
    for i in 0..n {
        output[i] *= input[i];
    }
}

const MAX_CONV_INPUTS_ALL: usize = 1536; // DRED_MAX_CONV_INPUTS

/// The widest GRU, the PLC model's.
const MAX_RNN_NEURONS_ALL: usize = 192;

/// Causal 1D convolution: linear(concat(mem, input)) + activation.
///
/// `mem` stores the history from previous frames.
///
/// Upstream C: dnn/nnet.c:compute_generic_conv1d
pub(crate) fn compute_generic_conv1d(
    layer: &LinearLayer,
    output: &mut [f32],
    mem: &mut [f32],
    input: &[f32],
    input_size: usize,
    activation: i32,
    arch: Arch,
) {
    let mut tmp = [0.0f32; MAX_CONV_INPUTS_ALL];
    debug_assert!(layer.nb_inputs <= MAX_CONV_INPUTS_ALL);
    let hist_size = layer.nb_inputs - input_size;
    if hist_size > 0 {
        tmp[..hist_size].copy_from_slice(&mem[..hist_size]);
    }
    tmp[hist_size..hist_size + input_size].copy_from_slice(&input[..input_size]);
    compute_linear(layer, output, &tmp, arch);
    compute_activation_inplace(output, layer.nb_outputs, activation, arch);
    if hist_size > 0 {
        mem[..hist_size].copy_from_slice(&tmp[input_size..input_size + hist_size]);
    }
}

/// Dilated causal 1D convolution.
///
/// Upstream C: dnn/nnet.c:compute_generic_conv1d_dilation
pub(crate) fn compute_generic_conv1d_dilation(
    layer: &LinearLayer,
    output: &mut [f32],
    mem: &mut [f32],
    input: &[f32],
    input_size: usize,
    dilation: usize,
    activation: i32,
    arch: Arch,
) {
    let mut tmp = [0.0f32; MAX_CONV_INPUTS_ALL];
    let ksize = layer.nb_inputs / input_size;
    debug_assert!(layer.nb_inputs <= MAX_CONV_INPUTS_ALL);

    if dilation == 1 {
        let hist_size = layer.nb_inputs - input_size;
        tmp[..hist_size].copy_from_slice(&mem[..hist_size]);
    } else {
        for i in 0..ksize - 1 {
            tmp[i * input_size..(i + 1) * input_size].copy_from_slice(
                &mem[i * input_size * dilation..i * input_size * dilation + input_size],
            );
        }
    }
    tmp[(ksize - 1) * input_size..ksize * input_size].copy_from_slice(&input[..input_size]);

    compute_linear(layer, output, &tmp, arch);
    compute_activation_inplace(output, layer.nb_outputs, activation, arch);

    if dilation == 1 {
        let hist_size = layer.nb_inputs - input_size;
        mem[..hist_size].copy_from_slice(&tmp[input_size..input_size + hist_size]);
    } else {
        let mem_len = input_size * dilation * (ksize - 1);
        mem.copy_within(input_size..mem_len, 0);
        mem[mem_len - input_size..mem_len].copy_from_slice(&input[..input_size]);
    }
}

// --- Conv2D ---

const MAX_CONV2D_INPUTS: usize = 8192;

/// 2D convolution (generic kernel size).
///
/// Upstream C: dnn/nnet_arch.h:conv2d_float
fn conv2d_float(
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
fn conv2d_3x3_float(
    out: &mut [f32],
    weights: &[f32],
    in_channels: usize,
    out_channels: usize,
    input: &[f32],
    height: usize,
    hstride: usize,
) {
    let in_stride = height + 2;
    for i in 0..out_channels {
        for j in 0..height {
            out[i * hstride + j] = 0.0;
        }
        for m in 0..in_channels {
            for j in 0..height {
                out[i * hstride + j] += weights[i * in_channels * 9 + m * 9]
                    * input[m * in_stride + j]
                    + weights[i * in_channels * 9 + m * 9 + 1] * input[m * in_stride + j + 1]
                    + weights[i * in_channels * 9 + m * 9 + 2] * input[m * in_stride + j + 2]
                    + weights[i * in_channels * 9 + m * 9 + 3]
                        * input[in_channels * in_stride + m * in_stride + j]
                    + weights[i * in_channels * 9 + m * 9 + 4]
                        * input[in_channels * in_stride + m * in_stride + j + 1]
                    + weights[i * in_channels * 9 + m * 9 + 5]
                        * input[in_channels * in_stride + m * in_stride + j + 2]
                    + weights[i * in_channels * 9 + m * 9 + 6]
                        * input[2 * in_channels * in_stride + m * in_stride + j]
                    + weights[i * in_channels * 9 + m * 9 + 7]
                        * input[2 * in_channels * in_stride + m * in_stride + j + 1]
                    + weights[i * in_channels * 9 + m * 9 + 8]
                        * input[2 * in_channels * in_stride + m * in_stride + j + 2];
            }
        }
    }
}

/// Compute Conv2D layer with temporal memory.
///
/// Upstream C: dnn/nnet_arch.h:compute_conv2d_
fn compute_conv2d_c(
    conv: &Conv2dLayer,
    out: &mut [f32],
    mem: &mut [f32],
    input: &[f32],
    height: usize,
    hstride: usize,
    activation: i32,
    in_buf: &mut [f32],
    arch: Arch,
) {
    let time_stride = conv.in_channels * (height + conv.kheight - 1);
    debug_assert!(conv.ktime * time_stride <= MAX_CONV2D_INPUTS);
    debug_assert!(conv.ktime * time_stride <= in_buf.len());

    // Copy history from mem, then current input
    let hist_size = conv.ktime.saturating_sub(1) * time_stride;
    in_buf[..hist_size].copy_from_slice(&mem[..hist_size]);
    in_buf[hist_size..hist_size + time_stride].copy_from_slice(&input[..time_stride]);
    // Shift memory
    mem[..hist_size].copy_from_slice(&in_buf[time_stride..time_stride + hist_size]);

    if conv.kheight == 3 && conv.ktime == 3 {
        conv2d_3x3_float(
            out,
            &conv.float_weights,
            conv.in_channels,
            conv.out_channels,
            in_buf,
            height,
            hstride,
        );
    } else {
        conv2d_float(
            out,
            &conv.float_weights,
            conv.in_channels,
            conv.out_channels,
            conv.ktime,
            conv.kheight,
            in_buf,
            height,
            hstride,
        );
    }

    if !conv.bias.is_empty() {
        for i in 0..conv.out_channels {
            for j in 0..height {
                out[i * hstride + j] += conv.bias[i];
            }
        }
    }

    for i in 0..conv.out_channels {
        compute_activation_inplace(&mut out[i * hstride..], height, activation, arch);
    }
}

/// Compute Conv2D layer with RTCD backend dispatch.
///
/// `in_buf` holds the layer's input history while it runs, `ktime` frames of
/// `in_channels * (height + kheight - 1)` values.
///
/// Upstream C RTCD tables:
/// - dnn/x86/x86_dnn_map.c:DNN_COMPUTE_CONV2D_IMPL
/// - dnn/arm/arm_dnn_map.c:DNN_COMPUTE_CONV2D_IMPL
pub fn compute_conv2d(
    conv: &Conv2dLayer,
    out: &mut [f32],
    mem: &mut [f32],
    input: &[f32],
    height: usize,
    hstride: usize,
    activation: i32,
    in_buf: &mut [f32],
    arch: Arch,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if arch.has_avx2() {
            return x86_rtcd::compute_conv2d_avx2(
                conv, out, mem, input, height, hstride, activation, in_buf, arch,
            );
        }
        if arch.has_sse4_1() {
            return x86_rtcd::compute_conv2d_sse4_1(
                conv, out, mem, input, height, hstride, activation, in_buf, arch,
            );
        }
        if arch.has_sse2() {
            return x86_rtcd::compute_conv2d_sse2(
                conv, out, mem, input, height, hstride, activation, in_buf, arch,
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if arch.has_dotprod() {
            return arm_rtcd::compute_conv2d_dotprod(
                conv, out, mem, input, height, hstride, activation, in_buf, arch,
            );
        }
        if arch.has_neon() {
            return arm_rtcd::compute_conv2d_neon(
                conv, out, mem, input, height, hstride, activation, in_buf, arch,
            );
        }
    }

    compute_conv2d_c(
        conv, out, mem, input, height, hstride, activation, in_buf, arch,
    );
}

// RTCD backend shims mirroring upstream x86/arm map tables.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86_rtcd {
    use super::*;

    #[inline]
    pub(super) fn compute_activation_sse2(
        output: &mut [f32],
        input: &[f32],
        n: usize,
        activation: i32,
        arch: Arch,
    ) {
        compute_activation_c(output, input, n, activation, arch);
    }

    #[inline]
    pub(super) fn compute_activation_sse4_1(
        output: &mut [f32],
        input: &[f32],
        n: usize,
        activation: i32,
        arch: Arch,
    ) {
        compute_activation_c(output, input, n, activation, arch);
    }

    #[inline]
    pub(super) fn compute_activation_avx2(
        output: &mut [f32],
        input: &[f32],
        n: usize,
        activation: i32,
        arch: Arch,
    ) {
        compute_activation_c(output, input, n, activation, arch);
    }

    #[inline]
    pub(super) fn compute_linear_sse2(
        linear: &LinearLayer,
        out: &mut [f32],
        input: &[f32],
        arch: Arch,
    ) {
        compute_linear_c(linear, out, input, arch);
    }

    #[inline]
    pub(super) fn compute_linear_sse4_1(
        linear: &LinearLayer,
        out: &mut [f32],
        input: &[f32],
        arch: Arch,
    ) {
        compute_linear_c(linear, out, input, arch);
    }

    #[inline]
    pub(super) fn compute_linear_avx2(
        linear: &LinearLayer,
        out: &mut [f32],
        input: &[f32],
        arch: Arch,
    ) {
        compute_linear_c(linear, out, input, arch);
    }

    #[inline]
    pub(super) fn compute_conv2d_sse2(
        conv: &Conv2dLayer,
        out: &mut [f32],
        mem: &mut [f32],
        input: &[f32],
        height: usize,
        hstride: usize,
        activation: i32,
        in_buf: &mut [f32],
        arch: Arch,
    ) {
        compute_conv2d_c(
            conv, out, mem, input, height, hstride, activation, in_buf, arch,
        );
    }

    #[inline]
    pub(super) fn compute_conv2d_sse4_1(
        conv: &Conv2dLayer,
        out: &mut [f32],
        mem: &mut [f32],
        input: &[f32],
        height: usize,
        hstride: usize,
        activation: i32,
        in_buf: &mut [f32],
        arch: Arch,
    ) {
        compute_conv2d_c(
            conv, out, mem, input, height, hstride, activation, in_buf, arch,
        );
    }

    #[inline]
    pub(super) fn compute_conv2d_avx2(
        conv: &Conv2dLayer,
        out: &mut [f32],
        mem: &mut [f32],
        input: &[f32],
        height: usize,
        hstride: usize,
        activation: i32,
        in_buf: &mut [f32],
        arch: Arch,
    ) {
        compute_conv2d_c(
            conv, out, mem, input, height, hstride, activation, in_buf, arch,
        );
    }
}

#[cfg(target_arch = "aarch64")]
mod arm_rtcd {
    use super::*;

    #[inline]
    pub(super) fn compute_activation_neon(
        output: &mut [f32],
        input: &[f32],
        n: usize,
        activation: i32,
        arch: Arch,
    ) {
        compute_activation_c(output, input, n, activation, arch);
    }

    #[inline]
    pub(super) fn compute_activation_dotprod(
        output: &mut [f32],
        input: &[f32],
        n: usize,
        activation: i32,
        arch: Arch,
    ) {
        compute_activation_c(output, input, n, activation, arch);
    }

    #[inline]
    pub(super) fn compute_linear_neon(
        linear: &LinearLayer,
        out: &mut [f32],
        input: &[f32],
        arch: Arch,
    ) {
        compute_linear_c(linear, out, input, arch);
    }

    #[inline]
    pub(super) fn compute_linear_dotprod(
        linear: &LinearLayer,
        out: &mut [f32],
        input: &[f32],
        arch: Arch,
    ) {
        compute_linear_c(linear, out, input, arch);
    }

    #[inline]
    pub(super) fn compute_conv2d_neon(
        conv: &Conv2dLayer,
        out: &mut [f32],
        mem: &mut [f32],
        input: &[f32],
        height: usize,
        hstride: usize,
        activation: i32,
        in_buf: &mut [f32],
        arch: Arch,
    ) {
        compute_conv2d_c(
            conv, out, mem, input, height, hstride, activation, in_buf, arch,
        );
    }

    #[inline]
    pub(super) fn compute_conv2d_dotprod(
        conv: &Conv2dLayer,
        out: &mut [f32],
        mem: &mut [f32],
        input: &[f32],
        height: usize,
        hstride: usize,
        activation: i32,
        in_buf: &mut [f32],
        arch: Arch,
    ) {
        compute_conv2d_c(
            conv, out, mem, input, height, hstride, activation, in_buf, arch,
        );
    }
}

// --- Weight initialization ---

/// Find a named array in the weight list.
fn find_array<'a>(arrays: &'a [WeightArray], name: &str) -> Option<&'a WeightArray> {
    arrays.iter().find(|a| a.name == name)
}

/// Find a named array and verify its size matches.
fn find_array_check<'a>(arrays: &'a [WeightArray], name: &str, size: usize) -> Option<&'a [u8]> {
    let a = find_array(arrays, name)?;
    if a.size == size { Some(&a.data) } else { None }
}

/// Find an optional named array and validate size when present.
///
/// Upstream C: dnn/parse_lpcnet_weights.c:opt_array_check
fn opt_array_check<'a>(
    arrays: &'a [WeightArray],
    name: &str,
    size: usize,
) -> Option<Option<&'a [u8]>> {
    match find_array(arrays, name) {
        None => Some(None),
        Some(a) if a.size == size => Some(Some(&a.data)),
        Some(_) => None,
    }
}

/// Helper to interpret raw bytes as a slice of f32.
fn bytes_as_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Helper to interpret raw bytes as a slice of i32.
fn bytes_as_i32(data: &[u8]) -> Vec<i32> {
    data.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Validate sparse index stream shape and bounds.
///
/// Upstream C: dnn/parse_lpcnet_weights.c:find_idx_check
fn find_idx_check(
    arrays: &[WeightArray],
    name: &str,
    nb_inputs: usize,
    nb_outputs: usize,
) -> Option<SparseIndex> {
    let idx_array = find_array(arrays, name)?;
    SparseIndex::new(bytes_as_i32(&idx_array.data), nb_outputs, nb_inputs)
}

/// Helper to interpret raw bytes as a slice of i8.
fn bytes_as_i8(data: &[u8]) -> Vec<i8> {
    data.iter().map(|&b| b as i8).collect()
}

/// Initialize a LinearLayer from named weight arrays.
///
/// Names can be empty strings to skip optional fields.
///
/// Upstream C: dnn/parse_lpcnet_weights.c:linear_init
pub(crate) fn linear_init(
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
) -> Option<LinearLayer> {
    if nb_inputs > MAX_INPUTS {
        return None;
    }
    let mut layer = LinearLayer {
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
            layer.weights = bytes_as_i8(data);
        }
        if !float_weights_name.is_empty()
            && let Some(data) = opt_array_check(arrays, float_weights_name, 32 * total_blocks * 4)?
        {
            layer.float_weights = bytes_as_f32(data);
        }
    } else {
        if !weights_name.is_empty() {
            let data = find_array_check(arrays, weights_name, nb_inputs * nb_outputs)?;
            layer.weights = bytes_as_i8(data);
        }
        if !float_weights_name.is_empty()
            && let Some(data) =
                opt_array_check(arrays, float_weights_name, nb_inputs * nb_outputs * 4)?
        {
            layer.float_weights = bytes_as_f32(data);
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

/// Initialize a Conv2dLayer from named weight arrays.
///
/// Upstream C: dnn/parse_lpcnet_weights.c:conv2d_init
pub(crate) fn conv2d_init(
    arrays: &[WeightArray],
    bias_name: &str,
    float_weights_name: &str,
    in_channels: usize,
    out_channels: usize,
    ktime: usize,
    kheight: usize,
) -> Option<Conv2dLayer> {
    let mut layer = Conv2dLayer {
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

/// Parse a binary weight blob into named arrays.
///
/// Upstream C: dnn/parse_lpcnet_weights.c:parse_weights
pub fn parse_weights(data: &[u8]) -> Option<Vec<WeightArray>> {
    let mut arrays = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        if data.len() - pos < WEIGHT_BLOCK_SIZE {
            return None;
        }
        // Parse header (64 bytes)
        let head = &data[pos..pos + 4];
        if head != b"DNNw" {
            return None;
        }
        // version at offset 4
        // type at offset 8
        let type_id =
            i32::from_le_bytes([data[pos + 8], data[pos + 9], data[pos + 10], data[pos + 11]]);
        let size_i32 = i32::from_le_bytes([
            data[pos + 12],
            data[pos + 13],
            data[pos + 14],
            data[pos + 15],
        ]);
        let block_size_i32 = i32::from_le_bytes([
            data[pos + 16],
            data[pos + 17],
            data[pos + 18],
            data[pos + 19],
        ]);

        if size_i32 <= 0 || block_size_i32 < 0 {
            return None;
        }
        let size = size_i32 as usize;
        let block_size = block_size_i32 as usize;

        // Name at offset 20, 44 bytes, null-terminated
        let name_bytes = &data[pos + 20..pos + 64];
        if name_bytes[43] != 0 {
            return None;
        }
        let name_end = name_bytes.iter().position(|&b| b == 0).unwrap_or(43);
        let name = String::from_utf8_lossy(&name_bytes[..name_end]).to_string();

        if block_size < size || block_size > data.len() - pos - WEIGHT_BLOCK_SIZE {
            return None;
        }

        let array_data = data[pos + WEIGHT_BLOCK_SIZE..pos + WEIGHT_BLOCK_SIZE + size].to_vec();
        arrays.push(WeightArray {
            name,
            type_id,
            size,
            data: array_data,
        });

        pos += WEIGHT_BLOCK_SIZE + block_size;
    }
    Some(arrays)
}

/// Serialize weight arrays to the binary "DNNw" blob format.
///
/// This is the inverse of [`parse_weights`]. Each array is written as a 64-byte
/// header followed by the data padded to a 64-byte boundary.
///
/// Upstream C: dnn/write_lpcnet_weights.c:write_weights
pub fn write_weights(arrays: &[WeightArray]) -> Vec<u8> {
    let mut out = Vec::new();
    for array in arrays {
        // 64-byte header
        let mut header = [0u8; WEIGHT_BLOCK_SIZE];
        header[0..4].copy_from_slice(b"DNNw");
        header[4..8].copy_from_slice(&WEIGHT_BLOB_VERSION.to_le_bytes());
        header[8..12].copy_from_slice(&array.type_id.to_le_bytes());
        header[12..16].copy_from_slice(&(array.size as i32).to_le_bytes());
        let block_size = array.size.div_ceil(WEIGHT_BLOCK_SIZE) * WEIGHT_BLOCK_SIZE;
        header[16..20].copy_from_slice(&(block_size as i32).to_le_bytes());
        let name_bytes = array.name.as_bytes();
        let copy_len = name_bytes.len().min(43);
        header[20..20 + copy_len].copy_from_slice(&name_bytes[..copy_len]);
        out.extend_from_slice(&header);
        // Data + zero-padding to block boundary
        out.extend_from_slice(&array.data[..array.size]);
        out.resize(out.len() + block_size - array.size, 0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::opus_select_arch;

    #[test]
    fn in_place_activations_match_a_single_pass() {
        let arch = opus_select_arch();
        let n = 3 * 256 + 13;
        let input: Vec<f32> = (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 20.0)
            .collect();
        for activation in [
            ACTIVATION_LINEAR,
            ACTIVATION_SIGMOID,
            ACTIVATION_TANH,
            ACTIVATION_RELU,
            ACTIVATION_SOFTMAX,
            ACTIVATION_SWISH,
            ACTIVATION_EXP,
        ] {
            let mut expected = vec![0.0f32; n];
            compute_activation(&mut expected, &input, n, activation, arch);
            let mut in_place = input.clone();
            compute_activation_inplace(&mut in_place, n, activation, arch);
            let expected: Vec<u32> = expected.iter().map(|x| x.to_bits()).collect();
            let in_place: Vec<u32> = in_place.iter().map(|x| x.to_bits()).collect();
            assert_eq!(in_place, expected, "activation {activation}");
        }
    }

    fn i32_bytes(values: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn test_identity_linear_layer(size: usize) -> LinearLayer {
        let mut weights = vec![0.0f32; size * size];
        for i in 0..size {
            weights[i * size + i] = 1.0;
        }
        LinearLayer {
            nb_inputs: size,
            nb_outputs: size,
            float_weights: weights,
            ..Default::default()
        }
    }

    #[test]
    fn test_compute_gated_activation_matches_glu_for_sigmoid() {
        let layer = test_identity_linear_layer(3);
        let input = [1.5f32, -0.5, 0.25];
        let mut glu_out = [0.0f32; 3];
        let mut gate_out = [0.0f32; 3];
        compute_glu(&layer, &mut glu_out, &input, Arch::default());
        compute_gated_activation(
            &layer,
            &mut gate_out,
            &input,
            ACTIVATION_SIGMOID,
            Arch::default(),
        );
        for i in 0..glu_out.len() {
            assert!((glu_out[i] - gate_out[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_compute_gated_activation_linear() {
        let layer = test_identity_linear_layer(2);
        let input = [1.5f32, -0.5];
        let mut out = [0.0f32; 2];
        compute_gated_activation(&layer, &mut out, &input, ACTIVATION_LINEAR, Arch::default());
        assert!((out[0] - 2.25).abs() < 1e-6);
        assert!((out[1] - 0.25).abs() < 1e-6);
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
    fn test_write_weights_roundtrip() {
        let original = vec![
            WeightArray {
                name: "test_bias".into(),
                type_id: WEIGHT_TYPE_FLOAT,
                size: 12,
                data: vec![0u8; 12],
            },
            WeightArray {
                name: "test_weights_int8".into(),
                type_id: WEIGHT_TYPE_INT8,
                size: 100,
                data: (0..100u8).collect(),
            },
        ];
        let blob = write_weights(&original);
        let parsed = parse_weights(&blob).unwrap();
        assert_eq!(original.len(), parsed.len());
        for (orig, p) in original.iter().zip(parsed.iter()) {
            assert_eq!(orig.name, p.name);
            assert_eq!(orig.type_id, p.type_id);
            assert_eq!(orig.size, p.size);
            assert_eq!(orig.data, p.data);
        }
    }

    #[test]
    fn test_write_weights_empty() {
        let blob = write_weights(&[]);
        assert!(blob.is_empty());
        let parsed = parse_weights(&blob).unwrap();
        assert!(parsed.is_empty());
    }

    #[test]
    fn test_write_weights_block_alignment() {
        // Data size not a multiple of 64 — verify padding
        let arrays = vec![WeightArray {
            name: "odd_size".into(),
            type_id: WEIGHT_TYPE_INT8,
            size: 7,
            data: vec![1, 2, 3, 4, 5, 6, 7],
        }];
        let blob = write_weights(&arrays);
        // Header (64) + data padded to 64 = 128 bytes total
        assert_eq!(blob.len(), 128);
        let parsed = parse_weights(&blob).unwrap();
        assert_eq!(parsed[0].data, vec![1, 2, 3, 4, 5, 6, 7]);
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
        let layer = linear_init(&arrays, "", "", "", "", "idx", "", "", 16, 8);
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
        let layer = linear_init(&arrays, "", "", "", "", "idx", "", "", 16, 8);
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
        let layer = linear_init(&arrays, "", "", "", "", "idx", "", "", 16, 8);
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
        let fits = linear_init(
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
        let too_wide = linear_init(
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
        let layer = linear_init(&arrays, "", "", "", "", "idx", "", "", 16, 8)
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
        let layer = linear_init(&arrays, "", "", "w", "fw", "", "", "", 16, 8);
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
        let layer = linear_init(&arrays, "", "", "w", "fw", "idx", "", "", 16, 8);
        assert!(layer.is_none());
    }

    #[test]
    fn conv2d_init_rejects_optional_float_weight_size_mismatch() {
        let arrays = vec![WeightArray {
            name: "fw".into(),
            type_id: WEIGHT_TYPE_FLOAT,
            size: 4,
            data: vec![0; 4],
        }];
        let layer = conv2d_init(&arrays, "", "fw", 2, 3, 3, 3);
        assert!(layer.is_none());
    }

    #[test]
    fn parse_weights_rejects_zero_size_record() {
        let arrays = vec![WeightArray {
            name: "r".into(),
            type_id: WEIGHT_TYPE_INT8,
            size: 1,
            data: vec![1],
        }];
        let mut blob = write_weights(&arrays);
        blob[12..16].copy_from_slice(&0i32.to_le_bytes());
        assert!(parse_weights(&blob).is_none());
    }

    #[test]
    fn parse_weights_rejects_non_terminated_name_field() {
        let arrays = vec![WeightArray {
            name: "r".into(),
            type_id: WEIGHT_TYPE_INT8,
            size: 1,
            data: vec![1],
        }];
        let mut blob = write_weights(&arrays);
        blob[63] = b'X';
        assert!(parse_weights(&blob).is_none());
    }
}
