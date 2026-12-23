//! BBWENet, the bandwidth extension of wideband speech to 48 kHz.
//!
//! Upstream C: `dnn/osce.c`, `dnn/osce_structs.h`, `dnn/bbwenet_data.h`

use std::f64::consts::PI;
#[cfg(feature = "builtin-weights")]
use std::sync::{Arc, OnceLock};

#[cfg(feature = "builtin-weights")]
use crate::dnn::{bbwenet_data::bbwenetlayers_arrays, weights::shared_builtin};
use crate::{
    arch::Arch,
    dnn::{
        adaptive_filter::{AdaConvState, AdaShapeState, compute_overlap_window},
        layers::LinearLayer,
        weights::WeightArray,
    },
};

pub(crate) const OSCE_BWE_OUTPUT_DELAY: usize = 21;

// ========== BBWENet Constants (bbwenet_data.h) ==========

pub(crate) const BBWENET_FEATURE_DIM: usize = 114;
pub(crate) const BBWENET_FRAME_SIZE16: usize = 80;
pub(crate) const BBWENET_COND_DIM: usize = 128;
/// Floats in each of BBWENet's two working buffers.
const BBWENET_BUFFER_SIZE: usize = 3 * 3 * 4 * 3 * BBWENET_FRAME_SIZE16;
/// Floats in the scratch of [`BbweNetState::run_feature_net`].
const BBWE_FNET_SCRATCH_SIZE: usize = 2 * 4 * BBWENET_FNET_GRU_STATE_SIZE;
/// Floats in the scratch of [`BbweNetState::process_frames`].
pub(super) const BBWENET_SCRATCH_SIZE: usize =
    4 * BBWENET_COND_DIM + 2 * BBWENET_BUFFER_SIZE + BBWE_FNET_SCRATCH_SIZE;

pub(crate) const BBWENET_FNET_CONV1_OUT_SIZE: usize = 128;
pub(crate) const BBWENET_FNET_CONV1_STATE_SIZE: usize = 114 * 2;
pub(crate) const BBWENET_FNET_CONV2_OUT_SIZE: usize = 128;
pub(crate) const BBWENET_FNET_CONV2_STATE_SIZE: usize = 128 * 2;
pub(crate) const BBWENET_FNET_GRU_STATE_SIZE: usize = 128;
pub(crate) const BBWENET_FNET_TCONV_STRIDE: usize = 2;
pub(crate) const BBWENET_FNET_TCONV_OUT_CHANNELS: usize = 128;

pub(crate) const BBWENET_TDSHAPE1_FEATURE_DIM: usize = 128;
pub(crate) const BBWENET_TDSHAPE1_FRAME_SIZE: usize = 160;
pub(crate) const BBWENET_TDSHAPE1_AVG_POOL_K: usize = 8;
pub(crate) const BBWENET_TDSHAPE1_INTERPOLATE_K: usize = 2;

pub(crate) const BBWENET_TDSHAPE2_FEATURE_DIM: usize = 128;
pub(crate) const BBWENET_TDSHAPE2_FRAME_SIZE: usize = 240;
pub(crate) const BBWENET_TDSHAPE2_AVG_POOL_K: usize = 12;
pub(crate) const BBWENET_TDSHAPE2_INTERPOLATE_K: usize = 2;

pub(crate) const BBWENET_AF1_FILTER_GAIN_A: f32 = 1.381551;
pub(crate) const BBWENET_AF1_FILTER_GAIN_B: f32 = 0.0;
pub(crate) const BBWENET_AF1_SHAPE_GAIN: f32 = 1.0;
pub(crate) const BBWENET_AF1_KERNEL_SIZE: usize = 16;
pub(crate) const BBWENET_AF1_FRAME_SIZE: usize = 80;
pub(crate) const BBWENET_AF1_LEFT_PADDING: usize = 15;
pub(crate) const BBWENET_AF1_OVERLAP_SIZE: usize = 40;
pub(crate) const BBWENET_AF1_IN_CHANNELS: usize = 1;
pub(crate) const BBWENET_AF1_OUT_CHANNELS: usize = 3;

pub(crate) const BBWENET_AF2_FILTER_GAIN_A: f32 = 1.381551;
pub(crate) const BBWENET_AF2_FILTER_GAIN_B: f32 = 0.0;
pub(crate) const BBWENET_AF2_SHAPE_GAIN: f32 = 1.0;
pub(crate) const BBWENET_AF2_KERNEL_SIZE: usize = 32;
pub(crate) const BBWENET_AF2_FRAME_SIZE: usize = 160;
pub(crate) const BBWENET_AF2_LEFT_PADDING: usize = 31;
pub(crate) const BBWENET_AF2_OVERLAP_SIZE: usize = 80;
pub(crate) const BBWENET_AF2_IN_CHANNELS: usize = 3;
pub(crate) const BBWENET_AF2_OUT_CHANNELS: usize = 3;

pub(crate) const BBWENET_AF3_FILTER_GAIN_A: f32 = 1.381551;
pub(crate) const BBWENET_AF3_FILTER_GAIN_B: f32 = 0.0;
pub(crate) const BBWENET_AF3_SHAPE_GAIN: f32 = 1.0;
pub(crate) const BBWENET_AF3_KERNEL_SIZE: usize = 16;
pub(crate) const BBWENET_AF3_FRAME_SIZE: usize = 240;
pub(crate) const BBWENET_AF3_LEFT_PADDING: usize = 15;
pub(crate) const BBWENET_AF3_OVERLAP_SIZE: usize = 120;
pub(crate) const BBWENET_AF3_IN_CHANNELS: usize = 3;
pub(crate) const BBWENET_AF3_OUT_CHANNELS: usize = 1;

// ========== BBWENet Structs ==========

/// Resampler state for 2x upsampling and 3:2 interpolation.
///
/// Upstream C: dnn/osce_structs.h:resamp_state
#[derive(Clone, Copy, derive_more::Debug)]
pub struct UpsamplerState {
    #[debug(skip)]
    pub upsamp_buffer: [[f32; 3]; 2],
    #[debug(skip)]
    pub interpol_buffer: [f32; 8],
}

impl UpsamplerState {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub const ZERO: Self = Self {
        upsamp_buffer: [[0.0; 3]; 2],
        interpol_buffer: [0.0; 8],
    };

    /// 2x upsampling via IIR allpass filter.
    ///
    /// Upstream C: dnn/osce.c:upsamp_2x
    fn upsample_2x(&mut self, x_out: &mut [f32], x_in: &[f32], num_samples: usize) {
        debug_assert!(num_samples > 1);
        debug_assert!(num_samples < 4 * BBWENET_FRAME_SIZE16);

        let mut buffer = [0.0f32; 4 * BBWENET_FRAME_SIZE16];
        buffer[..num_samples].copy_from_slice(&x_in[..num_samples]);

        let (s_even, s_rest) = self.upsamp_buffer.split_at_mut(1);
        let s_even = &mut s_even[0];
        let s_odd = &mut s_rest[0];

        for k in 0..num_samples {
            let x = buffer[k];

            // even sample
            let mut y = x - s_even[0];
            let mut big_x = y * HQ_2X_EVEN[0];
            let mut tmp1 = s_even[0] + big_x;
            s_even[0] = x + big_x;

            y = tmp1 - s_even[1];
            big_x = y * HQ_2X_EVEN[1];
            let mut tmp2 = s_even[1] + big_x;
            s_even[1] = tmp1 + big_x;

            y = tmp2 - s_even[2];
            big_x = y * (1.0 + HQ_2X_EVEN[2]);
            let tmp3 = s_even[2] + big_x;
            s_even[2] = tmp2 + big_x;

            x_out[2 * k] = tmp3;

            // odd sample
            y = x - s_odd[0];
            big_x = y * HQ_2X_ODD[0];
            tmp1 = s_odd[0] + big_x;
            s_odd[0] = x + big_x;

            y = tmp1 - s_odd[1];
            big_x = y * HQ_2X_ODD[1];
            tmp2 = s_odd[1] + big_x;
            s_odd[1] = tmp1 + big_x;

            y = tmp2 - s_odd[2];
            big_x = y * (1.0 + HQ_2X_ODD[2]);
            let tmp3 = s_odd[2] + big_x;
            s_odd[2] = tmp2 + big_x;

            x_out[2 * k + 1] = tmp3;
        }
    }

    /// 3:2 polyphase interpolation (upsamples by factor 1.5).
    ///
    /// Upstream C: dnn/osce.c:interpol_3_2
    fn interpolate_3_2(&mut self, x_out: &mut [f32], x_in: &[f32], num_samples: usize) {
        debug_assert!(num_samples > 1);
        debug_assert!(num_samples < 8 * BBWENET_FRAME_SIZE16);
        debug_assert!(num_samples.is_multiple_of(2));

        let mut buffer = [0.0f32; 8 * BBWENET_FRAME_SIZE16 + DELAY_SAMPLES];
        buffer[..DELAY_SAMPLES].copy_from_slice(&self.interpol_buffer);
        buffer[DELAY_SAMPLES..DELAY_SAMPLES + num_samples].copy_from_slice(&x_in[..num_samples]);

        let mut i_out = 0;
        let mut i_sample = 0;
        while i_sample < num_samples {
            x_out[i_out] = buffer[i_sample] * FRAC_01_24[0]
                + buffer[i_sample + 1] * FRAC_01_24[1]
                + buffer[i_sample + 2] * FRAC_01_24[2]
                + buffer[i_sample + 3] * FRAC_01_24[3]
                + buffer[i_sample + 4] * FRAC_01_24[4]
                + buffer[i_sample + 5] * FRAC_01_24[5]
                + buffer[i_sample + 6] * FRAC_01_24[6]
                + buffer[i_sample + 7] * FRAC_01_24[7];
            i_out += 1;

            x_out[i_out] = buffer[i_sample] * FRAC_17_24[0]
                + buffer[i_sample + 1] * FRAC_17_24[1]
                + buffer[i_sample + 2] * FRAC_17_24[2]
                + buffer[i_sample + 3] * FRAC_17_24[3]
                + buffer[i_sample + 4] * FRAC_17_24[4]
                + buffer[i_sample + 5] * FRAC_17_24[5]
                + buffer[i_sample + 6] * FRAC_17_24[6]
                + buffer[i_sample + 7] * FRAC_17_24[7];
            i_out += 1;

            x_out[i_out] = buffer[i_sample + 1] * FRAC_09_24[0]
                + buffer[i_sample + 2] * FRAC_09_24[1]
                + buffer[i_sample + 3] * FRAC_09_24[2]
                + buffer[i_sample + 4] * FRAC_09_24[3]
                + buffer[i_sample + 5] * FRAC_09_24[4]
                + buffer[i_sample + 6] * FRAC_09_24[5]
                + buffer[i_sample + 7] * FRAC_09_24[6]
                + buffer[i_sample + 8] * FRAC_09_24[7];
            i_out += 1;

            i_sample += 2;
        }

        // Save last DELAY_SAMPLES for next call
        self.interpol_buffer
            .copy_from_slice(&buffer[num_samples..num_samples + DELAY_SAMPLES]);
    }
}

impl Default for UpsamplerState {
    fn default() -> Self {
        Self::ZERO
    }
}

/// BBWENet model layers.
///
/// Upstream C: dnn/osce_structs.h:BBWENETLayers
#[derive(Clone, Debug)]
pub struct BbweNetLayers {
    pub fnet_conv1: LinearLayer,
    pub fnet_conv2: LinearLayer,
    pub fnet_gru_input: LinearLayer,
    pub fnet_gru_recurrent: LinearLayer,
    pub fnet_tconv: LinearLayer,
    pub tdshape1_alpha1_f: LinearLayer,
    pub tdshape1_alpha1_t: LinearLayer,
    pub tdshape1_alpha2: LinearLayer,
    pub tdshape2_alpha1_f: LinearLayer,
    pub tdshape2_alpha1_t: LinearLayer,
    pub tdshape2_alpha2: LinearLayer,
    pub af1_kernel: LinearLayer,
    pub af1_gain: LinearLayer,
    pub af2_kernel: LinearLayer,
    pub af2_gain: LinearLayer,
    pub af3_kernel: LinearLayer,
    pub af3_gain: LinearLayer,
}

/// BBWENet runtime state.
///
/// Upstream C: dnn/osce_structs.h:BBWENetState
#[derive(Clone, derive_more::Debug)]
pub struct BbweNetState {
    #[debug(skip)]
    pub feature_net_conv1_state: [f32; BBWENET_FNET_CONV1_STATE_SIZE],
    #[debug(skip)]
    pub feature_net_conv2_state: [f32; BBWENET_FNET_CONV2_STATE_SIZE],
    #[debug(skip)]
    pub feature_net_gru_state: [f32; BBWENET_FNET_GRU_STATE_SIZE],
    #[debug(skip)]
    pub output_buffer: [i16; OSCE_BWE_OUTPUT_DELAY],
    pub af1_state: AdaConvState,
    pub af2_state: AdaConvState,
    pub af3_state: AdaConvState,
    pub tdshape1_state: AdaShapeState,
    pub tdshape2_state: AdaShapeState,
    pub resampler_state: [UpsamplerState; 3],
}

impl BbweNetState {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub const ZERO: Self = Self {
        feature_net_conv1_state: [0.0; BBWENET_FNET_CONV1_STATE_SIZE],
        feature_net_conv2_state: [0.0; BBWENET_FNET_CONV2_STATE_SIZE],
        feature_net_gru_state: [0.0; BBWENET_FNET_GRU_STATE_SIZE],
        output_buffer: [0; OSCE_BWE_OUTPUT_DELAY],
        af1_state: AdaConvState::ZERO,
        af2_state: AdaConvState::ZERO,
        af3_state: AdaConvState::ZERO,
        tdshape1_state: AdaShapeState::ZERO,
        tdshape2_state: AdaShapeState::ZERO,
        resampler_state: [
            UpsamplerState::ZERO,
            UpsamplerState::ZERO,
            UpsamplerState::ZERO,
        ],
    };

    /// BBWENet feature network: conv1 → conv2 → tconv → GRU.
    ///
    /// Upstream C: dnn/osce.c:bbwe_feature_net
    fn run_feature_net(
        &mut self,
        model: &BbweNet,
        output: &mut [f32],
        features: &[f32],
        num_frames: usize,
        scratch: &mut [f32],
        arch: Arch,
    ) {
        use crate::dnn::layers::{ACTIVATION_TANH, compute_gru};

        debug_assert_eq!(BBWENET_FNET_GRU_STATE_SIZE, BBWENET_FNET_TCONV_OUT_CHANNELS);
        debug_assert_eq!(BBWENET_FNET_TCONV_OUT_CHANNELS, BBWENET_FNET_CONV2_OUT_SIZE);
        debug_assert_eq!(BBWENET_FNET_CONV2_OUT_SIZE, BBWENET_FNET_CONV1_OUT_SIZE);

        let (input_buffer, output_buffer) =
            scratch[..BBWE_FNET_SCRATCH_SIZE].split_at_mut(4 * BBWENET_FNET_GRU_STATE_SIZE);
        input_buffer.fill(0.0);
        output_buffer.fill(0.0);

        // First conv layer
        for i_frame in 0..num_frames {
            model.layers.fnet_conv1.compute_conv1d(
                &mut output_buffer[i_frame * BBWENET_FNET_CONV1_OUT_SIZE
                    ..(i_frame + 1) * BBWENET_FNET_CONV1_OUT_SIZE],
                &mut self.feature_net_conv1_state,
                &features[i_frame * BBWENET_FEATURE_DIM..(i_frame + 1) * BBWENET_FEATURE_DIM],
                BBWENET_FEATURE_DIM,
                ACTIVATION_TANH,
                arch,
            );
        }
        input_buffer[..num_frames * BBWENET_FNET_CONV1_OUT_SIZE]
            .copy_from_slice(&output_buffer[..num_frames * BBWENET_FNET_CONV1_OUT_SIZE]);

        // Second conv layer
        for i_frame in 0..num_frames {
            model.layers.fnet_conv2.compute_conv1d(
                &mut output_buffer[i_frame * BBWENET_FNET_CONV2_OUT_SIZE
                    ..(i_frame + 1) * BBWENET_FNET_CONV2_OUT_SIZE],
                &mut self.feature_net_conv2_state,
                &input_buffer[i_frame * BBWENET_FNET_CONV1_OUT_SIZE
                    ..(i_frame + 1) * BBWENET_FNET_CONV1_OUT_SIZE],
                BBWENET_FNET_CONV1_OUT_SIZE,
                ACTIVATION_TANH,
                arch,
            );
        }
        let tconv_out_len =
            num_frames * BBWENET_FNET_TCONV_OUT_CHANNELS * BBWENET_FNET_TCONV_STRIDE;
        input_buffer[..num_frames * BBWENET_FNET_CONV2_OUT_SIZE]
            .copy_from_slice(&output_buffer[..num_frames * BBWENET_FNET_CONV2_OUT_SIZE]);

        // Transposed convolution upsampling
        for i_frame in 0..num_frames {
            let out_offset = i_frame * BBWENET_FNET_TCONV_OUT_CHANNELS * BBWENET_FNET_TCONV_STRIDE;
            let in_offset = i_frame * BBWENET_FNET_CONV2_OUT_SIZE;
            model.layers.fnet_tconv.compute_dense(
                &mut output_buffer[out_offset
                    ..out_offset + BBWENET_FNET_TCONV_OUT_CHANNELS * BBWENET_FNET_TCONV_STRIDE],
                &input_buffer[in_offset..in_offset + BBWENET_FNET_CONV2_OUT_SIZE],
                ACTIVATION_TANH,
                arch,
            );
        }
        input_buffer[..tconv_out_len].copy_from_slice(&output_buffer[..tconv_out_len]);

        // GRU
        debug_assert_eq!(BBWENET_FNET_TCONV_STRIDE, 2);
        let num_subframes = BBWENET_FNET_TCONV_STRIDE * num_frames;
        for i_subframe in 0..num_subframes {
            let in_offset = i_subframe * BBWENET_FNET_TCONV_OUT_CHANNELS;
            compute_gru(
                &model.layers.fnet_gru_input,
                &model.layers.fnet_gru_recurrent,
                &mut self.feature_net_gru_state,
                &input_buffer[in_offset..in_offset + BBWENET_FNET_TCONV_OUT_CHANNELS],
                arch,
            );
            let out_offset = i_subframe * BBWENET_FNET_GRU_STATE_SIZE;
            output[out_offset..out_offset + BBWENET_FNET_GRU_STATE_SIZE]
                .copy_from_slice(&self.feature_net_gru_state);
        }
    }

    /// Process frames through BBWENet signal path.
    ///
    /// Pipeline: AF1 → `upsample_2x` → TDShape1 → AF2 → `interpolate_3_2` → TDShape2 → AF3
    ///
    /// Upstream C: dnn/osce.c:bbwenet_process_frames
    pub(super) fn process_frames(
        &mut self,
        model: &BbweNet,
        x_out: &mut [f32],
        x_in: &[f32],
        features: &[f32],
        num_frames: usize,
        scratch: &mut [f32],
        arch: Arch,
    ) {
        let num_subframes = 2 * num_frames;
        // C zeroes both buffers on every call.
        scratch[..BBWENET_SCRATCH_SIZE].fill(0.0);
        let (latent_features, rest) = scratch.split_at_mut(4 * BBWENET_COND_DIM);
        let (x_buffer1, rest) = rest.split_at_mut(BBWENET_BUFFER_SIZE);
        let (x_buffer2, fnet_scratch) = rest.split_at_mut(BBWENET_BUFFER_SIZE);

        // Feature net
        self.run_feature_net(
            model,
            latent_features,
            features,
            num_frames,
            fnet_scratch,
            arch,
        );

        // Stage 1: Adaptive filtering (1ch → 3ch at 16kHz)
        for i_sub in 0..num_subframes {
            let out_offset = i_sub * BBWENET_AF1_FRAME_SIZE * BBWENET_AF1_OUT_CHANNELS;
            let in_offset = i_sub * BBWENET_AF1_FRAME_SIZE;
            let feat_offset = i_sub * BBWENET_COND_DIM;
            self.af1_state.process_frame(
                &mut x_buffer1
                    [out_offset..out_offset + BBWENET_AF1_FRAME_SIZE * BBWENET_AF1_OUT_CHANNELS],
                &x_in[in_offset..in_offset + BBWENET_AF1_FRAME_SIZE],
                &latent_features[feat_offset..feat_offset + BBWENET_COND_DIM],
                &model.layers.af1_kernel,
                &model.layers.af1_gain,
                BBWENET_COND_DIM,
                BBWENET_AF1_FRAME_SIZE,
                BBWENET_AF1_OVERLAP_SIZE,
                BBWENET_AF1_IN_CHANNELS,
                BBWENET_AF1_OUT_CHANNELS,
                BBWENET_AF1_KERNEL_SIZE,
                BBWENET_AF1_LEFT_PADDING,
                BBWENET_AF1_FILTER_GAIN_A,
                BBWENET_AF1_FILTER_GAIN_B,
                BBWENET_AF1_SHAPE_GAIN,
                &model.window16,
                arch,
            );
        }

        // Stage 2: Upsample 2x (16kHz → 32kHz) + TDShape1 + Valin activation
        debug_assert_eq!(BBWENET_AF1_OUT_CHANNELS, 3);
        debug_assert_eq!(2 * BBWENET_AF1_FRAME_SIZE, BBWENET_TDSHAPE1_FRAME_SIZE);
        for i_sub in 0..num_subframes {
            // 2x upsample each of the 3 channels
            for i_ch in 0..3 {
                let src_offset = i_sub * BBWENET_AF1_FRAME_SIZE * BBWENET_AF1_OUT_CHANNELS
                    + i_ch * BBWENET_AF1_FRAME_SIZE;
                let dst_offset = i_sub * BBWENET_TDSHAPE1_FRAME_SIZE * BBWENET_AF1_OUT_CHANNELS
                    + i_ch * BBWENET_TDSHAPE1_FRAME_SIZE;
                // Need temporary buffer since x_buffer1 is the source
                let mut src = [0.0f32; BBWENET_AF1_FRAME_SIZE];
                src.copy_from_slice(&x_buffer1[src_offset..src_offset + BBWENET_AF1_FRAME_SIZE]);
                self.resampler_state[i_ch].upsample_2x(
                    &mut x_buffer2[dst_offset..dst_offset + BBWENET_TDSHAPE1_FRAME_SIZE],
                    &src,
                    BBWENET_AF1_FRAME_SIZE,
                );
            }

            // TDShape on second channel (in place)
            let shape_offset = i_sub * BBWENET_AF1_OUT_CHANNELS * BBWENET_TDSHAPE1_FRAME_SIZE
                + BBWENET_TDSHAPE1_FRAME_SIZE;
            let feat_offset = i_sub * BBWENET_COND_DIM;
            // Need to copy x_in for in-place processing
            let mut shape_in = [0.0f32; BBWENET_TDSHAPE1_FRAME_SIZE];
            shape_in.copy_from_slice(
                &x_buffer2[shape_offset..shape_offset + BBWENET_TDSHAPE1_FRAME_SIZE],
            );
            self.tdshape1_state.process_frame(
                &mut x_buffer2[shape_offset..shape_offset + BBWENET_TDSHAPE1_FRAME_SIZE],
                &shape_in,
                &latent_features[feat_offset..feat_offset + BBWENET_COND_DIM],
                &model.layers.tdshape1_alpha1_f,
                &model.layers.tdshape1_alpha1_t,
                &model.layers.tdshape1_alpha2,
                BBWENET_TDSHAPE1_FEATURE_DIM,
                BBWENET_TDSHAPE1_FRAME_SIZE,
                BBWENET_TDSHAPE1_AVG_POOL_K,
                BBWENET_TDSHAPE1_INTERPOLATE_K,
                arch,
            );

            // Valin activation on third channel (in place)
            let act_offset = i_sub * BBWENET_AF1_OUT_CHANNELS * BBWENET_TDSHAPE1_FRAME_SIZE
                + 2 * BBWENET_TDSHAPE1_FRAME_SIZE;
            apply_valin_activation(
                &mut x_buffer2[act_offset..act_offset + BBWENET_TDSHAPE1_FRAME_SIZE],
            );
        }

        // Stage 3: Mixing via AF2 (3ch → 3ch at 32kHz)
        for i_sub in 0..num_subframes {
            let out_offset = i_sub * BBWENET_AF2_FRAME_SIZE * BBWENET_AF2_OUT_CHANNELS;
            let in_offset = i_sub * BBWENET_AF2_FRAME_SIZE * BBWENET_AF1_OUT_CHANNELS;
            let feat_offset = i_sub * BBWENET_COND_DIM;
            self.af2_state.process_frame(
                &mut x_buffer1
                    [out_offset..out_offset + BBWENET_AF2_FRAME_SIZE * BBWENET_AF2_OUT_CHANNELS],
                &x_buffer2
                    [in_offset..in_offset + BBWENET_AF2_FRAME_SIZE * BBWENET_AF1_OUT_CHANNELS],
                &latent_features[feat_offset..feat_offset + BBWENET_COND_DIM],
                &model.layers.af2_kernel,
                &model.layers.af2_gain,
                BBWENET_COND_DIM,
                BBWENET_AF2_FRAME_SIZE,
                BBWENET_AF2_OVERLAP_SIZE,
                BBWENET_AF2_IN_CHANNELS,
                BBWENET_AF2_OUT_CHANNELS,
                BBWENET_AF2_KERNEL_SIZE,
                BBWENET_AF2_LEFT_PADDING,
                BBWENET_AF2_FILTER_GAIN_A,
                BBWENET_AF2_FILTER_GAIN_B,
                BBWENET_AF2_SHAPE_GAIN,
                &model.window32,
                arch,
            );
        }

        // Stage 4: Interpolate 3:2 (32kHz → 48kHz) + TDShape2 + Valin activation
        debug_assert_eq!(BBWENET_AF2_OUT_CHANNELS, 3);
        debug_assert_eq!(3 * BBWENET_AF2_FRAME_SIZE, 2 * BBWENET_TDSHAPE2_FRAME_SIZE);
        for i_sub in 0..num_subframes {
            // 3:2 interpolation on each of the 3 channels
            for i_ch in 0..3 {
                let src_offset = i_sub * BBWENET_TDSHAPE1_FRAME_SIZE * BBWENET_AF2_OUT_CHANNELS
                    + i_ch * BBWENET_TDSHAPE1_FRAME_SIZE;
                let dst_offset = i_sub * BBWENET_AF3_FRAME_SIZE * BBWENET_AF2_OUT_CHANNELS
                    + i_ch * BBWENET_TDSHAPE2_FRAME_SIZE;
                let mut src = [0.0f32; BBWENET_TDSHAPE1_FRAME_SIZE];
                src.copy_from_slice(
                    &x_buffer1[src_offset..src_offset + BBWENET_TDSHAPE1_FRAME_SIZE],
                );
                self.resampler_state[i_ch].interpolate_3_2(
                    &mut x_buffer2[dst_offset..dst_offset + BBWENET_TDSHAPE2_FRAME_SIZE],
                    &src,
                    BBWENET_TDSHAPE1_FRAME_SIZE,
                );
            }

            // TDShape on second channel (in place)
            let shape_offset = i_sub * BBWENET_AF2_OUT_CHANNELS * BBWENET_TDSHAPE2_FRAME_SIZE
                + BBWENET_TDSHAPE2_FRAME_SIZE;
            let feat_offset = i_sub * BBWENET_COND_DIM;
            let mut shape_in = [0.0f32; BBWENET_TDSHAPE2_FRAME_SIZE];
            shape_in.copy_from_slice(
                &x_buffer2[shape_offset..shape_offset + BBWENET_TDSHAPE2_FRAME_SIZE],
            );
            self.tdshape2_state.process_frame(
                &mut x_buffer2[shape_offset..shape_offset + BBWENET_TDSHAPE2_FRAME_SIZE],
                &shape_in,
                &latent_features[feat_offset..feat_offset + BBWENET_COND_DIM],
                &model.layers.tdshape2_alpha1_f,
                &model.layers.tdshape2_alpha1_t,
                &model.layers.tdshape2_alpha2,
                BBWENET_TDSHAPE2_FEATURE_DIM,
                BBWENET_TDSHAPE2_FRAME_SIZE,
                BBWENET_TDSHAPE2_AVG_POOL_K,
                BBWENET_TDSHAPE2_INTERPOLATE_K,
                arch,
            );

            // Valin activation on third channel (in place)
            let act_offset = i_sub * BBWENET_AF2_OUT_CHANNELS * BBWENET_TDSHAPE2_FRAME_SIZE
                + 2 * BBWENET_TDSHAPE2_FRAME_SIZE;
            apply_valin_activation(
                &mut x_buffer2[act_offset..act_offset + BBWENET_TDSHAPE2_FRAME_SIZE],
            );
        }

        // Stage 5: Final mixing via AF3 (3ch → 1ch at 48kHz)
        debug_assert_eq!(BBWENET_AF3_OUT_CHANNELS, 1);
        for i_sub in 0..num_subframes {
            let out_offset = i_sub * BBWENET_AF3_FRAME_SIZE;
            let in_offset = i_sub * BBWENET_TDSHAPE2_FRAME_SIZE * BBWENET_AF2_OUT_CHANNELS;
            let feat_offset = i_sub * BBWENET_COND_DIM;
            self.af3_state.process_frame(
                &mut x_out[out_offset..out_offset + BBWENET_AF3_FRAME_SIZE],
                &x_buffer2
                    [in_offset..in_offset + BBWENET_TDSHAPE2_FRAME_SIZE * BBWENET_AF2_OUT_CHANNELS],
                &latent_features[feat_offset..feat_offset + BBWENET_COND_DIM],
                &model.layers.af3_kernel,
                &model.layers.af3_gain,
                BBWENET_COND_DIM,
                BBWENET_AF3_FRAME_SIZE,
                BBWENET_AF3_OVERLAP_SIZE,
                BBWENET_AF3_IN_CHANNELS,
                BBWENET_AF3_OUT_CHANNELS,
                BBWENET_AF3_KERNEL_SIZE,
                BBWENET_AF3_LEFT_PADDING,
                BBWENET_AF3_FILTER_GAIN_A,
                BBWENET_AF3_FILTER_GAIN_B,
                BBWENET_AF3_SHAPE_GAIN,
                &model.window48,
                arch,
            );
        }
    }

    /// Reset BBWENet state.
    ///
    /// Upstream C: dnn/osce.c:reset_bbwenet_state
    pub(super) fn reset(&mut self) {
        *self = Self::ZERO;
    }
}

impl Default for BbweNetState {
    fn default() -> Self {
        Self::ZERO
    }
}

/// BBWENet model (layers + overlap windows at 16/32/48 kHz).
///
/// Upstream C: dnn/osce_structs.h:BBWENet
#[derive(Clone, derive_more::Debug)]
pub struct BbweNet {
    pub layers: BbweNetLayers,
    #[debug(skip)]
    pub window16: Vec<f32>,
    #[debug(skip)]
    pub window32: Vec<f32>,
    #[debug(skip)]
    pub window48: Vec<f32>,
}

impl BbweNet {
    /// Initialize BBWENet model from weight arrays.
    ///
    /// Upstream C: dnn/osce.c:init_bbwenet
    #[must_use]
    pub(crate) fn from_weights(arrays: &[WeightArray]) -> Option<Self> {
        let layers = BbweNetLayers {
            fnet_conv1: LinearLayer::from_weights(
                arrays,
                "bbwenet_fnet_conv1_bias",
                "",
                "",
                "bbwenet_fnet_conv1_weights_float",
                "",
                "",
                "",
                342,
                128,
            )?,
            fnet_conv2: LinearLayer::from_weights(
                arrays,
                "bbwenet_fnet_conv2_bias",
                "bbwenet_fnet_conv2_subias",
                "bbwenet_fnet_conv2_weights_int8",
                "bbwenet_fnet_conv2_weights_float",
                "",
                "",
                "bbwenet_fnet_conv2_scale",
                384,
                128,
            )?,
            fnet_gru_input: LinearLayer::from_weights(
                arrays,
                "bbwenet_fnet_gru_input_bias",
                "bbwenet_fnet_gru_input_subias",
                "bbwenet_fnet_gru_input_weights_int8",
                "bbwenet_fnet_gru_input_weights_float",
                "",
                "",
                "bbwenet_fnet_gru_input_scale",
                128,
                384,
            )?,
            fnet_gru_recurrent: LinearLayer::from_weights(
                arrays,
                "bbwenet_fnet_gru_recurrent_bias",
                "bbwenet_fnet_gru_recurrent_subias",
                "bbwenet_fnet_gru_recurrent_weights_int8",
                "bbwenet_fnet_gru_recurrent_weights_float",
                "",
                "",
                "bbwenet_fnet_gru_recurrent_scale",
                128,
                384,
            )?,
            fnet_tconv: LinearLayer::from_weights(
                arrays,
                "bbwenet_fnet_tconv_bias",
                "bbwenet_fnet_tconv_subias",
                "bbwenet_fnet_tconv_weights_int8",
                "bbwenet_fnet_tconv_weights_float",
                "",
                "",
                "bbwenet_fnet_tconv_scale",
                128,
                256,
            )?,
            tdshape1_alpha1_f: LinearLayer::from_weights(
                arrays,
                "bbwenet_tdshape1_alpha1_f_bias",
                "bbwenet_tdshape1_alpha1_f_subias",
                "bbwenet_tdshape1_alpha1_f_weights_int8",
                "bbwenet_tdshape1_alpha1_f_weights_float",
                "",
                "",
                "bbwenet_tdshape1_alpha1_f_scale",
                256,
                80,
            )?,
            tdshape1_alpha1_t: LinearLayer::from_weights(
                arrays,
                "bbwenet_tdshape1_alpha1_t_bias",
                "",
                "",
                "bbwenet_tdshape1_alpha1_t_weights_float",
                "",
                "",
                "",
                42,
                80,
            )?,
            tdshape1_alpha2: LinearLayer::from_weights(
                arrays,
                "bbwenet_tdshape1_alpha2_bias",
                "",
                "",
                "bbwenet_tdshape1_alpha2_weights_float",
                "",
                "",
                "",
                160,
                80,
            )?,
            tdshape2_alpha1_f: LinearLayer::from_weights(
                arrays,
                "bbwenet_tdshape2_alpha1_f_bias",
                "bbwenet_tdshape2_alpha1_f_subias",
                "bbwenet_tdshape2_alpha1_f_weights_int8",
                "bbwenet_tdshape2_alpha1_f_weights_float",
                "",
                "",
                "bbwenet_tdshape2_alpha1_f_scale",
                256,
                120,
            )?,
            tdshape2_alpha1_t: LinearLayer::from_weights(
                arrays,
                "bbwenet_tdshape2_alpha1_t_bias",
                "",
                "",
                "bbwenet_tdshape2_alpha1_t_weights_float",
                "",
                "",
                "",
                42,
                120,
            )?,
            tdshape2_alpha2: LinearLayer::from_weights(
                arrays,
                "bbwenet_tdshape2_alpha2_bias",
                "",
                "",
                "bbwenet_tdshape2_alpha2_weights_float",
                "",
                "",
                "",
                240,
                120,
            )?,
            af1_kernel: LinearLayer::from_weights(
                arrays,
                "bbwenet_af1_kernel_bias",
                "bbwenet_af1_kernel_subias",
                "bbwenet_af1_kernel_weights_int8",
                "bbwenet_af1_kernel_weights_float",
                "",
                "",
                "bbwenet_af1_kernel_scale",
                128,
                48,
            )?,
            af1_gain: LinearLayer::from_weights(
                arrays,
                "bbwenet_af1_gain_bias",
                "",
                "",
                "bbwenet_af1_gain_weights_float",
                "",
                "",
                "",
                128,
                3,
            )?,
            af2_kernel: LinearLayer::from_weights(
                arrays,
                "bbwenet_af2_kernel_bias",
                "bbwenet_af2_kernel_subias",
                "bbwenet_af2_kernel_weights_int8",
                "bbwenet_af2_kernel_weights_float",
                "",
                "",
                "bbwenet_af2_kernel_scale",
                128,
                288,
            )?,
            af2_gain: LinearLayer::from_weights(
                arrays,
                "bbwenet_af2_gain_bias",
                "",
                "",
                "bbwenet_af2_gain_weights_float",
                "",
                "",
                "",
                128,
                3,
            )?,
            af3_kernel: LinearLayer::from_weights(
                arrays,
                "bbwenet_af3_kernel_bias",
                "bbwenet_af3_kernel_subias",
                "bbwenet_af3_kernel_weights_int8",
                "bbwenet_af3_kernel_weights_float",
                "",
                "",
                "bbwenet_af3_kernel_scale",
                128,
                48,
            )?,
            af3_gain: LinearLayer::from_weights(
                arrays,
                "bbwenet_af3_gain_bias",
                "",
                "",
                "bbwenet_af3_gain_weights_float",
                "",
                "",
                "",
                128,
                1,
            )?,
        };
        let mut window16 = vec![0.0f32; BBWENET_AF1_OVERLAP_SIZE];
        compute_overlap_window(&mut window16, BBWENET_AF1_OVERLAP_SIZE);
        let mut window32 = vec![0.0f32; BBWENET_AF2_OVERLAP_SIZE];
        compute_overlap_window(&mut window32, BBWENET_AF2_OVERLAP_SIZE);
        let mut window48 = vec![0.0f32; BBWENET_AF3_OVERLAP_SIZE];
        compute_overlap_window(&mut window48, BBWENET_AF3_OVERLAP_SIZE);
        Some(Self {
            layers,
            window16,
            window32,
            window48,
        })
    }

    /// Returns the shared built-in BBWENet model.
    ///
    /// Upstream C: dnn/osce.c:osce_load_models
    #[cfg(feature = "builtin-weights")]
    pub(crate) fn builtin() -> Option<Arc<Self>> {
        static MODEL: OnceLock<Option<Arc<BbweNet>>> = OnceLock::new();
        shared_builtin(&MODEL, bbwenetlayers_arrays, Self::from_weights)
    }
}

// Resampling filter coefficients (from osce.c)

const HQ_2X_EVEN: [f32; 3] = [0.026641845703125, 0.228668212890625, -0.4036407470703125];
const HQ_2X_ODD: [f32; 3] = [0.104583740234375, 0.3932037353515625, -0.152496337890625];

const FRAC_01_24: [f32; 8] = [
    0.00576782,
    -0.01831055,
    0.01882935,
    0.9328308,
    0.09143066,
    -0.04196167,
    0.01296997,
    -0.00140381,
];
const FRAC_17_24: [f32; 8] = [
    -3.14331055e-03,
    2.73437500e-02,
    -1.06414795e-01,
    3.64685059e-01,
    8.03863525e-01,
    -1.02233887e-01,
    1.61437988e-02,
    -1.22070312e-04,
];
const FRAC_09_24: [f32; 8] = [
    -0.00146484,
    0.02313232,
    -0.12072754,
    0.7315979,
    0.4621277,
    -0.12075806,
    0.0295105,
    -0.00326538,
];

const DELAY_SAMPLES: usize = 8;

/// Valin activation: x *= sin(log(|x| + eps)).
///
/// Upstream C: dnn/osce.c:apply_valin_activation
fn apply_valin_activation(x: &mut [f32]) {
    use crate::celt::mathops::{celt_cos_norm2, celt_log};

    let len = x.len();
    debug_assert!(len <= 2 * BBWENET_TDSHAPE2_FRAME_SIZE);

    let mut y = [0.0f32; 2 * BBWENET_TDSHAPE2_FRAME_SIZE];
    let y = &mut y[..len];
    for (y_i, &x_i) in y.iter_mut().zip(x.iter()) {
        *y_i = x_i.abs() + 1e-6;
    }
    for y_i in y.iter_mut().take(len) {
        *y_i = celt_log(*y_i);
    }
    for (x_i, &y_i) in x.iter_mut().zip(y.iter()).take(len) {
        // Upstream's `celt_sin` forms its argument in double, because `PI` is a double.
        let arg = (0.5 * PI * f64::from(y_i) - 1.0) as f32;
        *x_i *= celt_cos_norm2(arg);
    }
}
