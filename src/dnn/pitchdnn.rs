//! Neural pitch detector (PitchDNN).
//!
//! Uses a combination of instantaneous frequency features and cross-correlation
//! features to estimate a continuous pitch value via a small DNN.
//!
//! Upstream C: `dnn/pitchdnn.c`, `dnn/pitchdnn.h`, `dnn/pitchdnn_data.h`

use std::sync::Arc;
#[cfg(feature = "builtin-weights")]
use std::sync::OnceLock;

use super::{
    layers::*,
    weights::{WeightArray, parse_weights},
};
use crate::arch::Arch;
#[cfg(feature = "builtin-weights")]
use crate::dnn::{pitchdnn_data::pitchdnn_arrays, weights::shared_builtin};

// --- Constants from pitchdnn_data.h ---

const DENSE_IF_UPSAMPLER_1_OUT_SIZE: usize = 64;
const DENSE_IF_UPSAMPLER_2_OUT_SIZE: usize = 64;
const DENSE_DOWNSAMPLER_OUT_SIZE: usize = 64;
const DENSE_FINAL_UPSAMPLER_OUT_SIZE: usize = 192;
const GRU_1_STATE_SIZE: usize = 64;

// --- Constants from pitchdnn.h ---

pub(crate) const PITCH_MIN_PERIOD: usize = 32;
pub(crate) const PITCH_MAX_PERIOD: usize = 256;
pub const NB_XCORR_FEATURES: usize = PITCH_MAX_PERIOD - PITCH_MIN_PERIOD;

// --- Model ---

/// PitchDNN model: collection of layers for neural pitch estimation.
///
/// Upstream C: dnn/pitchdnn_data.h:PitchDNN
#[derive(Clone, Debug, Default)]
pub struct PitchDnn {
    pub dense_if_upsampler_1: LinearLayer,
    pub dense_if_upsampler_2: LinearLayer,
    pub dense_downsampler: LinearLayer,
    pub dense_final_upsampler: LinearLayer,
    pub conv2d_1: Conv2dLayer,
    pub conv2d_2: Conv2dLayer,
    pub gru_1_input: LinearLayer,
    pub gru_1_recurrent: LinearLayer,
}

impl PitchDnn {
    /// Initialize PitchDNN model from weight arrays.
    ///
    /// Upstream C: dnn/pitchdnn_data.c:init_pitchdnn
    pub fn from_weights(arrays: &[WeightArray]) -> Option<Self> {
        Some(Self {
            dense_if_upsampler_1: LinearLayer::from_weights(
                arrays,
                "dense_if_upsampler_1_bias",
                "dense_if_upsampler_1_subias",
                "dense_if_upsampler_1_weights_int8",
                "dense_if_upsampler_1_weights_float",
                "",
                "",
                "dense_if_upsampler_1_scale",
                88,
                64,
            )?,
            dense_if_upsampler_2: LinearLayer::from_weights(
                arrays,
                "dense_if_upsampler_2_bias",
                "dense_if_upsampler_2_subias",
                "dense_if_upsampler_2_weights_int8",
                "dense_if_upsampler_2_weights_float",
                "",
                "",
                "dense_if_upsampler_2_scale",
                64,
                64,
            )?,
            dense_downsampler: LinearLayer::from_weights(
                arrays,
                "dense_downsampler_bias",
                "dense_downsampler_subias",
                "dense_downsampler_weights_int8",
                "dense_downsampler_weights_float",
                "",
                "",
                "dense_downsampler_scale",
                288,
                64,
            )?,
            dense_final_upsampler: LinearLayer::from_weights(
                arrays,
                "dense_final_upsampler_bias",
                "dense_final_upsampler_subias",
                "dense_final_upsampler_weights_int8",
                "dense_final_upsampler_weights_float",
                "",
                "",
                "dense_final_upsampler_scale",
                64,
                192,
            )?,
            conv2d_1: Conv2dLayer::from_weights(
                arrays,
                "conv2d_1_bias",
                "conv2d_1_weight_float",
                1,
                4,
                3,
                3,
            )?,
            conv2d_2: Conv2dLayer::from_weights(
                arrays,
                "conv2d_2_bias",
                "conv2d_2_weight_float",
                4,
                1,
                3,
                3,
            )?,
            gru_1_input: LinearLayer::from_weights(
                arrays,
                "gru_1_input_bias",
                "gru_1_input_subias",
                "gru_1_input_weights_int8",
                "gru_1_input_weights_float",
                "",
                "",
                "gru_1_input_scale",
                64,
                192,
            )?,
            gru_1_recurrent: LinearLayer::from_weights(
                arrays,
                "gru_1_recurrent_bias",
                "gru_1_recurrent_subias",
                "gru_1_recurrent_weights_int8",
                "gru_1_recurrent_weights_float",
                "",
                "",
                "gru_1_recurrent_scale",
                64,
                192,
            )?,
        })
    }

    /// Returns the shared built-in PitchDNN model.
    ///
    /// Upstream C: dnn/pitchdnn.c:pitchdnn_init
    #[cfg(feature = "builtin-weights")]
    pub(crate) fn builtin() -> Option<Arc<Self>> {
        static MODEL: OnceLock<Option<Arc<PitchDnn>>> = OnceLock::new();
        shared_builtin(&MODEL, pitchdnn_arrays, Self::from_weights)
    }
}

// --- State ---

/// PitchDNN state: model + per-frame state.
///
/// Upstream C: dnn/pitchdnn.h:PitchDNNState
#[derive(Clone)]
pub struct PitchDnnState {
    pub model: Arc<PitchDnn>,
    pub gru_state: Vec<f32>,
    pub xcorr_mem1: Vec<f32>,
    pub xcorr_mem2: Vec<f32>,
    pub xcorr_mem3: Vec<f32>,
    /// Scratch of [`PitchDnnState::estimate_pitch`].
    conv1_tmp1: Vec<f32>,
    conv1_tmp2: Vec<f32>,
    conv2d_in: Vec<f32>,
}

impl Default for PitchDnnState {
    fn default() -> Self {
        Self::new()
    }
}

impl PitchDnnState {
    pub fn new() -> Self {
        Self {
            model: Arc::default(),
            gru_state: vec![0.0; GRU_1_STATE_SIZE],
            xcorr_mem1: vec![0.0; (NB_XCORR_FEATURES + 2) * 2],
            xcorr_mem2: vec![0.0; (NB_XCORR_FEATURES + 2) * 2 * 8],
            xcorr_mem3: vec![0.0; (NB_XCORR_FEATURES + 2) * 2 * 8],
            conv1_tmp1: vec![0.0; (NB_XCORR_FEATURES + 2) * 8],
            conv1_tmp2: vec![0.0; (NB_XCORR_FEATURES + 2) * 8],
            // Three frames of the second layer's eight channels.
            conv2d_in: vec![0.0; 3 * (NB_XCORR_FEATURES + 2) * 8],
        }
    }

    /// Initialize with pre-compiled weights (non-USE_WEIGHTS_FILE path).
    ///
    /// Upstream C: dnn/pitchdnn.c:pitchdnn_init
    pub fn load_model(&mut self, arrays: &[WeightArray]) -> bool {
        match PitchDnn::from_weights(arrays) {
            Some(model) => {
                self.set_model(Arc::new(model));
                true
            }
            None => false,
        }
    }

    /// Installs `model` and clears the per-frame state.
    pub(crate) fn set_model(&mut self, model: Arc<PitchDnn>) {
        self.model = model;
        self.gru_state.fill(0.0);
        self.xcorr_mem1.fill(0.0);
        self.xcorr_mem2.fill(0.0);
        self.xcorr_mem3.fill(0.0);
    }

    /// Initialize from a serialized DNN weight blob in one call.
    ///
    /// Upstream C: dnn/pitchdnn.c:pitchdnn_load_model
    #[cfg_attr(
        not(feature = "internals"),
        allow(dead_code, reason = "used through `internals`")
    )]
    pub fn load_blob(&mut self, data: &[u8]) -> bool {
        let Some(arrays) = parse_weights(data) else {
            return false;
        };
        self.load_model(&arrays)
    }
}

impl PitchDnnState {
    /// Compute neural pitch estimate from IF and cross-correlation features.
    ///
    /// Returns a continuous pitch value in the range used by LPCNet features.
    ///
    /// Upstream C: dnn/pitchdnn.c:compute_pitchdnn
    pub fn estimate_pitch(
        &mut self,
        if_features: &[f32],
        xcorr_features: &[f32],
        arch: Arch,
    ) -> f32 {
        let model = &self.model;

        // IF path: two dense upsamplers
        let mut if1_out = [0.0f32; DENSE_IF_UPSAMPLER_1_OUT_SIZE];
        model
            .dense_if_upsampler_1
            .compute_dense(&mut if1_out, if_features, ACTIVATION_TANH, arch);

        let mut downsampler_in = [0.0f32; NB_XCORR_FEATURES + DENSE_IF_UPSAMPLER_2_OUT_SIZE];
        model.dense_if_upsampler_2.compute_dense(
            &mut downsampler_in[NB_XCORR_FEATURES..],
            &if1_out,
            ACTIVATION_TANH,
            arch,
        );

        // Xcorr path: two conv2d layers. C zeroes both buffers on every call.
        let conv1_tmp1 = &mut self.conv1_tmp1;
        let conv1_tmp2 = &mut self.conv1_tmp2;
        conv1_tmp1.fill(0.0);
        conv1_tmp2.fill(0.0);
        conv1_tmp1[1..1 + NB_XCORR_FEATURES].copy_from_slice(&xcorr_features[..NB_XCORR_FEATURES]);

        model.conv2d_1.compute(
            &mut conv1_tmp2[1..],
            &mut self.xcorr_mem1,
            conv1_tmp1,
            NB_XCORR_FEATURES,
            NB_XCORR_FEATURES + 2,
            ACTIVATION_TANH,
            &mut self.conv2d_in,
            arch,
        );
        model.conv2d_2.compute(
            &mut downsampler_in[..NB_XCORR_FEATURES],
            &mut self.xcorr_mem2,
            conv1_tmp2,
            NB_XCORR_FEATURES,
            NB_XCORR_FEATURES,
            ACTIVATION_TANH,
            &mut self.conv2d_in,
            arch,
        );

        // Merge -> downsampler -> GRU -> upsampler
        let mut downsampler_out = [0.0f32; DENSE_DOWNSAMPLER_OUT_SIZE];
        model.dense_downsampler.compute_dense(
            &mut downsampler_out,
            &downsampler_in,
            ACTIVATION_TANH,
            arch,
        );

        compute_gru(
            &model.gru_1_input,
            &model.gru_1_recurrent,
            &mut self.gru_state,
            &downsampler_out,
            arch,
        );

        let mut output = [0.0f32; DENSE_FINAL_UPSAMPLER_OUT_SIZE];
        model.dense_final_upsampler.compute_dense(
            &mut output,
            &self.gru_state,
            ACTIVATION_LINEAR,
            arch,
        );

        // Soft argmax: find peak in output, then weighted average around it
        let mut pos = 0;
        let mut maxval: f32 = -1.0;
        for (i, &output_i) in output.iter().enumerate().take(180) {
            if output_i > maxval {
                pos = i;
                maxval = output_i;
            }
        }

        let mut sum: f32 = 0.0;
        let mut count: f32 = 0.0;
        let start = pos.saturating_sub(2);
        let end = 179.min(pos + 2);
        for (i, &output_i) in output.iter().enumerate().take(end + 1).skip(start) {
            // C: exp(output[i]) — standard double-precision exp, NOT lpcnet_exp fast approx.
            let p = (output_i as f64).exp() as f32;
            sum += p * i as f32;
            count += p;
        }

        (1.0 / 60.0) * (sum / count) - 1.5
    }
}
