//! NoLACE, the larger of the two speech enhancement models.
//!
//! Upstream C: `dnn/osce.c`, `dnn/osce_structs.h`, `dnn/nolace_data.h`

#[cfg(feature = "builtin-weights")]
use std::sync::{Arc, OnceLock};

#[cfg(feature = "builtin-weights")]
use crate::dnn::{osce_nolace_data::nolacelayers_arrays, weights::shared_builtin};
use crate::{
    arch::Arch,
    dnn::{
        adaptive_filter::{AdaCombState, AdaConvState, AdaShapeState, compute_overlap_window},
        layers::{ACTIVATION_TANH, LinearLayer, compute_gru},
        osce::lace::compute_numbits_embedding,
        weights::WeightArray,
    },
};

// ========== NoLACE Constants (nolace_data.h) ==========

pub(crate) const NOLACE_PREEMPH: f32 = 0.85;
pub const NOLACE_FRAME_SIZE: usize = 80;
pub const NOLACE_OVERLAP_SIZE: usize = 40;
pub(crate) const NOLACE_NUM_FEATURES: usize = 93;
pub(crate) const NOLACE_PITCH_EMBEDDING_DIM: usize = 64;
pub(crate) const NOLACE_NUMBITS_RANGE_LOW: f32 = 50.0;
pub(crate) const NOLACE_NUMBITS_RANGE_HIGH: f32 = 650.0;
pub(crate) const NOLACE_NUMBITS_EMBEDDING_DIM: usize = 8;
pub const NOLACE_COND_DIM: usize = 160;
pub(crate) const NOLACE_HIDDEN_FEATURE_DIM: usize = 96;
pub(crate) const NOLACE_NUMBITS_SCALES: [f32; 8] = [
    1.0357311964035034,
    1.735559105873108,
    3.6004557609558105,
    4.552478313446045,
    5.932559490203857,
    7.176970481872559,
    8.114998817443848,
    8.77063274383545,
];

/// The widest layer of the NoLACE feature network.
const NOLACE_FNET_MAX_DIM: usize = if NOLACE_COND_DIM > NOLACE_HIDDEN_FEATURE_DIM {
    NOLACE_COND_DIM
} else {
    NOLACE_HIDDEN_FEATURE_DIM
};
/// Floats in the scratch of [`NoLaceState::process_20ms_frame`].
pub(super) const NOLACE_SCRATCH_SIZE: usize =
    8 * NOLACE_COND_DIM + 16 * NOLACE_FRAME_SIZE + 8 * NOLACE_FNET_MAX_DIM;

pub(crate) const NOLACE_CF1_FILTER_GAIN_A: f32 = 0.690776;
pub(crate) const NOLACE_CF1_FILTER_GAIN_B: f32 = 0.0;
pub(crate) const NOLACE_CF1_LOG_GAIN_LIMIT: f32 = 1.151293;
pub(crate) const NOLACE_CF1_KERNEL_SIZE: usize = 16;
pub(crate) const NOLACE_CF1_LEFT_PADDING: usize = 8;

pub(crate) const NOLACE_CF2_FILTER_GAIN_A: f32 = 0.690776;
pub(crate) const NOLACE_CF2_FILTER_GAIN_B: f32 = 0.0;
pub(crate) const NOLACE_CF2_LOG_GAIN_LIMIT: f32 = 1.151293;
pub(crate) const NOLACE_CF2_KERNEL_SIZE: usize = 16;
pub(crate) const NOLACE_CF2_LEFT_PADDING: usize = 8;

pub const NOLACE_AF1_FILTER_GAIN_A: f32 = 1.381551;
pub const NOLACE_AF1_FILTER_GAIN_B: f32 = 0.0;
pub const NOLACE_AF1_SHAPE_GAIN: f32 = 1.0;
pub const NOLACE_AF1_KERNEL_SIZE: usize = 16;
pub const NOLACE_AF1_LEFT_PADDING: usize = 15;
pub const NOLACE_AF1_IN_CHANNELS: usize = 1;
pub const NOLACE_AF1_OUT_CHANNELS: usize = 2;

pub const NOLACE_AF2_FILTER_GAIN_A: f32 = 1.381551;
pub const NOLACE_AF2_FILTER_GAIN_B: f32 = 0.0;
pub const NOLACE_AF2_SHAPE_GAIN: f32 = 1.0;
pub const NOLACE_AF2_KERNEL_SIZE: usize = 16;
pub const NOLACE_AF2_LEFT_PADDING: usize = 15;
pub const NOLACE_AF2_IN_CHANNELS: usize = 2;
pub const NOLACE_AF2_OUT_CHANNELS: usize = 2;

pub(crate) const NOLACE_AF3_FILTER_GAIN_A: f32 = 1.381551;
pub(crate) const NOLACE_AF3_FILTER_GAIN_B: f32 = 0.0;
pub(crate) const NOLACE_AF3_SHAPE_GAIN: f32 = 1.0;
pub(crate) const NOLACE_AF3_KERNEL_SIZE: usize = 16;
pub(crate) const NOLACE_AF3_LEFT_PADDING: usize = 15;
pub(crate) const NOLACE_AF3_IN_CHANNELS: usize = 2;
pub(crate) const NOLACE_AF3_OUT_CHANNELS: usize = 2;

pub const NOLACE_AF4_FILTER_GAIN_A: f32 = 1.381551;
pub const NOLACE_AF4_FILTER_GAIN_B: f32 = 0.0;
pub const NOLACE_AF4_SHAPE_GAIN: f32 = 1.0;
pub const NOLACE_AF4_KERNEL_SIZE: usize = 16;
pub const NOLACE_AF4_LEFT_PADDING: usize = 15;
pub const NOLACE_AF4_IN_CHANNELS: usize = 2;
pub const NOLACE_AF4_OUT_CHANNELS: usize = 1;

pub const NOLACE_TDSHAPE1_FEATURE_DIM: usize = 160;
pub const NOLACE_TDSHAPE1_FRAME_SIZE: usize = 80;
pub const NOLACE_TDSHAPE1_AVG_POOL_K: usize = 4;

pub(crate) const NOLACE_TDSHAPE2_FEATURE_DIM: usize = 160;
pub(crate) const NOLACE_TDSHAPE2_FRAME_SIZE: usize = 80;
pub(crate) const NOLACE_TDSHAPE2_AVG_POOL_K: usize = 4;

pub(crate) const NOLACE_TDSHAPE3_FEATURE_DIM: usize = 160;
pub(crate) const NOLACE_TDSHAPE3_FRAME_SIZE: usize = 80;
pub(crate) const NOLACE_TDSHAPE3_AVG_POOL_K: usize = 4;

/// NoLACE model layers.
///
/// Upstream C: dnn/nolace_data.h:NOLACELayers
#[derive(Clone, Debug)]
pub struct NoLaceLayers {
    pub pitch_embedding: LinearLayer,
    pub fnet_conv1: LinearLayer,
    pub fnet_conv2: LinearLayer,
    pub fnet_tconv: LinearLayer,
    pub fnet_gru_input: LinearLayer,
    pub fnet_gru_recurrent: LinearLayer,
    pub cf1_kernel: LinearLayer,
    pub cf1_gain: LinearLayer,
    pub cf1_global_gain: LinearLayer,
    pub cf2_kernel: LinearLayer,
    pub cf2_gain: LinearLayer,
    pub cf2_global_gain: LinearLayer,
    pub af1_kernel: LinearLayer,
    pub af1_gain: LinearLayer,
    pub tdshape1_alpha1_f: LinearLayer,
    pub tdshape1_alpha1_t: LinearLayer,
    pub tdshape1_alpha2: LinearLayer,
    pub tdshape2_alpha1_f: LinearLayer,
    pub tdshape2_alpha1_t: LinearLayer,
    pub tdshape2_alpha2: LinearLayer,
    pub tdshape3_alpha1_f: LinearLayer,
    pub tdshape3_alpha1_t: LinearLayer,
    pub tdshape3_alpha2: LinearLayer,
    pub af2_kernel: LinearLayer,
    pub af2_gain: LinearLayer,
    pub af3_kernel: LinearLayer,
    pub af3_gain: LinearLayer,
    pub af4_kernel: LinearLayer,
    pub af4_gain: LinearLayer,
    pub post_cf1: LinearLayer,
    pub post_cf2: LinearLayer,
    pub post_af1: LinearLayer,
    pub post_af2: LinearLayer,
    pub post_af3: LinearLayer,
}

/// NoLACE model (layers + overlap window).
///
/// Upstream C: dnn/osce_structs.h:NoLACE
#[derive(Clone, derive_more::Debug)]
pub struct NoLace {
    pub layers: NoLaceLayers,
    #[debug(skip)]
    pub window: Vec<f32>,
}

impl NoLace {
    /// Initialize NoLACE model from weight arrays.
    ///
    /// Upstream C: dnn/nolace_data.c:init_nolacelayers
    #[must_use]
    pub fn from_weights(arrays: &[WeightArray]) -> Option<Self> {
        let layers = NoLaceLayers {
            pitch_embedding: LinearLayer::from_weights(
                arrays,
                "nolace_pitch_embedding_bias",
                "",
                "",
                "nolace_pitch_embedding_weights_float",
                "",
                "",
                "",
                301,
                64,
            )?,
            fnet_conv1: LinearLayer::from_weights(
                arrays,
                "nolace_fnet_conv1_bias",
                "",
                "",
                "nolace_fnet_conv1_weights_float",
                "",
                "",
                "",
                173,
                96,
            )?,
            fnet_conv2: LinearLayer::from_weights(
                arrays,
                "nolace_fnet_conv2_bias",
                "nolace_fnet_conv2_subias",
                "nolace_fnet_conv2_weights_int8",
                "nolace_fnet_conv2_weights_float",
                "",
                "",
                "nolace_fnet_conv2_scale",
                768,
                160,
            )?,
            fnet_tconv: LinearLayer::from_weights(
                arrays,
                "nolace_fnet_tconv_bias",
                "nolace_fnet_tconv_subias",
                "nolace_fnet_tconv_weights_int8",
                "nolace_fnet_tconv_weights_float",
                "",
                "",
                "nolace_fnet_tconv_scale",
                160,
                640,
            )?,
            fnet_gru_input: LinearLayer::from_weights(
                arrays,
                "nolace_fnet_gru_input_bias",
                "nolace_fnet_gru_input_subias",
                "nolace_fnet_gru_input_weights_int8",
                "nolace_fnet_gru_input_weights_float",
                "",
                "",
                "nolace_fnet_gru_input_scale",
                160,
                480,
            )?,
            fnet_gru_recurrent: LinearLayer::from_weights(
                arrays,
                "nolace_fnet_gru_recurrent_bias",
                "nolace_fnet_gru_recurrent_subias",
                "nolace_fnet_gru_recurrent_weights_int8",
                "nolace_fnet_gru_recurrent_weights_float",
                "",
                "",
                "nolace_fnet_gru_recurrent_scale",
                160,
                480,
            )?,
            cf1_kernel: LinearLayer::from_weights(
                arrays,
                "nolace_cf1_kernel_bias",
                "nolace_cf1_kernel_subias",
                "nolace_cf1_kernel_weights_int8",
                "nolace_cf1_kernel_weights_float",
                "",
                "",
                "nolace_cf1_kernel_scale",
                160,
                16,
            )?,
            cf1_gain: LinearLayer::from_weights(
                arrays,
                "nolace_cf1_gain_bias",
                "",
                "",
                "nolace_cf1_gain_weights_float",
                "",
                "",
                "",
                160,
                1,
            )?,
            cf1_global_gain: LinearLayer::from_weights(
                arrays,
                "nolace_cf1_global_gain_bias",
                "",
                "",
                "nolace_cf1_global_gain_weights_float",
                "",
                "",
                "",
                160,
                1,
            )?,
            cf2_kernel: LinearLayer::from_weights(
                arrays,
                "nolace_cf2_kernel_bias",
                "nolace_cf2_kernel_subias",
                "nolace_cf2_kernel_weights_int8",
                "nolace_cf2_kernel_weights_float",
                "",
                "",
                "nolace_cf2_kernel_scale",
                160,
                16,
            )?,
            cf2_gain: LinearLayer::from_weights(
                arrays,
                "nolace_cf2_gain_bias",
                "",
                "",
                "nolace_cf2_gain_weights_float",
                "",
                "",
                "",
                160,
                1,
            )?,
            cf2_global_gain: LinearLayer::from_weights(
                arrays,
                "nolace_cf2_global_gain_bias",
                "",
                "",
                "nolace_cf2_global_gain_weights_float",
                "",
                "",
                "",
                160,
                1,
            )?,
            af1_kernel: LinearLayer::from_weights(
                arrays,
                "nolace_af1_kernel_bias",
                "nolace_af1_kernel_subias",
                "nolace_af1_kernel_weights_int8",
                "nolace_af1_kernel_weights_float",
                "",
                "",
                "nolace_af1_kernel_scale",
                160,
                32,
            )?,
            af1_gain: LinearLayer::from_weights(
                arrays,
                "nolace_af1_gain_bias",
                "",
                "",
                "nolace_af1_gain_weights_float",
                "",
                "",
                "",
                160,
                2,
            )?,
            tdshape1_alpha1_f: LinearLayer::from_weights(
                arrays,
                "nolace_tdshape1_alpha1_f_bias",
                "nolace_tdshape1_alpha1_f_subias",
                "nolace_tdshape1_alpha1_f_weights_int8",
                "nolace_tdshape1_alpha1_f_weights_float",
                "",
                "",
                "nolace_tdshape1_alpha1_f_scale",
                320,
                80,
            )?,
            tdshape1_alpha1_t: LinearLayer::from_weights(
                arrays,
                "nolace_tdshape1_alpha1_t_bias",
                "",
                "",
                "nolace_tdshape1_alpha1_t_weights_float",
                "",
                "",
                "",
                42,
                80,
            )?,
            tdshape1_alpha2: LinearLayer::from_weights(
                arrays,
                "nolace_tdshape1_alpha2_bias",
                "",
                "",
                "nolace_tdshape1_alpha2_weights_float",
                "",
                "",
                "",
                160,
                80,
            )?,
            tdshape2_alpha1_f: LinearLayer::from_weights(
                arrays,
                "nolace_tdshape2_alpha1_f_bias",
                "nolace_tdshape2_alpha1_f_subias",
                "nolace_tdshape2_alpha1_f_weights_int8",
                "nolace_tdshape2_alpha1_f_weights_float",
                "",
                "",
                "nolace_tdshape2_alpha1_f_scale",
                320,
                80,
            )?,
            tdshape2_alpha1_t: LinearLayer::from_weights(
                arrays,
                "nolace_tdshape2_alpha1_t_bias",
                "",
                "",
                "nolace_tdshape2_alpha1_t_weights_float",
                "",
                "",
                "",
                42,
                80,
            )?,
            tdshape2_alpha2: LinearLayer::from_weights(
                arrays,
                "nolace_tdshape2_alpha2_bias",
                "",
                "",
                "nolace_tdshape2_alpha2_weights_float",
                "",
                "",
                "",
                160,
                80,
            )?,
            tdshape3_alpha1_f: LinearLayer::from_weights(
                arrays,
                "nolace_tdshape3_alpha1_f_bias",
                "nolace_tdshape3_alpha1_f_subias",
                "nolace_tdshape3_alpha1_f_weights_int8",
                "nolace_tdshape3_alpha1_f_weights_float",
                "",
                "",
                "nolace_tdshape3_alpha1_f_scale",
                320,
                80,
            )?,
            tdshape3_alpha1_t: LinearLayer::from_weights(
                arrays,
                "nolace_tdshape3_alpha1_t_bias",
                "",
                "",
                "nolace_tdshape3_alpha1_t_weights_float",
                "",
                "",
                "",
                42,
                80,
            )?,
            tdshape3_alpha2: LinearLayer::from_weights(
                arrays,
                "nolace_tdshape3_alpha2_bias",
                "",
                "",
                "nolace_tdshape3_alpha2_weights_float",
                "",
                "",
                "",
                160,
                80,
            )?,
            af2_kernel: LinearLayer::from_weights(
                arrays,
                "nolace_af2_kernel_bias",
                "nolace_af2_kernel_subias",
                "nolace_af2_kernel_weights_int8",
                "nolace_af2_kernel_weights_float",
                "",
                "",
                "nolace_af2_kernel_scale",
                160,
                64,
            )?,
            af2_gain: LinearLayer::from_weights(
                arrays,
                "nolace_af2_gain_bias",
                "",
                "",
                "nolace_af2_gain_weights_float",
                "",
                "",
                "",
                160,
                2,
            )?,
            af3_kernel: LinearLayer::from_weights(
                arrays,
                "nolace_af3_kernel_bias",
                "nolace_af3_kernel_subias",
                "nolace_af3_kernel_weights_int8",
                "nolace_af3_kernel_weights_float",
                "",
                "",
                "nolace_af3_kernel_scale",
                160,
                64,
            )?,
            af3_gain: LinearLayer::from_weights(
                arrays,
                "nolace_af3_gain_bias",
                "",
                "",
                "nolace_af3_gain_weights_float",
                "",
                "",
                "",
                160,
                2,
            )?,
            af4_kernel: LinearLayer::from_weights(
                arrays,
                "nolace_af4_kernel_bias",
                "nolace_af4_kernel_subias",
                "nolace_af4_kernel_weights_int8",
                "nolace_af4_kernel_weights_float",
                "",
                "",
                "nolace_af4_kernel_scale",
                160,
                32,
            )?,
            af4_gain: LinearLayer::from_weights(
                arrays,
                "nolace_af4_gain_bias",
                "",
                "",
                "nolace_af4_gain_weights_float",
                "",
                "",
                "",
                160,
                1,
            )?,
            post_cf1: LinearLayer::from_weights(
                arrays,
                "nolace_post_cf1_bias",
                "nolace_post_cf1_subias",
                "nolace_post_cf1_weights_int8",
                "nolace_post_cf1_weights_float",
                "",
                "",
                "nolace_post_cf1_scale",
                320,
                160,
            )?,
            post_cf2: LinearLayer::from_weights(
                arrays,
                "nolace_post_cf2_bias",
                "nolace_post_cf2_subias",
                "nolace_post_cf2_weights_int8",
                "nolace_post_cf2_weights_float",
                "",
                "",
                "nolace_post_cf2_scale",
                320,
                160,
            )?,
            post_af1: LinearLayer::from_weights(
                arrays,
                "nolace_post_af1_bias",
                "nolace_post_af1_subias",
                "nolace_post_af1_weights_int8",
                "nolace_post_af1_weights_float",
                "",
                "",
                "nolace_post_af1_scale",
                320,
                160,
            )?,
            post_af2: LinearLayer::from_weights(
                arrays,
                "nolace_post_af2_bias",
                "nolace_post_af2_subias",
                "nolace_post_af2_weights_int8",
                "nolace_post_af2_weights_float",
                "",
                "",
                "nolace_post_af2_scale",
                320,
                160,
            )?,
            post_af3: LinearLayer::from_weights(
                arrays,
                "nolace_post_af3_bias",
                "nolace_post_af3_subias",
                "nolace_post_af3_weights_int8",
                "nolace_post_af3_weights_float",
                "",
                "",
                "nolace_post_af3_scale",
                320,
                160,
            )?,
        };
        let mut window = vec![0.0f32; NOLACE_OVERLAP_SIZE];
        compute_overlap_window(&mut window, NOLACE_OVERLAP_SIZE);
        Some(Self { layers, window })
    }

    /// Returns the shared built-in NoLACE model.
    ///
    /// Upstream C: dnn/osce.c:osce_load_models
    #[cfg(feature = "builtin-weights")]
    pub(crate) fn builtin() -> Option<Arc<Self>> {
        static MODEL: OnceLock<Option<Arc<NoLace>>> = OnceLock::new();
        shared_builtin(&MODEL, nolacelayers_arrays, Self::from_weights)
    }
}

/// NoLACE runtime state.
///
/// Upstream C: dnn/osce_structs.h:NoLACEState
#[derive(Clone, derive_more::Debug)]
pub(crate) struct NoLaceState {
    #[debug(skip)]
    pub feature_net_conv2_state: [f32; 384],
    #[debug(skip)]
    pub feature_net_gru_state: [f32; NOLACE_COND_DIM],
    #[debug(skip)]
    pub post_cf1_state: [f32; NOLACE_COND_DIM],
    #[debug(skip)]
    pub post_cf2_state: [f32; NOLACE_COND_DIM],
    #[debug(skip)]
    pub post_af1_state: [f32; NOLACE_COND_DIM],
    #[debug(skip)]
    pub post_af2_state: [f32; NOLACE_COND_DIM],
    #[debug(skip)]
    pub post_af3_state: [f32; NOLACE_COND_DIM],
    pub cf1_state: AdaCombState,
    pub cf2_state: AdaCombState,
    pub af1_state: AdaConvState,
    pub af2_state: AdaConvState,
    pub af3_state: AdaConvState,
    pub af4_state: AdaConvState,
    pub tdshape1_state: AdaShapeState,
    pub tdshape2_state: AdaShapeState,
    pub tdshape3_state: AdaShapeState,
    pub preemph_mem: f32,
    pub deemph_mem: f32,
}

impl NoLaceState {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub(crate) const ZERO: Self = Self {
        feature_net_conv2_state: [0.0; 384], // NOLACE_FNET_CONV2_STATE_SIZE
        feature_net_gru_state: [0.0; NOLACE_COND_DIM],
        post_cf1_state: [0.0; NOLACE_COND_DIM],
        post_cf2_state: [0.0; NOLACE_COND_DIM],
        post_af1_state: [0.0; NOLACE_COND_DIM],
        post_af2_state: [0.0; NOLACE_COND_DIM],
        post_af3_state: [0.0; NOLACE_COND_DIM],
        cf1_state: AdaCombState::ZERO,
        cf2_state: AdaCombState::ZERO,
        af1_state: AdaConvState::ZERO,
        af2_state: AdaConvState::ZERO,
        af3_state: AdaConvState::ZERO,
        af4_state: AdaConvState::ZERO,
        tdshape1_state: AdaShapeState::ZERO,
        tdshape2_state: AdaShapeState::ZERO,
        tdshape3_state: AdaShapeState::ZERO,
        preemph_mem: 0.0,
        deemph_mem: 0.0,
    };

    /// Run NoLACE feature network.
    ///
    /// Upstream C: dnn/osce.c:nolace_feature_net
    fn run_feature_net(
        &mut self,
        nolace: &NoLace,
        output: &mut [f32],
        features: &[f32],
        numbits: &[f32],
        periods: &[i32],
        scratch: &mut [f32],
        arch: Arch,
    ) {
        let (input_buffer, output_buffer) =
            scratch[..8 * NOLACE_FNET_MAX_DIM].split_at_mut(4 * NOLACE_FNET_MAX_DIM);
        input_buffer.fill(0.0);
        output_buffer.fill(0.0);
        let mut numbits_embedded = [0.0f32; 2 * NOLACE_NUMBITS_EMBEDDING_DIM];

        // C: log(RANGE_LOW), log(RANGE_HIGH) — log() on integer constants, double precision
        let range_low_ln = f64::from(NOLACE_NUMBITS_RANGE_LOW).ln() as f32;
        let range_high_ln = f64::from(NOLACE_NUMBITS_RANGE_HIGH).ln() as f32;
        compute_numbits_embedding(
            &mut numbits_embedded[..NOLACE_NUMBITS_EMBEDDING_DIM],
            numbits[0],
            &NOLACE_NUMBITS_SCALES,
            range_low_ln,
            range_high_ln,
            true,
        );
        compute_numbits_embedding(
            &mut numbits_embedded[NOLACE_NUMBITS_EMBEDDING_DIM..],
            numbits[1],
            &NOLACE_NUMBITS_SCALES,
            range_low_ln,
            range_high_ln,
            true,
        );

        let input_size =
            NOLACE_NUM_FEATURES + NOLACE_PITCH_EMBEDDING_DIM + 2 * NOLACE_NUMBITS_EMBEDDING_DIM;
        for sf in 0..4 {
            input_buffer[..NOLACE_NUM_FEATURES].copy_from_slice(
                &features[sf * NOLACE_NUM_FEATURES..(sf + 1) * NOLACE_NUM_FEATURES],
            );
            let pitch_idx = periods[sf] as usize;
            let embed_start = pitch_idx * NOLACE_PITCH_EMBEDDING_DIM;
            let embed_end = embed_start + NOLACE_PITCH_EMBEDDING_DIM;
            if embed_end <= nolace.layers.pitch_embedding.float_weights.len() {
                input_buffer[NOLACE_NUM_FEATURES..NOLACE_NUM_FEATURES + NOLACE_PITCH_EMBEDDING_DIM]
                    .copy_from_slice(
                        &nolace.layers.pitch_embedding.float_weights[embed_start..embed_end],
                    );
            }
            input_buffer[NOLACE_NUM_FEATURES + NOLACE_PITCH_EMBEDDING_DIM
                ..NOLACE_NUM_FEATURES
                    + NOLACE_PITCH_EMBEDDING_DIM
                    + 2 * NOLACE_NUMBITS_EMBEDDING_DIM]
                .copy_from_slice(&numbits_embedded);

            nolace.layers.fnet_conv1.compute_conv1d(
                &mut output_buffer
                    [sf * NOLACE_HIDDEN_FEATURE_DIM..(sf + 1) * NOLACE_HIDDEN_FEATURE_DIM],
                &mut [],
                &input_buffer[..input_size],
                input_size,
                ACTIVATION_TANH,
                arch,
            );
        }

        input_buffer[..4 * NOLACE_HIDDEN_FEATURE_DIM]
            .copy_from_slice(&output_buffer[..4 * NOLACE_HIDDEN_FEATURE_DIM]);
        nolace.layers.fnet_conv2.compute_conv1d(
            &mut *output_buffer,
            &mut self.feature_net_conv2_state,
            input_buffer,
            4 * NOLACE_HIDDEN_FEATURE_DIM,
            ACTIVATION_TANH,
            arch,
        );

        input_buffer[..4 * NOLACE_COND_DIM].copy_from_slice(&output_buffer[..4 * NOLACE_COND_DIM]);
        nolace.layers.fnet_tconv.compute_dense(
            &mut *output_buffer,
            input_buffer,
            ACTIVATION_TANH,
            arch,
        );

        input_buffer[..4 * NOLACE_COND_DIM].copy_from_slice(&output_buffer[..4 * NOLACE_COND_DIM]);
        for sf in 0..4 {
            compute_gru(
                &nolace.layers.fnet_gru_input,
                &nolace.layers.fnet_gru_recurrent,
                &mut self.feature_net_gru_state,
                &input_buffer[sf * NOLACE_COND_DIM..(sf + 1) * NOLACE_COND_DIM],
                arch,
            );
            output[sf * NOLACE_COND_DIM..(sf + 1) * NOLACE_COND_DIM]
                .copy_from_slice(&self.feature_net_gru_state);
        }
    }

    /// Process one 20ms NoLACE frame.
    ///
    /// Upstream C: dnn/osce.c:nolace_process_20ms_frame
    pub(crate) fn process_20ms_frame(
        &mut self,
        nolace: &NoLace,
        x_out: &mut [f32],
        x_in: &[f32],
        features: &[f32],
        numbits: &[f32],
        periods: &[i32],
        scratch: &mut [f32],
        arch: Arch,
    ) {
        let (feature_buffer, rest) = scratch.split_at_mut(4 * NOLACE_COND_DIM);
        let (feature_transform_buffer, rest) = rest.split_at_mut(4 * NOLACE_COND_DIM);
        let (x_buffer1, rest) = rest.split_at_mut(8 * NOLACE_FRAME_SIZE);
        let (x_buffer2, fnet_scratch) = rest.split_at_mut(8 * NOLACE_FRAME_SIZE);
        feature_buffer.fill(0.0);
        feature_transform_buffer.fill(0.0);
        x_buffer1.fill(0.0);
        x_buffer2.fill(0.0);

        // Pre-emphasis
        for i in 0..4 * NOLACE_FRAME_SIZE {
            x_buffer1[i] = x_in[i] - NOLACE_PREEMPH * self.preemph_mem;
            self.preemph_mem = x_in[i];
        }

        // Feature network
        self.run_feature_net(
            nolace,
            feature_buffer,
            features,
            numbits,
            periods,
            fnet_scratch,
            arch,
        );

        // 1st comb filtering + post conv
        for sf in 0..4 {
            let buf_start = sf * NOLACE_FRAME_SIZE;
            let mut x_buf = [0.0f32; NOLACE_FRAME_SIZE];
            x_buf.copy_from_slice(&x_buffer1[buf_start..buf_start + NOLACE_FRAME_SIZE]);
            self.cf1_state.process_frame(
                &mut x_buffer1[buf_start..],
                &x_buf,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                &nolace.layers.cf1_kernel,
                &nolace.layers.cf1_gain,
                &nolace.layers.cf1_global_gain,
                periods[sf],
                NOLACE_COND_DIM,
                NOLACE_FRAME_SIZE,
                NOLACE_OVERLAP_SIZE,
                NOLACE_CF1_KERNEL_SIZE,
                NOLACE_CF1_LEFT_PADDING,
                NOLACE_CF1_FILTER_GAIN_A,
                NOLACE_CF1_FILTER_GAIN_B,
                NOLACE_CF1_LOG_GAIN_LIMIT,
                &nolace.window,
                arch,
            );
            nolace.layers.post_cf1.compute_conv1d(
                &mut feature_transform_buffer[sf * NOLACE_COND_DIM..(sf + 1) * NOLACE_COND_DIM],
                &mut self.post_cf1_state,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                NOLACE_COND_DIM,
                ACTIVATION_TANH,
                arch,
            );
        }
        feature_buffer[..4 * NOLACE_COND_DIM]
            .copy_from_slice(&feature_transform_buffer[..4 * NOLACE_COND_DIM]);

        // 2nd comb filtering + post conv
        for sf in 0..4 {
            let buf_start = sf * NOLACE_FRAME_SIZE;
            let mut x_buf = [0.0f32; NOLACE_FRAME_SIZE];
            x_buf.copy_from_slice(&x_buffer1[buf_start..buf_start + NOLACE_FRAME_SIZE]);
            self.cf2_state.process_frame(
                &mut x_buffer1[buf_start..],
                &x_buf,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                &nolace.layers.cf2_kernel,
                &nolace.layers.cf2_gain,
                &nolace.layers.cf2_global_gain,
                periods[sf],
                NOLACE_COND_DIM,
                NOLACE_FRAME_SIZE,
                NOLACE_OVERLAP_SIZE,
                NOLACE_CF2_KERNEL_SIZE,
                NOLACE_CF2_LEFT_PADDING,
                NOLACE_CF2_FILTER_GAIN_A,
                NOLACE_CF2_FILTER_GAIN_B,
                NOLACE_CF2_LOG_GAIN_LIMIT,
                &nolace.window,
                arch,
            );
            nolace.layers.post_cf2.compute_conv1d(
                &mut feature_transform_buffer[sf * NOLACE_COND_DIM..(sf + 1) * NOLACE_COND_DIM],
                &mut self.post_cf2_state,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                NOLACE_COND_DIM,
                ACTIVATION_TANH,
                arch,
            );
        }
        feature_buffer[..4 * NOLACE_COND_DIM]
            .copy_from_slice(&feature_transform_buffer[..4 * NOLACE_COND_DIM]);

        // AF1 (1→2 channels) + post conv
        for sf in 0..4 {
            let in_start = sf * NOLACE_FRAME_SIZE;
            let out_start = sf * NOLACE_FRAME_SIZE * NOLACE_AF1_OUT_CHANNELS;
            let mut x_buf = [0.0f32; NOLACE_FRAME_SIZE];
            x_buf.copy_from_slice(&x_buffer1[in_start..in_start + NOLACE_FRAME_SIZE]);
            self.af1_state.process_frame(
                &mut x_buffer2[out_start..],
                &x_buf,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                &nolace.layers.af1_kernel,
                &nolace.layers.af1_gain,
                NOLACE_COND_DIM,
                NOLACE_FRAME_SIZE,
                NOLACE_OVERLAP_SIZE,
                NOLACE_AF1_IN_CHANNELS,
                NOLACE_AF1_OUT_CHANNELS,
                NOLACE_AF1_KERNEL_SIZE,
                NOLACE_AF1_LEFT_PADDING,
                NOLACE_AF1_FILTER_GAIN_A,
                NOLACE_AF1_FILTER_GAIN_B,
                NOLACE_AF1_SHAPE_GAIN,
                &nolace.window,
                arch,
            );
            nolace.layers.post_af1.compute_conv1d(
                &mut feature_transform_buffer[sf * NOLACE_COND_DIM..(sf + 1) * NOLACE_COND_DIM],
                &mut self.post_af1_state,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                NOLACE_COND_DIM,
                ACTIVATION_TANH,
                arch,
            );
        }
        feature_buffer[..4 * NOLACE_COND_DIM]
            .copy_from_slice(&feature_transform_buffer[..4 * NOLACE_COND_DIM]);

        // 1st shape-mix: TDShape1 on 2nd channel + AF2 (2→2)
        for sf in 0..4 {
            let ch2_start = sf * NOLACE_AF1_OUT_CHANNELS * NOLACE_FRAME_SIZE + NOLACE_FRAME_SIZE;
            let mut ch2_buf = [0.0f32; NOLACE_FRAME_SIZE];
            ch2_buf.copy_from_slice(&x_buffer2[ch2_start..ch2_start + NOLACE_FRAME_SIZE]);
            self.tdshape1_state.process_frame(
                &mut x_buffer2[ch2_start..],
                &ch2_buf,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                &nolace.layers.tdshape1_alpha1_f,
                &nolace.layers.tdshape1_alpha1_t,
                &nolace.layers.tdshape1_alpha2,
                NOLACE_TDSHAPE1_FEATURE_DIM,
                NOLACE_TDSHAPE1_FRAME_SIZE,
                NOLACE_TDSHAPE1_AVG_POOL_K,
                1,
                arch,
            );

            let in_start = sf * NOLACE_FRAME_SIZE * NOLACE_AF2_IN_CHANNELS;
            let out_start = sf * NOLACE_FRAME_SIZE * NOLACE_AF2_OUT_CHANNELS;
            let mut x_buf = [0.0f32; NOLACE_FRAME_SIZE * NOLACE_AF2_IN_CHANNELS];
            x_buf.copy_from_slice(
                &x_buffer2[in_start..in_start + NOLACE_FRAME_SIZE * NOLACE_AF2_IN_CHANNELS],
            );
            self.af2_state.process_frame(
                &mut x_buffer1[out_start..],
                &x_buf,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                &nolace.layers.af2_kernel,
                &nolace.layers.af2_gain,
                NOLACE_COND_DIM,
                NOLACE_FRAME_SIZE,
                NOLACE_OVERLAP_SIZE,
                NOLACE_AF2_IN_CHANNELS,
                NOLACE_AF2_OUT_CHANNELS,
                NOLACE_AF2_KERNEL_SIZE,
                NOLACE_AF2_LEFT_PADDING,
                NOLACE_AF2_FILTER_GAIN_A,
                NOLACE_AF2_FILTER_GAIN_B,
                NOLACE_AF2_SHAPE_GAIN,
                &nolace.window,
                arch,
            );
            nolace.layers.post_af2.compute_conv1d(
                &mut feature_transform_buffer[sf * NOLACE_COND_DIM..(sf + 1) * NOLACE_COND_DIM],
                &mut self.post_af2_state,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                NOLACE_COND_DIM,
                ACTIVATION_TANH,
                arch,
            );
        }
        feature_buffer[..4 * NOLACE_COND_DIM]
            .copy_from_slice(&feature_transform_buffer[..4 * NOLACE_COND_DIM]);

        // 2nd shape-mix: TDShape2 on 2nd channel + AF3 (2→2)
        for sf in 0..4 {
            let ch2_start = sf * NOLACE_AF2_OUT_CHANNELS * NOLACE_FRAME_SIZE + NOLACE_FRAME_SIZE;
            let mut ch2_buf = [0.0f32; NOLACE_FRAME_SIZE];
            ch2_buf.copy_from_slice(&x_buffer1[ch2_start..ch2_start + NOLACE_FRAME_SIZE]);
            self.tdshape2_state.process_frame(
                &mut x_buffer1[ch2_start..],
                &ch2_buf,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                &nolace.layers.tdshape2_alpha1_f,
                &nolace.layers.tdshape2_alpha1_t,
                &nolace.layers.tdshape2_alpha2,
                NOLACE_TDSHAPE2_FEATURE_DIM,
                NOLACE_TDSHAPE2_FRAME_SIZE,
                NOLACE_TDSHAPE2_AVG_POOL_K,
                1,
                arch,
            );

            let in_start = sf * NOLACE_FRAME_SIZE * NOLACE_AF3_IN_CHANNELS;
            let out_start = sf * NOLACE_FRAME_SIZE * NOLACE_AF3_OUT_CHANNELS;
            let mut x_buf = [0.0f32; NOLACE_FRAME_SIZE * NOLACE_AF3_IN_CHANNELS];
            x_buf.copy_from_slice(
                &x_buffer1[in_start..in_start + NOLACE_FRAME_SIZE * NOLACE_AF3_IN_CHANNELS],
            );
            self.af3_state.process_frame(
                &mut x_buffer2[out_start..],
                &x_buf,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                &nolace.layers.af3_kernel,
                &nolace.layers.af3_gain,
                NOLACE_COND_DIM,
                NOLACE_FRAME_SIZE,
                NOLACE_OVERLAP_SIZE,
                NOLACE_AF3_IN_CHANNELS,
                NOLACE_AF3_OUT_CHANNELS,
                NOLACE_AF3_KERNEL_SIZE,
                NOLACE_AF3_LEFT_PADDING,
                NOLACE_AF3_FILTER_GAIN_A,
                NOLACE_AF3_FILTER_GAIN_B,
                NOLACE_AF3_SHAPE_GAIN,
                &nolace.window,
                arch,
            );
            nolace.layers.post_af3.compute_conv1d(
                &mut feature_transform_buffer[sf * NOLACE_COND_DIM..(sf + 1) * NOLACE_COND_DIM],
                &mut self.post_af3_state,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                NOLACE_COND_DIM,
                ACTIVATION_TANH,
                arch,
            );
        }
        feature_buffer[..4 * NOLACE_COND_DIM]
            .copy_from_slice(&feature_transform_buffer[..4 * NOLACE_COND_DIM]);

        // 3rd shape-mix: TDShape3 on 2nd channel + AF4 (2→1)
        for sf in 0..4 {
            let ch2_start = sf * NOLACE_AF3_OUT_CHANNELS * NOLACE_FRAME_SIZE + NOLACE_FRAME_SIZE;
            let mut ch2_buf = [0.0f32; NOLACE_FRAME_SIZE];
            ch2_buf.copy_from_slice(&x_buffer2[ch2_start..ch2_start + NOLACE_FRAME_SIZE]);
            self.tdshape3_state.process_frame(
                &mut x_buffer2[ch2_start..],
                &ch2_buf,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                &nolace.layers.tdshape3_alpha1_f,
                &nolace.layers.tdshape3_alpha1_t,
                &nolace.layers.tdshape3_alpha2,
                NOLACE_TDSHAPE3_FEATURE_DIM,
                NOLACE_TDSHAPE3_FRAME_SIZE,
                NOLACE_TDSHAPE3_AVG_POOL_K,
                1,
                arch,
            );

            let in_start = sf * NOLACE_FRAME_SIZE * NOLACE_AF4_IN_CHANNELS;
            let out_start = sf * NOLACE_FRAME_SIZE * NOLACE_AF4_OUT_CHANNELS;
            let mut x_buf = [0.0f32; NOLACE_FRAME_SIZE * NOLACE_AF4_IN_CHANNELS];
            x_buf.copy_from_slice(
                &x_buffer2[in_start..in_start + NOLACE_FRAME_SIZE * NOLACE_AF4_IN_CHANNELS],
            );
            self.af4_state.process_frame(
                &mut x_buffer1[out_start..],
                &x_buf,
                &feature_buffer[sf * NOLACE_COND_DIM..],
                &nolace.layers.af4_kernel,
                &nolace.layers.af4_gain,
                NOLACE_COND_DIM,
                NOLACE_FRAME_SIZE,
                NOLACE_OVERLAP_SIZE,
                NOLACE_AF4_IN_CHANNELS,
                NOLACE_AF4_OUT_CHANNELS,
                NOLACE_AF4_KERNEL_SIZE,
                NOLACE_AF4_LEFT_PADDING,
                NOLACE_AF4_FILTER_GAIN_A,
                NOLACE_AF4_FILTER_GAIN_B,
                NOLACE_AF4_SHAPE_GAIN,
                &nolace.window,
                arch,
            );
        }

        // De-emphasis
        for i in 0..4 * NOLACE_FRAME_SIZE {
            x_out[i] = x_buffer1[i] + NOLACE_PREEMPH * self.deemph_mem;
            self.deemph_mem = x_out[i];
        }
    }
}

impl Default for NoLaceState {
    fn default() -> Self {
        Self::ZERO
    }
}
