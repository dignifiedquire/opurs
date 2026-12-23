//! LACE, the smaller of the two speech enhancement models.
//!
//! Upstream C: `dnn/osce.c`, `dnn/osce_structs.h`, `dnn/lace_data.h`

use std::hint;
#[cfg(feature = "builtin-weights")]
use std::sync::{Arc, OnceLock};

#[cfg(feature = "builtin-weights")]
use crate::dnn::{osce_lace_data::lacelayers_arrays, weights::shared_builtin};
use crate::{
    arch::Arch,
    dnn::{
        adaptive_filter::{AdaCombState, AdaConvState, compute_overlap_window},
        layers::{ACTIVATION_TANH, LinearLayer, compute_gru},
        weights::WeightArray,
    },
};

// ========== LACE Constants (lace_data.h) ==========

pub(crate) const LACE_PREEMPH: f32 = 0.85;
pub const LACE_FRAME_SIZE: usize = 80;
pub const LACE_OVERLAP_SIZE: usize = 40;
pub(crate) const LACE_NUM_FEATURES: usize = 93;
pub(crate) const LACE_PITCH_EMBEDDING_DIM: usize = 64;
pub(crate) const LACE_NUMBITS_RANGE_LOW: f32 = 50.0;
pub(crate) const LACE_NUMBITS_RANGE_HIGH: f32 = 650.0;
pub(crate) const LACE_NUMBITS_EMBEDDING_DIM: usize = 8;
pub const LACE_COND_DIM: usize = 128;
pub(crate) const LACE_HIDDEN_FEATURE_DIM: usize = 96;
pub(crate) const LACE_NUMBITS_SCALES: [f32; 8] = [
    1.0983514785766602,
    2.0509142875671387,
    3.5729939937591553,
    4.478035926818848,
    5.926519393920898,
    7.152282238006592,
    8.277412414550781,
    8.926830291748047,
];

pub const LACE_CF1_FILTER_GAIN_A: f32 = 0.690776;
pub const LACE_CF1_FILTER_GAIN_B: f32 = 0.0;
pub const LACE_CF1_LOG_GAIN_LIMIT: f32 = 1.151293;
pub const LACE_CF1_KERNEL_SIZE: usize = 16;
pub const LACE_CF1_LEFT_PADDING: usize = 8;

pub(crate) const LACE_CF2_FILTER_GAIN_A: f32 = 0.690776;
pub(crate) const LACE_CF2_FILTER_GAIN_B: f32 = 0.0;
pub(crate) const LACE_CF2_LOG_GAIN_LIMIT: f32 = 1.151293;
pub(crate) const LACE_CF2_KERNEL_SIZE: usize = 16;
pub(crate) const LACE_CF2_LEFT_PADDING: usize = 8;

pub const LACE_AF1_FILTER_GAIN_A: f32 = 1.381551;
pub const LACE_AF1_FILTER_GAIN_B: f32 = 0.0;
pub const LACE_AF1_SHAPE_GAIN: f32 = 1.0;
pub const LACE_AF1_KERNEL_SIZE: usize = 16;
pub const LACE_AF1_LEFT_PADDING: usize = 15;
pub const LACE_AF1_IN_CHANNELS: usize = 1;
pub const LACE_AF1_OUT_CHANNELS: usize = 1;

/// The widest layer of the LACE feature network.
const LACE_FNET_MAX_DIM: usize = if LACE_COND_DIM > LACE_HIDDEN_FEATURE_DIM {
    LACE_COND_DIM
} else {
    LACE_HIDDEN_FEATURE_DIM
};
/// Floats in the scratch of [`LaceState::process_20ms_frame`].
pub(super) const LACE_SCRATCH_SIZE: usize =
    4 * LACE_COND_DIM + 4 * LACE_FRAME_SIZE + 8 * LACE_FNET_MAX_DIM;

/// LACE model layers.
///
/// Upstream C: dnn/lace_data.h:LACELayers
#[derive(Clone, Debug)]
pub struct LaceLayers {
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
}

/// LACE model (layers + overlap window).
///
/// Upstream C: dnn/osce_structs.h:LACE
#[derive(Clone, derive_more::Debug)]
pub struct Lace {
    pub layers: LaceLayers,
    #[debug(skip)]
    pub window: Vec<f32>,
}

impl Lace {
    /// Initialize LACE model from weight arrays.
    ///
    /// Upstream C: dnn/lace_data.c:init_lacelayers
    #[must_use]
    pub fn from_weights(arrays: &[WeightArray]) -> Option<Self> {
        let layers = LaceLayers {
            pitch_embedding: LinearLayer::from_weights(
                arrays,
                "lace_pitch_embedding_bias",
                "",
                "",
                "lace_pitch_embedding_weights_float",
                "",
                "",
                "",
                301,
                64,
            )?,
            fnet_conv1: LinearLayer::from_weights(
                arrays,
                "lace_fnet_conv1_bias",
                "",
                "",
                "lace_fnet_conv1_weights_float",
                "",
                "",
                "",
                173,
                96,
            )?,
            fnet_conv2: LinearLayer::from_weights(
                arrays,
                "lace_fnet_conv2_bias",
                "lace_fnet_conv2_subias",
                "lace_fnet_conv2_weights_int8",
                "lace_fnet_conv2_weights_float",
                "",
                "",
                "lace_fnet_conv2_scale",
                768,
                128,
            )?,
            fnet_tconv: LinearLayer::from_weights(
                arrays,
                "lace_fnet_tconv_bias",
                "lace_fnet_tconv_subias",
                "lace_fnet_tconv_weights_int8",
                "lace_fnet_tconv_weights_float",
                "",
                "",
                "lace_fnet_tconv_scale",
                128,
                512,
            )?,
            fnet_gru_input: LinearLayer::from_weights(
                arrays,
                "lace_fnet_gru_input_bias",
                "lace_fnet_gru_input_subias",
                "lace_fnet_gru_input_weights_int8",
                "lace_fnet_gru_input_weights_float",
                "",
                "",
                "lace_fnet_gru_input_scale",
                128,
                384,
            )?,
            fnet_gru_recurrent: LinearLayer::from_weights(
                arrays,
                "lace_fnet_gru_recurrent_bias",
                "lace_fnet_gru_recurrent_subias",
                "lace_fnet_gru_recurrent_weights_int8",
                "lace_fnet_gru_recurrent_weights_float",
                "",
                "",
                "lace_fnet_gru_recurrent_scale",
                128,
                384,
            )?,
            cf1_kernel: LinearLayer::from_weights(
                arrays,
                "lace_cf1_kernel_bias",
                "lace_cf1_kernel_subias",
                "lace_cf1_kernel_weights_int8",
                "lace_cf1_kernel_weights_float",
                "",
                "",
                "lace_cf1_kernel_scale",
                128,
                16,
            )?,
            cf1_gain: LinearLayer::from_weights(
                arrays,
                "lace_cf1_gain_bias",
                "",
                "",
                "lace_cf1_gain_weights_float",
                "",
                "",
                "",
                128,
                1,
            )?,
            cf1_global_gain: LinearLayer::from_weights(
                arrays,
                "lace_cf1_global_gain_bias",
                "",
                "",
                "lace_cf1_global_gain_weights_float",
                "",
                "",
                "",
                128,
                1,
            )?,
            cf2_kernel: LinearLayer::from_weights(
                arrays,
                "lace_cf2_kernel_bias",
                "lace_cf2_kernel_subias",
                "lace_cf2_kernel_weights_int8",
                "lace_cf2_kernel_weights_float",
                "",
                "",
                "lace_cf2_kernel_scale",
                128,
                16,
            )?,
            cf2_gain: LinearLayer::from_weights(
                arrays,
                "lace_cf2_gain_bias",
                "",
                "",
                "lace_cf2_gain_weights_float",
                "",
                "",
                "",
                128,
                1,
            )?,
            cf2_global_gain: LinearLayer::from_weights(
                arrays,
                "lace_cf2_global_gain_bias",
                "",
                "",
                "lace_cf2_global_gain_weights_float",
                "",
                "",
                "",
                128,
                1,
            )?,
            af1_kernel: LinearLayer::from_weights(
                arrays,
                "lace_af1_kernel_bias",
                "lace_af1_kernel_subias",
                "lace_af1_kernel_weights_int8",
                "lace_af1_kernel_weights_float",
                "",
                "",
                "lace_af1_kernel_scale",
                128,
                16,
            )?,
            af1_gain: LinearLayer::from_weights(
                arrays,
                "lace_af1_gain_bias",
                "",
                "",
                "lace_af1_gain_weights_float",
                "",
                "",
                "",
                128,
                1,
            )?,
        };
        let mut window = vec![0.0f32; LACE_OVERLAP_SIZE];
        compute_overlap_window(&mut window, LACE_OVERLAP_SIZE);
        Some(Self { layers, window })
    }

    /// Returns the shared built-in LACE model.
    ///
    /// Upstream C: dnn/osce.c:osce_load_models
    #[cfg(feature = "builtin-weights")]
    pub(crate) fn builtin() -> Option<Arc<Self>> {
        static MODEL: OnceLock<Option<Arc<Lace>>> = OnceLock::new();
        shared_builtin(&MODEL, lacelayers_arrays, Self::from_weights)
    }
}

/// LACE runtime state.
///
/// Upstream C: dnn/osce_structs.h:LACEState
#[derive(Clone, derive_more::Debug)]
pub(crate) struct LaceState {
    #[debug(skip)]
    pub feature_net_conv2_state: [f32; 384],
    #[debug(skip)]
    pub feature_net_gru_state: [f32; LACE_COND_DIM],
    pub cf1_state: AdaCombState,
    pub cf2_state: AdaCombState,
    pub af1_state: AdaConvState,
    pub preemph_mem: f32,
    pub deemph_mem: f32,
}

impl LaceState {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub(crate) const ZERO: Self = Self {
        feature_net_conv2_state: [0.0; 384], // LACE_FNET_CONV2_STATE_SIZE
        feature_net_gru_state: [0.0; LACE_COND_DIM],
        cf1_state: AdaCombState::ZERO,
        cf2_state: AdaCombState::ZERO,
        af1_state: AdaConvState::ZERO,
        preemph_mem: 0.0,
        deemph_mem: 0.0,
    };

    /// Run LACE feature network.
    ///
    /// Upstream C: dnn/osce.c:lace_feature_net
    pub(crate) fn run_feature_net(
        &mut self,
        lace: &Lace,
        output: &mut [f32],
        features: &[f32],
        numbits: &[f32],
        periods: &[i32],
        scratch: &mut [f32],
        arch: Arch,
    ) {
        let (input_buffer, output_buffer) =
            scratch[..8 * LACE_FNET_MAX_DIM].split_at_mut(4 * LACE_FNET_MAX_DIM);
        input_buffer.fill(0.0);
        output_buffer.fill(0.0);
        let mut numbits_embedded = [0.0f32; 2 * LACE_NUMBITS_EMBEDDING_DIM];

        // C: log(RANGE_LOW), log(RANGE_HIGH) — log() on integer constants, double precision
        let range_low_ln = f64::from(LACE_NUMBITS_RANGE_LOW).ln() as f32;
        let range_high_ln = f64::from(LACE_NUMBITS_RANGE_HIGH).ln() as f32;
        compute_numbits_embedding(
            &mut numbits_embedded[..LACE_NUMBITS_EMBEDDING_DIM],
            numbits[0],
            &LACE_NUMBITS_SCALES,
            range_low_ln,
            range_high_ln,
            true,
        );
        compute_numbits_embedding(
            &mut numbits_embedded[LACE_NUMBITS_EMBEDDING_DIM..],
            numbits[1],
            &LACE_NUMBITS_SCALES,
            range_low_ln,
            range_high_ln,
            true,
        );

        // Per-subframe conv1
        let input_size =
            LACE_NUM_FEATURES + LACE_PITCH_EMBEDDING_DIM + 2 * LACE_NUMBITS_EMBEDDING_DIM;
        for sf in 0..4 {
            input_buffer[..LACE_NUM_FEATURES]
                .copy_from_slice(&features[sf * LACE_NUM_FEATURES..(sf + 1) * LACE_NUM_FEATURES]);
            // Pitch embedding lookup
            let pitch_idx = periods[sf] as usize;
            let embed_start = pitch_idx * LACE_PITCH_EMBEDDING_DIM;
            let embed_end = embed_start + LACE_PITCH_EMBEDDING_DIM;
            if embed_end <= lace.layers.pitch_embedding.float_weights.len() {
                input_buffer[LACE_NUM_FEATURES..LACE_NUM_FEATURES + LACE_PITCH_EMBEDDING_DIM]
                    .copy_from_slice(
                        &lace.layers.pitch_embedding.float_weights[embed_start..embed_end],
                    );
            }
            input_buffer[LACE_NUM_FEATURES + LACE_PITCH_EMBEDDING_DIM
                ..LACE_NUM_FEATURES + LACE_PITCH_EMBEDDING_DIM + 2 * LACE_NUMBITS_EMBEDDING_DIM]
                .copy_from_slice(&numbits_embedded);

            lace.layers.fnet_conv1.compute_conv1d(
                &mut output_buffer
                    [sf * LACE_HIDDEN_FEATURE_DIM..(sf + 1) * LACE_HIDDEN_FEATURE_DIM],
                &mut [], // NULL mem (no temporal state for conv1)
                &input_buffer[..input_size],
                input_size,
                ACTIVATION_TANH,
                arch,
            );
        }

        // Subframe accumulation conv2
        input_buffer[..4 * LACE_HIDDEN_FEATURE_DIM]
            .copy_from_slice(&output_buffer[..4 * LACE_HIDDEN_FEATURE_DIM]);
        lace.layers.fnet_conv2.compute_conv1d(
            &mut *output_buffer,
            &mut self.feature_net_conv2_state,
            input_buffer,
            4 * LACE_HIDDEN_FEATURE_DIM,
            ACTIVATION_TANH,
            arch,
        );

        // Tconv upsampling (dense)
        input_buffer[..4 * LACE_COND_DIM].copy_from_slice(&output_buffer[..4 * LACE_COND_DIM]);
        lace.layers.fnet_tconv.compute_dense(
            &mut *output_buffer,
            input_buffer,
            ACTIVATION_TANH,
            arch,
        );

        // GRU per subframe
        input_buffer[..4 * LACE_COND_DIM].copy_from_slice(&output_buffer[..4 * LACE_COND_DIM]);
        for sf in 0..4 {
            compute_gru(
                &lace.layers.fnet_gru_input,
                &lace.layers.fnet_gru_recurrent,
                &mut self.feature_net_gru_state,
                &input_buffer[sf * LACE_COND_DIM..(sf + 1) * LACE_COND_DIM],
                arch,
            );
            output[sf * LACE_COND_DIM..(sf + 1) * LACE_COND_DIM]
                .copy_from_slice(&self.feature_net_gru_state);
        }
    }

    /// Process one 20ms LACE frame.
    ///
    /// Upstream C: dnn/osce.c:lace_process_20ms_frame
    pub(crate) fn process_20ms_frame(
        &mut self,
        lace: &Lace,
        x_out: &mut [f32],
        x_in: &[f32],
        features: &[f32],
        numbits: &[f32],
        periods: &[i32],
        scratch: &mut [f32],
        arch: Arch,
    ) {
        let (feature_buffer, rest) = scratch.split_at_mut(4 * LACE_COND_DIM);
        let (output_buffer, fnet_scratch) = rest.split_at_mut(4 * LACE_FRAME_SIZE);
        feature_buffer.fill(0.0);
        output_buffer.fill(0.0);

        // Pre-emphasis
        for i in 0..4 * LACE_FRAME_SIZE {
            output_buffer[i] = x_in[i] - LACE_PREEMPH * self.preemph_mem;
            self.preemph_mem = x_in[i];
        }

        // Feature network
        self.run_feature_net(
            lace,
            feature_buffer,
            features,
            numbits,
            periods,
            fnet_scratch,
            arch,
        );

        // 1st comb filtering
        for sf in 0..4 {
            let buf_start = sf * LACE_FRAME_SIZE;
            let mut x_buf = [0.0f32; LACE_FRAME_SIZE];
            x_buf.copy_from_slice(&output_buffer[buf_start..buf_start + LACE_FRAME_SIZE]);
            self.cf1_state.process_frame(
                &mut output_buffer[buf_start..],
                &x_buf,
                &feature_buffer[sf * LACE_COND_DIM..],
                &lace.layers.cf1_kernel,
                &lace.layers.cf1_gain,
                &lace.layers.cf1_global_gain,
                periods[sf],
                LACE_COND_DIM,
                LACE_FRAME_SIZE,
                LACE_OVERLAP_SIZE,
                LACE_CF1_KERNEL_SIZE,
                LACE_CF1_LEFT_PADDING,
                LACE_CF1_FILTER_GAIN_A,
                LACE_CF1_FILTER_GAIN_B,
                LACE_CF1_LOG_GAIN_LIMIT,
                &lace.window,
                arch,
            );
        }

        // 2nd comb filtering
        for sf in 0..4 {
            let buf_start = sf * LACE_FRAME_SIZE;
            let mut x_buf = [0.0f32; LACE_FRAME_SIZE];
            x_buf.copy_from_slice(&output_buffer[buf_start..buf_start + LACE_FRAME_SIZE]);
            self.cf2_state.process_frame(
                &mut output_buffer[buf_start..],
                &x_buf,
                &feature_buffer[sf * LACE_COND_DIM..],
                &lace.layers.cf2_kernel,
                &lace.layers.cf2_gain,
                &lace.layers.cf2_global_gain,
                periods[sf],
                LACE_COND_DIM,
                LACE_FRAME_SIZE,
                LACE_OVERLAP_SIZE,
                LACE_CF2_KERNEL_SIZE,
                LACE_CF2_LEFT_PADDING,
                LACE_CF2_FILTER_GAIN_A,
                LACE_CF2_FILTER_GAIN_B,
                LACE_CF2_LOG_GAIN_LIMIT,
                &lace.window,
                arch,
            );
        }

        // Adaptive filtering
        for sf in 0..4 {
            let buf_start = sf * LACE_FRAME_SIZE;
            let mut x_buf = [0.0f32; LACE_FRAME_SIZE];
            x_buf.copy_from_slice(&output_buffer[buf_start..buf_start + LACE_FRAME_SIZE]);
            self.af1_state.process_frame(
                &mut output_buffer[buf_start..],
                &x_buf,
                &feature_buffer[sf * LACE_COND_DIM..],
                &lace.layers.af1_kernel,
                &lace.layers.af1_gain,
                LACE_COND_DIM,
                LACE_FRAME_SIZE,
                LACE_OVERLAP_SIZE,
                LACE_AF1_IN_CHANNELS,
                LACE_AF1_OUT_CHANNELS,
                LACE_AF1_KERNEL_SIZE,
                LACE_AF1_LEFT_PADDING,
                LACE_AF1_FILTER_GAIN_A,
                LACE_AF1_FILTER_GAIN_B,
                LACE_AF1_SHAPE_GAIN,
                &lace.window,
                arch,
            );
        }

        // De-emphasis
        for i in 0..4 * LACE_FRAME_SIZE {
            x_out[i] = output_buffer[i] + LACE_PREEMPH * self.deemph_mem;
            self.deemph_mem = x_out[i];
        }
    }
}

impl Default for LaceState {
    fn default() -> Self {
        Self::ZERO
    }
}

// ========== LACE Processing ==========

/// Compute numbits embedding (sinusoidal positional encoding).
///
/// Upstream C: dnn/osce.c:compute_lace_numbits_embedding
pub(super) fn compute_numbits_embedding(
    emb: &mut [f32],
    numbits: f32,
    scales: &[f32; 8],
    min_val: f32,
    max_val: f32,
    logscale: bool,
) {
    // C: log() and sin() are double precision
    let nb = if logscale {
        f64::from(numbits).ln() as f32
    } else {
        numbits
    };
    // Upstream C uses a buggy CLIP macro:
    //   #define CLIP(a, min, max) (((a) < (min) ? (min) : (a)) > (max) ? (max) : (a))
    // When a < min, this expands to: (min > max ? max : a) = a (not min).
    // So the lower bound is never enforced. We must replicate this behavior.
    let clipped = if (if nb < min_val { min_val } else { nb }) > max_val {
        max_val
    } else {
        nb
    };
    let x = clipped - (max_val + min_val) / 2.0;
    for i in 0..8 {
        // black_box prevents LLVM auto-vectorization of sin() (see adaptive_filter::compute_overlap_window).
        let val = f64::from(x * scales[i] - 0.5);
        emb[i] = hint::black_box(val).sin() as f32;
    }
}
