//! RDOVAE encoder: encodes feature frames into latent vectors.
// Upstream C: `dnn/dred_rdovae_enc.c`, `dnn/dred_rdovae_enc.h`, `dnn/dred_rdovae_enc_data.h`

#[cfg(feature = "builtin-weights")]
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
#[cfg(feature = "builtin-weights")]
use std::sync::OnceLock;

use super::config::*;
#[cfg(feature = "builtin-weights")]
use crate::dnn::{dred::rdovae_enc_data::rdovaeenc_arrays, weights::shared_builtin};
use crate::{
    arch::Arch,
    dnn::{layers::*, weights::WeightArray},
};

// --- Layer size constants from dred_rdovae_enc_data.h ---

const ENC_DENSE1_OUT_SIZE: usize = 64;
const GDENSE2_OUT_SIZE: usize = 56;
const GDENSE1_OUT_SIZE: usize = 128;
const ENC_CONV_DENSE1_OUT_SIZE: usize = 64;
const ENC_CONV_DENSE2_OUT_SIZE: usize = 64;
const ENC_CONV_DENSE3_OUT_SIZE: usize = 64;
const ENC_CONV_DENSE4_OUT_SIZE: usize = 64;
const ENC_CONV_DENSE5_OUT_SIZE: usize = 64;

const ENC_GRU1_OUT_SIZE: usize = 32;
const ENC_GRU1_STATE_SIZE: usize = 32;
const ENC_GRU2_OUT_SIZE: usize = 32;
const ENC_GRU2_STATE_SIZE: usize = 32;
const ENC_GRU3_OUT_SIZE: usize = 32;
const ENC_GRU3_STATE_SIZE: usize = 32;
const ENC_GRU4_OUT_SIZE: usize = 32;
const ENC_GRU4_STATE_SIZE: usize = 32;
const ENC_GRU5_OUT_SIZE: usize = 32;
const ENC_GRU5_STATE_SIZE: usize = 32;

const ENC_CONV1_OUT_SIZE: usize = 64;
const ENC_CONV1_IN_SIZE: usize = 64;
const ENC_CONV1_STATE_SIZE: usize = 64;
const ENC_CONV2_OUT_SIZE: usize = 64;
const ENC_CONV2_IN_SIZE: usize = 64;
const ENC_CONV2_STATE_SIZE: usize = 64;
const ENC_CONV3_OUT_SIZE: usize = 64;
const ENC_CONV3_IN_SIZE: usize = 64;
const ENC_CONV3_STATE_SIZE: usize = 64;
const ENC_CONV4_OUT_SIZE: usize = 64;
const ENC_CONV4_IN_SIZE: usize = 64;
const ENC_CONV4_STATE_SIZE: usize = 64;
const ENC_CONV5_OUT_SIZE: usize = 64;
const ENC_CONV5_IN_SIZE: usize = 64;
const ENC_CONV5_STATE_SIZE: usize = 64;

/// Total buffer size for concatenated layer outputs.
const ENC_BUFFER_SIZE: usize = ENC_DENSE1_OUT_SIZE
    + ENC_GRU1_OUT_SIZE
    + ENC_GRU2_OUT_SIZE
    + ENC_GRU3_OUT_SIZE
    + ENC_GRU4_OUT_SIZE
    + ENC_GRU5_OUT_SIZE
    + ENC_CONV1_OUT_SIZE
    + ENC_CONV2_OUT_SIZE
    + ENC_CONV3_OUT_SIZE
    + ENC_CONV4_OUT_SIZE
    + ENC_CONV5_OUT_SIZE;

// --- Model ---

/// RDOVAE encoder model.
// Upstream C: dnn/dred_rdovae_enc_data.h:RDOVAEEnc
#[derive(Clone, Debug, Default)]
pub struct RdovaeEnc {
    pub enc_dense1: LinearLayer,
    pub enc_zdense: LinearLayer,
    pub gdense2: LinearLayer,
    pub gdense1: LinearLayer,
    pub enc_conv_dense1: LinearLayer,
    pub enc_conv_dense2: LinearLayer,
    pub enc_conv_dense3: LinearLayer,
    pub enc_conv_dense4: LinearLayer,
    pub enc_conv_dense5: LinearLayer,
    pub enc_gru1_input: LinearLayer,
    pub enc_gru1_recurrent: LinearLayer,
    pub enc_gru2_input: LinearLayer,
    pub enc_gru2_recurrent: LinearLayer,
    pub enc_gru3_input: LinearLayer,
    pub enc_gru3_recurrent: LinearLayer,
    pub enc_gru4_input: LinearLayer,
    pub enc_gru4_recurrent: LinearLayer,
    pub enc_gru5_input: LinearLayer,
    pub enc_gru5_recurrent: LinearLayer,
    pub enc_conv1: LinearLayer,
    pub enc_conv2: LinearLayer,
    pub enc_conv3: LinearLayer,
    pub enc_conv4: LinearLayer,
    pub enc_conv5: LinearLayer,
}

impl RdovaeEnc {
    /// Initialize RDOVAE encoder model from weight arrays.
    // Upstream C: dnn/dred_rdovae_enc_data.c:init_rdovaeenc
    #[must_use]
    pub fn from_weights(arrays: &[WeightArray]) -> Option<Self> {
        Some(Self {
            enc_dense1: LinearLayer::from_weights(
                arrays,
                "enc_dense1_bias",
                "",
                "",
                "enc_dense1_weights_float",
                "",
                "",
                "",
                40,
                64,
            )?,
            enc_zdense: LinearLayer::from_weights(
                arrays,
                "enc_zdense_bias",
                "enc_zdense_subias",
                "enc_zdense_weights_int8",
                "enc_zdense_weights_float",
                "",
                "",
                "enc_zdense_scale",
                544,
                32,
            )?,
            gdense2: LinearLayer::from_weights(
                arrays,
                "gdense2_bias",
                "gdense2_subias",
                "gdense2_weights_int8",
                "gdense2_weights_float",
                "",
                "",
                "gdense2_scale",
                128,
                56,
            )?,
            gdense1: LinearLayer::from_weights(
                arrays,
                "gdense1_bias",
                "gdense1_subias",
                "gdense1_weights_int8",
                "gdense1_weights_float",
                "gdense1_weights_idx",
                "",
                "gdense1_scale",
                544,
                128,
            )?,
            enc_conv_dense1: LinearLayer::from_weights(
                arrays,
                "enc_conv_dense1_bias",
                "enc_conv_dense1_subias",
                "enc_conv_dense1_weights_int8",
                "enc_conv_dense1_weights_float",
                "enc_conv_dense1_weights_idx",
                "",
                "enc_conv_dense1_scale",
                96,
                64,
            )?,
            enc_conv_dense2: LinearLayer::from_weights(
                arrays,
                "enc_conv_dense2_bias",
                "enc_conv_dense2_subias",
                "enc_conv_dense2_weights_int8",
                "enc_conv_dense2_weights_float",
                "enc_conv_dense2_weights_idx",
                "",
                "enc_conv_dense2_scale",
                192,
                64,
            )?,
            enc_conv_dense3: LinearLayer::from_weights(
                arrays,
                "enc_conv_dense3_bias",
                "enc_conv_dense3_subias",
                "enc_conv_dense3_weights_int8",
                "enc_conv_dense3_weights_float",
                "enc_conv_dense3_weights_idx",
                "",
                "enc_conv_dense3_scale",
                288,
                64,
            )?,
            enc_conv_dense4: LinearLayer::from_weights(
                arrays,
                "enc_conv_dense4_bias",
                "enc_conv_dense4_subias",
                "enc_conv_dense4_weights_int8",
                "enc_conv_dense4_weights_float",
                "enc_conv_dense4_weights_idx",
                "",
                "enc_conv_dense4_scale",
                384,
                64,
            )?,
            enc_conv_dense5: LinearLayer::from_weights(
                arrays,
                "enc_conv_dense5_bias",
                "enc_conv_dense5_subias",
                "enc_conv_dense5_weights_int8",
                "enc_conv_dense5_weights_float",
                "enc_conv_dense5_weights_idx",
                "",
                "enc_conv_dense5_scale",
                480,
                64,
            )?,
            enc_gru1_input: LinearLayer::from_weights(
                arrays,
                "enc_gru1_input_bias",
                "enc_gru1_input_subias",
                "enc_gru1_input_weights_int8",
                "enc_gru1_input_weights_float",
                "enc_gru1_input_weights_idx",
                "",
                "enc_gru1_input_scale",
                64,
                96,
            )?,
            enc_gru1_recurrent: LinearLayer::from_weights(
                arrays,
                "enc_gru1_recurrent_bias",
                "enc_gru1_recurrent_subias",
                "enc_gru1_recurrent_weights_int8",
                "enc_gru1_recurrent_weights_float",
                "",
                "",
                "enc_gru1_recurrent_scale",
                32,
                96,
            )?,
            enc_gru2_input: LinearLayer::from_weights(
                arrays,
                "enc_gru2_input_bias",
                "enc_gru2_input_subias",
                "enc_gru2_input_weights_int8",
                "enc_gru2_input_weights_float",
                "enc_gru2_input_weights_idx",
                "",
                "enc_gru2_input_scale",
                160,
                96,
            )?,
            enc_gru2_recurrent: LinearLayer::from_weights(
                arrays,
                "enc_gru2_recurrent_bias",
                "enc_gru2_recurrent_subias",
                "enc_gru2_recurrent_weights_int8",
                "enc_gru2_recurrent_weights_float",
                "",
                "",
                "enc_gru2_recurrent_scale",
                32,
                96,
            )?,
            enc_gru3_input: LinearLayer::from_weights(
                arrays,
                "enc_gru3_input_bias",
                "enc_gru3_input_subias",
                "enc_gru3_input_weights_int8",
                "enc_gru3_input_weights_float",
                "enc_gru3_input_weights_idx",
                "",
                "enc_gru3_input_scale",
                256,
                96,
            )?,
            enc_gru3_recurrent: LinearLayer::from_weights(
                arrays,
                "enc_gru3_recurrent_bias",
                "enc_gru3_recurrent_subias",
                "enc_gru3_recurrent_weights_int8",
                "enc_gru3_recurrent_weights_float",
                "",
                "",
                "enc_gru3_recurrent_scale",
                32,
                96,
            )?,
            enc_gru4_input: LinearLayer::from_weights(
                arrays,
                "enc_gru4_input_bias",
                "enc_gru4_input_subias",
                "enc_gru4_input_weights_int8",
                "enc_gru4_input_weights_float",
                "enc_gru4_input_weights_idx",
                "",
                "enc_gru4_input_scale",
                352,
                96,
            )?,
            enc_gru4_recurrent: LinearLayer::from_weights(
                arrays,
                "enc_gru4_recurrent_bias",
                "enc_gru4_recurrent_subias",
                "enc_gru4_recurrent_weights_int8",
                "enc_gru4_recurrent_weights_float",
                "",
                "",
                "enc_gru4_recurrent_scale",
                32,
                96,
            )?,
            enc_gru5_input: LinearLayer::from_weights(
                arrays,
                "enc_gru5_input_bias",
                "enc_gru5_input_subias",
                "enc_gru5_input_weights_int8",
                "enc_gru5_input_weights_float",
                "enc_gru5_input_weights_idx",
                "",
                "enc_gru5_input_scale",
                448,
                96,
            )?,
            enc_gru5_recurrent: LinearLayer::from_weights(
                arrays,
                "enc_gru5_recurrent_bias",
                "enc_gru5_recurrent_subias",
                "enc_gru5_recurrent_weights_int8",
                "enc_gru5_recurrent_weights_float",
                "",
                "",
                "enc_gru5_recurrent_scale",
                32,
                96,
            )?,
            enc_conv1: LinearLayer::from_weights(
                arrays,
                "enc_conv1_bias",
                "enc_conv1_subias",
                "enc_conv1_weights_int8",
                "enc_conv1_weights_float",
                "",
                "",
                "enc_conv1_scale",
                128,
                64,
            )?,
            enc_conv2: LinearLayer::from_weights(
                arrays,
                "enc_conv2_bias",
                "enc_conv2_subias",
                "enc_conv2_weights_int8",
                "enc_conv2_weights_float",
                "",
                "",
                "enc_conv2_scale",
                128,
                64,
            )?,
            enc_conv3: LinearLayer::from_weights(
                arrays,
                "enc_conv3_bias",
                "enc_conv3_subias",
                "enc_conv3_weights_int8",
                "enc_conv3_weights_float",
                "",
                "",
                "enc_conv3_scale",
                128,
                64,
            )?,
            enc_conv4: LinearLayer::from_weights(
                arrays,
                "enc_conv4_bias",
                "enc_conv4_subias",
                "enc_conv4_weights_int8",
                "enc_conv4_weights_float",
                "",
                "",
                "enc_conv4_scale",
                128,
                64,
            )?,
            enc_conv5: LinearLayer::from_weights(
                arrays,
                "enc_conv5_bias",
                "enc_conv5_subias",
                "enc_conv5_weights_int8",
                "enc_conv5_weights_float",
                "",
                "",
                "enc_conv5_scale",
                128,
                64,
            )?,
        })
    }

    /// Returns the shared built-in RDOVAE encoder model.
    // Upstream C: dnn/dred_encoder.c:dred_encoder_init
    #[cfg(feature = "builtin-weights")]
    pub(crate) fn builtin() -> Option<Arc<Self>> {
        static MODEL: OnceLock<Option<Arc<RdovaeEnc>>> = OnceLock::new();
        shared_builtin(&MODEL, rdovaeenc_arrays, Self::from_weights)
    }
}

// --- State ---

/// RDOVAE encoder state.
// Upstream C: dnn/dred_rdovae_enc.h:RDOVAEEncStruct
#[derive(Clone, derive_more::Debug)]
pub struct RdovaeEncState {
    pub initialized: bool,
    #[debug(skip)]
    pub gru1_state: Vec<f32>,
    #[debug(skip)]
    pub gru2_state: Vec<f32>,
    #[debug(skip)]
    pub gru3_state: Vec<f32>,
    #[debug(skip)]
    pub gru4_state: Vec<f32>,
    #[debug(skip)]
    pub gru5_state: Vec<f32>,
    #[debug(skip)]
    pub conv1_state: Vec<f32>,
    #[debug(skip)]
    pub conv2_state: Vec<f32>,
    #[debug(skip)]
    pub conv3_state: Vec<f32>,
    #[debug(skip)]
    pub conv4_state: Vec<f32>,
    #[debug(skip)]
    pub conv5_state: Vec<f32>,
}

impl RdovaeEncState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            initialized: false,
            gru1_state: vec![0.0; ENC_GRU1_STATE_SIZE],
            gru2_state: vec![0.0; ENC_GRU2_STATE_SIZE],
            gru3_state: vec![0.0; ENC_GRU3_STATE_SIZE],
            gru4_state: vec![0.0; ENC_GRU4_STATE_SIZE],
            gru5_state: vec![0.0; ENC_GRU5_STATE_SIZE],
            conv1_state: vec![0.0; ENC_CONV1_STATE_SIZE + ENC_CONV1_IN_SIZE],
            conv2_state: vec![0.0; 2 * ENC_CONV2_STATE_SIZE],
            conv3_state: vec![0.0; 2 * ENC_CONV3_STATE_SIZE],
            conv4_state: vec![0.0; 2 * ENC_CONV4_STATE_SIZE],
            conv5_state: vec![0.0; 2 * ENC_CONV5_STATE_SIZE],
        }
    }

    /// Encode a double feature frame (two concatenated 20-dim feature vectors).
    ///
    /// Produces a latent vector and an initial state for the decoder.
    // Upstream C: dnn/dred_rdovae_enc.c:dred_rdovae_encode_dframe
    pub(crate) fn encode_dframe(
        &mut self,
        model: &RdovaeEnc,
        latents: &mut [f32],
        initial_state: &mut [f32],
        input: &[f32],
        arch: Arch,
    ) {
        let mut buffer = [0.0f32; ENC_BUFFER_SIZE];
        let mut conv_tmp = [0.0f32; ENC_CONV_DENSE1_OUT_SIZE];
        let mut output_index = 0;

        // Dense1
        model.enc_dense1.compute_dense(
            &mut buffer[output_index..output_index + ENC_DENSE1_OUT_SIZE],
            input,
            Activation::Tanh,
            arch,
        );
        output_index += ENC_DENSE1_OUT_SIZE;

        let mut gru_scratch = [0.0; 6 * ENC_GRU1_STATE_SIZE];

        // GRU1 + Conv1
        compute_gru(
            &model.enc_gru1_input,
            &model.enc_gru1_recurrent,
            &mut self.gru1_state,
            &buffer,
            &mut gru_scratch,
            arch,
        );
        buffer[output_index..output_index + ENC_GRU1_OUT_SIZE].copy_from_slice(&self.gru1_state);
        output_index += ENC_GRU1_OUT_SIZE;
        model.enc_conv_dense1.compute_dense(
            &mut conv_tmp[..ENC_CONV_DENSE1_OUT_SIZE],
            &buffer[..output_index],
            Activation::Tanh,
            arch,
        );
        init_conv1_mem(
            &mut self.conv1_state,
            ENC_CONV1_IN_SIZE,
            1,
            &mut self.initialized,
        );
        model.enc_conv1.compute_conv1d(
            &mut buffer[output_index..output_index + ENC_CONV1_OUT_SIZE],
            &mut self.conv1_state,
            &conv_tmp[..ENC_CONV_DENSE1_OUT_SIZE],
            ENC_CONV1_OUT_SIZE,
            Activation::Tanh,
            arch,
        );
        output_index += ENC_CONV1_OUT_SIZE;

        // GRU2 + Conv2 (dilation=2)
        compute_gru(
            &model.enc_gru2_input,
            &model.enc_gru2_recurrent,
            &mut self.gru2_state,
            &buffer,
            &mut gru_scratch,
            arch,
        );
        buffer[output_index..output_index + ENC_GRU2_OUT_SIZE].copy_from_slice(&self.gru2_state);
        output_index += ENC_GRU2_OUT_SIZE;
        model.enc_conv_dense2.compute_dense(
            &mut conv_tmp[..ENC_CONV_DENSE2_OUT_SIZE],
            &buffer[..output_index],
            Activation::Tanh,
            arch,
        );
        init_conv1_mem(
            &mut self.conv2_state,
            ENC_CONV2_IN_SIZE,
            2,
            &mut self.initialized,
        );
        model.enc_conv2.compute_dilated_conv1d(
            &mut buffer[output_index..output_index + ENC_CONV2_OUT_SIZE],
            &mut self.conv2_state,
            &conv_tmp[..ENC_CONV_DENSE2_OUT_SIZE],
            ENC_CONV2_OUT_SIZE,
            2,
            Activation::Tanh,
            arch,
        );
        output_index += ENC_CONV2_OUT_SIZE;

        // GRU3 + Conv3 (dilation=2)
        compute_gru(
            &model.enc_gru3_input,
            &model.enc_gru3_recurrent,
            &mut self.gru3_state,
            &buffer,
            &mut gru_scratch,
            arch,
        );
        buffer[output_index..output_index + ENC_GRU3_OUT_SIZE].copy_from_slice(&self.gru3_state);
        output_index += ENC_GRU3_OUT_SIZE;
        model.enc_conv_dense3.compute_dense(
            &mut conv_tmp[..ENC_CONV_DENSE3_OUT_SIZE],
            &buffer[..output_index],
            Activation::Tanh,
            arch,
        );
        init_conv1_mem(
            &mut self.conv3_state,
            ENC_CONV3_IN_SIZE,
            2,
            &mut self.initialized,
        );
        model.enc_conv3.compute_dilated_conv1d(
            &mut buffer[output_index..output_index + ENC_CONV3_OUT_SIZE],
            &mut self.conv3_state,
            &conv_tmp[..ENC_CONV_DENSE3_OUT_SIZE],
            ENC_CONV3_OUT_SIZE,
            2,
            Activation::Tanh,
            arch,
        );
        output_index += ENC_CONV3_OUT_SIZE;

        // GRU4 + Conv4 (dilation=2)
        compute_gru(
            &model.enc_gru4_input,
            &model.enc_gru4_recurrent,
            &mut self.gru4_state,
            &buffer,
            &mut gru_scratch,
            arch,
        );
        buffer[output_index..output_index + ENC_GRU4_OUT_SIZE].copy_from_slice(&self.gru4_state);
        output_index += ENC_GRU4_OUT_SIZE;
        model.enc_conv_dense4.compute_dense(
            &mut conv_tmp[..ENC_CONV_DENSE4_OUT_SIZE],
            &buffer[..output_index],
            Activation::Tanh,
            arch,
        );
        init_conv1_mem(
            &mut self.conv4_state,
            ENC_CONV4_IN_SIZE,
            2,
            &mut self.initialized,
        );
        model.enc_conv4.compute_dilated_conv1d(
            &mut buffer[output_index..output_index + ENC_CONV4_OUT_SIZE],
            &mut self.conv4_state,
            &conv_tmp[..ENC_CONV_DENSE4_OUT_SIZE],
            ENC_CONV4_OUT_SIZE,
            2,
            Activation::Tanh,
            arch,
        );
        output_index += ENC_CONV4_OUT_SIZE;

        // GRU5 + Conv5 (dilation=2)
        compute_gru(
            &model.enc_gru5_input,
            &model.enc_gru5_recurrent,
            &mut self.gru5_state,
            &buffer,
            &mut gru_scratch,
            arch,
        );
        buffer[output_index..output_index + ENC_GRU5_OUT_SIZE].copy_from_slice(&self.gru5_state);
        output_index += ENC_GRU5_OUT_SIZE;
        model.enc_conv_dense5.compute_dense(
            &mut conv_tmp[..ENC_CONV_DENSE5_OUT_SIZE],
            &buffer[..output_index],
            Activation::Tanh,
            arch,
        );
        init_conv1_mem(
            &mut self.conv5_state,
            ENC_CONV5_IN_SIZE,
            2,
            &mut self.initialized,
        );
        model.enc_conv5.compute_dilated_conv1d(
            &mut buffer[output_index..output_index + ENC_CONV5_OUT_SIZE],
            &mut self.conv5_state,
            &conv_tmp[..ENC_CONV_DENSE5_OUT_SIZE],
            ENC_CONV5_OUT_SIZE,
            2,
            Activation::Tanh,
            arch,
        );

        // Latent vector
        let mut padded_latents = [0.0f32; DRED_PADDED_LATENT_DIM];
        model
            .enc_zdense
            .compute_dense(&mut padded_latents, &buffer, Activation::Linear, arch);
        latents[..DRED_LATENT_DIM].copy_from_slice(&padded_latents[..DRED_LATENT_DIM]);

        // Initial state for decoder
        let mut state_hidden = [0.0f32; GDENSE1_OUT_SIZE];
        model
            .gdense1
            .compute_dense(&mut state_hidden, &buffer, Activation::Tanh, arch);
        let mut padded_state = [0.0f32; GDENSE2_OUT_SIZE];
        model.gdense2.compute_dense(
            &mut padded_state[..GDENSE2_OUT_SIZE],
            &state_hidden,
            Activation::Linear,
            arch,
        );
        initial_state[..DRED_STATE_DIM].copy_from_slice(&padded_state[..DRED_STATE_DIM]);
    }
}

impl Default for RdovaeEncState {
    fn default() -> Self {
        Self::new()
    }
}

/// Conditionally initialize conv state on first use.
// Upstream C: dnn/dred_rdovae_enc.c:conv1_cond_init
fn init_conv1_mem(mem: &mut [f32], len: usize, dilation: usize, init: &mut bool) {
    if !*init {
        for i in 0..dilation {
            mem[i * len..i * len + len].fill(0.0);
        }
    }
    *init = true;
}
