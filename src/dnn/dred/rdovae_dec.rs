//! RDOVAE decoder: decodes latent vectors back into feature frames.
// Upstream C: `dnn/dred_rdovae_dec.c`, `dnn/dred_rdovae_dec.h`, `dnn/dred_rdovae_dec_data.h`

#[cfg(feature = "builtin-weights")]
use alloc::sync::Arc;
#[cfg(feature = "builtin-weights")]
use std::sync::OnceLock;

use super::config::*;
#[cfg(feature = "builtin-weights")]
use crate::dnn::{dred::rdovae_dec_data::rdovaedec_arrays, weights::shared_builtin};
use crate::{
    arch::Arch,
    dnn::{layers::*, weights::WeightArray},
};

// --- Layer size constants from dred_rdovae_dec_data.h ---

const DEC_DENSE1_OUT_SIZE: usize = 96;
const DEC_OUTPUT_OUT_SIZE: usize = 80;
const DEC_HIDDEN_INIT_OUT_SIZE: usize = 128;
const DEC_CONV_DENSE1_OUT_SIZE: usize = 32;
const DEC_CONV_DENSE2_OUT_SIZE: usize = 32;
const DEC_CONV_DENSE3_OUT_SIZE: usize = 32;
const DEC_CONV_DENSE4_OUT_SIZE: usize = 32;
const DEC_CONV_DENSE5_OUT_SIZE: usize = 32;
const DEC_GRU_INIT_OUT_SIZE: usize = 320;

const DEC_GRU1_OUT_SIZE: usize = 64;
const DEC_GRU1_STATE_SIZE: usize = 64;
const DEC_GRU2_OUT_SIZE: usize = 64;
const DEC_GRU2_STATE_SIZE: usize = 64;
const DEC_GRU3_OUT_SIZE: usize = 64;
const DEC_GRU3_STATE_SIZE: usize = 64;
const DEC_GRU4_OUT_SIZE: usize = 64;
const DEC_GRU4_STATE_SIZE: usize = 64;
const DEC_GRU5_OUT_SIZE: usize = 64;
const DEC_GRU5_STATE_SIZE: usize = 64;

const DEC_CONV1_OUT_SIZE: usize = 32;
const DEC_CONV1_IN_SIZE: usize = 32;
const DEC_CONV1_STATE_SIZE: usize = 32;
const DEC_CONV2_OUT_SIZE: usize = 32;
const DEC_CONV2_IN_SIZE: usize = 32;
const DEC_CONV2_STATE_SIZE: usize = 32;
const DEC_CONV3_OUT_SIZE: usize = 32;
const DEC_CONV3_IN_SIZE: usize = 32;
const DEC_CONV3_STATE_SIZE: usize = 32;
const DEC_CONV4_OUT_SIZE: usize = 32;
const DEC_CONV4_IN_SIZE: usize = 32;
const DEC_CONV4_STATE_SIZE: usize = 32;
const DEC_CONV5_OUT_SIZE: usize = 32;
const DEC_CONV5_IN_SIZE: usize = 32;
const DEC_CONV5_STATE_SIZE: usize = 32;

/// Total buffer size for concatenated layer outputs.
const DEC_BUFFER_SIZE: usize = DEC_DENSE1_OUT_SIZE
    + DEC_GRU1_OUT_SIZE
    + DEC_GRU2_OUT_SIZE
    + DEC_GRU3_OUT_SIZE
    + DEC_GRU4_OUT_SIZE
    + DEC_GRU5_OUT_SIZE
    + DEC_CONV1_OUT_SIZE
    + DEC_CONV2_OUT_SIZE
    + DEC_CONV3_OUT_SIZE
    + DEC_CONV4_OUT_SIZE
    + DEC_CONV5_OUT_SIZE;

// --- Model ---

/// RDOVAE decoder model.
// Upstream C: dnn/dred_rdovae_dec_data.h:RDOVAEDec
#[derive(Clone, Debug, Default)]
pub struct RdovaeDec {
    pub dec_dense1: LinearLayer,
    pub dec_glu1: LinearLayer,
    pub dec_glu2: LinearLayer,
    pub dec_glu3: LinearLayer,
    pub dec_glu4: LinearLayer,
    pub dec_glu5: LinearLayer,
    pub dec_hidden_init: LinearLayer,
    pub dec_output: LinearLayer,
    pub dec_conv_dense1: LinearLayer,
    pub dec_conv_dense2: LinearLayer,
    pub dec_conv_dense3: LinearLayer,
    pub dec_conv_dense4: LinearLayer,
    pub dec_conv_dense5: LinearLayer,
    pub dec_gru_init: LinearLayer,
    pub dec_gru1_input: LinearLayer,
    pub dec_gru1_recurrent: LinearLayer,
    pub dec_gru2_input: LinearLayer,
    pub dec_gru2_recurrent: LinearLayer,
    pub dec_gru3_input: LinearLayer,
    pub dec_gru3_recurrent: LinearLayer,
    pub dec_gru4_input: LinearLayer,
    pub dec_gru4_recurrent: LinearLayer,
    pub dec_gru5_input: LinearLayer,
    pub dec_gru5_recurrent: LinearLayer,
    pub dec_conv1: LinearLayer,
    pub dec_conv2: LinearLayer,
    pub dec_conv3: LinearLayer,
    pub dec_conv4: LinearLayer,
    pub dec_conv5: LinearLayer,
}

impl RdovaeDec {
    /// Initialize RDOVAE decoder model from weight arrays.
    // Upstream C: dnn/dred_rdovae_dec_data.c:init_rdovaedec
    #[must_use]
    pub fn from_weights(arrays: &[WeightArray]) -> Option<Self> {
        Some(Self {
            dec_dense1: LinearLayer::from_weights(
                arrays,
                "dec_dense1_bias",
                "",
                "",
                "dec_dense1_weights_float",
                "",
                "",
                "",
                DRED_LATENT_DIM + 1,
                96,
            )?,
            dec_glu1: LinearLayer::from_weights(
                arrays,
                "dec_glu1_bias",
                "dec_glu1_subias",
                "dec_glu1_weights_int8",
                "dec_glu1_weights_float",
                "",
                "",
                "dec_glu1_scale",
                64,
                64,
            )?,
            dec_glu2: LinearLayer::from_weights(
                arrays,
                "dec_glu2_bias",
                "dec_glu2_subias",
                "dec_glu2_weights_int8",
                "dec_glu2_weights_float",
                "",
                "",
                "dec_glu2_scale",
                64,
                64,
            )?,
            dec_glu3: LinearLayer::from_weights(
                arrays,
                "dec_glu3_bias",
                "dec_glu3_subias",
                "dec_glu3_weights_int8",
                "dec_glu3_weights_float",
                "",
                "",
                "dec_glu3_scale",
                64,
                64,
            )?,
            dec_glu4: LinearLayer::from_weights(
                arrays,
                "dec_glu4_bias",
                "dec_glu4_subias",
                "dec_glu4_weights_int8",
                "dec_glu4_weights_float",
                "",
                "",
                "dec_glu4_scale",
                64,
                64,
            )?,
            dec_glu5: LinearLayer::from_weights(
                arrays,
                "dec_glu5_bias",
                "dec_glu5_subias",
                "dec_glu5_weights_int8",
                "dec_glu5_weights_float",
                "",
                "",
                "dec_glu5_scale",
                64,
                64,
            )?,
            dec_hidden_init: LinearLayer::from_weights(
                arrays,
                "dec_hidden_init_bias",
                "",
                "",
                "dec_hidden_init_weights_float",
                "",
                "",
                "",
                DRED_STATE_DIM,
                128,
            )?,
            dec_output: LinearLayer::from_weights(
                arrays,
                "dec_output_bias",
                "dec_output_subias",
                "dec_output_weights_int8",
                "dec_output_weights_float",
                "dec_output_weights_idx",
                "",
                "dec_output_scale",
                576,
                80,
            )?,
            dec_conv_dense1: LinearLayer::from_weights(
                arrays,
                "dec_conv_dense1_bias",
                "dec_conv_dense1_subias",
                "dec_conv_dense1_weights_int8",
                "dec_conv_dense1_weights_float",
                "dec_conv_dense1_weights_idx",
                "",
                "dec_conv_dense1_scale",
                160,
                32,
            )?,
            dec_conv_dense2: LinearLayer::from_weights(
                arrays,
                "dec_conv_dense2_bias",
                "dec_conv_dense2_subias",
                "dec_conv_dense2_weights_int8",
                "dec_conv_dense2_weights_float",
                "dec_conv_dense2_weights_idx",
                "",
                "dec_conv_dense2_scale",
                256,
                32,
            )?,
            dec_conv_dense3: LinearLayer::from_weights(
                arrays,
                "dec_conv_dense3_bias",
                "dec_conv_dense3_subias",
                "dec_conv_dense3_weights_int8",
                "dec_conv_dense3_weights_float",
                "dec_conv_dense3_weights_idx",
                "",
                "dec_conv_dense3_scale",
                352,
                32,
            )?,
            dec_conv_dense4: LinearLayer::from_weights(
                arrays,
                "dec_conv_dense4_bias",
                "dec_conv_dense4_subias",
                "dec_conv_dense4_weights_int8",
                "dec_conv_dense4_weights_float",
                "dec_conv_dense4_weights_idx",
                "",
                "dec_conv_dense4_scale",
                448,
                32,
            )?,
            dec_conv_dense5: LinearLayer::from_weights(
                arrays,
                "dec_conv_dense5_bias",
                "dec_conv_dense5_subias",
                "dec_conv_dense5_weights_int8",
                "dec_conv_dense5_weights_float",
                "dec_conv_dense5_weights_idx",
                "",
                "dec_conv_dense5_scale",
                544,
                32,
            )?,
            dec_gru_init: LinearLayer::from_weights(
                arrays,
                "dec_gru_init_bias",
                "dec_gru_init_subias",
                "dec_gru_init_weights_int8",
                "dec_gru_init_weights_float",
                "dec_gru_init_weights_idx",
                "",
                "dec_gru_init_scale",
                128,
                320,
            )?,
            dec_gru1_input: LinearLayer::from_weights(
                arrays,
                "dec_gru1_input_bias",
                "dec_gru1_input_subias",
                "dec_gru1_input_weights_int8",
                "dec_gru1_input_weights_float",
                "dec_gru1_input_weights_idx",
                "",
                "dec_gru1_input_scale",
                96,
                192,
            )?,
            dec_gru1_recurrent: LinearLayer::from_weights(
                arrays,
                "dec_gru1_recurrent_bias",
                "dec_gru1_recurrent_subias",
                "dec_gru1_recurrent_weights_int8",
                "dec_gru1_recurrent_weights_float",
                "",
                "",
                "dec_gru1_recurrent_scale",
                64,
                192,
            )?,
            dec_gru2_input: LinearLayer::from_weights(
                arrays,
                "dec_gru2_input_bias",
                "dec_gru2_input_subias",
                "dec_gru2_input_weights_int8",
                "dec_gru2_input_weights_float",
                "dec_gru2_input_weights_idx",
                "",
                "dec_gru2_input_scale",
                192,
                192,
            )?,
            dec_gru2_recurrent: LinearLayer::from_weights(
                arrays,
                "dec_gru2_recurrent_bias",
                "dec_gru2_recurrent_subias",
                "dec_gru2_recurrent_weights_int8",
                "dec_gru2_recurrent_weights_float",
                "",
                "",
                "dec_gru2_recurrent_scale",
                64,
                192,
            )?,
            dec_gru3_input: LinearLayer::from_weights(
                arrays,
                "dec_gru3_input_bias",
                "dec_gru3_input_subias",
                "dec_gru3_input_weights_int8",
                "dec_gru3_input_weights_float",
                "dec_gru3_input_weights_idx",
                "",
                "dec_gru3_input_scale",
                288,
                192,
            )?,
            dec_gru3_recurrent: LinearLayer::from_weights(
                arrays,
                "dec_gru3_recurrent_bias",
                "dec_gru3_recurrent_subias",
                "dec_gru3_recurrent_weights_int8",
                "dec_gru3_recurrent_weights_float",
                "",
                "",
                "dec_gru3_recurrent_scale",
                64,
                192,
            )?,
            dec_gru4_input: LinearLayer::from_weights(
                arrays,
                "dec_gru4_input_bias",
                "dec_gru4_input_subias",
                "dec_gru4_input_weights_int8",
                "dec_gru4_input_weights_float",
                "dec_gru4_input_weights_idx",
                "",
                "dec_gru4_input_scale",
                384,
                192,
            )?,
            dec_gru4_recurrent: LinearLayer::from_weights(
                arrays,
                "dec_gru4_recurrent_bias",
                "dec_gru4_recurrent_subias",
                "dec_gru4_recurrent_weights_int8",
                "dec_gru4_recurrent_weights_float",
                "",
                "",
                "dec_gru4_recurrent_scale",
                64,
                192,
            )?,
            dec_gru5_input: LinearLayer::from_weights(
                arrays,
                "dec_gru5_input_bias",
                "dec_gru5_input_subias",
                "dec_gru5_input_weights_int8",
                "dec_gru5_input_weights_float",
                "dec_gru5_input_weights_idx",
                "",
                "dec_gru5_input_scale",
                480,
                192,
            )?,
            dec_gru5_recurrent: LinearLayer::from_weights(
                arrays,
                "dec_gru5_recurrent_bias",
                "dec_gru5_recurrent_subias",
                "dec_gru5_recurrent_weights_int8",
                "dec_gru5_recurrent_weights_float",
                "",
                "",
                "dec_gru5_recurrent_scale",
                64,
                192,
            )?,
            dec_conv1: LinearLayer::from_weights(
                arrays,
                "dec_conv1_bias",
                "dec_conv1_subias",
                "dec_conv1_weights_int8",
                "dec_conv1_weights_float",
                "",
                "",
                "dec_conv1_scale",
                64,
                32,
            )?,
            dec_conv2: LinearLayer::from_weights(
                arrays,
                "dec_conv2_bias",
                "dec_conv2_subias",
                "dec_conv2_weights_int8",
                "dec_conv2_weights_float",
                "",
                "",
                "dec_conv2_scale",
                64,
                32,
            )?,
            dec_conv3: LinearLayer::from_weights(
                arrays,
                "dec_conv3_bias",
                "dec_conv3_subias",
                "dec_conv3_weights_int8",
                "dec_conv3_weights_float",
                "",
                "",
                "dec_conv3_scale",
                64,
                32,
            )?,
            dec_conv4: LinearLayer::from_weights(
                arrays,
                "dec_conv4_bias",
                "dec_conv4_subias",
                "dec_conv4_weights_int8",
                "dec_conv4_weights_float",
                "",
                "",
                "dec_conv4_scale",
                64,
                32,
            )?,
            dec_conv5: LinearLayer::from_weights(
                arrays,
                "dec_conv5_bias",
                "dec_conv5_subias",
                "dec_conv5_weights_int8",
                "dec_conv5_weights_float",
                "",
                "",
                "dec_conv5_scale",
                64,
                32,
            )?,
        })
    }

    /// Returns the shared built-in RDOVAE decoder model.
    // Upstream C: src/opus_decoder.c:opus_dred_decoder_init
    #[cfg(feature = "builtin-weights")]
    pub(crate) fn builtin() -> Option<Arc<Self>> {
        static MODEL: OnceLock<Option<Arc<RdovaeDec>>> = OnceLock::new();
        shared_builtin(&MODEL, rdovaedec_arrays, Self::from_weights)
    }

    /// Decode all latent frames at once.
    // Upstream C: dnn/dred_rdovae_dec.c:DRED_rdovae_decode_all
    pub(crate) fn decode_all(
        &self,
        features: &mut [f32],
        state: &[f32],
        latents: &[f32],
        nb_latents: usize,
        arch: Arch,
    ) {
        let mut dec = RdovaeDecState::new();
        dec.set_initial_state(self, state, arch);
        let mut i = 0;
        while i < 2 * nb_latents {
            dec.decode_qframe(
                self,
                &mut features[2 * i * DRED_NUM_FEATURES..],
                &latents[(i / 2) * (DRED_LATENT_DIM + 1)..],
                arch,
            );
            i += 2;
        }
    }
}

// --- State ---

/// RDOVAE decoder state.
// Upstream C: dnn/dred_rdovae_dec.h:RDOVAEDecStruct
#[derive(derive_more::Debug)]
pub(crate) struct RdovaeDecState {
    pub initialized: bool,
    #[debug(skip)]
    pub gru1_state: [f32; DEC_GRU1_STATE_SIZE],
    #[debug(skip)]
    pub gru2_state: [f32; DEC_GRU2_STATE_SIZE],
    #[debug(skip)]
    pub gru3_state: [f32; DEC_GRU3_STATE_SIZE],
    #[debug(skip)]
    pub gru4_state: [f32; DEC_GRU4_STATE_SIZE],
    #[debug(skip)]
    pub gru5_state: [f32; DEC_GRU5_STATE_SIZE],
    #[debug(skip)]
    pub conv1_state: [f32; DEC_CONV1_STATE_SIZE + DEC_CONV1_IN_SIZE],
    #[debug(skip)]
    pub conv2_state: [f32; DEC_CONV2_STATE_SIZE + DEC_CONV2_IN_SIZE],
    #[debug(skip)]
    pub conv3_state: [f32; DEC_CONV3_STATE_SIZE + DEC_CONV3_IN_SIZE],
    #[debug(skip)]
    pub conv4_state: [f32; DEC_CONV4_STATE_SIZE + DEC_CONV4_IN_SIZE],
    #[debug(skip)]
    pub conv5_state: [f32; DEC_CONV5_STATE_SIZE + DEC_CONV5_IN_SIZE],
}

impl RdovaeDecState {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            initialized: false,
            gru1_state: [0.0; DEC_GRU1_STATE_SIZE],
            gru2_state: [0.0; DEC_GRU2_STATE_SIZE],
            gru3_state: [0.0; DEC_GRU3_STATE_SIZE],
            gru4_state: [0.0; DEC_GRU4_STATE_SIZE],
            gru5_state: [0.0; DEC_GRU5_STATE_SIZE],
            conv1_state: [0.0; DEC_CONV1_STATE_SIZE + DEC_CONV1_IN_SIZE],
            conv2_state: [0.0; DEC_CONV2_STATE_SIZE + DEC_CONV2_IN_SIZE],
            conv3_state: [0.0; DEC_CONV3_STATE_SIZE + DEC_CONV3_IN_SIZE],
            conv4_state: [0.0; DEC_CONV4_STATE_SIZE + DEC_CONV4_IN_SIZE],
            conv5_state: [0.0; DEC_CONV5_STATE_SIZE + DEC_CONV5_IN_SIZE],
        }
    }

    /// Initialize decoder GRU states from initial state vector.
    // Upstream C: dnn/dred_rdovae_dec.c:dred_rdovae_dec_init_states
    pub(crate) fn set_initial_state(
        &mut self,
        model: &RdovaeDec,
        initial_state: &[f32],
        arch: Arch,
    ) {
        let mut hidden = [0.0f32; DEC_HIDDEN_INIT_OUT_SIZE];
        model
            .dec_hidden_init
            .compute_dense(&mut hidden, initial_state, Activation::Tanh, arch);

        let mut state_init = [0.0f32; DEC_GRU_INIT_OUT_SIZE];
        model
            .dec_gru_init
            .compute_dense(&mut state_init, &hidden, Activation::Tanh, arch);

        let mut counter = 0;
        self.gru1_state[..DEC_GRU1_STATE_SIZE]
            .copy_from_slice(&state_init[counter..counter + DEC_GRU1_STATE_SIZE]);
        counter += DEC_GRU1_STATE_SIZE;
        self.gru2_state[..DEC_GRU2_STATE_SIZE]
            .copy_from_slice(&state_init[counter..counter + DEC_GRU2_STATE_SIZE]);
        counter += DEC_GRU2_STATE_SIZE;
        self.gru3_state[..DEC_GRU3_STATE_SIZE]
            .copy_from_slice(&state_init[counter..counter + DEC_GRU3_STATE_SIZE]);
        counter += DEC_GRU3_STATE_SIZE;
        self.gru4_state[..DEC_GRU4_STATE_SIZE]
            .copy_from_slice(&state_init[counter..counter + DEC_GRU4_STATE_SIZE]);
        counter += DEC_GRU4_STATE_SIZE;
        self.gru5_state[..DEC_GRU5_STATE_SIZE]
            .copy_from_slice(&state_init[counter..counter + DEC_GRU5_STATE_SIZE]);
        self.initialized = false;
    }

    /// Decodes a latent vector into four frames of [`DRED_NUM_FEATURES`] features, newest first.
    // Upstream C: dnn/dred_rdovae_dec.c:dred_rdovae_decode_qframe
    pub(crate) fn decode_qframe(
        &mut self,
        model: &RdovaeDec,
        qframe: &mut [f32],
        input: &[f32],
        arch: Arch,
    ) {
        let mut buffer = [0.0f32; DEC_BUFFER_SIZE];
        let mut conv_tmp = [0.0f32; DEC_CONV_DENSE1_OUT_SIZE];
        let mut output_index = 0;

        // Dense1
        model.dec_dense1.compute_dense(
            &mut buffer[output_index..output_index + DEC_DENSE1_OUT_SIZE],
            input,
            Activation::Tanh,
            arch,
        );
        output_index += DEC_DENSE1_OUT_SIZE;

        let mut gru_scratch = [0.0; 6 * DEC_GRU1_STATE_SIZE];

        // GRU1 + GLU + Conv1
        compute_gru(
            &model.dec_gru1_input,
            &model.dec_gru1_recurrent,
            &mut self.gru1_state,
            &buffer,
            &mut gru_scratch,
            arch,
        );
        model.dec_glu1.compute_glu(
            &mut buffer[output_index..output_index + DEC_GRU1_OUT_SIZE],
            &self.gru1_state,
            arch,
        );
        output_index += DEC_GRU1_OUT_SIZE;
        model.dec_conv_dense1.compute_dense(
            &mut conv_tmp[..DEC_CONV_DENSE1_OUT_SIZE],
            &buffer[..output_index],
            Activation::Tanh,
            arch,
        );
        init_conv1_mem(
            &mut self.conv1_state,
            DEC_CONV1_IN_SIZE,
            1,
            &mut self.initialized,
        );
        model.dec_conv1.compute_conv1d(
            &mut buffer[output_index..output_index + DEC_CONV1_OUT_SIZE],
            &mut self.conv1_state,
            &conv_tmp[..DEC_CONV_DENSE1_OUT_SIZE],
            DEC_CONV1_OUT_SIZE,
            Activation::Tanh,
            arch,
        );
        output_index += DEC_CONV1_OUT_SIZE;

        // GRU2 + GLU + Conv2
        compute_gru(
            &model.dec_gru2_input,
            &model.dec_gru2_recurrent,
            &mut self.gru2_state,
            &buffer,
            &mut gru_scratch,
            arch,
        );
        model.dec_glu2.compute_glu(
            &mut buffer[output_index..output_index + DEC_GRU2_OUT_SIZE],
            &self.gru2_state,
            arch,
        );
        output_index += DEC_GRU2_OUT_SIZE;
        model.dec_conv_dense2.compute_dense(
            &mut conv_tmp[..DEC_CONV_DENSE2_OUT_SIZE],
            &buffer[..output_index],
            Activation::Tanh,
            arch,
        );
        init_conv1_mem(
            &mut self.conv2_state,
            DEC_CONV2_IN_SIZE,
            1,
            &mut self.initialized,
        );
        model.dec_conv2.compute_conv1d(
            &mut buffer[output_index..output_index + DEC_CONV2_OUT_SIZE],
            &mut self.conv2_state,
            &conv_tmp[..DEC_CONV_DENSE2_OUT_SIZE],
            DEC_CONV2_OUT_SIZE,
            Activation::Tanh,
            arch,
        );
        output_index += DEC_CONV2_OUT_SIZE;

        // GRU3 + GLU + Conv3
        compute_gru(
            &model.dec_gru3_input,
            &model.dec_gru3_recurrent,
            &mut self.gru3_state,
            &buffer,
            &mut gru_scratch,
            arch,
        );
        model.dec_glu3.compute_glu(
            &mut buffer[output_index..output_index + DEC_GRU3_OUT_SIZE],
            &self.gru3_state,
            arch,
        );
        output_index += DEC_GRU3_OUT_SIZE;
        model.dec_conv_dense3.compute_dense(
            &mut conv_tmp[..DEC_CONV_DENSE3_OUT_SIZE],
            &buffer[..output_index],
            Activation::Tanh,
            arch,
        );
        init_conv1_mem(
            &mut self.conv3_state,
            DEC_CONV3_IN_SIZE,
            1,
            &mut self.initialized,
        );
        model.dec_conv3.compute_conv1d(
            &mut buffer[output_index..output_index + DEC_CONV3_OUT_SIZE],
            &mut self.conv3_state,
            &conv_tmp[..DEC_CONV_DENSE3_OUT_SIZE],
            DEC_CONV3_OUT_SIZE,
            Activation::Tanh,
            arch,
        );
        output_index += DEC_CONV3_OUT_SIZE;

        // GRU4 + GLU + Conv4
        compute_gru(
            &model.dec_gru4_input,
            &model.dec_gru4_recurrent,
            &mut self.gru4_state,
            &buffer,
            &mut gru_scratch,
            arch,
        );
        model.dec_glu4.compute_glu(
            &mut buffer[output_index..output_index + DEC_GRU4_OUT_SIZE],
            &self.gru4_state,
            arch,
        );
        output_index += DEC_GRU4_OUT_SIZE;
        model.dec_conv_dense4.compute_dense(
            &mut conv_tmp[..DEC_CONV_DENSE4_OUT_SIZE],
            &buffer[..output_index],
            Activation::Tanh,
            arch,
        );
        init_conv1_mem(
            &mut self.conv4_state,
            DEC_CONV4_IN_SIZE,
            1,
            &mut self.initialized,
        );
        model.dec_conv4.compute_conv1d(
            &mut buffer[output_index..output_index + DEC_CONV4_OUT_SIZE],
            &mut self.conv4_state,
            &conv_tmp[..DEC_CONV_DENSE4_OUT_SIZE],
            DEC_CONV4_OUT_SIZE,
            Activation::Tanh,
            arch,
        );
        output_index += DEC_CONV4_OUT_SIZE;

        // GRU5 + GLU + Conv5
        compute_gru(
            &model.dec_gru5_input,
            &model.dec_gru5_recurrent,
            &mut self.gru5_state,
            &buffer,
            &mut gru_scratch,
            arch,
        );
        model.dec_glu5.compute_glu(
            &mut buffer[output_index..output_index + DEC_GRU5_OUT_SIZE],
            &self.gru5_state,
            arch,
        );
        output_index += DEC_GRU5_OUT_SIZE;
        model.dec_conv_dense5.compute_dense(
            &mut conv_tmp[..DEC_CONV_DENSE5_OUT_SIZE],
            &buffer[..output_index],
            Activation::Tanh,
            arch,
        );
        init_conv1_mem(
            &mut self.conv5_state,
            DEC_CONV5_IN_SIZE,
            1,
            &mut self.initialized,
        );
        model.dec_conv5.compute_conv1d(
            &mut buffer[output_index..output_index + DEC_CONV5_OUT_SIZE],
            &mut self.conv5_state,
            &conv_tmp[..DEC_CONV_DENSE5_OUT_SIZE],
            DEC_CONV5_OUT_SIZE,
            Activation::Tanh,
            arch,
        );

        // Output
        model.dec_output.compute_dense(
            &mut qframe[..DEC_OUTPUT_OUT_SIZE],
            &buffer,
            Activation::Linear,
            arch,
        );
    }
}

impl Default for RdovaeDecState {
    fn default() -> Self {
        Self::new()
    }
}

/// Conditionally initialize conv state on first use.
// Upstream C: dnn/dred_rdovae_dec.c:conv1_cond_init
fn init_conv1_mem(mem: &mut [f32], len: usize, dilation: usize, init: &mut bool) {
    if !*init {
        for i in 0..dilation {
            mem[i * len..i * len + len].fill(0.0);
        }
    }
    *init = true;
}
