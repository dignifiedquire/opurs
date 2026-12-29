//! Deep packet loss concealment.
//!
//! A small network predicts the features of a lost frame, and FARGAN synthesizes the frame.
// Upstream C: `dnn/lpcnet_plc.c`, `dnn/lpcnet_private.h`

use alloc::{sync::Arc, vec, vec::Vec};
#[cfg(feature = "builtin-weights")]
use std::sync::OnceLock;

#[cfg(feature = "builtin-weights")]
use crate::dnn::{plc_data::plcmodel_arrays, weights::shared_builtin};
use crate::{
    arch::Arch,
    dnn::{
        fargan::{FARGAN_CONT_SAMPLES, Fargan, FarganState},
        features::{FeatureExtractor, NB_TOTAL_FEATURES},
        layers::{Activation, LinearLayer, compute_gru},
        pitchdnn::PitchDnn,
        spectrum::{FRAME_SIZE, NB_BANDS, NB_FEATURES, burg_cepstral_analysis},
        weights::WeightArray,
    },
};

pub(crate) const PLC_MAX_FEC: usize = 104;
const CONT_VECTORS: usize = 5;

const PLC_BUF_SIZE: usize = (CONT_VECTORS + 10) * FRAME_SIZE;

// PLC model constants from plc_data.h
const PLC_DENSE_IN_OUT_SIZE: usize = 128;
const PLC_GRU1_STATE_SIZE: usize = 192;
const PLC_GRU2_STATE_SIZE: usize = 192;

// --- PLC Model ---

/// PLC prediction model (small NN).
// Upstream C: dnn/plc_data.h:PLCModel
#[derive(Clone, Debug, Default)]
pub struct PlcModel {
    pub plc_dense_in: LinearLayer,
    pub plc_dense_out: LinearLayer,
    pub plc_gru1_input: LinearLayer,
    pub plc_gru1_recurrent: LinearLayer,
    pub plc_gru2_input: LinearLayer,
    pub plc_gru2_recurrent: LinearLayer,
}

impl PlcModel {
    /// Initializes the PLC model from weight arrays.
    // Upstream C: dnn/plc_data.c:init_plcmodel
    #[must_use]
    pub fn from_weights(arrays: &[WeightArray]) -> Option<Self> {
        Some(Self {
            plc_dense_in: LinearLayer::from_weights(
                arrays,
                "plc_dense_in_bias",
                "",
                "",
                "plc_dense_in_weights_float",
                "",
                "",
                "",
                57,
                128,
            )?,
            plc_dense_out: LinearLayer::from_weights(
                arrays,
                "plc_dense_out_bias",
                "",
                "",
                "plc_dense_out_weights_float",
                "",
                "",
                "",
                192,
                20,
            )?,
            plc_gru1_input: LinearLayer::from_weights(
                arrays,
                "plc_gru1_input_bias",
                "plc_gru1_input_subias",
                "plc_gru1_input_weights_int8",
                "plc_gru1_input_weights_float",
                "",
                "",
                "plc_gru1_input_scale",
                128,
                576,
            )?,
            plc_gru1_recurrent: LinearLayer::from_weights(
                arrays,
                "plc_gru1_recurrent_bias",
                "plc_gru1_recurrent_subias",
                "plc_gru1_recurrent_weights_int8",
                "plc_gru1_recurrent_weights_float",
                "",
                "",
                "plc_gru1_recurrent_scale",
                192,
                576,
            )?,
            plc_gru2_input: LinearLayer::from_weights(
                arrays,
                "plc_gru2_input_bias",
                "plc_gru2_input_subias",
                "plc_gru2_input_weights_int8",
                "plc_gru2_input_weights_float",
                "",
                "",
                "plc_gru2_input_scale",
                192,
                576,
            )?,
            plc_gru2_recurrent: LinearLayer::from_weights(
                arrays,
                "plc_gru2_recurrent_bias",
                "plc_gru2_recurrent_subias",
                "plc_gru2_recurrent_weights_int8",
                "plc_gru2_recurrent_weights_float",
                "",
                "",
                "plc_gru2_recurrent_scale",
                192,
                576,
            )?,
        })
    }

    /// Returns the shared built-in PLC model.
    // Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_init
    #[cfg(feature = "builtin-weights")]
    pub(crate) fn builtin() -> Option<Arc<Self>> {
        static MODEL: OnceLock<Option<Arc<PlcModel>>> = OnceLock::new();
        shared_builtin(&MODEL, plcmodel_arrays, Self::from_weights)
    }
}

// --- PLC model state ---

/// GRU states of the PLC model.
// Upstream C: dnn/lpcnet_private.h:PLCNetState
#[derive(Clone, derive_more::Debug)]
struct PlcModelState {
    #[debug(skip)]
    gru1_state: [f32; PLC_GRU1_STATE_SIZE],
    #[debug(skip)]
    gru2_state: [f32; PLC_GRU2_STATE_SIZE],
}

impl PlcModelState {
    fn new() -> Self {
        Self {
            gru1_state: [0.0; PLC_GRU1_STATE_SIZE],
            gru2_state: [0.0; PLC_GRU2_STATE_SIZE],
        }
    }
}

// --- PLC State ---

/// LPCNet PLC state: combines encoder, FARGAN, and PLC model.
// Upstream C: dnn/lpcnet_private.h:LPCNetPLCState
#[derive(Clone, derive_more::Debug)]
pub struct PlcState {
    #[debug(skip)]
    pub model: Arc<PlcModel>,
    pub fargan: FarganState,
    pub enc: FeatureExtractor,
    pub loaded: bool,

    // Fields that `reset` clears (LPCNET_PLC_RESET_START)
    #[debug(skip)]
    pub fec: Vec<Vec<f32>>,
    pub fec_read_pos: usize,
    pub fec_fill_pos: usize,
    pub fec_skip: usize,

    // Fields that `reset_state` also clears (LPCNET_PLC_RESET_STATE_START)
    pub analysis_gap: bool,
    pub analysis_pos: usize,
    pub predict_pos: usize,
    #[debug(skip)]
    pub pcm: Vec<f32>,
    pub blend: bool,
    #[debug(skip)]
    pub features: Vec<f32>,
    #[debug(skip)]
    pub cont_features: Vec<f32>,
    pub loss_count: u32,
    plc_net: PlcModelState,
    plc_bak: [PlcModelState; 2],
}

impl PlcState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            model: Arc::default(),
            fargan: FarganState::new(),
            enc: FeatureExtractor::new(),
            loaded: false,
            fec: vec![vec![0.0; NB_FEATURES]; PLC_MAX_FEC],
            fec_read_pos: 0,
            fec_fill_pos: 0,
            fec_skip: 0,
            analysis_gap: true,
            analysis_pos: PLC_BUF_SIZE,
            predict_pos: PLC_BUF_SIZE,
            pcm: vec![0.0; PLC_BUF_SIZE],
            blend: false,
            features: vec![0.0; NB_TOTAL_FEATURES],
            cont_features: vec![0.0; CONT_VECTORS * NB_FEATURES],
            loss_count: 0,
            plc_net: PlcModelState::new(),
            plc_bak: [PlcModelState::new(), PlcModelState::new()],
        }
    }

    /// Clears the queued FEC features and the concealment state, and keeps the models.
    // Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_reset
    pub fn reset(&mut self) {
        for row in &mut self.fec {
            row.fill(0.0);
        }
        self.fec_read_pos = 0;
        self.fec_fill_pos = 0;
        self.fec_skip = 0;
        self.reset_state();
    }

    /// Clears the concealment state, and keeps the models and the queued FEC features.
    // Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_reset_state
    pub(crate) fn reset_state(&mut self) {
        self.analysis_gap = true;
        self.analysis_pos = PLC_BUF_SIZE;
        self.predict_pos = PLC_BUF_SIZE;
        self.pcm.fill(0.0);
        self.blend = false;
        self.features.fill(0.0);
        self.cont_features.fill(0.0);
        self.loss_count = 0;
        self.plc_net = PlcModelState::new();
        self.plc_bak = [PlcModelState::new(), PlcModelState::new()];
        self.enc.reset();
        self.fargan.reset();
    }

    /// Replaces the PLC, FARGAN and PitchDNN models, and keeps the concealment state.
    ///
    /// Keeps the models too if `arrays` lacks one of them.
    // Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_load_model
    pub fn load_model(&mut self, arrays: &[WeightArray]) -> bool {
        let (Some(model), Some(pitchdnn), Some(fargan)) = (
            PlcModel::from_weights(arrays),
            PitchDnn::from_weights(arrays),
            Fargan::from_weights(arrays),
        ) else {
            return false;
        };
        self.model = Arc::new(model);
        self.enc.pitchdnn.model = Arc::new(pitchdnn);
        self.fargan.model = Arc::new(fargan);
        self.loaded = true;
        true
    }

    /// Installs the shared built-in PLC, FARGAN and PitchDNN models, as [`Self::load_model`] does.
    // Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_init
    #[cfg(feature = "builtin-weights")]
    pub fn load_builtin(&mut self) -> bool {
        let (Some(model), Some(pitchdnn), Some(fargan)) =
            (PlcModel::builtin(), PitchDnn::builtin(), Fargan::builtin())
        else {
            return false;
        };
        self.model = model;
        self.enc.pitchdnn.model = pitchdnn;
        self.fargan.model = fargan;
        self.loaded = true;
        true
    }

    /// Queues the FEC features of a frame.
    ///
    /// Each `None` makes one frame use the prediction before the queue is read.
    // Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_fec_add
    #[cfg(feature = "dred")]
    pub(crate) fn add_fec(&mut self, features: Option<&[f32]>) {
        match features {
            None => {
                self.fec_skip += 1;
            }
            Some(f) => {
                // A DRED packet carries at most `PLC_MAX_FEC` feature vectors, and the buffer is
                // cleared before each DRED decode.
                debug_assert!(self.fec_fill_pos < PLC_MAX_FEC);
                if let Some(slot) = self.fec.get_mut(self.fec_fill_pos) {
                    slot[..NB_FEATURES].copy_from_slice(&f[..NB_FEATURES]);
                    self.fec_fill_pos += 1;
                }
            }
        }
    }

    /// Drops the queued FEC features and the pending `None` entries of [`Self::add_fec`].
    // Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_fec_clear
    #[cfg(feature = "dred")]
    pub(crate) fn clear_fec(&mut self) {
        self.fec_read_pos = 0;
        self.fec_fill_pos = 0;
        self.fec_skip = 0;
    }

    /// Runs the PLC network on `input`, and writes the predicted features to `out`.
    // Upstream C: dnn/lpcnet_plc.c:compute_plc_pred
    fn predict_features(&mut self, out: &mut [f32], input: &[f32], arch: Arch) {
        debug_assert!(self.loaded);
        let mut tmp = [0.0f32; PLC_DENSE_IN_OUT_SIZE];
        self.model
            .plc_dense_in
            .compute_dense(&mut tmp, input, Activation::Tanh, arch);
        compute_gru(
            &self.model.plc_gru1_input,
            &self.model.plc_gru1_recurrent,
            &mut self.plc_net.gru1_state,
            &tmp,
            arch,
        );
        compute_gru(
            &self.model.plc_gru2_input,
            &self.model.plc_gru2_recurrent,
            &mut self.plc_net.gru2_state,
            &self.plc_net.gru1_state,
            arch,
        );
        self.model.plc_dense_out.compute_dense(
            out,
            &self.plc_net.gru2_state,
            Activation::Linear,
            arch,
        );
    }

    /// Reads the next FEC features, or predicts them if there are none for this frame.
    ///
    /// Returns true for FEC features.
    // Upstream C: dnn/lpcnet_plc.c:get_fec_or_pred
    fn read_fec_or_predict(&mut self, out: &mut [f32], arch: Arch) -> bool {
        if self.fec_read_pos != self.fec_fill_pos && self.fec_skip == 0 {
            out[..NB_FEATURES].copy_from_slice(&self.fec[self.fec_read_pos][..NB_FEATURES]);
            self.fec_read_pos += 1;
            // Update PLC state using FEC (without Burg features)
            let mut plc_features = [0.0f32; 2 * NB_BANDS + NB_FEATURES + 1];
            plc_features[2 * NB_BANDS..2 * NB_BANDS + NB_FEATURES]
                .copy_from_slice(&out[..NB_FEATURES]);
            plc_features[2 * NB_BANDS + NB_FEATURES] = -1.0;
            let mut discard = [0.0f32; NB_FEATURES];
            self.predict_features(&mut discard, &plc_features, arch);
            true
        } else {
            let zeros = [0.0f32; 2 * NB_BANDS + NB_FEATURES + 1];
            self.predict_features(out, &zeros, arch);
            if self.fec_skip > 0 {
                self.fec_skip -= 1;
            }
            false
        }
    }

    /// Updates the PLC state with a good (received) frame.
    // Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_update
    pub fn update(&mut self, pcm: &[i16]) {
        if self.analysis_pos >= FRAME_SIZE {
            self.analysis_pos -= FRAME_SIZE;
        } else {
            self.analysis_gap = true;
        }
        if self.predict_pos >= FRAME_SIZE {
            self.predict_pos -= FRAME_SIZE;
        }
        self.pcm.copy_within(FRAME_SIZE.., 0);
        for (dst, &src) in self.pcm[PLC_BUF_SIZE - FRAME_SIZE..]
            .iter_mut()
            .zip(pcm.iter().take(FRAME_SIZE))
        {
            *dst = f32::from(src) / 32768.0;
        }
        self.loss_count = 0;
        self.blend = false;
    }

    /// Conceals a lost frame using neural PLC.
    // Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_conceal
    pub fn conceal(&mut self, pcm: &mut [i16], arch: Arch) {
        debug_assert!(self.loaded);

        if !self.blend {
            let mut count = 0;
            if self.analysis_gap {
                self.enc.reset();
            }
            // At 0 the whole history is received audio, so the prediction starts anew.
            self.plc_net = if self.predict_pos == 0 {
                PlcModelState::new()
            } else {
                self.plc_bak[0].clone()
            };

            while self.analysis_pos + FRAME_SIZE <= PLC_BUF_SIZE {
                let mut x = [0.0f32; FRAME_SIZE];
                debug_assert!(self.analysis_pos < PLC_BUF_SIZE);
                for (i, x_i) in x.iter_mut().enumerate().take(FRAME_SIZE) {
                    *x_i = 32768.0 * self.pcm[self.analysis_pos + i];
                }
                let mut plc_features = [0.0f32; 2 * NB_BANDS + NB_FEATURES + 1];
                burg_cepstral_analysis(&mut plc_features, &x);

                self.enc.extract(&x, &mut self.features, arch);

                if (!self.analysis_gap || count > 0) && self.analysis_pos >= self.predict_pos {
                    queue_features(&mut self.cont_features, &self.features);
                    plc_features[2 * NB_BANDS..2 * NB_BANDS + NB_FEATURES]
                        .copy_from_slice(&self.features[..NB_FEATURES]);
                    plc_features[2 * NB_BANDS + NB_FEATURES] = 1.0;
                    self.plc_bak[0] = self.plc_bak[1].clone();
                    self.plc_bak[1] = self.plc_net.clone();
                    // C: compute_plc_pred(st, st->features, plc_features) — output to st->features, but discarded
                    let mut feat_discard = [0.0f32; NB_FEATURES];
                    self.predict_features(&mut feat_discard, &plc_features, arch);
                }
                self.analysis_pos += FRAME_SIZE;
                count += 1;
            }

            // The history of the vocoder needs two feature vectors past the received audio. The
            // lost frame gets a third one below.
            self.plc_bak[0] = self.plc_bak[1].clone();
            self.plc_bak[1] = self.plc_net.clone();
            let mut feat_tmp = [0.0f32; NB_FEATURES];
            self.read_fec_or_predict(&mut feat_tmp, arch);
            self.features[..NB_FEATURES].copy_from_slice(&feat_tmp);
            queue_features(&mut self.cont_features, &self.features);

            self.plc_bak[0] = self.plc_bak[1].clone();
            self.plc_bak[1] = self.plc_net.clone();
            self.read_fec_or_predict(&mut feat_tmp, arch);
            self.features[..NB_FEATURES].copy_from_slice(&feat_tmp);
            queue_features(&mut self.cont_features, &self.features);

            self.fargan.continue_from(
                &self.pcm[PLC_BUF_SIZE - FARGAN_CONT_SAMPLES..],
                &self.cont_features,
                arch,
            );
            self.analysis_gap = false;
        }

        self.plc_bak[0] = self.plc_bak[1].clone();
        self.plc_bak[1] = self.plc_net.clone();
        let mut feat_tmp = [0.0f32; NB_FEATURES];
        if self.read_fec_or_predict(&mut feat_tmp, arch) {
            self.loss_count = 0;
        } else {
            self.loss_count += 1;
        }
        self.features[..NB_FEATURES].copy_from_slice(&feat_tmp);

        // Attenuation
        let attenuated = if self.loss_count >= 10 {
            self.features[0] + ATT_TABLE[9] - 2.0 * (self.loss_count - 9) as f32
        } else {
            self.features[0] + ATT_TABLE[self.loss_count as usize]
        };
        // Upstream's `MAX16` is a ternary, so a NaN on its right side wins.
        self.features[0] = if -15.0 > attenuated {
            -15.0
        } else {
            attenuated
        };

        self.fargan.synthesize_i16(pcm, &self.features, arch);
        queue_features(&mut self.cont_features, &self.features);

        if self.analysis_pos >= FRAME_SIZE {
            self.analysis_pos -= FRAME_SIZE;
        } else {
            self.analysis_gap = true;
        }
        self.predict_pos = PLC_BUF_SIZE;
        self.pcm.copy_within(FRAME_SIZE.., 0);
        for (dst, &src) in self.pcm[PLC_BUF_SIZE - FRAME_SIZE..]
            .iter_mut()
            .zip(pcm.iter().take(FRAME_SIZE))
        {
            *dst = f32::from(src) / 32768.0;
        }
        self.blend = true;
    }
}

impl Default for PlcState {
    fn default() -> Self {
        Self::new()
    }
}

/// Queues features into the continuation feature buffer.
// Upstream C: dnn/lpcnet_plc.c:queue_features
fn queue_features(cont_features: &mut [f32], features: &[f32]) {
    cont_features.copy_within(NB_FEATURES.., 0);
    cont_features[(CONT_VECTORS - 1) * NB_FEATURES..].copy_from_slice(&features[..NB_FEATURES]);
}

/// Attenuation table for increasing loss count.
// Upstream C: dnn/lpcnet_plc.c:att_table
const ATT_TABLE: [f32; 10] = [0.0, 0.0, -0.2, -0.2, -0.4, -0.4, -0.8, -0.8, -1.6, -1.6];
