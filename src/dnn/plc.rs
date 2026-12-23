//! Deep packet loss concealment.
//!
//! A small network predicts the features of a lost frame, and FARGAN synthesizes the frame.
//!
//! Upstream C: `dnn/lpcnet_plc.c`, `dnn/lpcnet_private.h`

use std::sync::Arc;
#[cfg(feature = "builtin-weights")]
use std::sync::OnceLock;

#[cfg(feature = "builtin-weights")]
use crate::dnn::{plc_data::plcmodel_arrays, weights::shared_builtin};
use crate::{
    arch::Arch,
    dnn::{
        fargan::{FARGAN_CONT_SAMPLES, FarganState, fargan_cont, fargan_synthesize_int},
        features::{
            FeatureExtractor, NB_TOTAL_FEATURES, lpcnet_compute_single_frame_features_float,
        },
        layers::{
            ACTIVATION_LINEAR, ACTIVATION_TANH, LinearLayer, compute_generic_dense, compute_gru,
        },
        spectrum::{FRAME_SIZE, NB_BANDS, NB_FEATURES, burg_cepstral_analysis},
        weights::{WeightArray, parse_weights},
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
///
/// Upstream C: dnn/plc_data.h:PLCModel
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
    /// Initialize PLC model from weight arrays.
    ///
    /// Upstream C: dnn/plc_data.c:init_plcmodel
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
    ///
    /// Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_init
    #[cfg(feature = "builtin-weights")]
    pub(crate) fn builtin() -> Option<Arc<Self>> {
        static MODEL: OnceLock<Option<Arc<PlcModel>>> = OnceLock::new();
        shared_builtin(&MODEL, plcmodel_arrays, Self::from_weights)
    }
}

// --- PLCNet state (GRU states for the PLC model) ---

#[derive(Clone)]
struct PlcModelState {
    gru1_state: [f32; PLC_GRU1_STATE_SIZE],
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
///
/// Upstream C: dnn/lpcnet_private.h:LPCNetPLCState
#[derive(Clone)]
pub struct PlcState {
    pub model: Arc<PlcModel>,
    pub fargan: FarganState,
    pub enc: FeatureExtractor,
    pub loaded: bool,

    // Fields that get reset (LPCNET_PLC_RESET_START)
    pub fec: Vec<Vec<f32>>,
    pub analysis_gap: bool,
    pub fec_read_pos: usize,
    pub fec_fill_pos: usize,
    pub fec_skip: usize,
    pub analysis_pos: usize,
    pub predict_pos: usize,
    pub pcm: Vec<f32>,
    pub blend: i32,
    pub features: Vec<f32>,
    pub cont_features: Vec<f32>,
    pub loss_count: i32,
    plc_net: PlcModelState,
    plc_bak: [PlcModelState; 2],
}

impl Default for PlcState {
    fn default() -> Self {
        Self::new()
    }
}

impl PlcState {
    pub fn new() -> Self {
        Self {
            model: Arc::default(),
            fargan: FarganState::new(),
            enc: FeatureExtractor::new(),
            loaded: false,
            fec: vec![vec![0.0; NB_FEATURES]; PLC_MAX_FEC],
            analysis_gap: true,
            fec_read_pos: 0,
            fec_fill_pos: 0,
            fec_skip: 0,
            analysis_pos: PLC_BUF_SIZE,
            predict_pos: PLC_BUF_SIZE,
            pcm: vec![0.0; PLC_BUF_SIZE],
            blend: 0,
            features: vec![0.0; NB_TOTAL_FEATURES],
            cont_features: vec![0.0; CONT_VECTORS * NB_FEATURES],
            loss_count: 0,
            plc_net: PlcModelState::new(),
            plc_bak: [PlcModelState::new(), PlcModelState::new()],
        }
    }

    /// Reset PLC state (preserves model weights and FARGAN state).
    ///
    /// Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_reset
    pub fn reset(&mut self) {
        for row in &mut self.fec {
            row.fill(0.0);
        }
        self.analysis_gap = true;
        self.fec_read_pos = 0;
        self.fec_fill_pos = 0;
        self.fec_skip = 0;
        self.analysis_pos = PLC_BUF_SIZE;
        self.predict_pos = PLC_BUF_SIZE;
        self.pcm.fill(0.0);
        self.blend = 0;
        self.features.fill(0.0);
        self.cont_features.fill(0.0);
        self.loss_count = 0;
        self.plc_net = PlcModelState::new();
        self.plc_bak = [PlcModelState::new(), PlcModelState::new()];
        self.enc.init();
    }

    /// Load model weights.
    ///
    /// Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_load_model
    pub fn load_model(&mut self, arrays: &[WeightArray]) -> bool {
        let Some(model) = PlcModel::from_weights(arrays) else {
            return false;
        };
        self.model = Arc::new(model);
        if !self.enc.load_model(arrays) {
            return false;
        }
        if !self.fargan.init(arrays) {
            return false;
        }
        self.loaded = true;
        true
    }

    /// Installs the shared built-in PLC, FARGAN and PitchDNN models, as [`Self::load_model`]
    /// does for parsed arrays.
    ///
    /// Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_init
    #[cfg(feature = "builtin-weights")]
    pub fn load_builtin(&mut self) -> bool {
        use crate::dnn::{fargan::Fargan, pitchdnn::PitchDnn};

        let (Some(model), Some(pitchdnn), Some(fargan)) =
            (PlcModel::builtin(), PitchDnn::builtin(), Fargan::builtin())
        else {
            return false;
        };
        self.model = model;
        self.enc.pitchdnn.set_model(pitchdnn);
        self.fargan.model = fargan;
        self.fargan.reset();
        self.loaded = true;
        true
    }

    /// Load model from binary weight blob.
    ///
    /// Upstream C: dnn/lpcnet.h:lpcnet_plc_load_model
    #[cfg_attr(
        not(feature = "internals"),
        allow(dead_code, reason = "used through `internals`")
    )]
    pub fn load_model_blob(&mut self, data: &[u8]) -> bool {
        match parse_weights(data) {
            Some(arrays) => self.load_model(&arrays),
            None => false,
        }
    }
}

/// Add FEC features to the PLC state.
///
/// Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_fec_add
#[cfg(feature = "dred")]
pub(crate) fn lpcnet_plc_fec_add(st: &mut PlcState, features: Option<&[f32]>) {
    match features {
        None => {
            st.fec_skip += 1;
        }
        Some(f) => {
            // A DRED packet carries at most `PLC_MAX_FEC` feature vectors, and the buffer is
            // cleared before each DRED decode.
            debug_assert!(st.fec_fill_pos < PLC_MAX_FEC);
            if let Some(slot) = st.fec.get_mut(st.fec_fill_pos) {
                slot[..NB_FEATURES].copy_from_slice(&f[..NB_FEATURES]);
                st.fec_fill_pos += 1;
            }
        }
    }
}

/// Clear FEC buffer.
///
/// Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_fec_clear
#[cfg(feature = "dred")]
pub(crate) fn lpcnet_plc_fec_clear(st: &mut PlcState) {
    st.fec_read_pos = 0;
    st.fec_fill_pos = 0;
    st.fec_skip = 0;
}

/// Compute PLC prediction from features.
fn compute_plc_pred(st: &mut PlcState, out: &mut [f32], input: &[f32], arch: Arch) {
    debug_assert!(st.loaded);
    let mut tmp = [0.0f32; PLC_DENSE_IN_OUT_SIZE];
    compute_generic_dense(
        &st.model.plc_dense_in,
        &mut tmp,
        input,
        ACTIVATION_TANH,
        arch,
    );
    compute_gru(
        &st.model.plc_gru1_input,
        &st.model.plc_gru1_recurrent,
        &mut st.plc_net.gru1_state,
        &tmp,
        arch,
    );
    compute_gru(
        &st.model.plc_gru2_input,
        &st.model.plc_gru2_recurrent,
        &mut st.plc_net.gru2_state,
        &st.plc_net.gru1_state,
        arch,
    );
    compute_generic_dense(
        &st.model.plc_dense_out,
        out,
        &st.plc_net.gru2_state,
        ACTIVATION_LINEAR,
        arch,
    );
}

/// Try to get FEC features, or fall back to prediction.
///
/// Returns true if FEC was available.
fn get_fec_or_pred(st: &mut PlcState, out: &mut [f32], arch: Arch) -> bool {
    if st.fec_read_pos != st.fec_fill_pos && st.fec_skip == 0 {
        out[..NB_FEATURES].copy_from_slice(&st.fec[st.fec_read_pos][..NB_FEATURES]);
        st.fec_read_pos += 1;
        // Update PLC state using FEC (without Burg features)
        let mut plc_features = [0.0f32; 2 * NB_BANDS + NB_FEATURES + 1];
        plc_features[2 * NB_BANDS..2 * NB_BANDS + NB_FEATURES].copy_from_slice(&out[..NB_FEATURES]);
        plc_features[2 * NB_BANDS + NB_FEATURES] = -1.0;
        let mut discard = [0.0f32; NB_FEATURES];
        compute_plc_pred(st, &mut discard, &plc_features, arch);
        true
    } else {
        let zeros = [0.0f32; 2 * NB_BANDS + NB_FEATURES + 1];
        compute_plc_pred(st, out, &zeros, arch);
        if st.fec_skip > 0 {
            st.fec_skip -= 1;
        }
        false
    }
}

/// Queue features into the continuation feature buffer.
fn queue_features(cont_features: &mut [f32], features: &[f32]) {
    cont_features.copy_within(NB_FEATURES.., 0);
    cont_features[(CONT_VECTORS - 1) * NB_FEATURES..].copy_from_slice(&features[..NB_FEATURES]);
}

/// Update PLC state with a good (received) frame.
///
/// Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_update
pub fn lpcnet_plc_update(st: &mut PlcState, pcm: &[i16]) {
    if st.analysis_pos >= FRAME_SIZE {
        st.analysis_pos -= FRAME_SIZE;
    } else {
        st.analysis_gap = true;
    }
    if st.predict_pos >= FRAME_SIZE {
        st.predict_pos -= FRAME_SIZE;
    }
    st.pcm.copy_within(FRAME_SIZE.., 0);
    for (dst, &src) in st.pcm[PLC_BUF_SIZE - FRAME_SIZE..]
        .iter_mut()
        .zip(pcm.iter().take(FRAME_SIZE))
    {
        *dst = src as f32 / 32768.0;
    }
    st.loss_count = 0;
    st.blend = 0;
}

/// Attenuation table for increasing loss count.
const ATT_TABLE: [f32; 10] = [0.0, 0.0, -0.2, -0.2, -0.4, -0.4, -0.8, -0.8, -1.6, -1.6];

/// Conceal a lost frame using neural PLC.
///
/// Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_conceal
pub fn lpcnet_plc_conceal(st: &mut PlcState, pcm: &mut [i16], arch: Arch) {
    debug_assert!(st.loaded);

    if st.blend == 0 {
        let mut count = 0;
        st.plc_net = st.plc_bak[0].clone();

        while st.analysis_pos + FRAME_SIZE <= PLC_BUF_SIZE {
            let mut x = [0.0f32; FRAME_SIZE];
            debug_assert!(st.analysis_pos < PLC_BUF_SIZE);
            for (i, x_i) in x.iter_mut().enumerate().take(FRAME_SIZE) {
                *x_i = 32768.0 * st.pcm[st.analysis_pos + i];
            }
            let mut plc_features = [0.0f32; 2 * NB_BANDS + NB_FEATURES + 1];
            burg_cepstral_analysis(&mut plc_features, &x);

            lpcnet_compute_single_frame_features_float(&mut st.enc, &x, &mut st.features, arch);

            if (!st.analysis_gap || count > 0) && st.analysis_pos >= st.predict_pos {
                queue_features(&mut st.cont_features, &st.features);
                plc_features[2 * NB_BANDS..2 * NB_BANDS + NB_FEATURES]
                    .copy_from_slice(&st.features[..NB_FEATURES]);
                plc_features[2 * NB_BANDS + NB_FEATURES] = 1.0;
                st.plc_bak[0] = st.plc_bak[1].clone();
                st.plc_bak[1] = st.plc_net.clone();
                // C: compute_plc_pred(st, st->features, plc_features) — output to st->features, but discarded
                let mut feat_discard = [0.0f32; NB_FEATURES];
                compute_plc_pred(st, &mut feat_discard, &plc_features, arch);
            }
            st.analysis_pos += FRAME_SIZE;
            count += 1;
        }

        // Two prediction steps
        st.plc_bak[0] = st.plc_bak[1].clone();
        st.plc_bak[1] = st.plc_net.clone();
        let mut feat_tmp = [0.0f32; NB_FEATURES];
        get_fec_or_pred(st, &mut feat_tmp, arch);
        st.features[..NB_FEATURES].copy_from_slice(&feat_tmp);
        queue_features(&mut st.cont_features, &st.features);

        st.plc_bak[0] = st.plc_bak[1].clone();
        st.plc_bak[1] = st.plc_net.clone();
        get_fec_or_pred(st, &mut feat_tmp, arch);
        st.features[..NB_FEATURES].copy_from_slice(&feat_tmp);
        queue_features(&mut st.cont_features, &st.features);

        fargan_cont(
            &mut st.fargan,
            &st.pcm[PLC_BUF_SIZE - FARGAN_CONT_SAMPLES..],
            &st.cont_features,
            arch,
        );
        st.analysis_gap = false;
    }

    st.plc_bak[0] = st.plc_bak[1].clone();
    st.plc_bak[1] = st.plc_net.clone();
    let mut feat_tmp = [0.0f32; NB_FEATURES];
    if get_fec_or_pred(st, &mut feat_tmp, arch) {
        st.loss_count = 0;
    } else {
        st.loss_count += 1;
    }
    st.features[..NB_FEATURES].copy_from_slice(&feat_tmp);

    // Attenuation
    if st.loss_count >= 10 {
        st.features[0] =
            (-15.0f32).max(st.features[0] + ATT_TABLE[9] - 2.0 * (st.loss_count - 9) as f32);
    } else {
        st.features[0] = (-15.0f32).max(st.features[0] + ATT_TABLE[st.loss_count as usize]);
    }

    fargan_synthesize_int(&mut st.fargan, pcm, &st.features, arch);
    queue_features(&mut st.cont_features, &st.features);

    if st.analysis_pos >= FRAME_SIZE {
        st.analysis_pos -= FRAME_SIZE;
    } else {
        st.analysis_gap = true;
    }
    st.predict_pos = PLC_BUF_SIZE;
    st.pcm.copy_within(FRAME_SIZE.., 0);
    for (dst, &src) in st.pcm[PLC_BUF_SIZE - FRAME_SIZE..]
        .iter_mut()
        .zip(pcm.iter().take(FRAME_SIZE))
    {
        *dst = src as f32 / 32768.0;
    }
    st.blend = 1;
}
