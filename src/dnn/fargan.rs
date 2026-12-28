//! FARGAN neural vocoder for speech synthesis.
//!
//! Generates audio from LPCNet features using a conditioning network
//! followed by a signal network with GRU layers and gated linear units.
// Upstream C: `dnn/fargan.c`, `dnn/fargan.h`, `dnn/fargan_data.h`

use alloc::{sync::Arc, vec, vec::Vec};
#[cfg(feature = "builtin-weights")]
use std::sync::OnceLock;

use super::{
    layers::*,
    pitchdnn::{PITCH_MAX_PERIOD, PITCH_MIN_PERIOD},
    spectrum::{FRAME_SIZE as LPCNET_FRAME_SIZE, NB_BANDS, NB_FEATURES},
    weights::WeightArray,
};
#[cfg(feature = "builtin-weights")]
use crate::dnn::{fargan_data::fargan_arrays, weights::shared_builtin};
use crate::{arch::Arch, float};

// --- Constants from fargan_data.h ---

const COND_NET_PEMBED_OUT_SIZE: usize = 12;
const COND_NET_FCONV1_IN_SIZE: usize = 64;
const COND_NET_FCONV1_OUT_SIZE: usize = 128;
const COND_NET_FCONV1_STATE_SIZE: usize = 64 * 2;
const COND_NET_FDENSE2_OUT_SIZE: usize = 320;

const SIG_NET_FWC0_CONV_OUT_SIZE: usize = 192;
const SIG_NET_FWC0_STATE_SIZE: usize = 2 * SIG_NET_INPUT_SIZE;
const SIG_NET_GRU1_OUT_SIZE: usize = 160;
const SIG_NET_GRU1_STATE_SIZE: usize = 160;
const SIG_NET_GRU2_OUT_SIZE: usize = 128;
const SIG_NET_GRU2_STATE_SIZE: usize = 128;
const SIG_NET_GRU3_OUT_SIZE: usize = 128;
const SIG_NET_GRU3_STATE_SIZE: usize = 128;
const SIG_NET_SKIP_DENSE_OUT_SIZE: usize = 128;
/// Floats in the signal network's skip connections, the input of its skip layer.
const SIG_NET_SKIP_CAT_SIZE: usize = SIG_NET_GRU1_OUT_SIZE
    + SIG_NET_GRU2_OUT_SIZE
    + SIG_NET_GRU3_OUT_SIZE
    + SIG_NET_FWC0_CONV_OUT_SIZE
    + 2 * FARGAN_SUBFRAME_SIZE;

// --- Constants from fargan.h ---

pub const FARGAN_CONT_SAMPLES: usize = 320;
pub(crate) const FARGAN_NB_SUBFRAMES: usize = 4;
pub(crate) const FARGAN_SUBFRAME_SIZE: usize = 40;
pub const FARGAN_FRAME_SIZE: usize = FARGAN_NB_SUBFRAMES * FARGAN_SUBFRAME_SIZE;
const FARGAN_COND_SIZE: usize = COND_NET_FDENSE2_OUT_SIZE / FARGAN_NB_SUBFRAMES;
const FARGAN_DEEMPHASIS: f32 = 0.85;

const SIG_NET_INPUT_SIZE: usize = FARGAN_COND_SIZE + 2 * FARGAN_SUBFRAME_SIZE + 4;

// --- Model ---

/// FARGAN model: conditioning + signal network layers.
// Upstream C: dnn/fargan_data.h:FARGAN
#[derive(Clone, Debug, Default)]
pub struct Fargan {
    pub cond_net_pembed: LinearLayer,
    pub cond_net_fdense1: LinearLayer,
    pub cond_net_fconv1: LinearLayer,
    pub cond_net_fdense2: LinearLayer,
    pub sig_net_cond_gain_dense: LinearLayer,
    pub sig_net_fwc0_conv: LinearLayer,
    pub sig_net_fwc0_glu_gate: LinearLayer,
    pub sig_net_gru1_input: LinearLayer,
    pub sig_net_gru1_recurrent: LinearLayer,
    pub sig_net_gru2_input: LinearLayer,
    pub sig_net_gru2_recurrent: LinearLayer,
    pub sig_net_gru3_input: LinearLayer,
    pub sig_net_gru3_recurrent: LinearLayer,
    pub sig_net_gru1_glu_gate: LinearLayer,
    pub sig_net_gru2_glu_gate: LinearLayer,
    pub sig_net_gru3_glu_gate: LinearLayer,
    pub sig_net_skip_glu_gate: LinearLayer,
    pub sig_net_skip_dense: LinearLayer,
    pub sig_net_sig_dense_out: LinearLayer,
    pub sig_net_gain_dense_out: LinearLayer,
}

impl Fargan {
    /// Initialize FARGAN model from weight arrays.
    // Upstream C: dnn/fargan_data.c:init_fargan
    #[must_use]
    pub(crate) fn from_weights(arrays: &[WeightArray]) -> Option<Self> {
        Some(Self {
            cond_net_pembed: LinearLayer::from_weights(
                arrays,
                "cond_net_pembed_bias",
                "",
                "",
                "cond_net_pembed_weights_float",
                "",
                "",
                "",
                224,
                12,
            )?,
            cond_net_fdense1: LinearLayer::from_weights(
                arrays,
                "cond_net_fdense1_bias",
                "",
                "",
                "cond_net_fdense1_weights_float",
                "",
                "",
                "",
                32,
                64,
            )?,
            cond_net_fconv1: LinearLayer::from_weights(
                arrays,
                "cond_net_fconv1_bias",
                "cond_net_fconv1_subias",
                "cond_net_fconv1_weights_int8",
                "cond_net_fconv1_weights_float",
                "",
                "",
                "cond_net_fconv1_scale",
                192,
                128,
            )?,
            cond_net_fdense2: LinearLayer::from_weights(
                arrays,
                "cond_net_fdense2_bias",
                "cond_net_fdense2_subias",
                "cond_net_fdense2_weights_int8",
                "cond_net_fdense2_weights_float",
                "",
                "",
                "cond_net_fdense2_scale",
                128,
                320,
            )?,
            sig_net_cond_gain_dense: LinearLayer::from_weights(
                arrays,
                "sig_net_cond_gain_dense_bias",
                "",
                "",
                "sig_net_cond_gain_dense_weights_float",
                "",
                "",
                "",
                80,
                1,
            )?,
            sig_net_fwc0_conv: LinearLayer::from_weights(
                arrays,
                "sig_net_fwc0_conv_bias",
                "sig_net_fwc0_conv_subias",
                "sig_net_fwc0_conv_weights_int8",
                "sig_net_fwc0_conv_weights_float",
                "",
                "",
                "sig_net_fwc0_conv_scale",
                328,
                192,
            )?,
            sig_net_fwc0_glu_gate: LinearLayer::from_weights(
                arrays,
                "sig_net_fwc0_glu_gate_bias",
                "sig_net_fwc0_glu_gate_subias",
                "sig_net_fwc0_glu_gate_weights_int8",
                "sig_net_fwc0_glu_gate_weights_float",
                "",
                "",
                "sig_net_fwc0_glu_gate_scale",
                192,
                192,
            )?,
            sig_net_gru1_input: LinearLayer::from_weights(
                arrays,
                "",
                "sig_net_gru1_input_subias",
                "sig_net_gru1_input_weights_int8",
                "sig_net_gru1_input_weights_float",
                "",
                "",
                "sig_net_gru1_input_scale",
                272,
                480,
            )?,
            sig_net_gru1_recurrent: LinearLayer::from_weights(
                arrays,
                "",
                "sig_net_gru1_recurrent_subias",
                "sig_net_gru1_recurrent_weights_int8",
                "sig_net_gru1_recurrent_weights_float",
                "",
                "",
                "sig_net_gru1_recurrent_scale",
                160,
                480,
            )?,
            sig_net_gru2_input: LinearLayer::from_weights(
                arrays,
                "",
                "sig_net_gru2_input_subias",
                "sig_net_gru2_input_weights_int8",
                "sig_net_gru2_input_weights_float",
                "",
                "",
                "sig_net_gru2_input_scale",
                240,
                384,
            )?,
            sig_net_gru2_recurrent: LinearLayer::from_weights(
                arrays,
                "",
                "sig_net_gru2_recurrent_subias",
                "sig_net_gru2_recurrent_weights_int8",
                "sig_net_gru2_recurrent_weights_float",
                "",
                "",
                "sig_net_gru2_recurrent_scale",
                128,
                384,
            )?,
            sig_net_gru3_input: LinearLayer::from_weights(
                arrays,
                "",
                "sig_net_gru3_input_subias",
                "sig_net_gru3_input_weights_int8",
                "sig_net_gru3_input_weights_float",
                "",
                "",
                "sig_net_gru3_input_scale",
                208,
                384,
            )?,
            sig_net_gru3_recurrent: LinearLayer::from_weights(
                arrays,
                "",
                "sig_net_gru3_recurrent_subias",
                "sig_net_gru3_recurrent_weights_int8",
                "sig_net_gru3_recurrent_weights_float",
                "",
                "",
                "sig_net_gru3_recurrent_scale",
                128,
                384,
            )?,
            sig_net_gru1_glu_gate: LinearLayer::from_weights(
                arrays,
                "sig_net_gru1_glu_gate_bias",
                "sig_net_gru1_glu_gate_subias",
                "sig_net_gru1_glu_gate_weights_int8",
                "sig_net_gru1_glu_gate_weights_float",
                "",
                "",
                "sig_net_gru1_glu_gate_scale",
                160,
                160,
            )?,
            sig_net_gru2_glu_gate: LinearLayer::from_weights(
                arrays,
                "sig_net_gru2_glu_gate_bias",
                "sig_net_gru2_glu_gate_subias",
                "sig_net_gru2_glu_gate_weights_int8",
                "sig_net_gru2_glu_gate_weights_float",
                "",
                "",
                "sig_net_gru2_glu_gate_scale",
                128,
                128,
            )?,
            sig_net_gru3_glu_gate: LinearLayer::from_weights(
                arrays,
                "sig_net_gru3_glu_gate_bias",
                "sig_net_gru3_glu_gate_subias",
                "sig_net_gru3_glu_gate_weights_int8",
                "sig_net_gru3_glu_gate_weights_float",
                "",
                "",
                "sig_net_gru3_glu_gate_scale",
                128,
                128,
            )?,
            sig_net_skip_glu_gate: LinearLayer::from_weights(
                arrays,
                "sig_net_skip_glu_gate_bias",
                "sig_net_skip_glu_gate_subias",
                "sig_net_skip_glu_gate_weights_int8",
                "sig_net_skip_glu_gate_weights_float",
                "",
                "",
                "sig_net_skip_glu_gate_scale",
                128,
                128,
            )?,
            sig_net_skip_dense: LinearLayer::from_weights(
                arrays,
                "sig_net_skip_dense_bias",
                "sig_net_skip_dense_subias",
                "sig_net_skip_dense_weights_int8",
                "sig_net_skip_dense_weights_float",
                "",
                "",
                "sig_net_skip_dense_scale",
                688,
                128,
            )?,
            sig_net_sig_dense_out: LinearLayer::from_weights(
                arrays,
                "sig_net_sig_dense_out_bias",
                "sig_net_sig_dense_out_subias",
                "sig_net_sig_dense_out_weights_int8",
                "sig_net_sig_dense_out_weights_float",
                "",
                "",
                "sig_net_sig_dense_out_scale",
                128,
                40,
            )?,
            sig_net_gain_dense_out: LinearLayer::from_weights(
                arrays,
                "sig_net_gain_dense_out_bias",
                "",
                "",
                "sig_net_gain_dense_out_weights_float",
                "",
                "",
                "",
                192,
                4,
            )?,
        })
    }

    /// Returns the shared built-in FARGAN model.
    // Upstream C: dnn/fargan.c:fargan_init
    #[cfg(feature = "builtin-weights")]
    pub(crate) fn builtin() -> Option<Arc<Self>> {
        static MODEL: OnceLock<Option<Arc<Fargan>>> = OnceLock::new();
        shared_builtin(&MODEL, fargan_arrays, Self::from_weights)
    }
}

// --- State ---

/// FARGAN synthesizer state.
// Upstream C: dnn/fargan.h:FARGANState
#[derive(Clone, derive_more::Debug)]
pub struct FarganState {
    #[debug(skip)]
    pub model: Arc<Fargan>,
    pub cont_initialized: bool,
    pub deemph_mem: f32,
    #[debug(skip)]
    pub pitch_buf: Vec<f32>,
    #[debug(skip)]
    pub cond_conv1_state: Vec<f32>,
    #[debug(skip)]
    pub fwc0_mem: Vec<f32>,
    #[debug(skip)]
    pub gru1_state: Vec<f32>,
    #[debug(skip)]
    pub gru2_state: Vec<f32>,
    #[debug(skip)]
    pub gru3_state: Vec<f32>,
    pub last_period: usize,
    /// Scratch for the skip connections.
    #[debug(skip)]
    skip_cat: Vec<f32>,
}

impl FarganState {
    #[must_use]
    pub fn new() -> Self {
        let mut st = Self {
            model: Arc::default(),
            cont_initialized: false,
            deemph_mem: 0.0,
            pitch_buf: vec![0.0; PITCH_MAX_PERIOD],
            cond_conv1_state: vec![0.0; COND_NET_FCONV1_STATE_SIZE + COND_NET_FCONV1_IN_SIZE],
            fwc0_mem: vec![0.0; SIG_NET_FWC0_STATE_SIZE + SIG_NET_INPUT_SIZE],
            gru1_state: vec![0.0; SIG_NET_GRU1_STATE_SIZE],
            gru2_state: vec![0.0; SIG_NET_GRU2_STATE_SIZE],
            gru3_state: vec![0.0; SIG_NET_GRU3_STATE_SIZE],
            last_period: 0,
            skip_cat: vec![0.0; SIG_NET_SKIP_CAT_SIZE],
        };
        let _ = st.reset_and_load_builtin();
        st
    }

    /// Initialize state like upstream `fargan_init` (including builtin auto-load when enabled).
    // Upstream C: dnn/fargan.c:fargan_init
    pub fn reset_and_load_builtin(&mut self) -> bool {
        self.reset();
        #[cfg(feature = "builtin-weights")]
        {
            match Fargan::builtin() {
                Some(model) => {
                    self.model = model;
                    true
                }
                None => false,
            }
        }
        #[cfg(not(feature = "builtin-weights"))]
        {
            true
        }
    }

    /// Replaces the model and keeps the synthesis state.
    // Upstream C: dnn/fargan.c:fargan_load_model
    #[cfg(feature = "internals")]
    pub fn load_model(&mut self, arrays: &[WeightArray]) -> bool {
        match Fargan::from_weights(arrays) {
            Some(model) => {
                self.model = Arc::new(model);
                true
            }
            None => false,
        }
    }

    /// Reset state without reloading model.
    pub fn reset(&mut self) {
        self.cont_initialized = false;
        self.deemph_mem = 0.0;
        self.pitch_buf.fill(0.0);
        self.cond_conv1_state.fill(0.0);
        self.fwc0_mem.fill(0.0);
        self.gru1_state.fill(0.0);
        self.gru2_state.fill(0.0);
        self.gru3_state.fill(0.0);
        self.last_period = 0;
    }

    /// Compute conditioning vector from features and pitch period.
    // Upstream C: dnn/fargan.c:compute_fargan_cond
    fn compute_cond(&mut self, cond: &mut [f32], features: &[f32], period: usize, arch: Arch) {
        let model = &self.model;

        // Build input: features + pitch embedding
        let mut dense_in = [0.0f32; NB_FEATURES + COND_NET_PEMBED_OUT_SIZE];
        dense_in[..NB_FEATURES].copy_from_slice(&features[..NB_FEATURES]);
        let embed_idx = period.saturating_sub(32).min(223);
        let embed_start = embed_idx * COND_NET_PEMBED_OUT_SIZE;
        let embed_end = embed_start + COND_NET_PEMBED_OUT_SIZE;
        dense_in[NB_FEATURES..NB_FEATURES + COND_NET_PEMBED_OUT_SIZE]
            .copy_from_slice(&model.cond_net_pembed.float_weights[embed_start..embed_end]);

        let mut conv1_in = [0.0f32; COND_NET_FCONV1_IN_SIZE];
        model
            .cond_net_fdense1
            .compute_dense(&mut conv1_in, &dense_in, Activation::Tanh, arch);

        let mut fdense2_in = [0.0f32; COND_NET_FCONV1_OUT_SIZE];
        model.cond_net_fconv1.compute_conv1d(
            &mut fdense2_in,
            &mut self.cond_conv1_state,
            &conv1_in,
            COND_NET_FCONV1_IN_SIZE,
            Activation::Tanh,
            arch,
        );

        model
            .cond_net_fdense2
            .compute_dense(cond, &fdense2_in, Activation::Tanh, arch);
    }

    /// Run signal network for one subframe (40 samples).
    // Upstream C: dnn/fargan.c:run_fargan_subframe
    fn synthesize_subframe(
        &mut self,
        pcm: &mut [f32],
        cond: &[f32],
        period: usize,
        gru_scratch: &mut [f32],
        arch: Arch,
    ) {
        debug_assert!(self.cont_initialized);
        let model = &self.model;

        // Gain from conditioning
        let mut gain = [0.0f32; 1];
        model
            .sig_net_cond_gain_dense
            .compute_dense(&mut gain, cond, Activation::Linear, arch);
        // C: gain = exp(gain) — float promoted to double, result truncated to float.
        let gain = float::exp(f64::from(gain[0])) as f32;
        let gain_1 = 1.0 / (1e-5 + gain);

        // Build pitch prediction and previous samples
        let mut pred = [0.0f32; FARGAN_SUBFRAME_SIZE + 4];
        let period = period as i32;
        let mut pos = PITCH_MAX_PERIOD as i32 - period - 2;
        for pred_i in pred.iter_mut().take(FARGAN_SUBFRAME_SIZE + 4) {
            let p = pos.max(0) as usize;
            *pred_i = (gain_1 * self.pitch_buf[p]).clamp(-1.0, 1.0);
            pos += 1;
            if pos == PITCH_MAX_PERIOD as i32 {
                pos -= period;
            }
        }

        let mut prev = [0.0f32; FARGAN_SUBFRAME_SIZE];
        for (i, prev_i) in prev.iter_mut().enumerate().take(FARGAN_SUBFRAME_SIZE) {
            *prev_i = (gain_1 * self.pitch_buf[PITCH_MAX_PERIOD - FARGAN_SUBFRAME_SIZE + i])
                .clamp(-1.0, 1.0);
        }

        // Build fwc0 input: cond + pred + prev
        let mut fwc0_in = [0.0f32; SIG_NET_INPUT_SIZE];
        fwc0_in[..FARGAN_COND_SIZE].copy_from_slice(&cond[..FARGAN_COND_SIZE]);
        fwc0_in[FARGAN_COND_SIZE..FARGAN_COND_SIZE + FARGAN_SUBFRAME_SIZE + 4]
            .copy_from_slice(&pred);
        fwc0_in[FARGAN_COND_SIZE + FARGAN_SUBFRAME_SIZE + 4..].copy_from_slice(&prev);

        // FWC0 conv + GLU
        let mut gru1_in = [0.0f32; SIG_NET_FWC0_CONV_OUT_SIZE + 2 * FARGAN_SUBFRAME_SIZE];
        model.sig_net_fwc0_conv.compute_conv1d(
            &mut gru1_in,
            &mut self.fwc0_mem,
            &fwc0_in,
            SIG_NET_INPUT_SIZE,
            Activation::Tanh,
            arch,
        );
        let gru1_in_glu = gru1_in;
        model.sig_net_fwc0_glu_gate.compute_glu(
            &mut gru1_in[..SIG_NET_FWC0_CONV_OUT_SIZE],
            &gru1_in_glu[..SIG_NET_FWC0_CONV_OUT_SIZE],
            arch,
        );

        // Pitch gate
        let mut pitch_gate = [0.0f32; 4];
        model.sig_net_gain_dense_out.compute_dense(
            &mut pitch_gate,
            &gru1_in,
            Activation::Sigmoid,
            arch,
        );

        // GRU1
        for i in 0..FARGAN_SUBFRAME_SIZE {
            gru1_in[SIG_NET_FWC0_CONV_OUT_SIZE + i] = pitch_gate[0] * pred[i + 2]; // SIG_NET_FWC0_GLU_GATE_OUT_SIZE == SIG_NET_FWC0_CONV_OUT_SIZE
        }
        gru1_in[SIG_NET_FWC0_CONV_OUT_SIZE + FARGAN_SUBFRAME_SIZE
            ..SIG_NET_FWC0_CONV_OUT_SIZE + 2 * FARGAN_SUBFRAME_SIZE]
            .copy_from_slice(&prev);
        compute_gru(
            &model.sig_net_gru1_input,
            &model.sig_net_gru1_recurrent,
            &mut self.gru1_state,
            &gru1_in,
            gru_scratch,
            arch,
        );

        let mut gru2_in = [0.0f32; SIG_NET_GRU1_OUT_SIZE + 2 * FARGAN_SUBFRAME_SIZE];
        model.sig_net_gru1_glu_gate.compute_glu(
            &mut gru2_in[..SIG_NET_GRU1_OUT_SIZE],
            &self.gru1_state,
            arch,
        );

        // GRU2
        for i in 0..FARGAN_SUBFRAME_SIZE {
            gru2_in[SIG_NET_GRU1_OUT_SIZE + i] = pitch_gate[1] * pred[i + 2];
        }
        gru2_in[SIG_NET_GRU1_OUT_SIZE + FARGAN_SUBFRAME_SIZE
            ..SIG_NET_GRU1_OUT_SIZE + 2 * FARGAN_SUBFRAME_SIZE]
            .copy_from_slice(&prev);
        compute_gru(
            &model.sig_net_gru2_input,
            &model.sig_net_gru2_recurrent,
            &mut self.gru2_state,
            &gru2_in,
            gru_scratch,
            arch,
        );

        let mut gru3_in = [0.0f32; SIG_NET_GRU2_OUT_SIZE + 2 * FARGAN_SUBFRAME_SIZE];
        model.sig_net_gru2_glu_gate.compute_glu(
            &mut gru3_in[..SIG_NET_GRU2_OUT_SIZE],
            &self.gru2_state,
            arch,
        );

        // GRU3
        for i in 0..FARGAN_SUBFRAME_SIZE {
            gru3_in[SIG_NET_GRU2_OUT_SIZE + i] = pitch_gate[2] * pred[i + 2];
        }
        gru3_in[SIG_NET_GRU2_OUT_SIZE + FARGAN_SUBFRAME_SIZE
            ..SIG_NET_GRU2_OUT_SIZE + 2 * FARGAN_SUBFRAME_SIZE]
            .copy_from_slice(&prev);
        compute_gru(
            &model.sig_net_gru3_input,
            &model.sig_net_gru3_recurrent,
            &mut self.gru3_state,
            &gru3_in,
            gru_scratch,
            arch,
        );

        // Skip connections: cat(gru1_glu, gru2_glu, gru3_glu, fwc0_glu, pitch_gate*pred, prev),
        // every value written below.
        let skip_cat = &mut self.skip_cat;
        skip_cat[..SIG_NET_GRU1_OUT_SIZE].copy_from_slice(&gru2_in[..SIG_NET_GRU1_OUT_SIZE]);
        skip_cat[SIG_NET_GRU1_OUT_SIZE..SIG_NET_GRU1_OUT_SIZE + SIG_NET_GRU2_OUT_SIZE]
            .copy_from_slice(&gru3_in[..SIG_NET_GRU2_OUT_SIZE]);

        let gru3_glu_start = SIG_NET_GRU1_OUT_SIZE + SIG_NET_GRU2_OUT_SIZE;
        model.sig_net_gru3_glu_gate.compute_glu(
            &mut skip_cat[gru3_glu_start..gru3_glu_start + SIG_NET_GRU3_OUT_SIZE],
            &self.gru3_state,
            arch,
        );

        let fwc0_start = gru3_glu_start + SIG_NET_GRU3_OUT_SIZE;
        skip_cat[fwc0_start..fwc0_start + SIG_NET_FWC0_CONV_OUT_SIZE]
            .copy_from_slice(&gru1_in[..SIG_NET_FWC0_CONV_OUT_SIZE]);
        let pred_start = fwc0_start + SIG_NET_FWC0_CONV_OUT_SIZE;
        for i in 0..FARGAN_SUBFRAME_SIZE {
            skip_cat[pred_start + i] = pitch_gate[3] * pred[i + 2];
        }
        skip_cat[pred_start + FARGAN_SUBFRAME_SIZE..pred_start + 2 * FARGAN_SUBFRAME_SIZE]
            .copy_from_slice(&prev);

        // Skip dense + GLU
        let mut skip_out = [0.0f32; SIG_NET_SKIP_DENSE_OUT_SIZE];
        model
            .sig_net_skip_dense
            .compute_dense(&mut skip_out, skip_cat, Activation::Tanh, arch);
        let skip_tmp = skip_out;
        model
            .sig_net_skip_glu_gate
            .compute_glu(&mut skip_out, &skip_tmp, arch);

        // Final output
        model
            .sig_net_sig_dense_out
            .compute_dense(pcm, &skip_out, Activation::Tanh, arch);
        for sample in pcm.iter_mut().take(FARGAN_SUBFRAME_SIZE) {
            *sample *= gain;
        }

        // Update pitch buffer
        self.pitch_buf.copy_within(FARGAN_SUBFRAME_SIZE.., 0);
        self.pitch_buf[PITCH_MAX_PERIOD - FARGAN_SUBFRAME_SIZE..]
            .copy_from_slice(&pcm[..FARGAN_SUBFRAME_SIZE]);

        deemphasis(pcm, &mut self.deemph_mem);
    }

    /// Initialize FARGAN from continuation context (5 feature frames + PCM).
    // Upstream C: dnn/fargan.c:fargan_cont
    pub fn continue_from(&mut self, pcm0: &[f32], features0: &[f32], arch: Arch) {
        let mut cond = [0.0f32; COND_NET_FDENSE2_OUT_SIZE];
        let mut period = 0;

        self.reset();

        // Pre-load features (5 frames)
        for i in 0..5 {
            let features = &features0[i * NB_FEATURES..];
            self.last_period = period;
            period = pitch_period(features);
            self.compute_cond(&mut cond, features, period, arch);
        }

        // Pre-emphasis on continuation PCM
        let mut x0 = [0.0f32; FARGAN_CONT_SAMPLES];
        x0[0] = 0.0;
        for i in 1..FARGAN_CONT_SAMPLES {
            x0[i] = pcm0[i] - FARGAN_DEEMPHASIS * pcm0[i - 1];
        }

        // Fill pitch buffer with last frame
        self.pitch_buf[PITCH_MAX_PERIOD - FARGAN_FRAME_SIZE..]
            .copy_from_slice(&x0[..FARGAN_FRAME_SIZE]);
        self.cont_initialized = true;

        // Run subframes with the real continuation data
        let mut gru_scratch = [0.0; 6 * SIG_NET_GRU1_STATE_SIZE];
        for i in 0..FARGAN_NB_SUBFRAMES {
            let mut dummy = [0.0f32; FARGAN_SUBFRAME_SIZE];
            self.synthesize_subframe(
                &mut dummy,
                &cond[i * FARGAN_COND_SIZE..],
                self.last_period,
                &mut gru_scratch,
                arch,
            );
            // Override pitch buffer with actual continuation data
            self.pitch_buf[PITCH_MAX_PERIOD - FARGAN_SUBFRAME_SIZE..].copy_from_slice(
                &x0[FARGAN_FRAME_SIZE + i * FARGAN_SUBFRAME_SIZE
                    ..FARGAN_FRAME_SIZE + (i + 1) * FARGAN_SUBFRAME_SIZE],
            );
        }
        self.deemph_mem = pcm0[FARGAN_CONT_SAMPLES - 1];
    }

    /// Synthesize one frame (160 samples) of float PCM from features.
    // Upstream C: dnn/fargan.c:fargan_synthesize
    pub(crate) fn synthesize(&mut self, pcm: &mut [f32], features: &[f32], arch: Arch) {
        debug_assert!(self.cont_initialized);
        let mut cond = [0.0f32; COND_NET_FDENSE2_OUT_SIZE];
        let period = pitch_period(features);
        self.compute_cond(&mut cond, features, period, arch);
        let mut gru_scratch = [0.0; 6 * SIG_NET_GRU1_STATE_SIZE];
        for subframe in 0..FARGAN_NB_SUBFRAMES {
            self.synthesize_subframe(
                &mut pcm[subframe * FARGAN_SUBFRAME_SIZE..],
                &cond[subframe * FARGAN_COND_SIZE..],
                self.last_period,
                &mut gru_scratch,
                arch,
            );
        }
        self.last_period = period;
    }

    /// Synthesize one frame (160 samples) of int16 PCM from features.
    // Upstream C: dnn/fargan.c:fargan_synthesize_int
    pub fn synthesize_i16(&mut self, pcm: &mut [i16], features: &[f32], arch: Arch) {
        let mut fpcm = [0.0f32; FARGAN_FRAME_SIZE];
        self.synthesize(&mut fpcm, features, arch);
        for (dst, &x) in pcm[..LPCNET_FRAME_SIZE].iter_mut().zip(&fpcm) {
            *dst = round_sample(x);
        }
    }
}

impl Default for FarganState {
    fn default() -> Self {
        Self::new()
    }
}

// --- Conditioning network ---

/// Returns the pitch period a feature frame selects, limited to the periods `pitch_buf` holds.
// Upstream C: dnn/fargan.c:fargan_period
fn pitch_period(features: &[f32]) -> usize {
    let octaves = (1.0 / 60.0) * ((f64::from(features[NB_BANDS]) + 1.5) * 60.0);
    let period = float::floor(0.5 + 256.0 / float::pow(2.0, octaves));
    (period as usize).clamp(PITCH_MIN_PERIOD, PITCH_MAX_PERIOD)
}

// --- De-emphasis ---

// Upstream C: dnn/fargan.c:fargan_deemphasis
fn deemphasis(pcm: &mut [f32], deemph_mem: &mut f32) {
    for sample in pcm.iter_mut().take(FARGAN_SUBFRAME_SIZE) {
        *sample += FARGAN_DEEMPHASIS * *deemph_mem;
        *deemph_mem = *sample;
    }
}

// --- Signal network subframe ---

/// Converts a sample in [-1, 1] to 16 bits.
fn round_sample(x: f32) -> i16 {
    // C adds a double `.5`, so the sum is exact.
    float::floor(0.5 + f64::from((32768.0 * x).clamp(-32767.0, 32767.0))) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_features(pitch: f32) -> [f32; NB_FEATURES] {
        let mut features = [0.0; NB_FEATURES];
        features[NB_BANDS] = pitch;
        features
    }

    #[test]
    fn fargan_period_stays_within_the_pitch_buffer() {
        assert_eq!(pitch_period(&setup_features(0.0)), 91);
        for short in [2.0, 8.0, f32::INFINITY, f32::NAN] {
            assert_eq!(pitch_period(&setup_features(short)), PITCH_MIN_PERIOD);
        }
        for long in [-2.0, -40.0, f32::NEG_INFINITY] {
            assert_eq!(pitch_period(&setup_features(long)), PITCH_MAX_PERIOD);
        }
    }

    #[test]
    fn a_sample_just_below_half_a_step_rounds_to_zero() {
        assert_eq!(round_sample(0.5f32.next_down() / 32768.0), 0);
        assert_eq!(round_sample(0.5 / 32768.0), 1);
    }

    #[cfg(feature = "builtin-weights")]
    #[test]
    fn fargan_synthesizes_from_a_pitch_feature_past_7_5() {
        let mut st = FarganState::new();
        let features0: Vec<f32> = (0..5).flat_map(|_| setup_features(8.0)).collect();
        st.continue_from(&[0.0; FARGAN_CONT_SAMPLES], &features0, Arch::default());
        let mut pcm = [0.0; FARGAN_FRAME_SIZE];
        st.synthesize(&mut pcm, &setup_features(8.0), Arch::default());
        assert!(pcm.iter().all(|x| x.is_finite()));
    }
}
