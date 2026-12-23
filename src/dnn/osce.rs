//! OSCE: Opus Speech Coding Enhancement and bandwidth extension.
//!
//! Post-processes SILK decoded frames using adaptive filtering networks.
//!
//! Upstream C: `dnn/osce.c`, `dnn/osce.h`, `dnn/osce_config.h`, `dnn/osce_structs.h`

#![allow(clippy::excessive_precision, reason = "keeps the C literals")]

use std::sync::Arc;
#[cfg(feature = "osce-dump-debug")]
use std::{fs::File, io, sync::LazyLock};

use crate::{
    arch::Arch,
    dnn::{
        osce::{
            bbwenet::{
                BBWENET_SCRATCH_SIZE, BBWENet, BBWENetState, OSCE_BWE_OUTPUT_DELAY,
                bbwenet_process_frames, init_bbwenet, reset_bbwenet_state,
            },
            features::{
                OSCE_BWE_FEATURE_DIM, OSCE_BWE_MAX_INSTAFREQ_BIN, OSCE_FEATURE_DIM,
                OSCEBWEFeatureState, OSCEFeatureState, osce_bwe_calculate_features,
                osce_calculate_features, osce_cross_fade_10ms,
            },
            lace::{LACE, LACE_SCRATCH_SIZE, LACEState, init_lace, lace_process_20ms_frame},
            nolace::{
                NOLACE_SCRATCH_SIZE, NoLACE, NoLACEState, init_nolace, nolace_process_20ms_frame,
            },
        },
        weights::{WeightArray, parse_weights},
    },
    silk::structs::{silk_decoder_control, silk_decoder_state},
};

pub(crate) mod bbwenet;
pub(crate) mod features;
pub(crate) mod lace;
pub(crate) mod nolace;

pub(crate) const OSCE_METHOD_NONE: i32 = 0;
pub(crate) const OSCE_METHOD_LACE: i32 = 1;
pub(crate) const OSCE_METHOD_NOLACE: i32 = 2;
pub(crate) const OSCE_DEFAULT_METHOD: i32 = OSCE_METHOD_NOLACE;

// ========== OSCE Extended Modes (osce.h) ==========

pub(crate) const OSCE_MODE_SILK_ONLY: i32 = 1000;
pub(crate) const OSCE_MODE_HYBRID: i32 = 1001;
pub(crate) const OSCE_MODE_CELT_ONLY: i32 = 1002;
pub(crate) const OSCE_MODE_SILK_BBWE: i32 = 1003;

/// Floats in the scratch [`osce_bwe`] takes.
pub(crate) const OSCE_BWE_SCRATCH_SIZE: usize =
    320 + 3 * 320 + 2 * OSCE_BWE_FEATURE_DIM + BBWENET_SCRATCH_SIZE;

/// Floats in the scratch [`osce_enhance_frame`] takes.
pub(crate) const OSCE_SCRATCH_SIZE: usize = if LACE_SCRATCH_SIZE > NOLACE_SCRATCH_SIZE {
    LACE_SCRATCH_SIZE
} else {
    NOLACE_SCRATCH_SIZE
};

// ========== Structs ==========

/// BWE state container (wraps BBWENetState).
///
/// Upstream C: dnn/osce_structs.h:OSCEBWEState
#[derive(Clone, Default)]
pub struct OSCEBWEState {
    pub bbwenet: BBWENetState,
}

impl OSCEBWEState {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub const ZERO: Self = Self {
        bbwenet: BBWENetState::ZERO,
    };
}

/// Combined SILK OSCE-BWE state (features + runtime state).
///
/// Upstream C: silk/structs.h:silk_OSCE_BWE_struct
#[derive(Clone, Default)]
pub struct OSCEBWE {
    pub features: OSCEBWEFeatureState,
    pub state: OSCEBWEState,
}

impl OSCEBWE {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub const ZERO: Self = Self {
        features: OSCEBWEFeatureState::ZERO,
        state: OSCEBWEState::ZERO,
    };
}

/// Top-level OSCE model container.
///
/// Upstream C: dnn/osce_structs.h:OSCEModel
#[derive(Clone, Default)]
pub struct OSCEModel {
    pub loaded: bool,
    pub lace: Option<Arc<LACE>>,
    pub nolace: Option<Arc<NoLACE>>,
    pub bbwenet: Option<Arc<BBWENet>>,
}

/// Combined OSCE state (features + method-specific runtime state).
///
/// Upstream C: silk/structs.h:silk_OSCE_struct
#[derive(Clone)]
pub(crate) struct OSCEState {
    pub features: OSCEFeatureState,
    pub lace_state: LACEState,
    pub nolace_state: NoLACEState,
    pub method: i32,
}

impl OSCEState {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub(crate) const ZERO: Self = Self {
        features: OSCEFeatureState::ZERO,
        lace_state: LACEState::ZERO,
        nolace_state: NoLACEState::ZERO,
        method: OSCE_METHOD_NONE,
    };
}

impl Default for OSCEState {
    fn default() -> Self {
        Self::ZERO
    }
}

// ========== Weight Initialization ==========

/// Load OSCE models from parsed weight arrays.
pub fn osce_load_models_from_arrays(model: &mut OSCEModel, arrays: &[WeightArray]) -> bool {
    model.lace = init_lace(arrays).map(Arc::new);
    model.nolace = init_nolace(arrays).map(Arc::new);
    model.bbwenet = init_bbwenet(arrays).map(Arc::new);
    model.loaded = model.lace.is_some() && model.nolace.is_some() && model.bbwenet.is_some();
    model.loaded
}

/// Installs the shared built-in LACE, NoLACE and BBWENet models.
///
/// Upstream C: dnn/osce.c:osce_load_models
#[cfg(feature = "builtin-weights")]
pub(crate) fn osce_load_builtin_models(model: &mut OSCEModel) -> bool {
    use crate::dnn::weights::{builtin_bbwenet, builtin_lace, builtin_nolace};

    model.lace = builtin_lace();
    model.nolace = builtin_nolace();
    model.bbwenet = builtin_bbwenet();
    model.loaded = model.lace.is_some() && model.nolace.is_some() && model.bbwenet.is_some();
    model.loaded
}

/// Load OSCE models from binary weight blob.
///
/// Upstream C: dnn/osce.c:osce_load_models
#[cfg_attr(
    not(feature = "internals"),
    allow(dead_code, reason = "used through `internals`")
)]
pub fn osce_load_models(model: &mut OSCEModel, data: &[u8]) -> bool {
    if data.is_empty() {
        #[cfg(feature = "builtin-weights")]
        {
            return osce_load_builtin_models(model);
        }
        #[cfg(not(feature = "builtin-weights"))]
        {
            return false;
        }
    }

    match parse_weights(data) {
        Some(arrays) => osce_load_models_from_arrays(model, &arrays),
        None => false,
    }
}

// ========== Reset ==========

/// Reset OSCE state for given method.
///
/// Upstream C: dnn/osce.c:osce_reset
pub(crate) fn osce_reset(state: &mut OSCEState, method: i32) {
    state.features = OSCEFeatureState::ZERO;
    match method {
        OSCE_METHOD_NONE => {}
        OSCE_METHOD_LACE => {
            state.lace_state = LACEState::ZERO;
        }
        OSCE_METHOD_NOLACE => {
            state.nolace_state = NoLACEState::ZERO;
        }
        _ => {}
    }
    state.method = method;
    state.features.reset = 2;
}

/// A debug output file, created on its first use.
#[cfg(feature = "osce-dump-debug")]
type DebugDump = LazyLock<io::Result<File>>;

/// Appends `bytes` to `dump`, or prints why that failed.
#[cfg(feature = "osce-dump-debug")]
fn append_to_dump(dump: &DebugDump, bytes: &[u8]) {
    use std::io::Write;

    let result = dump
        .as_ref()
        .map_err(ToString::to_string)
        .and_then(|mut file| file.write_all(bytes).map_err(|e| e.to_string()));
    if let Err(error) = result {
        eprintln!("OSCE debug dump: {error}");
    }
}

/// Enhance one decoded SILK frame using OSCE (LACE or NoLACE).
///
/// Upstream C: dnn/osce.c:osce_enhance_frame
pub(crate) fn osce_enhance_frame(
    model: &OSCEModel,
    ps_dec: &mut silk_decoder_state,
    ps_dec_ctrl: &silk_decoder_control,
    xq: &mut [i16],
    num_bits: i32,
    scratch: &mut [f32],
    arch: Arch,
) {
    // Enhancement only implemented for 20 ms frame at 16kHz
    if ps_dec.fs_k_hz != 16 || ps_dec.nb_subfr != 4 {
        let method = ps_dec.osce.method;
        osce_reset(&mut ps_dec.osce, method);
        return;
    }

    let mut features = [0.0f32; 4 * OSCE_FEATURE_DIM];
    let mut numbits = [0.0f32; 2];
    let mut periods = [0i32; 4];

    // Build pred_coef_q12 slices for feature extraction
    let pred_coef_refs: [&[i16]; 2] =
        [&ps_dec_ctrl.pred_coef_q12[0], &ps_dec_ctrl.pred_coef_q12[1]];

    osce_calculate_features(
        &mut ps_dec.osce.features,
        ps_dec.nb_subfr,
        ps_dec.lpc_order,
        ps_dec.indices.signal_type as i32,
        &pred_coef_refs,
        &ps_dec_ctrl.pitch_l,
        &ps_dec_ctrl.ltpcoef_q14,
        &ps_dec_ctrl.gains_q16,
        xq,
        num_bits,
        &mut features,
        &mut numbits,
        &mut periods,
    );

    // Scale input to float [-1, 1]
    let mut in_buffer = [0.0f32; 320];
    for i in 0..320 {
        in_buffer[i] = xq[i] as f32 * (1.0 / 32768.0);
    }

    #[cfg(feature = "osce-dump-debug")]
    {
        static FEAT_FILE: DebugDump = DebugDump::new(|| File::create("/tmp/osce_rs_features.bin"));
        static NB_FILE: DebugDump = DebugDump::new(|| File::create("/tmp/osce_rs_numbits.bin"));
        static PER_FILE: DebugDump = DebugDump::new(|| File::create("/tmp/osce_rs_periods.bin"));
        append_to_dump(&FEAT_FILE, bytemuck::cast_slice(&features));
        append_to_dump(&NB_FILE, bytemuck::cast_slice(&numbits));
        append_to_dump(&PER_FILE, bytemuck::cast_slice(&periods));
    }

    let method = if model.loaded {
        ps_dec.osce.method
    } else {
        OSCE_METHOD_NONE
    };

    let mut out_buffer = [0.0f32; 320];
    match method {
        OSCE_METHOD_LACE => {
            if let Some(ref lace) = model.lace {
                lace_process_20ms_frame(
                    lace,
                    &mut ps_dec.osce.lace_state,
                    &mut out_buffer,
                    &in_buffer,
                    &features,
                    &numbits,
                    &periods,
                    scratch,
                    arch,
                );
            } else {
                out_buffer.copy_from_slice(&in_buffer);
            }
        }
        OSCE_METHOD_NOLACE => {
            if let Some(ref nolace) = model.nolace {
                nolace_process_20ms_frame(
                    nolace,
                    &mut ps_dec.osce.nolace_state,
                    &mut out_buffer,
                    &in_buffer,
                    &features,
                    &numbits,
                    &periods,
                    scratch,
                    arch,
                );
            } else {
                out_buffer.copy_from_slice(&in_buffer);
            }
        }
        _ => {
            out_buffer.copy_from_slice(&in_buffer);
        }
    }

    #[cfg(feature = "osce-dump-debug")]
    {
        static IN_F: DebugDump = DebugDump::new(|| File::create("/tmp/osce_rs_in_buffer.bin"));
        static OUT_F: DebugDump = DebugDump::new(|| File::create("/tmp/osce_rs_out_buffer.bin"));
        append_to_dump(&IN_F, bytemuck::cast_slice(&in_buffer));
        append_to_dump(&OUT_F, bytemuck::cast_slice(&out_buffer));
    }

    // Cross-fade / bypass on reset (upstream C: osce.c lines 1031-1041)
    if ps_dec.osce.features.reset > 1 {
        out_buffer.copy_from_slice(&in_buffer);
        ps_dec.osce.features.reset -= 1;
    } else if ps_dec.osce.features.reset == 1 {
        osce_cross_fade_10ms(&mut out_buffer, &in_buffer, 320);
        ps_dec.osce.features.reset = 0;
    }

    // Scale output back to i16
    // C uses float2int(tmp) = lrintf(tmp) — round-to-nearest-even
    for i in 0..320 {
        let tmp = 32768.0f32 * out_buffer[i];
        xq[i] = tmp.clamp(-32767.0, 32767.0).round_ties_even() as i16;
    }
}

/// Reset OSCE BWE state.
///
/// Upstream C: dnn/osce.c:osce_bwe_reset
pub fn osce_bwe_reset(h_osce_bwe: &mut OSCEBWE) {
    *h_osce_bwe = OSCEBWE::ZERO;
    // "weird python initialization: Fix eventually!" — matches C
    for k in 0..=OSCE_BWE_MAX_INSTAFREQ_BIN {
        h_osce_bwe.features.last_spec[2 * k] = 1e-9;
    }
    reset_bbwenet_state(&mut h_osce_bwe.state.bbwenet);
}

/// Top-level BWE function: extract features, run BBWENet, scale/delay output.
///
/// Upstream C: dnn/osce.c:osce_bwe
pub(crate) fn osce_bwe(
    model: &OSCEModel,
    h_osce_bwe: &mut OSCEBWE,
    xq48: &mut [i16],
    xq16: &[i16],
    xq16_len: usize,
    scratch: &mut [f32],
    arch: Arch,
) {
    debug_assert!(xq16_len == 160 || xq16_len == 320);

    let Some(bbwenet) = &model.bbwenet else {
        return;
    };

    let num_frames = xq16_len / 160;
    let (in_buffer, rest) = scratch.split_at_mut(320);
    let (out_buffer, rest) = rest.split_at_mut(3 * 320);
    let (features, bbwenet_scratch) = rest.split_at_mut(2 * OSCE_BWE_FEATURE_DIM);
    in_buffer.fill(0.0);
    out_buffer.fill(0.0);
    features.fill(0.0);

    // Scale input to float [-1, 1]
    let in_buffer = &mut in_buffer[..xq16_len];
    for i in 0..xq16_len {
        in_buffer[i] = xq16[i] as f32 * (1.0 / 32768.0);
    }

    // Calculate features
    osce_bwe_calculate_features(&mut h_osce_bwe.features, features, xq16, xq16_len);

    // Process frames through BBWENet
    let out_len = 3 * xq16_len;
    let out_buffer = &mut out_buffer[..out_len];
    bbwenet_process_frames(
        bbwenet,
        &mut h_osce_bwe.state.bbwenet,
        out_buffer,
        in_buffer,
        features,
        num_frames,
        bbwenet_scratch,
        arch,
    );

    // Scale and delay output
    // Copy delayed samples from previous call
    xq48[..OSCE_BWE_OUTPUT_DELAY].copy_from_slice(&h_osce_bwe.state.bbwenet.output_buffer);

    // Convert float output to i16 with clipping
    for i in 0..out_len - OSCE_BWE_OUTPUT_DELAY {
        let tmp = 32768.0f32 * out_buffer[i];
        let tmp = tmp.clamp(-32767.0, 32767.0);
        // C uses float2int(tmp) = lrintf(tmp) — round-to-nearest-even
        xq48[i + OSCE_BWE_OUTPUT_DELAY] = tmp.round_ties_even() as i16;
    }

    // Save tail samples for next call's delay
    for i in 0..OSCE_BWE_OUTPUT_DELAY {
        let tmp = 32768.0f32 * out_buffer[out_len - OSCE_BWE_OUTPUT_DELAY + i];
        let tmp = tmp.clamp(-32767.0, 32767.0);
        h_osce_bwe.state.bbwenet.output_buffer[i] = tmp.round_ties_even() as i16;
    }
}
