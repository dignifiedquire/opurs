//! OSCE: Opus Speech Coding Enhancement and bandwidth extension.
//!
//! Post-processes SILK decoded frames using adaptive filtering networks.
// Upstream C: `dnn/osce.c`, `dnn/osce.h`, `dnn/osce_config.h`, `dnn/osce_structs.h`

#![allow(clippy::excessive_precision, reason = "keeps the C literals")]

#[cfg(feature = "osce-dump-debug")]
use alloc::string::ToString;
use alloc::sync::Arc;
use core::array;
#[cfg(feature = "osce-dump-debug")]
use std::{eprintln, fs::File, io, sync::LazyLock};

use crate::{
    arch::Arch,
    celt::float_cast::float2int,
    dnn::{
        osce::{
            bbwenet::{BBWENET_SCRATCH_SIZE, BbweNet, BbweNetState, OSCE_BWE_OUTPUT_DELAY},
            features::{
                OSCE_BWE_FEATURE_DIM, OSCE_BWE_MAX_INSTAFREQ_BIN, OSCE_FEATURE_DIM,
                OsceBweFeatureState, OsceFeatureState, cross_fade_10ms,
            },
            lace::{LACE_SCRATCH_SIZE, Lace, LaceState},
            nolace::{NOLACE_SCRATCH_SIZE, NoLace, NoLaceState},
        },
        weights::WeightArray,
    },
    silk::decoder_state::{DecoderFrameParams, DecoderState},
};

pub(crate) mod bbwenet;
pub(crate) mod features;
pub(crate) mod lace;
pub(crate) mod nolace;

/// Model that enhances decoded SILK frames.
// Upstream C: dnn/osce.h:OSCE_METHOD_NONE
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum OsceMethod {
    None,
    Lace,
    NoLace,
}

impl OsceMethod {
    // Upstream C: dnn/osce.h:OSCE_DEFAULT_METHOD
    pub(crate) const DEFAULT: Self = Self::NoLace;
}

/// Mode of a frame, with the bandwidth extension as a mode of its own.
// Upstream C: dnn/osce.h:OSCE_MODE_SILK_ONLY
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum OsceMode {
    SilkOnly,
    Hybrid,
    CeltOnly,
    SilkBbwe,
}

/// Floats in the scratch [`OsceModel::extend_bandwidth`] takes.
pub(crate) const OSCE_BWE_SCRATCH_SIZE: usize =
    320 + 3 * 320 + 2 * OSCE_BWE_FEATURE_DIM + BBWENET_SCRATCH_SIZE;

/// Floats in the scratch [`OsceModel::enhance_frame`] takes.
pub(crate) const OSCE_SCRATCH_SIZE: usize = if LACE_SCRATCH_SIZE > NOLACE_SCRATCH_SIZE {
    LACE_SCRATCH_SIZE
} else {
    NOLACE_SCRATCH_SIZE
};

// ========== Structs ==========

/// Combined SILK OSCE-BWE state (features + runtime state).
// Upstream C: silk/structs.h:silk_OSCE_BWE_struct
#[derive(Clone, Debug, Default)]
pub struct OsceBweState {
    pub features: OsceBweFeatureState,
    pub state: BbweNetState,
}

impl OsceBweState {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub const ZERO: Self = Self {
        features: OsceBweFeatureState::ZERO,
        state: BbweNetState::ZERO,
    };

    /// Reset OSCE BWE state.
    // Upstream C: dnn/osce.c:osce_bwe_reset
    pub fn reset(&mut self) {
        *self = Self::ZERO;
        // This is the spectrum `calculate_features` stores for a silent frame.
        for k in 0..=OSCE_BWE_MAX_INSTAFREQ_BIN {
            self.features.last_spec[2 * k] = 1e-9;
        }
        self.state.reset();
    }
}

/// Top-level OSCE model container.
// Upstream C: dnn/osce_structs.h:OSCEModel
#[derive(Clone, Default, derive_more::Debug)]
pub struct OsceModel {
    pub loaded: bool,
    #[debug(skip)]
    pub lace: Option<Arc<Lace>>,
    #[debug(skip)]
    pub nolace: Option<Arc<NoLace>>,
    #[debug(skip)]
    pub bbwenet: Option<Arc<BbweNet>>,
}

impl OsceModel {
    /// Loads the OSCE models from parsed weight arrays.
    // Upstream C: dnn/osce.c:osce_load_models
    pub fn load_model(&mut self, arrays: &[WeightArray]) -> bool {
        self.lace = Lace::from_weights(arrays).map(Arc::new);
        self.nolace = NoLace::from_weights(arrays).map(Arc::new);
        self.bbwenet = BbweNet::from_weights(arrays).map(Arc::new);
        self.loaded = self.lace.is_some() && self.nolace.is_some() && self.bbwenet.is_some();
        self.loaded
    }

    /// Installs the shared built-in LACE, NoLACE and BBWENet models.
    // Upstream C: dnn/osce.c:osce_load_models
    #[cfg(feature = "builtin-weights")]
    pub(crate) fn load_builtin(&mut self) -> bool {
        self.lace = Lace::builtin();
        self.nolace = NoLace::builtin();
        self.bbwenet = BbweNet::builtin();
        self.loaded = self.lace.is_some() && self.nolace.is_some() && self.bbwenet.is_some();
        self.loaded
    }

    /// Enhances one decoded SILK frame using OSCE (LACE or NoLACE).
    ///
    /// `num_bits` is the size of the SILK payload in bits. Enhancement is only
    /// implemented for 20 ms frames at 16 kHz, and any other frame resets the
    /// state.
    // Upstream C: dnn/osce.c:osce_enhance_frame
    pub(crate) fn enhance_frame(
        &self,
        ps_dec: &mut DecoderState,
        ps_dec_ctrl: &DecoderFrameParams,
        xq: &mut [i16],
        num_bits: i32,
        scratch: &mut [f32],
        arch: Arch,
    ) {
        // Enhancement only implemented for 20 ms frame at 16kHz
        if ps_dec.fs_khz != 16 || ps_dec.nb_subfr != 4 {
            let method = ps_dec.osce.method;
            ps_dec.osce.reset(method);
            return;
        }
        // C computes the features here too. Switching the method on clears them, so nothing reads them.
        if ps_dec.osce.method == OsceMethod::None {
            for x in &mut xq[..320] {
                *x = (*x).max(-i16::MAX);
            }
            return;
        }

        let mut features = [0.0f32; 4 * OSCE_FEATURE_DIM];
        let mut numbits = [0.0f32; 2];
        let mut periods = [0; 4];

        // Build pred_coef_q12 slices for feature extraction
        let pred_coef_refs: [&[i16]; 2] =
            [&ps_dec_ctrl.pred_coef_q12[0], &ps_dec_ctrl.pred_coef_q12[1]];

        ps_dec.osce.features.calculate_features(
            ps_dec.nb_subfr,
            ps_dec.lpc_order,
            ps_dec.indices.signal_type,
            &pred_coef_refs,
            &ps_dec_ctrl.pitch_l,
            &ps_dec_ctrl.ltp_coef_q14,
            &ps_dec_ctrl.gains_q16,
            xq,
            num_bits,
            &mut features,
            &mut numbits,
            &mut periods,
        );

        // Scale input to float [-1, 1]
        let in_buffer: [f32; 320] = array::from_fn(|i| f32::from(xq[i]) * (1.0 / 32768.0));

        #[cfg(feature = "osce-dump-debug")]
        {
            static FEAT_FILE: DebugDump =
                DebugDump::new(|| File::create("/tmp/osce_rs_features.bin"));
            static NB_FILE: DebugDump = DebugDump::new(|| File::create("/tmp/osce_rs_numbits.bin"));
            static PER_FILE: DebugDump =
                DebugDump::new(|| File::create("/tmp/osce_rs_periods.bin"));
            append_to_dump(&FEAT_FILE, bytemuck::cast_slice(&features));
            append_to_dump(&NB_FILE, bytemuck::cast_slice(&numbits));
            append_to_dump(
                &PER_FILE,
                bytemuck::cast_slice(&periods.map(|period| period as i32)),
            );
        }

        let method = if self.loaded {
            ps_dec.osce.method
        } else {
            OsceMethod::None
        };

        let mut out_buffer = [0.0f32; 320];
        match method {
            OsceMethod::Lace => {
                if let Some(ref lace) = self.lace {
                    ps_dec.osce.lace_state.process_20ms_frame(
                        lace,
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
            OsceMethod::NoLace => {
                if let Some(ref nolace) = self.nolace {
                    ps_dec.osce.nolace_state.process_20ms_frame(
                        nolace,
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
            static OUT_F: DebugDump =
                DebugDump::new(|| File::create("/tmp/osce_rs_out_buffer.bin"));
            append_to_dump(&IN_F, bytemuck::cast_slice(&in_buffer));
            append_to_dump(&OUT_F, bytemuck::cast_slice(&out_buffer));
        }

        // Cross-fade / bypass on reset (upstream C: osce.c lines 1031-1041)
        if ps_dec.osce.features.reset > 1 {
            out_buffer.copy_from_slice(&in_buffer);
            ps_dec.osce.features.reset -= 1;
        } else if ps_dec.osce.features.reset == 1 {
            cross_fade_10ms(&mut out_buffer, &in_buffer, 320);
            ps_dec.osce.features.reset = 0;
        }

        osce_float2int16(&out_buffer, &mut xq[..320]);
    }

    /// Extends 10 or 20 ms of speech from a sample rate of 16 kHz to 48 kHz.
    ///
    /// `xq48` receives `3 * xq16_len` samples, delayed by
    /// [`OSCE_BWE_OUTPUT_DELAY`] samples.
    // Upstream C: dnn/osce.c:osce_bwe
    pub(crate) fn extend_bandwidth(
        &self,
        h_osce_bwe: &mut OsceBweState,
        xq48: &mut [i16],
        xq16: &[i16],
        xq16_len: usize,
        scratch: &mut [f32],
        arch: Arch,
    ) {
        debug_assert!(xq16_len == 160 || xq16_len == 320);

        let Some(bbwenet) = &self.bbwenet else {
            return;
        };

        let num_frames = xq16_len / 160;
        let (in_buffer, rest) = scratch.split_at_mut(320);
        let (out_buffer, rest) = rest.split_at_mut(3 * 320);
        let (features, bbwenet_scratch) = rest.split_at_mut(2 * OSCE_BWE_FEATURE_DIM);

        // Scale input to float [-1, 1]
        let in_buffer = &mut in_buffer[..xq16_len];
        for i in 0..xq16_len {
            in_buffer[i] = f32::from(xq16[i]) * (1.0 / 32768.0);
        }

        // Calculate features
        h_osce_bwe
            .features
            .calculate_features(features, xq16, xq16_len);

        // Process frames through BBWENet
        let out_len = 3 * xq16_len;
        let out_buffer = &mut out_buffer[..out_len];
        h_osce_bwe.state.process_frames(
            bbwenet,
            out_buffer,
            in_buffer,
            features,
            num_frames,
            bbwenet_scratch,
            arch,
        );

        // The last samples of each call are the first ones of the next call.
        let delayed = &mut h_osce_bwe.state.output_buffer;
        let (now, later) = out_buffer.split_at(out_len - OSCE_BWE_OUTPUT_DELAY);
        xq48[..OSCE_BWE_OUTPUT_DELAY].copy_from_slice(delayed);
        osce_float2int16(now, &mut xq48[OSCE_BWE_OUTPUT_DELAY..out_len]);
        osce_float2int16(later, delayed);
    }
}

/// Converts samples to 16 bits and clips them to -32767..=32767.
// Upstream C: dnn/osce.c:osce_enhance_frame
pub fn osce_float2int16(input: &[f32], output: &mut [i16]) {
    for (y, &x) in output.iter_mut().zip(input) {
        *y = float2int((32768.0 * x).clamp(-32767.0, 32767.0)) as i16;
    }
}

/// Combined OSCE state (features + method-specific runtime state).
// Upstream C: silk/structs.h:silk_OSCE_struct
#[derive(Clone, Debug)]
pub(crate) struct OsceState {
    pub features: OsceFeatureState,
    pub lace_state: LaceState,
    pub nolace_state: NoLaceState,
    pub method: OsceMethod,
}

impl OsceState {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub(crate) const ZERO: Self = Self {
        features: OsceFeatureState::ZERO,
        lace_state: LaceState::ZERO,
        nolace_state: NoLaceState::ZERO,
        method: OsceMethod::None,
    };

    /// Reset OSCE state for given method.
    // Upstream C: dnn/osce.c:osce_reset
    pub(crate) fn reset(&mut self, method: OsceMethod) {
        self.features = OsceFeatureState::ZERO;
        match method {
            OsceMethod::None => {}
            OsceMethod::Lace => {
                self.lace_state = LaceState::ZERO;
            }
            OsceMethod::NoLace => {
                self.nolace_state = NoLaceState::ZERO;
            }
        }
        self.method = method;
        self.features.reset = 2;
    }
}

impl Default for OsceState {
    fn default() -> Self {
        Self::ZERO
    }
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
