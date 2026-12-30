//! The state of the tonality analysis on both sides.

use opurs::internals::frame_analysis::{AnalysisInfo, TonalityAnalysisState};

use super::fields::{Fields, Values, compare_structs};

// Upstream C: celt/celt.h:AnalysisInfo
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CInfo {
    pub(crate) valid: i32,
    pub(crate) tonality: f32,
    pub(crate) tonality_slope: f32,
    pub(crate) noisiness: f32,
    pub(crate) activity: f32,
    pub(crate) music_prob: f32,
    pub(crate) music_prob_min: f32,
    pub(crate) music_prob_max: f32,
    pub(crate) bandwidth: i32,
    pub(crate) activity_probability: f32,
    pub(crate) max_pitch_ratio: f32,
    pub(crate) leak_boost: [u8; 19],
}

// Upstream C: src/analysis.h:TonalityAnalysisState
#[repr(C)]
pub(crate) struct CState {
    pub(crate) arch: i32,
    pub(crate) application: i32,
    pub(crate) fs: i32,
    pub(crate) angle: [f32; 240],
    pub(crate) d_angle: [f32; 240],
    pub(crate) d2_angle: [f32; 240],
    pub(crate) inmem: [f32; 720],
    pub(crate) mem_fill: i32,
    pub(crate) prev_band_tonality: [f32; 18],
    pub(crate) prev_tonality: f32,
    pub(crate) prev_bandwidth: i32,
    pub(crate) e: [[f32; 18]; 8],
    pub(crate) log_e: [[f32; 18]; 8],
    pub(crate) low_e: [f32; 18],
    pub(crate) high_e: [f32; 18],
    pub(crate) mean_e: [f32; 19],
    pub(crate) mem: [f32; 32],
    pub(crate) cmean: [f32; 8],
    pub(crate) std: [f32; 9],
    pub(crate) e_tracker: f32,
    pub(crate) low_e_count: f32,
    pub(crate) e_count: i32,
    pub(crate) count: i32,
    pub(crate) analysis_offset: i32,
    pub(crate) write_pos: i32,
    pub(crate) read_pos: i32,
    pub(crate) read_subframe: i32,
    pub(crate) hp_ener_accum: f32,
    pub(crate) initialized: i32,
    pub(crate) rnn_state: [f32; 24],
    /// The model has 24 of the 32 neurons that C reserves.
    pub(crate) rnn_unused: [f32; 8],
    pub(crate) downmix_state: [f32; 3],
    pub(crate) info: [CInfo; 100],
}

compare_structs!(
    AnalysisInfo,
    CInfo {
        valid,
        tonality,
        tonality_slope,
        noisiness,
        activity,
        music_prob,
        music_prob_min,
        music_prob_max,
        bandwidth,
        activity_probability,
        max_pitch_ratio,
        leak_boost
    }
);
// The fields are in the order their values are computed, so that the first difference is the cause.
compare_structs!(TonalityAnalysisState, CState {
    arch, fs, initialized, mem_fill, downmix_state, inmem, hp_ener_accum, angle, d_angle, d2_angle,
    e, log_e, low_e, high_e, prev_band_tonality, mean_e, prev_bandwidth, e_tracker, low_e_count,
    prev_tonality, e_count, count, cmean, std, mem, rnn_state, analysis_offset, write_pos, read_pos,
    read_subframe, info;
    only in C application, rnn_unused
});
