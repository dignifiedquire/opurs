//! The state of the tonality analysis on both sides.

use opurs::internals::frame_analysis::{AnalysisInfo, TonalityAnalysisState};

use super::fields::Fields;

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
    pub(crate) rnn_state: [f32; 32],
    pub(crate) downmix_state: [f32; 3],
    pub(crate) info: [CInfo; 100],
}

pub(crate) fn push_info(fields: &mut Fields, info: &AnalysisInfo) {
    fields.push_ints("valid", &[i32::from(info.valid)]);
    fields.push_floats("tonality", &[info.tonality]);
    fields.push_floats("tonality_slope", &[info.tonality_slope]);
    fields.push_floats("noisiness", &[info.noisiness]);
    fields.push_floats("activity", &[info.activity]);
    fields.push_floats("music_prob", &[info.music_prob]);
    fields.push_floats("music_prob_min", &[info.music_prob_min]);
    fields.push_floats("music_prob_max", &[info.music_prob_max]);
    fields.push_ints("bandwidth", &[info.bandwidth as i32]);
    fields.push_floats("activity_probability", &[info.activity_probability]);
    fields.push_floats("max_pitch_ratio", &[info.max_pitch_ratio]);
    fields.push_ints("leak_boost", &info.leak_boost.map(i32::from));
}

pub(crate) fn push_c_info(fields: &mut Fields, info: &CInfo) {
    fields.push_ints("valid", &[info.valid]);
    fields.push_floats("tonality", &[info.tonality]);
    fields.push_floats("tonality_slope", &[info.tonality_slope]);
    fields.push_floats("noisiness", &[info.noisiness]);
    fields.push_floats("activity", &[info.activity]);
    fields.push_floats("music_prob", &[info.music_prob]);
    fields.push_floats("music_prob_min", &[info.music_prob_min]);
    fields.push_floats("music_prob_max", &[info.music_prob_max]);
    fields.push_ints("bandwidth", &[info.bandwidth]);
    fields.push_floats("activity_probability", &[info.activity_probability]);
    fields.push_floats("max_pitch_ratio", &[info.max_pitch_ratio]);
    fields.push_ints("leak_boost", &info.leak_boost.map(i32::from));
}

/// Returns the state of opurs, in the order its values are computed.
pub(crate) fn read_state(st: &TonalityAnalysisState) -> Fields {
    let mut fields = Fields::default();
    fields.push_ints("arch", &[st.arch.level()]);
    fields.push_ints("fs", &[st.fs as i32]);
    fields.push_ints("initialized", &[i32::from(st.initialized)]);
    fields.push_ints("mem_fill", &[st.mem_fill as i32]);
    fields.push_floats("downmix_state", &st.downmix_state);
    fields.push_floats("inmem", &st.inmem);
    fields.push_floats("hp_ener_accum", &[st.hp_ener_accum]);
    fields.push_floats("angle", &st.angle);
    fields.push_floats("d_angle", &st.d_angle);
    fields.push_floats("d2_angle", &st.d2_angle);
    fields.push_floats("e", st.e.as_flattened());
    fields.push_floats("log_e", st.log_e.as_flattened());
    fields.push_floats("low_e", &st.low_e);
    fields.push_floats("high_e", &st.high_e);
    fields.push_floats("prev_band_tonality", &st.prev_band_tonality);
    fields.push_floats("mean_e", &st.mean_e);
    fields.push_ints("prev_bandwidth", &[st.prev_bandwidth as i32]);
    fields.push_floats("e_tracker", &[st.e_tracker]);
    fields.push_floats("low_e_count", &[st.low_e_count]);
    fields.push_floats("prev_tonality", &[st.prev_tonality]);
    fields.push_ints("e_count", &[st.e_count as i32]);
    fields.push_ints("count", &[st.count as i32]);
    fields.push_floats("cmean", &st.cmean);
    fields.push_floats("std", &st.std);
    fields.push_floats("mem", &st.mem);
    fields.push_floats("rnn_state", &st.rnn_state);
    fields.push_ints("analysis_offset", &[st.analysis_offset as i32]);
    fields.push_ints("write_pos", &[st.write_pos as i32]);
    fields.push_ints("read_pos", &[st.read_pos as i32]);
    fields.push_ints("read_subframe", &[st.read_subframe as i32]);
    for info in &st.info {
        push_info(&mut fields, info);
    }
    fields
}

/// Returns the state of C, in the order of [`read_state`].
pub(crate) fn read_c_state(st: &CState) -> Fields {
    let mut fields = Fields::default();
    fields.push_ints("arch", &[st.arch]);
    fields.push_ints("fs", &[st.fs]);
    fields.push_ints("initialized", &[st.initialized]);
    fields.push_ints("mem_fill", &[st.mem_fill]);
    fields.push_floats("downmix_state", &st.downmix_state);
    fields.push_floats("inmem", &st.inmem);
    fields.push_floats("hp_ener_accum", &[st.hp_ener_accum]);
    fields.push_floats("angle", &st.angle);
    fields.push_floats("d_angle", &st.d_angle);
    fields.push_floats("d2_angle", &st.d2_angle);
    fields.push_floats("e", st.e.as_flattened());
    fields.push_floats("log_e", st.log_e.as_flattened());
    fields.push_floats("low_e", &st.low_e);
    fields.push_floats("high_e", &st.high_e);
    fields.push_floats("prev_band_tonality", &st.prev_band_tonality);
    fields.push_floats("mean_e", &st.mean_e);
    fields.push_ints("prev_bandwidth", &[st.prev_bandwidth]);
    fields.push_floats("e_tracker", &[st.e_tracker]);
    fields.push_floats("low_e_count", &[st.low_e_count]);
    fields.push_floats("prev_tonality", &[st.prev_tonality]);
    fields.push_ints("e_count", &[st.e_count]);
    fields.push_ints("count", &[st.count]);
    fields.push_floats("cmean", &st.cmean);
    fields.push_floats("std", &st.std);
    fields.push_floats("mem", &st.mem);
    // The model has 24 of the 32 neurons that C reserves.
    fields.push_floats("rnn_state", &st.rnn_state[..24]);
    fields.push_ints("analysis_offset", &[st.analysis_offset]);
    fields.push_ints("write_pos", &[st.write_pos]);
    fields.push_ints("read_pos", &[st.read_pos]);
    fields.push_ints("read_subframe", &[st.read_subframe]);
    for info in &st.info {
        push_c_info(&mut fields, info);
    }
    fields
}
