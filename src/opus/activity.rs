//! Silence, activity and discontinuous transmission.
//!
//! Upstream C: `src/opus_encoder.c`

use crate::{
    arch::Arch,
    celt::{math::maxabs16, pitch::inner_prod},
    silk::{
        constants::{MAX_CONSECUTIVE_DTX, NB_SPEECH_FRAMES_BEFORE_DTX},
        vad::OpusActivity,
    },
};

/// Upstream C: src/opus_encoder.c:PSEUDO_SNR_THRESHOLD
pub(crate) const PSEUDO_SNR_THRESHOLD: f32 = 316.23f32;

/// Upstream C: src/analysis.c:is_digital_silence
#[must_use]
pub(crate) fn is_digital_silence(
    pcm: &[f32],
    frame_size: i32,
    channels: i32,
    lsb_depth: i32,
) -> i32 {
    let sample_max = maxabs16(&pcm[..(frame_size * channels) as usize]);
    i32::from(sample_max <= 1_f32 / ((1) << lsb_depth) as f32)
}

/// Upstream C: src/opus_encoder.c:compute_frame_energy
#[inline(never)]
#[must_use]
pub(crate) fn compute_frame_energy(pcm: &[f32], frame_size: i32, channels: i32, arch: Arch) -> f32 {
    let len = (frame_size * channels) as usize;
    let s = &pcm[..len];
    inner_prod(s, s, len, arch) / len as f32
}

/// Upstream C: src/opus_encoder.c:decide_dtx_mode
pub(crate) fn decide_dtx_mode(
    activity: OpusActivity,
    nb_no_activity_ms_q1: &mut i32,
    frame_size_ms_q1: i32,
    in_dtx: &mut bool,
) -> i32 {
    let mut dtx_drop = 0;
    if activity == OpusActivity::Inactive {
        *nb_no_activity_ms_q1 += frame_size_ms_q1;
        if *nb_no_activity_ms_q1 > (NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2) as i32 {
            if *nb_no_activity_ms_q1
                <= ((NB_SPEECH_FRAMES_BEFORE_DTX + MAX_CONSECUTIVE_DTX) * 20 * 2) as i32
            {
                dtx_drop = 1;
            } else {
                *nb_no_activity_ms_q1 = (NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2) as i32;
            }
        }
    } else {
        *nb_no_activity_ms_q1 = 0;
    }
    // `in_dtx` is also set on frames sent during DTX, since the next inactive frame would be dropped.
    *in_dtx = *nb_no_activity_ms_q1 >= (NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2) as i32;
    dtx_drop
}
