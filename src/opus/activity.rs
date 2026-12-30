//! Silence, activity and discontinuous transmission.
// Upstream C: `src/opus_encoder.c`

use crate::{
    arch::Arch,
    celt::{math::maxabs16, pitch::inner_prod},
    opus::encoder::Encoder,
    silk::{
        constants::{MAX_CONSECUTIVE_DTX, NB_SPEECH_FRAMES_BEFORE_DTX},
        vad::OpusActivity,
    },
};

/// 10^(25/10), which is 25 dB as a ratio of energies.
// Upstream C: src/opus_encoder.c:PSEUDO_SNR_THRESHOLD
pub(crate) const PSEUDO_SNR_THRESHOLD: f32 = 316.23f32;

// Upstream C: src/opus_encoder.c:is_digital_silence
#[must_use]
pub(crate) fn is_digital_silence(pcm: &[f32], lsb_depth: u8) -> bool {
    maxabs16(pcm) <= 1_f32 / (1_i32 << lsb_depth) as f32
}

// Upstream C: src/opus_encoder.c:compute_frame_energy
#[inline(never)]
#[must_use]
pub(crate) fn compute_frame_energy(pcm: &[f32], arch: Arch) -> f32 {
    inner_prod(pcm, pcm, pcm.len(), arch) / pcm.len() as f32
}

impl Encoder {
    /// Decides if DTX should be turned on (`true`) or off (`false`) for this frame.
    ///
    /// DTX drops the frame if it is on. `frame_size_ms_q1` is the number of milliseconds
    /// in this update, in Q1.
    // Upstream C: src/opus_encoder.c:decide_dtx_mode
    pub(crate) fn decide_dtx_mode(
        &mut self,
        activity: OpusActivity,
        frame_size_ms_q1: u32,
    ) -> bool {
        let mut dtx_drop = false;
        if activity == OpusActivity::Inactive {
            // The limits count frames of 20 ms, but a frame can have any duration.
            self.nb_no_activity_ms_q1 += frame_size_ms_q1;
            if self.nb_no_activity_ms_q1 > (NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2) as u32 {
                if self.nb_no_activity_ms_q1
                    <= ((NB_SPEECH_FRAMES_BEFORE_DTX + MAX_CONSECUTIVE_DTX) * 20 * 2) as u32
                {
                    dtx_drop = true;
                } else {
                    self.nb_no_activity_ms_q1 = (NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2) as u32;
                }
            }
        } else {
            self.nb_no_activity_ms_q1 = 0;
        }
        // `in_dtx` is also set on frames sent during DTX, since the next inactive frame would be
        // dropped.
        self.in_dtx = self.nb_no_activity_ms_q1 >= (NB_SPEECH_FRAMES_BEFORE_DTX * 20 * 2) as u32;
        dtx_drop
    }
}
