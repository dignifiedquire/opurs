//! Stereo width of the input.
//!
//! Upstream C: `src/opus_encoder.c`

use crate::celt::math::{EPSILON, Q15ONE, sqrt};

#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
/// Helper state for stereo width tracking during analysis.
///
/// Upstream C: src/opus_encoder.c:StereoWidthState
pub(crate) struct StereoWidthState {
    pub xx: f32,
    pub xy: f32,
    pub yy: f32,
    pub smoothed_width: f32,
    pub max_follower: f32,
}

/// Upstream C: src/opus_encoder.c:compute_stereo_width
#[inline(never)]
pub(crate) fn compute_stereo_width(
    pcm: &[f32],
    frame_size: i32,
    fs: i32,
    mem: &mut StereoWidthState,
) -> f32 {
    let mut xx: f32;
    let mut xy: f32;
    let mut yy: f32;
    let sqrt_xx: f32;
    let sqrt_yy: f32;
    let qrrt_xx: f32;
    let qrrt_yy: f32;
    let frame_rate: i32 = fs / frame_size;
    let short_alpha: f32 = 25_f32 * 1.0f32 / (if 50 > frame_rate { 50 } else { frame_rate }) as f32;
    yy = 0 as f32;
    xy = yy;
    xx = xy;
    let mut i: i32 = 0;
    while i < frame_size - 3 {
        let mut x: f32 = pcm[(2 * i) as usize];
        let mut y: f32 = pcm[(2 * i + 1) as usize];
        let mut pxx: f32 = x * x;
        let mut pxy: f32 = x * y;
        let mut pyy: f32 = y * y;
        x = pcm[(2 * i + 2) as usize];
        y = pcm[(2 * i + 3) as usize];
        pxx += x * x;
        pxy += x * y;
        pyy += y * y;
        x = pcm[(2 * i + 4) as usize];
        y = pcm[(2 * i + 5) as usize];
        pxx += x * x;
        pxy += x * y;
        pyy += y * y;
        x = pcm[(2 * i + 6) as usize];
        y = pcm[(2 * i + 7) as usize];
        pxx += x * x;
        pxy += x * y;
        pyy += y * y;
        xx += pxx;
        xy += pxy;
        yy += pyy;
        i += 4;
    }
    if xx >= 1e9f32 || xx.is_nan() || yy >= 1e9f32 || yy.is_nan() {
        yy = 0 as f32;
        xx = yy;
        xy = xx;
    }
    mem.xx += short_alpha * (xx - mem.xx);
    // Rewritten to avoid overflows on abrupt sign change.
    mem.xy = (Q15ONE - short_alpha) * mem.xy + short_alpha * xy;
    mem.yy += short_alpha * (yy - mem.yy);
    mem.xx = if 0 as f32 > mem.xx { 0 as f32 } else { mem.xx };
    mem.xy = if 0 as f32 > mem.xy { 0 as f32 } else { mem.xy };
    mem.yy = if 0 as f32 > mem.yy { 0 as f32 } else { mem.yy };
    if (if mem.xx > mem.yy { mem.xx } else { mem.yy }) > 8e-4f32 {
        sqrt_xx = sqrt(mem.xx);
        sqrt_yy = sqrt(mem.yy);
        qrrt_xx = sqrt(sqrt_xx);
        qrrt_yy = sqrt(sqrt_yy);
        mem.xy = if mem.xy < sqrt_xx * sqrt_yy {
            mem.xy
        } else {
            sqrt_xx * sqrt_yy
        };
        let corr: f32 = mem.xy / (1e-15f32 + sqrt_xx * sqrt_yy);
        let ldiff: f32 = 1.0f32 * (qrrt_xx - qrrt_yy).abs() / (EPSILON + qrrt_xx + qrrt_yy);
        let width: f32 = sqrt(1.0f32 - corr * corr).min(Q15ONE) * ldiff;
        mem.smoothed_width += (width - mem.smoothed_width) / frame_rate as f32;
        mem.max_follower = if mem.max_follower - 0.02f32 / frame_rate as f32 > mem.smoothed_width {
            mem.max_follower - 0.02f32 / frame_rate as f32
        } else {
            mem.smoothed_width
        };
    }
    if 1.0f32 < 20_f32 * mem.max_follower {
        1.0f32
    } else {
        20_f32 * mem.max_follower
    }
}
