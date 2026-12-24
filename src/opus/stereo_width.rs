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

impl StereoWidthState {
    /// Upstream C: src/opus_encoder.c:compute_stereo_width
    #[inline(never)]
    pub(crate) fn update(&mut self, pcm: &[f32], frame_size: i32, fs: i32) -> f32 {
        let mut xx: f32;
        let mut xy: f32;
        let mut yy: f32;
        let sqrt_xx: f32;
        let sqrt_yy: f32;
        let qrrt_xx: f32;
        let qrrt_yy: f32;
        let frame_rate: i32 = fs / frame_size;
        let short_alpha: f32 =
            25_f32 * 1.0f32 / (if 50 > frame_rate { 50 } else { frame_rate }) as f32;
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
        self.xx += short_alpha * (xx - self.xx);
        // Rewritten to avoid overflows on abrupt sign change.
        self.xy = (Q15ONE - short_alpha) * self.xy + short_alpha * xy;
        self.yy += short_alpha * (yy - self.yy);
        self.xx = if 0 as f32 > self.xx {
            0 as f32
        } else {
            self.xx
        };
        self.xy = if 0 as f32 > self.xy {
            0 as f32
        } else {
            self.xy
        };
        self.yy = if 0 as f32 > self.yy {
            0 as f32
        } else {
            self.yy
        };
        if (if self.xx > self.yy { self.xx } else { self.yy }) > 8e-4f32 {
            sqrt_xx = sqrt(self.xx);
            sqrt_yy = sqrt(self.yy);
            qrrt_xx = sqrt(sqrt_xx);
            qrrt_yy = sqrt(sqrt_yy);
            self.xy = if self.xy < sqrt_xx * sqrt_yy {
                self.xy
            } else {
                sqrt_xx * sqrt_yy
            };
            let corr: f32 = self.xy / (1e-15f32 + sqrt_xx * sqrt_yy);
            let ldiff: f32 = 1.0f32 * (qrrt_xx - qrrt_yy).abs() / (EPSILON + qrrt_xx + qrrt_yy);
            let width: f32 = sqrt(1.0f32 - corr * corr).min(Q15ONE) * ldiff;
            self.smoothed_width += (width - self.smoothed_width) / frame_rate as f32;
            self.max_follower =
                if self.max_follower - 0.02f32 / frame_rate as f32 > self.smoothed_width {
                    self.max_follower - 0.02f32 / frame_rate as f32
                } else {
                    self.smoothed_width
                };
        }
        if 1.0f32 < 20_f32 * self.max_follower {
            1.0f32
        } else {
            20_f32 * self.max_follower
        }
    }
}
