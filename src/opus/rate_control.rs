//! Bitrates of the encoder, and its choice of FEC.
// Upstream C: `src/opus_encoder.c`

use crate::{
    arithmetic::Arithmetic,
    celt::rate_control::bits_to_bitrate,
    enums::{Bandwidth, Bitrate, Channels, Mode},
    opus::encoder::Encoder,
    silk::fixed_point::fix_const,
};

/// The equivalent bitrates FEC needs, each with its hysteresis, from narrowband to fullband.
// Upstream C: src/opus_encoder.c:fec_thresholds
const FEC_THRESHOLDS: [i32; 10] = [
    12000, 1000, 14000, 1000, 16000, 1000, 20000, 1000, 22000, 1000,
];

impl<A: Arithmetic> Encoder<A> {
    // Upstream C: src/opus_encoder.c:user_bitrate_to_bitrate
    #[must_use]
    pub(crate) fn user_bitrate(&self, mut frame_size: usize, max_data_bytes: usize) -> u32 {
        if frame_size == 0 {
            frame_size = self.fs as usize / 400;
        }
        let max_bitrate = bits_to_bitrate(8 * max_data_bytes as u32, self.fs, frame_size);
        let user_bitrate = match self.user_bitrate_bps {
            Bitrate::Auto => 60 * self.fs / frame_size as u32 + self.fs * self.channels as u32,
            Bitrate::Max => 1_500_000,
            Bitrate::BitsPerSecond(bits) => bits.get(),
        };
        user_bitrate.min(max_bitrate)
    }
}

impl Encoder {
    /// Returns whether SILK codes the frame with FEC, for the equivalent bitrate `rate`.
    ///
    /// If loss <= 5%, we look at whether we have enough rate to enable FEC. If loss > 5%,
    /// we decrease the bandwidth until we can enable FEC. The bandwidth stays if none is
    /// low enough.
    // Upstream C: src/opus_encoder.c:decide_fec
    #[inline(never)]
    pub(crate) fn decide_fec(&mut self, rate: i32) -> bool {
        let packet_loss = i32::from(self.silk_mode.packet_loss_percentage);
        if !self.silk_mode.use_in_band_fec || packet_loss == 0 || self.mode == Mode::CeltOnly {
            return false;
        }
        let orig_bandwidth = self.bandwidth;
        loop {
            let entry = 2 * (self.bandwidth as usize - Bandwidth::Narrowband as usize);
            let hysteresis: i32 = FEC_THRESHOLDS[entry + 1];
            let mut lbrr_rate_thres_bps: i32 = FEC_THRESHOLDS[entry];
            if self.silk_mode.lbrr_coded {
                lbrr_rate_thres_bps -= hysteresis;
            } else {
                lbrr_rate_thres_bps += hysteresis;
            }
            lbrr_rate_thres_bps = ((i64::from(lbrr_rate_thres_bps * (125 - packet_loss.min(25)))
                * i64::from(fix_const!(0.01, 16) as i16))
                >> 16) as i32;
            if rate > lbrr_rate_thres_bps {
                return true;
            } else if packet_loss <= 5 {
                // FEC is not worth a narrower bandwidth at such a low loss.
                return false;
            } else if let Some(narrower_bandwidth) = self.bandwidth.narrow() {
                self.bandwidth = narrower_bandwidth;
            } else {
                break;
            }
        }
        self.bandwidth = orig_bandwidth;
        false
    }

    /// Returns the share of SILK in the hybrid bitrate `rate`.
    // Upstream C: src/opus_encoder.c:compute_silk_rate_for_hybrid
    #[must_use]
    pub(crate) fn compute_silk_rate_for_hybrid(&self, mut rate: i32, frame_size: usize) -> i32 {
        let mut silk_rate: i32;
        // The columns hold the total bitrate per channel, and SILK's share of it without FEC for
        // 10 and 20 ms, then with FEC for 10 and 20 ms.
        const RATE_TABLE: [[i32; 5]; 7] = [
            [0, 0, 0, 0, 0],
            [12000, 10000, 10000, 11000, 11000],
            [16000, 13500, 13500, 15000, 15000],
            [20000, 16000, 16000, 18000, 18000],
            [24000, 18000, 18000, 21000, 21000],
            [32000, 22000, 22000, 28000, 28000],
            [64000, 38000, 38000, 50000, 50000],
        ];
        let channels = self.stream_channels as i32;
        rate /= channels;
        let is_20_ms = self.fs as usize == 50 * frame_size;
        let entry = 1 + usize::from(is_20_ms) + 2 * usize::from(self.silk_mode.lbrr_coded);
        let mut i = 1;
        while i < RATE_TABLE.len() {
            if RATE_TABLE[i][0] > rate {
                break;
            }
            i += 1;
        }
        if i == RATE_TABLE.len() {
            silk_rate = RATE_TABLE[i - 1][entry] + (rate - RATE_TABLE[i - 1][0]) / 2;
        } else {
            let lo: i32 = RATE_TABLE[i - 1][entry];
            let hi: i32 = RATE_TABLE[i][entry];
            let x0: i32 = RATE_TABLE[i - 1][0];
            let x1: i32 = RATE_TABLE[i][0];
            silk_rate = (lo * (x1 - rate) + hi * (rate - x0)) / (x1 - x0);
        }
        if !self.use_vbr {
            silk_rate += 100;
        }
        if self.bandwidth == Bandwidth::Superwideband {
            silk_rate += 300;
        }
        silk_rate *= channels;
        // This correction is calibrated for 32 kb/s only.
        if self.stream_channels == Channels::Stereo && rate >= 12000 {
            silk_rate -= 1000;
        }
        silk_rate
    }

    /// Returns the equivalent bitrate corresponding to 20 ms frames, complexity 10 VBR operation.
    // Upstream C: src/opus_encoder.c:compute_equiv_rate
    #[inline(never)]
    #[must_use]
    pub(crate) fn compute_equiv_rate(
        &self,
        channels: Channels,
        frame_rate: u32,
        mode: Option<Mode>,
    ) -> i32 {
        let complexity = i32::from(self.silk_mode.complexity);
        let loss = i32::from(self.silk_mode.packet_loss_percentage);
        let mut equiv = self.bitrate_bps as i32;
        // Shorter frames have more overhead.
        if frame_rate > 50 {
            equiv -= (40 * channels as i32 + 20) * (frame_rate as i32 - 50);
        }
        // CBR costs about 8 percent.
        if !self.use_vbr {
            equiv -= equiv / 12;
        }
        // Complexity 0 costs about 10 percent.
        equiv = equiv * (90 + complexity) / 100;
        match mode {
            Some(Mode::SilkOnly | Mode::Hybrid) => {
                // Below complexity 2, SILK has no delayed decision, at a cost of about 20 percent.
                if complexity < 2 {
                    equiv = equiv * 4 / 5;
                }
                equiv -= equiv * loss / (6 * loss + 10);
            }
            Some(Mode::CeltOnly) => {
                // Below complexity 5, CELT searches no pitch, at a cost of about 10 percent.
                if complexity < 5 {
                    equiv = equiv * 9 / 10;
                }
            }
            None => {
                equiv -= equiv * loss / (12 * loss + 20);
            }
        }
        equiv
    }
}
