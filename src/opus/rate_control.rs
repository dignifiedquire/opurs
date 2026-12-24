//! Bitrates of the encoder, and its choice of FEC.
//!
//! Upstream C: `src/opus_encoder.c`

use crate::{
    celt::rate_control::bits_to_bitrate,
    enums::{Bandwidth, Bitrate, Mode},
    opus::encoder::Encoder,
};

/// Upstream C: src/opus_encoder.c:fec_thresholds
const FEC_THRESHOLDS: [i32; 10] = [
    12000, 1000, 14000, 1000, 16000, 1000, 20000, 1000, 22000, 1000,
];

impl Encoder {
    /// Upstream C: src/opus_encoder.c:user_bitrate_to_bitrate
    #[must_use]
    pub(crate) fn user_bitrate(&self, mut frame_size: i32, max_data_bytes: i32) -> i32 {
        if frame_size == 0 {
            frame_size = self.fs / 400;
        }
        let max_bitrate = bits_to_bitrate(max_data_bytes * 8, self.fs, frame_size);
        let user_bitrate = match self.user_bitrate_bps {
            Bitrate::Auto => 60 * self.fs / frame_size + self.fs * self.channels as i32,
            Bitrate::Max => 1_500_000,
            bitrate @ Bitrate::BitsPerSecond(_) => i32::from(bitrate),
        };
        user_bitrate.min(max_bitrate)
    }
}

/// Upstream C: src/opus_encoder.c:decide_fec
#[inline(never)]
pub(crate) fn decide_fec(
    use_in_band_fec: i32,
    packet_loss_perc: i32,
    last_fec: i32,
    mode: Mode,
    bandwidth: &mut Bandwidth,
    rate: i32,
) -> i32 {
    if use_in_band_fec == 0 || packet_loss_perc == 0 || mode == Mode::CeltOnly {
        return 0;
    }
    let orig_bandwidth = *bandwidth;
    loop {
        let hysteresis: i32 =
            FEC_THRESHOLDS[(2 * (*bandwidth as i32 - Bandwidth::Narrowband as i32) + 1) as usize];
        let mut lbrr_rate_thres_bps: i32 =
            FEC_THRESHOLDS[(2 * (*bandwidth as i32 - Bandwidth::Narrowband as i32)) as usize];
        if last_fec == 1 {
            lbrr_rate_thres_bps -= hysteresis;
        }
        if last_fec == 0 {
            lbrr_rate_thres_bps += hysteresis;
        }
        lbrr_rate_thres_bps = ((i64::from(
            lbrr_rate_thres_bps
                * (125
                    - (if packet_loss_perc < 25 {
                        packet_loss_perc
                    } else {
                        25
                    })),
        ) * i64::from(
            (0.01f64 * f64::from((1) << 16) + 0.5f64) as i32 as i16,
        )) >> 16) as i32;
        if rate > lbrr_rate_thres_bps {
            return 1;
        } else if packet_loss_perc <= 5 {
            return 0;
        } else if let Some(narrower_bandwidth) = bandwidth.narrow() {
            *bandwidth = narrower_bandwidth;
        } else {
            break;
        }
    }
    *bandwidth = orig_bandwidth;
    0
}

/// Upstream C: src/opus_encoder.c:compute_silk_rate_for_hybrid
#[must_use]
pub(crate) fn compute_silk_rate_for_hybrid(
    mut rate: i32,
    bandwidth: Bandwidth,
    frame20ms: i32,
    vbr: i32,
    fec: i32,
    channels: i32,
) -> i32 {
    let mut i: i32;

    let mut silk_rate: i32;
    const RATE_TABLE: [[i32; 5]; 7] = [
        [0, 0, 0, 0, 0],
        [12000, 10000, 10000, 11000, 11000],
        [16000, 13500, 13500, 15000, 15000],
        [20000, 16000, 16000, 18000, 18000],
        [24000, 18000, 18000, 21000, 21000],
        [32000, 22000, 22000, 28000, 28000],
        [64000, 38000, 38000, 50000, 50000],
    ];
    rate /= channels;
    let entry: i32 = 1 + frame20ms + 2 * fec;
    let n: i32 =
        (size_of::<[[i32; 5]; 7]>() as u64).wrapping_div(size_of::<[i32; 5]>() as u64) as i32;
    i = 1;
    while i < n {
        if RATE_TABLE[i as usize][0_usize] > rate {
            break;
        }
        i += 1;
    }
    if i == n {
        silk_rate = RATE_TABLE[(i - 1) as usize][entry as usize]
            + (rate - RATE_TABLE[(i - 1) as usize][0_usize]) / 2;
    } else {
        let lo: i32 = RATE_TABLE[(i - 1) as usize][entry as usize];
        let hi: i32 = RATE_TABLE[i as usize][entry as usize];
        let x0: i32 = RATE_TABLE[(i - 1) as usize][0_usize];
        let x1: i32 = RATE_TABLE[i as usize][0_usize];
        silk_rate = (lo * (x1 - rate) + hi * (rate - x0)) / (x1 - x0);
    }
    if vbr == 0 {
        silk_rate += 100;
    }
    if bandwidth == Bandwidth::Superwideband {
        silk_rate += 300;
    }
    silk_rate *= channels;
    if channels == 2 && rate >= 12000 {
        silk_rate -= 1000;
    }
    silk_rate
}

/// Upstream C: src/opus_encoder.c:compute_equiv_rate
#[inline(never)]
#[must_use]
pub(crate) fn compute_equiv_rate(
    bitrate: i32,
    channels: i32,
    frame_rate: i32,
    vbr: i32,
    mode: Option<Mode>,
    complexity: i32,
    loss: i32,
) -> i32 {
    let mut equiv: i32 = bitrate;
    if frame_rate > 50 {
        equiv -= (40 * channels + 20) * (frame_rate - 50);
    }
    if vbr == 0 {
        equiv -= equiv / 12;
    }
    equiv = equiv * (90 + complexity) / 100;
    match mode {
        Some(Mode::SilkOnly | Mode::Hybrid) => {
            if complexity < 2 {
                equiv = equiv * 4 / 5;
            }
            equiv -= equiv * loss / (6 * loss + 10);
        }
        Some(Mode::CeltOnly) => {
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
