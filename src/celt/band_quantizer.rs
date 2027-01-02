//! Quantization of the normalized spectrum, band by band.
// Upstream C: `celt/bands.c`

use core::f32::consts::FRAC_1_SQRT_2;

use bytemuck::{Pod, Zeroable};

#[cfg(feature = "qext")]
use crate::celt::math::cos_norm2;
use crate::{
    arch::Arch,
    celt::{
        allocation::{QTHETA_OFFSET, QTHETA_OFFSET_TWOPHASE, bits2pulses, get_pulses, pulses2bits},
        arithmetic::Celt,
        bands::Spread,
        math::{EPSILON, ilog, lcg_rand, rsqrt, sqrt, sudiv, udiv},
        mode::CustomMode,
        pitch::{dual_inner_prod, inner_prod},
        range_coder::{BITRES, Direction, RangeCoder},
        time_frequency::{BlockOrder, deinterleave_hadamard, interleave_hadamard},
        vq::{PVQ_SCRATCH_LEN, PVQ_SEARCH_SCRATCH_LEN, Resynthesis, Split, alg_quant, alg_unquant},
    },
    enums::PhaseInversion,
};
#[cfg(feature = "qext")]
use crate::{
    arithmetic::Float,
    celt::vq::{cubic_quant, cubic_unquant, stereo_itheta},
};

/// Bins of the widest CELT band.
pub(crate) const MAX_BAND: usize = 176;

/// Folding values of a channel, without the last band.
///
/// No band folds from the last one. The widest range is that from bin 100 to
/// bin 230 of a short block in the 96 kHz extension with QEXT, and from bin 0
/// to bin 78 without it.
#[cfg(feature = "qext")]
const MAX_NORM: usize = 8 * 130;

#[cfg(not(feature = "qext"))]
const MAX_NORM: usize = 8 * 78;

/// Returns the scratch values that [`quant_all_bands`] needs to decode `channels` coded channels.
#[must_use]
pub(crate) const fn decode_scratch_len(channels: usize) -> usize {
    channels * MAX_NORM + PVQ_SCRATCH_LEN + MAX_BAND
}

/// Returns the scratch values that [`quant_all_bands`] needs to encode `channels` coded channels.
#[must_use]
pub const fn encode_scratch_len(channels: usize) -> usize {
    let theta_rdo = if channels == 2 {
        ThetaRdoScratch::<f32>::LEN
    } else {
        0
    };
    decode_scratch_len(channels) + PVQ_SEARCH_SCRATCH_LEN + theta_rdo
}

/// Rounding of the angle between mid and side when encoding.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ThetaRounding {
    Nearest,
    /// Rounds down, so that the encoder can compare the result with [`Up`](Self::Up).
    Down,
    /// Rounds to the step after that of [`Down`](Self::Down).
    Up,
}

/// State shared by the functions coding a band.
///
/// Amounts of bits are in eighths of a bit.
// Upstream C: celt/bands.c:band_ctx
#[derive(derive_more::Debug)]
pub(crate) struct BandCtx<'a, 'b, A: Celt> {
    encode: bool,
    resynth: Resynthesis,
    m: &'a CustomMode,
    /// The band being coded.
    i: usize,
    /// The first band with intensity stereo.
    intensity: usize,
    spread: Spread,
    /// Doublings of the frequency resolution, or of the time resolution if negative.
    tf_change: i32,
    /// The bits left in the frame.
    remaining_bits: i32,
    /// The amplitudes of the bands, with the second channel from `nb_ebands` on.
    ///
    /// The decoder does not use them.
    #[debug(skip)]
    band_e: &'a [A::Val32],
    /// The state of the noise generator.
    seed: u32,
    arch: Arch,
    theta_rounding: ThetaRounding,
    /// Turns phase inversion off, even if the stream contains it.
    disable_inv: bool,
    /// Set for the first band of a frame with short blocks, because it has nothing to fold from.
    avoid_split_noise: bool,
    /// Scratch for the pulses of a partition, or for reordering the bins of a band.
    #[debug(skip)]
    scratch: &'b mut [A::Val32],
    /// Scratch for the PVQ searches, present only when encoding.
    #[debug(skip)]
    search_scratch: Option<&'b mut [A::Val32]>,
    /// The coder of the quality extension.
    #[cfg(feature = "qext")]
    ext_ec: &'b mut RangeCoder<'a>,
    /// The size of the quality extension.
    #[cfg(feature = "qext")]
    ext_total_bits: i32,
    /// The bits of the quality extension for this band.
    #[cfg(feature = "qext")]
    ext_b: i32,
    /// The most bits of each band in the main stream, for all channels.
    ///
    /// It is `None` for the bands coded only by the quality extension.
    #[cfg(feature = "qext")]
    cap: Option<&'b [i32]>,
}

impl<A: Celt> BandCtx<'_, '_, A> {
    #[inline]
    fn snapshot(&self) -> BandCtxSnapshot {
        BandCtxSnapshot {
            encode: self.encode,
            resynth: self.resynth,
            i: self.i,
            intensity: self.intensity,
            spread: self.spread,
            tf_change: self.tf_change,
            remaining_bits: self.remaining_bits,
            seed: self.seed,
            arch: self.arch,
            theta_rounding: self.theta_rounding,
            disable_inv: self.disable_inv,
            avoid_split_noise: self.avoid_split_noise,
            #[cfg(feature = "qext")]
            ext_total_bits: self.ext_total_bits,
            #[cfg(feature = "qext")]
            ext_b: self.ext_b,
        }
    }

    #[inline]
    fn restore(&mut self, snapshot: BandCtxSnapshot) {
        self.encode = snapshot.encode;
        self.resynth = snapshot.resynth;
        self.i = snapshot.i;
        self.intensity = snapshot.intensity;
        self.spread = snapshot.spread;
        self.tf_change = snapshot.tf_change;
        self.remaining_bits = snapshot.remaining_bits;
        self.seed = snapshot.seed;
        self.arch = snapshot.arch;
        self.theta_rounding = snapshot.theta_rounding;
        self.disable_inv = snapshot.disable_inv;
        self.avoid_split_noise = snapshot.avoid_split_noise;
        #[cfg(feature = "qext")]
        {
            self.ext_total_bits = snapshot.ext_total_bits;
            self.ext_b = snapshot.ext_b;
        }
    }

    /// Codes the split parameter theta of two vectors, and returns the gains and bits it gives.
    ///
    /// Theta is the atan() of the ratio between the (normalized) side and mid.
    /// With just that parameter, we can re-scale both mid and side because we
    /// know that 1) they have unit norm and 2) they are orthogonal. In a split
    /// of a band, its two halves `x` and `y` take the place of mid and side.
    ///
    /// This takes the bits it uses from `b`, and clears the blocks of a silent
    /// vector in `fill`. When it encodes stereo, it replaces `x` and `y` by mid
    /// and side, or `x` by the downmix of intensity stereo.
    // Upstream C: celt/bands.c:compute_theta
    #[inline(never)]
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    fn compute_theta(
        &mut self,
        x: &mut [A::Val32],
        y: &mut [A::Val32],
        b: &mut i32,
        blocks: usize,
        b0: usize,
        lm: i32,
        split: Split,
        fill: &mut u32,
        ec: &mut RangeCoder<'_>,
    ) -> SplitCtx {
        let n = x.len() as i32;
        let stereo = split == Split::Stereo;
        let mut itheta: i32 = 0;
        #[cfg(feature = "qext")]
        let mut itheta_q30: i32;
        let mut imid: i32;
        let mut iside: i32;
        let mut inv = false;
        let encode = self.encode;
        let m = self.m;
        let i = self.i;
        let intensity = self.intensity;
        let band_e = self.band_e;
        let pulse_cap = i32::from(m.log_n[i]) + lm * ((1) << BITRES);
        let offset = (pulse_cap >> 1)
            - (if stereo && n == 2 {
                QTHETA_OFFSET_TWOPHASE
            } else {
                QTHETA_OFFSET
            });
        let mut qn = compute_qn(n, *b, offset, pulse_cap, split);
        if stereo && i >= intensity {
            qn = 1;
        }
        if encode {
            #[cfg(feature = "qext")]
            {
                itheta_q30 = A::stereo_itheta(x, y, split, self.arch);
                itheta = itheta_q30 >> 16;
            }
            #[cfg(not(feature = "qext"))]
            {
                itheta = A::stereo_itheta(x, y, split, self.arch) >> 16;
            }
        } else {
            #[cfg(feature = "qext")]
            {
                itheta_q30 = itheta << 16;
            }
        }
        let tell = ec.tell_frac();
        if qn != 1 {
            if encode {
                if !stereo || self.theta_rounding == ThetaRounding::Nearest {
                    itheta = (itheta * qn + 8192) >> 14;
                    if !stereo && self.avoid_split_noise && itheta > 0 && itheta < qn {
                        let unquantized = udiv((itheta * 16384) as u32, qn as u32) as i32;
                        imid = i32::from(bitexact_cos(unquantized as i16));
                        iside = i32::from(bitexact_cos((16384 - unquantized) as i16));
                        let delta = (16384
                            + i32::from(((n - 1) << 7) as i16)
                                * i32::from(bitexact_log2tan(iside, imid) as i16))
                            >> 15;
                        // Noise would fill a half without bits, so its energy becomes 0.
                        if delta > *b {
                            itheta = qn;
                        } else if delta < -*b {
                            itheta = 0;
                        }
                    }
                } else {
                    // The bias favors the two ends, where a single vector has all the energy.
                    let bias: i32 = if itheta > 8192 {
                        32767 / qn
                    } else {
                        -(32767) / qn
                    };
                    let down = if (qn - 1)
                        < (if 0 > (itheta * qn + bias) >> 14 {
                            0
                        } else {
                            (itheta * qn + bias) >> 14
                        }) {
                        qn - 1
                    } else if 0 > (itheta * qn + bias) >> 14 {
                        0
                    } else {
                        (itheta * qn + bias) >> 14
                    };
                    if self.theta_rounding == ThetaRounding::Down {
                        itheta = down;
                    } else {
                        itheta = down + 1;
                    }
                }
            }
            // In stereo, the lower half of the angles is 3 times as likely as the upper one. All
            // angles are equally likely for a time split and for stereo with two samples. The
            // middle is the most likely one for a frequency split.
            if stereo && n > 2 {
                let p0: i32 = 3;
                let mut x = itheta;
                let x0 = qn / 2;
                let ft = p0 * (x0 + 1) + x0;
                if encode {
                    ec.encode(
                        (if x <= x0 {
                            p0 * x
                        } else {
                            x - 1 - x0 + (x0 + 1) * p0
                        }) as u32,
                        (if x <= x0 {
                            p0 * (x + 1)
                        } else {
                            x - x0 + (x0 + 1) * p0
                        }) as u32,
                        ft as u32,
                    );
                } else {
                    let fs = ec.decode(ft as u32) as i32;
                    if fs < (x0 + 1) * p0 {
                        x = fs / p0;
                    } else {
                        x = x0 + 1 + (fs - (x0 + 1) * p0);
                    }
                    ec.update_decoder(
                        (if x <= x0 {
                            p0 * x
                        } else {
                            x - 1 - x0 + (x0 + 1) * p0
                        }) as u32,
                        (if x <= x0 {
                            p0 * (x + 1)
                        } else {
                            x - x0 + (x0 + 1) * p0
                        }) as u32,
                        ft as u32,
                    );
                    itheta = x;
                }
            } else if b0 > 1 || stereo {
                if encode {
                    ec.encode_uint(itheta as u32, (qn + 1) as u32);
                } else {
                    itheta = ec.decode_uint((qn + 1) as u32) as i32;
                }
            } else {
                let fs_0: i32;
                let ft_0 = ((qn >> 1) + 1) * ((qn >> 1) + 1);
                if encode {
                    fs_0 = if itheta <= qn >> 1 {
                        itheta + 1
                    } else {
                        qn + 1 - itheta
                    };
                    let fl = if itheta <= qn >> 1 {
                        (itheta * (itheta + 1)) >> 1
                    } else {
                        ft_0 - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1)
                    };
                    ec.encode(fl as u32, (fl + fs_0) as u32, ft_0 as u32);
                } else {
                    let fm = ec.decode(ft_0 as u32) as i32;
                    if fm < ((qn >> 1) * ((qn >> 1) + 1)) >> 1 {
                        itheta = (((8_u32).wrapping_mul(fm as u32).wrapping_add(1).isqrt())
                            .wrapping_sub(1)
                            >> 1) as i32;
                        fs_0 = itheta + 1;
                        let fl_0 = (itheta * (itheta + 1)) >> 1;
                        ec.update_decoder(fl_0 as u32, (fl_0 + fs_0) as u32, ft_0 as u32);
                    } else {
                        itheta = (((2 * (qn + 1)) as u32).wrapping_sub(
                            (8_u32)
                                .wrapping_mul((ft_0 - fm - 1) as u32)
                                .wrapping_add(1)
                                .isqrt(),
                        ) >> 1) as i32;
                        fs_0 = qn + 1 - itheta;
                        let fl_0 = ft_0 - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1);
                        ec.update_decoder(fl_0 as u32, (fl_0 + fs_0) as u32, ft_0 as u32);
                    }
                }
            }
            debug_assert!(itheta >= 0);
            itheta = udiv((itheta * 16384) as u32, qn as u32) as i32;
            #[cfg(feature = "qext")]
            {
                self.ext_b = self
                    .ext_b
                    .min(self.ext_total_bits - self.ext_ec.tell_frac());
                if self.ext_b >= (2 * n) << BITRES
                    && self.ext_total_bits - self.ext_ec.tell_frac() - 1 > 2 << BITRES
                {
                    let extra_bits = 14.min(2.max(sudiv(self.ext_b, (2 * n - 1) << BITRES)));
                    let ext_tell = self.ext_ec.tell_frac();
                    if encode {
                        itheta_q30 -= itheta << 16;
                        itheta_q30 = ((i64::from(itheta_q30)
                            * i64::from(qn)
                            * i64::from((1 << extra_bits) - 1)
                            + (1i64 << 29))
                            >> 30) as i32;
                        itheta_q30 += (1 << (extra_bits - 1)) - 1;
                        itheta_q30 = 0.max(((1 << extra_bits) - 2).min(itheta_q30));
                        self.ext_ec
                            .encode_uint(itheta_q30 as u32, ((1 << extra_bits) - 1) as u32);
                    } else {
                        itheta_q30 = self.ext_ec.decode_uint(((1 << extra_bits) - 1) as u32) as i32;
                    }
                    itheta_q30 -= (1 << (extra_bits - 1)) - 1;
                    itheta_q30 = (itheta << 16)
                        + (i64::from(itheta_q30) * (1i64 << 30)
                            / (i64::from(qn) * i64::from((1 << extra_bits) - 1)))
                            as i32;
                    // Hard bounds on itheta (can only trigger on corrupted bitstreams).
                    itheta_q30 = 0.max(1073741824i32.min(itheta_q30));
                    self.ext_b -= self.ext_ec.tell_frac() - ext_tell;
                } else {
                    itheta_q30 = itheta << 16;
                }
            }
            if encode && stereo {
                if itheta == 0 {
                    A::intensity_stereo(m, x, y, band_e, i);
                } else {
                    A::stereo_split(x, y);
                }
            }
        } else if stereo {
            if encode {
                inv = itheta > 8192 && !self.disable_inv;
                if inv {
                    for yv in y.iter_mut() {
                        *yv = -*yv;
                    }
                }
                A::intensity_stereo(m, x, y, band_e, i);
            }
            if *b > (2) << BITRES && self.remaining_bits > (2) << BITRES {
                if encode {
                    ec.encode_bit_logp(inv, 2);
                } else {
                    inv = ec.decode_bit_logp(2);
                }
            } else {
                inv = false;
            }
            // The stream contains the flag even if it is ignored here, so it is always read above.
            if self.disable_inv {
                inv = false;
            }
            itheta = 0;
            #[cfg(feature = "qext")]
            {
                itheta_q30 = 0;
            }
        }
        let qalloc = ec.tell_frac() - tell;
        *b -= qalloc;
        let delta = if itheta == 0 {
            imid = 32767;
            iside = 0;
            *fill &= ((1) << blocks) - 1;
            -(16384)
        } else if itheta == 16384 {
            imid = 0;
            iside = 32767;
            *fill &= (((1) << blocks) - 1) << blocks;
            16384
        } else {
            imid = i32::from(bitexact_cos(itheta as i16));
            iside = i32::from(bitexact_cos((16384 - itheta) as i16));
            (16384
                + i32::from(((n - 1) << 7) as i16)
                    * i32::from(bitexact_log2tan(iside, imid) as i16))
                >> 15
        };
        SplitCtx {
            inv,
            imid,
            iside,
            delta,
            itheta,
            qalloc,
            #[cfg(feature = "qext")]
            itheta_q30,
        }
    }

    /// Codes the sign of each channel in a band with a single sample, while bits are left.
    // Upstream C: celt/bands.c:quant_band_n1
    #[inline]
    fn quant_band_n1(
        &mut self,
        x: &mut [A::Val32],
        y: Option<&mut [A::Val32]>,
        lowband_out: Option<&mut [A::Val32]>,
        ec: &mut RangeCoder<'_>,
    ) -> u32 {
        let encode = self.encode;
        // c=0: process x
        {
            let mut sign: i32 = 0;
            if self.remaining_bits >= (1) << BITRES {
                if encode {
                    sign = i32::from(x[0] < A::Val32::zeroed());
                    ec.encode_bits(sign as u32, 1);
                } else {
                    sign = ec.decode_bits(1) as i32;
                }
                self.remaining_bits -= (1) << BITRES;
            }
            if self.resynth == Resynthesis::Run {
                x[0] = if sign != 0 { -A::NORM_ONE } else { A::NORM_ONE };
            }
        }
        // c=1: process y (if stereo)
        if let Some(yv) = y {
            let mut sign: i32 = 0;
            if self.remaining_bits >= (1) << BITRES {
                if encode {
                    sign = i32::from(yv[0] < A::Val32::zeroed());
                    ec.encode_bits(sign as u32, 1);
                } else {
                    sign = ec.decode_bits(1) as i32;
                }
                self.remaining_bits -= (1) << BITRES;
            }
            if self.resynth == Resynthesis::Run {
                yv[0] = if sign != 0 { -A::NORM_ONE } else { A::NORM_ONE };
            }
        }
        if let Some(lbo) = lowband_out {
            lbo[0] = A::folding_sample(x[0]);
        }
        1
    }

    /// Encodes or decodes a mono partition.
    ///
    /// It can split the band in two and transmit the energy difference with the
    /// two half-bands, if the band has 1.5 more bits than the largest codebook
    /// takes. It can be called recursively so bands can end up being split in
    /// 16 parts. `lm` falls by 1 with each split, down to -1.
    ///
    /// The other parameters and the result are those of [`Self::quant_band`].
    // Upstream C: celt/bands.c:quant_partition
    fn quant_partition(
        &mut self,
        x: &mut [A::Val32],
        mut b: i32,
        mut blocks: usize,
        lowband: Option<&[A::Val32]>,
        mut lm: i32,
        gain: A::Val32,
        mut fill: u32,
        ec: &mut RangeCoder<'_>,
    ) -> u32 {
        let b0 = blocks;
        let mut cm: u32;
        let m = self.m;
        let i = self.i;
        let spread = self.spread;
        let cache = &m.cache.bits[m.cache.index[(lm + 1) as usize * m.nb_ebands + i] as usize..];
        // A split pays off from 1.5 bits beyond the largest codebook.
        if lm != -1 && b > i32::from(cache[cache[0] as usize]) + 12 && x.len() > 2 {
            let n = x.len() / 2;
            lm -= 1;
            if blocks == 1 {
                fill = fill & 1 | fill << 1;
            }
            blocks = (blocks + 1) >> 1;
            let (x_lo, x_hi) = x.split_at_mut(n);
            let x_hi = &mut x_hi[..n];
            let sctx = self.compute_theta(
                x_lo,
                x_hi,
                &mut b,
                blocks,
                b0,
                lm,
                Split::Halves,
                &mut fill,
                ec,
            );
            let n_bits = n as i32;
            let mut delta = sctx.delta;
            let itheta = sctx.itheta;
            let qalloc = sctx.qalloc;
            let (mid, side) = A::split_gains(&sctx);
            // The quieter half of a time split gets more bits than its energy calls for. The first
            // branch approximates pre-echo masking, and the second one forward masking.
            if b0 > 1 && itheta & 0x3fff != 0 {
                if itheta > 8192 {
                    delta -= delta >> (4 - lm);
                } else {
                    delta = if 0 < delta + (n_bits << 3 >> (5 - lm)) {
                        0
                    } else {
                        delta + (n_bits << 3 >> (5 - lm))
                    };
                }
            }
            let mut mbits = if 0
                > (if b < (b - delta) / 2 {
                    b
                } else {
                    (b - delta) / 2
                }) {
                0
            } else if b < (b - delta) / 2 {
                b
            } else {
                (b - delta) / 2
            };
            let mut sbits = b - mbits;
            self.remaining_bits -= qalloc;
            let next_lowband2 = lowband.map(|lb| &lb[n..]);
            let mut rebalance = self.remaining_bits;
            #[cfg(feature = "qext")]
            let saved_ext_b = self.ext_b;
            #[cfg(feature = "qext")]
            {
                self.ext_b = saved_ext_b / 2;
            }
            if mbits >= sbits {
                {
                    cm = self.quant_partition(
                        x_lo,
                        mbits,
                        blocks,
                        lowband,
                        lm,
                        A::multiply(gain, mid),
                        fill,
                        ec,
                    );
                    rebalance = mbits - (rebalance - self.remaining_bits);
                    if rebalance > (3) << BITRES && itheta != 0 {
                        sbits += rebalance - ((3) << BITRES);
                    }
                    #[cfg(feature = "qext")]
                    {
                        self.ext_b = saved_ext_b / 2;
                    }
                    cm |= self.quant_partition(
                        x_hi,
                        sbits,
                        blocks,
                        next_lowband2,
                        lm,
                        A::multiply(gain, side),
                        fill >> blocks,
                        ec,
                    ) << (b0 >> 1);
                }
            } else {
                {
                    cm = self.quant_partition(
                        x_hi,
                        sbits,
                        blocks,
                        next_lowband2,
                        lm,
                        A::multiply(gain, side),
                        fill >> blocks,
                        ec,
                    ) << (b0 >> 1);
                    rebalance = sbits - (rebalance - self.remaining_bits);
                    if rebalance > (3) << BITRES && itheta != 16384 {
                        mbits += rebalance - ((3) << BITRES);
                    }
                    #[cfg(feature = "qext")]
                    {
                        self.ext_b = saved_ext_b / 2;
                    }
                    cm |= self.quant_partition(
                        x_lo,
                        mbits,
                        blocks,
                        lowband,
                        lm,
                        A::multiply(gain, mid),
                        fill,
                        ec,
                    );
                }
            }
        } else {
            #[cfg(feature = "qext")]
            let n = x.len() as i32;
            #[cfg(feature = "qext")]
            let extra_bits: i32;
            #[cfg(feature = "qext")]
            {
                let mut eb = (self.ext_b / (n - 1)) >> BITRES;
                let ext_remaining_bits = self.ext_total_bits - self.ext_ec.tell_frac();
                if ext_remaining_bits < ((eb + 1) * (n - 1) + n) << BITRES {
                    eb = ((ext_remaining_bits - (n << BITRES)) / (n - 1)) >> BITRES;
                    eb = 0.max(eb - 1);
                }
                extra_bits = 14.min(eb);
            }
            let q = {
                let mut q = bits2pulses(m, i, lm, b);
                let mut curr_bits = pulses2bits(m, i, lm, q);
                self.remaining_bits -= curr_bits;
                // The nearest number of pulses can cost more than the bits left.
                while self.remaining_bits < 0 && q > 0 {
                    self.remaining_bits += curr_bits;
                    q -= 1;
                    curr_bits = pulses2bits(m, i, lm, q);
                    self.remaining_bits -= curr_bits;
                }
                q
            };
            if q != 0 {
                let k = get_pulses(q);
                if let Some(search) = &mut self.search_scratch {
                    cm = alg_quant::<A>(
                        x,
                        bytemuck::cast_slice_mut(self.scratch),
                        search,
                        k,
                        spread,
                        blocks,
                        ec,
                        gain,
                        self.resynth,
                        self.arch,
                        #[cfg(feature = "qext")]
                        &mut *self.ext_ec,
                        #[cfg(feature = "qext")]
                        extra_bits,
                    );
                } else {
                    cm = alg_unquant::<A>(
                        x,
                        bytemuck::cast_slice_mut(self.scratch),
                        k,
                        spread,
                        blocks,
                        ec,
                        gain,
                        #[cfg(feature = "qext")]
                        &mut *self.ext_ec,
                        #[cfg(feature = "qext")]
                        extra_bits,
                    );
                }
            } else {
                #[cfg(feature = "qext")]
                if self.ext_b > (2 * n) << BITRES {
                    // No pulses but have extension bits: use cubic quantization.
                    let mut eb = (self.ext_b / (n - 1)) >> BITRES;
                    let ext_remaining_bits = self.ext_total_bits - self.ext_ec.tell_frac();
                    if ext_remaining_bits < ((eb + 1) * (n - 1) + n) << BITRES {
                        eb = ((ext_remaining_bits - (n << BITRES)) / (n - 1)) >> BITRES;
                        eb = 0.max(eb - 1);
                    }
                    let cubic_bits = 14.min(eb);
                    if self.encode {
                        cm = A::cubic_quant(
                            x,
                            cubic_bits,
                            blocks,
                            &mut *self.ext_ec,
                            gain,
                            self.resynth,
                        );
                    } else {
                        cm = A::cubic_unquant(x, cubic_bits, blocks, &mut *self.ext_ec, gain);
                    }
                } else {
                    cm = 0;
                    if self.resynth == Resynthesis::Run {
                        let cm_mask = (1u32 << blocks) - 1;
                        fill &= cm_mask;
                        if fill == 0 {
                            x.fill(A::Val32::zeroed());
                        } else {
                            if let Some(lb) = lowband {
                                self.seed = A::fold(x, lb, self.seed);
                                cm = fill;
                            } else {
                                self.seed = A::fill_noise(x, self.seed);
                                cm = cm_mask;
                            }
                            A::renormalise_vector(x, gain, self.arch);
                        }
                    }
                }
                #[cfg(not(feature = "qext"))]
                {
                    cm = 0;
                    if self.resynth == Resynthesis::Run {
                        let cm_mask = (1u32 << blocks) - 1;
                        fill &= cm_mask;
                        if fill == 0 {
                            x.fill(A::Val32::zeroed());
                        } else {
                            if let Some(lb) = lowband {
                                self.seed = A::fold(x, lb, self.seed);
                                cm = fill;
                            } else {
                                self.seed = A::fill_noise(x, self.seed);
                                cm = cm_mask;
                            }
                            A::renormalise_vector(x, gain, self.arch);
                        }
                    }
                }
            }
        }
        cm
    }

    /// Encodes or decodes a band for the mono case, and returns a bit for each block with content.
    ///
    /// `b` is in eighths of a bit. `lowband` holds the values to fold from, and
    /// only keeps them with a `lowband_scratch`. `fill` has a bit for each of
    /// its blocks with content.
    ///
    /// The norm of the band becomes `gain`. `lowband_out` receives a copy to
    /// fold from, scaled to an RMS of `gain`.
    // Upstream C: celt/bands.c:quant_band
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    fn quant_band(
        &mut self,
        x: &mut [A::Val32],
        b: i32,
        mut blocks: usize,
        lowband: Option<&mut [A::Val32]>,
        lm: i32,
        lowband_out: Option<&mut [A::Val32]>,
        gain: A::Val32,
        lowband_scratch: Option<&mut [A::Val32]>,
        mut fill: u32,
        ec: &mut RangeCoder<'_>,
    ) -> u32 {
        let n = x.len();
        let mut n_b;

        let mut b0 = blocks;
        let mut time_divide = 0;
        let mut recombine = 0;
        let order = if b0 == 1 {
            BlockOrder::Hadamard
        } else {
            BlockOrder::Time
        };
        let mut cm: u32;
        let encode = self.encode;
        let mut tf_change = self.tf_change;
        n_b = udiv(n as u32, blocks as u32) as usize;
        if n == 1 {
            let y_opt: Option<&mut [A::Val32]> = None;
            return self.quant_band_n1(&mut x[..1], y_opt, lowband_out, ec);
        }
        if tf_change > 0 {
            recombine = tf_change as usize;
        }
        // If we need to transform lowband, copy it into scratch first.
        // After this, `lb_work` is the working lowband buffer (either scratch with
        // copied data, or original lowband, or None).
        let transforms_lowband = recombine != 0 || n_b & 1 == 0 && tf_change < 0 || b0 > 1;
        let mut lb_work: Option<&mut [A::Val32]> = match (lowband, lowband_scratch) {
            (Some(lb), Some(scratch)) if transforms_lowband => {
                let scratch = &mut scratch[..n];
                scratch.copy_from_slice(&lb[..n]);
                Some(scratch)
            }
            (lowband, _) => lowband,
        };

        const BIT_INTERLEAVE_TABLE: [u8; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];

        let mut k = 0;
        while k < recombine {
            if encode {
                A::haar1(x, 1 << k);
            }
            if let Some(ref mut lb) = lb_work {
                A::haar1(&mut lb[..n], 1 << k);
            }
            fill = u32::from(BIT_INTERLEAVE_TABLE[(fill & 0xf) as usize])
                | u32::from(BIT_INTERLEAVE_TABLE[(fill >> 4) as usize]) << 2;
            k += 1;
        }
        blocks >>= recombine;
        n_b <<= recombine;
        while n_b & 1 == 0 && tf_change < 0 {
            if encode {
                A::haar1(x, blocks);
            }
            if let Some(ref mut lb) = lb_work {
                A::haar1(&mut lb[..n], blocks);
            }
            fill |= fill << blocks;
            blocks <<= 1;
            n_b >>= 1;
            time_divide += 1;
            tf_change += 1;
        }
        b0 = blocks;
        if b0 > 1 {
            if encode {
                deinterleave_hadamard(x, n_b >> recombine, b0 << recombine, order, self.scratch);
            }
            if let Some(ref mut lb) = lb_work {
                deinterleave_hadamard(
                    &mut lb[..n],
                    n_b >> recombine,
                    b0 << recombine,
                    order,
                    self.scratch,
                );
            }
        }
        // Pass lowband as read-only to quant_partition
        let lb_ref: Option<&[A::Val32]> = lb_work.as_deref();
        #[cfg(feature = "qext")]
        {
            if self.cap.is_none()
                && b > ((3 * n as i32) << BITRES) + (i32::from(self.m.log_n[self.i]) + 8 + 8 * lm)
            {
                cm = A::cubic_quant_partition(self, x, b, blocks, ec, lm, gain);
            } else {
                cm = self.quant_partition(x, b, blocks, lb_ref, lm, gain, fill, ec);
            }
        }
        #[cfg(not(feature = "qext"))]
        {
            cm = self.quant_partition(x, b, blocks, lb_ref, lm, gain, fill, ec);
        }
        if self.resynth == Resynthesis::Run {
            if b0 > 1 {
                interleave_hadamard(x, n_b >> recombine, b0 << recombine, order, self.scratch);
            }
            blocks = b0;
            k = 0;
            while k < time_divide {
                blocks >>= 1;
                cm |= cm >> blocks;
                A::haar1(x, blocks);
                k += 1;
            }

            const BIT_DEINTERLEAVE_TABLE: [u8; 16] = [
                0, 0x3, 0xc, 0xf, 0x30, 0x33, 0x3c, 0x3f, 0xc0, 0xc3, 0xcc, 0xcf, 0xf0, 0xf3, 0xfc,
                0xff,
            ];

            k = 0;
            while k < recombine {
                cm = u32::from(BIT_DEINTERLEAVE_TABLE[cm as usize]);
                A::haar1(x, 1 << k);
                k += 1;
            }
            blocks <<= recombine;
            if let Some(lbo) = lowband_out {
                A::scale_folding(&mut lbo[..n], x);
            }
            cm &= (1 << blocks) - 1;
        }
        cm
    }

    /// Encodes or decodes a band for the stereo case.
    ///
    /// The band is coded as mid and side, or as the downmix of intensity
    /// stereo. The norm of each channel becomes 1. The other parameters and the
    /// result are those of [`Self::quant_band`].
    // Upstream C: celt/bands.c:quant_band_stereo
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    fn quant_band_stereo(
        &mut self,
        x: &mut [A::Val32],
        y: &mut [A::Val32],
        mut b: i32,
        blocks: usize,
        lowband: Option<&mut [A::Val32]>,
        lm: i32,
        lowband_out: Option<&mut [A::Val32]>,
        lowband_scratch: Option<&mut [A::Val32]>,
        mut fill: u32,
        ec: &mut RangeCoder<'_>,
    ) -> u32 {
        let mut cm: u32;
        let mut mbits: i32;
        let mut sbits: i32;

        let n = x.len();
        let orig_fill = fill;
        let encode = self.encode;
        if n == 1 {
            return self.quant_band_n1(&mut x[..1], Some(&mut y[..1]), lowband_out, ec);
        }
        // When one stereo channel has near-zero energy, copy the other channel's data
        // to avoid numerical issues in the stereo angle computation.
        if encode {
            let e_left = self.band_e[self.i];
            let e_right = self.band_e[self.m.nb_ebands + self.i];
            if e_left < A::MIN_STEREO_ENERGY || e_right < A::MIN_STEREO_ENERGY {
                if e_left > e_right {
                    y.copy_from_slice(x);
                } else {
                    x.copy_from_slice(y);
                }
            }
        }
        let sctx = self.compute_theta(
            x,
            y,
            &mut b,
            blocks,
            blocks,
            lm,
            Split::Stereo,
            &mut fill,
            ec,
        );
        let inv = sctx.inv;
        let delta: i32 = sctx.delta;
        let itheta: i32 = sctx.itheta;
        let qalloc: i32 = sctx.qalloc;
        let (mid, side) = A::split_gains(&sctx);
        // Mid and side are orthogonal. With two samples, a sign is enough to derive one of them
        // from the other.
        if n == 2 {
            let mut sign: i32 = 0;
            mbits = b;
            sbits = 0;
            if itheta != 0 && itheta != 16384 {
                sbits = (1) << BITRES;
            }
            mbits -= sbits;
            let c = i32::from(itheta > 8192);
            self.remaining_bits -= qalloc + sbits;
            if sbits != 0 {
                if encode {
                    sign = if c != 0 {
                        i32::from(
                            A::multiply(y[0], x[1]) - A::multiply(y[1], x[0]) < A::Val32::zeroed(),
                        )
                    } else {
                        i32::from(
                            A::multiply(x[0], y[1]) - A::multiply(x[1], y[0]) < A::Val32::zeroed(),
                        )
                    };
                    ec.encode_bits(sign as u32, 1);
                } else {
                    sign = ec.decode_bits(1) as i32;
                }
            }
            sign = 1 - 2 * sign;
            // `quant_band` codes the stronger of the two. An angle of 16384 clears the low bits of
            // `fill`, but the band still folds from them.
            if c != 0 {
                cm = self.quant_band(
                    y,
                    mbits,
                    blocks,
                    lowband,
                    lm,
                    lowband_out,
                    A::Q31ONE,
                    lowband_scratch,
                    orig_fill,
                    ec,
                );
                x[0] = A::multiple(-sign, y[1]);
                x[1] = A::multiple(sign, y[0]);
            } else {
                cm = self.quant_band(
                    x,
                    mbits,
                    blocks,
                    lowband,
                    lm,
                    lowband_out,
                    A::Q31ONE,
                    lowband_scratch,
                    orig_fill,
                    ec,
                );
                y[0] = A::multiple(-sign, x[1]);
                y[1] = A::multiple(sign, x[0]);
            }
            if self.resynth == Resynthesis::Run {
                A::merge_pair(x, y, mid, side);
            }
        } else {
            mbits = if 0
                > (if b < (b - delta) / 2 {
                    b
                } else {
                    (b - delta) / 2
                }) {
                0
            } else if b < (b - delta) / 2 {
                b
            } else {
                (b - delta) / 2
            };
            sbits = b - mbits;
            self.remaining_bits -= qalloc;
            let mut rebalance = self.remaining_bits;
            #[cfg(feature = "qext")]
            let saved_ext_b = self.ext_b;
            // The mid keeps a norm of 1 for folding, and `stereo_merge` scales it. The side has no
            // bits in `fill`, so nothing is folded into it.
            if mbits >= sbits {
                #[cfg(feature = "qext")]
                let qext_extra = {
                    let mut qext_extra = 0i32;
                    if saved_ext_b != 0
                        && let Some(cap) = self.cap
                    {
                        qext_extra = 0.max((saved_ext_b / 2).min(mbits - cap[self.i] / 2));
                    }
                    qext_extra
                };
                #[cfg(feature = "qext")]
                {
                    self.ext_b = saved_ext_b / 2 + qext_extra;
                }
                cm = self.quant_band(
                    x,
                    mbits,
                    blocks,
                    lowband,
                    lm,
                    lowband_out,
                    A::Q31ONE,
                    lowband_scratch,
                    fill,
                    ec,
                );
                rebalance = mbits - (rebalance - self.remaining_bits);
                if rebalance > (3) << BITRES && itheta != 0 {
                    sbits += rebalance - ((3) << BITRES);
                }
                // Cubic quantization of the mid can use more bits than planned, and the angle of
                // the side has to fit in the rest.
                #[cfg(feature = "qext")]
                if self.cap.is_none() {
                    sbits = sbits.min(self.remaining_bits);
                }
                #[cfg(feature = "qext")]
                {
                    self.ext_b = saved_ext_b / 2 - qext_extra;
                }
                cm |= self.quant_band(
                    y,
                    sbits,
                    blocks,
                    None,
                    lm,
                    None,
                    side,
                    None,
                    fill >> blocks,
                    ec,
                );
            } else {
                #[cfg(feature = "qext")]
                let qext_extra = {
                    let mut qext_extra = 0i32;
                    if saved_ext_b != 0
                        && let Some(cap) = self.cap
                    {
                        qext_extra = 0.max((saved_ext_b / 2).min(sbits - cap[self.i] / 2));
                    }
                    qext_extra
                };
                #[cfg(feature = "qext")]
                {
                    self.ext_b = saved_ext_b / 2 + qext_extra;
                }
                cm = self.quant_band(
                    y,
                    sbits,
                    blocks,
                    None,
                    lm,
                    None,
                    side,
                    None,
                    fill >> blocks,
                    ec,
                );
                rebalance = sbits - (rebalance - self.remaining_bits);
                if rebalance > (3) << BITRES && itheta != 16384 {
                    mbits += rebalance - ((3) << BITRES);
                }
                #[cfg(feature = "qext")]
                {
                    if self.cap.is_none() {
                        mbits = mbits.min(self.remaining_bits);
                    }
                    self.ext_b = saved_ext_b / 2 - qext_extra;
                }
                cm |= self.quant_band(
                    x,
                    mbits,
                    blocks,
                    lowband,
                    lm,
                    lowband_out,
                    A::Q31ONE,
                    lowband_scratch,
                    fill,
                    ec,
                );
            }
        }
        if self.resynth == Resynthesis::Run {
            if n != 2 {
                A::stereo_merge(x, y, mid, self.arch);
            }
            if inv {
                for y in y.iter_mut() {
                    *y = -*y;
                }
            }
        }
        cm
    }
}

#[cfg(feature = "qext")]
impl BandCtx<'_, '_, Float> {
    /// Codes a band of the quality extension with cubic quantization, for more bits than PVQ uses.
    ///
    /// As long as we have more than two bits of depth, this splits all the way
    /// to an `lm` of 0 (not -1 like PVQ).
    // Upstream C: celt/bands.c:cubic_quant_partition
    pub(crate) fn cubic_quant_partition(
        &mut self,
        x: &mut [f32],
        mut b: i32,
        blocks: usize,
        ec: &mut RangeCoder<'_>,
        mut lm: i32,
        gain: f32,
    ) -> u32 {
        let n = x.len() as i32;
        debug_assert!(lm >= 0);
        self.remaining_bits = (ec.buffer_bits() << BITRES) - ec.tell_frac();
        b = b.min(self.remaining_bits);
        if lm == 0 || b <= (2 * n) << BITRES {
            b = (b + ((n - 1) << BITRES) / 2).min(self.remaining_bits);
            // Resolution left after coding the cube face
            let res = ((b - (1 << BITRES) - i32::from(self.m.log_n[self.i]) - (lm << BITRES) - 1)
                / (n - 1))
                >> BITRES;
            let res = 14.min(0.max(res));
            let ret = if self.encode {
                cubic_quant(x, res, blocks, ec, gain, self.resynth)
            } else {
                cubic_unquant(x, res, blocks, ec, gain)
            };
            self.remaining_bits = (ec.buffer_bits() << BITRES) - ec.tell_frac();
            ret
        } else {
            let (x_lo, x_hi) = x.split_at_mut(x.len() / 2);
            let x_hi = &mut x_hi[..x_lo.len()];
            lm -= 1;
            let b_new = (blocks + 1) >> 1;
            // Allocate bits for theta (1-16 bits)
            let theta_res = 16.min((b >> BITRES) / (n - 1) + 1);
            let qtheta = if self.encode {
                let raw_itheta = stereo_itheta(x_lo, x_hi, Split::Halves, self.arch);
                let q = (raw_itheta + (1 << (29 - theta_res))) >> (30 - theta_res);
                ec.encode_uint(q as u32, ((1 << theta_res) + 1) as u32);
                q
            } else {
                ec.decode_uint(((1 << theta_res) + 1) as u32) as i32
            };
            let itheta_q30 = qtheta << (30 - theta_res);
            b -= theta_res << BITRES;
            let delta = ((n - 1) * 23 * ((itheta_q30 >> 16) - 8192)) >> (17 - BITRES);
            let g1 = cos_norm2(itheta_q30 as f32 * (1.0f32 / (1i32 << 30) as f32));
            let g2 = cos_norm2(1.0f32 - itheta_q30 as f32 * (1.0f32 / (1i32 << 30) as f32));
            let (b1, b2);
            if itheta_q30 == 0 {
                b1 = b;
                b2 = 0;
            } else if itheta_q30 == 1073741824 {
                b1 = 0;
                b2 = b;
            } else {
                b1 = b.min(0.max((b - delta) / 2));
                b2 = b - b1;
            }
            let mut cm = self.cubic_quant_partition(x_lo, b1, b_new, ec, lm, gain * g1);
            cm |= self.cubic_quant_partition(x_hi, b2, b_new, ec, lm, gain * g2);
            cm
        }
    }
}

/// The fields of [`BandCtx`] restored between the two roundings of theta.
#[derive(Copy, Clone, Debug)]
struct BandCtxSnapshot {
    encode: bool,
    resynth: Resynthesis,
    i: usize,
    intensity: usize,
    spread: Spread,
    tf_change: i32,
    remaining_bits: i32,
    seed: u32,
    arch: Arch,
    theta_rounding: ThetaRounding,
    disable_inv: bool,
    avoid_split_noise: bool,
    #[cfg(feature = "qext")]
    ext_total_bits: i32,
    #[cfg(feature = "qext")]
    ext_b: i32,
}

/// Gains and bits of mid and side, or of the two halves of a band.
///
/// The squares of the gains add up to 1, so the angle gives both.
// Upstream C: celt/bands.c:split_ctx
#[derive(Copy, Clone, Debug)]
pub(crate) struct SplitCtx {
    /// Set if intensity stereo inverts the right channel.
    inv: bool,
    /// The gain of the first vector in Q15.
    pub(crate) imid: i32,
    /// The gain of the second vector in Q15.
    pub(crate) iside: i32,
    /// The side minus mid allocation that minimizes squared error, in eighths of a bit.
    delta: i32,
    /// From 0, with all energy in the first vector, to 16384, with all of it in the second.
    itheta: i32,
    /// The size of the coded angle, in eighths of a bit.
    qalloc: i32,
    /// [`Self::itheta`] refined by the quality extension, from 0 to `1 << 30`.
    #[cfg(feature = "qext")]
    itheta_q30: i32,
}

/// Approximates `cos(x * pi / 2)` in Q15, for an `x` in Q14 from 64 to 16383.
///
/// This approximation is designed to be bit-exact on any platform. Bit
/// exactness with this approximation is important because it has an impact on
/// the bit allocation.
// Upstream C: celt/bands.c:bitexact_cos
#[inline]
#[must_use]
pub fn bitexact_cos(x: i16) -> i16 {
    let tmp = (4096 + i32::from(x) * i32::from(x)) >> 13;
    let x2 = tmp as i16;
    let x2 = (32767 - i32::from(x2)
        + ((16384
            + i32::from(x2)
                * i32::from(
                    (-(7651)
                        + ((16384
                            + i32::from(x2)
                                * i32::from(
                                    (8277 + ((16384 + i32::from(-626_i16) * i32::from(x2)) >> 15))
                                        as i16,
                                ))
                            >> 15)) as i16,
                ))
            >> 15)) as i16;
    (1 + i32::from(x2)) as i16
}

/// Approximates `log2(isin / icos)` in Q11, with the same result on every platform.
// Upstream C: celt/bands.c:bitexact_log2tan
#[must_use]
pub fn bitexact_log2tan(mut isin: i32, mut icos: i32) -> i32 {
    let lc = ilog(icos as u32);
    let ls = ilog(isin as u32);
    icos <<= 15 - lc;
    isin <<= 15 - ls;
    (ls - lc) * ((1) << 11)
        + ((16384
            + i32::from(isin as i16)
                * i32::from(
                    (((16384 + i32::from(isin as i16) * i32::from(-2597_i16)) >> 15) + 7932) as i16,
                ))
            >> 15)
        - ((16384
            + i32::from(icos as i16)
                * i32::from(
                    (((16384 + i32::from(icos as i16) * i32::from(-2597_i16)) >> 15) + 7932) as i16,
                ))
            >> 15)
}

/// Computes the weights to use for optimizing normalized distortion across channels.
///
/// `ex` and `ey` are the amplitudes of the channels. We use the amplitude to
/// weight square distortion, which means that we use the square root of the
/// value we would have been using if we wanted to minimize the MSE in the
/// non-normalized domain. This roughly corresponds to some quick-and-dirty
/// perceptual experiments of the upstream authors to measure inter-aural
/// masking (there doesn't seem to be any published data on the topic).
// Upstream C: celt/bands.c:compute_channel_weights
pub(crate) fn compute_channel_weights(mut ex: f32, mut ey: f32, w: &mut [f32]) {
    // Adjustment to make the weights a bit more conservative.
    let min_e = if ex < ey { ex } else { ey };
    ex += min_e / 3.0f32;
    ey += min_e / 3.0f32;
    w[0] = ex;
    w[1] = ey;
}

/// Replaces `x` by the sum of both channels, weighted by their amplitudes.
// Upstream C: celt/bands.c:intensity_stereo
#[inline]
pub(crate) fn intensity_stereo(m: &CustomMode, x: &mut [f32], y: &[f32], band_e: &[f32], i: usize) {
    let left = band_e[i];
    let right = band_e[i + m.nb_ebands];
    let norm = EPSILON + sqrt(1e-15f32 + left * left + right * right);
    let a1 = left / norm;
    let a2 = right / norm;
    for (xv, &r) in x.iter_mut().zip(y) {
        let l = *xv;
        *xv = a1 * l + a2 * r;
    }
}

/// Replaces left and right by mid and side, scaled by `sqrt(0.5)`.
///
/// The side is right minus left.
// Upstream C: celt/bands.c:stereo_split
#[inline]
pub(crate) fn stereo_split(x: &mut [f32], y: &mut [f32]) {
    for (xv, yv) in x.iter_mut().zip(y) {
        let l = FRAC_1_SQRT_2 * *xv;
        let r = FRAC_1_SQRT_2 * *yv;
        *xv = l + r;
        *yv = r - l;
    }
}

/// Replaces mid and side by left and right, with a norm of 1 each.
///
/// `mid` is the gain of the mid. The one of the side is already applied.
// Upstream C: celt/bands.c:stereo_merge
#[inline]
pub(crate) fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32, _arch: Arch) {
    let (xp, side) = dual_inner_prod(y, x, y, x.len(), _arch);
    let xp = mid * xp;
    let mid2 = mid;
    // The energies of left and right.
    let el = mid2 * mid2 + side - 2.0f32 * xp;
    let er = mid2 * mid2 + side + 2.0f32 * xp;
    if er < 6e-4f32 || el < 6e-4f32 {
        y.copy_from_slice(x);
        return;
    }
    let lgain = rsqrt(el);
    let rgain = rsqrt(er);
    for (xv, yv) in x.iter_mut().zip(y) {
        let l = mid * *xv;
        let r = *yv;
        *xv = lgain * (l - r);
        *yv = rgain * (l + r);
    }
}

/// Returns the gains of both vectors of a split.
#[inline]
#[must_use]
pub(crate) fn split_gains(split: &SplitCtx) -> (f32, f32) {
    #[cfg(feature = "qext")]
    {
        let _ = (split.imid, split.iside);
        let theta = split.itheta_q30 as f32 * (1.0f32 / (1i32 << 30) as f32);
        (cos_norm2(theta), cos_norm2(1.0f32 - theta))
    }
    #[cfg(not(feature = "qext"))]
    {
        let gain = |gain: i32| 1.0f32 / 32768.0f32 * gain as f32;
        (gain(split.imid), gain(split.iside))
    }
}

/// Fills `x` with noise, and returns the new state of the noise generator.
// Upstream C: celt/bands.c:quant_partition
#[inline]
pub(crate) fn fill_noise(x: &mut [f32], mut seed: u32) -> u32 {
    for x in x {
        seed = lcg_rand(seed);
        *x = (seed as i32 >> 20) as f32;
    }
    seed
}

/// Copies `lowband` with a bit of noise, and returns the new state of the noise generator.
// Upstream C: celt/bands.c:quant_partition
#[inline]
pub(crate) fn fold(x: &mut [f32], lowband: &[f32], mut seed: u32) -> u32 {
    for (x, &l) in x.iter_mut().zip(lowband) {
        // About 48 dB below the RMS of `lowband`.
        let mut tmp = 1.0f32 / 256.0f32;
        seed = lcg_rand(seed);
        tmp = if seed & 0x8000 != 0 { tmp } else { -tmp };
        *x = l + tmp;
    }
    seed
}

/// Copies a band for folding, scaled from a norm of 1 to an RMS of 1.
// Upstream C: celt/bands.c:quant_band
#[inline]
pub(crate) fn scale_folding(out: &mut [f32], x: &[f32]) {
    let gain = sqrt(x.len() as i32 as f32);
    for (out, &x) in out.iter_mut().zip(x) {
        *out = gain * x;
    }
}

/// Replaces mid and side by left and right, in a band with two samples.
// Upstream C: celt/bands.c:quant_band_stereo
#[inline]
pub(crate) fn merge_pair(x: &mut [f32], y: &mut [f32], mid: f32, side: f32) {
    x[0] *= mid;
    x[1] *= mid;
    y[0] *= side;
    y[1] *= side;
    let tmp0 = x[0];
    x[0] = tmp0 - y[0];
    y[0] += tmp0;
    let tmp1 = x[1];
    x[1] = tmp1 - y[1];
    y[1] += tmp1;
}

/// Replaces the folding values of the first channel by the mean of both channels.
// Upstream C: celt/bands.c:quant_all_bands
#[inline]
pub(crate) fn average_norms(norm: &mut [f32], norm2: &[f32]) {
    for (norm, &norm2) in norm.iter_mut().zip(norm2) {
        *norm = 0.5f32 * (*norm + norm2);
    }
}

/// Returns the inner product of `x` and `y`, multiplied by `w`.
// Upstream C: celt/bands.c:quant_all_bands
#[inline]
#[must_use]
pub(crate) fn weighted_product(w: f32, x: &[f32], y: &[f32], arch: Arch) -> f32 {
    w * inner_prod(x, y, x.len(), arch)
}

/// Returns the resolution to give to the split parameter theta.
///
/// This is the number of steps of the angle, an even number up to 256, or 1 if
/// the angle is not coded. `b`, `offset` and `pulse_cap` are in eighths of a
/// bit.
// Upstream C: celt/bands.c:compute_qn
#[inline]
fn compute_qn(n: i32, b: i32, offset: i32, pulse_cap: i32, split: Split) -> i32 {
    const EXP2_TABLE8: [i16; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let mut n2 = 2 * n - 1;
    if split == Split::Stereo && n == 2 {
        n2 -= 1;
    }
    let mut qb = sudiv(b + n2 * offset, n2);
    // The limit leaves enough bits for a pulse in the side at an angle of 16384. Nothing is folded
    // into the side, so it would collapse without one.
    qb = if b - pulse_cap - ((4) << 3) < qb {
        b - pulse_cap - ((4) << 3)
    } else {
        qb
    };
    qb = if ((8) << 3) < qb { (8) << 3 } else { qb };
    let qn = if qb < (1) << BITRES >> 1 {
        1
    } else {
        let raw = i32::from(EXP2_TABLE8[(qb & 0x7) as usize]) >> (14 - (qb >> BITRES));
        ((raw + 1) >> 1) << 1
    };
    debug_assert!(qn <= 256);
    qn
}

/// Duplicates enough of the first band folding data to be able to fold the second band.
///
/// This is for hybrid frames, and copies no data for CELT-only mode. `norm2` is
/// the data of the second channel for dual stereo.
// Upstream C: celt/bands.c:special_hybrid_folding
#[inline]
fn special_hybrid_folding<T: Copy>(
    m: &CustomMode,
    norm: &mut [T],
    norm2: Option<&mut [T]>,
    start: usize,
    m_stride: usize,
) {
    let ebands = &m.ebands;
    let n1 = m_stride * (ebands[start + 1] - ebands[start]) as usize;
    let n2 = m_stride * (ebands[start + 2] - ebands[start + 1]) as usize;
    norm.copy_within(2 * n1 - n2..n1, n1);
    if let Some(norm2) = norm2 {
        norm2.copy_within(2 * n1 - n2..n1, n1);
    }
}

/// Copies of a band, kept while the encoder tries both roundings of theta.
#[derive(derive_more::Debug)]
struct ThetaRdoScratch<'a, T> {
    #[debug(skip)]
    x: &'a mut [T],
    #[debug(skip)]
    y: &'a mut [T],
    #[debug(skip)]
    x2: &'a mut [T],
    #[debug(skip)]
    y2: &'a mut [T],
    #[debug(skip)]
    norm2: &'a mut [T],
    #[debug(skip)]
    bytes: &'a mut [u8],
}

impl<'a, T: Pod> ThetaRdoScratch<'a, T> {
    /// The values that hold the packet bytes, at most 1275 of them.
    const BYTES_LEN: usize = 1275usize.div_ceil(4);
    const LEN: usize = 5 * MAX_BAND + Self::BYTES_LEN;

    fn new(scratch: &'a mut [T]) -> Self {
        let (x, scratch) = scratch.split_at_mut(MAX_BAND);
        let (y, scratch) = scratch.split_at_mut(MAX_BAND);
        let (x2, scratch) = scratch.split_at_mut(MAX_BAND);
        let (y2, scratch) = scratch.split_at_mut(MAX_BAND);
        let (norm2, scratch) = scratch.split_at_mut(MAX_BAND);
        Self {
            x,
            y,
            x2,
            y2,
            norm2,
            bytes: bytemuck::cast_slice_mut(&mut scratch[..Self::BYTES_LEN]),
        }
    }
}

/// Borrows a band's lowband, transform scratch and output from `norm` and `scratch`.
fn split_norm<'a, T: Copy>(
    norm: &'a mut [T],
    scratch: &'a mut [T],
    lowband: Option<usize>,
    out: usize,
    n: usize,
) -> (Option<&'a mut [T]>, Option<&'a mut [T]>, &'a mut [T]) {
    match lowband {
        // The second band of a hybrid frame can overwrite its own lowband, so it reads a copy. The
        // copy is free to transform in place, and needs no scratch.
        Some(start) if start + n > out => {
            let lowband = &mut scratch[..n];
            lowband.copy_from_slice(&norm[start..start + n]);
            (Some(lowband), None, &mut norm[out..])
        }
        Some(start) => {
            let (lowbands, out) = norm.split_at_mut(out);
            (Some(&mut lowbands[start..start + n]), Some(scratch), out)
        }
        None => (None, Some(scratch), &mut norm[out..]),
    }
}

/// Whether the two channels of a band are coded together.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum StereoCoding {
    /// Mid and side, or a single vector from the intensity band on.
    Joint,
    /// Two separate channels below the intensity band, and jointly from there on.
    Dual,
}

/// Encodes or decodes the residual spectrum of the bands from `start` to `end - 1`.
///
/// `x_` is the normalized residual, and `y_` that of the second channel.
/// `band_e` is the square root of the energy for each band, and only the
/// encoder reads it. `collapse_masks` is the anti-collapse tracking mask. It
/// receives a mask for each band and channel, with a bit for each block with
/// content.
///
/// Amounts of bits are in eighths of a bit. `pulses` is the bit allocation (per
/// band) for PVQ. `total_bits` is the total number of bits that can be used for
/// the frame (including the ones already spent), and `balance` is the number of
/// unallocated bits. `coded_bands` is the last band to receive bits + 1, and
/// `intensity` is the first band to use intensity stereo. `tf_res` is the
/// time-frequency resolution change.
///
/// `blocks` is the number of short blocks of the frame, or 1 for a long block.
/// `lm` is log2 of the number of short blocks fitting in the frame, which are
/// 2.5 ms long in Opus.
///
/// `scratch` holds at least [`decode_scratch_len`] values, or
/// [`encode_scratch_len`] to encode, and its contents never affect the result.
// Upstream C: celt/bands.c:quant_all_bands
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn quant_all_bands<'a, A: Celt>(
    direction: Direction,
    m: &'a CustomMode,
    start: usize,
    end: usize,
    x_: &mut [A::Val32],
    mut y_: Option<&mut [A::Val32]>,
    collapse_masks: &mut [u8],
    band_e: &'a [A::Val32],
    pulses: &mut [i32],
    blocks: usize,
    spread: Spread,
    stereo_coding: StereoCoding,
    intensity: usize,
    tf_res: &mut [i32],
    total_bits: i32,
    mut balance: i32,
    ec: &mut RangeCoder<'_>,
    lm: i32,
    coded_bands: usize,
    seed: &mut u32,
    complexity: u8,
    arch: Arch,
    phase_inversion: PhaseInversion,
    scratch: &mut [A::Val32],
    #[cfg(feature = "qext")] ext_ec: &mut RangeCoder<'a>,
    #[cfg(feature = "qext")] extra_pulses: &[i32],
    #[cfg(feature = "qext")] ext_total_bits: i32,
    #[cfg(feature = "qext")] cap: Option<&[i32]>,
) {
    debug_assert!(
        end <= m.nb_ebands,
        "quant_all_bands: end {} > nb_ebands {}",
        end,
        m.nb_ebands
    );

    let encode = direction == Direction::Encode;
    let mut dual_stereo = stereo_coding == StereoCoding::Dual;
    let channels = if y_.is_some() { 2 } else { 1 };
    // Slices of the exact length let the compiler drop the bounds checks in the band loop.
    let ebands = &m.ebands[..=end];
    let pulses = &pulses[..end];
    let tf_res = &tf_res[..end];
    let collapse_masks = &mut collapse_masks[..channels * end];
    let first_bin = |band: usize| (ebands[band] as usize) << lm;

    let mut lowband_offset = 0;
    let mut update_lowband = true;
    let norm_offset = (m.ebands[start] as usize) << lm;
    let theta_rdo = encode && y_.is_some() && !dual_stereo && complexity >= 8;
    // The search saves only the main coder, so it needs a frame without the quality extension.
    #[cfg(feature = "qext")]
    let theta_rdo = theta_rdo && cap.is_some() && ext_total_bits == 0;
    let resynth = !encode || theta_rdo;
    // No band folds from the last one, so it needs no space.
    let norm_size = ((m.ebands[m.nb_ebands - 1] as usize) << lm) - norm_offset;

    let (norm, scratch) = scratch.split_at_mut(channels * MAX_NORM);
    let (ctx_scratch, lowband_scratch) = scratch.split_at_mut(PVQ_SCRATCH_LEN);
    let (lowband_scratch, encode_scratch) = lowband_scratch.split_at_mut(MAX_BAND);
    let (norm, norm2) = norm[..channels * norm_size].split_at_mut(norm_size);

    let (search_scratch, mut rdo) = if encode {
        let (search, rdo) = encode_scratch.split_at_mut(PVQ_SEARCH_SCRATCH_LEN);
        let rdo = theta_rdo.then(|| ThetaRdoScratch::new(rdo));
        (Some(search), rdo)
    } else {
        (None, None)
    };

    #[cfg(feature = "qext")]
    let mut ext_balance: i32 = 0;
    #[cfg(feature = "qext")]
    let mut ext_tell: i32 = 0;

    let mut ctx = BandCtx::<A> {
        encode,
        resynth: if resynth {
            Resynthesis::Run
        } else {
            Resynthesis::Skip
        },
        m,
        i: 0,
        intensity,
        spread,
        tf_change: 0,
        remaining_bits: 0,
        band_e,
        seed: *seed,
        arch,
        disable_inv: phase_inversion == PhaseInversion::Disabled,
        theta_rounding: ThetaRounding::Nearest,
        avoid_split_noise: blocks > 1,
        scratch: ctx_scratch,
        search_scratch,
        #[cfg(feature = "qext")]
        ext_ec,
        #[cfg(feature = "qext")]
        ext_total_bits,
        #[cfg(feature = "qext")]
        ext_b: 0,
        #[cfg(feature = "qext")]
        cap,
    };

    for i in start..end {
        ctx.i = i;
        let last = i == end - 1;
        let band_start = first_bin(i);
        let band_end = first_bin(i + 1);
        debug_assert!(band_end > band_start);
        let n = band_end - band_start;
        let tell = ec.tell_frac();
        if i != start {
            balance -= tell;
        }
        let remaining_bits = total_bits - tell - 1;
        ctx.remaining_bits = remaining_bits;
        let b: i32 = if i < coded_bands {
            let curr_balance = sudiv(balance, 3.min(coded_bands - i) as i32);
            0.max(16383.min((remaining_bits + 1).min(pulses[i] + curr_balance)))
        } else {
            0
        };
        // QEXT: per-band extension bit allocation
        #[cfg(feature = "qext")]
        let ext_b: i32;
        #[cfg(feature = "qext")]
        {
            if i != start {
                ext_balance += extra_pulses[i - 1] + ext_tell;
            }
            ext_tell = ctx.ext_ec.tell_frac();
            if i != start {
                ext_balance -= ext_tell;
            }
            if i < coded_bands {
                let ext_curr_balance = sudiv(ext_balance, 3.min(coded_bands - i) as i32);
                ext_b = 0.max(
                    16383.min((ext_total_bits - ext_tell).min(extra_pulses[i] + ext_curr_balance)),
                );
            } else {
                ext_b = 0;
            }
            ctx.ext_b = ext_b;
        }
        if resynth
            && (band_start - norm_offset >= n || i == start + 1)
            && (update_lowband || lowband_offset == 0)
        {
            lowband_offset = i;
        }
        if i == start + 1 {
            special_hybrid_folding(m, norm, dual_stereo.then_some(&mut *norm2), start, 1 << lm);
        }
        let tf_change: i32 = tf_res[i];
        ctx.tf_change = tf_change;

        // For bands beyond eff_ebands, use norm buffer as dummy X/Y
        let use_norm_xy = i >= m.eff_ebands as usize;
        let have_scratch = !use_norm_xy && (!last || theta_rdo);

        let mut x_cm: u32;
        let mut y_cm: u32;
        // `lowband` is where the band's folding source starts in the norm buffer.
        let lowband = if lowband_offset != 0
            && (spread != Spread::Aggressive || blocks > 1 || tf_change < 0)
        {
            // This ensures we never repeat spectral content within one band.
            let lowband = (first_bin(lowband_offset) - norm_offset).saturating_sub(n);
            let first = lowband + norm_offset;
            let mut fold_start = lowband_offset - 1;
            while first_bin(fold_start) > first {
                fold_start -= 1;
            }
            let mut fold_end = lowband_offset;
            while fold_end < i && first_bin(fold_end) < first + n {
                fold_end += 1;
            }
            // The source can overlap several bands, so this combines their masks.
            x_cm = 0;
            y_cm = 0;
            for masks in
                collapse_masks[channels * fold_start..channels * fold_end].chunks_exact(channels)
            {
                x_cm |= u32::from(masks[0]);
                y_cm |= u32::from(masks[channels - 1]);
            }
            Some(lowband)
        } else {
            // Without a source, noise fills all blocks.
            y_cm = (1 << blocks) - 1;
            x_cm = y_cm;
            None
        };
        // `out` is where the band's own values start in the norm buffer.
        let out = band_start - norm_offset;
        if dual_stereo && i == intensity {
            dual_stereo = false;
            if resynth {
                A::average_norms(&mut norm[..out], &norm2[..out]);
            }
        }

        if use_norm_xy {
            // Beyond eff_ebands: use norm buffer as dummy X/Y, no lowband/scratch needed.
            #[cfg(feature = "qext")]
            {
                ctx.ext_b = 0;
            }
            if channels == 2 {
                if dual_stereo {
                    // These bands have no bins in `x_` and `y_`, so both channels share a dummy.
                    let dummy = &mut norm[..n];
                    x_cm = ctx.quant_band(
                        dummy,
                        b / 2,
                        blocks,
                        None,
                        lm,
                        None,
                        A::Q31ONE,
                        None,
                        x_cm,
                        ec,
                    );
                    y_cm = ctx.quant_band(
                        dummy,
                        b / 2,
                        blocks,
                        None,
                        lm,
                        None,
                        A::Q31ONE,
                        None,
                        y_cm,
                        ec,
                    );
                } else {
                    let (dummy_x, dummy_rest) = norm.split_at_mut(n);
                    let dummy_y = &mut dummy_rest[..n];
                    x_cm = ctx.quant_band_stereo(
                        dummy_x,
                        dummy_y,
                        b,
                        blocks,
                        None,
                        lm,
                        None,
                        None,
                        x_cm | y_cm,
                        ec,
                    );
                    y_cm = x_cm;
                }
            } else {
                let dummy = &mut norm[..n];
                x_cm = ctx.quant_band(
                    dummy,
                    b,
                    blocks,
                    None,
                    lm,
                    None,
                    A::Q31ONE,
                    None,
                    x_cm | y_cm,
                    ec,
                );
                y_cm = x_cm;
            }
        } else if dual_stereo && let Some(y) = &mut y_ {
            let x_band = &mut x_[band_start..band_end];
            let y_band = &mut y[band_start..band_end];
            #[cfg(feature = "qext")]
            {
                ctx.ext_b = ext_b / 2;
            }
            let (lowband_x, scratch, lowband_out) =
                split_norm(norm, lowband_scratch, lowband, out, n);
            x_cm = ctx.quant_band(
                x_band,
                b / 2,
                blocks,
                lowband_x,
                lm,
                (!last).then_some(lowband_out),
                A::Q31ONE,
                scratch.filter(|_| have_scratch),
                x_cm,
                ec,
            );
            // Upstream's decoder scratch for the last effective band is that band of X, so Y's
            // copy of its lowband into the scratch overwrites the decoded X.
            let scratch_is_x_band = have_scratch && !encode && i == m.eff_ebands as usize - 1;
            if scratch_is_x_band {
                lowband_scratch[..n].copy_from_slice(x_band);
            }
            #[cfg(feature = "qext")]
            {
                ctx.ext_b = ext_b / 2;
            }
            let (lowband_y, scratch, lowband_out) =
                split_norm(norm2, lowband_scratch, lowband, out, n);
            y_cm = ctx.quant_band(
                y_band,
                b / 2,
                blocks,
                lowband_y,
                lm,
                (!last).then_some(lowband_out),
                A::Q31ONE,
                scratch.filter(|_| have_scratch),
                y_cm,
                ec,
            );
            if scratch_is_x_band {
                x_band.copy_from_slice(&lowband_scratch[..n]);
            }
        } else {
            let x_band = &mut x_[band_start..band_end];
            if let Some(y) = &mut y_ {
                let y_band = &mut y[band_start..band_end];
                if let Some(rdo) = &mut rdo
                    && i < intensity
                {
                    let mut w = [A::Val16::zeroed(); 2];
                    A::compute_channel_weights(band_e[i], band_e[i + m.nb_ebands], &mut w);
                    let cm: u32 = x_cm | y_cm;
                    let ec_save = ec.snapshot();
                    let start_bytes = ec.range_bytes();
                    let ctx_save = ctx.snapshot();
                    rdo.x[..n].copy_from_slice(x_band);
                    rdo.y[..n].copy_from_slice(y_band);
                    ctx.theta_rounding = ThetaRounding::Down;
                    let (lowband_x, scratch, lowband_out) =
                        split_norm(norm, lowband_scratch, lowband, out, n);
                    x_cm = ctx.quant_band_stereo(
                        x_band,
                        y_band,
                        b,
                        blocks,
                        lowband_x,
                        lm,
                        (!last).then_some(lowband_out),
                        scratch,
                        cm,
                        ec,
                    );
                    let dist0 = A::weighted_product(w[0], &rdo.x[..n], x_band, arch)
                        + A::weighted_product(w[1], &rdo.y[..n], y_band, arch);
                    let cm2: u32 = x_cm;
                    let ec_save2 = ec.snapshot();
                    let ctx_save2 = ctx.snapshot();
                    rdo.x2[..n].copy_from_slice(x_band);
                    rdo.y2[..n].copy_from_slice(y_band);
                    if !last {
                        rdo.norm2[..n].copy_from_slice(&norm[out..out + n]);
                    }
                    let bytes = start_bytes..ec.buffer().len();
                    let bytes_save = &mut rdo.bytes[..bytes.len()];
                    bytes_save.copy_from_slice(&ec.buffer()[bytes.clone()]);
                    // Restore the state to round up.
                    ec.restore(ec_save);
                    ctx.restore(ctx_save);
                    x_band.copy_from_slice(&rdo.x[..n]);
                    y_band.copy_from_slice(&rdo.y[..n]);
                    if i == start + 1 {
                        special_hybrid_folding(
                            m,
                            norm,
                            dual_stereo.then_some(&mut *norm2),
                            start,
                            1 << lm,
                        );
                    }
                    ctx.theta_rounding = ThetaRounding::Up;
                    let (lowband_x, scratch, lowband_out) =
                        split_norm(norm, lowband_scratch, lowband, out, n);
                    x_cm = ctx.quant_band_stereo(
                        x_band,
                        y_band,
                        b,
                        blocks,
                        lowband_x,
                        lm,
                        (!last).then_some(lowband_out),
                        scratch,
                        cm,
                        ec,
                    );
                    let dist1 = A::weighted_product(w[0], &rdo.x[..n], x_band, arch)
                        + A::weighted_product(w[1], &rdo.y[..n], y_band, arch);
                    if dist0 >= dist1 {
                        x_cm = cm2;
                        ec.restore(ec_save2);
                        ctx.restore(ctx_save2);
                        x_band.copy_from_slice(&rdo.x2[..n]);
                        y_band.copy_from_slice(&rdo.y2[..n]);
                        if !last {
                            norm[out..out + n].copy_from_slice(&rdo.norm2[..n]);
                        }
                        ec.buffer_mut()[bytes].copy_from_slice(bytes_save);
                    }
                } else {
                    ctx.theta_rounding = ThetaRounding::Nearest;
                    let (lowband_x, scratch, lowband_out) =
                        split_norm(norm, lowband_scratch, lowband, out, n);
                    x_cm = ctx.quant_band_stereo(
                        x_band,
                        y_band,
                        b,
                        blocks,
                        lowband_x,
                        lm,
                        (!last).then_some(lowband_out),
                        scratch.filter(|_| have_scratch),
                        x_cm | y_cm,
                        ec,
                    );
                }
            } else {
                // Mono mode (use_norm_xy already handled above)
                let (lowband_x, scratch, lowband_out) =
                    split_norm(norm, lowband_scratch, lowband, out, n);
                x_cm = ctx.quant_band(
                    x_band,
                    b,
                    blocks,
                    lowband_x,
                    lm,
                    (!last).then_some(lowband_out),
                    A::Q31ONE,
                    scratch.filter(|_| have_scratch),
                    x_cm | y_cm,
                    ec,
                );
            }
            y_cm = x_cm;
        }
        let masks = &mut collapse_masks[channels * i..channels * (i + 1)];
        masks[0] = x_cm as u8;
        masks[channels - 1] = y_cm as u8;
        balance += pulses[i] + tell;
        // Folding needs a source with more than 1 bit per sample.
        update_lowband = b > (n as i32) << BITRES;
        ctx.avoid_split_noise = false;
    }
    *seed = ctx.seed;
}
