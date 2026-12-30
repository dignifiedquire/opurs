//! Laplace-distributed entropy coding.
// Upstream C: `celt/laplace.c`

use crate::celt::range_coder::RangeCoder;

// Upstream C: celt/laplace.c
const LAPLACE_LOG_MINP: i32 = 0;
/// The minimum probability of an energy delta (out of 32768).
// Upstream C: celt/laplace.c
pub const LAPLACE_MINP: i32 = (1) << LAPLACE_LOG_MINP;
/// The minimum number of guaranteed representable energy deltas (in one direction).
// Upstream C: celt/laplace.c
pub const LAPLACE_NMIN: i32 = 16;

/// Returns the probability of 1, and of -1, less [`LAPLACE_MINP`] in Q15.
///
/// `fs0` is the probability of 0 in Q15. `decay` is positive and at most 11456.
// Upstream C: celt/laplace.c:ec_laplace_get_freq1
fn laplace_freq1(fs0: u32, decay: i32) -> u32 {
    let ft: u32 = ((32768 - LAPLACE_MINP * (2 * LAPLACE_NMIN)) as u32).wrapping_sub(fs0);
    ft.wrapping_mul((16384 - decay) as u32) >> 15
}

impl RangeCoder<'_> {
    /// Encodes a value assumed to be the realization of a Laplace-distributed random process.
    ///
    /// `fs` is the probability of 0, multiplied by 32768. `decay` is the ratio
    /// of the probabilities of consecutive values, multiplied by 16384.
    ///
    /// This returns the coded value, which is the nearest one that can be
    /// coded.
    // Upstream C: celt/laplace.c:ec_laplace_encode
    #[must_use]
    pub fn encode_laplace(&mut self, value: i32, mut fs: u32, decay: i32) -> i32 {
        let mut fl: u32;
        let mut val: i32 = value;
        fl = 0;
        if val != 0 {
            let mut i: i32;
            let s: i32 = -i32::from(val < 0);
            val = (val + s) ^ s;
            fl = fs;
            fs = laplace_freq1(fs, decay);
            i = 1;
            // The probability falls with each step, until only `LAPLACE_MINP` is left.
            while fs > 0 && i < val {
                fs = fs.wrapping_mul(2);
                fl = fl.wrapping_add(fs.wrapping_add((2 * LAPLACE_MINP) as u32));
                fs = fs.wrapping_mul(decay as u32) >> 15;
                i += 1;
            }
            // Each value from here on has the probability `LAPLACE_MINP`, as long as any is left.
            if fs == 0 {
                let mut ndi_max: i32;
                ndi_max = (32768_u32
                    .wrapping_sub(fl)
                    .wrapping_add(LAPLACE_MINP as u32)
                    .wrapping_sub(1)
                    >> LAPLACE_LOG_MINP) as i32;
                ndi_max = (ndi_max - s) >> 1;
                let di: i32 = if val - i < ndi_max - 1 {
                    val - i
                } else {
                    ndi_max - 1
                };
                fl = fl.wrapping_add(((2 * di + 1 + s) * LAPLACE_MINP) as u32);
                fs = if (((1) << 0) as u32) < 32768_u32.wrapping_sub(fl) {
                    ((1) << 0) as u32
                } else {
                    32768_u32.wrapping_sub(fl)
                };
                debug_assert!(fl.wrapping_add(fs) <= 32768);
                debug_assert!(fs > 0);
                // Without this return, the compiler computes this rare case for every value.
                self.encode_bin(fl, fl.wrapping_add(fs), 15);
                return (i + di + s) ^ s;
            }
            fs = fs.wrapping_add(LAPLACE_MINP as u32);
            fl = fl.wrapping_add(fs & !s as u32);
            debug_assert!(fl.wrapping_add(fs) <= 32768);
            debug_assert!(fs > 0);
        }
        self.encode_bin(fl, fl.wrapping_add(fs), 15);
        value
    }

    /// Decodes a value assumed to be the realization of a Laplace-distributed random process.
    ///
    /// `fs` and `decay` are the same as in [`Self::encode_laplace`].
    // Upstream C: celt/laplace.c:ec_laplace_decode
    pub fn decode_laplace(&mut self, mut fs: u32, decay: i32) -> i32 {
        let mut val: i32 = 0;
        let mut fl: u32;

        let fm: u32 = self.decode_bin(15);
        fl = 0;
        if fm >= fs {
            val += 1;
            fl = fs;
            fs = (laplace_freq1(fs, decay)).wrapping_add(LAPLACE_MINP as u32);
            while fs > LAPLACE_MINP as u32 && fm >= fl.wrapping_add(2_u32.wrapping_mul(fs)) {
                fs = fs.wrapping_mul(2);
                fl = fl.wrapping_add(fs);
                fs = fs
                    .wrapping_sub((2 * LAPLACE_MINP) as u32)
                    .wrapping_mul(decay as u32)
                    >> 15;
                fs = fs.wrapping_add(LAPLACE_MINP as u32);
                val += 1;
            }
            // Each value from here on has the probability `LAPLACE_MINP`.
            if fs <= LAPLACE_MINP as u32 {
                let di: i32 = (fm.wrapping_sub(fl) >> (LAPLACE_LOG_MINP + 1)) as i32;
                val += di;
                fl = fl.wrapping_add((2 * di * LAPLACE_MINP) as u32);
            }
            if fm < fl.wrapping_add(fs) {
                val = -val;
            } else {
                fl = fl.wrapping_add(fs);
            }
        }
        debug_assert!(fl < 32768);
        debug_assert!(fs > 0);
        debug_assert!(fl <= fm);
        debug_assert!(fm < fl.wrapping_add(fs).min(32768));
        self.update_decoder(
            fl,
            if fl.wrapping_add(fs) < 32768 {
                fl.wrapping_add(fs)
            } else {
                32768
            },
            32768,
        );
        val
    }

    /// Encodes a value of any size, as a sign and steps of up to 7.
    ///
    /// `p0` is the probability of 0, and `decay` is the ratio of the
    /// probabilities of consecutive values. Both are in Q15.
    // Upstream C: celt/laplace.c:ec_laplace_encode_p0
    #[cfg(feature = "dred")]
    pub(crate) fn encode_laplace_p0(&mut self, value: i32, p0: u16, decay: u16) {
        let sign_icdf: [u16; 3] = [32768 - p0, (32768 - p0) / 2, 0];
        let s = if value == 0 {
            0
        } else if value > 0 {
            1
        } else {
            2
        };
        self.encode_icdf16(s, &sign_icdf, 15);
        let mut value = value.unsigned_abs() as i32;
        if value != 0 {
            let mut icdf = [0u16; 8];
            icdf[0] = 7.max(decay);
            for i in 1..7 {
                icdf[i] = ((7 - i) as u16)
                    .max(((i32::from(icdf[i - 1]) * i32::from(decay)) >> 15) as u16);
            }
            icdf[7] = 0;
            value -= 1;
            loop {
                self.encode_icdf16(value.min(7), &icdf, 15);
                value -= 7;
                if value < 0 {
                    break;
                }
            }
        }
    }

    /// Decodes a value coded by [`Self::encode_laplace_p0`] with the same `p0` and `decay`.
    // Upstream C: celt/laplace.c:ec_laplace_decode_p0
    #[cfg(feature = "dred")]
    pub(crate) fn decode_laplace_p0(&mut self, p0: u16, decay: u16) -> i32 {
        let sign_icdf: [u16; 3] = [32768 - p0, (32768 - p0) / 2, 0];
        let mut s = self.decode_icdf16(&sign_icdf, 15);
        if s == 2 {
            s = -1;
        }
        if s != 0 {
            let mut icdf = [0u16; 8];
            icdf[0] = 7.max(decay);
            for i in 1..7 {
                icdf[i] = ((7 - i) as u16)
                    .max(((i32::from(icdf[i - 1]) * i32::from(decay)) >> 15) as u16);
            }
            icdf[7] = 0;
            let mut value: i32 = 1;
            loop {
                let v = self.decode_icdf16(&icdf, 15);
                value += v;
                if v != 7 {
                    break;
                }
            }
            s * value
        } else {
            0
        }
    }
}
