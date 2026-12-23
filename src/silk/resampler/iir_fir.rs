//! Resampler for ratios above 1.
//!
//! Upstream C: `silk/resampler_private_IIR_FIR.c`
//! Upstream C: `silk/resampler_private_up2_HQ.c`

#![forbid(unsafe_code)]

use crate::silk::{
    constants::MAX_FS_KHZ,
    fixed_point::{rshift_round, sat16},
    resampler::{
        RESAMPLER_MAX_BATCH_SIZE_MS, ResamplerParams,
        tables::{
            RESAMPLER_FRAC_FIR_12, RESAMPLER_ORDER_FIR_12, RESAMPLER_UP2_HQ_0, RESAMPLER_UP2_HQ_1,
        },
    },
};

/// The interpolation filters, each with both of its halves.
///
/// The second half of a filter is the first half of the opposite fraction's, reversed.
static INTERPOLATION_FILTERS: [[i16; RESAMPLER_ORDER_FIR_12]; 12] = {
    let mut filters = [[0; RESAMPLER_ORDER_FIR_12]; 12];
    let mut fraction = 0;
    while fraction < 12 {
        let mut tap = 0;
        while tap < 4 {
            let coef = RESAMPLER_FRAC_FIR_12[fraction][tap];
            filters[fraction][tap] = coef;
            filters[11 - fraction][7 - tap] = coef;
            tap += 1;
        }
        fraction += 1;
    }
    filters
};

#[derive(Default, Copy, Clone, derive_more::Debug)]
pub(super) struct ResamplerIirFirState {
    #[debug(skip)]
    up2_hq: ResamplerUp2HqState,
    #[debug(skip)]
    fir_state: [i16; RESAMPLER_ORDER_FIR_12],
}

impl ResamplerIirFirState {
    /// Upsamples `in_0` into `out`, and overwrites `buf`.
    ///
    /// Upstream C: silk/resampler_private_IIR_FIR.c:silk_resampler_private_IIR_FIR
    /* Upsample using a combination of allpass-based 2x upsampling and FIR interpolation */
    pub(super) fn resample(
        &mut self,
        resampler_params: &ResamplerParams,
        buf: &mut IirFirBuffer,
        mut out: &mut [i16],
        mut in_0: &[i16],
    ) {
        let mut n_samples_in: usize;
        let mut max_index_q16: i32;
        /* Copy buffered samples to start of buffer */
        buf[0..RESAMPLER_ORDER_FIR_12].copy_from_slice(&self.fir_state);

        /* Iterate over blocks of frameSizeIn input samples */
        let index_increment_q16 = resampler_params.inv_ratio_q16;
        loop {
            n_samples_in = in_0.len().min(resampler_params.batch_size);
            self.up2_hq.resample(
                &mut buf[RESAMPLER_ORDER_FIR_12..][..n_samples_in * 2],
                &in_0[..n_samples_in],
            );
            max_index_q16 = ((n_samples_in as u32) << (16 + 1)) as i32; /* + 1 because 2x upsampling */
            out = iir_fir_interpol(out, buf, max_index_q16, index_increment_q16);
            in_0 = &in_0[n_samples_in..];

            if in_0.is_empty() {
                break;
            }

            /* More iterations to do; copy last part of filtered signal to beginning of buffer */
            buf.copy_within(
                n_samples_in * 2..n_samples_in * 2 + RESAMPLER_ORDER_FIR_12,
                0,
            );
        }

        /* Copy last part of filtered signal to the self for the next call */
        self.fir_state
            .copy_from_slice(&buf[n_samples_in * 2..][..RESAMPLER_ORDER_FIR_12]);
    }
}

/// Upstream C: silk/resampler_private_IIR_FIR.c:silk_resampler_private_IIR_FIR_INTERPOL
#[inline]
fn iir_fir_interpol<'a>(
    mut out: &'a mut [i16],
    buf: &[i16],
    max_index_q16: i32,
    index_increment_q16: i32,
) -> &'a mut [i16] {
    /* Interpolate upsampled signal and store in output array */
    let mut index_q16 = 0;
    while index_q16 < max_index_q16 {
        let table_index = ((i64::from(index_q16 & 0xffff) * 12_i64) >> 16) as usize;
        let window = &buf[(index_q16 >> 16) as usize..][..RESAMPLER_ORDER_FIR_12];

        let mut res_q15 = 0;
        for (&sample, &coef) in window.iter().zip(&INTERPOLATION_FILTERS[table_index]) {
            res_q15 += i32::from(sample) * i32::from(coef);
        }

        out[0] = sat16(rshift_round(res_q15, 15)) as i16;

        out = &mut out[1..];

        index_q16 += index_increment_q16;
    }

    out
}

/// The filter's history followed by a batch of input samples at twice their rate.
///
/// Only inputs of at most `MAX_FS_KHZ` are upsampled.
pub(super) type IirFirBuffer =
    [i16; 2 * MAX_FS_KHZ * RESAMPLER_MAX_BATCH_SIZE_MS as usize + RESAMPLER_ORDER_FIR_12];

#[derive(Default, Copy, Clone, derive_more::Debug)]
pub(super) struct ResamplerUp2HqState {
    #[debug(skip)]
    iir_state: [i32; 6],
}

impl ResamplerUp2HqState {
    /// Upstream C: silk/resampler_private_up2_HQ.c:silk_resampler_private_up2_HQ
    /* Upsample by a factor 2, high quality */
    /* Uses 2nd Order allpass filters for the 2x upsampling, followed by a      */
    /* notch filter just above Nyquist.                                         */
    pub(super) fn resample(&mut self, out: &mut [i16], in_0: &[i16]) {
        debug_assert_eq!(out.len(), 2 * in_0.len());
        debug_assert!(RESAMPLER_UP2_HQ_0[0] > 0);
        debug_assert!(RESAMPLER_UP2_HQ_0[1] > 0);
        debug_assert!(RESAMPLER_UP2_HQ_0[2] < 0);
        debug_assert!(RESAMPLER_UP2_HQ_1[0] > 0);
        debug_assert!(RESAMPLER_UP2_HQ_1[1] > 0);
        debug_assert!(RESAMPLER_UP2_HQ_1[2] < 0);

        let s = &mut self.iir_state;

        /* Internal variables and self are in Q10 format */
        for k in 0..in_0.len() {
            /* Convert to Q10 */
            let in32 = ((i32::from(in_0[k]) as u32) << 10) as i32;

            /* First all-pass section for even output sample */
            let y = in32 - s[0];
            let x = ((i64::from(y) * i64::from(RESAMPLER_UP2_HQ_0[0])) >> 16) as i32;
            let out32_1 = s[0] + x;
            s[0] = in32 + x;

            /* Second all-pass section for even output sample */
            let y = out32_1 - s[1];
            let x = ((i64::from(y) * i64::from(RESAMPLER_UP2_HQ_0[1])) >> 16) as i32;
            let out32_2 = s[1] + x;
            s[1] = out32_1 + x;

            /* Third all-pass section for even output sample */
            let y = out32_2 - s[2];
            let x =
                (i64::from(y) + ((i64::from(y) * i64::from(RESAMPLER_UP2_HQ_0[2])) >> 16)) as i32;
            let out32_1 = s[2] + x;
            s[2] = out32_2 + x;

            /* Apply gain in Q15, convert back to int16 and store to output */
            out[2 * k] = (if (if 10 == 1 {
                (out32_1 >> 1) + (out32_1 & 1)
            } else {
                ((out32_1 >> (10 - 1)) + 1) >> 1
            }) > i32::from(i16::MAX)
            {
                i32::from(i16::MAX)
            } else if (if 10 == 1 {
                (out32_1 >> 1) + (out32_1 & 1)
            } else {
                ((out32_1 >> (10 - 1)) + 1) >> 1
            }) < i32::from(i16::MIN)
            {
                i32::from(i16::MIN)
            } else if 10 == 1 {
                (out32_1 >> 1) + (out32_1 & 1)
            } else {
                ((out32_1 >> (10 - 1)) + 1) >> 1
            }) as i16;

            /* First all-pass section for odd output sample */
            let y = in32 - s[3];
            let x = ((i64::from(y) * i64::from(RESAMPLER_UP2_HQ_1[0])) >> 16) as i32;
            let out32_1 = s[3] + x;
            s[3] = in32 + x;

            /* second all-pass section for odd output sample */
            let y = out32_1 - s[4];
            let x = ((i64::from(y) * i64::from(RESAMPLER_UP2_HQ_1[1])) >> 16) as i32;
            let out32_2 = s[4] + x;
            s[4] = out32_1 + x;

            /* Third all-pass section for odd output sample */
            let y = out32_2 - s[5];
            let x =
                (i64::from(y) + ((i64::from(y) * i64::from(RESAMPLER_UP2_HQ_1[2])) >> 16)) as i32;
            let out32_1 = s[5] + x;
            s[5] = out32_2 + x;

            /* Apply gain in Q15, convert back to int16 and store to output */
            out[2 * k + 1] = (if (if 10 == 1 {
                (out32_1 >> 1) + (out32_1 & 1)
            } else {
                ((out32_1 >> (10 - 1)) + 1) >> 1
            }) > i32::from(i16::MAX)
            {
                i32::from(i16::MAX)
            } else if (if 10 == 1 {
                (out32_1 >> 1) + (out32_1 & 1)
            } else {
                ((out32_1 >> (10 - 1)) + 1) >> 1
            }) < i32::from(i16::MIN)
            {
                i32::from(i16::MIN)
            } else if 10 == 1 {
                (out32_1 >> 1) + (out32_1 & 1)
            } else {
                ((out32_1 >> (10 - 1)) + 1) >> 1
            }) as i16;
        }
    }
}
