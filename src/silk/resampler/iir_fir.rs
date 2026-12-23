//! Combined IIR/FIR resampler.
//!
//! Upstream C: `silk/resampler_private_IIR_FIR.c`

#![forbid(unsafe_code)]

use super::{
    rom::{RESAMPLER_ORDER_FIR_12, SILK_RESAMPLER_FRAC_FIR_12},
    up2_hq::{ResamplerUp2HqState, silk_resampler_private_up2_hq},
};
use crate::silk::{
    define::MAX_FS_KHZ,
    resampler::{RESAMPLER_MAX_BATCH_SIZE_MS, ResamplerParams},
    sigproc_fix::{silk_rshift_round, silk_sat16},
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
            let coef = SILK_RESAMPLER_FRAC_FIR_12[fraction][tap];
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

/// Upstream C: silk/resampler_private_IIR_FIR.c:silk_resampler_private_IIR_FIR_INTERPOL
#[inline]
fn silk_resampler_private_iir_fir_interpol<'a>(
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

        out[0] = silk_sat16(silk_rshift_round(res_q15, 15)) as i16;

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

/// Upsamples `in_0` into `out`, and overwrites `buf`.
///
/// Upstream C: silk/resampler_private_IIR_FIR.c:silk_resampler_private_IIR_FIR
/* Upsample using a combination of allpass-based 2x upsampling and FIR interpolation */
pub(super) fn silk_resampler_private_iir_fir(
    resampler_params: &ResamplerParams,
    state: &mut ResamplerIirFirState,
    buf: &mut IirFirBuffer,
    mut out: &mut [i16],
    mut in_0: &[i16],
) {
    let mut n_samples_in: usize;
    let mut max_index_q16: i32;
    /* Copy buffered samples to start of buffer */
    buf[0..RESAMPLER_ORDER_FIR_12].copy_from_slice(&state.fir_state);

    /* Iterate over blocks of frameSizeIn input samples */
    let index_increment_q16 = resampler_params.inv_ratio_q16;
    loop {
        n_samples_in = in_0.len().min(resampler_params.batch_size);
        silk_resampler_private_up2_hq(
            &mut state.up2_hq,
            &mut buf[RESAMPLER_ORDER_FIR_12..][..n_samples_in * 2],
            &in_0[..n_samples_in],
        );
        max_index_q16 = ((n_samples_in as u32) << (16 + 1)) as i32; /* + 1 because 2x upsampling */
        out = silk_resampler_private_iir_fir_interpol(out, buf, max_index_q16, index_increment_q16);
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

    /* Copy last part of filtered signal to the state for the next call */
    state
        .fir_state
        .copy_from_slice(&buf[n_samples_in * 2..][..RESAMPLER_ORDER_FIR_12]);
}
