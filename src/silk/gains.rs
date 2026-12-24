//! Quantization of subframe gains.
//!
//! Upstream C: `silk/gain_quant.c`
//! Upstream C: `silk/tables_gain.c`

use std::cmp;

use crate::silk::{
    constants::{
        MAX_DELTA_GAIN_QUANT, MAX_QGAIN_DB, MIN_DELTA_GAIN_QUANT, MIN_QGAIN_DB, N_LEVELS_QGAIN,
    },
    fixed_point::{limit, lin2log, log2lin, smulwb},
    indices::CodingMode,
};

const OFFSET: i32 = MIN_QGAIN_DB * 128 / 6 + 16 * 128;

const SCALE_Q16: i32 =
    (65536 * (N_LEVELS_QGAIN as i32 - 1)) / (((MAX_QGAIN_DB - MIN_QGAIN_DB) * 128) / 6);

const INV_SCALE_Q16: i32 =
    (65536 * (((MAX_QGAIN_DB - MIN_QGAIN_DB) * 128) / 6)) / (N_LEVELS_QGAIN as i32 - 1);

pub(crate) const GAIN_ICDF: [[u8; 8]; 3] = [
    [224, 112, 44, 15, 3, 2, 1, 0],
    [254, 237, 192, 132, 70, 23, 4, 0],
    [255, 252, 226, 155, 61, 11, 2, 0],
];

pub(crate) const DELTA_GAIN_ICDF: [u8; 41] = [
    250, 245, 234, 203, 71, 50, 42, 38, 35, 33, 31, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18,
    17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
];

///
/// Gain scalar quantization with hysteresis, uniform on log scale
///
/// ```text
/// ind[ MAX_NB_SUBFR ]        O     gain indices
/// gain_q16[ MAX_NB_SUBFR ]   I/O   gains (quantized out)
/// prev_ind                   I/O   last index in previous frame
/// cond_coding                I     type of conditional coding of the first gain
/// nb_subfr                   I     number of subframes
/// ```
/// Upstream C: silk/gain_quant.c:silk_gains_quant
pub(crate) fn quantize_gains(
    ind: &mut [i8],
    gain_q16: &mut [i32],
    prev_ind: &mut i8,
    cond_coding: CodingMode,
) {
    for (k, (out, gain)) in ind.iter_mut().zip(gain_q16.iter_mut()).enumerate() {
        /* Convert to log scale, scale, floor() */
        let mut ind = smulwb(SCALE_Q16, lin2log(*gain) - OFFSET) as i8;

        /* Round towards previous quantized gain (hysteresis) */
        if ind < *prev_ind {
            ind += 1;
        }
        ind = limit(ind, 0, N_LEVELS_QGAIN - 1);

        /* Compute delta indices and limit */
        if k == 0 && cond_coding != CodingMode::Conditionally {
            /* Full index */
            ind = limit(ind, *prev_ind + MIN_DELTA_GAIN_QUANT, N_LEVELS_QGAIN - 1);
            *prev_ind = ind;
        } else {
            /* Delta index */
            ind -= *prev_ind;

            /* Double the quantization step size for large gain increases, so that the max gain level can be reached */
            let double_step_size_threshold = 2 * MAX_DELTA_GAIN_QUANT - N_LEVELS_QGAIN + *prev_ind;
            if ind > double_step_size_threshold {
                ind = double_step_size_threshold + (ind - double_step_size_threshold + 1) / 2;
            }

            ind = limit(ind, MIN_DELTA_GAIN_QUANT, MAX_DELTA_GAIN_QUANT);

            /* Accumulate deltas */
            if ind > double_step_size_threshold {
                *prev_ind += ind * 2 - double_step_size_threshold;
                *prev_ind = cmp::min(*prev_ind, N_LEVELS_QGAIN - 1);
            } else {
                *prev_ind += ind;
            }

            /* Shift to make non-negative */
            ind -= MIN_DELTA_GAIN_QUANT;
        }

        *out = ind;

        /* Scale and convert to linear scale */
        *gain = log2lin(cmp::min(
            smulwb(INV_SCALE_Q16, i32::from(*prev_ind)) + OFFSET,
            3967, /* 3967 = 31 in Q7 */
        ));
    }
}

///
/// Gains scalar dequantization, uniform on log scale
///
/// ```text
/// gain_q16[ MAX_NB_SUBFR ]   O     quantized gains
/// ind[ MAX_NB_SUBFR ]        I     gain indices
/// prev_ind                   I/O   last index in previous frame
/// cond_coding                I     type of conditional coding of the first gain
/// nb_subfr                   I     number of subframes
/// ```
/// Upstream C: silk/gain_quant.c:silk_gains_dequant
pub(crate) fn dequantize_gains(
    gain_q16: &mut [i32],
    ind: &[i8],
    prev_ind: &mut i8,
    cond_coding: CodingMode,
) {
    for (k, (out, &ind)) in gain_q16.iter_mut().zip(ind.iter()).enumerate() {
        if k == 0 && cond_coding != CodingMode::Conditionally {
            /* Gain index is not allowed to go down more than 16 steps (~21.8 dB) */
            *prev_ind = cmp::max(ind, *prev_ind - 16);
        } else {
            /* Delta index */
            let ind_tmp = ind + MIN_DELTA_GAIN_QUANT;

            /* Accumulate deltas */
            let double_step_size_threshold = 2 * MAX_DELTA_GAIN_QUANT - N_LEVELS_QGAIN + *prev_ind;
            if ind_tmp > double_step_size_threshold {
                *prev_ind += ind_tmp * 2 - double_step_size_threshold;
            } else {
                *prev_ind += ind_tmp;
            }
        }
        *prev_ind = limit(*prev_ind, 0, N_LEVELS_QGAIN - 1);

        /* Scale and convert to linear scale */
        *out = log2lin(cmp::min(
            smulwb(INV_SCALE_Q16, i32::from(*prev_ind)) + OFFSET,
            3967, /* 3967 = 31 in Q7 */
        ));
    }
}

///
/// Compute unique identifier of gain indices vector
/// Upstream C: silk/gain_quant.c:silk_gains_ID
#[inline]
#[must_use]
pub(crate) fn gain_indices_id(ind: &[i8]) -> i32 {
    assert!(ind.len() <= 4);
    let mut gains_id = 0;

    for &ind in ind {
        gains_id = i32::from(ind) | (gains_id << 8);
    }

    gains_id
}
