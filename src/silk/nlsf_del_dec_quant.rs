//! nlsf delayed-decision quantization.
//!
//! Upstream c: `silk/NLSF_del_dec_quant.c`

use crate::silk::{
    define::{NLSF_QUANT_DEL_DEC_STATES, NLSF_QUANT_MAX_AMPLITUDE, NLSF_QUANT_MAX_AMPLITUDE_EXT},
    typedefs::SILK_INT32_MAX,
};

/// The rates of the indices from -10 to 10, with zeros for the seven the codebook has rates for.
const OUTER_RATES_Q5: [i16; 21] = {
    let mut rates_q5 = [0; 21];
    let mut amplitude = NLSF_QUANT_MAX_AMPLITUDE;
    while amplitude <= NLSF_QUANT_MAX_AMPLITUDE_EXT {
        let rate_q5 = (280 + 43 * (amplitude - NLSF_QUANT_MAX_AMPLITUDE)) as i16;
        rates_q5[(NLSF_QUANT_MAX_AMPLITUDE_EXT - amplitude) as usize] = rate_q5;
        rates_q5[(NLSF_QUANT_MAX_AMPLITUDE_EXT + amplitude) as usize] = rate_q5;
        amplitude += 1;
    }
    rates_q5
};

/// Upstream c: silk/NLSF_del_dec_quant.c:silk_NLSF_del_dec_quant
pub(crate) fn silk_nlsf_del_dec_quant(
    indices: &mut [i8],
    x_q10: &[i16],
    w_q5: &[i16],
    pred_coef_q8: &[u8],
    ec_ix: &[i16],
    ec_rates_q5: &[u8],
    quant_step_size_q16: i32,
    inv_quant_step_size_q6: i16,
    mu_q20: i32,
    order: i16,
) -> i32 {
    let mut _i: i32;
    let mut j: i32;
    let mut n_states: i32;
    let mut ind_tmp: i32;
    let mut ind_min_max: i32;
    let mut ind_max_min: i32;
    let mut in_q10: i32;
    let mut res_q10: i32;
    let mut pred_q10: i32;
    let mut diff_q10: i32;
    let mut rate0_q5: i32;
    let mut rate1_q5: i32;
    let mut out0_q10: i16;
    let mut out1_q10: i16;
    let mut rd_tmp_q25: i32;
    let mut min_q25: i32;
    let mut min_max_q25: i32;
    let mut max_min_q25: i32;
    let mut ind_sort: [i32; 4] = [0; 4];
    let mut ind: [[i8; 16]; 4] = [[0; 16]; 4];
    let mut prev_out_q10: [i16; 8] = [0; 8];
    let mut rd_q25: [i32; 8] = [0; 8];
    let mut rd_min_q25: [i32; 4] = [0; 4];
    let mut rd_max_q25: [i32; 4] = [0; 4];
    let mut out0_q10_table: [i32; 20] = [0; 20];
    let mut out1_q10_table: [i32; 20] = [0; 20];
    _i = -NLSF_QUANT_MAX_AMPLITUDE_EXT;
    while _i < NLSF_QUANT_MAX_AMPLITUDE_EXT {
        out0_q10 = ((_i as u32) << 10) as i32 as i16;
        out1_q10 = (i32::from(out0_q10) + 1024) as i16;
        if _i > 0 {
            out0_q10 =
                (i32::from(out0_q10) - (0.1f64 * f64::from((1) << 10) + 0.5f64) as i32) as i16;
            out1_q10 =
                (i32::from(out1_q10) - (0.1f64 * f64::from((1) << 10) + 0.5f64) as i32) as i16;
        } else if _i == 0 {
            out1_q10 =
                (i32::from(out1_q10) - (0.1f64 * f64::from((1) << 10) + 0.5f64) as i32) as i16;
        } else if _i == -1 {
            out0_q10 =
                (i32::from(out0_q10) + (0.1f64 * f64::from((1) << 10) + 0.5f64) as i32) as i16;
        } else {
            out0_q10 =
                (i32::from(out0_q10) + (0.1f64 * f64::from((1) << 10) + 0.5f64) as i32) as i16;
            out1_q10 =
                (i32::from(out1_q10) + (0.1f64 * f64::from((1) << 10) + 0.5f64) as i32) as i16;
        }
        out0_q10_table[(_i + NLSF_QUANT_MAX_AMPLITUDE_EXT) as usize] =
            (i32::from(out0_q10) * i32::from(quant_step_size_q16 as i16)) >> 16;
        out1_q10_table[(_i + NLSF_QUANT_MAX_AMPLITUDE_EXT) as usize] =
            (i32::from(out1_q10) * i32::from(quant_step_size_q16 as i16)) >> 16;
        _i += 1;
    }
    n_states = 1;
    rd_q25[0_usize] = 0;
    prev_out_q10[0_usize] = 0;
    _i = i32::from(order) - 1;
    while _i >= 0 {
        let mut rates_q5 = OUTER_RATES_Q5;
        let inner_rates_q5 = &ec_rates_q5[ec_ix[_i as usize] as usize..][1..8];
        for (rate_q5, &inner_rate_q5) in rates_q5[7..14].iter_mut().zip(inner_rates_q5) {
            *rate_q5 = i16::from(inner_rate_q5);
        }
        in_q10 = i32::from(x_q10[_i as usize]);
        j = 0;
        while j < n_states {
            pred_q10 = (i32::from(i16::from(pred_coef_q8[_i as usize]))
                * i32::from(prev_out_q10[j as usize]))
                >> 8;
            res_q10 = in_q10 - pred_q10;
            ind_tmp = (i32::from(inv_quant_step_size_q6) * i32::from(res_q10 as i16)) >> 16;
            ind_tmp = ind_tmp.clamp(-(10), 10 - 1);
            ind[j as usize][_i as usize] = ind_tmp as i8;
            let level = (ind_tmp + NLSF_QUANT_MAX_AMPLITUDE_EXT) as usize;
            out0_q10 = (i32::from(out0_q10_table[level] as i16) + pred_q10) as i16;
            out1_q10 = (i32::from(out1_q10_table[level] as i16) + pred_q10) as i16;
            prev_out_q10[j as usize] = out0_q10;
            prev_out_q10[(j + n_states) as usize] = out1_q10;
            rate0_q5 = i32::from(rates_q5[level]);
            rate1_q5 = i32::from(rates_q5[level + 1]);
            rd_tmp_q25 = rd_q25[j as usize];
            diff_q10 = in_q10 - i32::from(out0_q10);
            rd_q25[j as usize] = rd_tmp_q25
                + i32::from(diff_q10 as i16)
                    * i32::from(diff_q10 as i16)
                    * i32::from(w_q5[_i as usize])
                + i32::from(mu_q20 as i16) * i32::from(rate0_q5 as i16);
            diff_q10 = in_q10 - i32::from(out1_q10);
            rd_q25[(j + n_states) as usize] = rd_tmp_q25
                + i32::from(diff_q10 as i16)
                    * i32::from(diff_q10 as i16)
                    * i32::from(w_q5[_i as usize])
                + i32::from(mu_q20 as i16) * i32::from(rate1_q5 as i16);
            j += 1;
        }
        if n_states <= NLSF_QUANT_DEL_DEC_STATES / 2 {
            j = 0;
            while j < n_states {
                ind[(j + n_states) as usize][_i as usize] =
                    (i32::from(ind[j as usize][_i as usize]) + 1) as i8;
                j += 1;
            }
            n_states = ((n_states as u32) << 1) as i32;
            j = n_states;
            while j < NLSF_QUANT_DEL_DEC_STATES {
                ind[j as usize][_i as usize] = ind[(j - n_states) as usize][_i as usize];
                j += 1;
            }
        } else {
            // The better half is a coin toss, and a branch on it would mispredict.
            let (rd_low_q25, rd_high_q25) = rd_q25.split_at_mut(ind_sort.len());
            let (prev_low_q10, prev_high_q10) = prev_out_q10.split_at_mut(ind_sort.len());
            for j in 0..ind_sort.len() {
                let (rd0_q25, rd1_q25) = (rd_low_q25[j], rd_high_q25[j]);
                let (prev0_q10, prev1_q10) = (prev_low_q10[j], prev_high_q10[j]);
                let is_swapped = rd0_q25 > rd1_q25;
                rd_min_q25[j] = rd0_q25.min(rd1_q25);
                rd_max_q25[j] = rd0_q25.max(rd1_q25);
                rd_low_q25[j] = rd_min_q25[j];
                rd_high_q25[j] = rd_max_q25[j];
                prev_low_q10[j] = if is_swapped { prev1_q10 } else { prev0_q10 };
                prev_high_q10[j] = if is_swapped { prev0_q10 } else { prev1_q10 };
                ind_sort[j] = j as i32 + i32::from(is_swapped) * NLSF_QUANT_DEL_DEC_STATES;
            }
            loop {
                min_max_q25 = SILK_INT32_MAX;
                max_min_q25 = 0;
                ind_min_max = 0;
                ind_max_min = 0;
                j = 0;
                while j < NLSF_QUANT_DEL_DEC_STATES {
                    if min_max_q25 > rd_max_q25[j as usize] {
                        min_max_q25 = rd_max_q25[j as usize];
                        ind_min_max = j;
                    }
                    if max_min_q25 < rd_min_q25[j as usize] {
                        max_min_q25 = rd_min_q25[j as usize];
                        ind_max_min = j;
                    }
                    j += 1;
                }
                if min_max_q25 >= max_min_q25 {
                    break;
                }
                ind_sort[ind_max_min as usize] =
                    ind_sort[ind_min_max as usize] ^ NLSF_QUANT_DEL_DEC_STATES;
                rd_q25[ind_max_min as usize] =
                    rd_q25[(ind_min_max + NLSF_QUANT_DEL_DEC_STATES) as usize];
                prev_out_q10[ind_max_min as usize] =
                    prev_out_q10[(ind_min_max + NLSF_QUANT_DEL_DEC_STATES) as usize];
                rd_min_q25[ind_max_min as usize] = 0;
                rd_max_q25[ind_min_max as usize] = SILK_INT32_MAX;
                let tmp = ind[ind_min_max as usize];
                ind[ind_max_min as usize] = tmp;
            }
            j = 0;
            while j < NLSF_QUANT_DEL_DEC_STATES {
                ind[j as usize][_i as usize] =
                    (i32::from(ind[j as usize][_i as usize]) + (ind_sort[j as usize] >> 2)) as i8;
                j += 1;
            }
        }
        _i -= 1;
    }
    ind_tmp = 0;
    min_q25 = SILK_INT32_MAX;
    j = 0;
    while j < 2 * NLSF_QUANT_DEL_DEC_STATES {
        if min_q25 > rd_q25[j as usize] {
            min_q25 = rd_q25[j as usize];
            ind_tmp = j;
        }
        j += 1;
    }
    j = 0;
    while j < i32::from(order) {
        indices[j as usize] = ind[(ind_tmp & (NLSF_QUANT_DEL_DEC_STATES - 1)) as usize][j as usize];
        j += 1;
    }
    indices[0] = (i32::from(indices[0]) + (ind_tmp >> 2)) as i8;
    min_q25
}
