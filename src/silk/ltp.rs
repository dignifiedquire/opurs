//! Quantization of long-term prediction gains.
//!
//! Upstream C: `silk/quant_LTP_gains.c`
//! Upstream C: `silk/VQ_WMat_EC.c`
//! Upstream C: `silk/tables_LTP.c`

#[cfg(feature = "simd")]
use crate::silk::simd::silk_vq_wmat_ec;
use crate::{
    arch::Arch,
    silk::{
        constants::LTP_ORDER,
        fixed_point::{silk_lin2log, silk_log2lin},
        tuning_parameters::MAX_SUM_LOG_GAIN_DB,
    },
};

pub(crate) const SILK_LTP_PER_INDEX_ICDF: [u8; 3] = [179, 99, 0];
const SILK_LTP_GAIN_ICDF_0: [u8; 8] = [71, 56, 43, 30, 21, 12, 6, 0];

const SILK_LTP_GAIN_ICDF_1: [u8; 16] = [
    199, 165, 144, 124, 109, 96, 84, 71, 61, 51, 42, 32, 23, 15, 8, 0,
];

const SILK_LTP_GAIN_ICDF_2: [u8; 32] = [
    241, 225, 211, 199, 187, 175, 164, 153, 142, 132, 123, 114, 105, 96, 88, 80, 72, 64, 57, 50,
    44, 38, 33, 29, 24, 20, 16, 12, 9, 5, 2, 0,
];

const SILK_LTP_GAIN_BITS_Q5_0: [u8; 8] = [15, 131, 138, 138, 155, 155, 173, 173];

const SILK_LTP_GAIN_BITS_Q5_1: [u8; 16] = [
    69, 93, 115, 118, 131, 138, 141, 138, 150, 150, 155, 150, 155, 160, 166, 160,
];

const SILK_LTP_GAIN_BITS_Q5_2: [u8; 32] = [
    131, 128, 134, 141, 141, 141, 145, 145, 145, 150, 155, 155, 155, 155, 160, 160, 160, 160, 166,
    166, 173, 173, 182, 192, 182, 192, 192, 192, 205, 192, 205, 224,
];

pub(crate) const SILK_LTP_GAIN_ICDF_PTRS: [&[u8]; 3] = [
    &SILK_LTP_GAIN_ICDF_0,
    &SILK_LTP_GAIN_ICDF_1,
    &SILK_LTP_GAIN_ICDF_2,
];

pub(crate) const SILK_LTP_GAIN_BITS_Q5_PTRS: [&[u8]; 3] = [
    &SILK_LTP_GAIN_BITS_Q5_0,
    &SILK_LTP_GAIN_BITS_Q5_1,
    &SILK_LTP_GAIN_BITS_Q5_2,
];

const SILK_LTP_GAIN_VQ_0: [[i8; 5]; 8] = [
    [4, 6, 24, 7, 5],
    [0, 0, 2, 0, 0],
    [12, 28, 41, 13, -4],
    [-9, 15, 42, 25, 14],
    [1, -2, 62, 41, -9],
    [-10, 37, 65, -4, 3],
    [-6, 4, 66, 7, -8],
    [16, 14, 38, -3, 33],
];

const SILK_LTP_GAIN_VQ_1: [[i8; 5]; 16] = [
    [13, 22, 39, 23, 12],
    [-1, 36, 64, 27, -6],
    [-7, 10, 55, 43, 17],
    [1, 1, 8, 1, 1],
    [6, -11, 74, 53, -9],
    [-12, 55, 76, -12, 8],
    [-3, 3, 93, 27, -4],
    [26, 39, 59, 3, -8],
    [2, 0, 77, 11, 9],
    [-8, 22, 44, -6, 7],
    [40, 9, 26, 3, 9],
    [-7, 20, 101, -7, 4],
    [3, -8, 42, 26, 0],
    [-15, 33, 68, 2, 23],
    [-2, 55, 46, -2, 15],
    [3, -1, 21, 16, 41],
];

const SILK_LTP_GAIN_VQ_2: [[i8; 5]; 32] = [
    [-6, 27, 61, 39, 5],
    [-11, 42, 88, 4, 1],
    [-2, 60, 65, 6, -4],
    [-1, -5, 73, 56, 1],
    [-9, 19, 94, 29, -9],
    [0, 12, 99, 6, 4],
    [8, -19, 102, 46, -13],
    [3, 2, 13, 3, 2],
    [9, -21, 84, 72, -18],
    [-11, 46, 104, -22, 8],
    [18, 38, 48, 23, 0],
    [-16, 70, 83, -21, 11],
    [5, -11, 117, 22, -8],
    [-6, 23, 117, -12, 3],
    [3, -8, 95, 28, 4],
    [-10, 15, 77, 60, -15],
    [-1, 4, 124, 2, -4],
    [3, 38, 84, 24, -25],
    [2, 13, 42, 13, 31],
    [21, -4, 56, 46, -1],
    [-1, 35, 79, -13, 19],
    [-7, 65, 88, -9, -14],
    [20, 4, 81, 49, -29],
    [20, 0, 75, 3, -17],
    [5, -9, 44, 92, -8],
    [1, -3, 22, 69, 31],
    [-6, 95, 41, -12, 5],
    [39, 67, 16, -4, 1],
    [0, -6, 120, 55, -36],
    [-13, 44, 122, 4, -24],
    [81, 5, 11, 3, 7],
    [2, 0, 9, 10, 88],
];

pub(crate) const SILK_LTP_VQ_PTRS_Q7: [&[[i8; 5]]; 3] = [
    &SILK_LTP_GAIN_VQ_0,
    &SILK_LTP_GAIN_VQ_1,
    &SILK_LTP_GAIN_VQ_2,
];

const SILK_LTP_GAIN_VQ_0_GAIN: [u8; 8] = [46, 2, 90, 87, 93, 91, 82, 98];

const SILK_LTP_GAIN_VQ_1_GAIN: [u8; 16] = [
    109, 120, 118, 12, 113, 115, 117, 119, 99, 59, 87, 111, 63, 111, 112, 80,
];

const SILK_LTP_GAIN_VQ_2_GAIN: [u8; 32] = [
    126, 124, 125, 124, 129, 121, 126, 23, 132, 127, 127, 127, 126, 127, 122, 133, 130, 134, 101,
    118, 119, 145, 126, 86, 124, 120, 123, 119, 170, 173, 107, 109,
];

pub(crate) const SILK_LTP_VQ_GAIN_PTRS_Q7: [&[u8]; 3] = [
    &SILK_LTP_GAIN_VQ_0_GAIN,
    &SILK_LTP_GAIN_VQ_1_GAIN,
    &SILK_LTP_GAIN_VQ_2_GAIN,
];

pub(crate) const SILK_LTP_VQ_SIZES: [i8; 3] = [8, 16, 32];

/// Upstream C: silk/quant_LTP_gains.c:silk_quant_LTP_gains
pub(crate) fn silk_quant_ltp_gains(
    b_q14: &mut [i16],
    cbk_index: &mut [i8],
    periodicity_index: &mut i8,
    sum_log_gain_q7: &mut i32,
    pred_gain_d_b_q7: &mut i32,
    xx_q17: &[i32],
    x_x_q17: &[i32],
    subfr_len: i32,
    nb_subfr: i32,
    _arch: Arch,
) {
    let mut j: i32;
    let mut k: i32;
    let mut cbk_size: i32;
    let mut temp_idx: [i8; 4] = [0; 4];
    let mut res_nrg_q15: i32 = 0;
    let mut rate_dist_q7: i32;
    let mut min_rate_dist_q7: i32;
    let mut sum_log_gain_tmp_q7: i32;
    let mut best_sum_log_gain_q7: i32;
    let mut max_gain_q7: i32;
    min_rate_dist_q7 = i32::MAX;
    best_sum_log_gain_q7 = 0;
    k = 0;
    while k < 3 {
        let gain_safety: i32 = (0.4f64 * f64::from((1) << 7) + 0.5f64) as i32;
        let cl_ptr_q5 = SILK_LTP_GAIN_BITS_Q5_PTRS[k as usize];
        let cbk_ptr_q7 = SILK_LTP_VQ_PTRS_Q7[k as usize].as_flattened();
        let cbk_gain_ptr_q7 = SILK_LTP_VQ_GAIN_PTRS_Q7[k as usize];
        cbk_size = i32::from(SILK_LTP_VQ_SIZES[k as usize]);
        let mut xx_off: usize = 0;
        let mut xx_off_small: usize = 0;
        res_nrg_q15 = 0;
        rate_dist_q7 = 0;
        sum_log_gain_tmp_q7 = *sum_log_gain_q7;
        j = 0;
        while j < nb_subfr {
            max_gain_q7 = silk_log2lin(
                (f64::from(MAX_SUM_LOG_GAIN_DB) / 6.0f64 * f64::from((1) << 7) + 0.5f64) as i32
                    - sum_log_gain_tmp_q7
                    + (f64::from(7 * ((1) << 7)) + 0.5f64) as i32,
            ) - gain_safety;
            let (res_nrg_q15_subfr, rate_dist_q7_subfr, gain_q7) = {
                #[cfg(feature = "simd")]
                {
                    let mut res_nrg_q15_subfr: i32 = 0;
                    let mut rate_dist_q7_subfr: i32 = 0;
                    let mut gain_q7: i32 = 0;
                    silk_vq_wmat_ec(
                        &mut temp_idx[j as usize],
                        &mut res_nrg_q15_subfr,
                        &mut rate_dist_q7_subfr,
                        &mut gain_q7,
                        &xx_q17[xx_off..xx_off + LTP_ORDER * LTP_ORDER],
                        &x_x_q17[xx_off_small..xx_off_small + LTP_ORDER],
                        &cbk_ptr_q7[..cbk_size as usize * LTP_ORDER],
                        &cbk_gain_ptr_q7[..cbk_size as usize],
                        &cl_ptr_q5[..cbk_size as usize],
                        subfr_len,
                        max_gain_q7,
                        cbk_size,
                        _arch,
                    );
                    (res_nrg_q15_subfr, rate_dist_q7_subfr, gain_q7)
                }
                #[cfg(not(feature = "simd"))]
                {
                    let vq = silk_vq_wmat_ec_c(&SilkVqWmatEcParams {
                        xx_q17: &xx_q17[xx_off..xx_off + LTP_ORDER * LTP_ORDER],
                        x_x_q17: &x_x_q17[xx_off_small..xx_off_small + LTP_ORDER],
                        cb_q7: &cbk_ptr_q7[..cbk_size as usize * LTP_ORDER],
                        cb_gain_q7: &cbk_gain_ptr_q7[..cbk_size as usize],
                        cl_q5: &cl_ptr_q5[..cbk_size as usize],
                        subfr_len,
                        max_gain_q7,
                        l: cbk_size,
                    });
                    temp_idx[j as usize] = vq.ind;
                    (vq.res_nrg_q15, vq.rate_dist_q8, vq.gain_q7)
                }
            };
            res_nrg_q15 = if (res_nrg_q15 as u32).wrapping_add(res_nrg_q15_subfr as u32)
                & 0x80000000_u32
                != 0
            {
                i32::MAX
            } else {
                res_nrg_q15 + res_nrg_q15_subfr
            };
            rate_dist_q7 = if (rate_dist_q7 as u32).wrapping_add(rate_dist_q7_subfr as u32)
                & 0x80000000_u32
                != 0
            {
                i32::MAX
            } else {
                rate_dist_q7 + rate_dist_q7_subfr
            };
            sum_log_gain_tmp_q7 = if 0 > sum_log_gain_tmp_q7 + silk_lin2log(gain_safety + gain_q7)
                - (f64::from(7 * ((1) << 7)) + 0.5f64) as i32
            {
                0
            } else {
                sum_log_gain_tmp_q7 + silk_lin2log(gain_safety + gain_q7)
                    - (f64::from(7 * ((1) << 7)) + 0.5f64) as i32
            };
            xx_off += LTP_ORDER * LTP_ORDER;
            xx_off_small += LTP_ORDER;
            j += 1;
        }
        if rate_dist_q7 <= min_rate_dist_q7 {
            min_rate_dist_q7 = rate_dist_q7;
            *periodicity_index = k as i8;
            cbk_index[..nb_subfr as usize].copy_from_slice(&temp_idx[..nb_subfr as usize]);
            best_sum_log_gain_q7 = sum_log_gain_tmp_q7;
        }
        k += 1;
    }
    let best_cbk = SILK_LTP_VQ_PTRS_Q7[*periodicity_index as usize];
    j = 0;
    while j < nb_subfr {
        k = 0;
        while k < LTP_ORDER as i32 {
            b_q14[(j * LTP_ORDER as i32 + k) as usize] =
                ((best_cbk[cbk_index[j as usize] as usize][k as usize] as u32) << 7) as i32 as i16;
            k += 1;
        }
        j += 1;
    }
    if nb_subfr == 2 {
        res_nrg_q15 >>= 1;
    } else {
        res_nrg_q15 >>= 2;
    }
    *sum_log_gain_q7 = best_sum_log_gain_q7;
    *pred_gain_d_b_q7 =
        i32::from(-3_i16) * i32::from((silk_lin2log(res_nrg_q15) - ((15) << 7)) as i16);
}

#[derive(derive_more::Debug)]
pub struct SilkVqWmatEcParams<'a> {
    #[debug(skip)]
    pub xx_q17: &'a [i32],
    #[debug(skip)]
    pub x_x_q17: &'a [i32],
    #[debug(skip)]
    pub cb_q7: &'a [i8],
    #[debug(skip)]
    pub cb_gain_q7: &'a [u8],
    #[debug(skip)]
    pub cl_q5: &'a [u8],
    pub subfr_len: i32,
    pub max_gain_q7: i32,
    pub l: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct SilkVqWmatEcResult {
    pub ind: i8,
    pub res_nrg_q15: i32,
    pub rate_dist_q8: i32,
    pub gain_q7: i32,
}

/// Upstream C: silk/VQ_WMat_EC.c:silk_VQ_WMat_EC_c
#[must_use]
pub fn silk_vq_wmat_ec_c(params: &SilkVqWmatEcParams<'_>) -> SilkVqWmatEcResult {
    let mut k: i32;
    let mut gain_tmp_q7: i32;
    let mut cb_row_off: usize;
    let mut neg_x_x_q24: [i32; 5] = [0; 5];
    let mut sum1_q15: i32;
    let mut sum2_q24: i32;
    let mut bits_res_q8: i32;
    let mut bits_tot_q8: i32;
    neg_x_x_q24[0_usize] = -(((params.x_x_q17[0] as u32) << 7) as i32);
    neg_x_x_q24[1_usize] = -(((params.x_x_q17[1] as u32) << 7) as i32);
    neg_x_x_q24[2_usize] = -(((params.x_x_q17[2] as u32) << 7) as i32);
    neg_x_x_q24[3_usize] = -(((params.x_x_q17[3] as u32) << 7) as i32);
    neg_x_x_q24[4_usize] = -(((params.x_x_q17[4] as u32) << 7) as i32);
    let mut out = SilkVqWmatEcResult {
        ind: 0,
        res_nrg_q15: i32::MAX,
        rate_dist_q8: i32::MAX,
        gain_q7: 0,
    };
    cb_row_off = 0;
    k = 0;
    while k < params.l {
        gain_tmp_q7 = i32::from(params.cb_gain_q7[k as usize]);
        sum1_q15 = (1.001f64 * f64::from((1) << 15) + 0.5f64) as i32;
        let penalty: i32 = (((if gain_tmp_q7 - params.max_gain_q7 > 0 {
            gain_tmp_q7 - params.max_gain_q7
        } else {
            0
        }) as u32)
            << 11) as i32;
        sum2_q24 =
            neg_x_x_q24[0_usize] + params.xx_q17[1] * i32::from(params.cb_q7[cb_row_off + 1]);
        sum2_q24 += params.xx_q17[2] * i32::from(params.cb_q7[cb_row_off + 2]);
        sum2_q24 += params.xx_q17[3] * i32::from(params.cb_q7[cb_row_off + 3]);
        sum2_q24 += params.xx_q17[4] * i32::from(params.cb_q7[cb_row_off + 4]);
        sum2_q24 = ((sum2_q24 as u32) << 1) as i32;
        sum2_q24 += params.xx_q17[0] * i32::from(params.cb_q7[cb_row_off]);
        sum1_q15 = (i64::from(sum1_q15)
            + ((i64::from(sum2_q24) * i64::from(i16::from(params.cb_q7[cb_row_off]))) >> 16))
            as i32;
        sum2_q24 =
            neg_x_x_q24[1_usize] + params.xx_q17[7] * i32::from(params.cb_q7[cb_row_off + 2]);
        sum2_q24 += params.xx_q17[8] * i32::from(params.cb_q7[cb_row_off + 3]);
        sum2_q24 += params.xx_q17[9] * i32::from(params.cb_q7[cb_row_off + 4]);
        sum2_q24 = ((sum2_q24 as u32) << 1) as i32;
        sum2_q24 += params.xx_q17[6] * i32::from(params.cb_q7[cb_row_off + 1]);
        sum1_q15 = (i64::from(sum1_q15)
            + ((i64::from(sum2_q24) * i64::from(i16::from(params.cb_q7[cb_row_off + 1]))) >> 16))
            as i32;
        sum2_q24 =
            neg_x_x_q24[2_usize] + params.xx_q17[13] * i32::from(params.cb_q7[cb_row_off + 3]);
        sum2_q24 += params.xx_q17[14] * i32::from(params.cb_q7[cb_row_off + 4]);
        sum2_q24 = ((sum2_q24 as u32) << 1) as i32;
        sum2_q24 += params.xx_q17[12] * i32::from(params.cb_q7[cb_row_off + 2]);
        sum1_q15 = (i64::from(sum1_q15)
            + ((i64::from(sum2_q24) * i64::from(i16::from(params.cb_q7[cb_row_off + 2]))) >> 16))
            as i32;
        sum2_q24 =
            neg_x_x_q24[3_usize] + params.xx_q17[19] * i32::from(params.cb_q7[cb_row_off + 4]);
        sum2_q24 = ((sum2_q24 as u32) << 1) as i32;
        sum2_q24 += params.xx_q17[18] * i32::from(params.cb_q7[cb_row_off + 3]);
        sum1_q15 = (i64::from(sum1_q15)
            + ((i64::from(sum2_q24) * i64::from(i16::from(params.cb_q7[cb_row_off + 3]))) >> 16))
            as i32;
        sum2_q24 = ((neg_x_x_q24[4_usize] as u32) << 1) as i32;
        sum2_q24 += params.xx_q17[24] * i32::from(params.cb_q7[cb_row_off + 4]);
        sum1_q15 = (i64::from(sum1_q15)
            + ((i64::from(sum2_q24) * i64::from(i16::from(params.cb_q7[cb_row_off + 4]))) >> 16))
            as i32;
        if sum1_q15 >= 0 {
            bits_res_q8 = i32::from(params.subfr_len as i16)
                * i32::from((silk_lin2log(sum1_q15 + penalty) - ((15) << 7)) as i16);
            bits_tot_q8 = bits_res_q8 + (u32::from(params.cl_q5[k as usize]) << (3 - 1)) as i32;
            if bits_tot_q8 <= out.rate_dist_q8 {
                out.rate_dist_q8 = bits_tot_q8;
                out.res_nrg_q15 = sum1_q15 + penalty;
                out.ind = k as i8;
                out.gain_q7 = gain_tmp_q7;
            }
        }
        cb_row_off += LTP_ORDER;
        k += 1;
    }
    out
}
