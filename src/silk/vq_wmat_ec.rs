//! Weighted matrix vector quantization with entropy coding.
//!
//! Upstream c: `silk/VQ_WMat_EC.c`

use crate::silk::{define::LTP_ORDER, lin2log::silk_lin2log, typedefs::SILK_INT32_MAX};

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

/// Upstream c: silk/VQ_WMat_EC.c:silk_VQ_WMat_EC_c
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
        res_nrg_q15: SILK_INT32_MAX,
        rate_dist_q8: SILK_INT32_MAX,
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
