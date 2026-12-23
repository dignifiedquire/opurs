//! Long-term prediction.
//!
//! Upstream C: `silk/float/corrMatrix_FLP.c`
//! Upstream C: `silk/float/find_LTP_FLP.c`
//! Upstream C: `silk/float/LTP_analysis_filter_FLP.c`
//! Upstream C: `silk/float/LTP_scale_ctrl_FLP.c`

use crate::{
    arch::Arch,
    silk::{
        constants::{CODE_INDEPENDENTLY, LTP_ORDER},
        fixed_point::{silk_log2lin, silk_smulbb},
        float::{
            encoder_state::{silk_encoder_control_FLP, silk_encoder_state_FLP},
            math::{silk_energy_flp, silk_inner_product_flp},
        },
        indices::SILK_LTPSCALES_TABLE_Q14,
        tuning_parameters::LTP_CORR_INV_MAX,
    },
};

// Correlation matrix computations for LS estimate.

///
/// Calculates correlation vector x'*t
///
/// ```text
/// x       _i    x vector [L+Order-1] used to create x
/// t       _i    Target vector [L]
/// L       _i    Length of vectors
/// Order   _i    Max lag for correlation
/// xt      O    x'*t correlation vector [Order]
/// ```
/// Upstream C: silk/float/corrMatrix_FLP.c:silk_corrVector_FLP
pub fn silk_corr_vector_flp(x: &[f32], t: &[f32], xt: &mut [f32], arch: Arch) {
    let len = t.len();
    let order = xt.len();
    assert_eq!(x.len(), len + order - 1);

    for (lag, xt) in xt.iter_mut().enumerate() {
        *xt = silk_inner_product_flp(&x[order - 1 - lag..][..len], t, arch) as f32;
    }
}

///
/// Calculates correlation matrix x'*x
///
/// ```text
/// x       _i   x vector [ L+Order-1 ] used to create x
/// L       _i   Length of vectors
/// Order   _i   Max lag for correlation
/// xx      O   x'*x correlation matrix [Order x Order]
/// ```
/// Upstream C: silk/float/corrMatrix_FLP.c:silk_corrMatrix_FLP
pub fn silk_corr_matrix_flp(x: &[f32], len: usize, xx: &mut [f32], order: usize, arch: Arch) {
    assert_eq!(x.len(), len + order - 1);
    assert_eq!(xx.len(), order * order);

    let window_at = |lag: usize| &x[order - 1 - lag..][..len];
    let hvalue_at = |lag: usize| x[order - 1 - lag];
    let tvalue_at = |lag: usize| x[order + len - 1 - lag];

    // calculate the diagonal by using a sliding window
    for lag in 0..order {
        // use a sliding window
        let mut energy = if lag == 0 {
            silk_energy_flp(window_at(0))
        } else {
            silk_inner_product_flp(window_at(0), window_at(lag), arch)
        };
        xx[lag * order] = energy as f32;
        xx[lag] = energy as f32;

        for j in 1..(order - lag) {
            energy +=
                // yes, this is how it's done in the c impl: the sliding window diff is calculated as an f32
                f64::from(hvalue_at(j) * hvalue_at(lag + j) - tvalue_at(j) * tvalue_at(lag + j));
            xx[(lag + j) * order + j] = energy as f32;
            xx[j * order + lag + j] = energy as f32;
        }
    }
}

///
/// LTP analysis
///
/// ```text
/// xx[ MAX_NB_SUBFR * LTP_ORDER * LTP_ORDER ]  /* O    Weight for LTP quantization
/// x_x[ MAX_NB_SUBFR * LTP_ORDER ]              /* O    Weight for LTP quantization
/// r_ptr[]                                     /* I    LPC residual
/// lag[ MAX_NB_SUBFR ]                         /* I    LTP lags
/// subfr_length                                /* I    Subframe length
/// nb_subfr                                    /* I    number of subframes
/// ```
/// Upstream C: silk/float/find_LTP_FLP.c:silk_find_LTP_FLP
pub(crate) fn silk_find_ltp_flp(
    xx: &mut [f32],
    x_x: &mut [f32],
    r: &[f32],
    mut r_ptr: usize,
    lag: &[i32],
    subfr_length: usize,
    arch: Arch,
) {
    let nb_subfr = lag.len();
    let xx = &mut xx[..nb_subfr * LTP_ORDER * LTP_ORDER];
    let x_x = &mut x_x[..nb_subfr * LTP_ORDER];

    for ((xx_ptr, x_x_ptr), &lag) in xx
        .chunks_exact_mut(LTP_ORDER * LTP_ORDER)
        .zip(x_x.chunks_exact_mut(LTP_ORDER))
        .zip(lag)
    {
        let r_frame = &r[r_ptr..][..subfr_length];
        let lag_frame = &r[r_ptr - lag as usize - LTP_ORDER / 2..][..subfr_length + LTP_ORDER - 1];

        silk_corr_matrix_flp(lag_frame, subfr_length, xx_ptr, LTP_ORDER, arch);
        silk_corr_vector_flp(lag_frame, r_frame, x_x_ptr, arch);

        let xx = silk_energy_flp(&r[r_ptr..][..subfr_length + LTP_ORDER]) as f32;
        let temp = 1.0
            / xx.max(
                LTP_CORR_INV_MAX * 0.5 * (xx_ptr[0] + xx_ptr[LTP_ORDER * LTP_ORDER - 1]) + 1.0,
            );
        xx_ptr.iter_mut().for_each(|v| *v *= temp);
        x_x_ptr.iter_mut().for_each(|v| *v *= temp);

        r_ptr += subfr_length;
    }
}

///
/// `x_offset` is the index within `x` where the first subframe's data starts
/// (corresponding to the `x` pointer in the original c code). The slice `x`
/// must extend backwards from `x_offset` by at least `max(pitch_l) + LTP_ORDER/2`
/// samples to cover pitch lag history.
/// Upstream C: silk/float/LTP_analysis_filter_FLP.c:silk_LTP_analysis_filter_FLP
pub(crate) fn silk_ltp_analysis_filter_flp(
    ltp_res: &mut [f32],
    x: &[f32],
    x_offset: usize,
    b: &[f32],
    pitch_l: &[i32],
    inv_gains: &[f32],
    subfr_length: i32,
    nb_subfr: i32,
    pre_length: i32,
) {
    let mut btmp: [f32; 5] = [0.; 5];
    let mut inv_gain: f32;
    let mut k: i32;
    let mut _i: i32;
    let mut j: i32;
    let mut x_off: usize = x_offset;
    let mut res_off: usize = 0;
    k = 0;
    while k < nb_subfr {
        let x_lag_base: usize = x_off - pitch_l[k as usize] as usize;
        inv_gain = inv_gains[k as usize];
        _i = 0;
        while _i < LTP_ORDER as i32 {
            btmp[_i as usize] = b[(k * LTP_ORDER as i32 + _i) as usize];
            _i += 1;
        }
        _i = 0;
        while _i < subfr_length + pre_length {
            ltp_res[res_off + _i as usize] = x[x_off + _i as usize];
            j = 0;
            while j < LTP_ORDER as i32 {
                let lag_idx = (x_lag_base as isize
                    + _i as isize
                    + (LTP_ORDER as i32 / 2 - j) as isize) as usize;
                ltp_res[res_off + _i as usize] -= btmp[j as usize] * x[lag_idx];
                j += 1;
            }
            ltp_res[res_off + _i as usize] *= inv_gain;
            _i += 1;
        }
        res_off += (subfr_length + pre_length) as usize;
        x_off += subfr_length as usize;
        k += 1;
    }
}

/// Upstream C: silk/float/LTP_scale_ctrl_FLP.c:silk_LTP_scale_ctrl_FLP
pub(crate) fn silk_ltp_scale_ctrl_flp(
    ps_enc: &mut silk_encoder_state_FLP,
    ps_enc_ctrl: &mut silk_encoder_control_FLP,
    cond_coding: i32,
) {
    if cond_coding == CODE_INDEPENDENTLY {
        /* Only scale if first frame in packet */
        let mut round_loss = ps_enc.s_cmn.packet_loss_perc * ps_enc.s_cmn.n_frames_per_packet;
        if ps_enc.s_cmn.lbrr_flag != 0 {
            /* LBRR reduces the effective loss. In practice, it does not square the loss because
            losses aren't independent, but that still seems to work best. We also never go below 2%. */
            round_loss = 2 + silk_smulbb(round_loss, round_loss) / 100;
        }
        let ltp_pred_cod_gain_i32 = ps_enc_ctrl.lt_pred_cod_gain as i32;
        ps_enc.s_cmn.indices.ltp_scale_index = i8::from(
            silk_smulbb(ltp_pred_cod_gain_i32, round_loss)
                > silk_log2lin(2900 - ps_enc.s_cmn.snr_d_b_q7),
        );
        ps_enc.s_cmn.indices.ltp_scale_index += i8::from(
            silk_smulbb(ltp_pred_cod_gain_i32, round_loss)
                > silk_log2lin(3900 - ps_enc.s_cmn.snr_d_b_q7),
        );
    } else {
        /* Default is minimum scaling */
        ps_enc.s_cmn.indices.ltp_scale_index = 0;
    }
    ps_enc_ctrl.ltp_scale =
        f32::from(SILK_LTPSCALES_TABLE_Q14[ps_enc.s_cmn.indices.ltp_scale_index as usize])
            / 16384.0f32;
}
