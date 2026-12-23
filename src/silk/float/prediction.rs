//! Prediction coefficients.
//!
//! Upstream C: `silk/float/find_pred_coefs_FLP.c`
//! Upstream C: `silk/float/residual_energy_FLP.c`
//! Upstream C: `silk/float/scale_copy_vector_FLP.c`

use crate::silk::{
    constants::{
        LTP_ORDER, MAX_LPC_ORDER, MAX_NB_SUBFR, MAX_PREDICTION_POWER_GAIN,
        MAX_PREDICTION_POWER_GAIN_AFTER_RESET,
    },
    float::{
        encoder_state::{EncoderFrameParams, EncoderState},
        lpc::lpc_analysis_filter,
        ltp::{find_ltp, ltp_analysis_filter},
        math::{exp2, vector_energy},
        wrappers::quant_ltp_gains_f32,
    },
    indices::{CodingMode, SignalType},
};

impl EncoderState {
    /// Upstream C: silk/float/find_pred_coefs_FLP.c:silk_find_pred_coefs_FLP
    pub(crate) fn find_pred_coefs(
        &mut self,
        ps_enc_ctrl: &mut EncoderFrameParams,
        res_pitch: &[f32],
        x: &[f32],
        cond_coding: CodingMode,
    ) {
        let mut _i: i32;
        let mut xxltp: [f32; MAX_NB_SUBFR * LTP_ORDER * LTP_ORDER] = [0.; 100];
        let mut x_xltp: [f32; MAX_NB_SUBFR * LTP_ORDER] = [0.; 20];
        let mut inv_gains: [f32; MAX_NB_SUBFR] = [0.; 4];
        let mut nlsf_q15: [i16; MAX_LPC_ORDER] = [0; 16];
        let mut lpc_in_pre: [f32; MAX_NB_SUBFR * MAX_LPC_ORDER + 320] = [0.; 384];
        let mut min_inv_gain: f32;
        _i = 0;
        while _i < self.common.nb_subfr as i32 {
            inv_gains[_i as usize] = 1.0f32 / ps_enc_ctrl.gains[_i as usize];
            _i += 1;
        }
        if self.common.indices.signal_type == SignalType::Voiced {
            debug_assert!(
                self.common.ltp_mem_length as i32 - self.common.predict_lpc_order
                    >= ps_enc_ctrl.pitch_l[0_usize] + 5 / 2
            );
            let nb_subfr = self.common.nb_subfr;
            let subfr_length = self.common.subfr_length;

            let r_ptr = self.common.ltp_mem_length;
            // res_pitch is passed already offset to start at -ltp_mem_length
            find_ltp(
                &mut xxltp,
                &mut x_xltp,
                res_pitch,
                r_ptr,
                &ps_enc_ctrl.pitch_l[..nb_subfr],
                subfr_length,
                self.common.arch,
            );
            quant_ltp_gains_f32(
                &mut ps_enc_ctrl.ltp_coef,
                &mut self.common.indices.ltp_index,
                &mut self.common.indices.per_index,
                &mut self.common.sum_log_gain_q7,
                &mut ps_enc_ctrl.lt_pred_cod_gain,
                &xxltp,
                &x_xltp,
                self.common.subfr_length as i32,
                self.common.nb_subfr as i32,
                self.common.arch,
            );
            self.control_ltp_scale(ps_enc_ctrl, cond_coding);
            {
                let ltp_mem = self.common.ltp_mem_length;
                let pred_order = self.common.predict_lpc_order as usize;
                let nb = self.common.nb_subfr;
                let subfr_len = self.common.subfr_length;
                // x starts at -ltp_mem_length, total_len = ltp_mem + nb * subfr_len
                let x_offset = ltp_mem - pred_order;
                ltp_analysis_filter(
                    &mut lpc_in_pre,
                    x,
                    x_offset,
                    &ps_enc_ctrl.ltp_coef,
                    &ps_enc_ctrl.pitch_l,
                    &inv_gains,
                    subfr_len as i32,
                    nb as i32,
                    pred_order as i32,
                );
            }
        } else {
            let ltp_mem = self.common.ltp_mem_length;
            let pred_order = self.common.predict_lpc_order as usize;
            let subfr_len = self.common.subfr_length;
            let copy_len = subfr_len + pred_order;
            // x starts at offset 0 of x_buf; frame data starts at ltp_mem.
            // Each subframe needs pred_order samples before it, so base = ltp_mem - pred_order.
            let x_base = ltp_mem - pred_order;
            _i = 0;
            while _i < self.common.nb_subfr as i32 {
                let x_off = x_base + _i as usize * subfr_len;
                let pre_off = _i as usize * copy_len;
                scale_copy_vector(
                    &mut lpc_in_pre[pre_off..pre_off + copy_len],
                    &x[x_off..x_off + copy_len],
                    inv_gains[_i as usize],
                    copy_len as i32,
                );
                _i += 1;
            }
            (&mut ps_enc_ctrl.ltp_coef)[..(self.common.nb_subfr * 5)].fill(0.0);
            ps_enc_ctrl.lt_pred_cod_gain = 0.0f32;
            self.common.sum_log_gain_q7 = 0;
        }
        if self.common.first_frame_after_reset != 0 {
            min_inv_gain = 1.0f32 / MAX_PREDICTION_POWER_GAIN_AFTER_RESET;
        } else {
            min_inv_gain = exp2(ps_enc_ctrl.lt_pred_cod_gain / 3.0) / MAX_PREDICTION_POWER_GAIN;
            min_inv_gain /= 0.25f32 + 0.75f32 * ps_enc_ctrl.coding_quality;
        }
        self.common
            .find_lpc(&mut nlsf_q15, &lpc_in_pre, min_inv_gain);
        let prev_nlsfq_q15 = self.common.prev_nlsfq_q15;
        self.common
            .process_nlsfs_f32(&mut ps_enc_ctrl.pred_coef, &mut nlsf_q15, &prev_nlsfq_q15);
        residual_energy(
            &mut ps_enc_ctrl.res_nrg,
            &lpc_in_pre,
            &ps_enc_ctrl.pred_coef,
            &ps_enc_ctrl.gains,
            self.common.subfr_length as i32,
            self.common.nb_subfr as i32,
            self.common.predict_lpc_order,
        );
        self.common.prev_nlsfq_q15.copy_from_slice(&nlsf_q15);
    }
}

/// Upstream C: silk/float/residual_energy_FLP.c:silk_residual_energy_FLP
fn residual_energy(
    nrgs: &mut [f32],
    x: &[f32],
    a: &[[f32; 16]],
    gains: &[f32],
    subfr_length: i32,
    nb_subfr: i32,
    lpc_order: i32,
) {
    let mut lpc_res: [f32; 192] = [0.; 192];
    let res_off = lpc_order as usize;
    let shift: i32 = lpc_order + subfr_length;
    lpc_analysis_filter(
        &mut lpc_res,
        &a[0],
        &x[0..(2 * shift) as usize],
        2 * shift,
        lpc_order,
    );
    nrgs[0] = (f64::from(gains[0] * gains[0])
        * vector_energy(&lpc_res[res_off..res_off + subfr_length as usize])) as f32;
    nrgs[1] = (f64::from(gains[1] * gains[1])
        * vector_energy(
            &lpc_res[res_off + shift as usize..res_off + shift as usize + subfr_length as usize],
        )) as f32;
    if nb_subfr == MAX_NB_SUBFR as i32 {
        lpc_analysis_filter(
            &mut lpc_res,
            &a[1],
            &x[(2 * shift) as usize..(4 * shift) as usize],
            2 * shift,
            lpc_order,
        );
        nrgs[2] = (f64::from(gains[2] * gains[2])
            * vector_energy(&lpc_res[res_off..res_off + subfr_length as usize]))
            as f32;
        nrgs[3] = (f64::from(gains[3] * gains[3])
            * vector_energy(
                &lpc_res
                    [res_off + shift as usize..res_off + shift as usize + subfr_length as usize],
            )) as f32;
    }
}

/// Upstream C: silk/float/scale_copy_vector_FLP.c:silk_scale_copy_vector_FLP
fn scale_copy_vector(data_out: &mut [f32], data_in: &[f32], gain: f32, data_size: i32) {
    let mut _i: i32;

    let data_size4: i32 = data_size & 0xfffc;
    _i = 0;
    while _i < data_size4 {
        data_out[_i as usize] = gain * data_in[_i as usize];
        data_out[(_i + 1) as usize] = gain * data_in[(_i + 1) as usize];
        data_out[(_i + 2) as usize] = gain * data_in[(_i + 2) as usize];
        data_out[(_i + 3) as usize] = gain * data_in[(_i + 3) as usize];
        _i += 4;
    }
    while _i < data_size {
        data_out[_i as usize] = gain * data_in[_i as usize];
        _i += 1;
    }
}
