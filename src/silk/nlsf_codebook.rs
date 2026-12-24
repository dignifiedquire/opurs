//! Quantization of line spectral frequencies.
//!
//! Upstream C: `silk/NLSF_encode.c`
//! Upstream C: `silk/NLSF_del_dec_quant.c`
//! Upstream C: `silk/NLSF_VQ.c`
//! Upstream C: `silk/NLSF_decode.c`
//! Upstream C: `silk/NLSF_unpack.c`

use std::slice;

use crate::silk::{
    constants::{
        MAX_LPC_ORDER, NLSF_QUANT_DEL_DEC_STATES, NLSF_QUANT_MAX_AMPLITUDE,
        NLSF_QUANT_MAX_AMPLITUDE_EXT,
    },
    fixed_point::{div32_varq, lin2log, smlawb, smulbb},
    indices::SignalType,
    nlsf::{insertion_sort_increasing, nlsf_stabilize},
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

/// Upstream C: silk/structs.h:silk_NLSF_CB_struct
#[derive(Copy, Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct NlsfCodebook {
    pub n_vectors: usize,
    pub order: usize,
    pub quant_step_size_q16: i16,
    pub inv_quant_step_size_q6: i16,
    #[debug(skip)]
    pub cb1_nlsf_q8: &'static [u8],
    #[debug(skip)]
    pub cb1_wght_q9: &'static [i16],
    #[debug(skip)]
    pub cb1_icdf: &'static [u8; 64],
    #[debug(skip)]
    pub pred_q8: &'static [u8],
    #[debug(skip)]
    pub ec_sel: &'static [u8],
    #[debug(skip)]
    pub ec_icdf: &'static [u8; 72],
    #[debug(skip)]
    pub ec_rates_q5: &'static [u8; 72],
    #[debug(skip)]
    pub delta_min_q15: &'static [i16],
}

impl NlsfCodebook {
    /// Returns the iCDF of the first-stage codebook index.
    #[inline]
    #[must_use]
    pub(crate) fn stage1_icdf(&self, signal_type: SignalType) -> &'static [u8] {
        let offset = if signal_type == SignalType::Voiced {
            self.n_vectors
        } else {
            0
        };
        &self.cb1_icdf[offset..]
    }

    /// Quantizes the NLSFs in place, and returns the rate-distortion cost in Q25.
    ///
    /// `nlsf_indices` gets the index of the first stage, and then a residual index
    /// for each NLSF. `nlsf_mu_q20` is the weight of the rate. The second stage
    /// tries the best `n_survivors` vectors of the first one.
    ///
    /// Upstream C: silk/NLSF_encode.c:silk_NLSF_encode
    pub(crate) fn encode(
        &self,
        nlsf_indices: &mut [i8],
        p_nlsf_q15: &mut [i16],
        p_w_q2: &[i16],
        nlsf_mu_q20: i32,
        n_survivors: usize,
        signal_type: SignalType,
    ) -> i32 {
        let mut ind1: usize;
        let mut best_index = 0;
        let mut prob_q8: i32;
        let mut bits_q7: i32;
        let mut w_tmp_q9: i32;

        let mut res_q10: [i16; 16] = [0; 16];
        let mut nlsf_tmp_q15: [i16; 16] = [0; 16];
        let mut w_adj_q5: [i16; 16] = [0; 16];
        let mut pred_q8: [u8; 16] = [0; 16];
        let mut ec_ix: [i16; 16] = [0; 16];
        let order = self.order;
        nlsf_stabilize(&mut p_nlsf_q15[..order], self.delta_min_q15);
        let vla = self.n_vectors;
        const MAX_VECTORS: usize = 32;
        const MAX_SURVIVORS: usize = 16;
        debug_assert!(vla <= MAX_VECTORS);
        debug_assert!(n_survivors <= MAX_SURVIVORS);
        let mut err_q24 = [0i32; MAX_VECTORS];
        nlsf_vq(
            &mut err_q24,
            &p_nlsf_q15[..order],
            self.cb1_nlsf_q8,
            self.cb1_wght_q9,
            self.n_vectors,
            order,
        );
        let mut temp_indices1 = [0; MAX_SURVIVORS];
        insertion_sort_increasing(
            &mut err_q24[..self.n_vectors],
            &mut temp_indices1,
            n_survivors,
        );
        let mut rd_q25 = [0i32; MAX_SURVIVORS];
        let mut temp_indices2 = [0i8; MAX_SURVIVORS * MAX_LPC_ORDER];
        for s in 0..n_survivors {
            ind1 = temp_indices1[s];
            let p_cb_element = &self.cb1_nlsf_q8[ind1 * self.order..];
            let p_cb_wght_q9 = &self.cb1_wght_q9[ind1 * self.order..];
            for _i in 0..self.order {
                nlsf_tmp_q15[_i] = (i32::from(i16::from(p_cb_element[_i]) as u16) << 7) as i16;
                w_tmp_q9 = i32::from(p_cb_wght_q9[_i]);
                res_q10[_i] = (smulbb(
                    i32::from(p_nlsf_q15[_i]) - i32::from(nlsf_tmp_q15[_i]),
                    w_tmp_q9,
                ) >> 14) as i16;
                w_adj_q5[_i] =
                    div32_varq(i32::from(p_w_q2[_i]), smulbb(w_tmp_q9, w_tmp_q9), 21) as i16;
            }
            self.unpack(&mut ec_ix, &mut pred_q8, ind1);
            let idx_start = s * MAX_LPC_ORDER;
            rd_q25[s] = nlsf_del_dec_quant(
                &mut temp_indices2[idx_start..idx_start + MAX_LPC_ORDER],
                &res_q10,
                &w_adj_q5,
                &pred_q8,
                &ec_ix,
                self.ec_rates_q5,
                i32::from(self.quant_step_size_q16),
                self.inv_quant_step_size_q6,
                nlsf_mu_q20,
                self.order,
            );
            let icdf_ptr = self.stage1_icdf(signal_type);
            if ind1 == 0 {
                prob_q8 = 256 - i32::from(icdf_ptr[ind1]);
            } else {
                prob_q8 = i32::from(icdf_ptr[ind1 - 1]) - i32::from(icdf_ptr[ind1]);
            }
            bits_q7 = ((8) << 7) - lin2log(prob_q8);
            rd_q25[s] += smulbb(bits_q7, nlsf_mu_q20 >> 2);
        }
        insertion_sort_increasing(
            &mut rd_q25[..n_survivors],
            slice::from_mut(&mut best_index),
            1,
        );
        nlsf_indices[0] = temp_indices1[best_index] as i8;
        let best_start = best_index * 16;
        nlsf_indices[1..1 + order].copy_from_slice(&temp_indices2[best_start..best_start + order]);
        self.decode(&mut p_nlsf_q15[..order], &nlsf_indices[..order + 1]);
        let ret: i32 = rd_q25[0];
        ret
    }

    /// Restores the NLSFs from the indices of [`Self::encode`].
    ///
    /// Upstream C: silk/NLSF_decode.c:silk_NLSF_decode
    pub(crate) fn decode(&self, p_nlsf_q15: &mut [i16], nlsf_indices: &[i8]) {
        assert_eq!(p_nlsf_q15.len(), self.order);
        assert_eq!(nlsf_indices.len(), 1 + self.order);

        let mut pred_q8: [u8; 16] = [0; 16];
        let mut ec_ix: [i16; 16] = [0; 16];
        let mut res_q10: [i16; 16] = [0; 16];
        let mut nlsf_q15_tmp: i32;

        // Unpack entropy table indices and predictor for current CB1 index
        let cb1_index = nlsf_indices[0] as usize;
        self.unpack(&mut ec_ix, &mut pred_q8, cb1_index);

        // Predictive residual dequantizer
        nlsf_residual_dequant(
            &mut res_q10[..self.order],
            &nlsf_indices[1..],
            &pred_q8[..self.order],
            i32::from(self.quant_step_size_q16),
        );

        // Apply inverse square-rooted weights to first stage and add to output
        let p_cb_element = &self.cb1_nlsf_q8[cb1_index * self.order..];
        let p_cb_wght_q9 = &self.cb1_wght_q9[cb1_index * self.order..];
        for (out, ((&res_q10, &p_cb_wght_q9), &p_cb_element)) in p_nlsf_q15
            .iter_mut()
            .zip(res_q10.iter().zip(p_cb_wght_q9).zip(p_cb_element))
        {
            nlsf_q15_tmp = (i32::from(res_q10) << 14) / i32::from(p_cb_wght_q9)
                + (i32::from(p_cb_element) << 7);
            *out = nlsf_q15_tmp.clamp(0, 32767) as i16;
        }
        nlsf_stabilize(p_nlsf_q15, self.delta_min_q15);
    }

    /// Looks up the entropy tables and the predictors of the first-stage vector `cb1_index`.
    ///
    /// `ec_ix` gets an offset into `ec_icdf` and `ec_rates_q5` for each NLSF.
    ///
    /// Upstream C: silk/NLSF_unpack.c:silk_NLSF_unpack
    pub(crate) fn unpack(&self, ec_ix: &mut [i16], pred_q8: &mut [u8], cb1_index: usize) {
        let mut entry: u8;
        let mut ec_sel_ptr = &self.ec_sel[cb1_index * self.order / 2..];
        let mut _i = 0;
        while _i < self.order {
            entry = ec_sel_ptr[0];
            ec_sel_ptr = &ec_sel_ptr[1..];
            ec_ix[_i] = smulbb(i32::from(entry) >> 1 & 7, 2 * 4 + 1) as i16;
            pred_q8[_i] = self.pred_q8[_i + (entry as usize & 1) * (self.order - 1)];
            ec_ix[_i + 1] = smulbb(i32::from(entry) >> 5 & 7, 2 * 4 + 1) as i16;
            pred_q8[_i + 1] = self.pred_q8[_i + (entry as usize >> 4 & 1) * (self.order - 1) + 1];
            _i += 2;
        }
    }
}

/// Quantizes an NLSF residual with delayed decisions, and returns its cost in Q25.
///
/// `pred_coef_q8` predicts each element from the next one. `mu_q20` is the
/// weight of the rate.
///
/// Upstream C: silk/NLSF_del_dec_quant.c:silk_NLSF_del_dec_quant
fn nlsf_del_dec_quant(
    indices: &mut [i8],
    x_q10: &[i16],
    w_q5: &[i16],
    pred_coef_q8: &[u8],
    ec_ix: &[i16],
    ec_rates_q5: &[u8],
    quant_step_size_q16: i32,
    inv_quant_step_size_q6: i16,
    mu_q20: i32,
    order: usize,
) -> i32 {
    let mut n_states: usize;
    let mut ind_tmp: i32;
    let mut ind_min_max: usize;
    let mut ind_max_min: usize;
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
    let mut ind_sort = [0; 4];
    let mut ind: [[i8; 16]; 4] = [[0; 16]; 4];
    let mut prev_out_q10: [i16; 8] = [0; 8];
    let mut rd_q25: [i32; 8] = [0; 8];
    let mut rd_min_q25: [i32; 4] = [0; 4];
    let mut rd_max_q25: [i32; 4] = [0; 4];
    let mut out0_q10_table: [i32; 20] = [0; 20];
    let mut out1_q10_table: [i32; 20] = [0; 20];
    for _i in -NLSF_QUANT_MAX_AMPLITUDE_EXT..NLSF_QUANT_MAX_AMPLITUDE_EXT {
        out0_q10 = (_i << 10) as i16;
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
    }
    n_states = 1;
    rd_q25[0_usize] = 0;
    prev_out_q10[0_usize] = 0;
    for _i in (0..order).rev() {
        let mut rates_q5 = OUTER_RATES_Q5;
        let inner_rates_q5 = &ec_rates_q5[ec_ix[_i] as usize..][1..8];
        for (rate_q5, &inner_rate_q5) in rates_q5[7..14].iter_mut().zip(inner_rates_q5) {
            *rate_q5 = i16::from(inner_rate_q5);
        }
        in_q10 = i32::from(x_q10[_i]);
        for j in 0..n_states {
            pred_q10 = (i32::from(i16::from(pred_coef_q8[_i])) * i32::from(prev_out_q10[j])) >> 8;
            res_q10 = in_q10 - pred_q10;
            ind_tmp = (i32::from(inv_quant_step_size_q6) * i32::from(res_q10 as i16)) >> 16;
            ind_tmp = ind_tmp.clamp(-(10), 10 - 1);
            ind[j][_i] = ind_tmp as i8;
            let level = (ind_tmp + NLSF_QUANT_MAX_AMPLITUDE_EXT) as usize;
            out0_q10 = (i32::from(out0_q10_table[level] as i16) + pred_q10) as i16;
            out1_q10 = (i32::from(out1_q10_table[level] as i16) + pred_q10) as i16;
            prev_out_q10[j] = out0_q10;
            prev_out_q10[j + n_states] = out1_q10;
            rate0_q5 = i32::from(rates_q5[level]);
            rate1_q5 = i32::from(rates_q5[level + 1]);
            rd_tmp_q25 = rd_q25[j];
            diff_q10 = in_q10 - i32::from(out0_q10);
            rd_q25[j] = rd_tmp_q25
                + smulbb(diff_q10, diff_q10) * i32::from(w_q5[_i])
                + smulbb(mu_q20, rate0_q5);
            diff_q10 = in_q10 - i32::from(out1_q10);
            rd_q25[j + n_states] = rd_tmp_q25
                + smulbb(diff_q10, diff_q10) * i32::from(w_q5[_i])
                + smulbb(mu_q20, rate1_q5);
        }
        if n_states <= NLSF_QUANT_DEL_DEC_STATES / 2 {
            for j in 0..n_states {
                ind[j + n_states][_i] = (i32::from(ind[j][_i]) + 1) as i8;
            }
            n_states <<= 1;
            for j in n_states..NLSF_QUANT_DEL_DEC_STATES {
                ind[j][_i] = ind[j - n_states][_i];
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
                ind_sort[j] = j + usize::from(is_swapped) * NLSF_QUANT_DEL_DEC_STATES;
            }
            // Replace the worst winner with the best loser until no loser is better.
            loop {
                min_max_q25 = i32::MAX;
                max_min_q25 = 0;
                ind_min_max = 0;
                ind_max_min = 0;
                for j in 0..NLSF_QUANT_DEL_DEC_STATES {
                    if min_max_q25 > rd_max_q25[j] {
                        min_max_q25 = rd_max_q25[j];
                        ind_min_max = j;
                    }
                    if max_min_q25 < rd_min_q25[j] {
                        max_min_q25 = rd_min_q25[j];
                        ind_max_min = j;
                    }
                }
                if min_max_q25 >= max_min_q25 {
                    break;
                }
                ind_sort[ind_max_min] = ind_sort[ind_min_max] ^ NLSF_QUANT_DEL_DEC_STATES;
                rd_q25[ind_max_min] = rd_q25[ind_min_max + NLSF_QUANT_DEL_DEC_STATES];
                prev_out_q10[ind_max_min] = prev_out_q10[ind_min_max + NLSF_QUANT_DEL_DEC_STATES];
                rd_min_q25[ind_max_min] = 0;
                rd_max_q25[ind_min_max] = i32::MAX;
                let tmp = ind[ind_min_max];
                ind[ind_max_min] = tmp;
            }
            for j in 0..NLSF_QUANT_DEL_DEC_STATES {
                ind[j][_i] = (i32::from(ind[j][_i]) + (ind_sort[j] >> 2) as i32) as i8;
            }
        }
    }
    let mut best_state = 0;
    min_q25 = i32::MAX;
    for j in 0..2 * NLSF_QUANT_DEL_DEC_STATES {
        if min_q25 > rd_q25[j] {
            min_q25 = rd_q25[j];
            best_state = j;
        }
    }
    indices[..order].copy_from_slice(&ind[best_state & (NLSF_QUANT_DEL_DEC_STATES - 1)][..order]);
    indices[0] = (i32::from(indices[0]) + (best_state >> 2) as i32) as i8;
    min_q25
}

/// Computes the weighted quantization error of `in_q15` for each codebook vector.
///
/// Upstream C: silk/NLSF_VQ.c:silk_NLSF_VQ
fn nlsf_vq(
    // Quantization errors [k]
    err_q24: &mut [i32],
    // Input vectors to be quantized [lpc_order]
    in_q15: &[i16],
    // Codebook vectors [k*lpc_order]
    p_cb_q8: &[u8],
    // Codebook weights [k*lpc_order]
    p_wght_q9: &[i16],
    // Number of codebook vectors
    k: usize,
    // Number of LPCs
    lpc_order: usize,
) {
    assert_eq!(err_q24.len(), k);
    assert_eq!(in_q15.len(), lpc_order);
    assert_eq!(p_cb_q8.len(), k * lpc_order);
    assert_eq!(p_wght_q9.len(), k * lpc_order);

    assert_eq!(lpc_order & 1, 0);

    debug_assert!(lpc_order <= MAX_LPC_ORDER);
    let codebook = p_cb_q8
        .chunks_exact(lpc_order)
        .zip(p_wght_q9.chunks_exact(lpc_order));
    for (err, (cb_q8, w_q9)) in err_q24.iter_mut().zip(codebook) {
        // Each coefficient is predicted from the one above it, and the last one from zero.
        let mut diffw_q24 = [0i32; MAX_LPC_ORDER + 1];
        for (((diffw_q24, &in_q15), &cb_q8), &w_q9) in
            diffw_q24.iter_mut().zip(in_q15).zip(cb_q8).zip(w_q9)
        {
            let diff_q15 = i32::from(in_q15) - (i32::from(cb_q8) << 7);
            // The difference of two values from 0 to 32767 fits into 16 bits.
            *diffw_q24 = i32::from(diff_q15 as i16) * i32::from(w_q9);
        }
        *err = diffw_q24[..=lpc_order]
            .windows(2)
            .map(|pair| (pair[0] - (pair[1] >> 1)).abs())
            .sum();
    }
}

/// Restores an NLSF residual from the last element to the first, each predicted from the next.
///
/// Upstream C: silk/NLSF_decode.c:silk_NLSF_residual_dequant
#[inline]
fn nlsf_residual_dequant(
    x_q10: &mut [i16],
    indices: &[i8],
    pred_coef_q8: &[u8],
    quant_step_size_q16: i32,
) {
    assert_eq!(x_q10.len(), indices.len());
    assert_eq!(x_q10.len(), pred_coef_q8.len());

    let mut out_q10 = 0;

    for (x_q10, (&index, &pref_coef_q8)) in x_q10
        .iter_mut()
        .zip(indices.iter().zip(pred_coef_q8.iter()))
        .rev()
    {
        let pred_q10 = (i32::from(out_q10 as i16) * i32::from(i16::from(pref_coef_q8))) >> 8;
        out_q10 = i32::from(index) << 10;
        if out_q10 > 0 {
            out_q10 -= (0.1f64 * f64::from((1) << 10) + 0.5f64) as i32;
        } else if out_q10 < 0 {
            out_q10 += (0.1f64 * f64::from((1) << 10) + 0.5f64) as i32;
        }
        out_q10 = smlawb(pred_q10, out_q10, quant_step_size_q16);
        *x_q10 = out_q10 as i16;
    }
}
