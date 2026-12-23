//! Linear prediction.
//!
//! Upstream C: `silk/float/burg_modified_FLP.c`
//! Upstream C: `silk/float/find_LPC_FLP.c`
//! Upstream C: `silk/float/LPC_analysis_filter_FLP.c`
//! Upstream C: `silk/float/schur_FLP.c`
//! Upstream C: `silk/float/k2a_FLP.c`
//! Upstream C: `silk/float/bwexpander_FLP.c`

use std::iter;

use crate::{
    arch::Arch,
    silk::{
        constants::MAX_NB_SUBFR,
        encoder_state::silk_encoder_state,
        fixed_point::SILK_MAX_ORDER_LPC,
        float::{
            math::{silk_energy_flp, silk_inner_product_flp},
            wrappers::{silk_a2nlsf_flp, silk_nlsf2a_flp},
        },
        nlsf::silk_interpolate,
        tuning_parameters::FIND_LPC_COND_FAC,
    },
};

/// Upstream C: silk/float/burg_modified_FLP.c:silk_burg_modified_FLP
pub fn silk_burg_modified_flp(
    a: &mut [f32],
    x: &[f32],
    min_inv_gain: f32,
    subfr_length: i32,
    nb_subfr: i32,
    d: i32,
    arch: Arch,
) -> f32 {
    let mut k: i32;
    let mut n: i32;
    let mut s: i32;
    let mut reached_max_gain: i32;
    let mut c0: f64;
    let mut inv_gain: f64;
    let mut num: f64;
    let mut nrg_f: f64;
    let mut nrg_b: f64;
    let mut rc: f64;
    let mut atmp: f64;
    let mut tmp1: f64;
    let mut tmp2: f64;
    let mut c_first_row: [f64; 24] = [0.; 24];
    let mut c_last_row: [f64; 24] = [0.; 24];
    let mut caf: [f64; 25] = [0.; 25];
    let mut cab: [f64; 25] = [0.; 25];
    let mut af: [f64; 24] = [0.; 24];
    debug_assert!(subfr_length * nb_subfr <= 384);
    let x = &x[..(nb_subfr * subfr_length) as usize];
    c0 = silk_energy_flp(x);
    c_first_row[..24].fill(0.0);
    s = 0;
    while s < nb_subfr {
        let x_off = (s * subfr_length) as usize;
        n = 1;
        while n < d + 1 {
            let size = (subfr_length - n) as usize;
            c_first_row[(n - 1) as usize] += silk_inner_product_flp(
                &x[x_off..x_off + size],
                &x[x_off + n as usize..x_off + n as usize + size],
                arch,
            );
            n += 1;
        }
        s += 1;
    }
    c_last_row.copy_from_slice(&c_first_row);
    // The start of every subframe backwards, so the loops below only run forwards.
    let mut x_reversed = [[0.0f32; SILK_MAX_ORDER_LPC]; MAX_NB_SUBFR];
    for (x_reversed, x) in x_reversed
        .iter_mut()
        .zip(x.chunks_exact(subfr_length as usize))
    {
        for (reversed, &x) in x_reversed.iter_mut().rev().zip(x) {
            *reversed = x;
        }
    }
    caf[0_usize] = c0 + f64::from(FIND_LPC_COND_FAC) * c0 + f64::from(1e-9f32);
    cab[0_usize] = caf[0_usize];
    inv_gain = f64::from(1.0f32);
    reached_max_gain = 0;
    n = 0;
    while n < d {
        let length = n as usize + 1;
        for (x, x_reversed) in x.chunks_exact(subfr_length as usize).zip(&x_reversed) {
            let first = &x_reversed[SILK_MAX_ORDER_LPC - length..];
            let last = &x[subfr_length as usize - length..];
            (tmp1, tmp2) = (f64::from(first[0]), f64::from(last[0]));
            for ((((&x_first, &x_last), &af), c_first_row), c_last_row) in
                iter::zip(&first[1..], &last[1..])
                    .zip(&af)
                    .zip(&mut c_first_row)
                    .zip(&mut c_last_row)
            {
                *c_first_row -= f64::from(first[0] * x_first);
                *c_last_row -= f64::from(last[0] * x_last);
                tmp1 += f64::from(x_first) * af;
                tmp2 += f64::from(x_last) * af;
            }
            for (((&x_first, &x_last), caf), cab) in
                iter::zip(first, last).zip(&mut caf).zip(&mut cab)
            {
                *caf -= tmp1 * f64::from(x_first);
                *cab -= tmp2 * f64::from(x_last);
            }
        }
        tmp1 = c_first_row[n as usize];
        tmp2 = c_last_row[n as usize];
        k = 0;
        while k < n {
            atmp = af[k as usize];
            tmp1 += c_last_row[(n - k - 1) as usize] * atmp;
            tmp2 += c_first_row[(n - k - 1) as usize] * atmp;
            k += 1;
        }
        caf[(n + 1) as usize] = tmp1;
        cab[(n + 1) as usize] = tmp2;
        num = cab[(n + 1) as usize];
        nrg_b = cab[0_usize];
        nrg_f = caf[0_usize];
        k = 0;
        while k < n {
            atmp = af[k as usize];
            num += cab[(n - k) as usize] * atmp;
            nrg_b += cab[(k + 1) as usize] * atmp;
            nrg_f += caf[(k + 1) as usize] * atmp;
            k += 1;
        }
        rc = -2.0f64 * num / (nrg_f + nrg_b);
        tmp1 = inv_gain * (1.0f64 - rc * rc);
        if tmp1 <= f64::from(min_inv_gain) {
            rc = (1.0f64 - f64::from(min_inv_gain) / inv_gain).sqrt();
            if num > f64::from(0) {
                rc = -rc;
            }
            inv_gain = f64::from(min_inv_gain);
            reached_max_gain = 1;
        } else {
            inv_gain = tmp1;
        }
        k = 0;
        while k < (n + 1) >> 1 {
            tmp1 = af[k as usize];
            tmp2 = af[(n - k - 1) as usize];
            af[k as usize] = tmp1 + rc * tmp2;
            af[(n - k - 1) as usize] = tmp2 + rc * tmp1;
            k += 1;
        }
        af[n as usize] = rc;
        if reached_max_gain != 0 {
            k = n + 1;
            while k < d {
                af[k as usize] = 0.0f64;
                k += 1;
            }
            break;
        } else {
            k = 0;
            while k <= n + 1 {
                tmp1 = caf[k as usize];
                caf[k as usize] += rc * cab[(n - k + 1) as usize];
                cab[(n - k + 1) as usize] += rc * tmp1;
                k += 1;
            }
            n += 1;
        }
    }
    if reached_max_gain != 0 {
        k = 0;
        while k < d {
            a[k as usize] = -af[k as usize] as f32;
            k += 1;
        }
        s = 0;
        while s < nb_subfr {
            let x_off = (s * subfr_length) as usize;
            c0 -= silk_energy_flp(&x[x_off..x_off + d as usize]);
            s += 1;
        }
        nrg_f = c0 * inv_gain;
    } else {
        nrg_f = caf[0_usize];
        tmp1 = 1.0f64;
        k = 0;
        while k < d {
            atmp = af[k as usize];
            nrg_f += caf[(k + 1) as usize] * atmp;
            tmp1 += atmp * atmp;
            a[k as usize] = -atmp as f32;
            k += 1;
        }
        nrg_f -= f64::from(FIND_LPC_COND_FAC) * c0 * tmp1;
    }
    nrg_f as f32
}

/// Upstream C: silk/float/find_LPC_FLP.c:silk_find_LPC_FLP
pub(crate) fn silk_find_lpc_flp(
    ps_enc_c: &mut silk_encoder_state,
    nlsf_q15: &mut [i16],
    x: &[f32],
    min_inv_gain: f32,
) {
    let mut k: i32;

    let mut a: [f32; 16] = [0.; 16];
    let mut res_nrg: f32;
    let mut res_nrg_2nd: f32;
    let mut res_nrg_interp: f32;
    let mut nlsf0_q15: [i16; 16] = [0; 16];
    let mut a_tmp: [f32; 16] = [0.; 16];
    let mut lpc_res: [f32; 384] = [0.; 384];
    let subfr_length: i32 = ps_enc_c.subfr_length as i32 + ps_enc_c.predict_lpcorder;
    ps_enc_c.indices.nlsfinterp_coef_q2 = 4;
    res_nrg = silk_burg_modified_flp(
        &mut a,
        x,
        min_inv_gain,
        subfr_length,
        ps_enc_c.nb_subfr as i32,
        ps_enc_c.predict_lpcorder,
        ps_enc_c.arch,
    );
    if ps_enc_c.use_interpolated_nlsfs != 0
        && ps_enc_c.first_frame_after_reset == 0
        && ps_enc_c.nb_subfr == MAX_NB_SUBFR
    {
        let half_off = (MAX_NB_SUBFR as i32 / 2 * subfr_length) as usize;
        res_nrg -= silk_burg_modified_flp(
            &mut a_tmp,
            &x[half_off..],
            min_inv_gain,
            subfr_length,
            MAX_NB_SUBFR as i32 / 2,
            ps_enc_c.predict_lpcorder,
            ps_enc_c.arch,
        );
        silk_a2nlsf_flp(nlsf_q15, &a_tmp, ps_enc_c.predict_lpcorder);
        res_nrg_2nd = f32::MAX;
        k = 3;
        while k >= 0 {
            silk_interpolate(
                &mut nlsf0_q15[..ps_enc_c.predict_lpcorder as usize],
                &ps_enc_c.prev_nlsfq_q15[..ps_enc_c.predict_lpcorder as usize],
                &nlsf_q15[..ps_enc_c.predict_lpcorder as usize],
                k,
            );
            silk_nlsf2a_flp(
                &mut a_tmp,
                &nlsf0_q15,
                ps_enc_c.predict_lpcorder,
                ps_enc_c.arch,
            );
            silk_lpc_analysis_filter_flp(
                &mut lpc_res,
                &a_tmp,
                &x[..(2 * subfr_length) as usize],
                2 * subfr_length,
                ps_enc_c.predict_lpcorder,
            );
            res_nrg_interp = (silk_energy_flp(
                &lpc_res[ps_enc_c.predict_lpcorder as usize..]
                    [..(subfr_length - ps_enc_c.predict_lpcorder) as usize],
            ) + silk_energy_flp(
                &lpc_res[(ps_enc_c.predict_lpcorder + subfr_length) as usize..]
                    [..(subfr_length - ps_enc_c.predict_lpcorder) as usize],
            )) as f32;
            if res_nrg_interp < res_nrg {
                res_nrg = res_nrg_interp;
                ps_enc_c.indices.nlsfinterp_coef_q2 = k as i8;
            } else if res_nrg_interp > res_nrg_2nd {
                break;
            }
            res_nrg_2nd = res_nrg_interp;
            k -= 1;
        }
    }
    if i32::from(ps_enc_c.indices.nlsfinterp_coef_q2) == 4 {
        silk_a2nlsf_flp(nlsf_q15, &a, ps_enc_c.predict_lpcorder);
    }
    debug_assert!(
        i32::from(ps_enc_c.indices.nlsfinterp_coef_q2) == 4
            || ps_enc_c.use_interpolated_nlsfs != 0
                && ps_enc_c.first_frame_after_reset == 0
                && ps_enc_c.nb_subfr == 4
    );
}

/// Predicts `N` consecutive samples from the ones before them.
///
/// `history` starts `ORDER` samples before the first predicted one. The products of each
/// prediction are added in the order of the coefficients.
#[inline]
fn predict<const ORDER: usize, const N: usize>(
    history: &[f32],
    pred_coef: &[f32; ORDER],
) -> [f32; N] {
    let mut prediction = [0.0; N];
    for (delay, &coef) in pred_coef.iter().enumerate() {
        let delayed = &history[ORDER - 1 - delay..][..N];
        for (prediction, &sample) in prediction.iter_mut().zip(delayed) {
            let product = sample * coef;
            *prediction = if delay == 0 {
                product
            } else {
                *prediction + product
            };
        }
    }
    prediction
}

/// Filters `BLOCK` samples at a time.
#[inline]
fn filter<const ORDER: usize, const BLOCK: usize>(r_lpc: &mut [f32], pred_coef: &[f32], s: &[f32]) {
    let mut coefs = [0.0; ORDER];
    coefs.copy_from_slice(&pred_coef[..ORDER]);
    let (blocks, rest) = r_lpc[ORDER..].as_chunks_mut::<BLOCK>();
    let rest_start = blocks.len() * BLOCK;
    for (r_lpc, s) in blocks
        .iter_mut()
        .zip(s.windows(ORDER + BLOCK).step_by(BLOCK))
    {
        let prediction = predict::<ORDER, BLOCK>(s, &coefs);
        for ((r_lpc, &sample), prediction) in r_lpc.iter_mut().zip(&s[ORDER..]).zip(prediction) {
            *r_lpc = sample - prediction;
        }
    }
    for (r_lpc, s) in rest.iter_mut().zip(s[rest_start..].windows(ORDER + 1)) {
        let [prediction] = predict::<ORDER, 1>(s, &coefs);
        *r_lpc = s[ORDER] - prediction;
    }
}

/// Upstream C: silk/float/LPC_analysis_filter_FLP.c:silk_LPC_analysis_filter_FLP
pub(crate) fn silk_lpc_analysis_filter_flp(
    r_lpc: &mut [f32],
    pred_coef: &[f32],
    s: &[f32],
    length: i32,
    order: i32,
) {
    debug_assert!(order <= length);
    let r_lpc = &mut r_lpc[..length as usize];
    let s = &s[..length as usize];
    match order {
        6 => filter::<6, 8>(r_lpc, pred_coef, s),
        8 => filter::<8, 8>(r_lpc, pred_coef, s),
        10 => filter::<10, 8>(r_lpc, pred_coef, s),
        12 => filter::<12, 8>(r_lpc, pred_coef, s),
        16 => filter::<16, 16>(r_lpc, pred_coef, s),
        _ => debug_assert!(false, "libopus: assert(0) called"),
    }
    r_lpc[..order as usize].fill(0.0);
}

/// Upstream C: silk/float/schur_FLP.c:silk_schur_FLP
pub(crate) fn silk_schur_flp(refl_coef: &mut [f32], auto_corr: &[f32], order: i32) -> f32 {
    debug_assert!((0..=24).contains(&order));
    let order = order as usize;
    // C keeps these in one array of pairs, but as two arrays they are vectors.
    let mut forward = [0.0f64; 25];
    for (forward, &auto_corr) in forward.iter_mut().zip(&auto_corr[..=order]) {
        *forward = f64::from(auto_corr);
    }
    let mut backward = forward;
    for (k, refl_coef) in refl_coef[..order].iter_mut().enumerate() {
        let rc = -forward[k + 1] / backward[0].max(f64::from(1e-9f32));
        *refl_coef = rc as f32;
        for (forward, backward) in forward[k + 1..=order].iter_mut().zip(&mut backward) {
            let (ctmp1, ctmp2) = (*forward, *backward);
            *forward = ctmp1 + ctmp2 * rc;
            *backward = ctmp2 + ctmp1 * rc;
        }
    }
    backward[0] as f32
}

/// Upstream C: silk/float/k2a_FLP.c:silk_k2a_FLP
pub(crate) fn silk_k2a_flp(a: &mut [f32], rc: &[f32], order: i32) {
    for (k, &rck) in rc[..order as usize].iter().enumerate() {
        let (first, last) = a[..k].split_at_mut(k / 2);
        for (first, last) in first.iter_mut().zip(last.iter_mut().rev()) {
            let (tmp1, tmp2) = (*first, *last);
            *first = tmp1 + tmp2 * rck;
            *last = tmp2 + tmp1 * rck;
        }
        if k % 2 == 1 {
            last[0] += last[0] * rck;
        }
        a[k] = -rck;
    }
}

/// Upstream C: silk/float/bwexpander_FLP.c:silk_bwexpander_FLP
pub(crate) fn silk_bwexpander_flp(ar: &mut [f32], d: i32, chirp: f32) {
    let mut _i: i32;
    let mut cfac: f32 = chirp;
    _i = 0;
    while _i < d - 1 {
        ar[_i as usize] *= cfac;
        cfac *= chirp;
        _i += 1;
    }
    ar[(d - 1) as usize] *= cfac;
}
