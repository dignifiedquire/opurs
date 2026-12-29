//! Linear prediction.
// Upstream C: `silk/float/burg_modified_FLP.c`
// Upstream C: `silk/float/find_LPC_FLP.c`
// Upstream C: `silk/float/LPC_analysis_filter_FLP.c`
// Upstream C: `silk/float/schur_FLP.c`
// Upstream C: `silk/float/k2a_FLP.c`
// Upstream C: `silk/float/bwexpander_FLP.c`

use core::iter;

#[cfg(not(all(
    target_arch = "arm",
    target_feature = "v7",
    feature = "nightly",
    feature = "simd"
)))]
pub use self::burg_modified_scalar as burg_modified;
#[cfg(all(
    target_arch = "arm",
    target_feature = "v7",
    feature = "nightly",
    feature = "simd"
))]
pub use crate::silk::simd::burg_modified;
use crate::{
    arch::Arch,
    float,
    silk::{
        constants::MAX_NB_SUBFR,
        encoder_state::CommonEncoderState,
        fixed_point::MAX_FILTER_ORDER,
        float::{
            math::{inner_product, vector_energy},
            wrappers::{a2nlsf_f32, nlsf2a_f32},
        },
        nlsf::interpolate,
        tuning_parameters::FIND_LPC_COND_FAC,
    },
};

/// Computes `d` LPC coefficients with Burg's method, and returns the residual energy.
///
/// `x` holds `nb_subfr` subframes of `subfr_length` samples, and each one
/// starts with the `d` samples preceding it. The recursion stops when the
/// inverse prediction gain falls to `min_inv_gain`.
// Upstream C: silk/float/burg_modified_FLP.c:silk_burg_modified_FLP
#[cfg_attr(all(target_arch = "arm", feature = "nightly"), inline(always))]
pub fn burg_modified_scalar(
    a: &mut [f32],
    x: &[f32],
    min_inv_gain: f32,
    subfr_length: usize,
    nb_subfr: usize,
    d: usize,
    arch: Arch,
) -> f32 {
    let mut reached_max_gain: bool;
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
    let x = &x[..nb_subfr * subfr_length];
    c0 = vector_energy(x);
    c_first_row[..24].fill(0.0);
    for s in 0..nb_subfr {
        let x_off = s * subfr_length;
        for n in 1..=d {
            let size = subfr_length - n;
            c_first_row[n - 1] += inner_product(
                &x[x_off..x_off + size],
                &x[x_off + n..x_off + n + size],
                arch,
            );
        }
    }
    c_last_row.copy_from_slice(&c_first_row);
    // The start of every subframe backwards, so the loops below only run forwards.
    let mut x_reversed = [[0.0f32; MAX_FILTER_ORDER]; MAX_NB_SUBFR];
    for (x_reversed, x) in x_reversed.iter_mut().zip(x.chunks_exact(subfr_length)) {
        for (reversed, &x) in x_reversed.iter_mut().rev().zip(x) {
            *reversed = x;
        }
    }
    // The noise corresponds to at least a unit pulse.
    caf[0_usize] = c0 + f64::from(FIND_LPC_COND_FAC) * c0 + 1e-1;
    cab[0_usize] = caf[0_usize];
    inv_gain = f64::from(1.0f32);
    reached_max_gain = false;
    for n in 0..d {
        let length = n + 1;
        for (x, x_reversed) in x.chunks_exact(subfr_length).zip(&x_reversed) {
            let first = &x_reversed[MAX_FILTER_ORDER - length..];
            let last = &x[subfr_length - length..];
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
        tmp1 = c_first_row[n];
        tmp2 = c_last_row[n];
        for k in 0..n {
            atmp = af[k];
            tmp1 += c_last_row[n - k - 1] * atmp;
            tmp2 += c_first_row[n - k - 1] * atmp;
        }
        caf[n + 1] = tmp1;
        cab[n + 1] = tmp2;
        num = cab[n + 1];
        nrg_b = cab[0_usize];
        nrg_f = caf[0_usize];
        for k in 0..n {
            atmp = af[k];
            num += cab[n - k] * atmp;
            nrg_b += cab[k + 1] * atmp;
            nrg_f += caf[k + 1] * atmp;
        }
        rc = -2.0f64 * num / (nrg_f + nrg_b);
        tmp1 = inv_gain * (1.0f64 - rc * rc);
        if tmp1 <= f64::from(min_inv_gain) {
            rc = float::sqrt(1.0f64 - f64::from(min_inv_gain) / inv_gain);
            // The root is positive, and the coefficient has the opposite sign of `num`.
            if num > f64::from(0) {
                rc = -rc;
            }
            inv_gain = f64::from(min_inv_gain);
            reached_max_gain = true;
        } else {
            inv_gain = tmp1;
        }
        for k in 0..(n + 1) >> 1 {
            tmp1 = af[k];
            tmp2 = af[n - k - 1];
            af[k] = tmp1 + rc * tmp2;
            af[n - k - 1] = tmp2 + rc * tmp1;
        }
        af[n] = rc;
        if reached_max_gain {
            for k in n + 1..d {
                af[k] = 0.0f64;
            }
            break;
        } else {
            for k in 0..=n + 1 {
                tmp1 = caf[k];
                caf[k] += rc * cab[n + 1 - k];
                cab[n + 1 - k] += rc * tmp1;
            }
        }
    }
    if reached_max_gain {
        for k in 0..d {
            a[k] = -af[k] as f32;
        }
        for s in 0..nb_subfr {
            let x_off = s * subfr_length;
            c0 -= vector_energy(&x[x_off..x_off + d]);
        }
        nrg_f = c0 * inv_gain;
    } else {
        nrg_f = caf[0_usize];
        tmp1 = 1.0f64;
        for k in 0..d {
            atmp = af[k];
            nrg_f += caf[k + 1] * atmp;
            tmp1 += atmp * atmp;
            a[k] = -atmp as f32;
        }
        nrg_f -= f64::from(FIND_LPC_COND_FAC) * c0 * tmp1;
    }
    nrg_f as f32
}

impl CommonEncoderState {
    /// Computes NLSFs with LPC analysis, and searches for the best interpolation factor.
    ///
    /// An interpolated first half is only used if its residual energy is lower.
    /// The search stops when the energy rises, and can miss the lowest one.
    ///
    /// The subframes of `x` are laid out as for [`burg_modified`].
    /// `min_inv_gain` is the inverse of the maximum prediction gain.
    // Upstream C: silk/float/find_LPC_FLP.c:silk_find_LPC_FLP
    pub(crate) fn find_lpc(&mut self, nlsf_q15: &mut [i16], x: &[f32], min_inv_gain: f32) {
        let mut k: i32;

        let mut a: [f32; 16] = [0.; 16];
        let mut res_nrg: f32;
        let mut res_nrg_2nd: f32;
        let mut res_nrg_interp: f32;
        let mut nlsf0_q15: [i16; 16] = [0; 16];
        let mut a_tmp: [f32; 16] = [0.; 16];
        let mut lpc_res: [f32; 384] = [0.; 384];
        let subfr_length = self.subfr_length + self.predict_lpc_order;
        self.indices.nlsf_interp_coef_q2 = 4;
        res_nrg = burg_modified(
            &mut a,
            x,
            min_inv_gain,
            subfr_length,
            self.nb_subfr,
            self.predict_lpc_order,
            self.arch,
        );
        if self.use_interpolated_nlsfs
            && !self.first_frame_after_reset
            && self.nb_subfr == MAX_NB_SUBFR
        {
            let half_off = MAX_NB_SUBFR / 2 * subfr_length;
            // The search below only measures the first half of the frame, so the energy of the
            // second half is subtracted here.
            res_nrg -= burg_modified(
                &mut a_tmp,
                &x[half_off..],
                min_inv_gain,
                subfr_length,
                MAX_NB_SUBFR / 2,
                self.predict_lpc_order,
                self.arch,
            );
            a2nlsf_f32(nlsf_q15, &a_tmp, self.predict_lpc_order);
            res_nrg_2nd = f32::MAX;
            k = 3;
            while k >= 0 {
                interpolate(
                    &mut nlsf0_q15[..self.predict_lpc_order],
                    &self.prev_nlsfq_q15[..self.predict_lpc_order],
                    &nlsf_q15[..self.predict_lpc_order],
                    k,
                );
                nlsf2a_f32(&mut a_tmp, &nlsf0_q15, self.predict_lpc_order, self.arch);
                lpc_analysis_filter(
                    &mut lpc_res,
                    &a_tmp,
                    &x[..2 * subfr_length],
                    2 * subfr_length,
                    self.predict_lpc_order,
                );
                res_nrg_interp = (vector_energy(
                    &lpc_res[self.predict_lpc_order..][..subfr_length - self.predict_lpc_order],
                ) + vector_energy(
                    &lpc_res[self.predict_lpc_order + subfr_length..]
                        [..subfr_length - self.predict_lpc_order],
                )) as f32;
                if res_nrg_interp < res_nrg {
                    res_nrg = res_nrg_interp;
                    self.indices.nlsf_interp_coef_q2 = k as i8;
                } else if res_nrg_interp > res_nrg_2nd {
                    // The residual energy is expected to rise further.
                    break;
                }
                res_nrg_2nd = res_nrg_interp;
                k -= 1;
            }
        }
        if i32::from(self.indices.nlsf_interp_coef_q2) == 4 {
            a2nlsf_f32(nlsf_q15, &a, self.predict_lpc_order);
        }
        debug_assert!(
            i32::from(self.indices.nlsf_interp_coef_q2) == 4
                || self.use_interpolated_nlsfs
                    && !self.first_frame_after_reset
                    && self.nb_subfr == 4
        );
    }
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

/// Writes the LPC residual of `s` to `r_lpc` (LPC analysis filter).
///
/// The filter always starts with zero state, and the first `order` output
/// samples are set to zero.
// Upstream C: silk/float/LPC_analysis_filter_FLP.c:silk_LPC_analysis_filter_FLP
pub(crate) fn lpc_analysis_filter(
    r_lpc: &mut [f32],
    pred_coef: &[f32],
    s: &[f32],
    length: usize,
    order: usize,
) {
    debug_assert!(order <= length);
    let r_lpc = &mut r_lpc[..length];
    let s = &s[..length];
    match order {
        6 => filter::<6, 8>(r_lpc, pred_coef, s),
        8 => filter::<8, 8>(r_lpc, pred_coef, s),
        10 => filter::<10, 8>(r_lpc, pred_coef, s),
        12 => filter::<12, 8>(r_lpc, pred_coef, s),
        16 => filter::<16, 16>(r_lpc, pred_coef, s),
        _ => debug_assert!(false, "libopus: assert(0) called"),
    }
    r_lpc[..order].fill(0.0);
}

/// Computes reflection coefficients from the autocorrelation, and returns the residual energy.
///
/// `auto_corr` holds the lags 0 to `order`.
// Upstream C: silk/float/schur_FLP.c:silk_schur_FLP
pub(crate) fn schur(refl_coef: &mut [f32], auto_corr: &[f32], order: usize) -> f32 {
    debug_assert!(order <= 24);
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

/// Converts reflection coefficients to prediction coefficients (step up function).
// Upstream C: silk/float/k2a_FLP.c:silk_k2a_FLP
pub(crate) fn k2a(a: &mut [f32], rc: &[f32], order: usize) {
    for (k, &rck) in rc[..order].iter().enumerate() {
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

/// Chirps (bandwidth expands) an LP AR filter, without its leading 1.
///
/// This scales `ar[i]` with `chirp^(i + 1)`. The chirp factor is typically in
/// the range 0 to 1.
// Upstream C: silk/float/bwexpander_FLP.c:silk_bwexpander_FLP
pub(crate) fn bwexpander(ar: &mut [f32], d: usize, chirp: f32) {
    let mut cfac: f32 = chirp;
    for ar in &mut ar[..d - 1] {
        *ar *= cfac;
        cfac *= chirp;
    }
    ar[d - 1] *= cfac;
}
