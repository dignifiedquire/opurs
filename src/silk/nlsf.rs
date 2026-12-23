//! Normalized line spectral frequencies, and their conversion from and to LPC coefficients.
//!
//! Upstream C: `silk/process_NLSFs.c`
//! Upstream C: `silk/A2NLSF.c`
//! Upstream C: `silk/NLSF2A.c`
//! Upstream C: `silk/NLSF_VQ_weights_laroia.c`
//! Upstream C: `silk/interpolate.c`
//! Upstream C: `silk/sort.c`

#[cfg(not(feature = "simd"))]
use crate::silk::lpc::silk_lpc_inverse_pred_gain_c;
#[cfg(feature = "simd")]
use crate::silk::simd::silk_lpc_inverse_pred_gain;
use crate::{
    arch::Arch,
    silk::{
        constants::{LSF_COS_TAB_SZ_FIX, MAX_LPC_STABILIZE_ITERATIONS},
        encoder_state::silk_encoder_state,
        fixed_point::{SILK_MAX_ORDER_LPC, silk_rshift_round, silk_rshift_round64, silk_smulww},
        lpc::{silk_bwexpander_32, silk_lpc_fit},
        nlsf_codebook::silk_nlsf_encode,
        nlsf_tables::SILK_LSFCOSTAB_FIX_Q12,
    },
};

const BIN_DIV_STEPS_A2NLSF_FIX: i32 = 3;
const MAX_ITERATIONS_A2NLSF_FIX: i32 = 16;

pub(crate) const QA: i32 = 16;

const MAX_LOOPS: i32 = 20;

const NLSF_W_Q: i32 = 2;

/// Upstream C: silk/process_NLSFs.c:silk_process_NLSFs
pub(crate) fn silk_process_nlsfs(
    ps_enc_c: &mut silk_encoder_state,
    pred_coef_q12: &mut [[i16; 16]; 2],
    p_nlsf_q15: &mut [i16],
    prev_nlsfq_q15: &[i16],
) {
    let mut _i: i32;

    let mut nlsf_mu_q20: i32;
    let i_sqr_q15: i16;
    let mut p_nlsf0_temp_q15: [i16; 16] = [0; 16];
    let mut p_nlsfw_qw: [i16; 16] = [0; 16];
    let mut p_nlsfw0_temp_qw: [i16; 16] = [0; 16];
    assert!(
        ps_enc_c.use_interpolated_nlsfs == 1
            || i32::from(ps_enc_c.indices.nlsfinterp_coef_q2) == (1) << 2
    );
    nlsf_mu_q20 = (i64::from((0.003f64 * f64::from((1) << 20) + 0.5f64) as i32)
        + ((i64::from((-0.001f64 * f64::from((1) << 28) + 0.5f64) as i32)
            * i64::from(ps_enc_c.speech_activity_q8 as i16))
            >> 16)) as i32;
    if ps_enc_c.nb_subfr == 2 {
        nlsf_mu_q20 = nlsf_mu_q20 + (nlsf_mu_q20 >> 1);
    }
    assert!(nlsf_mu_q20 > 0);
    silk_nlsf_vq_weights_laroia(
        &mut p_nlsfw_qw[..ps_enc_c.predict_lpcorder as usize],
        &p_nlsf_q15[..ps_enc_c.predict_lpcorder as usize],
    );
    let do_interpolate: i32 = i32::from(
        ps_enc_c.use_interpolated_nlsfs == 1 && i32::from(ps_enc_c.indices.nlsfinterp_coef_q2) < 4,
    );
    if do_interpolate != 0 {
        silk_interpolate(
            &mut p_nlsf0_temp_q15[..ps_enc_c.predict_lpcorder as usize],
            &prev_nlsfq_q15[..ps_enc_c.predict_lpcorder as usize],
            &p_nlsf_q15[..ps_enc_c.predict_lpcorder as usize],
            i32::from(ps_enc_c.indices.nlsfinterp_coef_q2),
        );
        silk_nlsf_vq_weights_laroia(
            &mut p_nlsfw0_temp_qw[..ps_enc_c.predict_lpcorder as usize],
            &p_nlsf0_temp_q15[..ps_enc_c.predict_lpcorder as usize],
        );
        i_sqr_q15 = (((i32::from(i16::from(ps_enc_c.indices.nlsfinterp_coef_q2))
            * i32::from(i16::from(ps_enc_c.indices.nlsfinterp_coef_q2)))
            as u32)
            << 11) as i32 as i16;
        _i = 0;
        while _i < ps_enc_c.predict_lpcorder {
            p_nlsfw_qw[_i as usize] = ((i32::from(p_nlsfw_qw[_i as usize]) >> 1)
                + ((i32::from(p_nlsfw0_temp_qw[_i as usize]) * i32::from(i_sqr_q15)) >> 16))
                as i16;
            _i += 1;
        }
    }
    silk_nlsf_encode(
        &mut ps_enc_c.indices.nlsfindices,
        p_nlsf_q15,
        ps_enc_c.ps_nlsf_cb,
        &p_nlsfw_qw,
        nlsf_mu_q20,
        ps_enc_c.nlsf_msvq_survivors,
        i32::from(ps_enc_c.indices.signal_type),
    );
    silk_nlsf2a(
        &mut pred_coef_q12[1][..ps_enc_c.predict_lpcorder as usize],
        &p_nlsf_q15[..ps_enc_c.predict_lpcorder as usize],
        ps_enc_c.arch,
    );
    if do_interpolate != 0 {
        silk_interpolate(
            &mut p_nlsf0_temp_q15[..ps_enc_c.predict_lpcorder as usize],
            &prev_nlsfq_q15[..ps_enc_c.predict_lpcorder as usize],
            &p_nlsf_q15[..ps_enc_c.predict_lpcorder as usize],
            i32::from(ps_enc_c.indices.nlsfinterp_coef_q2),
        );
        silk_nlsf2a(
            &mut pred_coef_q12[0][..ps_enc_c.predict_lpcorder as usize],
            &p_nlsf0_temp_q15[..ps_enc_c.predict_lpcorder as usize],
            ps_enc_c.arch,
        );
    } else {
        assert!(ps_enc_c.predict_lpcorder <= 16);
        let order = ps_enc_c.predict_lpcorder as usize;
        let [ref mut dst, ref src] = *pred_coef_q12;
        dst[..order].copy_from_slice(&src[..order]);
    };
}

/// Upstream C: silk/A2NLSF.c:silk_A2NLSF_trans_poly
#[inline]
fn silk_a2nlsf_trans_poly(p: &mut [i32], dd: i32) {
    let mut k: i32;
    let mut n: i32;
    k = 2;
    while k <= dd {
        n = dd;
        while n > k {
            p[(n - 2) as usize] -= p[n as usize];
            n -= 1;
        }
        p[(k - 2) as usize] -= ((p[k as usize] as u32) << 1) as i32;
        k += 1;
    }
}

/// Upstream C: silk/A2NLSF.c:silk_A2NLSF_eval_poly
#[inline]
fn silk_a2nlsf_eval_poly(p: &[i32; SILK_MAX_ORDER_LPC / 2 + 1], x: i32, dd: i32) -> i32 {
    let x_q16 = ((x as u32) << 4) as i32;
    let evaluate = |p: &[i32]| {
        p.iter()
            .rev()
            .fold(0, |y32: i32, &p| p.wrapping_add(silk_smulww(y32, x_q16)))
    };
    // The compiler unrolls the usual order.
    if dd == 8 {
        evaluate(&p[..=8])
    } else {
        evaluate(&p[..=dd as usize])
    }
}

/// Upstream C: silk/A2NLSF.c:silk_A2NLSF_init
#[inline]
fn silk_a2nlsf_init(a_q16: &[i32], p: &mut [i32], q: &mut [i32], dd: i32) {
    let mut k: i32;
    p[dd as usize] = (1) << 16;
    q[dd as usize] = (1) << 16;
    k = 0;
    while k < dd {
        p[k as usize] = -a_q16[(dd - k - 1) as usize] - a_q16[(dd + k) as usize];
        q[k as usize] = -a_q16[(dd - k - 1) as usize] + a_q16[(dd + k) as usize];
        k += 1;
    }
    k = dd;
    while k > 0 {
        p[(k - 1) as usize] -= p[k as usize];
        q[(k - 1) as usize] += q[k as usize];
        k -= 1;
    }
    silk_a2nlsf_trans_poly(p, dd);
    silk_a2nlsf_trans_poly(q, dd);
}

/// Upstream C: silk/A2NLSF.c:silk_A2NLSF
pub(crate) fn silk_a2nlsf(nlsf: &mut [i16], a_q16: &mut [i32], d: i32) {
    let mut _i: i32;
    let mut k: i32;
    let mut m: i32;

    let mut root_ix: i32;
    let mut ffrac: i32;
    let mut xlo: i32;
    let mut xhi: i32;
    let mut xmid: i32;
    let mut ylo: i32;
    let mut yhi: i32;
    let mut ymid: i32;
    let mut thr: i32;
    let mut nom: i32;
    let mut den: i32;
    let mut p: [i32; 13] = [0; 13];
    let mut q: [i32; 13] = [0; 13];
    // use_q: false = use p, true = use q
    let mut use_q: bool;
    let dd: i32 = d >> 1;
    silk_a2nlsf_init(a_q16, &mut p, &mut q, dd);
    use_q = false;
    xlo = i32::from(SILK_LSFCOSTAB_FIX_Q12[0_usize]);
    ylo = silk_a2nlsf_eval_poly(&p, xlo, dd);
    if ylo < 0 {
        nlsf[0] = 0;
        use_q = true;
        ylo = silk_a2nlsf_eval_poly(&q, xlo, dd);
        root_ix = 1;
    } else {
        root_ix = 0;
    }
    k = 1;
    _i = 0;
    thr = 0;
    loop {
        xhi = i32::from(SILK_LSFCOSTAB_FIX_Q12[k as usize]);
        yhi = silk_a2nlsf_eval_poly(if use_q { &q } else { &p }, xhi, dd);
        if ylo <= 0 && yhi >= thr || ylo >= 0 && yhi <= -thr {
            if yhi == 0 {
                thr = 1;
            } else {
                thr = 0;
            }
            ffrac = -(256);
            m = 0;
            while m < BIN_DIV_STEPS_A2NLSF_FIX {
                xmid = ((xlo + xhi) >> 1) + ((xlo + xhi) & 1);
                ymid = silk_a2nlsf_eval_poly(if use_q { &q } else { &p }, xmid, dd);
                if ylo <= 0 && ymid >= 0 || ylo >= 0 && ymid <= 0 {
                    xhi = xmid;
                    yhi = ymid;
                } else {
                    xlo = xmid;
                    ylo = ymid;
                    ffrac += 128 >> m;
                }
                m += 1;
            }
            if (if ylo > 0 { ylo } else { -ylo }) < 65536 {
                den = ylo - yhi;
                nom = ((ylo as u32) << (8 - 3)) as i32 + (den >> 1);
                if den != 0 {
                    ffrac += nom / den;
                }
            } else {
                ffrac += ylo / ((ylo - yhi) >> (8 - 3));
            }
            nlsf[root_ix as usize] =
                (((k as u32) << 8) as i32 + ffrac).min(i32::from(i16::MAX)) as i16;
            root_ix += 1;
            if root_ix >= d {
                break;
            }
            use_q = (root_ix & 1) != 0;
            xlo = i32::from(SILK_LSFCOSTAB_FIX_Q12[(k - 1) as usize]);
            ylo = (((1 - (root_ix & 2)) as u32) << 12) as i32;
        } else {
            k += 1;
            xlo = xhi;
            ylo = yhi;
            thr = 0;
            if k > LSF_COS_TAB_SZ_FIX {
                _i += 1;
                if _i > MAX_ITERATIONS_A2NLSF_FIX {
                    nlsf[0] = (((1) << 15) / (d + 1)) as i16;
                    k = 1;
                    while k < d {
                        nlsf[k as usize] =
                            (i32::from(nlsf[(k - 1) as usize]) + i32::from(nlsf[0])) as i16;
                        k += 1;
                    }
                    return;
                }
                silk_bwexpander_32(&mut a_q16[..d as usize], 65536 - ((1) << _i));
                silk_a2nlsf_init(a_q16, &mut p, &mut q, dd);
                use_q = false;
                xlo = i32::from(SILK_LSFCOSTAB_FIX_Q12[0_usize]);
                ylo = silk_a2nlsf_eval_poly(&p, xlo, dd);
                if ylo < 0 {
                    nlsf[0] = 0;
                    use_q = true;
                    ylo = silk_a2nlsf_eval_poly(&q, xlo, dd);
                    root_ix = 1;
                } else {
                    root_ix = 0;
                }
                k = 1;
            }
        }
    }
}

///
/// helper function for NLSF2A(..)
///
/// ```text
/// out     O   intermediate polynomial, QA [dd+1]
/// c_lsf    I   vector of interleaved 2*cos(LSFs), QA [d]
/// dd      I   polynomial Order (= 1/2 * filter Order)
/// ```
/// Upstream C: silk/NLSF2A.c:silk_NLSF2A_find_poly
#[inline]
fn silk_nlsf2a_find_poly(out: &mut [i32], c_lsf: &[i32]) {
    let d = c_lsf.len();
    let dd = d / 2;
    assert_eq!(out.len(), dd + 1);

    out[0] = 1 << QA;
    out[1] = -c_lsf[0];

    for k in 1..dd {
        let ftmp = c_lsf[2 * k]; /* QA */
        out[k + 1] =
            out[k - 1] * 2 - silk_rshift_round64(i64::from(ftmp) * i64::from(out[k]), QA) as i32;

        for n in (2..=k).rev() {
            out[n] += out[n - 2]
                - silk_rshift_round64(i64::from(ftmp) * i64::from(out[n - 1]), QA) as i32;
        }

        out[1] -= ftmp;
    }
}

///
/// compute whitening filter coefficients from normalized line spectral frequencies
///
/// ```text
/// a_q12   O   monic whitening filter coefficients in Q12,  [ d ]
/// nlsf    I   normalized line spectral frequencies in Q15, [ d ]
/// d       I   filter Order (should be even)
/// arch    I   Run-time architecture
/// ```
/// Upstream C: silk/NLSF2A.c:silk_NLSF2A
#[inline]
pub(crate) fn silk_nlsf2a(a_q12: &mut [i16], nlsf: &[i16], arch: Arch) {
    let d = a_q12.len();

    /* This ordering was found to maximize quality. It improves the numerical accuracy of
    silk_nlsf2a_find_poly() compared to "standard" ordering. */
    const ORDERING16: [u8; 16] = [0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1];
    const ORDERING10: [u8; 10] = [0, 9, 6, 3, 4, 5, 8, 1, 2, 7];

    debug_assert!(d == 10 || d == 16);

    /* convert LSFs to 2*cos(LSF), using piecewise linear curve from table */
    let ordering = if d == 16 {
        ORDERING16.as_slice()
    } else {
        ORDERING10.as_slice()
    };

    let mut cos_lsf_qa: [i32; SILK_MAX_ORDER_LPC] = [0; 24];
    let cos_lsf_qa = &mut cos_lsf_qa[..d + 1];
    for (&ordering, &nlsf) in ordering.iter().zip(nlsf.iter()) {
        debug_assert!(nlsf >= 0);

        /* f_int on a scale 0-127 (rounded down) */
        let f_int = i32::from(nlsf) >> (15 - 7);

        /* f_frac, range: 0..255 */
        let f_frac = i32::from(nlsf) - (f_int << (15 - 7));

        debug_assert!(f_int >= 0);
        debug_assert!(f_int < LSF_COS_TAB_SZ_FIX);

        /* Read start and end value from table */
        let cos_val = i32::from(SILK_LSFCOSTAB_FIX_Q12[f_int as usize]); /* Q12 */
        let delta = i32::from(SILK_LSFCOSTAB_FIX_Q12[(f_int + 1) as usize]) - cos_val; /* Q12, with a range of 0..200 */

        cos_lsf_qa[ordering as usize] = silk_rshift_round((cos_val << 8) + delta * f_frac, 20 - QA);
        /* QA */
    }

    let dd = d / 2;

    /* generate even and odd polynomials using convolution */
    let mut p: [i32; SILK_MAX_ORDER_LPC / 2 + 1] = [0; 13];
    let mut q: [i32; SILK_MAX_ORDER_LPC / 2 + 1] = [0; 13];
    let p = &mut p[..dd + 1];
    let q = &mut q[..dd + 1];
    silk_nlsf2a_find_poly(p, &cos_lsf_qa[..d]);
    silk_nlsf2a_find_poly(q, &cos_lsf_qa[1..][..d]);

    /* convert even and odd polynomials to opus_int32 Q12 filter coefs */
    let mut a32_qa1: [i32; SILK_MAX_ORDER_LPC] = [0; 24];
    let a32_qa1 = &mut a32_qa1[..d];
    for k in 0..dd {
        let ptmp = p[k + 1] + p[k];
        let qtmp = q[k + 1] - q[k];
        /* the ptmp and qtmp values at this stage need to fit in int32 */
        a32_qa1[k] = -qtmp - ptmp; /* QA+1 */
        a32_qa1[d - k - 1] = qtmp - ptmp; /* QA+1 */
    }

    /* Convert int32 coefficients to Q12 int16 coefs */
    silk_lpc_fit(a_q12, &mut a32_qa1[..d], 12, QA + 1);

    let mut _i = 0;
    #[cfg(feature = "simd")]
    let pred_gain_fn = |a: &[i16]| silk_lpc_inverse_pred_gain(a, arch);
    #[cfg(not(feature = "simd"))]
    let pred_gain_fn = {
        let _ = arch;
        silk_lpc_inverse_pred_gain_c
    };
    while pred_gain_fn(a_q12) == 0 && _i < MAX_LPC_STABILIZE_ITERATIONS {
        /* Prediction coefficients are (too close to) unstable; apply bandwidth expansion   */
        /* on the unscaled coefficients, convert to Q12 and measure again                   */
        silk_bwexpander_32(a32_qa1, 65536 - (2 << _i));

        for (a_q12, &a32_qa1) in a_q12.iter_mut().zip(a32_qa1.iter()) {
            *a_q12 = silk_rshift_round(a32_qa1, QA + 1 - 12) as i16; /* QA+1 -> Q12 */
        }

        _i += 1;
    }
}

///
/// nlsf stabilizer, for a single input data vector
///
/// - Moves NLSFs further apart if they are too close
/// - Moves NLSFs away from borders if they are too close
/// - High effort to achieve a modification with minimum
///   Euclidean distance to input vector
/// - Output are sorted nlsf coefficients
///
/// Upstream C: silk/NLSF_stabilize.c:silk_NLSF_stabilize
pub(crate) fn silk_nlsf_stabilize(nlsf_q15: &mut [i16], ndelta_min_q15: &[i16]) {
    let mut i: usize;
    let mut i_min: usize;
    let mut k: usize;
    let mut loops: i32;
    let mut center_freq_q15: i16;
    let mut diff_q15: i32;
    let mut min_diff_q15: i32;
    let mut min_center_q15: i32;
    let mut max_center_q15: i32;

    let l = nlsf_q15.len();

    /* This is necessary to ensure an output within range of a opus_int16 */
    debug_assert!(ndelta_min_q15[l] >= 1);

    loops = 0;
    while loops < MAX_LOOPS {
        /**************************/
        /* Find smallest distance */
        /**************************/
        /* First element */
        min_diff_q15 = i32::from(nlsf_q15[0]) - i32::from(ndelta_min_q15[0]);
        i_min = 0;
        /* Middle elements */
        i = 1;
        while i < l {
            diff_q15 = i32::from(nlsf_q15[i])
                - (i32::from(nlsf_q15[i - 1]) + i32::from(ndelta_min_q15[i]));
            if diff_q15 < min_diff_q15 {
                min_diff_q15 = diff_q15;
                i_min = i;
            }
            i += 1;
        }
        /* Last element */
        diff_q15 = ((1) << 15) - (i32::from(nlsf_q15[l - 1]) + i32::from(ndelta_min_q15[l]));
        if diff_q15 < min_diff_q15 {
            min_diff_q15 = diff_q15;
            i_min = l;
        }

        /***************************************************/
        /* Now check if the smallest distance non-negative */
        /***************************************************/
        if min_diff_q15 >= 0 {
            return;
        }
        if i_min == 0 {
            /* Move away from lower limit */
            nlsf_q15[0] = ndelta_min_q15[0];
        } else if i_min == l {
            /* Move away from higher limit */
            nlsf_q15[l - 1] = (((1) << 15) - i32::from(ndelta_min_q15[l])) as i16;
        } else {
            /* Find the lower extreme for the location of the current center frequency */
            min_center_q15 = 0;
            k = 0;
            while k < i_min {
                min_center_q15 += i32::from(ndelta_min_q15[k]);
                k += 1;
            }
            min_center_q15 += i32::from(ndelta_min_q15[i_min]) >> 1;

            /* Find the upper extreme for the location of the current center frequency */
            max_center_q15 = (1) << 15;
            k = l;
            while k > i_min {
                max_center_q15 -= i32::from(ndelta_min_q15[k]);
                k -= 1;
            }
            max_center_q15 -= i32::from(ndelta_min_q15[i_min]) >> 1;

            /* Move apart, sorted by value, keeping the same center frequency */
            let avg_q15 = ((i32::from(nlsf_q15[i_min - 1]) + i32::from(nlsf_q15[i_min])) >> 1)
                + ((i32::from(nlsf_q15[i_min - 1]) + i32::from(nlsf_q15[i_min])) & 1);
            center_freq_q15 = (if min_center_q15 > max_center_q15 {
                avg_q15.clamp(max_center_q15, min_center_q15)
            } else {
                avg_q15.clamp(min_center_q15, max_center_q15)
            }) as i16;
            nlsf_q15[i_min - 1] =
                (i32::from(center_freq_q15) - (i32::from(ndelta_min_q15[i_min]) >> 1)) as i16;
            nlsf_q15[i_min] =
                (i32::from(nlsf_q15[i_min - 1]) + i32::from(ndelta_min_q15[i_min])) as i16;
        }
        loops += 1;
    }

    /* Safe and simple fall back method, which is less ideal than the above */
    if loops == MAX_LOOPS {
        /* Insertion sort (fast for already almost sorted arrays):   */
        /* Best case:  O(n)   for an already sorted array            */
        /* Worst case: O(n^2) for an inversely sorted array          */
        silk_insertion_sort_increasing_all_values_int16(nlsf_q15);

        /* First nlsf should be no less than NDeltaMin[0] */
        nlsf_q15[0] = i32::from(nlsf_q15[0]).max(i32::from(ndelta_min_q15[0_usize])) as i16;

        /* Keep delta_min distance between the NLSFs */
        i = 1;
        while i < l {
            nlsf_q15[i] = i32::from(nlsf_q15[i]).max(
                (i32::from(nlsf_q15[i - 1]) + i32::from(ndelta_min_q15[i]))
                    .clamp(i32::from(i16::MIN), i32::from(i16::MAX)),
            ) as i16;
            i += 1;
        }

        /* Last nlsf should be no higher than 1 - NDeltaMin[L] */
        nlsf_q15[l - 1] =
            i32::from(nlsf_q15[l - 1]).min(((1) << 15) - i32::from(ndelta_min_q15[l])) as i16;

        /* Keep NDeltaMin distance between the NLSFs */

        for i in (0..=l - 2).rev() {
            nlsf_q15[i] = i32::from(nlsf_q15[i])
                .min(i32::from(nlsf_q15[i + 1]) - i32::from(ndelta_min_q15[i + 1]))
                as i16;
        }
    }
}

///
/// Laroia low complexity NLSF weights
///
/// R. Laroia, N. Phamdo and N. Farvardin, "Robust and Efficient Quantization of Speech LSP
/// Parameters Using Structured Vector Quantization", Proc. IEEE Int. Conf. Acoust., Speech,
/// Signal Processing, pp. 641-644, 1991.
/// Upstream C: silk/NLSF_VQ_weights_laroia.c:silk_NLSF_VQ_weights_laroia
fn silk_nlsf_vq_weights_laroia(p_nlsfw_q_out: &mut [i16], p_nlsf_q15: &[i16]) {
    let mut tmp1_int: i32;
    let mut tmp2_int: i32;

    debug_assert_eq!(p_nlsf_q15.len(), p_nlsfw_q_out.len());
    let d = p_nlsf_q15.len();

    debug_assert!(d > 0);
    debug_assert_eq!(d & 1, 0);

    // First value
    tmp1_int = i32::from(p_nlsf_q15[0]).max(1);
    tmp1_int = (1 << (15 + NLSF_W_Q)) / tmp1_int;
    tmp2_int = (i32::from(p_nlsf_q15[1]) - i32::from(p_nlsf_q15[0])).max(1);
    tmp2_int = (1 << (15 + NLSF_W_Q)) / tmp2_int;
    p_nlsfw_q_out[0] = (tmp1_int + tmp2_int).min(i32::from(i16::MAX)) as i16;

    // Main loop
    let mut k = 1;
    while k < d - 1 {
        tmp1_int = (i32::from(p_nlsf_q15[k + 1]) - i32::from(p_nlsf_q15[k])).max(1);
        tmp1_int = (1 << (15 + NLSF_W_Q)) / tmp1_int;
        p_nlsfw_q_out[k] = (tmp1_int + tmp2_int).min(i32::from(i16::MAX)) as i16;
        tmp2_int = (i32::from(p_nlsf_q15[k + 2]) - i32::from(p_nlsf_q15[k + 1])).max(1);
        tmp2_int = (1 << (15 + NLSF_W_Q)) / tmp2_int;
        p_nlsfw_q_out[k + 1] = (tmp1_int + tmp2_int).min(i32::from(i16::MAX)) as i16;
        k += 2;
    }

    // Last value
    tmp1_int = ((1 << 15) - i32::from(p_nlsf_q15[d - 1])).max(1);
    tmp1_int = (1 << (15 + NLSF_W_Q)) / tmp1_int;
    p_nlsfw_q_out[d - 1] = (tmp1_int + tmp2_int).min(i32::from(i16::MAX)) as i16;
}

// Interpolate two vectors
/// Upstream C: silk/interpolate.c:silk_interpolate
pub(crate) fn silk_interpolate(
    xi: &mut [i16],
    x0: &[i16],
    x1: &[i16],
    // interp. factor, weight on 2nd vector
    ifact_q2: i32,
) {
    debug_assert_eq!(xi.len(), x0.len());
    debug_assert_eq!(xi.len(), x1.len());

    debug_assert!((0..=4).contains(&ifact_q2));

    for ((xi, &x0), &x1) in xi.iter_mut().zip(x0.iter()).zip(x1.iter()) {
        let x0 = i32::from(x0);
        let x1 = i32::from(x1);
        *xi = (x0 + ((i32::from((x1 - x0) as i16) * i32::from(ifact_q2 as i16)) >> 2)) as i16;
    }
}

/// Upstream C: silk/sort.c:silk_insertion_sort_increasing
pub(crate) fn silk_insertion_sort_increasing(a: &mut [i32], idx: &mut [i32], l: i32, k: i32) {
    let mut value: i32;
    let mut _i: i32;
    let mut j: i32;
    debug_assert!(k > 0);
    debug_assert!(l > 0);
    debug_assert!(l >= k);
    _i = 0;
    while _i < k {
        idx[_i as usize] = _i;
        _i += 1;
    }
    _i = 1;
    while _i < k {
        value = a[_i as usize];
        j = _i - 1;
        while j >= 0 && value < a[j as usize] {
            a[(j + 1) as usize] = a[j as usize];
            idx[(j + 1) as usize] = idx[j as usize];
            j -= 1;
        }
        a[(j + 1) as usize] = value;
        idx[(j + 1) as usize] = _i;
        _i += 1;
    }
    _i = k;
    while _i < l {
        value = a[_i as usize];
        if value < a[(k - 1) as usize] {
            j = k - 2;
            while j >= 0 && value < a[j as usize] {
                a[(j + 1) as usize] = a[j as usize];
                idx[(j + 1) as usize] = idx[j as usize];
                j -= 1;
            }
            a[(j + 1) as usize] = value;
            idx[(j + 1) as usize] = _i;
        }
        _i += 1;
    }
}

/// Upstream C: silk/sort.c:silk_insertion_sort_increasing_all_values_int16
fn silk_insertion_sort_increasing_all_values_int16(a: &mut [i16]) {
    for _i in 1..a.len() {
        let mut j = _i;
        while j > 0 && a[j] < a[j - 1] {
            a.swap(j, j - 1);
            j -= 1;
        }
    }
}
