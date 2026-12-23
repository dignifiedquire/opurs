//! Conversion from LPC to LSF coefficients.
//!
//! Upstream c: `silk/A2NLSF.c`

use crate::silk::{
    bwexpander_32::silk_bwexpander_32,
    define::LSF_COS_TAB_SZ_FIX,
    macros::silk_smulww,
    sigproc_fix::{SILK_MAX_ORDER_LPC, silk_min_32},
    table_lsf_cos::SILK_LSFCOSTAB_FIX_Q12,
    typedefs::SILK_INT16_MAX,
};

pub(crate) const BIN_DIV_STEPS_A2NLSF_FIX: i32 = 3;
pub(crate) const MAX_ITERATIONS_A2NLSF_FIX: i32 = 16;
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
/// Upstream c: silk/A2NLSF.c:silk_A2NLSF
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
                silk_min_32(((k as u32) << 8) as i32 + ffrac, SILK_INT16_MAX) as i16;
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
