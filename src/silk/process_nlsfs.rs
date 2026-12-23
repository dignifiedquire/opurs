//! NLSF processing and interpolation.
//!
//! Upstream C: `silk/process_NLSFs.c`

use crate::silk::{
    interpolate::silk_interpolate, nlsf_encode::silk_nlsf_encode,
    nlsf_vq_weights_laroia::silk_nlsf_vq_weights_laroia, nlsf2a::silk_nlsf2a,
    structs::silk_encoder_state,
};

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
