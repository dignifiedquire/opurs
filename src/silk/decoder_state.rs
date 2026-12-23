//! Decoder state of a single channel.
//!
//! Upstream C: `silk/init_decoder.c`
//! Upstream C: `silk/decoder_set_fs.c`
//! Upstream C: `silk/decode_frame.c`
//! Upstream C: `silk/decode_parameters.c`
//! Upstream C: `silk/decode_core.c`

#[cfg(feature = "osce")]
use crate::celt::entcode::ec_tell;
#[cfg(feature = "osce")]
use crate::dnn::osce::OSCE_DEFAULT_METHOD;
#[cfg(feature = "osce")]
use crate::dnn::osce::OsceBweState;
#[cfg(feature = "osce")]
use crate::dnn::osce::OsceModel;
#[cfg(feature = "osce")]
use crate::dnn::osce::OsceState;
#[cfg(feature = "deep-plc")]
use crate::dnn::plc::PlcState;
use crate::{
    arch::{Arch, opus_select_arch},
    celt::entdec::EcDec,
    silk::{
        cng::{silk_CNG_struct, silk_cng, silk_cng_reset},
        constants::{
            BWE_AFTER_LOSS_Q16, CODE_CONDITIONALLY, LTP_ORDER, MAX_FRAME_LENGTH, MAX_LPC_ORDER,
            MAX_NB_SUBFR, MAX_SUB_FRAME_LENGTH, MIN_LPC_ORDER, QUANT_LEVEL_ADJUST_Q10,
            SHELL_CODEC_FRAME_LENGTH, TYPE_NO_VOICE_ACTIVITY, TYPE_VOICED,
        },
        decoder::{FLAG_DECODE_LBRR, FLAG_DECODE_NORMAL},
        fixed_point::{
            SILK_FIX_CONST, silk_div32_varq, silk_inverse32_varq, silk_lshift_sat32, silk_rand,
            silk_rshift_round, silk_sat16, silk_smlawb, silk_smulwb, silk_smulww,
        },
        gains::silk_gains_dequant,
        indices::{
            SILK_LTPSCALES_TABLE_Q14, SILK_QUANTIZATION_OFFSETS_Q10, SILK_UNIFORM4_ICDF,
            SILK_UNIFORM6_ICDF, SILK_UNIFORM8_ICDF, SideInfoIndices, silk_decode_indices,
        },
        lpc::{silk_bwexpander, silk_lpc_analysis_filter},
        ltp::SILK_LTP_VQ_PTRS_Q7,
        nlsf::silk_nlsf2a,
        nlsf_codebook::{silk_NLSF_CB_struct, silk_nlsf_decode},
        nlsf_tables::{SILK_NLSF_CB_NB_MB, SILK_NLSF_CB_WB},
        pitch_lags::{
            SILK_PITCH_CONTOUR_10_MS_ICDF, SILK_PITCH_CONTOUR_10_MS_NB_ICDF,
            SILK_PITCH_CONTOUR_ICDF, SILK_PITCH_CONTOUR_NB_ICDF, silk_decode_pitch,
        },
        plc::{silk_PLC_struct, silk_plc, silk_plc_glue_frames, silk_plc_reset},
        pulses::silk_decode_pulses,
        resampler::{ResamplerState, silk_resampler_init},
    },
};

/// Upstream C: silk/structs.h:silk_decoder_state
#[derive(Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct silk_decoder_state {
    pub prev_gain_q16: i32,
    #[debug(skip)]
    pub exc_q14: [i32; MAX_FRAME_LENGTH],
    #[debug(skip)]
    pub s_lpc_q14_buf: [i32; MAX_LPC_ORDER],
    #[debug(skip)]
    pub out_buf: [i16; 480],
    pub lag_prev: i32,
    pub last_gain_index: i8,
    pub fs_k_hz: i32,
    pub fs_api_hz: i32,
    pub nb_subfr: usize,
    pub frame_length: usize,
    pub subfr_length: usize,
    pub ltp_mem_length: usize,
    pub lpc_order: usize,
    #[debug(skip)]
    pub prev_nlsf_q15: [i16; MAX_LPC_ORDER],
    pub first_frame_after_reset: i32,
    #[debug(skip)]
    pub pitch_lag_low_bits_i_cdf: &'static [u8],
    #[debug(skip)]
    pub pitch_contour_i_cdf: &'static [u8],
    pub n_frames_decoded: i32,
    pub n_frames_per_packet: i32,
    pub ec_prev_signal_type: i32,
    pub ec_prev_lag_index: i16,
    pub vad_flags: [i32; 3],
    pub lbrr_flag: i32,
    pub lbrr_flags: [i32; 3],
    pub resampler_state: ResamplerState,
    pub ps_nlsf_cb: &'static silk_NLSF_CB_struct,
    pub indices: SideInfoIndices,
    pub s_cng: silk_CNG_struct,
    pub loss_cnt: i32,
    pub prev_signal_type: i32,
    pub arch: Arch,
    pub s_plc: silk_PLC_struct,
    // The OSCE states are boxed to keep the decoder small enough to build on the stack.
    #[cfg(feature = "osce")]
    pub osce: Box<OsceState>,
    #[cfg(feature = "osce")]
    #[debug(skip)]
    pub osce_bwe: Box<OsceBweState>,
}

/// Upstream C: silk/structs.h:silk_decoder_control
#[derive(Copy, Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct silk_decoder_control {
    pub pitch_l: [i32; MAX_NB_SUBFR],
    pub gains_q16: [i32; MAX_NB_SUBFR],
    #[debug(skip)]
    pub pred_coef_q12: [[i16; MAX_LPC_ORDER]; 2],
    #[debug(skip)]
    pub ltpcoef_q14: [i16; LTP_ORDER * MAX_NB_SUBFR],
    pub ltp_scale_q14: i32,
}

/// Reset decoder state, preserving model data (OSCE, etc.).
///
/// Upstream C: silk/init_decoder.c:silk_reset_decoder
pub(crate) fn silk_reset_decoder(dec: &mut silk_decoder_state) {
    // Clear everything from prev_gain_q16 onward (SILK_DECODER_STATE_RESET_START)
    dec.prev_gain_q16 = 65536;
    dec.exc_q14 = [0; 320];
    dec.s_lpc_q14_buf = [0; 16];
    dec.out_buf = [0; 480];
    dec.lag_prev = 0;
    dec.last_gain_index = 0;
    dec.fs_k_hz = 0;
    dec.fs_api_hz = 0;
    dec.nb_subfr = 0;
    dec.frame_length = 0;
    dec.subfr_length = 0;
    dec.ltp_mem_length = 0;
    dec.lpc_order = 0;
    dec.prev_nlsf_q15 = [0; 16];
    dec.first_frame_after_reset = 1;
    dec.pitch_lag_low_bits_i_cdf = &[];
    dec.pitch_contour_i_cdf = &[];
    dec.n_frames_decoded = 0;
    dec.n_frames_per_packet = 0;
    dec.ec_prev_signal_type = 0;
    dec.ec_prev_lag_index = 0;
    dec.vad_flags = [0; 3];
    dec.lbrr_flag = 0;
    dec.lbrr_flags = [0; 3];
    dec.resampler_state = ResamplerState::default();
    dec.ps_nlsf_cb = &SILK_NLSF_CB_WB;
    dec.indices = SideInfoIndices::default();
    dec.s_cng = silk_CNG_struct::default();
    dec.loss_cnt = 0;
    dec.prev_signal_type = 0;
    dec.arch = opus_select_arch();
    dec.s_plc = silk_PLC_struct::default();
    #[cfg(feature = "osce")]
    {
        dec.osce.reset(OSCE_DEFAULT_METHOD);
    }

    silk_cng_reset(dec);
    silk_plc_reset(dec);
}

fn zeroed_decoder_state() -> silk_decoder_state {
    silk_decoder_state {
        prev_gain_q16: 0,
        exc_q14: [0; 320],
        s_lpc_q14_buf: [0; 16],
        out_buf: [0; 480],
        lag_prev: 0,
        last_gain_index: 0,
        fs_k_hz: 0,
        fs_api_hz: 0,
        nb_subfr: 0,
        frame_length: 0,
        subfr_length: 0,
        ltp_mem_length: 0,
        lpc_order: 0,
        prev_nlsf_q15: [0; 16],
        first_frame_after_reset: 0,
        pitch_lag_low_bits_i_cdf: &[],
        pitch_contour_i_cdf: &[],
        n_frames_decoded: 0,
        n_frames_per_packet: 0,
        ec_prev_signal_type: 0,
        ec_prev_lag_index: 0,
        vad_flags: [0; 3],
        lbrr_flag: 0,
        lbrr_flags: [0; 3],
        resampler_state: ResamplerState::default(),
        ps_nlsf_cb: &SILK_NLSF_CB_WB,
        indices: SideInfoIndices::default(),
        s_cng: silk_CNG_struct::default(),
        loss_cnt: 0,
        prev_signal_type: 0,
        arch: Arch::Scalar,
        s_plc: silk_PLC_struct::default(),
        #[cfg(feature = "osce")]
        osce: Box::default(),
        #[cfg(feature = "osce")]
        osce_bwe: Box::default(),
    }
}

/// Initialize a decoder state in place.
///
/// Upstream C: silk/init_decoder.c:silk_init_decoder
pub(crate) fn silk_init_decoder(dec: &mut silk_decoder_state) {
    // The reset sets every other field, so clearing the OSCE states in place zeroes the whole state.
    #[cfg(feature = "osce")]
    {
        *dec.osce = OsceState::ZERO;
        *dec.osce_bwe = OsceBweState::ZERO;
    }
    silk_reset_decoder(dec);
}

/// Rust convenience constructor mirroring upstream init sequence.
#[must_use]
pub(crate) fn silk_decoder_state_new() -> silk_decoder_state {
    let mut dec = zeroed_decoder_state();
    silk_init_decoder(&mut dec);
    dec
}

/// Upstream C: silk/decoder_set_fs.c:silk_decoder_set_fs
pub(crate) fn silk_decoder_set_fs(
    ps_dec: &mut silk_decoder_state,
    fs_k_hz: i32,
    fs_api_hz: i32,
) -> i32 {
    let mut ret: i32 = 0;

    debug_assert!(fs_k_hz == 8 || fs_k_hz == 12 || fs_k_hz == 16);
    debug_assert!(ps_dec.nb_subfr == 4 || ps_dec.nb_subfr == 4 / 2);
    ps_dec.subfr_length = 5 * fs_k_hz as usize;
    let frame_length: i32 =
        i32::from(ps_dec.nb_subfr as i16) * i32::from(ps_dec.subfr_length as i16);
    if ps_dec.fs_k_hz != fs_k_hz || ps_dec.fs_api_hz != fs_api_hz {
        ret += silk_resampler_init(
            &mut ps_dec.resampler_state,
            i32::from(fs_k_hz as i16) * 1000,
            fs_api_hz,
            0,
        );
        ps_dec.fs_api_hz = fs_api_hz;
    }
    if ps_dec.fs_k_hz != fs_k_hz || frame_length != ps_dec.frame_length as i32 {
        if fs_k_hz == 8 {
            if ps_dec.nb_subfr == MAX_NB_SUBFR {
                ps_dec.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_NB_ICDF;
            } else {
                ps_dec.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_10_MS_NB_ICDF;
            }
        } else if ps_dec.nb_subfr == MAX_NB_SUBFR {
            ps_dec.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_ICDF;
        } else {
            ps_dec.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_10_MS_ICDF;
        }
        if ps_dec.fs_k_hz != fs_k_hz {
            ps_dec.ltp_mem_length = 20 * fs_k_hz as i16 as usize;
            if fs_k_hz == 8 || fs_k_hz == 12 {
                ps_dec.lpc_order = MIN_LPC_ORDER;
                ps_dec.ps_nlsf_cb = &SILK_NLSF_CB_NB_MB;
            } else {
                ps_dec.lpc_order = MAX_LPC_ORDER;
                ps_dec.ps_nlsf_cb = &SILK_NLSF_CB_WB;
            }
            if fs_k_hz == 16 {
                ps_dec.pitch_lag_low_bits_i_cdf = &SILK_UNIFORM8_ICDF;
            } else if fs_k_hz == 12 {
                ps_dec.pitch_lag_low_bits_i_cdf = &SILK_UNIFORM6_ICDF;
            } else if fs_k_hz == 8 {
                ps_dec.pitch_lag_low_bits_i_cdf = &SILK_UNIFORM4_ICDF;
            } else {
                debug_assert!(false, "libopus: assert(0) called");
            }
            ps_dec.first_frame_after_reset = 1;
            ps_dec.lag_prev = 100;
            ps_dec.last_gain_index = 10;
            ps_dec.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
            ps_dec.out_buf.fill(0);
            ps_dec.s_lpc_q14_buf.fill(0);
        }
        ps_dec.fs_k_hz = fs_k_hz;
        ps_dec.frame_length = frame_length as usize;
    }
    debug_assert!(ps_dec.frame_length > 0 && ps_dec.frame_length <= 5 * 4 * 16);

    ret
}

/// Decodes a SILK frame to `p_out`, and returns the number of samples written.
/// Upstream C: silk/decode_frame.c:silk_decode_frame
#[inline]
pub(crate) fn silk_decode_frame(
    ps_dec: &mut silk_decoder_state,
    ps_range_dec: &mut EcDec<'_>,
    p_out: &mut [i16],
    lost_flag: i32,
    cond_coding: i32,
    #[cfg(feature = "deep-plc")] lpcnet: Option<&mut PlcState>,
    #[cfg(feature = "osce")] osce_model: &OsceModel,
    #[cfg(feature = "osce")] osce_scratch: &mut [f32],
    arch: Arch,
) -> i32 {
    let l = ps_dec.frame_length as i32;
    let mut ps_dec_ctrl = silk_decoder_control {
        pitch_l: [0; 4],
        gains_q16: [0; 4],
        pred_coef_q12: [[0; 16]; 2],
        ltpcoef_q14: [0; 20],
        ltp_scale_q14: 0,
    };
    debug_assert!(l > 0 && l <= 5 * 4 * 16);
    debug_assert!(p_out.len() >= l as usize);
    let p_out_slice = &mut p_out[..l as usize];
    if lost_flag == FLAG_DECODE_NORMAL
        || lost_flag == FLAG_DECODE_LBRR && ps_dec.lbrr_flags[ps_dec.n_frames_decoded as usize] == 1
    {
        #[cfg(feature = "osce")]
        let ec_start = ec_tell(ps_range_dec);

        // add room for padding samples so that the samples are a multiple of 16
        // these samples are not _really_ part of the frame
        let padded_frame_length = (l as usize).next_multiple_of(SHELL_CODEC_FRAME_LENGTH);
        let mut pulses = [0i16; MAX_FRAME_LENGTH];
        silk_decode_indices(
            ps_dec,
            ps_range_dec,
            ps_dec.n_frames_decoded,
            lost_flag,
            cond_coding,
        );
        silk_decode_pulses(
            ps_range_dec,
            &mut pulses[..padded_frame_length],
            i32::from(ps_dec.indices.signal_type),
            i32::from(ps_dec.indices.quant_offset_type),
        );
        silk_decode_parameters(ps_dec, &mut ps_dec_ctrl, cond_coding);
        silk_decode_core(
            ps_dec,
            &mut ps_dec_ctrl,
            &mut p_out_slice[..ps_dec.frame_length],
            &pulses[..ps_dec.frame_length],
        );

        // Update output buffer
        debug_assert!(ps_dec.ltp_mem_length >= ps_dec.frame_length);
        let mv_len = ps_dec.ltp_mem_length - ps_dec.frame_length;
        ps_dec
            .out_buf
            .copy_within(ps_dec.frame_length..ps_dec.ltp_mem_length, 0);
        ps_dec.out_buf[mv_len..mv_len + ps_dec.frame_length]
            .copy_from_slice(&p_out_slice[..ps_dec.frame_length]);

        // Run OSCE enhancement
        #[cfg(feature = "osce")]
        {
            let num_bits = ec_tell(ps_range_dec) - ec_start;
            osce_model.enhance_frame(
                ps_dec,
                &ps_dec_ctrl,
                p_out_slice,
                num_bits,
                osce_scratch,
                arch,
            );
        }

        silk_plc(
            ps_dec,
            &mut ps_dec_ctrl,
            p_out_slice,
            0,
            #[cfg(feature = "deep-plc")]
            lpcnet,
            arch,
        );
        ps_dec.loss_cnt = 0;
        ps_dec.prev_signal_type = i32::from(ps_dec.indices.signal_type);
        debug_assert!(ps_dec.prev_signal_type >= 0 && ps_dec.prev_signal_type <= 2);
        ps_dec.first_frame_after_reset = 0;
    } else {
        ps_dec.indices.signal_type = ps_dec.prev_signal_type as i8;
        silk_plc(
            ps_dec,
            &mut ps_dec_ctrl,
            p_out_slice,
            1,
            #[cfg(feature = "deep-plc")]
            lpcnet,
            arch,
        );

        // Reset OSCE on loss
        #[cfg(feature = "osce")]
        {
            let method = ps_dec.osce.method;
            ps_dec.osce.reset(method);
        }

        // Update output buffer
        debug_assert!(ps_dec.ltp_mem_length >= ps_dec.frame_length);
        let mv_len = ps_dec.ltp_mem_length - ps_dec.frame_length;
        ps_dec
            .out_buf
            .copy_within(ps_dec.frame_length..ps_dec.ltp_mem_length, 0);
        ps_dec.out_buf[mv_len..mv_len + ps_dec.frame_length]
            .copy_from_slice(&p_out_slice[..ps_dec.frame_length]);
    }
    silk_cng(ps_dec, &mut ps_dec_ctrl, p_out_slice);
    silk_plc_glue_frames(ps_dec, p_out_slice, l);
    ps_dec.lag_prev = ps_dec_ctrl.pitch_l[ps_dec.nb_subfr - 1];
    l
}

///
/// Decode parameters from payload
///
/// ```text
/// ps_dec        I/O   State
/// ps_dec_ctrl    I/O   Decoder control
/// cond_coding   I     The type of conditional coding to use
/// ```
/// Upstream C: silk/decode_parameters.c:silk_decode_parameters
#[inline]
fn silk_decode_parameters(
    ps_dec: &mut silk_decoder_state,
    ps_dec_ctrl: &mut silk_decoder_control,
    cond_coding: i32,
) {
    let [pred_coef_q12_0, pred_coef_q12_1] = &mut ps_dec_ctrl.pred_coef_q12;
    let pred_coef_q12_0 = &mut pred_coef_q12_0[..ps_dec.lpc_order];
    let pred_coef_q12_1 = &mut pred_coef_q12_1[..ps_dec.lpc_order];

    let gains_q16 = &mut ps_dec_ctrl.gains_q16[..ps_dec.nb_subfr];
    let gains_indices = &ps_dec.indices.gains_indices[..ps_dec.nb_subfr];

    let nlsfindices = &ps_dec.indices.nlsfindices[..ps_dec.ps_nlsf_cb.order as usize + 1];

    let prev_nlsf_q15 = &mut ps_dec.prev_nlsf_q15[..ps_dec.lpc_order];

    let pitch_l = &mut ps_dec_ctrl.pitch_l[..ps_dec.nb_subfr];

    let ltpcoef_q14 = &mut ps_dec_ctrl.ltpcoef_q14[..ps_dec.nb_subfr * LTP_ORDER];

    /* Dequant Gains */
    silk_gains_dequant(
        gains_q16,
        gains_indices,
        &mut ps_dec.last_gain_index,
        cond_coding == CODE_CONDITIONALLY,
    );

    /****************/
    /* Decode NLSFs */
    /****************/
    let mut p_nlsf_q15: [i16; 16] = [0; 16];
    let p_nlsf_q15 = &mut p_nlsf_q15[..ps_dec.lpc_order];
    silk_nlsf_decode(p_nlsf_q15, nlsfindices, ps_dec.ps_nlsf_cb);

    /* Convert NLSF parameters to AR prediction filter coefficients */
    silk_nlsf2a(pred_coef_q12_1, p_nlsf_q15, ps_dec.arch);

    /* If just reset, e.g., because internal fs changed, do not allow interpolation */
    /* improves the case of packet loss in the first frame after a switch           */
    if ps_dec.first_frame_after_reset == 1 {
        ps_dec.indices.nlsfinterp_coef_q2 = 4;
    }
    if i32::from(ps_dec.indices.nlsfinterp_coef_q2) < 4 {
        /* Calculation of the interpolated NLSF0 vector from the interpolation factor, */
        /* the previous NLSF1, and the current NLSF1                                   */
        let mut p_nlsf0_q15: [i16; 16] = [0; 16];
        let p_nlsf0_q15 = &mut p_nlsf0_q15[..ps_dec.lpc_order];

        for _i in 0..ps_dec.lpc_order {
            p_nlsf0_q15[_i] = (i32::from(prev_nlsf_q15[_i])
                + ((i32::from(ps_dec.indices.nlsfinterp_coef_q2)
                    * (i32::from(p_nlsf_q15[_i]) - i32::from(prev_nlsf_q15[_i])))
                    >> 2)) as i16;
        }

        /* Convert NLSF parameters to AR prediction filter coefficients */
        silk_nlsf2a(pred_coef_q12_0, p_nlsf0_q15, ps_dec.arch);
    } else {
        /* Copy LPC coefficients for first half from second half */
        pred_coef_q12_0.copy_from_slice(pred_coef_q12_1);
    }

    prev_nlsf_q15[..ps_dec.lpc_order].copy_from_slice(&p_nlsf_q15[..ps_dec.lpc_order]);

    /* After a packet loss do BWE of LPC coefs */
    if ps_dec.loss_cnt != 0 {
        silk_bwexpander(pred_coef_q12_0, BWE_AFTER_LOSS_Q16);
        silk_bwexpander(pred_coef_q12_1, BWE_AFTER_LOSS_Q16);
    }

    if i32::from(ps_dec.indices.signal_type) == TYPE_VOICED {
        /*********************/
        /* Decode pitch lags */
        /*********************/

        /* Decode pitch values */
        silk_decode_pitch(
            ps_dec.indices.lag_index,
            ps_dec.indices.contour_index,
            pitch_l,
            ps_dec.fs_k_hz,
        );

        /* Decode Codebook Index */
        let cbk_ptr_q7 = SILK_LTP_VQ_PTRS_Q7[ps_dec.indices.perindex as usize];

        for k in 0..ps_dec.nb_subfr {
            let ix = ps_dec.indices.ltpindex[k] as usize;
            for _i in 0..LTP_ORDER {
                // ugh, I tried making it into a 2D array, but stuff broke
                // no idea why
                // ltpcoef_q14[k * LTP_ORDER as usize + _i] = (cbk_ptr_q7[ix][_i] as i16) << 7;
                ltpcoef_q14[k * LTP_ORDER + _i] = i16::from(cbk_ptr_q7[ix][_i]) << 7;
            }
        }

        /**********************/
        /* Decode LTP scaling */
        /**********************/
        let ix = ps_dec.indices.ltp_scale_index as usize;
        ps_dec_ctrl.ltp_scale_q14 = i32::from(SILK_LTPSCALES_TABLE_Q14[ix]);
    } else {
        pitch_l.fill(0);
        ltpcoef_q14.fill(0);

        ps_dec.indices.perindex = 0;
        ps_dec_ctrl.ltp_scale_q14 = 0;
    };
}

/// Filters the residual of a subframe with the LPC synthesis filter, and scales it to speech.
///
/// `s_lpc_q14` starts with the last `MAX_LPC_ORDER` samples and receives the new ones after them.
#[inline]
fn synthesize_speech<const ORDER: usize>(
    s_lpc_q14: &mut [i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER],
    res_q14: &[i32],
    a_q12: &[i16],
    gain_q10: i32,
    xq: &mut [i16],
) {
    let mut a_q12_oldest_first = [0i16; ORDER];
    a_q12_oldest_first.copy_from_slice(a_q12);
    a_q12_oldest_first.reverse();
    let (a_q12_older, a_q12_newest) = a_q12_oldest_first.split_at(ORDER - 1);

    let s_lpc_q14 = &mut s_lpc_q14[MAX_LPC_ORDER - ORDER..];
    let mut newest_q14 = s_lpc_q14[ORDER - 1];
    for (i, (&res_q14, xq)) in res_q14.iter().zip(xq).enumerate() {
        let window = &mut s_lpc_q14[i..][..ORDER + 1];
        // Avoids introducing a bias because the products always round to -inf.
        // The newest sample has just been computed, so its product must come last. A single sum of
        // either width lets the compiler add it first, and every sample waits for the whole sum.
        let mut older_q10 = ORDER as i64 / 2;
        for (&s_q14, &a_q12) in window.iter().zip(a_q12_older) {
            older_q10 += (i64::from(s_q14) * i64::from(a_q12)) >> 16;
        }
        let newest_q10 = silk_smulwb(newest_q14, i32::from(a_q12_newest[0]));
        let lpc_pred_q10 = (older_q10 as i32).wrapping_add(newest_q10);

        /* Add prediction to LPC excitation */
        newest_q14 = res_q14.saturating_add(silk_lshift_sat32(lpc_pred_q10, 4));
        window[ORDER] = newest_q14;

        /* Scale with gain */
        *xq = silk_sat16(silk_rshift_round(silk_smulww(newest_q14, gain_q10), 8)) as i16;
    }
}

///
/// Core decoder. Performs inverse NSQ operation LTP + LPC
///
/// ```text
/// ps_dec                        I/O   Decoder state
/// ps_dec_ctrl                    I     Decoder control
/// xq[]                         O     Decoded speech
/// pulses[ MAX_FRAME_LENGTH ]   I     Pulse signal
/// arch                         I     Run-time architecture
/// ```
/// Upstream C: silk/decode_core.c:silk_decode_core
#[inline]
fn silk_decode_core(
    ps_dec: &mut silk_decoder_state,
    ps_dec_ctrl: &mut silk_decoder_control,
    xq: &mut [i16],
    pulses: &[i16],
) {
    // Only voiced subframes use the long-term prediction buffers, including the first two after a
    // loss in voiced speech.
    let is_voiced = i32::from(ps_dec.indices.signal_type) == TYPE_VOICED
        || ps_dec.loss_cnt != 0 && ps_dec.prev_signal_type == TYPE_VOICED;
    // Max sizes: ltp_mem_length=320, frame_length=320, subfr_length=80
    let mut ltp_buffers;
    let (s_ltp, s_ltp_q15): (&mut [i16], &mut [i32]) = if is_voiced {
        ltp_buffers = ([0i16; MAX_FRAME_LENGTH], [0i32; 2 * MAX_FRAME_LENGTH]);
        (&mut ltp_buffers.0, &mut ltp_buffers.1)
    } else {
        (&mut [], &mut [])
    };
    let mut res_q14 = [0i32; MAX_SUB_FRAME_LENGTH];
    let mut s_lpc_q14 = [0i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER];

    let offset_q10 = i32::from(
        SILK_QUANTIZATION_OFFSETS_Q10[(i32::from(ps_dec.indices.signal_type) >> 1) as usize]
            [ps_dec.indices.quant_offset_type as usize],
    );

    let nlsf_interpolation_flag = if i32::from(ps_dec.indices.nlsfinterp_coef_q2) < (1) << 2 {
        1
    } else {
        0
    };

    /* Decode excitation */
    let mut rand_seed = i32::from(ps_dec.indices.seed);
    let mut _i = 0;
    while _i < ps_dec.frame_length {
        rand_seed = silk_rand(rand_seed);
        ps_dec.exc_q14[_i] = i32::from(pulses[_i]) << 14;
        if ps_dec.exc_q14[_i] > 0 {
            ps_dec.exc_q14[_i] -= QUANT_LEVEL_ADJUST_Q10 << 4;
        } else if ps_dec.exc_q14[_i] < 0 {
            ps_dec.exc_q14[_i] += QUANT_LEVEL_ADJUST_Q10 << 4;
        }
        ps_dec.exc_q14[_i] += offset_q10 << 4;
        if rand_seed < 0 {
            ps_dec.exc_q14[_i] = -ps_dec.exc_q14[_i];
        }
        rand_seed = rand_seed.wrapping_add(i32::from(pulses[_i]));
        _i += 1;
    }

    /* Copy LPC state */
    s_lpc_q14[..MAX_LPC_ORDER].copy_from_slice(&ps_dec.s_lpc_q14_buf);

    let mut pexc_q14 = ps_dec.exc_q14.as_mut_slice();
    // let mut pxq = xq;
    let mut s_ltp_buf_idx = ps_dec.ltp_mem_length;
    /* Loop over subframes */
    let mut k = 0;
    while k < ps_dec.nb_subfr {
        let mut pres_q14 = res_q14.as_mut_slice();
        let a_q12 = &ps_dec_ctrl.pred_coef_q12[k >> 1][..ps_dec.lpc_order];

        let b_q14 = &mut ps_dec_ctrl.ltpcoef_q14[k * LTP_ORDER..];
        let mut signal_type = i32::from(ps_dec.indices.signal_type);

        let gain_q10 = ps_dec_ctrl.gains_q16[k] >> 6;
        let mut inv_gain_q31 = silk_inverse32_varq(ps_dec_ctrl.gains_q16[k], 47);

        /* Calculate gain adjustment factor */
        let gain_adj_q16 = if ps_dec_ctrl.gains_q16[k] != ps_dec.prev_gain_q16 {
            let gain_adj_q16 = silk_div32_varq(ps_dec.prev_gain_q16, ps_dec_ctrl.gains_q16[k], 16);

            /* Scale short term state */
            for val in s_lpc_q14[..MAX_LPC_ORDER].iter_mut() {
                *val = silk_smulww(gain_adj_q16, *val);
            }

            gain_adj_q16
        } else {
            1 << 16
        };

        /* Save inv_gain */
        debug_assert!(inv_gain_q31 != 0);
        ps_dec.prev_gain_q16 = ps_dec_ctrl.gains_q16[k];

        /* Avoid abrupt transition from voiced PLC to unvoiced normal decoding */
        if ps_dec.loss_cnt != 0
            && ps_dec.prev_signal_type == TYPE_VOICED
            && i32::from(ps_dec.indices.signal_type) != TYPE_VOICED
            && k < MAX_NB_SUBFR / 2
        {
            b_q14[..LTP_ORDER].fill(0);
            b_q14[LTP_ORDER / 2] = SILK_FIX_CONST!(0.25, 14) as i16;

            signal_type = TYPE_VOICED;
            ps_dec_ctrl.pitch_l[k] = ps_dec.lag_prev;
        }

        let mut lag = 0;
        if signal_type == TYPE_VOICED {
            /* Voiced */
            lag = ps_dec_ctrl.pitch_l[k] as usize;

            /* Re-whitening */
            if k == 0 || k == 2 && nlsf_interpolation_flag != 0 {
                /* Rewhiten with new a coefs */
                let start_idx = ps_dec.ltp_mem_length - lag - ps_dec.lpc_order - LTP_ORDER / 2;
                debug_assert!(start_idx > 0);

                if k == 2 {
                    ps_dec.out_buf[ps_dec.ltp_mem_length..][..2 * ps_dec.subfr_length]
                        .copy_from_slice(&xq[..2 * ps_dec.subfr_length]);
                }

                silk_lpc_analysis_filter(
                    &mut s_ltp[start_idx..ps_dec.ltp_mem_length],
                    &ps_dec.out_buf[start_idx + k * ps_dec.subfr_length..]
                        [..(ps_dec.ltp_mem_length - start_idx)],
                    a_q12,
                );

                /* After rewhitening the LTP state is unscaled */
                if k == 0 {
                    /* Do LTP downscaling to reduce inter-packet dependency */
                    inv_gain_q31 = silk_smulwb(inv_gain_q31, ps_dec_ctrl.ltp_scale_q14) << 2;
                }
                let mut _i = 0;
                while _i < lag + LTP_ORDER / 2 {
                    s_ltp_q15[s_ltp_buf_idx - _i - 1] = silk_smulwb(
                        inv_gain_q31,
                        i32::from(s_ltp[ps_dec.ltp_mem_length - _i - 1]),
                    );
                    _i += 1;
                }
                /* Update LTP state when Gain changes */
            } else if gain_adj_q16 != (1) << 16 {
                let mut _i = 0;
                while _i < lag + LTP_ORDER / 2 {
                    s_ltp_q15[s_ltp_buf_idx - _i - 1] =
                        silk_smulww(gain_adj_q16, s_ltp_q15[s_ltp_buf_idx - _i - 1]);
                    _i += 1;
                }
            }
        }

        /* Long-term prediction */
        if signal_type == TYPE_VOICED {
            let mut b_q14_oldest_first = [0i16; LTP_ORDER];
            b_q14_oldest_first.copy_from_slice(&b_q14[..LTP_ORDER]);
            b_q14_oldest_first.reverse();

            for (pres_q14, &exc_q14) in pres_q14.iter_mut().zip(&pexc_q14[..ps_dec.subfr_length]) {
                let window = &s_ltp_q15[s_ltp_buf_idx - lag - LTP_ORDER / 2..][..LTP_ORDER];
                /* Avoids introducing a bias because silk_smlawb() always rounds to -inf */
                let mut ltp_pred_q13 = 2;
                for (&s_q15, &b_q14) in window.iter().zip(&b_q14_oldest_first) {
                    ltp_pred_q13 = silk_smlawb(ltp_pred_q13, s_q15, i32::from(b_q14));
                }

                /* Generate LPC excitation */
                *pres_q14 = exc_q14 + (ltp_pred_q13 << 1);

                /* Update states */
                s_ltp_q15[s_ltp_buf_idx] = *pres_q14 << 1;
                s_ltp_buf_idx += 1;
            }
        } else {
            pres_q14 = pexc_q14;
        }

        debug_assert!(ps_dec.lpc_order == 10 || ps_dec.lpc_order == 16);
        let synthesize = match ps_dec.lpc_order {
            10 => synthesize_speech::<10>,
            _ => synthesize_speech::<16>,
        };
        synthesize(
            &mut s_lpc_q14,
            &pres_q14[..ps_dec.subfr_length],
            a_q12,
            gain_q10,
            &mut xq[k * ps_dec.subfr_length..][..ps_dec.subfr_length],
        );

        /* Update LPC filter state */
        s_lpc_q14.copy_within(ps_dec.subfr_length..ps_dec.subfr_length + MAX_LPC_ORDER, 0);
        pexc_q14 = &mut pexc_q14[ps_dec.subfr_length..];
        // pxq = &mut pxq[ps_dec.subfr_length..];
        k += 1;
    }

    /* Save LPC state */
    ps_dec
        .s_lpc_q14_buf
        .copy_from_slice(&s_lpc_q14[..MAX_LPC_ORDER]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silk_reset_decoder_returns_success_and_sets_defaults() {
        let mut dec = zeroed_decoder_state();
        dec.prev_gain_q16 = 123;
        dec.first_frame_after_reset = 0;
        silk_reset_decoder(&mut dec);
        assert_eq!(dec.prev_gain_q16, 65536);
        assert_eq!(dec.first_frame_after_reset, 1);
    }

    #[test]
    fn silk_init_decoder_in_place_returns_success() {
        let mut dec = zeroed_decoder_state();
        dec.n_frames_decoded = 7;
        dec.prev_signal_type = 2;
        silk_init_decoder(&mut dec);
        assert_eq!(dec.n_frames_decoded, 0);
        assert_eq!(dec.prev_signal_type, 0);
        assert_eq!(dec.prev_gain_q16, 65536);
        assert_eq!(dec.first_frame_after_reset, 1);
    }
}
