//! Encoder state of a single channel in floating point.
//!
//! Upstream C: `silk/float/encode_frame_FLP.c`

use crate::{
    celt::range_coder::{RangeCoder, RangeCoderSnapshot, ec_tell},
    silk::{
        constants::{
            CODE_CONDITIONALLY, LA_SHAPE_MS, LTP_ORDER, MAX_CONSECUTIVE_DTX, N_LEVELS_QGAIN,
            NB_SPEECH_FRAMES_BEFORE_DTX, TYPE_NO_VOICE_ACTIVITY, TYPE_UNVOICED, VAD_NO_ACTIVITY,
        },
        encoder_state::CommonEncoderState,
        float::math::short2float_array,
        gains::{dequantize_gains, gain_indices_id, quantize_gains},
        nsq::NsqState,
        pulses::encode_pulses,
        tuning_parameters::{LBRR_SPEECH_ACTIVITY_THRES, SPEECH_ACTIVITY_DTX_THRES},
    },
};

/// Upstream C: silk/float/structs_FLP.h:silk_encoder_state_FLP
#[derive(Copy, Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct EncoderState {
    pub common: CommonEncoderState,
    pub shape: ShapeState,
    #[debug(skip)]
    pub x_buf: [f32; 720],
    pub ltp_corr: f32,
}

impl EncoderState {
    /// Upstream C: silk/float/encode_frame_FLP.c:silk_encode_do_VAD_FLP
    pub(crate) fn detect_voice_activity(&mut self, activity: i32) {
        let activity_threshold: i32 =
            (f64::from(SPEECH_ACTIVITY_DTX_THRES * ((1) << 8) as f32) + 0.5f64) as i32;
        let mut vad_input = [0i16; 321];
        vad_input.copy_from_slice(&self.common.input_buf[1..]);
        self.common.estimate_speech_activity(&vad_input);
        if activity == VAD_NO_ACTIVITY && self.common.speech_activity_q8 >= activity_threshold {
            self.common.speech_activity_q8 = activity_threshold - 1;
        }
        if self.common.speech_activity_q8 < activity_threshold {
            self.common.indices.signal_type = TYPE_NO_VOICE_ACTIVITY as i8;
            self.common.no_speech_counter += 1;
            if self.common.no_speech_counter <= NB_SPEECH_FRAMES_BEFORE_DTX {
                self.common.in_dtx = 0;
            } else if self.common.no_speech_counter
                > MAX_CONSECUTIVE_DTX + NB_SPEECH_FRAMES_BEFORE_DTX
            {
                self.common.no_speech_counter = NB_SPEECH_FRAMES_BEFORE_DTX;
                self.common.in_dtx = 0;
            }
            self.common.vad_flags[self.common.n_frames_encoded as usize] = 0;
        } else {
            self.common.no_speech_counter = 0;
            self.common.in_dtx = 0;
            self.common.indices.signal_type = TYPE_UNVOICED as i8;
            self.common.vad_flags[self.common.n_frames_encoded as usize] = 1;
        };
    }

    /// Upstream C: silk/float/encode_frame_FLP.c:silk_encode_frame_FLP
    pub(crate) fn encode_frame(
        &mut self,
        pn_bytes_out: &mut i32,
        mut ps_range_enc: Option<&mut RangeCoder<'_>>,
        cond_coding: i32,
        max_bits: i32,
        use_cbr: i32,
    ) {
        let mut s_enc_ctrl: EncoderFrameParams = EncoderFrameParams {
            gains: [0.; 4],
            pred_coef: [[0.; 16]; 2],
            ltp_coef: [0.; 20],
            ltp_scale: 0.,
            pitch_l: [0; 4],
            ar: [0.; 96],
            lf_ma_shp: [0.; 4],
            lf_ar_shp: [0.; 4],
            tilt: [0.; 4],
            harm_shape_gain: [0.; 4],
            lambda: 0.,
            input_quality: 0.,
            coding_quality: 0.,
            pred_gain: 0.,
            lt_pred_cod_gain: 0.,
            res_nrg: [0.; 4],
            gains_unq_q16: [0; 4],
            last_gain_index_prev: 0,
        };
        let mut _i: i32;
        let mut iter: i32;
        let max_iter: i32;
        let mut found_upper: i32;
        let mut found_lower: i32;
        let mut res_pitch: [f32; 672] = [0.; 672];
        let s_range_enc_copy: RangeCoderSnapshot;
        let mut s_range_enc_copy2 = RangeCoderSnapshot::default();
        let s_nsq_copy: NsqState;
        let mut s_nsq_copy2: Option<NsqState> = None;
        let seed_copy: i32;
        let mut n_bits: i32;
        let mut n_bits_lower: i32;
        let mut n_bits_upper: i32;
        let mut gain_mult_lower: i32;
        let mut gain_mult_upper: i32;
        let mut gains_id: i32;
        let mut gains_id_lower: i32;
        let mut gains_id_upper: i32;
        let mut gain_mult_q8: i16;
        let ec_prev_lag_index_copy: i16;
        let ec_prev_signal_type_copy: i32;
        let mut last_gain_index_copy2: i8;
        let mut p_gains_q16: [i32; 4] = [0; 4];
        let mut ec_buf_copy: Option<[u8; 1275]> = None;
        let mut gain_lock: [i32; 4] = [0, 0, 0, 0];
        let mut best_gain_mult: [i16; 4] = [0; 4];
        let mut best_sum: [i32; 4] = [0; 4];
        debug_assert_eq!(ps_range_enc.is_none(), self.common.prefill_flag != 0);
        // For CBR, 5 bits below budget is close enough. For VBR, allow up to 25% below the cap.
        let bits_margin: i32 = if use_cbr != 0 { 5 } else { max_bits / 4 };
        gain_mult_upper = 0;
        gain_mult_lower = gain_mult_upper;
        n_bits_upper = gain_mult_lower;
        n_bits_lower = n_bits_upper;
        last_gain_index_copy2 = n_bits_lower as i8;
        let fresh0 = self.common.frame_counter;
        self.common.frame_counter = fresh0 + 1;
        self.common.indices.seed = (fresh0 & 3) as i8;
        let ltp_mem = self.common.ltp_mem_length;
        let frame_length = self.common.frame_length;
        let x_frame_off = ltp_mem;
        self.common
            .low_pass
            .filter(&mut self.common.input_buf[1..1 + frame_length]);
        {
            let la_offset = (LA_SHAPE_MS * self.common.fs_khz) as usize;
            let dst_start = x_frame_off + la_offset;
            short2float_array(
                &mut self.x_buf[dst_start..dst_start + frame_length],
                &self.common.input_buf[1..1 + frame_length],
            );
        }
        _i = 0;
        while _i < 8 {
            let idx = x_frame_off
                + (LA_SHAPE_MS * self.common.fs_khz) as usize
                + _i as usize * (frame_length >> 3);
            self.x_buf[idx] += (1 - (_i & 2)) as f32 * 1e-6f32;
            _i += 1;
        }
        if let Some(ps_range_enc) = ps_range_enc.as_deref_mut() {
            // Copy x_buf to local to avoid borrow conflicts (methods take &mut self
            // while also needing to read from self.x_buf)
            let x_buf_copy = self.x_buf;
            {
                let ltp_mem = self.common.ltp_mem_length;
                let frame_len = self.common.frame_length;
                let la_pitch = self.common.la_pitch as usize;
                let buf_len = la_pitch + frame_len + ltp_mem;
                self.find_pitch_lags(
                    &mut s_enc_ctrl,
                    &mut res_pitch[..buf_len],
                    &x_buf_copy[..buf_len],
                    self.common.arch,
                );
            }
            {
                let ltp_mem = self.common.ltp_mem_length;
                let la_shape = self.common.la_shape as usize;
                let x_start = ltp_mem - la_shape;
                let nb_subfr = self.common.nb_subfr;
                let subfr_len = self.common.subfr_length;
                // x range: from x_start, the function reads shape_win_length per subframe,
                // advancing by subfr_length each iteration
                let x_len = (nb_subfr - 1) * subfr_len + self.common.shape_win_length as usize;
                self.analyze_noise_shape(
                    &mut s_enc_ctrl,
                    &res_pitch[ltp_mem..ltp_mem + nb_subfr * subfr_len],
                    &x_buf_copy[x_start..x_start + x_len],
                );
            }
            {
                let ltp_mem = self.common.ltp_mem_length;
                let nb_subfr = self.common.nb_subfr;
                let subfr_len = self.common.subfr_length;
                let res_total = ltp_mem + nb_subfr * subfr_len + LTP_ORDER;
                let x_total = ltp_mem + nb_subfr * subfr_len;
                self.find_pred_coefs(
                    &mut s_enc_ctrl,
                    &res_pitch[..res_total],
                    &x_buf_copy[..x_total],
                    cond_coding,
                );
            }
            self.process_gains(&mut s_enc_ctrl, cond_coding);
            self.encode_lbrr(&mut s_enc_ctrl, x_frame_off, cond_coding);
            max_iter = 6;
            gain_mult_q8 = (f64::from((1) << 8) + 0.5f64) as i32 as i16;
            found_lower = 0;
            found_upper = 0;
            gains_id =
                gain_indices_id(&(&self.common.indices.gains_indices)[..self.common.nb_subfr]);
            gains_id_lower = -1;
            gains_id_upper = -1;
            s_range_enc_copy = ps_range_enc.snapshot();
            s_nsq_copy = self.common.nsq;
            seed_copy = i32::from(self.common.indices.seed);
            ec_prev_lag_index_copy = self.common.ec_prev_lag_index;
            ec_prev_signal_type_copy = self.common.ec_prev_signal_type;
            iter = 0;
            loop {
                if gains_id == gains_id_lower {
                    n_bits = n_bits_lower;
                } else if gains_id == gains_id_upper {
                    n_bits = n_bits_upper;
                } else {
                    if iter > 0 {
                        ps_range_enc.restore(s_range_enc_copy);
                        self.common.nsq = s_nsq_copy;
                        self.common.indices.seed = seed_copy as i8;
                        self.common.ec_prev_lag_index = ec_prev_lag_index_copy;
                        self.common.ec_prev_signal_type = ec_prev_signal_type_copy;
                    }
                    {
                        let total_len = self.common.nb_subfr * self.common.subfr_length;
                        let frame_len = self.common.frame_length;
                        let cfg = self.common.nsq_config();
                        self.common.nsq.quantize_f32(
                            &cfg,
                            &s_enc_ctrl,
                            &mut self.common.indices,
                            &mut self.common.pulses[..total_len],
                            &self.x_buf[x_frame_off..x_frame_off + frame_len],
                        );
                    }
                    if iter == max_iter && found_lower == 0 {
                        s_range_enc_copy2 = ps_range_enc.snapshot();
                    }
                    {
                        let n_frames_encoded = self.common.n_frames_encoded;
                        self.common
                            .encode_indices(ps_range_enc, n_frames_encoded, 0, cond_coding);
                    }
                    encode_pulses(
                        ps_range_enc,
                        i32::from(self.common.indices.signal_type),
                        i32::from(self.common.indices.quant_offset_type),
                        &mut self.common.pulses,
                        self.common.frame_length,
                    );
                    n_bits = ec_tell(ps_range_enc);
                    if iter == max_iter && found_lower == 0 && n_bits > max_bits {
                        ps_range_enc.restore(s_range_enc_copy2);
                        self.shape.last_gain_index = s_enc_ctrl.last_gain_index_prev;
                        _i = 0;
                        while _i < self.common.nb_subfr as i32 {
                            self.common.indices.gains_indices[_i as usize] = 4;
                            _i += 1;
                        }
                        if cond_coding != CODE_CONDITIONALLY {
                            self.common.indices.gains_indices[0_usize] =
                                s_enc_ctrl.last_gain_index_prev;
                        }
                        self.common.ec_prev_lag_index = ec_prev_lag_index_copy;
                        self.common.ec_prev_signal_type = ec_prev_signal_type_copy;
                        _i = 0;
                        while _i < self.common.frame_length as i32 {
                            self.common.pulses[_i as usize] = 0;
                            _i += 1;
                        }
                        {
                            let n_frames_encoded = self.common.n_frames_encoded;
                            self.common.encode_indices(
                                ps_range_enc,
                                n_frames_encoded,
                                0,
                                cond_coding,
                            );
                        }
                        encode_pulses(
                            ps_range_enc,
                            i32::from(self.common.indices.signal_type),
                            i32::from(self.common.indices.quant_offset_type),
                            &mut self.common.pulses,
                            self.common.frame_length,
                        );
                        n_bits = ec_tell(ps_range_enc);
                    }
                    if use_cbr == 0 && iter == 0 && n_bits <= max_bits {
                        break;
                    }
                }
                if iter == max_iter {
                    if found_lower != 0 && (gains_id == gains_id_lower || n_bits > max_bits) {
                        ps_range_enc.restore(s_range_enc_copy2);
                        debug_assert!(s_range_enc_copy2.offs <= 1275);
                        let offs = s_range_enc_copy2.offs as usize;
                        if let (Some(ec_buf_copy), Some(s_nsq_copy2)) = (&ec_buf_copy, &s_nsq_copy2)
                        {
                            ps_range_enc.buf[..offs].copy_from_slice(&ec_buf_copy[..offs]);
                            self.common.nsq = *s_nsq_copy2;
                        }
                        self.shape.last_gain_index = last_gain_index_copy2;
                    }
                    break;
                } else {
                    if n_bits > max_bits {
                        if found_lower == 0 && iter >= 2 {
                            s_enc_ctrl.lambda = if s_enc_ctrl.lambda * 1.5f32 > 1.5f32 {
                                s_enc_ctrl.lambda * 1.5f32
                            } else {
                                1.5f32
                            };
                            self.common.indices.quant_offset_type = 0;
                            found_upper = 0;
                            gains_id_upper = -1;
                        } else {
                            found_upper = 1;
                            n_bits_upper = n_bits;
                            gain_mult_upper = i32::from(gain_mult_q8);
                            gains_id_upper = gains_id;
                        }
                    } else {
                        if n_bits >= max_bits - bits_margin {
                            break;
                        }
                        found_lower = 1;
                        n_bits_lower = n_bits;
                        gain_mult_lower = i32::from(gain_mult_q8);
                        if gains_id != gains_id_lower {
                            gains_id_lower = gains_id;
                            s_range_enc_copy2 = ps_range_enc.snapshot();
                            debug_assert!(ps_range_enc.offs <= 1275);
                            let offs = ps_range_enc.offs as usize;
                            ec_buf_copy.get_or_insert([0; 1275])[..offs]
                                .copy_from_slice(&ps_range_enc.buf[..offs]);
                            s_nsq_copy2 = Some(self.common.nsq);
                            last_gain_index_copy2 = self.shape.last_gain_index;
                        }
                    }
                    if found_lower == 0 && n_bits > max_bits {
                        let mut j: i32;
                        _i = 0;
                        while _i < self.common.nb_subfr as i32 {
                            let mut sum: i32 = 0;
                            j = _i * self.common.subfr_length as i32;
                            while j < (_i + 1) * self.common.subfr_length as i32 {
                                sum += i32::from(self.common.pulses[j as usize]).abs();
                                j += 1;
                            }
                            if iter == 0
                                || sum < best_sum[_i as usize] && gain_lock[_i as usize] == 0
                            {
                                best_sum[_i as usize] = sum;
                                best_gain_mult[_i as usize] = gain_mult_q8;
                            } else {
                                gain_lock[_i as usize] = 1;
                            }
                            _i += 1;
                        }
                    }
                    if found_lower & found_upper == 0 {
                        if n_bits > max_bits {
                            gain_mult_q8 = 1024i32.min(i32::from(gain_mult_q8) * 3 / 2) as i16;
                        } else {
                            gain_mult_q8 = 64i32.max(i32::from(gain_mult_q8) * 4 / 5) as i16;
                        }
                    } else {
                        gain_mult_q8 = (gain_mult_lower
                            + (gain_mult_upper - gain_mult_lower) * (max_bits - n_bits_lower)
                                / (n_bits_upper - n_bits_lower))
                            as i16;
                        if i32::from(gain_mult_q8)
                            > gain_mult_lower + ((gain_mult_upper - gain_mult_lower) >> 2)
                        {
                            gain_mult_q8 = (gain_mult_lower
                                + ((gain_mult_upper - gain_mult_lower) >> 2))
                                as i16;
                        } else if i32::from(gain_mult_q8)
                            < gain_mult_upper - ((gain_mult_upper - gain_mult_lower) >> 2)
                        {
                            gain_mult_q8 = (gain_mult_upper
                                - ((gain_mult_upper - gain_mult_lower) >> 2))
                                as i16;
                        }
                    }
                    _i = 0;
                    while _i < self.common.nb_subfr as i32 {
                        let tmp: i16 = if gain_lock[_i as usize] != 0 {
                            best_gain_mult[_i as usize]
                        } else {
                            gain_mult_q8
                        };
                        p_gains_q16[_i as usize] = (((if 0x80000000_u32 as i32 >> 8
                            > 0x7fffffff >> 8
                        {
                            if ((i64::from(s_enc_ctrl.gains_unq_q16[_i as usize]) * i64::from(tmp))
                                >> 16) as i32
                                > 0x80000000_u32 as i32 >> 8
                            {
                                0x80000000_u32 as i32 >> 8
                            } else if (((i64::from(s_enc_ctrl.gains_unq_q16[_i as usize])
                                * i64::from(tmp))
                                >> 16) as i32)
                                < 0x7fffffff >> 8
                            {
                                0x7fffffff >> 8
                            } else {
                                ((i64::from(s_enc_ctrl.gains_unq_q16[_i as usize])
                                    * i64::from(tmp))
                                    >> 16) as i32
                            }
                        } else if ((i64::from(s_enc_ctrl.gains_unq_q16[_i as usize])
                            * i64::from(tmp))
                            >> 16) as i32
                            > 0x7fffffff >> 8
                        {
                            0x7fffffff >> 8
                        } else if (((i64::from(s_enc_ctrl.gains_unq_q16[_i as usize])
                            * i64::from(tmp))
                            >> 16) as i32)
                            < 0x80000000_u32 as i32 >> 8
                        {
                            0x80000000_u32 as i32 >> 8
                        } else {
                            ((i64::from(s_enc_ctrl.gains_unq_q16[_i as usize]) * i64::from(tmp))
                                >> 16) as i32
                        }) as u32)
                            << 8) as i32;
                        _i += 1;
                    }
                    self.shape.last_gain_index = s_enc_ctrl.last_gain_index_prev;
                    quantize_gains(
                        &mut (&mut self.common.indices.gains_indices)[..self.common.nb_subfr],
                        &mut p_gains_q16[..self.common.nb_subfr],
                        &mut self.shape.last_gain_index,
                        cond_coding == CODE_CONDITIONALLY,
                    );
                    gains_id = gain_indices_id(
                        &(&self.common.indices.gains_indices)[..self.common.nb_subfr],
                    );
                    _i = 0;
                    while _i < self.common.nb_subfr as i32 {
                        s_enc_ctrl.gains[_i as usize] =
                            p_gains_q16[_i as usize] as f32 / 65536.0f32;
                        _i += 1;
                    }
                    iter += 1;
                }
            }
        }
        {
            let shift_len = ltp_mem + 5 * self.common.fs_khz as usize;
            self.x_buf
                .copy_within(frame_length..frame_length + shift_len, 0);
        }
        let Some(ps_range_enc) = ps_range_enc else {
            *pn_bytes_out = 0;
            return;
        };
        self.common.prev_lag = s_enc_ctrl.pitch_l[self.common.nb_subfr - 1];
        self.common.prev_signal_type = self.common.indices.signal_type;
        self.common.first_frame_after_reset = 0;
        *pn_bytes_out = (ec_tell(ps_range_enc) + 7) >> 3;
    }

    /// Upstream C: silk/float/encode_frame_FLP.c:silk_LBRR_encode_FLP
    #[inline]
    fn encode_lbrr(
        &mut self,
        ps_enc_ctrl: &mut EncoderFrameParams,
        x_frame_off: usize,
        cond_coding: i32,
    ) {
        let mut k: i32;
        let mut gains_q16: [i32; 4] = [0; 4];
        let nb_subfr = self.common.nb_subfr;
        let n_frames_encoded = self.common.n_frames_encoded as usize;
        let mut s_nsq_lbrr: NsqState = self.common.nsq;
        if self.common.lbrr_enabled != 0
            && self.common.speech_activity_q8
                > (f64::from(LBRR_SPEECH_ACTIVITY_THRES * ((1) << 8) as f32) + 0.5f64) as i32
        {
            self.common.lbrr_flags[n_frames_encoded] = 1;
            self.common.indices_lbrr[n_frames_encoded] = self.common.indices;
            let temp_gains: [f32; 4] = ps_enc_ctrl.gains;
            let ps_indices_lbrr = &mut self.common.indices_lbrr[n_frames_encoded];
            if self.common.n_frames_encoded == 0
                || self.common.lbrr_flags[n_frames_encoded - 1] == 0
            {
                self.common.lbrr_prev_last_gain_index = self.shape.last_gain_index;
                ps_indices_lbrr.gains_indices[0] = (i32::from(ps_indices_lbrr.gains_indices[0])
                    + self.common.lbrr_gain_increases)
                    as i8;
                ps_indices_lbrr.gains_indices[0] = i32::from(ps_indices_lbrr.gains_indices[0])
                    .min(i32::from(N_LEVELS_QGAIN) - 1)
                    as i8;
            }
            dequantize_gains(
                &mut gains_q16[..nb_subfr],
                &ps_indices_lbrr.gains_indices[..nb_subfr],
                &mut self.common.lbrr_prev_last_gain_index,
                cond_coding == CODE_CONDITIONALLY,
            );
            k = 0;
            while k < nb_subfr as i32 {
                ps_enc_ctrl.gains[k as usize] =
                    gains_q16[k as usize] as f32 * (1.0f32 / 65536.0f32);
                k += 1;
            }
            {
                let total_len = self.common.nb_subfr * self.common.subfr_length;
                let frame_len = self.common.frame_length;
                let cfg = self.common.nsq_config();
                s_nsq_lbrr.quantize_f32(
                    &cfg,
                    ps_enc_ctrl,
                    &mut self.common.indices_lbrr[n_frames_encoded],
                    &mut self.common.pulses_lbrr[n_frames_encoded][..total_len],
                    &self.x_buf[x_frame_off..x_frame_off + frame_len],
                );
            }
            ps_enc_ctrl.gains[..nb_subfr].copy_from_slice(&temp_gains[..nb_subfr]);
        }
    }
}

impl Default for EncoderState {
    fn default() -> Self {
        Self {
            common: Default::default(),
            shape: Default::default(),
            x_buf: [0.0; 720],
            ltp_corr: 0.0,
        }
    }
}

/// Upstream C: silk/float/structs_FLP.h:silk_shape_state_FLP
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub(crate) struct ShapeState {
    pub last_gain_index: i8,
    pub harm_shape_gain_smth: f32,
    pub tilt_smth: f32,
}

/// Upstream C: silk/float/structs_FLP.h:silk_encoder_control_FLP
#[derive(Copy, Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct EncoderFrameParams {
    pub gains: [f32; 4],
    #[debug(skip)]
    pub pred_coef: [[f32; 16]; 2],
    #[debug(skip)]
    pub ltp_coef: [f32; 20],
    pub ltp_scale: f32,
    pub pitch_l: [i32; 4],
    #[debug(skip)]
    pub ar: [f32; 96],
    pub lf_ma_shp: [f32; 4],
    pub lf_ar_shp: [f32; 4],
    pub tilt: [f32; 4],
    pub harm_shape_gain: [f32; 4],
    pub lambda: f32,
    pub input_quality: f32,
    pub coding_quality: f32,
    pub pred_gain: f32,
    pub lt_pred_cod_gain: f32,
    pub res_nrg: [f32; 4],
    pub gains_unq_q16: [i32; 4],
    pub last_gain_index_prev: i8,
}
