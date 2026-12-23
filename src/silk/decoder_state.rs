//! Decoder state of a single channel.
//!
//! Upstream C: `silk/init_decoder.c`
//! Upstream C: `silk/decoder_set_fs.c`
//! Upstream C: `silk/decode_frame.c`
//! Upstream C: `silk/decode_parameters.c`
//! Upstream C: `silk/decode_core.c`

#[cfg(feature = "osce")]
use crate::dnn::osce::OsceBweState;
#[cfg(feature = "osce")]
use crate::dnn::osce::OsceMethod;
#[cfg(feature = "osce")]
use crate::dnn::osce::OsceModel;
#[cfg(feature = "osce")]
use crate::dnn::osce::OsceState;
#[cfg(feature = "deep-plc")]
use crate::dnn::plc::PlcState;
use crate::{
    arch::{Arch, opus_select_arch},
    celt::range_coder::RangeCoder,
    silk::{
        cng::ComfortNoiseState,
        constants::{
            BWE_AFTER_LOSS_Q16, LTP_ORDER, MAX_FRAME_LENGTH, MAX_LPC_ORDER, MAX_NB_SUBFR,
            MAX_SUB_FRAME_LENGTH, MIN_LPC_ORDER, QUANT_LEVEL_ADJUST_Q10, SHELL_CODEC_FRAME_LENGTH,
        },
        decoder::DecodeMode,
        errors::SilkError,
        fixed_point::{
            div32_varq, fix_const, inverse32_varq, lshift_sat32, rand, rshift_round, sat16, smlawb,
            smulbb, smulwb, smulww,
        },
        gains::dequantize_gains,
        indices::{
            CodingMode, FrameCopy, LTP_SCALES_TABLE_Q14, SideInfoIndices, SignalType,
            UNIFORM4_ICDF, UNIFORM6_ICDF, UNIFORM8_ICDF,
        },
        lpc::{bwexpander, lpc_analysis_filter},
        ltp::LTP_VQ_PTRS_Q7,
        nlsf::nlsf2a,
        nlsf_codebook::NlsfCodebook,
        nlsf_tables::{NLSF_CB_NB_MB, NLSF_CB_WB},
        pitch_lags::{
            PITCH_CONTOUR_10_MS_ICDF, PITCH_CONTOUR_10_MS_NB_ICDF, PITCH_CONTOUR_ICDF,
            PITCH_CONTOUR_NB_ICDF, decode_pitch,
        },
        plc::{ConcealmentState, Reception},
        pulses::decode_pulses,
        resampler::{ResamplerState, ResamplerUser},
    },
};

/// Upstream C: silk/structs.h:silk_decoder_state
#[derive(Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct DecoderState {
    pub prev_gain_q16: i32,
    #[debug(skip)]
    pub exc_q14: [i32; MAX_FRAME_LENGTH],
    #[debug(skip)]
    pub s_lpc_q14_buf: [i32; MAX_LPC_ORDER],
    #[debug(skip)]
    pub out_buf: [i16; 480],
    pub lag_prev: i32,
    pub last_gain_index: i8,
    pub fs_khz: i32,
    pub fs_api_hz: i32,
    pub nb_subfr: usize,
    pub frame_length: usize,
    pub subfr_length: usize,
    pub ltp_mem_length: usize,
    pub lpc_order: usize,
    #[debug(skip)]
    pub prev_nlsf_q15: [i16; MAX_LPC_ORDER],
    pub first_frame_after_reset: bool,
    #[debug(skip)]
    pub pitch_lag_low_bits_icdf: &'static [u8],
    #[debug(skip)]
    pub pitch_contour_icdf: &'static [u8],
    pub n_frames_decoded: i32,
    pub n_frames_per_packet: i32,
    pub ec_prev_signal_type: SignalType,
    pub ec_prev_lag_index: i16,
    pub vad_flags: [bool; 3],
    pub lbrr_flag: bool,
    pub lbrr_flags: [bool; 3],
    pub resampler_state: ResamplerState,
    pub nlsf_codebook: &'static NlsfCodebook,
    pub indices: SideInfoIndices,
    pub cng: ComfortNoiseState,
    pub loss_cnt: i32,
    pub prev_signal_type: SignalType,
    pub arch: Arch,
    pub plc: ConcealmentState,
    // The OSCE states are boxed to keep the decoder small enough to build on the stack.
    #[cfg(feature = "osce")]
    pub osce: Box<OsceState>,
    #[cfg(feature = "osce")]
    #[debug(skip)]
    pub osce_bwe: Box<OsceBweState>,
}

impl DecoderState {
    /// Reset decoder state, preserving model data (OSCE, etc.).
    ///
    /// Upstream C: silk/init_decoder.c:silk_reset_decoder
    pub(crate) fn reset(&mut self) {
        // Clear everything from prev_gain_q16 onward (SILK_DECODER_STATE_RESET_START)
        self.prev_gain_q16 = 65536;
        self.exc_q14 = [0; 320];
        self.s_lpc_q14_buf = [0; 16];
        self.out_buf = [0; 480];
        self.lag_prev = 0;
        self.last_gain_index = 0;
        self.fs_khz = 0;
        self.fs_api_hz = 0;
        self.nb_subfr = 0;
        self.frame_length = 0;
        self.subfr_length = 0;
        self.ltp_mem_length = 0;
        self.lpc_order = 0;
        self.prev_nlsf_q15 = [0; 16];
        self.first_frame_after_reset = true;
        self.pitch_lag_low_bits_icdf = &[];
        self.pitch_contour_icdf = &[];
        self.n_frames_decoded = 0;
        self.n_frames_per_packet = 0;
        self.ec_prev_signal_type = SignalType::NoVoiceActivity;
        self.ec_prev_lag_index = 0;
        self.vad_flags = [false; 3];
        self.lbrr_flag = false;
        self.lbrr_flags = [false; 3];
        self.resampler_state = ResamplerState::default();
        self.nlsf_codebook = &NLSF_CB_WB;
        self.indices = SideInfoIndices::default();
        self.cng = ComfortNoiseState::default();
        self.loss_cnt = 0;
        self.prev_signal_type = SignalType::NoVoiceActivity;
        self.arch = opus_select_arch();
        self.plc = ConcealmentState::default();
        #[cfg(feature = "osce")]
        {
            self.osce.reset(OsceMethod::DEFAULT);
        }

        self.reset_comfort_noise();
        self.reset_concealment();
    }

    fn zeroed() -> Self {
        Self {
            prev_gain_q16: 0,
            exc_q14: [0; 320],
            s_lpc_q14_buf: [0; 16],
            out_buf: [0; 480],
            lag_prev: 0,
            last_gain_index: 0,
            fs_khz: 0,
            fs_api_hz: 0,
            nb_subfr: 0,
            frame_length: 0,
            subfr_length: 0,
            ltp_mem_length: 0,
            lpc_order: 0,
            prev_nlsf_q15: [0; 16],
            first_frame_after_reset: false,
            pitch_lag_low_bits_icdf: &[],
            pitch_contour_icdf: &[],
            n_frames_decoded: 0,
            n_frames_per_packet: 0,
            ec_prev_signal_type: SignalType::NoVoiceActivity,
            ec_prev_lag_index: 0,
            vad_flags: [false; 3],
            lbrr_flag: false,
            lbrr_flags: [false; 3],
            resampler_state: ResamplerState::default(),
            nlsf_codebook: &NLSF_CB_WB,
            indices: SideInfoIndices::default(),
            cng: ComfortNoiseState::default(),
            loss_cnt: 0,
            prev_signal_type: SignalType::NoVoiceActivity,
            arch: Arch::Scalar,
            plc: ConcealmentState::default(),
            #[cfg(feature = "osce")]
            osce: Box::default(),
            #[cfg(feature = "osce")]
            osce_bwe: Box::default(),
        }
    }

    /// Initialize a decoder state in place.
    ///
    /// Upstream C: silk/init_decoder.c:silk_init_decoder
    pub(crate) fn reset_all(&mut self) {
        // The reset sets every other field, so clearing the OSCE states in place zeroes the whole state.
        #[cfg(feature = "osce")]
        {
            *self.osce = OsceState::ZERO;
            *self.osce_bwe = OsceBweState::ZERO;
        }
        self.reset();
    }

    /// Rust convenience constructor mirroring upstream init sequence.
    #[must_use]
    pub(crate) fn new() -> Self {
        let mut dec = Self::zeroed();
        dec.reset_all();
        dec
    }

    /// Upstream C: silk/decoder_set_fs.c:silk_decoder_set_fs
    pub(crate) fn set_fs(&mut self, fs_khz: i32, fs_api_hz: i32) -> Result<(), SilkError> {
        let mut result = Ok(());

        debug_assert!(fs_khz == 8 || fs_khz == 12 || fs_khz == 16);
        debug_assert!(self.nb_subfr == 4 || self.nb_subfr == 4 / 2);
        self.subfr_length = 5 * fs_khz as usize;
        let frame_length: i32 = smulbb(self.nb_subfr as i32, self.subfr_length as i32);
        if self.fs_khz != fs_khz || self.fs_api_hz != fs_api_hz {
            result = self.resampler_state.init(
                i32::from(fs_khz as i16) * 1000,
                fs_api_hz,
                ResamplerUser::Decoder,
            );
            self.fs_api_hz = fs_api_hz;
        }
        if self.fs_khz != fs_khz || frame_length != self.frame_length as i32 {
            if fs_khz == 8 {
                if self.nb_subfr == MAX_NB_SUBFR {
                    self.pitch_contour_icdf = &PITCH_CONTOUR_NB_ICDF;
                } else {
                    self.pitch_contour_icdf = &PITCH_CONTOUR_10_MS_NB_ICDF;
                }
            } else if self.nb_subfr == MAX_NB_SUBFR {
                self.pitch_contour_icdf = &PITCH_CONTOUR_ICDF;
            } else {
                self.pitch_contour_icdf = &PITCH_CONTOUR_10_MS_ICDF;
            }
            if self.fs_khz != fs_khz {
                self.ltp_mem_length = 20 * fs_khz as i16 as usize;
                if fs_khz == 8 || fs_khz == 12 {
                    self.lpc_order = MIN_LPC_ORDER;
                    self.nlsf_codebook = &NLSF_CB_NB_MB;
                } else {
                    self.lpc_order = MAX_LPC_ORDER;
                    self.nlsf_codebook = &NLSF_CB_WB;
                }
                if fs_khz == 16 {
                    self.pitch_lag_low_bits_icdf = &UNIFORM8_ICDF;
                } else if fs_khz == 12 {
                    self.pitch_lag_low_bits_icdf = &UNIFORM6_ICDF;
                } else if fs_khz == 8 {
                    self.pitch_lag_low_bits_icdf = &UNIFORM4_ICDF;
                } else {
                    debug_assert!(false, "libopus: assert(0) called");
                }
                self.first_frame_after_reset = true;
                self.lag_prev = 100;
                self.last_gain_index = 10;
                self.prev_signal_type = SignalType::NoVoiceActivity;
                self.out_buf.fill(0);
                self.s_lpc_q14_buf.fill(0);
            }
            self.fs_khz = fs_khz;
            self.frame_length = frame_length as usize;
        }
        debug_assert!(self.frame_length > 0 && self.frame_length <= 5 * 4 * 16);

        result
    }

    /// Decodes a SILK frame to `p_out`, and returns the number of samples written.
    /// Upstream C: silk/decode_frame.c:silk_decode_frame
    #[inline]
    pub(crate) fn decode_frame(
        &mut self,
        ps_range_dec: &mut RangeCoder<'_>,
        p_out: &mut [i16],
        mode: DecodeMode,
        cond_coding: CodingMode,
        #[cfg(feature = "deep-plc")] lpcnet: Option<&mut PlcState>,
        #[cfg(feature = "osce")] osce_model: &OsceModel,
        #[cfg(feature = "osce")] osce_scratch: &mut [f32],
        arch: Arch,
    ) -> i32 {
        let l = self.frame_length as i32;
        let mut ps_dec_ctrl = DecoderFrameParams {
            pitch_l: [0; 4],
            gains_q16: [0; 4],
            pred_coef_q12: [[0; 16]; 2],
            ltp_coef_q14: [0; 20],
            ltp_scale_q14: 0,
        };
        debug_assert!(l > 0 && l <= 5 * 4 * 16);
        debug_assert!(p_out.len() >= l as usize);
        let p_out_slice = &mut p_out[..l as usize];
        if mode == DecodeMode::Normal
            || mode == DecodeMode::Lbrr && self.lbrr_flags[self.n_frames_decoded as usize]
        {
            #[cfg(feature = "osce")]
            let ec_start = ps_range_dec.tell();

            // add room for padding samples so that the samples are a multiple of 16
            // these samples are not _really_ part of the frame
            let padded_frame_length = (l as usize).next_multiple_of(SHELL_CODEC_FRAME_LENGTH);
            let mut pulses = [0i16; MAX_FRAME_LENGTH];
            let copy = if mode == DecodeMode::Lbrr {
                FrameCopy::Lbrr
            } else {
                FrameCopy::Primary
            };
            self.decode_indices(ps_range_dec, self.n_frames_decoded, copy, cond_coding);
            decode_pulses(
                ps_range_dec,
                &mut pulses[..padded_frame_length],
                self.indices.signal_type,
                self.indices.quant_offset_type,
            );
            self.decode_parameters(&mut ps_dec_ctrl, cond_coding);
            self.synthesize(
                &mut ps_dec_ctrl,
                &mut p_out_slice[..self.frame_length],
                &pulses[..self.frame_length],
            );

            // Update output buffer
            debug_assert!(self.ltp_mem_length >= self.frame_length);
            let mv_len = self.ltp_mem_length - self.frame_length;
            self.out_buf
                .copy_within(self.frame_length..self.ltp_mem_length, 0);
            self.out_buf[mv_len..mv_len + self.frame_length]
                .copy_from_slice(&p_out_slice[..self.frame_length]);

            // Run OSCE enhancement
            #[cfg(feature = "osce")]
            {
                let num_bits = ps_range_dec.tell() - ec_start;
                osce_model.enhance_frame(
                    self,
                    &ps_dec_ctrl,
                    p_out_slice,
                    num_bits,
                    osce_scratch,
                    arch,
                );
            }

            self.conceal_or_update(
                &mut ps_dec_ctrl,
                p_out_slice,
                Reception::Received,
                #[cfg(feature = "deep-plc")]
                lpcnet,
                arch,
            );
            self.loss_cnt = 0;
            self.prev_signal_type = self.indices.signal_type;
            self.first_frame_after_reset = false;
        } else {
            self.indices.signal_type = self.prev_signal_type;
            self.conceal_or_update(
                &mut ps_dec_ctrl,
                p_out_slice,
                Reception::Lost,
                #[cfg(feature = "deep-plc")]
                lpcnet,
                arch,
            );

            // Reset OSCE on loss
            #[cfg(feature = "osce")]
            {
                let method = self.osce.method;
                self.osce.reset(method);
            }

            // Update output buffer
            debug_assert!(self.ltp_mem_length >= self.frame_length);
            let mv_len = self.ltp_mem_length - self.frame_length;
            self.out_buf
                .copy_within(self.frame_length..self.ltp_mem_length, 0);
            self.out_buf[mv_len..mv_len + self.frame_length]
                .copy_from_slice(&p_out_slice[..self.frame_length]);
        }
        self.add_comfort_noise(&mut ps_dec_ctrl, p_out_slice);
        self.glue_frames(p_out_slice, l);
        self.lag_prev = ps_dec_ctrl.pitch_l[self.nb_subfr - 1];
        l
    }

    ///
    /// Decode parameters from payload
    ///
    /// ```text
    /// ps_dec_ctrl    I/O   Decoder control
    /// cond_coding   I     The type of conditional coding to use
    /// ```
    /// Upstream C: silk/decode_parameters.c:silk_decode_parameters
    #[inline]
    fn decode_parameters(&mut self, ps_dec_ctrl: &mut DecoderFrameParams, cond_coding: CodingMode) {
        let [pred_coef_q12_0, pred_coef_q12_1] = &mut ps_dec_ctrl.pred_coef_q12;
        let pred_coef_q12_0 = &mut pred_coef_q12_0[..self.lpc_order];
        let pred_coef_q12_1 = &mut pred_coef_q12_1[..self.lpc_order];

        let gains_q16 = &mut ps_dec_ctrl.gains_q16[..self.nb_subfr];
        let gains_indices = &self.indices.gains_indices[..self.nb_subfr];

        let nlsf_indices = &self.indices.nlsf_indices[..self.nlsf_codebook.order as usize + 1];

        let prev_nlsf_q15 = &mut self.prev_nlsf_q15[..self.lpc_order];

        let pitch_l = &mut ps_dec_ctrl.pitch_l[..self.nb_subfr];

        let ltp_coef_q14 = &mut ps_dec_ctrl.ltp_coef_q14[..self.nb_subfr * LTP_ORDER];

        /* Dequant Gains */
        dequantize_gains(
            gains_q16,
            gains_indices,
            &mut self.last_gain_index,
            cond_coding,
        );

        /****************/
        /* Decode NLSFs */
        /****************/
        let mut p_nlsf_q15: [i16; 16] = [0; 16];
        let p_nlsf_q15 = &mut p_nlsf_q15[..self.lpc_order];
        self.nlsf_codebook.decode(p_nlsf_q15, nlsf_indices);

        /* Convert NLSF parameters to AR prediction filter coefficients */
        nlsf2a(pred_coef_q12_1, p_nlsf_q15, self.arch);

        /* If just reset, e.g., because internal fs changed, do not allow interpolation */
        /* improves the case of packet loss in the first frame after a switch           */
        if self.first_frame_after_reset {
            self.indices.nlsf_interp_coef_q2 = 4;
        }
        if i32::from(self.indices.nlsf_interp_coef_q2) < 4 {
            /* Calculation of the interpolated NLSF0 vector from the interpolation factor, */
            /* the previous NLSF1, and the current NLSF1                                   */
            let mut p_nlsf0_q15: [i16; 16] = [0; 16];
            let p_nlsf0_q15 = &mut p_nlsf0_q15[..self.lpc_order];

            for _i in 0..self.lpc_order {
                p_nlsf0_q15[_i] = (i32::from(prev_nlsf_q15[_i])
                    + ((i32::from(self.indices.nlsf_interp_coef_q2)
                        * (i32::from(p_nlsf_q15[_i]) - i32::from(prev_nlsf_q15[_i])))
                        >> 2)) as i16;
            }

            /* Convert NLSF parameters to AR prediction filter coefficients */
            nlsf2a(pred_coef_q12_0, p_nlsf0_q15, self.arch);
        } else {
            /* Copy LPC coefficients for first half from second half */
            pred_coef_q12_0.copy_from_slice(pred_coef_q12_1);
        }

        prev_nlsf_q15[..self.lpc_order].copy_from_slice(&p_nlsf_q15[..self.lpc_order]);

        /* After a packet loss do BWE of LPC coefs */
        if self.loss_cnt != 0 {
            bwexpander(pred_coef_q12_0, BWE_AFTER_LOSS_Q16);
            bwexpander(pred_coef_q12_1, BWE_AFTER_LOSS_Q16);
        }

        if self.indices.signal_type == SignalType::Voiced {
            /*********************/
            /* Decode pitch lags */
            /*********************/

            /* Decode pitch values */
            decode_pitch(
                self.indices.lag_index,
                self.indices.contour_index,
                pitch_l,
                self.fs_khz,
            );

            /* Decode Codebook Index */
            let cbk_ptr_q7 = LTP_VQ_PTRS_Q7[self.indices.per_index as usize];

            for k in 0..self.nb_subfr {
                let ix = self.indices.ltp_index[k] as usize;
                for _i in 0..LTP_ORDER {
                    // ugh, I tried making it into a 2D array, but stuff broke
                    // no idea why
                    // ltp_coef_q14[k * LTP_ORDER as usize + _i] = (cbk_ptr_q7[ix][_i] as i16) << 7;
                    ltp_coef_q14[k * LTP_ORDER + _i] = i16::from(cbk_ptr_q7[ix][_i]) << 7;
                }
            }

            /**********************/
            /* Decode LTP scaling */
            /**********************/
            let ix = self.indices.ltp_scale_index as usize;
            ps_dec_ctrl.ltp_scale_q14 = i32::from(LTP_SCALES_TABLE_Q14[ix]);
        } else {
            pitch_l.fill(0);
            ltp_coef_q14.fill(0);

            self.indices.per_index = 0;
            ps_dec_ctrl.ltp_scale_q14 = 0;
        };
    }

    ///
    /// Core decoder. Performs inverse NSQ operation LTP + LPC
    ///
    /// ```text
    /// ps_dec_ctrl                    I     Decoder control
    /// xq[]                         O     Decoded speech
    /// pulses[ MAX_FRAME_LENGTH ]   I     Pulse signal
    /// arch                         I     Run-time architecture
    /// ```
    /// Upstream C: silk/decode_core.c:silk_decode_core
    #[inline]
    fn synthesize(&mut self, ps_dec_ctrl: &mut DecoderFrameParams, xq: &mut [i16], pulses: &[i16]) {
        // Only voiced subframes use the long-term prediction buffers, including the first two after a
        // loss in voiced speech.
        let is_voiced = self.indices.signal_type == SignalType::Voiced
            || self.loss_cnt != 0 && self.prev_signal_type == SignalType::Voiced;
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

        let offset_q10 = self.indices.quant_offset_q10();

        let nlsf_interpolation_flag = if i32::from(self.indices.nlsf_interp_coef_q2) < (1) << 2 {
            1
        } else {
            0
        };

        /* Decode excitation */
        let mut rand_seed = i32::from(self.indices.seed);
        let mut _i = 0;
        while _i < self.frame_length {
            rand_seed = rand(rand_seed);
            self.exc_q14[_i] = i32::from(pulses[_i]) << 14;
            if self.exc_q14[_i] > 0 {
                self.exc_q14[_i] -= QUANT_LEVEL_ADJUST_Q10 << 4;
            } else if self.exc_q14[_i] < 0 {
                self.exc_q14[_i] += QUANT_LEVEL_ADJUST_Q10 << 4;
            }
            self.exc_q14[_i] += offset_q10 << 4;
            if rand_seed < 0 {
                self.exc_q14[_i] = -self.exc_q14[_i];
            }
            rand_seed = rand_seed.wrapping_add(i32::from(pulses[_i]));
            _i += 1;
        }

        /* Copy LPC state */
        s_lpc_q14[..MAX_LPC_ORDER].copy_from_slice(&self.s_lpc_q14_buf);

        let mut pexc_q14 = self.exc_q14.as_mut_slice();
        // let mut pxq = xq;
        let mut s_ltp_buf_idx = self.ltp_mem_length;
        /* Loop over subframes */
        let mut k = 0;
        while k < self.nb_subfr {
            let mut pres_q14 = res_q14.as_mut_slice();
            let a_q12 = &ps_dec_ctrl.pred_coef_q12[k >> 1][..self.lpc_order];

            let b_q14 = &mut ps_dec_ctrl.ltp_coef_q14[k * LTP_ORDER..];
            let mut signal_type = self.indices.signal_type;

            let gain_q10 = ps_dec_ctrl.gains_q16[k] >> 6;
            let mut inv_gain_q31 = inverse32_varq(ps_dec_ctrl.gains_q16[k], 47);

            /* Calculate gain adjustment factor */
            let gain_adj_q16 = if ps_dec_ctrl.gains_q16[k] != self.prev_gain_q16 {
                let gain_adj_q16 = div32_varq(self.prev_gain_q16, ps_dec_ctrl.gains_q16[k], 16);

                /* Scale short term state */
                for val in s_lpc_q14[..MAX_LPC_ORDER].iter_mut() {
                    *val = smulww(gain_adj_q16, *val);
                }

                gain_adj_q16
            } else {
                1 << 16
            };

            /* Save inv_gain */
            debug_assert!(inv_gain_q31 != 0);
            self.prev_gain_q16 = ps_dec_ctrl.gains_q16[k];

            /* Avoid abrupt transition from voiced PLC to unvoiced normal decoding */
            if self.loss_cnt != 0
                && self.prev_signal_type == SignalType::Voiced
                && self.indices.signal_type != SignalType::Voiced
                && k < MAX_NB_SUBFR / 2
            {
                b_q14[..LTP_ORDER].fill(0);
                b_q14[LTP_ORDER / 2] = fix_const!(0.25, 14) as i16;

                signal_type = SignalType::Voiced;
                ps_dec_ctrl.pitch_l[k] = self.lag_prev;
            }

            let mut lag = 0;
            if signal_type == SignalType::Voiced {
                /* Voiced */
                lag = ps_dec_ctrl.pitch_l[k] as usize;

                /* Re-whitening */
                if k == 0 || k == 2 && nlsf_interpolation_flag != 0 {
                    /* Rewhiten with new a coefs */
                    let start_idx = self.ltp_mem_length - lag - self.lpc_order - LTP_ORDER / 2;
                    debug_assert!(start_idx > 0);

                    if k == 2 {
                        self.out_buf[self.ltp_mem_length..][..2 * self.subfr_length]
                            .copy_from_slice(&xq[..2 * self.subfr_length]);
                    }

                    lpc_analysis_filter(
                        &mut s_ltp[start_idx..self.ltp_mem_length],
                        &self.out_buf[start_idx + k * self.subfr_length..]
                            [..(self.ltp_mem_length - start_idx)],
                        a_q12,
                    );

                    /* After rewhitening the LTP state is unscaled */
                    if k == 0 {
                        /* Do LTP downscaling to reduce inter-packet dependency */
                        inv_gain_q31 = smulwb(inv_gain_q31, ps_dec_ctrl.ltp_scale_q14) << 2;
                    }
                    let mut _i = 0;
                    while _i < lag + LTP_ORDER / 2 {
                        s_ltp_q15[s_ltp_buf_idx - _i - 1] =
                            smulwb(inv_gain_q31, i32::from(s_ltp[self.ltp_mem_length - _i - 1]));
                        _i += 1;
                    }
                    /* Update LTP state when Gain changes */
                } else if gain_adj_q16 != (1) << 16 {
                    let mut _i = 0;
                    while _i < lag + LTP_ORDER / 2 {
                        s_ltp_q15[s_ltp_buf_idx - _i - 1] =
                            smulww(gain_adj_q16, s_ltp_q15[s_ltp_buf_idx - _i - 1]);
                        _i += 1;
                    }
                }
            }

            /* Long-term prediction */
            if signal_type == SignalType::Voiced {
                let mut b_q14_oldest_first = [0i16; LTP_ORDER];
                b_q14_oldest_first.copy_from_slice(&b_q14[..LTP_ORDER]);
                b_q14_oldest_first.reverse();

                for (pres_q14, &exc_q14) in pres_q14.iter_mut().zip(&pexc_q14[..self.subfr_length])
                {
                    let window = &s_ltp_q15[s_ltp_buf_idx - lag - LTP_ORDER / 2..][..LTP_ORDER];
                    /* Avoids introducing a bias because smlawb() always rounds to -inf */
                    let mut ltp_pred_q13 = 2;
                    for (&s_q15, &b_q14) in window.iter().zip(&b_q14_oldest_first) {
                        ltp_pred_q13 = smlawb(ltp_pred_q13, s_q15, i32::from(b_q14));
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

            debug_assert!(self.lpc_order == 10 || self.lpc_order == 16);
            let synthesize = match self.lpc_order {
                10 => synthesize_speech::<10>,
                _ => synthesize_speech::<16>,
            };
            synthesize(
                &mut s_lpc_q14,
                &pres_q14[..self.subfr_length],
                a_q12,
                gain_q10,
                &mut xq[k * self.subfr_length..][..self.subfr_length],
            );

            /* Update LPC filter state */
            s_lpc_q14.copy_within(self.subfr_length..self.subfr_length + MAX_LPC_ORDER, 0);
            pexc_q14 = &mut pexc_q14[self.subfr_length..];
            // pxq = &mut pxq[self.subfr_length..];
            k += 1;
        }

        /* Save LPC state */
        self.s_lpc_q14_buf
            .copy_from_slice(&s_lpc_q14[..MAX_LPC_ORDER]);
    }
}

/// Upstream C: silk/structs.h:silk_decoder_control
#[derive(Copy, Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct DecoderFrameParams {
    pub pitch_l: [i32; MAX_NB_SUBFR],
    pub gains_q16: [i32; MAX_NB_SUBFR],
    #[debug(skip)]
    pub pred_coef_q12: [[i16; MAX_LPC_ORDER]; 2],
    #[debug(skip)]
    pub ltp_coef_q14: [i16; LTP_ORDER * MAX_NB_SUBFR],
    pub ltp_scale_q14: i32,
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
        let newest_q10 = smulwb(newest_q14, i32::from(a_q12_newest[0]));
        let lpc_pred_q10 = (older_q10 as i32).wrapping_add(newest_q10);

        /* Add prediction to LPC excitation */
        newest_q14 = res_q14.saturating_add(lshift_sat32(lpc_pred_q10, 4));
        window[ORDER] = newest_q14;

        /* Scale with gain */
        *xq = sat16(rshift_round(smulww(newest_q14, gain_q10), 8)) as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_decoder_returns_success_and_sets_defaults() {
        let mut dec = DecoderState::zeroed();
        dec.prev_gain_q16 = 123;
        dec.first_frame_after_reset = false;
        dec.reset();
        assert_eq!(dec.prev_gain_q16, 65536);
        assert!(dec.first_frame_after_reset);
    }

    #[cfg(feature = "osce")]
    #[test]
    fn enhance_frame_limits_samples_with_the_method_off() {
        let mut dec = DecoderState::zeroed();
        dec.fs_khz = 16;
        dec.nb_subfr = 4;
        let params = DecoderFrameParams {
            pitch_l: [0; MAX_NB_SUBFR],
            gains_q16: [0; MAX_NB_SUBFR],
            pred_coef_q12: [[0; MAX_LPC_ORDER]; 2],
            ltp_coef_q14: [0; LTP_ORDER * MAX_NB_SUBFR],
            ltp_scale_q14: 0,
        };
        let mut xq: Vec<i16> = (0..320).map(|i| i * 100 - 16_000).collect();
        xq[0] = i16::MIN;
        let expected: Vec<i16> = xq.iter().map(|&x| x.max(-i16::MAX)).collect();

        OsceModel::default().enhance_frame(
            &mut dec,
            &params,
            &mut xq,
            240,
            &mut [],
            opus_select_arch(),
        );

        assert_eq!(xq, expected);
    }

    #[test]
    fn init_decoder_in_place_returns_success() {
        let mut dec = DecoderState::zeroed();
        dec.n_frames_decoded = 7;
        dec.prev_signal_type = SignalType::Voiced;
        dec.reset_all();
        assert_eq!(dec.n_frames_decoded, 0);
        assert_eq!(dec.prev_signal_type, SignalType::NoVoiceActivity);
        assert_eq!(dec.prev_gain_q16, 65536);
        assert!(dec.first_frame_after_reset);
    }
}
