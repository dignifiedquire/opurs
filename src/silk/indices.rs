//! Side information of a frame in the bitstream.
//!
//! Upstream C: `silk/encode_indices.c`
//! Upstream C: `silk/decode_indices.c`
//! Upstream C: `silk/tables_other.c`

use crate::{
    celt::{
        entdec::{EcDec, ec_dec_icdf},
        entenc::{EcEnc, ec_enc_icdf},
    },
    silk::{
        constants::{
            CODE_CONDITIONALLY, CODE_INDEPENDENTLY, MAX_NB_SUBFR, NLSF_QUANT_MAX_AMPLITUDE,
            OFFSET_UVH_Q10, OFFSET_UVL_Q10, OFFSET_VH_Q10, OFFSET_VL_Q10, TYPE_VOICED,
        },
        decoder_state::DecoderState,
        encoder_state::CommonEncoderState,
        gains::{DELTA_GAIN_ICDF, GAIN_ICDF},
        ltp::{LTP_GAIN_ICDF_PTRS, LTP_PER_INDEX_ICDF},
        pitch_lags::{PITCH_DELTA_ICDF, PITCH_LAG_ICDF},
    },
};

const LBRR_FLAGS_2_ICDF: [u8; 3] = [203, 150, 0];
const LBRR_FLAGS_3_ICDF: [u8; 7] = [215, 195, 166, 125, 110, 82, 0];

pub(crate) const LBRR_FLAGS_ICDF_PTR: [&[u8]; 2] = [&LBRR_FLAGS_2_ICDF, &LBRR_FLAGS_3_ICDF];

const LTP_SCALE_ICDF: [u8; 3] = [128, 64, 0];
const TYPE_OFFSET_VAD_ICDF: [u8; 4] = [232, 158, 10, 0];
const TYPE_OFFSET_NO_VAD_ICDF: [u8; 2] = [230, 0];
const NLSF_INTERPOLATION_FACTOR_ICDF: [u8; 5] = [243, 221, 192, 181, 0];

pub(crate) const QUANTIZATION_OFFSETS_Q10: [[i16; 2]; 2] = [
    [OFFSET_UVL_Q10 as i16, OFFSET_UVH_Q10 as i16],
    [OFFSET_VL_Q10 as i16, OFFSET_VH_Q10 as i16],
];

pub(crate) const LTP_SCALES_TABLE_Q14: [i16; 3] = [15565, 12288, 8192];
pub(crate) const UNIFORM4_ICDF: [u8; 4] = [192, 128, 64, 0];
pub(crate) const UNIFORM6_ICDF: [u8; 6] = [213, 171, 128, 85, 43, 0];
pub(crate) const UNIFORM8_ICDF: [u8; 8] = [224, 192, 160, 128, 96, 64, 32, 0];
const NLSF_EXT_ICDF: [u8; 7] = [100, 40, 16, 7, 3, 1, 0];

/// Upstream C: silk/structs.h:SideInfoIndices
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub struct SideInfoIndices {
    pub gains_indices: [i8; 4],
    pub ltp_index: [i8; 4],
    pub nlsf_indices: [i8; 17],
    pub lag_index: i16,
    pub contour_index: i8,
    pub signal_type: i8,
    pub quant_offset_type: i8,
    pub nlsf_interp_coef_q2: i8,
    pub per_index: i8,
    pub ltp_scale_index: i8,
    pub seed: i8,
}

impl CommonEncoderState {
    /// Upstream C: silk/encode_indices.c:silk_encode_indices
    pub(crate) fn encode_indices(
        &mut self,
        ps_range_enc: &mut EcEnc<'_>,
        frame_index: i32,
        encode_lbrr: i32,
        cond_coding: i32,
    ) {
        let mut _i: i32;
        let mut k: i32;

        let mut encode_absolute_lag_index: i32;
        let mut delta_lag_index: i32;
        let mut ec_ix: [i16; 16] = [0; 16];
        let mut pred_q8: [u8; 16] = [0; 16];
        let ps_indices: SideInfoIndices = if encode_lbrr != 0 {
            self.indices_lbrr[frame_index as usize]
        } else {
            self.indices
        };
        let type_offset: i32 =
            2 * i32::from(ps_indices.signal_type) + i32::from(ps_indices.quant_offset_type);
        debug_assert!((0..6).contains(&type_offset));
        debug_assert!(encode_lbrr == 0 || type_offset >= 2);
        if encode_lbrr != 0 || type_offset >= 2 {
            ec_enc_icdf(ps_range_enc, type_offset - 2, &TYPE_OFFSET_VAD_ICDF, 8);
        } else {
            ec_enc_icdf(ps_range_enc, type_offset, &TYPE_OFFSET_NO_VAD_ICDF, 8);
        }
        if cond_coding == CODE_CONDITIONALLY {
            ec_enc_icdf(
                ps_range_enc,
                i32::from(ps_indices.gains_indices[0_usize]),
                &DELTA_GAIN_ICDF,
                8,
            );
        } else {
            ec_enc_icdf(
                ps_range_enc,
                i32::from(ps_indices.gains_indices[0_usize]) >> 3,
                &GAIN_ICDF[ps_indices.signal_type as usize],
                8,
            );
            ec_enc_icdf(
                ps_range_enc,
                i32::from(ps_indices.gains_indices[0_usize]) & 7,
                &UNIFORM8_ICDF,
                8,
            );
        }
        _i = 1;
        while _i < self.nb_subfr as i32 {
            ec_enc_icdf(
                ps_range_enc,
                i32::from(ps_indices.gains_indices[_i as usize]),
                &DELTA_GAIN_ICDF,
                8,
            );
            _i += 1;
        }
        ec_enc_icdf(
            ps_range_enc,
            i32::from(ps_indices.nlsf_indices[0_usize]),
            &self.nlsf_codebook.cb1_icdf[((i32::from(ps_indices.signal_type) >> 1)
                * i32::from(self.nlsf_codebook.n_vectors))
                as usize..],
            8,
        );
        self.nlsf_codebook.unpack(
            &mut ec_ix,
            &mut pred_q8,
            i32::from(ps_indices.nlsf_indices[0_usize]),
        );
        debug_assert!(i32::from(self.nlsf_codebook.order) == self.predict_lpc_order);
        _i = 0;
        while _i < i32::from(self.nlsf_codebook.order) {
            if i32::from(ps_indices.nlsf_indices[(_i + 1) as usize]) >= NLSF_QUANT_MAX_AMPLITUDE {
                ec_enc_icdf(
                    ps_range_enc,
                    2 * NLSF_QUANT_MAX_AMPLITUDE,
                    &self.nlsf_codebook.ec_icdf[ec_ix[_i as usize] as usize..],
                    8,
                );
                ec_enc_icdf(
                    ps_range_enc,
                    i32::from(ps_indices.nlsf_indices[(_i + 1) as usize])
                        - NLSF_QUANT_MAX_AMPLITUDE,
                    &NLSF_EXT_ICDF,
                    8,
                );
            } else if i32::from(ps_indices.nlsf_indices[(_i + 1) as usize])
                <= -NLSF_QUANT_MAX_AMPLITUDE
            {
                ec_enc_icdf(
                    ps_range_enc,
                    0,
                    &self.nlsf_codebook.ec_icdf[ec_ix[_i as usize] as usize..],
                    8,
                );
                ec_enc_icdf(
                    ps_range_enc,
                    -i32::from(ps_indices.nlsf_indices[(_i + 1) as usize])
                        - NLSF_QUANT_MAX_AMPLITUDE,
                    &NLSF_EXT_ICDF,
                    8,
                );
            } else {
                ec_enc_icdf(
                    ps_range_enc,
                    i32::from(ps_indices.nlsf_indices[(_i + 1) as usize])
                        + NLSF_QUANT_MAX_AMPLITUDE,
                    &self.nlsf_codebook.ec_icdf[ec_ix[_i as usize] as usize..],
                    8,
                );
            }
            _i += 1;
        }
        if self.nb_subfr == MAX_NB_SUBFR {
            ec_enc_icdf(
                ps_range_enc,
                i32::from(ps_indices.nlsf_interp_coef_q2),
                &NLSF_INTERPOLATION_FACTOR_ICDF,
                8,
            );
        }
        if i32::from(ps_indices.signal_type) == TYPE_VOICED {
            encode_absolute_lag_index = 1;
            if cond_coding == CODE_CONDITIONALLY && self.ec_prev_signal_type == TYPE_VOICED {
                delta_lag_index =
                    i32::from(ps_indices.lag_index) - i32::from(self.ec_prev_lag_index);
                if !(-(8)..=11).contains(&delta_lag_index) {
                    delta_lag_index = 0;
                } else {
                    delta_lag_index += 9;
                    encode_absolute_lag_index = 0;
                }
                ec_enc_icdf(ps_range_enc, delta_lag_index, &PITCH_DELTA_ICDF, 8);
            }
            if encode_absolute_lag_index != 0 {
                let pitch_high_bits: i32 = i32::from(ps_indices.lag_index) / (self.fs_khz >> 1);
                let pitch_low_bits: i32 = i32::from(ps_indices.lag_index)
                    - i32::from(pitch_high_bits as i16) * i32::from((self.fs_khz >> 1) as i16);
                ec_enc_icdf(ps_range_enc, pitch_high_bits, &PITCH_LAG_ICDF, 8);
                ec_enc_icdf(
                    ps_range_enc,
                    pitch_low_bits,
                    self.pitch_lag_low_bits_icdf,
                    8,
                );
            }
            self.ec_prev_lag_index = ps_indices.lag_index;
            ec_enc_icdf(
                ps_range_enc,
                i32::from(ps_indices.contour_index),
                self.pitch_contour_icdf,
                8,
            );
            ec_enc_icdf(
                ps_range_enc,
                i32::from(ps_indices.per_index),
                &LTP_PER_INDEX_ICDF,
                8,
            );
            k = 0;
            while k < self.nb_subfr as i32 {
                ec_enc_icdf(
                    ps_range_enc,
                    i32::from(ps_indices.ltp_index[k as usize]),
                    LTP_GAIN_ICDF_PTRS[ps_indices.per_index as usize],
                    8,
                );
                k += 1;
            }
            if cond_coding == CODE_INDEPENDENTLY {
                ec_enc_icdf(
                    ps_range_enc,
                    i32::from(ps_indices.ltp_scale_index),
                    &LTP_SCALE_ICDF,
                    8,
                );
            }
        }
        self.ec_prev_signal_type = i32::from(ps_indices.signal_type);
        ec_enc_icdf(ps_range_enc, i32::from(ps_indices.seed), &UNIFORM4_ICDF, 8);
    }
}

impl DecoderState {
    ///
    /// Decode side-information parameters from payload
    ///
    /// ```text
    /// ps_dec         _i/O   State
    /// ps_range_dec    _i/O   Compressor data structure
    /// frame_index    _i     Frame number
    /// decode_lbrr   _i     Flag indicating LBRR data is being decoded
    /// cond_coding    _i     The type of conditional coding to use
    /// ```
    /// Upstream C: silk/decode_indices.c:silk_decode_indices
    #[inline]
    pub(crate) fn decode_indices(
        &mut self,
        ps_range_dec: &mut EcDec<'_>,
        frame_index: i32,
        decode_lbrr: i32,
        cond_coding: i32,
    ) {
        /*******************************************/
        /* Decode signal type and quantizer offset */
        /*******************************************/
        let ix = if decode_lbrr != 0 || self.vad_flags[frame_index as usize] != 0 {
            ec_dec_icdf(ps_range_dec, &TYPE_OFFSET_VAD_ICDF, 8) + 2
        } else {
            ec_dec_icdf(ps_range_dec, &TYPE_OFFSET_NO_VAD_ICDF, 8)
        };
        self.indices.signal_type = (ix >> 1) as i8;
        self.indices.quant_offset_type = (ix & 1) as i8;

        /****************/
        /* Decode gains */
        /****************/
        /* First subframe */
        if cond_coding == CODE_CONDITIONALLY {
            /* Conditional coding */
            self.indices.gains_indices[0] = ec_dec_icdf(ps_range_dec, &DELTA_GAIN_ICDF, 8) as i8;
        } else {
            /* Independent coding, in two stages: MSB bits followed by 3 LSBs */
            self.indices.gains_indices[0] = (ec_dec_icdf(
                ps_range_dec,
                &GAIN_ICDF[self.indices.signal_type as usize],
                8,
            ) as i8)
                << 3;
            self.indices.gains_indices[0] += ec_dec_icdf(ps_range_dec, &UNIFORM8_ICDF, 8) as i8;
        }

        /* Remaining subframes */
        for _i in 1..self.nb_subfr {
            self.indices.gains_indices[_i] = ec_dec_icdf(ps_range_dec, &DELTA_GAIN_ICDF, 8) as i8;
        }

        /**********************/
        /* Decode LSF Indices */
        /**********************/
        self.indices.nlsf_indices[0] = ec_dec_icdf(
            ps_range_dec,
            &self.nlsf_codebook.cb1_icdf[((i32::from(self.indices.signal_type) >> 1)
                * i32::from(self.nlsf_codebook.n_vectors))
                as usize..],
            8,
        ) as i8;

        let mut ec_ix: [i16; 16] = [0; 16];
        self.nlsf_codebook.unpack(
            &mut ec_ix,
            &mut [0; 16],
            i32::from(self.indices.nlsf_indices[0]),
        );
        debug_assert_eq!(i32::from(self.nlsf_codebook.order), self.lpc_order as i32);
        for (_i, &ec_ix) in ec_ix
            .iter()
            .enumerate()
            .take(self.nlsf_codebook.order as usize)
        {
            let mut ix = ec_dec_icdf(
                ps_range_dec,
                &self.nlsf_codebook.ec_icdf[ec_ix as usize..],
                8,
            );
            if ix == 0 {
                ix -= ec_dec_icdf(ps_range_dec, &NLSF_EXT_ICDF, 8);
            } else if ix == 2 * NLSF_QUANT_MAX_AMPLITUDE {
                ix += ec_dec_icdf(ps_range_dec, &NLSF_EXT_ICDF, 8);
            }
            self.indices.nlsf_indices[_i + 1] = (ix - NLSF_QUANT_MAX_AMPLITUDE) as i8;
        }

        /* Decode LSF interpolation factor */
        if self.nb_subfr == MAX_NB_SUBFR {
            self.indices.nlsf_interp_coef_q2 =
                ec_dec_icdf(ps_range_dec, &NLSF_INTERPOLATION_FACTOR_ICDF, 8) as i8;
        } else {
            self.indices.nlsf_interp_coef_q2 = 4;
        }

        if i32::from(self.indices.signal_type) == TYPE_VOICED {
            /*********************/
            /* Decode pitch lags */
            /*********************/
            /* Get lag index */
            let mut decode_absolute_lag_index = true;
            if cond_coding == CODE_CONDITIONALLY && self.ec_prev_signal_type == TYPE_VOICED {
                /* Decode Delta index */
                let delta_lag_index =
                    i32::from(ec_dec_icdf(ps_range_dec, &PITCH_DELTA_ICDF, 8) as i16);
                if delta_lag_index > 0 {
                    let delta_lag_index = delta_lag_index - 9;
                    self.indices.lag_index =
                        (i32::from(self.ec_prev_lag_index) + delta_lag_index) as i16;
                    decode_absolute_lag_index = false;
                }
            }
            if decode_absolute_lag_index {
                /* Absolute decoding */
                self.indices.lag_index =
                    (i32::from(ec_dec_icdf(ps_range_dec, &PITCH_LAG_ICDF, 8) as i16)
                        * (self.fs_khz >> 1)) as i16;
                self.indices.lag_index = (i32::from(self.indices.lag_index)
                    + i32::from(ec_dec_icdf(ps_range_dec, self.pitch_lag_low_bits_icdf, 8) as i16))
                    as i16;
            }
            self.ec_prev_lag_index = self.indices.lag_index;

            /* Get countour index */
            self.indices.contour_index =
                ec_dec_icdf(ps_range_dec, self.pitch_contour_icdf, 8) as i8;

            /********************/
            /* Decode LTP gains */
            /********************/
            /* Decode per_index value */
            self.indices.per_index = ec_dec_icdf(ps_range_dec, &LTP_PER_INDEX_ICDF, 8) as i8;
            for k in 0..self.nb_subfr {
                self.indices.ltp_index[k] = ec_dec_icdf(
                    ps_range_dec,
                    LTP_GAIN_ICDF_PTRS[self.indices.per_index as usize],
                    8,
                ) as i8;
            }

            /**********************/
            /* Decode LTP scaling */
            /**********************/
            if cond_coding == CODE_INDEPENDENTLY {
                self.indices.ltp_scale_index = ec_dec_icdf(ps_range_dec, &LTP_SCALE_ICDF, 8) as i8;
            } else {
                self.indices.ltp_scale_index = 0;
            }
        }
        self.ec_prev_signal_type = i32::from(self.indices.signal_type);

        /***************/
        /* Decode seed */
        /***************/
        self.indices.seed = ec_dec_icdf(ps_range_dec, &UNIFORM4_ICDF, 8) as i8;
    }
}
