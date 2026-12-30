//! Side information of a frame in the bitstream.
// Upstream C: `silk/encode_indices.c`
// Upstream C: `silk/decode_indices.c`
// Upstream C: `silk/tables_other.c`

use bytemuck::Zeroable;

use crate::{
    celt::range_coder::RangeCoder,
    silk::{
        constants::{
            MAX_NB_SUBFR, NLSF_QUANT_MAX_AMPLITUDE, OFFSET_UVH_Q10, OFFSET_UVL_Q10, OFFSET_VH_Q10,
            OFFSET_VL_Q10,
        },
        decoder_state::DecoderState,
        encoder_state::CommonEncoderState,
        fixed_point::smulbb,
        gains::{DELTA_GAIN_ICDF, GAIN_ICDF},
        ltp::{LTP_GAIN_ICDF_PTRS, LTP_PER_INDEX_ICDF},
        nlsf_tables::nlsf_codebook,
        pitch_lags::{
            PITCH_DELTA_ICDF, PITCH_LAG_ICDF, pitch_contour_icdf, pitch_lag_low_bits_icdf,
        },
    },
};

const LBRR_FLAGS_2_ICDF: [u8; 3] = [203, 150, 0];
const LBRR_FLAGS_3_ICDF: [u8; 7] = [215, 195, 166, 125, 110, 82, 0];

pub(crate) const LBRR_FLAGS_ICDF_PTR: [&[u8]; 2] = [&LBRR_FLAGS_2_ICDF, &LBRR_FLAGS_3_ICDF];

const LTP_SCALE_ICDF: [u8; 3] = [128, 64, 0];
const TYPE_OFFSET_VAD_ICDF: [u8; 4] = [232, 158, 10, 0];
const TYPE_OFFSET_NO_VAD_ICDF: [u8; 2] = [230, 0];
const NLSF_INTERPOLATION_FACTOR_ICDF: [u8; 5] = [243, 221, 192, 181, 0];

const QUANTIZATION_OFFSETS_Q10: [[i16; 2]; 2] = [
    [OFFSET_UVL_Q10 as i16, OFFSET_UVH_Q10 as i16],
    [OFFSET_VL_Q10 as i16, OFFSET_VH_Q10 as i16],
];

pub(crate) const LTP_SCALES_TABLE_Q14: [i16; 3] = [15565, 12288, 8192];
pub(crate) const UNIFORM4_ICDF: [u8; 4] = [192, 128, 64, 0];
pub(crate) const UNIFORM6_ICDF: [u8; 6] = [213, 171, 128, 85, 43, 0];
pub(crate) const UNIFORM8_ICDF: [u8; 8] = [224, 192, 160, 128, 96, 64, 32, 0];
const NLSF_EXT_ICDF: [u8; 7] = [100, 40, 16, 7, 3, 1, 0];

/// Signal type of a frame.
// Upstream C: silk/define.h:TYPE_VOICED
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Zeroable)]
#[repr(u8)]
pub enum SignalType {
    #[default]
    NoVoiceActivity,
    Unvoiced,
    Voiced,
}

/// Offset of the quantization levels from zero.
// Upstream C: silk/define.h:OFFSET_VL_Q10
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Zeroable)]
#[repr(u8)]
pub enum QuantOffsetType {
    #[default]
    Low,
    High,
}

/// Type of conditional coding of a frame.
// Upstream C: silk/define.h:CODE_INDEPENDENTLY
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CodingMode {
    Independently,
    IndependentlyNoLtpScaling,
    Conditionally,
}

/// Which copy of a frame the side information belongs to.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum FrameCopy {
    Primary,
    Lbrr,
}

// Upstream C: silk/structs.h:SideInfoIndices
#[derive(Copy, Clone, Debug, Default, Zeroable)]
#[repr(C)]
pub struct SideInfoIndices {
    pub gains_indices: [i8; 4],
    pub ltp_index: [i8; 4],
    pub nlsf_indices: [i8; 17],
    pub lag_index: i16,
    pub contour_index: i8,
    pub signal_type: SignalType,
    pub quant_offset_type: QuantOffsetType,
    pub nlsf_interp_coef_q2: i8,
    pub per_index: i8,
    pub ltp_scale_index: i8,
    pub seed: i8,
}

impl SideInfoIndices {
    /// Returns the quantization offset in Q10.
    #[must_use]
    pub(crate) fn quant_offset_q10(&self) -> i32 {
        i32::from(
            QUANTIZATION_OFFSETS_Q10[usize::from(self.signal_type == SignalType::Voiced)]
                [self.quant_offset_type as usize],
        )
    }
}

impl CommonEncoderState {
    // Upstream C: silk/encode_indices.c:silk_encode_indices
    pub(crate) fn encode_indices(
        &mut self,
        ps_range_enc: &mut RangeCoder<'_>,
        frame_index: usize,
        copy: FrameCopy,
        cond_coding: CodingMode,
    ) {
        let mut encode_absolute_lag_index: bool;
        let mut delta_lag_index: i32;
        let mut ec_ix: [i16; 16] = [0; 16];
        let mut pred_q8: [u8; 16] = [0; 16];
        let ps_indices: SideInfoIndices = if copy == FrameCopy::Lbrr {
            self.indices_lbrr[frame_index]
        } else {
            self.indices
        };
        let type_offset: i32 =
            2 * ps_indices.signal_type as i32 + ps_indices.quant_offset_type as i32;
        debug_assert!((0..6).contains(&type_offset));
        debug_assert!(copy == FrameCopy::Primary || type_offset >= 2);
        if copy == FrameCopy::Lbrr || type_offset >= 2 {
            ps_range_enc.encode_icdf(type_offset - 2, &TYPE_OFFSET_VAD_ICDF, 8);
        } else {
            ps_range_enc.encode_icdf(type_offset, &TYPE_OFFSET_NO_VAD_ICDF, 8);
        }
        if cond_coding == CodingMode::Conditionally {
            ps_range_enc.encode_icdf(
                i32::from(ps_indices.gains_indices[0_usize]),
                &DELTA_GAIN_ICDF,
                8,
            );
        } else {
            ps_range_enc.encode_icdf(
                i32::from(ps_indices.gains_indices[0_usize]) >> 3,
                &GAIN_ICDF[ps_indices.signal_type as usize],
                8,
            );
            ps_range_enc.encode_icdf(
                i32::from(ps_indices.gains_indices[0_usize]) & 7,
                &UNIFORM8_ICDF,
                8,
            );
        }
        for _i in 1..self.nb_subfr {
            ps_range_enc.encode_icdf(i32::from(ps_indices.gains_indices[_i]), &DELTA_GAIN_ICDF, 8);
        }
        let nlsf_codebook = nlsf_codebook(self.fs_khz);
        ps_range_enc.encode_icdf(
            i32::from(ps_indices.nlsf_indices[0_usize]),
            nlsf_codebook.stage1_icdf(ps_indices.signal_type),
            8,
        );
        nlsf_codebook.unpack(
            &mut ec_ix,
            &mut pred_q8,
            ps_indices.nlsf_indices[0] as usize,
        );
        debug_assert!(nlsf_codebook.order == self.predict_lpc_order);
        for _i in 0..nlsf_codebook.order {
            if i32::from(ps_indices.nlsf_indices[_i + 1]) >= NLSF_QUANT_MAX_AMPLITUDE {
                ps_range_enc.encode_icdf(
                    2 * NLSF_QUANT_MAX_AMPLITUDE,
                    &nlsf_codebook.ec_icdf[ec_ix[_i] as usize..],
                    8,
                );
                ps_range_enc.encode_icdf(
                    i32::from(ps_indices.nlsf_indices[_i + 1]) - NLSF_QUANT_MAX_AMPLITUDE,
                    &NLSF_EXT_ICDF,
                    8,
                );
            } else if i32::from(ps_indices.nlsf_indices[_i + 1]) <= -NLSF_QUANT_MAX_AMPLITUDE {
                ps_range_enc.encode_icdf(0, &nlsf_codebook.ec_icdf[ec_ix[_i] as usize..], 8);
                ps_range_enc.encode_icdf(
                    -i32::from(ps_indices.nlsf_indices[_i + 1]) - NLSF_QUANT_MAX_AMPLITUDE,
                    &NLSF_EXT_ICDF,
                    8,
                );
            } else {
                ps_range_enc.encode_icdf(
                    i32::from(ps_indices.nlsf_indices[_i + 1]) + NLSF_QUANT_MAX_AMPLITUDE,
                    &nlsf_codebook.ec_icdf[ec_ix[_i] as usize..],
                    8,
                );
            }
        }
        if self.nb_subfr == MAX_NB_SUBFR {
            ps_range_enc.encode_icdf(
                i32::from(ps_indices.nlsf_interp_coef_q2),
                &NLSF_INTERPOLATION_FACTOR_ICDF,
                8,
            );
        }
        if ps_indices.signal_type == SignalType::Voiced {
            encode_absolute_lag_index = true;
            if cond_coding == CodingMode::Conditionally
                && self.ec_prev_signal_type == SignalType::Voiced
            {
                delta_lag_index =
                    i32::from(ps_indices.lag_index) - i32::from(self.ec_prev_lag_index);
                if !(-(8)..=11).contains(&delta_lag_index) {
                    delta_lag_index = 0;
                } else {
                    delta_lag_index += 9;
                    encode_absolute_lag_index = false;
                }
                ps_range_enc.encode_icdf(delta_lag_index, &PITCH_DELTA_ICDF, 8);
            }
            if encode_absolute_lag_index {
                let half_fs_khz = self.fs_khz as i32 >> 1;
                let pitch_high_bits = i32::from(ps_indices.lag_index) / half_fs_khz;
                let pitch_low_bits =
                    i32::from(ps_indices.lag_index) - smulbb(pitch_high_bits, half_fs_khz);
                ps_range_enc.encode_icdf(pitch_high_bits, &PITCH_LAG_ICDF, 8);
                ps_range_enc.encode_icdf(pitch_low_bits, pitch_lag_low_bits_icdf(self.fs_khz), 8);
            }
            self.ec_prev_lag_index = ps_indices.lag_index;
            ps_range_enc.encode_icdf(
                i32::from(ps_indices.contour_index),
                pitch_contour_icdf(self.fs_khz, self.nb_subfr),
                8,
            );
            ps_range_enc.encode_icdf(i32::from(ps_indices.per_index), &LTP_PER_INDEX_ICDF, 8);
            for k in 0..self.nb_subfr {
                ps_range_enc.encode_icdf(
                    i32::from(ps_indices.ltp_index[k]),
                    LTP_GAIN_ICDF_PTRS[ps_indices.per_index as usize],
                    8,
                );
            }
            if cond_coding == CodingMode::Independently {
                ps_range_enc.encode_icdf(i32::from(ps_indices.ltp_scale_index), &LTP_SCALE_ICDF, 8);
            }
        }
        self.ec_prev_signal_type = ps_indices.signal_type;
        ps_range_enc.encode_icdf(i32::from(ps_indices.seed), &UNIFORM4_ICDF, 8);
    }
}

impl DecoderState {
    /// Decodes side-information parameters from payload to `self.indices`.
    ///
    /// `frame_index` is the position of the frame in the packet.
    // Upstream C: silk/decode_indices.c:silk_decode_indices
    #[inline]
    pub(crate) fn decode_indices(
        &mut self,
        ps_range_dec: &mut RangeCoder<'_>,
        frame_index: usize,
        copy: FrameCopy,
        cond_coding: CodingMode,
    ) {
        /*******************************************/
        /* Decode signal type and quantizer offset */
        /*******************************************/
        let ix = if copy == FrameCopy::Lbrr || self.vad_flags[frame_index] {
            ps_range_dec.decode_icdf(&TYPE_OFFSET_VAD_ICDF, 8) + 2
        } else {
            ps_range_dec.decode_icdf(&TYPE_OFFSET_NO_VAD_ICDF, 8)
        };
        self.indices.signal_type = match ix >> 1 {
            0 => SignalType::NoVoiceActivity,
            1 => SignalType::Unvoiced,
            _ => SignalType::Voiced,
        };
        self.indices.quant_offset_type = if ix & 1 == 0 {
            QuantOffsetType::Low
        } else {
            QuantOffsetType::High
        };

        /****************/
        /* Decode gains */
        /****************/
        /* First subframe */
        if cond_coding == CodingMode::Conditionally {
            /* Conditional coding */
            self.indices.gains_indices[0] = ps_range_dec.decode_icdf(&DELTA_GAIN_ICDF, 8) as i8;
        } else {
            /* Independent coding, in two stages: MSB bits followed by 3 LSBs */
            self.indices.gains_indices[0] =
                (ps_range_dec.decode_icdf(&GAIN_ICDF[self.indices.signal_type as usize], 8) as i8)
                    << 3;
            self.indices.gains_indices[0] += ps_range_dec.decode_icdf(&UNIFORM8_ICDF, 8) as i8;
        }

        /* Remaining subframes */
        for _i in 1..self.nb_subfr {
            self.indices.gains_indices[_i] = ps_range_dec.decode_icdf(&DELTA_GAIN_ICDF, 8) as i8;
        }

        /**********************/
        /* Decode LSF Indices */
        /**********************/
        let nlsf_codebook = nlsf_codebook(self.fs_khz);
        self.indices.nlsf_indices[0] =
            ps_range_dec.decode_icdf(nlsf_codebook.stage1_icdf(self.indices.signal_type), 8) as i8;

        let mut ec_ix: [i16; 16] = [0; 16];
        nlsf_codebook.unpack(
            &mut ec_ix,
            &mut [0; 16],
            self.indices.nlsf_indices[0] as usize,
        );
        debug_assert_eq!(nlsf_codebook.order, self.lpc_order);
        for (_i, &ec_ix) in ec_ix.iter().enumerate().take(nlsf_codebook.order) {
            let mut ix = ps_range_dec.decode_icdf(&nlsf_codebook.ec_icdf[ec_ix as usize..], 8);
            if ix == 0 {
                ix -= ps_range_dec.decode_icdf(&NLSF_EXT_ICDF, 8);
            } else if ix == 2 * NLSF_QUANT_MAX_AMPLITUDE {
                ix += ps_range_dec.decode_icdf(&NLSF_EXT_ICDF, 8);
            }
            self.indices.nlsf_indices[_i + 1] = (ix - NLSF_QUANT_MAX_AMPLITUDE) as i8;
        }

        /* Decode LSF interpolation factor */
        if self.nb_subfr == MAX_NB_SUBFR {
            self.indices.nlsf_interp_coef_q2 =
                ps_range_dec.decode_icdf(&NLSF_INTERPOLATION_FACTOR_ICDF, 8) as i8;
        } else {
            self.indices.nlsf_interp_coef_q2 = 4;
        }

        if self.indices.signal_type == SignalType::Voiced {
            /*********************/
            /* Decode pitch lags */
            /*********************/
            /* Get lag index */
            let mut decode_absolute_lag_index = true;
            if cond_coding == CodingMode::Conditionally
                && self.ec_prev_signal_type == SignalType::Voiced
            {
                /* Decode Delta index */
                let delta_lag_index =
                    i32::from(ps_range_dec.decode_icdf(&PITCH_DELTA_ICDF, 8) as i16);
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
                    (i32::from(ps_range_dec.decode_icdf(&PITCH_LAG_ICDF, 8) as i16)
                        * (self.fs_khz as i32 >> 1)) as i16;
                self.indices.lag_index = (i32::from(self.indices.lag_index)
                    + i32::from(
                        ps_range_dec.decode_icdf(pitch_lag_low_bits_icdf(self.fs_khz), 8) as i16,
                    )) as i16;
            }
            self.ec_prev_lag_index = self.indices.lag_index;

            /* Get contour index */
            self.indices.contour_index =
                ps_range_dec.decode_icdf(pitch_contour_icdf(self.fs_khz, self.nb_subfr), 8) as i8;

            /********************/
            /* Decode LTP gains */
            /********************/
            /* Decode per_index value */
            self.indices.per_index = ps_range_dec.decode_icdf(&LTP_PER_INDEX_ICDF, 8) as i8;
            for k in 0..self.nb_subfr {
                self.indices.ltp_index[k] = ps_range_dec
                    .decode_icdf(LTP_GAIN_ICDF_PTRS[self.indices.per_index as usize], 8)
                    as i8;
            }

            /**********************/
            /* Decode LTP scaling */
            /**********************/
            if cond_coding == CodingMode::Independently {
                self.indices.ltp_scale_index = ps_range_dec.decode_icdf(&LTP_SCALE_ICDF, 8) as i8;
            } else {
                self.indices.ltp_scale_index = 0;
            }
        }
        self.ec_prev_signal_type = self.indices.signal_type;

        /***************/
        /* Decode seed */
        /***************/
        self.indices.seed = ps_range_dec.decode_icdf(&UNIFORM4_ICDF, 8) as i8;
    }
}
