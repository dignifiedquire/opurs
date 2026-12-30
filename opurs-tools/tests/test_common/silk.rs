//! The parts of the SILK state that the encoder and the decoder have.

use opurs::internals::frame_analysis::{ResamplerState, SideInfoIndices};

use super::fields::{Fields, Values, compare_structs};

// Upstream C: silk/structs.h:SideInfoIndices
#[repr(C)]
pub(crate) struct CIndices {
    gains_indices: [i8; 4],
    ltp_index: [i8; 4],
    nlsf_indices: [i8; 17],
    lag_index: i16,
    contour_index: i8,
    signal_type: i8,
    quant_offset_type: i8,
    nlsf_interp_coef_q2: i8,
    per_index: i8,
    ltp_scale_index: i8,
    seed: i8,
}

// Upstream C: silk/resampler_structs.h:silk_resampler_state_struct
#[repr(C)]
pub(crate) struct CResampler {
    s_iir: [i32; 6],
    s_fir: [i32; 36],
    delay_buf: [i16; 96],
    resampler_function: i32,
    batch_size: i32,
    inv_ratio_q16: i32,
    fir_order: i32,
    fir_fracs: i32,
    fs_in_khz: i32,
    fs_out_khz: i32,
    input_delay: i32,
    coefs: *const i16,
}

impl Values for ResamplerState {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        (*self == Self::default()).push(field, fields);
    }
}

impl Values for CResampler {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        let Self {
            s_iir,
            s_fir,
            delay_buf,
            resampler_function,
            batch_size,
            inv_ratio_q16,
            fir_order,
            fir_fracs,
            fs_in_khz,
            fs_out_khz,
            input_delay,
            coefs,
        } = self;
        let settings = [
            *resampler_function,
            *batch_size,
            *inv_ratio_q16,
            *fir_order,
            *fir_fracs,
            *fs_in_khz,
            *fs_out_khz,
            *input_delay,
        ];
        let is_new = *s_iir == [0; 6]
            && *s_fir == [0; 36]
            && *delay_buf == [0; 96]
            && settings == [0; 8]
            && coefs.is_null();
        is_new.push(field, fields);
    }
}

compare_structs!(SideInfoIndices, CIndices {
    gains_indices, ltp_index, nlsf_indices, lag_index, contour_index, nlsf_interp_coef_q2,
    per_index, ltp_scale_index, seed;
    enums signal_type, quant_offset_type
});
