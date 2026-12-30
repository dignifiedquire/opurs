//! The parts of the SILK state that the encoder and the decoder have.

use opurs::internals::{
    Arch,
    frame_analysis::{ResamplerState, SideInfoIndices},
};

use super::fields::Fields;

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

/// A field with one or more numbers.
pub(crate) trait Values {
    fn push(&self, field: &'static str, fields: &mut Fields);
}

macro_rules! impl_values {
    ($($integer:ty)*) => {$(
        impl Values for $integer {
            fn push(&self, field: &'static str, fields: &mut Fields) {
                fields.push_ints(field, &[i32::try_from(*self).expect("a small number")]);
            }
        }
    )*};
}

impl_values! { bool i8 i16 i32 u8 u32 usize }

impl Values for Arch {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        self.level().push(field, fields);
    }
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

impl Values for f32 {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        fields.push_floats(field, &[*self]);
    }
}

impl<T: Values, const N: usize> Values for [T; N] {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        for value in self {
            value.push(field, fields);
        }
    }
}

/// Implements [`Values`] for a struct of opurs and its counterpart in C.
///
/// The patterns have every field of both structs, so a new one does not compile until it is here.
macro_rules! compare_structs {
    ($rust:ty, $c:ty {
        $($field:ident),*
        $(; enums $($enumeration:ident),*)?
        $(; only in C $($c_only:ident),*)?
        $(; private in opurs $rest:tt)?
    }) => {
        impl Values for $rust {
            fn push(&self, _: &'static str, fields: &mut Fields) {
                let Self { $($field,)* $($($enumeration,)*)? $($rest)? } = self;
                $($field.push(stringify!($field), fields);)*
                $($((*$enumeration as i32).push(stringify!($enumeration), fields);)*)?
            }
        }

        impl Values for $c {
            fn push(&self, _: &'static str, fields: &mut Fields) {
                let Self { $($field,)* $($($enumeration,)*)? $($($c_only: _),*)? } = self;
                $($field.push(stringify!($field), fields);)*
                $($(i32::from(*$enumeration).push(stringify!($enumeration), fields);)*)?
            }
        }
    };
}

pub(crate) use compare_structs;

compare_structs!(SideInfoIndices, CIndices {
    gains_indices, ltp_index, nlsf_indices, lag_index, contour_index, nlsf_interp_coef_q2,
    per_index, ltp_scale_index, seed;
    enums signal_type, quant_offset_type
});
