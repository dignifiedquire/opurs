//! The functions of libopus with each arithmetic.
//!
//! Another arithmetic needs an implementation of [`Reference`], a module in `arithmetic_tests!` of
//! `tests/test_common/mod.rs`, and a call of `run` in `run_vectors2` and in the fuzz targets.

use std::ffi::c_void;

use libopus_sys::{
    self as c, OpusCustomDecoder, OpusCustomEncoder, OpusCustomMode, OpusDecoder, OpusEncoder,
    OpusMSDecoder, OpusMSEncoder,
};
use opurs::{Arithmetic, Float};

/// An arithmetic of opurs with the builds of C that use the same one.
pub trait Reference: Arithmetic {
    /// The arithmetic, for code that has only its type.
    const VALUE: Self;
    /// The functions of the standard codecs.
    const C: &'static Library;
    /// The functions of the custom codecs.
    const CUSTOM_C: &'static CustomLibrary;
    /// The sample rates in Hz that both support.
    const SAMPLE_RATES: &'static [i32];
    /// Whether the features with neural networks support it. Then `C` is [`Library::FLOAT`].
    const HAS_NEURAL: bool;
}

impl Reference for Float {
    const VALUE: Self = Self;
    const C: &'static Library = &Library::FLOAT;
    const CUSTOM_C: &'static CustomLibrary = &CustomLibrary::FLOAT;
    #[cfg(not(feature = "qext"))]
    const SAMPLE_RATES: &'static [i32] = &[8000, 12000, 16000, 24000, 48000];
    #[cfg(feature = "qext")]
    const SAMPLE_RATES: &'static [i32] = &[8000, 12000, 16000, 24000, 48000, 96000];
    const HAS_NEURAL: bool = true;
}

/// Declares a table of C functions and its value for each build of C.
// The functions of the float library come from `libopus_sys`, so the compiler compares the
// declarations with those of bindgen.
macro_rules! library {
    (
        $(#[$attribute:meta])*
        pub struct $library:ident {
            $(fn $function:ident $arguments:tt $(-> $result:ty)?;)*
        }
    ) => {
        $(#[$attribute])*
        #[derive(Clone, Copy, Debug)]
        pub struct $library {
            $(
                #[doc = concat!("`", stringify!($function), "`.")]
                pub $function: unsafe extern "C" fn $arguments $(-> $result)?,
            )*
        }

        impl $library {
            /// The build with floating-point arithmetic.
            pub const FLOAT: Self = Self { $($function: c::$function,)* };
            /// The build in fixed point with 24-bit samples.
            #[cfg(feature = "fixed-point")]
            pub const FIXED24: Self =
                library!(@prefix "fixed24_" $(fn $function $arguments $(-> $result)?;)*);
            /// The build in fixed point with 16-bit samples.
            #[cfg(feature = "fixed-point")]
            pub const FIXED16: Self =
                library!(@prefix "fixed16_" $(fn $function $arguments $(-> $result)?;)*);
        }
    };
    (@prefix $prefix:literal $(fn $function:ident $arguments:tt $(-> $result:ty)?;)*) => {{
        unsafe extern "C" {
            $(
                #[link_name = concat!($prefix, stringify!($function))]
                fn $function $arguments $(-> $result)?;
            )*
        }
        Self { $($function,)* }
    }};
}

library! {
    /// The functions of a build of C that create and use the standard codecs.
    ///
    /// Only the build that created a codec may use it.
    pub struct Library {
        fn opus_encoder_create(
            rate: i32, channels: i32, application: i32, error: *mut i32,
        ) -> *mut OpusEncoder;
        fn opus_encoder_ctl(st: *mut OpusEncoder, request: i32, ...) -> i32;
        fn opus_encoder_destroy(st: *mut OpusEncoder);
        fn opus_encode(
            st: *mut OpusEncoder, pcm: *const i16, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;
        fn opus_encode24(
            st: *mut OpusEncoder, pcm: *const i32, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;
        fn opus_encode_float(
            st: *mut OpusEncoder, pcm: *const f32, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;

        fn opus_decoder_create(rate: i32, channels: i32, error: *mut i32) -> *mut OpusDecoder;
        fn opus_decoder_ctl(st: *mut OpusDecoder, request: i32, ...) -> i32;
        fn opus_decoder_destroy(st: *mut OpusDecoder);
        fn opus_decoder_get_nb_samples(st: *const OpusDecoder, data: *const u8, len: i32) -> i32;
        fn opus_decode(
            st: *mut OpusDecoder, data: *const u8, len: i32, pcm: *mut i16, frame_size: i32,
            fec: i32,
        ) -> i32;
        fn opus_decode24(
            st: *mut OpusDecoder, data: *const u8, len: i32, pcm: *mut i32, frame_size: i32,
            fec: i32,
        ) -> i32;
        fn opus_decode_float(
            st: *mut OpusDecoder, data: *const u8, len: i32, pcm: *mut f32, frame_size: i32,
            fec: i32,
        ) -> i32;

        fn opus_multistream_encoder_create(
            rate: i32, channels: i32, streams: i32, coupled_streams: i32, mapping: *const u8,
            application: i32, error: *mut i32,
        ) -> *mut OpusMSEncoder;
        fn opus_multistream_surround_encoder_create(
            rate: i32, channels: i32, mapping_family: i32, streams: *mut i32,
            coupled_streams: *mut i32, mapping: *mut u8, application: i32, error: *mut i32,
        ) -> *mut OpusMSEncoder;
        fn opus_multistream_encoder_ctl(st: *mut OpusMSEncoder, request: i32, ...) -> i32;
        fn opus_multistream_encoder_destroy(st: *mut OpusMSEncoder);
        fn opus_multistream_encode(
            st: *mut OpusMSEncoder, pcm: *const i16, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;
        fn opus_multistream_encode24(
            st: *mut OpusMSEncoder, pcm: *const i32, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;
        fn opus_multistream_encode_float(
            st: *mut OpusMSEncoder, pcm: *const f32, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;

        fn opus_multistream_decoder_create(
            rate: i32, channels: i32, streams: i32, coupled_streams: i32, mapping: *const u8,
            error: *mut i32,
        ) -> *mut OpusMSDecoder;
        fn opus_multistream_decoder_ctl(st: *mut OpusMSDecoder, request: i32, ...) -> i32;
        fn opus_multistream_decoder_destroy(st: *mut OpusMSDecoder);
        fn opus_multistream_decode(
            st: *mut OpusMSDecoder, data: *const u8, len: i32, pcm: *mut i16, frame_size: i32,
            fec: i32,
        ) -> i32;
        fn opus_multistream_decode24(
            st: *mut OpusMSDecoder, data: *const u8, len: i32, pcm: *mut i32, frame_size: i32,
            fec: i32,
        ) -> i32;
        fn opus_multistream_decode_float(
            st: *mut OpusMSDecoder, data: *const u8, len: i32, pcm: *mut f32, frame_size: i32,
            fec: i32,
        ) -> i32;

        fn opus_projection_ambisonics_encoder_create(
            rate: i32, channels: i32, mapping_family: i32, streams: *mut i32,
            coupled_streams: *mut i32, application: i32, error: *mut i32,
        ) -> *mut c_void;
        fn opus_projection_encoder_ctl(st: *mut c_void, request: i32, ...) -> i32;
        fn opus_projection_encoder_destroy(st: *mut c_void);
        fn opus_projection_encode(
            st: *mut c_void, pcm: *const i16, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;
        fn opus_projection_encode24(
            st: *mut c_void, pcm: *const i32, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;
        fn opus_projection_encode_float(
            st: *mut c_void, pcm: *const f32, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;

        fn opus_projection_decoder_create(
            rate: i32, channels: i32, streams: i32, coupled_streams: i32, matrix: *mut u8,
            matrix_len: i32, error: *mut i32,
        ) -> *mut c_void;
        fn opus_projection_decoder_ctl(st: *mut c_void, request: i32, ...) -> i32;
        fn opus_projection_decoder_destroy(st: *mut c_void);
        fn opus_projection_decode(
            st: *mut c_void, data: *const u8, len: i32, pcm: *mut i16, frame_size: i32, fec: i32,
        ) -> i32;
        fn opus_projection_decode24(
            st: *mut c_void, data: *const u8, len: i32, pcm: *mut i32, frame_size: i32, fec: i32,
        ) -> i32;
        fn opus_projection_decode_float(
            st: *mut c_void, data: *const u8, len: i32, pcm: *mut f32, frame_size: i32, fec: i32,
        ) -> i32;
    }
}

// Some builds of the float library have no custom codecs, so a program that links these functions
// needs the others.
library! {
    /// The functions of a build of C that create and use the custom codecs.
    ///
    /// Only the build that created a mode or codec may use it.
    pub struct CustomLibrary {
        fn opus_custom_mode_create(
            rate: i32, frame_size: i32, error: *mut i32,
        ) -> *mut OpusCustomMode;

        fn opus_custom_encoder_create(
            mode: *const OpusCustomMode, channels: i32, error: *mut i32,
        ) -> *mut OpusCustomEncoder;
        fn opus_custom_encoder_ctl(st: *mut OpusCustomEncoder, request: i32, ...) -> i32;
        fn opus_custom_encoder_destroy(st: *mut OpusCustomEncoder);
        fn opus_custom_encode(
            st: *mut OpusCustomEncoder, pcm: *const i16, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;
        fn opus_custom_encode24(
            st: *mut OpusCustomEncoder, pcm: *const i32, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;
        fn opus_custom_encode_float(
            st: *mut OpusCustomEncoder, pcm: *const f32, frame_size: i32, data: *mut u8, len: i32,
        ) -> i32;

        fn opus_custom_decoder_create(
            mode: *const OpusCustomMode, channels: i32, error: *mut i32,
        ) -> *mut OpusCustomDecoder;
        fn opus_custom_decoder_ctl(st: *mut OpusCustomDecoder, request: i32, ...) -> i32;
        fn opus_custom_decoder_destroy(st: *mut OpusCustomDecoder);
        fn opus_custom_decode(
            st: *mut OpusCustomDecoder, data: *const u8, len: i32, pcm: *mut i16, frame_size: i32,
        ) -> i32;
        fn opus_custom_decode24(
            st: *mut OpusCustomDecoder, data: *const u8, len: i32, pcm: *mut i32, frame_size: i32,
        ) -> i32;
        fn opus_custom_decode_float(
            st: *mut OpusCustomDecoder, data: *const u8, len: i32, pcm: *mut f32, frame_size: i32,
        ) -> i32;
    }
}
