//! Arithmetic of the codecs.

use core::fmt::Debug;

use crate::{
    custom,
    error::Result,
    opus::{self, decoder::Input, multistream, projection},
};

/// The arithmetic of a codec.
///
/// [`Float`] is the default. Other crates cannot implement this trait.
#[allow(private_bounds, reason = "seals the trait")]
pub trait Arithmetic: Sealed + Copy + Debug + Send + Sync + 'static {}

/// Floating point, as in a default build of libopus.
#[derive(Clone, Copy, Debug)]
pub struct Float;

impl Arithmetic for Float {}

/// Declares the calls of [`Sealed`], and forwards those of [`Float`] to the methods of the codecs.
macro_rules! calls {
    ($($codec:ty { $($call:ident => $method:ident($($arg:ident: $ty:ty),*);)* })*) => {
        /// The encode and decode calls of an arithmetic.
        // An implementation has no type parameter, so this crate compiles the codecs. A generic
        // call would be compiled in the crate of the user, with the optimization level there.
        pub(crate) trait Sealed {
            $($(
                fn $call(codec: &mut $codec, $($arg: $ty),*) -> Result<usize>
                where
                    Self: Arithmetic;
            )*)*
        }

        impl Sealed for Float {
            $($(
                fn $call(codec: &mut $codec, $($arg: $ty),*) -> Result<usize> {
                    codec.$method($($arg),*)
                }
            )*)*
        }
    };
}

calls! {
    opus::Encoder<Self> {
        encode => encode_i16(pcm: &[i16], output: &mut [u8]);
        encode_float => encode_f32(pcm: &[f32], output: &mut [u8]);
        encode24 => encode_i24(pcm: &[i32], output: &mut [u8]);
    }
    opus::Decoder<Self> {
        decode => decode_i16(input: Input<'_>, pcm: &mut [i16]);
        decode_float => decode_f32(input: Input<'_>, pcm: &mut [f32]);
        decode24 => decode_i24(input: Input<'_>, pcm: &mut [i32]);
    }
    multistream::Encoder<Self> {
        multistream_encode => encode_i16(pcm: &[i16], output: &mut [u8]);
        multistream_encode_float => encode_f32(pcm: &[f32], output: &mut [u8]);
        multistream_encode24 => encode_i24(pcm: &[i32], output: &mut [u8]);
    }
    multistream::Decoder<Self> {
        multistream_decode => decode_i16(input: Input<'_>, pcm: &mut [i16]);
        multistream_decode_float => decode_f32(input: Input<'_>, pcm: &mut [f32]);
        multistream_decode24 => decode_i24(input: Input<'_>, pcm: &mut [i32]);
    }
    projection::encoder::Encoder<Self> {
        projection_encode => encode_i16(pcm: &[i16], output: &mut [u8]);
        projection_encode_float => encode_f32(pcm: &[f32], output: &mut [u8]);
        projection_encode24 => encode_i24(pcm: &[i32], output: &mut [u8]);
    }
    projection::decoder::Decoder<Self> {
        projection_decode => decode_i16(input: Input<'_>, pcm: &mut [i16]);
        projection_decode_float => decode_f32(input: Input<'_>, pcm: &mut [f32]);
        projection_decode24 => decode_i24(input: Input<'_>, pcm: &mut [i32]);
    }
    custom::Encoder<Self> {
        custom_encode => encode_i16(pcm: &[i16], output: &mut [u8]);
        custom_encode_float => encode_f32(pcm: &[f32], output: &mut [u8]);
        custom_encode24 => encode_i24(pcm: &[i32], output: &mut [u8]);
    }
    custom::Decoder<Self> {
        custom_decode => decode_i16(input: Input<'_>, pcm: &mut [i16]);
        custom_decode_float => decode_f32(input: Input<'_>, pcm: &mut [f32]);
        custom_decode24 => decode_i24(input: Input<'_>, pcm: &mut [i32]);
    }
}
