//! Error types for the Opus codec.

use core::result;

use crate::enums::c_enum;

c_enum! {
    #[cfg(feature = "__internals")]
    impl TryFrom<i32, Error = i32> else |code| code;
    /// An error of an Opus call, one per upstream `OPUS_*` error code.
    ///
    /// Its [`Display`](core::fmt::Display) implementation converts an Opus error code
    /// into a human readable string.
    ///
    /// A decoder can conceal a packet it rejects as a lost one, and go on with the
    /// next packet.
    #[doc(alias = "opus_strerror")]
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, thiserror::Error)]
    #[non_exhaustive]
    pub enum Error {
        /// One or more invalid/out of range arguments.
        ///
        /// An encode or decode call returns it for PCM without a valid frame size.
        #[doc(alias = "OPUS_BAD_ARG")]
        #[error("invalid argument")]
        BadArg = -1,
        /// Not enough bytes allocated in the buffer.
        ///
        /// PCM for 120 ms, the longest packet, always suffices for a decode call.
        #[doc(alias = "OPUS_BUFFER_TOO_SMALL")]
        #[error("buffer too small")]
        BufferTooSmall = -2,
        /// The compressed data passed is corrupted.
        #[doc(alias = "OPUS_INVALID_PACKET")]
        #[error("corrupted stream")]
        InvalidPacket = -4,
        /// An internal error was detected.
        #[doc(alias = "OPUS_INTERNAL_ERROR")]
        #[error("internal error")]
        InternalError = -3,
        /// The operation is not supported.
        ///
        /// Surround encoders return it for a channel count without a layout, projection
        /// encoders for an Ambisonics order without a matrix, and DRED decoders until a
        /// model is loaded.
        #[doc(alias = "OPUS_UNIMPLEMENTED")]
        #[error("request not implemented")]
        Unimplemented = -5,
        /// An encoder or decoder structure is invalid. No call of this crate returns it.
        #[doc(alias = "OPUS_INVALID_STATE")]
        #[error("invalid state")]
        InvalidState = -6,
        /// Memory allocation has failed.
        ///
        /// The calls with a vector as their result, such as
        /// [`Encoder::encode_vec`](crate::Encoder::encode_vec), return it if the system has no
        /// memory for their output.
        #[doc(alias = "OPUS_ALLOC_FAIL")]
        #[error("memory allocation failed")]
        AllocFail = -7,
    }
}

/// A [`Result`](core::result::Result) with an [`Error`].
pub type Result<T> = result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use alloc::format;
    use core::error;

    use super::*;

    #[test]
    fn error_codes_are_those_of_upstream() {
        assert_eq!(Error::BadArg as i32, -1);
        assert_eq!(Error::BufferTooSmall as i32, -2);
        assert_eq!(Error::InternalError as i32, -3);
        assert_eq!(Error::InvalidPacket as i32, -4);
        assert_eq!(Error::Unimplemented as i32, -5);
        assert_eq!(Error::InvalidState as i32, -6);
        assert_eq!(Error::AllocFail as i32, -7);
    }

    #[cfg(feature = "__internals")]
    #[test]
    fn error_code_from_unknown_values() {
        for code in [0, 1, -8, -100, i32::MIN] {
            assert_eq!(Error::try_from(code), Err(code));
        }
    }

    #[cfg(feature = "__internals")]
    #[test]
    fn error_code_roundtrip() {
        let errors = [
            Error::BadArg,
            Error::BufferTooSmall,
            Error::InternalError,
            Error::InvalidPacket,
            Error::Unimplemented,
            Error::InvalidState,
            Error::AllocFail,
        ];
        for error in errors {
            assert_eq!(Error::try_from(i32::from(error)), Ok(error));
        }
    }

    #[test]
    fn error_code_display() {
        assert_eq!(format!("{}", Error::BadArg), "invalid argument");
        assert_eq!(format!("{}", Error::BufferTooSmall), "buffer too small");
    }

    #[test]
    fn error_code_is_std_error() {
        fn assert_error<T: error::Error>() {}
        assert_error::<Error>();
    }

    #[test]
    fn error_code_is_copy() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<Error>();
    }
}
