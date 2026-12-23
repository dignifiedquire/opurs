//! Error types for the Opus codec.
//!
//! See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__errorcodes.html>

use std::result;

use crate::enums::c_enum;

c_enum! {
    #[cfg(feature = "internals")]
    impl TryFrom<i32, Error = i32> else |code| code;
    /// An error of an Opus call, one per upstream `OPUS_*` error code.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, thiserror::Error)]
    pub enum Error {
        /// An argument is invalid or out of range.
        #[error("invalid argument")]
        BadArg = -1,
        /// An output buffer is too small.
        #[error("buffer too small")]
        BufferTooSmall = -2,
        /// A packet is malformed.
        #[error("corrupted stream")]
        InvalidPacket = -4,
        /// The codec detected an internal error.
        #[error("internal error")]
        InternalError = -3,
        /// The operation is not supported.
        #[error("request not implemented")]
        Unimplemented = -5,
        /// A codec state is invalid.
        #[error("invalid state")]
        InvalidState = -6,
        /// A projection encoder has no matrix for the channel count or mapping family.
        #[error("memory allocation failed")]
        AllocFail = -7,
    }
}

impl Error {
    /// Returns the error for the negative status code of a ported C function.
    #[must_use]
    pub(crate) fn from_code(code: i32) -> Self {
        // A ported function returns only upstream's codes, so any other value is an internal bug.
        Self::from_i32(code).unwrap_or(Self::InternalError)
    }

    /// Returns the upstream status code of the error.
    #[must_use]
    pub(crate) fn code(self) -> i32 {
        self as i32
    }
}

/// A [`Result`](std::result::Result) with an [`Error`].
pub type Result<T> = result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use std::error;

    use super::*;

    #[test]
    fn error_code_from_known_values() {
        assert_eq!(Error::from_code(-1), Error::BadArg);
        assert_eq!(Error::from_code(-2), Error::BufferTooSmall);
        assert_eq!(Error::from_code(-3), Error::InternalError);
        assert_eq!(Error::from_code(-4), Error::InvalidPacket);
        assert_eq!(Error::from_code(-5), Error::Unimplemented);
        assert_eq!(Error::from_code(-6), Error::InvalidState);
        assert_eq!(Error::from_code(-7), Error::AllocFail);
    }

    #[test]
    fn error_code_from_unknown_values() {
        for code in [0, 1, -8, -100, i32::MIN] {
            assert_eq!(Error::from_code(code), Error::InternalError);
            #[cfg(feature = "internals")]
            assert_eq!(Error::try_from(code), Err(code));
        }
    }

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
            assert_eq!(Error::from_code(error.code()), error);
            #[cfg(feature = "internals")]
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
