//! Error types for the Opus codec.
//!
//! See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__errorcodes.html>

use crate::enums::c_enum;

c_enum! {
    #[cfg(feature = "internals")]
    impl TryFrom<i32, Error = i32> else |code| code;
    /// Opus errors.
    ///
    /// Maps the upstream `OPUS_*` error constants to a Rust-idiomatic error enum.
    ///
    /// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__errorcodes.html>
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, thiserror::Error)]
    pub enum Error {
        /// One or more invalid/out of range arguments.
        #[error("invalid argument")]
        BadArg = -1,
        /// Not enough bytes allocated in the buffer.
        #[error("buffer too small")]
        BufferTooSmall = -2,
        /// The compressed data passed is corrupted.
        #[error("corrupted stream")]
        InvalidPacket = -4,
        /// An internal error was detected.
        #[error("internal error")]
        InternalError = -3,
        /// Invalid/unsupported request number.
        #[error("request not implemented")]
        Unimplemented = -5,
        /// An encoder or decoder structure is invalid or already freed.
        #[error("invalid state")]
        InvalidState = -6,
        /// Memory allocation has failed.
        #[error("memory allocation failed")]
        AllocFail = -7,
    }
}

impl Error {
    /// Returns the error for the negative status code of a ported C function.
    pub(crate) fn from_code(code: i32) -> Self {
        // A ported function returns only upstream's codes, so any other value is an internal bug.
        Self::from_i32(code).unwrap_or(Error::InternalError)
    }

    /// Returns the upstream status code of the error.
    pub(crate) fn code(self) -> i32 {
        self as i32
    }
}

/// A specialized [`Result`](std::result::Result) type for Opus operations.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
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
        fn assert_error<T: std::error::Error>() {}
        assert_error::<Error>();
    }

    #[test]
    fn error_code_is_copy() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<Error>();
    }
}
