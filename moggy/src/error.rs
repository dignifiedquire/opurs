//! Errors.

use thiserror::Error;

/// A gap in the data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("there is a gap in the data")]
pub struct Hole;

/// Too little memory for the data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("out of memory")]
pub struct OutOfMemory;

/// More bytes than a [`PageSync`](crate::PageSync) can hold, or too little memory for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("the buffer is full")]
pub struct BufferFull;

/// A header and a body that do not belong together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("the lengths of the header and the body differ from the segment table")]
pub struct InvalidPage;

/// The reason why a stream refuses a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PushPageError {
    /// The serial number of the page did not match the serial number of the bitstream.
    #[error("the page belongs to another stream")]
    WrongSerial,
    /// The page version was incorrect. In the current version of Ogg, it is always 0.
    #[error("the version of the page is unknown")]
    UnsupportedVersion,
    /// The memory ran out.
    #[error(transparent)]
    OutOfMemory(#[from] OutOfMemory),
}

/// The reason why a [`BitWriter`](crate::BitWriter) has stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum BitWriteError {
    /// More than 32 bits for one word, more than the source has, or an end behind the buffer.
    #[error("too many bits")]
    TooManyBits,
    /// The memory ran out.
    #[error(transparent)]
    OutOfMemory(#[from] OutOfMemory),
}
