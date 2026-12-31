//! The errors that end the work on a file.

use std::io;

#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error("{0}")]
    Read(#[from] io::Error),
    #[error("cannot write the output: {0}")]
    Write(#[source] io::Error),
    #[error("the input and the output are the same file")]
    SameFile,
    #[error("no Opus stream found")]
    NoStream,
    #[error("the identification header is invalid")]
    Head,
    #[error("version {0} of the file format is unknown")]
    Version(u8),
    #[error("channel mapping family {0} is unknown")]
    Family(u8),
    #[error("the comment header is missing or invalid")]
    Tags,
    #[error("channel mapping family {0} has no fixed speakers, so it cannot be decoded")]
    NoSpeakers(u8),
    #[error("the first position is missing or too small")]
    Position,
    #[error("no audio found")]
    NoAudio,
    #[error("the number of channels changes from {0} to {1}, which needs `--force-stereo`")]
    Channels(u8, u8),
    #[error("the decoder failed: {0}")]
    Decoder(#[from] opurs::Error),
}
