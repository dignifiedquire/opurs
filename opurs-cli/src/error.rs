//! The errors that end the work on a file.

use std::io;

#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error("{0}")]
    Read(#[from] io::Error),
    #[error("cannot write the output: {0}")]
    Write(#[source] io::Error),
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
}
