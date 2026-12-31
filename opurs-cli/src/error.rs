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
    #[error("the codec failed: {0}")]
    Codec(#[from] opurs::Error),
    #[error("this is no WAV or FLAC file, and raw samples need `--raw`")]
    NoWav,
    #[error("the format chunk of the WAV file is missing or invalid")]
    WavFormat,
    #[error("the WAV file has no audio data")]
    WavData,
    #[error("WAV files with {1} bits in format {0} are not supported")]
    SampleFormat(u16, u16),
    #[error("the metadata of the FLAC file is invalid")]
    FlacMetadata,
    #[error("FLAC files with {0} bits are not supported")]
    FlacBits(u8),
    #[error("FLAC files with {0} are not supported")]
    FlacFeature(&'static str),
    #[error("a sample rate of {0} Hz is not supported")]
    InputRate(u32),
    #[error("the input has {0} channels, but it needs 1 to 255")]
    InputChannels(u16),
    #[error("{0} channels need `--downmix-mono`, because only up to 8 have known speakers")]
    TooManyChannels(u16),
    #[error("the bitrate must be at least 0.5 kbit/s, and at most 1024 kbit/s for each channel")]
    Bitrate,
    #[error("the tags and the padding need more than 120 MiB")]
    TagsLen,
}
