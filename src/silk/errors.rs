//! Errors of the SILK encoder and decoder.

/// Reason the SILK code rejects its input or its settings.
///
/// Upstream C: silk/errors.h:SILK_NO_ERROR
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SilkError {
    #[error("invalid number of samples")]
    SampleCount,
    #[error("unsupported sample rate")]
    SampleRate,
    #[error("unsupported packet duration")]
    PacketDuration,
    #[error("invalid packet loss percentage")]
    PacketLoss,
    #[error("invalid complexity")]
    Complexity,
    #[error("invalid number of channels")]
    ChannelCount,
}
