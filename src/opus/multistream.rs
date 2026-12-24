//! Multistream Opus: several streams in one packet.

pub(crate) mod decoder;
pub(crate) mod encoder;
pub(crate) mod layout;
pub(crate) mod surround;

pub(crate) use decoder::Decoder;
pub(crate) use encoder::Encoder;
