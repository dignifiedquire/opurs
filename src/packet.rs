//! Opus packet parsing, repacketizing, padding and soft clipping.

pub use crate::opus::{
    packet::{Packet, count_samples},
    repacketizer::{Repacketizer, pad, pad_multistream, unpad, unpad_multistream},
    soft_clip::SoftClip,
};
