//! Multistream channel layouts and mapping families.
// Upstream C: `src/opus_multistream.c`
// Upstream C: `src/opus_multistream_encoder.c`

use alloc::vec::Vec;

use crate::{enums::c_enum, error::Error};

/// The Vorbis layout of each channel count, where the index is the number of channels - 1.
///
/// The entries are mono, stereo, left/center/right, quadraphonic surround,
/// 5-channel surround, 5.1 surround, 6.1 surround and 7.1 surround.
// Upstream C: src/opus_multistream_encoder.c:vorbis_mappings
pub(crate) const VORBIS_MAPPINGS: [VorbisLayout; 8] = [
    VorbisLayout {
        streams: 1,
        coupled_streams: 0,
        mapping: [0, 0, 0, 0, 0, 0, 0, 0],
    },
    VorbisLayout {
        streams: 1,
        coupled_streams: 1,
        mapping: [0, 1, 0, 0, 0, 0, 0, 0],
    },
    VorbisLayout {
        streams: 2,
        coupled_streams: 1,
        mapping: [0, 2, 1, 0, 0, 0, 0, 0],
    },
    VorbisLayout {
        streams: 2,
        coupled_streams: 2,
        mapping: [0, 1, 2, 3, 0, 0, 0, 0],
    },
    VorbisLayout {
        streams: 3,
        coupled_streams: 2,
        mapping: [0, 4, 1, 2, 3, 0, 0, 0],
    },
    VorbisLayout {
        streams: 4,
        coupled_streams: 2,
        mapping: [0, 4, 1, 2, 3, 5, 0, 0],
    },
    VorbisLayout {
        streams: 4,
        coupled_streams: 3,
        mapping: [0, 4, 1, 2, 3, 5, 6, 0],
    },
    VorbisLayout {
        streams: 5,
        coupled_streams: 3,
        mapping: [0, 6, 1, 2, 3, 4, 5, 7],
    },
];

c_enum! {
    /// Channel mapping family of a multistream encoder, as Ogg Opus numbers them.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    #[non_exhaustive]
    pub enum MappingFamily {
        /// A single stream carries mono or stereo audio.
        Rtp = 0,
        /// Up to eight channels follow the Vorbis channel order.
        ///
        /// 5.1 surround is front left, center, front right, rear left, rear right and LFE. 7.1
        /// surround is front left, center, front right, side left, side right, rear left, rear
        /// right and LFE.
        Vorbis = 1,
        /// Each Ambisonics channel has a stream of its own.
        Ambisonics = 2,
        /// A matrix mixes the Ambisonics channels into the streams.
        AmbisonicsProjection = 3,
        /// Each channel has a stream of its own and no defined meaning.
        Discrete = 255,
    }
}

/// Describes the channel configuration of a multistream encoder or decoder.
///
/// It holds the number of `streams`, the number of `coupled_streams` and the
/// `mapping` table, as described in [`multistream`](crate::multistream). The
/// encoder and decoder must negotiate it, because a packet does not contain it.
// Upstream C: src/opus_private.h:ChannelLayout
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    nb_streams: u8,
    nb_coupled_streams: u8,
    mapping: Vec<u8>,
}

impl Layout {
    /// Creates a layout with one input or output channel per entry of `mapping`.
    ///
    /// - `streams`: The total number of streams to encode from the input, or coded in
    ///   the input of a decoder. This must be no more than 255.
    /// - `coupled_streams`: Number of coupled (2 channel) streams to encode or
    ///   decode. This must be no larger than the total number of streams.
    ///   Additionally, the total number of coded channels
    ///   (`streams + coupled_streams`) must be no more than 255.
    /// - `mapping`: Mapping from coded channels to input or output channels, as
    ///   described in [`multistream`](crate::multistream). It has one entry for each
    ///   input or output channel, and this must be at most 255. The number of
    ///   channels may be different from the number of coded channels.
    ///
    /// [`Encoder::new`](crate::multistream::Encoder::new) has extra constraints.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if there is no stream or no channel, or if an
    /// argument exceeds these limits.
    // Upstream C: src/opus_multistream_decoder.c:opus_multistream_decoder_init
    pub fn new(streams: u8, coupled_streams: u8, mapping: &[u8]) -> Result<Self, Error> {
        if !(1..=255).contains(&mapping.len())
            || streams == 0
            || coupled_streams > streams
            || streams > 255 - coupled_streams
        {
            return Err(Error::BadArg);
        }
        let layout = Self {
            nb_streams: streams,
            nb_coupled_streams: coupled_streams,
            mapping: mapping.to_vec(),
        };
        if !layout.validate_layout() {
            return Err(Error::BadArg);
        }
        Ok(layout)
    }

    /// Returns the number of input or output channels.
    #[inline]
    #[must_use]
    pub fn channels(&self) -> usize {
        self.mapping.len()
    }

    /// Returns the total number of streams.
    #[inline]
    #[must_use]
    pub fn streams(&self) -> u8 {
        self.nb_streams
    }

    /// Returns the number of coupled (2 channel) streams.
    #[inline]
    #[must_use]
    pub fn coupled_streams(&self) -> u8 {
        self.nb_coupled_streams
    }

    /// Returns the number of channels the streams decode to.
    #[must_use]
    pub(crate) fn decoded_channels(&self) -> usize {
        usize::from(self.nb_streams) + usize::from(self.nb_coupled_streams)
    }

    /// Returns the decoded channel for each input or output channel, or 255 for an omitted one.
    #[inline]
    #[must_use]
    pub fn mapping(&self) -> &[u8] {
        &self.mapping
    }

    /// Returns whether every entry of the mapping is a decoded channel or 255.
    // Upstream C: src/opus_multistream.c:validate_layout
    fn validate_layout(&self) -> bool {
        let max_channel = self.decoded_channels();
        if max_channel > 255 {
            return false;
        }
        self.mapping
            .iter()
            .all(|&m| usize::from(m) < max_channel || m == 255)
    }

    /// Returns whether an encoder can code every stream of this layout from its channels.
    // Upstream C: src/opus_multistream_encoder.c:validate_encoder_layout
    #[must_use]
    pub(crate) fn validate_for_encoder(&self) -> bool {
        if self.decoded_channels() > self.channels() {
            return false;
        }
        (0..usize::from(self.streams())).all(|stream| {
            if stream < usize::from(self.coupled_streams()) {
                self.left_channels(stream).next().is_some()
                    && self.right_channels(stream).next().is_some()
            } else {
                self.mono_channels(stream).next().is_some()
            }
        })
    }

    /// Returns the channels for the left side of coupled stream `stream`.
    // Upstream C: src/opus_multistream.c:get_left_channel
    pub(crate) fn left_channels(&self, stream: usize) -> impl Iterator<Item = usize> {
        self.channels_of(2 * stream)
    }

    /// Returns the channels for the right side of coupled stream `stream`.
    // Upstream C: src/opus_multistream.c:get_right_channel
    pub(crate) fn right_channels(&self, stream: usize) -> impl Iterator<Item = usize> {
        self.channels_of(2 * stream + 1)
    }

    /// Returns the channels for mono stream `stream`.
    // Upstream C: src/opus_multistream.c:get_mono_channel
    pub(crate) fn mono_channels(&self, stream: usize) -> impl Iterator<Item = usize> {
        self.channels_of(usize::from(self.coupled_streams()) + stream)
    }

    fn channels_of(&self, decoded_channel: usize) -> impl Iterator<Item = usize> {
        let channels = self.mapping.iter().enumerate();
        channels
            .filter(move |&(_, &mapped)| usize::from(mapped) == decoded_channel)
            .map(|(channel, _)| channel)
    }
}

/// Returns the samples per channel in `len` interleaved samples of `channels` channels.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `len` is 0 or not a multiple of `channels`.
pub(crate) fn frame_size(len: usize, channels: usize) -> Result<usize, Error> {
    if len == 0 || channels == 0 || !len.is_multiple_of(channels) {
        return Err(Error::BadArg);
    }
    Ok(len / channels)
}

/// Returns the Ambisonics order plus one, and whether two of the channels are non-diegetic.
///
/// Allowed numbers of channels are `(1 + n)^2 + 2j`, for `n` = 0...14 and `j` =
/// 0 or 1. The result for all others is `None`.
// Upstream C: src/opus_projection_encoder.c:get_order_plus_one_from_channels
// Upstream C: src/opus_multistream_encoder.c:validate_ambisonics
#[must_use]
pub(crate) fn ambisonics_order(channels: u8) -> Option<(u8, bool)> {
    if !(1..=227).contains(&channels) {
        return None;
    }
    let order_plus_one = channels.isqrt();
    match channels - order_plus_one * order_plus_one {
        0 => Some((order_plus_one, false)),
        2 => Some((order_plus_one, true)),
        _ => None,
    }
}

/// A [`Layout`] of up to eight channels.
// Upstream C: src/opus_multistream_encoder.c:VorbisLayout
#[derive(Clone, Copy, Debug)]
pub(crate) struct VorbisLayout {
    streams: u8,
    coupled_streams: u8,
    /// The entries past the last channel are unused.
    mapping: [u8; 8],
}

/// Returns the layout `family` defines for `channels` channels.
// Upstream C: src/opus_multistream_encoder.c:opus_multistream_surround_encoder_init
pub(crate) fn surround_layout(channels: u8, family: MappingFamily) -> Result<Layout, Error> {
    if channels == 0 {
        return Err(Error::BadArg);
    }
    let len = usize::from(channels);
    match family {
        MappingFamily::Rtp => match channels {
            1 => Layout::new(1, 0, &[0]),
            2 => Layout::new(1, 1, &[0, 1]),
            _ => Err(Error::Unimplemented),
        },
        MappingFamily::Vorbis => {
            let vorbis = VORBIS_MAPPINGS.get(len - 1).ok_or(Error::Unimplemented)?;
            Layout::new(
                vorbis.streams,
                vorbis.coupled_streams,
                &vorbis.mapping[..len],
            )
        }
        MappingFamily::Ambisonics => {
            let (order_plus_one, has_nondiegetic) =
                ambisonics_order(channels).ok_or(Error::BadArg)?;
            let coupled_streams = u8::from(has_nondiegetic);
            let streams = order_plus_one * order_plus_one + coupled_streams;
            // The non-diegetic pair is last in the input, and stream 0 codes it in stereo.
            let coupled_channels = 2 * coupled_streams;
            let mapping: Vec<u8> = (0..streams - coupled_streams)
                .map(|stream| coupled_channels + stream)
                .chain(0..coupled_channels)
                .collect();
            Layout::new(streams, coupled_streams, &mapping)
        }
        MappingFamily::Discrete => {
            let mapping: Vec<u8> = (0..channels).collect();
            Layout::new(channels, 0, &mapping)
        }
        MappingFamily::AmbisonicsProjection => Err(Error::Unimplemented),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_layout_accepts_stereo() {
        let layout = Layout::new(1, 1, &[0, 1]).unwrap();
        assert!(layout.validate_layout());
        assert!(layout.validate_for_encoder());
    }

    #[test]
    fn validate_layout_rejects_mapping_out_of_range() {
        let layout = Layout::new(1, 1, &[0, 2]);
        assert_eq!(layout, Err(Error::BadArg));
    }

    #[test]
    fn validate_encoder_requires_all_coupled_channels() {
        // Coupled stream 0 must expose both mapping IDs 0 and 1.
        let layout = Layout::new(1, 1, &[0, 0]).unwrap();
        assert!(!layout.validate_for_encoder());
    }

    #[test]
    fn channel_lookup_matches_upstream_semantics() {
        let layout = Layout::new(4, 2, &[0, 4, 1, 2, 3, 5]).unwrap();
        assert_eq!(layout.left_channels(0).next(), Some(0));
        assert_eq!(layout.right_channels(0).next(), Some(2));
        assert_eq!(layout.left_channels(1).next(), Some(3));
        assert_eq!(layout.right_channels(1).next(), Some(4));
        assert_eq!(layout.mono_channels(2).next(), Some(1));
        assert_eq!(layout.mono_channels(3).next(), Some(5));
    }

    #[test]
    fn channel_lookup_finds_every_channel_of_a_stream() {
        let layout = Layout::new(2, 1, &[2, 0, 255, 2, 1, 0]).unwrap();
        assert_eq!(layout.left_channels(0).collect::<Vec<_>>(), [1, 5]);
        assert_eq!(layout.right_channels(0).collect::<Vec<_>>(), [4]);
        assert_eq!(layout.mono_channels(1).collect::<Vec<_>>(), [0, 3]);
    }
}
