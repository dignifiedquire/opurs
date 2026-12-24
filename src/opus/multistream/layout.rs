//! Multistream channel layouts and mapping families.
//!
//! Upstream C: `src/opus_multistream.c`
//! Upstream C: `src/opus_multistream_encoder.c`

use crate::{enums::c_enum, error::Error};

/// The layout of each channel count, where the index is channels - 1.
///
/// Upstream C: src/opus_multistream_encoder.c:vorbis_mappings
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
    pub enum MappingFamily {
        /// A single stream carries mono or stereo audio.
        Rtp = 0,
        /// Up to eight channels follow the Vorbis channel order.
        Vorbis = 1,
        /// Each Ambisonics channel has a stream of its own.
        Ambisonics = 2,
        /// A matrix mixes the Ambisonics channels into the streams.
        AmbisonicsProjection = 3,
        /// Each channel has a stream of its own and no defined meaning.
        Discrete = 255,
    }
}

/// A mapping of channels to the streams of a multistream packet.
///
/// The streams decode to `streams + coupled_streams` channels: the left and right channels of
/// each coupled stream, then one channel per mono stream.
///
/// Upstream C: src/opus_private.h:ChannelLayout
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    nb_streams: u8,
    nb_coupled_streams: u8,
    mapping: Vec<u8>,
}

impl Layout {
    /// Creates a layout with one channel per entry of `mapping`.
    ///
    /// Each entry is the decoded channel the channel carries, or 255 for a silent channel.
    /// The first `coupled_streams` streams are stereo.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if a count is out of range or an entry names no decoded channel.
    ///
    /// Upstream C: src/opus_multistream_decoder.c:opus_multistream_decoder_init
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

    /// Returns the channel count.
    #[inline]
    #[must_use]
    pub fn channels(&self) -> usize {
        self.mapping.len()
    }

    /// Returns the stream count.
    #[inline]
    #[must_use]
    pub fn streams(&self) -> usize {
        usize::from(self.nb_streams)
    }

    /// Returns the number of stereo streams.
    #[inline]
    #[must_use]
    pub fn coupled_streams(&self) -> usize {
        usize::from(self.nb_coupled_streams)
    }

    /// Returns the decoded channel of each channel, or 255 for a silent one.
    #[inline]
    #[must_use]
    pub fn mapping(&self) -> &[u8] {
        &self.mapping
    }

    /// Returns a layout of the same streams with channel `i` carrying decoded channel `i`.
    ///
    /// Upstream C: src/opus_projection_decoder.c:opus_projection_decoder_init
    #[must_use]
    pub(crate) fn decoded_channel_layout(&self) -> Self {
        Self {
            nb_streams: self.nb_streams,
            nb_coupled_streams: self.nb_coupled_streams,
            mapping: (0..self.nb_streams + self.nb_coupled_streams).collect(),
        }
    }

    /// Upstream C: src/opus_multistream.c:validate_layout
    fn validate_layout(&self) -> bool {
        let max_channel = self.streams() + self.coupled_streams();
        if max_channel > 255 {
            return false;
        }
        self.mapping
            .iter()
            .all(|&m| usize::from(m) < max_channel || m == 255)
    }

    /// Returns whether an encoder can code every stream of this layout from its channels.
    ///
    /// Upstream C: src/opus_multistream_encoder.c:validate_encoder_layout
    #[must_use]
    pub(crate) fn validate_for_encoder(&self) -> bool {
        if self.streams() + self.coupled_streams() > self.channels() {
            return false;
        }
        let coupled = i32::from(self.nb_coupled_streams);
        for stream in 0..i32::from(self.nb_streams) {
            if stream < coupled {
                if self.left_channel(stream, -1).is_none()
                    || self.right_channel(stream, -1).is_none()
                {
                    return false;
                }
            } else if self.mono_channel(stream, -1).is_none() {
                return false;
            }
        }
        true
    }

    /// Find channel index mapped as left channel for coupled stream `stream_id`.
    ///
    /// Upstream C: src/opus_multistream.c:get_left_channel
    #[must_use]
    pub(crate) fn left_channel(&self, stream_id: i32, prev: i32) -> Option<usize> {
        let target = stream_id.checked_mul(2)?;
        find_mapping_channel(self, target, prev)
    }

    /// Find channel index mapped as right channel for coupled stream `stream_id`.
    ///
    /// Upstream C: src/opus_multistream.c:get_right_channel
    #[must_use]
    pub(crate) fn right_channel(&self, stream_id: i32, prev: i32) -> Option<usize> {
        let target = stream_id.checked_mul(2)?.checked_add(1)?;
        find_mapping_channel(self, target, prev)
    }

    /// Find channel index mapped as mono channel for stream `stream_id`.
    ///
    /// Upstream C: src/opus_multistream.c:get_mono_channel
    #[must_use]
    pub(crate) fn mono_channel(&self, stream_id: i32, prev: i32) -> Option<usize> {
        let target = stream_id.checked_add(i32::from(self.nb_coupled_streams))?;
        find_mapping_channel(self, target, prev)
    }
}

/// Returns the samples per channel in `len` interleaved samples of `channels` channels.
///
/// # Errors
///
/// [`Error::BadArg`] if `len` is 0 or not a multiple of `channels`, or the frame size does not fit
/// `i32`.
pub(crate) fn frame_size(len: usize, channels: usize) -> Result<i32, Error> {
    if len == 0 || channels == 0 || !len.is_multiple_of(channels) {
        return Err(Error::BadArg);
    }
    i32::try_from(len / channels).map_err(|_| Error::BadArg)
}

/// Returns the Ambisonics order of `channels` channels plus one, and whether two of them are
/// non-diegetic.
///
/// `channels` has to be `(1 + n)^2 + 2 * j` with `n` up to 14 and `j` 0 or 1.
///
/// Upstream C: src/opus_projection_encoder.c:get_order_plus_one_from_channels
/// Upstream C: src/opus_multistream_encoder.c:validate_ambisonics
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

fn find_mapping_channel(layout: &Layout, target: i32, prev: i32) -> Option<usize> {
    if target < 0 {
        return None;
    }
    let start = if prev < 0 { 0 } else { prev as usize + 1 };
    layout.mapping[start..]
        .iter()
        .position(|&m| i32::from(m) == target)
        .map(|idx| start + idx)
}

/// Upstream C: src/opus_multistream_encoder.c:VorbisLayout
#[derive(Clone, Copy, Debug)]
pub(crate) struct VorbisLayout {
    streams: u8,
    coupled_streams: u8,
    mapping: [u8; 8],
}

/// Returns the layout `family` defines for `channels` channels.
///
/// Upstream C: src/opus_multistream_encoder.c:opus_multistream_surround_encoder_init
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
        assert_eq!(layout.left_channel(0, -1), Some(0));
        assert_eq!(layout.right_channel(0, -1), Some(2));
        assert_eq!(layout.left_channel(1, -1), Some(3));
        assert_eq!(layout.right_channel(1, -1), Some(4));
        assert_eq!(layout.mono_channel(2, -1), Some(1));
        assert_eq!(layout.mono_channel(3, -1), Some(5));
    }
}
