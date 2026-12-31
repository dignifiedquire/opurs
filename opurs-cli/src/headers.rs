//! The two header packets of an Opus stream, RFC 7845 section 5 and RFC 8486 section 3.

use opurs::multistream::Layout;

use crate::{error::Error, reader::MAX_TAGS_LEN};

/// The identification header.
#[derive(Clone, Debug)]
pub(crate) struct Head {
    pub(crate) channels: u8,
    /// The samples at 48 kHz that a player drops at the start.
    pub(crate) pre_skip: u16,
    /// The sample rate before encoding, or 0 if it is unknown.
    pub(crate) input_rate: u32,
    /// The gain in 1/256 dB.
    pub(crate) gain: i16,
    pub(crate) family: u8,
    pub(crate) streams: u8,
    pub(crate) coupled_streams: u8,
    /// The decoded channel for each output channel, or 255 for silence. Empty if the family has no
    /// such table.
    pub(crate) mapping: Vec<u8>,
}

impl Head {
    pub(crate) const MAGIC: &[u8] = b"OpusHead";

    // Upstream C: opusfile/src/info.c:opus_head_parse
    pub(crate) fn decode(packet: &[u8]) -> Result<Self, Error> {
        let (fixed, table) = packet.split_first_chunk::<19>().ok_or(Error::Head)?;
        if !fixed.starts_with(Self::MAGIC) {
            return Err(Error::Head);
        }
        let (version, channels, family) = (fixed[8], fixed[9], fixed[18]);
        // Versions up to 15 stay compatible with version 1.
        if version > 15 {
            return Err(Error::Version(version));
        }
        let is_allowed = match family {
            0 => matches!(channels, 1..=2),
            1 => matches!(channels, 1..=8),
            // All Ambisonics channels up to an order, and an optional stereo pair.
            2 | 3 => channels > 0 && matches!(channels - channels.isqrt().pow(2), 0 | 2),
            255 => channels > 0,
            _ => return Err(Error::Family(family)),
        };
        if !is_allowed {
            return Err(Error::Head);
        }
        let (streams, coupled_streams, mapping, rest) = if family == 0 {
            (1, channels - 1, &[][..], table)
        } else {
            split_table(table, channels, family).ok_or(Error::Head)?
        };
        // Only later versions can have more fields.
        if version <= 1 && !rest.is_empty() {
            return Err(Error::Head);
        }
        Ok(Self {
            channels,
            pre_skip: u16::from_le_bytes([fixed[10], fixed[11]]),
            input_rate: u32::from_le_bytes([fixed[12], fixed[13], fixed[14], fixed[15]]),
            gain: i16::from_le_bytes([fixed[16], fixed[17]]),
            family,
            streams,
            coupled_streams,
            mapping: mapping.to_vec(),
        })
    }

    // Upstream C: libopusenc/src/opus_header.c:opeint_opus_header_to_packet
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut packet = Self::MAGIC.to_vec();
        packet.extend([1, self.channels]);
        packet.extend(self.pre_skip.to_le_bytes());
        packet.extend(self.input_rate.to_le_bytes());
        packet.extend(self.gain.to_le_bytes());
        packet.push(self.family);
        if self.family != 0 {
            packet.extend([self.streams, self.coupled_streams]);
            packet.extend(&self.mapping);
        }
        packet
    }
}

/// Splits off the number of streams, the number of coupled streams and the mapping, if they are
/// valid.
fn split_table(table: &[u8], channels: u8, family: u8) -> Option<(u8, u8, &[u8], &[u8])> {
    let (&[streams, coupled_streams], table) = table.split_first_chunk()?;
    let channels = usize::from(channels);
    if family == 3 {
        // A matrix of 16-bit values has the place of the mapping.
        let decoded_channels = usize::from(streams) + usize::from(coupled_streams);
        let rest = table.get(2 * channels * decoded_channels..)?;
        Layout::new(streams, coupled_streams, &[0]).ok()?;
        return Some((streams, coupled_streams, &[], rest));
    }
    let (mapping, rest) = table.split_at_checked(channels)?;
    Layout::new(streams, coupled_streams, mapping).ok()?;
    Some((streams, coupled_streams, mapping, rest))
}

/// The comment header.
#[derive(Debug)]
pub(crate) struct Tags {
    // This can have a size of 120 MB, so it is the only copy of the strings.
    packet: Vec<u8>,
}

impl Tags {
    // Upstream C: opusfile/src/info.c:opus_tags_parse
    pub(crate) fn decode(packet: Vec<u8>) -> Result<Self, Error> {
        let (_, count, mut rest) = split_tags(&packet).ok_or(Error::Tags)?;
        for _ in 0..count {
            split_string(&mut rest).ok_or(Error::Tags)?;
        }
        Ok(Self { packet })
    }

    pub(crate) fn packet_len(&self) -> usize {
        self.packet.len()
    }

    /// Returns the library that encoded the stream.
    pub(crate) fn vendor(&self) -> &[u8] {
        split_tags(&self.packet).map_or(&[], |(vendor, ..)| vendor)
    }

    /// Returns the comments, usually as `NAME=value`.
    pub(crate) fn comments(&self) -> impl Iterator<Item = &[u8]> {
        let (_, count, mut rest) = split_tags(&self.packet).unwrap_or_default();
        (0..count).map_while(move |_| split_string(&mut rest))
    }
}

/// Comments in the form that they have in the comment header.
#[derive(Debug, Default)]
pub(crate) struct Comments {
    count: u32,
    data: Vec<u8>,
}

impl Comments {
    /// Adds a comment, usually `NAME=value`.
    ///
    /// # Errors
    ///
    /// If the comments are too long for a reader.
    // Upstream C: libopusenc/src/opus_header.c:opeint_comment_add
    pub(crate) fn add(&mut self, comment: &[u8]) -> Result<(), Error> {
        // `opusenc` has no limit, but RFC 7845 lets players refuse longer headers.
        if self.data.len() + 4 + comment.len() > MAX_TAGS_LEN {
            return Err(Error::TagsLen);
        }
        self.count += 1;
        self.data.extend((comment.len() as u32).to_le_bytes());
        self.data.extend(comment);
        Ok(())
    }
}

/// Returns a comment header with at least `padding` bytes for later changes.
///
/// # Errors
///
/// If it is too long for a reader.
// Upstream C: libopusenc/src/opus_header.c:opeint_comment_init, libopusenc/src/opus_header.c:opeint_comment_pad
pub(crate) fn encode_tags(
    vendor: &str,
    comments: Comments,
    padding: u32,
) -> Result<Vec<u8>, Error> {
    let mut packet = b"OpusTags".to_vec();
    packet.extend((vendor.len() as u32).to_le_bytes());
    packet.extend(vendor.as_bytes());
    packet.extend(comments.count.to_le_bytes());
    packet.extend(&comments.data);
    let mut len = packet.len();
    if padding > 0 {
        // The last lacing value still has space for this without another one.
        len = len.saturating_add(padding as usize).saturating_add(255) / 255 * 255 - 1;
    }
    if len > MAX_TAGS_LEN {
        return Err(Error::TagsLen);
    }
    packet.resize(len, 0);
    Ok(packet)
}

/// Splits a comment header into the vendor, the number of comments and the data of the comments.
fn split_tags(packet: &[u8]) -> Option<(&[u8], u32, &[u8])> {
    let mut rest = packet.strip_prefix(b"OpusTags")?;
    let vendor = split_string(&mut rest)?;
    let (count, rest) = rest.split_first_chunk()?;
    Some((vendor, u32::from_le_bytes(*count), rest))
}

/// Removes a string with its length from the start of `data`.
pub(crate) fn split_string<'a>(data: &mut &'a [u8]) -> Option<&'a [u8]> {
    let (len, rest) = data.split_first_chunk()?;
    let len = usize::try_from(u32::from_le_bytes(*len)).ok()?;
    let (string, rest) = rest.split_at_checked(len)?;
    *data = rest;
    Some(string)
}

/// Returns the text up to the first NUL, which ends a string in C.
pub(crate) fn until_nul(text: &[u8]) -> &[u8] {
    text.split(|&byte| byte == 0).next().unwrap_or_default()
}
