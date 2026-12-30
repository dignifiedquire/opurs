//! Packets of a logical bitstream.

/// The data and metadata for a single Ogg packet.
// Upstream C: libogg/include/ogg/ogg.h:ogg_packet
#[derive(Clone, Copy, derive_more::Debug, PartialEq, Eq)]
#[doc(alias = "ogg_packet")]
#[non_exhaustive]
pub struct Packet<'a> {
    /// The packet's data. Packets can be of arbitrary size.
    #[debug("{} bytes", data.len())]
    pub data: &'a [u8],
    /// Whether this packet begins a logical bitstream.
    #[doc(alias = "b_o_s")]
    pub is_first: bool,
    /// Whether this packet ends a logical bitstream.
    #[doc(alias = "e_o_s")]
    pub is_last: bool,
    /// The position of this packet in the decoded data. This is the last
    /// sample, frame or other unit of information ('granule') that can be
    /// completely decoded from this packet.
    ///
    /// A page has only the position of the last packet that ends on it, so the
    /// other packets have `None`.
    #[doc(alias = "granulepos")]
    pub granule_position: Option<i64>,
    /// The sequential number of this packet in the bitstream. A gap in the data
    /// counts as a packet, so that the codec also knows about the gap.
    #[doc(alias = "packetno")]
    pub packet_number: u64,
}

/// Returns `None` for the position -1, the one of a page on which no packet ends.
#[must_use]
pub(crate) fn granule_position(raw: i64) -> Option<i64> {
    (raw != -1).then_some(raw)
}
