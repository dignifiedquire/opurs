//! Entries of the segment table while they wait in a stream.

/// The first segment of a logical bitstream.
pub(crate) const FIRST: u16 = 0x100;
/// The last segment of a logical bitstream.
pub(crate) const LAST: u16 = 0x200;
/// A marker for dropped data.
pub(crate) const HOLE: u16 = 0x400;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Segment {
    /// The value from the segment table, with flags above the low 8 bits.
    pub(crate) lacing: u16,
    pub(crate) granule_position: i64,
}

impl Segment {
    #[must_use]
    pub(crate) const fn len(self) -> usize {
        (self.lacing & 0xff) as usize
    }

    #[must_use]
    pub(crate) const fn ends_packet(self) -> bool {
        self.len() < 255
    }

    #[must_use]
    pub(crate) const fn has(self, flag: u16) -> bool {
        self.lacing & flag != 0
    }
}
