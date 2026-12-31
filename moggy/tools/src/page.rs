//! Pages for tests.

use crate::{libogg, lockstep::Call};

/// The content of a page.
#[derive(Clone, Debug)]
pub struct TestPage {
    pub flags: u8,
    pub version: u8,
    pub granule_position: i64,
    pub serial: u32,
    pub page_number: u32,
    /// The lengths of at most 255 segments.
    pub segment_table: Vec<u8>,
    /// Selects the body, see [`pattern`].
    pub fill: u8,
}

impl TestPage {
    /// Returns the header with its checksum, and the body.
    #[must_use]
    pub fn encode(&self) -> (Vec<u8>, Vec<u8>) {
        let mut header = b"OggS".to_vec();
        header.extend([self.version, self.flags]);
        header.extend(self.granule_position.to_le_bytes());
        header.extend(self.serial.to_le_bytes());
        header.extend(self.page_number.to_le_bytes());
        header.extend([0; 4]);
        header.push(self.segment_table.len().try_into().unwrap());
        header.extend(&self.segment_table);
        let len = self.segment_table.iter().copied().map(usize::from).sum();
        let body = pattern(self.fill, len);
        libogg::checksum_set(&mut header, &body);
        (header, body)
    }

    #[must_use]
    pub fn push(&self) -> Call {
        let (header, body) = self.encode();
        Call::PushPage { header, body }
    }
}

/// Returns `len` bytes that count up in steps of `fill`, or capture patterns if `fill` is 0.
#[must_use]
pub fn pattern(fill: u8, len: usize) -> Vec<u8> {
    let bytes = (0..=255_u8).cycle().map(|i| match fill {
        0 => b"OggS"[usize::from(i % 4)],
        fill => fill.wrapping_mul(i),
    });
    bytes.take(len).collect()
}
