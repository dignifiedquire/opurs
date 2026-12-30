//! Pages of the Ogg container, RFC 3533.

use std::{
    array,
    io::{self, Read},
};

const HEADER_LEN: usize = 27;

/// The length of the longest page: header, lacing values and data.
const MAX_PAGE_LEN: usize = HEADER_LEN + 255 + 255 * 255;

static CRC: [u32; 256] = crc_table();

const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < table.len() {
        let mut value = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            value = (value << 1) ^ if value >> 31 == 1 { 0x04c1_1db7 } else { 0 };
            bit += 1;
        }
        table[i] = value;
        i += 1;
    }
    table
}

fn crc(sum: u32, bytes: &[u8]) -> u32 {
    bytes.iter().fold(sum, |sum, &byte| {
        (sum << 8) ^ CRC[usize::from((sum >> 24) as u8 ^ byte)]
    })
}

/// A page with a correct checksum.
#[derive(Debug)]
pub(crate) struct Page {
    /// The first packet started on an earlier page.
    pub(crate) is_continued: bool,
    /// The stream starts here.
    pub(crate) is_first: bool,
    /// The stream ends here.
    pub(crate) is_last: bool,
    /// The position at the end of the last packet that ends here, or `None` if no packet does.
    pub(crate) granule: Option<u64>,
    pub(crate) serial: u32,
    pub(crate) sequence: u32,
    /// The lengths of the segments of `body`. A packet ends with the first one below 255.
    pub(crate) lacing: Vec<u8>,
    pub(crate) body: Vec<u8>,
}

impl Page {
    /// Returns the page at the start of `data` and its length.
    fn decode(data: &[u8]) -> Option<(Self, usize)> {
        let (header, rest) = data.split_first_chunk::<HEADER_LEN>()?;
        if !header.starts_with(b"OggS\0") {
            return None;
        }
        let (lacing, rest) = rest.split_at_checked(header[26].into())?;
        let body = rest.get(..lacing.iter().copied().map(usize::from).sum())?;
        let mut blank = *header;
        blank[22..26].fill(0);
        let sum = crc(crc(crc(0, &blank), lacing), body);
        let field = |at: usize| u32::from_le_bytes(array::from_fn(|i| header[at + i]));
        if sum != field(22) {
            return None;
        }
        let granule = u64::from(field(6)) | u64::from(field(10)) << 32;
        let page = Self {
            is_continued: header[5] & 1 != 0,
            is_first: header[5] & 2 != 0,
            is_last: header[5] & 4 != 0,
            granule: (granule != u64::MAX).then_some(granule),
            serial: field(14),
            sequence: field(18),
            lacing: lacing.to_vec(),
            body: body.to_vec(),
        };
        Some((page, HEADER_LEN + lacing.len() + body.len()))
    }
}

/// Reads intact pages and skips everything between them.
#[derive(Debug)]
pub(crate) struct PageReader<R> {
    input: R,
    buffer: Vec<u8>,
    /// The part of `buffer` that is used up.
    start: usize,
    is_at_end: bool,
    total_bytes: u64,
    skipped_bytes: u64,
}

impl<R: Read> PageReader<R> {
    pub(crate) fn new(input: R) -> Self {
        Self {
            input,
            buffer: Vec::new(),
            start: 0,
            is_at_end: false,
            total_bytes: 0,
            skipped_bytes: 0,
        }
    }

    /// Returns the number of bytes read so far.
    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Returns the number of bytes that belong to no intact page.
    pub(crate) fn skipped_bytes(&self) -> u64 {
        self.skipped_bytes
    }

    /// Returns the next intact page, or `None` at the end of the input.
    pub(crate) fn next_page(&mut self) -> io::Result<Option<Page>> {
        loop {
            let data = self.fill()?;
            let Some((_, after)) = data.split_first() else {
                return Ok(None);
            };
            if let Some((page, len)) = Page::decode(data) {
                self.start += len;
                return Ok(Some(page));
            }
            let next = after.iter().position(|&byte| byte == b'O');
            let len = 1 + next.unwrap_or(after.len());
            self.start += len;
            self.skipped_bytes += len as u64;
        }
    }

    /// Returns the next bytes, enough for the longest page unless the input ends.
    fn fill(&mut self) -> io::Result<&[u8]> {
        if !self.is_at_end && self.buffer.len() - self.start < MAX_PAGE_LEN {
            self.buffer.drain(..self.start);
            self.start = 0;
            let missing = 2 * MAX_PAGE_LEN - self.buffer.len();
            let mut input = self.input.by_ref().take(missing as u64);
            let read = input.read_to_end(&mut self.buffer)?;
            self.total_bytes += read as u64;
            self.is_at_end = read < missing;
        }
        Ok(self.buffer.get(self.start..).unwrap_or_default())
    }
}
