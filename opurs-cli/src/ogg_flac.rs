//! Reads the FLAC file in the packets of an Ogg file.

use std::io::{self, ErrorKind, Read};

use moggy::{Hole, PageReader, PushPageError, ReadPageError, StreamDecoder};

/// The bytes that [`is_ogg_flac`] needs.
pub(crate) const START_LEN: u64 = 33;

/// The start of the first packet.
const PACKET_START: &[u8] = b"\x7fFLAC";

/// The most bytes of the packets that wait for their end. A block of metadata has 16 MiB at most.
const MAX_BUFFERED_LEN: usize = 1 << 25;

// Upstream C: opus-tools/src/flac.c:oggflac_id
pub(crate) fn is_ogg_flac(start: &[u8]) -> bool {
    // The packet follows the header of the first page.
    start.starts_with(b"OggS") && start.get(28..33) == Some(PACKET_START)
}

/// Reads the bytes of the FLAC file.
#[derive(Debug)]
pub(crate) struct OggFlac<R> {
    pages: PageReader<R>,
    /// The first stream with FLAC.
    stream: Option<StreamDecoder>,
    packet: Vec<u8>,
    /// The next byte in `packet`.
    at: usize,
    has_last_packet: bool,
    has_gap: bool,
}

impl<R: Read> OggFlac<R> {
    pub(crate) fn new(reader: R) -> Self {
        Self {
            pages: PageReader::new(reader),
            stream: None,
            packet: Vec::new(),
            at: 0,
            has_last_packet: false,
            has_gap: false,
        }
    }

    /// Returns whether a part of the file was damaged or missing so far.
    pub(crate) fn has_gap(&self) -> bool {
        self.has_gap
    }

    /// Reads the next packet. Returns `false` if there is none.
    // Upstream C: flac/src/libFLAC/ogg_decoder_aspect.c:FLAC__ogg_decoder_aspect_read_callback_wrapper
    fn read_packet(&mut self) -> io::Result<bool> {
        while !self.has_last_packet {
            if let Some(stream) = &mut self.stream {
                match stream.next_packet() {
                    Ok(Some(packet)) => {
                        let data = if packet.packet_number == 0 {
                            strip_mapping(packet.data)?
                        } else {
                            packet.data
                        };
                        self.packet.clear();
                        self.packet.extend(data);
                        self.at = 0;
                        self.has_last_packet = packet.is_last;
                        return Ok(true);
                    }
                    Ok(None) => {}
                    Err(Hole) => {
                        self.has_gap = true;
                        continue;
                    }
                }
            }
            let page = match self.pages.next_page() {
                Ok(Some(page)) => page,
                Ok(None) => return Ok(false),
                Err(ReadPageError::Hole(Hole)) => {
                    self.has_gap = true;
                    continue;
                }
                Err(ReadPageError::Io(error)) => return Err(error),
                Err(error) => return Err(io::Error::other(error)),
            };
            if self.stream.is_none() && page.body().starts_with(PACKET_START) {
                self.stream = Some(StreamDecoder::new(page.serial()));
            }
            if let Some(stream) = &mut self.stream {
                // Other errors are pages of other streams.
                if let Err(PushPageError::OutOfMemory(_)) = stream.push_page(&page) {
                    return Err(ErrorKind::OutOfMemory.into());
                }
                if stream.buffered_len() > MAX_BUFFERED_LEN {
                    return Err(io::Error::other("a packet of the Ogg file is too long"));
                }
            }
        }
        Ok(false)
    }
}

impl<R: Read> Read for OggFlac<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        while self.at == self.packet.len() {
            if !self.read_packet()? {
                return Ok(0);
            }
        }
        let mut rest = self.packet.get(self.at..).unwrap_or_default();
        let len = rest.read(bytes)?;
        self.at += len;
        Ok(len)
    }
}

/// Removes the header of the mapping from the first packet.
fn strip_mapping(packet: &[u8]) -> io::Result<&[u8]> {
    let mapping = packet.strip_prefix(PACKET_START);
    // Then there are the version with two bytes and the number of headers with two.
    match mapping {
        Some([1, _, _, _, flac @ ..]) => Ok(flac),
        _ => Err(io::Error::other("this version of FLAC in Ogg is unknown")),
    }
}

#[cfg(test)]
mod tests {
    use moggy::Page;

    use super::*;

    #[test]
    fn a_packet_without_an_end_is_refused() {
        let mut file = Vec::new();
        for number in 0..=(MAX_BUFFERED_LEN / 255 / 255) as u32 {
            let mut header = b"OggS\0".to_vec();
            header.push(if number == 0 { 2 } else { 1 });
            header.extend([0xff; 8]);
            header.extend([0; 4]);
            header.extend(number.to_le_bytes());
            header.extend([0; 4]);
            header.extend([255; 256]);
            let mut body = vec![0; 255 * 255];
            body[..PACKET_START.len()].copy_from_slice(PACKET_START);
            Page::set_checksum(&mut header, &body).unwrap();
            file.extend([header, body].concat());
        }
        let error = OggFlac::new(&*file).read(&mut [0]).unwrap_err();
        assert_eq!(error.to_string(), "a packet of the Ogg file is too long");
    }
}
