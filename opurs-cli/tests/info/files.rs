//! Builds Ogg Opus files.

pub(crate) const CONTINUED: u8 = 1;
pub(crate) const FIRST: u8 = 2;
pub(crate) const LAST: u8 = 4;

pub(crate) const SERIAL: u32 = 0x1234;
pub(crate) const PRE_SKIP: u16 = 312;

/// The position at the end of a stream with 18,800 samples. The last page has 88 more.
pub(crate) const END: u64 = 18_800 + PRE_SKIP as u64;
pub(crate) const DURATION: &str = "0:00.392 (18800 samples at 48 kHz)";

/// 20 ms of stereo CELT in fullband.
pub(crate) const PACKET: [u8; 100] = [0xfc; 100];

/// The position on a page without the end of a packet.
pub(crate) const NO_POSITION: u64 = u64::MAX;

fn crc(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0, |sum, &byte| {
        (0..8).fold(sum ^ u32::from(byte) << 24, |sum, _| {
            sum << 1 ^ if sum >> 31 == 1 { 0x04c1_1db7 } else { 0 }
        })
    })
}

pub(crate) fn page_of_segments(
    flags: u8,
    granule: u64,
    serial: u32,
    sequence: u32,
    segments: &[&[u8]],
) -> Vec<u8> {
    let mut page = b"OggS\0".to_vec();
    page.push(flags);
    page.extend(granule.to_le_bytes());
    page.extend(serial.to_le_bytes());
    page.extend(sequence.to_le_bytes());
    page.extend([0; 4]);
    page.push(segments.len().try_into().unwrap());
    page.extend(
        segments
            .iter()
            .map(|segment| u8::try_from(segment.len()).unwrap()),
    );
    page.extend(segments.concat());
    set_checksum(&mut page);
    page
}

pub(crate) fn set_checksum(page: &mut [u8]) {
    page[22..26].fill(0);
    let sum = crc(page);
    page[22..26].copy_from_slice(&sum.to_le_bytes());
}

pub(crate) fn set_position(page: &mut [u8], granule: u64) {
    page[6..14].copy_from_slice(&granule.to_le_bytes());
    set_checksum(page);
}

pub(crate) fn renumber(first: u32, pages: &mut [Vec<u8>]) {
    for (sequence, page) in (first..=u32::MAX).chain(0..).zip(pages) {
        page[18..22].copy_from_slice(&sequence.to_le_bytes());
        set_checksum(page);
    }
}

pub(crate) fn page(
    flags: u8,
    granule: u64,
    serial: u32,
    sequence: u32,
    packets: &[&[u8]],
) -> Vec<u8> {
    let mut segments = Vec::new();
    for packet in packets {
        let chunks = packet.chunks_exact(255);
        let end = chunks.remainder();
        segments.extend(chunks);
        segments.push(end);
    }
    page_of_segments(flags, granule, serial, sequence, &segments)
}

pub(crate) fn head(channels: u8, family: u8, table: &[u8]) -> Vec<u8> {
    let mut head = b"OpusHead\x01".to_vec();
    head.push(channels);
    head.extend(PRE_SKIP.to_le_bytes());
    head.extend(44_100u32.to_le_bytes());
    head.extend((-640i16).to_le_bytes());
    head.push(family);
    head.extend(table);
    head
}

pub(crate) fn tags(comments: &[&[u8]]) -> Vec<u8> {
    let mut tags = b"OpusTags\x04\0\0\0test".to_vec();
    tags.extend(u32::try_from(comments.len()).unwrap().to_le_bytes());
    for comment in comments {
        tags.extend(u32::try_from(comment.len()).unwrap().to_le_bytes());
        tags.extend(*comment);
    }
    tags
}

pub(crate) fn stream_with(serial: u32, head: &[u8], tags: &[u8], packet: &[u8]) -> Vec<Vec<u8>> {
    let packets = [packet; 5];
    vec![
        page(FIRST, 0, serial, 0, &[head]),
        page(0, 0, serial, 1, &[tags]),
        page(0, 4800, serial, 2, &packets),
        page(0, 9600, serial, 3, &packets),
        page(0, 14_400, serial, 4, &packets),
        page(LAST, END, serial, 5, &packets),
    ]
}

pub(crate) fn stream(serial: u32) -> Vec<Vec<u8>> {
    stream_with(serial, &head(2, 0, &[]), &tags(&[b"TITLE=Test"]), &PACKET)
}

pub(crate) fn split_pages(mut file: &[u8]) -> Vec<Vec<u8>> {
    let mut pages = Vec::new();
    while let Some(&segments) = file.get(26) {
        let header_len = 27 + usize::from(segments);
        let body_len = file[27..header_len].iter().map(|&len| usize::from(len));
        let page = file.split_off(..header_len + body_len.sum::<usize>());
        pages.push(page.unwrap().to_vec());
    }
    pages
}
