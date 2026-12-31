//! The self tests of libogg for pages and packets.

use moggy::{
    BufferFull, EndOfStream, Hole, InvalidPage, OutOfMemory, Packet, Page, PageSeek, PageSync,
    PushPageError, StreamDecoder, StreamEncoder,
};

const SERIAL: u32 = 0x0403_0201;

/// The pages of the packets 0, 1, 1, 98, 4079, 1, 1, 2954, 2057, 76, 34, 912, 0, 234, 1000, 1000,
/// 1000 and 300, as C builds them.
const PAGES: [Header; 5] = [
    header(2, 0, 0, 0x1723_7bff, &[(0, 1)]),
    header(
        0,
        5000,
        1,
        0xf618_ec3b,
        &[(1, 2), (98, 1), (255, 15), (254, 1)],
    ),
    header(
        0,
        9000,
        2,
        0x237f_f88c,
        &[(1, 2), (255, 11), (149, 1), (255, 8), (17, 1)],
    ),
    header(
        0,
        17_000,
        3,
        0x7db0_7aa7,
        &[
            (76, 1),
            (34, 1),
            (255, 3),
            (147, 1),
            (0, 1),
            (234, 1),
            (255, 3),
            (235, 1),
            (255, 3),
            (235, 1),
            (255, 3),
            (235, 1),
        ],
    ),
    header(4, 18_000, 4, 0x23c8_aead, &[(255, 1), (45, 1)]),
];
const PAGE_PACKETS: [usize; 18] = [
    0, 1, 1, 98, 4079, 1, 1, 2954, 2057, 76, 34, 912, 0, 234, 1000, 1000, 1000, 300,
];

struct Header {
    flags: u8,
    granule_position: i64,
    page_number: u32,
    checksum: u32,
    /// The segment table as pairs of a length and its repetitions.
    segments: &'static [(u8, usize)],
}

const fn header(
    flags: u8,
    granule_position: i64,
    page_number: u32,
    checksum: u32,
    segments: &'static [(u8, usize)],
) -> Header {
    Header {
        flags,
        granule_position,
        page_number,
        checksum,
        segments,
    }
}

impl Header {
    fn encode(&self) -> Vec<u8> {
        let runs = self.segments.iter();
        let table = runs.flat_map(|&(len, count)| vec![len; count]);
        let table = table.collect::<Vec<_>>();
        let mut header = b"OggS\0".to_vec();
        header.push(self.flags);
        header.extend(self.granule_position.to_le_bytes());
        header.extend(SERIAL.to_le_bytes());
        header.extend(self.page_number.to_le_bytes());
        header.extend(self.checksum.to_le_bytes());
        header.push(table.len().try_into().unwrap());
        header.extend(table);
        header
    }

    fn body_len(&self) -> usize {
        let runs = self.segments.iter();
        runs.map(|&(len, count)| usize::from(len) * count).sum()
    }
}

/// Each packet counts up from its number.
fn packet_data(number: usize, len: usize) -> Vec<u8> {
    (number..number + len).map(|value| value as u8).collect()
}

fn encode_pages(packets: &[usize], headers: &[Header]) -> Vec<[Vec<u8>; 2]> {
    let packets = packets.iter().enumerate();
    let data = packets.flat_map(|(number, &len)| packet_data(number, len));
    let mut data = data.collect::<Vec<_>>();
    let pages = headers.iter().map(|header| {
        let body = data.drain(..header.body_len()).collect();
        [header.encode(), body]
    });
    let pages = pages.collect();
    assert_eq!(data, []);
    pages
}

fn push_packet(stream: &mut StreamEncoder, packets: &[usize], number: usize, position: usize) {
    let end = if number + 1 == packets.len() {
        EndOfStream::Yes
    } else {
        EndOfStream::No
    };
    let data = packet_data(number, packets[number]);
    let position = position.try_into().unwrap();
    stream.push_packet(&data, Some(position), end).unwrap();
}

/// Moves the finished pages of the stream to `pages`.
fn take_pages(stream: &mut StreamEncoder, pages: &mut Vec<[Vec<u8>; 2]>) {
    while let Some(page) = stream.next_page() {
        pages.push([page.header().to_vec(), page.body().to_vec()]);
    }
}

fn sync_pages() -> Vec<[Vec<u8>; 2]> {
    encode_pages(&PAGE_PACKETS, &PAGES)
}

// Upstream C: libogg/src/framing.c:test_pack
fn test_pack(
    packets: &[usize],
    headers: &[Header],
    mut byte_skip: usize,
    page_skip: usize,
    packet_skip: usize,
) {
    let pages = encode_pages(packets, headers);
    let mut stream = StreamEncoder::new(SERIAL);
    let mut written = Vec::new();
    for number in 0..packets.len() {
        push_packet(&mut stream, packets, number, 7 + 1024 * number);
        take_pages(&mut stream, &mut written);
    }
    assert!(written == pages);

    let mut expected_pages = pages.iter().skip(page_skip);
    let mut expected_packets = packets.iter().enumerate().skip(packet_skip);
    let mut sync = PageSync::new();
    let mut stream = StreamDecoder::new(SERIAL);
    stream.reset();
    for page in &pages {
        let bytes = page.concat();
        let skipped = byte_skip.min(bytes.len());
        byte_skip -= skipped;
        sync.push_bytes(&bytes[skipped..]).unwrap();
        loop {
            let page = match sync.next_page() {
                Ok(Some(page)) => page,
                Ok(None) => break,
                Err(Hole) => continue,
            };
            let [header, body] = expected_pages.next().unwrap();
            assert_eq!((page.header(), page.body()), (&header[..], &body[..]));
            stream.push_page(&page).unwrap();
            while matches!(stream.peek_packet(), Ok(Some(_))) {
                let mut peeked = stream.clone();
                let packet = stream.next_packet().unwrap().unwrap();
                assert_eq!(peeked.peek_packet(), Ok(Some(packet)));
                let (number, &len) = expected_packets.next().unwrap();
                assert_eq!(packet.data, packet_data(number, len));
                assert_eq!(packet.is_first, number == 0);
                assert_eq!(packet.is_last, number == packets.len() - 1);
            }
        }
    }
    assert!(expected_pages.next().is_none());
    assert!(expected_packets.next().is_none());
}

#[test]
fn a_single_page() {
    let headers = [header(6, 0, 0, 0x91ec_ed15, &[(17, 1)])];
    test_pack(&[17], &headers, 0, 0, 0);
}

#[test]
fn basic_pages() {
    let headers = [
        header(2, 0, 0, 0x2c6c_1059, &[(17, 1)]),
        header(
            4,
            6151,
            1,
            0xce85_3389,
            &[
                (254, 1),
                (255, 1),
                (0, 1),
                (255, 1),
                (1, 1),
                (255, 1),
                (245, 1),
                (255, 2),
                (0, 1),
                (255, 2),
                (90, 1),
            ],
        ),
    ];
    test_pack(&[17, 254, 255, 256, 500, 510, 600], &headers, 0, 0, 0);
}

#[test]
fn empty_packets() {
    let headers = [
        header(2, 0, 0, 0x1723_7bff, &[(0, 1)]),
        header(
            4,
            10_247,
            1,
            0xcb66_3f5c,
            &[
                (17, 1),
                (254, 1),
                (255, 1),
                (0, 2),
                (255, 1),
                (1, 1),
                (0, 1),
                (255, 1),
                (245, 1),
                (255, 2),
                (0, 1),
                (255, 2),
                (90, 1),
                (0, 1),
            ],
        ),
    ];
    let packets = [0, 17, 254, 255, 0, 256, 0, 500, 510, 600, 0];
    test_pack(&packets, &headers, 0, 0, 0);
}

#[test]
fn a_large_initial_packet() {
    let headers = [
        header(2, 0, 0, 0xaa31_2701, &[(255, 17), (10, 1)]),
        header(
            4,
            2055,
            1,
            0xd28a_4e7f,
            &[(255, 1), (4, 1), (255, 1), (0, 1)],
        ),
    ];
    test_pack(&[4345, 259, 255], &headers, 0, 0, 0);
}

#[test]
fn a_packet_over_two_pages() {
    let headers = [
        header(2, 0, 0, 0x1723_7bff, &[(0, 1)]),
        header(0, -1, 1, 0x7919_3cf8, &[(255, 255)]),
        header(
            5,
            3079,
            2,
            0x28b6_e638,
            &[(255, 1), (220, 1), (255, 1), (4, 1), (255, 1), (0, 1)],
        ),
    ];
    test_pack(&[0, 65_500, 259, 255], &headers, 0, 0, 0);
}

#[test]
fn page_spill_expansion() {
    let headers = [
        header(2, 0, 0, 0x1723_7bff, &[(0, 1)]),
        header(
            0,
            4103,
            1,
            0x1a17_8fce,
            &[(255, 17), (10, 1), (255, 1), (4, 1), (255, 1), (0, 2)],
        ),
        header(4, 5127, 2, 0xa150_b29b, &[(0, 1)]),
    ];
    test_pack(&[0, 4345, 259, 255, 0, 0], &headers, 0, 0, 0);
}

#[test]
fn a_page_with_255_segments() {
    let headers = [
        header(2, 0, 0, 0x1723_7bff, &[(0, 1)]),
        header(0, 261_127, 1, 0xa72e_2aed, &[(10, 255)]),
        header(4, 262_151, 2, 0x3d82_3b6c, &[(50, 1)]),
    ];
    let packets = [&[0][..], &[10; 255], &[50]].concat();
    test_pack(&packets, &headers, 0, 0, 0);
}

/// The headers of the packets 0, 100, 130049, 259 and 255.
fn large_headers() -> [Header; 4] {
    [
        header(2, 0, 0, 0x1723_7bff, &[(0, 1)]),
        header(0, 1031, 1, 0x3d7c_2268, &[(100, 1), (255, 254)]),
        header(1, -1, 2, 0xf3ba_87f4, &[(255, 255)]),
        header(
            5,
            4103,
            3,
            0x606c_2ff7,
            &[(254, 1), (255, 1), (4, 1), (255, 1), (0, 1)],
        ),
    ]
}

#[test]
fn a_packet_over_an_entire_page() {
    test_pack(&[0, 100, 130_049, 259, 255], &large_headers(), 0, 0, 0);
}

#[test]
fn continuation_resync_in_very_large_packets() {
    test_pack(&[0, 100, 130_049, 259, 255], &large_headers(), 100, 2, 3);
}

#[test]
fn a_page_without_data() {
    let headers = [
        header(2, 0, 0, 0x1723_7bff, &[(0, 1)]),
        header(0, 1031, 1, 0x3d7c_2268, &[(100, 1), (255, 254)]),
        header(5, 2055, 2, 0xe560_e0d4, &[(0, 1)]),
    ];
    test_pack(&[0, 100, 64_770], &headers, 0, 0, 0);
}

#[test]
fn pages_of_buffered_packets() {
    let mut stream = StreamEncoder::new(SERIAL);
    for number in 0..PAGE_PACKETS.len() {
        push_packet(&mut stream, &PAGE_PACKETS, number, 1000 * (number + 1));
    }
    let mut pages = Vec::new();
    take_pages(&mut stream, &mut pages);
    assert!(pages == sync_pages());
}

/// Reads all pages and returns those with these numbers to a stream.
fn stream_with_pages(numbers: &[u32]) -> StreamDecoder {
    let mut sync = PageSync::new();
    sync.push_bytes(&sync_pages().concat().concat()).unwrap();
    let mut stream = StreamDecoder::new(SERIAL);
    stream.reset();
    while let Some(page) = sync.next_page().unwrap() {
        if numbers.contains(&page.page_number()) {
            stream.push_page(&page).unwrap();
        }
    }
    stream
}

// Upstream C: libogg/src/framing.c:checkpacket
fn check_packet(
    stream: &mut StreamDecoder,
    number: usize,
    granule_position: Option<i64>,
    packet_number: u64,
) {
    let packet = stream.next_packet().unwrap().unwrap();
    assert_eq!(packet.data, packet_data(number, PAGE_PACKETS[number]));
    assert_eq!(packet.is_first, number == 0);
    assert_eq!(packet.is_last, number == PAGE_PACKETS.len() - 1);
    assert_eq!(packet.granule_position, granule_position);
    assert_eq!(packet.packet_number, packet_number);
}

#[test]
fn loss_of_pages() {
    let mut stream = stream_with_pages(&[0, 1, 3]);
    check_packet(&mut stream, 0, Some(0), 0);
    check_packet(&mut stream, 1, None, 1);
    check_packet(&mut stream, 2, None, 2);
    check_packet(&mut stream, 3, None, 3);
    check_packet(&mut stream, 4, Some(5000), 4);
    assert_eq!(stream.next_packet(), Err(Hole));
    check_packet(&mut stream, 9, None, 6);
    check_packet(&mut stream, 10, None, 7);
}

#[test]
fn loss_of_pages_with_rollback() {
    let mut stream = stream_with_pages(&[0, 1, 2, 4]);
    check_packet(&mut stream, 0, Some(0), 0);
    check_packet(&mut stream, 1, None, 1);
    check_packet(&mut stream, 2, None, 2);
    check_packet(&mut stream, 3, None, 3);
    check_packet(&mut stream, 4, Some(5000), 4);
    check_packet(&mut stream, 5, None, 5);
    check_packet(&mut stream, 6, None, 6);
    check_packet(&mut stream, 7, None, 7);
    check_packet(&mut stream, 8, Some(9000), 8);
    assert_eq!(stream.next_packet(), Err(Hole));
    check_packet(&mut stream, 17, Some(18_000), 10);
}

/// Returns whether a page follows, and compares it with the expected one.
fn has_page(sync: &mut PageSync, [header, body]: &[Vec<u8>; 2]) -> bool {
    let Ok(Some(page)) = sync.next_page() else {
        return false;
    };
    assert_eq!((page.header(), page.body()), (&header[..], &body[..]));
    true
}

#[test]
fn sync_on_partial_inputs() {
    let page = &sync_pages()[1];
    let [header, body] = page;
    let mut sync = PageSync::new();
    for part in [
        &header[..3],
        &header[3..23],
        &header[23..28],
        &header[28..],
        &body[..1000],
    ] {
        sync.push_bytes(part).unwrap();
        assert!(!has_page(&mut sync, page));
    }
    sync.push_bytes(&body[1000..]).unwrap();
    assert!(has_page(&mut sync, page));
}

#[test]
fn sync_on_a_page_and_partial_input() {
    let page = &sync_pages()[1];
    let [header, body] = page;
    let mut sync = PageSync::new();
    for part in [header, body, &header[..20]] {
        sync.push_bytes(part).unwrap();
    }
    assert!(has_page(&mut sync, page));
    assert!(!has_page(&mut sync, page));
    sync.push_bytes(&header[20..]).unwrap();
    sync.push_bytes(body).unwrap();
    assert!(has_page(&mut sync, page));
}

#[test]
fn search_for_capture() {
    let pages = sync_pages();
    let [header, body] = &pages[1];
    let [next_header, next_body] = &pages[2];
    let mut sync = PageSync::new();
    for part in [body, header, body, &next_header[..20]] {
        sync.push_bytes(part).unwrap();
    }
    assert!(!has_page(&mut sync, &pages[1]));
    assert!(has_page(&mut sync, &pages[1]));
    assert!(!has_page(&mut sync, &pages[2]));
    sync.push_bytes(&next_header[20..]).unwrap();
    sync.push_bytes(next_body).unwrap();
    assert!(has_page(&mut sync, &pages[2]));
}

#[test]
fn recapture() {
    let pages = sync_pages();
    let [header, body] = &pages[2];
    let mut sync = PageSync::new();
    for part in [&pages[1].concat(), header, header] {
        sync.push_bytes(part).unwrap();
    }
    assert!(has_page(&mut sync, &pages[1]));
    sync.push_bytes(&body[..body.len() - 5]).unwrap();
    sync.push_bytes(&pages[3].concat()).unwrap();
    assert!(!has_page(&mut sync, &pages[3]));
    assert!(has_page(&mut sync, &pages[3]));
}

#[test]
fn pages_and_streams_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<(Page<'_>, PageSeek<'_>, PageSync)>();
    assert_send_sync::<(StreamDecoder, StreamEncoder, EndOfStream, Packet<'_>)>();
    assert_send_sync::<(Hole, OutOfMemory, BufferFull, InvalidPage, PushPageError)>();
}

#[test]
fn refused_pages() {
    let [mut header, body] = sync_pages().swap_remove(1);
    let mut stream = StreamDecoder::new(SERIAL + 1);
    let page = Page::new(&header, &body).unwrap();
    assert_eq!(stream.push_page(&page), Err(PushPageError::WrongSerial));
    stream.reset_with_serial(SERIAL);
    assert_eq!(stream.push_page(&page), Ok(()));
    header[4] = 1;
    let page = Page::new(&header, &body).unwrap();
    assert_eq!(
        stream.push_page(&page),
        Err(PushPageError::UnsupportedVersion)
    );
    assert_eq!(stream.buffered_len(), body.len());
}

#[test]
fn a_page_with_other_lengths() {
    let [header, body] = &sync_pages()[1];
    assert!(Page::new(header, body).is_ok());
    assert!(Page::new(header, &body[1..]).is_err());
    assert!(Page::new(&header[..header.len() - 1], body).is_err());
    assert!(Page::new(&header[..26], &[]).is_err());
    assert!(Page::set_checksum(&mut header[..25].to_vec(), body).is_err());
}

#[test]
fn pages_in_different_buffers() {
    let [mut header, mut body] = sync_pages().swap_remove(1);
    let mut sync = PageSync::new();
    sync.push_bytes(&header).unwrap();
    sync.push_bytes(&body).unwrap();
    let page = sync.next_page().unwrap().unwrap();
    assert_eq!(Page::new(&header, &body), Ok(page));
    header[22] ^= 1;
    assert_ne!(Page::new(&header, &body), Ok(page));
    header[22] ^= 1;
    body[0] ^= 1;
    assert_ne!(Page::new(&header, &body), Ok(page));
    assert_ne!(PageSeek::Skipped(1), PageSeek::Skipped(2));
}

#[test]
fn pages_behind_a_damaged_header() {
    let pages = sync_pages();
    let [mut header, body] = pages[3].clone();
    header[26] = 255;
    let mut sync = PageSync::new();
    for part in [&header, &body, &pages[4].concat()] {
        sync.push_bytes(part).unwrap();
    }
    assert!(!has_page(&mut sync, &pages[4]));
    while !has_page(&mut sync, &pages[4]) {
        assert!(sync.skip_incomplete_page() > 0);
    }
    assert_eq!(sync.skip_incomplete_page(), 0);
}
