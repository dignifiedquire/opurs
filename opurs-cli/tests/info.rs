//! Runs `opurs info` on files made here, page by page.

use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};

const CONTINUED: u8 = 1;
const FIRST: u8 = 2;
const LAST: u8 = 4;

const SERIAL: u32 = 0x1234;
const PRE_SKIP: u16 = 312;

/// The position at the end of a stream with 18,800 samples. The last page has 88 more.
const END: u64 = 18_800 + PRE_SKIP as u64;
const DURATION: &str = "0:00.392 (18800 samples at 48 kHz)";

/// 20 ms of stereo CELT in fullband. `info` does not look at the audio data.
const PACKET: [u8; 100] = [0xfc; 100];

/// The position on a page without the end of a packet.
const NO_POSITION: u64 = u64::MAX;

fn crc(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0, |sum, &byte| {
        (0..8).fold(sum ^ u32::from(byte) << 24, |sum, _| {
            sum << 1 ^ if sum >> 31 == 1 { 0x04c1_1db7 } else { 0 }
        })
    })
}

/// Makes a page from segments, so that a packet can stay open or start in the middle.
fn page_of_segments(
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

fn set_checksum(page: &mut [u8]) {
    page[22..26].fill(0);
    let sum = crc(page);
    page[22..26].copy_from_slice(&sum.to_le_bytes());
}

/// Numbers the pages from 0, after a test has added one.
fn renumber(pages: &mut [Vec<u8>]) {
    for (sequence, page) in (0u32..).zip(pages) {
        page[18..22].copy_from_slice(&sequence.to_le_bytes());
        set_checksum(page);
    }
}

/// Makes a page of whole packets.
fn page(flags: u8, granule: u64, serial: u32, sequence: u32, packets: &[&[u8]]) -> Vec<u8> {
    let mut segments = Vec::new();
    for packet in packets {
        let chunks = packet.chunks_exact(255);
        let end = chunks.remainder();
        segments.extend(chunks);
        segments.push(end);
    }
    page_of_segments(flags, granule, serial, sequence, &segments)
}

fn head(channels: u8, family: u8, table: &[u8]) -> Vec<u8> {
    let mut head = b"OpusHead\x01".to_vec();
    head.push(channels);
    head.extend(PRE_SKIP.to_le_bytes());
    head.extend(44_100u32.to_le_bytes());
    head.extend((-640i16).to_le_bytes());
    head.push(family);
    head.extend(table);
    head
}

fn tags(comments: &[&[u8]]) -> Vec<u8> {
    let mut tags = b"OpusTags\x04\0\0\0test".to_vec();
    tags.extend(u32::try_from(comments.len()).unwrap().to_le_bytes());
    for comment in comments {
        tags.extend(u32::try_from(comment.len()).unwrap().to_le_bytes());
        tags.extend(*comment);
    }
    tags
}

/// Makes the pages of a stream with these headers and packets. Page 2 is the first with audio.
fn stream_with(serial: u32, head: &[u8], tags: &[u8], packet: &[u8]) -> Vec<Vec<u8>> {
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

fn stream(serial: u32) -> Vec<Vec<u8>> {
    stream_with(serial, &head(2, 0, &[]), &tags(&[b"TITLE=Test"]), &PACKET)
}

struct Report {
    code: i32,
    text: String,
    errors: String,
}

impl Report {
    fn new(output: Output) -> Self {
        Self {
            code: output.status.code().unwrap(),
            text: String::from_utf8(output.stdout).unwrap(),
            errors: String::from_utf8(output.stderr).unwrap(),
        }
    }

    /// Returns the values of all lines with this label.
    fn values(&self, label: &str) -> Vec<&str> {
        let lines = self
            .text
            .lines()
            .filter_map(|line| line.trim_start().split_once(": "));
        lines
            .filter(|(key, _)| *key == label)
            .map(|(_, value)| value.trim_start())
            .collect()
    }
}

fn info(file: &[u8]) -> Report {
    let mut child = Command::new(env!("CARGO_BIN_EXE_opurs"))
        .args(["info", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // The program closes the pipe early if it refuses the file.
    let _ = child.stdin.take().unwrap().write_all(file);
    Report::new(child.wait_with_output().unwrap())
}

/// Checks that `info` refuses `file` with an error that contains `message`.
#[track_caller]
fn assert_refused(file: &[u8], message: &str) {
    let report = info(file);
    assert_eq!(report.code, 1, "{}", report.text);
    assert!(report.errors.contains(message), "{}", report.errors);
}

/// Checks the exit code for a file with problems, the problems and the duration.
#[track_caller]
fn assert_problems(file: &[u8], problems: &[&str], duration: &str) {
    let report = info(file);
    assert_eq!(report.values("Problem"), problems);
    assert_eq!(report.values("Duration"), [duration]);
    assert_eq!((report.code, &*report.errors), (2, ""));
}

/// Returns the problem for this number of bytes outside of the pages of `file`.
fn outside(bytes: usize, file: &[u8]) -> String {
    format!("bytes outside of intact pages ({bytes} of {})", file.len())
}

/// The numbers have to be those of a player: without the pre-skip and without the cut end.
#[test]
fn an_intact_file_has_a_full_report() {
    let report = info(&stream(SERIAL).concat());
    let expected = "\
-
Stream 1
  Serial number: 0x00001234
  Channels:      2 (family 0, streams 1, coupled 1)
  Original rate: 44100 Hz
  Pre-skip:      312 samples
  Gain:          -2.5 dB
  Duration:      0:00.392 (18800 samples at 48 kHz)
  Bitrate:       40.9 kb/s
  Packets:       20 on 4 pages, 100 to 100 bytes
  Durations:     20 ms 100.0%
  Modes:         CELT fullband 100.0%
  Written by:    test
  Tags:          34 bytes
    TITLE: Test
";
    assert_eq!(report.text, expected);
    assert_eq!((report.code, &*report.errors), (0, ""));
}

/// The page before and after are intact, so only the numbers of the pages show the loss.
#[test]
fn a_missing_page_is_a_problem() {
    let mut pages = stream(SERIAL);
    pages.remove(3);
    let duration = "0:00.292 (14000 samples at 48 kHz)";
    assert_problems(
        &pages.concat(),
        &["pages after missing packets (1)"],
        duration,
    );
}

/// Damaged audio must not count, and the pages after it must not be lost.
#[test]
fn a_wrong_checksum_drops_only_this_page() {
    let mut pages = stream(SERIAL);
    pages[3][300] ^= 1;
    let file = pages.concat();
    let outside = outside(pages[3].len(), &file);
    let problems = ["pages after missing packets (1)", &*outside];
    assert_problems(&file, &problems, "0:00.292 (14000 samples at 48 kHz)");
}

/// Files with an ID3 tag in front or with zeros behind exist, and all their audio is intact.
#[test]
fn garbage_between_pages_costs_no_audio() {
    let mut pages = stream(SERIAL);
    pages.insert(0, b"ID3 OggS".to_vec());
    // This is longer than the longest page.
    pages.insert(4, vec![b'O'; 70_000]);
    pages.push(vec![0; 1000]);
    let file = pages.concat();
    assert_problems(&file, &[&outside(8 + 70_000 + 1000, &file)], DURATION);
}

/// Interrupted downloads end anywhere, also exactly between two pages.
#[test]
fn a_cut_end_is_a_problem() {
    let pages = stream(SERIAL);
    let duration = "0:00.294 (14088 samples at 48 kHz)";
    let missing = "end of the stream is missing (1)";
    let mut file = pages[..5].concat();
    assert_problems(&file, &[missing], duration);
    file.extend(&pages[5][..10]);
    assert_problems(&file, &[missing, &outside(10, &file)], duration);
}

/// A channel count of zero would lead to a division by zero or to empty buffers in a player.
#[test]
fn an_invalid_identification_header_is_refused() {
    let invalid = "the identification header is invalid";
    for (channels, family, table) in [
        (0, 0, &[][..]),
        (3, 0, &[]),
        (0, 1, &[1, 0]),
        (9, 1, &[9, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]),
        // The table is too short.
        (2, 1, &[1, 1, 0]),
        // No streams, more coupled streams than streams, and a mapping to a channel that is missing.
        (1, 255, &[0, 0, 0]),
        (1, 255, &[1, 2, 0]),
        (1, 255, &[1, 1, 2]),
        // Ambisonics has 4 channels in the first order, and the matrix has 2 bytes for each value.
        (5, 2, &[5, 0, 0, 1, 2, 3, 4]),
        (1, 3, &[1, 0, 0]),
    ] {
        let pages = stream_with(SERIAL, &head(channels, family, table), &tags(&[]), &PACKET);
        assert_refused(&pages.concat(), invalid);
    }
    let pages = stream_with(SERIAL, b"OpusHead\x01\x02", &tags(&[]), &PACKET);
    assert_refused(&pages.concat(), invalid);
}

/// Later versions and unknown families can give every other field another meaning.
#[test]
fn an_unknown_format_is_refused() {
    let mut version = head(2, 0, &[]);
    version[8] = 16;
    let pages = stream_with(SERIAL, &version, &tags(&[]), &PACKET);
    assert_refused(&pages.concat(), "version 16 of the file format is unknown");
    let pages = stream_with(SERIAL, &head(2, 4, &[1, 1, 0, 1]), &tags(&[]), &PACKET);
    assert_refused(&pages.concat(), "channel mapping family 4 is unknown");
}

/// `info` decodes no audio, so the headers are enough for channels without a usual order.
#[test]
fn every_defined_mapping_family_is_shown() {
    let matrix = [&[1, 1][..], &[0; 4 * 2 * 2]].concat();
    for (channels, family, table, expected) in [
        (1, 0, &[][..], "1 (family 0, streams 1, coupled 0)"),
        (3, 1, &[2, 1, 0, 2, 1], "3 (family 1, streams 2, coupled 1)"),
        (
            6,
            2,
            &[5, 1, 0, 1, 2, 3, 4, 255],
            "6 (family 2, streams 5, coupled 1)",
        ),
        (4, 3, &matrix, "4 (family 3, streams 1, coupled 1)"),
        (
            2,
            255,
            &[2, 0, 0, 1],
            "2 (family 255, streams 2, coupled 0)",
        ),
    ] {
        let pages = stream_with(SERIAL, &head(channels, family, table), &tags(&[]), &PACKET);
        let report = info(&pages.concat());
        assert_eq!(report.values("Channels"), [expected]);
        assert_eq!(report.values("Duration"), [DURATION]);
        assert_eq!(report.code, 0);
    }
}

/// All packets but the last one have a length of their own in front of the data. A parser for
/// single streams takes this for an uneven length and reports valid files as damaged.
#[test]
fn packets_of_several_streams_are_valid() {
    // Two frames of 10 ms with 3 bytes each, first with their length, then without.
    let packet = [0xf5, 3, 1, 1, 1, 2, 2, 2, 0xf5, 3, 3, 3, 4, 4, 4];
    let pages = stream_with(
        SERIAL,
        &head(4, 1, &[2, 2, 0, 1, 2, 3]),
        &tags(&[]),
        &packet,
    );
    let report = info(&pages.concat());
    assert_eq!(
        report.values("Modes"),
        ["CELT fullband 100.0% (first stream only)"]
    );
    assert_eq!(report.values("Duration"), [DURATION]);
    assert_eq!(report.code, 0);
}

/// The lengths in the header are the usual way to make a reader allocate gigabytes.
#[test]
fn an_invalid_comment_header_is_refused() {
    let valid = tags(&[b"TITLE=Test"]);
    let mut vendor = valid.clone();
    vendor[8..12].fill(0xff);
    let mut count = valid.clone();
    count[16..20].fill(0xff);
    let mut comment = valid.clone();
    comment[20..24].fill(0xff);
    for tags in [&vendor[..], &count, &comment, b"OpusTags", b"Vorbis", b""] {
        let pages = stream_with(SERIAL, &head(2, 0, &[]), tags, &PACKET);
        assert_refused(&pages.concat(), "the comment header is missing or invalid");
    }
}

/// Without this check, audio would be read as tags or lost without a message.
#[test]
fn a_missing_comment_header_is_refused() {
    let missing = "the comment header is missing or invalid";
    let mut pages = stream(SERIAL);
    assert_refused(&pages[0], missing);
    // Another stream starts in place of the comment header.
    assert_refused(
        &[
            &pages[0][..],
            &page(0, 0, 7, 1, &[b"x"]),
            &stream(8).concat(),
        ]
        .concat(),
        missing,
    );
    // An audio packet follows on the same page.
    pages[1] = page(0, 960, SERIAL, 1, &[&tags(&[]), &PACKET]);
    assert_refused(&pages.concat(), missing);
    pages.remove(1);
    assert_refused(&pages.concat(), missing);
}

/// Pictures make the comment header longer than a page, and its end must be on the last page.
#[test]
fn a_comment_header_can_have_several_pages() {
    let picture = [b"METADATA_BLOCK_PICTURE=", &[b'A'; 100_000][..]].concat();
    let tags = tags(&[&picture, b"TITLE=Test"]);
    let mut pages = stream(SERIAL);
    let segments = tags.chunks(255).collect::<Vec<_>>();
    let (first, second) = segments.split_at(255);
    pages[1] = page_of_segments(0, NO_POSITION, SERIAL, 1, first);
    pages.insert(2, page_of_segments(CONTINUED, 0, SERIAL, 2, second));
    renumber(&mut pages);
    let report = info(&pages.concat());
    assert_eq!(report.values("METADATA_BLOCK_PICTURE"), ["100000 bytes"]);
    assert_eq!(report.values("TITLE"), ["Test"]);
    assert_eq!(report.values("Duration"), [DURATION]);
    assert_eq!(report.code, 0);
}

/// Radio recordings are chained, and a copy of a file behind itself has equal serial numbers.
#[test]
fn chained_streams_are_shown_one_by_one() {
    for serial in [SERIAL, 5] {
        let report = info(&[stream(SERIAL), stream(serial)].concat().concat());
        assert_eq!(report.values("Duration"), [DURATION; 2]);
        assert!(report.text.contains("\nStream 2\n"), "{}", report.text);
        assert_eq!(report.code, 0);
    }
}

/// The report on the intact part must not get lost with the error of the other one.
#[test]
fn a_stream_before_a_broken_one_is_shown() {
    let broken = stream_with(5, &head(0, 0, &[]), &tags(&[]), &PACKET);
    let report = info(&[stream(SERIAL), broken].concat().concat());
    assert_eq!(report.values("Duration"), [DURATION]);
    assert!(
        report.errors.contains("identification header"),
        "{}",
        report.errors
    );
    assert_eq!(report.code, 1);
}

/// Audio without its headers cannot be played, so silence about it would hide a loss.
#[test]
fn a_chained_stream_without_a_start_is_a_problem() {
    let file = [&stream(SERIAL)[..], &stream(5)[1..]].concat().concat();
    assert_problems(&file, &["pages of a stream without a start (5)"], DURATION);
}

/// Video files have an Opus stream between the pages of others, and maybe a second language.
#[test]
fn streams_at_the_same_time_do_not_mix() {
    let mut video = stream_with(6, b"\x80theora", b"\x81theora", &PACKET);
    video[2][300] ^= 1;
    set_checksum(&mut video[2]);
    let (first, second) = (stream(SERIAL), stream(7));
    let pages = (0..first.len()).flat_map(|i| [&video[i][..], &first[i], &second[i]]);
    let report = info(&pages.collect::<Vec<_>>().concat());
    assert_eq!(report.values("Serial number"), ["0x00001234"]);
    assert_eq!(report.values("Duration"), [DURATION]);
    assert_eq!(report.values("Other streams"), ["2"]);
    assert_eq!(report.code, 0);
}

/// Other Ogg files and other formats are a common mistake, not a damaged Opus file.
#[test]
fn a_file_without_opus_is_refused() {
    let vorbis = stream_with(6, b"\x01vorbis", b"\x03vorbis", &PACKET).concat();
    for file in [&b""[..], b"RIFF\0\0\0\0WAVE", &vorbis] {
        assert_refused(file, "no Opus stream found");
    }
}

/// Long packets start on one page and end on another, with pages without data between them.
#[test]
fn a_packet_can_have_several_pages() {
    let packet = [0xfc; 1000];
    let mut pages = stream(SERIAL);
    let (first, second) = packet.split_at(510);
    let first = first.chunks(255).collect::<Vec<_>>();
    let second = second.chunks(255).collect::<Vec<_>>();
    let end = PRE_SKIP.into();
    pages.truncate(2);
    pages.push(page_of_segments(0, NO_POSITION, SERIAL, 2, &first));
    pages.push(page_of_segments(CONTINUED, NO_POSITION, SERIAL, 3, &[]));
    pages.push(page_of_segments(CONTINUED | LAST, end, SERIAL, 4, &second));
    let report = info(&pages.concat());
    assert_eq!(
        report.values("Packets"),
        ["1 on 3 pages, 1000 to 1000 bytes"]
    );
    assert_eq!(report.code, 0);

    // Without the first part, the rest is no packet.
    pages.remove(2);
    let problems = ["pages after missing packets (2)"];
    assert_problems(&pages.concat(), &problems, "0:00.000 (0 samples at 48 kHz)");
}

/// A packet without an end would otherwise fill the memory.
#[test]
fn a_packet_has_a_length_limit() {
    let mut pages = stream(SERIAL);
    pages.truncate(2);
    let segment = [0xfc; 255];
    pages.push(page_of_segments(
        0,
        NO_POSITION,
        SERIAL,
        2,
        &[&segment[..]; 241],
    ));
    pages.push(page(CONTINUED | LAST, 960, SERIAL, 3, &[&[0xfc]]));
    let problems = ["pages after missing packets (1)"];
    assert_problems(&pages.concat(), &problems, "0:00.000 (0 samples at 48 kHz)");

    // One segment less stays below the limit. No Opus packet is that long without padding.
    pages[2] = page_of_segments(0, NO_POSITION, SERIAL, 2, &[&segment[..]; 240]);
    let report = info(&pages.concat());
    assert_eq!(
        report.values("Packets"),
        ["1 on 2 pages, 61201 to 61201 bytes"]
    );
    assert_eq!(report.values("Problem"), ["invalid packets (1)"]);
}

/// Decoders reject these packets, so their time is missing in the output.
#[test]
fn invalid_packets_are_problems() {
    for packet in [
        &[][..],
        // Two equal frames with an uneven length, no frame, and 160 ms in one packet.
        &[0xfd, 1],
        &[0xff, 0],
        &[0xff, 8, 1, 2, 3, 4, 5, 6, 7, 8],
    ] {
        let mut pages = stream(SERIAL);
        pages[5] = page(LAST, 14_400, SERIAL, 5, &[packet]);
        let duration = "0:00.294 (14088 samples at 48 kHz)";
        assert_problems(&pages.concat(), &["invalid packets (1)"], duration);
    }
}

/// A player seeks with the positions, and the last one cuts the end.
#[test]
fn wrong_positions_are_problems() {
    let set_position = |index: usize, granule: u64| {
        let mut pages = stream(SERIAL);
        pages[index][6..14].copy_from_slice(&granule.to_le_bytes());
        set_checksum(&mut pages[index]);
        pages.concat()
    };
    let one = ["pages with a wrong position (1)"];
    // Both neighbors of a wrong position disagree with it.
    let two = ["pages with a wrong position (2)"];
    assert_problems(&set_position(3, 1 << 62), &two, DURATION);
    assert_problems(&set_position(3, NO_POSITION), &two, DURATION);
    assert_problems(&set_position(2, 100), &two, DURATION);
    assert_problems(
        &set_position(5, NO_POSITION - 1),
        &one,
        "0:00.394 (18888 samples at 48 kHz)",
    );
    assert_problems(
        &set_position(5, 0),
        &one,
        "0:00.294 (14088 samples at 48 kHz)",
    );
}

/// Encoders write 0 if they do not know the rate, and 0 Hz makes no sense in a report.
#[test]
fn the_original_rate_can_be_unknown() {
    let mut head = head(2, 0, &[]);
    head[12..16].fill(0);
    let report = info(&stream_with(SERIAL, &head, &tags(&[]), &PACKET).concat());
    assert_eq!(report.values("Original rate"), ["unknown"]);
}

/// Recordings of live streams start at any position and are intact.
#[test]
fn a_stream_can_start_at_a_later_position() {
    let mut pages = stream(SERIAL);
    for page in &mut pages[2..] {
        let granule = u64::from_le_bytes(page[6..14].try_into().unwrap()) + 1_000_000;
        page[6..14].copy_from_slice(&granule.to_le_bytes());
        set_checksum(page);
    }
    let report = info(&pages.concat());
    assert_eq!(report.values("Duration"), [DURATION]);
    assert_eq!(report.code, 0);
}

/// Control characters could change the terminal or fake lines of the report.
#[test]
fn text_of_a_file_has_no_control_characters() {
    let tags = tags(&[b"T\x1b[2J=a\nb\xff", b"no value"]);
    let report = info(&stream_with(SERIAL, &head(2, 0, &[]), &tags, &PACKET).concat());
    assert_eq!(report.values("T [2J"), ["a b\u{fffd}"]);
    assert_eq!(report.values("no value"), [""]);
}

/// A single unreadable file must not hide the reports on the others.
#[test]
fn several_files_have_a_common_exit_code() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (intact, cut) = (folder.join("intact.opus"), folder.join("cut.opus"));
    fs::write(&intact, stream(SERIAL).concat()).unwrap();
    fs::write(&cut, stream(SERIAL)[..5].concat()).unwrap();
    let run = |files: &[&Path]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_opurs"));
        Report::new(command.arg("info").args(files).output().unwrap())
    };
    assert_eq!(run(&[&intact, &intact]).code, 0);
    assert_eq!(run(&[&cut, &intact]).code, 2);
    let report = run(&[&folder.join("missing.opus"), &cut, &intact]);
    assert_eq!(report.values("Duration").len(), 2);
    assert!(
        report.errors.contains("missing.opus: "),
        "{}",
        report.errors
    );
    assert_eq!(report.code, 1);
    // The code 2 belongs to damaged files, so a wrong command line has another one.
    assert_eq!(run(&[]).code, 1);
}
