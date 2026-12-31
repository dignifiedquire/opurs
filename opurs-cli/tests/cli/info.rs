//! Tests `opurs info`.

use std::{
    fs,
    io::Write,
    path::Path,
    process::{Child, Command, Output, Stdio},
};

use crate::files::{
    CONTINUED, DURATION, END, FIRST, LAST, NO_POSITION, PACKET, PRE_SKIP, SERIAL, head, page,
    page_of_segments, renumber, set_checksum, set_position, stream, stream_with, tags,
};

pub(crate) struct Report {
    pub(crate) code: i32,
    pub(crate) text: String,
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

    pub(crate) fn values(&self, label: &str) -> Vec<&str> {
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

fn spawn_info() -> Child {
    Command::new(env!("CARGO_BIN_EXE_opurs"))
        .args(["info", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

fn finish(mut child: Child, file: &[u8]) -> Report {
    // The program closes the pipe early if it refuses the file.
    let _ = child.stdin.take().unwrap().write_all(file);
    Report::new(child.wait_with_output().unwrap())
}

pub(crate) fn info(file: &[u8]) -> Report {
    finish(spawn_info(), file)
}

pub(crate) fn info_of_files(files: &[&Path]) -> Report {
    let mut command = Command::new(env!("CARGO_BIN_EXE_opurs"));
    Report::new(command.arg("info").args(files).output().unwrap())
}

#[track_caller]
pub(crate) fn assert_refused(file: &[u8], message: &str) {
    let report = info(file);
    assert_eq!(report.code, 1, "{}", report.text);
    assert!(report.errors.contains(message), "{}", report.errors);
}

#[track_caller]
pub(crate) fn assert_problems(file: &[u8], problems: &[&str], duration: &str) {
    let report = info(file);
    assert_eq!(report.values("Problem"), problems);
    assert_eq!(report.values("Duration"), [duration]);
    assert_eq!((report.code, &*report.errors), (2, ""));
}

/// Returns the problem for this number of bytes outside of the pages of `file`.
fn outside(bytes: usize, file: &[u8]) -> String {
    format!("bytes outside of intact pages ({bytes} of {})", file.len())
}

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
  Size:          2237 bytes, 10.59% overhead
  Bitrate:       40.9 kb/s constant, 45.7 kb/s with overhead
  Packets:       20 on 4 pages, 100 to 100 bytes
  Page duration: 100 to 100 ms, 100.0 ms on average
  Durations:     20 ms 100.0%
  Modes:         CELT fullband 100.0%
  Written by:    test
  Tags:          34 bytes
    TITLE: Test
";
    assert_eq!(report.text, expected);
    assert_eq!((report.code, &*report.errors), (0, ""));
}

#[test]
fn a_missing_page_is_a_problem() {
    let mut pages = stream(SERIAL);
    pages.remove(3);
    let file = pages.concat();
    let duration = "0:00.292 (14000 samples at 48 kHz)";
    assert_problems(&file, &["pages after missing packets (1)"], duration);
    let missing = info(&file).values("Missing").concat();
    assert_eq!(missing, "0:00.100 (4800 samples at 48 kHz)");
}

#[test]
fn the_audio_and_the_missing_time_add_up_to_the_end() {
    let mut pages = stream(SERIAL);
    pages.remove(4);
    let report = info(&pages.concat());
    assert_eq!(
        report.values("Duration"),
        ["0:00.294 (14088 samples at 48 kHz)"]
    );
    assert_eq!(
        report.values("Missing"),
        ["0:00.098 (4712 samples at 48 kHz)"]
    );
}

#[test]
fn a_wrong_checksum_or_version_drops_only_this_page() {
    let mut damaged = stream(SERIAL)[3].clone();
    damaged[300] ^= 1;
    let mut other_version = stream(SERIAL)[3].clone();
    other_version[4] = 1;
    set_checksum(&mut other_version);
    for page in [damaged, other_version] {
        let mut pages = stream(SERIAL);
        let len = page.len();
        pages[3] = page;
        let file = pages.concat();
        let problems = ["pages after missing packets (1)", &outside(len, &file)];
        assert_problems(&file, &problems, "0:00.292 (14000 samples at 48 kHz)");
    }
}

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

#[test]
fn only_a_later_version_can_have_more_fields() {
    for (channels, family, table) in [
        (2, 0, &[9][..]),
        (2, 1, &[1, 1, 0, 1, 9]),
        (1, 2, &[1, 0, 0, 9]),
        (2, 255, &[2, 0, 0, 1, 9]),
        (1, 3, &[1, 0, 0, 0, 9]),
    ] {
        for version in 0..=2 {
            let mut head = head(channels, family, table);
            head[8] = version;
            let pages = stream_with(SERIAL, &head, &tags(&[]), &PACKET).concat();
            if version < 2 {
                assert_refused(&pages, "the identification header is invalid");
            } else {
                assert_eq!(info(&pages).values("Duration"), [DURATION]);
            }
        }
    }
}

#[test]
fn the_first_page_has_only_the_identification_header() {
    let head = head(2, 0, &[]);
    for segments in [&[&head[..], b"x"][..], &[&head, b""]] {
        let mut pages = stream(SERIAL);
        pages[0] = page_of_segments(FIRST, 0, SERIAL, 0, segments);
        assert_refused(&pages.concat(), "the identification header is invalid");
    }
}

#[test]
fn an_unknown_format_is_refused() {
    let mut version = head(2, 0, &[]);
    version[8] = 16;
    let pages = stream_with(SERIAL, &version, &tags(&[]), &PACKET);
    assert_refused(&pages.concat(), "version 16 of the file format is unknown");
    let pages = stream_with(SERIAL, &head(2, 4, &[1, 1, 0, 1]), &tags(&[]), &PACKET);
    assert_refused(&pages.concat(), "channel mapping family 4 is unknown");
}

#[test]
fn every_defined_mapping_family_is_shown() {
    let matrix = [&[1, 1][..], &[0; 4 * 2 * 2]].concat();
    for (channels, family, table, expected, map) in [
        (1, 0, &[][..], "1 (family 0, streams 1, coupled 0)", ""),
        (
            3,
            1,
            &[2, 1, 0, 2, 1],
            "3 (family 1, streams 2, coupled 1)",
            "0, 2, 1",
        ),
        (
            6,
            2,
            &[5, 1, 0, 1, 2, 3, 4, 255],
            "6 (family 2, streams 5, coupled 1)",
            "0, 1, 2, 3, 4, 255",
        ),
        (4, 3, &matrix, "4 (family 3, streams 1, coupled 1)", ""),
        (
            2,
            255,
            &[2, 0, 0, 1],
            "2 (family 255, streams 2, coupled 0)",
            "0, 1",
        ),
    ] {
        let pages = stream_with(SERIAL, &head(channels, family, table), &tags(&[]), &PACKET);
        let report = info(&pages.concat());
        assert_eq!(report.values("Channels"), [expected]);
        assert_eq!(report.values("Channel map").concat(), map);
        assert_eq!(report.values("Duration"), [DURATION]);
        assert_eq!(report.code, 0);
    }
}

#[test]
fn packets_of_several_streams_are_valid() {
    // The first stream has two frames of 3 bytes, with their length in front. In a single stream,
    // the 9 bytes after the first one would be two equal frames, so the packet would be invalid.
    let packet = [0xf5, 3, 1, 1, 1, 2, 2, 2, 0xfc, 9];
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
    // An audio packet is on the same page.
    let tags = tags(&[]);
    for segments in [
        [&tags[..], &PACKET],
        [&PACKET, &tags],
        [&tags, &[0xfc; 255]],
    ] {
        pages[1] = page_of_segments(0, 960, SERIAL, 1, &segments);
        assert_refused(&pages.concat(), missing);
    }
    pages.remove(1);
    assert_refused(&pages.concat(), missing);
}

#[test]
fn a_comment_header_can_have_several_pages() {
    let lyrics = [b"LYRICS=", &[b'A'; 100_000][..]].concat();
    let tags = tags(&[&lyrics, b"TITLE=Test"]);
    let mut pages = stream(SERIAL);
    let segments = tags.chunks(255).collect::<Vec<_>>();
    let (first, second) = segments.split_at(255);
    pages[1] = page_of_segments(0, NO_POSITION, SERIAL, 1, first);
    pages.insert(2, page_of_segments(CONTINUED, 0, SERIAL, 2, second));
    renumber(0, &mut pages);
    let report = info(&pages.concat());
    assert_eq!(report.values("LYRICS"), ["100000 bytes"]);
    assert_eq!(report.values("TITLE"), ["Test"]);
    assert_eq!(report.values("Duration"), [DURATION]);
    assert_eq!(report.code, 0);
}

#[test]
fn a_long_vendor_text_is_shown_as_its_length() {
    let tags = [b"OpusTags\xe9\x03\0\0", &[b'A'; 1001][..], &[0; 4]].concat();
    let pages = stream_with(SERIAL, &head(2, 0, &[]), &tags, &PACKET);
    assert_eq!(info(&pages.concat()).values("Written by"), ["1001 bytes"]);
}

#[test]
fn chained_streams_are_shown_one_by_one() {
    let report = info(&[stream(SERIAL), stream(5)].concat().concat());
    assert_eq!(report.values("Serial number"), ["0x00001234", "0x00000005"]);
    assert_eq!(report.values("Duration"), [DURATION; 2]);
    assert!(report.text.contains("\nStream 2\n"), "{}", report.text);
    assert_eq!(report.code, 0);
}

#[test]
fn a_copy_of_a_stream_behind_itself_is_a_problem() {
    let report = info(&[stream(SERIAL), stream(SERIAL)].concat().concat());
    assert_eq!(report.values("Duration"), [DURATION; 2]);
    let problems = ["streams with the serial number of an earlier one (1)"];
    assert_eq!(report.values("Problem"), problems);
    assert_eq!(report.code, 2);
}

#[test]
fn a_repeated_start_is_a_problem() {
    let mut pages = stream(SERIAL);
    pages.insert(0, pages[0].clone());
    assert_problems(
        &pages.concat(),
        &["repeated starts of a stream (1)"],
        DURATION,
    );
}

#[test]
fn a_start_flag_in_the_middle_does_not_end_the_stream() {
    for index in [1, 3] {
        let mut pages = stream(SERIAL);
        pages[index][5] |= FIRST;
        set_checksum(&mut pages[index]);
        assert_problems(
            &pages.concat(),
            &["repeated starts of a stream (1)"],
            DURATION,
        );
    }
}

#[test]
fn a_new_start_follows_a_stream_without_an_end() {
    let file = [&stream(SERIAL)[..3], &stream(SERIAL)].concat().concat();
    let report = info(&file);
    let first = "0:00.094 (4488 samples at 48 kHz)";
    assert_eq!(report.values("Duration"), [first, DURATION]);
}

#[test]
fn another_codec_can_take_the_serial_number_after_the_end() {
    let vorbis = page(FIRST, 0, SERIAL, 0, &[b"\x01vorbis"]);
    let report = info(&[stream(SERIAL).concat(), vorbis].concat());
    assert_eq!(report.values("Duration"), [DURATION]);
    assert_eq!(report.values("Other streams"), ["Vorbis (1)"]);
}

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

#[test]
fn a_chained_stream_without_a_start_is_a_problem() {
    let file = [&stream(SERIAL)[..], &stream(5)[1..]].concat().concat();
    assert_problems(&file, &["pages of a stream without a start (5)"], DURATION);
}

#[test]
fn streams_at_the_same_time_do_not_mix() {
    let mut video = stream_with(6, b"\x80theora", b"\x81theora", &PACKET);
    video[2][300] ^= 1;
    set_checksum(&mut video[2]);
    let first = stream(SERIAL);
    let second = stream_with(7, &head(1, 0, &[]), &tags(&[]), &PACKET[..50]);
    let pages = (0..first.len()).flat_map(|i| [&video[i][..], &first[i], &second[i]]);
    let report = info(&pages.collect::<Vec<_>>().concat());
    assert_eq!(report.values("Serial number"), ["0x00001234", "0x00000007"]);
    assert_eq!(report.values("Duration"), [DURATION; 2]);
    assert_eq!(
        report.values("Packets"),
        [
            "20 on 4 pages, 100 to 100 bytes",
            "20 on 4 pages, 50 to 50 bytes"
        ]
    );
    assert_eq!(report.values("Other streams"), ["Theora (1)"]);
    assert_eq!(report.code, 0);
}

#[test]
fn a_broken_stream_next_to_a_valid_one_is_a_problem() {
    let first = stream(SERIAL);
    let invalid_head = stream_with(7, &head(0, 0, &[]), &tags(&[]), &PACKET);
    let invalid_tags = stream_with(7, &head(2, 0, &[]), b"", &PACKET);
    let mut unfinished = stream(7);
    unfinished[1..].fill(Vec::new());
    for second in [invalid_head, invalid_tags, unfinished] {
        let pages = (0..first.len()).flat_map(|i| [&first[i][..], &second[i]]);
        let file = pages.collect::<Vec<_>>().concat();
        let problems = ["Opus streams with invalid headers (1)"];
        assert_problems(&file, &problems, DURATION);
    }
}

#[test]
fn other_codecs_are_counted() {
    let starts = [
        &b"\x01vorbis"[..],
        b"\x7fFLAC",
        b"fishead\0",
        b"Speex   ",
        b"\x01vorbis",
        b"x",
    ];
    let others = (1..).zip(starts);
    let mut pages = others
        .map(|(serial, start)| page(FIRST | LAST, 0, serial, 0, &[start]))
        .collect::<Vec<_>>();
    pages.extend(stream(SERIAL));
    let report = info(&pages.concat());
    let codecs = "FLAC (1), Skeleton (1), Speex (1), Vorbis (2), unknown (1)";
    assert_eq!(report.values("Other streams"), [codecs]);
    assert_eq!(report.code, 0);
}

#[test]
fn a_file_without_opus_is_refused() {
    let vorbis = stream_with(6, b"\x01vorbis", b"\x03vorbis", &PACKET).concat();
    for file in [&b""[..], b"RIFF\0\0\0\0WAVE", &vorbis] {
        assert_refused(file, "no Opus stream found");
    }
}

#[test]
fn an_end_before_the_first_sample_is_a_problem() {
    let mut pages = stream(SERIAL);
    pages.truncate(2);
    let duration = "0:00.000 (0 samples at 48 kHz)";
    let end = PRE_SKIP.into();
    pages.push(page(LAST, end, SERIAL, 2, &[&PACKET]));
    let report = info(&pages.concat());
    assert_eq!(
        (report.values("Duration"), report.code),
        (vec![duration], 0)
    );
    pages[2] = page(LAST, end - 1, SERIAL, 2, &[&PACKET]);
    let problems = ["end before the first sample to play (1)"];
    assert_problems(&pages.concat(), &problems, duration);
}

#[test]
fn an_end_that_jumps_back_is_before_the_first_sample() {
    let without_packet = "pages with a position but no end of a packet (1)";
    for (packets, problem) in [
        (&[&PACKET[..]][..], "pages with a wrong position (1)"),
        (&[], without_packet),
    ] {
        let mut pages = stream(SERIAL);
        pages.truncate(2);
        pages.push(page(0, 1920, SERIAL, 2, &[&PACKET, &PACKET]));
        pages.push(page(LAST, 100, SERIAL, 3, packets));
        let problems = [problem, "end before the first sample to play (1)"];
        let duration = "0:00.034 (1608 samples at 48 kHz)";
        assert_problems(&pages.concat(), &problems, duration);
    }
}

#[test]
fn an_invalid_packet_counts_for_the_start_of_the_first_page() {
    let mut pages = stream(SERIAL);
    pages.truncate(2);
    // An invalid packet of 40 ms and a valid one of 2.5 ms.
    pages.push(page(LAST, 2040, SERIAL, 2, &[&[0xfd, 1], &[0xe4; 40]]));
    let duration = "0:00.000 (0 samples at 48 kHz)";
    assert_problems(&pages.concat(), &["invalid packets (1)"], duration);
}

#[test]
fn a_stream_without_a_valid_packet_has_no_end() {
    let mut pages = stream(SERIAL);
    pages.truncate(2);
    pages.push(page(LAST, 960, SERIAL, 2, &[b""]));
    let duration = "0:00.000 (0 samples at 48 kHz)";
    assert_problems(&pages.concat(), &["invalid packets (1)"], duration);
}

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

    let duration = "0:00.000 (0 samples at 48 kHz)";
    set_position(&mut pages[2], end);
    let problems = ["pages with a position but no end of a packet (1)"];
    assert_problems(&pages.concat(), &problems, duration);

    // Without the first part, the rest is no packet.
    pages.remove(2);
    let problems = ["pages after missing packets (1)", "no audio packets (1)"];
    assert_problems(&pages.concat(), &problems, duration);
}

#[test]
fn a_packet_can_fill_its_last_segment() {
    for len in [254, 255] {
        let packet = vec![0xfc; len];
        let pages = stream_with(SERIAL, &head(2, 0, &[]), &tags(&[]), &packet);
        let report = info(&pages.concat());
        assert_eq!(
            report.values("Packets"),
            [format!("20 on 4 pages, {len} to {len} bytes")]
        );
        assert_eq!(report.code, 0);
    }
}

#[test]
fn page_numbers_wrap_around() {
    let mut pages = stream(SERIAL);
    renumber(u32::MAX - 2, &mut pages);
    // libogg finds a gap here too, so `opusdec` leaves out audio.
    let problems = ["pages after missing packets (1)"];
    assert_problems(&pages.concat(), &problems, DURATION);
}

#[test]
fn a_packet_has_a_length_limit_for_each_stream() {
    for streams in [1, 2] {
        let head = head(2, 255, &[streams, 0, 0, 0]);
        let info_of_len = |len: usize| {
            let packet = vec![0xfc; len];
            let segments = packet.chunks(255).collect::<Vec<_>>();
            let (first, second) = segments.split_at(240);
            let pages = [
                page(FIRST, 0, SERIAL, 0, &[&head]),
                page(0, 0, SERIAL, 1, &[&tags(&[])]),
                page_of_segments(0, NO_POSITION, SERIAL, 2, first),
                page_of_segments(CONTINUED | LAST, 960, SERIAL, 3, second),
            ];
            info(&pages.concat())
        };
        let limit = 61_440 * usize::from(streams);
        let report = info_of_len(limit);
        assert_eq!(
            report.values("Packets"),
            [format!("1 on 2 pages, {limit} to {limit} bytes")]
        );
        let report = info_of_len(limit + 1);
        assert_eq!(report.values("Packets"), ["0"]);
        assert_eq!(
            report.values("Problem"),
            ["pages after missing packets (1)", "no audio packets (1)"]
        );
    }
}

#[test]
fn an_unfinished_packet_has_a_length_limit() {
    let mut pages = stream(SERIAL);
    pages[3] = page_of_segments(0, NO_POSITION, SERIAL, 3, &[&[0xfc; 255][..]; 241]);
    // Without the flag, the first packet would complete the unfinished one.
    let report = info(&pages.concat());
    assert_eq!(
        report.values("Packets"),
        ["15 on 4 pages, 100 to 100 bytes"]
    );
    assert_eq!(
        report.values("Problem"),
        ["pages after missing packets (1)"]
    );
}

#[test]
fn the_streams_of_a_link_have_a_common_limit() {
    // Each stream takes 4096 bytes and its packets.
    const MAX_STREAMS: u32 = 34_546;
    let link = |streams: u32, others: &[Vec<u8>]| {
        let starts = (0..streams).map(|serial| page(FIRST, 0, serial, 0, &[&head(2, 0, &[])]));
        [starts.collect::<Vec<_>>().concat(), others.concat()].concat()
    };
    let tags_page = |serial: u32, len: usize| {
        let mut tags = tags(&[]);
        tags.resize(len, 0);
        page(0, 0, serial, 1, &[&tags])
    };
    let assert_tags = |file: &[u8], expected: &[&str]| {
        assert_eq!(info(file).values("Tags"), expected);
    };
    let largest = link(MAX_STREAMS - 4, &[tags_page(0, 4 * 4096)]);
    assert_tags(&largest.repeat(2), &["16384 bytes"; 2]);
    let error = "the comment header is missing or invalid";
    let file = link(MAX_STREAMS - 4, &[tags_page(0, 4 * 4096 + 1)]);
    assert_refused(&file, error);
    assert_refused(&link(MAX_STREAMS + 1, &[tags_page(0, 20)]), error);

    let next = tags_page(1, 20);
    assert_tags(&[&largest[..], &next].concat(), &["16384 bytes"]);
    let open = page_of_segments(0, NO_POSITION, 1, 1, &[&[0; 255][..]; 64]);
    let file = link(MAX_STREAMS - 4, &[open, tags_page(0, 100)]);
    assert_refused(&file, error);
    let invalid = page(0, 0, 1, 1, &[b""]);
    let file = link(MAX_STREAMS - 4, &[invalid, tags_page(0, 5 * 4096)]);
    assert_tags(&file, &["20480 bytes"]);
}

#[test]
fn invalid_packets_are_problems() {
    for packet in [
        &[][..],
        // Two equal frames with an uneven length, no frame, 160 ms in one packet, and a frame of
        // more than 1275 bytes.
        &[0xfd, 1],
        &[0xff, 0],
        &[0xff, 8, 1, 2, 3, 4, 5, 6, 7, 8],
        &[0xfc; 1277],
    ] {
        let mut pages = stream(SERIAL);
        pages[5] = page(LAST, 14_400, SERIAL, 5, &[packet]);
        let duration = "0:00.294 (14088 samples at 48 kHz)";
        assert_problems(&pages.concat(), &["invalid packets (1)"], duration);
    }
}

#[test]
fn a_stream_without_valid_packets_has_no_durations_and_modes() {
    let pages = stream_with(SERIAL, &head(2, 0, &[]), &tags(&[]), &[0xff, 0]);
    let report = info(&pages.concat());
    assert_eq!(report.values("Problem"), ["invalid packets (20)"]);
    assert_eq!(report.values("Durations"), [""; 0]);
    assert_eq!(report.values("Modes"), [""; 0]);
}

#[test]
fn wrong_positions_are_problems() {
    let set_position = |index: usize, granule: u64| {
        let mut pages = stream(SERIAL);
        set_position(&mut pages[index], granule);
        pages.concat()
    };
    let one = ["pages with a wrong position (1)"];
    // Both neighbors of a wrong position disagree with it.
    let two = ["pages with a wrong position (2)"];
    assert_problems(&set_position(3, 1 << 62), &two, DURATION);
    assert_problems(&set_position(2, 100), &two, DURATION);
    assert_problems(
        &set_position(5, NO_POSITION - 1),
        &one,
        "0:00.394 (18888 samples at 48 kHz)",
    );
    assert_problems(
        &set_position(5, 0),
        &[one[0], "end before the first sample to play (1)"],
        "0:00.294 (14088 samples at 48 kHz)",
    );
}

#[test]
fn the_end_is_right_after_a_page_without_a_position() {
    for index in [3, 4] {
        let mut pages = stream(SERIAL);
        set_position(&mut pages[index], NO_POSITION);
        let problems = ["pages with a wrong position (1)"];
        assert_problems(&pages.concat(), &problems, DURATION);
    }
}

#[test]
fn a_position_without_the_end_of_a_packet_is_a_problem() {
    let problems = ["pages with a position but no end of a packet (1)"];
    let mut pages = stream(SERIAL);
    pages.insert(4, page(0, 9600, SERIAL, 0, &[]));
    renumber(0, &mut pages);
    assert_problems(&pages.concat(), &problems, DURATION);
    set_position(&mut pages[4], NO_POSITION);
    let report = info(&pages.concat());
    assert_eq!(
        report.values("Page duration"),
        ["0 to 100 ms, 80.0 ms on average"]
    );
    assert_eq!(report.code, 0);
}

#[test]
fn only_the_last_packet_can_be_cut_off() {
    let mut pages = stream(SERIAL);
    set_position(&mut pages[5], 14_400 + 4 * 960);
    let report = info(&pages.concat());
    assert_eq!(report.code, 0);
    set_position(&mut pages[5], 14_400 + 4 * 960 - 1);
    let problems = ["more than one packet cut off at the end (1)"];
    let duration = "0:00.373 (17927 samples at 48 kHz)";
    assert_problems(&pages.concat(), &problems, duration);
}

#[test]
fn pages_after_the_end_are_a_problem() {
    let mut pages = stream(SERIAL);
    pages.push(page(0, END + 960, SERIAL, 6, &[&PACKET]));
    let problems = ["pages after the end of the stream (1)"];
    let duration = "0:00.412 (19760 samples at 48 kHz)";
    assert_problems(&pages.concat(), &problems, duration);
}

#[test]
fn a_missing_page_between_the_headers_is_a_problem() {
    let mut pages = stream(SERIAL);
    renumber(2, &mut pages[1..]);
    let problems = ["missing pages between the headers (1)"];
    assert_problems(&pages.concat(), &problems, DURATION);
}

#[test]
fn a_stream_without_packets_is_a_problem() {
    let report = info(&stream(SERIAL)[..2].concat());
    let problems = ["end of the stream is missing (1)", "no audio packets (1)"];
    assert_eq!(report.values("Problem"), problems);
    assert_eq!(report.code, 2);
}

#[test]
fn the_bitrate_is_constant_if_all_packets_are_equal() {
    let constant = "40.9 kb/s constant, 45.7 kb/s with overhead";
    let packets = |last: &[u8]| {
        let mut pages = stream(SERIAL);
        pages[5] = page(
            LAST,
            END,
            SERIAL,
            5,
            &[&PACKET, &PACKET, &PACKET, &PACKET, last],
        );
        info(&pages.concat()).values("Bitrate").concat()
    };
    assert_eq!(packets(&PACKET), constant);
    assert!(!packets(&PACKET[1..]).contains("constant"));
    // This one has 10 ms.
    let mut short = PACKET;
    short[0] = 0xf4;
    assert!(!packets(&short).contains("constant"));
}

#[test]
fn invalid_comments_are_shown_as_problems() {
    let comments = [
        &b"no value"[..],
        b"T\xff=a",
        b"T~=b",
        b"TITLE=\xff",
        b"=empty",
        b" }=c",
        b"d=",
    ];
    let pages = stream_with(SERIAL, &head(2, 0, &[]), &tags(&comments), &PACKET);
    let report = info(&pages.concat());
    let expected = "
    no value
    T\u{fffd}: a
    T~: b
    TITLE: \u{fffd}
    : empty
     }: c
    d: 
";
    assert!(report.text.contains(expected), "{}", report.text);
    assert_eq!(
        report.values("Problem"),
        [
            "comments without a value (1)",
            "comments with an invalid field name (2)",
            "comments with invalid UTF-8 (1)"
        ]
    );
    assert_eq!(report.code, 2);
}

#[test]
fn the_original_rate_can_be_unknown() {
    let mut head = head(2, 0, &[]);
    head[12..16].fill(0);
    let report = info(&stream_with(SERIAL, &head, &tags(&[]), &PACKET).concat());
    assert_eq!(report.values("Original rate"), ["unknown"]);
}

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

#[test]
fn text_of_a_file_has_no_control_characters() {
    let tags = tags(&[b"T\x1b[2J=a\nb\xff", b"no value"]);
    let report = info(&stream_with(SERIAL, &head(2, 0, &[]), &tags, &PACKET).concat());
    assert_eq!(report.values("T [2J"), ["a b\u{fffd}"]);
    assert!(report.text.contains("\n    no value\n"), "{}", report.text);
}

#[test]
fn the_path_of_a_file_has_no_control_characters() {
    let report = info_of_files(&[Path::new("missing\n\x1b[2J")]);
    assert_eq!(report.text, "missing  [2J\n");
    assert!(
        report.errors.starts_with("opurs: missing  [2J: "),
        "{}",
        report.errors
    );
}

#[test]
fn a_closed_pipe_changes_only_the_exit_code() {
    let mut child = spawn_info();
    drop(child.stdout.take());
    let report = finish(child, &stream(SERIAL).concat());
    assert_eq!((report.code, &*report.errors), (1, ""));

    let mut child = spawn_info();
    drop(child.stderr.take());
    assert_eq!(finish(child, b"").code, 1);
}

#[test]
fn several_files_have_a_common_exit_code() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (intact, cut) = (folder.join("intact.opus"), folder.join("cut.opus"));
    fs::write(&intact, stream(SERIAL).concat()).unwrap();
    fs::write(&cut, stream(SERIAL)[..5].concat()).unwrap();
    assert_eq!(info_of_files(&[&intact, &intact]).code, 0);
    assert_eq!(info_of_files(&[&cut, &intact]).code, 2);
    let report = info_of_files(&[&folder.join("missing.opus"), &cut, &intact]);
    assert_eq!(report.values("Duration").len(), 2);
    assert!(
        report.errors.contains("missing.opus: "),
        "{}",
        report.errors
    );
    assert_eq!(report.code, 1);
    // The code 2 belongs to damaged files, so a wrong command line has another one.
    assert_eq!(info_of_files(&[]).code, 1);
}
