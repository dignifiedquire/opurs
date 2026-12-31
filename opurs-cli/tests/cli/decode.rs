//! Tests `opurs decode`.

#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::{
    ffi::OsStr,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
};

use crate::files::{
    CONTINUED, END, FIRST, LAST, NO_POSITION, PACKET, PRE_SKIP, SERIAL, head, page,
    page_of_segments, renumber, set_checksum, set_position, stream, stream_with, tags,
};

/// The options for samples that change only if the decoder does.
pub(crate) const EXACT: [&str; 3] = ["--float", "--rate", "48000"];

/// 80 ms at 48 kHz.
const GAP_SKIP: usize = 3840;

pub(crate) struct Decoded {
    code: i32,
    /// `None` if the program did not create the output.
    data: Option<Vec<u8>>,
    errors: String,
}

impl Decoded {
    /// Returns the samples of [`EXACT`].
    pub(crate) fn samples(&self) -> Vec<f32> {
        let data = self.data.as_deref().unwrap_or_default();
        let samples = data.as_chunks().0.iter().copied();
        samples.map(f32::from_le_bytes).collect()
    }
}

/// Returns a path that no other test has.
pub(crate) fn setup_path(file: &str) -> PathBuf {
    let test = thread::current();
    let folder =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(test.name().unwrap().replace(':', "-"));
    fs::create_dir_all(&folder).unwrap();
    folder.join(file)
}

/// Decodes `pages` from a file to a file.
pub(crate) fn decode_to(output: &str, pages: &[Vec<u8>], args: &[&str]) -> Decoded {
    let (input, output) = (setup_path("input.opus"), setup_path(output));
    fs::write(&input, pages.concat()).unwrap();
    let _ = fs::remove_file(&output);
    let mut command = Command::new(env!("CARGO_BIN_EXE_opurs"));
    let result = command
        .arg("decode")
        .args(args)
        .args([&input, &output])
        .output();
    let result = result.unwrap();
    assert!(result.stdout.is_empty());
    Decoded {
        code: result.status.code().unwrap(),
        data: fs::read(&output).ok(),
        errors: String::from_utf8(result.stderr).unwrap(),
    }
}

fn decode(pages: &[Vec<u8>], args: &[&str]) -> Decoded {
    decode_to("output.raw", pages, args)
}

/// Decodes `pages` from a pipe to a pipe.
fn decode_pipe(pages: &[Vec<u8>], args: &[&str]) -> Decoded {
    let mut child = Command::new(env!("CARGO_BIN_EXE_opurs"))
        .arg("decode")
        .args(args)
        .args(["-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let file = pages.concat();
    // The program closes the pipe early if it refuses the file.
    let writer = thread::spawn(move || drop(input.write_all(&file)));
    let result = child.wait_with_output().unwrap();
    writer.join().unwrap();
    Decoded {
        code: result.status.code().unwrap(),
        data: Some(result.stdout),
        errors: String::from_utf8(result.stderr).unwrap(),
    }
}

/// Returns a stream with other values in its identification header.
fn stream_with_head(serial: u32, head: &[u8]) -> Vec<Vec<u8>> {
    stream_with(serial, head, &tags(&[]), &PACKET)
}

fn head_with_rate(channels: u8, rate: u32) -> Vec<u8> {
    let mut head = head(channels, 0, &[]);
    head[12..16].copy_from_slice(&rate.to_le_bytes());
    head
}

fn length_at(bytes: &[u8], place: usize) -> usize {
    u32::from_le_bytes(bytes[place..place + 4].try_into().unwrap()) as usize
}

#[track_caller]
fn assert_refused(pages: &[Vec<u8>], message: &str) {
    for decoded in [decode(pages, &[]), decode_pipe(pages, &[])] {
        assert_eq!(decoded.code, 1, "{}", decoded.errors);
        assert!(decoded.errors.contains(message), "{}", decoded.errors);
        assert!(decoded.data.unwrap_or_default().is_empty());
    }
}

#[test]
fn the_output_has_the_length_and_the_rate_of_the_original() {
    let decoded = decode(&stream(SERIAL), &[]);
    assert_eq!((decoded.code, &*decoded.errors), (0, ""));
    assert_eq!(decoded.data.unwrap().len(), 18_800 * 441 / 480 * 4);
    let decoded = decode(&stream(SERIAL), &EXACT);
    assert_eq!(decoded.samples().len(), 2 * 18_800);
    assert!(decoded.samples().iter().any(|&sample| sample != 0.0));
}

#[test]
fn an_unknown_or_unusual_rate_gives_48_khz() {
    for (rate, warnings) in [(0, 0), (7999, 1), (192_001, 1)] {
        let decoded = decode(&stream_with_head(SERIAL, &head_with_rate(2, rate)), &[]);
        assert_eq!(decoded.data.unwrap().len(), 4 * 18_800, "{rate} Hz");
        assert_eq!(
            (decoded.code, decoded.errors.lines().count()),
            (0, warnings)
        );
    }
}

#[test]
fn a_wav_file_has_its_lengths() {
    let decoded = decode_to("output.WAV", &stream(SERIAL), &[]);
    let data = decoded.data.unwrap();
    assert!(data.starts_with(b"RIFF"));
    assert_eq!(length_at(&data, 4), data.len() - 8);
    assert_eq!(length_at(&data, 24), 44_100);
    assert_eq!(length_at(&data, 40), data.len() - 44);
}

#[test]
fn a_pipe_cannot_have_the_lengths_of_a_wav_file() {
    let decoded = decode_pipe(&stream(SERIAL), &["--force-wav"]);
    let data = decoded.data.unwrap();
    assert_eq!(
        (length_at(&data, 4), length_at(&data, 40)),
        (0x7fff_ffff, 0x7fff_ffff)
    );
    assert_eq!(decoded.code, 0);
    assert!(decoded.errors.contains("the WAV header has no lengths"));
    let raw = decode_pipe(&stream(SERIAL), &[]);
    assert_eq!((raw.data.as_deref(), &*raw.errors), (Some(&data[44..]), ""));
}

#[test]
fn redirected_files_are_as_good_as_paths() {
    let mono = stream_with_head(1, &head_with_rate(1, 16_000));
    let expected = decode_to("output.wav", &[mono, stream(2)].concat(), &[]);
    let expected = expected.data.unwrap();
    assert_eq!(length_at(&expected, 40), expected.len() - 44);

    let output = setup_path("output");
    let result = Command::new(env!("CARGO_BIN_EXE_opurs"))
        .args(["decode", "--force-wav", "-", "-"])
        .stdin(File::open(setup_path("input.opus")).unwrap())
        .stdout(File::create(&output).unwrap())
        .status();
    assert_eq!(result.unwrap().code(), Some(0));
    assert!(fs::read(output).unwrap() == expected);
}

#[test]
fn the_decoder_settles_again_after_a_missing_page() {
    let mut pages = stream(SERIAL);
    let intact = decode(&pages, &EXACT).samples();
    pages.remove(3);
    let decoded = decode(&pages, &EXACT);
    assert_eq!(decoded.code, 2);
    assert!(
        decoded.errors.contains("gaps in the audio (1)"),
        "{}",
        decoded.errors
    );
    // The first page is as before, and the last two pages lack the first 80 ms.
    let samples = decoded.samples();
    let first = 2 * (4800 - usize::from(PRE_SKIP));
    assert_eq!(samples.len(), first + 2 * (4800 + 4712 - GAP_SKIP));
    assert_eq!(samples[..first], intact[..first]);
}

#[test]
fn a_last_page_after_a_gap_is_dropped() {
    let mut pages = stream(SERIAL);
    pages.remove(4);
    let decoded = decode(&pages, &EXACT);
    assert_eq!(decoded.code, 2);
    assert_eq!(decoded.samples().len(), 2 * (9600 - usize::from(PRE_SKIP)));
}

#[test]
fn a_gap_before_the_first_audio_is_no_loss() {
    let mut pages = stream(SERIAL);
    renumber(9, &mut pages[2..]);
    let decoded = decode(&pages, &EXACT);
    assert_eq!((decoded.code, &*decoded.errors), (0, ""));
    assert_eq!(decoded.samples().len(), 2 * 18_800);
}

#[test]
fn the_end_of_a_lost_packet_is_dropped() {
    let mut pages = stream(SERIAL);
    pages[3][5] |= CONTINUED;
    set_checksum(&mut pages[3]);
    let decoded = decode(&pages, &EXACT);
    // libogg drops the packet without a hole, so the decoder does not have to settle.
    assert_eq!((decoded.code, &*decoded.errors), (0, ""));
    assert_eq!(decoded.samples().len(), 2 * (18_800 - 960));
}

#[test]
fn an_open_packet_goes_on_without_the_flag() {
    let mut pages = stream(SERIAL);
    pages[3] = page_of_segments(0, 4800 + 960, SERIAL, 3, &[&PACKET, &[0xfc; 255]]);
    let decoded = decode(&pages, &EXACT);
    assert_eq!((decoded.code, &*decoded.errors), (0, ""));
    // The first packet of the next page belongs to the open one.
    assert_eq!(decoded.samples().len(), 2 * (18_800 - 4 * 960));
}

#[test]
fn an_invalid_packet_does_not_end_the_audio() {
    let intact = decode(&stream(SERIAL), &EXACT).samples();
    let mut pages = stream(SERIAL);
    // Two frames of 10 ms cannot have an odd length in total.
    let mut invalid = [0xf4; 100];
    invalid[0] = 0xf5;
    let packets = [&PACKET[..], &invalid, &PACKET, &PACKET, &PACKET];
    pages[3] = page(0, 9600, SERIAL, 3, &packets);
    let decoded = decode(&pages, &EXACT);
    assert_eq!(decoded.code, 2);
    assert!(
        decoded.errors.contains("invalid packets (1)"),
        "{}",
        decoded.errors
    );
    let samples = decoded.samples();
    let valid = 2 * (4800 + 960 - usize::from(PRE_SKIP));
    assert_eq!(samples.len(), 2 * (18_800 - 960 - GAP_SKIP));
    assert_eq!(samples[..valid], intact[..valid]);
}

#[test]
fn an_invalid_packet_is_a_loss_only_before_the_end() {
    let mut invalid = [0xf4; 100];
    invalid[0] = 0xf5;
    let packets = [&PACKET[..], &invalid, &PACKET, &PACKET, &PACKET];
    let mut pages = stream(SERIAL);
    for (end, code) in [(END, 2), (14_400, 2), (14_399, 0)] {
        pages[5] = page(LAST, end, SERIAL, 5, &packets);
        let decoded = decode(&pages, &EXACT);
        let is_reported = decoded.errors.contains("invalid packets (1)");
        assert_eq!((decoded.code, is_reported), (code, code == 2), "{end}");
        if end < END {
            // `opusdec` plays nothing of this page either.
            let len = 2 * (14_400 - usize::from(PRE_SKIP));
            assert_eq!(decoded.samples().len(), len);
        }
    }
}

#[test]
fn a_packet_without_a_duration_is_reported_behind_the_end_too() {
    let mut pages = stream(SERIAL);
    pages[5] = page(LAST, 14_399, SERIAL, 5, &[&PACKET, b""]);
    let decoded = decode(&pages, &EXACT);
    assert_eq!(decoded.code, 2);
    let message = "invalid packets (1)";
    assert!(decoded.errors.contains(message), "{}", decoded.errors);
}

#[test]
fn a_packet_without_a_duration_is_left_out() {
    let mut pages = stream(SERIAL);
    let packets = [&PACKET[..], &PACKET, b"", &PACKET, &PACKET, &PACKET];
    pages[3] = page(0, 9600, SERIAL, 3, &packets);
    let decoded = decode(&pages, &EXACT);
    assert_eq!(decoded.code, 2);
    assert_eq!(decoded.samples(), decode(&stream(SERIAL), &EXACT).samples());
}

#[test]
fn damaged_bytes_are_reported() {
    let mut pages = stream(SERIAL);
    pages.insert(2, vec![0; 10]);
    let decoded = decode(&pages, &EXACT);
    assert_eq!((decoded.code, decoded.samples().len()), (2, 2 * 18_800));
    let message = "bytes outside of intact pages (10)";
    assert!(decoded.errors.contains(message), "{}", decoded.errors);
}

#[test]
fn an_early_end_cuts_off_the_last_packets() {
    let mut pages = stream(SERIAL);
    set_position(&mut pages[5], 14_400 + 1000);
    let decoded = decode(&pages, &EXACT);
    assert_eq!((decoded.code, &*decoded.errors), (0, ""));
    assert_eq!(
        decoded.samples().len(),
        2 * (15_400 - usize::from(PRE_SKIP))
    );
}

#[test]
fn an_end_before_the_first_sample_still_gives_the_audio() {
    let mut pages = stream(SERIAL);
    set_position(&mut pages[5], 100);
    let decoded = decode(&pages, &EXACT);
    assert_eq!(decoded.code, 2);
    let message = "the position at the end is too small";
    assert!(decoded.errors.contains(message), "{}", decoded.errors);
    assert_eq!(
        decoded.samples().len(),
        2 * (14_400 - usize::from(PRE_SKIP))
    );
}

#[test]
fn a_stream_can_start_late() {
    let mut pages = stream(SERIAL);
    let expected = decode(&pages, &EXACT).samples();
    for (page, position) in pages[2..].iter_mut().zip([4800, 9600, 14_400, END]) {
        set_position(page, 1_000_000 + position);
    }
    assert_eq!(decode(&pages, &EXACT).samples(), expected);
}

#[test]
fn files_that_players_refuse_have_no_output() {
    let mut pages = stream(SERIAL);
    set_position(&mut pages[2], 4799);
    assert_refused(&pages, "the first position is missing or too small");
    set_position(&mut pages[2], NO_POSITION);
    assert_refused(&pages, "the first position is missing or too small");
    assert_refused(&stream(SERIAL)[..2], "no audio found");
    let empty_packet = page(LAST, 960, SERIAL, 2, &[b""]);
    assert_refused(
        &[&stream(SERIAL)[..2], &[empty_packet]].concat(),
        "no audio found",
    );
    for family in [2, 255] {
        let pages = stream_with_head(SERIAL, &head(1, family, &[1, 1, 0]));
        assert_refused(&pages, &format!("channel mapping family {family}"));
    }
    assert_refused(&[b"RIFF".to_vec()], "no audio found");
}

#[test]
fn a_single_page_can_end_before_its_last_packet() {
    let only_page = |position| {
        let mut pages = stream(SERIAL);
        pages.truncate(2);
        pages.push(page(LAST, position, SERIAL, 2, &[&PACKET[..]; 5]));
        pages
    };
    let decoded = decode(&only_page(1000), &EXACT);
    assert_eq!(decoded.samples().len(), 2 * (1000 - usize::from(PRE_SKIP)));
    assert_refused(
        &only_page(311),
        "the first position is missing or too small",
    );
}

#[test]
fn links_with_other_rates_and_channels_fit_together() {
    let first = stream_with_head(1, &head_with_rate(1, 16_000));
    let second = stream_with_head(2, &head_with_rate(2, 24_000));
    let file = [first.clone(), second].concat();
    let decoded = decode(&file, &["--float"]);
    assert_eq!((decoded.code, decoded.errors.lines().count()), (0, 2));
    let samples = decoded.samples();
    assert_eq!(samples.len(), 2 * 2 * 18_800);
    let (mono, stereo) = samples.split_at(2 * 18_800);
    assert!(
        mono.as_chunks::<2>()
            .0
            .iter()
            .all(|[left, right]| left == right)
    );
    assert!(
        stereo
            .as_chunks::<2>()
            .0
            .iter()
            .any(|[left, right]| left != right)
    );

    // The second link is not known when the output of a pipe starts.
    let decoded = decode_pipe(&file, &["--float"]);
    assert_eq!(decoded.code, 1);
    assert!(
        decoded.errors.contains("--force-stereo"),
        "{}",
        decoded.errors
    );
    assert_eq!(decoded.samples().len(), 18_800 / 3);
    let decoded = decode_pipe(&file, &["--float", "--force-stereo"]);
    assert_eq!((decoded.code, decoded.errors.lines().count()), (0, 1));
    assert_eq!(decoded.samples().len(), 2 * 2 * (18_800 / 3));
}

#[test]
fn only_the_first_of_two_streams_at_once_is_decoded() {
    let expected = decode(&stream(1), &EXACT).samples();
    let pairs = stream(1)
        .into_iter()
        .zip(stream_with_head(2, &head_with_rate(1, 8000)));
    let mut pages = pairs
        .flat_map(|(first, second)| [first, second])
        .collect::<Vec<_>>();
    // The comment header of the second stream comes first.
    pages.swap(2, 3);
    let decoded = decode(&pages, &EXACT);
    assert_eq!((decoded.code, &*decoded.errors), (0, ""));
    assert_eq!(decoded.samples(), expected);
}

#[test]
fn the_last_of_repeated_options_counts() {
    let pages = stream(SERIAL);
    let args = [&EXACT[..], &["--gain", "9", "--gain", "0"]].concat();
    let expected = decode(&pages, &EXACT).samples();
    assert_eq!(decode(&pages, &args).samples(), expected);
}

#[test]
fn both_gains_add_up() {
    let with_gain = |gain: i16| {
        let mut head = head(2, 0, &[]);
        head[16..18].copy_from_slice(&gain.to_le_bytes());
        stream_with_head(SERIAL, &head)
    };
    let expected = decode(&with_gain(384), &EXACT).samples();
    let args = [&EXACT[..], &["--gain", "-2.5"]].concat();
    assert_eq!(decode(&with_gain(1024), &args).samples(), expected);
    assert_ne!(decode(&with_gain(1024), &EXACT).samples(), expected);
    // The sum has the limits of the header.
    let expected = decode(&with_gain(i16::MIN), &EXACT).samples();
    let args = [&EXACT[..], &["--gain", "-1000"]].concat();
    assert_eq!(decode(&with_gain(1024), &args).samples(), expected);
}

#[test]
fn the_samples_have_16_bits_with_dither() {
    let args = ["--rate", "48000"];
    let float = decode(&stream(SERIAL), &EXACT).samples();
    let distance = |args: &[&str]| {
        let data = decode(&stream(SERIAL), args).data.unwrap();
        let samples = data.as_chunks().0.iter().copied().map(i16::from_le_bytes);
        let pairs = samples.zip(&float).filter(|(_, float)| float.abs() < 0.9);
        let distances = pairs.map(|(sample, float)| (f32::from(sample) - float * 32_768.0).abs());
        distances.fold(0.0, f32::max)
    };
    assert!(distance(&[&args[..], &["--no-dither"]].concat()) <= 0.5);
    assert!((0.6..40.0).contains(&distance(&args)));
}

#[test]
fn loud_samples_are_clipped_softly() {
    let args = ["--rate", "48000", "--gain", "20"];
    let float = decode(&stream(SERIAL), &[&args[..], &["--float"]].concat()).samples();
    let data = decode(&stream(SERIAL), &[&args[..], &["--no-dither"]].concat()).data;
    let data = data.unwrap();
    let samples = data.as_chunks().0.iter().copied().map(i16::from_le_bytes);
    // Without a soft clip, only samples above full scale change.
    let mut pairs = samples.zip(float).filter(|(_, float)| float.abs() < 1.0);
    assert!(pairs.any(|(sample, float)| (f32::from(sample) - float * 32_768.0).abs() > 1.0));
}

#[test]
fn a_resampled_link_does_not_depend_on_the_one_before() {
    let (first, second) = (stream(1), stream(2)[..5].to_vec());
    let args = ["--float", "--rate", "44100"];
    let expected = [&second, &first, &second].map(|link| decode(link, &args).samples());
    let decoded = decode(&[&second[..], &first, &second].concat(), &args);
    assert!(decoded.samples() == expected.concat());
}

#[test]
fn only_a_wav_file_has_the_channel_order_of_wav() {
    // Only the front speakers have audio, and they are not neighbors in the order of Vorbis.
    let head = head(6, 1, &[1, 1, 0, 255, 1, 255, 255, 255]);
    let channels = |output: &str| {
        let decoded = decode_to(output, &stream_with_head(SERIAL, &head), &EXACT);
        let samples = decoded.samples();
        let header = samples.len() - 6 * 18_800;
        let frames = samples[header..].as_chunks::<6>().0;
        let has_audio = |channel: &usize| frames.iter().any(|frame| frame[*channel] != 0.0);
        (0..6).filter(has_audio).collect::<Vec<_>>()
    };
    assert_eq!(channels("output.raw"), [0, 2]);
    assert_eq!(channels("output.wav"), [0, 1]);
}

#[test]
fn an_output_that_cannot_be_written_is_an_error() {
    let output = Path::new("missing").join("output.wav");
    let decoded = decode_to(output.to_str().unwrap(), &stream(SERIAL), &[]);
    assert_eq!(decoded.code, 1);
    assert!(
        decoded.errors.contains("cannot write the output"),
        "{}",
        decoded.errors
    );
}

/// Runs `opurs`, and checks that it refuses to write over the input.
#[track_caller]
pub(crate) fn assert_same_file(command: &mut Command, input: &Path) {
    let before = fs::read(input).unwrap();
    let result = command.output().unwrap();
    assert_eq!(result.status.code(), Some(1));
    let errors = String::from_utf8(result.stderr).unwrap();
    assert!(errors.contains("the same file"), "{errors}");
    assert!(fs::read(input).unwrap() == before);
}

#[test]
fn the_output_cannot_be_the_input() {
    let (input, link) = (setup_path("input.opus"), setup_path("link.opus"));
    fs::write(&input, stream(SERIAL).concat()).unwrap();
    let _ = fs::remove_file(&link);
    fs::hard_link(&input, &link).unwrap();
    let decode = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_opurs"));
        command.arg("decode");
        command
    };
    let (path, standard) = (input.as_os_str(), OsStr::new("-"));
    assert_same_file(decode().args([path, path]), &input);
    assert_same_file(decode().args([path, link.as_os_str()]), &input);
    let redirected = File::open(&input).unwrap();
    assert_same_file(decode().args([standard, path]).stdin(redirected), &input);
    let end = File::options().append(true).open(&input).unwrap();
    assert_same_file(decode().args([path, standard]).stdout(end), &input);
}

#[test]
#[cfg(unix)]
fn the_output_cannot_be_a_symbolic_link_to_the_input() {
    let (input, link) = (setup_path("input.opus"), setup_path("link.opus"));
    fs::write(&input, stream(SERIAL).concat()).unwrap();
    let _ = fs::remove_file(&link);
    symlink(&input, &link).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_opurs"));
    assert_same_file(command.arg("decode").args([&input, &link]), &input);
}

#[test]
#[cfg(unix)]
fn the_output_cannot_be_a_device_for_the_input() {
    let input = setup_path("input.opus");
    fs::write(&input, stream(SERIAL).concat()).unwrap();
    let end = File::options().append(true).open(&input).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_opurs"));
    let output = Path::new("/dev/stdout");
    command.arg("decode").args([&*input, output]).stdout(end);
    assert_same_file(&mut command, &input);
}

#[test]
fn a_link_without_its_start_is_a_loss() {
    let pages = [stream(1), stream(2)[1..].to_vec()].concat();
    let decoded = decode(&pages, &EXACT);
    assert_eq!(decoded.code, 2);
    let problem = "pages of a stream without a start (5)";
    assert!(decoded.errors.contains(problem), "{}", decoded.errors);
    assert_eq!(decoded.samples(), decode(&stream(1), &EXACT).samples());
}

#[test]
fn streams_that_are_not_played_cannot_be_a_loss() {
    let refused = stream_with_head(2, &head(3, 0, &[]));
    let mut pages = stream(1);
    pages.insert(1, refused[0].clone());
    pages.extend_from_slice(&refused[1..]);
    let decoded = decode(&pages, &EXACT);
    assert_eq!((decoded.code, &*decoded.errors), (0, ""));
    assert_eq!(decoded.samples(), decode(&stream(1), &EXACT).samples());
}

#[test]
fn an_error_in_the_second_link_keeps_the_first_one() {
    let second = stream_with_head(2, &head(2, 255, &[1, 1, 0, 1]));
    let decoded = decode_to("output.wav", &[stream(1), second].concat(), &EXACT);
    assert_eq!(decoded.code, 1);
    let data = decoded.data.unwrap();
    assert_eq!(data.len(), 68 + 8 * 18_800);
    assert_eq!(length_at(&data, 64), 8 * 18_800);
}

#[test]
fn a_repeated_start_page_changes_nothing() {
    let mut pages = stream(SERIAL);
    let first = page(FIRST, 0, SERIAL, 0, &[&head(2, 0, &[])]);
    pages.insert(1, first);
    let decoded = decode(&pages, &EXACT);
    assert_eq!(decoded.samples(), decode(&stream(SERIAL), &EXACT).samples());
}
