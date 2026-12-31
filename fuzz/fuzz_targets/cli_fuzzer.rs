//! Runs the code of the program `opurs` on files, and compares its commands with each other.
//!
//! The input feeds an `arbitrary::Unstructured`. The first byte selects a part:
//! - 0: `info` and `decode` with an Ogg file, also from a pipe
//! - 1: `encode` with samples, then `info` and `decode`
//! - 2: a WAV or FLAC file with any content, and FLAC also in Ogg
//!
//! `scripts/make_fuzz_seeds.py` writes seeds in this format.
#![no_main]

#[path = "../../opurs-cli/src/decode.rs"]
mod decode;
#[path = "../../opurs-cli/src/dither.rs"]
mod dither;
#[path = "../../opurs-cli/src/downmix.rs"]
mod downmix;
#[path = "../../opurs-cli/src/encode.rs"]
mod encode;
#[path = "../../opurs-cli/src/error.rs"]
mod error;
#[path = "../../opurs-cli/src/extrapolate.rs"]
mod extrapolate;
#[path = "../../opurs-cli/src/flac.rs"]
mod flac;
#[path = "../../opurs-cli/src/headers.rs"]
mod headers;
#[path = "../../opurs-cli/src/info.rs"]
mod info;
#[path = "../../opurs-cli/src/input.rs"]
mod input;
#[path = "../../opurs-cli/src/ogg_flac.rs"]
mod ogg_flac;
#[path = "../../opurs-cli/src/output.rs"]
mod output;
#[path = "../../opurs-cli/src/pages.rs"]
mod pages;
#[path = "../../opurs-cli/src/picture.rs"]
mod picture;
#[path = "../../opurs-cli/src/position.rs"]
mod position;
#[path = "../../opurs-cli/src/reader.rs"]
mod reader;
#[path = "../../opurs-cli/src/resample.rs"]
mod resample;
#[path = "../../opurs-cli/src/wav.rs"]
mod wav;

use std::{
    env,
    ffi::OsStr,
    fs,
    io::{self, Write},
    iter,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    process,
    sync::LazyLock,
    thread,
};

use clap::{Args, Parser};
use libfuzzer_sys::{
    arbitrary::{self, Unstructured},
    fuzz_target,
};
use moggy::Page;
use opurs::{
    SampleRate,
    packet::{Packet, count_samples},
};
use opurs_fuzz::draw_bytes;

use crate::{
    error::Error,
    flac::{Container, Discard, FLAC_START, Metadata},
    headers::Comments,
    input::{Input, WavLength},
    ogg_flac::{OggFlac, is_ogg_flac},
    reader::{Event, Reader},
};

/// The length of a page header without its segment table.
const FIXED_LEN: usize = 27;
const CAPTURE_PATTERN: &[u8] = b"OggS";
/// The most changes of the pages in a file.
const MAX_CHANGES: usize = 4;
/// The most samples of each channel for `encode`.
const MAX_FRAMES: usize = 3000;
/// The most samples of all channels for `decode`, for 2 minutes of stereo. A few bytes can be a
/// packet of 120 ms.
const MAX_DECODED_SAMPLES: u64 = 2 * 120 * 48_000;
/// The most samples of all channels that `encode` gets from a file. A few bytes of FLAC can stand
/// for 65,536 samples of each channel.
const MAX_SAMPLES: usize = 200_000;
/// The texts in the report of `info` that mean lost audio, without invalid packets.
///
/// `Missing` leaves out the start and the end of a stream. Recorded streams often lack them, and
/// `decode` does not report it.
const LOSSES: [&str; 4] = [
    "Missing:",
    "pages of a stream without a start",
    "bytes outside of intact pages",
    "end before the first sample to play",
];

/// The folder for the files of this process.
static FOLDER: LazyLock<PathBuf> = LazyLock::new(|| {
    let folder = env::temp_dir().join(format!("opurs-cli-fuzzer-{}", process::id()));
    fs::create_dir_all(&folder).unwrap();
    folder
});

/// The command line of a subcommand.
#[derive(Debug, Parser)]
struct Line<T: Args> {
    #[command(flatten)]
    options: T,
}

/// The result of a command and its output.
#[derive(Debug, PartialEq)]
struct Outcome {
    /// The number of problems, or the text of the error.
    problems: Result<u64, String>,
    data: Vec<u8>,
}

/// The streams in a file.
#[derive(Debug, Default)]
struct Streams {
    links: usize,
    /// The samples of all packets and channels at 48 kHz. `info` does not count all of them.
    samples: u64,
    /// A link has more than one stream, and `decode` plays only the first one.
    has_parallel: bool,
    /// The invalid packets on last pages that end before their start. `decode` plays nothing of
    /// such a page.
    unplayed_invalid_packets: u64,
}

fuzz_target!(|data: &[u8]| {
    // `run` returns an error only when the input runs out.
    let _ = run(&mut Unstructured::new(data));
});

fn run(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match u.int_in_range(0..=2)? {
        0 => read_file(u),
        1 => encode_samples(u),
        _ => encode_file(u),
    }
}

// The modules call these two functions of the program.

fn print_message(_file: &Path, message: &str) {
    assert!(!message.is_empty());
}

fn terminal_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace(char::is_control, " ")
}

fn read_file(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let is_stereo = u.arbitrary::<bool>()?;
    let sample_len = if u.arbitrary()? { 4 } else { 2 };
    let rate = *u.choose(&["48000", "48000", "48000", "44100", "16000"])?;
    // The thread for the pipe takes as long as the rest of the run.
    let pipe = u
        .ratio(1, 4)?
        .then_some(usize::from(u.arbitrary::<u16>()?) + 1);
    let wrong_checksums = u.arbitrary()?;
    let changes = u.int_in_range(0..=MAX_CHANGES)?;
    let changes = iter::repeat_with(|| u.arbitrary()).take(changes);
    let changes = changes.collect::<arbitrary::Result<Vec<_>>>()?;
    let mut pages = split_pages(u.bytes(u.len())?);
    for change in changes {
        change_pages(&mut pages, change);
    }
    set_checksums(&mut pages, wrong_checksums);
    let file = pages.concat();

    let (problems, report) = report(&file);
    let streams = find_streams(&file);
    if streams.samples > MAX_DECODED_SAMPLES {
        return Ok(());
    }
    let mut args = vec!["--rate", rate];
    if sample_len == 4 {
        args.push("--float");
    }
    if is_stereo {
        args.push("--force-stereo");
    }
    let path = write_input(&file);
    let decoded = decode_file(&path, &args);
    if decoded.problems == Ok(0) && !streams.has_parallel {
        assert!(problems.is_ok(), "{problems:?}");
        for loss in LOSSES {
            assert!(!report.contains(loss), "decode does not report\n{report}");
        }
        assert!(
            invalid_packets(&report) <= streams.unplayed_invalid_packets,
            "decode does not report\n{report}"
        );
        if problems == Ok(0) {
            let channels = output_channels(&report, is_stereo);
            let rate = rate.parse::<u64>().unwrap();
            let samples = durations(&report).map(|samples| samples * rate / 48_000);
            let samples = samples.sum::<u64>();
            assert_eq!(
                decoded.data.len() as u64,
                sample_len * channels * samples,
                "{report}"
            );
        }
    }
    // `info` does not look into the packets of several coded streams, and `decode` refuses links with
    // other channels.
    if problems == Ok(0) && streams.links == 1 && report.contains("(family 0,") {
        assert_eq!(decoded.problems, Ok(0), "{report}");
    }
    // A pipe shows only its first link before the output starts.
    if let Some(piece_len) = pipe
        && streams.links == 1
    {
        assert_eq!(decode_pipe(&file, piece_len, &args), decoded, "from a pipe");
    }
    Ok(())
}

/// Splits a file in front of each page.
fn split_pages(file: &[u8]) -> Vec<Vec<u8>> {
    let mut pages = Vec::new();
    let mut start = 0;
    for at in 1..file.len() {
        if file[at..].starts_with(CAPTURE_PATTERN) {
            pages.push(file[start..at].to_vec());
            start = at;
        }
    }
    pages.push(file[start..].to_vec());
    pages
}

/// Changes the order or a field of the pages. Random bytes rarely do this.
fn change_pages(pages: &mut Vec<Vec<u8>>, [kind, at, value]: [u8; 3]) {
    let at = usize::from(at) % pages.len().max(1);
    let to = usize::from(value) % pages.len().max(1);
    let Some(page) = pages.get_mut(at) else {
        return;
    };
    match kind % 9 {
        0 => {
            pages.remove(at);
        }
        1 => {
            let page = page.clone();
            pages.insert(to, page);
        }
        2 => pages.swap(at, to),
        3 => {
            let copy = pages.clone();
            pages.extend(copy);
        }
        4 if page.len() > FIXED_LEN => page[5] ^= 1 << (value % 3),
        // The position moves by up to 1.36 seconds.
        5 if page.len() > FIXED_LEN => page[7] = page[7].wrapping_add(value),
        6 if page.len() > FIXED_LEN => page[14] ^= value,
        7 if page.len() > FIXED_LEN => page[18] = page[18].wrapping_add(value),
        // This is too long for a packet of a single stream.
        8 if page.len() > FIXED_LEN => {
            page.truncate(FIXED_LEN);
            page[26] = 255;
            page.extend(iter::repeat_n(255, 255 * 256));
        }
        _ => {}
    }
}

/// Sets the checksums, because the fuzzer cannot find them.
///
/// Each bit of `wrong_checksums` leaves every eighth page as it is.
fn set_checksums(pages: &mut [Vec<u8>], wrong_checksums: u8) {
    for (i, page) in pages.iter_mut().enumerate() {
        let Some(&segments) = page.get(FIXED_LEN - 1) else {
            continue;
        };
        let header_len = FIXED_LEN + usize::from(segments);
        let Some((header, body)) = page.split_at_mut_checked(header_len) else {
            continue;
        };
        let body_len = header[FIXED_LEN..].iter().copied().map(usize::from).sum();
        if let Some(body) = body.get(..body_len)
            && wrong_checksums >> (i % 8) & 1 == 0
        {
            Page::set_checksum(header, body).unwrap();
        }
    }
}

fn find_streams(file: &[u8]) -> Streams {
    let mut reader = Reader::new(file);
    let mut found = Streams::default();
    let mut streams = 0;
    let mut channels = 0;
    // The end of the last page in samples.
    let mut end = None;
    while let Ok(Some(event)) = reader.next_event() {
        match event {
            Event::Link => (streams, end) = (0, None),
            Event::Start(start) => {
                streams += 1;
                // `--force-stereo` writes mono with 2 channels.
                channels = u64::from(start.head.channels.max(2));
                found.links += usize::from(streams == 1);
                found.has_parallel |= streams > 1;
            }
            Event::Audio(_, page) => {
                let packets = page.packets.iter();
                let samples = packets.map(|packet| count_samples(packet, SampleRate::Hz48000));
                let samples = samples.map(|samples| samples.unwrap_or(0) as u64);
                let samples = samples.sum::<u64>();
                found.samples += samples * channels;
                if samples == 0 {
                    continue;
                }
                if page.is_last && page.granule.is_some_and(|granule| Some(granule) < end) {
                    let packets = page.packets.iter();
                    let invalid = packets.filter(|packet| Packet::parse(packet).is_err());
                    found.unplayed_invalid_packets += invalid.count() as u64;
                } else {
                    let next = end.map(|end: u64| end.saturating_add(samples));
                    end = page.granule.or(next);
                }
            }
        }
    }
    found
}

/// Returns the result of `info` and its report.
fn report(file: &[u8]) -> (Result<u64, String>, String) {
    let mut report = Vec::new();
    let problems = info::info(file, &mut report).map_err(|error| error.to_string());
    (problems, String::from_utf8(report).unwrap())
}

/// Returns the words after `label` in each line with this start.
fn values<'a>(report: &'a str, label: &str) -> impl Iterator<Item = Vec<&'a str>> {
    let lines = report.lines();
    let values = lines.filter_map(move |line| line.trim_start().strip_prefix(label));
    values.map(|value| value.split_whitespace().collect())
}

/// Returns the samples of each stream at 48 kHz.
fn durations(report: &str) -> impl Iterator<Item = u64> {
    values(report, "Duration:").map(|words| words[1].trim_start_matches('(').parse().unwrap())
}

/// Returns the number of invalid packets in all streams.
fn invalid_packets(report: &str) -> u64 {
    let problems = values(report, "Problem:");
    let counts = problems.filter_map(|words| match words[..] {
        ["invalid", "packets", count] => {
            Some(count.trim_matches(['(', ')']).parse::<u64>().unwrap())
        }
        _ => None,
    });
    counts.sum()
}

/// Returns the channels of the output of `decode`. There are two if the streams differ.
fn output_channels(report: &str, is_stereo: bool) -> u64 {
    let mut channels = values(report, "Channels:").map(|words| words[0].parse().unwrap());
    let first = channels.next().unwrap();
    if is_stereo || channels.any(|count: u64| count != first) {
        2
    } else {
        first
    }
}

fn write_input(file: &[u8]) -> PathBuf {
    let path = FOLDER.join("input");
    fs::write(&path, file).unwrap();
    path
}

/// Runs a command, and returns its output file.
fn run_command<T: Args>(
    command: impl FnOnce(&T) -> Result<u64, Error>,
    input: &Path,
    output: &str,
    args: &[&str],
) -> Outcome {
    let output = FOLDER.join(output);
    let _ = fs::remove_file(&output);
    let args = args.iter().map(OsStr::new);
    let args = args.chain([input.as_os_str(), output.as_os_str()]);
    let line = Line::<T>::try_parse_from(iter::once(OsStr::new("opurs")).chain(args));
    let problems = command(&line.unwrap().options).map_err(|error| error.to_string());
    Outcome {
        problems,
        data: fs::read(&output).unwrap_or_default(),
    }
}

fn decode_file(input: &Path, args: &[&str]) -> Outcome {
    run_command(decode::decode, input, "output.raw", args)
}

/// Decodes a file that comes through a pipe in pieces of `piece_len` bytes.
fn decode_pipe(file: &[u8], piece_len: usize, args: &[&str]) -> Outcome {
    let (mut reader, mut writer) = io::pipe().unwrap();
    let path = PathBuf::from(format!("/dev/fd/{}", reader.as_raw_fd()));
    thread::scope(|scope| {
        scope.spawn(move || {
            for piece in file.chunks(piece_len) {
                writer.write_all(piece).unwrap();
            }
        });
        let decoded = decode_file(&path, args);
        // After an error, the writer still waits for a reader.
        io::copy(&mut reader, &mut io::sink()).unwrap();
        decoded
    })
}

fn encode_samples(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let rate = if u.ratio(1, 8)? {
        u.int_in_range(100..=768_000)?
    } else {
        *u.choose(&[48_000_u32, 48_000, 44_100, 8000, 11_025, 96_000])?
    };
    let channels = u.int_in_range(1..=8_u16)?;
    let (code, bits) = *u.choose(&[(1_u16, 16_u16), (1, 8), (1, 24), (1, 32), (3, 32)])?;
    // At low rates, a few samples are already a second.
    let frames = u.int_in_range(0..=MAX_FRAMES.min(rate as usize))?;
    let args = draw_encoder_args(u)?;
    let frame_len = usize::from(channels) * usize::from(bits / 8);
    let data = draw_bytes(u, frames * frame_len)?;

    let input = write_input(&build_wav(code, bits, channels, rate, &data));
    let args = args.iter().map(String::as_str).collect::<Vec<_>>();
    let encoded = run_command(encode::encode, &input, "output.opus", &args);
    assert_eq!(encoded.problems, Ok(0), "{args:?}");
    let (problems, report) = report(&encoded.data);
    assert_eq!(problems, Ok(0), "{args:?}\n{report}");
    let samples = (frames as u64 * 48_000).div_ceil(rate.into());
    assert!(durations(&report).eq([samples]), "{args:?}\n{report}");
    let decoded = decode_file(&FOLDER.join("output.opus"), &["--rate", "48000", "--float"]);
    assert_eq!(decoded.problems, Ok(0), "{args:?}\n{report}");
    let channels = output_channels(&report, false);
    assert_eq!(
        decoded.data.len() as u64,
        4 * channels * samples,
        "{args:?}\n{report}"
    );
    Ok(())
}

fn draw_encoder_args(u: &mut Unstructured<'_>) -> arbitrary::Result<Vec<String>> {
    let mut args = vec!["--serial=1".to_owned()];
    args.push(format!("--comp={}", u.int_in_range(0..=10)?));
    let sizes = ["2.5", "5", "10", "20", "40", "60"];
    args.push(format!("--framesize={}", u.choose(&sizes)?));
    if u.arbitrary()? {
        // This is the limit for a mix to one channel.
        let bitrate = u.int_in_range(1..=1024)?;
        args.push(format!("--bitrate={bitrate}"));
    }
    if u.arbitrary()? {
        args.push(format!("--max-delay={}", u.int_in_range(0..=1000)?));
    }
    if u.arbitrary()? {
        args.push(format!("--padding={}", u.int_in_range(0..=70_000)?));
    }
    if u.arbitrary()? {
        args.push(format!("--expect-loss={}", u.int_in_range(0..=100)?));
    }
    for choice in [
        ["", "--cvbr", "--hard-cbr"],
        ["", "--music", "--speech"],
        ["", "--downmix-mono", "--downmix-stereo"],
        ["", "--no-downmix", "--no-phase-inv"],
    ] {
        args.push((*u.choose(&choice)?).to_owned());
    }
    args.retain(|arg| !arg.is_empty());
    Ok(args)
}

fn build_wav(code: u16, bits: u16, channels: u16, rate: u32, data: &[u8]) -> Vec<u8> {
    let frame_len = channels * (bits / 8);
    let mut wav = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
    wav.extend(code.to_le_bytes());
    wav.extend(channels.to_le_bytes());
    wav.extend(rate.to_le_bytes());
    wav.extend((rate * u32::from(frame_len)).to_le_bytes());
    wav.extend(frame_len.to_le_bytes());
    wav.extend(bits.to_le_bytes());
    wav.extend(b"data");
    wav.extend((data.len() as u32).to_le_bytes());
    wav.extend(data);
    wav
}

/// Runs `encode` with the rest of the input as its file.
// `claxon` does not compare checksums in a fuzzer, so changed frames are decoded too.
fn encode_file(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let mut file = u.bytes(u.len())?.to_vec();
    let is_ogg = is_ogg_flac(&file);
    if is_ogg {
        let mut pages = split_pages(&file);
        set_checksums(&mut pages, 0);
        file = pages.concat();
    }
    let is_flac = is_ogg || file.starts_with(FLAC_START);
    let mut comments = Comments::default();
    let metadata = Metadata::new(Path::new("input"), Discard::Nothing, &mut comments);
    let input = if is_ogg {
        Input::flac(Container::Ogg(OggFlac::new(&*file)), metadata)
    } else if is_flac {
        Input::flac(Container::Flac(&*file), metadata)
    } else {
        Input::wav(&*file, WavLength::Use)
    };
    let Ok(mut input) = input else { return Ok(()) };
    let mut samples = 0;
    // `encode` refuses input without channels.
    while input.channels > 0
        && samples <= MAX_SAMPLES
        && let Ok(pcm) = input.read(960)
        && !pcm.is_empty()
    {
        samples += pcm.len();
    }
    assert!(is_flac || samples <= file.len());
    // Below, a few samples are already a second, and above, the filter can take half a second.
    if samples <= MAX_SAMPLES && (8000..=192_000).contains(&input.rate) {
        let args = ["--comp", "0"];
        let encoded = run_command(encode::encode, &write_input(&file), "output.opus", &args);
        if encoded.problems.is_ok() {
            let (problems, report) = report(&encoded.data);
            assert!(problems.is_ok(), "{problems:?}");
            // The tags of a FLAC file are copied, also with their mistakes.
            let is_copied = |line: &str| line.contains("comments") || line.contains("pictures");
            let mut problems = report.lines().filter(|line| line.starts_with("  Problem:"));
            assert!(problems.all(|line| is_flac && is_copied(line)), "{report}");
        }
    }
    Ok(())
}
