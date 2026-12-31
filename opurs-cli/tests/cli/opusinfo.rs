//! Compares the values of `opurs info` with those of `opusinfo` from opus-tools.

use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    f64::consts::TAU,
    fs,
    path::PathBuf,
    process::Command,
};

use crate::{
    files::{
        CONTINUED, FIRST, LAST, NO_POSITION, PRE_SKIP, head, page, page_of_segments, renumber,
        set_checksum, set_position, split_pages, tags,
    },
    info::info_of_files,
};

const RATE: usize = 48_000;
const SERIAL: u32 = 77;

/// A PNG with 16x9 pixels, without the image.
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR\0\0\0\x10\0\0\0\x09\x08\x02\0\0\0\0\0\0\0";

/// Values that differ on purpose.
struct Known {
    files: &'static [&'static str],
    labels: &'static [&'static str],
    reason: &'static str,
}

/// The labels of all values of a stream with audio.
const ALL: &[&str] = &[
    "Bitrate",
    "Bitrate with overhead",
    "Channels",
    "Comments",
    "Constant bitrate",
    "Gain",
    "Length",
    "Overhead",
    "Packet durations",
    "Page durations",
    "Pre-skip",
    "Rate",
    "Serial",
    "Size",
    "Vendor",
];

const KNOWN: &[Known] = &[
    Known {
        files: &["0 samples", "end before the first sample"],
        labels: &["Bitrate", "Bitrate with overhead", "Constant bitrate"],
        reason: "there is no bitrate without audio",
    },
    Known {
        files: &[
            "missing page",
            "missing page before the end",
            "wrong checksum",
            "empty packet",
            "invalid packet",
        ],
        labels: &["Bitrate", "Bitrate with overhead"],
        reason: "opusinfo also divides by the time without audio",
    },
    Known {
        files: &[
            "small first position",
            "end too late",
            "open packet without the continued flag",
        ],
        labels: &["Length", "Bitrate", "Bitrate with overhead"],
        reason: "opusinfo takes the length from the wrong position, not from the packets",
    },
    Known {
        files: &["continued flag without an open packet"],
        labels: &["Length", "Bitrate with overhead", "Overhead"],
        reason: "opusinfo counts neither the time nor the bytes of the dropped packet as missing",
    },
    Known {
        files: &["page after the end"],
        labels: &[
            "Length",
            "Bitrate",
            "Bitrate with overhead",
            "Size",
            "Overhead",
            "Page durations",
        ],
        reason: "opusinfo leaves the page out, but players play it",
    },
    Known {
        files: &["page of another version"],
        labels: &[
            "Bitrate",
            "Bitrate with overhead",
            "Size",
            "Overhead",
            "Page durations",
        ],
        reason: "opusinfo counts the page, but does not read its packets",
    },
    Known {
        files: &["repeated start"],
        labels: &["Size", "Overhead"],
        reason: "the repeated page belongs to no stream",
    },
    Known {
        files: &["copy behind itself"],
        labels: ALL,
        reason: "opusinfo leaves the second stream out",
    },
    Known {
        files: &["no audio"],
        labels: &[
            "Channels", "Gain", "Length", "Overhead", "Pre-skip", "Rate", "Size",
        ],
        reason: "opusinfo shows no values of an empty stream",
    },
    Known {
        files: &["two packets on the first page"],
        labels: ALL,
        reason: "opusinfo goes on after an invalid header, and players refuse the file",
    },
    Known {
        files: &["more fields in version 1"],
        labels: &["Serial"],
        reason: "players refuse the file, but opusinfo shows the number of the stream",
    },
    Known {
        files: &["other codec without an end"],
        labels: &["Problems"],
        reason: "opusinfo also checks the end of streams that have another codec",
    },
    Known {
        files: &["frame with 1276 bytes"],
        labels: &["Bitrate", "Bitrate with overhead", "Page durations"],
        reason: "opusinfo checks only the first byte and the number of frames, not the lengths",
    },
    Known {
        files: &["two frames with an odd length"],
        labels: &[
            "Bitrate",
            "Bitrate with overhead",
            "Packet durations",
            "Page durations",
        ],
        reason: "opusinfo checks only the first byte and the number of frames, not the lengths",
    },
    Known {
        files: &["invalid packet on a page that ends before its start"],
        labels: &["Packet durations", "Page durations"],
        reason: "opusinfo checks only the first byte and the number of frames, not the lengths",
    },
    Known {
        files: &["invalid comments"],
        labels: &["Comments"],
        reason: "opusinfo leaves invalid comments out",
    },
];

/// The values of a report by the place of the stream in the file and a label.
type Values = BTreeMap<(usize, &'static str), String>;

pub(crate) struct Tools {
    pub(crate) programs: PathBuf,
    /// A folder for the files of a single test.
    pub(crate) files: PathBuf,
}

pub(crate) fn setup_tools(folder: &str) -> Tools {
    let programs = env::var_os("OPUS_TOOLS").expect("OPUS_TOOLS is the folder of opus-tools");
    let files = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(folder);
    fs::create_dir_all(&files).unwrap();
    Tools {
        programs: programs.into(),
        files,
    }
}

impl Tools {
    fn encode_raw(&self, channels: usize, rate: usize, frames: usize, args: &[&str]) -> Vec<u8> {
        let mut noise = 1u32;
        let pcm = (0..frames * channels).flat_map(|i| {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let time = (i / channels) as f64 / rate as f64;
            let hz = 440.0 + 110.0 * (i % channels) as f64;
            let sine = (time * hz * TAU).sin() * (time * 5.0).sin();
            ((8000.0 * sine) as i16 + (noise >> 23) as i16).to_le_bytes()
        });
        let (input, output) = (self.files.join("input.raw"), self.files.join("output.opus"));
        fs::write(&input, pcm.collect::<Vec<_>>()).unwrap();
        let output_of_opusenc = Command::new(self.programs.join("opusenc"))
            .args(["--quiet", "--serial", &SERIAL.to_string(), "--raw"])
            .args(["--raw-rate", &rate.to_string()])
            .args(["--raw-chan", &channels.to_string()])
            .args(args)
            .args([&input, &output])
            .output()
            .unwrap();
        assert!(output_of_opusenc.status.success(), "{output_of_opusenc:?}");
        fs::read(output).unwrap()
    }

    fn encode(&self, channels: usize, args: &[&str]) -> Vec<Vec<u8>> {
        split_pages(&self.encode_raw(channels, RATE, 4 * RATE + 1234, args))
    }

    /// Returns the values of `opusinfo` and of `opurs info`.
    fn info(&self, file: &[u8]) -> [Values; 2] {
        let path = self.files.join("file.opus");
        fs::write(&path, file).unwrap();
        let output = Command::new(self.programs.join("opusinfo"))
            .arg(&path)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        let mut theirs = opusinfo_values(&text);
        theirs.insert(
            (0, "Problems"),
            (output.status.code() != Some(0)).to_string(),
        );
        let report = info_of_files(&[&path]);
        let mut ours = opurs_values(&report.text);
        ours.insert((0, "Problems"), (report.code != 0).to_string());
        [theirs, ours]
    }
}

/// Returns all numbers in `text`.
fn numbers(text: &str) -> Vec<f64> {
    let words = text.split(|char: char| !char.is_ascii_alphanumeric() && !"+-.".contains(char));
    let words = words.map(|word| word.trim_end_matches("ms").trim_end_matches('s'));
    words.filter_map(|word| word.parse().ok()).collect()
}

fn joined(numbers: &[f64]) -> String {
    let numbers = numbers.iter().map(f64::to_string);
    numbers.collect::<Vec<_>>().join(", ")
}

/// Returns a comment of `opusinfo` in the form of `opurs info`.
fn comment_text(comment: &str) -> String {
    let (field, value) = comment.split_once('=').unwrap();
    let parts = value.split('|').collect::<Vec<_>>();
    let &[kind, mime_type, "", size, data] = &parts[..] else {
        return format!("{field}: {value}");
    };
    let size = size.split('x').collect::<Vec<_>>();
    let &[width, height, depth] = &size[..] else {
        panic!("{comment}")
    };
    let len = joined(&numbers(data));
    format!("{field}: type {kind}, {mime_type}, {width}x{height}, {depth} bits, {len} bytes")
}

fn opusinfo_values(text: &str) -> Values {
    let mut values = Values::new();
    let (mut streams, mut with_tags, mut place) = (0, 0, 0);
    let mut numbers_of_streams = Vec::new();
    for line in text.lines() {
        if let Some((head, codec)) = line.split_once("): type ") {
            let (head, serial) = head.split_once(", serial: ").unwrap();
            if codec == "opus" {
                numbers_of_streams.push(head.rsplit('#').next().unwrap().to_owned());
                values.insert((streams, "Serial"), format!("0x{serial}"));
                streams += 1;
            }
        } else if let Some(vendor) = line.strip_prefix("Encoded with ") {
            place = with_tags;
            with_tags += 1;
            values.insert((place, "Vendor"), vendor.to_owned());
            values.insert((place, "Comments"), String::new());
        } else if let Some(number) = line.strip_prefix("Opus stream ") {
            let number = number.trim_end_matches(':');
            place = numbers_of_streams
                .iter()
                .position(|other| other == number)
                .unwrap();
        } else if let Some(line) = line.strip_prefix('\t') {
            let mut insert = |label, value| values.insert((place, label), value);
            let value = line.split_once(": ").map(|(_, value)| value.trim_start());
            let all = numbers(line.split_once(": ").map_or("", |(_, value)| value));
            match line.split(':').next().unwrap() {
                "Pre-skip" => insert("Pre-skip", joined(&all)),
                "Playback gain" => insert("Gain", joined(&all)),
                "Channels" => insert("Channels", joined(&all)),
                "Original sample rate" => insert("Rate", joined(&all)),
                "Streams" => insert("Streams", joined(&numbers(line))),
                "Channel Mapping Family" => {
                    insert("Family", joined(&all[..1]));
                    insert("Map", joined(&all[1..]))
                }
                "Packet duration" => insert("Packet durations", joined(&all)),
                "Page duration" => insert("Page durations", joined(&all)),
                "Total data length" => {
                    insert("Size", joined(&all[..1]));
                    insert("Overhead", joined(&all[1..]))
                }
                "Playback length" => {
                    let (minutes, seconds) = value.unwrap().split_once("m:").unwrap();
                    let (hours, minutes) = minutes.split_once("h:").unwrap_or(("0", minutes));
                    let [hours, minutes, seconds] = [hours, minutes, seconds]
                        .map(|number| numbers(number).first().copied().unwrap());
                    let millis = 1000.0 * ((60.0 * hours + minutes) * 60.0 + seconds);
                    insert("Length", millis.to_string())
                }
                "Average bitrate" => {
                    insert("Bitrate", joined(&all[1..]));
                    insert("Bitrate with overhead", joined(&all[..1]));
                    insert("Constant bitrate", line.contains("hard-CBR").to_string())
                }
                "ERROR" => None,
                _ if line.contains('=') => {
                    let comments = values.get_mut(&(place, "Comments")).unwrap();
                    comments.push_str(&comment_text(line));
                    comments.push('\n');
                    None
                }
                _ => None,
            };
        }
    }
    values
}

fn opurs_values(text: &str) -> Values {
    let mut values = Values::new();
    let mut place = None;
    for line in text.lines() {
        if line.starts_with("Stream ") {
            place = Some(place.map_or(0, |place| place + 1));
        }
        let Some(place) = place else { continue };
        let mut insert = |label, value| values.insert((place, label), value);
        if let Some(comment) = line.strip_prefix("    ") {
            let comments = values.get_mut(&(place, "Comments")).unwrap();
            comments.push_str(comment);
            comments.push('\n');
            continue;
        }
        let Some((label, value)) = line
            .strip_prefix("  ")
            .and_then(|line| line.split_once(':'))
        else {
            continue;
        };
        let value = value.trim_start();
        let all = numbers(value);
        match label {
            "Serial number" => insert("Serial", value.to_owned()),
            "Channels" => {
                insert("Channels", joined(&all[..1]));
                if all[1] != 0.0 {
                    insert("Family", joined(&all[1..2]));
                    if all[2] > 1.0 {
                        insert("Streams", joined(&all[2..]));
                    }
                    insert("Map", String::new());
                }
                None
            }
            "Channel map" => insert("Map", value.to_owned()),
            "Original rate" => insert("Rate", joined(&all)),
            "Pre-skip" => insert("Pre-skip", joined(&all)),
            "Gain" => insert("Gain", joined(&all)),
            "Duration" => insert("Length", (all[2] / 48.0).to_string()),
            "Missing" => {
                let length = values[&(place, "Length")].parse::<f64>().unwrap();
                values.insert((place, "Length"), (length + all[2] / 48.0).to_string())
            }
            "Size" => {
                insert("Size", joined(&all[..1]));
                insert("Overhead", joined(&all[1..]))
            }
            "Bitrate" => {
                insert("Bitrate", joined(&all[..1]));
                insert("Bitrate with overhead", joined(&all[1..]));
                insert("Constant bitrate", value.contains("constant").to_string())
            }
            "Page duration" => insert("Page durations", joined(&[all[1], all[2], all[0]])),
            "Durations" => {
                // Invalid packets have no duration, so the shares can add up to less than 100.
                let shares = all.chunks(2).map(|pair| pair[1]).sum::<f64>();
                let sum = all.chunks(2).map(|pair| pair[0] * pair[1]).sum::<f64>();
                let average = sum / shares;
                let (min, max) = (all[0], all[all.len() - 2]);
                insert("Packet durations", joined(&[max, average, min]))
            }
            "Written by" => {
                insert("Vendor", value.to_owned());
                insert("Comments", String::new())
            }
            _ => None,
        };
    }
    values
}

/// Returns how much the digits of the reports can change a value.
fn tolerance(label: &str, value: f64) -> f64 {
    match label {
        // `opusinfo` cuts the length off at a millisecond.
        "Length" => 1.001,
        "Gain" => 0.00001 * value.abs(),
        "Overhead" => 0.006 + 0.005 * value,
        "Bitrate" | "Bitrate with overhead" => 0.051 + 0.0005 * value,
        "Packet durations" | "Page durations" => 0.101,
        _ => 0.0,
    }
}

fn is_equal(label: &str, theirs: &str, ours: &str) -> bool {
    let (left, right) = (numbers(theirs), numbers(ours));
    let is_close = |(&left, &right): (&f64, &f64)| (left - right).abs() <= tolerance(label, left);
    theirs == ours
        || tolerance(label, 1.0) > 0.0
            && left.len() == right.len()
            && left.iter().zip(&right).all(is_close)
}

/// Returns files of opusenc and damaged variants of them.
pub(crate) fn setup_files(tools: &Tools) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let mut add = |label: &str, pages: &[Vec<u8>]| files.push((label.to_owned(), pages.concat()));
    let stereo = tools.encode(2, &[]);
    let mono = tools.encode(1, &["--serial", "5"]);
    add("stereo", &stereo);
    add("mono", &mono);
    add("5.1", &tools.encode(6, &[]));
    for milliseconds in ["2.5", "5", "10", "40", "60"] {
        let pages = tools.encode(2, &["--framesize", milliseconds]);
        add(&format!("frames of {milliseconds} ms"), &pages);
    }
    add(
        "constant",
        &tools.encode(2, &["--hard-cbr", "--bitrate", "64"]),
    );
    add(
        "constrained",
        &tools.encode(2, &["--cvbr", "--bitrate", "64"]),
    );
    add("speech", &tools.encode(1, &["--speech", "--bitrate", "12"]));
    add("short pages", &tools.encode(2, &["--max-delay", "20"]));
    for rate in [8000, 16_000, 44_100, 96_000, 192_000] {
        let file = tools.encode_raw(2, rate, rate + 7, &[]);
        add(&format!("{rate} Hz"), &split_pages(&file));
    }
    for frames in [0, 1, 100, 960, 961] {
        let file = tools.encode_raw(2, RATE, frames, &[]);
        add(&format!("{frames} samples"), &split_pages(&file));
    }
    let picture = tools.files.join("picture.png");
    fs::write(&picture, PNG).unwrap();
    let args = ["--title", "Ä ö ü", "--artist", "A", "--artist", "B"];
    let args = [&args[..], &["--comment", "KEY=a=b", "--picture"]].concat();
    let args = [&args[..], &[picture.to_str().unwrap()]].concat();
    add("comments", &tools.encode(2, &args));

    let stereo_with = |change: &dyn Fn(&mut Vec<Vec<u8>>)| {
        let mut pages = stereo.clone();
        change(&mut pages);
        pages
    };
    let with_head = |new: &[u8]| stereo_with(&|pages| pages[0] = page(FIRST, 0, SERIAL, 0, &[new]));
    let end = position(&stereo[stereo.len() - 1]);
    let last = stereo.len() - 1;
    let packet = &[0xfc; 100][..];

    add("gain", &with_head(&head(2, 0, &[])));
    let mut version_2 = head(2, 0, &[1, 2, 3]);
    version_2[8] = 2;
    add("version 2", &with_head(&version_2));
    let mut no_rate = head(2, 0, &[]);
    no_rate[12..16].fill(0);
    add("unknown rate", &with_head(&no_rate));
    add("family 2", &with_head(&head(1, 2, &[1, 1, 0])));
    let matrix = [&[1, 1][..], &[0; 4 * 2 * 2]].concat();
    add("family 3", &with_head(&head(4, 3, &matrix)));
    add("family 255", &with_head(&head(2, 255, &[1, 1, 1, 0])));
    add("chained", &[&stereo[..], &mono].concat());
    let pairs = stereo.iter().zip(&mono);
    let pages = pairs.flat_map(|(first, second)| [first.clone(), second.clone()]);
    add("two streams at once", &pages.collect::<Vec<_>>());
    add(
        "late start",
        &stereo_with(&|pages| {
            for page in &mut pages[2..] {
                let position = position(page);
                set_position(page, position + 1_000_000);
            }
        }),
    );

    add("missing page", &stereo_with(&|pages| drop(pages.remove(3))));
    add(
        "missing page before the end",
        &stereo_with(&|pages| drop(pages.remove(last - 1))),
    );
    add("wrong checksum", &stereo_with(&|pages| pages[3][300] ^= 1));
    add(
        "gap in the numbers",
        &stereo_with(&|pages| renumber(9, &mut pages[3..])),
    );
    add(
        "numbers that wrap around",
        &stereo_with(&|pages| renumber(u32::MAX - 1, &mut pages[3..])),
    );
    add(
        "page of another version",
        &stereo_with(&|pages| {
            pages[3][4] = 1;
            set_checksum(&mut pages[3]);
        }),
    );
    add(
        "continued flag without an open packet",
        &stereo_with(&|pages| {
            pages[3][5] |= CONTINUED;
            set_checksum(&mut pages[3]);
        }),
    );
    let segments = [packet, &[0xfc; 255]];
    let open = page_of_segments(0, position(&stereo[2]) + 960, SERIAL, 3, &segments);
    add(
        "open packet without the continued flag",
        &stereo_with(&|pages| pages[3] = open.clone()),
    );
    add("cut end", &stereo[..last]);
    add(
        "cut page",
        &stereo_with(&|pages| {
            pages.truncate(last);
            pages[last - 1].truncate(1000);
        }),
    );
    add(
        "garbage in front",
        &[&[vec![b'x'; 3000]], &stereo[..]].concat(),
    );
    add(
        "garbage in between",
        &stereo_with(&|pages| pages.insert(3, vec![0; 3000])),
    );
    add(
        "small first position",
        &stereo_with(&|pages| set_position(&mut pages[2], 100)),
    );
    add(
        "end too late",
        &stereo_with(&|pages| set_position(&mut pages[last], end + 48_000)),
    );
    for index in [3, last - 1] {
        let pages = stereo_with(&|pages| set_position(&mut pages[index], NO_POSITION));
        add(&format!("no position on page {index}"), &pages);
    }
    let long_frame = [0xfc; 1277];
    for (label, invalid) in [
        ("empty packet", &b""[..]),
        ("invalid packet", b"\xff\0"),
        ("frame with 1276 bytes", &long_frame),
        ("two frames with an odd length", &[0xfd, 1, 2, 3]),
    ] {
        let position = position(&stereo[2]) + 5 * 960;
        let packets = [packet, packet, invalid, packet, packet];
        let new = page(0, position, SERIAL, 3, &packets);
        add(label, &[&stereo[..3], &[new]].concat());
    }
    let packets = [packet, &[0xfd, 1, 2, 3], packet, packet, packet];
    let new = page(LAST, position(&stereo[2]) - 1, SERIAL, 3, &packets);
    add(
        "invalid packet on a page that ends before its start",
        &[&stereo[..3], &[new]].concat(),
    );
    let new = page(LAST, (PRE_SKIP - 1).into(), SERIAL, 2, &[packet]);
    let pages = [&stereo[..2], &[new]].concat();
    add("end before the first sample", &pages);
    let end_of_long_page = position(&stereo[2]) + 60 * 960;
    let new = page(LAST, end_of_long_page, SERIAL, 3, &[packet; 60]);
    add("page of 1.2 seconds", &[&stereo[..3], &[new]].concat());
    let vorbis = [
        page(FIRST, 0, 5, 0, &[b"\x01vorbis"]),
        page(0, 0, 5, 1, &[b"\x03vorbis"]),
    ];
    let [first, second] = vorbis;
    let streams = [&[stereo[0].clone(), first, second], &stereo[1..]];
    add("other codec without an end", &streams.concat());
    add(
        "position without a packet",
        &stereo_with(&|pages| {
            pages.insert(3, page(0, position(&stereo[2]), SERIAL, 0, &[]));
            renumber(0, pages);
        }),
    );
    let new = page(LAST, position(&stereo[2]) + 100, SERIAL, 3, &[packet; 3]);
    add("long cut at the end", &[&stereo[..3], &[new]].concat());
    let sequence = u32::try_from(stereo.len()).unwrap();
    let new = page(0, end + 960, SERIAL, sequence, &[packet]);
    add(
        "page after the end",
        &stereo_with(&|pages| pages.push(new.clone())),
    );
    add("copy behind itself", &[&stereo[..], &stereo].concat());
    add(
        "repeated start",
        &stereo_with(&|pages| pages.insert(0, stereo[0].clone())),
    );
    add(
        "start flag in the middle",
        &stereo_with(&|pages| {
            pages[3][5] |= FIRST;
            set_checksum(&mut pages[3]);
        }),
    );
    add("no start", &stereo[1..]);
    add(
        "second stream without a start",
        &[&stereo[..], &mono[1..]].concat(),
    );
    add("no audio", &stereo[..2]);
    add(
        "missing page between the headers",
        &stereo_with(&|pages| renumber(2, &mut pages[1..])),
    );
    add("more fields in version 1", &with_head(&head(2, 0, &[9])));
    let two = page(FIRST, 0, SERIAL, 0, &[&head(2, 0, &[]), b"x"]);
    add(
        "two packets on the first page",
        &stereo_with(&|pages| pages[0] = two.clone()),
    );
    let vorbis = page(FIRST | LAST, 0, 9, 0, &[b"\x01vorbis"]);
    add(
        "Vorbis",
        &stereo_with(&|pages| pages.insert(1, vorbis.clone())),
    );
    let comments = [
        &b"no value"[..],
        b"T\xff=a",
        b"TITLE=\xff",
        b"=empty",
        b"ok=1",
    ];
    let new = page(0, 0, SERIAL, 1, &[&tags(&comments)]);
    add(
        "invalid comments",
        &stereo_with(&|pages| pages[1] = new.clone()),
    );
    files
}

fn position(page: &[u8]) -> u64 {
    u64::from_le_bytes(page[6..14].try_into().unwrap())
}

#[test]
#[ignore = "needs the programs of opus-tools in the folder OPUS_TOOLS"]
fn the_values_equal_those_of_opusinfo() {
    let tools = setup_tools("opusinfo");
    let (mut compared, mut differences, mut used) = (0, Vec::new(), BTreeSet::new());
    for (file, content) in setup_files(&tools) {
        let [theirs, ours] = tools.info(&content);
        let keys = theirs.keys().chain(ours.keys()).collect::<BTreeSet<_>>();
        for key @ (place, label) in keys {
            compared += 1;
            let value = |values: &Values| values.get(key).cloned().unwrap_or_default();
            let (theirs, ours) = (value(&theirs), value(&ours));
            if is_equal(label, &theirs, &ours) {
                continue;
            }
            let is_known =
                |known: &Known| known.files.contains(&&*file) && known.labels.contains(label);
            if KNOWN.iter().any(is_known) {
                used.insert((file.clone(), *label));
            } else {
                let place = place + 1;
                differences.push(format!("{file} | {place} | {label} | {theirs} | {ours}"));
            }
        }
    }
    let mut unused = Vec::new();
    for known in KNOWN {
        for &file in known.files {
            let labels = known.labels.iter();
            let labels = labels.filter(|&&label| !used.contains(&(file.to_owned(), label)));
            unused.extend(labels.map(|label| format!("{file} | {label} | {}", known.reason)));
        }
    }
    println!("{compared} values compared");
    assert!(
        differences.is_empty() && unused.is_empty(),
        "file | stream | value | opusinfo | opurs\n{}\nno longer different: {unused:?}",
        differences.join("\n")
    );
}
