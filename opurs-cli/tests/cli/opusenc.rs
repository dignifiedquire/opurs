//! Compares the files of `opurs encode` with those of `opusenc` from opus-tools.

use std::{f64::consts::TAU, fs, process::Command};

use crate::{
    encode::{Wav, split_tags, to_16_bits},
    files::{CONTINUED, split_pages},
    flac::{Coding, Flac, tag_block, to_integers},
    opusinfo::{Tools, setup_tools},
    pictures::{COVER, JPEG, Picture, png},
};

/// 3 seconds and a part of a frame.
const FRAMES: usize = 3 * 48_000 + 1234;

/// Options that `opurs` writes into the file in the same order.
const ARGS: [&[&str]; 32] = [
    &[],
    &["--bitrate", "6"],
    &["--bitrate", "24.5"],
    &["--bitrate", "510"],
    &["--vbr"],
    &["--cvbr"],
    &["--hard-cbr"],
    &["--music", "--bitrate", "20"],
    &["--speech", "--bitrate", "20"],
    &["--comp", "0"],
    &["--comp", "5"],
    &["--framesize", "2.5"],
    &["--framesize", "5"],
    &["--framesize", "10"],
    &["--framesize", "40"],
    &["--framesize", "60"],
    &["--expect-loss", "20"],
    &["--no-phase-inv", "--bitrate", "24"],
    &["--downmix-mono"],
    &["--downmix-stereo"],
    &["--no-downmix", "--bitrate", "40"],
    &["--bitrate", "40"],
    &["--max-delay", "0"],
    &["--max-delay", "39.99"],
    &["--max-delay", "20"],
    &["--max-delay", "100"],
    &["--padding", "0"],
    &["--padding", "1"],
    &["--padding", "65000"],
    &["--padding", "200000"],
    &[
        "--title",
        "One",
        "--artist",
        "Two",
        "--artist",
        "\u{e9}",
        "--album",
        "Three",
        "--tracknumber",
        "4",
        "--genre",
        "Five",
        "--date",
        "2026-01-02",
        "--comment",
        "X=A=B",
    ],
    &[
        "--hard-cbr",
        "--bitrate",
        "64",
        "--comp",
        "3",
        "--framesize",
        "60",
        "--serial",
        "5",
    ],
];

/// Returns tones with noise. Their volume changes, so that the encoder makes many decisions.
pub(crate) fn audio(channels: usize, frames: usize) -> Vec<f32> {
    let mut noise = 1u32;
    let samples = (0..frames * channels).map(|i| {
        noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let time = (i / channels) as f64 / 48_000.0;
        let hz = 220.0 + 110.0 * (i % channels) as f64;
        let tone = (time * hz * TAU).sin() * (time * 3.0 + (i % channels) as f64).sin();
        (0.4 * tone + 0.05 * f64::from(noise >> 16) / 65_536.0) as f32
    });
    samples.collect()
}

fn wav(channels: u16, frames: usize) -> Vec<u8> {
    Wav::new(channels, &to_16_bits(&audio(channels.into(), frames))).build()
}

/// Returns FLAC files with their options.
fn setup_flac_inputs() -> Vec<(String, Vec<u8>, Vec<&'static str>)> {
    let mut inputs = Vec::new();
    for channels in 1..=8 {
        for bits in [8, 12, 16, 20, 24] {
            let label = format!("FLAC with {channels} channels and {bits} bits");
            let pcm = audio(channels.into(), 5000).into_iter();
            // In loud audio, the number of bits has no effect.
            let quiet = pcm.map(|sample| sample / 16.0).collect::<Vec<_>>();
            let samples = to_integers(&quiet, bits);
            let flac = Flac::new(channels, bits, &samples);
            inputs.push((format!("{label} in Ogg"), flac.build_ogg(), Vec::new()));
            inputs.push((label, flac.build(), Vec::new()));
        }
    }
    let samples = to_integers(&audio(2, 5000), 16);
    let two = [
        Flac::new(2, 16, &samples).build_ogg(),
        Flac::new(2, 16, &samples).build_ogg(),
    ];
    inputs.push(("two FLAC files in Ogg".into(), two.concat(), Vec::new()));
    let mut damaged = Flac::new(2, 16, &samples).build();
    let middle = damaged.len() / 2;
    damaged[middle] ^= 1;
    inputs.push(("damaged FLAC".into(), damaged, Vec::new()));
    let mut loud = samples.clone();
    loud[5000] = 32_768;
    let loud = Flac::new(2, 16, &loud).build();
    inputs.push(("FLAC with too few bits".into(), loud, Vec::new()));
    let flac = Flac::new(2, 16, &samples);
    let invalid = Flac {
        coding: Coding::NegativeShift,
        ..Flac::new(2, 16, &samples)
    };
    let invalid = flac.build_with(&invalid, 2);
    inputs.push(("FLAC with a negative shift".into(), invalid, Vec::new()));
    let metadata = Flac::new(2, 17, &samples).metadata().concat();
    let damaged = [metadata, flac.frames().concat()].concat();
    inputs.push(("FLAC with damaged bits".into(), damaged, Vec::new()));
    let gains = tag_block(&[
        b"TITLE=\xc3\xa9",
        b"replaygain_reference_loudness=88 dB",
        b"REPLAYGAIN_TRACK_GAIN=-6.54 dB",
        b"REPLAYGAIN_ALBUM_GAIN=+1.23 dB",
        b"REPLAYGAIN_ALBUM_PEAK=1.0",
        b"no value",
        b"A=B=C",
    ]);
    let (icon, cover) = (png([32, 32], 8, 6, b""), png([640, 480], 8, 2, b""));
    let picture = |kind, data| Picture {
        kind,
        data,
        description: "Front",
        ..COVER
    };
    let address = Picture {
        mime_type: "-->\0hidden",
        ..picture(3, &cover)
    };
    let pictures = [
        picture(3, &cover),
        picture(1, &icon),
        picture(3, b"text"),
        picture(21, JPEG),
        address,
    ];
    let mut blocks = pictures.map(|picture| (6, picture.encode())).to_vec();
    blocks.insert(1, gains);
    blocks.push(tag_block(&[b"REPLAYGAIN_TRACK_GAIN=2"]));
    let flac = Flac {
        blocks,
        ..Flac::new(2, 16, &samples)
    };
    for args in [
        &[][..],
        &["--title", "One"],
        &["--discard-comments"],
        &["--discard-pictures"],
    ] {
        inputs.push(("FLAC with tags".into(), flac.build(), args.to_vec()));
        inputs.push((
            "FLAC with tags in Ogg".into(),
            flac.build_ogg(),
            args.to_vec(),
        ));
    }
    // The other processors have the same differences as with WAV.
    if cfg!(target_arch = "x86_64") {
        for rate in [8000, 22_050, 44_100, 96_000, 192_000, 768_000] {
            let flac = Flac {
                rate,
                ..Flac::new(2, 16, &samples)
            };
            inputs.push((format!("FLAC at {rate} Hz"), flac.build(), Vec::new()));
        }
    }
    inputs
}

/// Returns each input with its options.
fn setup_inputs() -> Vec<(String, Vec<u8>, Vec<&'static str>)> {
    let mut inputs = Vec::new();
    let mut add = |label: String, input: Vec<u8>, args: &[&'static str]| {
        inputs.push((label, input, args.to_vec()));
    };
    for args in ARGS {
        for channels in [2, 6] {
            add(format!("{channels} channels"), wav(channels, FRAMES), args);
        }
    }
    for channels in 1..=8 {
        for args in [
            &["--bitrate", "1000"][..],
            &["--comp", "9"],
            &["--downmix-mono"],
            &["--downmix-stereo"],
        ] {
            add(format!("{channels} channels"), wav(channels, 5000), args);
        }
    }
    for frames in [
        0, 1, 95, 96, 479, 480, 648, 649, 961, 1608, 1609, 96_000, 97_000, 121_000,
    ] {
        for size in ["2.5", "20", "60"] {
            add(
                format!("{frames} frames"),
                wav(1, frames),
                &["--framesize", size],
            );
        }
    }
    let speakers = [
        (2, 0),
        (1, 1),
        (1, 4),
        (2, 3),
        (4, 0x33),
        (5, 0x37),
        (6, 0x3f),
        (7, 0x70f),
        (8, 0x63f),
        (4, 0x603),
        (6, 0x60f),
        (7, 0x13f),
        (8, 0xff),
        (3, 0x3039),
    ];
    for (channels, speakers) in speakers {
        let data = to_16_bits(&audio(channels.into(), 5000));
        let wav = Wav {
            speakers: Some(speakers),
            ..Wav::new(channels, &data)
        };
        add(format!("channel mask {speakers:#x}"), wav.build(), &[]);
    }
    let float = audio(2, 5000);
    let bits_8 = float
        .iter()
        .map(|sample| (sample * 128.0 + 128.0) as u8)
        .collect::<Vec<_>>();
    let to_24_bits = |pcm: &[f32], scale: f32| {
        let samples = pcm
            .iter()
            .map(|sample| ((sample * scale) as i32).to_le_bytes());
        samples
            .flat_map(|[a, b, c, _]| [a, b, c])
            .collect::<Vec<_>>()
    };
    let bits_24 = to_24_bits(&float, 8_388_608.0);
    // In loud audio, the number of valid bits has no effect.
    let quiet = to_24_bits(&float, 32_768.0);
    let quiet_float = float.iter().map(|sample| sample / 256.0);
    let quiet_float = quiet_float.flat_map(f32::to_le_bytes).collect::<Vec<_>>();
    let float = float
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect::<Vec<_>>();
    for (code, bits, data) in [(1, 8, &bits_8), (1, 24, &bits_24), (3, 32, &float)] {
        add(
            format!("{bits} bits"),
            Wav {
                code,
                bits,
                ..Wav::new(2, data)
            }
            .build(),
            &[],
        );
    }
    for valid_bits in [0, 8, 12, 24, 25] {
        let wav = Wav {
            bits: 24,
            valid_bits: Some(valid_bits),
            speakers: Some(3),
            ..Wav::new(2, &quiet)
        };
        add(format!("{valid_bits} valid bits"), wav.build(), &[]);
    }
    let wav = Wav {
        code: 3,
        bits: 32,
        valid_bits: Some(8),
        speakers: Some(3),
        ..Wav::new(2, &quiet_float)
    };
    add("8 valid bits of float samples".into(), wav.build(), &[]);
    let bits_16 = to_16_bits(&audio(2, 5000));
    for (data, args) in [
        (&bits_8, &["--raw-bits", "8"][..]),
        (&bits_16, &["--raw"]),
        (&bits_16, &["--raw-chan", "1"]),
        (&bits_16, &["--raw-endianness", "1"]),
        (&bits_24, &["--raw-bits", "24"]),
    ] {
        add("raw samples".into(), data.clone(), args);
    }
    let len = 4 * 5000;
    for len in [
        0,
        1,
        16,
        20,
        len - 4000,
        len - 3,
        len,
        len + 4000,
        0x7ffe_ffff,
        0x7fff_0000,
        u32::MAX,
    ] {
        let wav = Wav {
            len,
            ..Wav::new(2, &bits_16)
        }
        .build();
        add(format!("length {len}"), wav.clone(), &[]);
        add(format!("length {len}"), wav, &["--ignorelength"]);
    }
    // Only the SSE code of libopusenc adds the products of the resampler in the same order as ours.
    if !cfg!(target_arch = "x86_64") {
        return inputs;
    }
    // Below 200 Hz, `opusenc` ends with an error for some lengths of the packets.
    for rate in [
        200, 8000, 11_025, 16_000, 22_050, 44_099, 44_100, 47_999, 88_200, 96_000, 192_000, 768_000,
    ] {
        for (frames, channels) in [(0, 1), (1, 2), (479, 1), (480, 2), (5000, 1), (10_007, 2)] {
            let data = to_16_bits(&audio(channels.into(), frames));
            let wav = Wav {
                rate,
                ..Wav::new(channels, &data)
            };
            let label = format!("{frames} frames at {rate} Hz");
            add(label, wav.build(), &["--framesize", "60"]);
        }
    }
    let raw = ["--raw", "--raw-rate", "32000", "--downmix-mono"];
    add("raw samples at 32000 Hz".into(), bits_16, &raw);
    inputs
}

/// The parts of a file, without the values that state the program.
#[derive(Debug, PartialEq)]
struct Parts {
    pages: Vec<Vec<u8>>,
    /// The flags and the position of each page of the comment header.
    comment_pages: Vec<Vec<u8>>,
    tags: Vec<String>,
}

/// Returns the parts of a file and the length of its padding.
fn split_file(file: &[u8]) -> (Parts, usize) {
    let mut pages = split_pages(file);
    let is_continued = |page: &&Vec<u8>| page[5] & CONTINUED != 0;
    let count = 1 + pages[2..].iter().take_while(is_continued).count();
    let comments = pages.drain(1..=count).collect::<Vec<_>>();
    let bodies = comments
        .iter()
        .map(|page| &page[27 + usize::from(page[26])..]);
    let (_, mut tags, padding) = split_tags(&bodies.collect::<Vec<_>>().concat());
    assert!(tags.remove(0).starts_with("ENCODER="));
    assert!(padding.iter().all(|&byte| byte == 0));
    let comment_pages = comments.iter().map(|page| page[5..14].to_vec()).collect();
    (
        Parts {
            pages,
            comment_pages,
            tags,
        },
        padding.len(),
    )
}

impl Tools {
    fn encode_input(&self, command: &mut Command, args: &[&str]) -> Vec<u8> {
        let output = self.files.join("output.opus");
        let _ = fs::remove_file(&output);
        let command = command.args(args).arg(self.files.join("input"));
        command.arg(&output).output().unwrap();
        fs::read(output).unwrap()
    }
}

#[test]
#[ignore = "needs the programs of opus-tools in the folder OPUS_TOOLS"]
fn the_files_equal_those_of_opusenc() {
    let tools = setup_tools("opusenc");
    let mut differences = Vec::new();
    let inputs = [setup_inputs(), setup_flac_inputs()].concat();
    for (label, input, args) in &inputs {
        fs::write(tools.files.join("input"), input).unwrap();
        let mut args = args.clone();
        if !args.contains(&"--serial") {
            let place = args
                .iter()
                .position(|arg| *arg == "--padding")
                .unwrap_or(args.len());
            args.splice(place..place, ["--serial", "77"]);
        }
        let mut opusenc = Command::new(tools.programs.join("opusenc"));
        let theirs = split_file(&tools.encode_input(opusenc.arg("--quiet"), &args));
        let mut opurs = Command::new(env!("CARGO_BIN_EXE_opurs"));
        let ours = split_file(&tools.encode_input(opurs.arg("encode"), &args));
        // The padding fills the last segment, and the vendors have other lengths.
        if theirs.0 != ours.0 || theirs.1.abs_diff(ours.1) >= 255 {
            let (theirs, ours) = (theirs.0, ours.0);
            let pairs = theirs.pages.iter().zip(&ours.pages);
            let equal = pairs.take_while(|(theirs, ours)| theirs == ours).count();
            let [theirs, ours] = [theirs, ours].map(|parts| (parts.pages.len(), parts.tags));
            differences.push(format!(
                "{label} | {args:?} | {equal} | {theirs:?} | {ours:?}"
            ));
        }
    }
    println!("{} files compared", inputs.len());
    assert!(
        differences.is_empty(),
        "input | options | equal pages | opusenc | opurs\n{}",
        differences.join("\n")
    );
}
