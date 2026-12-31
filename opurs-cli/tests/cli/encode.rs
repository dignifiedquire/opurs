//! Tests `opurs encode`.

use std::{
    f64::consts::TAU,
    fs::{self, File},
    io::Write,
    process::{Command, Stdio},
    thread,
};

use opurs::{
    Application, Bitrate, Complexity, FrameDuration, LsbDepth, PacketLoss, PhaseInversion,
    RateControl, SampleRate, Signal,
    multistream::{Encoder, MappingFamily},
};

use crate::{
    decode::{EXACT, assert_same_file, decode_to, setup_path},
    files::{CONTINUED, NO_POSITION, split_pages},
    info::info,
    opusenc::audio,
};

/// The longest data of a WAV file with a length that can be true.
const MAX_WAV_LEN: u32 = 0x7ffe_ffff;

pub(crate) struct EncodedFile {
    pub(crate) code: i32,
    /// `None` if the program did not create the output.
    pub(crate) data: Option<Vec<u8>>,
    pub(crate) errors: String,
}

impl EncodedFile {
    pub(crate) fn pages(&self) -> Vec<Vec<u8>> {
        split_pages(self.data.as_deref().unwrap())
    }

    /// Returns the packets with audio, each of which is on a single page.
    fn packets(&self) -> Vec<Vec<u8>> {
        let mut packets = vec![Vec::new()];
        for page in &self.pages()[2..] {
            let (header, mut body) = page.split_at(27 + usize::from(page[26]));
            for &len in &header[27..] {
                let segment = body.split_off(..usize::from(len)).unwrap();
                packets.last_mut().unwrap().extend(segment);
                if len < 255 {
                    packets.push(Vec::new());
                }
            }
        }
        packets.pop();
        packets
    }

    /// Returns the vendor, the tags and the padding.
    pub(crate) fn tags(&self) -> (String, Vec<String>, Vec<u8>) {
        let page = &self.pages()[1];
        split_tags(&page[27 + usize::from(page[26])..])
    }
}

/// Splits a comment header into the vendor, the tags and the padding.
pub(crate) fn split_tags(packet: &[u8]) -> (String, Vec<String>, Vec<u8>) {
    let (vendor, mut rest) = split_string(&packet[8..]);
    let count = rest.split_off(..4).unwrap()[0];
    let tags = (0..count).map(|_| {
        let (tag, after) = split_string(rest);
        rest = after;
        tag
    });
    let tags = tags.collect();
    (vendor, tags, rest.to_vec())
}

fn split_string(data: &[u8]) -> (String, &[u8]) {
    let (len, rest) = data.split_first_chunk().unwrap();
    let (string, rest) = rest.split_at(u32::from_le_bytes(*len) as usize);
    (String::from_utf8(string.to_vec()).unwrap(), rest)
}

pub(crate) fn encode(input: &[u8], args: &[&str]) -> EncodedFile {
    let (path, output) = (setup_path("input.wav"), setup_path("output.opus"));
    fs::write(&path, input).unwrap();
    let _ = fs::remove_file(&output);
    let mut command = Command::new(env!("CARGO_BIN_EXE_opurs"));
    let result = command
        .arg("encode")
        .args(args)
        .args([&path, &output])
        .output()
        .unwrap();
    assert!(result.stdout.is_empty());
    EncodedFile {
        code: result.status.code().unwrap(),
        data: fs::read(&output).ok(),
        errors: String::from_utf8(result.stderr).unwrap(),
    }
}

/// Returns a tone for each channel. All of them are low enough for the subwoofer.
pub(crate) fn tones(channels: usize, frames: usize) -> Vec<f32> {
    let samples = (0..frames * channels).map(|i| {
        let time = (i / channels) as f64 / 48_000.0;
        let hz = 40.0 + 13.0 * (i % channels) as f64;
        (0.5 * (time * hz * TAU).sin()) as f32
    });
    samples.collect()
}

pub(crate) fn to_16_bits(pcm: &[f32]) -> Vec<u8> {
    let samples = pcm
        .iter()
        .flat_map(|sample| ((sample * 32_768.0) as i16).to_le_bytes());
    samples.collect()
}

pub(crate) struct Wav<'a> {
    pub(crate) channels: u16,
    pub(crate) rate: u32,
    pub(crate) code: u16,
    pub(crate) bits: u16,
    /// Only a header with `speakers` has them. `None` stands for all.
    pub(crate) valid_bits: Option<u16>,
    pub(crate) speakers: Option<u32>,
    /// The length in the header.
    pub(crate) len: u32,
    pub(crate) data: &'a [u8],
}

impl<'a> Wav<'a> {
    pub(crate) fn new(channels: u16, data: &'a [u8]) -> Self {
        Self {
            channels,
            rate: 48_000,
            code: 1,
            bits: 16,
            valid_bits: None,
            speakers: None,
            len: data.len().try_into().unwrap(),
            data,
        }
    }

    pub(crate) fn build(&self) -> Vec<u8> {
        let frame_len = self.channels * (self.bits / 8);
        let mut format = Vec::new();
        let code = if self.speakers.is_some() {
            0xfffe
        } else {
            self.code
        };
        format.extend(code.to_le_bytes());
        format.extend(self.channels.to_le_bytes());
        format.extend(self.rate.to_le_bytes());
        format.extend((self.rate * u32::from(frame_len)).to_le_bytes());
        format.extend(frame_len.to_le_bytes());
        format.extend(self.bits.to_le_bytes());
        if let Some(speakers) = self.speakers {
            format.extend(22u16.to_le_bytes());
            format.extend(self.valid_bits.unwrap_or(self.bits).to_le_bytes());
            format.extend(speakers.to_le_bytes());
            format.extend(self.code.to_le_bytes());
            format.extend(b"\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71");
        }
        // Programs often write such a chunk, and an odd length has another byte after it.
        let mut wav = b"RIFF\0\0\0\0WAVELIST\x05\0\0\0INFO\0\0fmt ".to_vec();
        wav.extend(u32::try_from(format.len()).unwrap().to_le_bytes());
        wav.extend(format);
        wav.extend(b"data");
        wav.extend(self.len.to_le_bytes());
        wav.extend(self.data);
        wav
    }
}

fn stereo(frames: usize) -> Vec<u8> {
    Wav::new(2, &to_16_bits(&tones(2, frames))).build()
}

#[track_caller]
pub(crate) fn assert_intact(encoded: &EncodedFile, frames: usize) {
    assert_eq!((encoded.code, &*encoded.errors), (0, ""));
    let report = info(encoded.data.as_deref().unwrap());
    assert_eq!(report.code, 0, "{}", report.text);
    let duration = report.values("Duration")[0];
    assert!(
        duration.ends_with(&format!("({frames} samples at 48 kHz)")),
        "{duration}"
    );
}

#[track_caller]
pub(crate) fn assert_refused(input: &[u8], args: &[&str], message: &str) {
    let encoded = encode(input, args);
    assert_eq!(encoded.code, 1, "{}", encoded.errors);
    assert!(encoded.errors.contains(message), "{}", encoded.errors);
    assert!(encoded.data.is_none());
}

#[test]
fn every_channel_comes_back_at_its_place() {
    const FRAMES: usize = 20_000;
    for channels in 1..=8 {
        let pcm = tones(channels.into(), FRAMES);
        let encoded = encode(&Wav::new(channels, &to_16_bits(&pcm)).build(), &[]);
        assert_intact(&encoded, FRAMES);
        let decoded = decode_to("output.wav", &encoded.pages(), &EXACT).samples();
        let channels = usize::from(channels);
        let decoded = &decoded[decoded.len() - FRAMES * channels..];
        for channel in 0..channels {
            let samples = pcm.iter().zip(decoded).skip(channel).step_by(channels);
            let error = samples.map(|(a, b)| (a - b).powi(2)).sum::<f32>();
            assert!(
                error / (FRAMES as f32) < 1e-3,
                "{channel} of {channels}: {error}"
            );
        }
    }
}

#[test]
fn the_header_describes_the_channels() {
    for (channels, expected) in [
        (1, "1 (family 0, streams 1, coupled 0)"),
        (2, "2 (family 0, streams 1, coupled 1)"),
        (3, "3 (family 1, streams 2, coupled 1)"),
        (8, "8 (family 1, streams 5, coupled 3)"),
    ] {
        let input = Wav::new(channels, &to_16_bits(&tones(channels.into(), 1000))).build();
        let report = info(encode(&input, &[]).data.as_deref().unwrap());
        assert_eq!(report.values("Channels"), [expected]);
        assert_eq!(report.values("Original rate"), ["48000 Hz"]);
    }
}

#[test]
fn every_length_comes_back() {
    for frames in [0, 1, 648, 649, 961, 1608, 1609, 2569, 98_000] {
        for size in ["2.5", "20", "60"] {
            let encoded = encode(&stereo(frames), &["--framesize", size]);
            assert_intact(&encoded, frames);
        }
    }
}

#[test]
fn every_option_reaches_the_encoder() {
    const PACKETS: usize = 20;
    type Setup = fn(&mut Encoder);
    let cases: [(u8, i32, &[&str], Setup); 13] = [
        (1, 64_000, &[], |_| {}),
        (2, 96_000, &[], |_| {}),
        (1, 256_000, &["--bitrate", "1000"], |_| {}),
        (2, 96_000, &["--cvbr"], |encoder| {
            encoder.set_rate_control(RateControl::ConstrainedVbr);
        }),
        (2, 96_000, &["--hard-cbr"], |encoder| {
            encoder.set_rate_control(RateControl::Cbr);
        }),
        (2, 96_000, &["--comp", "3"], |encoder| {
            encoder.set_complexity(Complexity::saturating_from(3));
        }),
        (2, 96_000, &["--complexity", "4"], |encoder| {
            encoder.set_complexity(Complexity::saturating_from(4));
        }),
        (2, 96_000, &["--expect-loss", "20"], |encoder| {
            encoder.set_packet_loss(PacketLoss::saturating_from(20));
        }),
        // The automatic choice is speech at 32 kbit/s, and music at 40 kbit/s.
        (2, 32_000, &["--bitrate", "32"], |_| {}),
        (2, 32_000, &["--bitrate", "32", "--music"], |encoder| {
            encoder.set_signal(Some(Signal::Music));
        }),
        (2, 40_000, &["--bitrate", "40"], |_| {}),
        (2, 40_000, &["--bitrate", "40", "--speech"], |encoder| {
            encoder.set_signal(Some(Signal::Voice));
        }),
        (
            2,
            40_000,
            &["--bitrate", "40", "--no-phase-inv"],
            |encoder| {
                encoder.set_phase_inversion(PhaseInversion::Disabled);
            },
        ),
    ];
    let mut all = Vec::new();
    for (channels, bitrate, args, setup) in cases {
        // The encoder looks 2 s ahead, so the end of the audio does not change these packets.
        let data = to_16_bits(&audio(channels.into(), PACKETS * 960 + 96_001));
        let samples = data
            .chunks_exact(2)
            .map(|sample| f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32_768.0);
        let pcm = samples.collect::<Vec<_>>();
        let (rate, family) = (SampleRate::Hz48000, MappingFamily::Rtp);
        let mut encoder = Encoder::surround(rate, channels, family, Application::Audio).unwrap();
        encoder.set_frame_duration(Some(FrameDuration::Ms20));
        encoder.set_bitrate(Bitrate::try_from(bitrate).unwrap());
        encoder.set_rate_control(RateControl::Vbr);
        encoder.set_complexity(Complexity::saturating_from(10));
        encoder.set_lsb_depth(LsbDepth::saturating_from(16));
        setup(&mut encoder);
        let mut buffer = [0; 7664];
        let packets = pcm.chunks_exact(960 * usize::from(channels)).enumerate();
        let expected = packets.take(PACKETS).map(|(i, frame)| {
            let len = encoder.encode_float(&pcm[i * frame.len()..], &mut buffer);
            buffer[..len.unwrap()].to_vec()
        });
        let expected = expected.collect::<Vec<_>>();
        let encoded = encode(&Wav::new(channels.into(), &data).build(), args);
        assert!(encoded.packets()[..PACKETS] == expected, "{args:?}");
        assert!(!all.contains(&expected), "{args:?} changes nothing");
        all.push(expected);
    }
}

#[test]
fn the_default_bitrate_follows_the_sample_rate() {
    for (rate, channels, bitrate) in [
        (1000, 1, 24.0),
        (8000, 1, 25.0),
        (16_000, 1, 33.0),
        (32_000, 2, 73.5),
        (44_099, 1, 61.0),
        (44_100, 1, 64.0),
        (96_000, 2, 96.0),
    ] {
        let data = to_16_bits(&audio(channels.into(), rate as usize));
        let wav = Wav {
            rate,
            ..Wav::new(channels, &data)
        }
        .build();
        let expected = encode(&wav, &[]).packets();
        for (bitrate, is_default) in [(bitrate, true), (bitrate + 0.5, false)] {
            let encoded = encode(&wav, &["--bitrate", &bitrate.to_string()]);
            let is_equal = encoded.packets() == expected;
            assert_eq!(is_equal, is_default, "{rate} Hz, {bitrate} kbit/s");
        }
    }
}

#[test]
fn every_sample_rate_comes_back() {
    for rate in [100, 8000, 11_025, 44_100, 47_999, 96_000, 768_000] {
        for frames in [0, 1, 479, 480, 5000] {
            let data = to_16_bits(&tones(1, frames));
            let wav = Wav {
                rate,
                ..Wav::new(1, &data)
            };
            let encoded = encode(&wav.build(), &[]);
            assert_intact(&encoded, (frames * 48_000).div_ceil(rate as usize));
            let report = info(encoded.data.as_deref().unwrap());
            assert_eq!(report.values("Original rate"), [format!("{rate} Hz")]);
        }
    }
}

#[test]
fn a_tone_goes_on_to_the_last_sample() {
    // At 8 kHz, the resampler needs 5 ms of audio after the end. This tone ends at its peak.
    let tone = |rate: f64, i: usize| (0.5 * (i as f64 / rate * 200.25 * TAU).sin()) as f32;
    let pcm = (0..8000).map(|i| tone(8000.0, i)).collect::<Vec<_>>();
    let data = to_16_bits(&pcm);
    let wav = Wav {
        rate: 8000,
        ..Wav::new(1, &data)
    };
    let encoded = encode(&wav.build(), &["--bitrate", "128"]);
    let decoded = decode_to("output.wav", &encoded.pages(), &EXACT).samples();
    let end = decoded.iter().rev().zip((0..48_000).rev()).take(240);
    let errors = end.map(|(sample, i)| (sample - tone(48_000.0, i)).abs());
    let largest = errors.fold(0.0, f32::max);
    assert!(largest < 0.02, "{largest}");
}

#[test]
fn the_last_packet_is_as_short_as_possible() {
    for (frames, expected) in [
        (2568, "60 ms 100.0%"),
        (3528, "20 ms 50.0%, 60 ms 50.0%"),
        (3529, "40 ms 50.0%, 60 ms 50.0%"),
        (4489, "60 ms 100.0%"),
    ] {
        let encoded = encode(&stereo(frames), &["--framesize", "60"]);
        assert_intact(&encoded, frames);
        let report = info(encoded.data.as_deref().unwrap());
        assert_eq!(report.values("Durations"), [expected], "{frames} samples");
    }
}

#[test]
fn pages_have_a_second_of_audio_at_most() {
    for (args, expected) in [
        (&[][..], 48_000),
        (&["--max-delay", "100"], 4800),
        (&["--max-delay", "39.99"], 960),
        // Shorter pages follow if there is no more space, or if a packet does not fit.
        (&["--framesize", "2.5"], 255 * 120),
        (&["--framesize", "60", "--max-delay", "100"], 2880),
    ] {
        let encoded = encode(&stereo(150_000), args);
        assert_intact(&encoded, 150_000);
        let pages = encoded.pages();
        let position = |page: &Vec<u8>| u64::from_le_bytes(page[6..14].try_into().unwrap());
        let positions = [&pages[2], &pages[3]].map(position);
        assert_eq!(positions, [expected, 2 * expected], "{args:?}");
    }
}

#[test]
fn a_long_comment_header_has_several_pages() {
    let encoded = encode(&stereo(1000), &["--padding", "200000"]);
    assert_intact(&encoded, 1000);
    let pages = encoded.pages();
    // Only the last one has the end of the header, and thus a position.
    for (page, flags, position) in [
        (&pages[1], 0, NO_POSITION),
        (&pages[2], CONTINUED, NO_POSITION),
        (&pages[3], CONTINUED, NO_POSITION),
        (&pages[4], CONTINUED, 0),
    ] {
        assert_eq!(
            (page[5], &page[6..14]),
            (flags, &position.to_le_bytes()[..])
        );
    }
}

#[test]
fn tags_keep_their_text() {
    let args = [
        "--artist",
        "One",
        "--title",
        "A = B",
        "--artist",
        "Two",
        "--comment",
        "X=\u{e9}",
    ];
    let encoded = encode(
        &stereo(1000),
        &[&args[..], &["--bitrate", "64.5", "--cvbr"]].concat(),
    );
    let expected = [
        concat!("ENCODER=opurs-cli ", env!("CARGO_PKG_VERSION")),
        "title=A = B",
        "artist=One",
        "artist=Two",
        "X=\u{e9}",
        "ENCODER_OPTIONS=--cvbr --bitrate 64.5",
    ];
    let (vendor, tags, padding) = encoded.tags();
    assert!(vendor.starts_with("opurs "), "{vendor}");
    assert_eq!(tags, expected);
    assert!(padding.len() >= 512 && padding.iter().all(|&byte| byte == 0));
    assert_refused(&stereo(1000), &["--comment", "X"], "TAG=VALUE");
}

#[test]
fn the_last_of_repeated_options_counts() {
    let args = ["--bitrate", "0", "--vbr", "--bitrate", "64", "--vbr"];
    let encoded = encode(&stereo(1000), &args);
    assert_intact(&encoded, 1000);
    let options = "ENCODER_OPTIONS=--vbr --bitrate 64";
    assert_eq!(encoded.tags().1.last().unwrap(), options);
}

#[test]
fn the_padding_fills_the_last_segment() {
    for bytes in ["1", "300"] {
        let encoded = encode(&stereo(1000), &["--padding", bytes]);
        let page = &encoded.pages()[1];
        assert_eq!(page[26 + usize::from(page[26])], 254);
        assert!(encoded.tags().2.len() >= bytes.parse().unwrap());
    }
    let encoded = encode(&stereo(1000), &["--padding", "0"]);
    assert_intact(&encoded, 1000);
    assert!(encoded.tags().2.is_empty());
    // The tags in front of the padding count too.
    for bytes in ["125829120", "4294967295"] {
        assert_refused(&stereo(1000), &["--padding", bytes], "120 MiB");
    }
}

#[test]
fn an_unknown_length_means_the_end_of_the_file() {
    let data = to_16_bits(&tones(2, 5000));
    let mut wav = Wav::new(2, &data);
    let expected = encode(&wav.build(), &["--serial", "1"]).data;
    // `ffmpeg` writes the largest value into a pipe, and `opurs` half of it. Four samples are too
    // few for an honest length, and more than `MAX_WAV_LEN` are too many.
    for len in [0, 4 * 4, u32::MAX, 0x7fff_ffff, MAX_WAV_LEN + 1] {
        wav.len = len;
        let encoded = encode(&wav.build(), &["--serial", "1"]);
        assert_intact(&encoded, 5000);
        assert!(encoded.data == expected, "{len}");
    }
}

#[test]
fn a_known_length_ends_the_audio() {
    let data = to_16_bits(&tones(2, 5000));
    let mut wav = Wav::new(2, &data);
    wav.len = 4 * 3000;
    assert_intact(&encode(&wav.build(), &[]), 3000);
    assert_intact(&encode(&wav.build(), &["--ignorelength"]), 5000);
    wav.len = 4 * 5100;
    let encoded = encode(&wav.build(), &[]);
    assert_eq!(encoded.code, 2);
    assert!(
        encoded.errors.contains("are missing (100 for"),
        "{}",
        encoded.errors
    );
    let report = info(encoded.data.as_deref().unwrap());
    assert!(report.values("Duration")[0].contains("(5000 samples"));
    assert_intact(&encode(&wav.build(), &["--ignorelength"]), 5000);
    wav.len = MAX_WAV_LEN;
    let encoded = encode(&wav.build(), &[]);
    let missing = format!("are missing ({} for", MAX_WAV_LEN / 4 - 5000);
    assert!(encoded.errors.contains(&missing), "{}", encoded.errors);
}

#[test]
fn the_format_of_the_samples_does_not_matter() {
    let pcm = tones(2, 5000)
        .into_iter()
        .map(|sample| (sample * 8_388_608.0) as i32);
    let pcm = pcm.collect::<Vec<_>>();
    let bytes = |convert: fn(i32) -> Vec<u8>| pcm.iter().copied().flat_map(convert).collect();
    let bits_24: Vec<u8> = bytes(|sample| sample.to_le_bytes()[..3].to_vec());
    let bits_32: Vec<u8> = bytes(|sample| (sample << 8).to_le_bytes().to_vec());
    let float: Vec<u8> = bytes(|sample| (sample as f32 / 8_388_608.0).to_le_bytes().to_vec());
    let big_endian: Vec<u8> = bytes(|sample| sample.to_be_bytes()[1..].to_vec());

    let args = ["--serial", "1"];
    let wav = |code, bits, data: &[u8]| {
        Wav {
            code,
            bits,
            ..Wav::new(2, data)
        }
        .build()
    };
    let expected = encode(&wav(1, 24, &bits_24), &args);
    assert_intact(&expected, 5000);
    assert!(encode(&wav(1, 32, &bits_32), &args).data == expected.data);
    assert!(encode(&wav(3, 32, &float), &args).data == expected.data);
    let raw = [&args[..], &["--raw-bits", "24"]].concat();
    assert!(encode(&bits_24, &raw).data == expected.data);
    let raw = [&raw[..], &["--raw-endianness", "1"]].concat();
    assert!(encode(&big_endian, &raw).data == expected.data);
}

#[test]
fn a_format_chunk_of_odd_length_is_followed_by_another_byte() {
    let mut input = stereo(1000);
    let start = input.windows(4).position(|bytes| bytes == b"fmt ").unwrap() + 4;
    let expected = encode(&input, &["--serial", "1"]).data;
    input[start] = 17;
    let end = start + 4 + 16;
    input.splice(end..end, [0, 0]);
    assert!(encode(&input, &["--serial", "1"]).data == expected);
}

#[test]
fn the_valid_bits_count_only_for_integers() {
    let quiet = tones(2, 5000).into_iter().map(|sample| sample / 256.0);
    let quiet = quiet.collect::<Vec<_>>();
    let float = quiet.iter().flat_map(|sample| sample.to_le_bytes());
    let float = float.collect::<Vec<_>>();
    let integers = to_16_bits(&quiet);
    let file = |code, bits, valid_bits, data| {
        let wav = Wav {
            code,
            bits,
            valid_bits: Some(valid_bits),
            speakers: Some(3),
            ..Wav::new(2, data)
        };
        encode(&wav.build(), &["--serial", "1"]).data
    };
    assert!(file(1, 16, 8, &integers) != file(1, 16, 16, &integers));
    assert!(file(3, 32, 8, &float) == file(3, 32, 32, &float));
}

#[test]
fn raw_input_has_16_bits_by_default() {
    let data = to_16_bits(&tones(2, 5000));
    let args = ["--serial", "1"];
    let expected = encode(&Wav::new(2, &data).build(), &args).data;
    assert!(encode(&data, &[&args[..], &["--raw"]].concat()).data == expected);
    let expected = encode(&Wav::new(1, &data).build(), &args).data;
    assert!(encode(&data, &[&args[..], &["--raw-chan", "1"]].concat()).data == expected);
}

#[test]
fn input_that_cannot_be_encoded_has_no_output() {
    let data = to_16_bits(&tones(2, 5000));
    let wav = || Wav::new(2, &data);
    assert_refused(b"OggS", &[], "no WAV or FLAC file");
    assert_refused(b"RIFF\0\0\0\0WAVE", &[], "format chunk");
    assert_refused(&wav().build()[..50], &[], "no audio data");
    for (code, bits) in [(2, 4), (1, 12), (3, 64)] {
        let input = Wav {
            code,
            bits,
            ..wav()
        }
        .build();
        assert_refused(&input, &[], &format!("{bits} bits in format {code}"));
    }
    assert_refused(&Wav::new(0, &data).build(), &[], "has 0 channels");
    assert_refused(&Wav::new(256, &data).build(), &[], "has 256 channels");
    assert_refused(&Wav { rate: 99, ..wav() }.build(), &[], "99 Hz");
    assert_refused(
        &Wav {
            rate: 768_001,
            ..wav()
        }
        .build(),
        &[],
        "768001 Hz",
    );
    for bitrate in ["0.4", "2049", "nan"] {
        assert_refused(
            &wav().build(),
            &["--bitrate", bitrate],
            "the bitrate must be",
        );
    }
    let encoded = encode(&Wav::new(4, &data).build(), &["--bitrate", "0"]);
    let warning = "too low for surround";
    assert!(!encoded.errors.contains(warning), "{}", encoded.errors);
}

#[test]
fn more_than_8_channels_need_a_mix() {
    let input = Wav::new(9, &to_16_bits(&tones(9, 5000))).build();
    assert_refused(&input, &[], "--downmix-mono");
    assert_refused(&input, &["--downmix-stereo"], "--downmix-mono");
    let encoded = encode(&input, &["--downmix-mono"]);
    assert_intact(&encoded, 5000);
    assert_eq!(channels(&encoded), 1);
}

fn channels(encoded: &EncodedFile) -> u8 {
    encoded.pages()[0][28 + 9]
}

#[test]
fn surround_becomes_stereo_at_low_bitrates() {
    let input = Wav::new(6, &to_16_bits(&tones(6, 5000))).build();
    let encoded = encode(&input, &["--bitrate", "95"]);
    assert_eq!((encoded.code, channels(&encoded)), (0, 2));
    assert!(
        encoded.errors.contains("too low for surround"),
        "{}",
        encoded.errors
    );
    for args in [
        &["--bitrate", "96"][..],
        &["--bitrate", "95", "--no-downmix"],
    ] {
        let encoded = encode(&input, args);
        assert_intact(&encoded, 5000);
        assert_eq!(channels(&encoded), 6);
    }
    let args = ["--no-downmix", "--downmix-stereo"];
    assert_eq!(
        channels(&encode(&input, &args)),
        2,
        "the last option counts"
    );
}

#[test]
fn an_unusual_channel_mask_is_reported() {
    let data = to_16_bits(&tones(6, 5000));
    let wav = |speakers| {
        Wav {
            speakers: Some(speakers),
            ..Wav::new(6, &data)
        }
        .build()
    };
    assert_intact(&encode(&wav(0x3f), &[]), 5000);
    let encoded = encode(&wav(0x60f), &[]);
    assert_eq!(encoded.code, 0);
    assert!(
        encoded.errors.contains("channel mask 0x60f"),
        "{}",
        encoded.errors
    );
}

#[test]
fn pipes_give_the_same_file() {
    let input = stereo(98_000);
    let mut child = Command::new(env!("CARGO_BIN_EXE_opurs"))
        .args(["encode", "--serial", "1", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = child.stdin.take().unwrap();
    let expected = encode(&input, &["--serial", "1"]).data;
    let writer = thread::spawn(move || pipe.write_all(&input).unwrap());
    let result = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(Some(result.stdout) == expected);
}

#[test]
fn every_file_has_its_own_serial_number() {
    let serial = || encode(&stereo(1000), &[]).pages()[0][14..18].to_vec();
    assert_ne!(serial(), serial());
}

#[test]
fn the_output_cannot_be_the_input() {
    let input = setup_path("input.wav");
    fs::write(&input, stereo(960)).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_opurs"));
    assert_same_file(command.arg("encode").args([&input, &input]), &input);
}

#[test]
fn an_output_that_cannot_be_written_is_an_error() {
    let input = setup_path("input.wav");
    fs::write(&input, stereo(1000)).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_opurs"))
        .arg("encode")
        .args([&input, &setup_path("missing").join("output.opus")])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    let errors = String::from_utf8(result.stderr).unwrap();
    assert!(errors.contains("cannot write the output"), "{errors}");
    // A file that is open only for reading fails at the first page.
    let result = Command::new(env!("CARGO_BIN_EXE_opurs"))
        .args(["encode".as_ref(), input.as_os_str(), "-".as_ref()])
        .stdout(File::open(&input).unwrap())
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
}
