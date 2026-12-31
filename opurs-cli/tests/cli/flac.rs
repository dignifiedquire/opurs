//! Tests `opurs encode` with FLAC files.

use std::iter;

use crate::{
    encode::{EncodedFile, Wav, assert_intact, assert_refused, encode, tones},
    files::{FIRST, LAST, SERIAL, page, set_checksum},
    pictures::{COVER, GIF, JPEG, Picture, encode_base64, png},
};

const FRAMES: usize = 5000;

/// The samples of a channel in each frame of a FLAC file. The last frame is shorter.
const BLOCK_LEN: usize = 1024;

/// The bytes of STREAMINFO with `fLaC` in front.
const STREAM_INFO_LEN: usize = 42;

/// The bytes in front of `fLaC` in the first packet of an Ogg file.
const MAPPING_LEN: usize = 9;

/// How the samples are in a frame.
#[derive(Clone, Copy)]
pub(crate) enum Coding {
    Verbatim,
    /// The differences of the samples in a Rice code.
    Rice,
    /// The differences without a code.
    Escaped,
    /// The start of a prediction that the format does not allow.
    NegativeShift,
}

pub(crate) struct Flac<'a> {
    pub(crate) channels: u8,
    pub(crate) bits: u8,
    pub(crate) rate: u32,
    pub(crate) coding: Coding,
    /// The metadata blocks after STREAMINFO.
    pub(crate) blocks: Vec<(u8, Vec<u8>)>,
    /// The samples of all channels in turn, in the order of WAV.
    pub(crate) samples: &'a [i32],
}

impl<'a> Flac<'a> {
    pub(crate) fn new(channels: u8, bits: u8, samples: &'a [i32]) -> Self {
        Self {
            channels,
            bits,
            rate: 48_000,
            coding: Coding::Rice,
            blocks: Vec::new(),
            samples,
        }
    }

    fn len(&self) -> usize {
        self.samples.len() / usize::from(self.channels)
    }

    /// Returns STREAMINFO with `fLaC` in front, and the other blocks.
    pub(crate) fn metadata(&self) -> Vec<Vec<u8>> {
        let mut info = vec![0; 34];
        info[2..4].copy_from_slice(&u16::try_from(BLOCK_LEN).unwrap().to_be_bytes());
        let packed = u64::from(self.rate) << 44
            | u64::from(self.channels - 1) << 41
            | u64::from(self.bits - 1) << 36
            | self.len() as u64;
        info[10..18].copy_from_slice(&packed.to_be_bytes());
        let blocks = iter::once((0, info)).chain(self.blocks.iter().cloned());
        let mut blocks = blocks
            .map(|(kind, data)| {
                let mut block = u32::try_from(data.len()).unwrap().to_be_bytes().to_vec();
                block[0] = kind;
                block.extend(data);
                block
            })
            .collect::<Vec<_>>();
        blocks.last_mut().unwrap()[0] |= 0x80;
        blocks[0].splice(..0, *b"fLaC");
        blocks
    }

    pub(crate) fn frames(&self) -> Vec<Vec<u8>> {
        let blocks = self.samples.chunks(BLOCK_LEN * usize::from(self.channels));
        blocks
            .zip(0..)
            .map(|(samples, number)| self.frame(number, samples))
            .collect()
    }

    fn frame(&self, number: u8, samples: &[i32]) -> Vec<u8> {
        let channels = usize::from(self.channels);
        let len = samples.len() / channels;
        let bits = match self.bits {
            8 => 1,
            12 => 2,
            16 => 4,
            20 => 5,
            24 => 6,
            32 => 7,
            // Only STREAMINFO has them.
            _ => 0,
        };
        let mut frame = vec![0xff, 0xf8, 0x70, (self.channels - 1) << 4 | bits << 1];
        frame.push(number);
        frame.extend(u16::try_from(len - 1).unwrap().to_be_bytes());
        frame.push(crc(8, 0x07, &frame).try_into().unwrap());
        let mut body = Bits::default();
        for channel in 0..channels {
            let samples = samples.iter().skip(channel).step_by(channels).copied();
            self.add_channel(&mut body, &samples.collect::<Vec<_>>());
        }
        frame.extend(body.into_bytes());
        set_frame_checksum(frame)
    }

    fn add_channel(&self, body: &mut Bits, samples: &[i32]) {
        let bits = u32::from(self.bits);
        match self.coding {
            Coding::Verbatim => {
                body.push(0b0000_0010, 8);
                for &sample in samples {
                    body.push(sample, bits);
                }
                return;
            }
            Coding::NegativeShift => {
                body.push(0b0100_0000, 8);
                body.push(samples[0], bits);
                // The coefficient has 2 bits.
                body.push(1, 4);
                body.push(-1, 5);
                return;
            }
            Coding::Rice | Coding::Escaped => {}
        }
        // The first sample is as it is, and the others are the difference to the one before.
        body.push(0b0001_0010, 8);
        body.push(samples[0], bits);
        let differences = samples.windows(2).map(|pair| pair[1] - pair[0]);
        // A code with 5 bits for the parameter, and a single partition.
        body.push(0b01_0000, 6);
        match self.coding {
            Coding::Escaped => {
                body.push(31, 5);
                body.push(self.bits.into(), 5);
                for difference in differences {
                    body.push(difference, bits);
                }
            }
            _ => {
                let parameter = bits.saturating_sub(6);
                body.push(parameter.cast_signed(), 5);
                for difference in differences {
                    let code = (difference << 1 ^ difference >> 31).cast_unsigned();
                    for _ in 0..code >> parameter {
                        body.push(0, 1);
                    }
                    body.push(1, 1);
                    body.push(code.cast_signed(), parameter);
                }
            }
        }
    }

    pub(crate) fn build(&self) -> Vec<u8> {
        [self.metadata().concat(), self.frames().concat()].concat()
    }

    /// Returns the file with a single frame from `other`.
    pub(crate) fn build_with(&self, other: &Self, at: usize) -> Vec<u8> {
        let mut frames = self.frames();
        frames[at] = other.frames().swap_remove(at);
        [self.metadata().concat(), frames.concat()].concat()
    }

    /// Returns the pages of an Ogg file, with a packet on each.
    fn pages(&self) -> Vec<Vec<u8>> {
        let mut packets = self.metadata();
        let more_headers = u16::try_from(packets.len() - 1).unwrap().to_be_bytes();
        packets[0].splice(..0, [b"\x7fFLAC\x01\0", &more_headers[..]].concat());
        packets.extend(self.frames());
        let last = packets.len() - 1;
        let pages = packets.iter().enumerate().map(|(i, packet)| {
            let flags = match i {
                0 => FIRST,
                _ if i == last => LAST,
                _ => 0,
            };
            page(flags, 0, SERIAL, i.try_into().unwrap(), &[packet])
        });
        pages.collect()
    }

    pub(crate) fn build_ogg(&self) -> Vec<u8> {
        self.pages().concat()
    }

    /// Returns the WAV file with the same audio.
    fn to_wav(&self) -> Vec<u8> {
        let bits = self.bits.next_multiple_of(8);
        let samples = self.samples.iter().flat_map(|sample| {
            let bytes = (sample << (32 - self.bits)).to_le_bytes();
            bytes.into_iter().skip(4 - usize::from(bits / 8))
        });
        let mut data = samples.collect::<Vec<_>>();
        if bits == 8 {
            data.iter_mut().for_each(|byte| *byte ^= 0x80);
        }
        Wav {
            rate: self.rate,
            bits: bits.into(),
            valid_bits: Some(self.bits.into()),
            speakers: Some(0),
            ..Wav::new(self.channels.into(), &data)
        }
        .build()
    }
}

#[derive(Default)]
struct Bits(Vec<bool>);

impl Bits {
    /// Adds the lowest bits of `value`.
    fn push(&mut self, value: i32, bits: u32) {
        self.0
            .extend((0..bits).rev().map(|bit| value >> bit & 1 == 1));
    }

    fn into_bytes(self) -> Vec<u8> {
        let bytes = self.0.chunks(8).map(|bits| {
            let bits = bits.iter().zip((0..8).rev());
            bits.fold(0, |byte, (&bit, place)| byte | u8::from(bit) << place)
        });
        bytes.collect()
    }
}

fn crc(bits: u32, polynomial: u32, bytes: &[u8]) -> u32 {
    bytes.iter().fold(0, |sum, &byte| {
        (0..8).fold(sum ^ u32::from(byte) << (bits - 8), |sum, _| {
            let next = sum << 1
                ^ if sum >> (bits - 1) == 1 {
                    polynomial
                } else {
                    0
                };
            next & ((1 << bits) - 1)
        })
    })
}

/// Adds the checksum to the end of a frame.
fn set_frame_checksum(mut frame: Vec<u8>) -> Vec<u8> {
    let sum = u16::try_from(crc(16, 0x8005, &frame)).unwrap();
    frame.extend(sum.to_be_bytes());
    frame
}

/// Converts samples to integers with `bits` bits.
pub(crate) fn to_integers(pcm: &[f32], bits: u8) -> Vec<i32> {
    let scale = (1 << (bits - 1)) as f32;
    pcm.iter().map(|sample| (sample * scale) as i32).collect()
}

fn stereo() -> Vec<i32> {
    to_integers(&tones(2, FRAMES), 16)
}

/// Returns a block of tags, each `NAME=value`.
pub(crate) fn tag_block(tags: &[&[u8]]) -> (u8, Vec<u8>) {
    let mut block = b"\x04\0\0\0test".to_vec();
    block.extend(u32::try_from(tags.len()).unwrap().to_le_bytes());
    for tag in tags {
        block.extend(u32::try_from(tag.len()).unwrap().to_le_bytes());
        block.extend(*tag);
    }
    (4, block)
}

/// Encodes with a fixed serial number, so that files with the same audio are equal.
fn encode_fixed(input: &[u8]) -> EncodedFile {
    encode(input, &["--serial", "1"])
}

/// Returns the gain in the header, and the tags of the input.
fn copied(encoded: &EncodedFile) -> (i16, Vec<String>) {
    let head = &encoded.pages()[0][28..];
    let (_, tags, _) = encoded.tags();
    let is_own = |tag: &String| tag.starts_with("ENCODER");
    (
        i16::from_le_bytes([head[16], head[17]]),
        tags.into_iter().filter(|tag| !is_own(tag)).collect(),
    )
}

/// Encodes audio with the metadata in `blocks`.
fn encode_with(blocks: Vec<(u8, Vec<u8>)>, args: &[&str]) -> EncodedFile {
    let samples = stereo();
    let flac = Flac {
        blocks,
        ..Flac::new(2, 16, &samples)
    };
    let encoded = encode(&flac.build(), args);
    assert_eq!(encoded.code, 0, "{}", encoded.errors);
    encoded
}

#[test]
fn flac_and_wav_give_the_same_file() {
    let formats = (1..=8).map(|channels| (channels, 16));
    let formats = formats.chain([8, 12, 20, 24].map(|bits| (2, bits)));
    for (channels, bits) in formats {
        // Only in quiet audio, the number of bits has an effect.
        let pcm = tones(channels.into(), FRAMES).into_iter();
        let samples = to_integers(&pcm.map(|sample| sample / 16.0).collect::<Vec<_>>(), bits);
        let flac = Flac::new(channels, bits, &samples);
        let expected = encode_fixed(&flac.to_wav());
        assert_intact(&expected, FRAMES);
        for input in [flac.build(), flac.build_ogg()] {
            let encoded = encode_fixed(&input);
            assert_intact(&encoded, FRAMES);
            assert!(
                encoded.data == expected.data,
                "{channels} channels, {bits} bits"
            );
        }
    }
}

#[test]
fn flac_has_every_sample_rate() {
    let samples = stereo();
    for rate in [8000, 44_100, 192_000, 768_000] {
        let flac = Flac {
            rate,
            coding: Coding::Verbatim,
            ..Flac::new(2, 16, &samples)
        };
        let encoded = encode_fixed(&flac.build());
        assert_eq!((encoded.code, &*encoded.errors), (0, ""));
        assert!(
            encoded.data == encode_fixed(&flac.to_wav()).data,
            "{rate} Hz"
        );
    }
    let flac = Flac {
        rate: 0,
        ..Flac::new(2, 16, &samples)
    };
    assert_refused(&flac.build(), &[], "0 Hz");
}

#[test]
fn tags_follow_those_of_the_options() {
    let blocks = || {
        vec![
            (1, vec![0; 100]),
            tag_block(&[b"TITLE=\xc3\xa9", b"artist=A=B", b"Empty=", b"TITLE=Two"]),
        ]
    };
    let encoded = encode_with(blocks(), &["--title", "One"]);
    assert_eq!(encoded.errors, "");
    let expected = [
        "title=One",
        "TITLE=\u{e9}",
        "artist=A=B",
        "Empty=",
        "TITLE=Two",
    ];
    assert_eq!(copied(&encoded), (0, expected.map(str::to_owned).to_vec()));
    let encoded = encode_with(blocks(), &["--title", "One", "--discard-comments"]);
    assert_eq!(copied(&encoded).1, ["title=One"]);
    assert!(
        encoded
            .tags()
            .1
            .contains(&"ENCODER_OPTIONS=--discard-comments".into())
    );
}

#[test]
fn invalid_tags_are_left_out() {
    let long = [b'x'; 1001];
    for (tags, warning) in [
        (&[&b""[..], b"A=1\0hidden"][..], None),
        (&[b"A=1", b"no value"], Some("(1), first: no value")),
        (
            &[&long, b"A=1", b"no value"],
            Some("(2), first: 1001 bytes"),
        ),
    ] {
        let encoded = encode_with(vec![tag_block(tags)], &[]);
        assert_eq!(copied(&encoded).1, ["A=1"]);
        let warnings = encoded.errors.lines().collect::<Vec<_>>();
        let expected = warning.map(|end| format!("tags without a value are left out {end}"));
        assert_eq!(warnings.len(), expected.iter().len(), "{warnings:?}");
        assert!(iter::zip(warnings, expected).all(|(line, end)| line.ends_with(&end)));
    }
}

#[test]
fn replay_gain_becomes_the_gain_of_opus() {
    // The scale of R128 is 5 dB lower than the usual one of ReplayGain.
    for (tags, gain, track_gain) in [
        (&[&b"REPLAYGAIN_ALBUM_GAIN=-7.89 dB"[..]][..], -3300, None),
        // This is -3300.352 before it is rounded.
        (&[b"REPLAYGAIN_ALBUM_GAIN=-7.892 dB"], -3300, None),
        (&[b"replaygain_track_gain=+1.5 dB"], 0, Some(384)),
        (&[b"REPLAYGAIN_TRACK_GAIN=1.5e"], 0, Some(384)),
        (
            &[
                b"REPLAYGAIN_TRACK_GAIN=-6 dB",
                b"REPLAYGAIN_ALBUM_GAIN=-8 dB",
                b"REPLAYGAIN_TRACK_PEAK=0.9",
                b"REPLAYGAIN_ALBUM_PEAK=1.0",
            ],
            -3328,
            Some(512),
        ),
        (
            &[
                b"REPLAYGAIN_REFERENCE_LOUDNESS=84.0 dB",
                b"REPLAYGAIN_ALBUM_GAIN= 1e1dB",
            ],
            2560,
            None,
        ),
        (
            &[b"REPLAYGAIN_ALBUM_GAIN=-400", b"REPLAYGAIN_TRACK_GAIN=400"],
            i16::MIN,
            Some(i16::MAX),
        ),
    ] {
        let encoded = encode_with(vec![tag_block(tags)], &[]);
        assert_eq!(encoded.errors, "");
        let track_gain = track_gain.map(|gain| format!("R128_TRACK_GAIN={gain}"));
        assert_eq!(copied(&encoded), (gain, track_gain.into_iter().collect()));
    }
    let invalid = [&b"REPLAYGAIN_ALBUM_GAIN=dB"[..], b"REPLAYGAIN_TRACK_GAIN=-"];
    let valid = b"REPLAYGAIN_ALBUM_GAIN=-3 dB";
    for (tags, gain) in [(&invalid[..], 0), (&[valid, invalid[0], invalid[1]], -2048)] {
        let encoded = encode_with(vec![tag_block(tags)], &[]);
        assert_eq!(copied(&encoded), (gain, Vec::new()));
        let warning = "invalid gains are left out (2), first: REPLAYGAIN_ALBUM_GAIN=dB\n";
        assert!(encoded.errors.ends_with(warning), "{}", encoded.errors);
    }
}

/// Returns the tag with this picture.
fn picture_tag(picture: &Picture<'_>) -> String {
    let value = encode_base64(&picture.encode());
    format!(
        "METADATA_BLOCK_PICTURE={}",
        String::from_utf8(value).unwrap()
    )
}

#[test]
fn pictures_get_the_size_of_the_image() {
    let image = png([640, 480], 8, 2, b"");
    let cover = Picture {
        // Many programs write another type or size than the image has.
        mime_type: "image/x",
        size: [1, 2, 3, 4],
        // In C, a string ends here.
        description: "Front\0side",
        data: &image,
        ..COVER
    };
    let expected = Picture {
        mime_type: "image/png",
        size: [640, 480, 24, 0],
        description: "Front",
        ..cover
    };
    let expected = picture_tag(&expected);
    let blocks = || vec![(6, cover.encode()), tag_block(&[b"A=1"])];
    let encoded = encode_with(blocks(), &[]);
    assert_eq!(encoded.errors, "");
    assert_eq!(copied(&encoded).1, [expected, "A=1".to_owned()]);
    let encoded = encode_with(blocks(), &["--discard-pictures"]);
    assert_eq!(copied(&encoded).1, ["A=1"]);
    let encoded = encode_with(blocks(), &["--discard-comments"]);
    assert!(copied(&encoded).1.is_empty());
    for (mime_type, data, size) in [
        ("image/png", &png([0, 480], 8, 2, b"")[..], [0; 4]),
        ("image/jpeg", JPEG, [11, 9, 24, 0]),
        ("image/gif", GIF, [7, 261, 24, 2]),
    ] {
        let picture = Picture { data, ..cover };
        let expected = Picture {
            mime_type,
            size,
            description: "Front",
            ..picture
        };
        let encoded = encode_with(vec![(6, picture.encode())], &[]);
        assert_eq!(copied(&encoded).1, [picture_tag(&expected)]);
    }
}

#[test]
fn an_unknown_type_of_picture_becomes_another_picture() {
    let image = png([33, 32], 8, 2, b"");
    let picture = |kind| Picture {
        kind,
        data: &image,
        size: [33, 32, 24, 0],
        ..COVER
    };
    for (kind, expected) in [(20, 20), (21, 0), (u32::MAX, 0)] {
        let encoded = encode_with(vec![(6, picture(kind).encode())], &[]);
        assert_eq!(copied(&encoded).1, [picture_tag(&picture(expected))]);
        assert_eq!(encoded.errors, "");
    }
}

#[test]
fn invalid_pictures_are_left_out() {
    let (icon, large) = (png([32, 32], 8, 2, b""), png([33, 32], 8, 2, b""));
    let picture = |kind, data| Picture {
        kind,
        data,
        ..COVER
    };
    let address = |mime_type| Picture {
        mime_type,
        ..picture(3, &icon)
    };
    for (picture, count) in [
        (picture(1, &icon), 1),
        (picture(1, &large), 0),
        (picture(2, &large), 1),
        (picture(3, b"RIFF"), 0),
        (address("-->"), 0),
        (address("-->\0hidden"), 0),
    ] {
        // There can only be one of each icon.
        let blocks = vec![(6, picture.encode()), (6, picture.encode())];
        let encoded = encode_with(blocks, &[]);
        assert_eq!(copied(&encoded).1.len(), count, "{}", encoded.errors);
        let (left_out, kind) = (2 - count, picture.kind);
        let end = format!("cannot have are left out ({left_out}), first: type {kind}\n");
        assert!(encoded.errors.ends_with(&end), "{}", encoded.errors);
    }
}

#[test]
fn damaged_metadata_has_no_output() {
    let samples = stereo();
    let with = |blocks| Flac {
        blocks,
        ..Flac::new(2, 16, &samples)
    };
    let (_, tags) = tag_block(&[b"A=1", b"B=2"]);
    let mut many = tags.clone();
    many[8..12].copy_from_slice(&100_001_u32.to_le_bytes());
    let picture = COVER.encode();
    for (kind, block) in [
        (4, tags[..tags.len() - 1].to_vec()),
        (4, [&tags[..], b"\0"].concat()),
        (4, many),
        (6, picture[..picture.len() - 1].to_vec()),
        (6, [&picture[..], b"\0"].concat()),
        (0, vec![0; 33]),
    ] {
        assert_refused(&with(vec![(kind, block)]).build(), &[], "the metadata");
    }
    let flac = with(vec![(1, vec![0; 100])]).build();
    for len in [4, 7, 20, STREAM_INFO_LEN, STREAM_INFO_LEN + 50] {
        assert_refused(&flac[..len], &[], "the metadata");
    }
    // A wrong number of tags alone does no harm.
    let mut tags = tags;
    tags[8] = 3;
    assert_eq!(copied(&encode_with(vec![(4, tags)], &[])).1, ["A=1", "B=2"]);
}

#[test]
fn unsupported_flac_has_no_output() {
    let samples = stereo();
    for bits in [15, 32] {
        let input = Flac::new(2, bits, &samples).build();
        assert_refused(&input, &[], &format!("{bits} bits"));
    }
    let escaped = Flac {
        coding: Coding::Escaped,
        ..Flac::new(2, 16, &samples)
    };
    assert_refused(&escaped.build(), &[], "escaped partitions");
    // With damaged bits in STREAMINFO, the frames still state the reason.
    let with_bits = |bits, flac: &Flac<'_>| {
        let metadata = Flac::new(flac.channels, bits, &samples).metadata();
        [metadata.concat(), flac.frames().concat()].concat()
    };
    for bits in [14, 32] {
        assert_refused(&with_bits(bits, &escaped), &[], "escaped partitions");
    }
    let precise = Flac::new(2, 32, &samples);
    assert_refused(&with_bits(17, &precise), &[], "32 bits");
    let flac = Flac::new(2, 16, &samples);
    let mut frame = flac.frames().swap_remove(0);
    frame.truncate(frame.len() - 2);
    frame[3] &= 0xf0;
    frame[7] = crc(8, 0x07, &frame[..7]).try_into().unwrap();
    let input = [flac.metadata().concat(), set_frame_checksum(frame)].concat();
    assert_refused(&input, &[], "do not state their bits");
}

#[test]
fn audio_without_an_intact_frame_is_damaged() {
    let samples = stereo();
    for bits in [16, 32] {
        let flac = Flac::new(2, bits, &samples);
        let mut metadata = flac.metadata().concat();
        // The length is unknown.
        metadata[21..26].copy_from_slice(&[0xf0, 0, 0, 0, 0]);
        let empty = encode_fixed(&metadata);
        assert_eq!((empty.code, &*empty.errors), (0, ""));
        // 3 stands for no number of bits.
        let mut reserved = flac.frames().swap_remove(0);
        reserved.truncate(reserved.len() - 2);
        reserved[3] = 1 << 4 | 3 << 1;
        let reserved = set_frame_checksum(reserved);
        let mut damaged = flac.frames().swap_remove(0);
        damaged[100] ^= 1;
        for frame in [reserved, damaged] {
            let encoded = encode_fixed(&[&metadata[..], &frame].concat());
            assert_eq!(encoded.code, 2);
            assert!(encoded.errors.contains("the input is damaged"));
            assert!(encoded.data == empty.data);
        }
    }
}

#[test]
fn each_frame_states_its_bits() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    let expected = encode_fixed(&flac.build());
    let precise = samples.iter().map(|sample| sample << 8);
    let precise = precise.collect::<Vec<_>>();
    let mixed = flac.build_with(&Flac::new(2, 24, &precise), 2);
    let damaged = [15, 17, 32].map(|bits| {
        let metadata = Flac::new(2, bits, &samples).metadata();
        [metadata.concat(), flac.frames().concat()].concat()
    });
    for input in damaged.into_iter().chain([mixed]) {
        let encoded = encode_fixed(&input);
        assert_eq!((encoded.code, &*encoded.errors), (0, ""));
        assert!(encoded.data == expected.data);
    }
}

#[test]
fn a_negative_shift_is_damage() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    let invalid = Flac {
        coding: Coding::NegativeShift,
        ..Flac::new(2, 16, &samples)
    };
    for lost in 0..flac.frames().len() {
        assert_lost(&flac.build_with(&invalid, lost), &flac, lost, "missing");
    }
}

#[test]
fn an_unsupported_frame_ends_the_audio() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    let escaped = Flac {
        coding: Coding::Escaped,
        ..Flac::new(2, 16, &samples)
    };
    for (at, tail) in [(2, &b"TAG"[..]), (4, b"")] {
        let mut frames = flac.frames();
        frames[at] = escaped.frames().swap_remove(at);
        let input = [&flac.metadata().concat(), &*frames.concat(), tail].concat();
        let encoded = encode(&input, &[]);
        assert_eq!(encoded.code, 1);
        assert!(encoded.errors.contains("escaped partitions"));
        // With damage, it is not sure that the frame uses this.
        frames[at][100] ^= 1;
        let input = [flac.metadata().concat(), frames.concat()].concat();
        assert_lost(&input, &flac, at, "missing");
    }
}

#[test]
fn raw_samples_can_look_like_flac() {
    let input = Flac::new(2, 16, &stereo()).build();
    assert_intact(&encode(&input, &["--raw"]), input.len() / 4);
}

/// Checks that the output has the audio of `flac` without the frame `lost`.
#[track_caller]
fn assert_lost(input: &[u8], flac: &Flac<'_>, lost: usize, warning: &str) {
    let channels = usize::from(flac.channels);
    let mut samples = flac.samples.to_vec();
    let start = lost * BLOCK_LEN * channels;
    samples.drain(start..samples.len().min(start + BLOCK_LEN * channels));
    let rest = Flac::new(flac.channels, flac.bits, &samples);
    let encoded = encode_fixed(input);
    assert_eq!(encoded.code, 2, "{}", encoded.errors);
    assert!(encoded.errors.contains(warning), "{}", encoded.errors);
    assert!(encoded.data == encode_fixed(&rest.to_wav()).data);
}

#[test]
fn a_damaged_frame_is_left_out() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    let metadata = flac.metadata().concat();
    let frames = flac.frames();
    for lost in 0..frames.len() {
        let missing = (FRAMES - lost * BLOCK_LEN).min(BLOCK_LEN);
        let missing = format!("missing ({missing} for each channel)");
        for at in [0, 3, 7, 100, frames[lost].len() - 1] {
            let mut frames = frames.clone();
            frames[lost][at] ^= 0x10;
            let input = [&metadata[..], &frames.concat()].concat();
            assert_lost(&input, &flac, lost, &missing);
        }
        let mut frames = frames.clone();
        let len = frames[lost].len();
        frames[lost].truncate(len / 2);
        let input = [&metadata[..], &frames.concat()].concat();
        assert_lost(&input, &flac, lost, &missing);
    }
}

#[test]
fn samples_that_need_more_bits_are_damage() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    for (sample, fits) in [
        (32_767, true),
        (-32_768, true),
        (32_768, false),
        (-32_769, false),
    ] {
        let mut changed = samples.clone();
        changed[2 * (2 * BLOCK_LEN + 50)] = sample;
        let changed = Flac::new(2, 16, &changed);
        if fits {
            assert_intact(&encode(&changed.build(), &[]), FRAMES);
        } else {
            assert_lost(&changed.build(), &flac, 2, "missing");
        }
    }
}

#[test]
fn a_length_can_have_36_bits() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    let mut input = flac.build();
    input[21] |= 1;
    let encoded = encode_fixed(&input);
    assert_eq!(encoded.code, 2);
    let missing = "missing (4294967296 for each channel)";
    assert!(encoded.errors.contains(missing), "{}", encoded.errors);
    assert!(encoded.data == encode_fixed(&flac.build()).data);
}

#[test]
fn damage_is_found_without_a_known_length() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    let mut metadata = flac.metadata().concat();
    metadata[21..26].copy_from_slice(&[0xf0, 0, 0, 0, 0]);
    let frames = flac.frames();
    let intact = encode_fixed(&[&metadata[..], &frames.concat()].concat());
    assert_intact(&intact, FRAMES);
    for lost in 0..frames.len() {
        // Without its start, the last frame looks like other data after the audio.
        let is_last = lost == frames.len() - 1;
        for at in if is_last { &[200][..] } else { &[0, 200] } {
            let mut frames = frames.clone();
            frames[lost][*at] ^= 1;
            let input = [&metadata[..], &frames.concat()].concat();
            assert_lost(&input, &flac, lost, "the input is damaged");
        }
    }
    let mut frames = frames;
    let last = frames.len() - 1;
    // The header is intact, and little follows it.
    frames[last].truncate(17);
    let cut = frames.concat();
    let invalid = Flac {
        coding: Coding::NegativeShift,
        ..Flac::new(2, 16, &samples)
    };
    frames[last] = invalid.frames().swap_remove(last);
    for frames in [cut, frames.concat()] {
        let input = [&metadata[..], &frames].concat();
        assert_lost(&input, &flac, last, "the input is damaged");
    }
}

#[test]
fn data_after_the_last_frame_does_no_harm() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples).build();
    let tag = [&b"TAG"[..], &[0; 125]].concat();
    let encoded = encode_fixed(&[&flac[..], &tag].concat());
    assert_intact(&encoded, FRAMES);
    assert!(encoded.data == encode_fixed(&flac).data);
}

#[test]
fn another_number_of_channels_ends_the_audio() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    let mut frames = flac.frames();
    frames.truncate(4);
    frames.extend(Flac::new(1, 16, &samples).frames().drain(4..));
    let mut metadata = flac.metadata().concat();
    metadata[21..26].copy_from_slice(&[0xf0, 0, 0, 0, 0]);
    let input = [metadata, frames.concat()].concat();
    assert_lost(&input, &flac, 4, "the input is damaged");
    // The bits in STREAMINFO are damaged too, but they are not the reason.
    let metadata = Flac::new(3, 4, &samples[..6000]).metadata();
    let encoded = encode(&[metadata, flac.frames()].concat().concat(), &[]);
    assert_eq!(encoded.code, 2);
    assert!(encoded.errors.contains("missing"), "{}", encoded.errors);
}

#[test]
fn a_missing_page_is_found() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    for lost in 0..flac.frames().len() - 1 {
        let mut pages = flac.pages();
        pages.remove(1 + lost);
        assert_lost(
            &pages.concat(),
            &flac,
            lost,
            "missing (1024 for each channel)",
        );
    }
}

#[test]
fn damage_in_ogg_is_found_without_a_known_length() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    let mut pages = flac.pages();
    pages[0][28 + MAPPING_LEN + 22..][..4].fill(0);
    set_checksum(&mut pages[0]);
    let intact = encode_fixed(&pages.concat());
    assert_intact(&intact, FRAMES);
    let mut missing = pages.clone();
    missing.remove(3);
    assert_lost(&missing.concat(), &flac, 2, "the input is damaged");
    pages.insert(3, b"garbage".to_vec());
    let encoded = encode_fixed(&pages.concat());
    assert_eq!((encoded.code, encoded.data), (2, intact.data));
}

#[test]
fn only_the_first_of_two_files_in_ogg_is_read() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples).build_ogg();
    let encoded = encode_fixed(&[&flac[..], &flac].concat());
    assert_intact(&encoded, FRAMES);
    assert!(encoded.data == encode_fixed(&flac).data);
}

#[test]
fn flac_in_ogg_can_follow_another_stream() {
    let samples = stereo();
    let pages = Flac::new(2, 16, &samples).pages();
    // The file starts with FLAC, but this page is damaged.
    let mut damaged = pages[0].clone();
    damaged[40] ^= 1;
    let other = page(FIRST, 0, SERIAL + 1, 0, &[b"other"]);
    let encoded = encode_fixed(&[damaged, other, pages.concat()].concat());
    assert_eq!(encoded.code, 2);
    assert!(encoded.data == encode_fixed(&pages.concat()).data);
}

#[test]
fn unknown_flac_in_ogg_has_no_output() {
    let samples = stereo();
    let mut pages = Flac::new(2, 16, &samples).pages();
    // The version of the mapping.
    pages[0][28 + 5] = 2;
    set_checksum(&mut pages[0]);
    assert_refused(
        &pages.concat(),
        &[],
        "this version of FLAC in Ogg is unknown",
    );
}

/// Returns the header of a frame that promises `len` samples for each channel without compression.
fn false_header(channels: u8, len: u16) -> Vec<u8> {
    let mut header = vec![0xff, 0xf8, 0x70, (channels - 1) << 4 | 0b1000, 0];
    header.extend((len - 1).to_be_bytes());
    header.push(crc(8, 0x07, &header).try_into().unwrap());
    header.push(0b0000_0010);
    header
}

#[test]
fn audio_behind_false_headers_is_found() {
    let samples = stereo();
    let flac = Flac::new(2, 16, &samples);
    let (metadata, frames) = (flac.metadata().concat(), flac.frames().concat());
    // Each of them promises 10 kB, so the last ones reach into the audio.
    for count in (1500..=6000).step_by(500) {
        let false_headers = false_header(1, 5000).repeat(count);
        let input = [&metadata[..], &false_headers, &frames].concat();
        // The search does not try every place, and passes the start of the first frame.
        assert_lost(&input, &flac, 0, "missing (1024 for each channel)");
    }
    // Shorter ones are all tried.
    let false_headers = false_header(1, 2000).repeat(5000);
    let encoded = encode_fixed(&[&metadata[..], &false_headers, &frames].concat());
    assert_eq!(encoded.code, 2);
    assert!(encoded.data == encode_fixed(&flac.build()).data);
}

#[test]
fn audio_in_front_of_false_headers_is_kept() {
    let samples = stereo();
    let flac = Flac::new(8, 16, &samples);
    let expected = encode_fixed(&flac.build());
    // Each of them promises a frame that is longer than the file.
    let encoded = encode_fixed(&[flac.build(), false_header(8, 65_535).repeat(5000)].concat());
    assert_eq!(encoded.code, 2);
    assert!(encoded.data == expected.data);
}
