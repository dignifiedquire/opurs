//! Upstream extensions suite port.
//!
//! Upstream C: `tests/test_opus_extensions.c`

mod test_common;

use std::ops::Range;

use opurs::{
    Application, Channels, Encoder, Error, SampleRate,
    internals::{
        ExtensionData, Fill, Framing, count_extensions, count_extensions_per_frame,
        generate_extensions, pad_with_extensions, parse_extensions, parse_extensions_by_frame,
        parse_frames,
    },
    packet::Repacketizer,
};
use rand_core::Rng;
use test_common::TestRng;

fn ext(id: u8, frame: usize, data: &[u8]) -> ExtensionData {
    ExtensionData {
        id,
        frame,
        data: data.to_vec(),
    }
}

fn check_ext_data(expected: &[ExtensionData], parsed: &[ExtensionData]) {
    let mut prev_frame = 0;
    let mut j = 0usize;

    for out in parsed {
        assert!(
            out.frame >= prev_frame,
            "parsed extensions should be in frame order"
        );

        if out.frame > prev_frame {
            j = 0;
        }
        while j < expected.len() && expected[j].frame != out.frame {
            j += 1;
        }
        assert!(
            j < expected.len(),
            "missing matching frame in expected data"
        );

        assert_eq!(expected[j].id, out.id, "extension id mismatch");
        assert_eq!(
            expected[j].data.len(),
            out.data.len(),
            "extension len mismatch"
        );
        assert_eq!(expected[j].data, out.data, "extension data mismatch");

        prev_frame = out.frame;
        j += 1;
    }
}

fn encode_mono_packet(seed: i16) -> Vec<u8> {
    let mut enc = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)
        .expect("encoder create");
    let pcm: Vec<i16> = (0..960).map(|i| i as i16 ^ seed).collect();
    let mut out = vec![0u8; 1500];
    let len = enc.encode(&pcm, &mut out).expect("encode failed");
    assert!(len > 0, "encode returned zero");
    out.truncate(len);
    out
}

/// Upstream C: tests/test_opus_extensions.c:test_extensions_generate_success
#[test]
fn extensions_generate_success() {
    let exts = vec![
        ext(3, 0, b"a"),
        ext(32, 10, b"DRED"),
        ext(33, 1, b"NOT DRED"),
        ext(4, 4, b""),
    ];

    let mut packet = [0u8; 27];
    let len = generate_extensions(&mut packet, &exts, 11, Fill::Length).expect("generate");
    assert_eq!(len, 27, "unexpected generated length");

    let p = &packet[..];
    assert_eq!(&p[0..4], &[1, 1, 1, 1], "expected 4 bytes of padding");
    assert_eq!(p[4] >> 1, 3, "expected id=3");
    assert_eq!(p[4] & 1, 1, "expected short extension L-bit set");
    assert_eq!(p[5], b'a', "expected id=3 payload");
    assert_eq!(p[6], 0x02, "bad frame separator");
    assert_eq!(p[7] >> 1, 33, "expected id=33");
    assert_eq!(p[7] & 1, 1, "expected long extension L-bit set");
    assert_eq!(p[8], 8, "expected id=33 length byte");
    assert_eq!(&p[9..17], b"NOT DRED", "expected id=33 payload");
    assert_eq!(p[17], 0x03, "bad frame separator for +3");
    assert_eq!(p[18], 0x03, "bad frame increment");
    assert_eq!(p[19] >> 1, 4, "expected id=4");
    assert_eq!(p[19] & 1, 0, "expected id=4 short L-bit unset");
    assert_eq!(p[20], 0x03, "bad frame separator for +6");
    assert_eq!(p[21], 0x06, "bad frame increment");
    assert_eq!(p[22] >> 1, 32, "expected id=32");
    assert_eq!(p[22] & 1, 0, "expected id=32 long L-bit unset");
    assert_eq!(&p[23..27], b"DRED", "expected id=32 payload");
}

/// Upstream C: tests/test_opus_extensions.c:test_extensions_generate_zero
#[test]
fn extensions_generate_zero() {
    let mut packet: [u8; 0] = [];
    let len = generate_extensions(&mut packet, &[], 1, Fill::Length).expect("generate");
    assert_eq!(len, 0);

    let result = generate_extensions(&mut packet, &[], 0, Fill::Length);
    assert_eq!(result, Err(Error::BadArg));
}

/// Upstream C: tests/test_opus_extensions.c:test_extensions_generate_no_padding
#[test]
fn extensions_generate_no_padding() {
    let exts = vec![
        ext(3, 0, b"a"),
        ext(32, 10, b"DRED"),
        ext(33, 1, b"NOT DRED"),
        ext(4, 4, b""),
    ];
    let mut packet = [0u8; 32];
    let len = generate_extensions(&mut packet, &exts, 11, Fill::Extensions).expect("generate");
    assert_eq!(len, 23, "unexpected generated length");
}

/// Upstream C: tests/test_opus_extensions.c:test_extensions_generate_fail
#[test]
fn extensions_generate_fail() {
    let exts = vec![
        ext(3, 0, b"a"),
        ext(32, 10, b"DRED"),
        ext(33, 1, b"NOT DRED"),
        ext(4, 4, b""),
    ];

    for len in 0..23usize {
        let mut packet = [0xFEu8; 100];
        let res = generate_extensions(&mut packet[..len], &exts, 11, Fill::Length);
        assert_eq!(res, Err(Error::BufferTooSmall), "expected buffer-too-small");
        assert!(
            packet[len..].iter().all(|&x| x == 0xFE),
            "tail bytes should remain undisturbed"
        );
    }

    let mut packet = [0u8; 100];
    assert_eq!(
        generate_extensions(&mut packet, &[ext(255, 0, b"a")], 11, Fill::Length),
        Err(Error::BadArg)
    );
    assert_eq!(
        generate_extensions(&mut packet, &[ext(2, 0, b"a")], 11, Fill::Length),
        Err(Error::BadArg)
    );
    assert_eq!(
        generate_extensions(&mut packet, &[ext(33, 11, b"a")], 49, Fill::Length),
        Err(Error::BadArg)
    );
    assert_eq!(
        generate_extensions(&mut packet, &[ext(33, 11, b"a")], 11, Fill::Length),
        Err(Error::BadArg)
    );
    assert_eq!(
        generate_extensions(&mut packet, &[ext(3, 0, b"abcd")], 1, Fill::Length),
        Err(Error::BadArg)
    );
}

/// Upstream C: tests/test_opus_extensions.c:test_extensions_parse_success
#[test]
fn extensions_parse_success() {
    let exts = vec![
        ext(3, 0, b"a"),
        ext(32, 10, b"DRED"),
        ext(33, 1, b"NOT DRED"),
        ext(4, 4, b""),
    ];
    let mut packet = [0u8; 32];
    let len = generate_extensions(&mut packet, &exts, 11, Fill::Length).expect("generate");
    assert_eq!(len, 32);

    let count = count_extensions(&packet[..len], 11);
    assert_eq!(count, 4);

    let parsed = parse_extensions(&packet[..len], 10, 11).expect("parse");
    assert_eq!(parsed.len(), 4);
    assert_eq!(parsed[0].id, 3);
    assert_eq!(parsed[0].frame, 0);
    assert_eq!(parsed[0].data, b"a");
    assert_eq!(parsed[1].id, 33);
    assert_eq!(parsed[1].frame, 1);
    assert_eq!(parsed[1].data, b"NOT DRED");
    assert_eq!(parsed[2].id, 4);
    assert_eq!(parsed[2].frame, 4);
    assert_eq!(parsed[2].data, b"");
    assert_eq!(parsed[3].id, 32);
    assert_eq!(parsed[3].frame, 10);
    assert_eq!(parsed[3].data, b"DRED");
}

/// Upstream C: tests/test_opus_extensions.c:test_extensions_parse_zero
#[test]
fn extensions_parse_zero() {
    let exts = vec![ext(32, 1, b"DRED")];
    let mut packet = [0u8; 32];
    let len = generate_extensions(&mut packet, &exts, 2, Fill::Length).expect("generate");
    assert_eq!(len, 32);

    let parsed = parse_extensions(&packet[..len], 0, 2);
    assert!(
        matches!(parsed, Err(Error::BufferTooSmall)),
        "expected OPUS_BUFFER_TOO_SMALL, got {parsed:?}"
    );
}

/// Upstream C: tests/test_opus_extensions.c:test_extensions_parse_fail
#[test]
fn extensions_parse_fail() {
    let exts = vec![
        ext(3, 0, b"a"),
        ext(33, 1, b"NOT DRED"),
        ext(4, 4, b""),
        ext(32, 10, b"DRED"),
        ext(32, 9, b"DRED"),
        ext(4, 9, b"b"),
        ext(4, 10, b"c"),
    ];

    let mut packet = [0u8; 64];

    let mut len =
        generate_extensions(&mut packet, &exts[..4], 11, Fill::Extensions).expect("generate");
    packet[4] = 255;
    assert!(matches!(
        parse_extensions(&packet[..len], 10, 11),
        Err(Error::InvalidPacket)
    ));

    len = generate_extensions(&mut packet, &exts[..4], 11, Fill::Extensions).expect("generate");
    assert!(matches!(
        parse_extensions(&packet[..len], 10, 5),
        Err(Error::InvalidPacket)
    ));

    packet[14] = 255;
    assert!(matches!(
        parse_extensions(&packet[..len], 10, 11),
        Err(Error::InvalidPacket)
    ));

    len = generate_extensions(&mut packet, &exts[..4], 11, Fill::Extensions).expect("generate");
    assert!(matches!(
        parse_extensions(&packet[..len], 1, 11),
        Err(Error::BufferTooSmall)
    ));

    len = generate_extensions(&mut packet, &exts, 11, Fill::Extensions).expect("generate");
    len -= 5;
    let tail_err = parse_extensions(&packet[..len], 10, 11);
    assert!(
        matches!(
            tail_err,
            Err(Error::InvalidPacket) | Err(Error::BufferTooSmall) | Err(Error::BadArg)
        ),
        "expected invalid-packet or buffer-too-small, got {tail_err:?}"
    );
}

/// Upstream C: tests/test_opus_extensions.c:test_extensions_repeating
#[test]
fn extensions_repeating() {
    let exts = vec![
        ext(3, 0, b"a"),
        ext(3, 1, b"b"),
        ext(3, 2, b"c"),
        ext(4, 0, b"d"),
        ext(4, 1, b""),
        ext(4, 2, b""),
        ext(32, 2, b"DRED2"),
        ext(32, 1, b"DRED"),
        ext(5, 1, b""),
        ext(5, 2, b""),
        ext(6, 2, b"f"),
        ext(6, 1, b"e"),
        ext(32, 2, b"DREDthree"),
    ];
    let encoded_len = [0, 2, 5, 5, 7, 9, 10, 16, 21, 23, 22, 26, 25, 37];

    for nb_ext in 0..=exts.len() {
        let expected = &exts[..nb_ext];
        let mut payload = vec![0u8; 96];
        let len =
            generate_extensions(&mut payload, expected, 3, Fill::Extensions).expect("generate");
        assert_eq!(len, encoded_len[nb_ext], "encoded length mismatch");
        payload.truncate(len);

        let mut per_frame = [0; 3];
        let count = count_extensions_per_frame(&payload, &mut per_frame);
        assert_eq!(count, nb_ext, "count mismatch");

        let parsed =
            parse_extensions_by_frame(&payload, 13, &per_frame).expect("parse_ext should succeed");
        assert_eq!(parsed.len(), nb_ext, "parsed extension count mismatch");
        check_ext_data(expected, &parsed);

        let mut payload2 = payload.clone();
        let mut changed = false;
        if nb_ext == 6 {
            payload2.push(2 << 1);
            payload2.push(3 << 1);
            changed = true;
        } else if nb_ext == 8 {
            payload2.insert(15, 0x01);
            changed = true;
        } else if nb_ext == 10 {
            payload2.insert(15, 0x03);
            payload2.insert(16, 0x00);
            changed = true;
        } else if nb_ext == 13 && payload2.len() > 26 {
            payload2[26] = 2 << 1;
            changed = true;
        }
        if changed {
            let mut per_frame2 = [0; 3];
            let count2 = count_extensions_per_frame(&payload2, &mut per_frame2);
            assert_eq!(count2, nb_ext, "mutated count mismatch");
            let parsed2 =
                parse_extensions_by_frame(&payload2, 13, &per_frame2).expect("parse_ext mutated");
            assert_eq!(parsed2.len(), nb_ext, "mutated parsed count mismatch");
            check_ext_data(expected, &parsed2);
        }

        if nb_ext == 8 {
            let mut payload3 = payload2.clone();
            payload3.insert(9, (2 << 1) | 1);
            payload3.insert(5, (2 << 1) | 1);
            let mut per_frame3 = [0; 3];
            let count3 = count_extensions_per_frame(&payload3, &mut per_frame3);
            assert_eq!(count3, nb_ext, "mutated-2 count mismatch");
            let parsed3 =
                parse_extensions_by_frame(&payload3, 13, &per_frame3).expect("parse_ext mutated 2");
            assert_eq!(parsed3.len(), nb_ext, "mutated-2 parsed count mismatch");
            check_ext_data(expected, &parsed3);
        }
    }
}

/// Upstream C: tests/test_opus_extensions.c:test_random_extensions_parse
#[test]
fn random_extensions_parse() {
    const ITERATIONS: usize = 20_000;
    const MAX_EXTENSION_SIZE: usize = 200;
    const MAX_NB_EXTENSIONS: usize = (MAX_EXTENSION_SIZE - 1) * 48;

    let mut rng = TestRng::from_iseed(0xC001_C0DE);
    for _ in 0..ITERATIONS {
        let len = (rng.next_u32() as usize) % (MAX_EXTENSION_SIZE + 1);
        let mut payload = vec![0u8; len];
        for byte in &mut payload {
            *byte = (rng.next_u32() & 0xFF) as u8;
        }

        let max_ext = rng.next_u32() as usize % (MAX_NB_EXTENSIONS + 1);
        let nb_frames = rng.next_u32() as usize % 48 + 1;

        match parse_extensions(&payload, max_ext, nb_frames) {
            Ok(parsed) => {
                for e in &parsed {
                    assert!(e.frame < nb_frames, "frame out of range: {}", e.frame);
                    assert!((2..=127).contains(&e.id), "id out of range: {}", e.id);
                }

                let mut out = vec![0u8; MAX_EXTENSION_SIZE + 1];
                let gen_len = generate_extensions(&mut out, &parsed, nb_frames, Fill::Extensions)
                    .expect("generate");
                out.truncate(gen_len);

                let mut per_frame = vec![0; nb_frames];
                let count = count_extensions_per_frame(&out, &mut per_frame);
                assert_eq!(count, parsed.len(), "roundtrip count mismatch");

                let parsed2 = parse_extensions_by_frame(&out, MAX_NB_EXTENSIONS, &per_frame)
                    .expect("parse_ext roundtrip");
                assert_eq!(parsed2.len(), parsed.len(), "roundtrip parsed len mismatch");
                check_ext_data(&parsed, &parsed2);
            }
            Err(err) => {
                assert!(
                    err == Error::BufferTooSmall
                        || err == Error::InvalidPacket
                        || err == Error::BadArg,
                    "unexpected parse error {err}"
                );
            }
        }
    }
}

/// Upstream C: tests/test_opus_extensions.c:test_opus_repacketizer_out_range_impl
#[test]
fn repacketizer_out_range_impl() {
    let p0 = encode_mono_packet(0x1234);
    let p1 = encode_mono_packet(0x2345);
    let p2 = encode_mono_packet(0x3456);

    let exts = [ext(33, 0, b"abcdefg"), ext(100, 0, b"uvwxyz")];

    let mut p0_ext = vec![0u8; p0.len() + 64];
    p0_ext[..p0.len()].copy_from_slice(&p0);
    let p0_ext_cap = p0_ext.len();
    let p0_len = pad_with_extensions(&mut p0_ext, p0.len(), p0_ext_cap, Fill::Extensions, &exts)
        .expect("pad packet");
    assert!(p0_len > 0);

    let mut p2_ext = vec![0u8; p2.len() + 64];
    p2_ext[..p2.len()].copy_from_slice(&p2);
    let p2_ext_cap = p2_ext.len();
    let p2_len = pad_with_extensions(&mut p2_ext, p2.len(), p2_ext_cap, Fill::Extensions, &exts)
        .expect("pad packet");
    assert!(p2_len > 0);

    let mut rp = Repacketizer::new();
    rp.push(&p0_ext[..p0_len]).unwrap();
    rp.push(&p1).unwrap();
    rp.push(&p2_ext[..p2_len]).unwrap();

    let mut packet_out = vec![0u8; 2048];
    let out_len = rp.emit(0..3, &mut packet_out).unwrap();
    assert!(out_len > 0, "emit returned zero");

    let layout = parse_frames(&packet_out[..out_len], Framing::Standard).expect("parse packet");
    assert_eq!(layout.count(), 3, "expected 3 frames");
    let padding = &packet_out[layout.padding()];
    assert!(!padding.is_empty(), "expected packet padding/extensions");

    let parsed =
        parse_extensions(padding, 10, layout.count()).expect("parse repacketized extensions");
    assert_eq!(parsed.len(), 4, "expected 4 extensions");

    let mut id33 = 0;
    let mut id100 = 0;
    for (idx, p) in parsed.iter().enumerate() {
        if p.id == 33 {
            id33 += 1;
            assert_eq!(p.data, b"abcdefg");
        } else if p.id == 100 {
            id100 += 1;
            assert_eq!(p.data, b"uvwxyz");
        } else {
            panic!("unexpected extension id {}", p.id);
        }
        if idx < 2 {
            assert_eq!(p.frame, 0, "first two extensions should be frame 0");
        } else {
            assert_eq!(p.frame, 2, "last two extensions should be frame 2");
        }
    }
    assert_eq!(id33, 2, "expected two id=33 extensions");
    assert_eq!(id100, 2, "expected two id=100 extensions");
}

/// Returns a code 3 packet of `nb_frames` empty CELT frames of 2.5 ms with `extensions` as its
/// padding.
///
/// Upstream C: tests/test_opus_extensions.c:build_code3_ext_packet
fn build_packet(nb_frames: usize, extensions: &[u8]) -> Vec<u8> {
    let mut packet = vec![0xE3, nb_frames as u8];
    if !extensions.is_empty() {
        packet[1] |= 0x40;
        packet.resize(2 + extensions.len() / 254, 255);
        packet.push((extensions.len() % 254) as u8);
        packet.extend_from_slice(extensions);
    }
    packet
}

fn repacketize(packets: &[&[u8]], frames: Range<usize>, max_len: usize) -> Result<Vec<u8>, Error> {
    let mut repacketizer = Repacketizer::new();
    for packet in packets {
        repacketizer.push(packet).expect("valid packet");
    }
    let mut out = vec![0; max_len];
    let len = repacketizer.emit(frames, &mut out)?;
    out.truncate(len);
    Ok(out)
}

fn parse_packet_extensions(packet: &[u8]) -> Vec<ExtensionData> {
    let layout = parse_frames(packet, Framing::Standard).expect("valid packet");
    let padding = &packet[layout.padding()];
    let mut per_frame = vec![0; layout.count()];
    let count = count_extensions_per_frame(padding, &mut per_frame);
    parse_extensions_by_frame(padding, count, &per_frame).expect("valid extensions")
}

/// Upstream C: tests/test_opus_extensions.c:test_repacketizer_out_range_slice
#[test]
fn repacketizer_out_range_slice() {
    let two_repeats = b"\x06\x41\x02ab\x08\x05\x02cd\x02ef\x0bX\x43\x011\x0c\x04Y\x0222Z333";
    let packet = build_packet(3, two_repeats);
    for begin in 0..6 {
        for end in begin + 1..=6 {
            let out = repacketize(&[&packet, &packet], begin..end, 128).expect("emit");
            assert_eq!(out[1] & 0x3f, (end - begin) as u8);
            let expected: Vec<_> = (0..end - begin)
                .flat_map(|frame| {
                    let source = (begin + frame) % 3;
                    [
                        ext(3, frame, b""),
                        ext(32, frame, [b"ab", b"cd", b"ef"][source]),
                        ext(4, frame, b""),
                        ext(5, frame, [b"X", b"Y", b"Z"][source]),
                        ext(33, frame, [&b"1"[..], b"22", b"333"][source]),
                        ext(6, frame, b""),
                    ]
                })
                .collect();
            assert_eq!(parse_packet_extensions(&out), expected, "{begin}..{end}");
        }
    }

    let packet = build_packet(2, &[0x06]);
    let out = repacketize(&[&packet], 1..2, 128).expect("emit");
    assert_eq!(out, [0xE0], "a frame without extensions");

    let repeat_after_padding = b"\x01\x03\x00\x06\x41\x02ab\x09X\x08\x04\x02cdY\x02efZ\x02ghWqrsV";
    let packet = build_packet(5, repeat_after_padding);
    let out = repacketize(&[&packet], 2..4, 128).expect("emit");
    let expected = [
        ext(3, 0, b""),
        ext(32, 0, b"ef"),
        ext(4, 0, b"Z"),
        ext(4, 0, b""),
        ext(3, 1, b""),
        ext(32, 1, b"gh"),
        ext(4, 1, b"W"),
        ext(4, 1, b""),
    ];
    assert_eq!(parse_packet_extensions(&out), expected);
}

/// Upstream C: tests/test_opus_extensions.c:test_pathological
#[test]
fn pathological_extensions() {
    const EXTENSION_BYTES: usize = 16000;
    const LARGE: usize = 65536;
    let repeat_short = |nb_frames: usize, count: usize| {
        let mut extensions = vec![0x07; count * (nb_frames + 1) + 1];
        extensions[2 * count] = 0x04;
        extensions
    };

    let mut zero_padded = vec![0; 25000];
    zero_padded[0] = 0x06;
    let packet = build_packet(1, &zero_padded);
    let out = repacketize(&[&packet[..]; 48], 0..48, LARGE).expect("emit");
    assert_eq!(out.len(), 5);

    let count = (EXTENSION_BYTES - 1) / 49;
    let mut extensions = repeat_short(48, count);
    extensions.resize(EXTENSION_BYTES - 1, 0x07);
    let packet = build_packet(48, &extensions);
    assert_eq!(repacketize(&[&packet], 0..48, LARGE), Ok(packet));
    assert!(
        parse_extensions(&extensions, EXTENSION_BYTES, 48)
            .expect("valid extensions")
            .iter()
            .all(|ext| ext.id == 3)
    );

    let half = build_packet(24, &repeat_short(24, count));
    let merged = build_packet(48, &repeat_short(48, count));
    assert_eq!(repacketize(&[&half, &half], 0..48, LARGE), Ok(merged));

    let count = (EXTENSION_BYTES - 1) / 48;
    let most = build_packet(47, &repeat_short(47, count));
    let empty = build_packet(1, &[]);
    for max_len in [4000, 30720] {
        let result = repacketize(&[&most, &empty], 0..48, max_len);
        assert_eq!(result, Err(Error::BufferTooSmall));
    }
    let out = repacketize(&[&most, &empty], 0..48, 1_500_000).expect("emit");
    assert!(out.len() > 47 * 2 * count);
    assert_eq!(parse_packet_extensions(&out).len(), 47 * count);
    let out = repacketize(&[&empty, &most], 0..48, LARGE).expect("emit");
    assert_eq!(out.len(), most.len() + 1);
    assert_eq!(parse_packet_extensions(&out).len(), 47 * count);

    let mut extensions = b"\x07X\x05".to_vec();
    extensions.extend([b'X'; 47]);
    extensions.extend([0x06, 0x05].repeat((EXTENSION_BYTES - 50) / 2));
    let packet = build_packet(48, &extensions);
    let out = repacketize(&[&packet], 0..48, LARGE).expect("emit");
    assert!(out.len() < extensions.len());

    let mut extensions = b"\x07A".to_vec();
    extensions.extend([0x06; EXTENSION_BYTES - 205]);
    extensions.extend(b"\x43\x01Z\x05");
    extensions.extend(b"A\x01Z".repeat(47));
    extensions.extend([0x03, 47, 124 << 1]);
    let packet = build_packet(48, &extensions);
    let out = repacketize(&[&packet], 0..48, LARGE).expect("emit");
    assert!(out.len() <= packet.len());
}
