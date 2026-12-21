use opurs::{
    Application, Channels, Error, OpusEncoder, SampleRate,
    internals::{
        OpusExtensionData, opus_packet_extensions_count, opus_packet_extensions_count_ext,
        opus_packet_extensions_generate, opus_packet_extensions_parse,
        opus_packet_extensions_parse_ext, opus_packet_pad_impl, opus_packet_parse_impl,
    },
    packet::Repacketizer,
};

fn encode_mono_packet(seed: i16) -> Vec<u8> {
    let mut enc = OpusEncoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)
        .expect("encoder create");
    let pcm: Vec<i16> = (0..960).map(|i| i as i16 ^ seed).collect();
    let mut out = vec![0u8; 1500];
    let len = enc.encode(&pcm, &mut out).expect("encode failed");
    assert!(len > 0);
    out.truncate(len);
    out
}

#[test]
fn extension_repeat_roundtrip_count_parse_matches() {
    let exts = vec![
        OpusExtensionData {
            id: 3,
            frame: 0,
            data: vec![0x10],
        },
        OpusExtensionData {
            id: 3,
            frame: 1,
            data: vec![0x11],
        },
        OpusExtensionData {
            id: 3,
            frame: 2,
            data: vec![0x12],
        },
    ];

    let mut buf = vec![0u8; 64];
    let len = opus_packet_extensions_generate(&mut buf, &exts, 3, false).expect("generate");
    let payload = &buf[..len];

    assert!(
        payload.iter().any(|b| (b >> 1) as i32 == 2),
        "expected repeat-extension marker in generated payload"
    );

    let total = opus_packet_extensions_count(payload, 3).expect("count");
    assert_eq!(total, exts.len() as i32);

    let mut per_frame = [0i32; 3];
    let total_ext =
        opus_packet_extensions_count_ext(payload, &mut per_frame, 3).expect("count_ext");
    assert_eq!(total_ext, exts.len() as i32);
    assert_eq!(per_frame, [1, 1, 1]);

    let parsed = opus_packet_extensions_parse(payload, 16, 3).expect("parse");
    assert_eq!(parsed.len(), exts.len());
    assert!(
        parsed
            .iter()
            .any(|e| e.frame == 0 && e.id == 3 && e.data == vec![0x10])
    );
    assert!(
        parsed
            .iter()
            .any(|e| e.frame == 1 && e.id == 3 && e.data == vec![0x11])
    );
    assert!(
        parsed
            .iter()
            .any(|e| e.frame == 2 && e.id == 3 && e.data == vec![0x12])
    );

    let parsed_ext =
        opus_packet_extensions_parse_ext(payload, 16, &per_frame, 3).expect("parse_ext");
    assert_eq!(parsed_ext.len(), exts.len());
    assert!(
        parsed_ext
            .iter()
            .any(|e| e.frame == 0 && e.id == 3 && e.data == vec![0x10])
    );
    assert!(
        parsed_ext
            .iter()
            .any(|e| e.frame == 1 && e.id == 3 && e.data == vec![0x11])
    );
    assert!(
        parsed_ext
            .iter()
            .any(|e| e.frame == 2 && e.id == 3 && e.data == vec![0x12])
    );
}

#[test]
fn repacketizer_preserves_extensions_across_concatenation() {
    let p0 = encode_mono_packet(0x1357);
    let p1 = encode_mono_packet(0x2468);

    let mut p0_ext = vec![0u8; p0.len() + 64];
    p0_ext[..p0.len()].copy_from_slice(&p0);
    let p0_ext_cap = p0_ext.len() as i32;
    let p0_len = opus_packet_pad_impl(
        &mut p0_ext,
        p0.len() as i32,
        p0_ext_cap,
        false,
        &[OpusExtensionData {
            id: 3,
            frame: 0,
            data: vec![0xA1],
        }],
    );
    assert!(p0_len > 0);

    let mut p1_ext = vec![0u8; p1.len() + 64];
    p1_ext[..p1.len()].copy_from_slice(&p1);
    let p1_ext_cap = p1_ext.len() as i32;
    let p1_len = opus_packet_pad_impl(
        &mut p1_ext,
        p1.len() as i32,
        p1_ext_cap,
        false,
        &[OpusExtensionData {
            id: 4,
            frame: 0,
            data: vec![0xB2],
        }],
    );
    assert!(p1_len > 0);

    let mut rp = Repacketizer::new();
    rp.push(&p0_ext[..p0_len as usize]).unwrap();
    rp.push(&p1_ext[..p1_len as usize]).unwrap();

    let mut out = vec![0u8; (p0_len + p1_len + 128) as usize];
    let out_len = rp.emit(0..rp.frame_count(), &mut out).unwrap();
    assert!(out_len > 0);

    let mut toc = 0u8;
    let mut sizes = [0i16; 48];
    let mut packet_offset = 0i32;
    let mut padding_len = 0i32;
    let nb_frames = opus_packet_parse_impl(
        &out[..out_len],
        false,
        Some(&mut toc),
        None,
        &mut sizes,
        None,
        Some(&mut packet_offset),
        Some(&mut padding_len),
    );
    assert!(nb_frames > 0);
    assert!(
        padding_len > 0,
        "expected padding/extensions in repacketized output"
    );

    let start = (packet_offset - padding_len) as usize;
    let end = packet_offset as usize;
    let exts = opus_packet_extensions_parse(&out[start..end], 32, nb_frames)
        .expect("parse output extensions");

    assert!(
        exts.iter()
            .any(|e| e.frame == 0 && e.id == 3 && e.data == vec![0xA1]),
        "missing extension from first source packet"
    );
    assert!(
        exts.iter()
            .any(|e| e.frame == 1 && e.id == 4 && e.data == vec![0xB2]),
        "missing extension from second source packet"
    );
}

#[test]
fn packet_pad_impl_rejects_len_beyond_buffer() {
    let mut packet = vec![0u8; 4];
    let ret = opus_packet_pad_impl(&mut packet, 5, 6, true, &[]);
    assert_eq!(ret, Error::BadArg as i32);
}

#[test]
fn packet_pad_impl_rejects_new_len_beyond_buffer() {
    let mut packet = vec![0u8; 4];
    packet[0] = 0xF8;
    let ret = opus_packet_pad_impl(&mut packet, 1, 5, true, &[]);
    assert_eq!(ret, Error::BadArg as i32);
}
