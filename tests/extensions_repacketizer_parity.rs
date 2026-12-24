use opurs::{
    Application, Channels, Encoder, Error, SampleRate,
    internals::{
        ExtensionData, Fill, Framing, count_extensions, count_extensions_per_frame,
        generate_extensions, pad_with_extensions, parse_extensions, parse_extensions_by_frame,
        parse_frames,
    },
    packet::Repacketizer,
};

fn encode_mono_packet(seed: i16) -> Vec<u8> {
    let mut enc = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)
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
        ExtensionData {
            id: 3,
            frame: 0,
            data: vec![0x10],
        },
        ExtensionData {
            id: 3,
            frame: 1,
            data: vec![0x11],
        },
        ExtensionData {
            id: 3,
            frame: 2,
            data: vec![0x12],
        },
    ];

    let mut buf = vec![0u8; 64];
    let len = generate_extensions(&mut buf, &exts, 3, Fill::Extensions).expect("generate");
    let payload = &buf[..len];

    assert!(
        payload.iter().any(|b| i32::from(b >> 1) == 2),
        "expected repeat-extension marker in generated payload"
    );

    let total = count_extensions(payload, 3).expect("count");
    assert_eq!(total, exts.len() as i32);

    let mut per_frame = [0i32; 3];
    let total_ext = count_extensions_per_frame(payload, &mut per_frame, 3).expect("count_ext");
    assert_eq!(total_ext, exts.len() as i32);
    assert_eq!(per_frame, [1, 1, 1]);

    let parsed = parse_extensions(payload, 16, 3).expect("parse");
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

    let parsed_ext = parse_extensions_by_frame(payload, 16, &per_frame, 3).expect("parse_ext");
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
    let p0_len = pad_with_extensions(
        &mut p0_ext,
        p0.len() as i32,
        p0_ext_cap,
        Fill::Extensions,
        &[ExtensionData {
            id: 3,
            frame: 0,
            data: vec![0xA1],
        }],
    )
    .expect("pad packet");
    assert!(p0_len > 0);

    let mut p1_ext = vec![0u8; p1.len() + 64];
    p1_ext[..p1.len()].copy_from_slice(&p1);
    let p1_ext_cap = p1_ext.len() as i32;
    let p1_len = pad_with_extensions(
        &mut p1_ext,
        p1.len() as i32,
        p1_ext_cap,
        Fill::Extensions,
        &[ExtensionData {
            id: 4,
            frame: 0,
            data: vec![0xB2],
        }],
    )
    .expect("pad packet");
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
    let nb_frames = parse_frames(
        &out[..out_len],
        Framing::Standard,
        Some(&mut toc),
        None,
        &mut sizes,
        None,
        Some(&mut packet_offset),
        Some(&mut padding_len),
    )
    .expect("parse packet");
    assert!(nb_frames > 0);
    assert!(
        padding_len > 0,
        "expected padding/extensions in repacketized output"
    );

    let start = (packet_offset - padding_len) as usize;
    let end = packet_offset as usize;
    let exts = parse_extensions(&out[start..end], 32, nb_frames).expect("parse output extensions");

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
fn pad_with_extensions_rejects_len_beyond_buffer() {
    let mut packet = vec![0u8; 4];
    let ret = pad_with_extensions(&mut packet, 5, 6, Fill::Length, &[]);
    assert_eq!(ret, Err(Error::BadArg));
}

#[test]
fn pad_with_extensions_rejects_new_len_beyond_buffer() {
    let mut packet = vec![0u8; 4];
    packet[0] = 0xF8;
    let ret = pad_with_extensions(&mut packet, 1, 5, Fill::Length, &[]);
    assert_eq!(ret, Err(Error::BadArg));
}
