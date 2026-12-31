//! Differential tests for multistream packet pad/unpad helpers.

#![allow(unsafe_code, reason = "calls the C reference library")]

use libopus_sys::{
    opus_multistream_packet_pad as c_multistream_packet_pad,
    opus_multistream_packet_unpad as c_multistream_packet_unpad,
};
use opurs::{
    Application, Bitrate, Channels, Encoder, Error, SampleRate, multistream,
    packet::{Packet, Repacketizer, pad_multistream, split_multistream, unpad_multistream},
};
use opurs_tools::parity;

fn encode_size(size: i32, out: &mut [u8]) -> usize {
    if size < 252 {
        out[0] = size as u8;
        1
    } else {
        out[0] = (252 + (size & 0x3)) as u8;
        out[1] = ((size - i32::from(out[0])) >> 2) as u8;
        2
    }
}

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

fn to_self_delimited_single_frame(packet: &[u8]) -> Vec<u8> {
    let parsed = Packet::parse(packet).expect("packet parse failed");
    let frames: Vec<&[u8]> = parsed.frames().collect();
    assert_eq!(frames.len(), 1, "expected a single-frame packet");
    let frame = frames[0];
    let mut out = vec![0u8; 2 + frame.len()];
    out[0] = packet[0];
    let sz = encode_size(frame.len() as i32, &mut out[1..]);
    out.truncate(1 + sz + frame.len());
    out[(1 + sz)..].copy_from_slice(frame);
    out
}

fn build_two_stream_packet() -> Vec<u8> {
    let packet0 = encode_mono_packet(0x1357);
    let packet1 = encode_mono_packet(0x2468);
    let mut out = to_self_delimited_single_frame(&packet0);
    out.extend_from_slice(&packet1);
    out
}

#[test]
fn multistream_packet_pad_matches_upstream_c() {
    let base = build_two_stream_packet();
    let len = base.len() as i32;
    let new_len = len + 79;

    let mut rust_buf = vec![0u8; new_len as usize];
    rust_buf[..base.len()].copy_from_slice(&base);
    let mut c_buf = rust_buf.clone();

    pad_multistream(&mut rust_buf, base.len(), 2).expect("rust pad failed");
    // SAFETY: `c_buf` holds the `new_len` bytes C grows the packet to in place, and the packet is
    // its first `len` bytes.
    let c_ret = unsafe { c_multistream_packet_pad(c_buf.as_mut_ptr(), len, new_len, 2) };

    assert_eq!(c_ret, 0, "c pad failed");
    assert_eq!(
        &rust_buf[..new_len as usize],
        &c_buf[..new_len as usize],
        "padded payload mismatch"
    );
}

#[test]
fn multistream_packet_unpad_matches_upstream_c() {
    let base = build_two_stream_packet();
    let len = base.len() as i32;
    let new_len = len + 96;

    let mut src = vec![0u8; new_len as usize];
    src[..base.len()].copy_from_slice(&base);
    pad_multistream(&mut src, base.len(), 2).expect("failed to build padded packet");

    let mut rust_buf = src.clone();
    let mut c_buf = src.clone();

    let rust_ret = unpad_multistream(&mut rust_buf, 2).expect("rust unpad failed");
    // SAFETY: `c_buf` holds the `new_len` bytes C reads and rewrites in place.
    let c_ret = unsafe { c_multistream_packet_unpad(c_buf.as_mut_ptr(), new_len, 2) };

    assert_eq!(rust_ret as i32, c_ret, "return code mismatch");
    assert!(c_ret > 0, "expected successful unpad");
    assert_eq!(
        &rust_buf[..rust_ret],
        &c_buf[..c_ret as usize],
        "unpadded payload mismatch"
    );
}

#[test]
fn multistream_packet_pad_bad_arg_parity() {
    let mut rust_buf = vec![0u8; 16];
    let mut c_buf = rust_buf.clone();

    let rust_ret = pad_multistream(&mut rust_buf[..8], 0, 2);
    // SAFETY: C rejects a length of 0 before it reads `c_buf`, which holds more than the 8 bytes
    // given as the new length.
    let c_ret = unsafe { c_multistream_packet_pad(c_buf.as_mut_ptr(), 0, 8, 2) };

    assert_eq!(rust_ret, Err(Error::BadArg));
    assert_eq!(c_ret, i32::from(Error::BadArg));
}

#[test]
fn multistream_packet_pad_rejects_a_packet_without_its_last_stream() {
    let first = to_self_delimited_single_frame(&encode_mono_packet(0x1357));
    let new_len = first.len() + 8;
    let mut rust_buf = first.clone();
    rust_buf.resize(new_len, 0);
    let mut c_buf = rust_buf.clone();

    let rust_ret = pad_multistream(&mut rust_buf, first.len(), 2);
    // SAFETY: `c_buf` holds `new_len` bytes, and the packet takes the first `first.len()` of them.
    let c_ret = unsafe {
        c_multistream_packet_pad(c_buf.as_mut_ptr(), first.len() as i32, new_len as i32, 2)
    };

    assert_eq!(rust_ret, Err(Error::BadArg));
    assert_eq!(c_ret, i32::from(Error::BadArg));
}

#[test]
fn split_streams_join_to_the_same_packet() {
    let family = multistream::MappingFamily::Vorbis;
    for (samples, bitrate) in [
        (120, 600_000),
        (960, 60_000),
        (960, 400_000),
        (5760, 120_000),
    ] {
        let rate = SampleRate::Hz48000;
        let mut encoder =
            multistream::Encoder::surround(rate, 6, family, Application::Audio).unwrap();
        encoder.set_bitrate(Bitrate::try_from(bitrate).unwrap());
        for frame in 1..=8 {
            let pcm: Vec<i16> = (0..6 * samples)
                .map(|i| (i * frame % 997 * 20) as i16)
                .collect();
            let mut packet = vec![0; 20_000];
            let len = encoder.encode(&pcm, &mut packet).unwrap();
            packet.truncate(len);

            let mut repacketizer = Repacketizer::new();
            let streams: Vec<Vec<u8>> = split_multistream(&packet, 4)
                .unwrap()
                .map(|stream| {
                    repacketizer.clear();
                    repacketizer.push_packet(&stream).unwrap();
                    let mut single = vec![0; len];
                    let frames = 0..repacketizer.frame_count();
                    let len = repacketizer.emit(frames, &mut single).unwrap();
                    single.truncate(len);
                    single
                })
                .collect();
            assert_eq!(parity::join_streams(&streams).as_ref(), Ok(&packet));
        }
    }
}
