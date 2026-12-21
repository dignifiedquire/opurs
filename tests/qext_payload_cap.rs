#![cfg(feature = "qext")]

use opurs::{
    Application, Bandwidth, Channels, Mode, OpusCustomDecoder, OpusDecoder, OpusEncoder,
    SampleRate, arch::opus_select_arch,
};

const FRAME_SIZE: usize = 960;
const OVERFLOWING_PAYLOAD_LEN: usize = 1 << 25;

fn setup_celt_frame() -> Vec<u8> {
    let mut enc = OpusEncoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)
        .expect("valid encoder");
    enc.set_force_mode(Some(Mode::CeltOnly));
    enc.set_bandwidth(Some(Bandwidth::Fullband));
    let pcm: Vec<i16> = (0..FRAME_SIZE)
        .map(|i| ((i as f32 * 0.05).sin() * 8000.0) as i16)
        .collect();
    let mut frame = vec![0u8; 1275];
    let len = enc.encode(&pcm, &mut frame).expect("encodes");
    frame.truncate(len);
    assert_eq!(frame[0] & 0x03, 0);
    frame
}

fn setup_packet_with_qext_payload(frame: &[u8], payload_len: usize) -> Vec<u8> {
    let padding = payload_len + 1;
    let mut packet = vec![frame[0] | 0x03, 0x41];
    packet.extend(std::iter::repeat_n(255u8, padding / 254));
    packet.push((padding % 254) as u8);
    packet.extend_from_slice(&frame[1..]);
    packet.push(124 << 1);
    packet.resize(packet.len() + payload_len, 0);
    packet
}

#[test]
fn opus_decoder_ignores_a_qext_payload_whose_bit_budget_overflows() {
    let frame = setup_celt_frame();
    let packet = setup_packet_with_qext_payload(&frame, OVERFLOWING_PAYLOAD_LEN);
    let decode = |data: &[u8]| {
        let mut dec = OpusDecoder::new(SampleRate::Hz48000, Channels::Mono).expect("valid decoder");
        let mut pcm = vec![0i16; FRAME_SIZE];
        dec.decode(data, &mut pcm, FRAME_SIZE as i32, false)
            .expect("decodes");
        pcm
    };
    assert_eq!(decode(&packet), decode(&frame));
}

#[test]
fn custom_decoder_ignores_an_in_band_qext_payload_whose_bit_budget_overflows() {
    let frame = setup_celt_frame();
    let packet = setup_packet_with_qext_payload(&frame, OVERFLOWING_PAYLOAD_LEN);
    let decode = |data: &[u8]| {
        let mut dec = OpusCustomDecoder::new(48000, 1, opus_select_arch()).expect("valid decoder");
        let mut pcm = vec![0i16; FRAME_SIZE];
        dec.decode(data, &mut pcm, FRAME_SIZE as i32)
            .expect("decodes");
        pcm
    };
    assert_eq!(decode(&packet), decode(&frame));
}
