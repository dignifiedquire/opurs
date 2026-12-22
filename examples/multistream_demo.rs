//! Minimal multistream encode/decode demo.

use opurs::{
    Application, Input, SampleRate,
    multistream::{Decoder, Encoder, Layout},
};

fn main() {
    let frame_size = 960;
    // 3 channels encoded as 2 streams: one coupled stereo + one mono.
    let layout = Layout::new(2, 1, &[0, 1, 2]).expect("create multistream layout");
    let channels = layout.channels();

    let mut enc = Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("create multistream encoder");
    let mut dec = Decoder::new(SampleRate::Hz48000, &layout).expect("create multistream decoder");

    let mut pcm = vec![0i16; frame_size * channels];
    for i in 0..frame_size {
        pcm[i * channels] = (i as i16).wrapping_mul(13);
        pcm[i * channels + 1] = (i as i16).wrapping_mul(-17);
        pcm[i * channels + 2] = (i as i16).wrapping_mul(7);
    }

    let mut packet = vec![0u8; 4000];
    let packet_len = enc.encode(&pcm, &mut packet).expect("encode failed");
    assert!(packet_len > 0, "encode returned zero");

    let mut decoded = vec![0i16; frame_size * channels];
    let decoded_samples = dec
        .decode(Input::Packet(&packet[..packet_len]), &mut decoded)
        .unwrap();
    assert_eq!(decoded_samples, frame_size);

    println!(
        "encoded {} bytes, decoded {} samples/channel",
        packet_len, decoded_samples
    );
}
