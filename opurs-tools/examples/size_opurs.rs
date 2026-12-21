//! A minimal program encoding and decoding one frame with opurs, for measuring binary size.

use opurs::{Application, Channels, OpusDecoder, OpusEncoder, SampleRate};

fn main() {
    let level = std::env::args().count() as i16;
    let pcm = vec![level; 960 * 2];
    let mut packet = [0u8; 1500];
    let mut encoder = OpusEncoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)
        .expect("encoder creation failed");
    let len = encoder.encode(&pcm, &mut packet).expect("encode failed");
    let mut decoder =
        OpusDecoder::new(SampleRate::Hz48000, Channels::Stereo).expect("decoder creation failed");
    let mut out = vec![0i16; 960 * 2];
    let samples = decoder
        .decode(&packet[..len], &mut out, 960, false)
        .expect("decode failed");
    println!("{len} {samples}");
}
