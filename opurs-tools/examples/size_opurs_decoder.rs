//! A minimal program decoding one packet with opurs, for measuring binary size.

use opurs::{Channels, OpusDecoder, SampleRate};

fn main() {
    let packet: Vec<u8> = std::env::args().flat_map(String::into_bytes).collect();
    let mut decoder =
        OpusDecoder::new(SampleRate::Hz48000, Channels::Stereo).expect("decoder creation failed");
    let mut out = vec![0i16; 960 * 2];
    println!("{:?}", decoder.decode(&packet, &mut out, 960, false));
}
