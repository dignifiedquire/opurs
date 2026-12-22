//! A minimal program decoding one packet with opurs, for measuring binary size.

use std::env;

use opurs::{Channels, Decoder, Input, SampleRate};

fn main() {
    let packet: Vec<u8> = env::args().flat_map(String::into_bytes).collect();
    let mut decoder =
        Decoder::new(SampleRate::Hz48000, Channels::Stereo).expect("decoder creation failed");
    let mut out = vec![0i16; 960 * 2];
    println!("{:?}", decoder.decode(Input::Packet(&packet), &mut out));
}
