//! A minimal program decoding one packet with libopus, for measuring binary size.

#![allow(unsafe_code, reason = "calls the C reference library")]

use std::env;

use libopus_sys as c;

fn main() {
    let packet: Vec<u8> = env::args().flat_map(String::into_bytes).collect();
    let mut out = vec![0i16; 960 * 2];
    let mut error = 0;
    // SAFETY: the arguments are valid creation parameters and `error` is a writable int.
    let decoder = unsafe { c::opus_decoder_create(48000, 2, &raw mut error) };
    assert!(!decoder.is_null(), "decoder creation failed");
    // SAFETY: `decoder` is a live decoder, `packet` is readable for its length, and `out` has room
    // for 960 stereo samples.
    let samples = unsafe {
        c::opus_decode(
            decoder,
            packet.as_ptr(),
            packet.len() as i32,
            out.as_mut_ptr(),
            960,
            0,
        )
    };
    // SAFETY: `decoder` came from `opus_decoder_create` and is not used again.
    unsafe { c::opus_decoder_destroy(decoder) };
    println!("{samples}");
}
