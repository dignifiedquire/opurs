//! A minimal program encoding and decoding one frame with libopus, for measuring binary size.

#![allow(unsafe_code, reason = "calls the C reference library")]

use std::env;

use libopus_sys as c;

fn main() {
    let level = env::args().count() as i16;
    let pcm = vec![level; 960 * 2];
    let mut packet = [0u8; 1500];
    let mut out = vec![0i16; 960 * 2];
    let mut error = 0;
    // SAFETY: the arguments are valid creation parameters and `error` is a writable int.
    let encoder =
        unsafe { c::opus_encoder_create(48000, 2, c::OPUS_APPLICATION_AUDIO, &raw mut error) };
    assert!(!encoder.is_null(), "encoder creation failed");
    // SAFETY: `encoder` is a live encoder, `pcm` holds 960 stereo samples, and `packet` has 1500
    // writable bytes.
    let len = unsafe { c::opus_encode(encoder, pcm.as_ptr(), 960, packet.as_mut_ptr(), 1500) };
    // SAFETY: the arguments are valid creation parameters and `error` is a writable int.
    let decoder = unsafe { c::opus_decoder_create(48000, 2, &raw mut error) };
    assert!(!decoder.is_null(), "decoder creation failed");
    // SAFETY: `decoder` is a live decoder, `packet` holds `len` readable bytes when `len` is
    // positive, and `out` has room for 960 stereo samples.
    let samples = unsafe {
        c::opus_decode(
            decoder,
            packet.as_ptr(),
            len.max(0),
            out.as_mut_ptr(),
            960,
            0,
        )
    };
    // SAFETY: both states came from their create functions and are not used again.
    unsafe {
        c::opus_encoder_destroy(encoder);
        c::opus_decoder_destroy(decoder);
    }
    println!("{len} {samples}");
}
