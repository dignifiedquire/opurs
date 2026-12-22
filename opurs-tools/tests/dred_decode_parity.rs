//! DRED decode parity checks against upstream C.

#![cfg(feature = "dnn")]
#![allow(unsafe_code, reason = "calls the C reference library")]

use std::ptr;

use opurs::{Application, Channels, Decoder, Encoder, Input, SampleRate};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn dred_decode_float_stage0_matches_c_null_dred_path() {
    let mut enc = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)
        .expect("rust encoder");
    let input: Vec<i16> = (0..960)
        .map(|i| (((i * 73 + 19) % 32768) as i16).wrapping_sub(16384))
        .collect();
    let mut packet = [0u8; 1500];
    let packet_len = enc.encode(&input, &mut packet).expect("encode failed");
    assert!(packet_len > 0, "encode returned zero");

    let mut rust_dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("rust decoder");

    let mut c_err = 0i32;
    // SAFETY: C validates every argument, and it writes its status into the live local `c_err`.
    let c_dec = unsafe { libopus_sys::opus_decoder_create(48_000, 1, &mut c_err) };
    assert!(!c_dec.is_null(), "c decoder create failed: {c_err}");

    let mut rust_ref = vec![0.0f32; 960];
    let mut c_ref = vec![0.0f32; 960];
    let rust_ref_ret = rust_dec
        .decode_float(Input::Packet(&packet[..packet_len]), &mut rust_ref)
        .unwrap();
    // SAFETY: `c_dec` is a live C decoder, `packet` holds `packet_len` bytes, and `c_ref` has room
    // for `960` samples per channel.
    let c_ref_ret = unsafe {
        libopus_sys::opus_decode_float(
            c_dec,
            packet.as_ptr(),
            packet_len as i32,
            c_ref.as_mut_ptr(),
            960,
            0,
        )
    };
    assert_eq!(
        rust_ref_ret as i32, c_ref_ret,
        "reference decode return mismatch"
    );

    let dred = opurs::dred::Dred::new();
    let mut rust_out = vec![0.0f32; 960];
    let mut c_out = vec![0.0f32; 960];
    let rust_ret = rust_dec.decode_dred_float(&dred, 0, &mut rust_out);
    // SAFETY: `c_dec` is a live C decoder, C accepts a null DRED state, and `c_out` has room for
    // `960` samples per channel.
    let c_ret = unsafe {
        libopus_sys::opus_decoder_dred_decode_float(c_dec, ptr::null(), 0, c_out.as_mut_ptr(), 960)
    };
    // The method returns a Result and C an i32, so the raw values are compared.
    let rust_ret_raw = match rust_ret {
        Ok(n) => n as i32,
        Err(e) => i32::from(e),
    };
    assert_eq!(rust_ret_raw, c_ret, "dred decode return mismatch");

    let max_diff = max_abs_diff(&rust_out, &c_out);
    assert!(
        max_diff <= 1e-6,
        "dred decode output mismatch: max_abs_diff={max_diff}"
    );

    // SAFETY: `c_dec` is a live C decoder, and nothing uses it after this call.
    unsafe { libopus_sys::opus_decoder_destroy(c_dec) };
}
