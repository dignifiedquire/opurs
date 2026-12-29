//! Opus Custom API parity checks for 24-bit paths.

// In the other configurations, `libopus-sys` builds C without the custom API.
#![cfg(any(not(target_arch = "aarch64"), not(feature = "simd"), feature = "qext"))]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use libopus_sys::{
    OPUS_OK, opus_custom_decode24, opus_custom_decoder_create, opus_custom_decoder_ctl,
    opus_custom_decoder_destroy, opus_custom_encode24, opus_custom_encoder_create,
    opus_custom_encoder_ctl, opus_custom_encoder_destroy, opus_custom_mode_create,
    opus_custom_mode_destroy,
};
use opurs::{
    Channels, Input, SampleRate,
    custom::{self, Header},
};
use rand_core::Rng;
use test_common::TestRng;

fn test_guard() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn deterministic_pcm24(frame_size: i32, channels: usize) -> Vec<i32> {
    let mut out = vec![0i32; frame_size as usize * channels];
    let mut rng = TestRng::from_iseed(0x1234_5678);
    for sample in &mut out {
        let v = ((rng.next_u32() >> 8) & 0x00FF_FFFF) as i32;
        *sample = v - 0x0080_0000;
    }
    out
}

const CELT_SET_SIGNALLING_REQUEST: i32 = 10016;

#[test]
fn custom_encode24_matches_upstream_c() {
    let _guard = test_guard();
    let frame_size = 960;
    let channels = 2;
    let pcm = deterministic_pcm24(frame_size, channels as usize);
    let rust_channels = Channels::try_from(channels).expect("valid channel count");

    let mut rust_enc = custom::Encoder::new(SampleRate::Hz48000, rust_channels)
        .unwrap_or_else(|err| panic!("rust custom encoder init failed: {err}"));
    rust_enc.set_header(Header::Disabled);

    let mut err = OPUS_OK;
    // SAFETY: C only compares the arguments with its static modes, and it writes its status into
    // the live local `err`.
    let mode = unsafe { opus_custom_mode_create(48000, frame_size, &raw mut err) };
    assert!(!mode.is_null(), "C mode create failed");
    assert_eq!(err, OPUS_OK, "C mode create error");

    // SAFETY: `mode` is a live C mode, C validates `channels`, and it writes its status into the
    // live local `err`.
    let c_enc = unsafe { opus_custom_encoder_create(mode, channels, &raw mut err) };
    assert!(!c_enc.is_null(), "C encoder create failed");
    assert_eq!(err, OPUS_OK, "C encoder create error");
    assert_eq!(
        // SAFETY: `c_enc` is a live C custom encoder, and this request reads exactly one
        // `opus_int32`.
        unsafe { opus_custom_encoder_ctl(c_enc, CELT_SET_SIGNALLING_REQUEST, 0) },
        OPUS_OK,
        "C encoder signalling ctl failed"
    );

    let mut rust_packet = vec![0u8; 4000];
    let mut c_packet = vec![0u8; 4000];

    let rust_len = rust_enc
        .encode24(&pcm, &mut rust_packet)
        .expect("custom encode24 failed");
    // SAFETY: `c_enc` is a live C custom encoder, `pcm` holds the `frame_size` samples per channel
    // C reads, and `c_packet` is writable for its whole length.
    let c_len = unsafe {
        opus_custom_encode24(
            c_enc,
            pcm.as_ptr(),
            frame_size,
            c_packet.as_mut_ptr(),
            c_packet.len() as i32,
        )
    };

    assert_eq!(rust_len as i32, c_len, "custom encode24 length mismatch");
    assert!(rust_len > 0, "custom encode24 failed");
    assert_eq!(
        &rust_packet[..rust_len],
        &c_packet[..c_len as usize],
        "custom encode24 payload mismatch"
    );

    // SAFETY: `c_enc` and `mode` are live and are not used again.
    unsafe {
        opus_custom_encoder_destroy(c_enc);
        opus_custom_mode_destroy(mode);
    }
}

#[test]
fn custom_decode24_matches_upstream_c() {
    let _guard = test_guard();
    let frame_size = 960;
    let channels = 2;
    let pcm = deterministic_pcm24(frame_size, channels as usize);
    let rust_channels = Channels::try_from(channels).expect("valid channel count");

    let mut rust_dec = custom::Decoder::new(SampleRate::Hz48000, rust_channels)
        .unwrap_or_else(|err| panic!("rust custom decoder init failed: {err}"));
    rust_dec.set_header(Header::Disabled);

    let mut err = OPUS_OK;
    // SAFETY: C only compares the arguments with its static modes, and it writes its status into
    // the live local `err`.
    let mode = unsafe { opus_custom_mode_create(48000, frame_size, &raw mut err) };
    assert!(!mode.is_null(), "C mode create failed");
    assert_eq!(err, OPUS_OK, "C mode create error");

    // SAFETY: `mode` is a live C mode, C validates `channels`, and it writes its status into the
    // live local `err`.
    let c_enc = unsafe { opus_custom_encoder_create(mode, channels, &raw mut err) };
    assert!(!c_enc.is_null(), "C encoder create failed");
    assert_eq!(err, OPUS_OK, "C encoder create error");
    assert_eq!(
        // SAFETY: `c_enc` is a live C custom encoder, and this request reads exactly one
        // `opus_int32`.
        unsafe { opus_custom_encoder_ctl(c_enc, CELT_SET_SIGNALLING_REQUEST, 0) },
        OPUS_OK,
        "C encoder signalling ctl failed"
    );

    // SAFETY: `mode` is a live C mode, C validates `channels`, and it writes its status into the
    // live local `err`.
    let c_dec = unsafe { opus_custom_decoder_create(mode, channels, &raw mut err) };
    assert!(!c_dec.is_null(), "C decoder create failed");
    assert_eq!(err, OPUS_OK, "C decoder create error");
    assert_eq!(
        // SAFETY: `c_dec` is a live C custom decoder, and this request reads exactly one
        // `opus_int32`.
        unsafe { opus_custom_decoder_ctl(c_dec, CELT_SET_SIGNALLING_REQUEST, 0) },
        OPUS_OK,
        "C decoder signalling ctl failed"
    );

    let mut packet = vec![0u8; 4000];
    // SAFETY: `c_enc` is a live C custom encoder, `pcm` holds the `frame_size` samples per channel
    // C reads, and `packet` is writable for its whole length.
    let packet_len = unsafe {
        opus_custom_encode24(
            c_enc,
            pcm.as_ptr(),
            frame_size,
            packet.as_mut_ptr(),
            packet.len() as i32,
        )
    };
    assert!(packet_len > 0, "C custom encode24 failed: {packet_len}");

    let mut rust_out = vec![0i32; frame_size as usize * channels as usize];
    let mut c_out = vec![0i32; frame_size as usize * channels as usize];

    let rust_ret = rust_dec
        .decode24(Input::Packet(&packet[..packet_len as usize]), &mut rust_out)
        .expect("custom decode24 failed");
    // SAFETY: `c_dec` is a live C custom decoder, `packet` holds `packet_len` bytes, and `c_out`
    // has room for `frame_size` samples per channel.
    let c_ret = unsafe {
        opus_custom_decode24(
            c_dec,
            packet.as_ptr(),
            packet_len,
            c_out.as_mut_ptr(),
            frame_size,
        )
    };

    assert_eq!(
        rust_ret as i32, c_ret,
        "custom decode24 sample-count mismatch"
    );
    assert!(rust_ret > 0, "custom decode24 failed");
    assert_eq!(
        &rust_out[..rust_ret * channels as usize],
        &c_out[..c_ret as usize * channels as usize],
        "custom decode24 PCM mismatch"
    );

    // SAFETY: `c_dec`, `c_enc` and `mode` are live and are not used again.
    unsafe {
        opus_custom_decoder_destroy(c_dec);
        opus_custom_encoder_destroy(c_enc);
        opus_custom_mode_destroy(mode);
    }
}
