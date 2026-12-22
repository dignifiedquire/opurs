//! Frame-by-frame encoder comparison between Rust and C.
//!
//! Run with: cargo test --release -p opurs-tools --test encoder_comparison -- --nocapture

#![allow(non_snake_case)]
#![allow(unsafe_code, reason = "calls the C reference library")]

extern crate opurs;

mod test_common;

use libopus_sys::{
    OPUS_APPLICATION_AUDIO, OPUS_SET_BITRATE_REQUEST, OPUS_SET_COMPLEXITY_REQUEST, opus_encode,
    opus_encoder_create, opus_encoder_ctl, opus_encoder_destroy,
};
use opurs::{Application, Channels, Complexity, SampleRate};
use rand_core::Rng;
use test_common::TestRng;

#[test]
fn compare_encoder_frame_by_frame() {
    let sample_rate: i32 = 48000;
    let channels: i32 = 2;
    let frame_size: i32 = 960; // 20ms at 48kHz
    let bitrate: i32 = 64000;
    let complexity: u8 = 10;
    let num_frames = 500;

    // Create Rust encoder
    let mut rust_enc = opurs::Encoder::new(
        SampleRate::try_from(sample_rate).unwrap(),
        Channels::try_from(channels).unwrap(),
        Application::Audio,
    )
    .expect("Rust encoder create failed");
    rust_enc.set_bitrate(opurs::Bitrate::try_from(bitrate).unwrap());
    rust_enc.set_complexity(Complexity::try_from(complexity).unwrap());

    // Create C encoder
    let mut c_error: i32 = 0;
    let c_enc =
        // SAFETY: C validates every argument, and it writes its status into the live local
        // `c_error`.
        unsafe { opus_encoder_create(sample_rate, channels, OPUS_APPLICATION_AUDIO, &mut c_error) };
    assert!(!c_enc.is_null(), "C encoder create failed: {c_error}");
    // SAFETY: `c_enc` is a live C encoder, and each of these requests reads exactly one
    // `opus_int32`.
    unsafe {
        opus_encoder_ctl(c_enc, OPUS_SET_BITRATE_REQUEST, bitrate);
        opus_encoder_ctl(c_enc, OPUS_SET_COMPLEXITY_REQUEST, i32::from(complexity));
    }

    let mut rng = TestRng::from_iseed(12345);
    let pcm_samples = frame_size as usize * channels as usize;
    let mut pcm = vec![0i16; pcm_samples];
    let mut rust_out = vec![0u8; 4000];
    let mut c_out = vec![0u8; 4000];

    let mut first_diff_frame = None;

    for frame in 0..num_frames {
        // Generate deterministic audio
        for s in pcm.iter_mut() {
            *s = (rng.next_u32() >> 16) as i16;
        }

        // Encode with Rust
        let rust_len = rust_enc.encode(&pcm, &mut rust_out).unwrap();

        // Encode with C
        // SAFETY: `c_enc` is a live C encoder, `pcm` holds the `frame_size` samples per channel C
        // reads, and `c_out` is writable for its whole length.
        let c_len = unsafe {
            opus_encode(
                c_enc,
                pcm.as_ptr(),
                frame_size,
                c_out.as_mut_ptr(),
                c_out.len() as i32,
            ) as usize
        };

        if (rust_len != c_len || rust_out[..rust_len] != c_out[..c_len])
            && first_diff_frame.is_none()
        {
            first_diff_frame = Some(frame);
            eprintln!("Frame {frame}: DIFFER (rust_len={rust_len}, c_len={c_len})");
            if rust_len == c_len {
                let first_byte = (0..rust_len).find(|&i| rust_out[i] != c_out[i]).unwrap();
                eprintln!(
                    "  First diff at byte {first_byte}/{rust_len}: rust={:#04x} c={:#04x}",
                    rust_out[first_byte], c_out[first_byte]
                );
            }
            // Continue to count total diffs
        }
    }

    // SAFETY: `c_enc` is a live C encoder, and nothing uses it after this call.
    unsafe {
        opus_encoder_destroy(c_enc);
    }

    match first_diff_frame {
        Some(frame) => {
            panic!("First encoder divergence at frame {frame} of {num_frames}");
        }
        None => {
            eprintln!("All {num_frames} frames match!");
        }
    }
}

#[test]
fn compare_encoder_low_bitrate() {
    // Test at 10kbps (SILK mode) — should match
    let sample_rate: i32 = 48000;
    let channels: i32 = 1;
    let frame_size: i32 = 960;
    let bitrate: i32 = 10000;
    let complexity: u8 = 10;
    let num_frames = 200;

    let mut rust_enc = opurs::Encoder::new(
        SampleRate::try_from(sample_rate).unwrap(),
        Channels::try_from(channels).unwrap(),
        Application::Audio,
    )
    .expect("Rust encoder create failed");
    rust_enc.set_bitrate(opurs::Bitrate::try_from(bitrate).unwrap());
    rust_enc.set_complexity(Complexity::try_from(complexity).unwrap());

    let mut c_error: i32 = 0;
    let c_enc =
        // SAFETY: C validates every argument, and it writes its status into the live local
        // `c_error`.
        unsafe { opus_encoder_create(sample_rate, channels, OPUS_APPLICATION_AUDIO, &mut c_error) };
    assert!(!c_enc.is_null());
    // SAFETY: `c_enc` is a live C encoder, and each of these requests reads exactly one
    // `opus_int32`.
    unsafe {
        opus_encoder_ctl(c_enc, OPUS_SET_BITRATE_REQUEST, bitrate);
        opus_encoder_ctl(c_enc, OPUS_SET_COMPLEXITY_REQUEST, i32::from(complexity));
    }

    let mut rng = TestRng::from_iseed(12345);
    let pcm_samples = frame_size as usize * channels as usize;
    let mut pcm = vec![0i16; pcm_samples];
    let mut rust_out = vec![0u8; 4000];
    let mut c_out = vec![0u8; 4000];
    let mut first_diff = None;

    for frame in 0..num_frames {
        for s in pcm.iter_mut() {
            *s = (rng.next_u32() >> 16) as i16;
        }

        let rust_len = rust_enc.encode(&pcm, &mut rust_out).unwrap();
        // SAFETY: `c_enc` is a live C encoder, `pcm` holds the `frame_size` samples per channel C
        // reads, and `c_out` is writable for its whole length.
        let c_len = unsafe {
            opus_encode(
                c_enc,
                pcm.as_ptr(),
                frame_size,
                c_out.as_mut_ptr(),
                c_out.len() as i32,
            ) as usize
        };

        if (rust_len != c_len || rust_out[..rust_len] != c_out[..c_len]) && first_diff.is_none() {
            first_diff = Some(frame);
        }
    }

    // SAFETY: `c_enc` is a live C encoder, and nothing uses it after this call.
    unsafe {
        opus_encoder_destroy(c_enc);
    }
    if let Some(frame) = first_diff {
        panic!("Low bitrate (10kbps mono): first encoder divergence at frame {frame}");
    }
}
