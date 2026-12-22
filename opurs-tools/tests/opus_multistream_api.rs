//! Multistream API parity and smoke tests.

#![allow(unsafe_code, reason = "calls the C reference library")]

use std::sync::{Mutex, MutexGuard, OnceLock};

use libopus_sys::{
    OPUS_APPLICATION_AUDIO, OPUS_APPLICATION_VOIP, OPUS_AUTO, OPUS_BAD_ARG,
    OPUS_GET_APPLICATION_REQUEST, OPUS_GET_BANDWIDTH_REQUEST, OPUS_GET_COMPLEXITY_REQUEST,
    OPUS_GET_DTX_REQUEST, OPUS_GET_FORCE_CHANNELS_REQUEST, OPUS_GET_GAIN_REQUEST,
    OPUS_GET_INBAND_FEC_REQUEST, OPUS_GET_LAST_PACKET_DURATION_REQUEST, OPUS_GET_LSB_DEPTH_REQUEST,
    OPUS_GET_PACKET_LOSS_PERC_REQUEST, OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
    OPUS_GET_PREDICTION_DISABLED_REQUEST, OPUS_GET_SAMPLE_RATE_REQUEST, OPUS_GET_SIGNAL_REQUEST,
    OPUS_GET_VBR_CONSTRAINT_REQUEST, OPUS_GET_VBR_REQUEST,
    OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST, OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST,
    OPUS_OK, OPUS_SET_APPLICATION_REQUEST, OPUS_SET_COMPLEXITY_REQUEST, OPUS_SET_DTX_REQUEST,
    OPUS_SET_FORCE_CHANNELS_REQUEST, OPUS_SET_GAIN_REQUEST, OPUS_SET_INBAND_FEC_REQUEST,
    OPUS_SET_LSB_DEPTH_REQUEST, OPUS_SET_PACKET_LOSS_PERC_REQUEST,
    OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, OPUS_SET_PREDICTION_DISABLED_REQUEST,
    OPUS_SET_SIGNAL_REQUEST, OPUS_SET_VBR_CONSTRAINT_REQUEST, OPUS_SET_VBR_REQUEST,
    OPUS_SIGNAL_VOICE, OPUS_UNIMPLEMENTED, opus_multistream_decode, opus_multistream_decode_float,
    opus_multistream_decode24, opus_multistream_decoder_create, opus_multistream_decoder_destroy,
    opus_multistream_encode, opus_multistream_encode_float, opus_multistream_encode24,
    opus_multistream_encoder_create, opus_multistream_encoder_destroy,
    opus_multistream_surround_encoder_create,
};
use opurs::{
    Application, Bitrate, Channels, Complexity, Dtx, Error, InbandFec, Input, LsbDepth, PacketLoss,
    PhaseInversion, Prediction, RateControl, SampleRate, Signal, multistream,
};

/// Convert a Result<usize, Error> to i32, matching the C API convention.
fn res_to_i32(r: Result<usize, Error>) -> i32 {
    match r {
        Ok(v) => v as i32,
        Err(e) => i32::from(e),
    }
}

fn layout_from_c(
    streams: i32,
    coupled_streams: i32,
    mapping: &[u8],
) -> Result<multistream::Layout, Error> {
    let streams = u8::try_from(streams).map_err(|_| Error::BadArg)?;
    let coupled_streams = u8::try_from(coupled_streams).map_err(|_| Error::BadArg)?;
    multistream::Layout::new(streams, coupled_streams, mapping)
}

fn surround_encoder_from_c(
    channels: i32,
    mapping_family: i32,
) -> Result<multistream::Encoder, Error> {
    // C rejects the channel count before it looks at the mapping family.
    if !(1..=255).contains(&channels) {
        return Err(Error::BadArg);
    }
    let family =
        multistream::MappingFamily::try_from(mapping_family).map_err(|_| Error::Unimplemented)?;
    multistream::Encoder::surround(
        SampleRate::Hz48000,
        channels as u8,
        family,
        Application::Audio,
    )
}

fn test_guard() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[test]
fn multistream_encoder_constructor_parity_with_c() {
    let _guard = test_guard();
    struct Case {
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &'static [u8],
        app: Application,
        app_raw: i32,
    }
    let cases = [
        Case {
            channels: 2,
            streams: 1,
            coupled_streams: 1,
            mapping: &[0, 1],
            app: Application::Audio,
            app_raw: OPUS_APPLICATION_AUDIO,
        },
        Case {
            channels: 2,
            streams: 2,
            coupled_streams: 0,
            mapping: &[0, 1],
            app: Application::Voip,
            app_raw: OPUS_APPLICATION_VOIP,
        },
        Case {
            channels: 2,
            streams: 1,
            coupled_streams: 2,
            mapping: &[0, 1],
            app: Application::Audio,
            app_raw: OPUS_APPLICATION_AUDIO,
        },
        Case {
            channels: 2,
            streams: 0,
            coupled_streams: 0,
            mapping: &[0, 1],
            app: Application::Audio,
            app_raw: OPUS_APPLICATION_AUDIO,
        },
        Case {
            channels: 2,
            streams: 1,
            coupled_streams: 1,
            mapping: &[0, 2],
            app: Application::Audio,
            app_raw: OPUS_APPLICATION_AUDIO,
        },
        // Encoder-specific invalid shape: streams + coupled_streams > channels.
        Case {
            channels: 2,
            streams: 2,
            coupled_streams: 1,
            mapping: &[0, 1],
            app: Application::Audio,
            app_raw: OPUS_APPLICATION_AUDIO,
        },
    ];

    for case in cases {
        let rust = layout_from_c(case.streams, case.coupled_streams, case.mapping)
            .and_then(|layout| multistream::Encoder::new(SampleRate::Hz48000, &layout, case.app));
        let mut c_error = 0i32;
        // SAFETY: C validates the counts before it reads the entries of `case.mapping`, one per
        // channel, and it writes its status into the live local `c_error`.
        let c_ptr = unsafe {
            opus_multistream_encoder_create(
                48000,
                case.channels,
                case.streams,
                case.coupled_streams,
                case.mapping.as_ptr(),
                case.app_raw,
                &mut c_error,
            )
        };
        let c_ok = !c_ptr.is_null();
        if !c_ptr.is_null() {
            // SAFETY: `c_ptr` is a live C multistream encoder, and nothing uses it after this call.
            unsafe { opus_multistream_encoder_destroy(c_ptr) };
        }
        assert_eq!(
            rust.is_ok(),
            c_ok,
            "encoder create mismatch for channels={}, streams={}, coupled={}, mapping={:?}",
            case.channels,
            case.streams,
            case.coupled_streams,
            case.mapping
        );
        if let Err(err) = rust {
            assert_eq!(err, opurs::Error::BadArg);
            assert_eq!(c_error, OPUS_BAD_ARG);
        }
    }
}

#[test]
fn multistream_decoder_constructor_parity_with_c() {
    let _guard = test_guard();
    struct Case {
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &'static [u8],
    }
    let cases = [
        Case {
            channels: 2,
            streams: 1,
            coupled_streams: 1,
            mapping: &[0, 1],
        },
        Case {
            channels: 2,
            streams: 2,
            coupled_streams: 1,
            mapping: &[0, 1],
        },
        Case {
            channels: 2,
            streams: 1,
            coupled_streams: 2,
            mapping: &[0, 1],
        },
        Case {
            channels: 2,
            streams: 0,
            coupled_streams: 0,
            mapping: &[0, 1],
        },
        Case {
            channels: 2,
            streams: 1,
            coupled_streams: 1,
            mapping: &[0, 2],
        },
    ];

    for case in cases {
        let rust = layout_from_c(case.streams, case.coupled_streams, case.mapping)
            .and_then(|layout| multistream::Decoder::new(SampleRate::Hz48000, &layout));
        let mut c_error = 0i32;
        // SAFETY: C validates the counts before it reads the entries of `case.mapping`, one per
        // channel, and it writes its status into the live local `c_error`.
        let c_ptr = unsafe {
            opus_multistream_decoder_create(
                48000,
                case.channels,
                case.streams,
                case.coupled_streams,
                case.mapping.as_ptr(),
                &mut c_error,
            )
        };
        let c_ok = !c_ptr.is_null();
        if !c_ptr.is_null() {
            // SAFETY: `c_ptr` is a live C multistream decoder, and nothing uses it after this call.
            unsafe { opus_multistream_decoder_destroy(c_ptr) };
        }
        assert_eq!(
            rust.is_ok(),
            c_ok,
            "decoder create mismatch for channels={}, streams={}, coupled={}, mapping={:?}",
            case.channels,
            case.streams,
            case.coupled_streams,
            case.mapping
        );
        if let Err(err) = rust {
            assert_eq!(err, opurs::Error::BadArg);
            assert_eq!(c_error, OPUS_BAD_ARG);
        }
    }
}

#[test]
fn multistream_roundtrip_two_mono_streams() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut ms_enc =
        multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio).unwrap();
    let mut ms_dec = multistream::Decoder::new(SampleRate::Hz48000, &layout).unwrap();

    let frame_size = 960usize;
    let mut pcm = vec![0i16; frame_size * 2];
    for i in 0..frame_size {
        pcm[i * 2] = (i as i16).wrapping_mul(31);
        pcm[i * 2 + 1] = (i as i16).wrapping_mul(-17);
    }

    let mut packet = vec![0u8; 4000];
    let packet_len = ms_enc.encode(&pcm, &mut packet).expect("encode failed");
    assert!(packet_len > 0, "encode returned zero");

    let mut out = vec![0i16; frame_size * 2];
    let decoded = ms_dec
        .decode(Input::Packet(&packet[..packet_len]), &mut out)
        .unwrap();
    assert_eq!(decoded, frame_size);
    assert!(
        out.iter().any(|&x| x != 0),
        "decoded output should not be all zeros"
    );
}

#[test]
fn multistream_float_roundtrip_two_mono_streams() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut ms_enc =
        multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio).unwrap();
    let mut ms_dec = multistream::Decoder::new(SampleRate::Hz48000, &layout).unwrap();

    let frame_size = 960usize;
    let mut pcm = vec![0f32; frame_size * 2];
    for i in 0..frame_size {
        let t = i as f32 / frame_size as f32;
        pcm[i * 2] = (t * core::f32::consts::TAU).sin() * 0.4;
        pcm[i * 2 + 1] = (t * core::f32::consts::PI * 3.0).sin() * 0.2;
    }

    let mut packet = vec![0u8; 4000];
    let packet_len = ms_enc
        .encode_float(&pcm, &mut packet)
        .expect("encode_float failed");
    assert!(packet_len > 0, "encode_float returned zero");

    let mut out = vec![0f32; frame_size * 2];
    let decoded = ms_dec
        .decode_float(Input::Packet(&packet[..packet_len]), &mut out)
        .unwrap();
    assert_eq!(decoded, frame_size);
    assert!(
        out.iter().any(|&x| x != 0.0),
        "decoded output should not be all zeros"
    );
}

#[test]
fn multistream_decoder_packet_loss_parity_with_c() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut rust_dec = multistream::Decoder::new(SampleRate::Hz48000, &layout).unwrap();
    let mut rust_out = vec![0i16; 960 * 2];
    let rust_ret = res_to_i32(rust_dec.decode(Input::Lost, &mut rust_out));

    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_ptr = unsafe {
        opus_multistream_decoder_create(48000, 2, 2, 0, [0u8, 1u8].as_ptr(), &mut c_error)
    };
    assert!(!c_ptr.is_null(), "C decoder create failed: {c_error}");
    let mut c_out = vec![0i16; 960 * 2];
    let c_ret =
        // SAFETY: `c_ptr` is a live C multistream decoder, a null packet of length 0 asks C for
        // concealment, and `c_out` has room for `960` samples per channel.
        unsafe { opus_multistream_decode(c_ptr, core::ptr::null(), 0, c_out.as_mut_ptr(), 960, 0) };
    // SAFETY: `c_ptr` is a live C multistream decoder, and nothing uses it after this call.
    unsafe { opus_multistream_decoder_destroy(c_ptr) };

    assert_eq!(rust_ret, c_ret, "PLC return mismatch");
}

#[test]
fn multistream_surround_create_parity_with_c() {
    let _guard = test_guard();
    let cases = [
        (1, 0),
        (2, 0),
        (3, 0),
        (3, 1),
        (8, 1),
        (9, 1),
        (4, 255),
        (6, 2),
        (5, 2),
    ];

    for (channels, mapping_family) in cases {
        let rust = surround_encoder_from_c(channels, mapping_family);

        let mut c_streams = -1i32;
        let mut c_coupled = -1i32;
        let mut c_mapping = vec![0u8; channels.max(0) as usize];
        let mut c_error = 0i32;
        // SAFETY: C validates `channels` before it writes that many entries of `c_mapping`, and the
        // other pointers are to live locals it writes.
        let c_ptr = unsafe {
            opus_multistream_surround_encoder_create(
                48000,
                channels,
                mapping_family,
                &mut c_streams as *mut _,
                &mut c_coupled as *mut _,
                c_mapping.as_mut_ptr(),
                OPUS_APPLICATION_AUDIO,
                &mut c_error as *mut _,
            )
        };
        let c_ok = !c_ptr.is_null();
        if !c_ptr.is_null() {
            // SAFETY: `c_ptr` is a live C multistream encoder, and nothing uses it after this call.
            unsafe { opus_multistream_encoder_destroy(c_ptr) };
        }

        assert_eq!(
            rust.is_ok(),
            c_ok,
            "surround create parity mismatch (channels={channels}, family={mapping_family})"
        );
        match rust {
            Ok(enc) => {
                let layout = enc.layout();
                assert_eq!(layout.streams() as i32, c_streams);
                assert_eq!(layout.coupled_streams() as i32, c_coupled);
                assert_eq!(layout.mapping(), &c_mapping[..channels as usize]);
            }
            Err(err) => assert_eq!(i32::from(err), c_error),
        }
    }
}

#[test]
fn multistream_surround_unimplemented_paths_match_upstream_c() {
    let _guard = test_guard();
    let cases = [(3, 0), (9, 1), (2, 42)];

    for (channels, mapping_family) in cases {
        let rust_create = surround_encoder_from_c(channels, mapping_family);
        let rust_create_err = match rust_create {
            Ok(_) => panic!(
                "unexpected rust create success (channels={channels}, family={mapping_family})"
            ),
            Err(err) => err,
        };
        assert_eq!(
            rust_create_err,
            opurs::Error::Unimplemented,
            "unexpected rust create error (channels={channels}, family={mapping_family})"
        );

        let mut c_streams = -1i32;
        let mut c_coupled = -1i32;
        let mut c_mapping = vec![0u8; channels as usize];
        let mut c_error = 0i32;
        // SAFETY: C validates `channels` before it writes that many entries of `c_mapping`, and the
        // other pointers are to live locals it writes.
        let c_ptr = unsafe {
            opus_multistream_surround_encoder_create(
                48_000,
                channels,
                mapping_family,
                &mut c_streams as *mut _,
                &mut c_coupled as *mut _,
                c_mapping.as_mut_ptr(),
                OPUS_APPLICATION_AUDIO,
                &mut c_error as *mut _,
            )
        };
        assert!(c_ptr.is_null(), "unexpected C create success");
        assert_eq!(
            c_error, OPUS_UNIMPLEMENTED,
            "unexpected C create error (channels={channels}, family={mapping_family})"
        );
    }
}

#[test]
fn multistream_decode_invalid_packet_parity_with_c() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut rust_dec = multistream::Decoder::new(SampleRate::Hz48000, &layout).unwrap();
    let mut rust_out = vec![0i16; 960 * 2];
    let bad_packet = [0xffu8];
    let rust_ret = res_to_i32(rust_dec.decode(Input::Packet(&bad_packet), &mut rust_out));

    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_ptr = unsafe {
        opus_multistream_decoder_create(48000, 2, 2, 0, [0u8, 1u8].as_ptr(), &mut c_error)
    };
    assert!(!c_ptr.is_null(), "C decoder create failed: {c_error}");
    let mut c_out = vec![0i16; 960 * 2];
    // SAFETY: `c_ptr` is a live C multistream decoder, `bad_packet` is readable for its whole
    // length, and `c_out` has room for `960` samples per channel.
    let c_ret = unsafe {
        opus_multistream_decode(
            c_ptr,
            bad_packet.as_ptr(),
            bad_packet.len() as i32,
            c_out.as_mut_ptr(),
            960,
            0,
        )
    };
    // SAFETY: `c_ptr` is a live C multistream decoder, and nothing uses it after this call.
    unsafe { opus_multistream_decoder_destroy(c_ptr) };

    assert_eq!(rust_ret, c_ret, "invalid-packet decode mismatch");
}

#[test]
fn multistream_wrapper_entrypoints_smoke() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut enc = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("encoder create");
    let mut dec = multistream::Decoder::new(SampleRate::Hz48000, &layout).expect("decoder create");

    let frame_size = 960usize;
    let mut pcm_i16 = vec![0i16; frame_size * 2];
    let mut pcm_f32 = vec![0f32; frame_size * 2];
    for i in 0..frame_size {
        pcm_i16[i * 2] = (i as i16).wrapping_mul(9);
        pcm_i16[i * 2 + 1] = (i as i16).wrapping_mul(-11);
        pcm_f32[i * 2] = i as f32 / frame_size as f32;
        pcm_f32[i * 2 + 1] = -(i as f32 / frame_size as f32);
    }

    let mut packet = vec![0u8; 4000];
    let len_i16 = enc
        .encode(&pcm_i16, &mut packet)
        .expect("encode i16 failed");
    assert!(len_i16 > 0);

    let mut out_i16 = vec![0i16; frame_size * 2];
    let dec_i16 = dec
        .decode(Input::Packet(&packet[..len_i16]), &mut out_i16)
        .unwrap();
    assert_eq!(dec_i16, frame_size);

    let len_f32 = enc
        .encode_float(&pcm_f32, &mut packet)
        .expect("encode float failed");
    assert!(len_f32 > 0);

    let mut out_f32 = vec![0f32; frame_size * 2];
    let dec_f32 = dec
        .decode_float(Input::Packet(&packet[..len_f32]), &mut out_f32)
        .unwrap();
    assert_eq!(dec_f32, frame_size);
}

#[test]
fn multistream_24bit_wrapper_entrypoints_smoke() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut enc = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("encoder create");
    let mut dec = multistream::Decoder::new(SampleRate::Hz48000, &layout).expect("decoder create");

    let frame_size = 960usize;
    let mut pcm_i24 = vec![0i32; frame_size * 2];
    for i in 0..frame_size {
        pcm_i24[i * 2] = ((i as i32 * 257) - 12345) << 8;
        pcm_i24[i * 2 + 1] = ((i as i32 * -311) + 7777) << 8;
    }

    let mut packet = vec![0u8; 4000];
    let len = enc
        .encode24(&pcm_i24, &mut packet)
        .expect("encode24 failed");
    assert!(len > 0);

    let mut out = vec![0i32; frame_size * 2];
    let decoded = dec
        .decode24(Input::Packet(&packet[..len]), &mut out)
        .unwrap();
    assert_eq!(decoded, frame_size);
    assert!(out.iter().any(|&x| x != 0));
}

#[test]
fn multistream_24bit_encode_decode_parity_with_c() {
    let _guard = test_guard();

    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut rust_enc = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("rust encoder create");
    let mut rust_dec =
        multistream::Decoder::new(SampleRate::Hz48000, &layout).expect("rust decoder create");

    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_enc = unsafe {
        opus_multistream_encoder_create(
            48000,
            2,
            2,
            0,
            [0u8, 1u8].as_ptr(),
            OPUS_APPLICATION_AUDIO,
            &mut c_error as *mut _,
        )
    };
    assert!(!c_enc.is_null(), "c encoder create failed: {c_error}");
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_dec = unsafe {
        opus_multistream_decoder_create(48000, 2, 2, 0, [0u8, 1u8].as_ptr(), &mut c_error as *mut _)
    };
    assert!(!c_dec.is_null(), "c decoder create failed: {c_error}");

    let frame_size = 960usize;
    let mut pcm = vec![0i32; frame_size * 2];
    for i in 0..frame_size {
        pcm[i * 2] = ((i as i32 * 137) - 9000) << 8;
        pcm[i * 2 + 1] = ((i as i32 * -211) + 5000) << 8;
    }

    let mut rust_packet = vec![0u8; 4000];
    let rust_len = rust_enc
        .encode24(&pcm, &mut rust_packet)
        .expect("rust encode24 failed");
    assert!(rust_len > 0, "rust encode24 returned zero");

    let mut c_packet = vec![0u8; 4000];
    // SAFETY: `c_enc` is a live C multistream encoder, `pcm` holds the `frame_size` samples per
    // channel C reads, and `c_packet` is writable for its whole length.
    let c_len = unsafe {
        opus_multistream_encode24(
            c_enc,
            pcm.as_ptr(),
            frame_size as i32,
            c_packet.as_mut_ptr(),
            c_packet.len() as i32,
        )
    };
    assert!(c_len > 0, "c encode24 failed: {c_len}");

    let mut rust_out_from_c = vec![0i32; frame_size * 2];
    let rust_decoded_from_c = rust_dec
        .decode24(
            Input::Packet(&c_packet[..c_len as usize]),
            &mut rust_out_from_c,
        )
        .unwrap();
    assert_eq!(rust_decoded_from_c, frame_size);

    let mut c_out_from_c = vec![0i32; frame_size * 2];
    // SAFETY: `c_dec` is a live C multistream decoder, `c_packet` holds `c_len` bytes, and
    // `c_out_from_c` has room for `frame_size` samples per channel.
    let c_decoded_from_c = unsafe {
        opus_multistream_decode24(
            c_dec,
            c_packet.as_ptr(),
            c_len,
            c_out_from_c.as_mut_ptr(),
            frame_size as i32,
            0,
        )
    };
    assert_eq!(c_decoded_from_c, frame_size as i32);
    assert_eq!(
        rust_out_from_c, c_out_from_c,
        "decode24 PCM mismatch on C packet"
    );

    // SAFETY: `c_enc` and `c_dec` are live, and nothing uses them after these calls.
    unsafe {
        opus_multistream_encoder_destroy(c_enc);
        opus_multistream_decoder_destroy(c_dec);
    }
}

#[test]
fn multistream_24bit_bad_arg_and_invalid_packet_parity_with_c() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut rust_enc = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("rust encoder create");
    let mut rust_dec =
        multistream::Decoder::new(SampleRate::Hz48000, &layout).expect("rust decoder create");

    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_enc = unsafe {
        opus_multistream_encoder_create(
            48000,
            2,
            2,
            0,
            [0u8, 1u8].as_ptr(),
            OPUS_APPLICATION_AUDIO,
            &mut c_error as *mut _,
        )
    };
    assert!(!c_enc.is_null(), "c encoder create failed: {c_error}");

    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_dec = unsafe {
        opus_multistream_decoder_create(48000, 2, 2, 0, [0u8, 1u8].as_ptr(), &mut c_error as *mut _)
    };
    assert!(!c_dec.is_null(), "c decoder create failed: {c_error}");

    let pcm = vec![0i32; 60 * 2];
    let mut packet = vec![0u8; 1000];
    let rust_bad_arg = res_to_i32(rust_enc.encode24(&pcm, &mut packet));
    // SAFETY: `c_enc` is a live C multistream encoder, `pcm` holds 60 samples per channel, and
    // `packet` is writable for its whole length.
    let c_bad_arg = unsafe {
        opus_multistream_encode24(
            c_enc,
            pcm.as_ptr(),
            60,
            packet.as_mut_ptr(),
            packet.len() as i32,
        )
    };
    assert_eq!(rust_bad_arg, c_bad_arg, "encode24 bad-arg mismatch");

    let bad_packet = [0xffu8];
    let mut rust_out = vec![0i32; 960 * 2];
    let rust_invalid = res_to_i32(rust_dec.decode24(Input::Packet(&bad_packet), &mut rust_out));

    let mut c_out = vec![0i32; 960 * 2];
    // SAFETY: `c_dec` is a live C multistream decoder, `bad_packet` is readable for its whole
    // length, and `c_out` has room for `960` samples per channel.
    let c_invalid = unsafe {
        opus_multistream_decode24(
            c_dec,
            bad_packet.as_ptr(),
            bad_packet.len() as i32,
            c_out.as_mut_ptr(),
            960,
            0,
        )
    };
    assert_eq!(rust_invalid, c_invalid, "decode24 invalid packet mismatch");

    // SAFETY: `c_enc` and `c_dec` are live, and nothing uses them after these calls.
    unsafe {
        opus_multistream_encoder_destroy(c_enc);
        opus_multistream_decoder_destroy(c_dec);
    }
}

#[test]
fn multistream_decoder_mapping_255_outputs_silence() {
    let _guard = test_guard();
    // One encoded stream, two output channels; second channel is unmapped (255).
    let enc_layout = multistream::Layout::new(1, 0, &[0]).unwrap();
    let dec_layout = multistream::Layout::new(1, 0, &[0, 255]).unwrap();
    let mut enc =
        multistream::Encoder::new(SampleRate::Hz48000, &enc_layout, Application::Audio).unwrap();
    let mut dec = multistream::Decoder::new(SampleRate::Hz48000, &dec_layout).unwrap();

    let frame_size = 960usize;
    let mut pcm = vec![0i16; frame_size];
    for (i, s) in pcm.iter_mut().enumerate() {
        *s = (i as i16).wrapping_mul(13);
    }
    let mut packet = vec![0u8; 2000];
    let len = enc.encode(&pcm, &mut packet).expect("encode failed");
    assert!(len > 0);

    let mut out = vec![1i16; frame_size * 2];
    let decoded = dec.decode(Input::Packet(&packet[..len]), &mut out).unwrap();
    assert_eq!(decoded, frame_size);
    for i in 0..frame_size {
        assert_eq!(out[i * 2 + 1], 0, "channel mapped to 255 must be silent");
    }
}

#[test]
fn multistream_encoder_ctl_propagation_smoke() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut enc =
        multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio).unwrap();
    enc.set_bitrate(Bitrate::BitsPerSecond(64000));
    enc.set_rate_control(RateControl::ConstrainedVbr);
    enc.set_complexity(Complexity::try_from(7).unwrap());
    enc.set_inband_fec(InbandFec::Enabled);
    enc.set_packet_loss_perc(PacketLoss::try_from(9).unwrap());

    assert!(enc.bitrate() > 0);
    assert_eq!(enc.rate_control(), RateControl::ConstrainedVbr);
    assert_eq!(enc.complexity().get(), 7);
    assert_eq!(enc.inband_fec(), InbandFec::Enabled);
    assert_eq!(enc.packet_loss_perc().get(), 9);
}

#[test]
fn multistream_constructor_matrix_parity_sampled() {
    let _guard = test_guard();
    // Deterministic sampled matrix over small channel counts.
    for channels in 1..=6 {
        for streams in 0..=channels + 1 {
            for coupled in 0..=streams + 1 {
                let mut mappings: Vec<Vec<u8>> = Vec::new();
                // identity-ish mapping (or 0 fallback)
                mappings.push(
                    (0..channels)
                        .map(|i| {
                            let max = streams + coupled;
                            if max > 0 { (i % max) as u8 } else { 0 }
                        })
                        .collect(),
                );
                // all-zero mapping
                mappings.push(vec![0u8; channels as usize]);
                // include 255 on last channel when possible
                let mut with_silence = vec![0u8; channels as usize];
                if channels > 0 {
                    with_silence[(channels - 1) as usize] = 255;
                }
                mappings.push(with_silence);
                // out-of-range mapping
                let mut out_of_range = vec![0u8; channels as usize];
                if channels > 0 {
                    out_of_range[0] = (streams + coupled + 1) as u8;
                }
                mappings.push(out_of_range);

                for mapping in mappings {
                    let rust = layout_from_c(streams, coupled, &mapping)
                        .and_then(|layout| multistream::Decoder::new(SampleRate::Hz48000, &layout));
                    let mut c_error = 0i32;
                    // SAFETY: C validates the counts before it reads the entries of `mapping`, one
                    // per channel, and it writes its status into the live local `c_error`.
                    let c_ptr = unsafe {
                        opus_multistream_decoder_create(
                            48000,
                            channels,
                            streams,
                            coupled,
                            mapping.as_ptr(),
                            &mut c_error,
                        )
                    };
                    let c_ok = !c_ptr.is_null();
                    if !c_ptr.is_null() {
                        // SAFETY: `c_ptr` is a live C multistream decoder, and nothing uses it
                        // after this call.
                        unsafe { opus_multistream_decoder_destroy(c_ptr) };
                    }
                    assert_eq!(
                        rust.is_ok(),
                        c_ok,
                        "sampled decoder parity mismatch (channels={channels}, streams={streams}, coupled={coupled}, mapping={mapping:?})"
                    );
                }
            }
        }
    }
}

#[test]
fn multistream_encoder_constructor_matrix_parity_sampled() {
    let _guard = test_guard();
    for channels in 1..=6 {
        for streams in 0..=channels + 1 {
            for coupled in 0..=streams + 1 {
                let mut mappings: Vec<Vec<u8>> = Vec::new();
                mappings.push(
                    (0..channels)
                        .map(|i| {
                            let max = streams + coupled;
                            if max > 0 { (i % max) as u8 } else { 0 }
                        })
                        .collect(),
                );
                mappings.push(vec![0u8; channels as usize]);
                let mut with_silence = vec![0u8; channels as usize];
                if channels > 0 {
                    with_silence[(channels - 1) as usize] = 255;
                }
                mappings.push(with_silence);
                let mut out_of_range = vec![0u8; channels as usize];
                if channels > 0 {
                    out_of_range[0] = (streams + coupled + 1) as u8;
                }
                mappings.push(out_of_range);

                for mapping in mappings {
                    let rust = layout_from_c(streams, coupled, &mapping).and_then(|layout| {
                        multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
                    });
                    let mut c_error = 0i32;
                    // SAFETY: C validates the counts before it reads the entries of `mapping`, one
                    // per channel, and it writes its status into the live local `c_error`.
                    let c_ptr = unsafe {
                        opus_multistream_encoder_create(
                            48000,
                            channels,
                            streams,
                            coupled,
                            mapping.as_ptr(),
                            OPUS_APPLICATION_AUDIO,
                            &mut c_error,
                        )
                    };
                    let c_ok = !c_ptr.is_null();
                    if !c_ptr.is_null() {
                        // SAFETY: `c_ptr` is a live C multistream encoder, and nothing uses it
                        // after this call.
                        unsafe { opus_multistream_encoder_destroy(c_ptr) };
                    }
                    assert_eq!(
                        rust.is_ok(),
                        c_ok,
                        "sampled encoder parity mismatch (channels={channels}, streams={streams}, coupled={coupled}, mapping={mapping:?})"
                    );
                }
            }
        }
    }
}

#[test]
fn multistream_wrapper_encode_rejects_partial_frame() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut enc =
        multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio).unwrap();
    let pcm = vec![0i16; 101];
    let mut packet = vec![0u8; 1000];
    let ret = enc.encode(&pcm, &mut packet);
    assert!(ret.is_err(), "encode should have returned BAD_ARG");
}

#[test]
fn multistream_frame_size_validation_parity_with_c() {
    let _guard = test_guard();

    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut rust_enc = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("rust encoder create");
    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_enc = unsafe {
        opus_multistream_encoder_create(
            48000,
            2,
            2,
            0,
            [0u8, 1u8].as_ptr(),
            OPUS_APPLICATION_AUDIO,
            &mut c_error,
        )
    };
    assert!(!c_enc.is_null(), "c encoder create failed: {c_error}");

    for frame_size in [-1i32, 0, 1, 121, 1000, 6000] {
        let samples = frame_size.max(1) as usize * 2;
        let rust_samples = frame_size.max(0) as usize * 2;

        let pcm_i16 = vec![0i16; samples];
        let mut rust_packet = vec![0u8; 4000];
        let rust_i16 = res_to_i32(rust_enc.encode(&pcm_i16[..rust_samples], &mut rust_packet));
        let mut c_packet = vec![0u8; 4000];
        // SAFETY: `c_enc` is a live C multistream encoder, `pcm_i16` holds `frame_size` samples per
        // channel when that is positive, and C rejects a smaller `frame_size` before it reads any.
        // `c_packet` is writable for its whole length.
        let c_i16 = unsafe {
            opus_multistream_encode(
                c_enc,
                pcm_i16.as_ptr(),
                frame_size,
                c_packet.as_mut_ptr(),
                c_packet.len() as i32,
            )
        };
        assert_eq!(
            rust_i16, c_i16,
            "i16 encode frame-size mismatch ({frame_size})"
        );

        let pcm_f32 = vec![0f32; samples];
        let mut rust_packet = vec![0u8; 4000];
        let rust_f32 =
            res_to_i32(rust_enc.encode_float(&pcm_f32[..rust_samples], &mut rust_packet));
        let mut c_packet = vec![0u8; 4000];
        // SAFETY: `c_enc` is a live C multistream encoder, `pcm_f32` holds `frame_size` samples per
        // channel when that is positive, and C rejects a smaller `frame_size` before it reads any.
        // `c_packet` is writable for its whole length.
        let c_f32 = unsafe {
            opus_multistream_encode_float(
                c_enc,
                pcm_f32.as_ptr(),
                frame_size,
                c_packet.as_mut_ptr(),
                c_packet.len() as i32,
            )
        };
        assert_eq!(
            rust_f32, c_f32,
            "float encode frame-size mismatch ({frame_size})"
        );

        let pcm_i24 = vec![0i32; samples];
        let mut rust_packet = vec![0u8; 4000];
        let rust_i24 = res_to_i32(rust_enc.encode24(&pcm_i24[..rust_samples], &mut rust_packet));
        let mut c_packet = vec![0u8; 4000];
        // SAFETY: `c_enc` is a live C multistream encoder, `pcm_i24` holds `frame_size` samples per
        // channel when that is positive, and C rejects a smaller `frame_size` before it reads any.
        // `c_packet` is writable for its whole length.
        let c_i24 = unsafe {
            opus_multistream_encode24(
                c_enc,
                pcm_i24.as_ptr(),
                frame_size,
                c_packet.as_mut_ptr(),
                c_packet.len() as i32,
            )
        };
        assert_eq!(
            rust_i24, c_i24,
            "24-bit encode frame-size mismatch ({frame_size})"
        );
    }

    let frame_size = 960usize;
    let mut pcm = vec![0i16; frame_size * 2];
    for i in 0..frame_size {
        pcm[i * 2] = (i as i16).wrapping_mul(13);
        pcm[i * 2 + 1] = (i as i16).wrapping_mul(-9);
    }
    let mut packet = vec![0u8; 4000];
    // SAFETY: `c_enc` is a live C multistream encoder, `pcm` holds the `frame_size` samples per
    // channel C reads, and `packet` is writable for its whole length.
    let packet_len = unsafe {
        opus_multistream_encode(
            c_enc,
            pcm.as_ptr(),
            frame_size as i32,
            packet.as_mut_ptr(),
            packet.len() as i32,
        )
    };
    assert!(packet_len > 0, "c encode failed: {packet_len}");
    // SAFETY: `c_enc` is a live C multistream encoder, and nothing uses it after this call.
    unsafe { opus_multistream_encoder_destroy(c_enc) };

    for frame_size in [-1i32, 0] {
        let rust_samples = frame_size.max(0) as usize * 2;
        let mut rust_dec =
            multistream::Decoder::new(SampleRate::Hz48000, &layout).expect("rust decoder");
        let mut c_error = 0i32;
        // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel,
        // and it writes its status into the live local `c_error`.
        let c_dec = unsafe {
            opus_multistream_decoder_create(48000, 2, 2, 0, [0u8, 1u8].as_ptr(), &mut c_error)
        };
        assert!(!c_dec.is_null(), "c decoder create failed: {c_error}");

        let mut out_i16 = vec![0i16; 960 * 2];
        let rust_i16 = res_to_i32(rust_dec.decode(
            Input::Packet(&packet[..packet_len as usize]),
            &mut out_i16[..rust_samples],
        ));
        let mut c_i16 = vec![0i16; 960 * 2];
        // SAFETY: `c_dec` is a live C multistream decoder, `packet` holds `packet_len` bytes, and C
        // rejects a `frame_size` of 0 or less before it writes to `c_i16`.
        let c_i16 = unsafe {
            opus_multistream_decode(
                c_dec,
                packet.as_ptr(),
                packet_len,
                c_i16.as_mut_ptr(),
                frame_size,
                0,
            )
        };
        assert_eq!(
            rust_i16, c_i16,
            "i16 decode frame-size mismatch ({frame_size})"
        );

        let mut out_f32 = vec![0f32; 960 * 2];
        let rust_f32 = res_to_i32(rust_dec.decode_float(
            Input::Packet(&packet[..packet_len as usize]),
            &mut out_f32[..rust_samples],
        ));
        let mut c_f32 = vec![0f32; 960 * 2];
        // SAFETY: `c_dec` is a live C multistream decoder, `packet` holds `packet_len` bytes, and C
        // rejects a `frame_size` of 0 or less before it writes to `c_f32`.
        let c_f32 = unsafe {
            opus_multistream_decode_float(
                c_dec,
                packet.as_ptr(),
                packet_len,
                c_f32.as_mut_ptr(),
                frame_size,
                0,
            )
        };
        assert_eq!(
            rust_f32, c_f32,
            "float decode frame-size mismatch ({frame_size})"
        );

        let mut out_i24 = vec![0i32; 960 * 2];
        let rust_i24 = res_to_i32(rust_dec.decode24(
            Input::Packet(&packet[..packet_len as usize]),
            &mut out_i24[..rust_samples],
        ));
        let mut c_i24 = vec![0i32; 960 * 2];
        // SAFETY: `c_dec` is a live C multistream decoder, `packet` holds `packet_len` bytes, and C
        // rejects a `frame_size` of 0 or less before it writes to `c_i24`.
        let c_i24 = unsafe {
            opus_multistream_decode24(
                c_dec,
                packet.as_ptr(),
                packet_len,
                c_i24.as_mut_ptr(),
                frame_size,
                0,
            )
        };
        assert_eq!(
            rust_i24, c_i24,
            "24-bit decode frame-size mismatch ({frame_size})"
        );

        // SAFETY: `c_dec` is a live C multistream decoder, and nothing uses it after this call.
        unsafe { opus_multistream_decoder_destroy(c_dec) };
    }
}

#[test]
fn multistream_encoder_ctl_value_parity_with_c() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut rust = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("rust create");
    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_ptr = unsafe {
        opus_multistream_encoder_create(
            48000,
            2,
            2,
            0,
            [0u8, 1u8].as_ptr(),
            OPUS_APPLICATION_AUDIO,
            &mut c_error,
        )
    };
    assert!(!c_ptr.is_null(), "c create failed: {c_error}");

    rust.set_complexity(Complexity::try_from(6).unwrap());
    rust.set_application(Application::Voip).unwrap();
    rust.set_inband_fec(InbandFec::Enabled);
    rust.set_packet_loss_perc(PacketLoss::try_from(11).unwrap());
    rust.set_rate_control(RateControl::ConstrainedVbr);
    rust.set_dtx(Dtx::Enabled);
    rust.set_force_channels(Some(Channels::Mono)).unwrap();

    // SAFETY: `c_ptr` is a live C multistream encoder, and each of these requests reads exactly one
    // `opus_int32`.
    unsafe {
        libopus_sys::opus_multistream_encoder_ctl(c_ptr, OPUS_SET_COMPLEXITY_REQUEST, 6i32);
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_SET_APPLICATION_REQUEST,
            OPUS_APPLICATION_VOIP,
        );
        libopus_sys::opus_multistream_encoder_ctl(c_ptr, OPUS_SET_INBAND_FEC_REQUEST, 1i32);
        libopus_sys::opus_multistream_encoder_ctl(c_ptr, OPUS_SET_PACKET_LOSS_PERC_REQUEST, 11i32);
        libopus_sys::opus_multistream_encoder_ctl(c_ptr, OPUS_SET_VBR_REQUEST, 1i32);
        libopus_sys::opus_multistream_encoder_ctl(c_ptr, OPUS_SET_VBR_CONSTRAINT_REQUEST, 1i32);
        libopus_sys::opus_multistream_encoder_ctl(c_ptr, OPUS_SET_DTX_REQUEST, 1i32);
        libopus_sys::opus_multistream_encoder_ctl(c_ptr, OPUS_SET_FORCE_CHANNELS_REQUEST, 1i32);
    }

    let mut c_complexity = 0i32;
    let mut c_application = 0i32;
    let mut c_fec = 0i32;
    let mut c_loss = 0i32;
    let mut c_vbr = 0i32;
    let mut c_cvbr = 0i32;
    let mut c_dtx = 0i32;
    let mut c_force_channels = OPUS_AUTO;
    // SAFETY: `c_ptr` is a live C multistream encoder, and each of these requests writes exactly
    // one `opus_int32` into the live local it is given.
    unsafe {
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_COMPLEXITY_REQUEST,
            &mut c_complexity as *mut _,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_APPLICATION_REQUEST,
            &mut c_application as *mut _,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_INBAND_FEC_REQUEST,
            &mut c_fec as *mut _,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_PACKET_LOSS_PERC_REQUEST,
            &mut c_loss as *mut _,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_VBR_REQUEST,
            &mut c_vbr as *mut _,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_VBR_CONSTRAINT_REQUEST,
            &mut c_cvbr as *mut _,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_DTX_REQUEST,
            &mut c_dtx as *mut _,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_FORCE_CHANNELS_REQUEST,
            &mut c_force_channels as *mut _,
        );
    }

    assert_eq!(i32::from(rust.complexity().get()), c_complexity);
    assert_eq!(i32::from(rust.application()), c_application);
    assert_eq!(i32::from(rust.inband_fec()), c_fec);
    assert_eq!(i32::from(rust.packet_loss_perc().get()), c_loss);
    assert_eq!(i32::from(rust.rate_control() != RateControl::Cbr), c_vbr);
    assert_eq!(
        i32::from(rust.rate_control() == RateControl::ConstrainedVbr),
        c_cvbr
    );
    assert_eq!(i32::from(rust.dtx()), c_dtx);
    assert_eq!(
        rust.force_channels().map_or(OPUS_AUTO, i32::from),
        c_force_channels
    );

    // SAFETY: `c_ptr` is a live C multistream encoder, and nothing uses it after this call.
    unsafe { opus_multistream_encoder_destroy(c_ptr) };
}

#[test]
fn multistream_encoder_extra_ctl_value_parity_with_c() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(1, 1, &[0, 1]).unwrap();
    let mut rust = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("rust create");
    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_ptr = unsafe {
        opus_multistream_encoder_create(
            48000,
            2,
            1,
            1,
            [0u8, 1u8].as_ptr(),
            OPUS_APPLICATION_AUDIO,
            &mut c_error,
        )
    };
    assert!(!c_ptr.is_null(), "c create failed: {c_error}");

    rust.set_lsb_depth(LsbDepth::try_from(18).unwrap());
    rust.set_signal(Some(Signal::Voice));
    rust.set_prediction(Prediction::Disabled);
    rust.set_phase_inversion(PhaseInversion::Disabled);

    // SAFETY: `c_ptr` is a live C multistream encoder, and each of these requests reads exactly one
    // `opus_int32`.
    unsafe {
        libopus_sys::opus_multistream_encoder_ctl(c_ptr, OPUS_SET_LSB_DEPTH_REQUEST, 18i32);
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_SET_SIGNAL_REQUEST,
            OPUS_SIGNAL_VOICE,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_SET_PREDICTION_DISABLED_REQUEST,
            1i32,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST,
            1i32,
        );
    }

    let mut c_lsb_depth = 0i32;
    let mut c_signal = 0i32;
    let mut c_pred_disabled = 0i32;
    let mut c_phase_inv_disabled = 0i32;
    // SAFETY: `c_ptr` is a live C multistream encoder, and each of these requests writes exactly
    // one `opus_int32` into the live local it is given.
    unsafe {
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_LSB_DEPTH_REQUEST,
            &mut c_lsb_depth as *mut _,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_SIGNAL_REQUEST,
            &mut c_signal as *mut _,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_PREDICTION_DISABLED_REQUEST,
            &mut c_pred_disabled as *mut _,
        );
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
            &mut c_phase_inv_disabled as *mut _,
        );
    }

    assert_eq!(i32::from(rust.lsb_depth().get()), c_lsb_depth);
    assert_eq!(rust.signal().map_or(OPUS_AUTO, i32::from), c_signal);
    assert_eq!(i32::from(rust.prediction()), c_pred_disabled);
    assert_eq!(i32::from(rust.phase_inversion()), c_phase_inv_disabled);

    // SAFETY: `c_ptr` is a live C multistream encoder, and nothing uses it after this call.
    unsafe { opus_multistream_encoder_destroy(c_ptr) };
}

#[test]
fn multistream_decoder_ctl_value_parity_with_c() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut rust = multistream::Decoder::new(SampleRate::Hz48000, &layout).expect("rust create");
    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_ptr = unsafe {
        opus_multistream_decoder_create(48000, 2, 2, 0, [0u8, 1u8].as_ptr(), &mut c_error)
    };
    assert!(!c_ptr.is_null(), "c create failed: {c_error}");

    rust.set_complexity(Complexity::try_from(5).unwrap());
    rust.set_gain(321);
    rust.set_phase_inversion(PhaseInversion::Disabled);

    // SAFETY: `c_ptr` is a live C multistream decoder, and each of these requests reads exactly one
    // `opus_int32`.
    unsafe {
        libopus_sys::opus_multistream_decoder_ctl(c_ptr, OPUS_SET_COMPLEXITY_REQUEST, 5i32);
        libopus_sys::opus_multistream_decoder_ctl(c_ptr, OPUS_SET_GAIN_REQUEST, 321i32);
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST,
            1i32,
        );
    }

    let frame_size = 960usize;
    let mut enc = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("enc create");
    let pcm: Vec<i16> = (0..frame_size * 2)
        .map(|i| ((i as i32 * 257) % 32768 - 16384) as i16)
        .collect();
    let mut packet = vec![0u8; 4000];
    let packet_len = enc.encode(&pcm, &mut packet).expect("encode failed");
    assert!(packet_len > 0, "encode returned zero");

    let mut rust_out = vec![0i16; frame_size * 2];
    let rust_decoded = rust
        .decode(Input::Packet(&packet[..packet_len]), &mut rust_out)
        .unwrap();
    assert!(rust_decoded > 0, "rust decode failed");

    let mut c_out = vec![0i16; frame_size * 2];
    // SAFETY: `c_ptr` is a live C multistream decoder, `packet` holds `packet_len` bytes, and
    // `c_out` has room for `frame_size` samples per channel.
    let c_decoded = unsafe {
        opus_multistream_decode(
            c_ptr,
            packet.as_ptr(),
            packet_len as i32,
            c_out.as_mut_ptr(),
            frame_size as i32,
            0,
        )
    };
    assert_eq!(rust_decoded as i32, c_decoded);

    let mut c_complexity = 0i32;
    let mut c_gain = 0i32;
    let mut c_phase_inv_disabled = 0i32;
    let mut c_bandwidth = 0i32;
    let mut c_sample_rate = 0i32;
    let mut c_last_packet_duration = 0i32;
    // SAFETY: `c_ptr` is a live C multistream decoder, and each of these requests writes exactly
    // one `opus_int32` into the live local it is given.
    unsafe {
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_GET_COMPLEXITY_REQUEST,
            &mut c_complexity as *mut _,
        );
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_GET_GAIN_REQUEST,
            &mut c_gain as *mut _,
        );
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
            &mut c_phase_inv_disabled as *mut _,
        );
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_GET_BANDWIDTH_REQUEST,
            &mut c_bandwidth as *mut _,
        );
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_GET_SAMPLE_RATE_REQUEST,
            &mut c_sample_rate as *mut _,
        );
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_GET_LAST_PACKET_DURATION_REQUEST,
            &mut c_last_packet_duration as *mut _,
        );
    }

    assert_eq!(i32::from(rust.complexity().get()), c_complexity);
    assert_eq!(i32::from(rust.gain()), c_gain);
    assert_eq!(i32::from(rust.phase_inversion()), c_phase_inv_disabled);
    assert_eq!(rust.bandwidth().map_or(0, i32::from), c_bandwidth);
    assert_eq!(i32::from(rust.sample_rate()), c_sample_rate);
    assert_eq!(rust.last_packet_duration() as i32, c_last_packet_duration);

    // SAFETY: `c_ptr` is a live C multistream decoder, and nothing uses it after this call.
    unsafe { opus_multistream_decoder_destroy(c_ptr) };
}

#[test]
fn multistream_encoder_state_access_parity_with_c() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut rust = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("rust create");
    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_ptr = unsafe {
        opus_multistream_encoder_create(
            48000,
            2,
            2,
            0,
            [0u8, 1u8].as_ptr(),
            OPUS_APPLICATION_AUDIO,
            &mut c_error,
        )
    };
    assert!(!c_ptr.is_null(), "c create failed: {c_error}");

    assert!(rust.stream_mut(2).is_none());

    let mut c_state: *mut libopus_sys::OpusEncoder = core::ptr::null_mut();
    // SAFETY: `c_ptr` is a live C multistream encoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state` if a stream has that index.
    let c_bad_neg = unsafe {
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST,
            -1i32,
            &mut c_state as *mut _,
        )
    };
    // SAFETY: `c_ptr` is a live C multistream encoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state` if a stream has that index.
    let c_bad_high = unsafe {
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST,
            2i32,
            &mut c_state as *mut _,
        )
    };
    assert_eq!(c_bad_neg, OPUS_BAD_ARG);
    assert_eq!(c_bad_high, OPUS_BAD_ARG);

    let mut c_state0: *mut libopus_sys::OpusEncoder = core::ptr::null_mut();
    let mut c_state1: *mut libopus_sys::OpusEncoder = core::ptr::null_mut();
    // SAFETY: `c_ptr` is a live C multistream encoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state0` if a stream has that
    // index.
    let c_ret0 = unsafe {
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST,
            0i32,
            &mut c_state0 as *mut _,
        )
    };
    // SAFETY: `c_ptr` is a live C multistream encoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state1` if a stream has that
    // index.
    let c_ret1 = unsafe {
        libopus_sys::opus_multistream_encoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST,
            1i32,
            &mut c_state1 as *mut _,
        )
    };
    assert_eq!(c_ret0, OPUS_OK);
    assert_eq!(c_ret1, OPUS_OK);
    assert!(!c_state0.is_null());
    assert!(!c_state1.is_null());

    rust.stream_mut(1)
        .expect("rust stream1")
        .set_complexity(Complexity::try_from(3).unwrap());
    // SAFETY: `c_state1` points to a live C encoder inside `c_ptr`, and this request reads exactly
    // one `opus_int32`.
    unsafe {
        libopus_sys::opus_encoder_ctl(c_state1, OPUS_SET_COMPLEXITY_REQUEST, 3i32);
    }

    let rust_c0 = rust.stream_mut(0).expect("rust stream0").complexity();
    let rust_c1 = rust.stream_mut(1).expect("rust stream1").complexity();
    let mut c_c0 = 0i32;
    let mut c_c1 = 0i32;
    // SAFETY: `c_state0` and `c_state1` point to live C encoders inside `c_ptr`, and each of these
    // requests writes exactly one `opus_int32` into the live local it is given.
    unsafe {
        libopus_sys::opus_encoder_ctl(c_state0, OPUS_GET_COMPLEXITY_REQUEST, &mut c_c0 as *mut _);
        libopus_sys::opus_encoder_ctl(c_state1, OPUS_GET_COMPLEXITY_REQUEST, &mut c_c1 as *mut _);
    }

    assert_eq!(i32::from(rust_c0.get()), c_c0);
    assert_eq!(i32::from(rust_c1.get()), c_c1);
    assert_ne!(rust_c0, rust_c1);

    // SAFETY: `c_ptr` is a live C multistream encoder, and nothing uses it after this call.
    unsafe { opus_multistream_encoder_destroy(c_ptr) };
}

#[test]
fn multistream_decoder_state_access_parity_with_c() {
    let _guard = test_guard();
    let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
    let mut rust = multistream::Decoder::new(SampleRate::Hz48000, &layout).expect("rust create");
    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_ptr = unsafe {
        opus_multistream_decoder_create(48000, 2, 2, 0, [0u8, 1u8].as_ptr(), &mut c_error)
    };
    assert!(!c_ptr.is_null(), "c create failed: {c_error}");

    assert!(rust.stream_mut(2).is_none());

    let mut c_state: *mut libopus_sys::OpusDecoder = core::ptr::null_mut();
    // SAFETY: `c_ptr` is a live C multistream decoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state` if a stream has that index.
    let c_bad_neg = unsafe {
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST,
            -1i32,
            &mut c_state as *mut _,
        )
    };
    // SAFETY: `c_ptr` is a live C multistream decoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state` if a stream has that index.
    let c_bad_high = unsafe {
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST,
            2i32,
            &mut c_state as *mut _,
        )
    };
    assert_eq!(c_bad_neg, OPUS_BAD_ARG);
    assert_eq!(c_bad_high, OPUS_BAD_ARG);

    let mut c_state0: *mut libopus_sys::OpusDecoder = core::ptr::null_mut();
    let mut c_state1: *mut libopus_sys::OpusDecoder = core::ptr::null_mut();
    // SAFETY: `c_ptr` is a live C multistream decoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state0` if a stream has that
    // index.
    let c_ret0 = unsafe {
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST,
            0i32,
            &mut c_state0 as *mut _,
        )
    };
    // SAFETY: `c_ptr` is a live C multistream decoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state1` if a stream has that
    // index.
    let c_ret1 = unsafe {
        libopus_sys::opus_multistream_decoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST,
            1i32,
            &mut c_state1 as *mut _,
        )
    };
    assert_eq!(c_ret0, OPUS_OK);
    assert_eq!(c_ret1, OPUS_OK);
    assert!(!c_state0.is_null());
    assert!(!c_state1.is_null());

    rust.stream_mut(1).expect("rust stream1").set_gain(123);
    rust.stream_mut(1)
        .expect("rust stream1")
        .set_phase_inversion(PhaseInversion::Disabled);
    // SAFETY: `c_state1` points to a live C decoder inside `c_ptr`, and each of these requests
    // reads exactly one `opus_int32`.
    unsafe {
        libopus_sys::opus_decoder_ctl(c_state1, OPUS_SET_GAIN_REQUEST, 123i32);
        libopus_sys::opus_decoder_ctl(c_state1, OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, 1i32);
    }

    let rust_gain0 = rust.stream_mut(0).expect("rust stream0").gain();
    let rust_gain1 = rust.stream_mut(1).expect("rust stream1").gain();
    let rust_phase0 = rust.stream_mut(0).expect("rust stream0").phase_inversion();
    let rust_phase1 = rust.stream_mut(1).expect("rust stream1").phase_inversion();
    let mut c_gain0 = 0i32;
    let mut c_gain1 = 0i32;
    let mut c_phase0 = 0i32;
    let mut c_phase1 = 0i32;
    // SAFETY: `c_state0` and `c_state1` point to live C decoders inside `c_ptr`, and each of these
    // requests writes exactly one `opus_int32` into the live local it is given.
    unsafe {
        libopus_sys::opus_decoder_ctl(c_state0, OPUS_GET_GAIN_REQUEST, &mut c_gain0 as *mut _);
        libopus_sys::opus_decoder_ctl(c_state1, OPUS_GET_GAIN_REQUEST, &mut c_gain1 as *mut _);
        libopus_sys::opus_decoder_ctl(
            c_state0,
            OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
            &mut c_phase0 as *mut _,
        );
        libopus_sys::opus_decoder_ctl(
            c_state1,
            OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
            &mut c_phase1 as *mut _,
        );
    }

    assert_eq!(i32::from(rust_gain0), c_gain0);
    assert_eq!(i32::from(rust_gain1), c_gain1);
    assert_eq!(i32::from(rust_phase0), c_phase0);
    assert_eq!(i32::from(rust_phase1), c_phase1);

    // SAFETY: `c_ptr` is a live C multistream decoder, and nothing uses it after this call.
    unsafe { opus_multistream_decoder_destroy(c_ptr) };
}
