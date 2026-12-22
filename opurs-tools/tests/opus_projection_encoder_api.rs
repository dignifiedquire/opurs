#![allow(unsafe_code, reason = "calls the C reference library")]

use std::{
    ffi::c_void,
    sync::{Mutex, MutexGuard, OnceLock},
};

use libopus_sys::{
    OPUS_APPLICATION_AUDIO, OPUS_APPLICATION_VOIP, OPUS_AUTO, OPUS_BAD_ARG, OPUS_BUFFER_TOO_SMALL,
    OPUS_GET_APPLICATION_REQUEST, OPUS_GET_COMPLEXITY_REQUEST, OPUS_GET_DTX_REQUEST,
    OPUS_GET_FORCE_CHANNELS_REQUEST, OPUS_GET_INBAND_FEC_REQUEST,
    OPUS_GET_PACKET_LOSS_PERC_REQUEST, OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
    OPUS_GET_PREDICTION_DISABLED_REQUEST, OPUS_GET_SIGNAL_REQUEST, OPUS_GET_VBR_CONSTRAINT_REQUEST,
    OPUS_GET_VBR_REQUEST, OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST, OPUS_OK,
    OPUS_PROJECTION_GET_DEMIXING_MATRIX_GAIN_REQUEST, OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
    OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST, OPUS_SET_APPLICATION_REQUEST,
    OPUS_SET_COMPLEXITY_REQUEST, OPUS_SET_DTX_REQUEST, OPUS_SET_FORCE_CHANNELS_REQUEST,
    OPUS_SET_INBAND_FEC_REQUEST, OPUS_SET_PACKET_LOSS_PERC_REQUEST,
    OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, OPUS_SET_PREDICTION_DISABLED_REQUEST,
    OPUS_SET_SIGNAL_REQUEST, OPUS_SET_VBR_CONSTRAINT_REQUEST, OPUS_SET_VBR_REQUEST,
};
use opurs::{
    Application, Channels, Complexity, Dtx, InbandFec, PacketLoss, PhaseInversion, Prediction,
    RateControl, SampleRate, Signal, multistream::MappingFamily, projection,
};

unsafe extern "C" {
    fn opus_projection_ambisonics_encoder_create(
        Fs: i32,
        channels: i32,
        mapping_family: i32,
        streams: *mut i32,
        coupled_streams: *mut i32,
        application: i32,
        error: *mut i32,
    ) -> *mut c_void;
    fn opus_projection_encoder_destroy(st: *mut c_void);
    fn opus_projection_encoder_ctl(st: *mut c_void, request: i32, ...) -> i32;
    fn opus_projection_encode(
        st: *mut c_void,
        pcm: *const i16,
        frame_size: i32,
        data: *mut u8,
        max_data_bytes: i32,
    ) -> i32;
    fn opus_projection_encode_float(
        st: *mut c_void,
        pcm: *const f32,
        frame_size: i32,
        data: *mut u8,
        max_data_bytes: i32,
    ) -> i32;
    fn opus_projection_encode24(
        st: *mut c_void,
        pcm: *const i32,
        frame_size: i32,
        data: *mut u8,
        max_data_bytes: i32,
    ) -> i32;
}

fn test_guard() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[test]
fn projection_encoder_create_validity_parity_with_c() {
    let _guard = test_guard();
    let cases = [
        (4u8, MappingFamily::AmbisonicsProjection),
        (9, MappingFamily::AmbisonicsProjection),
        (36, MappingFamily::AmbisonicsProjection),
        (49, MappingFamily::AmbisonicsProjection),
        (4, MappingFamily::Vorbis),
    ];
    for (channels, family) in cases {
        let rust =
            projection::Encoder::new(SampleRate::Hz48000, channels, family, Application::Audio);

        let mut c_streams = -1i32;
        let mut c_coupled = -1i32;
        let mut c_error = 0i32;
        // SAFETY: C validates the channel count and the mapping family, and the pointers are to
        // live locals it writes.
        let c_enc = unsafe {
            opus_projection_ambisonics_encoder_create(
                48000,
                i32::from(channels),
                i32::from(family),
                &mut c_streams,
                &mut c_coupled,
                OPUS_APPLICATION_AUDIO,
                &mut c_error,
            )
        };
        let c_ok = !c_enc.is_null();
        if c_ok {
            // SAFETY: `c_enc` is a live C projection encoder, and nothing uses it after this call.
            unsafe { opus_projection_encoder_destroy(c_enc) };
        }

        assert_eq!(
            rust.is_ok(),
            c_ok,
            "projection encoder create validity mismatch (channels={channels}, family={family:?})"
        );
        if let Err(err) = rust {
            assert_eq!(i32::from(err), c_error);
        }
    }
}

#[test]
fn projection_encoder_create_and_matrix_parity_with_c() {
    let _guard = test_guard();

    for channels in [4u8, 9, 16, 25, 36] {
        let rust_enc = projection::Encoder::new(
            SampleRate::Hz48000,
            channels,
            MappingFamily::AmbisonicsProjection,
            Application::Audio,
        )
        .expect("rust projection encoder create");

        let mut c_streams = -1i32;
        let mut c_coupled = -1i32;
        let mut c_error = 0i32;
        // SAFETY: C validates the channel count and the mapping family, and the pointers are to
        // live locals it writes.
        let c_enc = unsafe {
            opus_projection_ambisonics_encoder_create(
                48000,
                i32::from(channels),
                3,
                &mut c_streams,
                &mut c_coupled,
                OPUS_APPLICATION_AUDIO,
                &mut c_error,
            )
        };
        assert!(
            !c_enc.is_null(),
            "c projection encoder create failed (channels={channels}): {c_error}"
        );

        assert_eq!(rust_enc.layout().streams() as i32, c_streams);
        assert_eq!(rust_enc.layout().coupled_streams() as i32, c_coupled);

        let rust_matrix = rust_enc.demixing_matrix();
        let mut c_matrix_size = 0i32;
        // SAFETY: `c_enc` is a live C projection encoder, and this request writes exactly one
        // `opus_int32` into the live local `c_matrix_size`.
        let ret = unsafe {
            opus_projection_encoder_ctl(
                c_enc,
                OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST,
                &mut c_matrix_size,
            )
        };
        assert_eq!(ret, OPUS_OK);
        assert_eq!(rust_matrix.as_bytes().len() as i32, c_matrix_size);

        let mut c_matrix = vec![0u8; c_matrix_size as usize];
        // SAFETY: `c_enc` is a live C projection encoder, and this request writes the matrix only
        // if `c_matrix_size`, the length of `c_matrix`, is its exact size.
        let ret = unsafe {
            opus_projection_encoder_ctl(
                c_enc,
                OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
                c_matrix.as_mut_ptr(),
                c_matrix_size,
            )
        };
        assert_eq!(ret, OPUS_OK);
        assert_eq!(
            rust_matrix.as_bytes(),
            c_matrix,
            "demixing matrix bytes mismatch (channels={channels})"
        );

        let mut c_gain = 0i32;
        // SAFETY: `c_enc` is a live C projection encoder, and this request writes exactly one
        // `opus_int32` into the live local `c_gain`.
        let ret = unsafe {
            opus_projection_encoder_ctl(
                c_enc,
                OPUS_PROJECTION_GET_DEMIXING_MATRIX_GAIN_REQUEST,
                &mut c_gain,
            )
        };
        assert_eq!(ret, OPUS_OK);
        assert_eq!(
            i32::from(rust_matrix.gain()),
            c_gain,
            "demixing matrix gain mismatch (channels={channels})"
        );

        // SAFETY: `c_enc` is a live C projection encoder, and nothing uses it after this call.
        unsafe { opus_projection_encoder_destroy(c_enc) };
    }
}

#[test]
fn projection_encoder_foa_encode_smoke_against_c() {
    let _guard = test_guard();

    let mut rust_enc = projection::Encoder::new(
        SampleRate::Hz48000,
        4,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("rust projection encoder create");

    let mut c_streams = -1i32;
    let mut c_coupled = -1i32;
    let mut c_error = 0i32;
    // SAFETY: C validates the channel count and the mapping family, and the pointers are to live
    // locals it writes.
    let c_enc = unsafe {
        opus_projection_ambisonics_encoder_create(
            48000,
            4,
            3,
            &mut c_streams,
            &mut c_coupled,
            OPUS_APPLICATION_AUDIO,
            &mut c_error,
        )
    };
    assert!(
        !c_enc.is_null(),
        "c projection encoder create failed: {c_error}"
    );

    let frame_size = 960usize;
    let mut pcm = vec![0i16; frame_size * 4];
    for i in 0..frame_size {
        for ch in 0..4usize {
            pcm[i * 4 + ch] = (i as i16).wrapping_mul((ch as i16 + 2) * 11);
        }
    }

    let mut rust_packet = vec![0u8; 4000];
    let rust_len = rust_enc
        .encode(&pcm, &mut rust_packet)
        .expect("rust projection encode failed");
    assert!(rust_len > 0, "rust projection encode returned zero");

    let mut c_packet = vec![0u8; 4000];
    // SAFETY: `c_enc` is a live C projection encoder, `pcm` holds the `frame_size` samples per
    // channel C reads, and `c_packet` is writable for its whole length.
    let c_len = unsafe {
        opus_projection_encode(
            c_enc,
            pcm.as_ptr(),
            frame_size as i32,
            c_packet.as_mut_ptr(),
            c_packet.len() as i32,
        )
    };
    assert!(c_len > 0, "c projection encode failed: {c_len}");

    // SAFETY: `c_enc` is a live C projection encoder, and nothing uses it after this call.
    unsafe { opus_projection_encoder_destroy(c_enc) };
}

#[test]
fn projection_encoder_format_encode_smoke_against_c() {
    let _guard = test_guard();

    for channels in [4u8, 9u8] {
        let frame_size = 960usize;

        let mut pcm_i16 = vec![0i16; frame_size * channels as usize];
        let mut pcm_f32 = vec![0f32; frame_size * channels as usize];
        let mut pcm_i24 = vec![0i32; frame_size * channels as usize];
        for i in 0..frame_size {
            for ch in 0..channels as usize {
                let base = (i as i32 * (ch as i32 + 3) * 17) - 4096;
                pcm_i16[i * channels as usize + ch] = base as i16;
                pcm_f32[i * channels as usize + ch] = ((base as f32) / 32768.0)
                    * 0.75
                    * (1.0 + (i as f32 / frame_size as f32 * core::f32::consts::TAU).sin() * 0.2);
                pcm_i24[i * channels as usize + ch] = base << 8;
            }
        }

        {
            let mut rust_enc = projection::Encoder::new(
                SampleRate::Hz48000,
                channels,
                MappingFamily::AmbisonicsProjection,
                Application::Audio,
            )
            .expect("rust create");

            let mut c_streams = -1i32;
            let mut c_coupled = -1i32;
            let mut c_error = 0i32;
            // SAFETY: C validates the channel count and the mapping family, and the pointers are to
            // live locals it writes.
            let c_enc = unsafe {
                opus_projection_ambisonics_encoder_create(
                    48000,
                    i32::from(channels),
                    3,
                    &mut c_streams,
                    &mut c_coupled,
                    OPUS_APPLICATION_AUDIO,
                    &mut c_error,
                )
            };
            assert!(!c_enc.is_null(), "c create failed: {c_error}");
            assert_eq!(rust_enc.layout().streams() as i32, c_streams);
            assert_eq!(rust_enc.layout().coupled_streams() as i32, c_coupled);

            let mut rust_packet = vec![0u8; 4000];
            let rust_len = rust_enc
                .encode(&pcm_i16, &mut rust_packet)
                .expect("rust i16 encode failed");
            let mut c_packet = vec![0u8; 4000];
            // SAFETY: `c_enc` is a live C projection encoder, `pcm_i16` holds the `frame_size`
            // samples per channel C reads, and `c_packet` is writable for its whole length.
            let c_len = unsafe {
                opus_projection_encode(
                    c_enc,
                    pcm_i16.as_ptr(),
                    frame_size as i32,
                    c_packet.as_mut_ptr(),
                    c_packet.len() as i32,
                )
            };
            assert!(
                rust_len > 0,
                "rust i16 encode returned zero (channels={channels})"
            );
            assert!(c_len > 0, "c i16 encode failed (channels={channels})");

            // SAFETY: `c_enc` is a live C projection encoder, and nothing uses it after this call.
            unsafe { opus_projection_encoder_destroy(c_enc) };
        }

        {
            let mut rust_enc = projection::Encoder::new(
                SampleRate::Hz48000,
                channels,
                MappingFamily::AmbisonicsProjection,
                Application::Audio,
            )
            .expect("rust create");

            let mut c_streams = -1i32;
            let mut c_coupled = -1i32;
            let mut c_error = 0i32;
            // SAFETY: C validates the channel count and the mapping family, and the pointers are to
            // live locals it writes.
            let c_enc = unsafe {
                opus_projection_ambisonics_encoder_create(
                    48000,
                    i32::from(channels),
                    3,
                    &mut c_streams,
                    &mut c_coupled,
                    OPUS_APPLICATION_AUDIO,
                    &mut c_error,
                )
            };
            assert!(!c_enc.is_null(), "c create failed: {c_error}");
            assert_eq!(rust_enc.layout().streams() as i32, c_streams);
            assert_eq!(rust_enc.layout().coupled_streams() as i32, c_coupled);

            let mut rust_packet = vec![0u8; 4000];
            let rust_len = rust_enc
                .encode_float(&pcm_f32, &mut rust_packet)
                .expect("rust float encode failed");
            let mut c_packet = vec![0u8; 4000];
            // SAFETY: `c_enc` is a live C projection encoder, `pcm_f32` holds the `frame_size`
            // samples per channel C reads, and `c_packet` is writable for its whole length.
            let c_len = unsafe {
                opus_projection_encode_float(
                    c_enc,
                    pcm_f32.as_ptr(),
                    frame_size as i32,
                    c_packet.as_mut_ptr(),
                    c_packet.len() as i32,
                )
            };
            assert!(
                rust_len > 0,
                "rust float encode returned zero (channels={channels})"
            );
            assert!(c_len > 0, "c float encode failed (channels={channels})");

            // SAFETY: `c_enc` is a live C projection encoder, and nothing uses it after this call.
            unsafe { opus_projection_encoder_destroy(c_enc) };
        }

        {
            let mut rust_enc = projection::Encoder::new(
                SampleRate::Hz48000,
                channels,
                MappingFamily::AmbisonicsProjection,
                Application::Audio,
            )
            .expect("rust create");

            let mut c_streams = -1i32;
            let mut c_coupled = -1i32;
            let mut c_error = 0i32;
            // SAFETY: C validates the channel count and the mapping family, and the pointers are to
            // live locals it writes.
            let c_enc = unsafe {
                opus_projection_ambisonics_encoder_create(
                    48000,
                    i32::from(channels),
                    3,
                    &mut c_streams,
                    &mut c_coupled,
                    OPUS_APPLICATION_AUDIO,
                    &mut c_error,
                )
            };
            assert!(!c_enc.is_null(), "c create failed: {c_error}");
            assert_eq!(rust_enc.layout().streams() as i32, c_streams);
            assert_eq!(rust_enc.layout().coupled_streams() as i32, c_coupled);

            let mut rust_packet = vec![0u8; 4000];
            let rust_len = rust_enc
                .encode24(&pcm_i24, &mut rust_packet)
                .expect("rust 24bit encode failed");
            let mut c_packet = vec![0u8; 4000];
            // SAFETY: `c_enc` is a live C projection encoder, `pcm_i24` holds the `frame_size`
            // samples per channel C reads, and `c_packet` is writable for its whole length.
            let c_len = unsafe {
                opus_projection_encode24(
                    c_enc,
                    pcm_i24.as_ptr(),
                    frame_size as i32,
                    c_packet.as_mut_ptr(),
                    c_packet.len() as i32,
                )
            };
            assert!(
                rust_len > 0,
                "rust 24bit encode returned zero (channels={channels})"
            );
            assert!(c_len > 0, "c 24bit encode failed (channels={channels})");

            // SAFETY: `c_enc` is a live C projection encoder, and nothing uses it after this call.
            unsafe { opus_projection_encoder_destroy(c_enc) };
        }
    }
}

#[test]
fn projection_encoder_error_code_parity_with_c() {
    let _guard = test_guard();

    let channels = 4u8;
    let frame_size = 960usize;

    let mut rust_enc = projection::Encoder::new(
        SampleRate::Hz48000,
        channels,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("rust create");

    let mut c_streams = -1i32;
    let mut c_coupled = -1i32;
    let mut c_error = 0i32;
    // SAFETY: C validates the channel count and the mapping family, and the pointers are to live
    // locals it writes.
    let c_enc = unsafe {
        opus_projection_ambisonics_encoder_create(
            48000,
            i32::from(channels),
            3,
            &mut c_streams,
            &mut c_coupled,
            OPUS_APPLICATION_AUDIO,
            &mut c_error,
        )
    };
    assert!(!c_enc.is_null(), "c create failed: {c_error}");

    let mut pcm_i16 = vec![0i16; frame_size * channels as usize];
    let mut pcm_f32 = vec![0f32; frame_size * channels as usize];
    let mut pcm_i24 = vec![0i32; frame_size * channels as usize];
    for i in 0..frame_size {
        for ch in 0..channels as usize {
            let base = (i as i32 * (ch as i32 + 3) * 17) - 1024;
            pcm_i16[i * channels as usize + ch] = base as i16;
            pcm_f32[i * channels as usize + ch] = base as f32 / 32768.0;
            pcm_i24[i * channels as usize + ch] = base << 8;
        }
    }

    for bad_frame in [-1i32, 0i32] {
        let mut rust_packet = vec![0u8; 4000];
        let rust_pcm = &pcm_i16[..usize::try_from(bad_frame).unwrap_or(0) * channels as usize];
        let rust_ret = match rust_enc.encode(rust_pcm, &mut rust_packet) {
            Ok(v) => v as i32,
            Err(e) => i32::from(e),
        };
        let mut c_packet = vec![0u8; 4000];
        // SAFETY: `c_enc` is a live C projection encoder, C rejects a `bad_frame` of 0 or less
        // before it reads `pcm_i16`, and `c_packet` is writable for its whole length.
        let c_ret = unsafe {
            opus_projection_encode(
                c_enc,
                pcm_i16.as_ptr(),
                bad_frame,
                c_packet.as_mut_ptr(),
                c_packet.len() as i32,
            )
        };
        assert_eq!(
            rust_ret, c_ret,
            "i16 frame-size error mismatch ({bad_frame})"
        );
        assert_eq!(rust_ret, OPUS_BAD_ARG);
    }

    let mut tiny = vec![0u8; 1];
    let rust_ret = match rust_enc.encode(&pcm_i16, &mut tiny) {
        Ok(v) => v as i32,
        Err(e) => i32::from(e),
    };
    // SAFETY: `c_enc` is a live C projection encoder, `pcm_i16` holds the `frame_size` samples per
    // channel C reads, and `tiny` is writable for its whole length.
    let c_ret = unsafe {
        opus_projection_encode(
            c_enc,
            pcm_i16.as_ptr(),
            frame_size as i32,
            tiny.as_mut_ptr(),
            tiny.len() as i32,
        )
    };
    assert_eq!(rust_ret, c_ret, "i16 tiny-buffer mismatch");
    assert_eq!(rust_ret, OPUS_BUFFER_TOO_SMALL);

    let mut tiny = vec![0u8; 1];
    let rust_ret = match rust_enc.encode_float(&pcm_f32, &mut tiny) {
        Ok(v) => v as i32,
        Err(e) => i32::from(e),
    };
    // SAFETY: `c_enc` is a live C projection encoder, `pcm_f32` holds the `frame_size` samples per
    // channel C reads, and `tiny` is writable for its whole length.
    let c_ret = unsafe {
        opus_projection_encode_float(
            c_enc,
            pcm_f32.as_ptr(),
            frame_size as i32,
            tiny.as_mut_ptr(),
            tiny.len() as i32,
        )
    };
    assert_eq!(rust_ret, c_ret, "float tiny-buffer mismatch");
    assert_eq!(rust_ret, OPUS_BUFFER_TOO_SMALL);

    let mut tiny = vec![0u8; 1];
    let rust_ret = match rust_enc.encode24(&pcm_i24, &mut tiny) {
        Ok(v) => v as i32,
        Err(e) => i32::from(e),
    };
    // SAFETY: `c_enc` is a live C projection encoder, `pcm_i24` holds the `frame_size` samples per
    // channel C reads, and `tiny` is writable for its whole length.
    let c_ret = unsafe {
        opus_projection_encode24(
            c_enc,
            pcm_i24.as_ptr(),
            frame_size as i32,
            tiny.as_mut_ptr(),
            tiny.len() as i32,
        )
    };
    assert_eq!(rust_ret, c_ret, "24-bit tiny-buffer mismatch");
    assert_eq!(rust_ret, OPUS_BUFFER_TOO_SMALL);

    // SAFETY: `c_enc` is a live C projection encoder, and nothing uses it after this call.
    unsafe { opus_projection_encoder_destroy(c_enc) };
}

#[test]
fn projection_encoder_ctl_value_parity_with_c() {
    let _guard = test_guard();

    let mut rust = projection::Encoder::new(
        SampleRate::Hz48000,
        4,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("rust create");

    let mut c_streams = -1i32;
    let mut c_coupled = -1i32;
    let mut c_error = 0i32;
    // SAFETY: C validates the channel count and the mapping family, and the pointers are to live
    // locals it writes.
    let c_ptr = unsafe {
        opus_projection_ambisonics_encoder_create(
            48000,
            4,
            3,
            &mut c_streams,
            &mut c_coupled,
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
    rust.set_signal(Some(Signal::Voice));
    rust.set_prediction(Prediction::Disabled);
    rust.set_phase_inversion(PhaseInversion::Disabled);

    // SAFETY: `c_ptr` is a live C projection encoder, and each of these requests reads exactly one
    // `opus_int32`.
    unsafe {
        opus_projection_encoder_ctl(c_ptr, OPUS_SET_COMPLEXITY_REQUEST, 6i32);
        opus_projection_encoder_ctl(c_ptr, OPUS_SET_APPLICATION_REQUEST, OPUS_APPLICATION_VOIP);
        opus_projection_encoder_ctl(c_ptr, OPUS_SET_INBAND_FEC_REQUEST, 1i32);
        opus_projection_encoder_ctl(c_ptr, OPUS_SET_PACKET_LOSS_PERC_REQUEST, 11i32);
        opus_projection_encoder_ctl(c_ptr, OPUS_SET_VBR_REQUEST, 1i32);
        opus_projection_encoder_ctl(c_ptr, OPUS_SET_VBR_CONSTRAINT_REQUEST, 1i32);
        opus_projection_encoder_ctl(c_ptr, OPUS_SET_DTX_REQUEST, 1i32);
        opus_projection_encoder_ctl(c_ptr, OPUS_SET_FORCE_CHANNELS_REQUEST, 1i32);
        opus_projection_encoder_ctl(
            c_ptr,
            OPUS_SET_SIGNAL_REQUEST,
            libopus_sys::OPUS_SIGNAL_VOICE,
        );
        opus_projection_encoder_ctl(c_ptr, OPUS_SET_PREDICTION_DISABLED_REQUEST, 1i32);
        opus_projection_encoder_ctl(c_ptr, OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, 1i32);
    }

    let mut c_complexity = 0i32;
    let mut c_application = 0i32;
    let mut c_fec = 0i32;
    let mut c_loss = 0i32;
    let mut c_vbr = 0i32;
    let mut c_cvbr = 0i32;
    let mut c_dtx = 0i32;
    let mut c_force_channels = OPUS_AUTO;
    let mut c_signal = 0i32;
    let mut c_pred_disabled = 0i32;
    let mut c_phase_inv_disabled = 0i32;
    // SAFETY: `c_ptr` is a live C projection encoder, and each of these requests writes exactly one
    // `opus_int32` into the live local it is given.
    unsafe {
        opus_projection_encoder_ctl(
            c_ptr,
            OPUS_GET_COMPLEXITY_REQUEST,
            &mut c_complexity as *mut _,
        );
        opus_projection_encoder_ctl(
            c_ptr,
            OPUS_GET_APPLICATION_REQUEST,
            &mut c_application as *mut _,
        );
        opus_projection_encoder_ctl(c_ptr, OPUS_GET_INBAND_FEC_REQUEST, &mut c_fec as *mut _);
        opus_projection_encoder_ctl(
            c_ptr,
            OPUS_GET_PACKET_LOSS_PERC_REQUEST,
            &mut c_loss as *mut _,
        );
        opus_projection_encoder_ctl(c_ptr, OPUS_GET_VBR_REQUEST, &mut c_vbr as *mut _);
        opus_projection_encoder_ctl(
            c_ptr,
            OPUS_GET_VBR_CONSTRAINT_REQUEST,
            &mut c_cvbr as *mut _,
        );
        opus_projection_encoder_ctl(c_ptr, OPUS_GET_DTX_REQUEST, &mut c_dtx as *mut _);
        opus_projection_encoder_ctl(
            c_ptr,
            OPUS_GET_FORCE_CHANNELS_REQUEST,
            &mut c_force_channels as *mut _,
        );
        opus_projection_encoder_ctl(c_ptr, OPUS_GET_SIGNAL_REQUEST, &mut c_signal as *mut _);
        opus_projection_encoder_ctl(
            c_ptr,
            OPUS_GET_PREDICTION_DISABLED_REQUEST,
            &mut c_pred_disabled as *mut _,
        );
        opus_projection_encoder_ctl(
            c_ptr,
            OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
            &mut c_phase_inv_disabled as *mut _,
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
    assert_eq!(rust.signal().map_or(OPUS_AUTO, i32::from), c_signal);
    assert_eq!(i32::from(rust.prediction()), c_pred_disabled);
    assert_eq!(i32::from(rust.phase_inversion()), c_phase_inv_disabled);

    // SAFETY: `c_ptr` is a live C projection encoder, and nothing uses it after this call.
    unsafe { opus_projection_encoder_destroy(c_ptr) };
}

#[test]
fn projection_encoder_state_access_parity_with_c() {
    let _guard = test_guard();

    let mut rust = projection::Encoder::new(
        SampleRate::Hz48000,
        4,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("rust create");

    let mut c_streams = -1i32;
    let mut c_coupled = -1i32;
    let mut c_error = 0i32;
    // SAFETY: C validates the channel count and the mapping family, and the pointers are to live
    // locals it writes.
    let c_ptr = unsafe {
        opus_projection_ambisonics_encoder_create(
            48000,
            4,
            3,
            &mut c_streams,
            &mut c_coupled,
            OPUS_APPLICATION_AUDIO,
            &mut c_error,
        )
    };
    assert!(!c_ptr.is_null(), "c create failed: {c_error}");

    assert!(rust.stream_mut(2).is_none());

    let mut c_state: *mut libopus_sys::OpusEncoder = core::ptr::null_mut();
    // SAFETY: `c_ptr` is a live C projection encoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state` if a stream has that index.
    let c_bad_neg = unsafe {
        opus_projection_encoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST,
            -1i32,
            &mut c_state as *mut _,
        )
    };
    // SAFETY: `c_ptr` is a live C projection encoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state` if a stream has that index.
    let c_bad_high = unsafe {
        opus_projection_encoder_ctl(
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
    // SAFETY: `c_ptr` is a live C projection encoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state0` if a stream has that
    // index.
    let c_ret0 = unsafe {
        opus_projection_encoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST,
            0i32,
            &mut c_state0 as *mut _,
        )
    };
    // SAFETY: `c_ptr` is a live C projection encoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state1` if a stream has that
    // index.
    let c_ret1 = unsafe {
        opus_projection_encoder_ctl(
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

    // SAFETY: `c_ptr` is a live C projection encoder, and nothing uses it after this call.
    unsafe { opus_projection_encoder_destroy(c_ptr) };
}
