#![allow(unsafe_code, reason = "calls the C reference library")]

use core::ptr;
use std::{
    ffi::c_void,
    sync::{Mutex, MutexGuard, OnceLock, PoisonError},
};

use libopus_sys::{
    OPUS_ALLOC_FAIL, OPUS_APPLICATION_AUDIO, OPUS_BAD_ARG, OPUS_GET_BANDWIDTH_REQUEST,
    OPUS_GET_COMPLEXITY_REQUEST, OPUS_GET_GAIN_REQUEST, OPUS_GET_LAST_PACKET_DURATION_REQUEST,
    OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST, OPUS_GET_SAMPLE_RATE_REQUEST,
    OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST, OPUS_OK,
    OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST, OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST,
    OPUS_SET_COMPLEXITY_REQUEST, OPUS_SET_GAIN_REQUEST, OPUS_SET_INBAND_FEC_REQUEST,
    OPUS_SET_PACKET_LOSS_PERC_REQUEST, OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST,
    opus_multistream_encode, opus_multistream_encoder_create, opus_multistream_encoder_destroy,
};
use opurs::{
    Application, Complexity, Input, PhaseInversion, SampleRate,
    multistream::{self, MappingFamily},
    projection,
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
    fn opus_projection_decoder_get_size(channels: i32, streams: i32, coupled_streams: i32) -> i32;
    fn opus_projection_decoder_init(
        st: *mut c_void,
        Fs: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        demixing_matrix: *mut u8,
        demixing_matrix_size: i32,
    ) -> i32;
    fn opus_projection_decoder_create(
        Fs: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        demixing_matrix: *mut u8,
        demixing_matrix_size: i32,
        error: *mut i32,
    ) -> *mut c_void;
    fn opus_projection_decoder_destroy(st: *mut c_void);
    fn opus_projection_decode(
        st: *mut c_void,
        data: *const u8,
        len: i32,
        pcm: *mut i16,
        frame_size: i32,
        decode_fec: i32,
    ) -> i32;
    fn opus_projection_decode_float(
        st: *mut c_void,
        data: *const u8,
        len: i32,
        pcm: *mut f32,
        frame_size: i32,
        decode_fec: i32,
    ) -> i32;
    fn opus_projection_decode24(
        st: *mut c_void,
        data: *const u8,
        len: i32,
        pcm: *mut i32,
        frame_size: i32,
        decode_fec: i32,
    ) -> i32;
    fn opus_projection_decoder_ctl(st: *mut c_void, request: i32, ...) -> i32;
}

fn test_guard() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn identity_demixing_matrix_le(channels: i32) -> Vec<u8> {
    let rows = channels as usize;
    let cols = channels as usize;
    let mut data = vec![0i16; rows * cols];
    for ch in 0..channels as usize {
        data[rows * ch + ch] = 32767;
    }
    let mut bytes = Vec::with_capacity(data.len() * 2);
    for value in data {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn projection_decoder_from_c_counts(
    channels: i32,
    streams: i32,
    coupled: i32,
    matrix: &[u8],
) -> Result<projection::Decoder, opurs::Error> {
    let count = |n: i32| u8::try_from(n).map_err(|_| opurs::Error::BadArg);
    // C's decoder maps channel i to decoded channel i, so this layout fails where C fails.
    let mapping: Vec<u8> = (0..count(channels)?).collect();
    let layout = multistream::Layout::new(count(streams)?, count(coupled)?, &mapping)?;
    projection::Decoder::new(
        SampleRate::Hz48000,
        &layout,
        &projection::DemixingMatrix::new(matrix, 0),
    )
}

#[test]
fn projection_decoder_create_counts_parity_with_c() {
    let _guard = test_guard();
    let cases = [(2, 1, 1), (2, 1, 0), (0, 1, 1), (2, 0, 0), (256, 1, 1)];
    for (channels, streams, coupled) in cases {
        let matrix = vec![0u8; (2 * channels * (streams + coupled)) as usize];
        let rust = projection_decoder_from_c_counts(channels, streams, coupled, &matrix);

        let mut c_error = 0i32;
        // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes its
        // status into the live local `c_error`.
        let c_ptr = unsafe {
            opus_projection_decoder_create(
                48000,
                channels,
                streams,
                coupled,
                matrix.as_ptr() as *mut u8,
                matrix.len() as i32,
                &raw mut c_error,
            )
        };
        let c_ok = !c_ptr.is_null();
        if c_ok {
            // SAFETY: `c_ptr` is a live C projection decoder and is not used again.
            unsafe { opus_projection_decoder_destroy(c_ptr) };
        }

        assert_eq!(
            rust.is_ok(),
            c_ok,
            "projection decoder create validity mismatch (channels={channels}, streams={streams}, coupled={coupled})"
        );
    }
}

#[test]
fn projection_decoder_create_parity_with_c() {
    let _guard = test_guard();

    let good_matrix = identity_demixing_matrix_le(2);
    let bad_matrix = vec![0u8; 2];

    for matrix in [&good_matrix, &bad_matrix] {
        let rust = projection_decoder_from_c_counts(2, 1, 1, matrix);

        let mut c_error = 0i32;
        // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes its
        // status into the live local `c_error`.
        let c_ptr = unsafe {
            opus_projection_decoder_create(
                48000,
                2,
                1,
                1,
                matrix.as_ptr() as *mut u8,
                matrix.len() as i32,
                &raw mut c_error,
            )
        };
        let c_ok = !c_ptr.is_null();
        if !c_ptr.is_null() {
            // SAFETY: `c_ptr` is a live C projection decoder and is not used again.
            unsafe { opus_projection_decoder_destroy(c_ptr) };
        }

        assert_eq!(
            rust.is_ok(),
            c_ok,
            "projection decoder create parity mismatch"
        );
        if let Err(err) = rust {
            assert_eq!(err, opurs::Error::BadArg);
            assert_eq!(c_error, OPUS_BAD_ARG);
        }
    }
}

#[test]
fn projection_decoder_rejects_a_matrix_of_more_than_65004_bytes() {
    let _guard = test_guard();
    let bad_arg = Some(opurs::Error::BadArg);
    let cases = [
        (180, 90, 90, None, OPUS_OK, OPUS_OK),
        (181, 91, 90, bad_arg, OPUS_ALLOC_FAIL, OPUS_BAD_ARG),
    ];
    for (channels, streams, coupled, expected, create_expected, init_expected) in cases {
        let matrix = vec![0u8; (2 * channels * (streams + coupled)) as usize];
        let rust = projection_decoder_from_c_counts(channels, streams, coupled, &matrix);
        assert_eq!(rust.err(), expected);

        let mut create_error = 0i32;
        // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes its
        // status into the live local `create_error`.
        let c_ptr = unsafe {
            opus_projection_decoder_create(
                48000,
                channels,
                streams,
                coupled,
                matrix.as_ptr() as *mut u8,
                matrix.len() as i32,
                &raw mut create_error,
            )
        };
        if !c_ptr.is_null() {
            // SAFETY: `c_ptr` is a live C projection decoder and is not used again.
            unsafe { opus_projection_decoder_destroy(c_ptr) };
        }
        assert_eq!(create_error, create_expected);

        // SAFETY: C computes the size from the three counts and accesses no memory.
        let size = unsafe { opus_projection_decoder_get_size(180, 90, 90) };
        assert!(size > 0);
        let mut state = vec![0u64; 2 * size as usize / size_of::<u64>()];
        // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here. It writes the
        // decoder into `state`, which is aligned at least as a pointer, the strictest alignment
        // that C uses in its state. `state` has twice the size of a decoder for 180 channels, so
        // it also has room for 181 channels, with one more mono stream and 722 more matrix bytes.
        let init_error = unsafe {
            opus_projection_decoder_init(
                state.as_mut_ptr().cast(),
                48000,
                channels,
                streams,
                coupled,
                matrix.as_ptr() as *mut u8,
                matrix.len() as i32,
            )
        };
        assert_eq!(init_error, init_expected);
    }
}

#[test]
fn projection_decoder_decode_parity_with_c() {
    let _guard = test_guard();

    // Build a packet with C multistream encoder.
    let mut c_error = 0i32;
    // SAFETY: C validates the counts before it reads the 2 mapping entries, one per channel, and it
    // writes its status into the live local `c_error`.
    let c_enc = unsafe {
        opus_multistream_encoder_create(
            48000,
            2,
            1,
            1,
            [0u8, 1u8].as_ptr(),
            OPUS_APPLICATION_AUDIO,
            &raw mut c_error,
        )
    };
    assert!(!c_enc.is_null(), "c encoder create failed: {c_error}");

    let frame_size = 960usize;
    let mut pcm = vec![0i16; frame_size * 2];
    for i in 0..frame_size {
        pcm[i * 2] = (i as i16).wrapping_mul(23);
        pcm[i * 2 + 1] = (i as i16).wrapping_mul(-19);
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
    // SAFETY: `c_enc` is a live C multistream encoder and is not used again.
    unsafe { opus_multistream_encoder_destroy(c_enc) };
    assert!(packet_len > 0, "c encode failed: {packet_len}");

    let matrix = identity_demixing_matrix_le(2);
    let mut rust_dec = projection_decoder_from_c_counts(2, 1, 1, &matrix).unwrap();
    let mut c_error = 0i32;
    // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes its status
    // into the live local `c_error`.
    let c_dec = unsafe {
        opus_projection_decoder_create(
            48000,
            2,
            1,
            1,
            matrix.as_ptr() as *mut u8,
            matrix.len() as i32,
            &raw mut c_error,
        )
    };
    assert!(
        !c_dec.is_null(),
        "c projection decoder create failed: {c_error}"
    );

    let mut rust_out = vec![0i16; frame_size * 2];
    let rust_ret = rust_dec
        .decode(Input::Packet(&packet[..packet_len as usize]), &mut rust_out)
        .unwrap();

    let mut c_out = vec![0i16; frame_size * 2];
    // SAFETY: `c_dec` is a live C projection decoder, `packet` holds `packet_len` bytes, and
    // `c_out` has room for `frame_size` samples per channel.
    let c_ret = unsafe {
        opus_projection_decode(
            c_dec,
            packet.as_ptr(),
            packet_len,
            c_out.as_mut_ptr(),
            frame_size as i32,
            0,
        )
    };
    // SAFETY: `c_dec` is a live C projection decoder and is not used again.
    unsafe { opus_projection_decoder_destroy(c_dec) };

    assert_eq!(rust_ret as i32, c_ret, "projection decode return mismatch");
    for (idx, (&a, &b)) in rust_out.iter().zip(c_out.iter()).enumerate() {
        assert_eq!(
            a, b,
            "projection decode mismatch at index {idx}: rust={a}, c={b}"
        );
    }
}

#[test]
fn projection_decoder_higher_order_parity_with_c() {
    let _guard = test_guard();

    for channels in [4, 9, 16, 25, 36] {
        let mut streams = -1i32;
        let mut coupled = -1i32;
        let mut c_error = 0i32;
        // SAFETY: C validates the channel count and the mapping family, and the pointers are to
        // live locals it writes.
        let c_enc = unsafe {
            opus_projection_ambisonics_encoder_create(
                48000,
                channels,
                3,
                &raw mut streams,
                &raw mut coupled,
                OPUS_APPLICATION_AUDIO,
                &raw mut c_error,
            )
        };
        assert!(
            !c_enc.is_null(),
            "c projection encoder create failed (channels={channels}): {c_error}"
        );

        let mut matrix_size = 0i32;
        // SAFETY: `c_enc` is a live C projection encoder, and this request writes exactly one
        // `opus_int32` into the live local `matrix_size`.
        let ret = unsafe {
            opus_projection_encoder_ctl(
                c_enc,
                OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST,
                &mut matrix_size,
            )
        };
        assert_eq!(ret, 0, "matrix-size ctl failed (channels={channels})");
        let mut matrix = vec![0u8; matrix_size as usize];
        // SAFETY: `c_enc` is a live C projection encoder, and this request writes the matrix only
        // if `matrix_size`, the length of `matrix`, is its exact size.
        let ret = unsafe {
            opus_projection_encoder_ctl(
                c_enc,
                OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
                matrix.as_mut_ptr(),
                matrix_size,
            )
        };
        assert_eq!(ret, 0, "matrix ctl failed (channels={channels})");

        let frame_size = 960usize;
        let mut pcm = vec![0i16; frame_size * channels as usize];
        for i in 0..frame_size {
            for ch in 0..channels as usize {
                let base = (i as i16).wrapping_mul(((ch as i16 % 7) + 2) * 13);
                pcm[i * channels as usize + ch] = base;
            }
        }

        let mut packet = vec![0u8; 4000];
        // SAFETY: `c_enc` is a live C projection encoder, `pcm` holds the `frame_size` samples per
        // channel C reads, and `packet` is writable for its whole length.
        let packet_len = unsafe {
            opus_projection_encode(
                c_enc,
                pcm.as_ptr(),
                frame_size as i32,
                packet.as_mut_ptr(),
                packet.len() as i32,
            )
        };
        assert!(
            packet_len > 0,
            "c projection encode failed (channels={channels}): {packet_len}"
        );
        // SAFETY: `c_enc` is a live C projection encoder and is not used again.
        unsafe { opus_projection_encoder_destroy(c_enc) };

        let mut rust_dec =
            projection_decoder_from_c_counts(channels, streams, coupled, &matrix).unwrap();

        let mut c_error = 0i32;
        // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes its
        // status into the live local `c_error`.
        let c_dec = unsafe {
            opus_projection_decoder_create(
                48000,
                channels,
                streams,
                coupled,
                matrix.as_ptr() as *mut u8,
                matrix.len() as i32,
                &raw mut c_error,
            )
        };
        assert!(
            !c_dec.is_null(),
            "c projection decoder create failed (channels={channels}): {c_error}"
        );

        let mut rust_out = vec![0i16; frame_size * channels as usize];
        let rust_ret = rust_dec
            .decode(Input::Packet(&packet[..packet_len as usize]), &mut rust_out)
            .unwrap();

        let mut c_out = vec![0i16; frame_size * channels as usize];
        // SAFETY: `c_dec` is a live C projection decoder, `packet` holds `packet_len` bytes, and
        // `c_out` has room for `frame_size` samples per channel.
        let c_ret = unsafe {
            opus_projection_decode(
                c_dec,
                packet.as_ptr(),
                packet_len,
                c_out.as_mut_ptr(),
                frame_size as i32,
                0,
            )
        };
        // SAFETY: `c_dec` is a live C projection decoder and is not used again.
        unsafe { opus_projection_decoder_destroy(c_dec) };

        assert_eq!(
            rust_ret as i32, c_ret,
            "decode return mismatch (channels={channels})"
        );
        for (idx, (&a, &b)) in rust_out.iter().zip(c_out.iter()).enumerate() {
            assert_eq!(
                a, b,
                "decode mismatch (channels={channels}) at index {idx}: rust={a}, c={b}"
            );
        }
    }
}

#[test]
fn projection_decoder_ctl_value_parity_with_c() {
    let _guard = test_guard();

    let channels = 4i32;
    let mut streams = -1i32;
    let mut coupled = -1i32;
    let mut c_error = 0i32;
    // SAFETY: C validates the channel count and the mapping family, and the pointers are to live
    // locals it writes.
    let c_enc = unsafe {
        opus_projection_ambisonics_encoder_create(
            48000,
            channels,
            3,
            &raw mut streams,
            &raw mut coupled,
            OPUS_APPLICATION_AUDIO,
            &raw mut c_error,
        )
    };
    assert!(
        !c_enc.is_null(),
        "c projection encoder create failed: {c_error}"
    );

    let mut matrix_size = 0i32;
    // SAFETY: `c_enc` is a live C projection encoder, and this request writes exactly one
    // `opus_int32` into the live local `matrix_size`.
    let ret = unsafe {
        opus_projection_encoder_ctl(
            c_enc,
            OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST,
            &mut matrix_size,
        )
    };
    assert_eq!(ret, 0);
    let mut matrix = vec![0u8; matrix_size as usize];
    // SAFETY: `c_enc` is a live C projection encoder, and this request writes the matrix only if
    // `matrix_size`, the length of `matrix`, is its exact size.
    let ret = unsafe {
        opus_projection_encoder_ctl(
            c_enc,
            OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
            matrix.as_mut_ptr(),
            matrix_size,
        )
    };
    assert_eq!(ret, 0);

    let frame_size = 960usize;
    let mut pcm = vec![0i16; frame_size * channels as usize];
    for i in 0..frame_size {
        for ch in 0..channels as usize {
            pcm[i * channels as usize + ch] = (i as i16).wrapping_mul((ch as i16 + 3) * 17);
        }
    }
    let mut packet = vec![0u8; 4000];
    // SAFETY: `c_enc` is a live C projection encoder, `pcm` holds the `frame_size` samples per
    // channel C reads, and `packet` is writable for its whole length.
    let packet_len = unsafe {
        opus_projection_encode(
            c_enc,
            pcm.as_ptr(),
            frame_size as i32,
            packet.as_mut_ptr(),
            packet.len() as i32,
        )
    };
    // SAFETY: `c_enc` is a live C projection encoder and is not used again.
    unsafe { opus_projection_encoder_destroy(c_enc) };
    assert!(packet_len > 0, "c projection encode failed: {packet_len}");

    let mut rust = projection_decoder_from_c_counts(channels, streams, coupled, &matrix)
        .expect("rust projection decoder create");
    let mut c_error = 0i32;
    // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes its status
    // into the live local `c_error`.
    let c_ptr = unsafe {
        opus_projection_decoder_create(
            48000,
            channels,
            streams,
            coupled,
            matrix.as_ptr() as *mut u8,
            matrix.len() as i32,
            &raw mut c_error,
        )
    };
    assert!(
        !c_ptr.is_null(),
        "c projection decoder create failed: {c_error}"
    );

    rust.set_complexity(Complexity::try_from(5).unwrap());
    rust.set_gain(321);
    rust.set_phase_inversion(PhaseInversion::Disabled);

    // SAFETY: `c_ptr` is a live C projection decoder, and each of these requests reads exactly one
    // `opus_int32`.
    unsafe {
        opus_projection_decoder_ctl(c_ptr, OPUS_SET_COMPLEXITY_REQUEST, 5i32);
        opus_projection_decoder_ctl(c_ptr, OPUS_SET_GAIN_REQUEST, 321i32);
        opus_projection_decoder_ctl(c_ptr, OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, 1i32);
    }

    let mut rust_out = vec![0i16; frame_size * channels as usize];
    let rust_decoded = rust
        .decode(Input::Packet(&packet[..packet_len as usize]), &mut rust_out)
        .unwrap();
    assert!(rust_decoded > 0, "rust decode returned zero");

    let mut c_out = vec![0i16; frame_size * channels as usize];
    // SAFETY: `c_ptr` is a live C projection decoder, `packet` holds `packet_len` bytes, and
    // `c_out` has room for `frame_size` samples per channel.
    let c_decoded = unsafe {
        opus_projection_decode(
            c_ptr,
            packet.as_ptr(),
            packet_len,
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
    // SAFETY: `c_ptr` is a live C projection decoder, and each of these requests writes exactly one
    // `opus_int32` into the live local it is given.
    unsafe {
        opus_projection_decoder_ctl(c_ptr, OPUS_GET_COMPLEXITY_REQUEST, &raw mut c_complexity);
        opus_projection_decoder_ctl(c_ptr, OPUS_GET_GAIN_REQUEST, &raw mut c_gain);
        opus_projection_decoder_ctl(
            c_ptr,
            OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
            &raw mut c_phase_inv_disabled,
        );
        opus_projection_decoder_ctl(c_ptr, OPUS_GET_BANDWIDTH_REQUEST, &raw mut c_bandwidth);
        opus_projection_decoder_ctl(c_ptr, OPUS_GET_SAMPLE_RATE_REQUEST, &raw mut c_sample_rate);
        opus_projection_decoder_ctl(
            c_ptr,
            OPUS_GET_LAST_PACKET_DURATION_REQUEST,
            &raw mut c_last_packet_duration,
        );
    }

    assert_eq!(i32::from(rust.complexity().get()), c_complexity);
    assert_eq!(i32::from(rust.gain()), c_gain);
    assert_eq!(i32::from(rust.phase_inversion()), c_phase_inv_disabled);
    assert_eq!(rust.bandwidth().map_or(0, i32::from), c_bandwidth);
    assert_eq!(i32::from(rust.sample_rate()), c_sample_rate);
    assert_eq!(rust.last_packet_duration() as i32, c_last_packet_duration);

    // SAFETY: `c_ptr` is a live C projection decoder and is not used again.
    unsafe { opus_projection_decoder_destroy(c_ptr) };
}

#[test]
fn projection_decoder_state_access_parity_with_c() {
    let _guard = test_guard();

    let channels = 4i32;
    let mut streams = -1i32;
    let mut coupled = -1i32;
    let mut c_error = 0i32;
    // SAFETY: C validates the channel count and the mapping family, and the pointers are to live
    // locals it writes.
    let c_enc = unsafe {
        opus_projection_ambisonics_encoder_create(
            48000,
            channels,
            3,
            &raw mut streams,
            &raw mut coupled,
            OPUS_APPLICATION_AUDIO,
            &raw mut c_error,
        )
    };
    assert!(
        !c_enc.is_null(),
        "c projection encoder create failed: {c_error}"
    );

    let matrix = projection_demixing_matrix_from_c_encoder(c_enc, channels);
    // SAFETY: `c_enc` is a live C projection encoder and is not used again.
    unsafe { opus_projection_encoder_destroy(c_enc) };

    let mut rust = projection_decoder_from_c_counts(channels, streams, coupled, &matrix).unwrap();
    let mut c_error = 0i32;
    // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes its status
    // into the live local `c_error`.
    let c_ptr = unsafe {
        opus_projection_decoder_create(
            48000,
            channels,
            streams,
            coupled,
            matrix.as_ptr() as *mut u8,
            matrix.len() as i32,
            &raw mut c_error,
        )
    };
    assert!(
        !c_ptr.is_null(),
        "c projection decoder create failed: {c_error}"
    );

    assert!(rust.stream_mut(streams as usize).is_none());

    let mut c_state: *mut libopus_sys::OpusDecoder = ptr::null_mut();
    // SAFETY: `c_ptr` is a live C projection decoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state` if a stream has that index.
    let c_bad_neg = unsafe {
        opus_projection_decoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST,
            -1i32,
            &raw mut c_state,
        )
    };
    // SAFETY: `c_ptr` is a live C projection decoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state` if a stream has that index.
    let c_bad_high = unsafe {
        opus_projection_decoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST,
            streams,
            &raw mut c_state,
        )
    };
    assert_eq!(c_bad_neg, OPUS_BAD_ARG);
    assert_eq!(c_bad_high, OPUS_BAD_ARG);

    let mut c_state0: *mut libopus_sys::OpusDecoder = ptr::null_mut();
    let mut c_state1: *mut libopus_sys::OpusDecoder = ptr::null_mut();
    // SAFETY: `c_ptr` is a live C projection decoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state0` if a stream has that
    // index.
    let c_ret0 = unsafe {
        opus_projection_decoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST,
            0i32,
            &raw mut c_state0,
        )
    };
    // SAFETY: `c_ptr` is a live C projection decoder, and this request reads one `opus_int32`
    // stream index and writes one pointer into the live local `c_state1` if a stream has that
    // index.
    let c_ret1 = unsafe {
        opus_projection_decoder_ctl(
            c_ptr,
            OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST,
            1i32,
            &raw mut c_state1,
        )
    };
    assert_eq!(c_ret0, OPUS_OK);
    assert_eq!(c_ret1, OPUS_OK);
    assert!(!c_state0.is_null());
    assert!(!c_state1.is_null());

    rust.stream_mut(1).unwrap().set_gain(123);
    rust.stream_mut(1)
        .unwrap()
        .set_phase_inversion(PhaseInversion::Disabled);
    // SAFETY: `c_state1` points to a live C decoder inside `c_ptr`, and each of these requests
    // reads exactly one `opus_int32`.
    unsafe {
        libopus_sys::opus_decoder_ctl(c_state1, OPUS_SET_GAIN_REQUEST, 123i32);
        libopus_sys::opus_decoder_ctl(c_state1, OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, 1i32);
    }

    let rust_gain0 = rust.stream_mut(0).unwrap().gain();
    let rust_gain1 = rust.stream_mut(1).unwrap().gain();
    let rust_phase0 = rust.stream_mut(0).unwrap().phase_inversion();
    let rust_phase1 = rust.stream_mut(1).unwrap().phase_inversion();

    let mut c_gain0 = 0i32;
    let mut c_gain1 = 0i32;
    let mut c_phase0 = 0i32;
    let mut c_phase1 = 0i32;
    // SAFETY: `c_state0` and `c_state1` point to live C decoders inside `c_ptr`, and each of these
    // requests writes exactly one `opus_int32` into the live local it is given.
    unsafe {
        libopus_sys::opus_decoder_ctl(c_state0, OPUS_GET_GAIN_REQUEST, &raw mut c_gain0);
        libopus_sys::opus_decoder_ctl(c_state1, OPUS_GET_GAIN_REQUEST, &raw mut c_gain1);
        libopus_sys::opus_decoder_ctl(
            c_state0,
            OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
            &raw mut c_phase0,
        );
        libopus_sys::opus_decoder_ctl(
            c_state1,
            OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
            &raw mut c_phase1,
        );
    }

    assert_eq!(i32::from(rust_gain0), c_gain0);
    assert_eq!(i32::from(rust_gain1), c_gain1);
    assert_eq!(i32::from(rust_phase0), c_phase0);
    assert_eq!(i32::from(rust_phase1), c_phase1);

    // SAFETY: `c_ptr` is a live C projection decoder and is not used again.
    unsafe { opus_projection_decoder_destroy(c_ptr) };
}

#[test]
fn projection_creation_arguments_matrix_parity_with_c() {
    let _guard = test_guard();

    for channels in 0..=254u8 {
        let rust_enc = projection::Encoder::new(
            SampleRate::Hz48000,
            channels,
            MappingFamily::AmbisonicsProjection,
            Application::Audio,
        );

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
                &raw mut c_streams,
                &raw mut c_coupled,
                OPUS_APPLICATION_AUDIO,
                &raw mut c_error,
            )
        };
        let c_enc_ok = !c_enc.is_null();
        assert_eq!(
            rust_enc.is_ok(),
            c_enc_ok,
            "projection encoder create parity mismatch (channels={channels})"
        );

        if let (Ok(_), true) = (rust_enc, c_enc_ok) {
            let mut matrix_size = 0i32;
            // SAFETY: `c_enc` is a live C projection encoder, and this request writes exactly one
            // `opus_int32` into the live local `matrix_size`.
            let ret = unsafe {
                opus_projection_encoder_ctl(
                    c_enc,
                    OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST,
                    &mut matrix_size,
                )
            };
            assert_eq!(ret, 0);
            let mut matrix = vec![0u8; matrix_size as usize];
            // SAFETY: `c_enc` is a live C projection encoder, and this request writes the matrix
            // only if `matrix_size`, the length of `matrix`, is its exact size.
            let ret = unsafe {
                opus_projection_encoder_ctl(
                    c_enc,
                    OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
                    matrix.as_mut_ptr(),
                    matrix_size,
                )
            };
            assert_eq!(ret, 0);

            let rust_dec = projection_decoder_from_c_counts(
                i32::from(channels),
                c_streams,
                c_coupled,
                &matrix,
            );
            let mut c_dec_error = 0i32;
            // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes
            // its status into the live local `c_dec_error`.
            let c_dec = unsafe {
                opus_projection_decoder_create(
                    48000,
                    i32::from(channels),
                    c_streams,
                    c_coupled,
                    matrix.as_ptr() as *mut u8,
                    matrix.len() as i32,
                    &raw mut c_dec_error,
                )
            };
            let c_dec_ok = !c_dec.is_null();
            assert_eq!(
                rust_dec.is_ok(),
                c_dec_ok,
                "projection decoder create parity mismatch (channels={channels}, streams={c_streams}, coupled={c_coupled})"
            );
            if !c_dec.is_null() {
                // SAFETY: `c_dec` is a live C projection decoder and is not used again.
                unsafe { opus_projection_decoder_destroy(c_dec) };
            }
        }

        if !c_enc.is_null() {
            // SAFETY: `c_enc` is a live C projection encoder and is not used again.
            unsafe { opus_projection_encoder_destroy(c_enc) };
        }
    }
}

fn projection_demixing_matrix_from_c_encoder(c_enc: *mut c_void, channels: i32) -> Vec<u8> {
    assert!(
        !c_enc.is_null(),
        "c projection encoder must be initialized (channels={channels})"
    );

    let mut matrix_size = 0i32;
    // SAFETY: `c_enc` is a live C projection encoder, and this request writes exactly one
    // `opus_int32` into the live local `matrix_size`.
    let ret = unsafe {
        opus_projection_encoder_ctl(
            c_enc,
            OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST,
            &mut matrix_size,
        )
    };
    assert_eq!(ret, 0);
    let mut matrix = vec![0u8; matrix_size as usize];
    // SAFETY: `c_enc` is a live C projection encoder, and this request writes the matrix only if
    // `matrix_size`, the length of `matrix`, is its exact size.
    let ret = unsafe {
        opus_projection_encoder_ctl(
            c_enc,
            OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
            matrix.as_mut_ptr(),
            matrix_size,
        )
    };
    assert_eq!(ret, 0);
    matrix
}

#[test]
fn projection_decode_format_and_frame_matrix_parity_with_c() {
    let _guard = test_guard();

    for channels in [4, 9] {
        let mut streams = -1i32;
        let mut coupled = -1i32;
        let mut c_error = 0i32;
        // SAFETY: C validates the channel count and the mapping family, and the pointers are to
        // live locals it writes.
        let c_enc = unsafe {
            opus_projection_ambisonics_encoder_create(
                48000,
                channels,
                3,
                &raw mut streams,
                &raw mut coupled,
                OPUS_APPLICATION_AUDIO,
                &raw mut c_error,
            )
        };
        assert!(
            !c_enc.is_null(),
            "c projection encoder create failed (channels={channels}): {c_error}"
        );

        let matrix = projection_demixing_matrix_from_c_encoder(c_enc, channels);

        for frame_size in [120usize, 240, 480, 960, 1920] {
            let mut pcm = vec![0i16; frame_size * channels as usize];
            for i in 0..frame_size {
                for ch in 0..channels as usize {
                    let base = (i as i16).wrapping_mul(((ch as i16 % 9) + 2) * 11);
                    pcm[i * channels as usize + ch] = base;
                }
            }

            let mut packet = vec![0u8; 4000];
            // SAFETY: `c_enc` is a live C projection encoder, `pcm` holds the `frame_size` samples
            // per channel C reads, and `packet` is writable for its whole length.
            let packet_len = unsafe {
                opus_projection_encode(
                    c_enc,
                    pcm.as_ptr(),
                    frame_size as i32,
                    packet.as_mut_ptr(),
                    packet.len() as i32,
                )
            };
            assert!(
                packet_len > 0,
                "c projection encode failed (channels={channels}, frame_size={frame_size}): {packet_len}"
            );

            let mut rust_dec =
                projection_decoder_from_c_counts(channels, streams, coupled, &matrix).unwrap();
            let mut c_dec_error = 0i32;
            // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes
            // its status into the live local `c_dec_error`.
            let c_dec = unsafe {
                opus_projection_decoder_create(
                    48000,
                    channels,
                    streams,
                    coupled,
                    matrix.as_ptr() as *mut u8,
                    matrix.len() as i32,
                    &raw mut c_dec_error,
                )
            };
            assert!(
                !c_dec.is_null(),
                "c projection decoder create failed (channels={channels}): {c_dec_error}"
            );

            let mut rust_i16 = vec![0i16; frame_size * channels as usize];
            let mut c_i16 = vec![0i16; frame_size * channels as usize];
            let rust_ret = rust_dec
                .decode(Input::Packet(&packet[..packet_len as usize]), &mut rust_i16)
                .unwrap();
            // SAFETY: `c_dec` is a live C projection decoder, `packet` holds `packet_len` bytes,
            // and `c_i16` has room for `frame_size` samples per channel.
            let c_ret = unsafe {
                opus_projection_decode(
                    c_dec,
                    packet.as_ptr(),
                    packet_len,
                    c_i16.as_mut_ptr(),
                    frame_size as i32,
                    0,
                )
            };
            assert_eq!(rust_ret as i32, c_ret);
            for (idx, (&a, &b)) in rust_i16.iter().zip(c_i16.iter()).enumerate() {
                assert_eq!(a, b, "decode i16 mismatch at index {idx}: rust={a} c={b}");
            }

            let mut rust_f32 = vec![0f32; frame_size * channels as usize];
            let mut c_f32 = vec![0f32; frame_size * channels as usize];
            let rust_ret = rust_dec
                .decode_float(Input::Packet(&packet[..packet_len as usize]), &mut rust_f32)
                .unwrap();
            // SAFETY: `c_dec` is a live C projection decoder, `packet` holds `packet_len` bytes,
            // and `c_f32` has room for `frame_size` samples per channel.
            let c_ret = unsafe {
                opus_projection_decode_float(
                    c_dec,
                    packet.as_ptr(),
                    packet_len,
                    c_f32.as_mut_ptr(),
                    frame_size as i32,
                    0,
                )
            };
            assert_eq!(rust_ret as i32, c_ret);
            for (idx, (&a, &b)) in rust_f32.iter().zip(c_f32.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "decode float mismatch at index {idx}: rust={a:e} (0x{:08x}) c={b:e} (0x{:08x})",
                    a.to_bits(),
                    b.to_bits()
                );
            }

            let mut rust_i24 = vec![0i32; frame_size * channels as usize];
            let mut c_i24 = vec![0i32; frame_size * channels as usize];
            let rust_ret = rust_dec
                .decode24(Input::Packet(&packet[..packet_len as usize]), &mut rust_i24)
                .unwrap();
            // SAFETY: `c_dec` is a live C projection decoder, `packet` holds `packet_len` bytes,
            // and `c_i24` has room for `frame_size` samples per channel.
            let c_ret = unsafe {
                opus_projection_decode24(
                    c_dec,
                    packet.as_ptr(),
                    packet_len,
                    c_i24.as_mut_ptr(),
                    frame_size as i32,
                    0,
                )
            };
            assert_eq!(rust_ret as i32, c_ret);
            for (idx, (&a, &b)) in rust_i24.iter().zip(c_i24.iter()).enumerate() {
                assert_eq!(a, b, "decode i24 mismatch at index {idx}: rust={a} c={b}");
            }

            // SAFETY: `c_dec` is a live C projection decoder and is not used again.
            unsafe { opus_projection_decoder_destroy(c_dec) };
        }

        // SAFETY: `c_enc` is a live C projection encoder and is not used again.
        unsafe { opus_projection_encoder_destroy(c_enc) };
    }
}

#[test]
fn projection_plc_and_fec_parity_with_c() {
    let _guard = test_guard();

    let channels = 4i32;
    let mut streams = -1i32;
    let mut coupled = -1i32;
    let mut c_error = 0i32;
    // SAFETY: C validates the channel count and the mapping family, and the pointers are to live
    // locals it writes.
    let c_enc = unsafe {
        opus_projection_ambisonics_encoder_create(
            48000,
            channels,
            3,
            &raw mut streams,
            &raw mut coupled,
            OPUS_APPLICATION_AUDIO,
            &raw mut c_error,
        )
    };
    assert!(
        !c_enc.is_null(),
        "c projection encoder create failed: {c_error}"
    );

    // SAFETY: `c_enc` is a live C projection encoder, and each of these requests reads exactly one
    // `opus_int32`.
    unsafe {
        opus_projection_encoder_ctl(c_enc, OPUS_SET_INBAND_FEC_REQUEST, 1i32);
        opus_projection_encoder_ctl(c_enc, OPUS_SET_PACKET_LOSS_PERC_REQUEST, 25i32);
    }

    let matrix = projection_demixing_matrix_from_c_encoder(c_enc, channels);

    let frame_size = 960usize;
    let mut pcm0 = vec![0i16; frame_size * channels as usize];
    let mut pcm1 = vec![0i16; frame_size * channels as usize];
    for i in 0..frame_size {
        for ch in 0..channels as usize {
            pcm0[i * channels as usize + ch] = (i as i16).wrapping_mul((ch as i16 + 2) * 7);
            pcm1[i * channels as usize + ch] = (i as i16).wrapping_mul((ch as i16 + 3) * 9);
        }
    }

    let mut packet0 = vec![0u8; 4000];
    let mut packet1 = vec![0u8; 4000];
    // SAFETY: `c_enc` is a live C projection encoder, `pcm0` holds the `frame_size` samples per
    // channel C reads, and `packet0` is writable for its whole length.
    let len0 = unsafe {
        opus_projection_encode(
            c_enc,
            pcm0.as_ptr(),
            frame_size as i32,
            packet0.as_mut_ptr(),
            packet0.len() as i32,
        )
    };
    // SAFETY: `c_enc` is a live C projection encoder, `pcm1` holds the `frame_size` samples per
    // channel C reads, and `packet1` is writable for its whole length.
    let len1 = unsafe {
        opus_projection_encode(
            c_enc,
            pcm1.as_ptr(),
            frame_size as i32,
            packet1.as_mut_ptr(),
            packet1.len() as i32,
        )
    };
    assert!(len0 > 0 && len1 > 0);
    // SAFETY: `c_enc` is a live C projection encoder and is not used again.
    unsafe { opus_projection_encoder_destroy(c_enc) };

    let mut rust_dec =
        projection_decoder_from_c_counts(channels, streams, coupled, &matrix).unwrap();
    let mut c_dec_error = 0i32;
    // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes its status
    // into the live local `c_dec_error`.
    let c_dec = unsafe {
        opus_projection_decoder_create(
            48000,
            channels,
            streams,
            coupled,
            matrix.as_ptr() as *mut u8,
            matrix.len() as i32,
            &raw mut c_dec_error,
        )
    };
    assert!(
        !c_dec.is_null(),
        "c projection decoder create failed: {c_dec_error}"
    );

    let mut rust_tmp = vec![0i16; frame_size * channels as usize];
    let mut c_tmp = vec![0i16; frame_size * channels as usize];
    let rust_ret = rust_dec
        .decode(Input::Packet(&packet0[..len0 as usize]), &mut rust_tmp)
        .unwrap();
    // SAFETY: `c_dec` is a live C projection decoder, `packet0` holds `len0` bytes, and `c_tmp` has
    // room for `frame_size` samples per channel.
    let c_ret = unsafe {
        opus_projection_decode(
            c_dec,
            packet0.as_ptr(),
            len0,
            c_tmp.as_mut_ptr(),
            frame_size as i32,
            0,
        )
    };
    assert_eq!(rust_ret as i32, c_ret);

    let mut rust_plc = vec![0i16; frame_size * channels as usize];
    let mut c_plc = vec![0i16; frame_size * channels as usize];
    let rust_plc_ret = rust_dec.decode(Input::Lost, &mut rust_plc).unwrap();
    let c_plc_ret =
        // SAFETY: `c_dec` is a live C projection decoder, a null packet of length 0 asks C for
        // concealment, and `c_plc` has room for `960` samples per channel.
        unsafe { opus_projection_decode(c_dec, ptr::null(), 0, c_plc.as_mut_ptr(), 960, 0) };
    assert_eq!(rust_plc_ret as i32, c_plc_ret);
    for (idx, (&a, &b)) in rust_plc.iter().zip(c_plc.iter()).enumerate() {
        assert_eq!(a, b, "PLC decode mismatch at index {idx}: rust={a} c={b}");
    }

    // SAFETY: `c_dec` is a live C projection decoder and is not used again.
    unsafe { opus_projection_decoder_destroy(c_dec) };

    let mut rust_fec_dec =
        projection_decoder_from_c_counts(channels, streams, coupled, &matrix).unwrap();
    let mut c_dec_error = 0i32;
    // SAFETY: C only reads `matrix`, for the `matrix.len()` bytes given here, and writes its status
    // into the live local `c_dec_error`.
    let c_fec_dec = unsafe {
        opus_projection_decoder_create(
            48000,
            channels,
            streams,
            coupled,
            matrix.as_ptr() as *mut u8,
            matrix.len() as i32,
            &raw mut c_dec_error,
        )
    };
    assert!(
        !c_fec_dec.is_null(),
        "c projection decoder create failed: {c_dec_error}"
    );

    let mut rust_fec = vec![0i16; frame_size * channels as usize];
    let mut c_fec = vec![0i16; frame_size * channels as usize];
    let rust_fec_ret = rust_fec_dec
        .decode(Input::Fec(&packet1[..len1 as usize]), &mut rust_fec)
        .unwrap();
    // SAFETY: `c_fec_dec` is a live C projection decoder, `packet1` holds `len1` bytes, and `c_fec`
    // has room for `frame_size` samples per channel.
    let c_fec_ret = unsafe {
        opus_projection_decode(
            c_fec_dec,
            packet1.as_ptr(),
            len1,
            c_fec.as_mut_ptr(),
            frame_size as i32,
            1,
        )
    };
    assert_eq!(rust_fec_ret as i32, c_fec_ret);
    for (idx, (&a, &b)) in rust_fec.iter().zip(c_fec.iter()).enumerate() {
        assert_eq!(a, b, "FEC decode mismatch at index {idx}: rust={a} c={b}");
    }

    // SAFETY: `c_fec_dec` is a live C projection decoder and is not used again.
    unsafe { opus_projection_decoder_destroy(c_fec_dec) };
}
