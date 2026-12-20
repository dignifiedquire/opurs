use opurs::{Application, ErrorCode, OpusProjectionDecoder, OpusProjectionEncoder, SampleRate};

#[test]
fn projection_encoder_foa_create_smoke() {
    let mut streams = 0i32;
    let mut coupled = 0i32;
    let enc = OpusProjectionEncoder::new(
        SampleRate::Hz48000,
        4,
        3,
        &mut streams,
        &mut coupled,
        Application::Audio,
    );
    assert!(enc.is_ok());
    assert_eq!(streams, 2);
    assert_eq!(coupled, 2);
}

#[test]
fn projection_encoder_soa_create_smoke() {
    let mut streams = 0i32;
    let mut coupled = 0i32;
    let enc = OpusProjectionEncoder::new(
        SampleRate::Hz48000,
        9,
        3,
        &mut streams,
        &mut coupled,
        Application::Audio,
    );
    assert!(enc.is_ok());
    assert_eq!(streams, 5);
    assert_eq!(coupled, 4);
}

#[test]
fn projection_encoder_unsupported_order_returns_alloc_fail() {
    let mut streams = 0i32;
    let mut coupled = 0i32;
    let err = OpusProjectionEncoder::new(
        SampleRate::Hz48000,
        49,
        3,
        &mut streams,
        &mut coupled,
        Application::Audio,
    )
    .err()
    .expect("order beyond available matrices should fail");
    assert_eq!(err, ErrorCode::AllocFail);
}

#[test]
fn projection_encoder_roundtrip_with_projection_decoder() {
    let mut streams = 0i32;
    let mut coupled = 0i32;
    let mut enc = OpusProjectionEncoder::new(
        SampleRate::Hz48000,
        4,
        3,
        &mut streams,
        &mut coupled,
        Application::Audio,
    )
    .unwrap();

    let mut demix = vec![0u8; enc.demixing_matrix_size() as usize];
    enc.copy_demixing_matrix(&mut demix).unwrap();
    let mut dec =
        OpusProjectionDecoder::new(SampleRate::Hz48000, 4, streams, coupled, &demix).unwrap();

    let frame_size = 960usize;
    let mut pcm_i16 = vec![0i16; frame_size * 4];
    let mut pcm_f32 = vec![0f32; frame_size * 4];
    let mut pcm_i24 = vec![0i32; frame_size * 4];
    for i in 0..frame_size {
        for ch in 0..4usize {
            let base = (i as i32 * (ch as i32 + 3) * 17) - 2000;
            pcm_i16[i * 4 + ch] = base as i16;
            pcm_f32[i * 4 + ch] = (base as f32) / 32768.0 * 0.8;
            pcm_i24[i * 4 + ch] = base << 8;
        }
    }

    let mut packet = vec![0u8; 4000];
    let len_i16 = enc
        .encode(&pcm_i16, frame_size as i32, &mut packet)
        .unwrap();
    assert!(len_i16 > 0);

    let mut out = vec![0i16; frame_size * 4];
    let dec_i16 = dec
        .decode(&packet[..len_i16], &mut out, frame_size as i32, false)
        .unwrap();
    assert_eq!(dec_i16, frame_size);
    assert!(out.iter().any(|&x| x != 0));

    let len_f32 = enc
        .encode_float(&pcm_f32, frame_size as i32, &mut packet)
        .unwrap();
    assert!(len_f32 > 0);
    let len_i24 = enc
        .encode24(&pcm_i24, frame_size as i32, &mut packet)
        .unwrap();
    assert!(len_i24 > 0);
}
