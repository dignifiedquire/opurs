use opurs::{Application, Error, Input, SampleRate, multistream::MappingFamily, projection};

fn projection_encoder(channels: u8) -> Result<projection::Encoder, Error> {
    projection::Encoder::new(
        SampleRate::Hz48000,
        channels,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
}

#[test]
fn projection_encoder_foa_create_smoke() {
    let enc = projection_encoder(4).unwrap();
    assert_eq!(enc.layout().streams(), 2);
    assert_eq!(enc.layout().coupled_streams(), 2);
}

#[test]
fn projection_encoder_soa_create_smoke() {
    let enc = projection_encoder(9).unwrap();
    assert_eq!(enc.layout().streams(), 5);
    assert_eq!(enc.layout().coupled_streams(), 4);
}

#[test]
fn projection_encoder_unsupported_order_returns_alloc_fail() {
    let err = projection_encoder(49)
        .err()
        .expect("order beyond available matrices should fail");
    assert_eq!(err, Error::AllocFail);
}

#[test]
fn projection_encoder_roundtrip_with_projection_decoder() {
    let mut enc = projection_encoder(4).unwrap();
    let mut dec =
        projection::Decoder::new(SampleRate::Hz48000, enc.layout(), &enc.demixing_matrix())
            .unwrap();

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
    let len_i16 = enc.encode(&pcm_i16, &mut packet).unwrap();
    assert!(len_i16 > 0);

    let mut out = vec![0i16; frame_size * 4];
    let dec_i16 = dec
        .decode(Input::Packet(&packet[..len_i16]), &mut out)
        .unwrap();
    assert_eq!(dec_i16, frame_size);
    assert!(out.iter().any(|&x| x != 0));

    let len_f32 = enc.encode_float(&pcm_f32, &mut packet).unwrap();
    assert!(len_f32 > 0);
    let len_i24 = enc.encode24(&pcm_i24, &mut packet).unwrap();
    assert!(len_i24 > 0);
}
