use opurs::{
    Application, Error, Input, SampleRate,
    multistream::{self, Layout},
    projection::{self, DemixingMatrix},
};

fn identity_demixing_matrix_le(channels: i32) -> DemixingMatrix {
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
    DemixingMatrix::new(&bytes, 0)
}

fn stereo_layout() -> Layout {
    Layout::new(1, 1, &[0, 1]).unwrap()
}

#[test]
fn projection_decoder_create_rejects_wrong_matrix_size() {
    let matrix = DemixingMatrix::new(&[0u8; 2], 0);
    let err = projection::Decoder::new(SampleRate::Hz48000, &stereo_layout(), &matrix)
        .err()
        .expect("create should fail on bad matrix size");
    assert_eq!(err, Error::BadArg);
}

#[test]
fn projection_decoder_identity_matrix_matches_expected_fixed_point_mix() {
    let mut enc =
        multistream::Encoder::new(SampleRate::Hz48000, &stereo_layout(), Application::Audio)
            .unwrap();
    let matrix = identity_demixing_matrix_le(2);
    let mut proj_dec =
        projection::Decoder::new(SampleRate::Hz48000, &stereo_layout(), &matrix).unwrap();
    let mut ms_dec = multistream::Decoder::new(SampleRate::Hz48000, &stereo_layout()).unwrap();

    let frame_size = 960usize;
    let mut pcm = vec![0i16; frame_size * 2];
    for i in 0..frame_size {
        pcm[i * 2] = (i as i16).wrapping_mul(31);
        pcm[i * 2 + 1] = (i as i16).wrapping_mul(-17);
    }

    let mut packet = vec![0u8; 4000];
    let packet_len = enc.encode(&pcm, &mut packet).unwrap();
    assert!(packet_len > 0);
    let packet = &packet[..packet_len];

    let mut proj_out = vec![0i16; frame_size * 2];
    let mut ms_out = vec![0i16; frame_size * 2];
    let proj_ret = proj_dec
        .decode(Input::Packet(packet), &mut proj_out)
        .unwrap();
    let ms_ret = ms_dec.decode(Input::Packet(packet), &mut ms_out).unwrap();
    assert_eq!(proj_ret, ms_ret);
    for (idx, (&proj, &ms)) in proj_out.iter().zip(ms_out.iter()).enumerate() {
        // Matrix diagonal is 32767, so projection output follows
        // mapping_matrix_multiply_channel_out_short:
        // out = (32767 * sample + 16384) >> 15
        let expected = (((32767_i32 * ms as i32) + 16384) >> 15) as i16;
        assert_eq!(
            proj, expected,
            "projection output mismatch at index {idx}: projection={proj}, expected={expected}, ms={ms}"
        );
    }
}

#[test]
fn projection_decoder_identity_smoke_float_and_24bit() {
    let mut enc =
        multistream::Encoder::new(SampleRate::Hz48000, &stereo_layout(), Application::Audio)
            .unwrap();
    let matrix = identity_demixing_matrix_le(2);
    let mut proj_dec =
        projection::Decoder::new(SampleRate::Hz48000, &stereo_layout(), &matrix).unwrap();

    let frame_size = 960usize;
    let mut pcm = vec![0f32; frame_size * 2];
    for i in 0..frame_size {
        let t = i as f32 / frame_size as f32;
        pcm[i * 2] = (t * core::f32::consts::TAU).sin() * 0.3;
        pcm[i * 2 + 1] = (t * core::f32::consts::PI * 3.0).sin() * 0.2;
    }

    let mut packet = vec![0u8; 4000];
    let packet_len = enc.encode_float(&pcm, &mut packet).unwrap();
    assert!(packet_len > 0);
    let packet = &packet[..packet_len];

    let mut out_f32 = vec![0f32; frame_size * 2];
    let ret_f32 = proj_dec
        .decode_float(Input::Packet(packet), &mut out_f32)
        .unwrap();
    assert_eq!(ret_f32, frame_size);
    assert!(out_f32.iter().any(|&x| x != 0.0));

    let mut out_i32 = vec![0i32; frame_size * 2];
    let ret_i32 = proj_dec
        .decode24(Input::Packet(packet), &mut out_i32)
        .unwrap();
    assert_eq!(ret_i32, frame_size);
    assert!(out_i32.iter().any(|&x| x != 0));
}
