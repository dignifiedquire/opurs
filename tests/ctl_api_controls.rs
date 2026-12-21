#[cfg(feature = "osce")]
use opurs::Bitrate;
use opurs::{
    Application, Channels, OpusDecoder, OpusMSDecoder, OpusProjectionDecoder,
    OpusProjectionEncoder, SampleRate,
};
#[cfg(any(feature = "qext", feature = "osce"))]
use opurs::{OpusEncoder, OpusMSEncoder};

fn make_projection_decoder_for(sample_rate: SampleRate) -> OpusProjectionDecoder {
    let mut streams = 0;
    let mut coupled_streams = 0;
    let enc = OpusProjectionEncoder::new(
        sample_rate,
        4,
        3,
        &mut streams,
        &mut coupled_streams,
        Application::Audio,
    )
    .expect("projection encoder create");
    let mut demixing = vec![0u8; enc.demixing_matrix_size() as usize];
    enc.copy_demixing_matrix(&mut demixing)
        .expect("copy demixing matrix");
    OpusProjectionDecoder::new(sample_rate, 4, streams, coupled_streams, &demixing)
        .expect("projection decoder create")
}

#[cfg(feature = "osce")]
fn mono_pcm_20ms_48k(seed: u32) -> Vec<i16> {
    (0..960usize)
        .map(|i| {
            let x = seed
                .wrapping_mul(747796405)
                .wrapping_add((i as u32).wrapping_mul(2891336453));
            ((x >> 11) as i16).wrapping_sub(12288)
        })
        .collect()
}

#[cfg(feature = "osce")]
fn decode_single_osce(packet: &[u8], enable_osce_bwe: bool) -> (usize, Vec<i16>, u32) {
    let mut dec = OpusDecoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder create");
    dec.set_complexity(10).expect("set complexity");
    dec.set_osce_bwe(enable_osce_bwe);
    let mut pcm = vec![0i16; 960];
    let ret = dec.decode(packet, &mut pcm, 960, false).unwrap();
    (ret, pcm, dec.final_range())
}

#[cfg(feature = "osce")]
fn decode_ms_osce(packet: &[u8], enable_osce_bwe: bool) -> (usize, Vec<i16>, u32) {
    let mut dec =
        OpusMSDecoder::new(SampleRate::Hz48000, 1, 1, 0, &[0]).expect("ms decoder create");
    dec.set_complexity(10).expect("set complexity");
    dec.set_osce_bwe(enable_osce_bwe);
    let mut pcm = vec![0i16; 960];
    let ret = dec.decode(packet, &mut pcm, 960, false).unwrap();
    (ret, pcm, dec.final_range())
}

#[cfg(feature = "osce")]
#[test]
fn osce_bwe_controls_roundtrip_on_all_decoder_types() {
    let mut dec = OpusDecoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder create");
    assert!(!dec.osce_bwe());
    dec.set_osce_bwe(true);
    assert!(dec.osce_bwe());
    dec.set_osce_bwe(false);
    assert!(!dec.osce_bwe());

    let mut ms_dec =
        OpusMSDecoder::new(SampleRate::Hz48000, 1, 1, 0, &[0]).expect("ms decoder create");
    assert!(!ms_dec.osce_bwe());
    ms_dec.set_osce_bwe(true);
    assert!(ms_dec.osce_bwe());
    ms_dec.set_osce_bwe(false);
    assert!(!ms_dec.osce_bwe());

    let mut streams = 0;
    let mut coupled_streams = 0;
    let enc = OpusProjectionEncoder::new(
        SampleRate::Hz48000,
        4,
        3,
        &mut streams,
        &mut coupled_streams,
        Application::LowDelay,
    )
    .expect("projection encoder create");
    let mut demixing = vec![0u8; enc.demixing_matrix_size() as usize];
    enc.copy_demixing_matrix(&mut demixing)
        .expect("copy demixing matrix");
    let mut proj_dec =
        OpusProjectionDecoder::new(SampleRate::Hz48000, 4, streams, coupled_streams, &demixing)
            .expect("projection decoder create");
    assert!(!proj_dec.osce_bwe());
    proj_dec.set_osce_bwe(true);
    assert!(proj_dec.osce_bwe());
    proj_dec.set_osce_bwe(false);
    assert!(!proj_dec.osce_bwe());
}

#[cfg(feature = "osce")]
#[test]
fn osce_bwe_runtime_decode_path_changes_output_for_silk_only_packets() {
    for seed in 1..=80u32 {
        let pcm = mono_pcm_20ms_48k(seed);

        let mut enc = OpusEncoder::new(
            SampleRate::Hz48000,
            Channels::Mono,
            Application::RestrictedSilk,
        )
        .expect("encoder create");
        enc.set_bitrate(Bitrate::Bits(20_000));
        enc.set_complexity(10).expect("set complexity");
        let mut packet = vec![0u8; 2000];
        let len = enc
            .encode(&pcm, &mut packet)
            .expect("single-stream encode failed");
        assert!(len > 0, "single-stream encode returned zero");
        packet.truncate(len);

        let (ret_off_a, pcm_off_a, rng_off_a) = decode_single_osce(&packet, false);
        let (ret_off_b, pcm_off_b, rng_off_b) = decode_single_osce(&packet, false);
        let (ret_on_a, pcm_on_a, rng_on_a) = decode_single_osce(&packet, true);
        let (ret_on_b, pcm_on_b, rng_on_b) = decode_single_osce(&packet, true);

        assert_eq!(ret_off_a, 960);
        assert_eq!(ret_off_b, 960);
        assert_eq!(ret_on_a, 960);
        assert_eq!(ret_on_b, 960);

        assert_eq!(
            pcm_off_a, pcm_off_b,
            "osce off decode should be deterministic"
        );
        assert_eq!(
            rng_off_a, rng_off_b,
            "osce off final range should be deterministic"
        );
        assert_eq!(pcm_on_a, pcm_on_b, "osce on decode should be deterministic");
        assert_eq!(
            rng_on_a, rng_on_b,
            "osce on final range should be deterministic"
        );
        assert_eq!(
            rng_off_a, rng_on_a,
            "osce toggle should not affect entropy final range"
        );

        let mut ms_enc = OpusMSEncoder::new(SampleRate::Hz48000, 1, 1, 0, &[0], Application::Voip)
            .expect("ms encoder create");
        ms_enc.set_bitrate(Bitrate::Bits(8_000));
        ms_enc.set_complexity(10).expect("set complexity");
        let mut ms_packet = vec![0u8; 2000];
        let ms_len = ms_enc
            .encode(&pcm, 960, &mut ms_packet)
            .expect("multistream encode failed");
        assert!(ms_len > 0, "multistream encode returned zero");
        ms_packet.truncate(ms_len);

        let (ms_ret_off, _ms_pcm_off, ms_rng_off) = decode_ms_osce(&ms_packet, false);
        let (ms_ret_on, _ms_pcm_on, ms_rng_on) = decode_ms_osce(&ms_packet, true);
        assert_eq!(ms_ret_off, 960);
        assert_eq!(ms_ret_on, 960);
        assert_eq!(
            ms_rng_off, ms_rng_on,
            "multistream osce toggle should not affect entropy final range"
        );

        if pcm_off_a != pcm_on_a {
            return;
        }
    }

    panic!("failed to observe OSCE BWE decode-path effect on single-stream SILK-only packets");
}

#[test]
fn ignore_extensions_is_preserved_across_reset_on_all_decoder_types() {
    let mut dec = OpusDecoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder create");
    let before_dec = !dec.ignore_extensions();
    dec.set_ignore_extensions(before_dec);
    dec.reset();
    assert_eq!(dec.ignore_extensions(), before_dec);

    let mut ms_dec =
        OpusMSDecoder::new(SampleRate::Hz48000, 1, 1, 0, &[0]).expect("ms decoder create");
    let before_ms = !ms_dec.ignore_extensions();
    ms_dec.set_ignore_extensions(before_ms);
    ms_dec.reset();
    assert_eq!(ms_dec.ignore_extensions(), before_ms);

    let mut proj_dec = make_projection_decoder_for(SampleRate::Hz48000);
    let before_proj = !proj_dec.ignore_extensions();
    proj_dec.set_ignore_extensions(before_proj);
    proj_dec.reset();
    assert_eq!(proj_dec.ignore_extensions(), before_proj);
}

#[cfg(feature = "qext")]
#[test]
fn qext_is_preserved_across_reset_on_all_encoder_types() {
    let mut enc = OpusEncoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)
        .expect("encoder create");
    let before_enc = !enc.qext();
    enc.set_qext(before_enc);
    enc.reset();
    assert_eq!(enc.qext(), before_enc);

    let mut ms_enc = OpusMSEncoder::new(SampleRate::Hz48000, 1, 1, 0, &[0], Application::Audio)
        .expect("ms encoder create");
    let before_ms = !ms_enc.qext();
    ms_enc.set_qext(before_ms);
    ms_enc.reset();
    assert_eq!(ms_enc.qext(), before_ms);

    let mut streams = 0;
    let mut coupled_streams = 0;
    let mut proj_enc = OpusProjectionEncoder::new(
        SampleRate::Hz48000,
        4,
        3,
        &mut streams,
        &mut coupled_streams,
        Application::Audio,
    )
    .expect("projection encoder create");
    let mut default_streams = 0;
    let mut default_coupled_streams = 0;
    let default_proj_enc = OpusProjectionEncoder::new(
        SampleRate::Hz48000,
        4,
        3,
        &mut default_streams,
        &mut default_coupled_streams,
        Application::Audio,
    )
    .expect("projection encoder create");
    let before_proj = !default_proj_enc.qext();
    proj_enc.set_qext(before_proj);
    proj_enc.reset();
    assert_eq!(proj_enc.qext(), before_proj);
}

#[cfg(feature = "osce")]
#[test]
fn osce_bwe_is_preserved_across_reset_on_all_decoder_types() {
    let mut dec = OpusDecoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder create");
    let before_dec = !dec.osce_bwe();
    dec.set_osce_bwe(before_dec);
    dec.reset();
    assert_eq!(dec.osce_bwe(), before_dec);

    let mut ms_dec =
        OpusMSDecoder::new(SampleRate::Hz48000, 1, 1, 0, &[0]).expect("ms decoder create");
    let before_ms = !ms_dec.osce_bwe();
    ms_dec.set_osce_bwe(before_ms);
    ms_dec.reset();
    assert_eq!(ms_dec.osce_bwe(), before_ms);

    let mut proj_dec = make_projection_decoder_for(SampleRate::Hz48000);
    let before_proj = !proj_dec.osce_bwe();
    proj_dec.set_osce_bwe(before_proj);
    proj_dec.reset();
    assert_eq!(proj_dec.osce_bwe(), before_proj);
}
