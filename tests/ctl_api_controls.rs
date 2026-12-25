#[cfg(any(feature = "qext", feature = "osce"))]
use opurs::Encoder;
#[cfg(feature = "qext")]
use opurs::Qext;
use opurs::{
    Application, Bandwidth, Channels, Decoder, Extensions, SampleRate,
    multistream::{self, Layout, MappingFamily},
    projection,
};
#[cfg(feature = "osce")]
use opurs::{Bitrate, Complexity, Input, OsceBwe};

fn make_projection_decoder_for(sample_rate: SampleRate) -> projection::Decoder {
    let enc = projection::Encoder::new(
        sample_rate,
        4,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder create");
    projection::Decoder::new(sample_rate, enc.layout(), &enc.demixing_matrix())
        .expect("projection decoder create")
}

fn make_mono_ms_decoder() -> multistream::Decoder {
    let layout = Layout::new(1, 0, &[0]).expect("layout");
    multistream::Decoder::new(SampleRate::Hz48000, &layout).expect("ms decoder create")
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
fn encode_silk_packet(pcm: &[i16]) -> Vec<u8> {
    let mut enc = Encoder::new(
        SampleRate::Hz48000,
        Channels::Mono,
        Application::RestrictedSilk,
    )
    .expect("encoder create");
    enc.set_bitrate(Bitrate::try_from(20_000).unwrap());
    enc.set_complexity(Complexity::try_from(10).unwrap());
    let mut packet = vec![0u8; 2000];
    let len = enc
        .encode(pcm, &mut packet)
        .expect("single-stream encode failed");
    assert!(len > 0, "single-stream encode returned zero");
    packet.truncate(len);
    packet
}

#[cfg(feature = "osce")]
fn decode_single_osce(packet: &[u8], bwe: OsceBwe) -> (usize, Vec<i16>, u32) {
    let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder create");
    dec.set_complexity(Complexity::try_from(10).unwrap());
    dec.set_osce_bwe(bwe);
    let mut pcm = vec![0i16; 960];
    let ret = dec.decode(Input::Packet(packet), &mut pcm).unwrap();
    (ret, pcm, dec.final_range())
}

#[cfg(feature = "osce")]
fn decode_ms_osce(packet: &[u8], bwe: OsceBwe) -> (usize, Vec<i16>, u32) {
    let mut dec = make_mono_ms_decoder();
    dec.set_complexity(Complexity::try_from(10).unwrap());
    dec.stream_mut(0).unwrap().set_osce_bwe(bwe);
    let mut pcm = vec![0i16; 960];
    let ret = dec.decode(Input::Packet(packet), &mut pcm).unwrap();
    (ret, pcm, dec.final_range())
}

#[cfg(feature = "osce")]
#[test]
fn osce_bwe_controls_roundtrip_on_all_decoder_types() {
    let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder create");
    assert_eq!(dec.osce_bwe(), OsceBwe::Disabled);
    dec.set_osce_bwe(OsceBwe::Enabled);
    assert_eq!(dec.osce_bwe(), OsceBwe::Enabled);
    dec.set_osce_bwe(OsceBwe::Disabled);
    assert_eq!(dec.osce_bwe(), OsceBwe::Disabled);

    let mut ms_dec = make_mono_ms_decoder();
    assert_eq!(ms_dec.stream(0).unwrap().osce_bwe(), OsceBwe::Disabled);
    ms_dec.stream_mut(0).unwrap().set_osce_bwe(OsceBwe::Enabled);
    assert_eq!(ms_dec.stream(0).unwrap().osce_bwe(), OsceBwe::Enabled);
    ms_dec
        .stream_mut(0)
        .unwrap()
        .set_osce_bwe(OsceBwe::Disabled);
    assert_eq!(ms_dec.stream(0).unwrap().osce_bwe(), OsceBwe::Disabled);

    let enc = projection::Encoder::new(
        SampleRate::Hz48000,
        4,
        MappingFamily::AmbisonicsProjection,
        Application::RestrictedLowDelay,
    )
    .expect("projection encoder create");
    let mut proj_dec =
        projection::Decoder::new(SampleRate::Hz48000, enc.layout(), &enc.demixing_matrix())
            .expect("projection decoder create");
    assert_eq!(proj_dec.stream(0).unwrap().osce_bwe(), OsceBwe::Disabled);
    proj_dec
        .stream_mut(0)
        .unwrap()
        .set_osce_bwe(OsceBwe::Enabled);
    assert_eq!(proj_dec.stream(0).unwrap().osce_bwe(), OsceBwe::Enabled);
    proj_dec
        .stream_mut(0)
        .unwrap()
        .set_osce_bwe(OsceBwe::Disabled);
    assert_eq!(proj_dec.stream(0).unwrap().osce_bwe(), OsceBwe::Disabled);
}

#[cfg(all(feature = "osce", not(feature = "builtin-weights")))]
#[test]
fn osce_bwe_without_models_keeps_the_output() {
    let packet = encode_silk_packet(&mono_pcm_20ms_48k(1));
    for decode in [decode_single_osce, decode_ms_osce] {
        let (len, pcm, final_range) = decode(&packet, OsceBwe::Enabled);
        assert!(pcm.iter().any(|&sample| sample != 0), "silent output");
        assert_eq!(
            (len, pcm, final_range),
            decode(&packet, OsceBwe::Disabled),
            "the extension changed the output"
        );
    }
}

#[cfg(all(feature = "osce", feature = "builtin-weights"))]
#[test]
fn osce_bwe_runtime_decode_path_changes_output_for_silk_only_packets() {
    for seed in 1..=80u32 {
        let pcm = mono_pcm_20ms_48k(seed);

        let packet = encode_silk_packet(&pcm);

        let (ret_off_a, pcm_off_a, rng_off_a) = decode_single_osce(&packet, OsceBwe::Disabled);
        let (ret_off_b, pcm_off_b, rng_off_b) = decode_single_osce(&packet, OsceBwe::Disabled);
        let (ret_on_a, pcm_on_a, rng_on_a) = decode_single_osce(&packet, OsceBwe::Enabled);
        let (ret_on_b, pcm_on_b, rng_on_b) = decode_single_osce(&packet, OsceBwe::Enabled);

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

        let layout = Layout::new(1, 0, &[0]).expect("layout");
        let mut ms_enc = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Voip)
            .expect("ms encoder create");
        ms_enc.set_bitrate(Bitrate::try_from(8_000).unwrap());
        ms_enc.set_complexity(Complexity::try_from(10).unwrap());
        let mut ms_packet = vec![0u8; 2000];
        let ms_len = ms_enc
            .encode(&pcm, &mut ms_packet)
            .expect("multistream encode failed");
        assert!(ms_len > 0, "multistream encode returned zero");
        ms_packet.truncate(ms_len);

        let (ms_ret_off, _ms_pcm_off, ms_rng_off) = decode_ms_osce(&ms_packet, OsceBwe::Disabled);
        let (ms_ret_on, _ms_pcm_on, ms_rng_on) = decode_ms_osce(&ms_packet, OsceBwe::Enabled);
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
    let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder create");
    dec.set_extensions(Extensions::Disabled);
    dec.reset();
    assert_eq!(dec.extensions(), Extensions::Disabled);

    let mut ms_dec = make_mono_ms_decoder();
    ms_dec
        .stream_mut(0)
        .unwrap()
        .set_extensions(Extensions::Disabled);
    ms_dec.reset();
    assert_eq!(ms_dec.stream(0).unwrap().extensions(), Extensions::Disabled);

    let mut proj_dec = make_projection_decoder_for(SampleRate::Hz48000);
    proj_dec
        .stream_mut(0)
        .unwrap()
        .set_extensions(Extensions::Disabled);
    proj_dec.reset();
    assert_eq!(
        proj_dec.stream(0).unwrap().extensions(),
        Extensions::Disabled
    );
}

#[cfg(feature = "qext")]
#[test]
fn qext_is_preserved_across_reset_on_all_encoder_types() {
    let mut enc = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)
        .expect("encoder create");
    enc.set_qext(Qext::Enabled);
    enc.reset();
    assert_eq!(enc.qext(), Qext::Enabled);

    let layout = Layout::new(1, 0, &[0]).expect("layout");
    let mut ms_enc = multistream::Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)
        .expect("ms encoder create");
    ms_enc.set_qext(Qext::Enabled);
    ms_enc.reset();
    assert_eq!(ms_enc.qext(), Qext::Enabled);

    let mut proj_enc = projection::Encoder::new(
        SampleRate::Hz48000,
        4,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder create");
    proj_enc.set_qext(Qext::Enabled);
    proj_enc.reset();
    assert_eq!(proj_enc.qext(), Qext::Enabled);
}

#[cfg(feature = "osce")]
#[test]
fn osce_bwe_is_preserved_across_reset_on_all_decoder_types() {
    let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder create");
    dec.set_osce_bwe(OsceBwe::Enabled);
    dec.reset();
    assert_eq!(dec.osce_bwe(), OsceBwe::Enabled);

    let mut ms_dec = make_mono_ms_decoder();
    ms_dec.stream_mut(0).unwrap().set_osce_bwe(OsceBwe::Enabled);
    ms_dec.reset();
    assert_eq!(ms_dec.stream(0).unwrap().osce_bwe(), OsceBwe::Enabled);

    let mut proj_dec = make_projection_decoder_for(SampleRate::Hz48000);
    proj_dec
        .stream_mut(0)
        .unwrap()
        .set_osce_bwe(OsceBwe::Enabled);
    proj_dec.reset();
    assert_eq!(proj_dec.stream(0).unwrap().osce_bwe(), OsceBwe::Enabled);
}

#[test]
fn encoders_report_the_settings_of_the_first_stream() {
    let layout = Layout::new(1, 0, &[0]).expect("layout");
    let mut multistream =
        multistream::Encoder::new(SampleRate::Hz24000, &layout, Application::Audio)
            .expect("ms encoder create");
    multistream.set_max_bandwidth(Bandwidth::Wideband);
    assert_eq!(multistream.sample_rate(), SampleRate::Hz24000);
    assert_eq!(multistream.max_bandwidth(), Bandwidth::Wideband);

    let mut projection = projection::Encoder::new(
        SampleRate::Hz24000,
        4,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder create");
    projection.set_max_bandwidth(Bandwidth::Wideband);
    assert_eq!(projection.max_bandwidth(), Bandwidth::Wideband);
    let first = projection.stream(0).expect("a projection has streams");
    assert_eq!(first.max_bandwidth(), Bandwidth::Wideband);
    assert!(projection.stream(4).is_none());
}
