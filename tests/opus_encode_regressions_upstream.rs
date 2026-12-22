//! Upstream encode regression tests, ported from C.
//!
//! Upstream C: `tests/opus_encode_regressions.c`

mod test_common;

use opurs::{
    Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, InbandFec, LsbDepth, OpusEncoder,
    OpusMSEncoder, OpusProjectionEncoder, PacketLoss, PhaseInversion, Prediction, RateControl,
    SampleRate, Signal,
};
use rand_core::Rng;
use test_common::TestRng;

fn identity_mapping(channels: usize) -> Vec<u8> {
    (0..channels).map(|i| i as u8).collect()
}

fn patterned_pcm_i16(samples: usize, seed: u32) -> Vec<i16> {
    let mut rng = TestRng::from_iseed(seed);
    let mut out = vec![0i16; samples];
    for sample in &mut out {
        *sample = ((rng.next_u32() >> 16) as i16).wrapping_sub(16384);
    }
    out
}

fn mostly_constant_pcm_i16(samples: usize, base: i16, seed: u32) -> Vec<i16> {
    let mut out = vec![base; samples];
    let noise = patterned_pcm_i16(samples, seed);
    for (dst, n) in out.iter_mut().zip(noise) {
        *dst = dst.wrapping_add(n.wrapping_rem(256));
    }
    out
}

/// Upstream C: tests/opus_encode_regressions.c:mscbr_encode_fail10
#[test]
fn regression_mscbr_encode_fail10() {
    let mapping = identity_mapping(255);
    let mut enc = OpusMSEncoder::new(
        SampleRate::Hz8000,
        255,
        254,
        1,
        &mapping,
        Application::RestrictedLowDelay,
    )
    .expect("multistream encoder create failed");

    enc.set_signal(Some(Signal::Voice));
    enc.set_rate_control(RateControl::Cbr);
    enc.set_prediction(Prediction::Enabled);
    let _ = enc.set_force_channels(Some(Channels::Stereo));
    enc.set_phase_inversion(PhaseInversion::Disabled);
    enc.set_dtx(Dtx::Enabled);
    enc.set_complexity(Complexity::try_from(2).unwrap());
    enc.set_max_bandwidth(Bandwidth::Narrowband);
    enc.set_bandwidth(None);
    enc.set_lsb_depth(LsbDepth::try_from(14).unwrap());
    enc.set_inband_fec(InbandFec::Disabled);
    enc.set_packet_loss_perc(PacketLoss::try_from(57).unwrap());
    enc.set_bitrate(Bitrate::BitsPerSecond(3_642_675));

    let pcm = vec![0i16; 20 * 255];
    let mut data = vec![0u8; 627_300];
    let data_len = enc.encode(&pcm, 20, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected positive packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:mscbr_encode_fail
#[test]
fn regression_mscbr_encode_fail() {
    let mapping = identity_mapping(192);
    let mut enc = OpusMSEncoder::new(
        SampleRate::Hz8000,
        192,
        189,
        3,
        &mapping,
        Application::RestrictedLowDelay,
    )
    .expect("multistream encoder create failed");

    enc.set_signal(Some(Signal::Music));
    enc.set_rate_control(RateControl::Cbr);
    enc.set_prediction(Prediction::Enabled);
    let _ = enc.set_force_channels(None);
    enc.set_phase_inversion(PhaseInversion::Enabled);
    enc.set_dtx(Dtx::Disabled);
    enc.set_complexity(Complexity::try_from(0).unwrap());
    enc.set_max_bandwidth(Bandwidth::Mediumband);
    enc.set_bandwidth(None);
    enc.set_lsb_depth(LsbDepth::try_from(8).unwrap());
    enc.set_inband_fec(InbandFec::Disabled);
    enc.set_packet_loss_perc(PacketLoss::try_from(0).unwrap());
    enc.set_bitrate(Bitrate::BitsPerSecond(15_360));

    let pcm = vec![0i16; 20 * 192];
    let mut data = vec![0u8; 472_320];
    let data_len = enc.encode(&pcm, 20, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected positive packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:analysis_overflow
#[test]
fn regression_analysis_overflow() {
    let mut enc = OpusEncoder::new(SampleRate::Hz16000, Channels::Stereo, Application::Audio)
        .expect("encoder create failed");
    enc.set_complexity(Complexity::try_from(10).unwrap());

    let pcm = vec![1e9f32; 320 * 2];
    let mut data = [0u8; 200];
    let data_len = enc
        .encode_float(&pcm, &mut data)
        .expect("encode_float failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected positive packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:projection_overflow2
#[test]
fn regression_projection_overflow2() {
    let mut streams = 0i32;
    let mut coupled_streams = 0i32;
    let mut enc = OpusProjectionEncoder::new(
        SampleRate::Hz12000,
        9,
        3,
        &mut streams,
        &mut coupled_streams,
        Application::RestrictedLowDelay,
    )
    .expect("projection encoder create failed");

    let mut pcm = vec![2e34f32; 30 * 9];
    let n = pcm.len();
    pcm[n - 2] = 0.0;
    pcm[n - 1] = -8e9;
    let mut data = [0u8; 480];
    let data_len = enc
        .encode_float(&pcm, 30, &mut data)
        .expect("encode_float failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected positive packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:projection_overflow3
#[test]
fn regression_projection_overflow3() {
    let mut streams = 0i32;
    let mut coupled_streams = 0i32;
    let mut enc = OpusProjectionEncoder::new(
        SampleRate::Hz24000,
        4,
        3,
        &mut streams,
        &mut coupled_streams,
        Application::Audio,
    )
    .expect("projection encoder create failed");

    let mut pcm = vec![-1e38f32; 60 * 4];
    let mut data = [0u8; 500];
    let data_len = enc
        .encode_float(&pcm, 60, &mut data)
        .expect("encode_float failed");
    assert!(
        data_len >= 5 && data_len <= data.len(),
        "expected packet length in [5, {}], got {data_len}",
        data.len()
    );

    pcm.fill(1e38f32);
    let data_len = enc
        .encode_float(&pcm, 60, &mut data)
        .expect("encode_float failed");
    assert!(
        data_len >= 5 && data_len <= data.len(),
        "expected packet length in [5, {}], got {data_len}",
        data.len()
    );
}

/// Upstream C: tests/opus_encode_regressions.c:qext_stereo_overflow
#[cfg(feature = "qext")]
#[test]
fn regression_qext_stereo_overflow() {
    let mut enc = OpusEncoder::new(
        SampleRate::Hz96000,
        Channels::Stereo,
        Application::RestrictedLowDelay,
    )
    .expect("encoder create failed");

    let pcm = vec![32767i16; 11_520 * 2];
    let mut data = [0u8; 2000];
    let data_len = enc.encode(&pcm, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected positive packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:qext_repacketize_fail
#[cfg(feature = "qext")]
#[test]
fn regression_qext_repacketize_fail() {
    let mut enc = OpusEncoder::new(SampleRate::Hz16000, Channels::Mono, Application::Voip)
        .expect("encoder create failed");
    enc.set_rate_control(RateControl::Cbr);
    enc.set_qext(opurs::Qext::Enabled);
    enc.set_bitrate(Bitrate::Max);

    let mut pcm = vec![0i16; 960];
    pcm[0] = -20_454;
    pcm[1] = -7_680;
    pcm[2] = -12_281;
    pcm[3] = -250;
    pcm[4] = -1_809;

    let mut data = [0u8; 9000];
    let data_len = enc.encode(&pcm, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected positive packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:celt_ec_internal_error
#[test]
fn regression_celt_ec_internal_error() {
    let mut streams = 0i32;
    let mut coupled_streams = 0i32;
    let mut mapping = vec![0u8; 1];
    let mut enc = OpusMSEncoder::create_surround(
        SampleRate::Hz16000,
        1,
        1,
        &mut streams,
        &mut coupled_streams,
        &mut mapping,
        Application::Voip,
    )
    .expect("surround encoder create failed");

    enc.set_signal(Some(Signal::Music));
    enc.set_rate_control(RateControl::Cbr);
    enc.set_prediction(Prediction::Disabled);
    enc.set_phase_inversion(PhaseInversion::Enabled);
    enc.set_dtx(Dtx::Disabled);
    enc.set_complexity(Complexity::try_from(0).unwrap());
    enc.set_max_bandwidth(Bandwidth::Narrowband);
    enc.set_bandwidth(None);
    enc.set_lsb_depth(LsbDepth::try_from(8).unwrap());
    enc.set_inband_fec(InbandFec::Disabled);
    enc.set_packet_loss_perc(PacketLoss::try_from(0).unwrap());
    enc.set_bitrate(Bitrate::Auto);

    let mut data = vec![0u8; 2460];
    let pcm0 = patterned_pcm_i16(320, 0x1234_5678);
    let data_len = enc
        .encode(&pcm0, 320, &mut data)
        .expect("first encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "first encode expected packet length in range, got {data_len}"
    );

    for idx in 0..4u32 {
        enc.set_signal(Some(Signal::Music));
        enc.set_rate_control(RateControl::Cbr);
        enc.set_prediction(Prediction::Disabled);
        enc.set_phase_inversion(PhaseInversion::Enabled);
        enc.set_dtx(Dtx::Enabled);
        enc.set_complexity(Complexity::try_from(10).unwrap());
        enc.set_max_bandwidth(Bandwidth::Fullband);
        enc.set_bandwidth(Some(Bandwidth::Fullband));
        enc.set_lsb_depth(LsbDepth::try_from(18).unwrap());
        enc.set_inband_fec(InbandFec::Enabled);
        enc.set_packet_loss_perc(PacketLoss::try_from(90).unwrap());
        enc.set_bitrate(Bitrate::BitsPerSecond(280_130));

        let mut pcm = mostly_constant_pcm_i16(160, -9510, 0xABCD_0000u32.wrapping_add(idx));
        if !pcm.is_empty() {
            let mid = pcm.len() / 2;
            pcm[mid] = 25_600;
        }
        let data_len = enc
            .encode(&pcm, 160, &mut data)
            .expect("iteration encode failed");
        assert!(
            data_len > 0 && data_len <= data.len(),
            "iteration {idx} encode expected packet length in range, got {data_len}"
        );
    }

    enc.set_signal(Some(Signal::Voice));
    enc.set_rate_control(RateControl::Cbr);
    enc.set_prediction(Prediction::Disabled);
    enc.set_phase_inversion(PhaseInversion::Disabled);
    enc.set_dtx(Dtx::Enabled);
    enc.set_complexity(Complexity::try_from(0).unwrap());
    enc.set_max_bandwidth(Bandwidth::Narrowband);
    enc.set_bandwidth(None);
    enc.set_lsb_depth(LsbDepth::try_from(12).unwrap());
    enc.set_inband_fec(InbandFec::Disabled);
    enc.set_packet_loss_perc(PacketLoss::try_from(41).unwrap());
    enc.set_bitrate(Bitrate::BitsPerSecond(21_425));
    let pcm_last = patterned_pcm_i16(40, 0xCAFE_BABE);
    let data_len = enc
        .encode(&pcm_last, 40, &mut data)
        .expect("final encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "final encode expected packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:surround_analysis_uninit
#[test]
fn regression_surround_analysis_uninit() {
    let mut streams = 0i32;
    let mut coupled_streams = 0i32;
    let mut mapping = vec![0u8; 3];
    let mut enc = OpusMSEncoder::create_surround(
        SampleRate::Hz24000,
        3,
        1,
        &mut streams,
        &mut coupled_streams,
        &mut mapping,
        Application::Audio,
    )
    .expect("surround encoder create failed");

    enc.set_signal(Some(Signal::Voice));
    enc.set_rate_control(RateControl::ConstrainedVbr);
    enc.set_prediction(Prediction::Enabled);
    let _ = enc.set_force_channels(None);
    enc.set_phase_inversion(PhaseInversion::Enabled);
    enc.set_dtx(Dtx::Disabled);
    enc.set_complexity(Complexity::try_from(0).unwrap());
    enc.set_max_bandwidth(Bandwidth::Narrowband);
    enc.set_bandwidth(Some(Bandwidth::Narrowband));
    enc.set_lsb_depth(LsbDepth::try_from(8).unwrap());
    enc.set_inband_fec(InbandFec::Enabled);
    enc.set_bitrate(Bitrate::BitsPerSecond(84_315));

    let mut data = vec![0u8; 7380];
    let pcm0 = patterned_pcm_i16(960 * 3, 0x00C0_FFEE);
    let data_len = enc
        .encode(&pcm0, 960, &mut data)
        .expect("first encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "first encode expected packet length in range, got {data_len}"
    );

    enc.set_signal(Some(Signal::Music));
    enc.set_rate_control(RateControl::Vbr);
    enc.set_prediction(Prediction::Disabled);
    let _ = enc.set_force_channels(None);
    enc.set_phase_inversion(PhaseInversion::Disabled);
    enc.set_dtx(Dtx::Enabled);
    enc.set_complexity(Complexity::try_from(6).unwrap());
    enc.set_max_bandwidth(Bandwidth::Narrowband);
    enc.set_bandwidth(None);
    enc.set_lsb_depth(LsbDepth::try_from(9).unwrap());
    enc.set_inband_fec(InbandFec::Enabled);
    enc.set_packet_loss_perc(PacketLoss::try_from(5).unwrap());
    enc.set_bitrate(Bitrate::BitsPerSecond(775_410));

    let pcm1 = mostly_constant_pcm_i16(1440 * 3, -13365, 0x0BAD_F00D);
    let data_len = enc
        .encode(&pcm1, 1440, &mut data)
        .expect("second encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "second encode expected packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:projection_overflow
#[cfg(not(feature = "qext"))]
#[test]
fn regression_projection_overflow() {
    // Without qext, 96000 Hz is not a valid SampleRate variant
    assert!(
        SampleRate::try_from(96000).is_err(),
        "96000 Hz should be rejected without qext"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:projection_overflow
#[cfg(feature = "qext")]
#[test]
fn regression_projection_overflow() {
    let mut streams = 0i32;
    let mut coupled_streams = 0i32;
    let mut enc = OpusProjectionEncoder::new(
        SampleRate::Hz96000,
        36,
        3,
        &mut streams,
        &mut coupled_streams,
        Application::Audio,
    )
    .expect("projection encoder create failed");
    enc.set_qext(opurs::Qext::Enabled);

    let pcm = patterned_pcm_i16(1920 * 36, 0xDEAD_BEEF);
    let mut data = vec![0u8; 10_000];
    let data_len = enc.encode(&pcm, 1920, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:projection_overflow4
#[cfg(feature = "qext")]
#[test]
fn regression_projection_overflow4() {
    let mut streams = 0i32;
    let mut coupled_streams = 0i32;
    let mut enc = OpusProjectionEncoder::new(
        SampleRate::Hz96000,
        36,
        3,
        &mut streams,
        &mut coupled_streams,
        Application::Audio,
    )
    .expect("projection encoder create failed");
    enc.set_qext(opurs::Qext::Enabled);
    enc.set_bitrate(Bitrate::BitsPerSecond(256_000));

    let pcm = mostly_constant_pcm_i16(480 * 36, -32640, 0xBADC_0FFE);
    let mut data = vec![0u8; 1000];
    let data_len = enc.encode(&pcm, 480, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:qext_dred_combination
#[cfg(all(feature = "qext", feature = "dred"))]
#[test]
fn regression_qext_dred_combination() {
    let mut streams = 0i32;
    let mut coupled_streams = 0i32;
    let mut mapping = vec![0u8; 5];
    let mut enc = OpusMSEncoder::create_surround(
        SampleRate::Hz16000,
        5,
        1,
        &mut streams,
        &mut coupled_streams,
        &mut mapping,
        Application::Voip,
    )
    .expect("surround encoder create failed");
    enc.set_complexity(Complexity::try_from(3).unwrap());
    enc.set_packet_loss_perc(PacketLoss::try_from(12).unwrap());
    enc.set_qext(opurs::Qext::Enabled);
    if let Ok(stream_enc) = enc.encoder_state_mut(0) {
        stream_enc.set_dred_duration(opurs::DredDuration::try_from(103).unwrap());
    }
    enc.set_bitrate(Bitrate::BitsPerSecond(755_850));

    let mut pcm = mostly_constant_pcm_i16(320 * 5, -2057, 0xA11C_E55E);
    if pcm.len() >= 25 {
        pcm[0] = 0;
        pcm[1] = 1;
        pcm[2] = 15934;
        pcm[3] = -128;
        pcm[4] = -194;
        pcm[10] = 15872;
        pcm[24] = -2057;
    }
    let mut data = vec![0u8; 2560];
    let data_len = enc.encode(&pcm, 320, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected packet length in range, got {data_len}"
    );
}
