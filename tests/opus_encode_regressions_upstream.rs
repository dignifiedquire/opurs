//! Upstream encode regression tests, ported from C.
//!
//! Upstream C: `tests/opus_encode_regressions.c`

mod test_common;

use opurs::{
    Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, Encoder, InbandFec, LsbDepth,
    PacketLoss, PhaseInversion, Prediction, RateControl, SampleRate, Signal,
    multistream::{self, Layout, MappingFamily},
    projection,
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
    let layout = Layout::new(254, 1, &identity_mapping(255)).expect("layout");
    let mut enc =
        multistream::Encoder::new(SampleRate::Hz8000, &layout, Application::RestrictedLowDelay)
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
    enc.set_packet_loss(PacketLoss::try_from(57).unwrap());
    enc.set_bitrate(Bitrate::try_from(3_642_675).unwrap());

    let pcm = vec![0i16; 20 * 255];
    let mut data = vec![0u8; 627_300];
    let data_len = enc.encode(&pcm, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected positive packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:mscbr_encode_fail
#[test]
fn regression_mscbr_encode_fail() {
    let layout = Layout::new(189, 3, &identity_mapping(192)).expect("layout");
    let mut enc =
        multistream::Encoder::new(SampleRate::Hz8000, &layout, Application::RestrictedLowDelay)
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
    enc.set_packet_loss(PacketLoss::try_from(0).unwrap());
    enc.set_bitrate(Bitrate::try_from(15_360).unwrap());

    let pcm = vec![0i16; 20 * 192];
    let mut data = vec![0u8; 472_320];
    let data_len = enc.encode(&pcm, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected positive packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:analysis_overflow
#[test]
fn regression_analysis_overflow() {
    let mut enc = Encoder::new(SampleRate::Hz16000, Channels::Stereo, Application::Audio)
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
    let mut enc = projection::Encoder::new(
        SampleRate::Hz12000,
        9,
        MappingFamily::AmbisonicsProjection,
        Application::RestrictedLowDelay,
    )
    .expect("projection encoder create failed");

    let mut pcm = vec![2e34f32; 30 * 9];
    let n = pcm.len();
    pcm[n - 2] = 0.0;
    pcm[n - 1] = -8e9;
    let mut data = [0u8; 480];
    let data_len = enc
        .encode_float(&pcm, &mut data)
        .expect("encode_float failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected positive packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:projection_overflow3
#[test]
fn regression_projection_overflow3() {
    let mut enc = projection::Encoder::new(
        SampleRate::Hz24000,
        4,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder create failed");

    let mut pcm = vec![-1e38f32; 60 * 4];
    let mut data = [0u8; 500];
    let data_len = enc
        .encode_float(&pcm, &mut data)
        .expect("encode_float failed");
    assert!(
        data_len >= 5 && data_len <= data.len(),
        "expected packet length in [5, {}], got {data_len}",
        data.len()
    );

    pcm.fill(1e38f32);
    let data_len = enc
        .encode_float(&pcm, &mut data)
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
    let mut enc = Encoder::new(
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
    let mut enc = Encoder::new(SampleRate::Hz16000, Channels::Mono, Application::Voip)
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
    let mut enc = multistream::Encoder::surround(
        SampleRate::Hz16000,
        1,
        MappingFamily::Vorbis,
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
    enc.set_packet_loss(PacketLoss::try_from(0).unwrap());
    enc.set_bitrate(Bitrate::Auto);

    let mut data = vec![0u8; 2460];
    let pcm0 = patterned_pcm_i16(320, 0x1234_5678);
    let data_len = enc.encode(&pcm0, &mut data).expect("first encode failed");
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
        enc.set_packet_loss(PacketLoss::try_from(90).unwrap());
        enc.set_bitrate(Bitrate::try_from(280_130).unwrap());

        let mut pcm = mostly_constant_pcm_i16(160, -9510, 0xABCD_0000u32.wrapping_add(idx));
        if !pcm.is_empty() {
            let mid = pcm.len() / 2;
            pcm[mid] = 25_600;
        }
        let data_len = enc
            .encode(&pcm, &mut data)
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
    enc.set_packet_loss(PacketLoss::try_from(41).unwrap());
    enc.set_bitrate(Bitrate::try_from(21_425).unwrap());
    let pcm_last = patterned_pcm_i16(40, 0xCAFE_BABE);
    let data_len = enc
        .encode(&pcm_last, &mut data)
        .expect("final encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "final encode expected packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:surround_analysis_uninit
#[test]
fn regression_surround_analysis_uninit() {
    let mut enc = multistream::Encoder::surround(
        SampleRate::Hz24000,
        3,
        MappingFamily::Vorbis,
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
    enc.set_bitrate(Bitrate::try_from(84_315).unwrap());

    let mut data = vec![0u8; 7380];
    let pcm0 = patterned_pcm_i16(960 * 3, 0x00C0_FFEE);
    let data_len = enc.encode(&pcm0, &mut data).expect("first encode failed");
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
    enc.set_packet_loss(PacketLoss::try_from(5).unwrap());
    enc.set_bitrate(Bitrate::try_from(775_410).unwrap());

    let pcm1 = mostly_constant_pcm_i16(1440 * 3, -13365, 0x0BAD_F00D);
    let data_len = enc.encode(&pcm1, &mut data).expect("second encode failed");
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
    let mut enc = projection::Encoder::new(
        SampleRate::Hz96000,
        36,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder create failed");
    enc.set_qext(opurs::Qext::Enabled);

    let pcm = patterned_pcm_i16(1920 * 36, 0xDEAD_BEEF);
    let mut data = vec![0u8; 10_000];
    let data_len = enc.encode(&pcm, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:projection_overflow4
#[cfg(feature = "qext")]
#[test]
fn regression_projection_overflow4() {
    let mut enc = projection::Encoder::new(
        SampleRate::Hz96000,
        36,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder create failed");
    enc.set_qext(opurs::Qext::Enabled);
    enc.set_bitrate(Bitrate::try_from(256_000).unwrap());

    let pcm = mostly_constant_pcm_i16(480 * 36, -32640, 0xBADC_0FFE);
    let mut data = vec![0u8; 1000];
    let data_len = enc.encode(&pcm, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:projection_overflow5
#[cfg(feature = "qext")]
#[test]
fn regression_projection_overflow5() {
    use std::iter::{repeat_n, zip};

    let mut enc = projection::Encoder::new(
        SampleRate::Hz96000,
        36,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder create failed");
    enc.set_force_channels(Some(Channels::Mono)).unwrap();
    enc.set_qext(opurs::Qext::Enabled);

    let samples: [i16; 255] = [
        -31355, 0, -1, -1793, 0, 1, 0, 20560, 20608, 20560, -176, 255, 4096, 2896, 0, -2896, -4095,
        -2896, -4865, 20560, 11, 27920, 11, -20480, 244, -20240, -3852, -2896, 0, 2896, 4104, 2896,
        -3072, -13056, -2896, 0, 2896, 4096, 2896, -16896, -2896, 0, 64, 0, 6736, 4096, 2896, 0,
        -2896, -4096, -2896, 0, 2896, 4106, 2896, 0, -2896, -4096, -2896, 0, 2896, -3436, 20496,
        11, -20480, 244, 20496, 11, 4363, 20496, 11, -20480, 244, 240, -20240, -3340, 247, 20496,
        11, -20480, 244, 20527, 2896, 25600, 2816, -6145, -1, -4096, -2896, -20240, 244, 20480, 11,
        20496, 11, -20480, 1, 20735, 20560, 20563, 20560, -32688, 20560, 20608, 20560, 20608, 80,
        20608, 20560, 20484, 20560, 20608, 20560, 20675, 20560, 20608, 20560, -31408, -31355,
        -32635, -31233, -31355, 20560, 32592, 20560, 20568, 20560, -8832, 20560, -32688, 20560,
        20304, 20560, -21936, 20560, -32688, 20560, 20727, 20560, 1872, 20560, 31056, 20560,
        -32688, 20560, 20539, 20560, 20608, 20560, -32688, -176, 20608, 20560, 20496, 20560, 20608,
        20560, -32688, 20560, 20608, 20560, 20608, 20560, 20608, 20560, 20608, 20560, -32688,
        20560, 20735, 20560, 20608, 20560, 20512, 20560, 20656, 20560, 20608, 20560, 20608, 20560,
        20608, 20560, 20608, 20560, 20608, 20560, -32688, 20560, 20608, 20560, 20608, 20560, 2640,
        -32688, 1, 20480, 20560, 20608, 13108, 12345, 14645, 13106, 20608, 20560, 20608, 20560,
        20608, 20560, 20608, 20560, -5398, 20560, 20608, 20560, 20608, 20560, 20608, 20560, -176,
        20561, 20560, 20509, 20560, -32688, 20560, -12208, 20560, 336, 20560, 16464, 20560, -32688,
        20560, -2224, 20560, 80, 0, -31488, -31355, 20560, -32688, 20560, 20561, 20560, -32688,
        20560, -32688, 20560, -32688, 20560, 20608, 20560, -31408, -31355,
    ];
    let repeats: [usize; 255] = [
        13, 12, 1, 1, 41, 1, 88, 6, 2, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 7, 1, 9, 1, 6, 1, 3, 1, 1, 1, 7, 1, 7, 1, 24, 1, 4, 1, 1, 1, 18,
        1, 1, 52, 10, 1, 20, 1, 3, 1, 6, 1, 13, 1, 10, 1, 5, 1, 8, 1, 28, 1, 5, 1, 3, 1, 1, 1, 27,
        1, 3, 1, 1, 1, 2, 1, 1, 1, 25, 1, 25, 1, 2, 1, 6, 1, 4, 1, 16, 1, 16, 1, 2, 1, 2, 1, 9, 1,
        4, 1, 8, 1, 5, 1, 3, 1, 1, 1, 11, 1, 6, 1, 6, 1, 15, 1, 1, 1, 1, 27, 1, 1, 1, 1, 1, 1, 2,
        1, 2, 1, 14, 1, 7, 44, 1, 1, 1, 1, 13, 2, 1, 1, 1, 6, 1, 12, 1, 7, 1, 1, 1, 4, 1, 1, 1, 23,
        1, 3, 1, 252, 1, 120, 4, 1, 10, 1, 21, 1, 3, 1, 15, 1, 8, 1, 5, 1, 42,
    ];
    let mut pcm: Vec<i16> = zip(samples, repeats)
        .flat_map(|(x, n)| repeat_n(x, n))
        .collect();
    pcm.resize(480 * 36, 0);
    let mut data = vec![0u8; 3845];
    let data_len = enc.encode(&pcm, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:qext_dred_combination
#[cfg(all(feature = "qext", feature = "dred"))]
#[test]
fn regression_qext_dred_combination() {
    let mut enc = multistream::Encoder::surround(
        SampleRate::Hz16000,
        5,
        MappingFamily::Vorbis,
        Application::Voip,
    )
    .expect("surround encoder create failed");
    enc.set_complexity(Complexity::try_from(3).unwrap());
    enc.set_packet_loss(PacketLoss::try_from(12).unwrap());
    enc.set_qext(opurs::Qext::Enabled);
    if let Some(stream_enc) = enc.stream_mut(0) {
        stream_enc.set_dred_duration(opurs::DredDuration::try_from(103).unwrap());
    }
    enc.set_bitrate(Bitrate::try_from(755_850).unwrap());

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
    let data_len = enc.encode(&pcm, &mut data).expect("encode failed");
    assert!(
        data_len > 0 && data_len <= data.len(),
        "expected packet length in range, got {data_len}"
    );
}

/// Upstream C: tests/opus_encode_regressions.c:multiframe_large_buffer
#[test]
fn regression_multiframe_large_buffer() {
    let mut enc = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)
        .expect("encoder create failed");
    let pcm: Vec<i16> = (0..5760 * 2)
        .map(|i| {
            let i = f64::from(i);
            (8000.0 * (i * 0.01).sin() + 3000.0 * (i * 0.0037).sin()) as i16
        })
        .collect();
    let mut data = vec![0u8; 100_000];
    let len = enc.encode(&pcm, &mut data).expect("encode failed");
    assert!(len <= 6 * 1276, "{len}");
    enc.set_rate_control(RateControl::Cbr);
    enc.set_bitrate(Bitrate::Max);
    let len = enc.encode(&pcm, &mut data).expect("encode failed");
    assert!(len <= 6 * 1276, "{len}");
}
