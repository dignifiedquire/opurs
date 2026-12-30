#[cfg(feature = "qext")]
use opurs::Qext;
use opurs::{
    Application, Bitrate, Channels, Decoder, Encoder, Error, FrameDuration, Input, MAX_FRAME_SIZE,
    MAX_PACKET_LEN, RateControl, SampleRate,
};

const DURATIONS: [FrameDuration; 9] = [
    FrameDuration::Ms2_5,
    FrameDuration::Ms5,
    FrameDuration::Ms10,
    FrameDuration::Ms20,
    FrameDuration::Ms40,
    FrameDuration::Ms60,
    FrameDuration::Ms80,
    FrameDuration::Ms100,
    FrameDuration::Ms120,
];

const SAMPLE_RATES: [SampleRate; 5] = [
    SampleRate::Hz8000,
    SampleRate::Hz12000,
    SampleRate::Hz16000,
    SampleRate::Hz24000,
    SampleRate::Hz48000,
];

fn noise(samples: usize) -> Vec<f32> {
    let mut seed = 0x1234_5678u32;
    (0..samples)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

fn setup_encoder(rate: SampleRate, rate_control: RateControl) -> Encoder {
    let mut encoder = Encoder::new(rate, Channels::Stereo, Application::Audio).unwrap();
    encoder.set_bitrate(Bitrate::Max);
    encoder.set_rate_control(rate_control);
    encoder
}

#[test]
fn an_output_above_max_packet_len_changes_no_packet() {
    for rate_control in [RateControl::Cbr, RateControl::Vbr] {
        for duration in DURATIONS {
            let pcm = noise(2 * duration.samples(SampleRate::Hz48000));
            let mut encoder = setup_encoder(SampleRate::Hz48000, rate_control);
            let mut reference = encoder.clone();
            for _ in 0..3 {
                let packet = encoder.encode_vec_float(&pcm, MAX_PACKET_LEN).unwrap();
                let longer = reference
                    .encode_vec_float(&pcm, 4 * MAX_PACKET_LEN)
                    .unwrap();
                assert!(packet == longer, "{rate_control:?}, {duration:?}");
            }
        }
    }
}

#[test]
fn packets_reach_max_packet_len() {
    let pcm = noise(2 * MAX_FRAME_SIZE);
    let mut encoder = setup_encoder(SampleRate::Hz48000, RateControl::Cbr);
    let packet = encoder.encode_vec_float(&pcm, 2 * MAX_PACKET_LEN).unwrap();
    assert_eq!(packet.len(), MAX_PACKET_LEN);
}

#[cfg(feature = "qext")]
#[test]
fn packets_with_the_quality_extension_need_three_times_max_packet_len() {
    let rate = SampleRate::Hz96000;
    let lengths = DURATIONS.map(|duration| {
        let pcm = noise(2 * duration.samples(rate));
        let mut encoder = setup_encoder(rate, RateControl::Cbr);
        encoder.set_qext(Qext::Enabled);
        let packet = encoder.encode_vec_float(&pcm, 10 * MAX_PACKET_LEN);
        packet.unwrap().len()
    });
    assert!(lengths[..5].iter().all(|&len| len <= MAX_PACKET_LEN));
    let longest = lengths.into_iter().max().unwrap();
    assert!((2 * MAX_PACKET_LEN..=3 * MAX_PACKET_LEN).contains(&longest));
}

#[test]
fn every_packet_decodes_into_max_frame_size() {
    let mut encoder = setup_encoder(SampleRate::Hz48000, RateControl::Vbr);
    let mut pcm = vec![0.0; 2 * MAX_FRAME_SIZE];
    for duration in DURATIONS {
        let frame = noise(2 * duration.samples(SampleRate::Hz48000));
        let packet = encoder.encode_vec_float(&frame, MAX_PACKET_LEN).unwrap();
        for rate in SAMPLE_RATES {
            let mut decoder = Decoder::new(rate, Channels::Stereo).unwrap();
            let samples = decoder
                .decode_float(Input::Packet(&packet), &mut pcm)
                .unwrap();
            assert_eq!(samples, duration.samples(rate));
        }
    }
}

#[test]
fn the_longest_packet_needs_all_of_max_frame_size() {
    let mut encoder = setup_encoder(SampleRate::Hz48000, RateControl::Vbr);
    let packet = encoder
        .encode_vec_float(&noise(2 * MAX_FRAME_SIZE), MAX_PACKET_LEN)
        .unwrap();

    let shorter = MAX_FRAME_SIZE - FrameDuration::Ms2_5.samples(SampleRate::Hz48000);
    let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo).unwrap();
    assert_eq!(
        decoder.decode_float(Input::Packet(&packet), &mut vec![0.0; 2 * shorter]),
        Err(Error::BufferTooSmall)
    );
}
