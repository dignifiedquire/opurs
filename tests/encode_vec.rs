use opurs::{
    Application, Bitrate, Channels, Encoder, Error, MAX_PACKET_LEN, RateControl, SampleRate,
    multistream::{self, MappingFamily},
    projection,
};

const FRAME_SIZE: usize = 960;

fn noise(samples: usize) -> Vec<i16> {
    let mut seed = 0x1234_5678u32;
    (0..samples)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as i16 / 4
        })
        .collect()
}

/// Checks the vector calls of an encoder against the slice calls of its copy.
///
/// A frame of each sample format goes to both, so a difference in the state left behind also shows
/// in the packets after it.
macro_rules! assert_vec_calls_match {
    ($encoder:expr, $channels:expr) => {
        let mut encoder = $encoder;
        encoder.set_bitrate(Bitrate::try_from(64_000 * $channels).unwrap());
        let mut reference = encoder.clone();
        let mut output = vec![0; $channels * MAX_PACKET_LEN];

        let pcm = noise(3 * FRAME_SIZE * $channels);
        for frame in pcm.chunks(FRAME_SIZE * $channels) {
            let float: Vec<f32> = frame.iter().map(|&x| f32::from(x) / 32768.0).collect();
            let int24: Vec<i32> = frame.iter().map(|&x| i32::from(x) << 8).collect();

            let packets = [
                encoder.encode_vec(frame, output.len()).unwrap(),
                encoder.encode_vec_float(&float, output.len()).unwrap(),
                encoder.encode_vec24(&int24, output.len()).unwrap(),
            ];

            let len = reference.encode(frame, &mut output).unwrap();
            assert_eq!(packets[0], output[..len]);
            let len = reference.encode_float(&float, &mut output).unwrap();
            assert_eq!(packets[1], output[..len]);
            let len = reference.encode24(&int24, &mut output).unwrap();
            assert_eq!(packets[2], output[..len]);

            for packet in packets {
                assert!(
                    packet.capacity() < 2 * packet.len(),
                    "a stored packet keeps {} bytes for {}",
                    packet.capacity(),
                    packet.len()
                );
            }
        }
    };
}

fn setup_encoder() -> Encoder {
    Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio).unwrap()
}

#[test]
fn encoder_returns_the_packets_of_the_slice_calls() {
    assert_vec_calls_match!(setup_encoder(), 2);
}

#[test]
fn multistream_encoder_returns_the_packets_of_the_slice_calls() {
    let rate = SampleRate::Hz48000;
    let family = MappingFamily::Vorbis;
    assert_vec_calls_match!(
        multistream::Encoder::surround(rate, 6, family, Application::Audio).unwrap(),
        6
    );
}

#[test]
fn projection_encoder_returns_the_packets_of_the_slice_calls() {
    let rate = SampleRate::Hz48000;
    let family = MappingFamily::AmbisonicsProjection;
    assert_vec_calls_match!(
        projection::Encoder::new(rate, 4, family, Application::Audio).unwrap(),
        4
    );
}

#[test]
fn max_len_limits_the_packet_as_the_output_of_encode_does() {
    let pcm = noise(2 * FRAME_SIZE);
    let mut encoder = setup_encoder();
    encoder.set_bitrate(Bitrate::Max);
    assert!(encoder.encode_vec(&pcm, MAX_PACKET_LEN).unwrap().len() > 1000);
    let packet = encoder.encode_vec(&pcm, 100).unwrap();
    assert!((50..=100).contains(&packet.len()), "{}", packet.len());
}

#[test]
fn multistream_packets_fill_max_len_in_cbr_at_the_maximum_bitrate() {
    let rate = SampleRate::Hz48000;
    let family = MappingFamily::Vorbis;
    let mut encoder = multistream::Encoder::surround(rate, 6, family, Application::Audio).unwrap();
    encoder.set_bitrate(Bitrate::Max);
    encoder.set_rate_control(RateControl::Cbr);
    let packet = encoder.encode_vec(&noise(6 * FRAME_SIZE), 1 << 20).unwrap();
    assert_eq!(packet.len(), 1 << 20);
}

#[test]
fn errors_are_those_of_encode() {
    let mut encoder = setup_encoder();
    let partial_frame = noise(2 * FRAME_SIZE - 2);
    assert_eq!(
        encoder.encode_vec(&partial_frame, MAX_PACKET_LEN),
        Err(Error::BadArg)
    );
    assert_eq!(
        encoder.encode_vec(&noise(2 * FRAME_SIZE), 0),
        Err(Error::BadArg)
    );
}
