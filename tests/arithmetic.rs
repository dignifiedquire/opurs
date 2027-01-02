//! Checks the arithmetic of the codecs.

use std::fmt::Debug;

use opurs::{
    Application, Arithmetic, Channels, Decoder, Encoder, Error, Float, Input, SampleRate, custom,
    multistream::{self, Layout, MappingFamily},
    projection,
};

const RATE: SampleRate = SampleRate::Hz48000;

/// Returns 20 ms of a tone for each of `channels` channels.
fn setup_tone(channels: usize) -> Vec<i16> {
    (0..960 * channels)
        .map(|i| (((i / channels) as f32 * 0.05).sin() * 8000.0) as i16)
        .collect()
}

/// Codes a tone with the encoder and the decoder of `new`, and with those of `with_arithmetic`.
macro_rules! assert_same_codec {
    ($channels:expr, $encoders:expr, $decoders:expr) => {{
        let pcm = setup_tone($channels);
        // An array has one type, so both constructors return the same codec.
        let outputs = $encoders
            .into_iter()
            .zip($decoders)
            .map(|(encoder, decoder)| {
                let (mut encoder, mut decoder) = (encoder?, decoder?);
                let mut packet = vec![0; 4000];
                let len = encoder.encode(&pcm, &mut packet)?;
                packet.truncate(len);
                let mut out = vec![0i16; pcm.len()];
                decoder.decode(Input::Packet(&packet), &mut out)?;
                Ok((packet, out))
            });
        let outputs = outputs.collect::<Result<Vec<_>, Error>>()?;
        assert!(outputs[0].1.iter().any(|&sample| sample != 0));
        assert_eq!(outputs[0], outputs[1]);
    }};
}

#[test]
fn new_creates_the_codecs_of_float() -> Result<(), Error> {
    let stereo = Channels::Stereo;
    let app = Application::Audio;
    assert_same_codec!(
        2,
        [
            Encoder::new(RATE, stereo, app),
            Encoder::with_arithmetic(Float, RATE, stereo, app)
        ],
        [
            Decoder::new(RATE, stereo),
            Decoder::with_arithmetic(Float, RATE, stereo)
        ]
    );
    assert_same_codec!(
        2,
        [
            custom::Encoder::new(RATE, stereo),
            custom::Encoder::with_arithmetic(Float, RATE, stereo)
        ],
        [
            custom::Decoder::new(RATE, stereo),
            custom::Decoder::with_arithmetic(Float, RATE, stereo)
        ]
    );

    let layout = Layout::new(2, 1, &[0, 1, 2])?;
    assert_same_codec!(
        3,
        [
            multistream::Encoder::new(RATE, &layout, app),
            multistream::Encoder::with_arithmetic(Float, RATE, &layout, app)
        ],
        [
            multistream::Decoder::new(RATE, &layout),
            multistream::Decoder::with_arithmetic(Float, RATE, &layout)
        ]
    );

    let family = MappingFamily::Vorbis;
    let layout = multistream::Encoder::surround(RATE, 6, family, app)?
        .layout()
        .clone();
    assert_same_codec!(
        6,
        [
            multistream::Encoder::surround(RATE, 6, family, app),
            multistream::Encoder::surround_with_arithmetic(Float, RATE, 6, family, app)
        ],
        [
            multistream::Decoder::new(RATE, &layout),
            multistream::Decoder::with_arithmetic(Float, RATE, &layout)
        ]
    );

    let family = MappingFamily::AmbisonicsProjection;
    let encoder = projection::Encoder::new(RATE, 4, family, app)?;
    let (layout, matrix) = (encoder.layout(), encoder.demixing_matrix());
    assert_same_codec!(
        4,
        [
            projection::Encoder::new(RATE, 4, family, app),
            projection::Encoder::with_arithmetic(Float, RATE, 4, family, app)
        ],
        [
            projection::Decoder::new(RATE, layout, &matrix),
            projection::Decoder::with_arithmetic(Float, RATE, layout, &matrix)
        ]
    );
    Ok(())
}

#[test]
fn codecs_of_every_arithmetic_can_be_cloned_and_sent() {
    fn assert_traits<T: Clone + Debug + Send + Sync>() {}
    fn assert_codecs<A: Arithmetic>() {
        assert_traits::<Encoder<A>>();
        assert_traits::<Decoder<A>>();
        assert_traits::<multistream::Encoder<A>>();
        assert_traits::<multistream::Decoder<A>>();
        assert_traits::<projection::Encoder<A>>();
        assert_traits::<projection::Decoder<A>>();
        assert_traits::<custom::Encoder<A>>();
        assert_traits::<custom::Decoder<A>>();
    }
    assert_codecs::<Float>();
}
