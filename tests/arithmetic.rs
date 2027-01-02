//! Checks the arithmetic of the codecs.

use std::fmt::Debug;

use opurs::{
    Application, Arithmetic, Channels, Decoder, Encoder, Error, Float, SampleRate, custom,
    multistream::{self, Layout, MappingFamily},
    projection,
};

const RATE: SampleRate = SampleRate::Hz48000;

fn assert_same_type<T>(new: Result<T, Error>, with_arithmetic: Result<T, Error>) {
    assert!(new.is_ok());
    assert!(with_arithmetic.is_ok());
}

#[test]
fn new_creates_the_codecs_of_float() -> Result<(), Error> {
    let stereo = Channels::Stereo;
    let app = Application::Audio;
    assert_same_type(
        Encoder::new(RATE, stereo, app),
        Encoder::with_arithmetic(Float, RATE, stereo, app),
    );
    assert_same_type(
        Decoder::new(RATE, stereo),
        Decoder::with_arithmetic(Float, RATE, stereo),
    );
    assert_same_type(
        custom::Encoder::new(RATE, stereo),
        custom::Encoder::with_arithmetic(Float, RATE, stereo),
    );
    assert_same_type(
        custom::Decoder::new(RATE, stereo),
        custom::Decoder::with_arithmetic(Float, RATE, stereo),
    );

    let layout = Layout::new(2, 1, &[0, 1, 2])?;
    assert_same_type(
        multistream::Encoder::new(RATE, &layout, app),
        multistream::Encoder::with_arithmetic(Float, RATE, &layout, app),
    );
    assert_same_type(
        multistream::Decoder::new(RATE, &layout),
        multistream::Decoder::with_arithmetic(Float, RATE, &layout),
    );
    let family = MappingFamily::Vorbis;
    assert_same_type(
        multistream::Encoder::surround(RATE, 6, family, app),
        multistream::Encoder::surround_with_arithmetic(Float, RATE, 6, family, app),
    );

    let family = MappingFamily::AmbisonicsProjection;
    assert_same_type(
        projection::Encoder::new(RATE, 4, family, app),
        projection::Encoder::with_arithmetic(Float, RATE, 4, family, app),
    );
    let encoder = projection::Encoder::new(RATE, 4, family, app)?;
    let (layout, matrix) = (encoder.layout(), encoder.demixing_matrix());
    assert_same_type(
        projection::Decoder::new(RATE, layout, &matrix),
        projection::Decoder::with_arithmetic(Float, RATE, layout, &matrix),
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
