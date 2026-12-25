//! Ambisonics coded as multistream Opus through mixing and demixing matrices.

pub use crate::opus::projection::{decoder::Decoder, encoder::Encoder, matrix::DemixingMatrix};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Application, Error, Input, SampleRate,
        multistream::{Layout, MappingFamily},
    };

    #[test]
    fn encoder_and_decoder_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Encoder>();
        assert_send_sync::<Decoder>();
    }

    #[test]
    fn encoder_gives_a_decoder_its_layout_and_matrix() {
        let mut enc = Encoder::new(
            SampleRate::Hz48000,
            4,
            MappingFamily::AmbisonicsProjection,
            Application::Audio,
        )
        .unwrap();
        let matrix = enc.demixing_matrix();
        assert_eq!(matrix.as_bytes().len(), 2 * 4 * 4);
        let mut dec = Decoder::new(SampleRate::Hz48000, enc.layout(), &matrix).unwrap();

        let mut packet = [0u8; 4000];
        let len = enc.encode(&[0; 4 * 960], &mut packet).unwrap();
        assert_eq!(
            dec.decode(Input::Packet(&packet[..len]), &mut [0; 4 * 960]),
            Ok(960)
        );
    }

    #[test]
    fn encode_and_decode_reject_a_partial_frame() {
        let mut enc = Encoder::new(
            SampleRate::Hz48000,
            4,
            MappingFamily::AmbisonicsProjection,
            Application::Audio,
        )
        .unwrap();
        let mut dec =
            Decoder::new(SampleRate::Hz48000, enc.layout(), &enc.demixing_matrix()).unwrap();
        let mut packet = [0u8; 4000];
        assert_eq!(enc.encode(&[0; 3841], &mut packet), Err(Error::BadArg));
        assert_eq!(dec.decode(Input::Lost, &mut [0; 3841]), Err(Error::BadArg));
    }

    #[test]
    fn decoder_rejects_a_matrix_of_the_wrong_size() {
        let layout = Layout::new(1, 1, &[0, 1]).unwrap();
        let matrix = DemixingMatrix::new(&[0; 6], 0);
        assert_eq!(
            Decoder::new(SampleRate::Hz48000, &layout, &matrix).err(),
            Some(Error::BadArg)
        );
    }

    #[test]
    fn decoder_rejects_a_mapping_other_than_identity() {
        let matrix = DemixingMatrix::new(&[0; 8], 0);
        let swapped = Layout::new(1, 1, &[1, 0]).unwrap();
        let identity = Layout::new(1, 1, &[0, 1]).unwrap();
        assert_eq!(
            Decoder::new(SampleRate::Hz48000, &swapped, &matrix).err(),
            Some(Error::BadArg)
        );
        assert!(Decoder::new(SampleRate::Hz48000, &identity, &matrix).is_ok());
    }

    #[test]
    fn encoder_rejects_other_families_and_orders() {
        let create = |channels, family| {
            Encoder::new(SampleRate::Hz48000, channels, family, Application::Audio).err()
        };
        assert_eq!(create(4, MappingFamily::Ambisonics), Some(Error::BadArg));
        assert_eq!(
            create(5, MappingFamily::AmbisonicsProjection),
            Some(Error::BadArg)
        );
        assert_eq!(
            create(49, MappingFamily::AmbisonicsProjection),
            Some(Error::Unimplemented)
        );
    }
}
