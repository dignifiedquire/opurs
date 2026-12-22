//! Multistream Opus: several mono and stereo streams in one packet.

pub use crate::opus::{
    opus_multistream::{Layout, MappingFamily},
    opus_multistream_decoder::Decoder,
    opus_multistream_encoder::Encoder,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Application, Error, Input, SampleRate};

    #[test]
    fn encoder_and_decoder_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Encoder>();
        assert_send_sync::<Decoder>();
    }

    #[test]
    fn encode_rejects_a_partial_frame() {
        let layout = Layout::new(2, 1, &[0, 1, 2]).unwrap();
        let mut enc = Encoder::new(SampleRate::Hz48000, &layout, Application::Audio).unwrap();
        let mut packet = [0u8; 4000];
        assert_eq!(enc.encode(&[0; 2881], &mut packet), Err(Error::BadArg));
        assert_eq!(
            enc.encode_float(&[0.0; 2881], &mut packet),
            Err(Error::BadArg)
        );
        assert_eq!(enc.encode24(&[0; 2881], &mut packet), Err(Error::BadArg));
        assert!(enc.encode(&[0; 2880], &mut packet).is_ok());
    }

    #[test]
    fn decode_rejects_a_partial_frame() {
        let layout = Layout::new(2, 1, &[0, 1, 2]).unwrap();
        let mut dec = Decoder::new(SampleRate::Hz48000, &layout).unwrap();
        assert_eq!(dec.decode(Input::Lost, &mut [0; 2881]), Err(Error::BadArg));
        assert_eq!(
            dec.decode_float(Input::Lost, &mut [0.0; 2881]),
            Err(Error::BadArg)
        );
        assert_eq!(
            dec.decode24(Input::Lost, &mut [0; 2881]),
            Err(Error::BadArg)
        );
    }

    #[test]
    fn decode_lost_conceals_the_duration_of_the_output() {
        let layout = Layout::new(2, 1, &[0, 1, 2]).unwrap();
        let mut dec = Decoder::new(SampleRate::Hz48000, &layout).unwrap();
        assert_eq!(dec.decode(Input::Lost, &mut [0; 3 * 240]), Ok(240));
        assert_eq!(dec.decode(Input::Packet(&[]), &mut [0; 3 * 480]), Ok(480));
    }

    #[test]
    fn layout_has_a_channel_per_entry() {
        let layout = Layout::new(2, 1, &[0, 255, 1, 2]).unwrap();
        assert_eq!(layout.channels(), 4);
        assert_eq!(Layout::new(1, 0, &[]), Err(Error::BadArg));
        assert_eq!(Layout::new(1, 0, &[0; 256]), Err(Error::BadArg));
    }

    #[test]
    fn surround_reports_the_layout_a_decoder_needs() {
        let enc = Encoder::surround(
            SampleRate::Hz48000,
            6,
            MappingFamily::Vorbis,
            Application::Audio,
        )
        .unwrap();
        let layout = enc.layout();
        assert_eq!(
            (layout.streams(), layout.coupled_streams(), layout.mapping()),
            (4, 2, &[0, 4, 1, 2, 3, 5][..])
        );
        assert!(Decoder::new(SampleRate::Hz48000, layout).is_ok());
    }

    #[test]
    fn surround_rejects_families_without_a_layout() {
        let surround = |channels, family| {
            Encoder::surround(SampleRate::Hz48000, channels, family, Application::Audio).err()
        };
        assert_eq!(surround(0, MappingFamily::Discrete), Some(Error::BadArg));
        assert_eq!(surround(3, MappingFamily::Rtp), Some(Error::Unimplemented));
        assert_eq!(
            surround(9, MappingFamily::Vorbis),
            Some(Error::Unimplemented)
        );
        assert_eq!(surround(5, MappingFamily::Ambisonics), Some(Error::BadArg));
        assert_eq!(
            surround(4, MappingFamily::AmbisonicsProjection),
            Some(Error::Unimplemented)
        );
    }

    #[test]
    fn stream_returns_none_past_the_last_stream() {
        let layout = Layout::new(2, 1, &[0, 1, 2]).unwrap();
        let mut enc = Encoder::new(SampleRate::Hz48000, &layout, Application::Audio).unwrap();
        let mut dec = Decoder::new(SampleRate::Hz48000, &layout).unwrap();
        assert!(enc.stream(1).is_some() && enc.stream_mut(2).is_none());
        assert!(dec.stream(1).is_some() && dec.stream_mut(2).is_none());
    }
}
