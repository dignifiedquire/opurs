//! Encodes and decodes Ambisonics, with its channels mixed by a matrix.
//!
//! For mapping family 3 (ambisonics), [RFC 8486] allows `(1 + n)^2` channels,
//! optionally plus 2 non-diegetic channels, for ambisonic order `n` from
//! 0 to 14. The encoder has built-in projection matrices only for orders 1 to 5.
//! Other orders return [`Error::Unimplemented`](crate::Error::Unimplemented).
//!
//! The settings of [`multistream`](crate::multistream) may be applied to a
//! projection encoder or decoder as well.
//!
//! Ambisonics describes the sound from all directions around a listener, for
//! example for virtual reality. A player turns its channels into the signals of
//! headphones or speakers.
//!
//! Most sounds are in many of the channels at once. The encoder multiplies the
//! channels by a mixing matrix before it codes them in coupled streams, and the
//! decoder multiplies them by the demixing matrix to undo this.
//!
//! [`multistream`](crate::multistream) can code Ambisonics too. It codes each
//! channel alone, so its receiver needs no matrix, and it supports orders above
//! 5. Its page also explains streams, output buffers and losses, because they
//! work the same here.
//!
//! # Example
//!
//! ```
//! use opurs::{
//!     Application, Input, SampleRate,
//!     multistream::{Layout, MappingFamily},
//!     projection::{Decoder, DemixingMatrix, Encoder},
//! };
//!
//! let rate = SampleRate::Hz48000;
//! let family = MappingFamily::AmbisonicsProjection;
//! let mut encoder = Encoder::new(rate, 4, family, Application::Audio)?;
//!
//! // The receiver needs these values before the first packet.
//! let streams = encoder.layout().streams();
//! let coupled = encoder.layout().coupled_streams();
//! let matrix = encoder.demixing_matrix();
//! let (bytes, gain) = (matrix.as_bytes(), matrix.gain());
//!
//! let layout = Layout::new(streams, coupled, &[0, 1, 2, 3])?;
//! let mut decoder = Decoder::new(rate, &layout, &DemixingMatrix::new(bytes, gain))?;
//! decoder.set_gain(gain);
//!
//! let mut packet = [0u8; 4000];
//! let mut pcm = [0f32; 4 * 960];
//! for _ in 0..5 {
//!     // 20 ms of a sound from the front, only in the channels W and X.
//!     let mut frame = [0f32; 4 * 960];
//!     for (i, samples) in frame.chunks_exact_mut(4).enumerate() {
//!         let sound = if i % 96 < 48 { 0.25 } else { -0.25 };
//!         samples.copy_from_slice(&[sound, 0.0, 0.0, sound]);
//!     }
//!     let len = encoder.encode_float(&frame, &mut packet)?;
//!     decoder.decode_float(Input::Packet(&packet[..len]), &mut pcm)?;
//! }
//!
//! let peak = |channel: usize| {
//!     pcm.iter()
//!         .skip(channel)
//!         .step_by(4)
//!         .fold(0f32, |a, x| a.max(x.abs()))
//! };
//! assert!(peak(0) > 0.2 && peak(3) > 0.2);
//! assert!(peak(1) < 0.05 && peak(2) < 0.05);
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! # Channels
//!
//! A higher order describes directions more exactly, and needs more channels:
//!
//! | Order | Channels | Streams | With non-diegetic channels | Streams |
//! |---|---|---|---|---|
//! | 1 | 4 | 2 | 6 | 3 |
//! | 2 | 9 | 5 | 11 | 6 |
//! | 3 | 16 | 8 | 18 | 9 |
//! | 4 | 25 | 13 | 27 | 14 |
//! | 5 | 36 | 18 | 38 | 19 |
//!
//! The channels have the order ACN, starting with W, Y, Z and X, and the
//! normalization SN3D. The two non-diegetic channels come last. They are stereo
//! sound that stays in place when the listener turns, such as narration.
//!
//! The default bitrate is about 60 kb/s for each channel, and
//! [`Encoder::set_bitrate`] sets the bitrate of all channels together.
//!
//! # Decoding
//!
//! The receiver needs the number of streams, the number of coupled streams and
//! the demixing matrix. An Ogg Opus file has them in its header, as section 3.2
//! of [RFC 8486] describes. The matrix has the same bytes there as in
//! [`DemixingMatrix::as_bytes`].
//!
//! - **The order of the channels is fixed.** The mapping of the
//!   [`Layout`](crate::multistream::Layout) has to be 0, 1, 2 and so on.
//! - **The decoder ignores the gain of the matrix.** [`Decoder::set_gain`] has
//!   to apply it. The gain is 0 with the matrices of this module, but other
//!   encoders can use another one.
//! - **Loud audio needs [`Decoder::decode_float`] or [`Decoder::decode24`].**
//!   Samples beyond full scale wrap around in the `i16` output of
//!   [`Decoder::decode`], and this sounds like loud clicks.
//!   [`SoftClip`](crate::packet::SoftClip) brings `f32` samples back into the
//!   range.
//!
//! [RFC 8486]: https://www.rfc-editor.org/rfc/rfc8486

pub use crate::opus::projection::{decoder::Decoder, encoder::Encoder, matrix::DemixingMatrix};

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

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

    #[test]
    fn encoder_has_the_streams_of_each_order() {
        let family = MappingFamily::AmbisonicsProjection;
        for (channels, streams) in [
            (4, 2),
            (6, 3),
            (9, 5),
            (11, 6),
            (16, 8),
            (18, 9),
            (25, 13),
            (27, 14),
            (36, 18),
            (38, 19),
        ] {
            let enc =
                Encoder::new(SampleRate::Hz48000, channels, family, Application::Audio).unwrap();
            assert_eq!(enc.layout().streams(), streams);
            assert_eq!(enc.demixing_matrix().gain(), 0);
        }
    }

    /// Decodes a tone of full scale from the upper left with each decoder.
    fn decode_loud(decoders: &mut [Decoder], enc: &mut Encoder) -> Vec<(Vec<i16>, Vec<f32>)> {
        let mut output = vec![(Vec::new(), Vec::new()); decoders.len()];
        let mut packet = [0u8; 4000];
        for frame in 0..20 {
            let mut pcm = [0f32; 4 * 960];
            for (i, samples) in pcm.chunks_exact_mut(4).enumerate() {
                let tone = ((frame * 960 + i) as f32 * 0.05).sin();
                samples.copy_from_slice(&[tone, 0.59 * tone, 0.56 * tone, 0.58 * tone]);
            }
            let len = enc.encode_float(&pcm, &mut packet).unwrap();
            for (dec, (short, float)) in decoders.iter_mut().zip(&mut output) {
                let (mut pcm16, mut pcm) = ([0i16; 4 * 960], [0f32; 4 * 960]);
                let mut dec16 = dec.clone();
                dec16
                    .decode(Input::Packet(&packet[..len]), &mut pcm16)
                    .unwrap();
                dec.decode_float(Input::Packet(&packet[..len]), &mut pcm)
                    .unwrap();
                short.extend_from_slice(&pcm16);
                float.extend_from_slice(&pcm);
            }
        }
        output
    }

    #[test]
    fn decode_wraps_beyond_full_scale_and_decode_float_does_not() {
        let rate = SampleRate::Hz48000;
        let family = MappingFamily::AmbisonicsProjection;
        let mut enc = Encoder::new(rate, 4, family, Application::Audio).unwrap();
        let dec = Decoder::new(rate, enc.layout(), &enc.demixing_matrix()).unwrap();
        let output = decode_loud(&mut [dec], &mut enc);
        let (short, float) = &output[0];
        let loudest = float.iter().fold(0f32, |peak, x| peak.max(x.abs()));
        assert!(loudest > 1.0 && loudest < 1.5, "{loudest}");
        let wrapped = |(&x, &y): (&i16, &f32)| (f32::from(x) / 32768.0 - y).abs() > 1.0;
        assert!(short.iter().zip(float).any(wrapped));
    }

    #[test]
    fn decoder_with_fewer_channels_leaves_out_coded_channels() {
        let rate = SampleRate::Hz48000;
        let family = MappingFamily::AmbisonicsProjection;
        let mut enc = Encoder::new(rate, 4, family, Application::Audio).unwrap();
        let matrix = enc.demixing_matrix();
        let decoder = |channels: usize, used: usize| {
            let bytes: Vec<u8> = (0..4)
                .flat_map(|coded| (0..channels).map(move |channel| (coded, channel)))
                .flat_map(|(coded, channel)| {
                    let at = 2 * (4 * coded + channel);
                    let coefficient = &matrix.as_bytes()[at..at + 2];
                    if coded < used {
                        [coefficient[0], coefficient[1]]
                    } else {
                        [0; 2]
                    }
                })
                .collect();
            let layout = Layout::new(2, 2, &[0, 1, 2, 3][..channels]).unwrap();
            Decoder::new(rate, &layout, &DemixingMatrix::new(&bytes, 0)).unwrap()
        };
        let (mut fewer, mut all) = (decoder(3, 4), decoder(4, 4));
        let mut without_last = decoder(4, 3);

        let input: Vec<f32> = (0..4 * 960).map(|i| (i % 100) as f32 / 400.0).collect();
        let mut packet = [0u8; 4000];
        let len = enc.encode_float(&input, &mut packet).unwrap();
        let decode = |dec: &mut Decoder, channels: usize| {
            let mut pcm = vec![0f32; channels * 960];
            dec.decode_float(Input::Packet(&packet[..len]), &mut pcm)
                .unwrap();
            pcm.chunks(channels)
                .flat_map(|samples| samples[..3].to_vec())
                .collect::<Vec<_>>()
        };
        let output = decode(&mut fewer, 3);
        assert_eq!(output, decode(&mut without_last, 4));
        assert_ne!(output, decode(&mut all, 4));
    }

    #[test]
    fn decoder_ignores_the_gain_of_its_matrix() {
        let rate = SampleRate::Hz48000;
        let family = MappingFamily::AmbisonicsProjection;
        let mut enc = Encoder::new(rate, 4, family, Application::Audio).unwrap();
        let louder = DemixingMatrix::new(enc.demixing_matrix().as_bytes(), 1536);
        let plain = Decoder::new(rate, enc.layout(), &enc.demixing_matrix()).unwrap();
        let ignored = Decoder::new(rate, enc.layout(), &louder).unwrap();
        let mut applied = ignored.clone();
        applied.set_gain(louder.gain());
        let output = decode_loud(&mut [plain, ignored, applied], &mut enc);
        assert_eq!(output[0], output[1]);
        assert_ne!(output[0], output[2]);
    }

    #[test]
    fn default_bitrate_is_about_60_kbps_per_channel() {
        let family = MappingFamily::AmbisonicsProjection;
        for channels in [4, 9, 16, 25, 36] {
            let mut enc =
                Encoder::new(SampleRate::Hz48000, channels, family, Application::Audio).unwrap();
            let pcm = vec![0; usize::from(channels) * 960];
            enc.encode(&pcm, &mut [0; 40_000]).unwrap();
            let bitrate = enc.bitrate() / u32::from(channels);
            assert!(
                (55_000..=65_000).contains(&bitrate),
                "{channels}: {bitrate}"
            );
        }
    }
}
