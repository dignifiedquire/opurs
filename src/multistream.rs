//! Combines individual Opus streams into a single packet, enabling support for up to 255 channels.
//!
//! Unlike an elementary Opus stream, the encoder and decoder must negotiate the
//! channel configuration before the decoder can successfully interpret the data
//! in the packets produced by the encoder. Some basic information, such as
//! packet duration, can be computed without any special negotiation.
//!
//! The format for multistream Opus packets is defined in [RFC 7845] and is based
//! on the self-delimited Opus framing described in Appendix B of [RFC 6716].
//! Normal Opus packets are just a degenerate case of multistream Opus packets,
//! and can be encoded or decoded with the multistream API by setting `streams`
//! to `1` when creating the [`Layout`] of the encoder or decoder.
//!
//! Multistream Opus streams can contain up to 255 elementary Opus streams. These
//! may be either "uncoupled" or "coupled", indicating that the decoder is
//! configured to decode them to either 1 or 2 channels, respectively. The
//! streams are ordered so that all coupled streams appear at the beginning.
//!
//! A `mapping` table defines which decoded channel `i` should be used for each
//! input/output (I/O) channel `j`. This table is provided to [`Layout::new`] as
//! a slice of `u8`. Let `i = mapping[j]` be the index for I/O channel `j`. If
//! `i < 2 * coupled_streams`, then I/O channel `j` is encoded as the left
//! channel of stream `i / 2` if `i` is even, or as the right channel of stream
//! `i / 2` if `i` is odd. Otherwise, I/O channel `j` is encoded as mono in stream
//! `i - coupled_streams`, unless it has the special value 255, in which case it
//! is omitted from the encoding entirely (the decoder will reproduce it as
//! silence). Each value `i` must either be the special value 255 or be less than
//! `streams + coupled_streams`.
//!
//! The output channels specified by the encoder should use the [Vorbis channel
//! ordering](#channel-order-of-surround-sound). A decoder may wish to apply an
//! additional permutation to the mapping the encoder used to achieve a different
//! output channel order (e.g. for outputting in WAV order).
//!
//! Each multistream packet contains an Opus packet for each stream, and all of
//! the Opus packets in a single multistream packet must have the same duration.
//! Therefore the duration of a multistream packet can be extracted from the TOC
//! sequence of the first stream, which is located at the beginning of the
//! packet, just like an elementary Opus stream:
//!
//! ```
//! # use opurs::{Application, multistream::{Encoder, MappingFamily}};
//! use opurs::{SampleRate, packet::count_samples};
//!
//! # let family = MappingFamily::Vorbis;
//! # let mut encoder = Encoder::surround(SampleRate::Hz48000, 6, family, Application::Audio)?;
//! # let mut buffer = [0u8; 8000];
//! # let len = encoder.encode(&[0i16; 6 * 960], &mut buffer)?;
//! # let packet = &buffer[..len];
//! // `packet` holds 20 ms of 5.1 surround sound.
//! let samples = count_samples(packet, SampleRate::Hz48000)?;
//! assert_eq!(samples, 960);
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! The general encoding and decoding process proceeds exactly the same as in the
//! normal [`crate::Encoder`] and [`crate::Decoder`] APIs. See their documentation
//! for an overview of how to use the corresponding multistream functions.
//!
//! Most settings of [`crate::Encoder`] and [`crate::Decoder`] may be applied to a
//! multistream encoder or decoder as well. In addition, you may retrieve the
//! encoder or decoder state for a specific stream via [`Encoder::stream_mut`] or
//! [`Decoder::stream_mut`] and apply settings to it individually.
//!
//! # Example
//!
//! This example encodes 5.1 surround sound, and outputs it in WAV order:
//!
//! ```
//! use opurs::{
//!     Application, Bitrate, Input, SampleRate,
//!     multistream::{Decoder, Encoder, Layout, MappingFamily},
//! };
//!
//! let rate = SampleRate::Hz48000;
//! let mut encoder = Encoder::surround(rate, 6, MappingFamily::Vorbis, Application::Audio)?;
//! encoder.set_bitrate(Bitrate::try_from(256_000)?);
//!
//! // Front left, front right, center, LFE, rear left and rear right.
//! let wav_order = [0, 1, 4, 5, 2, 3];
//! let streams = encoder.layout().streams();
//! let coupled = encoder.layout().coupled_streams();
//! let mut decoder = Decoder::new(rate, &Layout::new(streams, coupled, &wav_order)?)?;
//!
//! let mut packet = [0u8; 8000];
//! let mut pcm = [0i16; 6 * 960];
//! for _ in 0..5 {
//!     // 20 ms with sound in the center channel, the second one of the input.
//!     let mut frame = [0i16; 6 * 960];
//!     for (i, samples) in frame.chunks_exact_mut(6).enumerate() {
//!         samples[1] = if i % 96 < 48 { 8000 } else { -8000 };
//!     }
//!     let len = encoder.encode(&frame, &mut packet)?;
//!     assert_eq!(
//!         decoder.decode(Input::Packet(&packet[..len]), &mut pcm)?,
//!         960
//!     );
//! }
//!
//! // The sound is in the third channel of the output.
//! let peak = |channel: usize| pcm.iter().skip(channel).step_by(6).map(|x| x.abs()).max();
//! assert!(peak(2) > Some(6000));
//! assert!(peak(0) < Some(100));
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! # Choosing the streams
//!
//! Mono and stereo audio needs only [`crate::Encoder`] and [`crate::Decoder`].
//! With more channels, two of them with similar sound, such as front left and
//! front right, need fewer bits in a coupled stream than in two uncoupled ones.
//!
//! [`Encoder::surround`] chooses the streams for a [`MappingFamily`]:
//!
//! | Audio | Family | Channels | Streams |
//! |---|---|---|---|
//! | Surround sound | [`Vorbis`](MappingFamily::Vorbis) | 1 to 8 | Coupled for each pair of left and right, uncoupled for the others |
//! | Ambisonics | [`Ambisonics`](MappingFamily::Ambisonics) | 1, 4, 9, 16 and so on up to 225, or two more | Uncoupled for each channel, coupled for the two extra ones |
//! | Unrelated channels | [`Discrete`](MappingFamily::Discrete) | 1 to 255 | Uncoupled for each channel |
//!
//! The two extra channels of Ambisonics are non-diegetic, which means stereo
//! sound that stays in place when the listener turns, such as narration. The
//! module
//! [`projection`](crate::projection) also codes Ambisonics, and mixes the
//! channels by a matrix first.
//!
//! [`Encoder::new`] takes any other [`Layout`]. This one has three coupled
//! streams, for example for a film in three languages:
//!
//! ```
//! use opurs::multistream::Layout;
//!
//! let layout = Layout::new(3, 3, &[0, 1, 2, 3, 4, 5])?;
//! assert_eq!(layout.channels(), 6);
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! # Channel order of surround sound
//!
//! [`MappingFamily::Vorbis`] uses the Vorbis channel ordering, as Ogg Opus files
//! do:
//!
//! | Channels | Order | Streams | Coupled streams | Mapping for WAV order |
//! |---|---|---|---|---|
//! | 1 | Mono | 1 | 0 | `[0]` |
//! | 2 | Left, right | 1 | 1 | `[0, 1]` |
//! | 3 | Left, center, right | 2 | 1 | `[0, 1, 2]` |
//! | 4 | Front left, front right, rear left, rear right | 2 | 2 | `[0, 1, 2, 3]` |
//! | 5 | Front left, center, front right, rear left, rear right | 3 | 2 | `[0, 1, 4, 2, 3]` |
//! | 6, 5.1 | Front left, center, front right, rear left, rear right, LFE | 4 | 2 | `[0, 1, 4, 5, 2, 3]` |
//! | 7, 6.1 | Front left, center, front right, side left, side right, rear center, LFE | 4 | 3 | `[0, 1, 4, 6, 5, 2, 3]` |
//! | 8, 7.1 | Front left, center, front right, side left, side right, rear left, rear right, LFE | 5 | 3 | `[0, 1, 6, 7, 4, 5, 2, 3]` |
//!
//! WAV and FLAC files have another order for three channels, and for five and
//! more. The encoder needs its input in the order of the table. A decoder with
//! the mapping of the last column outputs in WAV order, as the example above
//! shows.
//!
//! The channel for low frequency effects (LFE) carries sound up to about
//! 400 Hz. Everything above is lost.
//!
//! # Bitrate
//!
//! [`Encoder::set_bitrate`] sets the bitrate of all streams together. The
//! encoder gives a coupled stream more than an uncoupled one, and the LFE
//! channel only a little.
//!
//! **Surround sound of three or more channels needs an explicit bitrate.** With
//! [`Bitrate::Auto`](crate::Bitrate::Auto), the default, 5.1 takes about
//! 310 kb/s and still loses everything above 4 kHz. The same happens with
//! [`Bitrate::Max`](crate::Bitrate::Max). An explicit bitrate decides how much
//! of the spectrum is left:
//!
//! | Bitrate for each channel | Bitrate for 5.1 | Highest frequency |
//! |---|---|---|
//! | Up to 5 kb/s | Up to 30 kb/s | 4 kHz |
//! | Up to 7 kb/s | Up to 42 kb/s | 8 kHz |
//! | Up to 10 kb/s | Up to 60 kb/s | 12 kHz |
//! | More | More | 20 kHz |
//!
//! These limits hold for packets of 20 ms and more. For each channel, packets
//! of 10 ms need 3 kb/s more, packets of 5 ms 9 kb/s more, and packets of
//! 2.5 ms 21 kb/s more. [`Bitrate`](crate::Bitrate) lists bitrates of good
//! quality.
//!
//! With all other layouts, each stream chooses its bandwidth as
//! [`crate::Encoder`] does. The default bitrate gives them the full 20 kHz, and
//! takes about 360 kb/s for six channels of [`MappingFamily::Discrete`].
//!
//! # Encoding
//!
//! An output buffer of 1300 bytes for each stream and each 20 ms has room for
//! the largest packet without the quality extension (feature `qext`). The
//! combination of [`Bitrate::Max`](crate::Bitrate::Max) and
//! [`RateControl::Cbr`](crate::RateControl::Cbr) fills any buffer completely.
//! Less than two bytes for each stream, or three with packets of 100 ms, can
//! return [`Error::BufferTooSmall`](crate::Error::BufferTooSmall).
//!
//! A setting applies to every stream, and its getter returns the value of the
//! first one.
//!
//! # Decoding
//!
//! The channel configuration consists of [`Layout::streams`],
//! [`Layout::coupled_streams`] and [`Layout::mapping`]. An Ogg Opus file has them
//! in its header, and a call has to send them ahead. **The decoder cannot detect
//! most wrong configurations.** It returns
//! [`Error::InvalidPacket`](crate::Error::InvalidPacket) if the packet has too
//! few streams, and usually wrong audio without an error in other cases.
//!
//! The decoder needs the two stream counts of the encoder, and only its mapping
//! can differ. A decoded channel without an entry in the mapping is left out of
//! the output.
//!
//! The decoder does not mix channels. For surround sound on two speakers,
//! section 5.1.1.5 of [RFC 7845] has the factors to mix with.
//!
//! # Lost packets
//!
//! A lost packet is missing in all channels, and [`Input::Lost`] conceals all
//! of them. [`crate::Decoder`] describes the calls after a loss.
//!
//! [`Input::Fec`] helps only streams with speech. With three or more channels,
//! the coupled streams of [`MappingFamily::Vorbis`] never carry FEC data, and
//! neither does any stream of [`MappingFamily::Ambisonics`]. The module has no
//! call for deep redundancy (DRED). To use DRED, get the packets of the [single
//! streams](#single-streams).
//!
//! # Single streams
//!
//! [`split_multistream`] splits a multistream packet into the packets of its
//! streams, without decoding them. A program can then read the bandwidth and the
//! extensions of each stream, or pass on a single stream. A [`Repacketizer`]
//! converts the packets for a [`crate::Decoder`], or for the `DredDecoder` of the
//! module `dred`.
//!
//! [`Repacketizer`]: crate::packet::Repacketizer::push_packet
//! [`split_multistream`]: crate::packet::split_multistream
//! [`Input::Lost`]: crate::Input::Lost
//! [`Input::Fec`]: crate::Input::Fec
//! [RFC 6716]: https://www.rfc-editor.org/rfc/rfc6716
//! [RFC 7845]: https://www.rfc-editor.org/rfc/rfc7845

pub use crate::opus::multistream::{
    decoder::Decoder,
    encoder::Encoder,
    layout::{Layout, MappingFamily},
};

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};
    use core::f32::consts::TAU;

    use super::*;
    use crate::{
        Application, Bandwidth, Bitrate, Channels, Dtx, Error, Input, RateControl, SampleRate,
        Signal,
    };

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
        assert_eq!(dec.decode(Input::Lost, &mut [0; 3 * 480]), Ok(480));
    }

    #[test]
    fn layout_has_a_channel_per_entry() {
        let layout = Layout::new(2, 1, &[0, 255, 1, 2]).unwrap();
        assert_eq!(layout.channels(), 4);
        assert_eq!(Layout::new(1, 0, &[]), Err(Error::BadArg));
        assert_eq!(Layout::new(1, 0, &[0; 256]), Err(Error::BadArg));
    }

    #[test]
    fn packets_with_a_single_stream_are_ordinary_packets() {
        let rate = SampleRate::Hz48000;
        let layout = Layout::new(1, 1, &[0, 1]).unwrap();
        let mut multi_enc = Encoder::new(rate, &layout, Application::Audio).unwrap();
        let mut multi_dec = Decoder::new(rate, &layout).unwrap();
        let mut enc = crate::Encoder::new(rate, Channels::Stereo, Application::Audio).unwrap();
        let mut dec = crate::Decoder::new(rate, Channels::Stereo).unwrap();
        let input: Vec<i16> = (0..2 * 960).map(|i| (i % 100 * 50) as i16).collect();
        let mut packet = [0u8; 4000];
        for frame in 0..10 {
            let len = if frame < 5 {
                multi_enc.encode(&input, &mut packet).unwrap()
            } else {
                enc.encode(&input, &mut packet).unwrap()
            };
            let packet = Input::Packet(&packet[..len]);
            let (mut multi_pcm, mut pcm) = ([0f32; 2 * 960], [1f32; 2 * 960]);
            assert_eq!(multi_dec.decode_float(packet, &mut multi_pcm), Ok(960));
            assert_eq!(dec.decode_float(packet, &mut pcm), Ok(960));
            assert_eq!(multi_pcm, pcm);
        }
    }

    #[test]
    fn encoder_rejects_streams_without_an_input_channel() {
        let create = |streams, coupled, mapping: &[u8]| {
            let layout = Layout::new(streams, coupled, mapping).unwrap();
            Encoder::new(SampleRate::Hz48000, &layout, Application::Audio).err()
        };
        assert_eq!(create(1, 1, &[0, 255]), Some(Error::BadArg));
        assert_eq!(create(1, 1, &[1, 1]), Some(Error::BadArg));
        assert_eq!(create(2, 0, &[0, 0]), Some(Error::BadArg));
        assert_eq!(create(1, 1, &[0]), Some(Error::BadArg));
        assert_eq!(create(1, 0, &[0, 255, 0]), None);
    }

    #[test]
    fn encode_uses_the_first_channel_of_an_entry() {
        let layout = Layout::new(1, 0, &[0, 255, 0]).unwrap();
        let encode = |others: i16| {
            let mut enc = Encoder::new(SampleRate::Hz48000, &layout, Application::Audio).unwrap();
            let input: Vec<i16> = (0..960)
                .flat_map(|i| [i % 100 * 50, others, others])
                .collect();
            let mut packet = vec![0u8; 4000];
            let len = enc.encode(&input, &mut packet).unwrap();
            packet.truncate(len);
            packet
        };
        assert_eq!(encode(0), encode(20_000));
    }

    #[test]
    fn decode_conceals_fec_without_data() {
        let layout = Layout::new(2, 1, &[0, 1, 2]).unwrap();
        let rate = SampleRate::Hz48000;
        let mut enc = Encoder::new(rate, &layout, Application::Audio).unwrap();
        let mut lost = Decoder::new(rate, &layout).unwrap();
        let input: Vec<i16> = (0..3 * 960).map(|i| (i % 100 * 50) as i16).collect();
        let mut packet = [0u8; 4000];
        let mut len = 0;
        for _ in 0..5 {
            len = enc.encode(&input, &mut packet).unwrap();
            lost.decode(Input::Packet(&packet[..len]), &mut [0; 3 * 960])
                .unwrap();
        }
        let mut fec = lost.clone();
        let (mut lost_pcm, mut fec_pcm) = ([0i16; 3 * 960], [1i16; 3 * 960]);
        lost.decode(Input::Lost, &mut lost_pcm).unwrap();
        fec.decode(Input::Fec(&packet[..len]), &mut fec_pcm)
            .unwrap();
        assert_eq!(lost_pcm, fec_pcm);
        for (samples, error) in [(480, Error::BufferTooSmall), (1000, Error::BadArg)] {
            assert_eq!(
                fec.decode(Input::Fec(&packet[..len]), &mut vec![0; 3 * samples]),
                Err(error)
            );
        }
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

    #[test]
    fn decoder_returns_the_layout_it_was_created_with() {
        let layout = Layout::new(2, 1, &[2, 255, 0, 1]).unwrap();
        let dec = Decoder::new(SampleRate::Hz48000, &layout).unwrap();
        assert_eq!(dec.layout(), &layout);
    }

    #[test]
    fn mapping_selects_the_output_channels() {
        let rate = SampleRate::Hz48000;
        let cases: [(u8, &[u8], &[u8]); 10] = [
            // The order of WAV files.
            (1, &[0], &[0]),
            (2, &[0, 1], &[0, 1]),
            (3, &[0, 1, 2], &[0, 2, 1]),
            (4, &[0, 1, 2, 3], &[0, 1, 2, 3]),
            (5, &[0, 1, 4, 2, 3], &[0, 2, 1, 3, 4]),
            (6, &[0, 1, 4, 5, 2, 3], &[0, 2, 1, 5, 3, 4]),
            (7, &[0, 1, 4, 6, 5, 2, 3], &[0, 2, 1, 6, 5, 3, 4]),
            (8, &[0, 1, 6, 7, 4, 5, 2, 3], &[0, 2, 1, 7, 5, 6, 3, 4]),
            (6, &[0, 255, 1], &[0, 255, 2]),
            (6, &[5], &[5]),
        ];
        for (channels, mapping, expected) in cases {
            let mut enc =
                Encoder::surround(rate, channels, MappingFamily::Vorbis, Application::Audio)
                    .unwrap();
            enc.set_bitrate(Bitrate::try_from(256_000).unwrap());
            let layout = enc.layout().clone();
            let (streams, coupled) = (layout.streams(), layout.coupled_streams());
            let mut same = Decoder::new(rate, &layout).unwrap();
            let mut other =
                Decoder::new(rate, &Layout::new(streams, coupled, mapping).unwrap()).unwrap();

            let channels = usize::from(channels);
            let mut packet = [0u8; 8000];
            let mut pcm = vec![0i16; channels * 960];
            let mut mapped = vec![1i16; mapping.len() * 960];
            for frame in 0..4 {
                let input: Vec<i16> = (0..channels * 960)
                    .map(|i| {
                        let (t, channel) = (frame * 960 + i / channels, i % channels);
                        ((t as f32 * 0.01 * (channel + 1) as f32).sin() * 5000.0) as i16
                    })
                    .collect();
                let len = enc.encode(&input, &mut packet).unwrap();
                same.decode(Input::Packet(&packet[..len]), &mut pcm)
                    .unwrap();
                other
                    .decode(Input::Packet(&packet[..len]), &mut mapped)
                    .unwrap();
            }
            for (samples, out) in pcm.chunks(channels).zip(mapped.chunks(mapping.len())) {
                for (&sample, &channel) in out.iter().zip(expected) {
                    let source = samples.get(usize::from(channel));
                    assert_eq!(sample, source.copied().unwrap_or(0), "{mapping:?}");
                }
            }
        }
    }

    #[test]
    fn surround_takes_its_bandwidth_from_an_explicit_bitrate() {
        let bandwidth = |bitrate, frame_size: usize| {
            let family = MappingFamily::Vorbis;
            let mut enc =
                Encoder::surround(SampleRate::Hz48000, 6, family, Application::Audio).unwrap();
            enc.set_bitrate(bitrate);
            enc.encode(&vec![0; 6 * frame_size], &mut [0; 8000])
                .unwrap();
            enc.bandwidth()
        };
        let explicit = |bitrate| Bitrate::try_from(bitrate).unwrap();
        for bitrate in [Bitrate::Auto, Bitrate::Max] {
            assert_eq!(bandwidth(bitrate, 960), Bandwidth::Narrowband);
        }
        for (bitrate, below, above) in [
            (30_000, Bandwidth::Narrowband, Bandwidth::Wideband),
            (42_000, Bandwidth::Wideband, Bandwidth::Superwideband),
            (60_000, Bandwidth::Superwideband, Bandwidth::Fullband),
        ] {
            // A shorter packet needs more for the same bandwidth.
            for (frame_size, extra) in
                [(1920, 0), (960, 0), (480, 3000), (240, 9000), (120, 21_000)]
            {
                let bitrate = bitrate + 6 * extra;
                assert_eq!(bandwidth(explicit(bitrate), frame_size), below);
                assert_eq!(bandwidth(explicit(bitrate + 1), frame_size), above);
            }
        }
    }

    #[test]
    fn decode_rejects_packets_with_too_few_streams() {
        let rate = SampleRate::Hz48000;
        let mut enc = Encoder::new(
            rate,
            &Layout::new(2, 0, &[0, 1]).unwrap(),
            Application::Audio,
        )
        .unwrap();
        let mut dec = Decoder::new(rate, &Layout::new(3, 0, &[0, 1]).unwrap()).unwrap();
        let input: Vec<i16> = (0..2 * 960).map(|i| (i % 100 * 50) as i16).collect();
        let mut packet = [0u8; 4000];
        for _ in 0..5 {
            let len = enc.encode(&input, &mut packet).unwrap();
            assert_eq!(
                dec.decode(Input::Packet(&packet[..len]), &mut [0; 2 * 960]),
                Err(Error::InvalidPacket)
            );
        }
    }

    fn surround_5_1() -> Encoder {
        let family = MappingFamily::Vorbis;
        let mut enc =
            Encoder::surround(SampleRate::Hz48000, 6, family, Application::Audio).unwrap();
        enc.set_bitrate(Bitrate::try_from(192_000).unwrap());
        enc
    }

    #[test]
    fn surround_ignores_bandwidth_settings() {
        let mut enc = surround_5_1();
        enc.set_max_bandwidth(Bandwidth::Wideband);
        enc.set_bandwidth(Some(Bandwidth::Narrowband));
        enc.encode(&[0; 6 * 960], &mut [0; 8000]).unwrap();
        assert_eq!(enc.bandwidth(), Bandwidth::Fullband);
    }

    #[test]
    fn encode_replaces_the_bitrate_of_a_single_stream() {
        let mut enc = surround_5_1();
        enc.encode(&[0; 6 * 960], &mut [0; 8000]).unwrap();
        let bitrate = enc.stream(2).unwrap().bitrate();
        let center = enc.stream_mut(2).unwrap();
        center.set_bitrate(Bitrate::try_from(20_000).unwrap());
        center.set_signal(Some(Signal::Voice));
        enc.encode(&[0; 6 * 960], &mut [0; 8000]).unwrap();
        assert_eq!(enc.stream(2).unwrap().bitrate(), bitrate);
        assert_eq!(enc.stream(2).unwrap().signal(), Some(Signal::Voice));
        assert_eq!(enc.stream(0).unwrap().signal(), None);
    }

    #[test]
    fn cbr_packets_have_the_length_of_the_total_bitrate() {
        let mut enc = surround_5_1();
        enc.set_rate_control(RateControl::Cbr);
        for frame in 0..10 {
            let input: Vec<i16> = (0..6 * 960)
                .map(|i| (i * (frame + 1) % 997 * 20) as i16)
                .collect();
            assert_eq!(enc.encode(&input, &mut [0; 8000]), Ok(192_000 / 8 / 50));
        }
    }

    #[test]
    fn dtx_leaves_two_bytes_per_stream() {
        let mut enc = surround_5_1();
        enc.set_dtx(Dtx::Enabled);
        let mut len = 0;
        for _ in 0..15 {
            len = enc.encode(&[0; 6 * 960], &mut [0; 8000]).unwrap();
        }
        assert_eq!(len, 2 * 4 - 1);
    }

    #[test]
    fn rejected_force_channels_changes_the_coupled_streams() {
        let layout = Layout::new(2, 1, &[0, 1, 2]).unwrap();
        let mut enc = Encoder::new(SampleRate::Hz48000, &layout, Application::Audio).unwrap();
        let stereo = Some(Channels::Stereo);
        assert_eq!(enc.set_force_channels(stereo), Err(Error::BadArg));
        assert_eq!(enc.stream(0).unwrap().force_channels(), stereo);
        assert_eq!(enc.stream(1).unwrap().force_channels(), None);
    }

    /// Returns `frames` frames of noise with 6 channels and `samples` samples per channel.
    fn noise(frames: usize, samples: usize) -> Vec<Vec<f32>> {
        let (mut seed, mut state) = (1u32, [0f32; 6]);
        let mut next = |i: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let sample = seed as i32 as f32 / 2f32.powi(31);
            state[i % 6] += 0.2 * (sample - state[i % 6]);
            state[i % 6]
        };
        (0..frames)
            .map(|_| (0..6 * samples).map(&mut next).collect())
            .collect()
    }

    #[test]
    fn default_bitrates_of_six_channels() {
        for (family, expected) in [
            (MappingFamily::Vorbis, 310.0),
            (MappingFamily::Discrete, 360.0),
        ] {
            let mut enc =
                Encoder::surround(SampleRate::Hz48000, 6, family, Application::Audio).unwrap();
            let bytes: usize = noise(100, 960)
                .iter()
                .map(|pcm| enc.encode_float(pcm, &mut [0; 8000]).unwrap())
                .skip(50)
                .sum();
            let kbps = bytes as f64 * 8.0 / 1000.0;
            assert!((kbps - expected).abs() < 10.0, "{family:?}: {kbps} kb/s");
        }
    }

    #[test]
    fn output_of_1300_bytes_per_stream_holds_the_largest_packet() {
        for (samples, buffer) in [(120, 1300), (960, 1300), (2880, 3 * 1300), (5760, 6 * 1300)] {
            let family = MappingFamily::Discrete;
            let mut enc =
                Encoder::surround(SampleRate::Hz48000, 6, family, Application::Audio).unwrap();
            enc.set_bitrate(Bitrate::Max);
            enc.set_rate_control(RateControl::Vbr);
            let largest = noise(4, samples)
                .iter()
                .map(|pcm| enc.encode_float(pcm, &mut vec![0; 60_000]).unwrap())
                .max()
                .unwrap();
            assert!(largest <= 6 * buffer, "{samples}: {largest}");
            assert!(samples < 960 || largest > 6 * buffer * 9 / 10, "{largest}");
        }
    }

    #[test]
    fn encode_needs_two_bytes_per_stream() {
        let mut enc = surround_5_1();
        for (samples, bytes) in [(960, 2 * 4), (4800, 3 * 4)] {
            let pcm = vec![0; 6 * samples];
            assert!(enc.encode(&pcm, &mut vec![0; bytes]).is_ok());
            assert_eq!(
                enc.encode(&pcm, &mut vec![0; bytes - 2]),
                Err(Error::BufferTooSmall)
            );
        }
    }

    #[test]
    fn lfe_channel_ends_at_400_hz() {
        let level = |hz: usize| {
            let mut enc = surround_5_1();
            let mut dec = Decoder::new(SampleRate::Hz48000, enc.layout()).unwrap();
            let (mut packet, mut pcm) = ([0; 8000], [0f32; 6 * 960]);
            let mut energy = 0.0;
            for frame in 0..20 {
                pcm.fill(0.0);
                for (i, samples) in pcm.chunks_exact_mut(6).enumerate() {
                    let phase = ((frame * 960 + i) * hz % 48_000) as f32 / 48_000.0;
                    samples[5] = 0.5 * (TAU * phase).sin();
                }
                let len = enc.encode_float(&pcm, &mut packet).unwrap();
                dec.decode_float(Input::Packet(&packet[..len]), &mut pcm)
                    .unwrap();
                if frame >= 10 {
                    energy += pcm.iter().skip(5).step_by(6).map(|x| x * x).sum::<f32>();
                }
            }
            (energy / (10.0 * 960.0)).sqrt()
        };
        for hz in [50, 200, 300] {
            assert!(level(hz) > 0.3, "{hz} Hz: {}", level(hz));
        }
        for hz in [600, 1000, 3000] {
            assert!(level(hz) < 0.03, "{hz} Hz: {}", level(hz));
        }
    }
}
