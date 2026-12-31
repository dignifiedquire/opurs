//! Inspects, merges, splits and pads packets without decoding them.
//!
//! These tools are for programs that pass packets on, such as servers for
//! calls, recorders and programs that write files. [`crate::Encoder`] and
//! [`crate::Decoder`] need none of them.
//!
//! | Task | Item |
//! |---|---|
//! | Read the duration, bandwidth, channels and mode | [`Packet`], or [`count_samples`] for the duration alone |
//! | Find out whether FEC data can replace a lost packet | [`Packet::has_lbrr`] |
//! | Merge multiple packets, or split packets that have been merged | [`Repacketizer`] |
//! | Hide the length of packets, or fill a fixed size | [`pad`] |
//! | Remove padding and extensions | [`unpad`] |
//! | List the extensions of a packet, such as DRED | [`Packet::extensions`] |
//! | Add extensions to a packet, or keep only some of them | [`add_extensions`] |
//! | Get the packets of the single streams of a multistream packet | [`split_multistream`] |
//! | Bring decoded `f32` audio into the range of integers | [`SoftClip`] |
//!
//! # Example
//!
//! A server merges two packets of 20 ms for a receiver with a slow connection,
//! and brings the result to a fixed length:
//!
//! ```
//! use opurs::{
//!     Application, Channels, Encoder, SampleRate,
//!     packet::{Packet, Repacketizer, pad},
//! };
//!
//! let rate = SampleRate::Hz48000;
//! let mut encoder = Encoder::new(rate, Channels::Mono, Application::Voip)?;
//! let mut first = [0u8; 1500];
//! let mut second = [0u8; 1500];
//! let first_len = encoder.encode(&[0i16; 960], &mut first)?;
//! let second_len = encoder.encode(&[0i16; 960], &mut second)?;
//!
//! let mut repacketizer = Repacketizer::new();
//! repacketizer.push(&first[..first_len])?;
//! repacketizer.push(&second[..second_len])?;
//! let mut merged = [0u8; 600];
//! let len = repacketizer.emit(0..2, &mut merged)?;
//! pad(&mut merged, len)?;
//!
//! let packet = Packet::parse(&merged)?;
//! assert_eq!(packet.frames().len(), 2);
//! assert_eq!(packet.samples(rate), 1920);
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! # Merging and splitting
//!
//! The repacketizer can be used to merge multiple Opus packets into a single
//! packet or alternatively to split Opus packets that have previously been
//! merged. The page of [`Repacketizer`] has an example for both.
//!
//! Merged packets decode to the same samples as the single ones. Every packet
//! on a network has headers of its own, so fewer packets need less bandwidth.
//! In return, the delay rises, and a lost packet takes more audio with it.
//!
//! # Padding
//!
//! [`pad`] and [`unpad`] do not change the audio. The padding can hold
//! extensions, such as DRED and the quality extension, and **[`unpad`] removes
//! them too**.
//!
//! For packets of a fixed length, [`RateControl::Cbr`](crate::RateControl::Cbr)
//! is better, because the encoder can use the bytes for the audio.
//!
//! # Extensions
//!
//! An [`Extension`] adds data to a frame of a packet. Decoders that do not support
//! it ignore it, so a sender can also try out an extension of its own.
//!
//! [`Repacketizer::emit`] and [`pad`] keep the extensions of a packet. A server
//! that merges packets therefore needs [`add_extensions`] only for new ones, after
//! the merge.
//!
//! # Multistream packets
//!
//! [`Packet::parse`], [`Repacketizer`], [`pad`], [`unpad`] and [`add_extensions`]
//! expect packets of a single stream. **They often take a multistream packet
//! without an error, and then misread or damage it.** Only these functions support
//! multistream packets:
//!
//! - [`count_samples`]
//! - [`pad_multistream`] and [`unpad_multistream`]
//! - [`split_multistream`]
//!
//! [`split_multistream`] returns a [`Packet`] for each stream.
//! [`Repacketizer::push_packet`] takes it, and [`Repacketizer::emit`] then writes a
//! normal packet of a single stream.

pub use crate::opus::{
    extensions::Extension,
    packet::{Packet, count_samples, split_multistream},
    repacketizer::{Repacketizer, add_extensions, pad, pad_multistream, unpad, unpad_multistream},
    soft_clip::SoftClip,
};

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{
        Application, Bitrate, Channels, Decoder, Encoder, Error, Input, SampleRate,
        multistream::{self, MappingFamily},
    };

    const RATE: SampleRate = SampleRate::Hz48000;

    fn decode(packets: &[Vec<u8>]) -> Vec<i16> {
        let mut decoder = Decoder::new(RATE, Channels::Mono).unwrap();
        let mut output = Vec::new();
        for packet in packets {
            let mut pcm = [0i16; 5760];
            let len = decoder.decode(Input::Packet(packet), &mut pcm).unwrap();
            output.extend_from_slice(&pcm[..len]);
        }
        output
    }

    #[test]
    fn merged_split_and_padded_packets_decode_to_the_same_samples() {
        for (application, bitrate, frame) in [
            (Application::Voip, 24_000, 960),
            (Application::Audio, 96_000, 960),
            (Application::RestrictedLowDelay, 96_000, 120),
        ] {
            let mut encoder = Encoder::new(RATE, Channels::Mono, application).unwrap();
            encoder.set_bitrate(Bitrate::try_from(bitrate).unwrap());
            let pcm: Vec<i16> = (0..30 * frame).map(|i| 50 * (i % 320) as i16).collect();
            let packets: Vec<Vec<u8>> = pcm
                .chunks(frame)
                .map(|pcm| {
                    let mut packet = vec![0u8; 1500];
                    let len = encoder.encode(pcm, &mut packet).unwrap();
                    packet.truncate(len);
                    packet
                })
                .collect();

            let mut repacketizer = Repacketizer::new();
            let (mut merged, mut split) = (Vec::new(), Vec::new());
            for group in packets.chunks(3) {
                let mut packet = vec![0u8; 3 * 1277];
                repacketizer.clear();
                if group
                    .iter()
                    .any(|packet| repacketizer.push(packet).is_err())
                {
                    merged.extend_from_slice(group);
                    split.extend_from_slice(group);
                    continue;
                }
                let len = repacketizer.emit(0..3, &mut packet).unwrap();
                packet.truncate(len);
                repacketizer.clear();
                repacketizer.push(&packet).unwrap();
                merged.push(packet);
                for i in 0..3 {
                    let mut packet = vec![0u8; 1277];
                    let len = repacketizer.emit(i..i + 1, &mut packet).unwrap();
                    packet.truncate(len);
                    split.push(packet);
                }
            }
            let mut padded = merged.clone();
            for packet in &mut padded {
                let len = packet.len();
                packet.resize(len + 300, 0);
                pad(packet, len).unwrap();
            }

            assert!(merged.len() < packets.len());
            let expected = decode(&packets);
            assert_eq!(decode(&merged), expected);
            assert_eq!(decode(&split), expected);
            assert_eq!(decode(&padded), expected);
            for (padded, packet) in padded.iter_mut().zip(&merged) {
                let len = unpad(padded).unwrap();
                assert_eq!(padded[..len], packet[..]);
            }
        }
    }

    #[test]
    fn emit_needs_a_byte_per_frame_more_than_the_packets_without_extensions() {
        let mut repacketizer = Repacketizer::new();
        let mut submitted = 0;
        for len in [300, 301, 302] {
            let packet = vec![0x80; 1 + len];
            repacketizer.push(&packet).unwrap();
            submitted += packet.len();
        }
        let mut out = vec![0; 3 + submitted];
        assert_eq!(repacketizer.emit(0..3, &mut out), Ok(out.len()));
    }

    #[test]
    fn extensions_can_need_more_than_a_byte_per_frame() {
        let mut repacketizer = Repacketizer::new();
        let mut submitted = 0;
        for (id, len) in [(124, 300), (125, 301)] {
            // A single frame, and an extension of 254 bytes in the padding.
            let mut packet = vec![0x83, 0x41, 254];
            packet.resize(packet.len() + len, 0);
            packet.push(id << 1);
            packet.resize(packet.len() + 253, 0);
            repacketizer.push(&packet).unwrap();
            submitted += packet.len();
        }
        let mut out = vec![0; 2 + submitted + 1];
        let len = out.len();
        assert_eq!(
            repacketizer.emit(0..2, &mut out[..len - 1]),
            Err(Error::BufferTooSmall)
        );
        assert_eq!(repacketizer.emit(0..2, &mut out), Ok(len));
    }

    #[test]
    fn extensions_need_an_id_and_data_that_the_format_can_code() {
        for (id, data, is_valid) in [
            (0, &b""[..], false),
            (2, b"", false),
            (3, b"", true),
            (31, b"a", true),
            (31, b"ab", false),
            (32, b"ab", true),
            (127, b"", true),
            (128, b"", false),
        ] {
            let extension = Extension::new(id, 0, data);
            let expected = is_valid.then_some((id, data)).ok_or(Error::BadArg);
            assert_eq!(extension.map(|ext| (ext.id(), ext.data())), expected);
        }
    }

    #[test]
    fn extensions_end_after_a_malformed_one() {
        // The length of the second extension exceeds the padding.
        let packet = [0x83, 0x41, 7, 3 << 1 | 1, 9, 33 << 1 | 1, 5, 0, 4 << 1, 0];
        let packet = Packet::parse(&packet).unwrap();
        let mut extensions = packet.extensions();
        assert_eq!(extensions.next(), Some(Extension::new(3, 0, &[9])));
        assert_eq!(extensions.next(), Some(Err(Error::InvalidPacket)));
        assert_eq!(extensions.next(), None);
        assert_eq!(extensions.next(), None);
    }

    #[test]
    fn merged_packets_keep_the_extensions_of_each_frame() {
        let mut encoder = Encoder::new(RATE, Channels::Mono, Application::Audio).unwrap();
        encoder.set_bitrate(Bitrate::try_from(96_000).unwrap());
        let (mut packets, mut merged, mut repacketizer) =
            (Vec::new(), vec![0; 5000], Repacketizer::new());
        for frame in 0..3 {
            let pcm: Vec<i16> = (0..960).map(|i| 50 * ((i + frame) % 320) as i16).collect();
            let mut packet = vec![0; 1500];
            let len = encoder.encode(&pcm, &mut packet).unwrap();
            packets.push(packet[..len].to_vec());
            let data = [frame as u8; 5];
            let extension = Extension::new(120, 0, &data).unwrap();
            let len = add_extensions(&mut packet, len, &[extension]).unwrap();
            repacketizer.push(&packet[..len]).unwrap();
        }
        let len = repacketizer.emit(0..3, &mut merged).unwrap();
        let own = [(122, b"server"), (121, b"router")]
            .map(|(id, data)| Extension::new(id, 2, data).unwrap());
        let len = add_extensions(&mut merged, len, &own).unwrap();
        pad(&mut merged[..4000], len).unwrap();
        merged.truncate(4000);

        let mut extensions: Vec<Extension<'_>> = Packet::parse(&merged)
            .unwrap()
            .extensions()
            .collect::<Result<_, _>>()
            .unwrap();
        extensions.sort_by_key(Extension::frame);
        let expected = [
            Extension::new(120, 0, &[0; 5]).unwrap(),
            Extension::new(120, 1, &[1; 5]).unwrap(),
            own[0],
            own[1],
            Extension::new(120, 2, &[2; 5]).unwrap(),
        ];
        assert_eq!(extensions, expected);
        assert_eq!(decode(&[merged]), decode(&packets));
    }

    #[test]
    fn split_streams_decode_to_the_channels_of_the_multistream_decoder() {
        let layout = multistream::Layout::new(3, 1, &[0, 1, 2, 3]).unwrap();
        for (application, bitrate, samples) in [
            (Application::Audio, 400_000, 120),
            (Application::Voip, 40_000, 960),
            (Application::Voip, 90_000, 960),
            (Application::Audio, 300_000, 960),
            (Application::Voip, 60_000, 5760),
        ] {
            let mut encoder = multistream::Encoder::new(RATE, &layout, application).unwrap();
            encoder.set_bitrate(Bitrate::try_from(bitrate).unwrap());
            let mut decoder = multistream::Decoder::new(RATE, &layout).unwrap();
            let mut decoders = [Channels::Stereo, Channels::Mono, Channels::Mono]
                .map(|channels| (channels as usize, Decoder::new(RATE, channels).unwrap()));
            let mut repacketizer = Repacketizer::new();
            for frame in 0..6 {
                let pcm: Vec<i16> = (0..4 * samples)
                    .map(|i| {
                        let (t, channel) = (frame * samples + i / 4, i % 4);
                        ((t % (150 + 40 * channel)) * 60) as i16
                    })
                    .collect();
                let mut packet = vec![0; 8000];
                let len = encoder.encode(&pcm, &mut packet).unwrap();
                packet.truncate(len);
                // The conversions to `i16` of the two decoders round ties differently on Arm, as in C.
                let mut expected = vec![0.0f32; 4 * samples];
                decoder
                    .decode_float(Input::Packet(&packet), &mut expected)
                    .unwrap();

                let mut first_channel = 0;
                let streams = split_multistream(&packet, 3).unwrap();
                for (stream, (channels, decoder)) in streams.zip(&mut decoders) {
                    repacketizer.clear();
                    repacketizer.push_packet(&stream).unwrap();
                    let mut single = vec![0; len];
                    let frames = 0..repacketizer.frame_count();
                    let len = repacketizer.emit(frames, &mut single).unwrap();
                    let mut pcm = vec![0.0f32; *channels * samples];
                    let decoded = decoder.decode_float(Input::Packet(&single[..len]), &mut pcm);
                    assert_eq!(decoded, Ok(samples));
                    let expected = expected
                        .chunks(4)
                        .flat_map(|samples| &samples[first_channel..first_channel + *channels]);
                    assert!(
                        pcm.iter().eq(expected),
                        "{bitrate} {samples} {first_channel}"
                    );
                    first_channel += *channels;
                }
                assert_eq!(first_channel, 4);
            }
        }
    }

    #[test]
    fn split_multistream_checks_all_streams_before_the_first_one() {
        let (delimited, last) = ([0xf8, 2, 1, 2], [0xf8, 3, 4]);
        let packet = [&delimited[..], &delimited, &last].concat();
        let split = |packet: &[u8], streams| {
            split_multistream(packet, streams).map(|streams| {
                let frames = streams.map(|stream| stream.frames().flatten().sum::<u8>());
                frames.collect::<Vec<_>>()
            })
        };
        assert_eq!(split(&packet, 3), Ok(vec![3, 3, 7]));
        assert_eq!(split(&packet, 0), Err(Error::BadArg));
        assert_eq!(split(&packet, 4), Err(Error::InvalidPacket));
        assert_eq!(split(&packet[..8], 3), Err(Error::InvalidPacket));
        assert_eq!(split(&[], 1), Err(Error::InvalidPacket));
        let ms10 = [&delimited[..], &[0xf0, 3, 4]].concat();
        assert_eq!(split(&ms10, 2), Err(Error::InvalidPacket));
    }

    #[test]
    fn push_packet_merges_the_packets_of_a_stream() {
        let first = [0xf8, 2, 1, 2, 0xf8, 3, 4];
        let second = [0xf8, 3, 5, 6, 7, 0xf8, 8];
        let mut repacketizer = Repacketizer::new();
        for packet in [first, second] {
            let stream = split_multistream(&packet, 2).unwrap().next().unwrap();
            repacketizer.push_packet(&stream).unwrap();
        }
        let mut out = [0; 20];
        let len = repacketizer.emit(0..2, &mut out).unwrap();
        assert_eq!(out[..len], [0xfa, 2, 1, 2, 5, 6, 7]);
    }

    #[test]
    fn unpad_multistream_removes_invalid_extensions_before_a_split() {
        // The length of the extension in the first stream exceeds its padding.
        let mut packet = [0xfb, 0x41, 2, 1, 7, 33 << 1 | 1, 9, 0xf8, 5];
        let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
        let mut decoder = multistream::Decoder::new(RATE, &layout).unwrap();
        let decoded = decoder.decode(Input::Packet(&packet), &mut [0; 2 * 960]);
        assert_eq!(decoded, Ok(960));

        let convert_first = |packet: &[u8]| {
            let mut repacketizer = Repacketizer::new();
            let stream = split_multistream(packet, 2).unwrap().next().unwrap();
            repacketizer.push_packet(&stream).unwrap();
            let mut out = [0; 9];
            let len = repacketizer.emit(0..1, &mut out)?;
            Ok(out[..len].to_vec())
        };
        assert_eq!(convert_first(&packet), Err(Error::InvalidPacket));
        let len = unpad_multistream(&mut packet, 2).unwrap();
        assert_eq!(convert_first(&packet[..len]), Ok(vec![0xf8, 7]));
    }

    #[test]
    fn add_extensions_uses_the_room_of_old_padding() {
        let mut packet = [0x80, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        pad(&mut packet, 4).unwrap();
        let extension = Extension::new(120, 0, b"data").unwrap();
        let (mut buf, len) = (packet, packet.len());
        let new_len = add_extensions(&mut buf, len, &[extension]).unwrap();
        let packet = Packet::parse(&buf[..new_len]).unwrap();
        assert_eq!(packet.frames().next(), Some(&[1, 2, 3][..]));
        assert!(packet.extensions().eq([Ok(extension)]));
    }

    #[test]
    fn add_extensions_keeps_the_packet_after_an_error() {
        // Two equal frames in a code 3 packet. A new packet has code 1.
        let packet = [0x83, 2, 1, 2, 3, 4, 5, 6];
        let mut buf = [0; 20];
        buf[..8].copy_from_slice(&packet);
        for (len, frame, data, error) in [
            (0, 0, &b""[..], Error::BadArg),
            (21, 0, b"", Error::BadArg),
            (7, 0, b"", Error::InvalidPacket),
            (8, 2, b"", Error::BadArg),
            (8, 1, b"too much data", Error::BufferTooSmall),
        ] {
            let extension = Extension::new(120, frame, data).unwrap();
            assert_eq!(add_extensions(&mut buf, len, &[extension]), Err(error));
            assert_eq!(buf[..8], packet);
        }
    }

    #[test]
    fn functions_for_single_streams_damage_multistream_packets() {
        let mut encoder =
            multistream::Encoder::surround(RATE, 6, MappingFamily::Vorbis, Application::Audio)
                .unwrap();
        encoder.set_bitrate(Bitrate::try_from(256_000).unwrap());
        let mut decoder = multistream::Decoder::new(RATE, encoder.layout()).unwrap();
        let streams = usize::from(encoder.layout().streams());
        for frame in 0..10 {
            let pcm: Vec<i16> = (0..6 * 960)
                .map(|i| ((frame + 1) * i % 997 * 20) as i16)
                .collect();
            let mut packet = vec![0; 3000];
            let len = encoder.encode(&pcm, &mut packet[..2000]).unwrap();
            assert_eq!(count_samples(&packet[..len], RATE), Ok(960));
            assert!(Packet::parse(&packet[..len]).is_ok());

            let mut padded = packet.clone();
            pad_multistream(&mut padded, len, streams).unwrap();
            assert!(
                decoder
                    .decode(Input::Packet(&padded), &mut [0; 6 * 960])
                    .is_ok()
            );
            pad(&mut packet, len).unwrap();
            assert!(
                decoder
                    .decode(Input::Packet(&packet), &mut [0; 6 * 960])
                    .is_err()
            );
        }
    }
}
