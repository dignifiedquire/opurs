//! Restores lost speech from deep redundancy (DRED) in later packets.
//!
//! A deep learning based redundancy encoder enhances audio in lossy networks by
//! embedding up to one second of recovery data in the padding data of each
//! packet. The underlying algorithm behind encoding and decoding the recovery
//! data is called the deep redundancy (DRED) algorithm. By leveraging the padding
//! data within the packet, DRED is fully backward compatible with prior revisions
//! of Opus.
//!
//! After a loss, the next packet that arrives contains this data for the lost
//! speech, and a neural network generates the speech from it. The data holds only
//! a coarse spectrum and the pitch of the voice for every 10 ms. The restored
//! speech therefore sounds similar to the original, but its samples differ.
//!
//! DRED fills long gaps. The other ways to handle a loss suit other cases:
//!
//! | Loss | Best way | Reason |
//! |---|---|---|
//! | A single packet of speech | [`Input::Fec`] | FEC data is a coded copy of the signal itself, and needs no models |
//! | Several packets of speech in a row | This module | FEC data covers only the last lost packet |
//! | Music | [`Input::Lost`] | The models are trained on speech |
//!
//! # Requirements
//!
//! Sender and receiver both need the feature `dred` and its models. The feature
//! `builtin-weights` compiles the models in, and every new [`Encoder`],
//! [`Decoder`] and [`DredDecoder`] then has them. Without this feature, each of
//! the three loads them with its method `set_dnn_blob`.
//!
//! A [`Decoder`] without models gives no error. It only conceals the loss as
//! with [`Input::Lost`].
//!
//! **The format is still experimental.** Its standardization process is at the
//! IETF, in
//! [draft-ietf-mlcodec-opus-dred](https://datatracker.ietf.org/doc/draft-ietf-mlcodec-opus-dred/).
//! Packets carry the version of the format, and [`DredDecoder::parse`] ignores
//! DRED data of any other version. Update sender and receiver together.
//!
//! # Sending
//!
//! The encoder needs three settings:
//!
//! 1. [`Encoder::set_dred_duration`] sets how much speech each packet covers.
//!    The default is none.
//! 2. [`Encoder::set_packet_loss`] sets the expected loss. At 0, the default,
//!    packets carry no DRED data, except in the unused bytes of
//!    [`RateControl::Cbr`](crate::RateControl::Cbr).
//! 3. [`Encoder::set_bitrate`] has to leave room for the copy, because the copy
//!    takes its bits from the bitrate.
//!
//! The bitrate and the expected loss decide how much of the duration fits. This
//! table shows the average of two recordings of speech after the first second,
//! the test vectors 4 and 6 of [RFC
//! 8251](https://www.rfc-editor.org/rfc/rfc8251). They are coded in mono and in
//! packets of 20 ms, with the longest duration and without FEC. Other voices
//! give other values:
//!
//! | Expected loss | 24 kb/s | 28 kb/s | 40 kb/s | 64 kb/s | 96 kb/s |
//! |---|---|---|---|---|---|
//! | 1 percent | None | None | None | None | 15 ms |
//! | 3 percent | None | None | 15 ms | 140 ms | 380 ms |
//! | 5 percent | 15 ms | 170 ms | 260 ms | 420 ms | 1010 ms |
//! | 10 percent | 55 ms | 210 ms | 330 ms | 460 ms | 1010 ms |
//! | 20 percent | 130 ms | 400 ms | 530 ms | 620 ms | 1010 ms |
//!
//! More bitrate also improves the quality of the copy, and can then shorten it.
//! At 5 percent, packets with 32 kb/s cover only about 100 ms.
//!
//! At 20 percent, the copy takes about 18 of 40 kb/s, and about 34 of 64 kb/s.
//! The speech itself gets the rest. A shorter duration leaves more for it.
//!
//! - **Longer packets cover more.** At 64 kb/s and 20 percent, packets of 40 ms
//!   cover about 1010 ms, packets of 10 ms about 230 ms, and packets of 5 ms
//!   only about 40 ms.
//! - **FEC and DRED compete for the bitrate.** With
//!   [`InbandFec::Enabled`](crate::InbandFec::Enabled) and 20 percent, packets
//!   cover about 100 ms at 40 kb/s, and about 300 ms at 64 kb/s.
//! - **Silence is left out.** During a pause, the copy still covers the speech
//!   before the pause. [`DredSpan::end`] then says about how many samples
//!   before the packet that speech ended.
//! - [`Encoder::reset`] sets the duration back to 0.
//!
//! # Receiving
//!
//! The receiver has to wait for the next packet before it can fill the gap. Its
//! playback must run late by at least the longest gap to be restored.
//!
//! After a loss, the first packet to arrive goes through four steps:
//!
//! 1. [`DredDecoder::parse`] reads the DRED data of the packet into a [`Dred`].
//!    The returned [`DredSpan`] says how much of the gap it covers.
//! 2. If the span is empty, each lost packet is concealed with [`Input::Lost`].
//! 3. Otherwise, each lost packet takes a call of [`Decoder::decode_dred`],
//!    from the oldest to the newest.
//! 4. The packet itself is decoded as [`Input::Packet`].
//!
//! The offset of [`Decoder::decode_dred`] is the position of the redundancy to
//! decode (in samples before the beginning of the real audio data in the packet).
//! These are the offsets for three lost packets of 20 ms at 48 kHz:
//!
//! ```text
//! offset          2880      1920      960       0
//!                  |         |         |         |
//!        received  |  lost   |  lost   |  lost   |  received, with DRED data
//! ```
//!
//! A part of the gap outside of the span is concealed as with [`Input::Lost`],
//! so the calls always fill the whole gap.
//!
//! # Example
//!
//! Five packets in a row are lost, and the next one restores all of them:
//!
//! ```
//! # #[cfg(feature = "builtin-weights")]
//! # {
//! use opurs::{
//!     Application, Bitrate, Channels, Decoder, DredDuration, Encoder, Input, PacketLoss,
//!     SampleRate,
//!     dred::{Dred, DredDecoder, Processing},
//! };
//!
//! // 20 ms at 16 kHz.
//! const FRAME: usize = 320;
//! let rate = SampleRate::Hz16000;
//!
//! let mut encoder = Encoder::new(rate, Channels::Mono, Application::Voip)?;
//! encoder.set_bitrate(Bitrate::try_from(40_000)?);
//! encoder.set_packet_loss(PacketLoss::try_from(20)?);
//! encoder.set_dred_duration(DredDuration::try_from(50)?);
//!
//! // A second of a buzz with the pitch of a voice.
//! let buzz: Vec<i16> = (0..50 * FRAME)
//!     .map(|i| {
//!         (1..20)
//!             .map(|h| (i as f32 * 0.05 * h as f32).sin() * 1500.0)
//!             .sum::<f32>() as i16
//!     })
//!     .collect();
//! let mut received = Vec::new();
//! for frame in buzz.chunks(FRAME) {
//!     let mut packet = vec![0u8; 1500];
//!     let len = encoder.encode(frame, &mut packet)?;
//!     packet.truncate(len);
//!     received.push(Some(packet));
//! }
//! received[30..35].fill(None);
//!
//! let dred_decoder = DredDecoder::new()?;
//! let mut dred = Dred::new();
//! let mut decoder = Decoder::new(rate, Channels::Mono)?;
//! let mut pcm = [0i16; FRAME];
//! let mut output = Vec::new();
//! let mut lost = 0;
//! for packet in &received {
//!     let Some(packet) = packet else {
//!         lost += 1;
//!         continue;
//!     };
//!     if lost > 0 {
//!         let gap = lost * FRAME;
//!         let span = dred_decoder.parse(packet, gap, rate, Processing::Now, &mut dred)?;
//!         for i in (1..=lost).rev() {
//!             if span.available > 0 {
//!                 decoder.decode_dred(&dred, i * FRAME, &mut pcm)?;
//!             } else {
//!                 decoder.decode(Input::Lost, &mut pcm)?;
//!             }
//!             output.extend_from_slice(&pcm);
//!         }
//!         lost = 0;
//!     }
//!     decoder.decode(Input::Packet(packet), &mut pcm)?;
//!     output.extend_from_slice(&pcm);
//! }
//! assert_eq!(output.len(), buzz.len());
//!
//! // The end of the gap is about as loud as the sound before it.
//! let level = |frame: usize| {
//!     let samples = &output[frame * FRAME..][..FRAME];
//!     samples
//!         .iter()
//!         .map(|&x| f32::from(x).powi(2))
//!         .sum::<f32>()
//!         .sqrt()
//! };
//! assert!(level(34) > 0.5 * level(29));
//! # }
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! # Further options
//!
//! - **FEC for the last packet:** if
//!   [`Packet::has_lbrr`](crate::packet::Packet::has_lbrr) returns `true`,
//!   [`Input::Fec`] can take the place of the last call with DRED data.
//! - **Parsing every packet:** a receiver that wants to know the span of each
//!   packet on arrival can parse with [`Processing::Deferred`]. This skips the
//!   costly step, and [`DredDecoder::process`] makes up for it after a loss.
//! - **Several streams:** a [`DredDecoder`] keeps nothing between packets, so
//!   all streams can share it. Each stream needs its own [`Decoder`].
//! - **Low complexity:** DRED works at every [`Complexity`](crate::Complexity)
//!   of the decoder.
//!
//! # Limits
//!
//! - DRED restores sound up to 8 kHz.
//! - The copy is mono, so restored speech loses most of its stereo image.
//! - [`crate::multistream`] and [`crate::projection`] cannot restore audio from
//!   DRED data. For this, split their packets into single streams with
//!   [`split_multistream`](crate::packet::split_multistream). With projection, the
//!   program then also has to apply the demixing matrix.
//!
//! [`Decoder`]: crate::Decoder
//! [`Decoder::decode_dred`]: crate::Decoder::decode_dred
//! [`Encoder`]: crate::Encoder
//! [`Encoder::reset`]: crate::Encoder::reset
//! [`Encoder::set_bitrate`]: crate::Encoder::set_bitrate
//! [`Encoder::set_dred_duration`]: crate::Encoder::set_dred_duration
//! [`Encoder::set_packet_loss`]: crate::Encoder::set_packet_loss
//! [`Input::Fec`]: crate::Input::Fec
//! [`Input::Lost`]: crate::Input::Lost
//! [`Input::Packet`]: crate::Input::Packet

pub use crate::dnn::dred::decoder::{Dred, DredDecoder, DredSpan, Processing};

#[cfg(test)]
#[cfg(feature = "builtin-weights")]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::{
        Application, Bitrate, Channels, Complexity, Decoder, DredDuration, Encoder, Error, Input,
        PacketLoss, SampleRate, multistream,
        packet::{Repacketizer, split_multistream},
    };

    const RATE: SampleRate = SampleRate::Hz16000;
    const FRAME: usize = 320;

    /// Encodes 1.2 s of a voice-like sound and then `silent` frames of silence.
    fn packets(frame: usize, bitrate: i32, loss: u8, silent: usize) -> Vec<Vec<u8>> {
        let mut encoder = Encoder::new(RATE, Channels::Mono, Application::Voip).unwrap();
        encoder.set_bitrate(Bitrate::try_from(bitrate).unwrap());
        encoder.set_packet_loss(PacketLoss::try_from(loss).unwrap());
        encoder.set_dred_duration(DredDuration::try_from(104).unwrap());
        let mut pcm: Vec<i16> = (0..19_200 / frame * frame)
            .map(|i| {
                let harmonics = (1..20).map(|h| (i as f32 * 0.05 * h as f32).sin());
                (harmonics.sum::<f32>() * 1500.0) as i16
            })
            .collect();
        pcm.resize(pcm.len() + silent * frame, 0);
        pcm.chunks(frame)
            .map(|pcm| {
                let mut packet = vec![0u8; 4000];
                let len = encoder.encode(pcm, &mut packet).unwrap();
                packet.truncate(len);
                packet
            })
            .collect()
    }

    fn span(packet: &[u8]) -> DredSpan {
        DredDecoder::new()
            .unwrap()
            .parse(packet, 16_000, RATE, Processing::Now, &mut Dred::new())
            .unwrap()
    }

    #[test]
    fn coverage_grows_with_loss_and_packet_duration() {
        let covered =
            |frame, bitrate, loss| span(packets(frame, bitrate, loss, 0).last().unwrap()).available;
        assert_eq!(covered(FRAME, 64_000, 0), 0);
        assert_eq!(covered(FRAME, 40_000, 1), 0);
        assert!(covered(FRAME, 40_000, 20) > covered(FRAME, 40_000, 5));
        assert!(covered(2 * FRAME, 64_000, 20) > covered(FRAME, 64_000, 20));
        assert!(covered(FRAME / 4, 64_000, 20) < 1000);
        assert!(covered(FRAME, 96_000, 20) > 14_000);
    }

    #[test]
    fn span_ends_before_a_pause() {
        let packets = packets(FRAME, 40_000, 20, 10);
        let end = span(packets.last().unwrap()).end;
        assert_eq!(span(&packets[59]).end, 0);
        assert!((5 * FRAME..=10 * FRAME).contains(&end), "{end}");
    }

    #[test]
    fn parse_ignores_data_of_another_version() {
        let mut packet = packets(FRAME, 40_000, 20, 0).pop().unwrap();
        assert!(span(&packet).available > 0);
        let version = packet
            .windows(2)
            .rposition(|bytes| bytes == [b'D', 12])
            .unwrap();
        packet[version + 1] -= 1;
        assert_eq!(span(&packet), DredSpan::default());
    }

    #[test]
    fn streams_of_a_multistream_packet_keep_their_dred_data() {
        let layout = multistream::Layout::new(2, 0, &[0, 1]).unwrap();
        let mut encoder = multistream::Encoder::new(RATE, &layout, Application::Voip).unwrap();
        encoder.set_bitrate(Bitrate::try_from(80_000).unwrap());
        encoder.set_packet_loss(PacketLoss::try_from(20).unwrap());
        for stream in 0..2 {
            let encoder = encoder.stream_mut(stream).unwrap();
            encoder.set_dred_duration(DredDuration::try_from(104).unwrap());
        }
        let mut packet = vec![0; 4000];
        let mut len = 0;
        for frame in 0..50 {
            let pcm: Vec<i16> = (0..2 * FRAME)
                .map(|i| {
                    let t = (frame * FRAME + i / 2) as f32;
                    let harmonics = (1..20).map(|h| (t * 0.05 * h as f32).sin());
                    (harmonics.sum::<f32>() * 1500.0) as i16
                })
                .collect();
            len = encoder.encode(&pcm, &mut packet).unwrap();
        }
        let mut repacketizer = Repacketizer::new();
        for stream in split_multistream(&packet[..len], 2).unwrap() {
            repacketizer.clear();
            repacketizer.push_packet(&stream).unwrap();
            let mut single = vec![0; len];
            let len = repacketizer.emit(0..1, &mut single).unwrap();
            assert!(span(&single[..len]).available > 0);
        }
    }

    #[test]
    fn decode_dred_conceals_as_lost_past_the_span() {
        let packets = packets(FRAME, 40_000, 20, 0);
        let mut dred = Dred::new();
        let span = DredDecoder::new()
            .unwrap()
            .parse(&packets[55], 1600, RATE, Processing::Now, &mut dred)
            .unwrap();
        for complexity in [0, 5] {
            let mut decoder = Decoder::new(RATE, Channels::Mono).unwrap();
            decoder.set_complexity(Complexity::try_from(complexity).unwrap());
            for packet in &packets[..30] {
                decoder
                    .decode(Input::Packet(packet), &mut [0; FRAME])
                    .unwrap();
            }
            let conceal = |offset| {
                let mut pcm = [0i16; FRAME];
                decoder
                    .clone()
                    .decode_dred(&dred, offset, &mut pcm)
                    .unwrap();
                pcm
            };
            let mut lost = [0i16; FRAME];
            decoder.clone().decode(Input::Lost, &mut lost).unwrap();
            assert_eq!(conceal(span.available + 10 * FRAME), lost);
            assert_ne!(conceal(FRAME), lost);
        }
    }

    #[test]
    fn decode_dred_conceals_as_lost_without_a_model() {
        let packets = packets(FRAME, 40_000, 20, 0);
        let mut dred = Dred::new();
        DredDecoder::new()
            .unwrap()
            .parse(&packets[31], 1600, RATE, Processing::Now, &mut dred)
            .unwrap();
        let mut decoder = Decoder::new(RATE, Channels::Mono).unwrap();
        decoder.lpcnet.loaded = false;
        for packet in &packets[..30] {
            decoder
                .decode(Input::Packet(packet), &mut [0; FRAME])
                .unwrap();
        }
        let (mut pcm, mut lost) = ([0i16; FRAME], [0i16; FRAME]);
        decoder
            .clone()
            .decode_dred(&dred, 2 * FRAME, &mut pcm)
            .unwrap();
        decoder.decode(Input::Lost, &mut lost).unwrap();
        assert_eq!(pcm, lost);
        assert_ne!(pcm, [0; FRAME]);
    }

    #[test]
    fn decode_dred_needs_processed_data() {
        let packet = packets(FRAME, 40_000, 20, 0).pop().unwrap();
        let dred_decoder = DredDecoder::new().unwrap();
        let mut decoder = Decoder::new(RATE, Channels::Mono).unwrap();
        let mut dred = Dred::new();
        dred_decoder
            .parse(&packet, 1600, RATE, Processing::Deferred, &mut dred)
            .unwrap();
        let mut pcm = [0i16; FRAME];
        assert_eq!(
            decoder.decode_dred(&dred, FRAME, &mut pcm),
            Err(Error::BadArg)
        );
        dred_decoder.process(&mut dred).unwrap();
        assert_eq!(decoder.decode_dred(&dred, FRAME, &mut pcm), Ok(FRAME));
    }
}
