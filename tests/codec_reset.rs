//! Checks that every codec works after a reset like a new one.

use opurs::{
    Application, Bitrate, Channels, Decoder, Encoder, Error, InbandFec, Input, Mode, PacketLoss,
    SampleRate, custom,
    multistream::{self, MappingFamily},
    packet::Packet,
    projection,
};

const RATE: SampleRate = SampleRate::Hz48000;
/// Samples of a frame of 20 ms in each channel.
const FRAME: usize = 960;
/// Bitrates for one or two channels that select SILK, hybrid and CELT for speech.
const BITRATES: [i32; 3] = [10_000, 32_000, 96_000];

type Packets = Vec<Vec<u8>>;

/// Returns 200 ms of a gliding tone with noise and pauses for each bitrate.
fn frames(channels: usize) -> Vec<Vec<f32>> {
    let mut noise = 1_u32;
    let mut phase = 0.0_f32;
    (0..10 * BITRATES.len())
        .map(|frame| {
            let level = [0.3, 0.2, 0.0, 0.4][frame % 4];
            (0..FRAME)
                .flat_map(|i| {
                    phase = (phase + 0.02 + (frame * FRAME + i) as f32 * 1e-6) % 6.0;
                    noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let noise = (noise >> 16) as f32 / 65_536.0 - 0.5;
                    (0..channels)
                        .map(move |c| level * ((phase - 3.0) / 3.0 + noise / (c + 1) as f32))
                })
                .collect()
        })
        .collect()
}

/// Checks that `run` returns the same with a new codec, after a reset, and with a clone after it.
fn check<C: Clone, T: PartialEq>(mut codec: C, reset: fn(&mut C), run: impl Fn(&mut C) -> T) -> T {
    let new = run(&mut codec);
    reset(&mut codec);
    let mut clone = codec.clone();
    assert!(run(&mut codec) == new, "the result differs after a reset");
    assert!(run(&mut clone) == new, "the result differs with a clone");
    new
}

/// Codes `frames` with a part of them at each bitrate.
fn encode(
    frames: &[Vec<f32>],
    mut encode: impl FnMut(Option<Bitrate>, &[f32], &mut [u8]) -> Result<usize, Error>,
) -> Packets {
    let mut packets = Packets::new();
    for (i, frame) in frames.iter().enumerate() {
        let streams = (frame.len() / FRAME).div_ceil(2) as i32;
        let bitrate = (i % 10 == 0).then(|| (BITRATES[i / 10] * streams).try_into().unwrap());
        let mut packet = vec![0; 8000];
        let len = encode(bitrate, frame, &mut packet).unwrap();
        packet.truncate(len);
        packets.push(packet);
    }
    packets
}

/// Decodes `packets` with a few losses.
fn decode(
    packets: &Packets,
    channels: usize,
    mut decode: impl FnMut(Input<'_>, &mut [f32]) -> Result<usize, Error>,
) -> Vec<u32> {
    let mut samples = Vec::new();
    for (i, packet) in packets.iter().enumerate() {
        let mut pcm = vec![0.0; FRAME * channels];
        let input = match i % 7 {
            5 => Input::Lost,
            _ => Input::Packet(packet),
        };
        decode(input, &mut pcm).unwrap();
        samples.extend(pcm.iter().map(|sample| sample.to_bits()));
    }
    samples
}

#[test]
fn opus_codecs_work_after_a_reset_like_new() {
    for channels in [Channels::Mono, Channels::Stereo] {
        let frames = frames(channels as usize);
        for application in [
            Application::Voip,
            Application::Audio,
            Application::RestrictedLowDelay,
        ] {
            let mut encoder = Encoder::new(RATE, channels, application).unwrap();
            // With FEC, speech never goes to CELT.
            if application == Application::Audio {
                encoder.set_inband_fec(InbandFec::Enabled);
                encoder.set_packet_loss(PacketLoss::try_from(10).unwrap());
            }
            let packets = check(encoder, Encoder::reset, |encoder| {
                encode(&frames, |bitrate, pcm, packet| {
                    bitrate.into_iter().for_each(|b| encoder.set_bitrate(b));
                    encoder.encode_float(pcm, packet)
                })
            });
            if application == Application::Voip {
                let modes = packets
                    .iter()
                    .map(|packet| Packet::parse(packet).unwrap().mode());
                let modes: Vec<_> = modes.collect();
                for mode in [Mode::SilkOnly, Mode::Hybrid, Mode::CeltOnly] {
                    assert!(modes.contains(&mode), "no packet in {mode:?} of {modes:?}");
                }
            }
            let decoder = Decoder::new(RATE, channels).unwrap();
            check(decoder, Decoder::reset, |decoder| {
                decode(&packets, channels as usize, |input, pcm| {
                    decoder.decode_float(input, pcm)
                })
            });
        }
    }
}

#[test]
fn multistream_codecs_work_after_a_reset_like_new() {
    let frames = frames(6);
    let (family, application) = (MappingFamily::Vorbis, Application::Audio);
    let encoder = multistream::Encoder::surround(RATE, 6, family, application).unwrap();
    let decoder = multistream::Decoder::new(RATE, encoder.layout()).unwrap();
    let packets = check(encoder, multistream::Encoder::reset, |encoder| {
        encode(&frames, |bitrate, pcm, packet| {
            bitrate.into_iter().for_each(|b| encoder.set_bitrate(b));
            encoder.encode_float(pcm, packet)
        })
    });
    check(decoder, multistream::Decoder::reset, |decoder| {
        decode(&packets, 6, |input, pcm| decoder.decode_float(input, pcm))
    });
}

#[test]
fn projection_codecs_work_after_a_reset_like_new() {
    let frames = frames(9);
    let family = MappingFamily::AmbisonicsProjection;
    let encoder = projection::Encoder::new(RATE, 9, family, Application::Audio).unwrap();
    let matrix = encoder.demixing_matrix();
    let decoder = projection::Decoder::new(RATE, encoder.layout(), &matrix).unwrap();
    let packets = check(encoder, projection::Encoder::reset, |encoder| {
        encode(&frames, |bitrate, pcm, packet| {
            bitrate.into_iter().for_each(|b| encoder.set_bitrate(b));
            encoder.encode_float(pcm, packet)
        })
    });
    check(decoder, projection::Decoder::reset, |decoder| {
        decode(&packets, 9, |input, pcm| decoder.decode_float(input, pcm))
    });
}

#[test]
fn custom_codecs_work_after_a_reset_like_new() {
    for channels in [Channels::Mono, Channels::Stereo] {
        let frames = frames(channels as usize);
        let encoder = custom::Encoder::new(RATE, channels).unwrap();
        let packets = check(encoder, custom::Encoder::reset, |encoder| {
            encode(&frames, |_, pcm, packet| {
                encoder.encode_float(pcm, &mut packet[..160])
            })
        });
        let decoder = custom::Decoder::new(RATE, channels).unwrap();
        check(decoder, custom::Decoder::reset, |decoder| {
            decode(&packets, channels as usize, |input, pcm| {
                decoder.decode_float(input, pcm)
            })
        });
    }
}
