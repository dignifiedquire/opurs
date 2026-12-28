//! Encodes 5.1 surround sound with a tone in each channel, and checks that every tone comes back in
//! its channel.
//!
//! Input and output have the channel order of WAV files. The encoder needs another order, so the
//! program reorders the samples before it. The mapping of the decoder restores the order of WAV.

use std::{array, f32::consts::TAU};

use opurs::{
    Application, Bitrate, Input, SampleRate,
    multistream::{Decoder, Encoder, Layout, MappingFamily},
};

const RATE: usize = 48_000;
const FRAME: usize = RATE / 50;
const CHANNELS: usize = 6;
/// The channels in the order of WAV files, with the frequency of their tone.
const TONES: [(&str, f32); CHANNELS] = [
    ("front left", 400.0),
    ("front right", 500.0),
    ("center", 600.0),
    ("LFE", 50.0),
    ("rear left", 700.0),
    ("rear right", 800.0),
];
/// The WAV channel for each input channel of the encoder.
const ENCODER_ORDER: [usize; CHANNELS] = [0, 2, 1, 4, 5, 3];
/// The input channel of the encoder for each WAV channel.
const WAV_ORDER: [u8; CHANNELS] = [0, 2, 1, 5, 3, 4];

fn main() -> opurs::Result<()> {
    let wav: Vec<[f32; CHANNELS]> = (0..RATE)
        .map(|i| TONES.map(|(_, frequency)| 0.3 * tone(frequency, i).0))
        .collect();

    let rate = SampleRate::Hz48000;
    let family = MappingFamily::Vorbis;
    let mut encoder = Encoder::surround(rate, CHANNELS as u8, family, Application::Audio)?;
    encoder.set_bitrate(Bitrate::try_from(256_000)?);

    // The receiver needs the number of streams, and how many of them are stereo.
    let layout = encoder.layout();
    let (streams, coupled) = (layout.streams() as u8, layout.coupled_streams() as u8);
    let mapping = WAV_ORDER.map(|channel| layout.mapping()[usize::from(channel)]);
    let mut decoder = Decoder::new(rate, &Layout::new(streams, coupled, &mapping)?)?;

    let mut packet = [0u8; 8000];
    let mut bytes = 0;
    let mut decoded = vec![[0f32; CHANNELS]; RATE];
    for (input, output) in wav.chunks(FRAME).zip(decoded.chunks_mut(FRAME)) {
        let frame: Vec<_> = input
            .iter()
            .flat_map(|samples| ENCODER_ORDER.map(|channel| samples[channel]))
            .collect();
        let len = encoder.encode_float(&frame, &mut packet)?;
        decoder.decode_float(Input::Packet(&packet[..len]), output.as_flattened_mut())?;
        bytes += len;
    }
    println!("{bytes} bytes for 1 s of audio in {streams} streams, {coupled} of them stereo");

    // The first packets still lack the audio before them.
    let settled = &decoded[RATE / 2..];
    for (channel, (label, _)) in TONES.iter().enumerate() {
        let levels: [f32; CHANNELS] =
            array::from_fn(|other| level(settled, channel, TONES[other].1));
        println!("{label:11} {levels:.3?}");
        for (other, level) in levels.iter().enumerate() {
            if other == channel {
                assert!((0.27..0.33).contains(level));
            } else {
                assert!(*level < 0.03);
            }
        }
    }
    Ok(())
}

/// Returns the sine and the cosine of `frequency` at sample `i`.
fn tone(frequency: f32, i: usize) -> (f32, f32) {
    // All frequencies are multiples of 50 Hz.
    let period = RATE / 50;
    (TAU * frequency * (i % period) as f32 / RATE as f32).sin_cos()
}

/// Returns the amplitude of the tone with `frequency` in `channel`.
fn level(audio: &[[f32; CHANNELS]], channel: usize, frequency: f32) -> f32 {
    let (mut a, mut b) = (0.0, 0.0);
    for (i, samples) in audio.iter().enumerate() {
        let (sin, cos) = tone(frequency, i);
        a += samples[channel] * sin;
        b += samples[channel] * cos;
    }
    2.0 * a.hypot(b) / audio.len() as f32
}
