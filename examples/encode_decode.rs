//! Encodes a second of a 440 Hz sine and decodes it again.

use std::f32::consts::TAU;

use opurs::{Application, Bitrate, Channels, Decoder, Encoder, Input, SampleRate};

const RATE: usize = 48_000;
const FRAME: usize = RATE / 50;

fn main() -> opurs::Result<()> {
    let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)?;
    encoder.set_bitrate(Bitrate::try_from(64_000)?);
    let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Mono)?;

    let sine: Vec<f32> = (0..RATE)
        .map(|i| 0.5 * (TAU * 440.0 * i as f32 / RATE as f32).sin())
        .collect();
    let mut decoded = vec![0.0f32; RATE];
    let mut packet = [0u8; 1500];
    let mut bytes = 0;
    for (input, output) in sine.chunks(FRAME).zip(decoded.chunks_mut(FRAME)) {
        let len = encoder.encode_float(input, &mut packet)?;
        decoder.decode_float(Input::Packet(&packet[..len]), output)?;
        bytes += len;
    }

    // The decoded signal lags the input by the encoder's lookahead.
    let delay = encoder.lookahead();
    let signal: f32 = sine[..RATE - delay].iter().map(|x| x * x).sum();
    let noise: f32 = sine
        .iter()
        .zip(&decoded[delay..])
        .map(|(x, y)| (x - y).powi(2))
        .sum();
    let snr = 10.0 * (signal / noise).log10();
    println!("{bytes} bytes for 1 s of audio, SNR {snr:.1} dB");
    assert!(snr > 20.0);
    Ok(())
}
