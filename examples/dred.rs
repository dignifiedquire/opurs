//! Restores bursts of lost packets from DRED data, and checks that the result comes closer to the
//! original than concealment does.
//!
//! The restored samples differ from the original ones, because a neural network generates them. The
//! program therefore compares the loudness over time.

use std::f32::consts::TAU;

use opurs::{
    Application, Bitrate, Channels, Decoder, DredDuration, Encoder, Input, PacketLoss, SampleRate,
    dred::{Dred, DredDecoder, Processing},
};

const RATE: SampleRate = SampleRate::Hz16000;
/// 20 ms at 16 kHz.
const FRAME: usize = 320;
/// The first packet and the length of each burst of losses.
const BURSTS: [(usize, usize); 4] = [(40, 3), (70, 8), (110, 15), (160, 25)];

fn main() -> opurs::Result<()> {
    let mut encoder = Encoder::new(RATE, Channels::Mono, Application::Voip)?;
    encoder.set_bitrate(Bitrate::try_from(64_000)?);
    encoder.set_packet_loss(PacketLoss::try_from(20)?);
    // 500 ms, the longest burst of losses.
    encoder.set_dred_duration(DredDuration::try_from(50)?);

    let voice = voice(200 * FRAME);
    let mut received = Vec::new();
    for frame in voice.chunks(FRAME) {
        let mut packet = vec![0u8; 1500];
        let len = encoder.encode(frame, &mut packet)?;
        packet.truncate(len);
        received.push(Some(packet));
    }
    for (first, count) in BURSTS {
        received[first..first + count].fill(None);
    }

    let mut concealed = Receiver::new(Recovery::Concealment)?;
    let mut restored = Receiver::new(Recovery::Dred)?;
    for packet in &received {
        concealed.receive(packet.as_deref())?;
        restored.receive(packet.as_deref())?;
    }

    // The output lags the input by the encoder's lookahead.
    let delay = encoder.lookahead();
    for (first, count) in BURSTS {
        let error = |output: &[i16]| {
            let sum: f32 = (first..first + count)
                .map(|frame| {
                    let start = frame * FRAME;
                    let original = loudness(&voice[start - delay..][..FRAME]);
                    (original - loudness(&output[start..][..FRAME])).abs()
                })
                .sum();
            sum / count as f32
        };
        let (concealed, restored) = (error(&concealed.output), error(&restored.output));
        println!(
            "{:3} ms lost: error {concealed:.1} dB concealed, {restored:.1} dB with DRED",
            count * 20
        );
        assert!(restored < concealed && restored < 4.0);
    }
    Ok(())
}

/// Returns `len` samples of a buzz with syllables and a changing pitch, as in speech.
fn voice(len: usize) -> Vec<i16> {
    let mut phase = 0.0;
    (0..len)
        .map(|i| {
            let time = i as f32 / 16_000.0;
            phase += TAU * (150.0 + 40.0 * (TAU * 0.7 * time).sin()) / 16_000.0;
            let buzz: f32 = (1..20).map(|h| (h as f32 * phase).sin() / h as f32).sum();
            // Four syllables per second.
            let syllable = 0.55 - 0.45 * (TAU * 4.0 * time).cos();
            (buzz * syllable * 8000.0) as i16
        })
        .collect()
}

/// Returns the level of `samples` in decibels.
fn loudness(samples: &[i16]) -> f32 {
    let energy: f32 = samples.iter().map(|&x| f32::from(x).powi(2)).sum();
    10.0 * (energy / samples.len() as f32 + 1.0).log10()
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Recovery {
    Concealment,
    Dred,
}

/// A decoder that fills a gap when the packet after it arrives.
struct Receiver {
    decoder: Decoder,
    dred_decoder: DredDecoder,
    dred: Dred,
    recovery: Recovery,
    /// The packets lost since the last one that arrived. A real receiver takes the gap from
    /// sequence numbers or timestamps.
    lost: usize,
    output: Vec<i16>,
}

impl Receiver {
    fn new(recovery: Recovery) -> opurs::Result<Self> {
        Ok(Self {
            decoder: Decoder::new(RATE, Channels::Mono)?,
            dred_decoder: DredDecoder::new()?,
            dred: Dred::new(),
            recovery,
            lost: 0,
            output: Vec::new(),
        })
    }

    /// Takes the next packet of the stream, or `None` for a lost one.
    fn receive(&mut self, packet: Option<&[u8]>) -> opurs::Result<()> {
        let Some(packet) = packet else {
            self.lost += 1;
            return Ok(());
        };
        let mut pcm = [0i16; FRAME];
        let mut available = 0;
        if self.lost > 0 && self.recovery == Recovery::Dred {
            let gap = self.lost * FRAME;
            let span =
                self.dred_decoder
                    .parse(packet, gap, RATE, Processing::Now, &mut self.dred)?;
            available = span.available;
        }
        for i in (1..=self.lost).rev() {
            // `decode_dred` itself conceals the part of the gap that the data does not cover.
            // Without any data it returns an error, so the loop conceals the whole gap.
            if available > 0 {
                self.decoder.decode_dred(&self.dred, i * FRAME, &mut pcm)?;
            } else {
                self.decoder.decode(Input::Lost, &mut pcm)?;
            }
            self.output.extend_from_slice(&pcm);
        }
        self.lost = 0;
        self.decoder.decode(Input::Packet(packet), &mut pcm)?;
        self.output.extend_from_slice(&pcm);
        Ok(())
    }
}
