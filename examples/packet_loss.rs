//! Recovers lost packets from the in-band FEC data of the next packet, and checks that the result
//! comes closer to the stream without losses than concealment does.

use std::f32::consts::TAU;

use opurs::{
    Application, Channels, Decoder, Encoder, InbandFec, Input, PacketLoss, SampleRate,
    packet::Packet,
};

// 20 ms at 16 kHz.
const FRAME: usize = 320;

fn main() -> opurs::Result<()> {
    let mut encoder = Encoder::new(SampleRate::Hz16000, Channels::Mono, Application::Voip)?;
    encoder.set_inband_fec(InbandFec::Enabled);
    encoder.set_packet_loss(PacketLoss::try_from(20)?);

    // The encoder adds FEC data only to speech. This buzz has the harmonics of a voice, and its
    // pitch swings between 100 and 200 Hz.
    let mut phase = 0.0;
    let voice: Vec<i16> = (0..50 * FRAME)
        .map(|i| {
            let time = i as f32 / 16_000.0;
            phase += TAU * (150.0 + 50.0 * (TAU * 2.0 * time).sin()) / 16_000.0;
            let buzz: f32 = (1..20).map(|h| (h as f32 * phase).sin() / h as f32).sum();
            (buzz * 6000.0) as i16
        })
        .collect();
    let mut received = Vec::new();
    for frame in voice.chunks(FRAME) {
        let mut packet = vec![0u8; 1500];
        let len = encoder.encode(frame, &mut packet)?;
        packet.truncate(len);
        received.push(Some(packet));
    }
    let complete = decode(&received, Recovery::Concealment)?;

    // Three packets are lost alone, and packets 30 and 31 in a row. FEC covers only the last one of
    // a row.
    for lost in [10, 17, 24, 30, 31] {
        received[lost] = None;
    }

    let concealed = decode(&received, Recovery::Concealment)?;
    let recovered = decode(&received, Recovery::Fec)?;
    for lost in [10, 17, 24, 31] {
        let next = received[lost + 1].as_deref().unwrap_or_default();
        assert!(Packet::parse(next)?.has_lbrr());
        let snr = |output: &[i16]| {
            let (mut signal, mut noise) = (0.0, 0.0);
            for i in lost * FRAME..(lost + 1) * FRAME {
                let (x, y) = (f32::from(complete[i]), f32::from(output[i]));
                signal += x * x;
                noise += (x - y).powi(2);
            }
            10.0 * (signal / noise).log10()
        };
        let (concealed, recovered) = (snr(&concealed), snr(&recovered));
        println!("packet {lost}: SNR {concealed:.1} dB concealed, {recovered:.1} dB with FEC");
        assert!(recovered > concealed + 3.0);
    }
    Ok(())
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Recovery {
    Concealment,
    Fec,
}

/// Decodes a stream in which `None` is a lost packet. A real receiver finds the gaps with sequence
/// numbers or timestamps.
fn decode(received: &[Option<Vec<u8>>], recovery: Recovery) -> opurs::Result<Vec<i16>> {
    let mut decoder = Decoder::new(SampleRate::Hz16000, Channels::Mono)?;
    let mut output = vec![0i16; received.len() * FRAME];
    for (i, pcm) in output.chunks_mut(FRAME).enumerate() {
        // The receiver has to wait for the packet after a loss.
        let next = received.get(i + 1).and_then(Option::as_deref);
        let input = match (&received[i], next) {
            (Some(packet), _) => Input::Packet(packet),
            // Without FEC data in `next`, the decoder conceals the packet.
            (None, Some(next)) if recovery == Recovery::Fec => Input::Fec(next),
            (None, _) => Input::Lost,
        };
        decoder.decode(input, pcm)?;
    }
    Ok(output)
}
