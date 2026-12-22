//! Recovers lost packets from the in-band FEC data of the next packet, or conceals them.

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
    encoder.set_packet_loss_perc(PacketLoss::try_from(20)?);
    let mut decoder = Decoder::new(SampleRate::Hz16000, Channels::Mono)?;

    // SILK adds FEC data only to frames it detects voice in, so the pitch of this tone swings.
    let tone: Vec<i16> = (0..50 * FRAME)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let pitch = 200.0 + 300.0 * (TAU * 2.0 * t).sin();
            ((TAU * pitch * t).sin() * 6400.0) as i16
        })
        .collect();
    let mut packets = Vec::new();
    for frame in tone.chunks(FRAME) {
        let mut packet = vec![0u8; 1500];
        let len = encoder.encode(frame, &mut packet)?;
        packet.truncate(len);
        packets.push(packet);
    }

    // Packet 10 is lost alone, and packets 20 and 21 in a row.
    let is_lost = |i: usize| i == 10 || i == 20 || i == 21;
    let mut pcm = [0i16; FRAME];
    for (i, packet) in packets.iter().enumerate() {
        if !is_lost(i) {
            decoder.decode(Input::Packet(packet), &mut pcm)?;
        } else if let Some(next) = packets.get(i + 1).filter(|_| !is_lost(i + 1)) {
            // Without FEC data in `next`, the decoder conceals the packet.
            let has_fec = Packet::parse(next)?.has_lbrr();
            decoder.decode(Input::Fec(next), &mut pcm)?;
            println!(
                "packet {i}: recovered from packet {}, FEC data: {has_fec}",
                i + 1
            );
        } else {
            decoder.decode(Input::Lost, &mut pcm)?;
            println!("packet {i}: concealed");
        }
    }
    Ok(())
}
