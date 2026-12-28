//! Compares the speech that packets with DRED data cover with the values on the page of
//! `opurs::dred`.

#![cfg(all(feature = "dred", feature = "builtin-weights"))]

#[path = "../benches/common/clip.rs"]
mod clip;

use opurs::{
    Application, Bitrate, Channels, DredDuration, Encoder, InbandFec, PacketLoss, SampleRate,
    dred::{Dred, DredDecoder, Processing},
    packet::Packet,
};

const PAGE: &str = include_str!("../../src/dred.rs");
const SPEECH: [&str; 2] = ["testvector04.dec", "testvector06.dec"];
const SAMPLES_PER_MS: usize = 48;

#[derive(Debug)]
struct Coverage {
    /// The average speech that a packet covers, in milliseconds.
    speech: f64,
    /// The bitrate of the DRED data, in kb/s.
    bitrate: f64,
}

/// Encodes four seconds of each recording, and measures the packets after the first second.
fn coverage(frame_ms: usize, kbps: i32, loss: u8, fec: InbandFec) -> Coverage {
    let dred_decoder = DredDecoder::new().unwrap();
    let (mut speech, mut bytes, mut packets) = (0, 0, 0);
    for vector in SPEECH {
        let pcm = clip::mix_down(&clip::read_clip(vector, 1000, 4000));
        let mut encoder =
            Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip).unwrap();
        encoder.set_bitrate(Bitrate::try_from(kbps * 1000).unwrap());
        encoder.set_packet_loss(PacketLoss::try_from(loss).unwrap());
        encoder.set_inband_fec(fec);
        encoder.set_dred_duration(DredDuration::try_from(104).unwrap());
        let mut output = [0; 4000];
        for (i, frame) in pcm.chunks_exact(frame_ms * SAMPLES_PER_MS).enumerate() {
            let len = encoder.encode(frame, &mut output).unwrap();
            if i * frame_ms < 1000 {
                continue;
            }
            let packet = &output[..len];
            let rate = SampleRate::Hz48000;
            let span = dred_decoder
                .parse(packet, 96_000, rate, Processing::Deferred, &mut Dred::new())
                .unwrap();
            speech += span.available;
            bytes += Packet::parse(packet).unwrap().padding().len();
            packets += 1;
        }
    }
    let duration = f64::from(packets) * frame_ms as f64;
    Coverage {
        speech: speech as f64 / SAMPLES_PER_MS as f64 / f64::from(packets),
        bitrate: bytes as f64 * 8.0 / duration,
    }
}

fn assert_speech(measured: &Coverage, page: f64, case: &str) {
    assert!(
        (measured.speech - page).abs() <= 10.0,
        "{case}: {measured:?}, and the page has {page} ms"
    );
}

#[test]
fn table_has_the_measured_values() {
    let cells = |line: &'static str| {
        let row = line.strip_prefix("//! | ")?.strip_suffix(" |")?;
        Some(row.split(" | ").collect::<Vec<_>>())
    };
    let mut rows = PAGE
        .lines()
        .filter_map(cells)
        .skip_while(|row| row[0] != "Expected loss");
    let bitrates: Vec<i32> = rows.next().unwrap()[1..]
        .iter()
        .map(|cell| cell.strip_suffix(" kb/s").unwrap().parse().unwrap())
        .collect();
    let mut compared = 0;
    for row in rows {
        let Some(loss) = row[0].strip_suffix(" percent") else {
            break;
        };
        for (&kbps, cell) in bitrates.iter().zip(&row[1..]) {
            let page = match cell.strip_suffix(" ms") {
                Some(speech) => speech.parse().unwrap(),
                None => 0.0,
            };
            let measured = coverage(20, kbps, loss.parse().unwrap(), InbandFec::Disabled);
            assert_speech(
                &measured,
                page,
                &format!("{kbps} kb/s with a loss of {loss} percent"),
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 25);
}

#[test]
fn text_has_the_measured_values() {
    use InbandFec::{Disabled, Enabled};
    let text: Vec<_> = PAGE
        .lines()
        .filter_map(|line| line.strip_prefix("//!"))
        .flat_map(str::split_whitespace)
        .collect();
    let text = text.join(" ");
    for (frame_ms, kbps, loss, fec, page) in [
        (20, 32, 5, Disabled, 100.0),
        (40, 64, 20, Disabled, 1010.0),
        (10, 64, 20, Disabled, 230.0),
        (5, 64, 20, Disabled, 40.0),
        (20, 40, 20, Enabled, 100.0),
        (20, 64, 20, Enabled, 300.0),
    ] {
        let case = format!("{frame_ms} ms, {kbps} kb/s, a loss of {loss} percent, FEC {fec:?}");
        assert!(text.contains(&format!("about {page} ms")), "{case}");
        assert_speech(&coverage(frame_ms, kbps, loss, fec), page, &case);
    }
    for (kbps, page) in [(40, 18.0), (64, 34.0)] {
        assert!(text.contains(&format!("about {page} of {kbps} kb/s")));
        let measured = coverage(20, kbps, 20, Disabled);
        assert!((measured.bitrate - page).abs() < 1.0, "{measured:?}");
    }
}
