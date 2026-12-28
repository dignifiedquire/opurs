//! Compares the bitrates in the documentation of `opurs::Encoder` with recordings of speech.

#[path = "../benches/common/clip.rs"]
mod clip;

use opurs::{
    Application, Bandwidth, Bitrate, Channels, Encoder, InbandFec, PacketLoss, SampleRate,
    packet::Packet,
};

const SPEECH: [&str; 2] = ["testvector04.dec", "testvector06.dec"];
/// The other recording has no sound above 12 kHz.
const FULLBAND_SPEECH: [&str; 1] = ["testvector06.dec"];
const FRAME: usize = 960;

/// Encodes `vectors` in packets of 20 ms, and returns the share of packets with `property`.
fn share(
    vectors: &[&str],
    channels: Channels,
    setup: impl Fn(&mut Encoder),
    property: impl Fn(Packet<'_>) -> bool,
) -> f64 {
    let (mut matching, mut packets) = (0, 0);
    for vector in vectors {
        let clip = clip::read_clip(vector, 1000, 3000);
        let pcm = match channels {
            Channels::Mono => clip::mix_down(&clip),
            Channels::Stereo => clip.into_iter().flatten().collect(),
        };
        let mut encoder = Encoder::new(SampleRate::Hz48000, channels, Application::Voip).unwrap();
        setup(&mut encoder);
        let mut output = [0; 4000];
        for frame in pcm.chunks_exact(FRAME * channels as usize) {
            let len = encoder.encode(frame, &mut output).unwrap();
            matching += i32::from(property(Packet::parse(&output[..len]).unwrap()));
            packets += 1;
        }
    }
    f64::from(matching) / f64::from(packets)
}

fn kbps(kbps: i32) -> Bitrate {
    Bitrate::try_from(kbps * 1000).unwrap()
}

#[test]
fn set_bitrate_lists_the_steps_of_bandwidth_and_channels() {
    for (bitrate, bandwidth) in [
        (9, Bandwidth::Narrowband),
        (10, Bandwidth::Wideband),
        (12, Bandwidth::Wideband),
        (13, Bandwidth::Superwideband),
        (15, Bandwidth::Fullband),
        (24, Bandwidth::Fullband),
    ] {
        let setup = |encoder: &mut Encoder| encoder.set_bitrate(kbps(bitrate));
        let mono = share(&FULLBAND_SPEECH, Channels::Mono, setup, |p| {
            p.bandwidth() == bandwidth
        });
        assert!(mono > 0.9, "{bitrate} kb/s: {mono} with {bandwidth:?}");
    }
    let stereo = |bitrate| {
        let setup = |encoder: &mut Encoder| encoder.set_bitrate(kbps(bitrate));
        share(&SPEECH, Channels::Stereo, setup, |p| {
            p.channels() == Channels::Stereo
        })
    };
    assert!(stereo(17) < 0.1, "{}", stereo(17));
    assert!(stereo(19) > 0.9, "{}", stereo(19));
}

#[test]
fn set_inband_fec_lists_the_lowest_bitrates() {
    for (loss, max_bandwidth, bitrate) in [
        (1, Bandwidth::Fullband, 32),
        (5, Bandwidth::Fullband, 32),
        (1, Bandwidth::Wideband, 24),
        (5, Bandwidth::Wideband, 24),
        (6, Bandwidth::Fullband, 18),
        (10, Bandwidth::Fullband, 18),
        (11, Bandwidth::Fullband, 17),
        (20, Bandwidth::Fullband, 17),
        (21, Bandwidth::Fullband, 16),
        (40, Bandwidth::Fullband, 16),
    ] {
        let fec = |bitrate| {
            let setup = |encoder: &mut Encoder| {
                encoder.set_bitrate(kbps(bitrate));
                encoder.set_max_bandwidth(max_bandwidth);
                encoder.set_inband_fec(InbandFec::Enabled);
                encoder.set_packet_loss(PacketLoss::try_from(loss).unwrap());
            };
            share(&SPEECH, Channels::Mono, setup, |p| p.has_lbrr())
        };
        let case = format!("a loss of {loss} percent up to {max_bandwidth:?}");
        assert!(fec(bitrate + 1) > 0.5, "{case}: too few at {bitrate}");
        assert!(fec(bitrate * 7 / 8) < 0.1, "{case}: many below {bitrate}");
    }
}
