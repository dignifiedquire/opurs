use opurs::{
    Application, Bitrate, Channels, Dtx, Encoder, Error, InbandFec, PacketLoss, SampleRate,
    packet::Packet,
};

#[allow(unsafe_code, reason = "calls the C reference library")]
fn c_has_lbrr(packet: &[u8]) -> i32 {
    // SAFETY: `packet` is readable for its whole length, and every caller passes at least the TOC
    // byte, which C reads before it checks the length.
    unsafe { libopus_sys::opus_packet_has_lbrr(packet.as_ptr(), packet.len() as i32) }
}

fn rust_has_lbrr(packet: &[u8]) -> i32 {
    match Packet::parse(packet) {
        Ok(parsed) => i32::from(parsed.has_lbrr()),
        Err(e) => i32::from(e),
    }
}

#[test]
fn packet_has_lbrr_matches_c_for_fixed_packets() {
    let packets: &[&[u8]] = &[
        &[0],                // valid non-CELT TOC only
        &[1],                // valid non-CELT TOC only
        &[252, 0],           // code 0 CELT-ish minimal
        &[255, 1, 0],        // code 3 with one frame
        &[252, 1, 0],        // known decodeable silence packet shape
        &[3],                // invalid short code 3 packet
        &[255, 63],          // max frame count header path
        &[120, 10, 0, 0, 0], // mixed malformed/edge header
    ];

    for packet in packets {
        let c = c_has_lbrr(packet);
        let rust = rust_has_lbrr(packet);
        // C answers 0 for a CELT-only TOC without parsing, so it accepts invalid CELT packets.
        if packet[0] & 0x80 != 0 && rust == i32::from(Error::InvalidPacket) {
            assert_eq!(c, 0, "packet={packet:?}");
        } else {
            assert_eq!(rust, c, "packet={packet:?}");
        }
    }
}

#[test]
fn packet_has_lbrr_matches_c_on_real_encoded_packets_and_finds_lbrr() {
    let mut enc =
        Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip).expect("encoder");
    enc.set_inband_fec(InbandFec::Enabled);
    enc.set_packet_loss_perc(PacketLoss::try_from(40).unwrap());
    enc.set_bitrate(Bitrate::try_from(32_000).unwrap());
    enc.set_dtx(Dtx::Disabled);

    let frame_size = 960usize;
    let mut pcm = vec![0i16; frame_size];
    let mut out = vec![0u8; 1276];
    let mut saw_lbrr = false;

    for frame_idx in 0..200usize {
        for (i, sample) in pcm.iter_mut().enumerate() {
            let t = (frame_idx * frame_size + i) as f32;
            *sample = (t * 0.013).sin().mul_add(12_000.0, 0.0) as i16;
        }

        let bytes = enc.encode(&pcm, &mut out).expect("encode failed");
        let packet = &out[..bytes];

        let c = c_has_lbrr(packet);
        let rust = rust_has_lbrr(packet);
        assert_eq!(rust, c, "frame={frame_idx}, packet_len={bytes}");
        if rust == 1 {
            saw_lbrr = true;
        }
    }

    assert!(
        saw_lbrr,
        "expected at least one encoded packet to carry LBRR"
    );
}
