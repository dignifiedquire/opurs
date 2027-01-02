//! The packets and samples of fixed streams, the same on every platform with the scalar code.
//!
//! The digests also hold for C at arch level 0, as
//! `opurs-tools/tests/output_digests_c_parity.rs` checks. On targets without a build of C, such as
//! WebAssembly, this test alone compares the output with that of C.

// Also without a model, `deep-plc` changes the concealment, and `osce` raises SILK samples of -32768
// to -32767.
#![cfg(not(any(feature = "deep-plc", feature = "osce")))]

#[path = "test_common/streams.rs"]
mod streams;

use opurs::{
    self as codec, Arithmetic, Dtx, Encoder, Float, InbandFec, Mode,
    internals::{self, set_arch_cap},
    packet::Packet,
};
use streams::{Call, Coding, Group, Setting, Stream, digest};

fn force_mode<A: Arithmetic>(encoder: &mut Encoder<A>, mode: Mode) {
    internals::set_force_mode(encoder, Some(mode));
}

fn packets(calls: &[Call]) -> impl Iterator<Item = &[u8]> {
    calls.iter().filter_map(|call| match call {
        Call::Encode { packet, .. } => Some(&packet[..]),
        _ => None,
    })
}

/// Checks that the packets have the properties that the settings of the stream are for.
fn check_packets(stream: &Stream, calls: &[Call]) {
    let sent: Vec<_> = packets(calls)
        .filter(|packet| packet.len() > 2)
        .map(|packet| Packet::parse(packet).unwrap())
        .collect();
    for call in calls {
        match *call {
            Call::Set(Setting::Mode(mode)) => {
                let count = sent.iter().filter(|packet| packet.mode() == mode).count();
                assert!(count > 5, "{count} packets in {mode:?} from {stream:?}");
            }
            Call::Set(Setting::Dtx(Dtx::Enabled)) => {
                assert!(packets(calls).any(|packet| packet.len() <= 2), "{stream:?}");
            }
            Call::Set(Setting::InbandFec(InbandFec::Enabled)) => {
                let is_speech = sent.iter().any(|packet| packet.mode() != Mode::CeltOnly);
                let has_fec = sent.iter().any(Packet::has_lbrr);
                assert_eq!(has_fec, is_speech, "{stream:?}");
            }
            _ => {}
        }
    }
}

fn check<A: Arithmetic>(arithmetic: A, group: &Group) {
    set_arch_cap(0);
    let digests: Vec<_> = group
        .streams
        .iter()
        .map(|stream| {
            let calls = stream.run(arithmetic);
            if let Coding::Single(_) = stream.coding {
                check_packets(stream, &calls);
            }
            digest(&calls)
        })
        .collect();
    assert_eq!(digests, group.digests);
}

#[test]
fn silk() {
    check(Float, &streams::silk());
}

#[test]
fn hybrid() {
    check(Float, &streams::hybrid());
}

#[test]
fn celt() {
    check(Float, &streams::celt());
}

#[test]
fn mode_changes() {
    check(Float, &streams::mode_changes());
}

#[test]
fn applications() {
    check(Float, &streams::applications());
}

#[test]
fn multichannel() {
    check(Float, &streams::multichannel());
}

#[cfg(feature = "qext")]
#[test]
fn qext() {
    check(Float, &streams::qext());
}
