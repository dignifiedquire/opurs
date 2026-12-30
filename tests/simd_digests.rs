//! The packets and samples of fixed streams, with the SIMD kernels that a user of the library gets.
//!
//! The other comparisons with C build the library with the feature `__internals`. The digests have to be
//! the same with and without it.

// Also without a model, `deep-plc` changes the concealment, and `osce` raises SILK samples of -32768
// to -32767. QEXT changes the bits of a packet.
#![cfg(all(
    feature = "simd",
    not(any(feature = "qext", feature = "deep-plc", feature = "osce")),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

#[path = "test_common/streams.rs"]
mod streams;

use opurs::{Channels, Encoder, Input, Mode, SampleRate, custom};
use streams::{Call, Format, Kernels, Part, Pcm, digest};

fn force_mode(_: &mut Encoder, _: Mode) {
    unreachable!("the streams of this test need only the public API");
}

fn kernels() -> Kernels {
    #[cfg(target_arch = "aarch64")]
    return Kernels::Neon;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        Kernels::Avx2
    } else {
        Kernels::Sse2
    }
}

#[test]
fn streams() {
    let group = streams::simd(kernels());
    let digests: Vec<_> = group.streams.iter().map(|s| digest(&s.run())).collect();
    assert_eq!(digests, group.digests);
}

// On aarch64, only the custom decoder has scalar code for the de-emphasis of stereo.
#[test]
fn custom_stereo_stream() {
    let mut encoder = custom::Encoder::new(SampleRate::Hz48000, Channels::Stereo).unwrap();
    let mut decoder = custom::Decoder::new(SampleRate::Hz48000, Channels::Stereo).unwrap();
    let calls = streams::simd(kernels()).streams[0].run();
    let inputs = calls.into_iter().filter_map(|call| match call {
        Call::Encode {
            pcm: Pcm::I16(pcm), ..
        } => Some(pcm),
        _ => None,
    });
    let calls: Vec<_> = inputs
        .map(|input| {
            let mut packet = vec![0; 160];
            let len = encoder.encode(&input, &mut packet).unwrap();
            packet.truncate(len);
            let mut pcm = vec![0.0; input.len()];
            let frame_len = decoder
                .decode_float(Input::Packet(&packet), &mut pcm)
                .unwrap();
            Call::Decode {
                packet,
                part: Part::Audio,
                format: Format::F32,
                frame_len,
                pcm: Pcm::F32(pcm),
            }
        })
        .collect();
    assert_eq!(calls.len(), 80);
    let expected = match kernels() {
        Kernels::Sse2 | Kernels::Avx2 => 969_488_244,
        Kernels::Neon => 3_363_683_288,
    };
    assert_eq!(digest(&calls), expected);
}
