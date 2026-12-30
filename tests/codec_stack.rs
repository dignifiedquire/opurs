//! Checks that every codec can be created, cloned and reset on a small stack.

// WebAssembly cannot start the threads that have the small stacks.
#![cfg(not(target_family = "wasm"))]

use std::{hint::black_box, thread};

#[cfg(feature = "dred")]
use opurs::dred::{Dred, DredDecoder};
use opurs::{
    Application, Channels, Decoder, Encoder, SampleRate, custom,
    multistream::{self, MappingFamily},
    packet::Repacketizer,
    projection,
};

/// Less than a debug build needs if the large state of a codec is on the stack.
///
/// The DNN models are built on the stack before they move to the heap, and need most of the larger
/// value.
const STACK: usize = if cfg!(any(feature = "deep-plc", feature = "osce")) {
    160 << 10
} else {
    40 << 10
};

/// Creates, clones and resets a codec on a thread with a stack of [`STACK`] bytes.
///
/// A stack overflow ends the process.
fn check<T: Clone + 'static>(create: fn() -> T, reset: fn(&mut T)) {
    let thread = thread::Builder::new().stack_size(STACK).spawn(move || {
        let mut clone = black_box(create()).clone();
        reset(&mut clone);
        black_box(clone);
    });
    thread.unwrap().join().unwrap();
}

fn encoder() -> Encoder {
    Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Voip).unwrap()
}

fn decoder() -> Decoder {
    Decoder::new(SampleRate::Hz48000, Channels::Stereo).unwrap()
}

#[test]
fn opus_codecs_need_a_small_stack() {
    check(encoder, Encoder::reset);
    check(decoder, Decoder::reset);
    check(Repacketizer::new, Repacketizer::clear);
}

#[test]
fn multistream_codecs_need_a_small_stack() {
    fn surround() -> multistream::Encoder {
        let family = MappingFamily::Vorbis;
        multistream::Encoder::surround(SampleRate::Hz48000, 6, family, Application::Audio).unwrap()
    }
    check(surround, multistream::Encoder::reset);
    check(
        || multistream::Decoder::new(SampleRate::Hz48000, surround().layout()).unwrap(),
        multistream::Decoder::reset,
    );
}

#[test]
fn projection_codecs_need_a_small_stack() {
    fn ambisonics() -> projection::Encoder {
        let family = MappingFamily::AmbisonicsProjection;
        projection::Encoder::new(SampleRate::Hz48000, 9, family, Application::Audio).unwrap()
    }
    check(ambisonics, projection::Encoder::reset);
    let decoder = || {
        let encoder = ambisonics();
        let matrix = encoder.demixing_matrix();
        projection::Decoder::new(SampleRate::Hz48000, encoder.layout(), &matrix).unwrap()
    };
    check(decoder, projection::Decoder::reset);
}

#[test]
fn custom_codecs_need_a_small_stack() {
    check(
        || custom::Encoder::new(SampleRate::Hz48000, Channels::Stereo).unwrap(),
        custom::Encoder::reset,
    );
    check(
        || custom::Decoder::new(SampleRate::Hz48000, Channels::Stereo).unwrap(),
        custom::Decoder::reset,
    );
}

#[cfg(feature = "dred")]
#[test]
fn dred_needs_a_small_stack() {
    check(Dred::new, |_| {});
    check(|| DredDecoder::new().is_ok(), |_| {});
}
