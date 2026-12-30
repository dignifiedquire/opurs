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
const STACK: usize = 40 << 10;
/// Enough for an encoder and for DRED, which build the models of `dred` on the stack.
const DRED_STACK: usize = if cfg!(feature = "dred") {
    96 << 10
} else {
    STACK
};
/// Enough for a decoder, which builds the models of `deep-plc` and `osce` on the stack.
const DECODER_STACK: usize = if cfg!(any(feature = "deep-plc", feature = "osce")) {
    192 << 10
} else {
    STACK
};

/// Creates, clones and resets a codec on a thread with a stack of `size` bytes.
///
/// A stack overflow ends the process.
fn check<T: Clone + 'static>(size: usize, create: fn() -> T, reset: fn(&mut T)) {
    let thread = thread::Builder::new().stack_size(size).spawn(move || {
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
    check(DRED_STACK, encoder, Encoder::reset);
    check(DECODER_STACK, decoder, Decoder::reset);
    check(STACK, Repacketizer::new, Repacketizer::clear);
}

#[test]
fn multistream_codecs_need_a_small_stack() {
    fn surround() -> multistream::Encoder {
        let family = MappingFamily::Vorbis;
        multistream::Encoder::surround(SampleRate::Hz48000, 6, family, Application::Audio).unwrap()
    }
    check(DRED_STACK, surround, multistream::Encoder::reset);
    check(
        DECODER_STACK,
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
    check(DRED_STACK, ambisonics, projection::Encoder::reset);
    let decoder = || {
        let encoder = ambisonics();
        let matrix = encoder.demixing_matrix();
        projection::Decoder::new(SampleRate::Hz48000, encoder.layout(), &matrix).unwrap()
    };
    check(DECODER_STACK, decoder, projection::Decoder::reset);
}

#[test]
fn custom_codecs_need_a_small_stack() {
    check(
        STACK,
        || custom::Encoder::new(SampleRate::Hz48000, Channels::Stereo).unwrap(),
        custom::Encoder::reset,
    );
    check(
        DECODER_STACK,
        || custom::Decoder::new(SampleRate::Hz48000, Channels::Stereo).unwrap(),
        custom::Decoder::reset,
    );
}

#[cfg(feature = "dred")]
#[test]
fn dred_needs_a_small_stack() {
    check(DRED_STACK, Dred::new, |_| {});
    check(DRED_STACK, || DredDecoder::new().is_ok(), |_| {});
}
