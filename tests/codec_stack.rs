//! Checks that the codecs work on threads with small stacks.

use std::{hint::black_box, thread};

use opurs::{Application, Channels, Encoder, SampleRate};

/// Enough for a build without optimizations.
const ENCODER_STACK: usize = if cfg!(feature = "dred") {
    160 << 10
} else {
    96 << 10
};

/// Runs `f` on a thread with a stack of `size` bytes, where an overflow ends the process.
fn run_with_stack(size: usize, f: fn()) {
    let thread = thread::Builder::new().stack_size(size).spawn(f);
    thread.unwrap().join().unwrap();
}

#[test]
fn an_encoder_is_created_cloned_and_reset_on_a_small_stack() {
    run_with_stack(ENCODER_STACK, || {
        for application in [Application::Voip, Application::Audio] {
            let encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, application);
            let mut clone = black_box(encoder.unwrap()).clone();
            clone.reset();
            black_box(clone);
        }
    });
}
