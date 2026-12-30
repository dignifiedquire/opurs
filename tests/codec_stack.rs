//! Checks that the codecs work on threads with small stacks.

// WebAssembly cannot start the threads that have the small stacks.
#![cfg(not(target_family = "wasm"))]

use std::{hint::black_box, thread};

use opurs::{Application, Channels, Encoder, SampleRate};

/// Enough for a build without optimizations, where `dred` builds its models on the stack.
const ENCODER_STACK: usize = if cfg!(feature = "dred") {
    96 << 10
} else {
    40 << 10
};
/// Less than a debug build needs if a clone has the large state on the stack.
const CLONE_STACK: usize = 40 << 10;

/// Runs `f` on a thread with a stack of `size` bytes, where an overflow ends the process.
fn run_with_stack(size: usize, f: impl FnOnce() + Send + 'static) {
    let thread = thread::Builder::new().stack_size(size).spawn(f);
    thread.unwrap().join().unwrap();
}

#[test]
fn an_encoder_is_created_on_a_small_stack() {
    run_with_stack(ENCODER_STACK, || {
        for application in [Application::Voip, Application::Audio] {
            let encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, application);
            black_box(encoder.unwrap());
        }
    });
}

#[test]
fn an_encoder_is_cloned_and_reset_on_a_small_stack() {
    let encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Voip);
    let encoder = Box::new(encoder.unwrap());
    run_with_stack(CLONE_STACK, move || {
        let mut clone = black_box(&*encoder).clone();
        clone.reset();
        black_box(clone);
    });
}
