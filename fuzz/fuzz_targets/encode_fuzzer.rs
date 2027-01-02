//! Compares opurs with C encoding fuzzer-chosen signals under fuzzer-chosen controls.
//!
//! The input feeds an `arbitrary::Unstructured`: the arch level, rate, channels, application and a
//! pause come first, then up to `MAX_OPS` controls, resets and encodes.
//!
//! `scripts/make_fuzz_seeds.py` writes seeds in this format.
#![no_main]

use libfuzzer_sys::{
    arbitrary::{Result, Unstructured},
    fuzz_target,
};
use opurs::{Channels, Float};
use opurs_fuzz::{
    APPLICATIONS, FRAME_UNITS, Signal, check, describe, draw_arch_cap, draw_buffer_size,
    draw_channels, draw_encoder_control, sample_rates,
};
use opurs_tools::parity::{EncoderControl, EncoderOp, EncoderPair, Pcm, Reference};

const MAX_OPS: usize = 24;
/// The length of a pause in units of 2.5 ms. DTX starts after 80 of them.
const PAUSE_UNITS: usize = 120;
/// Bytes of the largest output buffer.
const MAX_PACKET: u16 = 4000;

fuzz_target!(|data: &[u8]| {
    // `run` returns an error only when the input runs out.
    let _ = run(Float, data);
});

fn run<A: Reference>(arithmetic: A, data: &[u8]) -> Result<()> {
    let u = &mut Unstructured::new(data);
    draw_arch_cap(u)?;
    let sample_rate = *u.choose(&sample_rates::<A>())?;
    let channels = draw_channels(u)?;
    let application = *u.choose(&APPLICATIONS)?;
    let mut pair = check(
        "encoder creation",
        EncoderPair::with_arithmetic(arithmetic, sample_rate, channels, application),
    );
    let channels = if channels == Channels::Stereo { 2 } else { 1 };
    let mut signal = Signal::new(sample_rate, channels, usize::MAX);
    let pause_at = u.int_in_range(0..=7)?;
    let pause_frame = *u.choose(&FRAME_UNITS[2..])?;
    // A checksum decides, because the fuzzer favors inputs with a pause and would set a byte of its
    // own in most of them.
    let has_pause = data.iter().fold(0u8, |sum, &byte| sum.wrapping_add(byte)) % 10 == 0;
    if has_pause {
        apply(&mut pair, &EncoderOp::Set(EncoderControl::Dtx(1)));
    }
    for op in 0..MAX_OPS {
        if has_pause && op == pause_at {
            let silence = vec![0; signal.frame_size(pause_frame) * channels];
            let encode = EncoderOp::Encode {
                pcm: Pcm::I16(silence),
                max_bytes: MAX_PACKET,
            };
            for _ in 0..PAUSE_UNITS.div_ceil(pause_frame) {
                apply(&mut pair, &encode);
            }
        }
        if u.is_empty() {
            break;
        }
        match u.int_in_range(0..=9)? {
            0..=2 => apply(&mut pair, &EncoderOp::Set(draw_encoder_control(u)?)),
            3 => apply(&mut pair, &EncoderOp::Reset),
            _ => {
                let pcm = signal.next_frame(u, &FRAME_UNITS)?;
                let max_bytes = draw_buffer_size(u, 200, MAX_PACKET)?;
                apply(&mut pair, &EncoderOp::Encode { pcm, max_bytes });
            }
        }
    }
    Ok(())
}

fn apply<A: Reference>(pair: &mut EncoderPair<A>, op: &EncoderOp) {
    check(describe(op), pair.apply(op));
}
