#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use libopus_sys as c;
use opurs::internals::{
    detect_arch,
    hot_functions::{ResamplerState, ResamplerUser},
};
use opurs_tools::parity;
use test_common::TestRng;

const SIGNAL_MS: usize = 400;

/// Resamples `signal` in C, with calls of `chunks_ms`.
fn resample_in_c(
    signal: &[i16],
    chunks_ms: &[usize],
    [fs_in, fs_out]: [usize; 2],
    user: ResamplerUser,
) -> Vec<i16> {
    let for_enc = i32::from(user == ResamplerUser::Encoder);
    // SAFETY: C supports these rates, and returns a new state that is never freed.
    let state = unsafe { c::opurs_hot_resampler_create(fs_in as i32, fs_out as i32, for_enc) };
    let mut out = Vec::new();
    let mut rest = signal;
    for ms in chunks_ms {
        let (chunk, next) = rest.split_at(ms * fs_in / 1000);
        rest = next;
        let mut chunk_out = vec![0; ms * fs_out / 1000];
        // SAFETY: `state` is a live state for these rates, `chunk` holds the samples counted, and
        // `chunk_out` has room for as many ms.
        unsafe {
            c::silk_resampler(
                state,
                chunk_out.as_mut_ptr(),
                chunk.as_ptr(),
                chunk.len() as i32,
            );
        }
        out.extend(chunk_out);
    }
    out
}

/// Returns noise with parts at full scale, which saturate the output of the filters.
fn generate_signal(rng: &mut TestRng, len: usize) -> Vec<i16> {
    (0..len)
        .map(|i| {
            let noise = rng.next_f32();
            match i / 500 % 3 {
                0 => (32000.0 * noise) as i16,
                1 if noise < 0.0 => i16::MIN,
                1 => i16::MAX,
                _ => (300.0 * noise) as i16,
            }
        })
        .collect()
}

#[test]
fn every_rate_matches_c_at_every_level() {
    let internal_rates = [8000, 12000, 16000];
    let api_rates = [8000, 12000, 16000, 24000, 48000];
    let mut chunks_ms = Vec::new();
    for ms in [1, 10, 2, 20, 11, 3, 40, 5].into_iter().cycle() {
        if chunks_ms.iter().sum::<usize>() + ms > SIGNAL_MS {
            break;
        }
        chunks_ms.push(ms);
    }
    let mut rng = TestRng::from_iseed(0x51f);
    for (api, internal) in api_rates
        .into_iter()
        .flat_map(|api| internal_rates.map(|r| (api, r)))
    {
        for (rates, user) in [
            ([api, internal], ResamplerUser::Encoder),
            ([internal, api], ResamplerUser::Decoder),
        ] {
            let signal = generate_signal(&mut rng, SIGNAL_MS * rates[0] / 1000);
            let expected = resample_in_c(&signal, &chunks_ms, rates, user);
            for level in parity::arch_levels() {
                let arch = detect_arch().capped(level);
                let mut state = ResamplerState::default();
                state.init(rates[0] as u32, rates[1] as u32, user).unwrap();
                let mut out = vec![0; expected.len()];
                let (mut rest_in, mut rest_out) = (&signal[..], &mut out[..]);
                for ms in &chunks_ms {
                    let (chunk, next_in) = rest_in.split_at(ms * rates[0] / 1000);
                    let (chunk_out, next_out) = rest_out.split_at_mut(ms * rates[1] / 1000);
                    state.resample(chunk_out, chunk, arch);
                    (rest_in, rest_out) = (next_in, next_out);
                }
                assert!(out == expected, "{rates:?} {user:?} {arch:?}");
            }
        }
    }
}
