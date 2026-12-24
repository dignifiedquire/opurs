#![allow(unsafe_code, reason = "calls the C reference library")]

use core::ffi::c_void;

use libopus_sys as _;
use opurs::internals::{AnalysisInput, DownmixInput, MixedChannels};

unsafe extern "C" {
    fn downmix_float(
        x: *const c_void,
        y: *mut f32,
        subframe: i32,
        offset: i32,
        c1: i32,
        c2: i32,
        c: i32,
    );
}

#[test]
fn downmix_float_matches_upstream_c_nan_and_clamp_behavior() {
    let c = 3i32;
    let subframe = 8i32;
    let offset = 2i32;
    let mut pcm = vec![0.0f32; ((offset + subframe) * c) as usize];
    for (i, sample) in pcm.iter_mut().enumerate() {
        *sample = match i % 7 {
            0 => 0.25,
            1 => 3.0,
            2 => -3.5,
            3 => f32::INFINITY,
            4 => f32::NEG_INFINITY,
            5 => f32::NAN,
            _ => 1e20,
        };
    }

    for (mixed, c1, c2) in [
        (MixedChannels::One(0), 0, -1),
        (MixedChannels::Two(0, 1), 0, 1),
        (MixedChannels::All, 0, -2),
    ] {
        let input = AnalysisInput {
            samples: DownmixInput::Float(&pcm),
            channels: c as usize,
            mixed,
        };
        let mut rust_out = vec![0.0f32; subframe as usize];
        input.downmix(&mut rust_out, offset as usize);

        let mut c_out = vec![0.0f32; subframe as usize];
        // SAFETY: pcm holds (offset + subframe) * c floats, all the frames the C function reads,
        // and c_out holds the subframe floats it writes.
        unsafe {
            downmix_float(
                pcm.as_ptr().cast::<c_void>(),
                c_out.as_mut_ptr(),
                subframe,
                offset,
                c1,
                c2,
                c,
            );
        }

        for i in 0..subframe as usize {
            assert_eq!(
                rust_out[i].to_bits(),
                c_out[i].to_bits(),
                "sample mismatch {mixed:?} i={i}"
            );
        }
    }
}
