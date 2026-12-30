//! Checks that a program can pass any `max_len` to the calls that return the packet in a vector.

#![allow(unsafe_code, reason = "implements a global allocator with limits")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    ptr,
};

#[cfg(feature = "qext")]
use opurs::Qext;
use opurs::{
    Application, Bitrate, Channels, Encoder, Error, MAX_FRAME_SIZE, RateControl, SampleRate,
    multistream::{self, MappingFamily},
    projection,
};

/// The largest allocation that the program fills by itself.
const MAX_FILLED: usize = 16 << 20;
/// The largest allocation that the system fills with zeros.
const MAX_ZEROED: usize = 256 << 20;

/// The system allocator with limits, so a wrong call fails before it fills the memory of the
/// machine.
struct LimitedAllocator;

#[global_allocator]
static ALLOCATOR: LimitedAllocator = LimitedAllocator;

// SAFETY: every method returns null, which reports a failure, or forwards its arguments unchanged
// to `System`, and `System` upholds the `GlobalAlloc` contract.
unsafe impl GlobalAlloc for LimitedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > MAX_FILLED {
            return ptr::null_mut();
        }
        // SAFETY: the caller upholds `alloc`'s contract for `layout`, as `System` requires.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() > MAX_ZEROED {
            return ptr::null_mut();
        }
        // SAFETY: the caller upholds `alloc_zeroed`'s contract for `layout`, as `System` requires.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller passes a block this allocator returned for `layout`, and every such
        // block comes from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > MAX_FILLED {
            return ptr::null_mut();
        }
        // SAFETY: the caller passes a block this allocator returned for `layout` and a valid
        // `new_size`, and every such block comes from `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn noise(samples: usize) -> Vec<i16> {
    let mut seed = 0x1234_5678u32;
    (0..samples)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as i16
        })
        .collect()
}

/// Checks the vector calls with `max_len` against the slice calls.
macro_rules! assert_packets_match {
    ($encoder:expr, $reference:expr, $pcm:expr, $max_len:expr) => {
        let float: Vec<f32> = $pcm.iter().map(|&x| f32::from(x) / 32768.0).collect();
        let int24: Vec<i32> = $pcm.iter().map(|&x| i32::from(x) << 8).collect();
        let mut output = vec![0; 1 << 17];

        let len = $reference.encode($pcm, &mut output).unwrap();
        let packet = $encoder.encode_vec($pcm, $max_len).unwrap();
        assert!(packet == output[..len], "max_len {}", $max_len);
        let len = $reference.encode_float(&float, &mut output).unwrap();
        let packet = $encoder.encode_vec_float(&float, $max_len).unwrap();
        assert!(packet == output[..len], "max_len {}", $max_len);
        let len = $reference.encode24(&int24, &mut output).unwrap();
        let packet = $encoder.encode_vec24(&int24, $max_len).unwrap();
        assert!(packet == output[..len], "max_len {}", $max_len);
    };
}

#[test]
fn encoder_takes_every_max_len() {
    let rate = SampleRate::Hz48000;
    let pcm = noise(2 * MAX_FRAME_SIZE);
    // A system can reserve this length, and has no memory to fill it. It needs 64 bits.
    let tebibyte = usize::try_from(1u64 << 40).unwrap_or(usize::MAX);
    for max_len in [tebibyte, usize::MAX] {
        let mut encoder = Encoder::new(rate, Channels::Stereo, Application::Audio).unwrap();
        encoder.set_bitrate(Bitrate::Max);
        encoder.set_rate_control(RateControl::Cbr);
        assert_packets_match!(encoder, encoder.clone(), &pcm, max_len);
        #[cfg(feature = "qext")]
        {
            encoder.set_qext(Qext::Enabled);
            assert_packets_match!(encoder, encoder.clone(), &pcm, max_len);
        }
    }
}

/// Checks that a refused length is an error, and that a length the system fills with zeros works.
macro_rules! assert_max_len_is_reserved {
    ($encoder:expr, $channels:expr) => {
        let mut encoder = $encoder;
        let mut reference = encoder.clone();
        let samples = $channels * 960;
        for max_len in [MAX_ZEROED + 1, usize::MAX] {
            let packets = [
                encoder.encode_vec(&vec![0; samples], max_len),
                encoder.encode_vec_float(&vec![0.0; samples], max_len),
                encoder.encode_vec24(&vec![0; samples], max_len),
            ];
            assert_eq!(packets, [const { Err(Error::AllocFail) }; 3]);
        }
        let pcm = noise(samples);
        assert_packets_match!(encoder, reference, &pcm, 4 * MAX_FILLED);
    };
}

#[test]
fn multistream_encoder_reserves_max_len_without_filling_it() {
    let rate = SampleRate::Hz48000;
    let family = MappingFamily::Vorbis;
    assert_max_len_is_reserved!(
        multistream::Encoder::surround(rate, 6, family, Application::Audio).unwrap(),
        6
    );
}

#[test]
fn projection_encoder_reserves_max_len_without_filling_it() {
    let rate = SampleRate::Hz48000;
    let family = MappingFamily::AmbisonicsProjection;
    assert_max_len_is_reserved!(
        projection::Encoder::new(rate, 4, family, Application::Audio).unwrap(),
        4
    );
}
