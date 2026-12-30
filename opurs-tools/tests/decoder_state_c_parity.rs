#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{
    ffi::{c_int, c_void},
    ptr::NonNull,
};

use libopus_sys as c;
use opurs::{
    Application, Channels, Decoder, Encoder, Input, SampleRate,
    internals::{
        decoder_state::{ComfortNoiseState, ConcealmentState, DecoderState, silk_decoder},
        select_arch,
    },
};
use rand_core::Rng;
use test_common::{
    TestRng,
    fields::{Fields, Values, compare_structs},
    silk::{CIndices, CResampler},
};

const SAMPLE_RATES: &[SampleRate] = &[
    SampleRate::Hz8000,
    SampleRate::Hz12000,
    SampleRate::Hz16000,
    SampleRate::Hz24000,
    SampleRate::Hz48000,
    #[cfg(feature = "qext")]
    SampleRate::Hz96000,
];

/// Values of 32 bits between the last aligned address and the state that a reset clears.
const OSCE_END: usize = if cfg!(all(feature = "osce", target_pointer_width = "64")) {
    1
} else {
    0
};

// Upstream C: silk/structs.h:silk_CNG_struct
#[repr(C)]
struct CComfortNoise {
    cng_exc_buf_q14: [i32; 320],
    cng_smth_nlsf_q15: [i16; 16],
    cng_synth_state: [i32; 16],
    cng_smth_gain_q16: i32,
    rand_seed: i32,
    fs_khz: i32,
}

// Upstream C: silk/structs.h:silk_PLC_struct
#[repr(C)]
struct CConcealment {
    pitch_l_q8: i32,
    ltp_coef_q14: [i16; 5],
    prev_lpc_q12: [i16; 16],
    last_frame_lost: i32,
    rand_seed: i32,
    rand_scale_q14: i16,
    conc_energy: i32,
    conc_energy_shift: i32,
    prev_ltp_scale_q14: i16,
    prev_gain_q16: [i32; 2],
    fs_khz: i32,
    nb_subfr: i32,
    subfr_length: i32,
    enable_deep_plc: i32,
    #[cfg(feature = "osce")]
    prev_osce_out: [i16; 16],
}

/// The state of a decoder channel in C, from the first field that a reset clears.
// Upstream C: silk/structs.h:silk_decoder_state
#[repr(C)]
struct CDecoder {
    /// The end of the enhancement state, because the struct has to start at an aligned address.
    osce: [i32; OSCE_END],
    prev_gain_q16: i32,
    exc_q14: [i32; 320],
    s_lpc_q14_buf: [i32; 16],
    out_buf: [i16; 480],
    lag_prev: i32,
    last_gain_index: i8,
    fs_khz: i32,
    fs_api_hz: i32,
    nb_subfr: i32,
    frame_length: i32,
    subfr_length: i32,
    ltp_mem_length: i32,
    lpc_order: i32,
    prev_nlsf_q15: [i16; 16],
    first_frame_after_reset: i32,
    pitch_lag_low_bits_icdf: *const u8,
    pitch_contour_icdf: *const u8,
    n_frames_decoded: i32,
    n_frames_per_packet: i32,
    ec_prev_signal_type: i32,
    ec_prev_lag_index: i16,
    vad_flags: [i32; 3],
    lbrr_flag: i32,
    lbrr_flags: [i32; 3],
    resampler_state: CResampler,
    nlsf_codebook: *const c_void,
    indices: CIndices,
    cng: CComfortNoise,
    loss_cnt: i32,
    prev_signal_type: i32,
    arch: i32,
    plc: CConcealment,
}

unsafe extern "C" {
    fn opurs_silk_decoder_channel(
        st: *const c::OpusDecoder,
        channel: c_int,
        size: *mut usize,
    ) -> *const c_void;
}

compare_structs!(
    ComfortNoiseState,
    CComfortNoise {
        cng_exc_buf_q14,
        cng_smth_nlsf_q15,
        cng_synth_state,
        cng_smth_gain_q16,
        rand_seed,
        fs_khz
    }
);
#[cfg(not(feature = "osce"))]
compare_structs!(
    ConcealmentState,
    CConcealment {
        pitch_l_q8,
        ltp_coef_q14,
        prev_lpc_q12,
        last_frame_lost,
        rand_seed,
        rand_scale_q14,
        conc_energy,
        conc_energy_shift,
        prev_ltp_scale_q14,
        prev_gain_q16,
        fs_khz,
        nb_subfr,
        subfr_length,
        enable_deep_plc
    }
);
#[cfg(feature = "osce")]
compare_structs!(
    ConcealmentState,
    CConcealment {
        pitch_l_q8,
        ltp_coef_q14,
        prev_lpc_q12,
        last_frame_lost,
        rand_seed,
        rand_scale_q14,
        conc_energy,
        conc_energy_shift,
        prev_ltp_scale_q14,
        prev_gain_q16,
        fs_khz,
        nb_subfr,
        subfr_length,
        enable_deep_plc,
        prev_osce_out
    }
);
compare_structs!(DecoderState, CDecoder {
    prev_gain_q16, exc_q14, s_lpc_q14_buf, out_buf, lag_prev, last_gain_index, fs_khz, fs_api_hz,
    nb_subfr, frame_length, subfr_length, ltp_mem_length, lpc_order, prev_nlsf_q15,
    first_frame_after_reset, n_frames_decoded, n_frames_per_packet, ec_prev_lag_index, vad_flags,
    lbrr_flag, lbrr_flags, resampler_state, indices, cng, loss_cnt, arch, plc;
    enums ec_prev_signal_type, prev_signal_type;
    only in C osce, pitch_lag_low_bits_icdf, pitch_contour_icdf, nlsf_codebook;
    private in opurs ..
});

fn read_channels(decoder: &Decoder) -> [Fields; 2] {
    silk_decoder(decoder)
        .channel_state
        .each_ref()
        .map(|state| Fields::new(state))
}

/// Returns the state of both SILK channels.
///
/// # Safety
///
/// `decoder` has to be an initialized decoder.
unsafe fn read_c_channels(decoder: NonNull<c::OpusDecoder>) -> [Fields; 2] {
    [0, 1].map(|channel| {
        let mut size = 0;
        // SAFETY: the caller guarantees an initialized decoder. A decoder has two SILK channels,
        // and `size` is a live `usize`.
        let state = unsafe { opurs_silk_decoder_channel(decoder.as_ptr(), channel, &raw mut size) };
        assert_eq!(size, size_of::<CDecoder>());
        // SAFETY: C returned a pointer to the state of the channel, which has the size and layout
        // of `CDecoder`, and nothing changes it while the reference lives.
        Fields::new(unsafe { &*state.cast::<CDecoder>() })
    })
}

/// Creates a decoder in C, and returns its state as it is, and after `packets` and a reset.
fn read_c_states(
    sample_rate: SampleRate,
    channels: Channels,
    packets: &[Vec<u8>],
) -> [[Fields; 2]; 2] {
    let mut error = 0;
    // SAFETY: `error` is a live `i32` that the call writes its status into.
    let decoder =
        unsafe { c::opus_decoder_create(sample_rate as i32, channels as i32, &raw mut error) };
    let decoder = NonNull::new(decoder).expect("a decoder of C");
    // SAFETY: `opus_decoder_create` returned the decoder.
    let new = unsafe { read_c_channels(decoder) };
    let frame_size = sample_rate as usize * 60 / 1000;
    let mut pcm = vec![0.0; frame_size * channels as usize];
    for packet in packets {
        // SAFETY: the decoder is initialized, `packet` has the given length, and `pcm` has room
        // for `frame_size` samples of each channel.
        let samples = unsafe {
            c::opus_decode_float(
                decoder.as_ptr(),
                packet.as_ptr(),
                packet.len() as i32,
                pcm.as_mut_ptr(),
                frame_size as i32,
                0,
            )
        };
        assert_eq!(samples, frame_size as i32);
    }
    // SAFETY: the decoder is initialized, and the request takes no argument.
    let result = unsafe { c::opus_decoder_ctl(decoder.as_ptr(), c::OPUS_RESET_STATE) };
    assert_eq!(result, 0);
    // SAFETY: `opus_decoder_create` returned the decoder.
    let reset = unsafe { read_c_channels(decoder) };
    // SAFETY: `opus_decoder_create` returned the decoder, and nothing uses it after this.
    unsafe { c::opus_decoder_destroy(decoder.as_ptr()) };
    [new, reset]
}

/// Returns packets of 60 ms with SILK frames.
fn encode(channels: Channels) -> Vec<Vec<u8>> {
    let mut rng = TestRng::from_iseed(1);
    let mut encoder =
        Encoder::new(SampleRate::Hz16000, channels, Application::RestrictedSilk).unwrap();
    (0..4)
        .map(|_| {
            let frame: Vec<f32> = (0..960 * channels as usize)
                .map(|i| {
                    let noise = rng.next_u32() as f32 / u32::MAX as f32 - 0.5;
                    (i as f32 * 0.05).sin() / 4.0 + noise / 10.0
                })
                .collect();
            let mut packet = vec![0; 1500];
            let len = encoder.encode_float(&frame, &mut packet).unwrap();
            packet.truncate(len);
            packet
        })
        .collect()
}

#[test]
fn the_state_after_creation_and_after_a_reset_matches_c() {
    for &sample_rate in SAMPLE_RATES {
        for channels in [Channels::Mono, Channels::Stereo] {
            for coded_channels in [Channels::Mono, Channels::Stereo] {
                let packets = encode(coded_channels);
                let c_states = read_c_states(sample_rate, channels, &packets);

                let mut decoder = Decoder::new(sample_rate, channels).unwrap();
                let new = decoder.clone();
                let mut pcm = vec![0.0; sample_rate as usize * 60 / 1000 * channels as usize];
                for packet in &packets {
                    decoder
                        .decode_float(Input::Packet(packet), &mut pcm)
                        .unwrap();
                }
                decoder.reset();

                for (decoder, c_channels) in [&new, &decoder].into_iter().zip(c_states) {
                    for (state, c_state) in read_channels(decoder).iter().zip(&c_channels) {
                        assert_eq!(
                            state.find_difference(c_state),
                            None,
                            "{sample_rate:?}, {channels:?}, {coded_channels:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn every_part_of_the_decoder_uses_the_selected_arch() {
    let arch = select_arch();
    for channels in [Channels::Mono, Channels::Stereo] {
        let mut decoder = Decoder::new(SampleRate::Hz48000, channels).unwrap();
        let mut pcm = vec![0.0; 2880 * channels as usize];
        for coded_channels in [Channels::Mono, Channels::Stereo, Channels::Mono] {
            for packet in encode(coded_channels) {
                decoder
                    .decode_float(Input::Packet(&packet), &mut pcm)
                    .unwrap();
            }
            for decoder in [&decoder, &decoder.clone()] {
                let archs = silk_decoder(decoder).channel_state.map(|state| state.arch);
                assert_eq!(archs, [arch; 2]);
            }
        }
        decoder.reset();
        let archs = silk_decoder(&decoder).channel_state.map(|state| state.arch);
        assert_eq!(archs, [arch; 2]);
    }
}
