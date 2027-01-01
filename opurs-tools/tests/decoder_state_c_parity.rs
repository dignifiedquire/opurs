#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{
    array,
    ffi::{c_int, c_void},
    ptr::NonNull,
};

use libopus_sys as c;
use opurs::{
    Application, Channels, Complexity, Decoder, Encoder, Input, SampleRate,
    internals::{
        decoder_state::{ComfortNoiseState, ConcealmentState, DecoderState, silk_decoder},
        hot_functions::SignalType,
        select_arch,
    },
};
use opurs_tools::parity;
use proptest::prelude::*;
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

/// Packets of 20 ms taking the state of the LPC synthesis filter to both limits of 32 bits at a
/// rate, in voiced frames or in the other frames.
// A search for the largest state of the filter found them. No encoder writes such packets.
const LIMIT_PACKETS: [(SampleRate, SignalType, [&str; 3]); 6] = [
    (
        SampleRate::Hz8000,
        SignalType::Unvoiced,
        [
            "08ff06ffffffda380071007500d24595eff5c6610067ff00ff5a7f00ab8baeb3a3fd00ffff",
            "0800e7926e8d003d1687ff00ffc01600ff8fc700ff00008a00a1621100ff254faeffa10000",
            "0800ff69009d3aff79ffff969690cd9cec00270000ff0000ff006100e500ffff00e500ffff",
        ],
    ),
    (
        SampleRate::Hz8000,
        SignalType::Voiced,
        [
            "08b2a6169756bc6a9e371ba6ececff7d263a87ff61c0ad734b990e50004fddffc21dd406b1",
            "08ce6e382b43737a5708757232514c0063ff057d7c032c54b7bd00a6004900ff0000fff7ff",
            "08c4ba8b9a643299ff8b000047a898cb36ff0000e20009d60000ffffffff002000ef9b23b8",
        ],
    ),
    (
        SampleRate::Hz12000,
        SignalType::Unvoiced,
        [
            "28ba0bfffb966537cdcb9c9800c4962600002549e61600730082ff862aff0049fb00830023",
            "28f9004c32869f005e1a31fb42c64002984220e831ff4287a67e8a6667e00000d589fc0071",
            "2864b51b5dd09dffa81c6e37aac93cd6ff00a0009493465075ffd0baffa6ff4fff4bff00f5",
        ],
    ),
    (
        SampleRate::Hz12000,
        SignalType::Voiced,
        [
            "28b90000ff012e00f600ffecff87ff00ffa7a50000ffffcfff005fa9ffb29800ffd2f4fd00",
            "28ffac00ffa408660700ff1d0000d858fd54ff0000e90000aa7a35ed3f2d4600c4b400a3a0",
            "28fd00ff6a1e89970000de00ff285c00a3fff8ffff9aff709e00ff9000ffff4200ff1ed200",
        ],
    ),
    (
        SampleRate::Hz16000,
        SignalType::Unvoiced,
        [
            "48dd7328fffae99a0800a97b00416e36744f586e3637c26779b44fc5e85a155a289ec848f6",
            "48fffc3a55450000696ecbceea527ecd76fffff7cc91421bf8d6006bea1d29b28b55d06115",
            "487ef52ae395069490a0d75cd29944009d00ceff200f8ba84b9900a900a4c043ff10423678",
        ],
    ),
    (
        SampleRate::Hz16000,
        SignalType::Voiced,
        [
            "484a002e5a5d7a6ab5f4002b42f16de6ff847162cd5400e7fff0a0005a11fffface0fff884",
            "48ad3b6600bc62e16b739d074961a7ffd6009935b2ffd4d6004a00ff000086f3ff00f3ffff",
            "48ff00ffa775ff00ff0064246d94003e0090f6ff00ffc700ffb6ff00000052ff9f6e6a00d8",
        ],
    ),
];
/// The number of variants of each run of packets, with up to two changed bytes.
const LIMIT_VARIANTS: usize = 8;
/// Packets of a single mono frame with fields at the ends of their ranges, in hex.
///
/// Together they have every filter of the long-term prediction, the shortest and the longest lags,
/// the lowest and the highest gains, the largest NLSF residuals and the largest pulses. The pairs
/// at the end take the sum of the excitation and the long-term prediction close to the limit of 32
/// bits.
const RANGE_LIMIT_PACKETS: &str = include_str!("silk_limit_packets.txt");
/// Whether C multiplies two values of 32 bits in 64 bits.
///
/// Where it does not, the products of a filter state at the limits overflow in C.
// Upstream C: celt/arch.h:OPUS_FAST_INT64
const C_MULTIPLIES_IN_64_BITS: bool = cfg!(any(
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_arch = "mips",
    target_arch = "mips32r6",
));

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
        .map(Fields::new)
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

fn read_hex(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex digits"))
        .collect()
}

/// Decodes `packets` of up to 20 ms with the new `decoder`, and conceals 20 ms for an empty one.
///
/// Compares the results, the samples and the SILK state with C where [`C_MULTIPLIES_IN_64_BITS`]
/// holds, and passes the state of the first channel after each packet to `inspect`.
fn compare_decoding(
    mut decoder: Decoder,
    packets: &[Vec<u8>],
    context: &str,
    mut inspect: impl FnMut(&DecoderState),
) {
    let (sample_rate, channels) = (decoder.sample_rate(), decoder.channels());
    let c_decoder = C_MULTIPLIES_IN_64_BITS.then(|| {
        let mut error = 0;
        // SAFETY: `error` is a live `i32` that the call writes its status into.
        let c_decoder =
            unsafe { c::opus_decoder_create(sample_rate as i32, channels as i32, &raw mut error) };
        let c_decoder = NonNull::new(c_decoder).expect("a decoder of C");
        let complexity = i32::from(decoder.complexity().get());
        // SAFETY: the decoder is initialized, and the request takes an `i32`.
        let result = unsafe {
            c::opus_decoder_ctl(
                c_decoder.as_ptr(),
                c::OPUS_SET_COMPLEXITY_REQUEST,
                complexity,
            )
        };
        assert_eq!(result, 0);
        c_decoder
    });
    let frame_size = sample_rate as usize / 50;
    let mut pcm = vec![0; frame_size * channels as usize];
    let mut c_pcm = pcm.clone();
    for (index, packet) in packets.iter().enumerate() {
        let input = match packet.as_slice() {
            [] => Input::Lost,
            packet => Input::Packet(packet),
        };
        let result = match decoder.decode(input, &mut pcm) {
            Ok(samples) => samples as i32,
            Err(error) => i32::from(error),
        };
        if let Some(c_decoder) = c_decoder {
            // SAFETY: the decoder is initialized, `packet` has the given length, and `c_pcm` has
            // room for `frame_size` samples of each channel. C reads no byte of an empty packet.
            let c_result = unsafe {
                c::opus_decode(
                    c_decoder.as_ptr(),
                    packet.as_ptr(),
                    packet.len() as i32,
                    c_pcm.as_mut_ptr(),
                    frame_size as i32,
                    0,
                )
            };
            assert_eq!(result, c_result, "{context}, packet {index}");
            assert!(pcm == c_pcm, "{context}, packet {index}: samples differ");
            // SAFETY: `opus_decoder_create` returned the decoder.
            let c_channels = unsafe { read_c_channels(c_decoder) };
            for (state, c_state) in read_channels(&decoder).iter().zip(&c_channels) {
                assert_eq!(
                    state.find_difference(c_state),
                    None,
                    "{context}, packet {index}"
                );
            }
        }
        inspect(&silk_decoder(&decoder).channel_state[0]);
    }
    if let Some(c_decoder) = c_decoder {
        // SAFETY: `opus_decoder_create` returned the decoder, and nothing uses it after this.
        unsafe { c::opus_decoder_destroy(c_decoder.as_ptr()) };
    }
}

/// Decodes `packets` of 20 ms with [`compare_decoding`].
///
/// Returns whether the state of the synthesis filter reached its lowest and its highest value
/// after a voiced frame if `signal_type` is voiced, and after another frame if not.
fn compare_synthesis(
    sample_rate: SampleRate,
    signal_type: SignalType,
    packets: &[Vec<u8>],
    context: &str,
) -> [bool; 2] {
    let mut reached = [false; 2];
    let decoder = Decoder::new(sample_rate, Channels::Mono).unwrap();
    compare_decoding(decoder, packets, context, |state| {
        let is_voiced = state.indices.signal_type == SignalType::Voiced;
        if is_voiced == (signal_type == SignalType::Voiced) {
            reached[0] |= state.s_lpc_q14_buf.contains(&i32::MIN);
            reached[1] |= state.s_lpc_q14_buf.contains(&i32::MAX);
        }
    });
    reached
}

#[test]
fn synthesis_at_the_limits_of_the_filter_state_matches_c() {
    let mut rng = TestRng::from_iseed(2);
    for (sample_rate, signal_type, packets) in LIMIT_PACKETS {
        let packets = packets.map(read_hex);
        let variants: [_; LIMIT_VARIANTS] = array::from_fn(|_| {
            let mut packets = packets.clone();
            for _ in 0..=rng.next_u32() % 2 {
                let packet = &mut packets[rng.next_u32() as usize % 3];
                let byte = 1 + rng.next_u32() as usize % (packet.len() - 1);
                packet[byte] = rng.next_u32() as u8;
            }
            packets
        });
        for level in parity::arch_levels() {
            parity::set_arch_cap(level);
            let context = format!("{sample_rate:?}, {signal_type:?}, tier {level}");
            let reached = compare_synthesis(sample_rate, signal_type, &packets, &context);
            assert_eq!(reached, [true; 2], "{context}: limits reached");
            for (variant, packets) in variants.iter().enumerate() {
                let context = format!("{context}, variant {variant}");
                compare_synthesis(sample_rate, signal_type, packets, &context);
            }
        }
    }
}

/// Returns the packets of lines of [`RANGE_LIMIT_PACKETS`], and an empty one for each loss.
fn range_limit_packets() -> impl Strategy<Value = Vec<Vec<u8>>> {
    let runs: Vec<Vec<_>> = RANGE_LIMIT_PACKETS
        .lines()
        .map(|line| line.split(' ').map(read_hex).collect())
        .collect();
    let run = prop_oneof![4 => prop::sample::select(runs), 1 => Just(vec![Vec::new()])];
    prop::collection::vec(run, 1..=40).prop_map(|runs| runs.concat())
}

proptest! {
    #[test]
    fn packets_at_the_ends_of_their_field_ranges_decode_like_c(
        packets in range_limit_packets(),
        sample_rate in prop::sample::select(SAMPLE_RATES),
        channels in prop::sample::select(&[Channels::Mono, Channels::Stereo]),
        complexity in 0..=10u8,
        level in prop::sample::select(parity::arch_levels()),
    ) {
        parity::set_arch_cap(level);
        let mut decoder = Decoder::new(sample_rate, channels).unwrap();
        decoder.set_complexity(Complexity::try_from(complexity).unwrap());
        compare_decoding(decoder, &packets, "range limits", |_| {});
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
