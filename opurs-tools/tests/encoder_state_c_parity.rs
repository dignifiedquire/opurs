#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{
    ffi::{c_int, c_void},
    ptr::NonNull,
};

use libopus_sys as c;
use opurs::{
    Application, Bitrate, Channels, Encoder, SampleRate,
    internals::{
        Arch,
        encoder_state::{
            SilkEncoder, StereoEncoderState, analysis_state, celt_encoder, silk_encoder,
        },
        frame_analysis::{
            CommonEncoderState, EncoderState, LowPassState, NsqState, ResamplerState, ShapeState,
            SideInfoIndices, VadState,
        },
        select_arch,
    },
};
use opurs_tools::parity::{EncoderControl, EncoderOp, EncoderPair, Pcm};
use rand_core::Rng;
use test_common::{
    TestRng,
    analysis::{CState, read_c_state, read_state},
    fields::Fields,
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
const APPLICATIONS: [Application; 5] = [
    Application::Voip,
    Application::Audio,
    Application::RestrictedLowDelay,
    Application::RestrictedSilk,
    Application::RestrictedCelt,
];

// Upstream C: silk/structs.h:silk_LP_state
#[repr(C)]
struct CLowPass {
    in_lp_state: [i32; 2],
    transition_frame_no: i32,
    mode: i32,
    saved_fs_khz: i32,
}

// Upstream C: silk/structs.h:silk_VAD_state
#[repr(C)]
struct CVad {
    ana_state: [i32; 2],
    ana_state1: [i32; 2],
    ana_state2: [i32; 2],
    x_nrg_subfr: [i32; 4],
    nrg_ratio_smth_q8: [i32; 4],
    hp_state: i16,
    nl: [i32; 4],
    inv_nl: [i32; 4],
    noise_level_bias: [i32; 4],
    counter: i32,
}

// Upstream C: silk/structs.h:silk_nsq_state
#[repr(C)]
struct CNsq {
    xq: [i16; 640],
    s_ltp_shp_q14: [i32; 640],
    s_lpc_q14: [i32; 96],
    s_ar2_q14: [i32; 24],
    s_lf_ar_shp_q14: i32,
    s_diff_shp_q14: i32,
    lag_prev: i32,
    s_ltp_buf_idx: i32,
    s_ltp_shp_buf_idx: i32,
    rand_seed: i32,
    prev_gain_q16: i32,
    rewhite_flag: i32,
}

// Upstream C: silk/structs.h:SideInfoIndices
#[repr(C)]
struct CIndices {
    gains_indices: [i8; 4],
    ltp_index: [i8; 4],
    nlsf_indices: [i8; 17],
    lag_index: i16,
    contour_index: i8,
    signal_type: i8,
    quant_offset_type: i8,
    nlsf_interp_coef_q2: i8,
    per_index: i8,
    ltp_scale_index: i8,
    seed: i8,
}

// Upstream C: silk/resampler_structs.h:silk_resampler_state_struct
#[repr(C)]
struct CResampler {
    s_iir: [i32; 6],
    s_fir: [i32; 36],
    delay_buf: [i16; 96],
    resampler_function: i32,
    batch_size: i32,
    inv_ratio_q16: i32,
    fir_order: i32,
    fir_fracs: i32,
    fs_in_khz: i32,
    fs_out_khz: i32,
    input_delay: i32,
    coefs: *const i16,
}

// Upstream C: silk/structs.h:silk_encoder_state
#[repr(C)]
struct CCommon {
    in_hp_state: [i32; 2],
    variable_hp_smth1_q15: i32,
    variable_hp_smth2_q15: i32,
    low_pass: CLowPass,
    vad: CVad,
    nsq: CNsq,
    prev_nlsfq_q15: [i16; 16],
    speech_activity_q8: i32,
    allow_bandwidth_switch: i32,
    lbrr_prev_last_gain_index: i8,
    prev_signal_type: i8,
    prev_lag: i32,
    pitch_lpc_win_length: i32,
    max_pitch_lag: i32,
    api_fs_hz: i32,
    prev_api_fs_hz: i32,
    max_internal_fs_hz: i32,
    min_internal_fs_hz: i32,
    desired_internal_fs_hz: i32,
    fs_khz: i32,
    nb_subfr: i32,
    frame_length: i32,
    subfr_length: i32,
    ltp_mem_length: i32,
    la_pitch: i32,
    la_shape: i32,
    shape_win_length: i32,
    target_rate_bps: i32,
    packet_size_ms: i32,
    packet_loss_perc: i32,
    frame_counter: i32,
    complexity: i32,
    n_states_delayed_decision: i32,
    use_interpolated_nlsfs: i32,
    shaping_lpc_order: i32,
    predict_lpc_order: i32,
    pitch_estimation_complexity: i32,
    pitch_estimation_lpc_order: i32,
    pitch_estimation_threshold_q16: i32,
    sum_log_gain_q7: i32,
    nlsf_msvq_survivors: i32,
    first_frame_after_reset: i32,
    controlled_since_last_payload: i32,
    warping_q16: i32,
    use_cbr: i32,
    prefill_flag: i32,
    pitch_lag_low_bits_icdf: *const u8,
    pitch_contour_icdf: *const u8,
    nlsf_codebook: *const c_void,
    input_quality_bands_q15: [i32; 4],
    input_tilt_q15: i32,
    snr_db_q7: i32,
    vad_flags: [i8; 3],
    lbrr_flag: i8,
    lbrr_flags: [i32; 3],
    indices: CIndices,
    pulses: [i8; 320],
    arch: i32,
    input_buf: [i16; 322],
    input_buf_ix: i32,
    n_frames_per_packet: i32,
    n_frames_encoded: i32,
    n_channels_api: i32,
    n_channels_internal: i32,
    channel_nb: i32,
    frames_since_onset: i32,
    ec_prev_signal_type: i32,
    ec_prev_lag_index: i16,
    resampler_state: CResampler,
    use_dtx: i32,
    in_dtx: i32,
    no_speech_counter: i32,
    use_in_band_fec: i32,
    lbrr_enabled: i32,
    lbrr_gain_increases: i32,
    indices_lbrr: [CIndices; 3],
    pulses_lbrr: [[i8; 320]; 3],
}

// Upstream C: silk/float/structs_FLP.h:silk_shape_state_FLP
#[repr(C)]
struct CShape {
    last_gain_index: i8,
    harm_shape_gain_smth: f32,
    tilt_smth: f32,
}

// Upstream C: silk/float/structs_FLP.h:silk_encoder_state_FLP
#[repr(C)]
struct CChannel {
    common: CCommon,
    shape: CShape,
    x_buf: [f32; 720],
    ltp_corr: f32,
}

// Upstream C: silk/structs.h:stereo_enc_state
#[repr(C)]
struct CStereo {
    pred_prev_q13: [i16; 2],
    s_mid: [i16; 2],
    s_side: [i16; 2],
    mid_side_amp_q0: [i32; 4],
    smth_width_q14: i16,
    width_prev_q14: i16,
    silent_side_len: i16,
    pred_ix: [[[i8; 3]; 2]; 3],
    mid_only_flags: [i8; 3],
}

/// The SILK encoder of C. It has a single channel for mono input.
// Upstream C: silk/float/structs_FLP.h:silk_encoder
#[repr(C)]
struct CSilk<const CHANNELS: usize> {
    stereo: CStereo,
    n_bits_used_lbrr: i32,
    n_bits_exceeded: i32,
    n_channels_api: i32,
    n_channels_internal: i32,
    n_prev_channels_internal: i32,
    time_since_switch_allowed_ms: i32,
    allow_bandwidth_switch: i32,
    prev_decode_only_middle: i32,
    channel_state: [CChannel; CHANNELS],
}

unsafe extern "C" {
    fn opurs_analysis_state(st: *const c::OpusEncoder) -> *const CState;
    fn opurs_silk_encoder(st: *const c::OpusEncoder, size: *mut c_int) -> *const c_void;
}

/// A field with one or more numbers.
trait Values {
    fn push(&self, field: &'static str, fields: &mut Fields);
}

macro_rules! impl_values {
    ($($integer:ty)*) => {$(
        impl Values for $integer {
            fn push(&self, field: &'static str, fields: &mut Fields) {
                fields.push_ints(field, &[i32::try_from(*self).expect("a small number")]);
            }
        }
    )*};
}

impl_values! { bool i8 i16 i32 u8 u32 usize }

impl Values for Arch {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        self.level().push(field, fields);
    }
}

impl Values for ResamplerState {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        (*self == Self::default()).push(field, fields);
    }
}

impl Values for CResampler {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        let Self {
            s_iir,
            s_fir,
            delay_buf,
            resampler_function,
            batch_size,
            inv_ratio_q16,
            fir_order,
            fir_fracs,
            fs_in_khz,
            fs_out_khz,
            input_delay,
            coefs,
        } = self;
        let settings = [
            *resampler_function,
            *batch_size,
            *inv_ratio_q16,
            *fir_order,
            *fir_fracs,
            *fs_in_khz,
            *fs_out_khz,
            *input_delay,
        ];
        let is_new = *s_iir == [0; 6]
            && *s_fir == [0; 36]
            && *delay_buf == [0; 96]
            && settings == [0; 8]
            && coefs.is_null();
        is_new.push(field, fields);
    }
}

impl Values for f32 {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        fields.push_floats(field, &[*self]);
    }
}

impl<T: Values, const N: usize> Values for [T; N] {
    fn push(&self, field: &'static str, fields: &mut Fields) {
        for value in self {
            value.push(field, fields);
        }
    }
}

/// Implements [`Values`] for a struct of opurs and its counterpart in C.
///
/// The patterns have every field of both structs, so a new one does not compile until it is here.
macro_rules! compare_structs {
    ($rust:ty, $c:ty {
        $($field:ident),*
        $(; enums $($enumeration:ident),*)?
        $(; only in C $($c_only:ident),*)?
    }) => {
        impl Values for $rust {
            fn push(&self, _: &'static str, fields: &mut Fields) {
                let Self { $($field,)* $($($enumeration),*)? } = self;
                $($field.push(stringify!($field), fields);)*
                $($((*$enumeration as i32).push(stringify!($enumeration), fields);)*)?
            }
        }

        impl Values for $c {
            fn push(&self, _: &'static str, fields: &mut Fields) {
                let Self { $($field,)* $($($enumeration,)*)? $($($c_only: _),*)? } = self;
                $($field.push(stringify!($field), fields);)*
                $($(i32::from(*$enumeration).push(stringify!($enumeration), fields);)*)?
            }
        }
    };
}

compare_structs!(
    LowPassState,
    CLowPass {
        in_lp_state,
        transition_frame_no,
        mode,
        saved_fs_khz
    }
);
compare_structs!(
    VadState,
    CVad {
        ana_state,
        ana_state1,
        ana_state2,
        x_nrg_subfr,
        nrg_ratio_smth_q8,
        hp_state,
        nl,
        inv_nl,
        noise_level_bias,
        counter
    }
);
compare_structs!(
    NsqState,
    CNsq {
        xq,
        s_ltp_shp_q14,
        s_lpc_q14,
        s_ar2_q14,
        s_lf_ar_shp_q14,
        s_diff_shp_q14,
        lag_prev,
        s_ltp_buf_idx,
        s_ltp_shp_buf_idx,
        rand_seed,
        prev_gain_q16,
        rewhite_flag
    }
);
compare_structs!(SideInfoIndices, CIndices {
    gains_indices, ltp_index, nlsf_indices, lag_index, contour_index, nlsf_interp_coef_q2,
    per_index, ltp_scale_index, seed;
    enums signal_type, quant_offset_type
});
compare_structs!(CommonEncoderState, CCommon {
    in_hp_state, variable_hp_smth1_q15, variable_hp_smth2_q15, low_pass, vad, nsq, prev_nlsfq_q15,
    speech_activity_q8, allow_bandwidth_switch, lbrr_prev_last_gain_index, prev_lag,
    pitch_lpc_win_length, api_fs_hz, prev_api_fs_hz, max_internal_fs_hz, min_internal_fs_hz,
    desired_internal_fs_hz, fs_khz, nb_subfr, frame_length, subfr_length, ltp_mem_length, la_pitch,
    la_shape, shape_win_length, target_rate_bps, packet_size_ms, packet_loss_perc, frame_counter,
    complexity, n_states_delayed_decision, use_interpolated_nlsfs, shaping_lpc_order,
    predict_lpc_order, pitch_estimation_lpc_order, pitch_estimation_threshold_q16, sum_log_gain_q7,
    nlsf_msvq_survivors, first_frame_after_reset, controlled_since_last_payload, warping_q16,
    use_cbr, prefill_flag, input_quality_bands_q15, input_tilt_q15, snr_db_q7, vad_flags, lbrr_flag,
    lbrr_flags, indices, pulses, arch, input_buf, input_buf_ix, n_frames_per_packet, n_frames_encoded,
    n_channels_api, n_channels_internal, channel_nb, ec_prev_lag_index, resampler_state, use_dtx,
    in_dtx, no_speech_counter, use_in_band_fec, lbrr_enabled, lbrr_gain_increases, indices_lbrr,
    pulses_lbrr;
    enums prev_signal_type, pitch_estimation_complexity, ec_prev_signal_type;
    only in C max_pitch_lag, pitch_lag_low_bits_icdf, pitch_contour_icdf, nlsf_codebook,
    frames_since_onset
});
compare_structs!(
    ShapeState,
    CShape {
        last_gain_index,
        harm_shape_gain_smth,
        tilt_smth
    }
);
compare_structs!(
    EncoderState,
    CChannel {
        common,
        shape,
        x_buf,
        ltp_corr
    }
);
compare_structs!(
    StereoEncoderState,
    CStereo {
        pred_prev_q13,
        s_mid,
        s_side,
        mid_side_amp_q0,
        smth_width_q14,
        width_prev_q14,
        silent_side_len,
        pred_ix,
        mid_only_flags
    }
);

/// Returns the state of the SILK encoder with its first `channels` channels.
fn read_silk(silk: &SilkEncoder, channels: usize) -> Fields {
    let SilkEncoder {
        channel_state,
        stereo,
        n_bits_used_lbrr,
        n_bits_exceeded,
        n_channels_api,
        n_channels_internal,
        n_prev_channels_internal,
        time_since_switch_allowed_ms,
        allow_bandwidth_switch,
        prev_decode_only_middle,
    } = silk;
    let mut fields = Fields::default();
    stereo.push("stereo", &mut fields);
    n_bits_used_lbrr.push("n_bits_used_lbrr", &mut fields);
    n_bits_exceeded.push("n_bits_exceeded", &mut fields);
    n_channels_api.push("n_channels_api", &mut fields);
    n_channels_internal.push("n_channels_internal", &mut fields);
    n_prev_channels_internal.push("n_prev_channels_internal", &mut fields);
    time_since_switch_allowed_ms.push("time_since_switch_allowed_ms", &mut fields);
    allow_bandwidth_switch.push("allow_bandwidth_switch", &mut fields);
    prev_decode_only_middle.push("prev_decode_only_middle", &mut fields);
    for channel in &channel_state[..channels] {
        channel.push("channel_state", &mut fields);
    }
    fields
}

/// Returns the state of C, in the order of [`read_silk`].
fn read_c_silk<const CHANNELS: usize>(silk: &CSilk<CHANNELS>) -> Fields {
    let CSilk {
        stereo,
        n_bits_used_lbrr,
        n_bits_exceeded,
        n_channels_api,
        n_channels_internal,
        n_prev_channels_internal,
        time_since_switch_allowed_ms,
        allow_bandwidth_switch,
        prev_decode_only_middle,
        channel_state,
    } = silk;
    let mut fields = Fields::default();
    stereo.push("stereo", &mut fields);
    n_bits_used_lbrr.push("n_bits_used_lbrr", &mut fields);
    n_bits_exceeded.push("n_bits_exceeded", &mut fields);
    n_channels_api.push("n_channels_api", &mut fields);
    n_channels_internal.push("n_channels_internal", &mut fields);
    n_prev_channels_internal.push("n_prev_channels_internal", &mut fields);
    time_since_switch_allowed_ms.push("time_since_switch_allowed_ms", &mut fields);
    allow_bandwidth_switch.push("allow_bandwidth_switch", &mut fields);
    prev_decode_only_middle.push("prev_decode_only_middle", &mut fields);
    channel_state.push("channel_state", &mut fields);
    fields
}

/// Returns the state of the SILK encoder of `encoder`, or `None` if it has none.
///
/// # Safety
///
/// `encoder` has to be an initialized encoder for `CHANNELS` channels.
unsafe fn read_c_encoder<const CHANNELS: usize>(
    encoder: NonNull<c::OpusEncoder>,
) -> Option<Fields> {
    let mut size = 0;
    // SAFETY: the caller guarantees an initialized encoder, and `size` is a live `i32`.
    let silk = unsafe { opurs_silk_encoder(encoder.as_ptr(), &raw mut size) };
    if silk.is_null() {
        return None;
    }
    assert_eq!(size as usize, size_of::<CSilk<CHANNELS>>());
    // SAFETY: C returned a pointer to its encoder, which has the size and layout of `CSilk`, and
    // nothing changes it while the reference lives.
    Some(read_c_silk(unsafe { &*silk.cast::<CSilk<CHANNELS>>() }))
}

/// Creates an encoder in C, and returns its state as it is, and after a frame and a reset.
fn read_c_states(
    sample_rate: SampleRate,
    channels: Channels,
    application: Application,
    frame: &[f32],
) -> [(Fields, Option<Fields>); 2] {
    let read = |encoder: NonNull<c::OpusEncoder>| {
        // SAFETY: `opus_encoder_create` returned the encoder for `channels` channels, and the
        // state of the analysis in it has the layout of `CState`.
        unsafe {
            let analysis = read_c_state(&*opurs_analysis_state(encoder.as_ptr()));
            let silk = match channels {
                Channels::Mono => read_c_encoder::<1>(encoder),
                Channels::Stereo => read_c_encoder::<2>(encoder),
            };
            (analysis, silk)
        }
    };
    let mut error = 0;
    // SAFETY: `error` is a live `i32` that the call writes its status into.
    let encoder = unsafe {
        c::opus_encoder_create(
            sample_rate as i32,
            channels as i32,
            i32::from(application),
            &raw mut error,
        )
    };
    let encoder = NonNull::new(encoder).expect("an encoder of C");
    let new = read(encoder);
    let mut packet = [0; 1500];
    let frame_size = frame.len() / channels as usize;
    // SAFETY: the encoder is initialized, `frame` holds `frame_size` samples for each channel,
    // `packet` has the given length, and the request takes no argument.
    let results = unsafe {
        [
            c::opus_encode_float(
                encoder.as_ptr(),
                frame.as_ptr(),
                frame_size as i32,
                packet.as_mut_ptr(),
                packet.len() as i32,
            ),
            c::opus_encoder_ctl(encoder.as_ptr(), c::OPUS_RESET_STATE),
        ]
    };
    assert!(results[0] > 0 && results[1] == 0, "{results:?}");
    let reset = read(encoder);
    // SAFETY: `opus_encoder_create` returned the encoder, and nothing uses it after this.
    unsafe { c::opus_encoder_destroy(encoder.as_ptr()) };
    [new, reset]
}

/// Returns 60 ms of a tone with noise for SILK and CELT.
fn frame(sample_rate: SampleRate, channels: Channels) -> Vec<f32> {
    let mut rng = TestRng::from_iseed(1);
    let len = sample_rate as usize * 60 / 1000 * channels as usize;
    (0..len)
        .map(|i| {
            let noise = rng.next_u32() as f32 / u32::MAX as f32 - 0.5;
            (i as f32 * 0.05).sin() / 4.0 + noise / 10.0
        })
        .collect()
}

#[test]
fn the_state_after_creation_and_after_a_reset_matches_c() {
    for &sample_rate in SAMPLE_RATES {
        for channels in [Channels::Mono, Channels::Stereo] {
            for application in APPLICATIONS {
                let context = format!("{sample_rate:?}, {channels:?}, {application:?}");
                let frame = frame(sample_rate, channels);
                let c_states = read_c_states(sample_rate, channels, application, &frame);

                let mut encoder = Encoder::new(sample_rate, channels, application).unwrap();
                let new = encoder.clone();
                encoder.encode_float(&frame, &mut [0; 1500]).unwrap();
                encoder.reset();

                for (encoder, (c_analysis, c_silk)) in [&new, &encoder].into_iter().zip(c_states) {
                    let analysis = read_state(analysis_state(encoder));
                    assert_eq!(analysis.find_difference(&c_analysis), None, "{context}");
                    if let Some(c_silk) = c_silk {
                        let silk = read_silk(silk_encoder(encoder), channels as usize);
                        assert_eq!(silk.find_difference(&c_silk), None, "{context}");
                    }
                }
                // The second channel exists in opurs for mono input as well.
                let silk = [&new, &encoder].map(|encoder| read_silk(silk_encoder(encoder), 2));
                assert_eq!(silk[1].find_difference(&silk[0]), None, "{context}");

                // The harness compares the rest of the state after each operation.
                let mut pair = EncoderPair::new(sample_rate, channels, application).unwrap();
                for op in [
                    EncoderOp::Set(EncoderControl::LsbDepth(24)),
                    EncoderOp::Encode {
                        pcm: Pcm::F32(frame),
                        max_bytes: 1500,
                    },
                    EncoderOp::Reset,
                ] {
                    pair.apply(&op)
                        .unwrap_or_else(|e| panic!("{context}: {e:?}"));
                }
            }
        }
    }
}

#[test]
fn every_part_of_the_encoder_uses_the_selected_arch() {
    let arch = select_arch();
    let get_archs = |encoder: &Encoder| {
        let [mid, side] = silk_encoder(encoder).channel_state;
        [
            analysis_state(encoder).arch,
            celt_encoder(encoder).arch,
            mid.common.arch,
            side.common.arch,
        ]
    };
    for channels in [Channels::Mono, Channels::Stereo] {
        for application in APPLICATIONS {
            let mut encoder = Encoder::new(SampleRate::Hz48000, channels, application).unwrap();
            assert_eq!(get_archs(&encoder), [arch; 4]);
            assert_eq!(get_archs(&encoder.clone()), [arch; 4]);

            // SILK resets the side channel when stereo starts again.
            for (bitrate, force_channels) in [(16_000, Channels::Mono), (40_000, channels)] {
                encoder.set_bitrate(Bitrate::try_from(bitrate).unwrap());
                encoder.set_force_channels(Some(force_channels)).unwrap();
                for _ in 0..5 {
                    let frame = frame(SampleRate::Hz48000, channels);
                    encoder.encode_float(&frame, &mut [0; 1500]).unwrap();
                }
                assert_eq!(get_archs(&encoder), [arch; 4]);
            }

            encoder.reset();
            assert_eq!(get_archs(&encoder), [arch; 4]);
        }
    }
}
