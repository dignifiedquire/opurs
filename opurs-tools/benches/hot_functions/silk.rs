//! SILK functions.

use std::{array, f32::consts::PI, hint::black_box, mem::offset_of};

use criterion::Criterion;
use libopus_sys as c;
use opurs::internals::{
    burg_modified,
    hot_functions::{
        NsqConfig, NsqState, ResamplerState, ResamplerUser, SideInfoIndices, lpc_analysis_filter,
        warped_autocorrelation,
    },
    select_arch,
};

use crate::{
    celt::select_c_arch,
    compare::compare,
    signal::{FRAMES, Signal},
};

/// The samples of a 20 ms wideband frame.
const FRAME_SIZE: usize = 320;
const SUBFRAMES: usize = 4;
const SUBFRAME_SIZE: usize = FRAME_SIZE / SUBFRAMES;
const LPC_ORDER: usize = 16;

/// The parameters the C encoder passes to the quantizer for the voiced frame 5 seconds into
/// `testvector06.dec`, at 24 kbps and complexity 10.
mod voiced_frame {
    use opurs::internals::hot_functions::SignalType;

    pub(super) const PRED_COEF_Q12: [i16; 32] = [
        13218, -15935, 5876, 3725, -2521, -1519, 1459, -1210, 2054, -372, -2038, 826, 1490, -1098,
        -218, 260, 13218, -15935, 5876, 3725, -2521, -1519, 1459, -1210, 2054, -372, -2038, 826,
        1490, -1098, -218, 260,
    ];
    pub(super) const LTP_COEF_Q14: [i16; 20] = [
        384, 256, 1664, 384, 256, 10368, 640, 1408, 384, 896, 384, 256, 1664, 384, 256, -1664,
        5632, 15616, 512, -3072,
    ];
    pub(super) const AR_Q13: [i16; 96] = [
        16316, -19797, 12985, -1468, -4858, 3148, 1317, -2823, 875, 919, -467, -629, 315, 724,
        -746, -4, 250, 184, -487, 246, 167, -344, 235, -74, 15616, -17930, 11407, -1734, -3221,
        2047, 1028, -2233, 1126, -155, 467, -723, -113, 1096, -870, 103, 73, 236, -401, 177, 164,
        -334, 268, -90, 16410, -20684, 15531, -4819, -2976, 3855, -707, -1617, 1405, -463, 519,
        -1045, 807, 158, -851, 839, -523, 276, -92, -108, 235, -217, 105, -23, 16455, -20957,
        15828, -4773, -3560, 4595, -1093, -1658, 1430, -120, -108, -508, 533, 317, -1052, 1118,
        -832, 514, -239, -18, 141, -133, 64, -17,
    ];
    pub(super) const HARM_SHAPE_GAIN_Q14: [i32; 4] = [4054, 3927, 3851, 3805];
    pub(super) const TILT_Q14: [i32; 4] = [-7507, -7614, -7679, -7717];
    pub(super) const LF_SHP_Q14: [i32; 4] = [940_491_224, 940_949_974, 941_736_404, 942_129_618];
    pub(super) const GAINS_Q16: [i32; 4] = [1_925_120, 1_646_592, 1_646_592, 2_621_440];
    pub(super) const PITCH_LAGS: [i32; 4] = [184, 185, 187, 188];
    pub(super) const LAMBDA_Q10: i32 = 678;
    pub(super) const LTP_SCALE_Q14: i32 = 15565;
    pub(super) const SIGNAL_TYPE: SignalType = SignalType::Voiced;
    pub(super) const NLSF_INTERP_COEF_Q2: i8 = 4;
    pub(super) const SEED: i8 = 2;
    /// The sample of the wideband clip the frame starts at.
    pub(super) const START: usize = 1509;
}

pub(crate) fn bench_silk_warped_autocorrelation(c: &mut Criterion) {
    const WINDOW: usize = 240;
    const ORDER: usize = 24;
    const WARPING: f32 = 0.245;

    let signal = Signal::read_speech().resample_to_wideband();
    let arch = select_arch();
    // The encoder analyzes all subframes at once. The windows overlap.
    let inputs: Vec<[[f32; WINDOW]; SUBFRAMES]> = signal
        .windows((SUBFRAMES - 1) * SUBFRAME_SIZE + WINDOW)
        .step_by(FRAME_SIZE)
        .take(FRAMES)
        .map(|frame| {
            let window = |i: usize| (PI * (i as f32 + 0.5) / WINDOW as f32).sin();
            array::from_fn(|k| {
                array::from_fn(|i| window(i) * f32::from(frame[k * SUBFRAME_SIZE + i]))
            })
        })
        .collect();
    let [length, order] = black_box([WINDOW, ORDER]);
    let warping = black_box(WARPING);
    compare(
        c,
        "silk_warped_autocorrelation",
        "4x240",
        &inputs,
        [[0.0; ORDER + 1]; SUBFRAMES],
        |input, corr| warped_autocorrelation(corr, input, warping, length, order, arch),
        |input, corr| {
            for (input, corr) in input.iter().zip(corr) {
                // SAFETY: `input` holds `length` samples, and `corr` has room for `order + 1`
                // values.
                unsafe {
                    c::silk_warped_autocorrelation_FLP(
                        corr.as_mut_ptr(),
                        input.as_ptr(),
                        warping,
                        length as i32,
                        order as i32,
                    );
                }
            }
        },
    );
}

pub(crate) fn bench_silk_burg_modified(c: &mut Criterion) {
    // The encoder divides its input by the gains. They are near this value in the clip.
    const GAIN: f32 = 25.0;
    const MIN_INV_GAIN: f32 = 1.6e-4;
    const STACKED_SIZE: usize = LPC_ORDER + SUBFRAME_SIZE;

    let (arch, c_arch) = (select_arch(), select_c_arch());
    let signal = Signal::read_speech().resample_to_wideband();
    // The encoder analyzes whole frames, and half frames to interpolate between them.
    for (label, subframes) in [("4x96", SUBFRAMES), ("2x96", SUBFRAMES / 2)] {
        let inputs: Vec<Vec<f32>> = (0..FRAMES)
            .map(|i| {
                (0..subframes)
                    .flat_map(|s| {
                        &signal[(i + 1) * FRAME_SIZE + s * SUBFRAME_SIZE - LPC_ORDER..]
                            [..STACKED_SIZE]
                    })
                    .map(|&x| f32::from(x) / GAIN)
                    .collect()
            })
            .collect();
        let [size, subframes, order] = black_box([STACKED_SIZE, subframes, LPC_ORDER]);
        compare(
            c,
            "silk_burg_modified",
            label,
            &inputs,
            ([0.0; LPC_ORDER], 0.0),
            |x, (a, energy)| {
                *energy = burg_modified(a, x, MIN_INV_GAIN, size, subframes, order, arch);
            },
            // SAFETY: `x` holds `subframes` runs of `size` samples, and `a` holds `order` values.
            |x, (a, energy)| unsafe {
                *energy = c::silk_burg_modified_FLP(
                    a.as_mut_ptr(),
                    x.as_ptr(),
                    MIN_INV_GAIN,
                    size as i32,
                    subframes as i32,
                    order as i32,
                    c_arch,
                );
            },
        );
    }
}

// Upstream C: silk/structs.h:silk_nsq_state
#[repr(C)]
struct CNsqState {
    xq: [i16; 2 * FRAME_SIZE],
    s_ltp_shp_q14: [i32; 2 * FRAME_SIZE],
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

impl From<&NsqState> for CNsqState {
    fn from(state: &NsqState) -> Self {
        Self {
            xq: state.xq,
            s_ltp_shp_q14: state.s_ltp_shp_q14,
            s_lpc_q14: state.s_lpc_q14,
            s_ar2_q14: state.s_ar2_q14,
            s_lf_ar_shp_q14: state.s_lf_ar_shp_q14,
            s_diff_shp_q14: state.s_diff_shp_q14,
            lag_prev: state.lag_prev as i32,
            s_ltp_buf_idx: state.s_ltp_buf_idx as i32,
            s_ltp_shp_buf_idx: state.s_ltp_shp_buf_idx as i32,
            rand_seed: state.rand_seed,
            prev_gain_q16: state.prev_gain_q16,
            rewhite_flag: i32::from(state.rewhite_flag),
        }
    }
}

// `hot_functions.c` asserts the same layouts for the C structs.
const _: () = {
    assert!(size_of::<CNsqState>() == 4352 && offset_of!(CNsqState, lag_prev) == 4328);
    assert!(size_of::<SideInfoIndices>() == 36 && offset_of!(SideInfoIndices, seed) == 34);
};

pub(crate) fn bench_silk_nsq_del_dec(c: &mut Criterion) {
    let c_arch = select_c_arch();
    let config = NsqConfig {
        nb_subfr: SUBFRAMES,
        frame_length: FRAME_SIZE,
        subfr_length: SUBFRAME_SIZE,
        ltp_mem_length: FRAME_SIZE,
        predict_lpc_order: LPC_ORDER,
        shaping_lpc_order: 24,
        n_states_delayed_decision: 4,
        warping_q16: 15728,
        arch: select_arch(),
    };
    let start_indices = SideInfoIndices {
        signal_type: voiced_frame::SIGNAL_TYPE,
        nlsf_interp_coef_q2: voiced_frame::NLSF_INTERP_COEF_Q2,
        seed: voiced_frame::SEED,
        ..SideInfoIndices::default()
    };
    let pitch_lags = voiced_frame::PITCH_LAGS.map(|lag| lag as usize);
    let quantize =
        |state: &mut NsqState, indices: &mut SideInfoIndices, x16: &[i16], pulses: &mut [i8]| {
            state.quantize_del_dec(
                black_box(&config),
                indices,
                x16,
                pulses,
                &voiced_frame::PRED_COEF_Q12,
                &voiced_frame::LTP_COEF_Q14,
                &voiced_frame::AR_Q13,
                &voiced_frame::HARM_SHAPE_GAIN_Q14,
                &voiced_frame::TILT_Q14,
                &voiced_frame::LF_SHP_Q14,
                &voiced_frame::GAINS_Q16,
                &pitch_lags,
                voiced_frame::LAMBDA_Q10,
                voiced_frame::LTP_SCALE_Q14,
            );
        };

    let signal = Signal::read_speech().resample_to_wideband();
    // The parameters fit one frame, so the inputs are that frame at small offsets. Each has the
    // state the frames before it leave.
    let inputs: Vec<(NsqState, &[i16])> = (0..8)
        .map(|i| {
            let start = voiced_frame::START + 10 * i;
            let mut state = NsqState {
                lag_prev: 100,
                prev_gain_q16: 1 << 16,
                ..NsqState::default()
            };
            for frame in signal[start - 3 * FRAME_SIZE..start].chunks_exact(FRAME_SIZE) {
                quantize(
                    &mut state,
                    &mut { start_indices },
                    frame,
                    &mut [0; FRAME_SIZE],
                );
            }
            (state, &signal[start..][..FRAME_SIZE])
        })
        .collect();
    compare(
        c,
        "silk_nsq_del_dec",
        "voiced",
        &inputs,
        ([0; FRAME_SIZE], 0, [0; 2 * FRAME_SIZE]),
        |(state, x16), (pulses, seed, xq)| {
            let (mut state, mut indices) = (*state, start_indices);
            quantize(&mut state, &mut indices, x16, pulses);
            *seed = indices.seed;
            *xq = state.xq;
        },
        |(state, x16), (pulses, seed, xq)| {
            let (mut state, mut indices) = (CNsqState::from(state), start_indices);
            // SAFETY: `CNsqState` and `SideInfoIndices` are `repr(C)` with the fields of the C
            // structs, and C writes only the seed of the indices. The arrays hold what the function
            // reads: 4 subframes of 80 samples, 2 sets of 16 prediction coefficients, and for each
            // subframe 5 LTP coefficients, 24 shaping coefficients and one value of everything
            // else. `pulses` holds its 320 pulses.
            unsafe {
                c::opurs_hot_nsq_del_dec(
                    (&raw mut state).cast(),
                    (&raw mut indices).cast(),
                    x16.as_ptr(),
                    pulses.as_mut_ptr(),
                    voiced_frame::PRED_COEF_Q12.as_ptr(),
                    voiced_frame::LTP_COEF_Q14.as_ptr(),
                    voiced_frame::AR_Q13.as_ptr(),
                    voiced_frame::HARM_SHAPE_GAIN_Q14.as_ptr(),
                    voiced_frame::TILT_Q14.as_ptr(),
                    voiced_frame::LF_SHP_Q14.as_ptr(),
                    voiced_frame::GAINS_Q16.as_ptr(),
                    voiced_frame::PITCH_LAGS.as_ptr(),
                    voiced_frame::LAMBDA_Q10,
                    voiced_frame::LTP_SCALE_Q14,
                    c_arch,
                );
            }
            *seed = indices.seed;
            *xq = state.xq;
        },
    );
}

pub(crate) fn bench_silk_lpc_analysis_filter(c: &mut Criterion) {
    let c_arch = select_c_arch();
    let signal = Signal::read_speech().resample_to_wideband();
    // The decoder filters the pitch lag and 18 samples, or the whole history of 20 ms at most.
    for (label, len) in [("90", 90), ("320", FRAME_SIZE)] {
        let inputs: Vec<&[i16]> = signal
            .chunks_exact(FRAME_SIZE)
            .take(FRAMES)
            .map(|frame| &frame[..len])
            .collect();
        let coefs = &voiced_frame::PRED_COEF_Q12[..black_box(LPC_ORDER)];
        compare(
            c,
            "silk_lpc_analysis_filter",
            label,
            &inputs,
            vec![0; len],
            |input, out| lpc_analysis_filter(out, input, coefs),
            // SAFETY: `input` and `out` hold the samples counted, more than the filter order, and
            // `coefs` holds a coefficient for each step of that order.
            |input, out| unsafe {
                c::silk_LPC_analysis_filter(
                    out.as_mut_ptr(),
                    input.as_ptr(),
                    coefs.as_ptr(),
                    input.len() as i32,
                    coefs.len() as i32,
                    c_arch,
                );
            },
        );
    }
}

/// Times the resampler from 16 to 48 kHz in the decoder, and from 48 kHz in the encoder.
pub(crate) fn bench_silk_resampler(c: &mut Criterion) {
    let speech = Signal::read_speech();
    let wideband = speech.resample_to_wideband();
    for (label, signal, fs_in, fs_out, user) in [
        (
            "16k_to_48k",
            &wideband,
            16000,
            48000,
            ResamplerUser::Decoder,
        ),
        (
            "48k_to_16k",
            &speech.pcm,
            48000,
            16000,
            ResamplerUser::Encoder,
        ),
        (
            "48k_to_12k",
            &speech.pcm,
            48000,
            12000,
            ResamplerUser::Encoder,
        ),
    ] {
        let frame_size = fs_in as usize / 50;
        let inputs: Vec<&[i16]> = signal.chunks_exact(frame_size).take(FRAMES).collect();
        let mut resampler = ResamplerState::default();
        assert!(resampler.init(fs_in, fs_out, user).is_ok());
        let is_encoder = i32::from(user == ResamplerUser::Encoder);
        // SAFETY: C supports these rates, and returns a new state that is never freed.
        let c_resampler =
            unsafe { c::opurs_hot_resampler_create(fs_in as i32, fs_out as i32, is_encoder) };
        let arch = black_box(select_arch());
        compare(
            c,
            "silk_resampler",
            label,
            &inputs,
            vec![0; fs_out as usize / 50],
            |input, out| {
                resampler.resample(out, input, arch);
            },
            // SAFETY: `c_resampler` is a live state for these rates, `input` holds the samples
            // counted, and `out` has room for as many ms.
            |input, out| unsafe {
                c::silk_resampler(
                    c_resampler,
                    out.as_mut_ptr(),
                    input.as_ptr(),
                    input.len() as i32,
                );
            },
        );
    }
}
