//! CELT functions, and the Opus encoder's input filters and analysis front end.

use std::{hint::black_box, ptr};

use criterion::Criterion;
use libopus_sys as c;
use opurs::{
    PhaseInversion,
    internals::{
        AnalysisInput, CustomMode, DownmixInput, MixedChannels, RangeCoder, Spread,
        float2int16_slice,
        hot_functions::{
            BAND_ENCODE_SCRATCH_LEN, Complex32, Direction, InputClipping, OutputMode, Prefilter,
            PvqSearch, StereoCoding, Tone, WeakTransients, bits2pulses, dc_reject, decode_pulses,
            deemphasis, encode_pulses, hp_cutoff, preemphasis, pulses2bits, quant_all_bands,
            transient_analysis,
        },
        pitch_downsample, select_arch,
    },
    packet::SoftClip,
};
use rand_core::Rng;

use crate::{
    compare::compare,
    signal::{FRAME_SIZE, FRAMES, PREEMPHASIS, Signal},
    test_rng::TestRng,
};

const OVERLAP: usize = 120;
const SHORT_BLOCKS: usize = 8;
/// The samples of history the prefilter searches for a pitch.
const MAX_PERIOD: usize = 1024;

/// The first MDCT bin of each band for 2.5 ms blocks. A 20 ms frame has 8 times as many bins.
const BAND_EDGES: [usize; 22] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];
const BANDS: usize = BAND_EDGES.len() - 1;
const CODED_BINS: usize = 8 * BAND_EDGES[BANDS];

/// The MDCTs of 2.5, 5, 10 and 20 ms frames and of a 20 ms frame with a transient, as a label,
/// the samples per block and the number of interleaved blocks.
const MDCT_SIZES: [(&str, usize, usize); 5] = [
    ("120", 120, 1),
    ("240", 240, 1),
    ("480", 480, 1),
    ("960", 960, 1),
    ("8x120", 120, SHORT_BLOCKS),
];

/// More bytes than the pulse vectors of any case take.
const PULSES_CAPACITY: usize = 256;

/// The band split the encoder most often codes, as sizes and pulse counts.
struct PvqCase {
    label: &'static str,
    signal: fn() -> Signal,
    /// The first MDCT bin coded.
    start: usize,
    sizes: &'static [i32],
    pulses: &'static [i32],
}

const PVQ_CASES: [PvqCase; 2] = [
    // 64 kbps stereo music in CELT mode.
    PvqCase {
        label: "music",
        signal: Signal::read_music,
        start: 0,
        sizes: &[4, 8, 8, 8, 8, 8, 8, 16, 16, 16, 16, 16, 12, 12, 24, 32],
        pulses: &[36, 36, 18, 12, 7, 4, 2, 12, 8, 6, 3, 1, 7, 5, 9, 6],
    },
    // 24 kbps mono speech in hybrid mode, where CELT codes the bands above 8 kHz.
    PvqCase {
        label: "speech",
        signal: Signal::read_speech,
        start: 320,
        sizes: &[16, 16, 24, 24, 32, 32, 32, 48, 48, 48],
        pulses: &[11, 4, 8, 5, 5, 4, 3, 5, 4, 3],
    },
];

impl PvqCase {
    /// Returns the bins of each frame, scaled to unit energy in each vector.
    fn unit_vectors(&self) -> Vec<Vec<f32>> {
        let signal = (self.signal)().preemphasize();
        let bins = self.sizes.iter().sum::<i32>() as usize;
        transform_frames(&signal[0])
            .iter()
            .map(|spectrum| {
                let mut x = spectrum[self.start..self.start + bins].to_vec();
                for x in split(&mut x, self.sizes) {
                    normalize(x);
                }
                x
            })
            .collect()
    }

    /// Returns the pulse vectors the encoder finds for each frame.
    fn pulse_vectors(&self) -> Vec<Vec<i32>> {
        let mut search = PvqSearch::default();
        self.unit_vectors()
            .iter_mut()
            .map(|x| {
                let mut pulses = Vec::new();
                for (x, &k) in split(x, self.sizes).zip(self.pulses) {
                    let mut iy = vec![0; x.len() + 3];
                    search.search(x, &mut iy, k, select_arch());
                    pulses.extend_from_slice(&iy[..x.len()]);
                }
                pulses
            })
            .collect()
    }
}

/// Splits `x` into vectors of the given sizes.
fn split<'a, T>(mut x: &'a mut [T], sizes: &'a [i32]) -> impl Iterator<Item = &'a mut [T]> {
    sizes
        .iter()
        .map(move |&n| x.split_off_mut(..n as usize).expect("x holds every vector"))
}

/// Scales `x` to unit energy, and returns its previous amplitude.
fn normalize(x: &mut [f32]) -> f32 {
    let amplitude = x.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(amplitude > 0.0, "a band of the clip is silent");
    for x in x {
        *x /= amplitude;
    }
    amplitude
}

/// Returns the MDCT of each 20 ms frame of a channel.
fn transform_frames(signal: &[f32]) -> Vec<Vec<f32>> {
    let mode = CustomMode::find(48000, FRAME_SIZE as i32).unwrap();
    windows(signal, FRAME_SIZE + OVERLAP)
        .map(|input| {
            let mut out = vec![0.0; FRAME_SIZE];
            mode.mdct
                .forward(input, &mut out, mode.window, OVERLAP, 0, 1);
            out
        })
        .collect()
}

/// Returns `len` samples from the start of each frame.
fn windows<T>(signal: &[T], len: usize) -> impl Iterator<Item = &[T]> {
    (0..FRAMES).map(move |i| &signal[i * FRAME_SIZE..][..len])
}

/// Creates the C mode with the parameters of the Rust one.
fn create_c_mode() -> *const c::OpusCustomMode {
    // SAFETY: a null error pointer is allowed, and the other arguments are plain integers.
    let mode = unsafe { c::opus_custom_mode_create(48000, FRAME_SIZE as i32, ptr::null_mut()) };
    assert!(!mode.is_null());
    mode
}

/// Returns the C tier of the CPU.
pub(crate) fn select_c_arch() -> i32 {
    // SAFETY: the function takes no arguments and only queries the CPU.
    unsafe { c::opurs_hot_arch() }
}

pub(crate) fn bench_dc_reject(c: &mut Criterion) {
    for signal in [Signal::read_music(), Signal::read_speech()] {
        let pcm = signal.to_float();
        let inputs: Vec<&[f32]> = signal.frames(&pcm);
        let [n, channels] = black_box([FRAME_SIZE as i32, signal.channels as i32]);
        let (mut rust_mem, mut c_mem) = ([0.0; 4], [0.0; 4]);
        compare(
            c,
            "dc_reject",
            signal.label,
            &inputs,
            vec![0.0; FRAME_SIZE * signal.channels],
            |input, out| dc_reject(input, 3, out, &mut rust_mem, channels as usize, 48000),
            // SAFETY: `input` and `out` hold `n` samples of each channel, and `c_mem` holds the 4
            // values of the filter state.
            |input, out| unsafe {
                c::opurs_hot_dc_reject(
                    input.as_ptr(),
                    out.as_mut_ptr(),
                    c_mem.as_mut_ptr(),
                    n,
                    channels,
                );
            },
        );
    }
}

pub(crate) fn bench_hp_cutoff(c: &mut Criterion) {
    let c_arch = select_c_arch();
    for signal in [Signal::read_music(), Signal::read_speech()] {
        let pcm = signal.to_float();
        let inputs: Vec<&[f32]> = signal.frames(&pcm);
        let [n, channels, cutoff_hz] = black_box([FRAME_SIZE as i32, signal.channels as i32, 64]);
        let (mut rust_mem, mut c_mem) = ([0.0; 4], [0.0; 4]);
        compare(
            c,
            "hp_cutoff",
            signal.label,
            &inputs,
            vec![0.0; FRAME_SIZE * signal.channels],
            |input, out| {
                hp_cutoff(
                    input,
                    cutoff_hz,
                    out,
                    &mut rust_mem,
                    channels as usize,
                    48000,
                );
            },
            // SAFETY: `input` and `out` hold `n` samples of each channel, and `c_mem` holds the 4
            // values of the filter state.
            |input, out| unsafe {
                c::opurs_hot_hp_cutoff(
                    input.as_ptr(),
                    cutoff_hz,
                    out.as_mut_ptr(),
                    c_mem.as_mut_ptr(),
                    n,
                    channels,
                    c_arch,
                );
            },
        );
    }
}

pub(crate) fn bench_downmix_and_resample(c: &mut Criterion) {
    for signal in [Signal::read_music(), Signal::read_speech()] {
        let inputs: Vec<&[i16]> = signal.frames(&signal.pcm);
        // The output is at 24 kHz, and its length counts at that rate.
        let [n, channels] = black_box([FRAME_SIZE as i32 / 2, signal.channels as i32]);
        let mut scratch = vec![0.0; FRAME_SIZE];
        let (mut rust_state, mut c_state) = ([0.0; 3], [0.0; 3]);
        compare(
            c,
            "downmix_and_resample",
            signal.label,
            &inputs,
            (vec![0.0; FRAME_SIZE / 2], 0.0),
            |input, (out, energy)| {
                let input = AnalysisInput {
                    samples: DownmixInput::Int(input),
                    channels: channels as usize,
                    mixed: MixedChannels::All,
                };
                *energy = input.downmix_and_resample(out, &mut rust_state, &mut scratch, 0, 48000);
            },
            // SAFETY: `input` holds `2 * n` samples of each channel, `out` holds `n` samples, and
            // `c_state` holds the 3 values of the resampler state.
            |input, (out, energy)| unsafe {
                *energy = c::opurs_hot_downmix_and_resample(
                    input.as_ptr(),
                    out.as_mut_ptr(),
                    c_state.as_mut_ptr(),
                    n,
                    channels,
                );
            },
        );
    }
}

pub(crate) fn bench_celt_preemphasis(c: &mut Criterion) {
    for signal in [Signal::read_music(), Signal::read_speech()] {
        let pcm = signal.to_float();
        let inputs: Vec<&[f32]> = signal.frames(&pcm);
        let [n, channels, upsample] = black_box([FRAME_SIZE, signal.channels, 1]);
        let c_clip = black_box(0);
        let clipping = black_box(InputClipping::Pass);
        let (mut rust_mem, mut c_mem) = (0.0, 0.0);
        compare(
            c,
            "celt_preemphasis",
            signal.label,
            &inputs,
            vec![0.0; FRAME_SIZE],
            |input, out| {
                let coef = black_box(&PREEMPHASIS);
                preemphasis(
                    input,
                    out,
                    channels,
                    upsample,
                    coef,
                    &mut rust_mem,
                    clipping,
                );
            },
            // SAFETY: `input` holds `n` samples of each of `channels` channels and the function
            // reads the first channel, `out` holds `n` samples, and the filter has 4 coefficients.
            |input, out| unsafe {
                c::celt_preemphasis(
                    input.as_ptr(),
                    out.as_mut_ptr(),
                    n as i32,
                    channels as i32,
                    upsample as i32,
                    PREEMPHASIS.as_ptr(),
                    &raw mut c_mem,
                    c_clip,
                );
            },
        );
    }
}

pub(crate) fn bench_transient_analysis(c: &mut Criterion) {
    for signal in [Signal::read_music(), Signal::read_speech()] {
        let inputs = interleave_windows(&signal.preemphasize());
        let [n, channels] = black_box([FRAME_SIZE + OVERLAP, signal.channels]);
        let mut scratch = [0.0; FRAME_SIZE + OVERLAP];
        compare(
            c,
            "transient_analysis",
            signal.label,
            &inputs,
            (0, 0.0, 0),
            |input, (is_transient, tf_estimate, tf_chan)| {
                let analysis = transient_analysis(
                    input,
                    n,
                    channels,
                    WeakTransients::ShortBlocks,
                    Tone {
                        freq: -1.0,
                        toneishness: 0.0,
                    },
                    &mut scratch,
                );
                *is_transient = i32::from(analysis.is_transient);
                *tf_estimate = analysis.tf_estimate;
                *tf_chan = analysis.tf_chan as i32;
            },
            // SAFETY: `input` holds `n` samples of each channel, one channel after the other, and
            // both outputs are single values.
            |input, (is_transient, tf_estimate, tf_chan)| unsafe {
                *is_transient = c::opurs_hot_transient_analysis(
                    input.as_ptr(),
                    n as i32,
                    channels as i32,
                    tf_estimate,
                    tf_chan,
                );
            },
        );
    }
}

/// Returns each frame and the overlap after it, one channel after the other.
fn interleave_windows(signal: &[Vec<f32>]) -> Vec<Vec<f32>> {
    (0..FRAMES)
        .map(|i| {
            signal
                .iter()
                .flat_map(|channel| &channel[i * FRAME_SIZE..][..FRAME_SIZE + OVERLAP])
                .copied()
                .collect()
        })
        .collect()
}

pub(crate) fn bench_pitch_downsample(c: &mut Criterion) {
    let (arch, c_arch) = (select_arch(), select_c_arch());
    let len = black_box((MAX_PERIOD + FRAME_SIZE) / 2);
    let factor = black_box(2);
    for signal in [Signal::read_music(), Signal::read_speech()] {
        let channels = signal.preemphasize();
        let inputs: Vec<Vec<&[f32]>> = (0..FRAMES)
            .map(|i| {
                channels
                    .iter()
                    .map(|channel| &channel[i * FRAME_SIZE..][..2 * len])
                    .collect()
            })
            .collect();
        compare(
            c,
            "pitch_downsample",
            signal.label,
            &inputs,
            vec![0.0; len],
            |input, out| pitch_downsample(input, out, len, factor, arch),
            |input, out| {
                let mut x = [ptr::null_mut(); 2];
                for (x, input) in x.iter_mut().zip(input) {
                    *x = input.as_ptr().cast_mut();
                }
                // SAFETY: the first `input.len()` pointers of `x` are to `factor * len` samples
                // each, and are only read through. `out` holds `len` samples.
                unsafe {
                    c::pitch_downsample(
                        x.as_mut_ptr(),
                        out.as_mut_ptr(),
                        len as i32,
                        input.len() as i32,
                        factor as i32,
                        c_arch,
                    );
                }
            },
        );
    }
}

pub(crate) fn bench_run_prefilter(c: &mut Criterion) {
    for signal in [Signal::read_music(), Signal::read_speech()] {
        let inputs = interleave_windows(&signal.preemphasize());
        let n = black_box(FRAME_SIZE);
        let mut prefilter = Prefilter::new(signal.channels).unwrap();
        let channels = signal.channels as i32;
        // SAFETY: the function only computes a size from the channel count.
        let size = unsafe { c::celt_encoder_get_size(channels) } as usize;
        let mut state = vec![0u64; size.div_ceil(8)];
        let encoder: *mut c::OpusCustomEncoder = state.as_mut_ptr().cast();
        // SAFETY: `state` is aligned to 8 bytes, holds the size C asks for, and outlives every use of
        // `encoder` below.
        let error = unsafe { c::celt_encoder_init(encoder, 48000, channels, select_c_arch()) };
        assert_eq!(error, 0);
        compare(
            c,
            "run_prefilter",
            signal.label,
            &inputs,
            (inputs[0].clone(), 0, 0.0),
            |input, (frame, pitch, gain)| {
                frame.copy_from_slice(input);
                let filtered = prefilter.run(frame, n);
                (*pitch, *gain) = (filtered.0 as i32, filtered.1);
            },
            |input, (frame, pitch, gain)| {
                frame.copy_from_slice(input);
                // SAFETY: `encoder` is a live encoder of `channels` channels, and `frame` holds
                // the overlap and `n` samples of each of them.
                unsafe {
                    let n = n as i32;
                    c::opurs_hot_run_prefilter(encoder, frame.as_mut_ptr(), n, pitch, gain);
                }
            },
        );
    }
}

pub(crate) fn bench_opus_fft(c: &mut Criterion) {
    let signal = &Signal::read_music().preemphasize()[0];
    let mode = CustomMode::find(48000, FRAME_SIZE as i32).unwrap();
    let (c_mode, c_arch) = (create_c_mode(), select_c_arch());
    for (shift, state) in mode.mdct.kfft.iter().enumerate().rev() {
        let points = state.nfft;
        let inputs: Vec<Vec<Complex32>> = windows(signal, 2 * points)
            .map(|x| {
                x.chunks_exact(2)
                    .map(|x| Complex32::new(x[0], x[1]))
                    .collect()
            })
            .collect();
        compare(
            c,
            "opus_fft",
            &points.to_string(),
            &inputs,
            vec![Complex32::new(0.0, 0.0); points],
            |input, out| black_box(state).transform(input, out),
            // SAFETY: the mode is live, and its FFT for `shift` has `points` points. `input` and
            // `out` hold as many `repr(C)` pairs of a real and an imaginary `f32`.
            |input, out| unsafe {
                c::opurs_hot_opus_fft(
                    c_mode,
                    shift as i32,
                    input.as_ptr().cast(),
                    out.as_mut_ptr().cast(),
                    c_arch,
                );
            },
        );
    }
}

pub(crate) fn bench_mdct_forward(c: &mut Criterion) {
    let signal = &Signal::read_music().preemphasize()[0];
    let mode = CustomMode::find(48000, FRAME_SIZE as i32).unwrap();
    let (c_mode, c_arch) = (create_c_mode(), select_c_arch());
    for (label, n, blocks) in MDCT_SIZES {
        let inputs: Vec<&[f32]> = windows(signal, blocks * n + OVERLAP).collect();
        let shift = black_box((FRAME_SIZE / n).ilog2() as usize);
        let stride = black_box(blocks);
        compare(
            c,
            "mdct_forward",
            label,
            &inputs,
            vec![0.0; blocks * n + blocks - 1],
            |input, out| {
                for b in 0..blocks {
                    let (input, out) = (&input[b * n..], &mut out[b..]);
                    mode.mdct
                        .forward(input, out, mode.window, OVERLAP, shift, stride);
                }
            },
            |input, out| {
                for b in 0..blocks {
                    // SAFETY: `input` holds the `n` samples and the overlap of block `b`, and is
                    // only read. `out` holds `n` bins `blocks` apart from `b`.
                    unsafe {
                        c::opurs_hot_mdct_forward(
                            c_mode,
                            shift as i32,
                            stride as i32,
                            input[b * n..].as_ptr().cast_mut(),
                            out[b..].as_mut_ptr(),
                            c_arch,
                        );
                    }
                }
            },
        );
    }
}

pub(crate) fn bench_mdct_backward(c: &mut Criterion) {
    let signal = &Signal::read_music().preemphasize()[0];
    let mode = CustomMode::find(48000, FRAME_SIZE as i32).unwrap();
    let (c_mode, arch, c_arch) = (create_c_mode(), select_arch(), select_c_arch());
    for (label, n, blocks) in MDCT_SIZES {
        let shift = black_box((FRAME_SIZE / n).ilog2() as usize);
        let stride = black_box(blocks);
        let inputs: Vec<Vec<f32>> = windows(signal, blocks * n + OVERLAP)
            .map(|input| {
                let mut bins = vec![0.0; blocks * n + blocks - 1];
                for b in 0..blocks {
                    let (input, bins) = (&input[b * n..], &mut bins[b..]);
                    mode.mdct
                        .forward(input, bins, mode.window, OVERLAP, shift, stride);
                }
                bins
            })
            .collect();
        compare(
            c,
            "mdct_backward",
            label,
            &inputs,
            vec![0.0; blocks * n + OVERLAP],
            |input, out| {
                // Each frame overlaps the end of the last one.
                out.copy_within(blocks * n.., 0);
                for b in 0..blocks {
                    let input = &input[b..][..blocks * n];
                    let out = &mut out[b * n..][..n + OVERLAP];
                    mode.mdct
                        .backward(input, out, mode.window, OVERLAP, shift, stride, arch);
                }
            },
            |input, out| {
                out.copy_within(blocks * n.., 0);
                for b in 0..blocks {
                    // SAFETY: `input` holds `n` bins `blocks` apart from `b`, and is only read.
                    // `out` holds the `n` samples and the overlap of block `b`.
                    unsafe {
                        c::opurs_hot_mdct_backward(
                            c_mode,
                            shift as i32,
                            stride as i32,
                            input[b..].as_ptr().cast_mut(),
                            out[b * n..].as_mut_ptr(),
                            c_arch,
                        );
                    }
                }
            },
        );
    }
}

pub(crate) fn bench_op_pvq_search(c: &mut Criterion) {
    let (arch, c_arch) = (select_arch(), select_c_arch());
    for case in PVQ_CASES {
        let inputs = case.unit_vectors();
        let mut search = PvqSearch::default();
        let (mut rust_x, mut c_x) = (inputs[0].clone(), inputs[0].clone());
        // The search writes up to 3 values past each vector.
        let pulses = vec![0; inputs[0].len() + 3];
        compare(
            c,
            "op_pvq_search",
            case.label,
            &inputs,
            (pulses, 0.0),
            |input, (iy, energy)| {
                // The scalar search changes its input.
                let x = &mut rust_x;
                x.copy_from_slice(input);
                *energy = 0.0;
                let mut start = 0;
                for (&n, &k) in case.sizes.iter().zip(case.pulses) {
                    *energy +=
                        search.search(&mut x[start..start + n as usize], &mut iy[start..], k, arch);
                    start += n as usize;
                }
            },
            |input, (iy, energy)| {
                let x = &mut c_x;
                x.copy_from_slice(input);
                *energy = 0.0;
                let mut start = 0;
                for (&n, &k) in case.sizes.iter().zip(case.pulses) {
                    // SAFETY: `x` holds `n` values from `start`, and `iy` holds the 3 more that
                    // the function can write.
                    *energy += unsafe {
                        c::opurs_hot_pvq_search(
                            x[start..].as_mut_ptr(),
                            iy[start..].as_mut_ptr(),
                            k,
                            n,
                            c_arch,
                        )
                    };
                    start += n as usize;
                }
            },
        );
    }
}

pub(crate) fn bench_encode_pulses(c: &mut Criterion) {
    for case in PVQ_CASES {
        compare(
            c,
            "encode_pulses",
            case.label,
            &case.pulse_vectors(),
            ([0; PULSES_CAPACITY], 0),
            |pulses, (packet, range)| {
                let mut enc = RangeCoder::new_encoder(packet);
                let mut start = 0;
                for (&n, &k) in case.sizes.iter().zip(case.pulses) {
                    encode_pulses(&pulses[start..][..n as usize], k, &mut enc);
                    start += n as usize;
                }
                enc.finish();
                *range = enc.rng();
            },
            // SAFETY: `pulses` holds a vector of each size in `case.sizes`, `case.pulses` holds
            // the pulse count of each, and `packet` is writable for its length.
            |pulses, (packet, range)| unsafe {
                *range = c::opurs_hot_encode_pulses(
                    pulses.as_ptr(),
                    case.sizes.as_ptr(),
                    case.pulses.as_ptr(),
                    case.sizes.len() as i32,
                    packet.as_mut_ptr(),
                    packet.len() as i32,
                );
            },
        );
    }
}

pub(crate) fn bench_decode_pulses(c: &mut Criterion) {
    for case in PVQ_CASES {
        let vectors = case.pulse_vectors();
        let inputs: Vec<[u8; PULSES_CAPACITY]> = vectors
            .iter()
            .map(|pulses| {
                let mut packet = [0; PULSES_CAPACITY];
                let mut enc = RangeCoder::new_encoder(&mut packet);
                let mut start = 0;
                for (&n, &k) in case.sizes.iter().zip(case.pulses) {
                    encode_pulses(&pulses[start..][..n as usize], k, &mut enc);
                    start += n as usize;
                }
                enc.finish();
                assert!(!enc.error());
                packet
            })
            .collect();
        compare(
            c,
            "decode_pulses",
            case.label,
            &inputs,
            (vectors[0].clone(), 0.0),
            |packet, (pulses, energy)| {
                let packet = *packet;
                let mut dec = RangeCoder::new_decoder(&packet);
                *energy = 0.0;
                for (pulses, &k) in split(pulses, case.sizes).zip(case.pulses) {
                    *energy += decode_pulses(pulses, k, &mut dec);
                }
            },
            |packet, (pulses, energy)| {
                let mut packet = *packet;
                // SAFETY: `pulses` holds a vector of each size in `case.sizes`, `case.pulses`
                // holds the pulse count of each, and `packet` is readable for its length.
                *energy = unsafe {
                    c::opurs_hot_decode_pulses(
                        pulses.as_mut_ptr(),
                        case.sizes.as_ptr(),
                        case.pulses.as_ptr(),
                        case.sizes.len() as i32,
                        packet.as_mut_ptr(),
                        packet.len() as i32,
                    )
                }
            },
        );
    }
}

pub(crate) fn bench_bits2pulses(c: &mut Criterion) {
    const BUDGETS: usize = 8;

    let mode = CustomMode::find(48000, FRAME_SIZE as i32).unwrap();
    let c_mode = create_c_mode();
    // Budgets are in eighths of a bit, and a band with more than about 32 bits is split.
    let mut rng = TestRng::from_iseed(42);
    let inputs: Vec<Vec<i32>> = (0..FRAMES)
        .map(|_| {
            (0..BANDS * BUDGETS)
                .map(|_| 1 + (rng.next_u32() % 270) as i32)
                .collect()
        })
        .collect();
    let lm = black_box(1);
    compare(
        c,
        "bits2pulses",
        "all_bands",
        &inputs,
        0,
        |input, sum| {
            *sum = 0;
            for (band, budgets) in input.chunks_exact(BUDGETS).enumerate() {
                for &bits in budgets {
                    let q = bits2pulses(mode, band, lm, bits);
                    *sum += pulses2bits(mode, band, lm, q);
                }
            }
        },
        // SAFETY: the mode is live, and `input` holds `BUDGETS` values for each of its `BANDS`
        // bands.
        |input, sum| unsafe {
            *sum = c::opurs_hot_bits2pulses(c_mode, lm, input.as_ptr(), BUDGETS as i32);
        },
    );
}

pub(crate) fn bench_quant_all_bands(c: &mut Criterion) {
    // The bit allocation of one frame of the clip at 64 kbps, in eighths of a bit.
    const ALLOCATION: [i32; BANDS] = [
        421, 671, 569, 327, 289, 271, 253, 235, 459, 423, 387, 351, 662, 574, 502, 661, 553, 605,
        643, 614, 0,
    ];
    const PACKET_LEN: usize = 175;
    const INTENSITY: usize = 14;
    const CODED_BANDS: usize = 20;

    let mode = CustomMode::find(48000, FRAME_SIZE as i32).unwrap();
    let (c_mode, arch, c_arch) = (create_c_mode(), select_arch(), select_c_arch());

    let mut scratch = vec![0.0; BAND_ENCODE_SCRATCH_LEN];
    let mut run = |direction: Direction,
                   [x, y]: &mut [Vec<f32>; 2],
                   masks: &mut [u8; 2 * BANDS],
                   band_e: &[f32],
                   packet: &mut [u8; PACKET_LEN]| {
        let encode = direction == Direction::Encode;
        let complexity = if encode { 10 } else { 0 };
        let mut ec = if encode {
            RangeCoder::new_encoder(packet)
        } else {
            RangeCoder::new_decoder(packet)
        };
        let mut seed = 0;
        #[cfg(feature = "qext")]
        let zeros = [0; 2 * BANDS];
        quant_all_bands(
            direction,
            mode,
            0,
            BANDS,
            x,
            Some(y),
            masks,
            band_e,
            &mut { ALLOCATION },
            1,
            Spread::Normal,
            StereoCoding::Joint,
            INTENSITY,
            &mut [0; BANDS],
            (PACKET_LEN * 64) as i32,
            0,
            &mut ec,
            3,
            CODED_BANDS,
            &mut seed,
            complexity,
            arch,
            PhaseInversion::Enabled,
            &mut scratch,
            #[cfg(feature = "qext")]
            &mut RangeCoder::new_decoder(&[]),
            #[cfg(feature = "qext")]
            &zeros,
            #[cfg(feature = "qext")]
            0,
            #[cfg(feature = "qext")]
            Some(&zeros),
        );
        if encode {
            ec.finish();
            assert!(!ec.error());
        }
        seed ^ ec.rng()
    };

    let signal = Signal::read_music().preemphasize();
    let inputs: Vec<[u8; PACKET_LEN]> = transform_frames(&signal[0])
        .into_iter()
        .zip(transform_frames(&signal[1]))
        .map(|(x, y)| {
            let mut spectrum = [x, y];
            let mut band_e = Vec::new();
            for spectrum in &mut spectrum {
                for edges in BAND_EDGES.windows(2) {
                    band_e.push(normalize(&mut spectrum[8 * edges[0]..8 * edges[1]]));
                }
            }
            let mut packet = [0; PACKET_LEN];
            run(
                Direction::Encode,
                &mut spectrum,
                &mut [0; 2 * BANDS],
                &band_e,
                &mut packet,
            );
            packet
        })
        .collect();

    let spectrum = [vec![0.0; CODED_BINS], vec![0.0; CODED_BINS]];
    compare(
        c,
        "quant_all_bands",
        "decode_stereo",
        &inputs,
        (spectrum, [0; 2 * BANDS], 0),
        |packet, (spectrum, masks, range)| {
            *range = run(Direction::Decode, spectrum, masks, &[], &mut { *packet });
        },
        |packet, (spectrum, masks, range)| {
            let mut packet = *packet;
            let [x, y] = spectrum;
            // SAFETY: the mode is live, `x` and `y` hold the bins of its bands for a 20 ms frame,
            // `masks` holds a value for each band and channel, the allocation and the zeros after
            // it hold a value for each band, and `packet` is readable for its length.
            *range = unsafe {
                c::opurs_hot_quant_all_bands(
                    c_mode,
                    x.as_mut_ptr(),
                    y.as_mut_ptr(),
                    masks.as_mut_ptr(),
                    { ALLOCATION }.as_mut_ptr(),
                    INTENSITY as i32,
                    [0; BANDS].as_mut_ptr(),
                    CODED_BANDS as i32,
                    packet.as_mut_ptr(),
                    PACKET_LEN as i32,
                    c_arch,
                )
            }
        },
    );
}

pub(crate) fn bench_deemphasis(c: &mut Criterion) {
    let (arch, c_arch) = (select_arch(), select_c_arch());
    let mut signals = vec![Signal::read_speech()];
    // C's NEON version for stereo returns other output than the scalar loop of opurs.
    if cfg!(not(target_arch = "aarch64")) {
        signals.push(Signal::read_music());
    }
    for signal in signals {
        let inputs: Vec<Vec<f32>> = interleave_windows(&signal.preemphasize());
        let stride = FRAME_SIZE + OVERLAP;
        let [n, channels] = black_box([FRAME_SIZE, signal.channels]);
        let (downsample, output_mode) = black_box((1, OutputMode::Overwrite));
        let (mut rust_mem, mut c_mem) = ([0.0; 2], [0.0; 2]);
        let mut scratch = [0.0; FRAME_SIZE];
        compare(
            c,
            "deemphasis",
            signal.label,
            &inputs,
            vec![0.0; FRAME_SIZE * signal.channels],
            |input, out| {
                deemphasis(
                    input,
                    stride,
                    out,
                    channels,
                    downsample,
                    black_box(&PREEMPHASIS),
                    &mut rust_mem,
                    output_mode,
                    &mut scratch,
                    arch,
                );
            },
            // SAFETY: each channel of `input` holds at least `n` samples and is only read, and the
            // second is passed only when it exists. `out` holds `n` samples of each channel, and
            // `c_mem` holds a value for each.
            |input, out| unsafe {
                let second = input.get(stride..).map_or(ptr::null(), <[f32]>::as_ptr);
                c::opurs_hot_deemphasis(
                    input.as_ptr().cast_mut(),
                    second.cast_mut(),
                    out.as_mut_ptr(),
                    n as i32,
                    channels as i32,
                    PREEMPHASIS.as_ptr(),
                    c_mem.as_mut_ptr(),
                    c_arch,
                );
            },
        );
    }
}

pub(crate) fn bench_soft_clip(c: &mut Criterion) {
    let c_arch = select_c_arch();
    let signal = Signal::read_music();
    for (label, gain) in [("stereo", 1.0), ("stereo_clipping", 5.0)] {
        let pcm: Vec<f32> = signal.to_float().iter().map(|x| gain * x).collect();
        let inputs: Vec<&[f32]> = signal.frames(&pcm);
        let mut soft_clip = SoftClip::new(2);
        let mut c_mem = [0.0; 2];
        compare(
            c,
            "soft_clip",
            label,
            &inputs,
            inputs[0].to_vec(),
            |input, pcm| {
                pcm.copy_from_slice(input);
                soft_clip.apply(pcm);
            },
            |input, pcm| {
                pcm.copy_from_slice(input);
                // SAFETY: `pcm` holds `FRAME_SIZE` samples of each of the 2 channels, and `c_mem`
                // holds a value for each channel.
                unsafe {
                    c::opus_pcm_soft_clip_impl(
                        pcm.as_mut_ptr(),
                        FRAME_SIZE as i32,
                        2,
                        c_mem.as_mut_ptr(),
                        c_arch,
                    );
                }
            },
        );
    }
}

pub(crate) fn bench_float2int16(c: &mut Criterion) {
    let (arch, c_arch) = (select_arch(), select_c_arch());
    for signal in [Signal::read_music(), Signal::read_speech()] {
        // The decoder's samples are not whole numbers of 16-bit steps.
        let pcm: Vec<f32> = signal.to_float().iter().map(|x| 0.793 * x).collect();
        let inputs: Vec<&[f32]> = signal.frames(&pcm);
        compare(
            c,
            "celt_float2int16",
            signal.label,
            &inputs,
            vec![0; inputs[0].len()],
            |input, out| float2int16_slice(input, out, input.len(), arch),
            // SAFETY: `input` holds the samples counted, and `out` has room for as many.
            |input, out| unsafe {
                c::opurs_hot_float2int16(
                    input.as_ptr(),
                    out.as_mut_ptr(),
                    input.len() as i32,
                    c_arch,
                );
            },
        );
    }
}
