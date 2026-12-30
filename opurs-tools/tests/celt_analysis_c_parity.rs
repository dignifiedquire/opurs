#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::ptr;

use libopus_sys as c;
use opurs::{
    Application, SampleRate,
    internals::{
        CustomMode,
        encoder_state::surround_state,
        hot_functions::{
            InputClipping, TONE_PADDING, WeakTransients, preemphasis, surround_analysis,
            tone_detect, transient_analysis,
        },
        select_arch,
    },
    multistream::{Encoder, MappingFamily},
};
use opurs_tools::parity;
use proptest::{prelude::*, test_runner::TestCaseError};
use test_common::{
    TestRng,
    fields::Fields,
    sound::{Sound, SoundRenderer, sound},
};

#[cfg(not(feature = "qext"))]
const SAMPLE_RATES: &[usize] = &[8000, 12000, 16000, 24000, 48000];
#[cfg(feature = "qext")]
const SAMPLE_RATES: &[usize] = &[8000, 12000, 16000, 24000, 48000, 96000];

/// The sample rates of the modes of the Opus encoder.
#[cfg(not(feature = "qext"))]
const MODE_RATES: &[usize] = &[48000];
#[cfg(feature = "qext")]
const MODE_RATES: &[usize] = &[48000, 96000];

/// Frames with the same audio.
#[derive(Clone, Debug)]
struct Segment {
    /// The sum of two sounds for each channel.
    sounds: Vec<[Sound; 2]>,
    /// The frame, in units of 2.5 ms.
    frame_units: usize,
    frames: usize,
}

/// Generates the audio of a channel, a third of it tones in noise.
fn channel_sounds() -> impl Strategy<Value = [Sound; 2]> {
    prop_oneof![
        2 => sound().prop_map(|sound| [sound, Sound::Silence]),
        1 => (4.0..14.0f32, 0.0..15.0f32, -15.0..0.0f32).prop_map(|(octave, level, noise)| {
            [
                Sound::Tone { hz: octave.exp2(), amplitude: level.exp2() },
                Sound::Noise { amplitude: (level + noise).exp2() },
            ]
        }),
    ]
}

fn segments(channels: usize, frame_units: &'static [usize]) -> impl Strategy<Value = Vec<Segment>> {
    let segment = (
        prop::collection::vec(channel_sounds(), channels),
        prop::sample::select(frame_units),
        1..4usize,
    )
        .prop_map(|(sounds, frame_units, frames)| Segment {
            sounds,
            frame_units,
            frames,
        });
    prop::collection::vec(segment, 1..8)
}

/// Renders the sum of two sounds for each channel.
struct Renderers(Vec<[SoundRenderer; 2]>);

impl Renderers {
    fn new(channels: usize, rate: usize) -> Self {
        let pair = || [SoundRenderer::new(rate), SoundRenderer::new(rate)];
        Self((0..channels).map(|_| pair()).collect())
    }

    /// Returns the next sample of channel `c`, on the scale of `i16`.
    fn render(&mut self, sounds: &[[Sound; 2]], c: usize) -> f32 {
        let [first, second] = &mut self.0[c];
        first.render(sounds[c][0]) + second.render(sounds[c][1])
    }
}

/// Compares the tone and the transient that both sides find in `n` samples of each channel.
///
/// `input` holds one channel after the other.
fn compare_tone_and_transient(
    input: &[f32],
    channels: usize,
    n: usize,
    rate: usize,
    weak_transients: WeakTransients,
) -> Result<(), TestCaseError> {
    assert_eq!(input.len(), channels * n);
    let mut scratch = vec![f32::NAN; n + TONE_PADDING];

    let tone = tone_detect(input, channels, n, rate as i32, &mut scratch);
    let mut c_toneishness = 0.0;
    // SAFETY: `input` holds `n` samples for each of the 1 or 2 channels, and the output is a
    // single value.
    let c_freq = unsafe {
        c::opurs_hot_tone_detect(
            input.as_ptr(),
            channels as i32,
            n as i32,
            &raw mut c_toneishness,
            rate as i32,
        )
    };
    let (mut fields, mut c_fields) = (Fields::default(), Fields::default());
    fields.push_floats("tone_freq", &[tone.freq]);
    fields.push_floats("toneishness", &[tone.toneishness]);
    c_fields.push_floats("tone_freq", &[c_freq]);
    c_fields.push_floats("toneishness", &[c_toneishness]);

    let transient = transient_analysis(input, n, channels, weak_transients, tone, &mut scratch);
    let (mut c_tf_estimate, mut c_tf_chan, mut c_is_weak) = (0.0, 0, 0);
    // SAFETY: `input` holds `n` samples for each of the 1 or 2 channels, and the outputs are
    // single values.
    let c_is_transient = unsafe {
        c::opurs_hot_transient_analysis(
            input.as_ptr(),
            n as i32,
            channels as i32,
            &raw mut c_tf_estimate,
            &raw mut c_tf_chan,
            i32::from(weak_transients == WeakTransients::LongBlock),
            &raw mut c_is_weak,
            c_freq,
            c_toneishness,
        )
    };
    fields.push_floats("tf_estimate", &[transient.tf_estimate]);
    fields.push_ints(
        "transient",
        &[
            i32::from(transient.is_transient),
            i32::from(transient.is_weak),
            transient.tf_chan as i32,
        ],
    );
    c_fields.push_floats("tf_estimate", &[c_tf_estimate]);
    c_fields.push_ints("transient", &[c_is_transient, c_is_weak, c_tf_chan]);
    match fields.find_difference(&c_fields) {
        Some(difference) => Err(TestCaseError::fail(difference)),
        None => Ok(()),
    }
}

/// The surround analysis of opurs and of C, with states of their own.
struct SurroundPair {
    rust: Encoder,
    mode: &'static CustomMode,
    c_mode: *const c::OpusCustomMode,
    c_window_mem: Vec<f32>,
    c_preemph_mem: Vec<f32>,
    rate: usize,
}

impl SurroundPair {
    fn new(rate: usize, channels: u8) -> Self {
        let rust = Encoder::surround(
            SampleRate::try_from(rate as i32).expect("valid rate"),
            channels,
            MappingFamily::Vorbis,
            Application::Audio,
        )
        .expect("a surround layout");
        let mode_rate = rate.max(48000) as i32;
        // SAFETY: C takes a null pointer in place of the error code, and returns its static mode.
        let c_mode =
            unsafe { c::opus_custom_mode_create(mode_rate, mode_rate / 50, ptr::null_mut()) };
        assert!(!c_mode.is_null());
        let (window_mem, preemph_mem) = surround_state(&rust);
        Self {
            c_window_mem: vec![0.0; window_mem.len()],
            c_preemph_mem: vec![0.0; preemph_mem.len()],
            rust,
            mode: CustomMode::find(mode_rate, mode_rate / 50).expect("the mode of the encoder"),
            c_mode,
            rate,
        }
    }

    /// Analyzes the interleaved `pcm` with both, and returns the first difference.
    fn run(&mut self, pcm: &[f32]) -> Option<String> {
        let channels = self.c_preemph_mem.len();
        let frame_size = pcm.len() / channels;
        let mut bands = vec![f32::NAN; 21 * channels];
        surround_analysis(&mut self.rust, self.mode, pcm, frame_size, &mut bands)
            .expect("enough samples");
        let mut c_bands = vec![f32::NAN; 21 * channels];
        // SAFETY: `c_mode` is a static mode of C, `pcm` holds `frame_size` samples of each
        // channel, and `c_bands` 21 bands of each. The memories have the lengths of those of opurs,
        // which are a value and the longest overlap for each channel.
        unsafe {
            c::opurs_hot_surround_analysis(
                self.c_mode,
                pcm.as_ptr(),
                c_bands.as_mut_ptr(),
                self.c_window_mem.as_mut_ptr(),
                self.c_preemph_mem.as_mut_ptr(),
                frame_size as i32,
                channels as i32,
                self.rate as i32,
                select_arch().level(),
            );
        }
        let (window_mem, preemph_mem) = surround_state(&self.rust);
        let (mut fields, mut c_fields) = (Fields::default(), Fields::default());
        fields.push_floats("window_mem", window_mem);
        fields.push_floats("preemph_mem", preemph_mem);
        fields.push_floats("band_log_e", &bands);
        c_fields.push_floats("window_mem", &self.c_window_mem);
        c_fields.push_floats("preemph_mem", &self.c_preemph_mem);
        c_fields.push_floats("band_log_e", &c_bands);
        fields.find_difference(&c_fields)
    }
}

#[test]
fn preemphasis_matches_c_for_every_length() {
    const COEF: [f32; 4] = [0.850_006_1, 0.0, 1.0, 1.0];
    let mut rng = TestRng::from_iseed(0x9e37_79b9);
    for channels in [1, 2] {
        for len in (0..=70).chain([120, 240, 480, 960]) {
            for c in 0..channels {
                let (mut rust_mem, mut c_mem) = (0.0f32, 0.0f32);
                for frame in 0..3 {
                    let pcm: Vec<f32> = (0..channels * len).map(|_| rng.next_f32() - 0.5).collect();
                    let pcm = pcm.get(c..).unwrap_or_default();
                    let (mut rust, mut c_out) = (vec![7.0f32; len], vec![7.0f32; len]);
                    let clipping = InputClipping::Pass;
                    preemphasis(pcm, &mut rust, channels, 1, &COEF, &mut rust_mem, clipping);
                    // SAFETY: `pcm` starts at channel `c` and holds `len` samples of it, each
                    // `channels` values after the one before. `c_out` holds `len` values, the
                    // filter has 4 coefficients, and `c_mem` is a live `f32`.
                    unsafe {
                        c::celt_preemphasis(
                            pcm.as_ptr(),
                            c_out.as_mut_ptr(),
                            len as i32,
                            channels as i32,
                            1,
                            COEF.as_ptr(),
                            &raw mut c_mem,
                            0,
                        );
                    }
                    let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    let case = format!("{channels} channels, channel {c}, frame {frame} of {len}");
                    assert_eq!(bits(&rust), bits(&c_out), "{case}");
                    assert_eq!(rust_mem.to_bits(), c_mem.to_bits(), "{case}");
                }
            }
        }
    }
}

proptest! {
    #[test]
    fn tone_and_transient_analysis_match_c(
        rate in prop::sample::select(MODE_RATES),
        segments in (1..=2usize).prop_flat_map(|channels| segments(channels, &[1, 2, 4, 8])),
        weak_transients in prop::sample::select(
            &[WeakTransients::ShortBlocks, WeakTransients::LongBlock],
        ),
    ) {
        let channels = segments[0].sounds.len();
        // The analysis of a frame starts with the overlap, the last 2.5 ms before it.
        let overlap = rate / 400;
        let mut renderers = Renderers::new(channels, rate);
        let mut windows = vec![vec![0.0; overlap]; channels];
        for segment in &segments {
            for _ in 0..segment.frames {
                for (c, window) in windows.iter_mut().enumerate() {
                    window.drain(..window.len() - overlap);
                    window.extend(
                        (0..segment.frame_units * overlap)
                            .map(|_| renderers.render(&segment.sounds, c)),
                    );
                }
                compare_tone_and_transient(
                    &windows.concat(),
                    channels,
                    windows[0].len(),
                    rate,
                    weak_transients,
                )?;
            }
        }
    }

    #[test]
    fn surround_analysis_matches_c(
        rate in prop::sample::select(SAMPLE_RATES),
        segments in (3..=8usize)
            .prop_flat_map(|channels| segments(channels, &[1, 2, 4, 8, 16, 24, 32, 40, 48])),
        level in prop::sample::select(parity::arch_levels()),
    ) {
        parity::set_arch_cap(level);
        let channels = segments[0].sounds.len();
        let mut renderers = Renderers::new(channels, rate);
        let mut pair = SurroundPair::new(rate, channels as u8);
        for segment in &segments {
            for _ in 0..segment.frames {
                let pcm: Vec<f32> = (0..segment.frame_units * rate / 400 * channels)
                    .map(|i| renderers.render(&segment.sounds, i % channels) / 32768.0)
                    .collect();
                if let Some(difference) = pair.run(&pcm) {
                    return Err(TestCaseError::fail(difference));
                }
            }
        }
    }
}
