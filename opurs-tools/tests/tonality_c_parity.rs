#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{ffi::c_void, mem, ptr};

use libopus_sys as _;
use opurs::internals::{
    AnalysisInput, CustomMode, DownmixInput, MixedChannels, detect_arch,
    frame_analysis::TonalityAnalysisState, select_arch,
};
use opurs_tools::parity;
use proptest::{prelude::*, test_runner::TestCaseError};
use test_common::{
    analysis::{CInfo, CState, push_c_info, push_info, read_c_state, read_state},
    fields::Fields,
    sound::{Sound, SoundRenderer, sound},
};

/// The logarithms that opurs and C round differently on 32-bit x86, as the bits of opurs and of C.
///
/// `log` returns 80 bits there. Optimized Rust code rounds them to `f32` at once, and the C reference
/// rounds them to `f64` first. With glibc, the results differ for five of all `f32` arguments.
const TWICE_ROUNDED_LOGS: [(u32, u32); 5] = [
    (0xc08e_158f, 0xc08e_1590),
    (0x400f_e5e7, 0x400f_e5e8),
    (0x418f_034b, 0x418f_034a),
    (0x4254_d1f9, 0x4254_d1f8),
    (0x4284_5a89, 0x4284_5a88),
];

type CDownmix = unsafe extern "C" fn(
    x: *const c_void,
    y: *mut f32,
    subframe: i32,
    offset: i32,
    c1: i32,
    c2: i32,
    c: i32,
);

unsafe extern "C" {
    fn opurs_analysis_state_size() -> usize;
    fn opurs_analysis_info_size() -> usize;
    fn opus_custom_mode_create(fs: i32, frame_size: i32, error: *mut i32) -> *const c_void;
    fn downmix_float(
        x: *const c_void,
        y: *mut f32,
        subframe: i32,
        offset: i32,
        c1: i32,
        c2: i32,
        c: i32,
    );
    fn downmix_int(
        x: *const c_void,
        y: *mut f32,
        subframe: i32,
        offset: i32,
        c1: i32,
        c2: i32,
        c: i32,
    );
    fn downmix_int24(
        x: *const c_void,
        y: *mut f32,
        subframe: i32,
        offset: i32,
        c1: i32,
        c2: i32,
        c: i32,
    );
    fn tonality_analysis_init(st: *mut CState, fs: i32);
    fn tonality_analysis_reset(st: *mut CState);
    fn run_analysis(
        st: *mut CState,
        mode: *const c_void,
        pcm: *const c_void,
        analysis_frame_size: i32,
        frame_size: i32,
        c1: i32,
        c2: i32,
        channels: i32,
        fs: i32,
        lsb_depth: i32,
        downmix: CDownmix,
        info: *mut CInfo,
    );
}

/// The format of the samples.
#[derive(Clone, Copy, Debug)]
enum Format {
    I16,
    I24,
    F32,
    /// Floats up to 8 times full scale. The downmix clips them at twice full scale.
    LoudF32,
}

/// Samples of the encoder's input, interleaved.
enum Pcm {
    I16(Vec<i16>),
    I24(Vec<i32>),
    F32(Vec<f32>),
}

/// A number of calls with the same kind of audio.
#[derive(Clone, Debug)]
struct Segment {
    sound: Sound,
    /// The frame, in units of 2.5 ms.
    frame_units: usize,
    /// The input after the frame that the analysis reads as well, in units of 2.5 ms.
    lookahead_units: usize,
    format: Format,
    lsb_depth: u8,
    calls: usize,
    has_reset: bool,
}

#[derive(Clone, Debug)]
struct Scenario {
    sample_rate: usize,
    channels: usize,
    mixed: MixedChannels,
    segments: Vec<Segment>,
}

/// Converts `samples` on the scale of `i16`.
fn convert(samples: &[f32], format: Format) -> Pcm {
    match format {
        Format::I16 => Pcm::I16(samples.iter().map(|&x| x as i16).collect()),
        Format::I24 => Pcm::I24(samples.iter().map(|&x| (x * 256.0) as i32).collect()),
        Format::F32 => Pcm::F32(samples.iter().map(|&x| x / 32768.0).collect()),
        Format::LoudF32 => Pcm::F32(samples.iter().map(|&x| x / 4096.0).collect()),
    }
}

/// The analysis of opurs and of C, with states of their own.
struct AnalysisPair {
    rust: TonalityAnalysisState,
    c: Box<CState>,
    mode: &'static CustomMode,
    c_mode: *const c_void,
    sample_rate: usize,
}

impl AnalysisPair {
    fn new(sample_rate: usize) -> Self {
        // SAFETY: the functions take no arguments.
        let sizes = unsafe { [opurs_analysis_state_size(), opurs_analysis_info_size()] };
        assert_eq!(sizes, [size_of::<CState>(), size_of::<CInfo>()]);
        let mut rust = TonalityAnalysisState::default();
        rust.init(sample_rate as u32);
        // SAFETY: the state holds only integers and floats, for which zeros are valid.
        let mut c: Box<CState> = Box::new(unsafe { mem::zeroed() });
        // SAFETY: `c` has the size of C's state, as the assertion above shows, and C takes a null
        // pointer in place of the error code. C returns its static mode of 48 kHz.
        let c_mode = unsafe {
            tonality_analysis_init(&raw mut *c, sample_rate as i32);
            opus_custom_mode_create(48_000, 960, ptr::null_mut())
        };
        assert!(!c_mode.is_null());
        Self {
            rust,
            c,
            mode: CustomMode::find(48_000, 960).expect("the mode of the encoder"),
            c_mode,
            sample_rate,
        }
    }

    fn reset(&mut self) {
        self.rust.reset();
        // SAFETY: `new` initialized the state.
        unsafe { tonality_analysis_reset(&raw mut *self.c) };
    }

    /// Analyzes `pcm` with both, and returns the first difference.
    fn run(
        &mut self,
        pcm: &Pcm,
        channels: usize,
        mixed: MixedChannels,
        frame_size: usize,
        lsb_depth: u8,
    ) -> Option<String> {
        let (samples, c_pcm, len, downmix): (_, *const c_void, _, CDownmix) = match pcm {
            Pcm::I16(x) => (
                DownmixInput::Int(x),
                x.as_ptr().cast(),
                x.len(),
                downmix_int,
            ),
            Pcm::I24(x) => (
                DownmixInput::Int24(x),
                x.as_ptr().cast(),
                x.len(),
                downmix_int24,
            ),
            Pcm::F32(x) => (
                DownmixInput::Float(x),
                x.as_ptr().cast(),
                x.len(),
                downmix_float,
            ),
        };
        let input = AnalysisInput {
            samples,
            channels,
            mixed,
        };
        let (c1, c2) = match mixed {
            MixedChannels::All => (0, -2),
            MixedChannels::One(c1) => (c1 as i32, -1),
            MixedChannels::Two(c1, c2) => (c1 as i32, c2 as i32),
        };
        // The encoder passes scratch with the values of an earlier frame.
        let mut scratch = [f32::NAN; 2 * 720];
        let info = self
            .rust
            .run(self.mode, &input, frame_size, lsb_depth, &mut scratch);
        // SAFETY: the struct holds only integers and floats, for which zeros are valid.
        let mut c_info: CInfo = unsafe { mem::zeroed() };
        // SAFETY: `new` initialized the state, and `c_mode` is a static mode of C. `c_pcm` points
        // to the `len` samples that `downmix` reads, in its format and with `channels` channels,
        // and `mixed` names channels among them.
        unsafe {
            run_analysis(
                &raw mut *self.c,
                self.c_mode,
                c_pcm,
                (len / channels) as i32,
                frame_size as i32,
                c1,
                c2,
                channels as i32,
                self.sample_rate as i32,
                i32::from(lsb_depth),
                downmix,
                &raw mut c_info,
            );
        }
        let (mut fields, mut c_fields) = (Fields::default(), Fields::default());
        push_info(&mut fields, &info);
        push_c_info(&mut c_fields, &c_info);
        read_state(&self.rust)
            .find_difference(&read_c_state(&self.c))
            .or_else(|| Some(format!("result {}", fields.find_difference(&c_fields)?)))
    }

    /// Returns the first logarithm of a band energy that differs, as the bits of opurs and of C.
    fn find_log_difference(&self) -> Option<(u32, u32)> {
        let logs = self.rust.log_e.as_flattened().iter();
        logs.zip(self.c.log_e.as_flattened())
            .map(|(rust, c)| (rust.to_bits(), c.to_bits()))
            .find(|(rust, c)| rust != c)
    }
}

fn segment() -> impl Strategy<Value = Segment> {
    (
        sound(),
        prop::sample::select(&[1, 2, 4, 8, 8, 8, 16, 24, 32, 40, 48]),
        prop_oneof![3 => Just(0), 1 => 1..=40usize],
        prop::sample::select(&[Format::I16, Format::I24, Format::F32, Format::LoudF32]),
        8..=24u8,
        1..40usize,
        prop::bool::weighted(0.05),
    )
        .prop_map(
            |(sound, frame_units, lookahead_units, format, lsb_depth, calls, has_reset)| Segment {
                sound,
                frame_units,
                lookahead_units,
                format,
                lsb_depth,
                calls,
                has_reset,
            },
        )
}

fn scenario() -> impl Strategy<Value = Scenario> {
    let mixed = prop::sample::select(&[
        (1, MixedChannels::All),
        (2, MixedChannels::All),
        (2, MixedChannels::One(1)),
        (3, MixedChannels::Two(0, 2)),
    ]);
    (
        prop::sample::select(&[16_000, 24_000, 48_000]),
        mixed,
        prop::collection::vec(segment(), 1..12),
    )
        .prop_map(|(sample_rate, (channels, mixed), segments)| Scenario {
            sample_rate,
            channels,
            mixed,
            segments,
        })
}

fn run(scenario: &Scenario) -> Result<(), TestCaseError> {
    let mut pair = AnalysisPair::new(scenario.sample_rate);
    if let Some(difference) = read_state(&pair.rust).find_difference(&read_c_state(&pair.c)) {
        return Err(TestCaseError::fail(format!("new state: {difference}")));
    }
    let unit = scenario.sample_rate / 400;
    let mut renderer = SoundRenderer::new(scenario.sample_rate);
    // The analysis of a call can end after its frame, and the next call starts there.
    let mut samples: Vec<f32> = Vec::new();
    let mut frame = 0;
    for segment in &scenario.segments {
        if segment.has_reset {
            pair.reset();
        }
        for _ in 0..segment.calls {
            let frame_size = segment.frame_units * unit;
            let read = (frame_size + segment.lookahead_units * unit) * scenario.channels;
            while samples.len() < read {
                let sample = renderer.render(segment.sound);
                samples.extend((0..scenario.channels).map(|c| sample / (1 << c) as f32));
            }
            let pcm = convert(&samples[..read], segment.format);
            let difference = pair.run(
                &pcm,
                scenario.channels,
                scenario.mixed,
                frame_size,
                segment.lsb_depth,
            );
            if let Some(difference) = difference {
                // The values computed from this logarithm differ too, so the case ends here.
                if cfg!(target_arch = "x86")
                    && difference.starts_with("log_e[")
                    && let Some(logs) = pair.find_log_difference()
                    && TWICE_ROUNDED_LOGS.contains(&logs)
                {
                    return Ok(());
                }
                return Err(TestCaseError::fail(format!(
                    "run_analysis, call {frame}: {difference}"
                )));
            }
            samples.drain(..frame_size * scenario.channels);
            frame += 1;
        }
    }
    Ok(())
}

proptest! {
    #[test]
    fn tonality_analysis_matches_c(
        level in prop::sample::select(parity::arch_levels()),
        scenario in scenario(),
    ) {
        parity::set_arch_cap(level);
        prop_assert_eq!(select_arch(), detect_arch().capped(level));
        run(&scenario)?;
    }
}
