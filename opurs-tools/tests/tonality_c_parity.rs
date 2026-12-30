#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{ffi::c_void, mem, ptr};

use libopus_sys as _;
use opurs::internals::{
    AnalysisInput, CustomMode, DownmixInput, MixedChannels, detect_arch,
    frame_analysis::{AnalysisInfo, TonalityAnalysisState},
    select_arch,
};
use opurs_tools::parity;
use proptest::{prelude::*, test_runner::TestCaseError};
use test_common::{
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

// Upstream C: celt/celt.h:AnalysisInfo
#[repr(C)]
#[derive(Clone, Copy)]
struct CInfo {
    valid: i32,
    tonality: f32,
    tonality_slope: f32,
    noisiness: f32,
    activity: f32,
    music_prob: f32,
    music_prob_min: f32,
    music_prob_max: f32,
    bandwidth: i32,
    activity_probability: f32,
    max_pitch_ratio: f32,
    leak_boost: [u8; 19],
}

// Upstream C: src/analysis.h:TonalityAnalysisState
#[repr(C)]
struct CState {
    arch: i32,
    application: i32,
    fs: i32,
    angle: [f32; 240],
    d_angle: [f32; 240],
    d2_angle: [f32; 240],
    inmem: [f32; 720],
    mem_fill: i32,
    prev_band_tonality: [f32; 18],
    prev_tonality: f32,
    prev_bandwidth: i32,
    e: [[f32; 18]; 8],
    log_e: [[f32; 18]; 8],
    low_e: [f32; 18],
    high_e: [f32; 18],
    mean_e: [f32; 19],
    mem: [f32; 32],
    cmean: [f32; 8],
    std: [f32; 9],
    e_tracker: f32,
    low_e_count: f32,
    e_count: i32,
    count: i32,
    analysis_offset: i32,
    write_pos: i32,
    read_pos: i32,
    read_subframe: i32,
    hp_ener_accum: f32,
    initialized: i32,
    rnn_state: [f32; 32],
    downmix_state: [f32; 3],
    info: [CInfo; 100],
}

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

fn push_info(fields: &mut Fields, info: &AnalysisInfo) {
    fields.push_ints("valid", &[i32::from(info.valid)]);
    fields.push_floats("tonality", &[info.tonality]);
    fields.push_floats("tonality_slope", &[info.tonality_slope]);
    fields.push_floats("noisiness", &[info.noisiness]);
    fields.push_floats("activity", &[info.activity]);
    fields.push_floats("music_prob", &[info.music_prob]);
    fields.push_floats("music_prob_min", &[info.music_prob_min]);
    fields.push_floats("music_prob_max", &[info.music_prob_max]);
    fields.push_ints("bandwidth", &[info.bandwidth as i32]);
    fields.push_floats("activity_probability", &[info.activity_probability]);
    fields.push_floats("max_pitch_ratio", &[info.max_pitch_ratio]);
    fields.push_ints("leak_boost", &info.leak_boost.map(i32::from));
}

fn push_c_info(fields: &mut Fields, info: &CInfo) {
    fields.push_ints("valid", &[info.valid]);
    fields.push_floats("tonality", &[info.tonality]);
    fields.push_floats("tonality_slope", &[info.tonality_slope]);
    fields.push_floats("noisiness", &[info.noisiness]);
    fields.push_floats("activity", &[info.activity]);
    fields.push_floats("music_prob", &[info.music_prob]);
    fields.push_floats("music_prob_min", &[info.music_prob_min]);
    fields.push_floats("music_prob_max", &[info.music_prob_max]);
    fields.push_ints("bandwidth", &[info.bandwidth]);
    fields.push_floats("activity_probability", &[info.activity_probability]);
    fields.push_floats("max_pitch_ratio", &[info.max_pitch_ratio]);
    fields.push_ints("leak_boost", &info.leak_boost.map(i32::from));
}

/// Returns the state of opurs, in the order its values are computed.
fn read_state(st: &TonalityAnalysisState) -> Fields {
    let mut fields = Fields::default();
    fields.push_ints("arch", &[st.arch.level()]);
    fields.push_ints("fs", &[st.fs as i32]);
    fields.push_ints("initialized", &[i32::from(st.initialized)]);
    fields.push_ints("mem_fill", &[st.mem_fill as i32]);
    fields.push_floats("downmix_state", &st.downmix_state);
    fields.push_floats("inmem", &st.inmem);
    fields.push_floats("hp_ener_accum", &[st.hp_ener_accum]);
    fields.push_floats("angle", &st.angle);
    fields.push_floats("d_angle", &st.d_angle);
    fields.push_floats("d2_angle", &st.d2_angle);
    fields.push_floats("e", st.e.as_flattened());
    fields.push_floats("log_e", st.log_e.as_flattened());
    fields.push_floats("low_e", &st.low_e);
    fields.push_floats("high_e", &st.high_e);
    fields.push_floats("prev_band_tonality", &st.prev_band_tonality);
    fields.push_floats("mean_e", &st.mean_e);
    fields.push_ints("prev_bandwidth", &[st.prev_bandwidth as i32]);
    fields.push_floats("e_tracker", &[st.e_tracker]);
    fields.push_floats("low_e_count", &[st.low_e_count]);
    fields.push_floats("prev_tonality", &[st.prev_tonality]);
    fields.push_ints("e_count", &[st.e_count as i32]);
    fields.push_ints("count", &[st.count as i32]);
    fields.push_floats("cmean", &st.cmean);
    fields.push_floats("std", &st.std);
    fields.push_floats("mem", &st.mem);
    fields.push_floats("rnn_state", &st.rnn_state);
    fields.push_ints("analysis_offset", &[st.analysis_offset as i32]);
    fields.push_ints("write_pos", &[st.write_pos as i32]);
    fields.push_ints("read_pos", &[st.read_pos as i32]);
    fields.push_ints("read_subframe", &[st.read_subframe as i32]);
    for info in &st.info {
        push_info(&mut fields, info);
    }
    fields
}

/// Returns the state of C, in the order of [`read_state`].
fn read_c_state(st: &CState) -> Fields {
    let mut fields = Fields::default();
    fields.push_ints("arch", &[st.arch]);
    fields.push_ints("fs", &[st.fs]);
    fields.push_ints("initialized", &[st.initialized]);
    fields.push_ints("mem_fill", &[st.mem_fill]);
    fields.push_floats("downmix_state", &st.downmix_state);
    fields.push_floats("inmem", &st.inmem);
    fields.push_floats("hp_ener_accum", &[st.hp_ener_accum]);
    fields.push_floats("angle", &st.angle);
    fields.push_floats("d_angle", &st.d_angle);
    fields.push_floats("d2_angle", &st.d2_angle);
    fields.push_floats("e", st.e.as_flattened());
    fields.push_floats("log_e", st.log_e.as_flattened());
    fields.push_floats("low_e", &st.low_e);
    fields.push_floats("high_e", &st.high_e);
    fields.push_floats("prev_band_tonality", &st.prev_band_tonality);
    fields.push_floats("mean_e", &st.mean_e);
    fields.push_ints("prev_bandwidth", &[st.prev_bandwidth]);
    fields.push_floats("e_tracker", &[st.e_tracker]);
    fields.push_floats("low_e_count", &[st.low_e_count]);
    fields.push_floats("prev_tonality", &[st.prev_tonality]);
    fields.push_ints("e_count", &[st.e_count]);
    fields.push_ints("count", &[st.count]);
    fields.push_floats("cmean", &st.cmean);
    fields.push_floats("std", &st.std);
    fields.push_floats("mem", &st.mem);
    // The model has 24 of the 32 neurons that C reserves.
    fields.push_floats("rnn_state", &st.rnn_state[..24]);
    fields.push_ints("analysis_offset", &[st.analysis_offset]);
    fields.push_ints("write_pos", &[st.write_pos]);
    fields.push_ints("read_pos", &[st.read_pos]);
    fields.push_ints("read_subframe", &[st.read_subframe]);
    for info in &st.info {
        push_c_info(&mut fields, info);
    }
    fields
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
        let info = self.rust.run(self.mode, &input, frame_size, lsb_depth);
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
