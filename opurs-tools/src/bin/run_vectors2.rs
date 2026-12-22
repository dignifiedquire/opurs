//! A stronger version of the upstream vector scripts.
//!
//! This tool compares Rust and upstream libopus through shared `opus_demo` helpers.
//! It can run strict parity checks, upstream-style compliance checks, or both.

#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

#[path = "../../../tests/test_common/rng.rs"]
mod test_rng;

use core::ptr;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::c_void,
    fmt::Write,
    fs, io,
    panic::{self, AssertUnwindSafe},
    path::{Path, PathBuf},
    process::ExitCode,
    time::{Duration, Instant},
};

use clap::{Parser, ValueEnum};
use indicatif::ParallelProgressIterator;
use itertools::iproduct;
use libopus_sys::{
    OPUS_APPLICATION_AUDIO, OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
    OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST, OPUS_SET_BITRATE_REQUEST,
};
use opurs::{
    Application as OpusApplication, Bitrate as OpusBitrate, Input, SampleRate as OpusSampleRate,
    multistream::{Layout, MappingFamily},
    projection::{self, DemixingMatrix},
};
use opurs_tools::{
    CompareParams,
    demo::{
        self, Application, Bandwidth, Channels, CommonOptions, Complexity, DecodeArgs, DnnOptions,
        EncodeArgs, EncoderOptions, FrameSize, MultistreamDecodeArgs, MultistreamEncodeArgs,
        MultistreamLayout, OpusBackend, SampleRate, opus_demo_decode, opus_demo_decode_multistream,
        opus_demo_encode, opus_demo_encode_multistream,
    },
    opus_compare, parity,
};
use rand_core::Rng;
use rayon::{
    ThreadPoolBuilder,
    iter::{IntoParallelIterator, ParallelIterator},
};
use test_rng::TestRng;

#[derive(Debug, Copy, Clone, Eq, PartialEq, ValueEnum)]
enum RunMode {
    Parity,
    Compliance,
    Both,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, ValueEnum)]
enum MatrixMode {
    Quick,
    Full,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, ValueEnum)]
enum SuiteArg {
    Classic,
    Qext,
    QextFuzz,
    DredOpus,
    Multistream,
    Projection,
    All,
}

#[derive(Parser, Debug)]
struct Cli {
    /// Path to Opus test vectors.
    vector_path: PathBuf,

    /// Directory to save intermediate files to.
    #[arg(long)]
    dump_dir: Option<PathBuf>,

    /// Run parity checks, compliance checks, or both.
    #[arg(long, value_enum, default_value = "parity")]
    mode: RunMode,

    /// Matrix size for parity encode configurations.
    #[arg(long, value_enum, default_value = "quick")]
    matrix: MatrixMode,

    /// Number of worker threads for test execution.
    /// Use `--jobs 1` for deterministic serial execution.
    #[arg(long)]
    jobs: Option<usize>,

    /// Fail parity tests when encoded bitstreams are not exactly identical.
    #[arg(long)]
    strict_bitexact: bool,

    /// Restrict suites. Repeat `--suite` or pass none for auto-discovery.
    #[arg(long = "suite", value_enum)]
    suites: Vec<SuiteArg>,

    /// Restrict vectors by substring match on vector name (repeatable).
    #[arg(long = "vector-name")]
    vector_names: Vec<String>,

    /// Restrict test kinds by substring match on rendered kind label (repeatable).
    #[arg(long = "kind-name")]
    kind_names: Vec<String>,

    /// Maximum number of vectors per suite (deterministic first-N by name).
    #[arg(long)]
    vector_limit: Option<usize>,

    /// Write a machine-readable JSON report.
    #[arg(long)]
    report_json: Option<PathBuf>,

    /// Mirror upstream `-ignore_extensions` for decode paths.
    #[arg(long)]
    ignore_extensions: bool,

    /// Also run DNN comparison tests (DRED encode, Deep PLC / OSCE decode).
    /// Requires the dnn feature.
    #[arg(long)]
    dnn: bool,

    /// Run only DNN tests (skip standard encode/decode tests).
    #[arg(long)]
    dnn_only: bool,

    /// Cap the SIMD tier of both sides at a C arch level, such as 2 for SSE2 on x86.
    #[arg(long)]
    arch_cap: Option<i32>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
enum VectorSuite {
    Classic,
    Qext,
    QextFuzz,
    DredOpus,
    Multistream,
    Projection,
}

impl VectorSuite {
    fn as_str(self) -> &'static str {
        match self {
            VectorSuite::Classic => "classic",
            VectorSuite::Qext => "qext",
            VectorSuite::QextFuzz => "qext-fuzz",
            VectorSuite::DredOpus => "dred-opus",
            VectorSuite::Multistream => "multistream",
            VectorSuite::Projection => "projection",
        }
    }
}

#[derive(Clone, Copy)]
struct SuiteDefinition {
    suite: VectorSuite,
    arg: SuiteArg,
    discover: fn(&Path) -> Result<Vec<TestVector>, Error>,
    build_standard_kinds: fn(&Cli, bool, &[TestKind]) -> Vec<TestKind>,
    include_dnn_kinds: bool,
}

const SUITE_DEFINITIONS: [SuiteDefinition; 6] = [
    SuiteDefinition {
        suite: VectorSuite::Classic,
        arg: SuiteArg::Classic,
        discover: load_classic_vectors,
        build_standard_kinds: build_standard_kinds_classic,
        include_dnn_kinds: true,
    },
    SuiteDefinition {
        suite: VectorSuite::Qext,
        arg: SuiteArg::Qext,
        discover: load_qext_vectors_main,
        build_standard_kinds: build_standard_kinds_qext,
        include_dnn_kinds: false,
    },
    SuiteDefinition {
        suite: VectorSuite::QextFuzz,
        arg: SuiteArg::QextFuzz,
        discover: load_qext_vectors_fuzz,
        build_standard_kinds: build_standard_kinds_qext,
        include_dnn_kinds: false,
    },
    SuiteDefinition {
        suite: VectorSuite::DredOpus,
        arg: SuiteArg::DredOpus,
        discover: load_dred_opus_vectors,
        build_standard_kinds: build_standard_kinds_dred_opus,
        include_dnn_kinds: false,
    },
    SuiteDefinition {
        suite: VectorSuite::Multistream,
        arg: SuiteArg::Multistream,
        discover: load_multistream_vectors,
        build_standard_kinds: build_standard_kinds_multistream,
        include_dnn_kinds: false,
    },
    SuiteDefinition {
        suite: VectorSuite::Projection,
        arg: SuiteArg::Projection,
        discover: load_projection_vectors,
        build_standard_kinds: build_standard_kinds_projection,
        include_dnn_kinds: false,
    },
];

#[derive(Debug, Clone)]
struct MultistreamVectorCase {
    encode_args: MultistreamEncodeArgs,
    pcm: Vec<u8>,
    full_only: bool,
}

#[derive(Debug, Clone)]
struct ProjectionVectorCase {
    channels: i32,
    sample_rate: SampleRate,
    frame_size: FrameSize,
    packet_count: usize,
    bitrate: u32,
    pcm: Vec<u8>,
    full_only: bool,
}

#[derive(Debug, Clone)]
struct TestVector {
    suite: VectorSuite,
    name: String,
    encoded: Vec<u8>,
    decoded_stereo: Option<Vec<u8>>,
    decoded_mono: Option<Vec<u8>>,
    multistream_case: Option<MultistreamVectorCase>,
    projection_case: Option<ProjectionVectorCase>,
}

#[derive(Debug, Copy, Clone)]
#[allow(clippy::enum_variant_names)]
enum TestKind {
    ParityDecode {
        channels: Channels,
        sample_rate: SampleRate,
        ignore_extensions: bool,
    },
    ComplianceDecode {
        channels: Channels,
        sample_rate: SampleRate,
        ignore_extensions: bool,
    },
    ParityEncode {
        bitrate: u32,
        application: Application,
        frame_size: FrameSize,
    },
    /// Encode with DRED redundancy, compare Rust vs C bitstreams.
    ParityEncodeDred { bitrate: u32, dred_duration: i32 },
    /// Decode at elevated complexity to exercise Deep PLC / OSCE, compare Rust vs C.
    ParityDecodeDnn {
        channels: Channels,
        sample_rate: SampleRate,
        complexity: Complexity,
        ignore_extensions: bool,
    },
    /// Multistream encode+decode differential parity.
    ParityMultistream {
        ignore_extensions: bool,
        matrix: MatrixMode,
    },
    /// Projection encode+decode differential parity.
    ParityProjection { matrix: MatrixMode },
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum TestStatus {
    Pass,
    Fail,
    Skip,
}

#[derive(Debug, Clone)]
struct TestResult {
    status: TestStatus,
    detail: String,
}

impl TestResult {
    fn pass(detail: impl Into<String>) -> Self {
        Self {
            status: TestStatus::Pass,
            detail: detail.into(),
        }
    }

    fn fail(detail: impl Into<String>) -> Self {
        Self {
            status: TestStatus::Fail,
            detail: detail.into(),
        }
    }

    fn skip(detail: impl Into<String>) -> Self {
        Self {
            status: TestStatus::Skip,
            detail: detail.into(),
        }
    }

    fn is_fail(&self) -> bool {
        self.status == TestStatus::Fail
    }

    fn status_str(&self) -> &'static str {
        match self.status {
            TestStatus::Pass => "PASS",
            TestStatus::Fail => "FAIL",
            TestStatus::Skip => "SKIP",
        }
    }
}

#[derive(Debug, Clone)]
struct TestExecution {
    suite: VectorSuite,
    vector: String,
    kind: TestKind,
    result: TestResult,
}

#[derive(Debug, thiserror::Error)]
enum Error {
    #[error("listing {path}: {source}")]
    ListDir { path: PathBuf, source: io::Error },
    #[error("reading {path}: {source}")]
    Read { path: PathBuf, source: io::Error },
    #[error("writing {path}: {source}")]
    Write { path: PathBuf, source: io::Error },
    #[error("removing {path}: {source}")]
    RemoveDir { path: PathBuf, source: io::Error },
    #[error("creating {path}: {source}")]
    CreateDir { path: PathBuf, source: io::Error },
    #[error("{path}:{line}: {reason}")]
    Manifest {
        path: PathBuf,
        line: usize,
        reason: String,
    },
    #[error("projection vector manifest {path} has no usable rows")]
    EmptyManifest { path: PathBuf },
    #[error("building the thread pool: {0}")]
    ThreadPool(#[from] rayon::ThreadPoolBuildError),
    #[error(transparent)]
    Demo(#[from] demo::Error),
}

#[allow(unsafe_code, reason = "calls the C reference library")]
unsafe extern "C" {
    fn opus_projection_ambisonics_encoder_create(
        Fs: i32,
        channels: i32,
        mapping_family: i32,
        streams: *mut i32,
        coupled_streams: *mut i32,
        application: i32,
        error: *mut i32,
    ) -> *mut c_void;
    fn opus_projection_encoder_destroy(st: *mut c_void);
    fn opus_projection_encoder_ctl(st: *mut c_void, request: i32, ...) -> i32;
    fn opus_projection_encode(
        st: *mut c_void,
        pcm: *const i16,
        frame_size: i32,
        data: *mut u8,
        max_data_bytes: i32,
    ) -> i32;
    fn opus_projection_decoder_create(
        Fs: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        demixing_matrix: *mut u8,
        demixing_matrix_size: i32,
        error: *mut i32,
    ) -> *mut c_void;
    fn opus_projection_decoder_destroy(st: *mut c_void);
    fn opus_projection_decode(
        st: *mut c_void,
        data: *const u8,
        len: i32,
        pcm: *mut i16,
        frame_size: i32,
        decode_fec: i32,
    ) -> i32;
}

fn app_label(application: Application) -> &'static str {
    match application {
        Application::Voip => "voip",
        Application::Audio => "audio",
        Application::RestrictedLowDelay => "rld",
    }
}

fn frame_size_label(frame_size: FrameSize) -> &'static str {
    match frame_size {
        FrameSize::Ms2_5 => "2.5",
        FrameSize::Ms5 => "5",
        FrameSize::Ms10 => "10",
        FrameSize::Ms20 => "20",
        FrameSize::Ms40 => "40",
        FrameSize::Ms60 => "60",
        FrameSize::Ms80 => "80",
        FrameSize::Ms100 => "100",
        FrameSize::Ms120 => "120",
    }
}

fn kind_label(kind: TestKind) -> String {
    match kind {
        TestKind::ParityDecode {
            channels,
            sample_rate,
            ignore_extensions,
        } => {
            let channels = match channels {
                Channels::Mono => "M",
                Channels::Stereo => "S",
            };
            let sample_rate = format!("{:02}k", usize::from(sample_rate) / 1000);
            if ignore_extensions {
                format!("DEC {} {} (parity, ignore-ext)", channels, sample_rate)
            } else {
                format!("DEC {} {} (parity)", channels, sample_rate)
            }
        }
        TestKind::ComplianceDecode {
            channels,
            sample_rate,
            ignore_extensions,
        } => {
            let channels = match channels {
                Channels::Mono => "M",
                Channels::Stereo => "S",
            };
            let sample_rate = format!("{:02}k", usize::from(sample_rate) / 1000);
            if ignore_extensions {
                format!("DEC {} {} (compliance, ignore-ext)", channels, sample_rate)
            } else {
                format!("DEC {} {} (compliance)", channels, sample_rate)
            }
        }
        TestKind::ParityEncode {
            bitrate,
            application,
            frame_size,
        } => format!(
            "ENC {:03}kbps app={} frame={}ms",
            bitrate / 1000,
            app_label(application),
            frame_size_label(frame_size),
        ),
        TestKind::ParityEncodeDred {
            bitrate,
            dred_duration,
        } => {
            format!("DRED ENC {:03}kbps d={}", bitrate / 1000, dred_duration)
        }
        TestKind::ParityDecodeDnn {
            channels,
            sample_rate,
            complexity,
            ignore_extensions,
        } => {
            let channels = match channels {
                Channels::Mono => "M",
                Channels::Stereo => "S",
            };
            let sample_rate = format!("{:02}k", usize::from(sample_rate) / 1000);
            if ignore_extensions {
                format!(
                    "DNN DEC {} {} c={} (ignore-ext)",
                    channels,
                    sample_rate,
                    i32::from(complexity)
                )
            } else {
                format!(
                    "DNN DEC {} {} c={}",
                    channels,
                    sample_rate,
                    i32::from(complexity)
                )
            }
        }
        TestKind::ParityMultistream {
            ignore_extensions,
            matrix,
        } => {
            let matrix = match matrix {
                MatrixMode::Quick => "quick",
                MatrixMode::Full => "full",
            };
            if ignore_extensions {
                format!("MS ENC+DEC parity ({matrix}, ignore-ext)")
            } else {
                format!("MS ENC+DEC parity ({matrix})")
            }
        }
        TestKind::ParityProjection { matrix } => {
            let matrix = match matrix {
                MatrixMode::Quick => "quick",
                MatrixMode::Full => "full",
            };
            format!("PROJ ENC+DEC parity ({matrix})")
        }
    }
}

fn is_ascii_digits(value: &str) -> bool {
    !value.is_empty() && value.as_bytes().iter().all(u8::is_ascii_digit)
}

/// Returns the names of the entries in `dir` that are not directories.
fn file_names(dir: &Path) -> Result<Vec<String>, Error> {
    let list_error = |source| Error::ListDir {
        path: dir.to_path_buf(),
        source,
    };
    let mut names = Vec::new();
    for entry in fs::read_dir(dir).map_err(list_error)? {
        let entry = entry.map_err(list_error)?;
        if entry.file_type().map_err(list_error)?.is_dir() {
            continue;
        }
        names.push(entry.file_name().to_string_lossy().into_owned());
    }
    Ok(names)
}

fn read_file(path: &Path) -> Result<Vec<u8>, Error> {
    fs::read(path).map_err(|source| Error::Read {
        path: path.to_path_buf(),
        source,
    })
}

fn write_file(path: PathBuf, data: &[u8]) -> Result<(), Error> {
    fs::write(&path, data).map_err(|source| Error::Write { path, source })
}

fn load_classic_vectors(vector_dir: &Path) -> Result<Vec<TestVector>, Error> {
    let mut stems = BTreeSet::new();

    for file_name in file_names(vector_dir)? {
        if !file_name.starts_with("testvector") || !file_name.ends_with(".bit") {
            continue;
        }

        let stem = file_name.trim_end_matches(".bit");
        let suffix = stem.trim_start_matches("testvector");
        if !is_ascii_digits(suffix) {
            continue;
        }

        stems.insert(stem.to_string());
    }

    let mut vectors = Vec::new();
    for stem in stems {
        let encoded_path = vector_dir.join(format!("{stem}.bit"));
        let decoded_stereo_path = vector_dir.join(format!("{stem}.dec"));
        let decoded_mono_path = vector_dir.join(format!("{stem}m.dec"));

        if !encoded_path.exists() || !decoded_stereo_path.exists() || !decoded_mono_path.exists() {
            continue;
        }

        vectors.push(TestVector {
            suite: VectorSuite::Classic,
            name: stem,
            encoded: read_file(&encoded_path)?,
            decoded_stereo: Some(read_file(&decoded_stereo_path)?),
            decoded_mono: Some(read_file(&decoded_mono_path)?),
            multistream_case: None,
            projection_case: None,
        });
    }

    Ok(vectors)
}

fn load_qext_vectors(vector_dir: &Path, fuzz: bool) -> Result<Vec<TestVector>, Error> {
    let mut stems = BTreeSet::new();

    for file_name in file_names(vector_dir)? {
        if fuzz {
            if !file_name.starts_with("qext_vector") || !file_name.ends_with("fuzz.bit") {
                continue;
            }
            let middle = file_name
                .trim_start_matches("qext_vector")
                .trim_end_matches("fuzz.bit");
            if !is_ascii_digits(middle) {
                continue;
            }
            stems.insert(file_name.trim_end_matches(".bit").to_string());
        } else {
            if !file_name.starts_with("qext_vector")
                || !file_name.ends_with(".bit")
                || file_name.ends_with("fuzz.bit")
            {
                continue;
            }
            let middle = file_name
                .trim_start_matches("qext_vector")
                .trim_end_matches(".bit");
            if !is_ascii_digits(middle) {
                continue;
            }
            stems.insert(file_name.trim_end_matches(".bit").to_string());
        }
    }

    let suite = if fuzz {
        VectorSuite::QextFuzz
    } else {
        VectorSuite::Qext
    };

    let mut vectors = Vec::new();
    for stem in stems {
        let encoded_path = vector_dir.join(format!("{stem}.bit"));
        if !encoded_path.exists() {
            continue;
        }

        vectors.push(TestVector {
            suite,
            name: stem,
            encoded: read_file(&encoded_path)?,
            decoded_stereo: None,
            decoded_mono: None,
            multistream_case: None,
            projection_case: None,
        });
    }

    Ok(vectors)
}

fn load_qext_vectors_main(vector_dir: &Path) -> Result<Vec<TestVector>, Error> {
    load_qext_vectors(vector_dir, false)
}

fn load_qext_vectors_fuzz(vector_dir: &Path) -> Result<Vec<TestVector>, Error> {
    load_qext_vectors(vector_dir, true)
}

fn load_dred_opus_vectors(vector_dir: &Path) -> Result<Vec<TestVector>, Error> {
    let mut stems = BTreeSet::new();

    for file_name in file_names(vector_dir)? {
        if !file_name.starts_with("vector") || !file_name.ends_with("_opus.bit") {
            continue;
        }

        let middle = file_name
            .trim_start_matches("vector")
            .trim_end_matches("_opus.bit");
        if !is_ascii_digits(middle) {
            continue;
        }

        stems.insert(file_name.trim_end_matches(".bit").to_string());
    }

    let mut vectors = Vec::new();
    for stem in stems {
        let encoded_path = vector_dir.join(format!("{stem}.bit"));
        if !encoded_path.exists() {
            continue;
        }
        let decoded_path = vector_dir.join(format!("{}_orig.sw", stem.trim_end_matches("_opus")));
        let decoded_mono = if decoded_path.exists() {
            Some(read_file(&decoded_path)?)
        } else {
            None
        };

        vectors.push(TestVector {
            suite: VectorSuite::DredOpus,
            name: stem,
            encoded: read_file(&encoded_path)?,
            decoded_stereo: None,
            decoded_mono,
            multistream_case: None,
            projection_case: None,
        });
    }

    Ok(vectors)
}

fn synth_multistream_pcm(channels: usize, samples_per_channel: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(channels * samples_per_channel * 2);
    let mut rng = TestRng::from_iseed(seed);
    for i in 0..samples_per_channel {
        for ch in 0..channels {
            let noise = ((rng.next_u32() >> 16) & 0x7fff) as i16 - 16384;
            let tone = ((i as i32 * 29 + ch as i32 * 113) & 0x7fff) as i16 - 16384;
            let sample = noise.wrapping_add(tone.wrapping_shr(1));
            out.extend_from_slice(&sample.to_le_bytes());
        }
    }
    out
}

fn load_multistream_vectors(_vector_dir: &Path) -> Result<Vec<TestVector>, Error> {
    const FULL_MATRIX_SEED_SWEEP: [u32; 4] = [7, 17, 42, 97];

    struct Def {
        name: &'static str,
        application: Application,
        sample_rate: SampleRate,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &'static [u8],
        bitrate: u32,
        frame_size: FrameSize,
        packet_count: usize,
        options: EncoderOptions,
        seed: u32,
        full_only: bool,
        seed_sweep: bool,
    }

    fn build_multistream_vector(def: &Def, name: String, seed: u32, full_only: bool) -> TestVector {
        let samples_per_channel =
            def.frame_size.samples_for_rate(def.sample_rate) * def.packet_count;
        let pcm = synth_multistream_pcm(def.channels as usize, samples_per_channel, seed);
        let encode_args = MultistreamEncodeArgs {
            application: def.application,
            sample_rate: def.sample_rate,
            layout: MultistreamLayout {
                channels: def.channels,
                streams: def.streams,
                coupled_streams: def.coupled_streams,
                mapping: def.mapping.to_vec(),
            },
            bitrate: def.bitrate,
            options: def.options,
        };
        TestVector {
            suite: VectorSuite::Multistream,
            name,
            encoded: Vec::new(),
            decoded_stereo: None,
            decoded_mono: None,
            multistream_case: Some(MultistreamVectorCase {
                encode_args,
                pcm,
                full_only,
            }),
            projection_case: None,
        }
    }

    let defs = [
        Def {
            name: "ms_1ch_1s0c_mono",
            application: Application::Audio,
            sample_rate: SampleRate::R16000,
            channels: 1,
            streams: 1,
            coupled_streams: 0,
            mapping: &[0],
            bitrate: 24_000,
            frame_size: FrameSize::Ms20,
            packet_count: 8,
            options: EncoderOptions {
                framesize: FrameSize::Ms20,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 11,
            full_only: false,
            seed_sweep: false,
        },
        Def {
            name: "ms_2ch_1s1c_stereo_coupled",
            application: Application::Audio,
            sample_rate: SampleRate::R48000,
            channels: 2,
            streams: 1,
            coupled_streams: 1,
            mapping: &[0, 1],
            bitrate: 64_000,
            frame_size: FrameSize::Ms20,
            packet_count: 8,
            options: EncoderOptions {
                framesize: FrameSize::Ms20,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 12,
            full_only: false,
            seed_sweep: false,
        },
        Def {
            name: "ms_3ch_2s1c_default",
            application: Application::Audio,
            sample_rate: SampleRate::R48000,
            channels: 3,
            streams: 2,
            coupled_streams: 1,
            mapping: &[0, 1, 2],
            bitrate: 64_000,
            frame_size: FrameSize::Ms20,
            packet_count: 8,
            options: EncoderOptions {
                framesize: FrameSize::Ms20,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 1,
            full_only: false,
            seed_sweep: false,
        },
        Def {
            name: "ms_4ch_4s0c_cbr_wb",
            application: Application::Voip,
            sample_rate: SampleRate::R48000,
            channels: 4,
            streams: 4,
            coupled_streams: 0,
            mapping: &[0, 1, 2, 3],
            bitrate: 96_000,
            frame_size: FrameSize::Ms10,
            packet_count: 10,
            options: EncoderOptions {
                cbr: true,
                bandwidth: Some(Bandwidth::Wideband),
                framesize: FrameSize::Ms10,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 2,
            full_only: false,
            seed_sweep: false,
        },
        Def {
            name: "ms_4ch_2s2c_surround",
            application: Application::Audio,
            sample_rate: SampleRate::R48000,
            channels: 4,
            streams: 2,
            coupled_streams: 2,
            mapping: &[0, 1, 2, 3],
            bitrate: 96_000,
            frame_size: FrameSize::Ms20,
            packet_count: 8,
            options: EncoderOptions {
                framesize: FrameSize::Ms20,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 23,
            full_only: false,
            seed_sweep: false,
        },
        Def {
            name: "ms_5ch_3s2c_cvbr_dtx",
            application: Application::Audio,
            sample_rate: SampleRate::R48000,
            channels: 5,
            streams: 3,
            coupled_streams: 2,
            mapping: &[0, 4, 1, 2, 3],
            bitrate: 128_000,
            frame_size: FrameSize::Ms20,
            packet_count: 8,
            options: EncoderOptions {
                cvbr: true,
                dtx: true,
                framesize: FrameSize::Ms20,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 3,
            full_only: true,
            seed_sweep: true,
        },
        Def {
            name: "ms_6ch_4s2c_rld_fb",
            application: Application::RestrictedLowDelay,
            sample_rate: SampleRate::R48000,
            channels: 6,
            streams: 4,
            coupled_streams: 2,
            mapping: &[0, 4, 1, 2, 3, 5],
            bitrate: 192_000,
            frame_size: FrameSize::Ms20,
            packet_count: 6,
            options: EncoderOptions {
                bandwidth: Some(Bandwidth::Fullband),
                framesize: FrameSize::Ms20,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 4,
            full_only: false,
            seed_sweep: true,
        },
        Def {
            name: "ms_7ch_4s3c_surround",
            application: Application::Audio,
            sample_rate: SampleRate::R48000,
            channels: 7,
            streams: 4,
            coupled_streams: 3,
            mapping: &[0, 4, 1, 2, 3, 5, 6],
            bitrate: 224_000,
            frame_size: FrameSize::Ms20,
            packet_count: 6,
            options: EncoderOptions {
                framesize: FrameSize::Ms20,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 13,
            full_only: true,
            seed_sweep: true,
        },
        Def {
            name: "ms_8ch_5s3c_surround_71",
            application: Application::Audio,
            sample_rate: SampleRate::R48000,
            channels: 8,
            streams: 5,
            coupled_streams: 3,
            mapping: &[0, 6, 1, 2, 3, 4, 5, 7],
            bitrate: 256_000,
            frame_size: FrameSize::Ms20,
            packet_count: 6,
            options: EncoderOptions {
                framesize: FrameSize::Ms20,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 14,
            full_only: true,
            seed_sweep: true,
        },
        Def {
            name: "ms_4ch_with_silent_mapping",
            application: Application::Audio,
            sample_rate: SampleRate::R48000,
            channels: 4,
            streams: 2,
            coupled_streams: 1,
            mapping: &[0, 1, 255, 2],
            bitrate: 80_000,
            frame_size: FrameSize::Ms20,
            packet_count: 8,
            options: EncoderOptions {
                framesize: FrameSize::Ms20,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 5,
            full_only: true,
            seed_sweep: true,
        },
        Def {
            name: "ms_2ch_dual_mono_swapped",
            application: Application::Audio,
            sample_rate: SampleRate::R48000,
            channels: 2,
            streams: 2,
            coupled_streams: 0,
            mapping: &[1, 0],
            bitrate: 48_000,
            frame_size: FrameSize::Ms20,
            packet_count: 8,
            options: EncoderOptions {
                framesize: FrameSize::Ms20,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 6,
            full_only: false,
            seed_sweep: false,
        },
        Def {
            name: "ms_6ch_4s2c_sr24_40ms",
            application: Application::Audio,
            sample_rate: SampleRate::R24000,
            channels: 6,
            streams: 4,
            coupled_streams: 2,
            mapping: &[0, 4, 1, 2, 3, 5],
            bitrate: 96_000,
            frame_size: FrameSize::Ms40,
            packet_count: 6,
            options: EncoderOptions {
                framesize: FrameSize::Ms40,
                max_payload: 4000,
                ..EncoderOptions::default()
            },
            seed: 15,
            full_only: true,
            seed_sweep: false,
        },
    ];

    let mut vectors = Vec::new();
    for def in defs {
        vectors.push(build_multistream_vector(
            &def,
            def.name.to_string(),
            def.seed,
            def.full_only,
        ));
        if def.seed_sweep {
            for seed in FULL_MATRIX_SEED_SWEEP {
                if seed == def.seed {
                    continue;
                }
                vectors.push(build_multistream_vector(
                    &def,
                    format!("{}_seed_{seed}", def.name),
                    seed,
                    true,
                ));
            }
        }
    }
    Ok(vectors)
}

fn synth_projection_pcm(channels: usize, samples_per_channel: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(channels * samples_per_channel * 2);
    let mut rng = TestRng::from_iseed(seed);
    for i in 0..samples_per_channel {
        for ch in 0..channels {
            let noise = ((rng.next_u32() >> 16) & 0x7fff) as i16 - 16384;
            let tone = ((i as i32 * 37 + ch as i32 * 89) & 0x7fff) as i16 - 16384;
            let sample = noise.wrapping_add(tone.wrapping_shr(2));
            out.extend_from_slice(&sample.to_le_bytes());
        }
    }
    out
}

fn parse_projection_sample_rate(token: &str) -> Option<SampleRate> {
    match token.trim().to_ascii_lowercase().as_str() {
        "48000" | "48000hz" | "48k" | "48khz" | "r48000" => Some(SampleRate::R48000),
        "24000" | "24000hz" | "24k" | "24khz" | "r24000" => Some(SampleRate::R24000),
        "16000" | "16000hz" | "16k" | "16khz" | "r16000" => Some(SampleRate::R16000),
        "12000" | "12000hz" | "12k" | "12khz" | "r12000" => Some(SampleRate::R12000),
        "8000" | "8000hz" | "8k" | "8khz" | "r8000" => Some(SampleRate::R8000),
        _ => None,
    }
}

fn parse_projection_frame_size(token: &str) -> Option<FrameSize> {
    match token.trim().to_ascii_lowercase().as_str() {
        "2.5" | "2.5ms" | "ms2.5" => Some(FrameSize::Ms2_5),
        "5" | "5ms" | "ms5" => Some(FrameSize::Ms5),
        "10" | "10ms" | "ms10" => Some(FrameSize::Ms10),
        "20" | "20ms" | "ms20" => Some(FrameSize::Ms20),
        "40" | "40ms" | "ms40" => Some(FrameSize::Ms40),
        "60" | "60ms" | "ms60" => Some(FrameSize::Ms60),
        "80" | "80ms" | "ms80" => Some(FrameSize::Ms80),
        "100" | "100ms" | "ms100" => Some(FrameSize::Ms100),
        "120" | "120ms" | "ms120" => Some(FrameSize::Ms120),
        _ => None,
    }
}

fn parse_projection_full_only(token: &str) -> bool {
    matches!(
        token.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "y" | "full" | "full_only"
    )
}

fn load_projection_vectors_from_manifest(
    vector_dir: &Path,
) -> Result<Option<Vec<TestVector>>, Error> {
    let manifest_path = vector_dir.join("projection_vectors.csv");
    if !manifest_path.exists() {
        return Ok(None);
    }

    let manifest = fs::read_to_string(&manifest_path).map_err(|source| Error::Read {
        path: manifest_path.clone(),
        source,
    })?;

    let mut vectors = Vec::new();
    for (line_idx, raw_line) in manifest.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // Allow an optional header row:
        // name,pcm_path,sample_rate,channels,frame_size_ms,bitrate,full_only
        if line_idx == 0 && line.to_ascii_lowercase().starts_with("name,") {
            continue;
        }

        let row_error = |reason: String| Error::Manifest {
            path: manifest_path.clone(),
            line: line_idx + 1,
            reason,
        };
        let cols = line.split(',').map(str::trim).collect::<Vec<_>>();
        if cols.len() != 7 {
            return Err(row_error(format!("expected 7 columns, got {}", cols.len())));
        }

        let name = cols[0];
        let pcm_path = vector_dir.join(cols[1]);
        let sample_rate = parse_projection_sample_rate(cols[2])
            .ok_or_else(|| row_error(format!("invalid sample_rate '{}'", cols[2])))?;
        let channels: i32 = cols[3]
            .parse::<i32>()
            .map_err(|_| row_error(format!("invalid channels '{}'", cols[3])))?;
        let frame_size = parse_projection_frame_size(cols[4])
            .ok_or_else(|| row_error(format!("invalid frame_size_ms '{}'", cols[4])))?;
        let bitrate: u32 = cols[5]
            .parse::<u32>()
            .map_err(|_| row_error(format!("invalid bitrate '{}'", cols[5])))?;
        let full_only = parse_projection_full_only(cols[6]);

        let pcm = fs::read(&pcm_path)
            .map_err(|err| row_error(format!("reading PCM {}: {err}", pcm_path.display())))?;
        if !pcm.len().is_multiple_of(2) {
            return Err(row_error(format!(
                "projection PCM {} must be 16-bit LE",
                pcm_path.display()
            )));
        }
        if channels <= 0 {
            return Err(row_error("projection channels must be > 0".to_string()));
        }

        let samples_per_packet =
            frame_size.samples_for_rate(sample_rate) * usize::try_from(channels).unwrap_or(0);
        if samples_per_packet == 0 {
            return Err(row_error("invalid projection packet geometry".to_string()));
        }
        if !(pcm.len() / 2).is_multiple_of(samples_per_packet) {
            return Err(row_error(format!(
                "projection PCM length for '{name}' is not a whole number of packets"
            )));
        }
        let packet_count = (pcm.len() / 2) / samples_per_packet;

        vectors.push(TestVector {
            suite: VectorSuite::Projection,
            name: name.to_string(),
            encoded: Vec::new(),
            decoded_stereo: None,
            decoded_mono: None,
            multistream_case: None,
            projection_case: Some(ProjectionVectorCase {
                channels,
                sample_rate,
                frame_size,
                packet_count,
                bitrate,
                pcm,
                full_only,
            }),
        });
    }

    if vectors.is_empty() {
        return Err(Error::EmptyManifest {
            path: manifest_path,
        });
    }
    Ok(Some(vectors))
}

fn load_projection_vectors(vector_dir: &Path) -> Result<Vec<TestVector>, Error> {
    if let Some(vectors) = load_projection_vectors_from_manifest(vector_dir)? {
        return Ok(vectors);
    }

    const FULL_MATRIX_SEED_SWEEP: [u32; 2] = [17, 42];

    struct Def {
        name: &'static str,
        sample_rate: SampleRate,
        channels: i32,
        frame_size: FrameSize,
        packet_count: usize,
        bitrate: u32,
        seed: u32,
        full_only: bool,
        seed_sweep: bool,
    }

    fn build_projection_vector(def: &Def, name: String, seed: u32, full_only: bool) -> TestVector {
        let samples_per_channel =
            def.frame_size.samples_for_rate(def.sample_rate) * def.packet_count;
        let pcm = synth_projection_pcm(def.channels as usize, samples_per_channel, seed);
        TestVector {
            suite: VectorSuite::Projection,
            name,
            encoded: Vec::new(),
            decoded_stereo: None,
            decoded_mono: None,
            multistream_case: None,
            projection_case: Some(ProjectionVectorCase {
                channels: def.channels,
                sample_rate: def.sample_rate,
                frame_size: def.frame_size,
                packet_count: def.packet_count,
                bitrate: def.bitrate,
                pcm,
                full_only,
            }),
        }
    }

    let defs = [
        Def {
            name: "proj_4ch_10ms_96k_sr48",
            sample_rate: SampleRate::R48000,
            channels: 4,
            frame_size: FrameSize::Ms10,
            packet_count: 10,
            bitrate: 96_000,
            seed: 1,
            full_only: false,
            seed_sweep: true,
        },
        Def {
            name: "proj_6ch_20ms_112k_sr48",
            sample_rate: SampleRate::R48000,
            channels: 6,
            frame_size: FrameSize::Ms20,
            packet_count: 8,
            bitrate: 112_000,
            seed: 8,
            full_only: true,
            seed_sweep: true,
        },
        Def {
            name: "proj_9ch_20ms_128k_sr48",
            sample_rate: SampleRate::R48000,
            channels: 9,
            frame_size: FrameSize::Ms20,
            packet_count: 8,
            bitrate: 128_000,
            seed: 9,
            full_only: false,
            seed_sweep: true,
        },
        Def {
            name: "proj_11ch_20ms_160k_sr48",
            sample_rate: SampleRate::R48000,
            channels: 11,
            frame_size: FrameSize::Ms20,
            packet_count: 6,
            bitrate: 160_000,
            seed: 6,
            full_only: true,
            seed_sweep: false,
        },
        Def {
            name: "proj_16ch_20ms_192k_sr48",
            sample_rate: SampleRate::R48000,
            channels: 16,
            frame_size: FrameSize::Ms20,
            packet_count: 8,
            bitrate: 192_000,
            seed: 17,
            full_only: true,
            seed_sweep: true,
        },
        Def {
            name: "proj_18ch_20ms_224k_sr48",
            sample_rate: SampleRate::R48000,
            channels: 18,
            frame_size: FrameSize::Ms20,
            packet_count: 6,
            bitrate: 224_000,
            seed: 18,
            full_only: true,
            seed_sweep: true,
        },
        Def {
            name: "proj_25ch_20ms_256k_sr48",
            sample_rate: SampleRate::R48000,
            channels: 25,
            frame_size: FrameSize::Ms20,
            packet_count: 6,
            bitrate: 256_000,
            seed: 4,
            full_only: true,
            seed_sweep: true,
        },
        Def {
            name: "proj_27ch_20ms_288k_sr48",
            sample_rate: SampleRate::R48000,
            channels: 27,
            frame_size: FrameSize::Ms20,
            packet_count: 5,
            bitrate: 288_000,
            seed: 27,
            full_only: true,
            seed_sweep: false,
        },
        Def {
            name: "proj_36ch_20ms_320k_sr48",
            sample_rate: SampleRate::R48000,
            channels: 36,
            frame_size: FrameSize::Ms20,
            packet_count: 4,
            bitrate: 320_000,
            seed: 5,
            full_only: true,
            seed_sweep: false,
        },
        Def {
            name: "proj_38ch_20ms_352k_sr48",
            sample_rate: SampleRate::R48000,
            channels: 38,
            frame_size: FrameSize::Ms20,
            packet_count: 4,
            bitrate: 352_000,
            seed: 38,
            full_only: true,
            seed_sweep: false,
        },
        Def {
            name: "proj_4ch_40ms_80k_sr24",
            sample_rate: SampleRate::R24000,
            channels: 4,
            frame_size: FrameSize::Ms40,
            packet_count: 6,
            bitrate: 80_000,
            seed: 10,
            full_only: false,
            seed_sweep: false,
        },
        Def {
            name: "proj_4ch_20ms_64k_sr16",
            sample_rate: SampleRate::R16000,
            channels: 4,
            frame_size: FrameSize::Ms20,
            packet_count: 6,
            bitrate: 64_000,
            seed: 16,
            full_only: true,
            seed_sweep: false,
        },
        Def {
            name: "proj_4ch_20ms_48k_sr12",
            sample_rate: SampleRate::R12000,
            channels: 4,
            frame_size: FrameSize::Ms20,
            packet_count: 6,
            bitrate: 48_000,
            seed: 21,
            full_only: true,
            seed_sweep: false,
        },
        Def {
            name: "proj_4ch_20ms_40k_sr8",
            sample_rate: SampleRate::R8000,
            channels: 4,
            frame_size: FrameSize::Ms20,
            packet_count: 6,
            bitrate: 40_000,
            seed: 22,
            full_only: true,
            seed_sweep: false,
        },
    ];

    let mut vectors = Vec::new();
    for def in defs {
        vectors.push(build_projection_vector(
            &def,
            def.name.to_string(),
            def.seed,
            def.full_only,
        ));
        if def.seed_sweep {
            for seed in FULL_MATRIX_SEED_SWEEP {
                if seed == def.seed {
                    continue;
                }
                vectors.push(build_projection_vector(
                    &def,
                    format!("{}_seed_{seed}", def.name),
                    seed,
                    true,
                ));
            }
        }
    }
    Ok(vectors)
}

fn load_vectors_by_suite(
    vector_dir: &Path,
) -> Result<BTreeMap<VectorSuite, Vec<TestVector>>, Error> {
    let mut suites = BTreeMap::new();

    for definition in SUITE_DEFINITIONS {
        if !suite_supported(definition.suite) {
            continue;
        }
        let vectors = (definition.discover)(vector_dir)?;
        if !vectors.is_empty() {
            suites.insert(definition.suite, vectors);
        }
    }

    Ok(suites)
}

fn suite_from_arg(suite_arg: SuiteArg) -> Option<VectorSuite> {
    SUITE_DEFINITIONS
        .iter()
        .find(|definition| definition.arg == suite_arg)
        .map(|definition| definition.suite)
}

fn suite_definition_for_suite(suite: VectorSuite) -> Option<SuiteDefinition> {
    SUITE_DEFINITIONS
        .iter()
        .copied()
        .find(|definition| definition.suite == suite)
}

fn resolve_selected_suites(
    requested: &[SuiteArg],
    discovered: &BTreeMap<VectorSuite, Vec<TestVector>>,
) -> Vec<VectorSuite> {
    let discovered_all = discovered.keys().copied().collect::<Vec<_>>();

    if requested.is_empty() || requested.contains(&SuiteArg::All) {
        return discovered_all;
    }

    let mut output = Vec::new();
    for &suite in requested {
        let suite = if suite == SuiteArg::All {
            None
        } else {
            suite_from_arg(suite)
        };
        if let Some(suite) = suite {
            output.push(suite);
        }
    }

    output.sort();
    output.dedup();
    output
}

fn build_classic_standard_kinds(
    mode: RunMode,
    matrix: MatrixMode,
    ignore_extensions: bool,
) -> Vec<TestKind> {
    let mut kinds = Vec::new();

    let parity_enabled = matches!(mode, RunMode::Parity | RunMode::Both);
    let compliance_enabled = matches!(mode, RunMode::Compliance | RunMode::Both);

    let decode_sample_rates = [
        SampleRate::R48000,
        SampleRate::R24000,
        SampleRate::R16000,
        SampleRate::R12000,
        SampleRate::R8000,
    ];

    if parity_enabled {
        kinds.extend(
            iproduct!(
                decode_sample_rates.iter(),
                [Channels::Mono, Channels::Stereo].iter()
            )
            .map(|(&sample_rate, &channels)| TestKind::ParityDecode {
                sample_rate,
                channels,
                ignore_extensions,
            }),
        );
    }

    if compliance_enabled {
        kinds.extend(
            iproduct!(
                decode_sample_rates.iter(),
                [Channels::Mono, Channels::Stereo].iter()
            )
            .map(|(&sample_rate, &channels)| TestKind::ComplianceDecode {
                sample_rate,
                channels,
                ignore_extensions,
            }),
        );
    }

    if parity_enabled {
        let bitrates = [
            10_000u32, 20_000, 30_000, 45_000, 60_000, 90_000, 120_000, 180_000, 240_000,
        ];
        let applications: &[Application] = match matrix {
            MatrixMode::Quick => &[Application::Audio],
            MatrixMode::Full => &[
                Application::Audio,
                Application::Voip,
                Application::RestrictedLowDelay,
            ],
        };
        let frame_sizes: &[FrameSize] = match matrix {
            MatrixMode::Quick => &[FrameSize::Ms20],
            MatrixMode::Full => &[
                FrameSize::Ms10,
                FrameSize::Ms20,
                FrameSize::Ms40,
                FrameSize::Ms60,
            ],
        };

        kinds.extend(
            iproduct!(bitrates.iter(), applications.iter(), frame_sizes.iter()).map(
                |(&bitrate, &application, &frame_size)| TestKind::ParityEncode {
                    bitrate,
                    application,
                    frame_size,
                },
            ),
        );
    }

    kinds
}

fn build_dnn_kinds(ignore_extensions: bool, matrix: MatrixMode) -> Vec<TestKind> {
    let mut kinds = Vec::new();

    let dred_bitrates: &[u32] = match matrix {
        MatrixMode::Quick => &[32_000, 64_000, 128_000],
        MatrixMode::Full => &[24_000, 32_000, 48_000, 64_000, 96_000, 128_000],
    };
    let dred_durations: &[i32] = match matrix {
        MatrixMode::Quick => &[5, 10],
        MatrixMode::Full => &[2, 5, 10, 20],
    };
    kinds.extend(iproduct!(dred_bitrates.iter(), dred_durations.iter()).map(
        |(&bitrate, &dred_duration)| TestKind::ParityEncodeDred {
            bitrate,
            dred_duration,
        },
    ));

    let dnn_sample_rates: &[SampleRate] = match matrix {
        MatrixMode::Quick => &[SampleRate::R48000, SampleRate::R16000],
        MatrixMode::Full => &[
            SampleRate::R48000,
            SampleRate::R24000,
            SampleRate::R16000,
            SampleRate::R12000,
            SampleRate::R8000,
        ],
    };
    let dnn_complexities: &[Complexity] = match matrix {
        MatrixMode::Quick => &[
            Complexity::C5,
            Complexity::C6,
            Complexity::C7,
            Complexity::C10,
        ],
        MatrixMode::Full => &[
            Complexity::C5,
            Complexity::C6,
            Complexity::C7,
            Complexity::C8,
            Complexity::C9,
            Complexity::C10,
        ],
    };
    kinds.extend(
        iproduct!(
            dnn_sample_rates.iter(),
            [Channels::Mono, Channels::Stereo].iter(),
            dnn_complexities.iter()
        )
        .map(
            |(&sample_rate, &channels, &complexity)| TestKind::ParityDecodeDnn {
                sample_rate,
                channels,
                complexity,
                ignore_extensions,
            },
        ),
    );

    kinds
}

fn build_standard_kinds_classic(
    _args: &Cli,
    run_standard: bool,
    classic_standard_kinds: &[TestKind],
) -> Vec<TestKind> {
    if run_standard {
        classic_standard_kinds.to_vec()
    } else {
        Vec::new()
    }
}

fn build_standard_kinds_qext(
    args: &Cli,
    run_standard: bool,
    _unused: &[TestKind],
) -> Vec<TestKind> {
    if run_standard && matches!(args.mode, RunMode::Parity | RunMode::Both) {
        vec![TestKind::ParityDecode {
            sample_rate: SampleRate::R96000,
            channels: Channels::Stereo,
            ignore_extensions: args.ignore_extensions,
        }]
    } else {
        Vec::new()
    }
}

fn build_standard_kinds_dred_opus(
    args: &Cli,
    run_standard: bool,
    _unused: &[TestKind],
) -> Vec<TestKind> {
    if run_standard && matches!(args.mode, RunMode::Compliance | RunMode::Both) {
        vec![TestKind::ComplianceDecode {
            sample_rate: SampleRate::R16000,
            channels: Channels::Mono,
            ignore_extensions: args.ignore_extensions,
        }]
    } else {
        Vec::new()
    }
}

fn suite_supported(suite: VectorSuite) -> bool {
    match suite {
        VectorSuite::Classic | VectorSuite::Multistream | VectorSuite::Projection => true,
        VectorSuite::Qext | VectorSuite::QextFuzz => cfg!(feature = "qext"),
        // DRED suites require deep PLC + built-in weights for decoder-side DNN paths.
        VectorSuite::DredOpus => cfg!(all(feature = "deep-plc", feature = "builtin-weights")),
    }
}

fn build_standard_kinds_multistream(
    args: &Cli,
    run_standard: bool,
    _unused: &[TestKind],
) -> Vec<TestKind> {
    if run_standard && matches!(args.mode, RunMode::Parity | RunMode::Both) {
        vec![TestKind::ParityMultistream {
            ignore_extensions: args.ignore_extensions,
            matrix: args.matrix,
        }]
    } else {
        Vec::new()
    }
}

fn build_standard_kinds_projection(
    args: &Cli,
    run_standard: bool,
    _unused: &[TestKind],
) -> Vec<TestKind> {
    if run_standard && matches!(args.mode, RunMode::Parity | RunMode::Both) {
        vec![TestKind::ParityProjection {
            matrix: args.matrix,
        }]
    } else {
        Vec::new()
    }
}

fn build_suite_kinds(
    suite_definition: SuiteDefinition,
    args: &Cli,
    run_standard: bool,
    classic_standard_kinds: &[TestKind],
    dnn_kinds: &[TestKind],
) -> Vec<TestKind> {
    let mut suite_kinds =
        (suite_definition.build_standard_kinds)(args, run_standard, classic_standard_kinds);
    if (args.dnn || args.dnn_only) && suite_definition.include_dnn_kinds {
        suite_kinds.extend(dnn_kinds.iter().copied());
    }
    suite_kinds
}

fn pcm_i16_diff_stats(lhs: &[u8], rhs: &[u8]) -> Option<(i32, f64)> {
    if lhs.len() != rhs.len() || !lhs.len().is_multiple_of(2) {
        return None;
    }

    let mut max_abs_diff = 0i32;
    let mut sum_abs_diff = 0f64;
    let mut count = 0usize;

    for (l, r) in lhs.chunks_exact(2).zip(rhs.chunks_exact(2)) {
        let l = i16::from_le_bytes([l[0], l[1]]) as i32;
        let r = i16::from_le_bytes([r[0], r[1]]) as i32;
        let diff = (l - r).abs();
        max_abs_diff = max_abs_diff.max(diff);
        sum_abs_diff += diff as f64;
        count += 1;
    }

    if count == 0 {
        Some((0, 0.0))
    } else {
        Some((max_abs_diff, sum_abs_diff / count as f64))
    }
}

fn pcm_i16_slice_diff_stats(lhs: &[i16], rhs: &[i16]) -> Option<(i32, f64)> {
    if lhs.len() != rhs.len() {
        return None;
    }
    let mut max_abs_diff = 0i32;
    let mut sum_abs_diff = 0f64;
    for (&l, &r) in lhs.iter().zip(rhs.iter()) {
        let diff = (l as i32 - r as i32).abs();
        max_abs_diff = max_abs_diff.max(diff);
        sum_abs_diff += diff as f64;
    }
    if lhs.is_empty() {
        Some((0, 0.0))
    } else {
        Some((max_abs_diff, sum_abs_diff / lhs.len() as f64))
    }
}

fn first_mux_packet_diff(upstream: &[u8], rust: &[u8]) -> Option<String> {
    let mut upos = 0usize;
    let mut rpos = 0usize;
    let mut packet = 0usize;

    while upos + 8 <= upstream.len() && rpos + 8 <= rust.len() {
        let upstream_len = i32::from_be_bytes([
            upstream[upos],
            upstream[upos + 1],
            upstream[upos + 2],
            upstream[upos + 3],
        ]);
        let rust_len =
            i32::from_be_bytes([rust[rpos], rust[rpos + 1], rust[rpos + 2], rust[rpos + 3]]);
        let upstream_range = u32::from_be_bytes([
            upstream[upos + 4],
            upstream[upos + 5],
            upstream[upos + 6],
            upstream[upos + 7],
        ]);
        let rust_range = u32::from_be_bytes([
            rust[rpos + 4],
            rust[rpos + 5],
            rust[rpos + 6],
            rust[rpos + 7],
        ]);

        if upstream_len != rust_len {
            return Some(format!(
                "pkt={} len upstream/rust={}/{}",
                packet, upstream_len, rust_len
            ));
        }
        if upstream_range != rust_range {
            return Some(format!(
                "pkt={} range upstream/rust={:#010x}/{:#010x}",
                packet, upstream_range, rust_range
            ));
        }
        if upstream_len <= 0 {
            return Some(format!("pkt={} invalid length={}", packet, upstream_len));
        }
        let payload_len = upstream_len as usize;
        if upos + 8 + payload_len > upstream.len() || rpos + 8 + payload_len > rust.len() {
            return Some(format!(
                "pkt={} truncated payload len={} upstream_rem={} rust_rem={}",
                packet,
                payload_len,
                upstream.len().saturating_sub(upos + 8),
                rust.len().saturating_sub(rpos + 8)
            ));
        }

        let upstream_payload = &upstream[upos + 8..upos + 8 + payload_len];
        let rust_payload = &rust[rpos + 8..rpos + 8 + payload_len];
        if upstream_payload != rust_payload {
            let first_byte = upstream_payload
                .iter()
                .zip(rust_payload.iter())
                .position(|(u, r)| u != r)
                .unwrap_or(0);
            return Some(format!(
                "pkt={} byte={} upstream/rust={:#04x}/{:#04x}",
                packet, first_byte, upstream_payload[first_byte], rust_payload[first_byte]
            ));
        }

        upos += 8 + payload_len;
        rpos += 8 + payload_len;
        packet += 1;
    }

    if upos != upstream.len() || rpos != rust.len() {
        return Some(format!(
            "container length mismatch upstream/rust={}/{} parsed_upstream/rust={}/{}",
            upstream.len(),
            rust.len(),
            upos,
            rpos
        ));
    }

    None
}

fn dred_compare_reference(reference_mono_16k: &[u8]) -> Vec<u8> {
    assert!(
        reference_mono_16k.len().is_multiple_of(2),
        "DRED reference PCM must be 16-bit mono"
    );
    // `opus_compare` expects the reference at 48 kHz stereo and the tested signal
    // at the requested output rate/channels. DRED refs are 16 kHz mono, so we
    // synthesize a reference stream by 3x sample replication and mono->stereo copy.
    let mut out = Vec::with_capacity(reference_mono_16k.len() * 6);
    for sample in reference_mono_16k.chunks_exact(2) {
        for _ in 0..3 {
            out.extend_from_slice(sample);
            out.extend_from_slice(sample);
        }
    }
    out
}

fn run_test(
    test_vector: &TestVector,
    test_kind: TestKind,
    dump_directory: Option<&Path>,
    strict_bitexact: bool,
) -> Result<TestResult, Error> {
    match test_kind {
        TestKind::ParityDecode {
            sample_rate,
            channels,
            ignore_extensions,
        } => {
            let decode_args = DecodeArgs {
                sample_rate,
                channels,
                options: CommonOptions {
                    ignore_extensions,
                    ..Default::default()
                },
                complexity: None,
            };
            let no_dnn = DnnOptions::default();

            let upstream_decoded = opus_demo_decode(
                OpusBackend::Upstream,
                &test_vector.encoded,
                decode_args,
                &no_dnn,
            )?;
            let rust_decoded = opus_demo_decode(
                OpusBackend::Rust,
                &test_vector.encoded,
                decode_args,
                &no_dnn,
            )?;

            if let Some(dump_directory) = dump_directory {
                let name_base = format!(
                    "{}_dec_{}_{}_{}",
                    test_vector.suite.as_str(),
                    test_vector.name,
                    usize::from(sample_rate),
                    match channels {
                        Channels::Mono => "mono",
                        Channels::Stereo => "stereo",
                    }
                );

                write_file(
                    dump_directory.join(format!("{}_upstream.dec", name_base)),
                    &upstream_decoded,
                )?;
                write_file(
                    dump_directory.join(format!("{}_rust.dec", name_base)),
                    &rust_decoded,
                )?;
            }

            if upstream_decoded == rust_decoded {
                Ok(TestResult::pass("exact decoded audio"))
            } else {
                Ok(TestResult::fail("different decoded audio"))
            }
        }
        TestKind::ComplianceDecode {
            sample_rate,
            channels,
            ignore_extensions,
        } => {
            let reference = match channels {
                Channels::Mono => test_vector
                    .decoded_mono
                    .as_deref()
                    .ok_or("missing compliance mono reference"),
                Channels::Stereo => test_vector
                    .decoded_stereo
                    .as_deref()
                    .ok_or("missing compliance stereo reference"),
            };
            let true_ref = match reference {
                Ok(v) => v,
                Err(reason) => return Ok(TestResult::skip(reason)),
            };

            let decode_args = DecodeArgs {
                sample_rate,
                channels,
                options: CommonOptions {
                    ignore_extensions,
                    ..Default::default()
                },
                complexity: None,
            };
            let no_dnn = DnnOptions::default();

            let rust_decoded = opus_demo_decode(
                OpusBackend::Rust,
                &test_vector.encoded,
                decode_args,
                &no_dnn,
            )?;

            if test_vector.suite == VectorSuite::DredOpus {
                if !matches!(channels, Channels::Mono) || usize::from(sample_rate) != 16_000 {
                    return Ok(TestResult::skip(
                        "dred-opus compliance expects mono 16k decode configuration",
                    ));
                }
                if !rust_decoded.len().is_multiple_of(2) || !true_ref.len().is_multiple_of(2) {
                    return Ok(TestResult::fail(
                        "invalid PCM byte alignment for dred-opus comparison",
                    ));
                }

                let upstream_decoded = opus_demo_decode(
                    OpusBackend::Upstream,
                    &test_vector.encoded,
                    decode_args,
                    &no_dnn,
                )?;
                if !upstream_decoded.len().is_multiple_of(2) {
                    return Ok(TestResult::fail(
                        "invalid upstream PCM byte alignment for dred-opus comparison",
                    ));
                }

                let ref_samples = true_ref.len() / 2;
                let rust_samples = rust_decoded.len() / 2;
                let upstream_samples = upstream_decoded.len() / 2;
                let max_extra_samples = 320usize;

                if rust_samples < ref_samples || upstream_samples < ref_samples {
                    return Ok(TestResult::fail(format!(
                        "decoded audio too short for dred-opus reference: rust/upstream/ref={}/{}/{} samples",
                        rust_samples, upstream_samples, ref_samples
                    )));
                }
                if rust_samples > ref_samples + max_extra_samples
                    || upstream_samples > ref_samples + max_extra_samples
                {
                    return Ok(TestResult::fail(format!(
                        "decoded audio too long for dred-opus reference: rust/upstream/ref={}/{}/{} samples",
                        rust_samples, upstream_samples, ref_samples
                    )));
                }

                let compare_ref = dred_compare_reference(true_ref);
                let rust_trimmed = &rust_decoded[..ref_samples * 2];
                let upstream_trimmed = &upstream_decoded[..ref_samples * 2];
                let params = CompareParams {
                    sample_rate,
                    channels,
                };
                let cmp_rust = match opus_compare(params, &compare_ref, rust_trimmed) {
                    Ok(cmp) => cmp,
                    Err(err) => {
                        return Ok(TestResult::fail(format!("comparing rust output: {err}")));
                    }
                };
                let cmp_upstream = match opus_compare(params, &compare_ref, upstream_trimmed) {
                    Ok(cmp) => cmp,
                    Err(err) => {
                        return Ok(TestResult::fail(format!(
                            "comparing upstream output: {err}"
                        )));
                    }
                };

                if let Some(dump_directory) = dump_directory {
                    let name_base = format!(
                        "{}_cmp_{}_{}_{}",
                        test_vector.suite.as_str(),
                        test_vector.name,
                        usize::from(sample_rate),
                        "mono"
                    );
                    write_file(
                        dump_directory.join(format!("{}_rust.dec", name_base)),
                        &rust_decoded,
                    )?;
                    write_file(
                        dump_directory.join(format!("{}_upstream.dec", name_base)),
                        &upstream_decoded,
                    )?;
                }

                let max_quality_drop = 64.0;
                let pass = cmp_rust.quality + max_quality_drop >= cmp_upstream.quality;
                let detail = format!(
                    "quality rust/upstream={:.2}%/{:.2}% (delta={:.2}, max_drop={:.2}) rust/upstream/ref_samples={}/{}/{}",
                    cmp_rust.quality,
                    cmp_upstream.quality,
                    cmp_rust.quality - cmp_upstream.quality,
                    max_quality_drop,
                    rust_samples,
                    upstream_samples,
                    ref_samples
                );
                if pass {
                    return Ok(TestResult::pass(detail));
                }
                return Ok(TestResult::fail(detail));
            }

            if let Some(dump_directory) = dump_directory {
                let name_base = format!(
                    "{}_cmp_{}_{}_{}",
                    test_vector.suite.as_str(),
                    test_vector.name,
                    usize::from(sample_rate),
                    match channels {
                        Channels::Mono => "mono",
                        Channels::Stereo => "stereo",
                    }
                );

                write_file(
                    dump_directory.join(format!("{}_rust.dec", name_base)),
                    &rust_decoded,
                )?;
            }

            let params = CompareParams {
                sample_rate,
                channels,
            };
            let cmp = match opus_compare(params, true_ref, &rust_decoded) {
                Ok(cmp) => cmp,
                Err(err) => return Ok(TestResult::fail(format!("comparing: {err}"))),
            };
            let pass = cmp.is_success();
            let detail = format!("quality={:.2}%", cmp.quality);

            if pass {
                Ok(TestResult::pass(detail))
            } else {
                Ok(TestResult::fail(detail))
            }
        }
        TestKind::ParityEncode {
            bitrate,
            application,
            frame_size,
        } => {
            let Some(true_decoded) = test_vector.decoded_stereo.as_deref() else {
                return Ok(TestResult::skip(
                    "missing stereo reference PCM for encode parity",
                ));
            };

            let encode_args = EncodeArgs {
                application,
                sample_rate: SampleRate::R48000,
                channels: Channels::Stereo,
                bitrate,
                options: EncoderOptions {
                    framesize: frame_size,
                    ..Default::default()
                },
            };
            let decode_args = DecodeArgs {
                sample_rate: SampleRate::R48000,
                channels: Channels::Stereo,
                options: Default::default(),
                complexity: None,
            };
            let no_dnn = DnnOptions::default();

            let (upstream_encoded, pre_skip) =
                opus_demo_encode(OpusBackend::Upstream, true_decoded, encode_args, &no_dnn)?;
            let (rust_encoded, rust_pre_skip) =
                opus_demo_encode(OpusBackend::Rust, true_decoded, encode_args, &no_dnn)?;

            if rust_pre_skip != pre_skip {
                return Ok(TestResult::fail(format!(
                    "different pre-skip: rust={} upstream={}",
                    rust_pre_skip, pre_skip
                )));
            }

            if let Some(dump_directory) = dump_directory {
                let name_base = format!(
                    "{}_enc_{}_{}_{}_{}",
                    test_vector.suite.as_str(),
                    test_vector.name,
                    bitrate,
                    app_label(application),
                    frame_size_label(frame_size)
                );

                write_file(
                    dump_directory.join(format!("{}_upstream.enc", name_base)),
                    &upstream_encoded,
                )?;
                write_file(
                    dump_directory.join(format!("{}_rust.enc", name_base)),
                    &rust_encoded,
                )?;

                let upstream_decoded = opus_demo_decode(
                    OpusBackend::Upstream,
                    &upstream_encoded,
                    decode_args,
                    &no_dnn,
                )?;
                let rust_decoded =
                    opus_demo_decode(OpusBackend::Upstream, &rust_encoded, decode_args, &no_dnn)?;

                write_file(
                    dump_directory.join(format!("{}_upstream.dec", name_base)),
                    &upstream_decoded,
                )?;
                write_file(
                    dump_directory.join(format!("{}_rust.dec", name_base)),
                    &rust_decoded,
                )?;
            }

            if upstream_encoded == rust_encoded {
                Ok(TestResult::pass("exact bitstream"))
            } else {
                let detail = first_mux_packet_diff(&upstream_encoded, &rust_encoded).map_or_else(
                    || "different bitstream".to_string(),
                    |d| format!("different bitstream: {d}"),
                );
                Ok(TestResult::fail(detail))
            }
        }
        TestKind::ParityEncodeDred {
            bitrate,
            dred_duration,
        } => {
            let Some(true_decoded) = test_vector.decoded_stereo.as_deref() else {
                return Ok(TestResult::skip(
                    "missing stereo reference PCM for DRED encode parity",
                ));
            };

            let encode_args = EncodeArgs {
                application: Application::Audio,
                sample_rate: SampleRate::R48000,
                channels: Channels::Stereo,
                bitrate,
                options: EncoderOptions {
                    dred_duration,
                    ..Default::default()
                },
            };
            let dnn = DnnOptions::default();

            let (upstream_encoded, pre_skip) =
                opus_demo_encode(OpusBackend::Upstream, true_decoded, encode_args, &dnn)?;
            let (rust_encoded, rust_pre_skip) =
                opus_demo_encode(OpusBackend::Rust, true_decoded, encode_args, &dnn)?;

            if rust_pre_skip != pre_skip {
                return Ok(TestResult::fail(format!(
                    "different pre-skip: rust={} upstream={}",
                    rust_pre_skip, pre_skip
                )));
            }

            if let Some(dump_directory) = dump_directory {
                let name_base = format!(
                    "{}_dred_enc_{}_{}_d{}",
                    test_vector.suite.as_str(),
                    test_vector.name,
                    bitrate,
                    dred_duration
                );
                write_file(
                    dump_directory.join(format!("{}_upstream.enc", name_base)),
                    &upstream_encoded,
                )?;
                write_file(
                    dump_directory.join(format!("{}_rust.enc", name_base)),
                    &rust_encoded,
                )?;
            }

            if upstream_encoded == rust_encoded {
                Ok(TestResult::pass("exact bitstream"))
            } else {
                let detail = first_mux_packet_diff(&upstream_encoded, &rust_encoded).map_or_else(
                    || "different bitstream".to_string(),
                    |d| format!("different bitstream: {d}"),
                );
                Ok(TestResult::fail(detail))
            }
        }
        TestKind::ParityDecodeDnn {
            sample_rate,
            channels,
            complexity,
            ignore_extensions,
        } => {
            let decode_args = DecodeArgs {
                sample_rate,
                channels,
                options: CommonOptions {
                    ignore_extensions,
                    ..Default::default()
                },
                complexity: Some(complexity),
            };
            let dnn = DnnOptions::default();

            let upstream_decoded = opus_demo_decode(
                OpusBackend::Upstream,
                &test_vector.encoded,
                decode_args,
                &dnn,
            )?;
            let rust_decoded =
                opus_demo_decode(OpusBackend::Rust, &test_vector.encoded, decode_args, &dnn)?;

            if let Some(dump_directory) = dump_directory {
                let name_base = format!(
                    "{}_dnn_dec_{}_{}_{}_c{}",
                    test_vector.suite.as_str(),
                    test_vector.name,
                    usize::from(sample_rate),
                    match channels {
                        Channels::Mono => "mono",
                        Channels::Stereo => "stereo",
                    },
                    i32::from(complexity)
                );

                write_file(
                    dump_directory.join(format!("{}_upstream.dec", name_base)),
                    &upstream_decoded,
                )?;
                write_file(
                    dump_directory.join(format!("{}_rust.dec", name_base)),
                    &rust_decoded,
                )?;
            }

            if upstream_decoded == rust_decoded {
                Ok(TestResult::pass("exact decoded audio"))
            } else {
                Ok(TestResult::fail("different decoded audio"))
            }
        }
        TestKind::ParityMultistream {
            ignore_extensions,
            matrix,
        } => {
            let Some(multistream_case) = test_vector.multistream_case.as_ref() else {
                return Ok(TestResult::skip("missing multistream vector definition"));
            };
            if matches!(matrix, MatrixMode::Quick) && multistream_case.full_only {
                return Ok(TestResult::skip(
                    "multistream stress vector (enabled in --matrix full)",
                ));
            }

            let encode_args = multistream_case.encode_args.clone();
            let decode_args = MultistreamDecodeArgs {
                sample_rate: encode_args.sample_rate,
                layout: encode_args.layout.clone(),
                options: CommonOptions {
                    ignore_extensions,
                    ..Default::default()
                },
                complexity: None,
            };

            let (upstream_encoded, upstream_pre_skip) = opus_demo_encode_multistream(
                OpusBackend::Upstream,
                &multistream_case.pcm,
                encode_args.clone(),
            )?;
            let (rust_encoded, rust_pre_skip) = opus_demo_encode_multistream(
                OpusBackend::Rust,
                &multistream_case.pcm,
                encode_args.clone(),
            )?;

            if rust_pre_skip != upstream_pre_skip {
                return Ok(TestResult::fail(format!(
                    "different pre-skip: rust={} upstream={}",
                    rust_pre_skip, upstream_pre_skip
                )));
            }
            let bitstream_exact = upstream_encoded == rust_encoded;
            let first_mismatch_byte = upstream_encoded
                .iter()
                .zip(rust_encoded.iter())
                .position(|(a, b)| a != b)
                .or_else(|| {
                    if upstream_encoded.len() != rust_encoded.len() {
                        Some(upstream_encoded.len().min(rust_encoded.len()))
                    } else {
                        None
                    }
                });
            let mut bit_mismatch_bytes = upstream_encoded
                .iter()
                .zip(rust_encoded.iter())
                .filter(|(a, b)| a != b)
                .count();
            bit_mismatch_bytes += upstream_encoded.len().abs_diff(rust_encoded.len());

            let upstream_decoded = opus_demo_decode_multistream(
                OpusBackend::Upstream,
                &upstream_encoded,
                decode_args.clone(),
            )?;
            let rust_decoded = opus_demo_decode_multistream(
                OpusBackend::Rust,
                &upstream_encoded,
                decode_args.clone(),
            )?;
            if upstream_decoded != rust_decoded {
                let Some((max_diff, mean_diff)) =
                    pcm_i16_diff_stats(&upstream_decoded, &rust_decoded)
                else {
                    return Ok(TestResult::fail(
                        "decoded size mismatch on upstream multistream bitstream",
                    ));
                };
                if max_diff > 512 {
                    return Ok(TestResult::fail(format!(
                        "decoded mismatch on upstream multistream bitstream: max_diff={} mean_diff={:.2}",
                        max_diff, mean_diff
                    )));
                }
            }

            let upstream_decoded_from_rust = opus_demo_decode_multistream(
                OpusBackend::Upstream,
                &rust_encoded,
                decode_args.clone(),
            )?;
            let rust_decoded_from_rust =
                opus_demo_decode_multistream(OpusBackend::Rust, &rust_encoded, decode_args)?;
            if upstream_decoded_from_rust != rust_decoded_from_rust {
                let Some((max_diff, mean_diff)) =
                    pcm_i16_diff_stats(&upstream_decoded_from_rust, &rust_decoded_from_rust)
                else {
                    return Ok(TestResult::fail(
                        "decoded size mismatch on rust multistream bitstream",
                    ));
                };
                if max_diff > 512 {
                    return Ok(TestResult::fail(format!(
                        "decoded mismatch on rust multistream bitstream: max_diff={} mean_diff={:.2}",
                        max_diff, mean_diff
                    )));
                }
            }

            if let Some(dump_directory) = dump_directory {
                let name_base = format!("{}_ms_{}", test_vector.suite.as_str(), test_vector.name);
                write_file(
                    dump_directory.join(format!("{}_upstream.enc", name_base)),
                    &upstream_encoded,
                )?;
                write_file(
                    dump_directory.join(format!("{}_rust.enc", name_base)),
                    &rust_encoded,
                )?;
                write_file(
                    dump_directory.join(format!("{}_upstream.dec", name_base)),
                    &upstream_decoded,
                )?;
                write_file(
                    dump_directory.join(format!("{}_rust.dec", name_base)),
                    &rust_decoded,
                )?;
            }

            let (max_diff_up, mean_diff_up) =
                pcm_i16_diff_stats(&upstream_decoded, &rust_decoded).unwrap_or((0, 0.0));
            let (max_diff_rust, mean_diff_rust) =
                pcm_i16_diff_stats(&upstream_decoded_from_rust, &rust_decoded_from_rust)
                    .unwrap_or((0, 0.0));

            let mismatch_detail = if bitstream_exact {
                "bit_mismatch_bytes=0".to_string()
            } else {
                match first_mismatch_byte {
                    Some(byte) => format!(
                        "bit_mismatch_bytes={} first_mismatch_byte={}",
                        bit_mismatch_bytes, byte
                    ),
                    None => format!("bit_mismatch_bytes={}", bit_mismatch_bytes),
                }
            };

            let detail = format!(
                "decoder parity on both bitstreams; bitexact={} {} bytes(upstream/rust)={}/{} diff_up(max/mean)={}/{:.2} diff_rust(max/mean)={}/{:.2}",
                bitstream_exact,
                mismatch_detail,
                upstream_encoded.len(),
                rust_encoded.len(),
                max_diff_up,
                mean_diff_up,
                max_diff_rust,
                mean_diff_rust
            );

            if strict_bitexact && !bitstream_exact {
                Ok(TestResult::fail(format!("strict-bitexact: {detail}")))
            } else {
                Ok(TestResult::pass(detail))
            }
        }
        #[allow(unsafe_code, reason = "calls the C reference library")]
        TestKind::ParityProjection { matrix } => {
            let Some(projection_case) = test_vector.projection_case.as_ref() else {
                return Ok(TestResult::skip("missing projection vector definition"));
            };
            if matches!(matrix, MatrixMode::Quick) && projection_case.full_only {
                return Ok(TestResult::skip(
                    "projection stress vector (enabled in --matrix full)",
                ));
            }
            if !projection_case.pcm.len().is_multiple_of(2) {
                return Ok(TestResult::fail("projection PCM must be 16-bit LE"));
            }

            let frame_size = projection_case
                .frame_size
                .samples_for_rate(projection_case.sample_rate);
            let channels = projection_case.channels as usize;
            let samples_per_packet = frame_size * channels;
            if samples_per_packet == 0 {
                return Ok(TestResult::fail("invalid projection packet geometry"));
            }

            let pcm_i16 = projection_case
                .pcm
                .chunks_exact(2)
                .map(|s| i16::from_le_bytes([s[0], s[1]]))
                .collect::<Vec<_>>();
            if pcm_i16.len() != samples_per_packet * projection_case.packet_count {
                return Ok(TestResult::fail(format!(
                    "projection PCM size mismatch: got={} expected={}",
                    pcm_i16.len(),
                    samples_per_packet * projection_case.packet_count
                )));
            }

            let Ok(opus_sample_rate) =
                OpusSampleRate::try_from(usize::from(projection_case.sample_rate) as i32)
            else {
                return Ok(TestResult::fail(
                    "projection sample rate is not an Opus rate",
                ));
            };

            let mut c_enc: *mut c_void = ptr::null_mut();
            let mut c_dec_upstream: *mut c_void = ptr::null_mut();
            let mut c_dec_rust: *mut c_void = ptr::null_mut();

            let result = (|| -> Result<TestResult, Error> {
                let mut c_streams = -1i32;
                let mut c_coupled = -1i32;
                let mut c_error = 0i32;
                // SAFETY: C validates the channel count and the mapping family, and the pointers
                // are to live locals it writes.
                c_enc = unsafe {
                    opus_projection_ambisonics_encoder_create(
                        usize::from(projection_case.sample_rate) as i32,
                        projection_case.channels,
                        3,
                        &mut c_streams,
                        &mut c_coupled,
                        OPUS_APPLICATION_AUDIO,
                        &mut c_error,
                    )
                };
                if c_enc.is_null() {
                    return Ok(TestResult::fail(format!(
                        "C projection encoder create failed: {c_error}"
                    )));
                }

                let Ok(channels_u8) = u8::try_from(projection_case.channels) else {
                    return Ok(TestResult::fail("projection channel count out of range"));
                };
                let mut rust_enc = match projection::Encoder::new(
                    opus_sample_rate,
                    channels_u8,
                    MappingFamily::AmbisonicsProjection,
                    OpusApplication::Audio,
                ) {
                    Ok(enc) => enc,
                    Err(err) => {
                        return Ok(TestResult::fail(format!(
                            "Rust projection encoder create failed: {err}"
                        )));
                    }
                };

                let rust_streams = rust_enc.layout().streams() as i32;
                let rust_coupled = rust_enc.layout().coupled_streams() as i32;
                if rust_streams != c_streams || rust_coupled != c_coupled {
                    return Ok(TestResult::fail(format!(
                        "stream topology mismatch rust=({rust_streams},{rust_coupled}) c=({c_streams},{c_coupled})"
                    )));
                }

                let Ok(bitrate) = OpusBitrate::try_from(projection_case.bitrate as i32) else {
                    return Ok(TestResult::fail("projection bitrate out of range"));
                };
                rust_enc.set_bitrate(bitrate);
                // SAFETY: `c_enc` is a live C projection encoder, and this request reads exactly
                // one `opus_int32`.
                let c_ret = unsafe {
                    opus_projection_encoder_ctl(
                        c_enc,
                        OPUS_SET_BITRATE_REQUEST,
                        projection_case.bitrate as i32,
                    )
                };
                if c_ret != 0 {
                    return Ok(TestResult::fail(format!(
                        "C projection set bitrate failed: {c_ret}"
                    )));
                }

                let mut demix_size = 0i32;
                // SAFETY: `c_enc` is a live C projection encoder, and this request writes exactly
                // one `opus_int32` into the live local `demix_size`.
                let c_ret = unsafe {
                    opus_projection_encoder_ctl(
                        c_enc,
                        OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST,
                        &mut demix_size,
                    )
                };
                if c_ret != 0 || demix_size <= 0 {
                    return Ok(TestResult::fail(format!(
                        "C projection get matrix size failed: ret={c_ret} size={demix_size}"
                    )));
                }
                let mut demix = vec![0u8; demix_size as usize];
                // SAFETY: `c_enc` is a live C projection encoder, and this request writes the
                // matrix only if `demix_size`, the length of `demix`, is its exact size.
                let c_ret = unsafe {
                    opus_projection_encoder_ctl(
                        c_enc,
                        OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
                        demix.as_mut_ptr(),
                        demix_size,
                    )
                };
                if c_ret != 0 {
                    return Ok(TestResult::fail(format!(
                        "C projection get matrix failed: {c_ret}"
                    )));
                }

                let (Ok(streams), Ok(coupled)) = (u8::try_from(c_streams), u8::try_from(c_coupled))
                else {
                    return Ok(TestResult::fail("C projection stream counts out of range"));
                };
                let mapping: Vec<u8> = (0..channels_u8).collect();
                let layout = match Layout::new(streams, coupled, &mapping) {
                    Ok(layout) => layout,
                    Err(err) => {
                        return Ok(TestResult::fail(format!(
                            "projection layout invalid: {err}"
                        )));
                    }
                };
                let matrix = DemixingMatrix::new(&demix, 0);
                let mut rust_dec_upstream =
                    match projection::Decoder::new(opus_sample_rate, &layout, &matrix) {
                        Ok(dec) => dec,
                        Err(err) => {
                            return Ok(TestResult::fail(format!(
                                "Rust projection decoder create failed: {err}"
                            )));
                        }
                    };
                let mut rust_dec_rust =
                    match projection::Decoder::new(opus_sample_rate, &layout, &matrix) {
                        Ok(dec) => dec,
                        Err(err) => {
                            return Ok(TestResult::fail(format!(
                                "Rust projection decoder create failed: {err}"
                            )));
                        }
                    };

                let mut c_error = 0i32;
                // SAFETY: C only reads `demix`, for the `demix_size` bytes given here, and writes
                // its status into the live local `c_error`.
                c_dec_upstream = unsafe {
                    opus_projection_decoder_create(
                        usize::from(projection_case.sample_rate) as i32,
                        projection_case.channels,
                        c_streams,
                        c_coupled,
                        demix.as_mut_ptr(),
                        demix_size,
                        &mut c_error,
                    )
                };
                if c_dec_upstream.is_null() {
                    return Ok(TestResult::fail(format!(
                        "C projection decoder create failed: {c_error}"
                    )));
                }
                // SAFETY: C only reads `demix`, for the `demix_size` bytes given here, and writes
                // its status into the live local `c_error`.
                c_dec_rust = unsafe {
                    opus_projection_decoder_create(
                        usize::from(projection_case.sample_rate) as i32,
                        projection_case.channels,
                        c_streams,
                        c_coupled,
                        demix.as_mut_ptr(),
                        demix_size,
                        &mut c_error,
                    )
                };
                if c_dec_rust.is_null() {
                    return Ok(TestResult::fail(format!(
                        "C projection decoder create failed: {c_error}"
                    )));
                }

                let mut bitstream_exact = true;
                let mut bitstream_mismatch_packets = 0usize;
                let mut first_mismatch_packet: Option<usize> = None;
                let mut first_mismatch_byte: Option<usize> = None;
                let mut max_diff_upstream = 0i32;
                let mut max_diff_rust = 0i32;
                let mut sum_diff_upstream = 0f64;
                let mut sum_diff_rust = 0f64;
                let mut diff_samples_upstream = 0usize;
                let mut diff_samples_rust = 0usize;
                let mut upstream_total_bytes = 0usize;
                let mut rust_total_bytes = 0usize;

                let mut upstream_dump = Vec::new();
                let mut rust_dump = Vec::new();
                let mut upstream_decode_dump = Vec::new();
                let mut rust_decode_dump = Vec::new();

                for packet_idx in 0..projection_case.packet_count {
                    let offset = packet_idx * samples_per_packet;
                    let frame = &pcm_i16[offset..offset + samples_per_packet];

                    let mut upstream_packet = vec![0u8; 4000];
                    // SAFETY: `c_enc` is a live C projection encoder, `frame` holds the
                    // `frame_size` samples per channel C reads, and `upstream_packet` is writable
                    // for its whole length.
                    let upstream_len = unsafe {
                        opus_projection_encode(
                            c_enc,
                            frame.as_ptr(),
                            frame_size as i32,
                            upstream_packet.as_mut_ptr(),
                            upstream_packet.len() as i32,
                        )
                    };
                    if upstream_len <= 0 {
                        return Ok(TestResult::fail(format!(
                            "C projection encode failed at packet {packet_idx}: {upstream_len}"
                        )));
                    }
                    upstream_packet.truncate(upstream_len as usize);
                    upstream_total_bytes += upstream_packet.len();

                    let mut rust_packet = vec![0u8; 4000];
                    let rust_len = match rust_enc.encode(frame, &mut rust_packet) {
                        Ok(v) => v as i32,
                        Err(e) => {
                            return Ok(TestResult::fail(format!(
                                "Rust projection encode failed at packet {packet_idx}: {:?}",
                                e
                            )));
                        }
                    };
                    rust_packet.truncate(rust_len as usize);
                    rust_total_bytes += rust_packet.len();

                    if upstream_packet != rust_packet {
                        bitstream_exact = false;
                        bitstream_mismatch_packets += 1;
                        if first_mismatch_packet.is_none() {
                            first_mismatch_packet = Some(packet_idx);
                            first_mismatch_byte = upstream_packet
                                .iter()
                                .zip(rust_packet.iter())
                                .position(|(a, b)| a != b)
                                .or_else(|| {
                                    if upstream_packet.len() != rust_packet.len() {
                                        Some(upstream_packet.len().min(rust_packet.len()))
                                    } else {
                                        None
                                    }
                                });
                        }
                    }

                    let mut c_out_upstream = vec![0i16; samples_per_packet];
                    // SAFETY: `c_dec_upstream` is a live C projection decoder, `upstream_packet`
                    // holds `upstream_len` bytes, and `c_out_upstream` has room for `frame_size`
                    // samples per channel.
                    let c_ret = unsafe {
                        opus_projection_decode(
                            c_dec_upstream,
                            upstream_packet.as_ptr(),
                            upstream_len,
                            c_out_upstream.as_mut_ptr(),
                            frame_size as i32,
                            0,
                        )
                    };
                    let mut rust_out_upstream = vec![0i16; samples_per_packet];
                    let rust_ret = match rust_dec_upstream
                        .decode(Input::Packet(&upstream_packet), &mut rust_out_upstream)
                    {
                        Ok(v) => v as i32,
                        Err(e) => i32::from(e),
                    };
                    if c_ret <= 0 || rust_ret <= 0 || c_ret != rust_ret {
                        return Ok(TestResult::fail(format!(
                            "decode mismatch on upstream packet {packet_idx}: c={c_ret} rust={rust_ret}"
                        )));
                    }
                    let decoded_samples = c_ret as usize * channels;
                    let Some((packet_max, packet_mean)) = pcm_i16_slice_diff_stats(
                        &c_out_upstream[..decoded_samples],
                        &rust_out_upstream[..decoded_samples],
                    ) else {
                        return Ok(TestResult::fail("invalid upstream decode diff dimensions"));
                    };
                    if packet_max > 1 {
                        return Ok(TestResult::fail(format!(
                            "upstream decode diff too large at packet {packet_idx}: max={packet_max} mean={packet_mean:.3}"
                        )));
                    }
                    max_diff_upstream = max_diff_upstream.max(packet_max);
                    sum_diff_upstream += packet_mean * decoded_samples as f64;
                    diff_samples_upstream += decoded_samples;

                    let mut c_out_rust = vec![0i16; samples_per_packet];
                    // SAFETY: `c_dec_rust` is a live C projection decoder, `rust_packet` holds
                    // `rust_len` bytes, and `c_out_rust` has room for `frame_size` samples per
                    // channel.
                    let c_ret = unsafe {
                        opus_projection_decode(
                            c_dec_rust,
                            rust_packet.as_ptr(),
                            rust_len,
                            c_out_rust.as_mut_ptr(),
                            frame_size as i32,
                            0,
                        )
                    };
                    let mut rust_out_rust = vec![0i16; samples_per_packet];
                    let rust_ret = match rust_dec_rust
                        .decode(Input::Packet(&rust_packet), &mut rust_out_rust)
                    {
                        Ok(v) => v as i32,
                        Err(e) => i32::from(e),
                    };
                    if c_ret <= 0 || rust_ret <= 0 || c_ret != rust_ret {
                        return Ok(TestResult::fail(format!(
                            "decode mismatch on rust packet {packet_idx}: c={c_ret} rust={rust_ret}"
                        )));
                    }
                    let decoded_samples = c_ret as usize * channels;
                    let Some((packet_max, packet_mean)) = pcm_i16_slice_diff_stats(
                        &c_out_rust[..decoded_samples],
                        &rust_out_rust[..decoded_samples],
                    ) else {
                        return Ok(TestResult::fail("invalid rust decode diff dimensions"));
                    };
                    if packet_max > 1 {
                        return Ok(TestResult::fail(format!(
                            "rust decode diff too large at packet {packet_idx}: max={packet_max} mean={packet_mean:.3}"
                        )));
                    }
                    max_diff_rust = max_diff_rust.max(packet_max);
                    sum_diff_rust += packet_mean * decoded_samples as f64;
                    diff_samples_rust += decoded_samples;

                    if dump_directory.is_some() {
                        upstream_dump
                            .extend_from_slice(&(upstream_packet.len() as u16).to_le_bytes());
                        upstream_dump.extend_from_slice(&upstream_packet);
                        rust_dump.extend_from_slice(&(rust_packet.len() as u16).to_le_bytes());
                        rust_dump.extend_from_slice(&rust_packet);
                        for sample in c_out_upstream.iter().take(c_ret as usize * channels) {
                            upstream_decode_dump.extend_from_slice(&sample.to_le_bytes());
                        }
                        for sample in rust_out_upstream.iter().take(rust_ret as usize * channels) {
                            rust_decode_dump.extend_from_slice(&sample.to_le_bytes());
                        }
                    }
                }

                if let Some(dump_directory) = dump_directory {
                    let name_base =
                        format!("{}_proj_{}", test_vector.suite.as_str(), test_vector.name);
                    write_file(
                        dump_directory.join(format!("{}_upstream.enc", name_base)),
                        &upstream_dump,
                    )?;
                    write_file(
                        dump_directory.join(format!("{}_rust.enc", name_base)),
                        &rust_dump,
                    )?;
                    write_file(
                        dump_directory.join(format!("{}_upstream.dec", name_base)),
                        &upstream_decode_dump,
                    )?;
                    write_file(
                        dump_directory.join(format!("{}_rust.dec", name_base)),
                        &rust_decode_dump,
                    )?;
                }

                let mean_diff_upstream = if diff_samples_upstream == 0 {
                    0.0
                } else {
                    sum_diff_upstream / diff_samples_upstream as f64
                };
                let mean_diff_rust = if diff_samples_rust == 0 {
                    0.0
                } else {
                    sum_diff_rust / diff_samples_rust as f64
                };

                let mismatch_detail = if bitstream_exact {
                    "bit_mismatch_packets=0".to_string()
                } else {
                    match (first_mismatch_packet, first_mismatch_byte) {
                        (Some(pkt), Some(byte)) => format!(
                            "bit_mismatch_packets={} first_mismatch_packet={} first_mismatch_byte={}",
                            bitstream_mismatch_packets, pkt, byte
                        ),
                        _ => format!("bit_mismatch_packets={}", bitstream_mismatch_packets),
                    }
                };

                let detail = format!(
                    "projection parity packets={} bitexact={} {} bytes(upstream/rust)={}/{} diff_up(max/mean)={}/{:.3} diff_rust(max/mean)={}/{:.3}",
                    projection_case.packet_count,
                    bitstream_exact,
                    mismatch_detail,
                    upstream_total_bytes,
                    rust_total_bytes,
                    max_diff_upstream,
                    mean_diff_upstream,
                    max_diff_rust,
                    mean_diff_rust
                );

                if strict_bitexact && !bitstream_exact {
                    Ok(TestResult::fail(format!("strict-bitexact: {detail}")))
                } else {
                    Ok(TestResult::pass(detail))
                }
            })();

            if !c_dec_upstream.is_null() {
                // SAFETY: `c_dec_upstream` is a live C projection decoder and is not used again.
                unsafe { opus_projection_decoder_destroy(c_dec_upstream) };
            }
            if !c_dec_rust.is_null() {
                // SAFETY: `c_dec_rust` is a live C projection decoder and is not used again.
                unsafe { opus_projection_decoder_destroy(c_dec_rust) };
            }
            if !c_enc.is_null() {
                // SAFETY: `c_enc` is a live C projection encoder and is not used again.
                unsafe { opus_projection_encoder_destroy(c_enc) };
            }

            result
        }
    }
}

fn json_escape(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(output, "\\u{:04x}", c as u32);
            }
            c => output.push(c),
        }
    }
    output
}

fn write_json_report(
    path: &Path,
    elapsed: Duration,
    results: &[TestExecution],
) -> Result<(), Error> {
    let failed = results
        .iter()
        .filter(|r| r.result.status == TestStatus::Fail)
        .count();
    let skipped = results
        .iter()
        .filter(|r| r.result.status == TestStatus::Skip)
        .count();
    let passed = results.len() - failed - skipped;

    let mut json = String::new();
    let _ = write!(
        json,
        "{{\"elapsed_ms\":{},\"summary\":{{\"passed\":{},\"failed\":{},\"skipped\":{},\"total\":{}}},\"results\":[",
        elapsed.as_millis(),
        passed,
        failed,
        skipped,
        results.len()
    );

    for (index, result) in results.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }

        let _ = write!(
            json,
            "{{\"suite\":\"{}\",\"vector\":\"{}\",\"kind\":\"{}\",\"status\":\"{}\",\"detail\":\"{}\"}}",
            json_escape(result.suite.as_str()),
            json_escape(&result.vector),
            json_escape(&kind_label(result.kind)),
            result.result.status_str(),
            json_escape(&result.result.detail),
        );
    }

    json.push_str("]}");
    write_file(path.to_path_buf(), json.as_bytes())
}

fn should_include_vector_kind(vector: &TestVector, kind: TestKind) -> bool {
    match kind {
        TestKind::ParityMultistream {
            matrix: MatrixMode::Quick,
            ..
        } => vector
            .multistream_case
            .as_ref()
            .map(|case| !case.full_only)
            .unwrap_or(true),
        TestKind::ParityProjection {
            matrix: MatrixMode::Quick,
        } => vector
            .projection_case
            .as_ref()
            .map(|case| !case.full_only)
            .unwrap_or(true),
        _ => true,
    }
}

fn should_include_vector_name(name: &str, filters: &[String]) -> bool {
    filters.is_empty() || filters.iter().any(|f| name.contains(f))
}

fn should_include_kind_name(kind: TestKind, filters: &[String]) -> bool {
    if filters.is_empty() {
        return true;
    }
    let label = kind_label(kind);
    filters.iter().any(|f| label.contains(f))
}

fn main() -> ExitCode {
    let args = Cli::parse();
    match run(&args) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Cli) -> Result<ExitCode, Error> {
    if args.jobs == Some(0) {
        eprintln!("--jobs must be >= 1");
        return Ok(ExitCode::from(2));
    }

    if let Some(level) = args.arch_cap {
        parity::set_arch_cap(level);
    }
    let (rust_level, c_level) = parity::selected_arch_levels();
    println!("Arch levels: opurs {rust_level}, C {c_level}");

    let mut vectors_by_suite = load_vectors_by_suite(&args.vector_path)?;

    if let Some(limit) = args.vector_limit {
        for vectors in vectors_by_suite.values_mut() {
            vectors.truncate(limit);
        }
    }

    if vectors_by_suite.is_empty() {
        eprintln!("No vectors found in {}", args.vector_path.display());
        return Ok(ExitCode::FAILURE);
    }

    let selected_suites = resolve_selected_suites(&args.suites, &vectors_by_suite);
    if selected_suites.is_empty() {
        eprintln!("No suites selected");
        return Ok(ExitCode::FAILURE);
    }

    if let Some(ref dump_dir) = args.dump_dir {
        fs::remove_dir_all(dump_dir)
            .or_else(|e| {
                if e.kind() == io::ErrorKind::NotFound {
                    Ok(())
                } else {
                    Err(e)
                }
            })
            .map_err(|source| Error::RemoveDir {
                path: dump_dir.clone(),
                source,
            })?;
        fs::create_dir(dump_dir).map_err(|source| Error::CreateDir {
            path: dump_dir.clone(),
            source,
        })?;
    }

    let run_standard = !args.dnn_only;
    let classic_standard_kinds =
        build_classic_standard_kinds(args.mode, args.matrix, args.ignore_extensions);
    let dnn_kinds = build_dnn_kinds(args.ignore_extensions, args.matrix);

    let mut tests = Vec::<(&TestVector, TestKind)>::new();

    for &suite in &selected_suites {
        let Some(vectors) = vectors_by_suite.get(&suite) else {
            eprintln!("Requested suite '{}' was not discovered", suite.as_str());
            continue;
        };
        let Some(suite_definition) = suite_definition_for_suite(suite) else {
            eprintln!("No suite definition for '{}'", suite.as_str());
            continue;
        };

        let suite_kinds = build_suite_kinds(
            suite_definition,
            args,
            run_standard,
            &classic_standard_kinds,
            &dnn_kinds,
        );

        if suite_kinds.is_empty() {
            continue;
        }

        for vector in vectors {
            if !should_include_vector_name(&vector.name, &args.vector_names) {
                continue;
            }
            for &kind in &suite_kinds {
                if !should_include_vector_kind(vector, kind) {
                    continue;
                }
                if !should_include_kind_name(kind, &args.kind_names) {
                    continue;
                }
                tests.push((vector, kind));
            }
        }
    }

    if tests.is_empty() {
        eprintln!("No tests selected after suite/mode filtering");
        return Ok(ExitCode::FAILURE);
    }

    match args.jobs {
        Some(1) => println!("Running {} tests serially", tests.len()),
        Some(workers) => println!("Running {} tests in parallel (jobs={workers})", tests.len()),
        None => println!("Running {} tests in parallel", tests.len()),
    }
    for &suite in &selected_suites {
        if let Some(vectors) = vectors_by_suite.get(&suite) {
            println!("  suite={} vectors={}", suite.as_str(), vectors.len());
        }
    }

    let start_time = Instant::now();

    let run_one = |(test_vector, test_kind): (&TestVector, TestKind)| {
        let test_result = panic::catch_unwind(AssertUnwindSafe(|| {
            run_test(
                test_vector,
                test_kind,
                args.dump_dir.as_deref(),
                args.strict_bitexact,
            )
        }))
        .unwrap_or_else(|_| Ok(TestResult::fail("panic while running test")));
        // A codec failure fails this vector, while an I/O error stops the run.
        let test_result = match test_result {
            Err(Error::Demo(error)) => TestResult::fail(error.to_string()),
            other => other?,
        };

        Ok(TestExecution {
            suite: test_vector.suite,
            vector: test_vector.name.clone(),
            kind: test_kind,
            result: test_result,
        })
    };

    let results = match args.jobs {
        Some(1) => tests
            .into_iter()
            .map(run_one)
            .collect::<Result<Vec<_>, Error>>()?,
        Some(workers) => ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()?
            .install(|| {
                tests
                    .into_par_iter()
                    .progress()
                    .map(run_one)
                    .collect::<Result<Vec<_>, Error>>()
            })?,
        None => tests
            .into_par_iter()
            .progress()
            .map(run_one)
            .collect::<Result<Vec<_>, Error>>()?,
    };

    let elapsed = start_time.elapsed();
    println!("Ran {} tests in {:?}", results.len(), elapsed);

    for result in &results {
        println!(
            "[{}/{}] {}: {} -> {}",
            result.suite.as_str(),
            result.vector,
            kind_label(result.kind),
            result.result.status_str(),
            result.result.detail
        );
    }

    let failed = results
        .iter()
        .filter(|r| r.result.status == TestStatus::Fail)
        .count();
    let skipped = results
        .iter()
        .filter(|r| r.result.status == TestStatus::Skip)
        .count();
    let passed = results.len() - failed - skipped;

    println!(
        "summary: passed={} failed={} skipped={} total={}",
        passed,
        failed,
        skipped,
        results.len()
    );

    if let Some(report_path) = args.report_json.as_deref() {
        write_json_report(report_path, elapsed, &results)?;
        println!("wrote report to {}", report_path.display());
    }

    if results.iter().any(|r| r.result.is_fail()) {
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}
