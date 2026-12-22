#![forbid(unsafe_code)]
#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

use std::{fs, io, path::PathBuf, process::ExitCode};

use clap::{Args, Parser, Subcommand};
use opurs_tools::demo::{
    Application, Bandwidth, CommonOptions, Complexity, EncoderOptions, Error, FrameSize,
    MAX_PACKET, MultistreamDecodeArgs, MultistreamEncodeArgs, MultistreamLayout, OpusBackend,
    SampleRate, opus_demo_adjust_length_multistream, opus_demo_decode_multistream,
    opus_demo_encode_multistream, parse_multistream_mapping,
};

#[derive(Parser, Debug, Clone)]
#[command(about = "Opus multistream encoder/decoder demo")]
struct Cli {
    /// Codec implementation to run
    #[arg(short, long, value_enum, default_value_t = OpusBackend::Rust)]
    backend: OpusBackend,

    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand, Debug, Clone)]
enum Mode {
    /// Multistream encode and decode (roundtrip)
    #[command(name = "enc-dec")]
    EncodeDecode(MultistreamEncodeCliArgs),

    /// Multistream encode only (output bitstream)
    #[command(name = "enc")]
    EncodeOnly(MultistreamEncodeCliArgs),

    /// Multistream decode only (read bitstream)
    #[command(name = "dec")]
    DecodeOnly(MultistreamDecodeCliArgs),
}

#[derive(Args, Debug, Clone)]
struct MultistreamEncodeCliArgs {
    /// Application: voip, audio, or restricted-lowdelay
    application: Application,

    /// Sampling rate in Hz
    sample_rate: SampleRate,

    /// Number of output channels
    channels: i32,

    /// Number of Opus streams
    streams: i32,

    /// Number of coupled (stereo) streams
    coupled_streams: i32,

    /// Comma-separated channel mapping (defaults to identity if omitted)
    #[arg(long)]
    mapping: Option<String>,

    /// Bitrate in bits per second
    bitrate: u32,

    /// Use constant bit-rate
    #[arg(long)]
    cbr: bool,

    /// Enable constrained variable bitrate
    #[arg(long)]
    cvbr: bool,

    /// Audio bandwidth (NB, MB, WB, SWB, FB)
    #[arg(long)]
    bandwidth: Option<Bandwidth>,

    /// Frame size in ms (2.5, 5, 10, 20, 40, 60, 80, 100, 120)
    #[arg(long, default_value = "20")]
    framesize: FrameSize,

    /// Maximum payload size in bytes
    #[arg(
        long,
        default_value_t = 1024,
        value_parser = clap::value_parser!(u16).range(0..=MAX_PACKET as i64),
    )]
    max_payload: u16,

    /// complexity (0-10)
    #[arg(long, default_value = "10")]
    complexity: Complexity,

    /// Enable SILK DTX
    #[arg(long)]
    dtx: bool,

    /// Input file
    input: PathBuf,

    /// Output file
    output: PathBuf,
}

impl MultistreamEncodeCliArgs {
    fn to_encode_args(&self) -> Result<MultistreamEncodeArgs, CliError> {
        let mapping = parse_multistream_mapping(self.mapping.as_deref(), self.channels)
            .map_err(CliError::Mapping)?;

        Ok(MultistreamEncodeArgs {
            application: self.application,
            sample_rate: self.sample_rate,
            layout: MultistreamLayout {
                channels: self.channels,
                streams: self.streams,
                coupled_streams: self.coupled_streams,
                mapping,
            },
            bitrate: self.bitrate,
            options: EncoderOptions {
                cbr: self.cbr,
                cvbr: self.cvbr,
                bandwidth: self.bandwidth,
                framesize: self.framesize,
                max_payload: usize::from(self.max_payload),
                complexity: self.complexity,
                dtx: self.dtx,
                ..EncoderOptions::default()
            },
        })
    }
}

#[derive(Args, Debug, Clone)]
struct MultistreamDecodeCliArgs {
    /// Sampling rate in Hz
    sample_rate: SampleRate,

    /// Number of output channels
    channels: i32,

    /// Number of Opus streams
    streams: i32,

    /// Number of coupled (stereo) streams
    coupled_streams: i32,

    /// Comma-separated channel mapping (defaults to identity if omitted)
    #[arg(long)]
    mapping: Option<String>,

    /// Ignore extensions found in packet padding.
    #[arg(long)]
    ignore_extensions: bool,

    /// Decoder complexity (0-10)
    #[arg(long)]
    decoder_complexity: Option<Complexity>,

    /// Input file
    input: PathBuf,

    /// Output file
    output: PathBuf,
}

impl MultistreamDecodeCliArgs {
    fn to_decode_args(&self) -> Result<MultistreamDecodeArgs, CliError> {
        let mapping = parse_multistream_mapping(self.mapping.as_deref(), self.channels)
            .map_err(CliError::Mapping)?;

        Ok(MultistreamDecodeArgs {
            sample_rate: self.sample_rate,
            layout: MultistreamLayout {
                channels: self.channels,
                streams: self.streams,
                coupled_streams: self.coupled_streams,
                mapping,
            },
            options: CommonOptions {
                ignore_extensions: self.ignore_extensions,
                ..CommonOptions::default()
            },
            complexity: self.decoder_complexity,
        })
    }
}

/// A failure that ends `opus_multistream_demo`.
#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error("Invalid channel mapping: {0}")]
    Mapping(&'static str),
    #[error("Could not read input file {}: {source}", path.display())]
    Input { path: PathBuf, source: io::Error },
    #[error("Could not write output file {}: {source}", path.display())]
    Output { path: PathBuf, source: io::Error },
    #[error("{0}")]
    Run(#[from] Error),
}

fn read_input(path: &PathBuf) -> Result<Vec<u8>, CliError> {
    fs::read(path).map_err(|source| CliError::Input {
        path: path.clone(),
        source,
    })
}

fn write_output(path: &PathBuf, data: &[u8]) -> Result<(), CliError> {
    fs::write(path, data).map_err(|source| CliError::Output {
        path: path.clone(),
        source,
    })
}

fn run(cli: Cli) -> Result<(), CliError> {
    let backend = cli.backend;
    match cli.mode {
        Mode::EncodeDecode(ms_enc_cli) => {
            let args = ms_enc_cli.to_encode_args()?;
            let fin = read_input(&ms_enc_cli.input)?;
            let (encoded, pre_skip) = opus_demo_encode_multistream(backend, &fin, args.clone())?;
            let mut decoded = opus_demo_decode_multistream(
                backend,
                &encoded,
                MultistreamDecodeArgs {
                    sample_rate: args.sample_rate,
                    layout: args.layout.clone(),
                    options: args.options.common,
                    complexity: None,
                },
            )?;
            opus_demo_adjust_length_multistream(
                &mut decoded,
                pre_skip,
                fin.len(),
                args.layout.channels,
            );
            write_output(&ms_enc_cli.output, &decoded)
        }
        Mode::EncodeOnly(ms_enc_cli) => {
            let args = ms_enc_cli.to_encode_args()?;
            let fin = read_input(&ms_enc_cli.input)?;
            let (output, _pre_skip) = opus_demo_encode_multistream(backend, &fin, args)?;
            write_output(&ms_enc_cli.output, &output)
        }
        Mode::DecodeOnly(ms_dec_cli) => {
            let args = ms_dec_cli.to_decode_args()?;
            let fin = read_input(&ms_dec_cli.input)?;
            let output = opus_demo_decode_multistream(backend, &fin, args)?;
            write_output(&ms_dec_cli.output, &output)
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    eprintln!("{}", opurs::version());
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
