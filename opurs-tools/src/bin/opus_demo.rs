#![forbid(unsafe_code)]
#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::PathBuf,
    process::ExitCode,
};

use clap::{Args, Parser, Subcommand};
use opurs::Application;
use opurs_tools::demo::{
    Bandwidth, Channels, Complexity, Error, FrameSize, OpusBackend, SampleRate,
    program::{
        DecoderSettings, EncoderSettings, Loss, MAX_PAYLOAD, ModeTest, Operation, Program,
        SampleFormat,
    },
};

#[derive(Parser, Debug)]
#[command(about = "Opus encoder/decoder demo, with the options of upstream's opus_demo")]
struct Cli {
    /// Codec implementation to run
    #[arg(short, long, value_enum, default_value_t = OpusBackend::Rust)]
    backend: OpusBackend,

    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand, Debug)]
enum Mode {
    /// Encode and decode (upstream's default)
    #[command(name = "enc-dec")]
    EncodeDecode(EncodeDecodeArgs),

    /// Encode only, writing the bitstream (upstream's -e)
    #[command(name = "enc")]
    Encode(EncodeArgs),

    /// Decode only, reading a bitstream (upstream's -d)
    #[command(name = "dec")]
    Decode(DecodeArgs),
}

#[derive(Args, Debug)]
struct EncodeDecodeArgs {
    #[command(flatten)]
    encoder: EncoderArgs,

    #[command(flatten)]
    decoder: DecoderArgs,

    #[command(flatten)]
    common: CommonArgs,
}

#[derive(Args, Debug)]
struct EncodeArgs {
    #[command(flatten)]
    encoder: EncoderArgs,

    /// Apply the simulated loss in the bitstream, as empty packets
    #[arg(long)]
    enc_loss: bool,

    #[command(flatten)]
    common: CommonArgs,
}

#[derive(Args, Debug)]
struct DecodeArgs {
    /// Sampling rate in Hz
    sample_rate: SampleRate,

    /// Number of channels (1 or 2)
    channels: Channels,

    #[command(flatten)]
    decoder: DecoderArgs,

    #[command(flatten)]
    common: CommonArgs,
}

#[derive(Args, Debug)]
struct EncoderArgs {
    /// Application (voip, audio, restricted-lowdelay, restricted-silk or restricted-celt)
    #[arg(value_parser = parse_application)]
    application: Application,

    /// Sampling rate in Hz
    sample_rate: SampleRate,

    /// Number of channels (1 or 2)
    channels: Channels,

    /// Bitrate in bits per second, or -1000 for auto and -1 for the maximum
    #[arg(allow_negative_numbers = true)]
    bitrate: i32,

    /// Use constant bitrate
    #[arg(long)]
    cbr: bool,

    /// Use constrained variable bitrate
    #[arg(long)]
    cvbr: bool,

    /// Use look-ahead for speech/music detection (experts only)
    #[arg(long)]
    delayed_decision: bool,

    /// Audio bandwidth (NB, MB, WB, SWB or FB)
    #[arg(long)]
    bandwidth: Option<Bandwidth>,

    /// Frame size in ms (2.5, 5, 10, 20, 40, 60, 80, 100 or 120)
    #[arg(long, default_value = "20")]
    framesize: FrameSize,

    /// Maximum payload size in bytes
    #[arg(
        long,
        default_value_t = MAX_PAYLOAD as u16,
        value_parser = clap::value_parser!(u16).range(0..=MAX_PAYLOAD as i64),
    )]
    max_payload: u16,

    /// Encoder complexity, 0 (lowest) to 10 (highest)
    #[arg(long, default_value = "10")]
    complexity: Complexity,

    /// Enable SILK in-band FEC
    #[arg(long)]
    inbandfec: bool,

    /// Force mono encoding, even for stereo input
    #[arg(long)]
    forcemono: bool,

    /// Enable SILK DTX
    #[arg(long)]
    dtx: bool,

    /// Add Deep REDundancy, in 10 ms frames
    #[cfg(feature = "dred")]
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=104))]
    dred: u8,

    /// Enable QEXT
    #[cfg(feature = "qext")]
    #[arg(long)]
    qext: bool,

    /// Change the bitrate by this many bits per second after every frame
    #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
    sweep: i32,

    /// Turn the sweep back above this bitrate and below the starting one
    #[arg(long, allow_negative_numbers = true)]
    sweep_max: Option<i32>,

    /// Switch to a random frame size every 20 frames on average
    #[arg(long)]
    random_framesize: bool,

    /// Switch in-band FEC at random every 30 frames on average
    #[arg(long)]
    random_fec: bool,

    #[command(flatten)]
    mode_test: ModeTestArgs,

    /// Force SILK and pick random bitrate, complexity, loss and VBR every N frames
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    silk_random_switching: Option<u32>,
}

impl EncoderArgs {
    fn settings(&self) -> EncoderSettings {
        EncoderSettings {
            application: self.application,
            bitrate: self.bitrate,
            cbr: self.cbr,
            cvbr: self.cvbr,
            bandwidth: self.bandwidth,
            framesize: self.framesize,
            max_payload: usize::from(self.max_payload),
            complexity: self.complexity,
            inbandfec: self.inbandfec,
            forcemono: self.forcemono,
            dtx: self.dtx,
            delayed_decision: self.delayed_decision,
            #[cfg(feature = "dred")]
            dred: i32::from(self.dred),
            #[cfg(not(feature = "dred"))]
            dred: 0,
            #[cfg(feature = "qext")]
            qext: self.qext,
            #[cfg(not(feature = "qext"))]
            qext: false,
            sweep: self.sweep,
            sweep_max: self.sweep_max.unwrap_or(0),
            random_framesize: self.random_framesize,
            random_fec: self.random_fec,
            mode_test: self.mode_test.mode_test(),
            silk_random_switching: self.silk_random_switching.unwrap_or(0),
        }
    }
}

#[derive(Args, Debug)]
#[group(multiple = false)]
struct ModeTestArgs {
    /// Step through CELT bandwidths, frame sizes and channel counts over the input
    #[arg(long)]
    celt_test: bool,

    /// Step through stereo fullband CELT frame sizes over the input
    #[arg(long)]
    celt_hq_test: bool,

    /// Step through narrowband SILK frame sizes and channel counts over the input
    #[arg(long)]
    silk8k_test: bool,

    /// Step through mediumband SILK frame sizes and channel counts over the input
    #[arg(long)]
    silk12k_test: bool,

    /// Step through wideband SILK frame sizes and channel counts over the input
    #[arg(long)]
    silk16k_test: bool,

    /// Step through superwideband SILK frame sizes and channel counts over the input
    #[arg(long)]
    hybrid24k_test: bool,

    /// Step through fullband SILK frame sizes and channel counts over the input
    #[arg(long)]
    hybrid48k_test: bool,

    /// Step through every SILK bandwidth at 20 and 10 ms over the input
    #[arg(long)]
    silk_bw_switch_test: bool,
}

impl ModeTestArgs {
    fn mode_test(&self) -> Option<ModeTest> {
        [
            (self.celt_test, ModeTest::Celt),
            (self.celt_hq_test, ModeTest::CeltHq),
            (self.silk8k_test, ModeTest::Silk8k),
            (self.silk12k_test, ModeTest::Silk12k),
            (self.silk16k_test, ModeTest::Silk16k),
            (self.hybrid24k_test, ModeTest::Hybrid24k),
            (self.hybrid48k_test, ModeTest::Hybrid48k),
            (self.silk_bw_switch_test, ModeTest::SilkBwSwitch),
        ]
        .into_iter()
        .find_map(|(is_set, test)| is_set.then_some(test))
    }
}

#[derive(Args, Debug)]
struct DecoderArgs {
    /// Decoder complexity, 0 (lowest) to 10 (highest)
    #[arg(long, default_value = "0")]
    dec_complexity: Complexity,

    /// Ignore extensions found in packet padding
    #[arg(long)]
    ignore_extensions: bool,

    /// Enable OSCE bandwidth extension of wideband signals at 48 kHz, with a decoder complexity
    /// of at least 4
    #[cfg(feature = "osce")]
    #[arg(long)]
    enable_osce_bwe: bool,
}

impl DecoderArgs {
    fn settings(&self) -> DecoderSettings {
        DecoderSettings {
            complexity: self.dec_complexity,
            ignore_extensions: self.ignore_extensions,
            #[cfg(feature = "osce")]
            osce_bwe: self.enable_osce_bwe,
            #[cfg(not(feature = "osce"))]
            osce_bwe: false,
        }
    }
}

#[derive(Args, Debug)]
struct CommonArgs {
    /// Sample format of the PCM files
    #[arg(long, value_enum, default_value_t = SampleFormat::S16)]
    format: SampleFormat,

    /// Optimize for and simulate this packet loss percentage
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=100))]
    loss: u32,

    /// Simulate the packet loss in this file, one integer per packet, nonzero for a lost one
    #[arg(long)]
    lossfile: Option<PathBuf>,

    /// DNN weights blob to use in place of the built-in weights
    #[cfg(any(feature = "deep-plc", feature = "osce"))]
    #[arg(long)]
    weights: Option<PathBuf>,

    /// Input file
    input: PathBuf,

    /// Output file
    output: PathBuf,
}

/// A failure that ends `opus_demo`.
#[derive(Debug, thiserror::Error)]
enum CliError {
    #[cfg(not(feature = "qext"))]
    #[error("Supported sampling rates are 8000, 12000, 16000, 24000 and 48000.")]
    SampleRate,
    #[error("--loss 100 loses every packet, so enc-dec would never decode one")]
    TotalLoss,
    #[error("failed to open loss file {}: {source}", path.display())]
    LossFile { path: PathBuf, source: io::Error },
    #[cfg(any(feature = "deep-plc", feature = "osce"))]
    #[error("failed to read weights file {}: {source}", path.display())]
    WeightsFile { path: PathBuf, source: io::Error },
    #[error("Could not open input file {}: {source}", path.display())]
    Input { path: PathBuf, source: io::Error },
    #[error("Could not open output file {}: {source}", path.display())]
    Output { path: PathBuf, source: io::Error },
    #[error("Error writing: {0}")]
    Write(#[from] io::Error),
    #[error("{0}")]
    Run(#[from] Error),
}

fn parse_application(value: &str) -> Result<Application, String> {
    match value {
        "voip" => Ok(Application::Voip),
        "audio" => Ok(Application::Audio),
        "restricted-lowdelay" => Ok(Application::RestrictedLowDelay),
        "restricted-silk" => Ok(Application::RestrictedSilk),
        "restricted-celt" => Ok(Application::RestrictedCelt),
        _ => Err(format!("unknown application: {value}")),
    }
}

/// Returns the program the arguments describe, and its common arguments.
fn program(mode: Mode) -> Result<(Program, CommonArgs), CliError> {
    let (sample_rate, channels, operation, common) = match mode {
        Mode::EncodeDecode(args) => {
            if args.common.loss == 100 && args.common.lossfile.is_none() {
                return Err(CliError::TotalLoss);
            }
            let operation =
                Operation::EncodeDecode(args.encoder.settings(), args.decoder.settings());
            (
                args.encoder.sample_rate,
                args.encoder.channels,
                operation,
                args.common,
            )
        }
        Mode::Encode(args) => {
            let operation = Operation::Encode {
                encoder: args.encoder.settings(),
                enc_loss: args.enc_loss,
            };
            (
                args.encoder.sample_rate,
                args.encoder.channels,
                operation,
                args.common,
            )
        }
        Mode::Decode(args) => (
            args.sample_rate,
            args.channels,
            Operation::Decode(args.decoder.settings()),
            args.common,
        ),
    };
    #[cfg(not(feature = "qext"))]
    if matches!(sample_rate, SampleRate::R96000) {
        return Err(CliError::SampleRate);
    }
    let loss_file = common
        .lossfile
        .as_ref()
        .map(|path| {
            fs::read(path).map_err(|source| CliError::LossFile {
                path: path.clone(),
                source,
            })
        })
        .transpose()?;
    #[cfg(any(feature = "deep-plc", feature = "osce"))]
    let weights = common
        .weights
        .as_ref()
        .map(|path| {
            fs::read(path).map_err(|source| CliError::WeightsFile {
                path: path.clone(),
                source,
            })
        })
        .transpose()?;
    #[cfg(not(any(feature = "deep-plc", feature = "osce")))]
    let weights = None;
    let program = Program {
        sample_rate,
        channels,
        format: common.format,
        operation,
        loss: Loss {
            percent: common.loss,
            file: loss_file,
        },
        weights,
    };
    Ok((program, common))
}

fn run(cli: Cli) -> Result<(), CliError> {
    let (program, common) = program(cli.mode)?;
    let input = fs::read(&common.input).map_err(|source| CliError::Input {
        path: common.input.clone(),
        source,
    })?;
    let file = File::create(&common.output).map_err(|source| CliError::Output {
        path: common.output.clone(),
        source,
    })?;
    let mut output = BufWriter::new(file);
    program.run(cli.backend, &input, &mut output)?;
    output.flush()?;
    Ok(())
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
