//! A port of upstream's `opus_demo` program.

use std::io::Write;

use clap::ValueEnum;
use libopus_sys::{
    MODE_CELT_ONLY, MODE_SILK_ONLY, OPUS_AUTO, OPUS_BANDWIDTH_FULLBAND, OPUS_BANDWIDTH_MEDIUMBAND,
    OPUS_BANDWIDTH_NARROWBAND, OPUS_BANDWIDTH_SUPERWIDEBAND, OPUS_BANDWIDTH_WIDEBAND,
    OPUS_FRAMESIZE_2_5_MS, OPUS_FRAMESIZE_5_MS, OPUS_FRAMESIZE_10_MS, OPUS_FRAMESIZE_20_MS,
    OPUS_FRAMESIZE_40_MS, OPUS_FRAMESIZE_60_MS, OPUS_FRAMESIZE_80_MS, OPUS_FRAMESIZE_100_MS,
    OPUS_FRAMESIZE_120_MS, OPUS_FRAMESIZE_ARG, OPUS_UNIMPLEMENTED,
};
use opurs::{Application, internals::opus_strerror};

use super::{
    Bandwidth, Channels, Complexity, FrameSize, SampleRate,
    backend::{OpusBackend, OpusBackendTrait, RustLibopusBackend, UpstreamLibopusBackend},
    error::Error,
    random::{RAND_MAX, Random},
};

/// The largest payload upstream's `-max_payload` accepts, and its default.
pub const MAX_PAYLOAD: usize = 15_000;

#[cfg(feature = "qext")]
const MAX_SAMPLING_RATE: usize = 96_000;
#[cfg(not(feature = "qext"))]
const MAX_SAMPLING_RATE: usize = 48_000;

const SILK8_TEST: [[i32; 4]; 8] = [
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 960 * 3, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 960 * 2, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 960, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 480, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 960 * 3, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 960 * 2, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 960, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 480, 2],
];

const SILK12_TEST: [[i32; 4]; 8] = [
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 960 * 3, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 960 * 2, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 960, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 480, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 960 * 3, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 960 * 2, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 960, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 480, 2],
];

const SILK16_TEST: [[i32; 4]; 8] = [
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 960 * 3, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 960 * 2, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 960, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 480, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 960 * 3, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 960 * 2, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 960, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 480, 2],
];

const SILK_BW_SWITCH_TEST: [[i32; 4]; 20] = [
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 960, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 960, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 960, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 960, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_FULLBAND, 960, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 960, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 960, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 960, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 960, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_FULLBAND, 960, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 480, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 480, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 480, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 480, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_FULLBAND, 480, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 480, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 480, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_MEDIUMBAND, 480, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 480, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_FULLBAND, 480, 2],
];

// Upstream's hybrid tests force SILK-only coding, and these keep that.
const HYBRID24_TEST: [[i32; 4]; 4] = [
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 960, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 480, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 960, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 480, 2],
];

const HYBRID48_TEST: [[i32; 4]; 4] = [
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_FULLBAND, 960, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_FULLBAND, 480, 1],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_FULLBAND, 960, 2],
    [MODE_SILK_ONLY, OPUS_BANDWIDTH_FULLBAND, 480, 2],
];

const CELT_TEST: [[i32; 4]; 32] = [
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 960, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 960, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_WIDEBAND, 960, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_NARROWBAND, 960, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 480, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 480, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_WIDEBAND, 480, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_NARROWBAND, 480, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 240, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 240, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_WIDEBAND, 240, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_NARROWBAND, 240, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 120, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 120, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_WIDEBAND, 120, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_NARROWBAND, 120, 1],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 960, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 960, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_WIDEBAND, 960, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_NARROWBAND, 960, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 480, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 480, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_WIDEBAND, 480, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_NARROWBAND, 480, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 240, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 240, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_WIDEBAND, 240, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_NARROWBAND, 240, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 120, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_SUPERWIDEBAND, 120, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_WIDEBAND, 120, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_NARROWBAND, 120, 2],
];

const CELT_HQ_TEST: [[i32; 4]; 4] = [
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 120, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 240, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 480, 2],
    [MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 960, 2],
];

/// The bitrates `--silk-random-switching` picks from.
const BITRATES: [i32; 102] = [
    6000, 6060, 6120, 6180, 6240, 6300, 6360, 6420, 6480, 6525, 6561, 6598, 6634, 6670, 6707, 6743,
    6780, 6816, 6853, 6889, 6926, 6962, 6999, 7042, 7085, 7128, 7171, 7215, 7258, 7301, 7344, 7388,
    7431, 7474, 7512, 7541, 7570, 7599, 7628, 7657, 7686, 7715, 7744, 7773, 7802, 7831, 7860, 7889,
    7918, 7947, 7976, 8013, 8096, 8179, 8262, 8344, 8427, 8511, 8605, 8699, 8792, 8886, 8980, 9100,
    9227, 9354, 9480, 9561, 9634, 9706, 9779, 9851, 9924, 9996, 10161, 10330, 10499, 10698, 10898,
    11124, 11378, 11575, 11719, 11862, 12014, 12345, 12751, 13195, 13561, 13795, 14069, 14671,
    15403, 15790, 16371, 17399, 17968, 19382, 20468, 22000, 32000, 64000,
];

/// The bitrate from which `--silk-random-switching` may also pick CBR.
const CBR_BITRATE_LIMIT: i32 = 80_000;

/// The layout of the PCM files.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum SampleFormat {
    /// 16-bit signed integers, little-endian
    #[default]
    #[value(name = "16")]
    S16,
    /// 24-bit signed integers, little-endian
    #[value(name = "24")]
    S24,
    /// 32-bit floats, little-endian
    #[value(name = "f32")]
    F32,
}

impl SampleFormat {
    fn size(self) -> usize {
        match self {
            SampleFormat::S16 => 2,
            SampleFormat::S24 => 3,
            SampleFormat::F32 => 4,
        }
    }
}

/// A schedule of coding modes the encoder steps through, evenly spread over the input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModeTest {
    Silk8k,
    Silk12k,
    Silk16k,
    SilkBwSwitch,
    Hybrid24k,
    Hybrid48k,
    Celt,
    CeltHq,
}

impl ModeTest {
    /// Returns the steps as mode, bandwidth, frame size at 48 kHz and forced channels.
    fn steps(self) -> &'static [[i32; 4]] {
        match self {
            ModeTest::Silk8k => &SILK8_TEST,
            ModeTest::Silk12k => &SILK12_TEST,
            ModeTest::Silk16k => &SILK16_TEST,
            ModeTest::SilkBwSwitch => &SILK_BW_SWITCH_TEST,
            ModeTest::Hybrid24k => &HYBRID24_TEST,
            ModeTest::Hybrid48k => &HYBRID48_TEST,
            ModeTest::Celt => &CELT_TEST,
            ModeTest::CeltHq => &CELT_HQ_TEST,
        }
    }
}

/// Encoder settings of a run.
#[derive(Clone, Debug)]
pub struct EncoderSettings {
    pub application: Application,
    pub bitrate: i32,
    pub cbr: bool,
    pub cvbr: bool,
    pub bandwidth: Option<Bandwidth>,
    pub framesize: FrameSize,
    pub max_payload: usize,
    pub complexity: Complexity,
    pub inbandfec: bool,
    pub forcemono: bool,
    pub dtx: bool,
    pub delayed_decision: bool,
    /// DRED duration in 10 ms frames, or 0 for none.
    pub dred: i32,
    pub qext: bool,
    /// Bitrate change after every frame, or 0 for none.
    pub sweep: i32,
    /// Bitrate above which the sweep turns back, or 0 for none.
    pub sweep_max: i32,
    pub random_framesize: bool,
    pub random_fec: bool,
    pub mode_test: Option<ModeTest>,
    /// Frames between random SILK settings, or 0 for none.
    pub silk_random_switching: u32,
}

/// Decoder settings of a run.
#[derive(Clone, Copy, Debug)]
pub struct DecoderSettings {
    pub complexity: Complexity,
    pub ignore_extensions: bool,
    pub osce_bwe: bool,
}

/// The coding a run does, with its settings.
#[derive(Clone, Debug)]
pub enum Operation {
    /// Encodes PCM and decodes the packets again, upstream's default.
    EncodeDecode(EncoderSettings, DecoderSettings),
    /// Encodes PCM into a bitstream, upstream's `-e`.
    Encode {
        encoder: EncoderSettings,
        /// Writes lost packets as empty ones, upstream's `-enc_loss`.
        enc_loss: bool,
    },
    /// Decodes a bitstream into PCM, upstream's `-d`.
    Decode(DecoderSettings),
}

/// Packet loss of a run.
#[derive(Clone, Debug, Default)]
pub struct Loss {
    /// Percentage of packets lost at random, and the loss the encoder plans for.
    pub percent: u32,
    /// Contents of a loss file, one integer per packet, nonzero for a lost one.
    pub file: Option<Vec<u8>>,
}

/// A single run of upstream's `opus_demo`.
#[derive(Clone, Debug)]
pub struct Program {
    pub sample_rate: SampleRate,
    pub channels: Channels,
    pub format: SampleFormat,
    pub operation: Operation,
    pub loss: Loss,
    /// DNN weights blob, in place of the built-in weights.
    pub weights: Option<Vec<u8>>,
}

impl Program {
    /// Runs the program on `input` with `backend`, and writes what it produces to `output`.
    ///
    /// Progress and bitrate statistics go to stderr, as upstream's do.
    ///
    /// # Errors
    ///
    /// If the decoder's range coder state differs from the encoder's after a packet.
    pub fn run(
        &self,
        backend: OpusBackend,
        input: &[u8],
        output: &mut impl Write,
    ) -> Result<(), Error> {
        match backend {
            OpusBackend::Rust => run::<RustLibopusBackend>(self, input, output),
            OpusBackend::Upstream => run::<UpstreamLibopusBackend>(self, input, output),
        }
    }
}

/// Codec states of a run, destroyed when it ends.
struct States<B: OpusBackendTrait> {
    encoder: Option<B::Encoder>,
    decoder: Option<B::Decoder>,
    #[cfg(feature = "dred")]
    dred: Option<(B::DredDecoder, B::DredState)>,
}

impl<B: OpusBackendTrait> Drop for States<B> {
    fn drop(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            B::opus_encoder_destroy(encoder);
        }
        if let Some(decoder) = self.decoder.take() {
            B::opus_decoder_destroy(decoder);
        }
        #[cfg(feature = "dred")]
        if let Some((dred_decoder, dred)) = self.dred.take() {
            B::dred_free(dred);
            B::dred_decoder_destroy(dred_decoder);
        }
    }
}

/// Integers of a loss file, read as `fscanf(file, "%d", ...)` reads them.
struct LossFile<'a> {
    text: &'a [u8],
    position: usize,
}

impl LossFile<'_> {
    /// Returns the next integer, or `None` at the end or before text that is not one.
    fn next(&mut self) -> Option<i32> {
        while self
            .text
            .get(self.position)
            .is_some_and(|&c| c.is_ascii_whitespace() || c == 0x0b)
        {
            self.position += 1;
        }
        let negative = match self.text.get(self.position) {
            Some(b'-') => {
                self.position += 1;
                true
            }
            Some(b'+') => {
                self.position += 1;
                false
            }
            _ => false,
        };
        let digits = self.text.get(self.position..).unwrap_or_default();
        let len = digits.iter().take_while(|c| c.is_ascii_digit()).count();
        if len == 0 {
            return None;
        }
        self.position += len;
        // glibc's strtol saturates at the `long` range, and the `int` keeps the low 32 bits.
        let magnitude = digits.iter().take(len).fold(0u128, |value, &c| {
            value
                .saturating_mul(10)
                .saturating_add(u128::from(c - b'0'))
        });
        let value = if negative {
            i64::try_from(magnitude).map_or(i64::MIN, |value| -value)
        } else {
            i64::try_from(magnitude).unwrap_or(i64::MAX)
        };
        Some(value as i32)
    }
}

/// Returns `random_value` scaled into `min..=max` in steps of `step`, as upstream's `randint`.
fn randint(random: &mut Random, min: i32, max: i32, step: i32) -> i32 {
    let r = f64::from(random.next()) / (f64::from(RAND_MAX) + 1.0);
    (f64::from(max + 1 - min) * r / f64::from(step)) as i32 * step + min
}

/// Applies a random SILK bitrate, complexity, loss and rate control, as upstream's
/// `new_random_setting` does.
fn randomize_encoder<B: OpusBackendTrait>(encoder: &mut B::Encoder, random: &mut Random) {
    let index = randint(random, 0, BITRATES.len() as i32 - 1, 1);
    let Some(&bitrate_bps) = usize::try_from(index).ok().and_then(|i| BITRATES.get(i)) else {
        return;
    };
    let complexity = randint(random, 0, 10, 1);
    let packet_loss_perc = randint(random, 0, 50, 5);
    let use_vbr = if bitrate_bps < CBR_BITRATE_LIMIT {
        1
    } else {
        randint(random, 0, 1, 1)
    };
    println!("changing settings to {bitrate_bps}\t{complexity}\t{packet_loss_perc}\t{use_vbr}");
    B::enc_set_bitrate(encoder, bitrate_bps);
    B::enc_set_complexity(encoder, complexity);
    B::enc_set_packet_loss_perc(encoder, packet_loss_perc);
    B::enc_set_vbr(encoder, use_vbr);
}

/// Returns `result` as a run's result, treating a build without DNN support as success.
fn check_weights(result: Result<(), i32>) -> Result<(), Error> {
    match result {
        Ok(()) | Err(OPUS_UNIMPLEMENTED) => Ok(()),
        Err(code) => Err(Error::Weights(code)),
    }
}

/// Converts `frame_size` samples per channel of `bytes` in `format` into `pcm`.
fn read_samples(format: SampleFormat, bytes: &[u8], pcm: &mut [i32]) {
    match format {
        SampleFormat::S16 => {
            for (sample, &bytes) in pcm.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *sample = i32::from(i16::from_le_bytes(bytes)) * 256;
            }
        }
        SampleFormat::S24 => {
            for (sample, &[b0, b1, b2]) in pcm.iter_mut().zip(bytes.as_chunks::<3>().0) {
                let s = i32::from(b2) << 16 | i32::from(b1) << 8 | i32::from(b0);
                *sample = ((s & 0xFF_FFFF) ^ 0x80_0000) - 0x80_0000;
            }
        }
        SampleFormat::F32 => {
            for (sample, &bytes) in pcm.iter_mut().zip(bytes.as_chunks::<4>().0) {
                let s = f32::from_le_bytes(bytes) * 8_388_608.0;
                *sample = (0.5 + f64::from(s)).floor() as i32;
            }
        }
    }
}

/// Converts `pcm` into `bytes` in `format`, and returns the bytes written.
fn write_samples(format: SampleFormat, pcm: &[i32], bytes: &mut [u8]) -> usize {
    match format {
        SampleFormat::S16 => {
            for (out, &s) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(pcm) {
                let s = (s.clamp(-0x7F_FF00, 0x7F_FF00) + 128) >> 8;
                *out = (s as i16).to_le_bytes();
            }
        }
        SampleFormat::S24 => {
            for (out, &s) in bytes.as_chunks_mut::<3>().0.iter_mut().zip(pcm) {
                let [b0, b1, b2, _] = s.clamp(-0x7F_FFFF, 0x7F_FFFF).to_le_bytes();
                *out = [b0, b1, b2];
            }
        }
        SampleFormat::F32 => {
            for (out, &s) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(pcm) {
                *out = (s as f32 * (1.0 / 8_388_608.0)).to_le_bytes();
            }
        }
    }
    pcm.len() * format.size()
}

fn run<B: OpusBackendTrait>(
    program: &Program,
    input: &[u8],
    output: &mut impl Write,
) -> Result<(), Error> {
    let sampling_rate = usize::from(program.sample_rate) as i32;
    let channels = usize::from(program.channels);
    let format = program.format;
    let (encoder, decoder, enc_loss) = match &program.operation {
        Operation::EncodeDecode(encoder, decoder) => (Some(encoder), Some(decoder), false),
        Operation::Encode { encoder, enc_loss } => (Some(encoder), None, *enc_loss),
        Operation::Decode(decoder) => (None, Some(decoder), false),
    };
    let encode_only = decoder.is_none();
    let decode_only = encoder.is_none();
    let max_frame_size = MAX_SAMPLING_RATE * 2;

    let mut frame_size = encoder.map_or(sampling_rate / 50, |e| {
        e.framesize.samples_for_rate(program.sample_rate) as i32
    });
    let max_payload_bytes = encoder.map_or(MAX_PAYLOAD, |e| e.max_payload);
    let mut bitrate_bps = encoder.map_or(0, |e| e.bitrate);
    let mut sweep_bps = encoder.map_or(0, |e| e.sweep);
    let sweep_max = encoder.map_or(0, |e| e.sweep_max);
    let sweep_min = if sweep_max != 0 { bitrate_bps } else { 0 };
    let random_framesize = encoder.is_some_and(|e| e.random_framesize);
    let random_fec = encoder.is_some_and(|e| e.random_fec);
    let use_inbandfec = i32::from(encoder.is_some_and(|e| e.inbandfec));
    let mode_list = encoder.and_then(|e| e.mode_test).map(ModeTest::steps);
    let silk_random_switching = encoder.map_or(0, |e| e.silk_random_switching);
    let packet_loss_perc = i32::try_from(program.loss.percent).unwrap_or(i32::MAX);
    let mut loss_file = program
        .loss
        .file
        .as_deref()
        .map(|text| LossFile { text, position: 0 });
    // Upstream never seeds `rand()`, so it starts in the state `srand(1)` leaves.
    let mut random = Random::new(1);

    if silk_random_switching != 0 {
        println!("switching encoding parameters every {silk_random_switching}th frame");
    }
    let mut mode_switch_time = 48_000;
    if let Some(steps) = mode_list {
        eprintln!("File size is {} bytes", input.len());
        mode_switch_time =
            i32::try_from(input.len() / format.size() / channels / steps.len()).unwrap_or(i32::MAX);
        eprintln!("Switching mode every {mode_switch_time} samples");
    }

    let mut states = States::<B> {
        encoder: None,
        decoder: None,
        #[cfg(feature = "dred")]
        dred: None,
    };
    let mut skip = 0;
    if let Some(settings) = encoder {
        let mut enc = B::opus_encoder_create(
            sampling_rate,
            channels as i32,
            i32::from(settings.application),
        )
        .map_err(Error::EncoderCreate)?;
        // C builds its encoder with the built-in weights.
        if program.weights.is_none() {
            check_weights(B::enc_load_dnn_weights(&mut enc))?;
        }
        B::enc_set_bitrate(&mut enc, bitrate_bps);
        B::enc_set_bandwidth(
            &mut enc,
            settings.bandwidth.map_or(OPUS_AUTO, Bandwidth::into_opus),
        );
        B::enc_set_vbr(&mut enc, i32::from(!settings.cbr));
        B::enc_set_vbr_constraint(&mut enc, i32::from(settings.cvbr));
        B::enc_set_complexity(&mut enc, i32::from(settings.complexity));
        B::enc_set_inband_fec(&mut enc, use_inbandfec);
        B::enc_set_force_channels(&mut enc, if settings.forcemono { 1 } else { OPUS_AUTO });
        B::enc_set_dtx(&mut enc, i32::from(settings.dtx));
        B::enc_set_packet_loss_perc(&mut enc, packet_loss_perc);
        skip = B::enc_get_lookahead(&mut enc);
        let lsb_depth = if format == SampleFormat::S16 { 16 } else { 24 };
        B::enc_set_lsb_depth(&mut enc, lsb_depth);
        B::enc_set_expert_frame_duration(&mut enc, OPUS_FRAMESIZE_ARG);
        if settings.dred > 0 {
            B::enc_set_dred_duration(&mut enc, settings.dred);
        }
        if silk_random_switching != 0 {
            B::enc_set_force_mode(&mut enc, MODE_SILK_ONLY);
            random = Random::new(0);
        }
        #[cfg(feature = "qext")]
        B::enc_set_qext(&mut enc, i32::from(settings.qext));
        states.encoder = Some(enc);
    }
    if let Some(settings) = decoder {
        let mut dec =
            B::opus_decoder_create(sampling_rate, channels as i32).map_err(Error::DecoderCreate)?;
        // C builds its decoder with the built-in weights.
        if program.weights.is_none() {
            check_weights(B::dec_load_dnn_weights(&mut dec))?;
        }
        let mut dec_complexity = i32::from(settings.complexity);
        if settings.osce_bwe {
            B::dec_set_osce_bwe(&mut dec, 1);
            dec_complexity = dec_complexity.max(4);
        }
        B::dec_set_complexity(&mut dec, dec_complexity);
        B::dec_set_ignore_extensions(&mut dec, i32::from(settings.ignore_extensions));
        states.decoder = Some(dec);
    }

    let bandwidth_string = match encoder.and_then(|e| e.bandwidth) {
        Some(Bandwidth::Narrowband) => "narrowband",
        Some(Bandwidth::Mediumband) => "mediumband",
        Some(Bandwidth::Wideband) => "wideband",
        Some(Bandwidth::SuperWideband) => "superwideband",
        Some(Bandwidth::Fullband) => "fullband",
        None => "auto bandwidth",
    };
    if decode_only {
        eprintln!("Decoding with {sampling_rate} Hz output ({channels} channels)");
    } else {
        eprintln!(
            "Encoding {sampling_rate} Hz input at {:.3} kb/s in {bandwidth_string} with \
             {frame_size}-sample frames.",
            f64::from(bitrate_bps) * 0.001
        );
    }

    let mut pcm_in = vec![0i32; max_frame_size * channels];
    let mut pcm_out = vec![0i32; max_frame_size * channels];
    // Input and output share this buffer, so stale output can reach the encoder as upstream's
    // does.
    let mut fbytes = vec![0u8; max_frame_size * channels * 4];
    let mut data = vec![0u8; max_payload_bytes];
    if let (Some(settings), Some(enc)) = (encoder, states.encoder.as_mut())
        && settings.delayed_decision
    {
        let variable_duration = if frame_size == sampling_rate / 400 {
            OPUS_FRAMESIZE_2_5_MS
        } else if frame_size == sampling_rate / 200 {
            OPUS_FRAMESIZE_5_MS
        } else if frame_size == sampling_rate / 100 {
            OPUS_FRAMESIZE_10_MS
        } else if frame_size == sampling_rate / 50 {
            OPUS_FRAMESIZE_20_MS
        } else if frame_size == sampling_rate / 25 {
            OPUS_FRAMESIZE_40_MS
        } else if frame_size == 3 * sampling_rate / 50 {
            OPUS_FRAMESIZE_60_MS
        } else if frame_size == 4 * sampling_rate / 50 {
            OPUS_FRAMESIZE_80_MS
        } else if frame_size == 5 * sampling_rate / 50 {
            OPUS_FRAMESIZE_100_MS
        } else {
            OPUS_FRAMESIZE_120_MS
        };
        B::enc_set_expert_frame_duration(enc, variable_duration);
        frame_size = 2 * sampling_rate;
    }
    #[cfg(feature = "dred")]
    if states.decoder.is_some() {
        states.dred = match (B::dred_decoder_create(), B::dred_alloc()) {
            (Ok(dred_decoder), Ok(dred)) => Some((dred_decoder, dred)),
            (Ok(dred_decoder), Err(_)) => {
                B::dred_decoder_destroy(dred_decoder);
                None
            }
            (Err(_), Ok(dred)) => {
                B::dred_free(dred);
                None
            }
            (Err(_), Err(_)) => None,
        };
    }
    if let Some(blob) = &program.weights {
        if let Some(enc) = states.encoder.as_mut() {
            check_weights(B::enc_set_dnn_blob(enc, blob))?;
        }
        if let Some(dec) = states.decoder.as_mut() {
            check_weights(B::dec_set_dnn_blob(dec, blob))?;
        }
        #[cfg(feature = "dred")]
        if let Some((dred_decoder, _)) = states.dred.as_mut() {
            check_weights(B::dred_set_dnn_blob(dred_decoder, blob))?;
        }
    }

    let item = format.size() * channels;
    let mut position = 0;
    let mut stop = false;
    let mut remaining = 0;
    let mut nb_encoded = 0;
    let mut tot_in = 0u64;
    let mut tot_out = 0u64;
    let mut count = 0i32;
    let mut count_act = 0i32;
    let mut bits = 0.0f64;
    let mut bits_max = 0.0f64;
    let mut bits_act = 0.0f64;
    let mut bits2 = 0.0f64;
    let mut tot_samples = 0.0f64;
    let mut lost_prev = 1;
    let mut lost_count = 0;
    let mut dec_final_range = 0u32;
    let mut delayed_celt = false;
    let mut newsize = 0;
    let mut curr_mode = 0;
    let mut curr_mode_count = 0;
    let mut silk_frame_counter = 0u32;
    while !stop {
        let mut len: i32;
        let mut enc_final_range: u32;
        if let Some(enc) = states.encoder.as_mut() {
            if delayed_celt {
                frame_size = newsize;
                delayed_celt = false;
            } else if random_framesize && random.next() % 20 == 0 {
                newsize = match random.next() % 6 {
                    0 => sampling_rate / 400,
                    1 => sampling_rate / 200,
                    2 => sampling_rate / 100,
                    3 => sampling_rate / 50,
                    4 => sampling_rate / 25,
                    _ => 3 * sampling_rate / 50,
                };
                while newsize < sampling_rate / 25
                    && bitrate_bps.wrapping_sub(sweep_bps.wrapping_abs())
                        <= 3 * 12 * sampling_rate / newsize
                {
                    newsize *= 2;
                }
                if newsize < sampling_rate / 100 && frame_size >= sampling_rate / 100 {
                    B::enc_set_force_mode(enc, MODE_CELT_ONLY);
                    delayed_celt = true;
                } else {
                    frame_size = newsize;
                }
            }
            if random_fec && random.next() % 30 == 0 {
                // Upstream's `OPUS_SET_INBAND_FEC` evaluates its argument twice, so it draws twice
                // and keeps the second draw.
                random.next();
                B::enc_set_inband_fec(enc, i32::from(random.next() % 4 == 0));
            }
        }
        if let Some(enc) = states.encoder.as_mut() {
            if let Some(&[mode, bandwidth, size, mode_channels]) =
                mode_list.and_then(|steps| steps.get(curr_mode))
            {
                B::enc_set_bandwidth(enc, bandwidth);
                B::enc_set_force_mode(enc, mode);
                B::enc_set_force_channels(enc, mode_channels);
                frame_size = size * sampling_rate / 48_000;
            }
            if silk_random_switching != 0 {
                silk_frame_counter += 1;
                if silk_frame_counter.is_multiple_of(silk_random_switching) {
                    randomize_encoder::<B>(enc, &mut random);
                }
            }
            let frame_samples = frame_size as usize * channels;
            // C's fread copies a partial last sample into the buffer too, but does not count it.
            let wanted = usize::try_from(frame_size - remaining).unwrap_or(0) * item;
            let unread = input.get(position..).unwrap_or_default();
            let read = unread.get(..wanted).unwrap_or(unread);
            fbytes
                .iter_mut()
                .zip(read)
                .for_each(|(byte, &value)| *byte = value);
            position += read.len();
            let curr_read = (read.len() / item) as i32;
            tot_in += curr_read as u64;
            read_samples(
                format,
                &fbytes,
                pcm_in.get_mut(..frame_samples).unwrap_or_default(),
            );
            if curr_read + remaining < frame_size {
                let start = (curr_read + remaining).max(0) as usize * channels;
                pcm_in
                    .iter_mut()
                    .take(frame_samples)
                    .skip(start)
                    .for_each(|s| *s = 0);
                if encode_only {
                    stop = true;
                }
            }
            len = B::opus_encode24(enc, &pcm_in, frame_size, &mut data);
            if len < 0 {
                return Err(Error::Encode(len));
            }
            nb_encoded =
                B::packet_samples(data.get(..len as usize).unwrap_or_default(), sampling_rate);
            remaining = frame_size - nb_encoded;
            if nb_encoded >= 0 && remaining > 0 {
                let start = nb_encoded as usize * channels;
                pcm_in.copy_within(start..start + remaining as usize * channels, 0);
            }
            if sweep_bps != 0 {
                bitrate_bps = bitrate_bps.wrapping_add(sweep_bps);
                if sweep_max != 0 && (bitrate_bps > sweep_max || bitrate_bps < sweep_min) {
                    sweep_bps = sweep_bps.wrapping_neg();
                }
                bitrate_bps = bitrate_bps.max(1000);
                B::enc_set_bitrate(enc, bitrate_bps);
            }
            enc_final_range = B::enc_get_final_range(enc);
            curr_mode_count += frame_size;
            if curr_mode_count > mode_switch_time
                && mode_list.is_some_and(|steps| curr_mode + 1 < steps.len())
            {
                curr_mode += 1;
                curr_mode_count = 0;
            }
        } else {
            let Some(&header) = input.get(position..).and_then(<[u8]>::first_chunk::<4>) else {
                break;
            };
            position += 4;
            len = u32::from_be_bytes(header) as i32;
            if len < 0 || len as usize > max_payload_bytes {
                eprintln!("Invalid payload length: {len}");
                break;
            }
            let Some(&range) = input.get(position..).and_then(<[u8]>::first_chunk::<4>) else {
                break;
            };
            position += 4;
            enc_final_range = u32::from_be_bytes(range);
            let unread = input.get(position..).unwrap_or_default();
            let read = unread.get(..len as usize).unwrap_or(unread);
            data.iter_mut()
                .zip(read)
                .for_each(|(byte, &value)| *byte = value);
            position += read.len();
            if read.len() != len as usize {
                eprintln!("Ran out of input, expecting {len} bytes got {}", read.len());
                break;
            }
        }

        let mut lost = if encode_only && !enc_loss {
            0
        } else if let Some(file) = loss_file.as_mut() {
            file.next().unwrap_or(0)
        } else {
            i32::from(packet_loss_perc > 0 && random.next() % 100 < packet_loss_perc)
        };
        let packet = data.get(..len as usize).unwrap_or_default();
        if encode_only {
            if lost != 0 {
                enc_final_range = 0;
                len = 0;
            }
            output.write_all(&(len as u32).to_be_bytes())?;
            output.write_all(&enc_final_range.to_be_bytes())?;
            output.write_all(data.get(..len as usize).unwrap_or_default())?;
            tot_samples += f64::from(nb_encoded);
        } else if let Some(dec) = states.decoder.as_mut() {
            if len == 0 {
                lost = 1;
            }
            let mut run_decoder = if lost != 0 {
                lost_count += 1;
                0
            } else {
                1
            };
            if run_decoder != 0 {
                run_decoder += lost_count;
            }
            // Without DRED, C's `opus_dred_parse` fails and leaves no DRED input.
            #[cfg(feature = "dred")]
            let mut dred_input = 0;
            #[cfg(feature = "dred")]
            if lost == 0
                && lost_count > 0
                && let Some((dred_decoder, dred)) = states.dred.as_mut()
            {
                let gap = lost_count * B::dec_get_last_packet_duration(dec);
                let mut dred_end = 0;
                let ret = B::dred_parse(
                    dred_decoder,
                    dred,
                    packet,
                    sampling_rate.min(gap.max(0)),
                    sampling_rate,
                    &mut dred_end,
                );
                dred_input = ret.max(0);
            }
            for fr in 0..run_decoder {
                let mut output_samples;
                if fr == lost_count - 1 && B::packet_has_lbrr(packet) != 0 {
                    output_samples = B::dec_get_last_packet_duration(dec);
                    output_samples = B::opus_decode24(dec, packet, &mut pcm_out, output_samples, 1);
                } else if fr < lost_count {
                    let frame_size = B::dec_get_last_packet_duration(dec);
                    #[cfg(feature = "dred")]
                    {
                        output_samples = match states.dred.as_ref().filter(|_| dred_input > 0) {
                            Some((_, dred)) => B::dec_dred_decode24(
                                dec,
                                dred,
                                (lost_count - fr) * frame_size,
                                &mut pcm_out,
                                frame_size,
                            ),
                            None => B::opus_decode24(dec, &[], &mut pcm_out, frame_size, 0),
                        };
                    }
                    #[cfg(not(feature = "dred"))]
                    {
                        output_samples = B::opus_decode24(dec, &[], &mut pcm_out, frame_size, 0);
                    }
                } else {
                    output_samples =
                        B::opus_decode24(dec, packet, &mut pcm_out, max_frame_size as i32, 0);
                }
                if output_samples > 0 {
                    if !decode_only && tot_out + output_samples as u64 > tot_in {
                        stop = true;
                        output_samples = (tot_in - tot_out) as i32;
                    }
                    if output_samples > skip {
                        let start = skip as usize * channels;
                        let end = output_samples as usize * channels;
                        let written = write_samples(
                            format,
                            pcm_out.get(start..end).unwrap_or_default(),
                            &mut fbytes,
                        );
                        output.write_all(fbytes.get(..written).unwrap_or_default())?;
                        tot_out += (output_samples - skip) as u64;
                    }
                    skip = if output_samples < skip {
                        skip - output_samples
                    } else {
                        0
                    };
                } else {
                    eprintln!("error decoding frame: {}", opus_strerror(output_samples));
                }
                tot_samples += f64::from(output_samples);
            }
        }

        if let Some(dec) = states.decoder.as_mut() {
            dec_final_range = B::dec_get_final_range(dec);
        }
        if enc_final_range != 0
            && !encode_only
            && lost == 0
            && lost_prev == 0
            && dec_final_range != enc_final_range
        {
            return Err(Error::RangeMismatch {
                frame: count,
                encoder: enc_final_range,
                decoder: dec_final_range,
            });
        }

        lost_prev = lost;
        if lost == 0 {
            lost_count = 0;
        }
        if count >= use_inbandfec {
            let packet_bits = f64::from(len * 8);
            bits += packet_bits;
            bits_max = if packet_bits > bits_max {
                packet_bits
            } else {
                bits_max
            };
            bits2 += f64::from(len) * f64::from(len) * 64.0;
            if !decode_only {
                let frame_samples = frame_size as usize * channels;
                let mut nrg = pcm_in
                    .iter()
                    .take(frame_samples)
                    .fold(0.0f64, |nrg, &s| nrg + f64::from(s) * f64::from(s));
                nrg /= f64::from(frame_size * channels as i32);
                if nrg > 1e5 {
                    bits_act += packet_bits;
                    count_act += 1;
                }
            }
        }
        count += 1;
    }

    if decode_only && count > 0 {
        frame_size = (tot_samples / f64::from(count)) as i32;
    }
    count -= use_inbandfec;
    if tot_samples >= 1.0 && count > 0 && frame_size != 0 {
        let rate = f64::from(sampling_rate);
        let frame = f64::from(frame_size);
        let count = f64::from(count);
        eprintln!(
            "average bitrate:             {:7.3} kb/s",
            1e-3 * bits * rate / tot_samples
        );
        eprintln!(
            "maximum bitrate:             {:7.3} kb/s",
            1e-3 * bits_max * rate / frame
        );
        if !decode_only {
            eprintln!(
                "active bitrate:              {:7.3} kb/s",
                1e-3 * bits_act * rate / (1e-15 + frame * f64::from(count_act))
            );
        }
        let var = (bits2 / count - bits * bits / (count * count)).max(0.0);
        eprintln!(
            "bitrate standard deviation:  {:7.3} kb/s",
            1e-3 * var.sqrt() * rate / frame
        );
    } else {
        eprintln!("bitrate statistics are undefined");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::LossFile;

    fn read_all(text: &[u8]) -> Vec<Option<i32>> {
        let mut file = LossFile { text, position: 0 };
        (0..6).map(|_| file.next()).collect()
    }

    #[test]
    fn loss_file_reads_integers_as_fscanf_does() {
        assert_eq!(
            read_all(b" 1\n0\t\x0b-2 +3"),
            [Some(1), Some(0), Some(-2), Some(3), None, None]
        );
    }

    #[test]
    fn loss_file_stops_at_text_that_is_not_an_integer() {
        assert_eq!(read_all(b"1 x 1"), [Some(1), None, None, None, None, None]);
        assert_eq!(read_all(b"-x 1"), [None, None, None, None, None, None]);
    }

    #[test]
    fn loss_file_keeps_the_low_bits_of_large_values() {
        assert_eq!(
            read_all(b"4294967296 4294967297 99999999999999999999999")[..3],
            [Some(0), Some(1), Some(-1)]
        );
    }
}
