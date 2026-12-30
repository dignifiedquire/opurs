use std::{path::PathBuf, str::FromStr};

use libopus_sys::{
    OPUS_APPLICATION_AUDIO, OPUS_APPLICATION_RESTRICTED_LOWDELAY, OPUS_APPLICATION_VOIP,
    OPUS_BANDWIDTH_FULLBAND, OPUS_BANDWIDTH_MEDIUMBAND, OPUS_BANDWIDTH_NARROWBAND,
    OPUS_BANDWIDTH_SUPERWIDEBAND, OPUS_BANDWIDTH_WIDEBAND,
};

use super::MAX_PACKET;

#[derive(Debug, Copy, Clone)]
pub enum Application {
    Voip,
    Audio,
    RestrictedLowDelay,
}

impl Application {
    #[must_use]
    pub fn into_opus(self) -> i32 {
        match self {
            Self::Voip => OPUS_APPLICATION_VOIP,
            Self::Audio => OPUS_APPLICATION_AUDIO,
            Self::RestrictedLowDelay => OPUS_APPLICATION_RESTRICTED_LOWDELAY,
        }
    }
}

impl FromStr for Application {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "voip" => Ok(Self::Voip),
            "audio" => Ok(Self::Audio),
            "restricted-lowdelay" => Ok(Self::RestrictedLowDelay),
            _ => Err("Unsupported application"),
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub enum SampleRate {
    R96000,
    R48000,
    R24000,
    R16000,
    R12000,
    R8000,
}

impl FromStr for SampleRate {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s
            .parse()
            .map_err(|_| "Cannot parse the sample rate as number")?;

        match s {
            96000 => Ok(Self::R96000),
            48000 => Ok(Self::R48000),
            24000 => Ok(Self::R24000),
            16000 => Ok(Self::R16000),
            12000 => Ok(Self::R12000),
            8000 => Ok(Self::R8000),
            _ => Err("Unsupported sample rate"),
        }
    }
}

impl From<SampleRate> for usize {
    fn from(value: SampleRate) -> Self {
        match value {
            SampleRate::R96000 => 96000,
            SampleRate::R48000 => 48000,
            SampleRate::R24000 => 24000,
            SampleRate::R16000 => 16000,
            SampleRate::R12000 => 12000,
            SampleRate::R8000 => 8000,
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub enum Channels {
    Mono,
    Stereo,
}

impl FromStr for Channels {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "1" => Ok(Self::Mono),
            "2" => Ok(Self::Stereo),
            _ => Err("Unsupported number of channels"),
        }
    }
}

impl From<Channels> for usize {
    fn from(value: Channels) -> Self {
        match value {
            Channels::Mono => 1,
            Channels::Stereo => 2,
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub enum Bandwidth {
    Narrowband,
    Mediumband,
    Wideband,
    SuperWideband,
    Fullband,
}

impl Bandwidth {
    #[must_use]
    pub fn into_opus(self) -> i32 {
        match self {
            Self::Narrowband => OPUS_BANDWIDTH_NARROWBAND,
            Self::Mediumband => OPUS_BANDWIDTH_MEDIUMBAND,
            Self::Wideband => OPUS_BANDWIDTH_WIDEBAND,
            Self::SuperWideband => OPUS_BANDWIDTH_SUPERWIDEBAND,
            Self::Fullband => OPUS_BANDWIDTH_FULLBAND,
        }
    }
}

impl FromStr for Bandwidth {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "NB" => Ok(Self::Narrowband),
            "MB" => Ok(Self::Mediumband),
            "WB" => Ok(Self::Wideband),
            "SWB" => Ok(Self::SuperWideband),
            "FB" => Ok(Self::Fullband),
            _ => Err("Unsupported bandwidth"),
        }
    }
}

#[derive(Debug, Copy, Clone, Default)]
pub enum FrameSize {
    Ms2_5,
    Ms5,
    Ms10,
    #[default]
    Ms20,
    Ms40,
    Ms60,
    Ms80,
    Ms100,
    Ms120,
}

impl FrameSize {
    #[must_use]
    pub fn samples_for_rate(self, rate: SampleRate) -> usize {
        let rate: usize = rate.into();
        match self {
            Self::Ms2_5 => rate / 400,
            Self::Ms5 => rate / 200,
            Self::Ms10 => rate / 100,
            Self::Ms20 => rate / 50,
            Self::Ms40 => rate / 25,
            Self::Ms60 => 3 * rate / 50,
            Self::Ms80 => 4 * rate / 50,
            Self::Ms100 => 5 * rate / 50,
            Self::Ms120 => 6 * rate / 50,
        }
    }
}

impl FromStr for FrameSize {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "2.5" => Ok(Self::Ms2_5),
            "5" => Ok(Self::Ms5),
            "10" => Ok(Self::Ms10),
            "20" => Ok(Self::Ms20),
            "40" => Ok(Self::Ms40),
            "60" => Ok(Self::Ms60),
            "80" => Ok(Self::Ms80),
            "100" => Ok(Self::Ms100),
            "120" => Ok(Self::Ms120),
            _ => Err("Unsupported frame size"),
        }
    }
}

#[derive(Debug, Copy, Clone, Default)]
pub enum Complexity {
    C0,
    C1,
    C2,
    C3,
    C4,
    C5,
    C6,
    C7,
    C8,
    C9,
    #[default]
    C10,
}

impl FromStr for Complexity {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "0" => Ok(Self::C0),
            "1" => Ok(Self::C1),
            "2" => Ok(Self::C2),
            "3" => Ok(Self::C3),
            "4" => Ok(Self::C4),
            "5" => Ok(Self::C5),
            "6" => Ok(Self::C6),
            "7" => Ok(Self::C7),
            "8" => Ok(Self::C8),
            "9" => Ok(Self::C9),
            "10" => Ok(Self::C10),
            _ => Err("Unknown complexity"),
        }
    }
}

impl From<Complexity> for i32 {
    fn from(value: Complexity) -> Self {
        match value {
            Complexity::C0 => 0,
            Complexity::C1 => 1,
            Complexity::C2 => 2,
            Complexity::C3 => 3,
            Complexity::C4 => 4,
            Complexity::C5 => 5,
            Complexity::C6 => 6,
            Complexity::C7 => 7,
            Complexity::C8 => 8,
            Complexity::C9 => 9,
            Complexity::C10 => 10,
        }
    }
}

#[derive(Debug, Copy, Clone, Default)]
pub struct CommonOptions {
    /// Enable SILK inband FEC
    pub inbandfec: bool,
    /// Simulate packet loss, in percent (0-100)
    pub loss: u32,
    /// Ignore extensions found in packet padding (decoder only).
    pub ignore_extensions: bool,
    /// Enable OSCE bandwidth extension (single-stream decoder only). Requires `osce` feature.
    pub osce_bwe: bool,
}

#[derive(Debug, Copy, Clone)]
pub struct EncoderOptions {
    pub cbr: bool,
    pub bandwidth: Option<Bandwidth>,
    pub framesize: FrameSize,
    pub max_payload: usize,
    pub complexity: Complexity,
    pub forcemono: bool,
    pub cvbr: bool,
    pub delayed_decision: bool,
    pub dtx: bool,
    pub common: CommonOptions,
    /// DRED duration in frames (0 = disabled). Requires `dred` feature.
    pub dred_duration: i32,
    /// Packet loss the encoder expects, in percent (0-100). At 0, VBR packets have no DRED.
    pub expected_loss: u32,
    /// Enable QEXT (96 kHz Opus HD path). Requires `qext` feature.
    pub qext: bool,
}

impl Default for EncoderOptions {
    fn default() -> Self {
        Self {
            cbr: false,
            bandwidth: None,
            framesize: FrameSize::Ms20,
            max_payload: MAX_PACKET,
            complexity: Complexity::C10,
            forcemono: false,
            cvbr: false,
            delayed_decision: false,
            dtx: false,
            common: CommonOptions::default(),
            dred_duration: 0,
            expected_loss: 0,
            qext: false,
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub struct EncodeArgs {
    pub application: Application,
    pub sample_rate: SampleRate,
    pub channels: Channels,
    pub bitrate: u32,
    pub options: EncoderOptions,
}

#[derive(Debug, Copy, Clone)]
pub struct DecodeArgs {
    pub sample_rate: SampleRate,
    pub channels: Channels,
    pub options: CommonOptions,
    /// Decoder complexity (0-10). Controls Deep PLC (>=5) and OSCE (>=6) activation.
    pub complexity: Option<Complexity>,
}

/// Multistream layout configuration.
#[derive(Debug, Clone)]
pub struct MultistreamLayout {
    pub channels: i32,
    pub streams: i32,
    pub coupled_streams: i32,
    pub mapping: Vec<u8>,
}

impl MultistreamLayout {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.channels < 1 {
            return Err("channels must be >= 1");
        }
        if self.streams < 1 {
            return Err("streams must be >= 1");
        }
        if self.coupled_streams < 0 || self.coupled_streams > self.streams {
            return Err("invalid coupled_streams");
        }
        if self.mapping.len() != self.channels as usize {
            return Err("mapping length must match channel count");
        }
        Ok(())
    }
}

/// Parse a multistream channel mapping string, or generate identity mapping.
pub fn parse_multistream_mapping(
    mapping: Option<&str>,
    channels: i32,
) -> Result<Vec<u8>, &'static str> {
    if channels < 1 {
        return Err("channels must be >= 1");
    }
    if channels > 255 {
        return Err("channels must be <= 255");
    }

    if let Some(mapping) = mapping {
        let mut values = Vec::with_capacity(channels as usize);
        for raw in mapping.split(',') {
            let value = raw
                .trim()
                .parse::<u16>()
                .map_err(|_| "invalid mapping value")?;
            if value > 255 {
                return Err("mapping value must be <= 255");
            }
            values.push(value as u8);
        }
        if values.len() != channels as usize {
            return Err("mapping length must equal channel count");
        }
        Ok(values)
    } else {
        Ok((0..channels).map(|v| v as u8).collect())
    }
}

/// Arguments for multistream encode helper.
#[derive(Debug, Clone)]
pub struct MultistreamEncodeArgs {
    pub application: Application,
    pub sample_rate: SampleRate,
    pub layout: MultistreamLayout,
    pub bitrate: u32,
    pub options: EncoderOptions,
}

/// Arguments for multistream decode helper.
#[derive(Debug, Clone)]
pub struct MultistreamDecodeArgs {
    pub sample_rate: SampleRate,
    pub layout: MultistreamLayout,
    pub options: CommonOptions,
    pub complexity: Option<Complexity>,
}

/// Options for DNN weight loading (shared between encode and decode).
#[derive(Debug, Clone, Default)]
pub struct DnnOptions {
    /// Path to an external weights blob file. If `None`, compiled-in weights are used.
    pub weights_file: Option<PathBuf>,
}
