//! Value types for the `OPUS_*` integer constants and ranges of the C API.
//!
//! These types are designed for Rust users. Where the C API uses `OPUS_AUTO`
//! as a sentinel value, the Rust API uses `Option<T>` instead — the `Auto`
//! concept does not appear in these enums (except `Bitrate`, where it is a
//! distinct configuration mode).
//!
//! See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__ctlvalues.html>

use crate::{
    error::Error,
    opus::{
        opus_defines::*,
        opus_private::{MODE_CELT_ONLY, MODE_HYBRID, MODE_SILK_ONLY},
    },
};

/// Intended application profile for the Opus encoder.
///
/// Controls trade-offs between speech intelligibility, audio fidelity,
/// and latency.
///
/// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__ctlvalues.html>
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Application {
    /// Best for most VoIP/videoconference applications where listening
    /// quality and intelligibility matter most.
    Voip,
    /// Best for broadcast/high-fidelity application where the decoded
    /// audio should be as close as possible to the input.
    Audio,
    /// Only use when lowest-achievable latency is what matters most.
    /// Voice-optimized modes will not be used.
    RestrictedLowDelay,
    /// Restricted SILK mode.
    RestrictedSilk,
    /// Restricted CELT mode.
    RestrictedCelt,
}

impl TryFrom<i32> for Application {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            OPUS_APPLICATION_VOIP => Ok(Application::Voip),
            OPUS_APPLICATION_AUDIO => Ok(Application::Audio),
            OPUS_APPLICATION_RESTRICTED_LOWDELAY => Ok(Application::RestrictedLowDelay),
            OPUS_APPLICATION_RESTRICTED_SILK => Ok(Application::RestrictedSilk),
            OPUS_APPLICATION_RESTRICTED_CELT => Ok(Application::RestrictedCelt),
            _ => Err(Error::BadArg),
        }
    }
}

impl From<Application> for i32 {
    fn from(value: Application) -> Self {
        match value {
            Application::Voip => OPUS_APPLICATION_VOIP,
            Application::Audio => OPUS_APPLICATION_AUDIO,
            Application::RestrictedLowDelay => OPUS_APPLICATION_RESTRICTED_LOWDELAY,
            Application::RestrictedSilk => OPUS_APPLICATION_RESTRICTED_SILK,
            Application::RestrictedCelt => OPUS_APPLICATION_RESTRICTED_CELT,
        }
    }
}

/// Channel count configuration.
///
/// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__encoder.html>
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Channels {
    /// Mono (single channel).
    Mono,
    /// Stereo (two channels, interleaved).
    Stereo,
}

impl TryFrom<i32> for Channels {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Channels::Mono),
            2 => Ok(Channels::Stereo),
            _ => Err(Error::BadArg),
        }
    }
}

impl From<Channels> for i32 {
    fn from(value: Channels) -> Self {
        match value {
            Channels::Mono => 1,
            Channels::Stereo => 2,
        }
    }
}

/// Audio bandwidth.
///
/// Represents a resolved bandwidth — the actual frequency range used for
/// encoding or decoded from a packet. When configuring the encoder, use
/// `Option<Bandwidth>` where `None` means auto-detection.
///
/// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__ctlvalues.html>
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Bandwidth {
    /// 4 kHz passband.
    Narrowband,
    /// 6 kHz passband.
    Mediumband,
    /// 8 kHz passband.
    Wideband,
    /// 12 kHz passband.
    Superwideband,
    /// 20 kHz passband (full audio range).
    Fullband,
}

impl TryFrom<i32> for Bandwidth {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            OPUS_BANDWIDTH_NARROWBAND => Ok(Bandwidth::Narrowband),
            OPUS_BANDWIDTH_MEDIUMBAND => Ok(Bandwidth::Mediumband),
            OPUS_BANDWIDTH_WIDEBAND => Ok(Bandwidth::Wideband),
            OPUS_BANDWIDTH_SUPERWIDEBAND => Ok(Bandwidth::Superwideband),
            OPUS_BANDWIDTH_FULLBAND => Ok(Bandwidth::Fullband),
            _ => Err(Error::BadArg),
        }
    }
}

impl From<Bandwidth> for i32 {
    fn from(value: Bandwidth) -> Self {
        match value {
            Bandwidth::Narrowband => OPUS_BANDWIDTH_NARROWBAND,
            Bandwidth::Mediumband => OPUS_BANDWIDTH_MEDIUMBAND,
            Bandwidth::Wideband => OPUS_BANDWIDTH_WIDEBAND,
            Bandwidth::Superwideband => OPUS_BANDWIDTH_SUPERWIDEBAND,
            Bandwidth::Fullband => OPUS_BANDWIDTH_FULLBAND,
        }
    }
}

/// Signal type hint for the encoder.
///
/// Providing a hint allows the encoder to make better mode decisions.
/// When configuring the encoder, use `Option<Signal>` where `None` means
/// auto-detection.
///
/// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__ctlvalues.html>
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Signal {
    /// Bias toward LPC or Hybrid modes, optimized for speech.
    Voice,
    /// Bias toward MDCT modes, optimized for music.
    Music,
}

impl TryFrom<i32> for Signal {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            OPUS_SIGNAL_VOICE => Ok(Signal::Voice),
            OPUS_SIGNAL_MUSIC => Ok(Signal::Music),
            _ => Err(Error::BadArg),
        }
    }
}

impl From<Signal> for i32 {
    fn from(value: Signal) -> Self {
        match value {
            Signal::Voice => OPUS_SIGNAL_VOICE,
            Signal::Music => OPUS_SIGNAL_MUSIC,
        }
    }
}

/// Expert frame duration control for the encoder.
///
/// The encoder setter takes `Option<FrameDuration>`, where `None` (the default)
/// uses the duration of the frame given to `encode`.
///
/// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__ctlvalues.html>
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum FrameDuration {
    /// Use 2.5 ms frames.
    Ms2_5,
    /// Use 5 ms frames.
    Ms5,
    /// Use 10 ms frames.
    Ms10,
    /// Use 20 ms frames.
    Ms20,
    /// Use 40 ms frames.
    Ms40,
    /// Use 60 ms frames.
    Ms60,
    /// Use 80 ms frames.
    Ms80,
    /// Use 100 ms frames.
    Ms100,
    /// Use 120 ms frames.
    Ms120,
}

impl TryFrom<i32> for FrameDuration {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            OPUS_FRAMESIZE_2_5_MS => Ok(FrameDuration::Ms2_5),
            OPUS_FRAMESIZE_5_MS => Ok(FrameDuration::Ms5),
            OPUS_FRAMESIZE_10_MS => Ok(FrameDuration::Ms10),
            OPUS_FRAMESIZE_20_MS => Ok(FrameDuration::Ms20),
            OPUS_FRAMESIZE_40_MS => Ok(FrameDuration::Ms40),
            OPUS_FRAMESIZE_60_MS => Ok(FrameDuration::Ms60),
            OPUS_FRAMESIZE_80_MS => Ok(FrameDuration::Ms80),
            OPUS_FRAMESIZE_100_MS => Ok(FrameDuration::Ms100),
            OPUS_FRAMESIZE_120_MS => Ok(FrameDuration::Ms120),
            _ => Err(Error::BadArg),
        }
    }
}

impl From<FrameDuration> for i32 {
    fn from(value: FrameDuration) -> Self {
        match value {
            FrameDuration::Ms2_5 => OPUS_FRAMESIZE_2_5_MS,
            FrameDuration::Ms5 => OPUS_FRAMESIZE_5_MS,
            FrameDuration::Ms10 => OPUS_FRAMESIZE_10_MS,
            FrameDuration::Ms20 => OPUS_FRAMESIZE_20_MS,
            FrameDuration::Ms40 => OPUS_FRAMESIZE_40_MS,
            FrameDuration::Ms60 => OPUS_FRAMESIZE_60_MS,
            FrameDuration::Ms80 => OPUS_FRAMESIZE_80_MS,
            FrameDuration::Ms100 => OPUS_FRAMESIZE_100_MS,
            FrameDuration::Ms120 => OPUS_FRAMESIZE_120_MS,
        }
    }
}

/// Audio sample rate for the Opus codec.
///
/// All standard Opus sample rates are supported. The 96 kHz rate is only
/// available when the `qext` feature is enabled.
///
/// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__encoder.html>
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SampleRate {
    /// 8000 Hz (narrowband telephony).
    Hz8000,
    /// 12000 Hz (mediumband).
    Hz12000,
    /// 16000 Hz (wideband telephony).
    Hz16000,
    /// 24000 Hz.
    Hz24000,
    /// 48000 Hz (full audio, default).
    Hz48000,
    /// 96000 Hz (QEXT extended range; requires `qext` feature).
    #[cfg(feature = "qext")]
    Hz96000,
}

impl TryFrom<i32> for SampleRate {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            8000 => Ok(SampleRate::Hz8000),
            12000 => Ok(SampleRate::Hz12000),
            16000 => Ok(SampleRate::Hz16000),
            24000 => Ok(SampleRate::Hz24000),
            48000 => Ok(SampleRate::Hz48000),
            #[cfg(feature = "qext")]
            96000 => Ok(SampleRate::Hz96000),
            _ => Err(Error::BadArg),
        }
    }
}

impl From<SampleRate> for i32 {
    fn from(value: SampleRate) -> Self {
        match value {
            SampleRate::Hz8000 => 8000,
            SampleRate::Hz12000 => 12000,
            SampleRate::Hz16000 => 16000,
            SampleRate::Hz24000 => 24000,
            SampleRate::Hz48000 => 48000,
            #[cfg(feature = "qext")]
            SampleRate::Hz96000 => 96000,
        }
    }
}

/// A validated channel count (1..=255).
///
/// For mono/stereo, use [`Channels::Mono`] / [`Channels::Stereo`] and convert
/// via `.into()`. For multistream/projection with more than 2 channels, use
/// [`ChannelCount::try_new`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Ord, PartialOrd)]
pub struct ChannelCount(u8);

impl ChannelCount {
    /// Create a validated channel count.
    ///
    /// Returns `Err(Error::BadArg)` if `n` is not in `1..=255`.
    pub fn try_new(n: i32) -> Result<Self, Error> {
        if (1..=255).contains(&n) {
            Ok(ChannelCount(n as u8))
        } else {
            Err(Error::BadArg)
        }
    }

    /// Return the channel count as an `i32`.
    pub fn get(self) -> i32 {
        self.0 as i32
    }
}

impl From<Channels> for ChannelCount {
    fn from(ch: Channels) -> Self {
        match ch {
            Channels::Mono => ChannelCount(1),
            Channels::Stereo => ChannelCount(2),
        }
    }
}

impl From<ChannelCount> for i32 {
    fn from(value: ChannelCount) -> Self {
        value.0 as i32
    }
}

impl From<ChannelCount> for usize {
    fn from(value: ChannelCount) -> Self {
        value.0 as usize
    }
}

/// Bitrate configuration for the Opus encoder.
///
/// `Auto` lets the encoder select a bitrate based on the configuration.
/// `Max` uses the maximum bitrate allowed for the packet size.
/// `BitsPerSecond(n)` specifies an explicit target bitrate.
///
/// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__encoderctls.html>
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Bitrate {
    /// Let the encoder choose the bitrate automatically.
    Auto,
    /// Maximum bitrate allowed by the packet size.
    Max,
    /// Explicit bitrate in bits per second.
    BitsPerSecond(u32),
}

/// Converts the value of upstream's `OPUS_SET_BITRATE` request, rejecting other values of 0 or
/// less as upstream does.
impl TryFrom<i32> for Bitrate {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            OPUS_AUTO => Ok(Bitrate::Auto),
            OPUS_BITRATE_MAX => Ok(Bitrate::Max),
            bits => u32::try_from(bits)
                .ok()
                .filter(|&bits| bits > 0)
                .map(Bitrate::BitsPerSecond)
                .ok_or(Error::BadArg),
        }
    }
}

/// Returns the value of upstream's `OPUS_SET_BITRATE` request, saturating at `i32::MAX`.
impl From<Bitrate> for i32 {
    fn from(value: Bitrate) -> Self {
        match value {
            Bitrate::Auto => OPUS_AUTO,
            Bitrate::Max => OPUS_BITRATE_MAX,
            Bitrate::BitsPerSecond(bits) => i32::try_from(bits).unwrap_or(i32::MAX),
        }
    }
}

/// Defines a `u8` newtype holding a value of the range an upstream setter accepts.
macro_rules! bounded_u8 {
    ($(#[$doc:meta])* $name:ident, $min:literal..=$max:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name(u8);

        impl $name {
            /// Returns the value as a number.
            pub const fn get(self) -> u8 {
                self.0
            }

            /// Returns a value the codec stores as `i32`, clamped into the range.
            pub(crate) fn saturating_from(value: i32) -> Self {
                Self(value.clamp($min, $max) as u8)
            }
        }

        impl TryFrom<u8> for $name {
            type Error = Error;

            fn try_from(value: u8) -> Result<Self, Self::Error> {
                if ($min..=$max).contains(&value) {
                    Ok(Self(value))
                } else {
                    Err(Error::BadArg)
                }
            }
        }
    };
}

bounded_u8!(
    /// A complexity from 0 to 10, the range upstream's `OPUS_SET_COMPLEXITY` accepts.
    Complexity,
    0..=10
);

bounded_u8!(
    /// A packet loss percentage from 0 to 100, the range upstream's `OPUS_SET_PACKET_LOSS_PERC`
    /// accepts.
    PacketLoss,
    0..=100
);

bounded_u8!(
    /// An input bit depth from 8 to 24, the range upstream's `OPUS_SET_LSB_DEPTH` accepts.
    LsbDepth,
    8..=24
);

#[cfg(feature = "dred")]
bounded_u8!(
    /// A DRED duration from 0 to 104 frames of 10 ms, the range upstream's
    /// `OPUS_SET_DRED_DURATION` accepts.
    DredDuration,
    0..=104
);

/// Bitrate control mode of the encoder.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RateControl {
    /// Constant bitrate.
    Cbr,
    /// Variable bitrate without a constraint.
    Vbr,
    /// Variable bitrate with at most one frame of buffering delay at the nominal bitrate (default).
    ConstrainedVbr,
}

/// In-band forward error correction setting of the encoder.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum InbandFec {
    /// No in-band FEC (default).
    Disabled,
    /// In-band FEC, switching to SILK at high loss rates to carry it.
    Enabled,
    /// In-band FEC without a switch to SILK for music.
    EnabledWithoutSilkSwitch,
}

/// Converts the value of upstream's `OPUS_SET_INBAND_FEC` request.
impl TryFrom<i32> for InbandFec {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(InbandFec::Disabled),
            1 => Ok(InbandFec::Enabled),
            2 => Ok(InbandFec::EnabledWithoutSilkSwitch),
            _ => Err(Error::BadArg),
        }
    }
}

/// Returns the value of upstream's `OPUS_SET_INBAND_FEC` request.
impl From<InbandFec> for i32 {
    fn from(value: InbandFec) -> Self {
        match value {
            InbandFec::Disabled => 0,
            InbandFec::Enabled => 1,
            InbandFec::EnabledWithoutSilkSwitch => 2,
        }
    }
}

/// Codec mode of an Opus frame.
///
/// The encoder setter takes `Option<Mode>`, where `None` (the default) lets the encoder choose.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Mode {
    /// SILK only, for speech at low bitrates.
    SilkOnly,
    /// SILK for the low band and CELT for the high band.
    Hybrid,
    /// CELT only, for music and low delay.
    CeltOnly,
}

/// Converts upstream's `MODE_*` value.
impl TryFrom<i32> for Mode {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            MODE_SILK_ONLY => Ok(Mode::SilkOnly),
            MODE_HYBRID => Ok(Mode::Hybrid),
            MODE_CELT_ONLY => Ok(Mode::CeltOnly),
            _ => Err(Error::BadArg),
        }
    }
}

/// Returns upstream's `MODE_*` value.
impl From<Mode> for i32 {
    fn from(value: Mode) -> Self {
        match value {
            Mode::SilkOnly => MODE_SILK_ONLY,
            Mode::Hybrid => MODE_HYBRID,
            Mode::CeltOnly => MODE_CELT_ONLY,
        }
    }
}

/// Implements the conversions of an on/off setting to and from the 0 or 1 of its upstream request.
macro_rules! request_flag {
    ($name:ident, $request:literal, $zero:ident, $one:ident) => {
        #[doc = concat!("Converts the 0 or 1 of upstream's `", $request, "` request.")]
        impl TryFrom<i32> for $name {
            type Error = Error;

            fn try_from(value: i32) -> Result<Self, Self::Error> {
                match value {
                    0 => Ok($name::$zero),
                    1 => Ok($name::$one),
                    _ => Err(Error::BadArg),
                }
            }
        }

        #[doc = concat!("Returns the 0 or 1 of upstream's `", $request, "` request.")]
        impl From<$name> for i32 {
            fn from(value: $name) -> Self {
                match value {
                    $name::$zero => 0,
                    $name::$one => 1,
                }
            }
        }
    };
}

/// Discontinuous transmission setting of the encoder.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Dtx {
    /// Every frame is sent (default).
    Disabled,
    /// Silent frames are reduced to occasional comfort noise updates.
    Enabled,
}

request_flag!(Dtx, "OPUS_SET_DTX", Disabled, Enabled);

/// Stereo phase inversion setting of intensity stereo.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PhaseInversion {
    /// Intensity stereo may invert the phase of a channel (default).
    Enabled,
    /// No phase inversion, for better mono downmixes.
    Disabled,
}

request_flag!(
    PhaseInversion,
    "OPUS_SET_PHASE_INVERSION_DISABLED",
    Enabled,
    Disabled
);

/// Inter-frame prediction setting of the encoder.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Prediction {
    /// Frames may depend on earlier frames (default).
    Enabled,
    /// Every frame decodes on its own, at a cost in quality.
    Disabled,
}

request_flag!(
    Prediction,
    "OPUS_SET_PREDICTION_DISABLED",
    Enabled,
    Disabled
);

/// Quality extension (Opus HD) setting of the encoder.
#[cfg(feature = "qext")]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Qext {
    /// Standard Opus packets (default).
    Disabled,
    /// Packets with the extended bands and precision of the quality extension.
    Enabled,
}

#[cfg(feature = "qext")]
request_flag!(Qext, "OPUS_SET_QEXT", Disabled, Enabled);

/// OSCE bandwidth extension setting of the decoder.
#[cfg(feature = "osce")]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum OsceBwe {
    /// The extension never runs (default).
    Disabled,
    /// The extension may extend wideband SILK to fullband.
    Enabled,
}

#[cfg(feature = "osce")]
request_flag!(OsceBwe, "OPUS_SET_OSCE_BWE", Disabled, Enabled);

/// Packet extension setting of the decoder.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Extensions {
    /// Extensions in the packet padding are decoded (default).
    Enabled,
    /// Extensions are ignored.
    Disabled,
}

request_flag!(Extensions, "OPUS_SET_IGNORE_EXTENSIONS", Enabled, Disabled);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn application_try_from_valid() {
        assert_eq!(Application::try_from(2048).unwrap(), Application::Voip);
        assert_eq!(Application::try_from(2049).unwrap(), Application::Audio);
        assert_eq!(
            Application::try_from(2051).unwrap(),
            Application::RestrictedLowDelay
        );
        assert_eq!(
            Application::try_from(2052).unwrap(),
            Application::RestrictedSilk
        );
        assert_eq!(
            Application::try_from(2053).unwrap(),
            Application::RestrictedCelt
        );
    }

    #[test]
    fn application_try_from_invalid() {
        assert!(Application::try_from(0).is_err());
        assert!(Application::try_from(2050).is_err());
    }

    #[test]
    fn application_into_i32() {
        assert_eq!(i32::from(Application::Voip), 2048);
        assert_eq!(i32::from(Application::Audio), 2049);
        assert_eq!(i32::from(Application::RestrictedLowDelay), 2051);
        assert_eq!(i32::from(Application::RestrictedSilk), 2052);
        assert_eq!(i32::from(Application::RestrictedCelt), 2053);
    }

    #[test]
    fn channels_roundtrip() {
        assert_eq!(i32::from(Channels::Mono), 1);
        assert_eq!(i32::from(Channels::Stereo), 2);
        assert_eq!(Channels::try_from(1).unwrap(), Channels::Mono);
        assert_eq!(Channels::try_from(2).unwrap(), Channels::Stereo);
        assert!(Channels::try_from(0).is_err());
        assert!(Channels::try_from(3).is_err());
    }

    #[test]
    fn bandwidth_all_variants() {
        let pairs = [
            (Bandwidth::Narrowband, 1101),
            (Bandwidth::Mediumband, 1102),
            (Bandwidth::Wideband, 1103),
            (Bandwidth::Superwideband, 1104),
            (Bandwidth::Fullband, 1105),
        ];
        for (variant, raw) in pairs {
            assert_eq!(Bandwidth::try_from(raw).unwrap(), variant);
            assert_eq!(i32::from(variant), raw);
        }
    }

    #[test]
    fn bandwidth_rejects_auto() {
        assert!(Bandwidth::try_from(OPUS_AUTO).is_err());
    }

    #[test]
    fn signal_roundtrip() {
        assert_eq!(Signal::try_from(3001).unwrap(), Signal::Voice);
        assert_eq!(Signal::try_from(3002).unwrap(), Signal::Music);
        assert_eq!(i32::from(Signal::Voice), 3001);
        assert_eq!(i32::from(Signal::Music), 3002);
    }

    #[test]
    fn signal_rejects_auto() {
        assert!(Signal::try_from(OPUS_AUTO).is_err());
    }

    #[test]
    fn frame_duration_all_variants() {
        let pairs = [
            (FrameDuration::Ms2_5, 5001),
            (FrameDuration::Ms5, 5002),
            (FrameDuration::Ms10, 5003),
            (FrameDuration::Ms20, 5004),
            (FrameDuration::Ms40, 5005),
            (FrameDuration::Ms60, 5006),
            (FrameDuration::Ms80, 5007),
            (FrameDuration::Ms100, 5008),
            (FrameDuration::Ms120, 5009),
        ];
        for (variant, raw) in pairs {
            assert_eq!(FrameDuration::try_from(raw).unwrap(), variant);
            assert_eq!(i32::from(variant), raw);
        }
    }

    #[test]
    fn frame_duration_leaves_framesize_arg_to_none() {
        assert_eq!(
            FrameDuration::try_from(OPUS_FRAMESIZE_ARG),
            Err(Error::BadArg)
        );
    }

    #[test]
    fn bitrate_from_i32() {
        assert_eq!(Bitrate::try_from(OPUS_AUTO), Ok(Bitrate::Auto));
        assert_eq!(Bitrate::try_from(OPUS_BITRATE_MAX), Ok(Bitrate::Max));
        assert_eq!(Bitrate::try_from(64000), Ok(Bitrate::BitsPerSecond(64000)));
        assert_eq!(Bitrate::try_from(0), Err(Error::BadArg));
        assert_eq!(Bitrate::try_from(-2), Err(Error::BadArg));
    }

    #[test]
    fn bitrate_into_i32() {
        assert_eq!(i32::from(Bitrate::Auto), OPUS_AUTO);
        assert_eq!(i32::from(Bitrate::Max), OPUS_BITRATE_MAX);
        assert_eq!(i32::from(Bitrate::BitsPerSecond(128000)), 128000);
        assert_eq!(i32::from(Bitrate::BitsPerSecond(u32::MAX)), i32::MAX);
    }

    fn filter_u8<T: TryFrom<u8>>() -> Vec<u8> {
        (0..=u8::MAX)
            .filter(|&value| T::try_from(value).is_ok())
            .collect()
    }

    #[test]
    fn newtypes_accept_exactly_the_ranges_upstream_setters_accept() {
        assert_eq!(filter_u8::<Complexity>(), (0..=10).collect::<Vec<_>>());
        assert_eq!(filter_u8::<PacketLoss>(), (0..=100).collect::<Vec<_>>());
        assert_eq!(filter_u8::<LsbDepth>(), (8..=24).collect::<Vec<_>>());
    }

    #[cfg(feature = "dred")]
    #[test]
    fn dred_duration_reaches_dred_max_frames() {
        let max = crate::dnn::dred::config::DRED_MAX_FRAMES;
        assert_eq!(
            filter_u8::<DredDuration>(),
            (0..=max as u8).collect::<Vec<_>>()
        );
    }

    #[test]
    fn newtypes_return_their_value() {
        assert_eq!(Complexity::try_from(7).map(Complexity::get), Ok(7));
        assert_eq!(PacketLoss::try_from(42).map(PacketLoss::get), Ok(42));
        assert_eq!(LsbDepth::try_from(16).map(LsbDepth::get), Ok(16));
    }

    #[test]
    fn inband_fec_accepts_upstream_0_to_2() {
        let pairs = [
            (InbandFec::Disabled, 0),
            (InbandFec::Enabled, 1),
            (InbandFec::EnabledWithoutSilkSwitch, 2),
        ];
        for (variant, raw) in pairs {
            assert_eq!(InbandFec::try_from(raw), Ok(variant));
            assert_eq!(i32::from(variant), raw);
        }
        assert_eq!(InbandFec::try_from(-1), Err(Error::BadArg));
        assert_eq!(InbandFec::try_from(3), Err(Error::BadArg));
    }

    #[test]
    fn mode_matches_upstream_mode_constants() {
        let pairs = [
            (Mode::SilkOnly, MODE_SILK_ONLY),
            (Mode::Hybrid, MODE_HYBRID),
            (Mode::CeltOnly, MODE_CELT_ONLY),
        ];
        for (variant, raw) in pairs {
            assert_eq!(Mode::try_from(raw), Ok(variant));
            assert_eq!(i32::from(variant), raw);
        }
        assert_eq!(Mode::try_from(OPUS_AUTO), Err(Error::BadArg));
    }

    #[test]
    fn requests_that_disable_map_1_to_off() {
        assert_eq!(i32::from(PhaseInversion::Disabled), 1);
        assert_eq!(i32::from(Prediction::Disabled), 1);
        assert_eq!(i32::from(Extensions::Disabled), 1);
        assert_eq!(PhaseInversion::try_from(0), Ok(PhaseInversion::Enabled));
        assert_eq!(Prediction::try_from(0), Ok(Prediction::Enabled));
        assert_eq!(Extensions::try_from(0), Ok(Extensions::Enabled));
    }

    #[test]
    fn requests_that_enable_map_1_to_on() {
        assert_eq!(Dtx::try_from(1), Ok(Dtx::Enabled));
        assert_eq!(i32::from(Dtx::Disabled), 0);
    }

    #[test]
    fn flag_requests_reject_values_other_than_0_and_1() {
        for value in [-1, 2] {
            assert_eq!(Dtx::try_from(value), Err(Error::BadArg));
            assert_eq!(PhaseInversion::try_from(value), Err(Error::BadArg));
            assert_eq!(Prediction::try_from(value), Err(Error::BadArg));
            assert_eq!(Extensions::try_from(value), Err(Error::BadArg));
        }
    }

    #[test]
    fn sample_rate_roundtrip() {
        let pairs = [
            (SampleRate::Hz8000, 8000),
            (SampleRate::Hz12000, 12000),
            (SampleRate::Hz16000, 16000),
            (SampleRate::Hz24000, 24000),
            (SampleRate::Hz48000, 48000),
        ];
        for (variant, raw) in pairs {
            assert_eq!(SampleRate::try_from(raw).unwrap(), variant);
            assert_eq!(i32::from(variant), raw);
        }
    }

    #[test]
    fn sample_rate_rejects_invalid() {
        assert!(SampleRate::try_from(0).is_err());
        assert!(SampleRate::try_from(44100).is_err());
        assert!(SampleRate::try_from(-1).is_err());
    }

    #[test]
    fn channel_count_valid() {
        assert_eq!(ChannelCount::try_new(1).unwrap().get(), 1);
        assert_eq!(ChannelCount::try_new(2).unwrap().get(), 2);
        assert_eq!(ChannelCount::try_new(255).unwrap().get(), 255);
    }

    #[test]
    fn channel_count_rejects_invalid() {
        assert!(ChannelCount::try_new(0).is_err());
        assert!(ChannelCount::try_new(256).is_err());
        assert!(ChannelCount::try_new(-1).is_err());
    }

    #[test]
    fn channel_count_from_channels() {
        assert_eq!(ChannelCount::from(Channels::Mono).get(), 1);
        assert_eq!(ChannelCount::from(Channels::Stereo).get(), 2);
    }

    #[test]
    fn enums_are_copy() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<Application>();
        assert_copy::<Channels>();
        assert_copy::<Bandwidth>();
        assert_copy::<Signal>();
        assert_copy::<FrameDuration>();
        assert_copy::<Bitrate>();
        assert_copy::<SampleRate>();
        assert_copy::<ChannelCount>();
        assert_copy::<Complexity>();
        assert_copy::<PacketLoss>();
        assert_copy::<LsbDepth>();
        assert_copy::<RateControl>();
        assert_copy::<InbandFec>();
        assert_copy::<Mode>();
        assert_copy::<Dtx>();
        assert_copy::<PhaseInversion>();
        assert_copy::<Prediction>();
        assert_copy::<Extensions>();
    }
}
