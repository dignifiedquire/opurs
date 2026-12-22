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
    opus::opus_defines::{OPUS_AUTO, OPUS_BITRATE_MAX},
};

/// Defines an enum with upstream's `i32` values as its discriminants, and its `i32` conversions.
///
/// `TryFrom<i32>` rejects any other value with `Error::BadArg`, unless an `impl` line before the
/// enum gives the error type and value, and attributes for both conversions.
macro_rules! c_enum {
    (
        $(#[$conversion:meta])*
        impl TryFrom<i32, Error = $error:ty> else |$value:ident| $reject:expr;
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $(
                $(#[doc = $doc:literal])*
                $(#[error($($message:tt)*)])?
                $(#[cfg($cfg:meta)])?
                $variant:ident = $c_value:literal,
            )+
        }
    ) => {
        $(#[$meta])*
        #[repr(i32)]
        $vis enum $name {
            $(
                $(#[doc = $doc])*
                $(#[error($($message)*)])?
                $(#[cfg($cfg)])?
                $variant = $c_value,
            )+
        }

        impl $name {
            /// Returns the variant with upstream's value `value`, or `None` for any other value.
            fn from_i32(value: i32) -> ::core::option::Option<Self> {
                match value {
                    $($(#[cfg($cfg)])? $c_value => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }

        $(#[$conversion])*
        impl TryFrom<i32> for $name {
            type Error = $error;

            fn try_from($value: i32) -> ::core::result::Result<Self, Self::Error> {
                Self::from_i32($value).ok_or($reject)
            }
        }

        $(#[$conversion])*
        impl From<$name> for i32 {
            fn from(value: $name) -> Self {
                value as i32
            }
        }
    };
    ($(#[$meta:meta])* $vis:vis enum $name:ident { $($variants:tt)+ }) => {
        c_enum! {
            impl TryFrom<i32, Error = $crate::Error> else |value| $crate::Error::BadArg;
            $(#[$meta])*
            $vis enum $name { $($variants)+ }
        }
    };
}
pub(crate) use c_enum;

c_enum! {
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
        Voip = 2048,
        /// Best for broadcast/high-fidelity application where the decoded
        /// audio should be as close as possible to the input.
        Audio = 2049,
        /// Only use when lowest-achievable latency is what matters most.
        /// Voice-optimized modes will not be used.
        RestrictedLowDelay = 2051,
        /// Restricted SILK mode.
        RestrictedSilk = 2052,
        /// Restricted CELT mode.
        RestrictedCelt = 2053,
    }
}

c_enum! {
    /// Channel count configuration.
    ///
    /// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__encoder.html>
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Channels {
        /// Mono (single channel).
        Mono = 1,
        /// Stereo (two channels, interleaved).
        Stereo = 2,
    }
}

impl Channels {
    /// Returns the samples per channel in `len` interleaved samples.
    ///
    /// # Errors
    ///
    /// [`Error::BadArg`] if `len` is not a multiple of the channel count, or the frame size does
    /// not fit `i32`.
    pub(crate) fn frame_size(self, len: usize) -> Result<i32, Error> {
        let channels = self as usize;
        if !len.is_multiple_of(channels) {
            return Err(Error::BadArg);
        }
        i32::try_from(len / channels).map_err(|_| Error::BadArg)
    }
}

c_enum! {
    /// Audio bandwidth.
    ///
    /// Represents a resolved bandwidth, the actual frequency range used for
    /// encoding or decoded from a packet. When configuring the encoder, use
    /// `Option<Bandwidth>` where `None` means auto-detection.
    ///
    /// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__ctlvalues.html>
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Bandwidth {
        /// 4 kHz passband.
        Narrowband = 1101,
        /// 6 kHz passband.
        Mediumband = 1102,
        /// 8 kHz passband.
        Wideband = 1103,
        /// 12 kHz passband.
        Superwideband = 1104,
        /// 20 kHz passband (full audio range).
        Fullband = 1105,
    }
}

impl Bandwidth {
    /// Returns the bandwidth one step narrower, or `None` for narrowband.
    pub(crate) fn narrow(self) -> Option<Self> {
        match self {
            Bandwidth::Narrowband => None,
            Bandwidth::Mediumband => Some(Bandwidth::Narrowband),
            Bandwidth::Wideband => Some(Bandwidth::Mediumband),
            Bandwidth::Superwideband => Some(Bandwidth::Wideband),
            Bandwidth::Fullband => Some(Bandwidth::Superwideband),
        }
    }
}

c_enum! {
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
        Voice = 3001,
        /// Bias toward MDCT modes, optimized for music.
        Music = 3002,
    }
}

c_enum! {
    /// Expert frame duration control for the encoder.
    ///
    /// The encoder setter takes `Option<FrameDuration>`, where `None` (the default)
    /// uses the duration of the frame given to `encode`.
    ///
    /// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__ctlvalues.html>
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum FrameDuration {
        /// Use 2.5 ms frames.
        Ms2_5 = 5001,
        /// Use 5 ms frames.
        Ms5 = 5002,
        /// Use 10 ms frames.
        Ms10 = 5003,
        /// Use 20 ms frames.
        Ms20 = 5004,
        /// Use 40 ms frames.
        Ms40 = 5005,
        /// Use 60 ms frames.
        Ms60 = 5006,
        /// Use 80 ms frames.
        Ms80 = 5007,
        /// Use 100 ms frames.
        Ms100 = 5008,
        /// Use 120 ms frames.
        Ms120 = 5009,
    }
}

c_enum! {
    /// Audio sample rate for the Opus codec.
    ///
    /// All standard Opus sample rates are supported. The 96 kHz rate is only
    /// available when the `qext` feature is enabled.
    ///
    /// See: <https://opus-codec.org/docs/opus_api-1.3.1/group__opus__encoder.html>
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum SampleRate {
        /// 8000 Hz (narrowband telephony).
        Hz8000 = 8000,
        /// 12000 Hz (mediumband).
        Hz12000 = 12000,
        /// 16000 Hz (wideband telephony).
        Hz16000 = 16000,
        /// 24000 Hz.
        Hz24000 = 24000,
        /// 48000 Hz (full audio, default).
        Hz48000 = 48000,
        /// 96000 Hz (QEXT extended range, requires the `qext` feature).
        #[cfg(feature = "qext")]
        Hz96000 = 96000,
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

c_enum! {
    /// In-band forward error correction setting of the encoder.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum InbandFec {
        /// No in-band FEC (default).
        Disabled = 0,
        /// In-band FEC, switching to SILK at high loss rates to carry it.
        Enabled = 1,
        /// In-band FEC without a switch to SILK for music.
        EnabledWithoutSilkSwitch = 2,
    }
}

c_enum! {
    /// Codec mode of an Opus frame.
    ///
    /// The encoder setter takes `Option<Mode>`, where `None` (the default) lets the encoder choose.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Mode {
        /// SILK only, for speech at low bitrates.
        SilkOnly = 1000,
        /// SILK for the low band and CELT for the high band.
        Hybrid = 1001,
        /// CELT only, for music and low delay.
        CeltOnly = 1002,
    }
}

c_enum! {
    /// Discontinuous transmission setting of the encoder.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Dtx {
        /// Every frame is sent (default).
        Disabled = 0,
        /// Silent frames are reduced to occasional comfort noise updates.
        Enabled = 1,
    }
}

c_enum! {
    /// Low-frequency effects setting of a surround stream's encoder.
    #[doc(hidden)]
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Lfe {
        /// The stream carries a full-band channel (default).
        Disabled = 0,
        /// The stream carries a low-frequency effects channel.
        Enabled = 1,
    }
}

c_enum! {
    /// Stereo phase inversion setting of intensity stereo.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum PhaseInversion {
        /// Intensity stereo may invert the phase of a channel (default).
        Enabled = 0,
        /// No phase inversion, for better mono downmixes.
        Disabled = 1,
    }
}

c_enum! {
    /// Inter-frame prediction setting of the encoder.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Prediction {
        /// Frames may depend on earlier frames (default).
        Enabled = 0,
        /// Every frame decodes on its own, at a cost in quality.
        Disabled = 1,
    }
}

#[cfg(feature = "qext")]
c_enum! {
    /// Quality extension (Opus HD) setting of the encoder.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Qext {
        /// Standard Opus packets (default).
        Disabled = 0,
        /// Packets with the extended bands and precision of the quality extension.
        Enabled = 1,
    }
}

#[cfg(feature = "osce")]
c_enum! {
    /// OSCE bandwidth extension setting of the decoder.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum OsceBwe {
        /// The extension never runs (default).
        Disabled = 0,
        /// The extension may extend wideband SILK to fullband.
        Enabled = 1,
    }
}

c_enum! {
    /// Packet extension setting of the decoder.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Extensions {
        /// Extensions in the packet padding are decoded (default).
        Enabled = 0,
        /// Extensions are ignored.
        Disabled = 1,
    }
}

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
    fn channels_frame_size_rejects_a_partial_frame() {
        assert_eq!(Channels::Mono.frame_size(3), Ok(3));
        assert_eq!(Channels::Stereo.frame_size(4), Ok(2));
        assert_eq!(Channels::Stereo.frame_size(3), Err(Error::BadArg));
        assert_eq!(Channels::Mono.frame_size(1 << 31), Err(Error::BadArg));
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
    fn bandwidth_narrow_decrements_the_upstream_value() {
        for raw in 1102..=1105 {
            let narrower_bandwidth = Bandwidth::try_from(raw).ok().and_then(Bandwidth::narrow);
            assert_eq!(narrower_bandwidth.map(i32::from), Some(raw - 1));
        }
        assert_eq!(Bandwidth::Narrowband.narrow(), None);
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
        assert_eq!(FrameDuration::try_from(5000), Err(Error::BadArg));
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
            (Mode::SilkOnly, 1000),
            (Mode::Hybrid, 1001),
            (Mode::CeltOnly, 1002),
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
