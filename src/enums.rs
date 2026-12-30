//! Value types for the `OPUS_*` integer constants and ranges of the C API.
//!
//! Where the C API takes `OPUS_AUTO`, the Rust API takes an `Option`. Only
//! [`Bitrate`] has an `Auto` variant.

use core::num::NonZeroU32;

use crate::error::Error;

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
                $(#[doc(alias = $alias:literal)])?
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
                $(#[doc(alias = $alias)])?
                $(#[error($($message)*)])?
                $(#[cfg($cfg)])?
                $variant = $c_value,
            )+
        }

        impl $name {
            /// Returns the variant with upstream's value `value`, or `None` for any other value.
            $(#[$conversion])*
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

const OPUS_AUTO: i32 = -1000;

pub(crate) const OPUS_BITRATE_MAX: i32 = -1;

c_enum! {
    /// The intended application of an encoder.
    ///
    /// [`Encoder::new`](crate::Encoder::new) describes the coding modes.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    #[non_exhaustive]
    pub enum Application {
        /// Best for most VoIP/videoconference applications where listening quality and
        /// intelligibility matter most.
        ///
        /// The encoder keeps its speech modes up to higher bitrates, and filters
        /// out frequencies below a cutoff of 60 to 100 Hz.
        #[doc(alias = "OPUS_APPLICATION_VOIP")]
        Voip = 2048,
        /// Best for broadcast/high-fidelity application where the decoded audio should be as
        /// close as possible to the input.
        #[doc(alias = "OPUS_APPLICATION_AUDIO")]
        Audio = 2049,
        /// Only use when lowest-achievable latency is what matters most.
        ///
        /// Voice-optimized modes cannot be used. The codec adds 2.5 ms to the
        /// duration of a frame, and 6.5 ms with [`Voip`](Self::Voip) and
        /// [`Audio`](Self::Audio).
        #[doc(alias = "OPUS_APPLICATION_RESTRICTED_LOWDELAY")]
        RestrictedLowDelay = 2051,
        /// Experts only: forces SILK encoding.
        ///
        /// It disables [`Encoder::set_application`](crate::Encoder::set_application).
        /// Frames last at least 10 ms, and the bandwidth is wideband at most.
        #[doc(alias = "OPUS_APPLICATION_RESTRICTED_SILK")]
        RestrictedSilk = 2052,
        /// Experts only: forces CELT encoding.
        ///
        /// It disables [`Encoder::set_application`](crate::Encoder::set_application).
        /// The encoder codes as with
        /// [`RestrictedLowDelay`](Self::RestrictedLowDelay).
        #[doc(alias = "OPUS_APPLICATION_RESTRICTED_CELT")]
        RestrictedCelt = 2053,
    }
}

c_enum! {
    /// The number of channels (1 or 2) of an Opus encoder or decoder.
    ///
    /// The two sides of a stream can differ, because a decoder converts packets to
    /// its own count. More channels need a [`multistream`](crate::multistream)
    /// codec.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Channels {
        /// A single channel.
        Mono = 1,
        /// Two channels, interleaved left first.
        Stereo = 2,
    }
}

/// Converts a number of channels.
///
/// Any number other than 1 and 2 returns [`Error::BadArg`].
impl TryFrom<u8> for Channels {
    type Error = Error;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::try_from(i32::from(value))
    }
}

impl Channels {
    /// Returns the samples per channel in `len` interleaved samples.
    ///
    /// # Errors
    ///
    /// [`Error::BadArg`] if `len` is not a multiple of the channel count, or the frame size does
    /// not fit `i32`.
    pub(crate) fn frame_size(self, len: usize) -> Result<usize, Error> {
        let channels = self as usize;
        if !len.is_multiple_of(channels) {
            return Err(Error::BadArg);
        }
        let frame_size = len / channels;
        if i32::try_from(frame_size).is_err() {
            return Err(Error::BadArg);
        }
        Ok(frame_size)
    }
}

c_enum! {
    /// An audio bandwidth, the frequency range a frame codes.
    ///
    /// The sample rate of the input limits it, for example to
    /// [`Wideband`](Self::Wideband) at 16 kHz. The encoder also narrows it at low
    /// bitrates, because a wider bandwidth sounds worse there. A wider bandwidth
    /// is greater than a narrower one.
    #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
    pub enum Bandwidth {
        /// 4 kHz passband.
        #[doc(alias = "OPUS_BANDWIDTH_NARROWBAND")]
        Narrowband = 1101,
        /// 6 kHz passband.
        #[doc(alias = "OPUS_BANDWIDTH_MEDIUMBAND")]
        Mediumband = 1102,
        /// 8 kHz passband.
        #[doc(alias = "OPUS_BANDWIDTH_WIDEBAND")]
        Wideband = 1103,
        /// 12 kHz passband.
        #[doc(alias = "OPUS_BANDWIDTH_SUPERWIDEBAND")]
        Superwideband = 1104,
        /// 20 kHz passband.
        #[doc(alias = "OPUS_BANDWIDTH_FULLBAND")]
        Fullband = 1105,
    }
}

impl Bandwidth {
    /// Returns the bandwidth one step narrower, or `None` for narrowband.
    #[must_use]
    pub(crate) fn narrow(self) -> Option<Self> {
        match self {
            Self::Narrowband => None,
            Self::Mediumband => Some(Self::Narrowband),
            Self::Wideband => Some(Self::Mediumband),
            Self::Superwideband => Some(Self::Wideband),
            Self::Fullband => Some(Self::Superwideband),
        }
    }
}

c_enum! {
    /// The type of signal being encoded.
    ///
    /// This is a hint which helps the encoder's mode selection. Without a hint, the
    /// encoder detects speech and music at complexity 7 and above, for input at 16
    /// to 48 kHz. Elsewhere it goes by the [`Application`].
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Signal {
        /// Signal being encoded is voice.
        ///
        /// Bias thresholds towards choosing LPC or Hybrid modes.
        #[doc(alias = "OPUS_SIGNAL_VOICE")]
        Voice = 3001,
        /// Signal being encoded is music.
        ///
        /// Bias thresholds towards choosing MDCT modes.
        #[doc(alias = "OPUS_SIGNAL_MUSIC")]
        Music = 3002,
    }
}

c_enum! {
    /// A duration of a coded frame.
    ///
    /// 20 ms suits most uses. Shorter frames lower the delay, and cost quality at
    /// the same bitrate. A duration of less than 10 ms will prevent the encoder from
    /// using the LPC or hybrid modes.
    ///
    /// Longer frames save the overhead of packet headers at low bitrates. They
    /// raise the delay, and each lost packet loses more audio.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum FrameDuration {
        /// Use 2.5 ms frames.
        #[doc(alias = "OPUS_FRAMESIZE_2_5_MS")]
        Ms2_5 = 5001,
        /// Use 5 ms frames.
        #[doc(alias = "OPUS_FRAMESIZE_5_MS")]
        Ms5 = 5002,
        /// Use 10 ms frames.
        #[doc(alias = "OPUS_FRAMESIZE_10_MS")]
        Ms10 = 5003,
        /// Use 20 ms frames.
        #[doc(alias = "OPUS_FRAMESIZE_20_MS")]
        Ms20 = 5004,
        /// Use 40 ms frames.
        #[doc(alias = "OPUS_FRAMESIZE_40_MS")]
        Ms40 = 5005,
        /// Use 60 ms frames.
        #[doc(alias = "OPUS_FRAMESIZE_60_MS")]
        Ms60 = 5006,
        /// Use 80 ms frames.
        #[doc(alias = "OPUS_FRAMESIZE_80_MS")]
        Ms80 = 5007,
        /// Use 100 ms frames.
        #[doc(alias = "OPUS_FRAMESIZE_100_MS")]
        Ms100 = 5008,
        /// Use 120 ms frames.
        #[doc(alias = "OPUS_FRAMESIZE_120_MS")]
        Ms120 = 5009,
    }
}

impl FrameDuration {
    /// Returns the samples per channel in a frame of this duration.
    ///
    /// ```
    /// use opurs::{FrameDuration, SampleRate};
    ///
    /// const FRAME_SIZE: usize = FrameDuration::Ms20.samples(SampleRate::Hz48000);
    /// assert_eq!(FRAME_SIZE, 960);
    /// ```
    #[must_use]
    pub const fn samples(self, rate: SampleRate) -> usize {
        let duration_in_2_5_ms = match self {
            Self::Ms2_5 => 1,
            Self::Ms5 => 2,
            Self::Ms10 => 4,
            Self::Ms20 => 8,
            Self::Ms40 => 16,
            Self::Ms60 => 24,
            Self::Ms80 => 32,
            Self::Ms100 => 40,
            Self::Ms120 => 48,
        };
        duration_in_2_5_ms * (rate as usize / 400)
    }
}

c_enum! {
    /// The sampling rate of the input signal of an encoder, or the one to decode at.
    ///
    /// 48 kHz should be the default value. Packets do not carry the rate, so the
    /// encoder and the decoder of a stream can run at different ones. Audio at any
    /// other rate, such as 44.1 kHz, needs a resampler.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    #[non_exhaustive]
    pub enum SampleRate {
        /// 8 kHz.
        Hz8000 = 8000,
        /// 12 kHz.
        Hz12000 = 12000,
        /// 16 kHz.
        Hz16000 = 16000,
        /// 24 kHz.
        Hz24000 = 24000,
        /// 48 kHz.
        Hz48000 = 48000,
        /// 96 kHz, with the `qext` feature.
        ///
        /// Only [`Qext::Enabled`] codes the frequencies above 20 kHz.
        #[cfg(feature = "qext")]
        Hz96000 = 96000,
    }
}

/// Converts a rate in Hz.
///
/// Any rate without a variant returns [`Error::BadArg`].
impl TryFrom<u32> for SampleRate {
    type Error = Error;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        i32::try_from(value)
            .ok()
            .and_then(Self::from_i32)
            .ok_or(Error::BadArg)
    }
}

/// A target bitrate of an encoder.
///
/// An [`Encoder`](crate::Encoder) starts with [`Auto`](Self::Auto). The bitrate
/// covers all channels, without the headers of a transport. These values are
/// good starting points for frames of 20 ms:
///
/// | Audio | Channels | kb/s |
/// |---|---|---|
/// | Speech up to 4 kHz | 1 | 8 to 12 |
/// | Speech up to 8 kHz | 1 | 16 to 20 |
/// | Speech up to 20 kHz | 1 | 28 to 40 |
/// | Music | 1 | 48 to 64 |
/// | Music | 2 | 64 to 128 |
/// | 5.1 surround | 6 | 128 to 256 |
/// | 7.1 surround | 8 | 256 to 450 |
///
/// [`Encoder::set_bitrate`](crate::Encoder::set_bitrate) describes how the
/// encoder adapts the audio to the bitrate.
///
/// ```
/// use opurs::{Bitrate, Error};
///
/// assert!(Bitrate::try_from(24_000).is_ok());
/// assert_eq!(Bitrate::try_from(0), Err(Error::BadArg));
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Bitrate {
    /// Auto/default setting.
    ///
    /// The bitrate is determined based on the number of channels, the input sampling
    /// rate and the frame duration. At 48 kHz with 20 ms frames, it is 51 kb/s for
    /// mono and 99 kb/s for stereo.
    #[doc(alias = "OPUS_AUTO")]
    Auto,
    /// Maximum bitrate.
    ///
    /// The codec uses as much rate as it can, which is useful for controlling the
    /// rate by adjusting the output buffer size.
    #[doc(alias = "OPUS_BITRATE_MAX")]
    Max,
    /// Bitrate in bits per second.
    ///
    /// A frame holds at most 1275 bytes, or 510 kb/s for 20 ms.
    BitsPerSecond(NonZeroU32),
}

impl Bitrate {
    /// Returns the bitrate with an explicit rate clamped to `min..=max`.
    #[must_use]
    pub(crate) fn clamp_rate(self, min: u32, max: u32) -> Self {
        match self {
            Self::Auto | Self::Max => self,
            // Every caller passes a positive `min`, so the fallback is never used.
            Self::BitsPerSecond(bits) => {
                NonZeroU32::new(bits.get().clamp(min, max)).map_or(self, Bitrate::BitsPerSecond)
            }
        }
    }
}

/// Converts the value of upstream's `OPUS_SET_BITRATE` request.
///
/// A positive value is a bitrate in bits per second, -1000 is [`Bitrate::Auto`] and -1 is
/// [`Bitrate::Max`]. Any other value returns [`Error::BadArg`].
impl TryFrom<i32> for Bitrate {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            OPUS_AUTO => Ok(Self::Auto),
            OPUS_BITRATE_MAX => Ok(Self::Max),
            bits => u32::try_from(bits)
                .ok()
                .and_then(NonZeroU32::new)
                .map(Bitrate::BitsPerSecond)
                .ok_or(Error::BadArg),
        }
    }
}

/// Converts a bitrate in bits per second.
///
/// 0 returns [`Error::BadArg`]. No value stands for [`Bitrate::Auto`] or [`Bitrate::Max`].
impl TryFrom<u32> for Bitrate {
    type Error = Error;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        NonZeroU32::new(value)
            .map(Self::BitsPerSecond)
            .ok_or(Error::BadArg)
    }
}

/// Returns the value of upstream's `OPUS_SET_BITRATE` request, saturating at `i32::MAX`.
impl From<Bitrate> for i32 {
    fn from(value: Bitrate) -> Self {
        match value {
            Bitrate::Auto => OPUS_AUTO,
            Bitrate::Max => OPUS_BITRATE_MAX,
            Bitrate::BitsPerSecond(bits) => Self::try_from(bits.get()).unwrap_or(Self::MAX),
        }
    }
}

/// Defines a `u8` newtype holding a value of the range an upstream setter accepts.
///
/// `in` gives the public module of a type the crate root does not export.
macro_rules! bounded_u8 {
    ($(#[$doc:meta])* $name:ident $(in $module:ident)?, $min:literal..=$max:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name(u8);

        impl $name {
            #[doc = concat!("Returns `value`, or `None` outside of the range ", $min, " to ", $max, ".")]
            ///
            /// This function also works in constants.
            ///
            /// ```
            #[doc = concat!("use opurs::", $(stringify!($module), "::",)? stringify!($name), ";")]
            ///
            #[doc = concat!("const VALUE: ", stringify!($name), " = ", stringify!($name), "::new(", $max, ").unwrap();")]
            #[doc = concat!("assert_eq!(VALUE.get(), ", $max, ");")]
            #[doc = concat!("assert_eq!(", stringify!($name), "::new(255), None);")]
            /// ```
            #[must_use]
            pub const fn new(value: u8) -> Option<Self> {
                if matches!(value, $min..=$max) {
                    Some(Self(value))
                } else {
                    None
                }
            }

            #[doc = concat!("Returns `value`, clamped into the range ", $min, " to ", $max, ".")]
            ///
            /// ```
            #[doc = concat!("use opurs::", $(stringify!($module), "::",)? stringify!($name), ";")]
            ///
            #[doc = concat!("assert_eq!(", stringify!($name), "::saturating_from(-1).get(), ", $min, ");")]
            #[doc = concat!("assert_eq!(", stringify!($name), "::saturating_from(1000).get(), ", $max, ");")]
            /// ```
            #[must_use]
            pub const fn saturating_from(value: i32) -> Self {
                if value < $min {
                    Self($min)
                } else if value > $max {
                    Self($max)
                } else {
                    Self(value as u8)
                }
            }

            /// Returns the value as a number.
            #[must_use]
            pub const fn get(self) -> u8 {
                self.0
            }
        }

        impl TryFrom<u8> for $name {
            type Error = $crate::Error;

            fn try_from(value: u8) -> ::core::result::Result<Self, Self::Error> {
                Self::new(value).ok_or($crate::Error::BadArg)
            }
        }
    };
}
pub(crate) use bounded_u8;

bounded_u8!(
    /// A computational complexity, 0-10 inclusive with 10 representing the highest complexity.
    ///
    /// An [`Encoder`](crate::Encoder) starts at 9. A lower value makes it faster, and costs quality
    /// at the same bitrate. From 7, it also analyzes input at 16 to 48 kHz for speech, music and
    /// bandwidth.
    ///
    /// A [`Decoder`](crate::Decoder) starts at 0, and its complexity only selects neural
    /// enhancements.
    Complexity,
    0..=10
);

bounded_u8!(
    /// A loss percentage in the range 0-100, inclusive.
    ///
    /// An encoder starts at 0, and becomes more loss resistant with higher values.
    /// [`InbandFec`] needs a value above 0, and DRED gets more bits with a higher one.
    PacketLoss,
    0..=100
);

bounded_u8!(
    /// An input precision in bits, between 8 and 24.
    ///
    /// An encoder starts at 24.
    /// [`Encoder::set_lsb_depth`](crate::Encoder::set_lsb_depth) gives appropriate
    /// values.
    LsbDepth,
    8..=24
);

#[cfg(feature = "dred")]
bounded_u8!(
    /// A maximum number of 10 ms redundant frames of Deep Redundancy (DRED), from 0 to 104.
    ///
    /// An encoder starts at 0, without DRED. A longer duration covers longer losses. The
    /// redundancy takes its bits from the bitrate, and more of them as [`PacketLoss`] rises.
    ///
    /// Packets cover less than this duration, or carry no DRED, if its share of the bitrate is
    /// too small. The module [`dred`](crate::dred) has a table of the speech they cover.
    DredDuration,
    0..=104
);

/// The use of variable bitrate (VBR) in the encoder.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RateControl {
    /// Hard CBR.
    ///
    /// For LPC/hybrid modes at very low bit-rate, this can cause noticeable quality
    /// degradation. Every packet has the same length, except those [`Dtx`] shortens.
    /// This suits transports with a fixed packet size.
    Cbr,
    /// Unconstrained VBR.
    ///
    /// The bitrate then stands for a quality. It is close to the average over many
    /// different recordings, and a single one can need more or less.
    Vbr,
    /// Constrained VBR (default).
    ///
    /// This creates a maximum of one frame of buffering delay assuming a transport
    /// with a serialization speed of the nominal bitrate.
    ///
    /// Only the MDCT mode of Opus currently heeds the constraint. Speech mode and
    /// hybrid mode ignore it completely.
    ConstrainedVbr,
}

c_enum! {
    /// The encoder's use of in-band forward error correction (FEC).
    ///
    /// This is only applicable to the LPC layer.
    ///
    /// Each packet then repeats the speech of the packet before it at a lower
    /// quality, and [`Input::Fec`](crate::Input::Fec) recovers a lost packet from
    /// the next one. The copy takes its bits from the packet, so it costs quality
    /// while nothing is lost.
    ///
    /// The encoder adds it while the expected [`PacketLoss`] is above 0 and the
    /// bitrate is high enough.
    /// [`Encoder::set_inband_fec`](crate::Encoder::set_inband_fec) lists the
    /// bitrates.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    #[non_exhaustive]
    pub enum InbandFec {
        /// Disable in-band FEC (default).
        Disabled = 0,
        /// In-band FEC enabled.
        ///
        /// If the packet loss rate is sufficiently high, Opus will automatically switch
        /// to SILK even at high rates to enable use of that FEC. This happens at any
        /// expected loss for speech, and from 9 percent for music.
        Enabled = 1,
        /// In-band FEC enabled, but does not necessarily switch to SILK if we have music.
        EnabledWithoutSilkSwitch = 2,
    }
}

c_enum! {
    /// Codec mode of an Opus frame.
    ///
    /// The encoder chooses it for each packet, unless a restricted [`Application`]
    /// fixes it.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Mode {
        /// SILK only, the LPC mode for speech at low bitrates.
        ///
        /// Frames of 10 to 60 ms, from narrowband to wideband.
        SilkOnly = 1000,
        /// SILK for the low band and CELT for the high band, for speech at medium bitrates.
        ///
        /// Frames of 10 or 20 ms, in superwideband or fullband. The bands meet at
        /// 8 kHz.
        Hybrid = 1001,
        /// CELT only, the MDCT mode for music and low delay.
        ///
        /// Frames of 2.5 to 20 ms, in every bandwidth except mediumband.
        CeltOnly = 1002,
    }
}

c_enum! {
    /// The encoder's use of discontinuous transmission (DTX).
    ///
    /// It saves bitrate during silence and background noise. After 200 ms without
    /// activity, the encoder returns packets of 1 or 2 bytes for up to 400 ms. It
    /// then codes a single frame to update the noise at the receiver, and goes on
    /// with short packets. For digital silence, the coded frame can be as short as
    /// 3 bytes.
    ///
    /// The packets of 1 or 2 bytes need no transmission, because
    /// [`Input::Lost`](crate::Input::Lost) fills their time with noise.
    ///
    /// Below complexity 7, and for input at 8, 12 or 96 kHz, [`Mode::CeltOnly`]
    /// frames only save digital silence.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Dtx {
        /// Disable DTX (default).
        Disabled = 0,
        /// Enable DTX.
        Enabled = 1,
    }
}

c_enum! {
    /// Low-frequency effects setting of a surround stream's encoder.
    #[doc(hidden)]
    #[allow(unnameable_types, reason = "`internals` exports it")]
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Lfe {
        /// The stream carries no low-frequency effects channel (default).
        Disabled = 0,
        /// The stream carries a low-frequency effects channel.
        Enabled = 1,
    }
}

c_enum! {
    /// The use of phase inversion for intensity stereo.
    ///
    /// Encoders and stereo decoders start with [`Enabled`](Self::Enabled), and
    /// mono decoders with [`Disabled`](Self::Disabled). The two sides of a stream
    /// can differ.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum PhaseInversion {
        /// Enable phase inversion.
        Enabled = 0,
        /// Disable phase inversion.
        ///
        /// This improves the quality of mono downmixes, but slightly reduces normal
        /// stereo quality.
        Disabled = 1,
    }
}

c_enum! {
    /// The encoder's use of prediction.
    ///
    /// Without prediction, a lost packet damages less of the audio after it.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Prediction {
        /// Enable prediction (default).
        Enabled = 0,
        /// Disable almost all use of prediction.
        ///
        /// This makes frames almost completely independent, and reduces quality.
        Disabled = 1,
    }
}

#[cfg(feature = "qext")]
c_enum! {
    /// The encoder's use of the quality extension (QEXT), also called Opus HD.
    ///
    /// **Warning: This will hurt audio quality unless operating at a very high
    /// bitrate.** The extension takes a part of the bitrate above 80 kb/s per channel.
    ///
    /// Its format is that of the current libopus sources. The releases up to 1.6.1
    /// use another format, and packets do not say which one they have. All versions
    /// share the format of the standard part, which decoders play alone with
    /// [`Extensions::Disabled`].
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Qext {
        /// Disable the quality extension (default).
        Disabled = 0,
        /// Enable the quality extension.
        ///
        /// Packets then have its extended bands and precision, but only those with
        /// [`Mode::CeltOnly`] frames. Decoders without the extension ignore them, and play
        /// the standard part of the packet.
        Enabled = 1,
    }
}

#[cfg(feature = "osce")]
c_enum! {
    /// The decoder's use of blind bandwidth extension for wideband signals.
    ///
    /// It needs a decoding sampling rate of 48 kHz. The extension makes up the
    /// missing frequencies of wideband speech above 8 kHz, at a cost in CPU time.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum OsceBwe {
        /// Disable bandwidth extension (default).
        Disabled = 0,
        /// Enable bandwidth extension.
        Enabled = 1,
    }
}

c_enum! {
    /// The decoder's use of the extensions found in the padding area.
    ///
    /// This does not affect DRED, which is decoded separately. It covers the quality
    /// extension, and has no effect without the `qext` feature.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Extensions {
        /// The decoder decodes the extensions (default).
        Enabled = 0,
        /// The decoder will ignore all extensions found in the padding area.
        Disabled = 1,
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    #[cfg(feature = "dred")]
    use crate::dnn::dred::config::DRED_MAX_FRAMES;
    use crate::opus::encoder::frame_size_select;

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
    fn channels_from_u8_accept_1_and_2() {
        assert_eq!(Channels::try_from(1_u8), Ok(Channels::Mono));
        assert_eq!(Channels::try_from(2_u8), Ok(Channels::Stereo));
        assert_eq!(filter_u8::<Channels>(), [1, 2]);
    }

    #[test]
    fn channels_frame_size_rejects_a_partial_frame() {
        assert_eq!(Channels::Mono.frame_size(3), Ok(3));
        assert_eq!(Channels::Stereo.frame_size(4), Ok(2));
        assert_eq!(Channels::Stereo.frame_size(3), Err(Error::BadArg));
        assert_eq!(Channels::Mono.frame_size(1 << 31), Err(Error::BadArg));
    }

    // The encoder caps a bandwidth with `min` and `max`, so the order must follow the passbands.
    #[test]
    fn bandwidths_order_from_narrow_to_wide() {
        let bandwidths = [
            Bandwidth::Narrowband,
            Bandwidth::Mediumband,
            Bandwidth::Wideband,
            Bandwidth::Superwideband,
            Bandwidth::Fullband,
        ];
        assert!(bandwidths.is_sorted_by(|narrow, wide| narrow < wide));
        assert_eq!(
            Bandwidth::Fullband.min(Bandwidth::Wideband),
            Bandwidth::Wideband
        );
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
    fn frame_duration_samples_are_the_frame_sizes_of_the_encoder() {
        let durations = (5001..=5009).map(|raw| FrameDuration::try_from(raw).unwrap());
        for duration in durations {
            for rate in [8000, 12000, 16000, 24000, 48000, 96000] {
                let Ok(sample_rate) = SampleRate::try_from(rate) else {
                    continue;
                };
                let longest = rate as usize / 1000 * 120;
                assert_eq!(
                    frame_size_select(Application::Audio, longest, Some(duration), rate as u32),
                    Ok(duration.samples(sample_rate)),
                    "{duration:?}, {sample_rate:?}"
                );
            }
        }
    }

    #[test]
    fn bitrate_from_i32() {
        assert_eq!(Bitrate::try_from(OPUS_AUTO), Ok(Bitrate::Auto));
        assert_eq!(Bitrate::try_from(OPUS_BITRATE_MAX), Ok(Bitrate::Max));
        let bits = NonZeroU32::new(64000).unwrap();
        assert_eq!(Bitrate::try_from(64000), Ok(Bitrate::BitsPerSecond(bits)));
        assert_eq!(Bitrate::try_from(0), Err(Error::BadArg));
        assert_eq!(Bitrate::try_from(-2), Err(Error::BadArg));
    }

    #[test]
    fn bitrate_from_u32_is_never_a_special_value() {
        for value in [
            1,
            64_000,
            OPUS_AUTO as u32,
            OPUS_BITRATE_MAX as u32,
            1 << 31,
        ] {
            let bits = NonZeroU32::new(value).unwrap();
            assert_eq!(Bitrate::try_from(value), Ok(Bitrate::BitsPerSecond(bits)));
        }
        assert_eq!(Bitrate::try_from(0_u32), Err(Error::BadArg));
    }

    #[test]
    fn bitrate_into_i32() {
        assert_eq!(i32::from(Bitrate::Auto), OPUS_AUTO);
        assert_eq!(i32::from(Bitrate::Max), OPUS_BITRATE_MAX);
        assert_eq!(Bitrate::try_from(128000).map(i32::from), Ok(128000));
        assert_eq!(i32::from(Bitrate::BitsPerSecond(NonZeroU32::MAX)), i32::MAX);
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
        let max = DRED_MAX_FRAMES;
        assert_eq!(
            filter_u8::<DredDuration>(),
            (0..=max as u8).collect::<Vec<_>>()
        );
    }

    #[test]
    fn newtypes_can_be_constants() {
        const COMPLEXITY: Option<Complexity> = Complexity::new(5);
        const LOSS: PacketLoss = PacketLoss::saturating_from(20);
        assert_eq!(COMPLEXITY.map(Complexity::get), Some(5));
        assert_eq!(LOSS.get(), 20);
    }

    #[test]
    fn newtypes_saturate_values_of_any_i32() {
        for (value, complexity, loss, depth) in [
            (i32::MIN, 0, 0, 8),
            (-1, 0, 0, 8),
            (0, 0, 0, 8),
            (10, 10, 10, 10),
            (100, 10, 100, 24),
            (256, 10, 100, 24),
            (i32::MAX, 10, 100, 24),
        ] {
            assert_eq!(Complexity::saturating_from(value).get(), complexity);
            assert_eq!(PacketLoss::saturating_from(value).get(), loss);
            assert_eq!(LsbDepth::saturating_from(value).get(), depth);
        }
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
    fn sample_rate_from_u32_accepts_the_values_of_i32() {
        for value in (0..=200_000).step_by(100) {
            assert_eq!(
                SampleRate::try_from(value as u32),
                SampleRate::try_from(value)
            );
        }
        assert_eq!(SampleRate::try_from(48_000_u32), Ok(SampleRate::Hz48000));
        for value in [(1 << 31) + 48_000, u32::MAX] {
            assert_eq!(SampleRate::try_from(value), Err(Error::BadArg));
        }
    }

    #[test]
    fn sample_rate_rejects_invalid() {
        assert!(SampleRate::try_from(0).is_err());
        assert!(SampleRate::try_from(44100).is_err());
        assert!(SampleRate::try_from(-1).is_err());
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
