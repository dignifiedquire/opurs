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
    /// An application profile, the use an encoder tunes its mode decisions for.
    ///
    /// [`Voip`](Self::Voip) suits calls, and [`Audio`](Self::Audio) suits
    /// everything else. The restricted profiles fix the codec mode, for programs
    /// without a use for the other modes.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    #[non_exhaustive]
    pub enum Application {
        /// Speech for calls, favoring intelligibility.
        ///
        /// The encoder keeps its speech modes up to higher bitrates, and filters
        /// out frequencies below a cutoff of 60 to 100 Hz. The output can
        /// therefore sound different from the input at any bitrate.
        Voip = 2048,
        /// Music, mixed content and broadcast, favoring fidelity to the input.
        Audio = 2049,
        /// Every frame in CELT, with the lowest delay.
        ///
        /// The codec adds 2.5 ms to the duration of a frame, and 6.5 ms with
        /// [`Voip`](Self::Voip) and [`Audio`](Self::Audio). Speech at low
        /// bitrates sounds worse without the speech modes.
        RestrictedLowDelay = 2051,
        /// Every frame in SILK, for experts.
        ///
        /// Frames last at least 10 ms, and the bandwidth is wideband at most.
        /// The encoder accepts no other application later.
        RestrictedSilk = 2052,
        /// Every frame in CELT, for experts.
        ///
        /// The encoder codes as with
        /// [`RestrictedLowDelay`](Self::RestrictedLowDelay), and accepts no other
        /// application later.
        RestrictedCelt = 2053,
    }
}

c_enum! {
    /// A channel count of an Opus encoder or decoder.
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
        Narrowband = 1101,
        /// 6 kHz passband.
        Mediumband = 1102,
        /// 8 kHz passband.
        Wideband = 1103,
        /// 12 kHz passband.
        Superwideband = 1104,
        /// 20 kHz passband.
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
    /// A signal type hint, biasing the encoder's mode decisions.
    ///
    /// Without a hint, the encoder detects speech and music at complexity 7 and
    /// above, for input at 16 to 48 kHz. Elsewhere it goes by the
    /// [`Application`]. A hint helps if the caller knows the signal better.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Signal {
        /// A speech signal, biasing toward SILK and hybrid modes.
        Voice = 3001,
        /// A music signal, biasing toward CELT.
        Music = 3002,
    }
}

c_enum! {
    /// A duration of a coded frame.
    ///
    /// 20 ms suits most uses. Shorter frames lower the delay, and cost quality at
    /// the same bitrate. Below 10 ms the encoder has no speech modes.
    ///
    /// Longer frames save the overhead of packet headers at low bitrates. They
    /// raise the delay, and each lost packet loses more audio.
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
    /// A sample rate of the audio an encoder takes or a decoder produces.
    ///
    /// 48 kHz suits most uses. Packets do not carry the rate, so the encoder and
    /// the decoder of a stream can run at different ones. Audio at any other
    /// rate, such as 44.1 kHz, needs a resampler.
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
    /// A bitrate the encoder derives from its sample rate, channels and frame size.
    ///
    /// At 48 kHz with 20 ms frames, it is 51 kb/s for mono and 99 kb/s for stereo.
    Auto,
    /// The highest bitrate the output buffer allows.
    ///
    /// The length of the buffer then controls the bitrate of each packet.
    Max,
    /// A bitrate in bits per second.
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
macro_rules! bounded_u8 {
    ($(#[$doc:meta])* $name:ident, $min:literal..=$max:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name(u8);

        impl $name {
            /// Returns the value as a number.
            #[must_use]
            pub const fn get(self) -> u8 {
                self.0
            }

            /// Returns a value the codec stores as `i32`, clamped into the range.
            pub(crate) fn saturating_from(value: i32) -> Self {
                Self(value.clamp($min, $max) as u8)
            }
        }

        impl TryFrom<u8> for $name {
            type Error = $crate::Error;

            fn try_from(value: u8) -> ::core::result::Result<Self, Self::Error> {
                if ($min..=$max).contains(&value) {
                    Ok(Self(value))
                } else {
                    Err($crate::Error::BadArg)
                }
            }
        }
    };
}
pub(crate) use bounded_u8;

bounded_u8!(
    /// A complexity from 0 to 10, trading CPU time for quality.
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
    /// An expected packet loss percentage from 0 to 100.
    ///
    /// An encoder starts at 0. A higher value makes the audio more robust against loss, and
    /// costs quality while nothing is lost. [`InbandFec`] needs a value above 0, and DRED gets
    /// more bits with a higher one.
    PacketLoss,
    0..=100
);

bounded_u8!(
    /// An input bit depth from 8 to 24.
    ///
    /// An encoder starts at 24. The depth helps it to recognize silence, because it takes
    /// anything below the lowest bit for noise. 16 suits 16-bit audio converted to `f32`, and
    /// 14 suits G.711 u-law. For `i16` input, the encoder uses 16 at most.
    LsbDepth,
    8..=24
);

#[cfg(feature = "dred")]
bounded_u8!(
    /// A DRED duration from 0 to 104 frames of 10 ms.
    ///
    /// An encoder starts at 0, without DRED. A longer duration covers longer losses. The
    /// redundancy takes its bits from the bitrate, and more of them as [`PacketLoss`] rises.
    ///
    /// Packets cover less than this duration, or carry no DRED, if its share of the bitrate is
    /// too small. The module [`dred`](crate::dred) has a table of the speech they cover.
    DredDuration,
    0..=104
);

/// Bitrate control mode of the encoder.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RateControl {
    /// Constant bitrate.
    ///
    /// Every packet has the same length, except those [`Dtx`] shortens. This suits
    /// transports with a fixed packet size. It costs quality, most of all for
    /// speech at very low bitrates.
    Cbr,
    /// Variable bitrate without a constraint.
    ///
    /// The bitrate then stands for a quality. It is close to the average over many
    /// different recordings, and a single one can need more or less.
    Vbr,
    /// Variable bitrate with at most one frame of buffering delay at the nominal bitrate (default).
    ///
    /// Only [`Mode::CeltOnly`] frames obey the constraint.
    ConstrainedVbr,
}

c_enum! {
    /// In-band forward error correction setting of the encoder.
    ///
    /// Each packet then repeats the speech of the packet before it at a lower
    /// quality, and [`Input::Fec`](crate::Input::Fec) recovers a lost packet from
    /// the next one. The copy takes its bits from the packet, so it costs quality
    /// while nothing is lost.
    ///
    /// Only SILK and hybrid frames can carry it. The encoder adds it while the
    /// expected [`PacketLoss`] is above 0 and the bitrate is high enough.
    /// [`Encoder::set_inband_fec`](crate::Encoder::set_inband_fec) lists the
    /// bitrates.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    #[non_exhaustive]
    pub enum InbandFec {
        /// No in-band FEC (default).
        Disabled = 0,
        /// In-band FEC, switching to SILK to carry it.
        ///
        /// The switch happens at any expected loss for speech, and from 9 percent
        /// for music.
        Enabled = 1,
        /// In-band FEC without a switch to SILK for music.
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
        /// SILK only, for speech at low bitrates.
        ///
        /// Frames of 10 to 60 ms, from narrowband to wideband.
        SilkOnly = 1000,
        /// SILK for the low band and CELT for the high band, for speech at medium bitrates.
        ///
        /// Frames of 10 or 20 ms, in superwideband or fullband. The bands meet at
        /// 8 kHz.
        Hybrid = 1001,
        /// CELT only, for music and low delay.
        ///
        /// Frames of 2.5 to 20 ms, in every bandwidth except mediumband.
        CeltOnly = 1002,
    }
}

c_enum! {
    /// Discontinuous transmission setting of the encoder.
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
        /// Every frame is sent (default).
        Disabled = 0,
        /// Silent frames are reduced to occasional comfort noise updates.
        Enabled = 1,
    }
}

c_enum! {
    /// Low-frequency effects setting of a surround stream's encoder.
    #[doc(hidden)]
    #[allow(unnameable_types, reason = "`internals` exports it")]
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
    ///
    /// Encoders and stereo decoders start with [`Enabled`](Self::Enabled), and
    /// mono decoders with [`Disabled`](Self::Disabled). The two sides of a stream
    /// can differ.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum PhaseInversion {
        /// Intensity stereo may invert the phase of a channel, for better stereo.
        Enabled = 0,
        /// No phase inversion, for better mono downmixes at a small cost in stereo quality.
        Disabled = 1,
    }
}

c_enum! {
    /// Inter-frame prediction setting of the encoder.
    ///
    /// Without prediction, a lost packet damages less of the audio after it.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Prediction {
        /// Frames may depend on earlier frames (default).
        Enabled = 0,
        /// Frames are almost independent of earlier frames, at a cost in quality.
        Disabled = 1,
    }
}

#[cfg(feature = "qext")]
c_enum! {
    /// Quality extension (Opus HD) setting of the encoder.
    ///
    /// The extension takes a part of the bitrate above 80 kb/s per channel. It lowers
    /// the quality except at very high bitrates.
    ///
    /// Its format is that of libopus after 1.6.1. Older versions of libopus use
    /// another format, and packets do not say which one they have. All versions share
    /// the format of the standard part, which decoders play alone with
    /// [`Extensions::Disabled`].
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    pub enum Qext {
        /// Standard Opus packets (default).
        Disabled = 0,
        /// Packets with the extended bands and precision of the quality extension.
        ///
        /// Only [`Mode::CeltOnly`] frames have them. Decoders without the extension
        /// ignore them, and play the standard part of the packet.
        Enabled = 1,
    }
}

#[cfg(feature = "osce")]
c_enum! {
    /// OSCE bandwidth extension setting of the decoder.
    ///
    /// The extension makes up the missing frequencies of wideband speech above
    /// 8 kHz, at a cost in CPU time.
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
    ///
    /// It covers the quality extension, and has no effect without the `qext`
    /// feature. DRED is parsed separately, whatever the setting.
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
    use alloc::vec::Vec;

    use super::*;
    #[cfg(feature = "dred")]
    use crate::dnn::dred::config::DRED_MAX_FRAMES;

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
