//! Settings of the encoder.
// Upstream C: `src/opus_encoder.c`

#[cfg(feature = "dred")]
use crate::dnn::weights::WeightArray;
#[cfg(feature = "dred")]
use crate::dnn::weights::parse_weights;
#[cfg(feature = "dred")]
use crate::enums::DredDuration;
#[cfg(feature = "qext")]
use crate::enums::Qext;
use crate::{
    arithmetic::Arithmetic,
    enums::{
        Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, FrameDuration, InbandFec, Lfe,
        LsbDepth, Mode, PacketLoss, PhaseInversion, Prediction, RateControl, SampleRate, Signal,
    },
    error::Error,
    opus::encoder::Encoder,
    silk::constants::NB_SPEECH_FRAMES_BEFORE_DTX,
};

impl<A: Arithmetic> Encoder<A> {
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[inline]
    pub(super) fn sync_celt_controls(&mut self) {
        self.celt_enc.lfe = self.lfe;
        self.celt_enc.energy_mask_len = self.energy_masking_len;
        if self.energy_masking_len > 0 {
            self.celt_enc.energy_mask[..self.energy_masking_len]
                .copy_from_slice(&self.energy_masking[..self.energy_masking_len]);
        }
    }

    /// Configures the encoder's intended application.
    ///
    /// The initial value is a mandatory argument to [`Encoder::new`].
    ///
    /// - [`Application::Voip`]: Process signal for improved speech intelligibility.
    /// - [`Application::Audio`]: Favor faithfulness to the original input.
    /// - [`Application::RestrictedLowDelay`]: Configure the minimum possible coding
    ///   delay by disabling certain modes of operation.
    ///
    /// The change has to come before the first frame, or directly after
    /// [`Encoder::reset`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Application::RestrictedSilk`] and
    /// [`Application::RestrictedCelt`], on an encoder created with either, and for a change after
    /// the first frame.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_APPLICATION")]
    pub fn set_application(&mut self, app: Application) -> Result<(), Error> {
        if self.application == Application::RestrictedSilk
            || self.application == Application::RestrictedCelt
        {
            return Err(Error::BadArg);
        }
        if (app != Application::Voip
            && app != Application::Audio
            && app != Application::RestrictedLowDelay)
            || (!self.first && self.application != app)
        {
            return Err(Error::BadArg);
        }
        self.application = app;
        Ok(())
    }

    /// Returns the encoder's configured application.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_APPLICATION")]
    #[must_use]
    pub fn application(&self) -> Application {
        self.application
    }

    /// Configures the bitrate in the encoder.
    ///
    /// Rates from 500 bits per second to 750000 bits per second for each channel are
    /// meaningful, as well as the special values [`Bitrate::Auto`] and
    /// [`Bitrate::Max`]. The value [`Bitrate::Max`] can be used to cause the codec to
    /// use as much rate as it can, which is useful for controlling the rate by
    /// adjusting the output buffer size. The default is determined based on the
    /// number of channels, the input sampling rate and the frame duration. It is
    /// 51 kb/s for mono and 99 kb/s for stereo at 48 kHz with 20 ms frames.
    ///
    /// The encoder limits other rates to this range, and applies the setting from the
    /// next frame on. [`Bitrate`] lists good values for common uses.
    ///
    /// The encoder adapts the audio to the bitrate. At 48 kHz with 20 ms frames
    /// and the default settings, it does so in these steps:
    ///
    /// | Bitrate | Coded audio |
    /// |---|---|
    /// | 9 kb/s and less | Up to 4 kHz, in mono |
    /// | 10 to 12 kb/s | Up to 8 kHz, in mono |
    /// | 13 kb/s | Up to 12 kHz, in mono |
    /// | From about 14 kb/s | Up to 20 kHz, in mono |
    /// | From about 18 kb/s | Up to 20 kHz, in stereo for stereo input |
    ///
    /// Shorter frames, an expected packet loss and a low complexity move these
    /// steps to higher bitrates.
    ///
    /// With a variable bitrate, single packets are larger or smaller than the
    /// target. [`RateControl::Cbr`] gives all packets the length of the bitrate
    /// times the frame duration, such as 160 bytes for 64 kb/s and 20 ms.
    /// In-band FEC and DRED take their share from the target. The headers of a
    /// transport come on top of it.
    ///
    /// Packets below 3 bytes hold no audio, so frames of 20 ms need at least
    /// 1.2 kb/s, frames of 2.5 ms 9.6 kb/s, and frames above 20 ms 2.4 kb/s.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_BITRATE")]
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        self.user_bitrate_bps = bitrate.clamp_rate(500, 750_000 * self.channels as u32);
    }

    /// Returns the encoder's bitrate configuration, in bits per second.
    ///
    /// For [`Bitrate::Auto`] and [`Bitrate::Max`], it depends on the duration of the last frame.
    /// Before the first frame, the encoder assumes 2.5 ms. At 48 kHz, `Auto` then
    /// gives 72 kb/s for mono and 120 kb/s for stereo.
    ///
    /// The value counts at most 1276 bytes for each frame. After a frame of 20 ms, it
    /// is at most 510.4 kb/s, and can be less than the bitrate that was set.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_BITRATE")]
    #[must_use]
    pub fn bitrate(&self) -> u32 {
        self.user_bitrate(self.prev_framesize, 1276)
    }

    /// Configures the encoder's computational complexity (default 9).
    ///
    /// The supported range is 0-10 inclusive with 10 representing the highest
    /// complexity.
    ///
    /// The setting applies from the next frame on. A lower value makes the encoder
    /// faster, and the same quality then needs a higher bitrate. The packets stay
    /// readable for every decoder.
    ///
    /// Some steps matter more than others:
    ///
    /// | From | The encoder |
    /// |---|---|
    /// | 2 | Compares several ways to quantize speech |
    /// | 5 | Searches music for a pitch |
    /// | 7 | Analyzes input at 16 to 48 kHz for speech, music and bandwidth |
    /// | 8 | Searches as thoroughly as it can. 9 and 10 change little |
    ///
    /// By the encoder's own estimate, complexity 0 costs as much quality as
    /// 28 percent less bitrate for speech, and 19 percent for music. Complexity
    /// 5 costs 5 percent for both. These numbers compare with complexity 10.
    ///
    /// A device with little CPU time or battery can start at 5, the value
    /// WebRTC uses on Android and iOS. Below 7, a hint from
    /// [`Encoder::set_signal`] takes the place of the analysis.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_COMPLEXITY")]
    pub fn set_complexity(&mut self, complexity: Complexity) {
        let complexity = complexity.get();
        self.silk_mode.complexity = complexity;
        self.celt_enc.complexity = complexity;
    }

    /// Returns the encoder's complexity configuration.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_COMPLEXITY")]
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        Complexity::saturating_from(i32::from(self.silk_mode.complexity))
    }

    /// Configures the type of signal being encoded, or detects it with `None` (default).
    ///
    /// This is a hint which helps the encoder's mode selection.
    /// [`Signal::Voice`] biases thresholds towards choosing LPC or Hybrid modes, and
    /// [`Signal::Music`] towards choosing MDCT modes.
    ///
    /// The encoder detects the type only from complexity 7 on, and only for input at
    /// 16 to 48 kHz. A hint helps at a lower complexity, or if the program knows the
    /// type of the audio.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_SIGNAL")]
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        self.signal_type = signal;
    }

    /// Returns the encoder's configured signal type.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_SIGNAL")]
    #[must_use]
    pub fn signal(&self) -> Option<Signal> {
        self.signal_type
    }

    /// Sets the encoder's bandpass to a specific value, or to automatic with `None` (default).
    ///
    /// This prevents the encoder from automatically selecting the bandpass based on
    /// the available bitrate. If an application knows the bandpass of the input audio
    /// it is providing, it should normally use [`Encoder::set_max_bandwidth`]
    /// instead, which still gives the encoder the freedom to reduce the bandpass when
    /// the bitrate becomes too low, for better overall quality.
    ///
    /// The sample rate, very small packets and in-band FEC can still narrow a fixed
    /// bandpass.
    ///
    /// ```
    /// use opurs::{Application, Channels, Encoder, SampleRate};
    ///
    /// let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)?;
    /// encoder.set_bandwidth(None);
    ///
    /// let mut packet = [0u8; 4000];
    /// encoder.encode(&[0; 960], &mut packet)?;
    /// let bandwidth = encoder.bandwidth();
    /// println!("The encoder chose {bandwidth:?}");
    ///
    /// encoder.reset();
    /// # Ok::<(), opurs::Error>(())
    /// ```
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_BANDWIDTH")]
    pub fn set_bandwidth(&mut self, bw: Option<Bandwidth>) {
        self.user_bandwidth = bw;
        self.silk_mode.max_internal_sample_rate = match bw {
            Some(Bandwidth::Narrowband) => 8000,
            Some(Bandwidth::Mediumband) => 12000,
            _ => 16000,
        };
    }

    // Upstream C: src/opus_encoder.c:OPUS_SET_LFE_REQUEST
    pub(crate) fn set_lfe(&mut self, lfe: Lfe) {
        self.lfe = lfe == Lfe::Enabled;
        self.sync_celt_controls();
    }

    // Upstream C: src/opus_encoder.c:OPUS_SET_ENERGY_MASK_REQUEST
    pub(crate) fn set_energy_mask(&mut self, mask: Option<&[f32]>) -> Result<(), Error> {
        if let Some(mask) = mask {
            let expected = self.channels as usize * 21;
            if mask.len() != expected {
                return Err(Error::BadArg);
            }
            self.energy_masking.fill(0.0);
            self.energy_masking[..expected].copy_from_slice(mask);
            self.energy_masking_len = expected;
        } else {
            self.energy_masking.fill(0.0);
            self.energy_masking_len = 0;
        }
        self.sync_celt_controls();
        Ok(())
    }

    /// Returns the bandpass the encoder chose for the last frame, or fullband before the first.
    ///
    /// SILK frames can keep the bandpass of earlier frames for a while.
    /// [`Packet::bandwidth`](crate::packet::Packet::bandwidth) returns that of a
    /// packet.
    ///
    /// ```
    /// use opurs::{Application, Channels, Decoder, Encoder, Input, SampleRate};
    ///
    /// let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)?;
    /// let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Mono)?;
    /// # let mut packet = [0u8; 4000];
    /// # let mut output = [0i16; 960];
    /// # encoder.encode(&[1000; 960], &mut packet)?;
    ///
    /// // Another stream begins.
    /// encoder.reset();
    /// decoder.reset();
    ///
    /// let len = encoder.encode(&[0; 960], &mut packet)?;
    /// decoder.decode(Input::Packet(&packet[..len]), &mut output)?;
    /// assert_eq!(decoder.bandwidth(), Some(encoder.bandwidth()));
    /// # Ok::<(), opurs::Error>(())
    /// ```
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_BANDWIDTH")]
    #[must_use]
    pub fn bandwidth(&self) -> Bandwidth {
        self.bandwidth
    }

    /// Configures the maximum bandpass that the encoder will select automatically.
    ///
    /// Applications should normally use this instead of [`Encoder::set_bandwidth`]
    /// (leaving that set to the default, `None`). This allows the application to set
    /// an upper bound based on the type of input it is providing, but still gives the
    /// encoder the freedom to reduce the bandpass when the bitrate becomes too low,
    /// for better overall quality. The default is [`Bandwidth::Fullband`].
    ///
    /// An example is telephone audio at 48 kHz, which has a narrower bandpass than
    /// its sample rate allows. [`Encoder::set_bandwidth`] overrides the maximum. CELT
    /// frames have no mediumband, and use wideband for that maximum.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_MAX_BANDWIDTH")]
    pub fn set_max_bandwidth(&mut self, bw: Bandwidth) {
        self.max_bandwidth = bw;
        match bw {
            Bandwidth::Narrowband => self.silk_mode.max_internal_sample_rate = 8000,
            Bandwidth::Mediumband => self.silk_mode.max_internal_sample_rate = 12000,
            _ => self.silk_mode.max_internal_sample_rate = 16000,
        }
    }

    /// Returns the encoder's configured maximum allowed bandpass.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_MAX_BANDWIDTH")]
    #[must_use]
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.max_bandwidth
    }

    /// Enables or disables variable bitrate (VBR) and constrained VBR in the encoder.
    ///
    /// The configured bitrate may not be met exactly because frames must be an
    /// integer number of bytes in length. The default is
    /// [`RateControl::ConstrainedVbr`].
    ///
    /// A variable bitrate gives difficult frames more bytes than easy ones, and is
    /// more efficient than a constant one.
    ///
    /// RFC 6716 gives two reasons for [`RateControl::Cbr`]. The transport can
    /// require packets of a fixed length. With a variable bitrate, the length
    /// of encrypted packets can also reveal what is said, for example in
    /// recorded prompts or a plain yes or no.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_VBR")]
    #[doc(alias = "OPUS_SET_VBR_CONSTRAINT")]
    pub fn set_rate_control(&mut self, rate_control: RateControl) {
        let (use_vbr, vbr_constraint) = match rate_control {
            RateControl::Cbr => (false, self.vbr_constraint),
            RateControl::Vbr => (true, false),
            RateControl::ConstrainedVbr => (true, true),
        };
        self.use_vbr = use_vbr;
        self.silk_mode.use_cbr = !use_vbr;
        self.vbr_constraint = vbr_constraint;
    }

    /// Returns the use of variable bitrate (VBR) in the encoder.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_VBR")]
    #[doc(alias = "OPUS_GET_VBR_CONSTRAINT")]
    #[must_use]
    pub fn rate_control(&self) -> RateControl {
        if !self.use_vbr {
            RateControl::Cbr
        } else if !self.vbr_constraint {
            RateControl::Vbr
        } else {
            RateControl::ConstrainedVbr
        }
    }

    /// Configures mono/stereo forcing in the encoder, or no forcing with `None` (default).
    ///
    /// This can force the encoder to produce packets encoded as either mono or
    /// stereo, regardless of the format of the input audio. This is useful when the
    /// caller knows that the input signal is currently a mono source embedded in a
    /// stereo stream.
    ///
    /// At low bitrates, the encoder codes stereo input in mono by itself.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Channels::Stereo`] on a mono encoder. The
    /// setting then stays as it was.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_FORCE_CHANNELS")]
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        if channels == Some(Channels::Stereo) && self.channels == Channels::Mono {
            return Err(Error::BadArg);
        }
        self.force_channels = channels;
        Ok(())
    }

    /// Returns the encoder's forced channel configuration.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_FORCE_CHANNELS")]
    #[must_use]
    pub fn force_channels(&self) -> Option<Channels> {
        self.force_channels
    }

    /// Configures the encoder's use of in-band forward error correction (FEC), off by default.
    ///
    /// This is only applicable to the LPC layer. [`InbandFec`] describes the values.
    ///
    /// Packets with FEC repeat the speech of the packet before them at a lower
    /// quality. [`Input::Fec`](crate::Input::Fec) decodes this copy if the
    /// packet before was lost. The setting suits calls over networks with
    /// losses. Frames in [`Mode::CeltOnly`] never have FEC, such as all frames
    /// below 10 ms and those of [`Application::RestrictedLowDelay`].
    ///
    /// FEC also needs [`Encoder::set_packet_loss`], because packets carry it
    /// only while the expected loss is above 0. The loss also decides from
    /// which bitrate on they carry it. These values are for speech in frames of
    /// 20 ms, in mono or stereo:
    ///
    /// | Expected loss | Packets carry FEC from about |
    /// |---|---|
    /// | 1 to 5 percent | 32 kb/s, or 24 kb/s for audio up to 8 kHz |
    /// | 6 to 10 percent | 18 kb/s |
    /// | 11 to 20 percent | 17 kb/s |
    /// | More than 20 percent | 16 kb/s |
    ///
    /// Above 5 percent, the encoder makes room for FEC by narrowing the
    /// bandwidth of the audio, down to 6 kHz at the lowest of these bitrates.
    /// Up to 5 percent, it keeps the bandwidth and leaves FEC out. Audio up to
    /// 20 kHz at 24 kb/s therefore gets no FEC for an expected loss of
    /// 5 percent, but does for 6.
    /// [`Packet::has_lbrr`](crate::packet::Packet::has_lbrr) tells whether a
    /// packet carries it.
    ///
    /// ```
    /// use opurs::{
    ///     Application, Bitrate, Channels, Encoder, InbandFec, PacketLoss, SampleRate, packet::Packet,
    /// };
    ///
    /// let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip)?;
    /// encoder.set_bitrate(Bitrate::try_from(24_000)?);
    /// encoder.set_inband_fec(InbandFec::Enabled);
    /// encoder.set_packet_loss(PacketLoss::try_from(10)?);
    ///
    /// // A tone of 150 Hz with many harmonics, as a voice has them.
    /// let frame: Vec<i16> = (0..960).map(|i| 50 * (i % 320)).collect();
    /// let mut packet = [0u8; 4000];
    /// let mut len = 0;
    /// for _ in 0..10 {
    ///     len = encoder.encode(&frame, &mut packet)?;
    /// }
    /// assert!(Packet::parse(&packet[..len])?.has_lbrr());
    /// # Ok::<(), opurs::Error>(())
    /// ```
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_INBAND_FEC")]
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        self.fec_config = fec;
        self.silk_mode.use_in_band_fec = fec != InbandFec::Disabled;
    }

    /// Returns the encoder's configured use of in-band forward error correction.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_INBAND_FEC")]
    #[must_use]
    pub fn inband_fec(&self) -> InbandFec {
        self.fec_config
    }

    /// Configures the encoder's expected packet loss percentage (default 0).
    ///
    /// Higher values trigger progressively more loss resistant behavior in the
    /// encoder at the expense of quality at a given bitrate in the absence of packet
    /// loss, but greater quality under loss.
    ///
    /// The encoder cannot measure the loss, so the value has to come from the
    /// receiver's reports. It adds no redundancy by itself, but a higher value gives
    /// more bits to DRED and to FEC, which [`Encoder::set_inband_fec`] switches on.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_PACKET_LOSS_PERC")]
    pub fn set_packet_loss(&mut self, loss: PacketLoss) {
        let pct = loss.get();
        self.silk_mode.packet_loss_percentage = pct;
        self.celt_enc.loss_rate = pct;
    }

    /// Returns the encoder's configured packet loss percentage.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_PACKET_LOSS_PERC")]
    #[must_use]
    pub fn packet_loss(&self) -> PacketLoss {
        PacketLoss::saturating_from(i32::from(self.silk_mode.packet_loss_percentage))
    }

    /// Configures the encoder's use of discontinuous transmission (DTX), off by default.
    ///
    /// It saves bitrate during silence, for example while the other side of a
    /// call speaks. The encoder then returns packets of 1 or 2 bytes, and an
    /// ordinary one every 400 ms. The short ones need not be sent. [`Dtx`]
    /// describes when they start, and how the receiver fills the gap.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_DTX")]
    pub fn set_dtx(&mut self, dtx: Dtx) {
        self.use_dtx = dtx == Dtx::Enabled;
    }

    /// Returns the encoder's configured use of discontinuous transmission.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_DTX")]
    #[must_use]
    pub fn dtx(&self) -> Dtx {
        if self.use_dtx {
            Dtx::Enabled
        } else {
            Dtx::Disabled
        }
    }

    /// Configures the depth of signal being encoded, 24 bits by default.
    ///
    /// This is a hint which helps the encoder identify silence and near-silence. It
    /// represents the number of significant bits of linear intensity below which the
    /// signal contains ignorable quantization or other noise. For example, 14 would
    /// be an appropriate setting for G.711 u-law input, and 16 for 16-bit linear PCM
    /// input with [`encode_float`](Self::encode_float).
    ///
    /// When using [`encode`](Self::encode), the encoder uses the minimum of the value
    /// set here and the value 16.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_LSB_DEPTH")]
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        self.lsb_depth = depth.get();
    }

    /// Returns the encoder's configured signal depth.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_LSB_DEPTH")]
    #[must_use]
    pub fn lsb_depth(&self) -> LsbDepth {
        LsbDepth::saturating_from(i32::from(self.lsb_depth))
    }

    /// Configures the encoder's use of variable duration frames, off with `None` (default).
    ///
    /// With a duration set, the encoder uses a frame of exactly this duration, even if
    /// the input of the encode call is longer. It is then the user's responsibility to
    /// verify how much audio was encoded by checking the encoded packet with
    /// [`count_samples`](crate::packet::count_samples). The part of the audio that was
    /// not encoded needs to be resent to the encoder for the next call. Do not use
    /// this option unless you **really** know what you are doing.
    ///
    /// An encode call with a shorter input returns [`Error::BadArg`].
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_EXPERT_FRAME_DURATION")]
    pub fn set_frame_duration(&mut self, duration: Option<FrameDuration>) {
        self.variable_duration = duration;
    }

    /// Returns the encoder's configured use of variable duration frames.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_EXPERT_FRAME_DURATION")]
    #[must_use]
    pub fn frame_duration(&self) -> Option<FrameDuration> {
        self.variable_duration
    }

    /// Enables or disables almost all use of prediction, enabled by default.
    ///
    /// Disabling it makes frames almost completely independent. This reduces quality.
    ///
    /// The audio then recovers faster after a lost packet. For most networks,
    /// [`Encoder::set_packet_loss`] is the better control. It also makes frames
    /// depend less on each other, and the more the higher the loss is.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_PREDICTION_DISABLED")]
    pub fn set_prediction(&mut self, prediction: Prediction) {
        self.silk_mode.reduced_dependency = prediction == Prediction::Disabled;
    }

    /// Returns the encoder's configured prediction status.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_PREDICTION_DISABLED")]
    #[must_use]
    pub fn prediction(&self) -> Prediction {
        if self.silk_mode.reduced_dependency {
            Prediction::Disabled
        } else {
            Prediction::Enabled
        }
    }

    /// Enables or disables the use of phase inversion for intensity stereo, enabled by default.
    ///
    /// Disabling it improves the quality of mono downmixes, but slightly reduces
    /// normal stereo quality. An encoder created with [`Application::RestrictedSilk`]
    /// ignores the setting.
    ///
    /// With the inversion, the two channels can cancel each other if a receiver adds
    /// them to mono.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_PHASE_INVERSION_DISABLED")]
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        if self.application != Application::RestrictedSilk {
            self.celt_enc.disable_inv = phase_inversion == PhaseInversion::Disabled;
        }
    }

    /// Returns the encoder's configured phase inversion status.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_PHASE_INVERSION_DISABLED")]
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        if self.application != Application::RestrictedSilk && self.celt_enc.disable_inv {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        }
    }

    /// Forces the coding mode, or lets the encoder choose with `None`.
    ///
    /// The restricted applications, the LFE channel and frames below 10 ms ignore it.
    /// The bandwidth decides between SILK and hybrid frames.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub(crate) fn set_force_mode(&mut self, mode: Option<Mode>) {
        self.user_forced_mode = mode;
    }

    /// Returns the number of channels in the input signal.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn channels(&self) -> Channels {
        self.channels
    }

    /// Returns the sampling rate the encoder was initialized with.
    ///
    /// This simply returns the `sample_rate` value passed to [`Encoder::new`].
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_SAMPLE_RATE")]
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        // `new` takes a `SampleRate`, so the fallback is never used.
        SampleRate::try_from(self.fs as i32).unwrap_or(SampleRate::Hz48000)
    }

    /// Returns the total samples of delay added by the entire codec, for each channel.
    ///
    /// The provided number of samples can be skipped on from the start of the
    /// decoder's output to provide time aligned input and output. From the
    /// perspective of a decoding application the real data begins this many samples
    /// late.
    ///
    /// The decoder contribution to this delay is identical for all decoders, but the
    /// encoder portion of the delay may vary from implementation to implementation,
    /// version to version, or even depend on the encoder's initial configuration.
    /// Applications needing delay compensation should call this method rather than
    /// hard-coding a value.
    ///
    /// The samples are counted at the encoder's sampling rate. The header of an Ogg
    /// Opus file counts them at 48 kHz, whatever the rate of the encoder. A recording
    /// needs as many extra input samples at its end.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_LOOKAHEAD")]
    #[must_use]
    pub fn lookahead(&self) -> usize {
        let mut la = self.fs as usize / 400;
        if self.application != Application::RestrictedLowDelay
            && self.application != Application::RestrictedCelt
        {
            la += self.delay_compensation;
        }
        la
    }

    /// Returns the final state of the codec's entropy coder.
    ///
    /// This is used for testing purposes. The encoder and decoder state should be
    /// identical after coding a payload (assuming no data corruption or software
    /// bugs). [`Decoder::final_range`](crate::Decoder::final_range) returns the state of
    /// a decoder.
    ///
    /// An encode call that returns an error can set it to 0.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_FINAL_RANGE")]
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.range_final
    }

    /// Returns the DTX state of the encoder.
    ///
    /// This is whether the last encoded frame was either a comfort noise update
    /// during DTX or not encoded because of DTX.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_IN_DTX")]
    #[must_use]
    pub fn in_dtx(&self) -> bool {
        if self.silk_mode.use_dtx
            && (self.prev_mode == Some(Mode::SilkOnly) || self.prev_mode == Some(Mode::Hybrid))
        {
            let silk_enc = &self.state.silk_enc;
            if silk_enc.channel_state[0].common.no_speech_counter < NB_SPEECH_FRAMES_BEFORE_DTX {
                return false;
            }
            if self.silk_mode.n_channels_internal == 2
                && !silk_enc.prev_decode_only_middle
                && silk_enc.channel_state[1].common.no_speech_counter < NB_SPEECH_FRAMES_BEFORE_DTX
            {
                return false;
            }
            true
        } else if self.use_dtx {
            self.in_dtx
        } else {
            false
        }
    }
}

impl Encoder {
    /// Enables or disables the quality extension (QEXT), off by default.
    ///
    /// **Warning: This will hurt audio quality unless operating at a very high
    /// bitrate.** [`Qext`] describes the bitrates and the compatibility.
    ///
    /// Audio at 96 kHz needs it for the frequencies above 20 kHz.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_QEXT")]
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        self.enable_qext = qext == Qext::Enabled;
    }

    /// Returns the encoder's configured quality extension (QEXT).
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_QEXT")]
    #[cfg(feature = "qext")]
    #[must_use]
    pub fn qext(&self) -> Qext {
        if self.enable_qext {
            Qext::Enabled
        } else {
            Qext::Disabled
        }
    }

    /// Enables Deep Redundancy (DRED) with a maximum number of 10 ms redundant frames.
    ///
    /// 0 is the default, and disables it. Packets carry the redundancy only while a
    /// model is loaded. The encoder reserves bitrate for it while the expected
    /// packet loss is above zero. At zero, only the unused bytes of
    /// [`RateControl::Cbr`] packets carry it.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_DRED_DURATION")]
    #[cfg(feature = "dred")]
    pub fn set_dred_duration(&mut self, duration: DredDuration) {
        self.dred_duration = usize::from(duration.get());
        self.silk_mode.use_dred = self.dred_duration != 0;
    }

    /// Returns the encoder's configured Deep Redundancy (DRED) maximum number of frames.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_GET_DRED_DURATION")]
    #[cfg(feature = "dred")]
    #[must_use]
    pub fn dred_duration(&self) -> DredDuration {
        DredDuration::saturating_from(self.dred_duration as i32)
    }

    /// Loads the built-in DRED model, replacing any loaded from a blob.
    ///
    /// [`Encoder::new`] already loads it.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(all(feature = "dred", feature = "builtin-weights"))]
    pub fn load_dnn_weights(&mut self) -> Result<(), Error> {
        if !self.dred_encoder.load_builtin() {
            return Err(Error::InternalError);
        }
        Ok(())
    }

    /// Provides external DNN weights from a binary object.
    ///
    /// `data` is a weight blob in upstream's "DNNw" format with the DRED model. It
    /// replaces a model that is loaded already, also the one of the feature
    /// `builtin-weights`.
    ///
    /// The files in the `data` folder of
    /// [opurs-weights](https://crates.io/crates/opurs-weights) form such a blob
    /// when joined into one file.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `data` is not a weight blob or lacks a model of DRED, and the
    /// loaded models stay.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[doc(alias = "OPUS_SET_DNN_BLOB")]
    #[cfg(feature = "dred")]
    pub fn set_dnn_blob(&mut self, data: &[u8]) -> Result<(), Error> {
        let arrays = parse_weights(data).ok_or(Error::BadArg)?;
        self.load_dnn_from_arrays(&arrays)
    }

    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "dred")]
    fn load_dnn_from_arrays(&mut self, arrays: &[WeightArray]) -> Result<(), Error> {
        if !self.dred_encoder.load_model(arrays) {
            return Err(Error::BadArg);
        }
        Ok(())
    }
}
