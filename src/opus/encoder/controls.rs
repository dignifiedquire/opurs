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
    enums::{
        Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, FrameDuration, InbandFec, Lfe,
        LsbDepth, Mode, PacketLoss, PhaseInversion, Prediction, RateControl, SampleRate, Signal,
    },
    error::Error,
    opus::encoder::Encoder,
    silk::constants::NB_SPEECH_FRAMES_BEFORE_DTX,
};

impl Encoder {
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

    /// Sets the application the encoder tunes its mode choices for.
    ///
    /// It replaces the one given to [`Encoder::new`], and [`Application`]
    /// compares them. The change has to come before the first frame, or
    /// directly after [`Encoder::reset`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Application::RestrictedSilk`] and
    /// [`Application::RestrictedCelt`], on an encoder created with either, and for a change after
    /// the first frame.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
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

    /// Returns the application.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn application(&self) -> Application {
        self.application
    }

    /// Sets the target bitrate over all channels, from the next frame on.
    ///
    /// The default is [`Bitrate::Auto`]. The encoder then derives the bitrate
    /// from its sample rate, channels and frame size, and takes 51 kb/s for
    /// mono and 99 kb/s for stereo at 48 kHz with 20 ms frames. Opus is made
    /// for 6 to 510 kb/s. [`Bitrate`] lists good values for common uses.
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
    /// Explicit bitrates are limited to at least 500 b/s and at most 750 kb/s
    /// per channel. Packets below 3 bytes hold no audio, so frames of 20 ms
    /// need at least 1.2 kb/s, frames of 2.5 ms 9.6 kb/s, and frames above
    /// 20 ms 2.4 kb/s.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        self.user_bitrate_bps = bitrate.clamp_rate(500, 750_000 * self.channels as u32);
    }

    /// Returns the bitrate the encoder targets, in bits per second.
    ///
    /// For [`Bitrate::Auto`] and [`Bitrate::Max`], it depends on the duration of the last frame.
    /// Before the first frame, the encoder assumes 2.5 ms. At 48 kHz, `Auto` then
    /// gives 72 kb/s for mono and 120 kb/s for stereo.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn bitrate(&self) -> u32 {
        self.user_bitrate(self.prev_framesize, 1276)
    }

    /// Sets the complexity from 0 to 10, trading CPU time for quality.
    ///
    /// The default is 9, and the setting applies from the next frame on. A
    /// lower value makes the encoder faster, and the same quality then needs a
    /// higher bitrate. The packets stay readable for every decoder.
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
    pub fn set_complexity(&mut self, complexity: Complexity) {
        let complexity = complexity.get();
        self.silk_mode.complexity = complexity;
        self.celt_enc.complexity = complexity;
    }

    /// Returns the complexity.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        Complexity::saturating_from(i32::from(self.silk_mode.complexity))
    }

    /// Sets the signal type hint, or lets the encoder detect it with `None` (default).
    ///
    /// The encoder uses it to choose between its modes for speech and for
    /// music. It detects the type only from complexity 7 on, and only for input
    /// at 16 to 48 kHz. A hint helps at a lower complexity, or if the program
    /// knows the type of the audio.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        self.signal_type = signal;
    }

    /// Returns the signal type hint.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn signal(&self) -> Option<Signal> {
        self.signal_type
    }

    /// Sets the coded bandwidth, or lets the encoder choose with `None` (default).
    ///
    /// The encoder does not adapt a fixed bandwidth to the bitrate, although a
    /// narrower one sounds better at low bitrates. The sample rate, very small
    /// packets and in-band FEC can still narrow it. If the bandwidth of the
    /// input is known, [`Encoder::set_max_bandwidth`] is the better choice.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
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

    /// Returns the bandwidth of the last frame, or fullband before the first frame.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn bandwidth(&self) -> Bandwidth {
        self.bandwidth
    }

    /// Sets the widest bandwidth the encoder may choose, [`Bandwidth::Fullband`] by default.
    ///
    /// A limit helps if the input has a narrower bandwidth than its sample rate
    /// allows, such as telephone audio at 48 kHz. The encoder still narrows the
    /// bandwidth further at low bitrates. [`Encoder::set_bandwidth`] overrides
    /// the limit. CELT frames have no mediumband, and use wideband for that
    /// limit.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_max_bandwidth(&mut self, bw: Bandwidth) {
        self.max_bandwidth = bw;
        match bw {
            Bandwidth::Narrowband => self.silk_mode.max_internal_sample_rate = 8000,
            Bandwidth::Mediumband => self.silk_mode.max_internal_sample_rate = 12000,
            _ => self.silk_mode.max_internal_sample_rate = 16000,
        }
    }

    /// Returns the widest bandwidth the encoder may choose.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.max_bandwidth
    }

    /// Sets the bitrate control mode.
    ///
    /// The default is [`RateControl::ConstrainedVbr`]. A variable bitrate gives
    /// difficult frames more bytes than easy ones, and is more efficient than a
    /// constant one.
    ///
    /// RFC 6716 gives two reasons for [`RateControl::Cbr`]. The transport can
    /// require packets of a fixed length. With a variable bitrate, the length
    /// of encrypted packets can also reveal what is said, for example in
    /// recorded prompts or a plain yes or no.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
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

    /// Returns the bitrate control mode.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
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

    /// Forces mono or stereo coding, or lets the encoder choose with `None` (default).
    ///
    /// Mono helps if both input channels carry the same audio. At low bitrates,
    /// the encoder codes stereo input in mono by itself. The setting changes
    /// only the packets. The input keeps the channels given to
    /// [`Encoder::new`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Channels::Stereo`] on a mono encoder.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        if channels == Some(Channels::Stereo) && self.channels == Channels::Mono {
            return Err(Error::BadArg);
        }
        self.force_channels = channels;
        Ok(())
    }

    /// Returns the forced channel count, or `None` if the encoder chooses.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn force_channels(&self) -> Option<Channels> {
        self.force_channels
    }

    /// Sets in-band forward error correction (FEC), off by default.
    ///
    /// Packets with FEC repeat the speech of the packet before them at a lower
    /// quality. [`Input::Fec`](crate::Input::Fec) decodes this copy if the
    /// packet before was lost. The setting suits calls over networks with
    /// losses. It does nothing for frames in [`Mode::CeltOnly`], such as all
    /// frames below 10 ms and those of [`Application::RestrictedLowDelay`].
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
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        self.fec_config = fec;
        self.silk_mode.use_in_band_fec = fec != InbandFec::Disabled;
    }

    /// Returns the in-band FEC setting.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn inband_fec(&self) -> InbandFec {
        self.fec_config
    }

    /// Sets the expected packet loss percentage, 0 by default.
    ///
    /// The encoder cannot measure the loss, so the value has to come from the
    /// receiver's reports. A higher value makes the audio depend less on
    /// earlier packets, and gives more bits to FEC and DRED. This costs quality
    /// while nothing is lost, so the value should follow the real loss.
    ///
    /// The value alone adds no redundancy. [`Encoder::set_inband_fec`] switches
    /// on FEC.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_packet_loss(&mut self, loss: PacketLoss) {
        let pct = loss.get();
        self.silk_mode.packet_loss_percentage = pct;
        self.celt_enc.loss_rate = pct;
    }

    /// Returns the expected packet loss percentage.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn packet_loss(&self) -> PacketLoss {
        PacketLoss::saturating_from(i32::from(self.silk_mode.packet_loss_percentage))
    }

    /// Sets discontinuous transmission (DTX), off by default.
    ///
    /// It saves bitrate during silence, for example while the other side of a
    /// call speaks. The encoder then returns packets of 1 or 2 bytes, and an
    /// ordinary one every 400 ms. The short ones need not be sent. [`Dtx`]
    /// describes when they start, and how the receiver fills the gap.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_dtx(&mut self, dtx: Dtx) {
        self.use_dtx = dtx == Dtx::Enabled;
    }

    /// Returns the discontinuous transmission setting.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn dtx(&self) -> Dtx {
        if self.use_dtx {
            Dtx::Enabled
        } else {
            Dtx::Disabled
        }
    }

    /// Sets the bit depth of the input signal, 24 by default.
    ///
    /// The encoder takes sound below the lowest bit for noise. The value
    /// matters for audio converted from a format with fewer bits, such as
    /// 16-bit audio passed to [`Encoder::encode_float`]. [`LsbDepth`] lists
    /// common values.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        self.lsb_depth = depth.get();
    }

    /// Returns the bit depth of the input signal.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn lsb_depth(&self) -> LsbDepth {
        LsbDepth::saturating_from(i32::from(self.lsb_depth))
    }

    /// Sets the duration of each coded frame, or follows the input with `None` (default).
    ///
    /// `None` suits most callers. With a duration set, [`encode`](Self::encode)
    /// codes that much from the start of its input, and the input must be at
    /// least as long. The next call then starts with the first sample after
    /// that part.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_frame_duration(&mut self, duration: Option<FrameDuration>) {
        self.variable_duration = duration;
    }

    /// Returns the frame duration setting.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn frame_duration(&self) -> Option<FrameDuration> {
        self.variable_duration
    }

    /// Sets whether frames may depend on earlier frames, as they do by default.
    ///
    /// Without prediction, the audio recovers faster after a lost packet, and
    /// needs more bits for the same quality. For most networks,
    /// [`Encoder::set_packet_loss`] is the better control. It also makes frames
    /// depend less on each other, and the more the higher the loss is.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_prediction(&mut self, prediction: Prediction) {
        self.silk_mode.reduced_dependency = prediction == Prediction::Disabled;
    }

    /// Returns the inter-frame prediction setting.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn prediction(&self) -> Prediction {
        if self.silk_mode.reduced_dependency {
            Prediction::Disabled
        } else {
            Prediction::Enabled
        }
    }

    /// Sets whether intensity stereo may invert the phase of a channel, as it does by default.
    ///
    /// The inversion improves the stereo image. The two channels can cancel each
    /// other if a receiver adds them to mono, so [`PhaseInversion::Disabled`]
    /// suits streams played in mono. An encoder created with
    /// [`Application::RestrictedSilk`] ignores the setting.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        if self.application != Application::RestrictedSilk {
            self.celt_enc.disable_inv = phase_inversion == PhaseInversion::Disabled;
        }
    }

    /// Returns the phase inversion setting.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        if self.application != Application::RestrictedSilk && self.celt_enc.disable_inv {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        }
    }

    /// Sets whether packets use the quality extension (Opus HD), off by default.
    ///
    /// It suits very high bitrates and audio at 96 kHz. At other bitrates it
    /// lowers the quality. [`Qext`] describes the bitrates and the
    /// compatibility.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        self.enable_qext = qext == Qext::Enabled;
    }

    /// Returns the quality extension setting.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "qext")]
    #[must_use]
    pub fn qext(&self) -> Qext {
        if self.enable_qext {
            Qext::Enabled
        } else {
            Qext::Disabled
        }
    }

    /// Forces the coding mode of every frame, or lets the encoder choose with `None`.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub(crate) fn set_force_mode(&mut self, mode: Option<Mode>) {
        self.user_forced_mode = mode;
    }

    /// Returns the channel count of the input.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn channels(&self) -> Channels {
        self.channels
    }

    /// Returns the sample rate of the input.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        // `new` takes a `SampleRate`, so the fallback is never used.
        SampleRate::try_from(self.fs as i32).unwrap_or(SampleRate::Hz48000)
    }

    /// Returns the samples per channel the codec delays its input by, at the encoder's sample rate.
    ///
    /// Decoded audio starts with as many extra samples. A player skips them to align the audio with
    /// the input, and a recording needs as many extra input samples at its end. The header of an Ogg
    /// Opus file counts them at 48 kHz, whatever the rate of the encoder.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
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

    /// Returns the range coder state after the last packet.
    ///
    /// [`Decoder::final_range`](crate::Decoder::final_range) returns the same value after it
    /// decodes the packet, so a test can compare the two. An encode call that
    /// returns an error can set it to 0.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.range_final
    }

    /// Returns whether DTX reduced the last frame to comfort noise or dropped it.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn in_dtx(&self) -> bool {
        if self.silk_mode.use_dtx
            && (self.prev_mode == Some(Mode::SilkOnly) || self.prev_mode == Some(Mode::Hybrid))
        {
            let silk_enc = &self.silk_enc;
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

    /// Sets how many 10 ms frames of DRED redundancy each packet carries, or none with 0 (default).
    ///
    /// Packets carry it only while a model is loaded. The encoder reserves
    /// bitrate for it while the expected packet loss is above zero. At zero,
    /// only the unused bytes of [`RateControl::Cbr`] packets carry it.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "dred")]
    pub fn set_dred_duration(&mut self, duration: DredDuration) {
        self.dred_duration = usize::from(duration.get());
        self.silk_mode.use_dred = self.dred_duration != 0;
    }

    /// Returns the DRED duration.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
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

    /// Loads the DRED model from a weight blob in the upstream "DNNw" format.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `data` is not a weight blob or lacks a model of DRED, and the
    /// loaded models stay.
    // Upstream C: src/opus_encoder.c:opus_encoder_ctl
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
