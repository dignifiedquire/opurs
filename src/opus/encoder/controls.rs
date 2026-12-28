//! Settings of the encoder.
//!
//! Upstream C: `src/opus_encoder.c`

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
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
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
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Application::RestrictedSilk`] and
    /// [`Application::RestrictedCelt`], on an encoder created with either, and for a change after
    /// the first frame.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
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
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn application(&self) -> Application {
        self.application
    }

    /// Sets the target bitrate.
    ///
    /// Explicit rates are clamped to at least 500 b/s and at most 750 kb/s per channel. Single
    /// packets take more or fewer bits, unless [`RateControl::Cbr`] fixes their length.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_bitrate(&mut self, bitrate: Bitrate) {
        self.user_bitrate_bps = bitrate.clamp_rate(500, 750_000 * self.channels as u32);
    }

    /// Returns the bitrate the encoder targets, in bits per second.
    ///
    /// For [`Bitrate::Auto`] and [`Bitrate::Max`], it depends on the duration of the last frame.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn bitrate(&self) -> u32 {
        self.user_bitrate(self.prev_framesize, 1276)
    }

    /// Sets the complexity, trading CPU time for quality.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        let complexity = complexity.get();
        self.silk_mode.complexity = complexity;
        self.celt_enc.complexity = complexity;
    }

    /// Returns the complexity.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        Complexity::saturating_from(i32::from(self.silk_mode.complexity))
    }

    /// Sets the signal type hint, or lets the encoder detect it with `None` (default).
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_signal(&mut self, signal: Option<Signal>) {
        self.signal_type = signal;
    }

    /// Returns the signal type hint.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn signal(&self) -> Option<Signal> {
        self.signal_type
    }

    /// Sets the coded bandwidth, or lets the encoder choose with `None` (default).
    ///
    /// The encoder does not adapt a fixed bandwidth to the bitrate, although a narrower one sounds
    /// better at low bitrates. The sample rate, very small packets and in-band FEC can still narrow
    /// it. If the bandwidth of the input is known, [`Encoder::set_max_bandwidth`] is the better
    /// choice.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_bandwidth(&mut self, bw: Option<Bandwidth>) {
        self.user_bandwidth = bw;
        self.silk_mode.max_internal_sample_rate = match bw {
            Some(Bandwidth::Narrowband) => 8000,
            Some(Bandwidth::Mediumband) => 12000,
            _ => 16000,
        };
    }

    /// Upstream C: src/opus_encoder.c:OPUS_SET_LFE_REQUEST
    pub(crate) fn set_lfe(&mut self, lfe: Lfe) {
        self.lfe = lfe == Lfe::Enabled;
        self.sync_celt_controls();
    }

    /// Upstream C: src/opus_encoder.c:OPUS_SET_ENERGY_MASK_REQUEST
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
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn bandwidth(&self) -> Bandwidth {
        self.bandwidth
    }

    /// Sets the widest bandwidth the encoder may choose, [`Bandwidth::Fullband`] by default.
    ///
    /// A limit helps if the input has a narrower bandwidth than its sample rate allows, such as
    /// telephone audio at 48 kHz. The encoder still narrows the bandwidth further at low bitrates.
    /// [`Encoder::set_bandwidth`] overrides the limit. CELT frames have no mediumband, and use
    /// wideband for that limit.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_max_bandwidth(&mut self, bw: Bandwidth) {
        self.max_bandwidth = bw;
        match bw {
            Bandwidth::Narrowband => self.silk_mode.max_internal_sample_rate = 8000,
            Bandwidth::Mediumband => self.silk_mode.max_internal_sample_rate = 12000,
            _ => self.silk_mode.max_internal_sample_rate = 16000,
        }
    }

    /// Returns the widest bandwidth the encoder may choose.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn max_bandwidth(&self) -> Bandwidth {
        self.max_bandwidth
    }

    /// Sets the bitrate control mode.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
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
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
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
    /// Mono helps if both input channels carry the same audio. At low bitrates, the encoder codes
    /// stereo input in mono by itself.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Channels::Stereo`] on a mono encoder.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_force_channels(&mut self, channels: Option<Channels>) -> Result<(), Error> {
        if channels == Some(Channels::Stereo) && self.channels == Channels::Mono {
            return Err(Error::BadArg);
        }
        self.force_channels = channels;
        Ok(())
    }

    /// Returns the forced channel count, or `None` if the encoder chooses.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn force_channels(&self) -> Option<Channels> {
        self.force_channels
    }

    /// Sets in-band forward error correction.
    ///
    /// Packets carry FEC data only while [`Encoder::set_packet_loss`] sets a loss above zero.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_inband_fec(&mut self, fec: InbandFec) {
        self.fec_config = fec;
        self.silk_mode.use_in_band_fec = fec != InbandFec::Disabled;
    }

    /// Returns the in-band FEC setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn inband_fec(&self) -> InbandFec {
        self.fec_config
    }

    /// Sets the expected packet loss percentage.
    ///
    /// The encoder cannot measure the loss, so the value has to come from the receiver's reports.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_packet_loss(&mut self, loss: PacketLoss) {
        let pct = loss.get();
        self.silk_mode.packet_loss_percentage = pct;
        self.celt_enc.loss_rate = pct;
    }

    /// Returns the expected packet loss percentage.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn packet_loss(&self) -> PacketLoss {
        PacketLoss::saturating_from(i32::from(self.silk_mode.packet_loss_percentage))
    }

    /// Sets discontinuous transmission.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_dtx(&mut self, dtx: Dtx) {
        self.use_dtx = dtx == Dtx::Enabled;
    }

    /// Returns the discontinuous transmission setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn dtx(&self) -> Dtx {
        if self.use_dtx {
            Dtx::Enabled
        } else {
            Dtx::Disabled
        }
    }

    /// Sets the bit depth of the input signal.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_lsb_depth(&mut self, depth: LsbDepth) {
        self.lsb_depth = depth.get();
    }

    /// Returns the bit depth of the input signal.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn lsb_depth(&self) -> LsbDepth {
        LsbDepth::saturating_from(i32::from(self.lsb_depth))
    }

    /// Sets the duration of each coded frame, or follows the input with `None` (default).
    ///
    /// `None` suits most callers. With a duration set, [`encode`](Self::encode) codes that much
    /// from the start of its input, and the input must be at least as long.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_frame_duration(&mut self, duration: Option<FrameDuration>) {
        self.variable_duration = duration;
    }

    /// Returns the frame duration setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn frame_duration(&self) -> Option<FrameDuration> {
        self.variable_duration
    }

    /// Sets whether frames may depend on earlier frames.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_prediction(&mut self, prediction: Prediction) {
        self.silk_mode.reduced_dependency = prediction == Prediction::Disabled;
    }

    /// Returns the inter-frame prediction setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn prediction(&self) -> Prediction {
        if self.silk_mode.reduced_dependency {
            Prediction::Disabled
        } else {
            Prediction::Enabled
        }
    }

    /// Sets whether intensity stereo may invert the phase of a channel.
    ///
    /// An encoder created with [`Application::RestrictedSilk`] ignores the setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        if self.application != Application::RestrictedSilk {
            self.celt_enc.disable_inv = phase_inversion == PhaseInversion::Disabled;
        }
    }

    /// Returns the phase inversion setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        if self.application != Application::RestrictedSilk && self.celt_enc.disable_inv {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        }
    }

    /// Sets whether packets use the quality extension (Opus HD).
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "qext")]
    pub fn set_qext(&mut self, qext: Qext) {
        self.enable_qext = qext == Qext::Enabled;
    }

    /// Returns the quality extension setting.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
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
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    pub(crate) fn set_force_mode(&mut self, mode: Option<Mode>) {
        self.user_forced_mode = mode;
    }

    /// Returns the channel count of the input.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn channels(&self) -> Channels {
        self.channels
    }

    /// Returns the sample rate of the input.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        // `new` takes a `SampleRate`, so the fallback is never used.
        SampleRate::try_from(self.fs as i32).unwrap_or(SampleRate::Hz48000)
    }

    /// Returns the samples per channel the codec delays its input by, at the encoder's sample rate.
    ///
    /// Decoded audio starts with as many extra samples. A player skips them to align the audio with
    /// the input, and a recording needs as many extra input samples at its end.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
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
    /// decodes the packet, so a test can compare the two.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.range_final
    }

    /// Returns whether DTX reduced the last frame to comfort noise or dropped it.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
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
    /// Packets carry it only while a model is loaded. The encoder reserves bitrate for it while the
    /// expected packet loss is above zero. At zero, only the unused bytes of [`RateControl::Cbr`]
    /// packets carry it.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "dred")]
    pub fn set_dred_duration(&mut self, duration: DredDuration) {
        self.dred_duration = usize::from(duration.get());
        self.silk_mode.use_dred = self.dred_duration != 0;
    }

    /// Returns the DRED duration.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "dred")]
    #[must_use]
    pub fn dred_duration(&self) -> DredDuration {
        DredDuration::saturating_from(self.dred_duration as i32)
    }

    /// Loads the built-in DRED model, replacing any loaded from a blob.
    ///
    /// [`Encoder::new`] already loads it.
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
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
    ///
    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "dred")]
    pub fn set_dnn_blob(&mut self, data: &[u8]) -> Result<(), Error> {
        let arrays = parse_weights(data).ok_or(Error::BadArg)?;
        self.load_dnn_from_arrays(&arrays)
    }

    /// Upstream C: src/opus_encoder.c:opus_encoder_ctl
    #[cfg(feature = "dred")]
    fn load_dnn_from_arrays(&mut self, arrays: &[WeightArray]) -> Result<(), Error> {
        if !self.dred_encoder.load_model(arrays) {
            return Err(Error::BadArg);
        }
        Ok(())
    }
}
