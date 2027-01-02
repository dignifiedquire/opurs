//! CELT encoder.
// Upstream C: `celt/celt_encoder.c`

use alloc::{vec, vec::Vec};
use core::mem;

use bytemuck::Zeroable;

#[cfg(feature = "qext")]
use crate::celt::allocation::{DepthAnalysis, compute_extra_allocation};
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::NB_QEXT_BANDS;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_PACKET_SIZE_CAP;
use crate::{
    arch::Arch,
    arithmetic::Float,
    celt::{
        allocation::{AllocationChoices, TRIM_ICDF, compute_allocation, init_caps},
        band_quantizer::{StereoCoding, encode_scratch_len, quant_all_bands},
        bands::{
            SPREAD_ICDF, Spread, TapsetChoice, compute_band_energies, hysteresis_decision,
            normalise_bands,
        },
        comb_filter::{COMBFILTER_MAXPERIOD, TAPSET_ICDF, Tapset},
        energy_quantizer::{
            PredictionChoice, amp2_log2, quant_coarse_energy, quant_energy_finalise,
            quant_fine_energy,
        },
        float_cast::SIG_SCALE,
        math::{ilog, maxabs16},
        mode::{BandRange, CustomMode, resampling_factor},
        pitch::{PITCH_SEARCH_SCRATCH_SIZE, REMOVE_DOUBLING_SCRATCH_SIZE, max32, min32},
        prefilter::PitchSearch,
        range_coder::{BITRES, Direction, RangeCoder},
        rate_control::{DynamicAllocation, PitchTrack, stereo_analysis},
        time_frequency::{BlockSize, tf_analysis, tf_encode},
        tone::tone_detect,
        transient::{
            TransientAnalysis, WeakTransients, patch_transient_decision, transient_analysis,
        },
    },
    enums::{Bitrate, Lfe, OPUS_BITRATE_MAX, PhaseInversion},
    error::Error,
    silk::indices::SignalType,
};

/// Bands of every mode, without the bands of the quality extension.
pub(crate) const MAX_BANDS: usize = 21;

/// Values of the scratch the prefilter's pitch search and pitch doubling check share.
const PITCH_SCRATCH_LEN: usize = if PITCH_SEARCH_SCRATCH_SIZE > REMOVE_DOUBLING_SCRATCH_SIZE {
    PITCH_SEARCH_SCRATCH_SIZE
} else {
    REMOVE_DOUBLING_SCRATCH_SIZE
};

/// Opus TOC byte of each custom header, both without the lower 3 bits.
///
/// An entry of 0 is for mediumband, because CELT does not have it.
// Upstream C: celt/celt.h:toOpusTable
const TO_OPUS_TABLE: [u8; 20] = [
    0xE0, 0xE8, 0xF0, 0xF8, 0xC0, 0xC8, 0xD0, 0xD8, 0xA0, 0xA8, 0xB0, 0xB8, 0x00, 0x00, 0x00, 0x00,
    0x80, 0x88, 0x90, 0x98,
];

/// Number of bands with a boost in [`AnalysisInfo::leak_boost`], from the lowest band on.
// Upstream C: celt/celt.h:LEAK_BANDS
pub(crate) const LEAK_BANDS: usize = 19;

/// Results of the signal analysis for a frame.
// Upstream C: celt/celt.h:AnalysisInfo
#[derive(Copy, Clone, Debug, Default, Zeroable)]
pub struct AnalysisInfo {
    /// The other fields hold results.
    pub valid: bool,
    pub tonality: f32,
    /// Rises with the tonality of the upper bands, and falls with that of the lower ones.
    pub tonality_slope: f32,
    pub noisiness: f32,
    pub activity: f32,
    pub music_prob: f32,
    /// The threshold for switching to music if we're currently encoding for speech.
    ///
    /// It is low until a switch to music pays off.
    pub music_prob_min: f32,
    /// The threshold for switching from music to speech.
    ///
    /// It is high until a switch to speech pays off.
    pub music_prob_max: f32,
    /// Number of bands up to the highest audible one.
    pub bandwidth: usize,
    pub activity_probability: f32,
    /// Energy below 3.2 kHz relative to the energy above, at most 1.
    pub max_pitch_ratio: f32,
    /// Boosts against the leakage between bands, in steps of 6 dB, stored as Q6 to save space.
    ///
    /// The first of two terms represents the boost needed to overcome the
    /// amount of analysis leakage caused in a weaker band by louder neighboring
    /// bands. The second applies to a loud band for which the quantization
    /// noise causes synthesis leakage to the weaker neighboring bands.
    pub leak_boost: [u8; LEAK_BANDS],
}

/// Results of SILK for the CELT part of a hybrid frame.
// Upstream C: celt/celt.h:SILKInfo
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub(crate) struct SilkInfo {
    pub signal_type: SignalType,
    /// Quantization offset in Q10, below 100 for tonal frames and above it for noisy ones.
    pub offset: i32,
}

/// State of the CELT encoder.
///
/// One encoder state is needed for each stream. It is initialized once at the
/// beginning of the stream. Do *not* re-initialize the state for every frame.
///
/// The band energies have the unit of [`amp2_log2`], and each array of them holds the bands of two
/// channels.
// Upstream C: celt/celt_encoder.c:OpusCustomEncoder
#[derive(Clone, derive_more::Debug)]
#[repr(C)]
pub struct Encoder {
    pub mode: &'static CustomMode,
    pub channels: usize,
    /// Coded channels, 1 for a stereo input that becomes mono.
    pub(crate) stream_channels: usize,
    /// Codes the band energies without prediction from earlier frames.
    pub(crate) force_intra: bool,
    pub(crate) clip: bool,
    /// Turns off the pitch prefilter, because its postfilter reads the output of earlier frames.
    ///
    /// Only short term interframe prediction is allowed then, and none together
    /// with `force_intra`.
    pub(crate) disable_pf: bool,
    pub(crate) complexity: u8,
    /// Samples of the mode for each input sample.
    pub(crate) upsample: usize,
    /// First coded band, 17 in a hybrid frame.
    pub(crate) start: usize,
    /// First band after the coded ones.
    pub(crate) end: usize,
    pub(crate) bitrate: i32,
    pub(crate) vbr: bool,
    /// Packets start with a header byte.
    pub(crate) signalling: bool,
    /// Limits the size of a VBR frame with `vbr_reservoir`.
    ///
    /// If false, VBR can do whatever it likes with the rate.
    pub(crate) constrained_vbr: bool,
    /// Expected packet loss in percent.
    pub(crate) loss_rate: u8,
    pub(crate) lsb_depth: u8,
    pub(crate) lfe: bool,
    pub(crate) disable_inv: bool,
    pub arch: Arch,
    /// Final state of the entropy coder in the last frame, and seed of the noise in the next one.
    ///
    /// The encoder and decoder state should be identical after coding a
    /// payload.
    pub rng: u32,
    pub spread_decision: Spread,
    pub delayed_intra: f32,
    pub tonal_average: i32,
    /// Number of coded bands. The value follows the count of each frame in steps of 1.
    ///
    /// The first frame after a reset sets the value directly.
    pub last_coded_bands: usize,
    pub hf_average: i32,
    /// Taps for the prefilter of the next frame.
    pub tapset_decision: Tapset,
    pub prefilter_period: usize,
    pub prefilter_gain: f32,
    pub prefilter_tapset: Tapset,
    /// Consecutive frames with short blocks, or without a choice of the block size.
    pub consec_transient: usize,
    pub(crate) analysis: AnalysisInfo,
    pub(crate) silk_info: SilkInfo,
    /// State of the pre-emphasis filter of each channel.
    #[debug(skip)]
    pub preemph_mem_e: [f32; 2],
    /// Bits used in excess of what we're allowed in constrained VBR, in eighths.
    pub vbr_reservoir: i32,
    /// Average miss of the target without `vbr_offset`, in eighths of a bit for the longest frame.
    pub vbr_drift: i32,
    /// The offset we need to apply in order to reach the target, in the unit of `vbr_drift`.
    pub vbr_offset: i32,
    /// Frames in the average of `vbr_drift`, at most 970.
    pub vbr_count: usize,
    /// Largest magnitude at the end of the last frame, in the part that overlaps the next one.
    pub overlap_max: f32,
    /// Bits that the channel correlation saves for each stereo degree of freedom.
    pub stereo_saving: f32,
    /// First band in intensity stereo.
    pub intensity: usize,
    /// Band energies relative to the masking by the other surround channels.
    ///
    /// `energy_mask_len` is 0 without masking.
    #[debug(skip)]
    pub(crate) energy_mask: [f32; 2 * 21],
    pub(crate) energy_mask_len: usize,
    /// Slow average of the level of the frames, in the unit of the band energies.
    pub spec_avg: f32,
    /// The last samples of each channel before and after the prefilter.
    ///
    /// First, each channel has `COMBFILTER_MAXPERIOD` samples before the prefilter
    /// at 48 kHz, and twice as many at 96 kHz, and room for a frame after them.
    /// The last `overlap` samples of each channel after the prefilter follow.
    #[debug(skip)]
    pub prefilter_mem: Vec<f32>,
    /// Coded band energies of the last frame.
    #[debug(skip)]
    pub old_band_e: [f32; 2 * 21],
    /// Errors of the coded energies in the last frame, at most half a step.
    #[debug(skip)]
    pub energy_error: [f32; 2 * 21],
    /// Scratch for a frame's input and its analysis, and then for its spectrum and its bands.
    ///
    /// Every user writes the values it reads.
    #[debug(skip)]
    pub(crate) scratch: Vec<f32>,
    #[cfg(feature = "qext")]
    pub(crate) enable_qext: bool,
    /// Rate of the mode in units of 48 kHz.
    #[cfg(feature = "qext")]
    pub(crate) qext_scale: usize,
    /// Energies of the QEXT bands in the last frame.
    #[cfg(feature = "qext")]
    #[debug(skip)]
    pub qext_old_band_e: [f32; 2 * NB_QEXT_BANDS],
}

impl Encoder {
    /// Creates an encoder in its initial state.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for more than two channels, and for a rate CELT cannot resample.
    // Upstream C: celt/celt_encoder.c:celt_encoder_init
    pub(crate) fn new(sampling_rate: u32, channels: usize, arch: Arch) -> Result<Self, Error> {
        if channels > 2 {
            return Err(Error::BadArg);
        }
        #[cfg(feature = "qext")]
        let (mode, upsample) = if sampling_rate == 96000 {
            (CustomMode::find(96000, 1920)?, 1)
        } else {
            (
                CustomMode::find(48000, 960)?,
                resampling_factor(sampling_rate),
            )
        };
        #[cfg(not(feature = "qext"))]
        let (mode, upsample) = (
            CustomMode::find(48000, 960)?,
            resampling_factor(sampling_rate),
        );
        #[cfg(feature = "qext")]
        let qext_scale = mode.qext_scale();
        if upsample == 0 {
            return Err(Error::BadArg);
        }
        #[cfg(feature = "qext")]
        let max_period = COMBFILTER_MAXPERIOD * qext_scale;
        #[cfg(not(feature = "qext"))]
        let max_period = COMBFILTER_MAXPERIOD;

        let mut st = Self {
            mode,
            channels,
            stream_channels: channels,
            force_intra: false,
            clip: true,
            disable_pf: false,
            complexity: 5,
            upsample,
            start: 0,
            end: mode.eff_ebands as usize,
            bitrate: OPUS_BITRATE_MAX,
            vbr: false,
            signalling: true,
            constrained_vbr: true,
            loss_rate: 0,
            lsb_depth: 24,
            lfe: false,
            disable_inv: false,
            arch,
            rng: 0,
            spread_decision: Spread::None,
            delayed_intra: 0.0,
            tonal_average: 0,
            last_coded_bands: 0,
            hf_average: 0,
            tapset_decision: Tapset::Wide,
            prefilter_period: 0,
            prefilter_gain: 0.0,
            prefilter_tapset: Tapset::Wide,
            consec_transient: 0,
            analysis: AnalysisInfo {
                valid: false,
                tonality: 0.0,
                tonality_slope: 0.0,
                noisiness: 0.0,
                activity: 0.0,
                music_prob: 0.0,
                music_prob_min: 0.0,
                music_prob_max: 0.0,
                bandwidth: 0,
                activity_probability: 0.0,
                max_pitch_ratio: 0.0,
                leak_boost: [0; LEAK_BANDS],
            },
            silk_info: SilkInfo {
                signal_type: SignalType::NoVoiceActivity,
                offset: 0,
            },
            preemph_mem_e: [0.0; 2],
            vbr_reservoir: 0,
            vbr_drift: 0,
            vbr_offset: 0,
            vbr_count: 0,
            overlap_max: 0.0,
            stereo_saving: 0.0,
            intensity: 0,
            energy_mask: [0.0; 2 * 21],
            energy_mask_len: 0,
            spec_avg: 0.0,
            prefilter_mem: vec![
                0.0;
                channels * (prefilter_stride(mode, max_period) + mode.overlap)
            ],
            old_band_e: [0.0; 2 * 21],
            energy_error: [0.0; 2 * 21],
            scratch: vec![0.0; scratch_len(mode, channels, max_period)],
            #[cfg(feature = "qext")]
            enable_qext: false,
            #[cfg(feature = "qext")]
            qext_scale,
            #[cfg(feature = "qext")]
            qext_old_band_e: [0.0; 2 * NB_QEXT_BANDS],
        };
        st.reset();
        Ok(st)
    }

    /// Resets the state to be equivalent to a freshly initialized one, and keeps the settings.
    // Upstream C: celt/celt_encoder.c:opus_custom_encoder_ctl
    pub(crate) fn reset(&mut self) {
        let nb_ebands = self.mode.nb_ebands;
        let cc = self.channels;
        self.rng = 0;
        self.spread_decision = Spread::Normal;
        self.delayed_intra = 1_f32;
        self.tonal_average = 256;
        self.last_coded_bands = 0;
        self.hf_average = 0;
        self.tapset_decision = Tapset::Wide;
        self.prefilter_period = 0;
        self.prefilter_gain = 0.0;
        self.prefilter_tapset = Tapset::Wide;
        self.consec_transient = 0;
        self.analysis = AnalysisInfo {
            valid: false,
            tonality: 0.0,
            tonality_slope: 0.0,
            noisiness: 0.0,
            activity: 0.0,
            music_prob: 0.0,
            music_prob_min: 0.0,
            music_prob_max: 0.0,
            bandwidth: 0,
            activity_probability: 0.0,
            max_pitch_ratio: 0.0,
            leak_boost: [0; LEAK_BANDS],
        };
        self.silk_info = SilkInfo {
            signal_type: SignalType::NoVoiceActivity,
            offset: 0,
        };
        self.preemph_mem_e = [0.0; 2];
        self.vbr_reservoir = 0;
        self.vbr_drift = 0;
        self.vbr_offset = 0;
        self.vbr_count = 0;
        self.overlap_max = 0.0;
        self.stereo_saving = 0.0;
        self.intensity = 0;
        self.energy_mask_len = 0;
        self.spec_avg = 0.0;
        self.prefilter_mem.fill(0.0);
        (&mut self.old_band_e)[..cc * nb_ebands].fill(0.0);
        (&mut self.energy_error)[..cc * nb_ebands].fill(0.0);
        #[cfg(feature = "qext")]
        self.qext_old_band_e.fill(0.0);
    }

    /// Sets the bitrate, clamped to 750 kb/s per channel.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Bitrate::Auto`] and rates of 500 b/s or less.
    // Upstream C: celt/celt_encoder.c:opus_custom_encoder_ctl
    pub(crate) fn set_bitrate(&mut self, bitrate: Bitrate) -> Result<(), Error> {
        let bitrate = i32::from(bitrate);
        if bitrate <= 500 && bitrate != OPUS_BITRATE_MAX {
            return Err(Error::BadArg);
        }
        self.bitrate = bitrate.min(750000 * self.channels as i32);
        Ok(())
    }

    /// Encodes a frame of audio, and returns the number of bytes of its packet.
    ///
    /// `pcm` holds interleaved audio with a normal range of +/-1.0, and there
    /// must be `frame_size` samples per channel. `nb_compressed_bytes` is the
    /// maximum number of bytes to use for compressing the frame, and can change
    /// from one frame to another. The frame goes to `enc`, or to `compressed`
    /// without a coder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for an unsupported frame size and a packet of less than 2 bytes,
    /// and [`Error::InternalError`] if the frame does not fit in the packet.
    // Upstream C: celt/celt_encoder.c:celt_encode_with_ec
    pub(crate) fn encode<'b>(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        compressed: &'b mut [u8],
        mut nb_compressed_bytes: i32,
        mut enc: Option<&mut RangeCoder<'b>>,
        #[cfg(feature = "qext")] mut toc: Option<&'b mut u8>,
    ) -> Result<usize, Error> {
        let mut bits: i32;
        let mut own_enc;

        let coded_channels = self.channels;
        let channels = self.stream_channels;
        let c = channels as i32;
        let mut lm: i32;

        let nb_filled_bytes: i32;
        let mut nb_available_bytes: i32;

        let mut alloc_trim: i32;
        let mut stereo_coding = StereoCoding::Joint;
        let mut effective_bytes: i32;
        let mut dynalloc_logp: i32;
        let mut vbr_rate: i32;
        let mut total_bits: i32;
        let mut total_boost: i32;
        let mut tell: i32;
        let tell0_frac: i32;

        let mut silence: bool;

        let mut sample_max: f32;

        let mut wrote_custom_header = false;
        let mut compressed_offset = 0usize;

        let mut signal_bandwidth: usize;
        let mut transient_got_disabled = false;
        let mut temporal_vbr: f32 = 0 as f32;
        let mut surround_trim: f32 = 0 as f32;
        let mut equiv_rate: i32;

        #[cfg(feature = "qext")]
        let qext_scale = self.qext_scale;
        #[cfg(not(feature = "qext"))]
        let qext_scale = 1;
        let max_period = COMBFILTER_MAXPERIOD * qext_scale;
        // The QEXT payload coder stays empty until the QEXT budget is known.
        #[cfg(feature = "qext")]
        let mut ext_enc = RangeCoder::new_encoder(&mut []);
        #[cfg(feature = "qext")]
        let mut qext_bytes: i32 = 0;
        #[cfg(feature = "qext")]
        let mut qext_padding_len_bytes: i32 = 0;
        #[cfg(feature = "qext")]
        let mut qext_intensity = 0;
        #[cfg(feature = "qext")]
        let mut qext_stereo_coding = StereoCoding::Joint;
        #[cfg(feature = "qext")]
        let mut qext_mode: Option<CustomMode> = None;
        #[cfg(feature = "qext")]
        let mut qext_band_e = [0.0f32; 2 * NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let mut qext_band_log_e = [0.0f32; 2 * NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let mut qext_error = [0.0f32; 2 * NB_QEXT_BANDS];
        let mode: &'static CustomMode = self.mode;
        let nb_ebands = mode.nb_ebands;
        let overlap = mode.overlap;
        let start = self.start;
        let mut end = self.end;
        let hybrid = start != 0;
        let lfe = if self.lfe {
            Lfe::Enabled
        } else {
            Lfe::Disabled
        };
        let prediction_choice = if self.force_intra {
            PredictionChoice::Intra
        } else if self.complexity >= 4 {
            PredictionChoice::TwoPass
        } else {
            PredictionChoice::OnePass
        };
        if nb_compressed_bytes < 2 || pcm.is_empty() {
            return Err(Error::BadArg);
        }
        let frame_size = frame_size * self.upsample;
        lm = 0;
        while lm <= mode.max_lm as i32 {
            if mode.short_mdct_size << lm == frame_size {
                break;
            }
            lm += 1;
        }
        if lm > mode.max_lm as i32 {
            return Err(Error::BadArg);
        }
        let m_stride = 1usize << lm;
        let n = m_stride * mode.short_mdct_size;
        if let Some(enc) = enc.as_mut() {
            tell0_frac = enc.tell_frac();
            tell = enc.tell();
            nb_filled_bytes = (tell + 4) >> 3;
        } else {
            tell = 1;
            tell0_frac = tell;
            nb_filled_bytes = 0;
        }
        if self.signalling && enc.is_none() {
            let tmp = (mode.eff_ebands - end as i32) >> 1;
            end = 1.max(mode.eff_ebands - tmp) as usize;
            self.end = end;
            if nb_compressed_bytes < 2 || compressed.is_empty() {
                return Err(Error::BadArg);
            }
            let mut c0: u8 = ((tmp << 5) | (lm << 3) | (i32::from(channels == 2) << 2)) as u8;
            if mode.has_opus_header() {
                let Some(opus_c0) = to_opus_header_byte(c0) else {
                    return Err(Error::BadArg);
                };
                c0 = opus_c0;
            }
            compressed[0] = c0;
            compressed_offset = 1;
            wrote_custom_header = true;
            nb_compressed_bytes -= 1;
        }
        // The main payload has at most 1275 bytes, plus any QEXT data.
        #[cfg(feature = "qext")]
        let packet_size_cap = if self.enable_qext {
            QEXT_PACKET_SIZE_CAP
        } else {
            1275
        };
        #[cfg(not(feature = "qext"))]
        let packet_size_cap = 1275;
        nb_compressed_bytes = nb_compressed_bytes.min(packet_size_cap);
        if self.vbr && self.bitrate != OPUS_BITRATE_MAX {
            vbr_rate = (self.bitrate * 6 / (6 * mode.fs / frame_size as i32)) << BITRES;
            if self.signalling {
                vbr_rate -= 8 << BITRES;
            }
            effective_bytes = vbr_rate >> (3 + BITRES);
        } else {
            let mut tmp: i32;
            vbr_rate = 0;
            // Upstream's `opus_int32` arithmetic overflows for 96 kHz frames at high bitrates, and
            // optimized builds wrap it.
            tmp = self.bitrate.wrapping_mul(frame_size as i32);
            if tell > 1 {
                tmp = tmp.wrapping_add(tell * mode.fs);
            }
            if self.bitrate != OPUS_BITRATE_MAX {
                let budget =
                    tmp.wrapping_add(4 * mode.fs) / (8 * mode.fs) - i32::from(self.signalling);
                // Upstream raises the budget to 2 bytes even when a custom header leaves 1, and
                // then writes past the caller's buffer.
                nb_compressed_bytes =
                    nb_compressed_bytes.min(2.max(nb_compressed_bytes.min(budget)));
                if let Some(enc) = enc.as_mut() {
                    enc.shrink(nb_compressed_bytes as usize);
                }
            }
            effective_bytes = nb_compressed_bytes - nb_filled_bytes;
        }
        nb_available_bytes = nb_compressed_bytes - nb_filled_bytes;
        let overhead = (40 * c + 20) * ((400 >> lm) - 50);
        equiv_rate = ((nb_compressed_bytes * 8 * 50) << (3 - lm)) - overhead;
        if self.bitrate != OPUS_BITRATE_MAX {
            equiv_rate = equiv_rate.min(self.bitrate - overhead);
        }
        let enc = if let Some(enc) = enc {
            enc
        } else {
            #[cfg(feature = "qext")]
            let body = {
                let (header, body) = compressed.split_at_mut(compressed_offset);
                // Upstream sets the QEXT code 3 bits in the byte before the frame. Without a custom
                // header that byte lies before the caller's buffer.
                if toc.is_none() {
                    toc = header.last_mut();
                }
                body
            };
            #[cfg(not(feature = "qext"))]
            let body = &mut compressed[compressed_offset..];
            own_enc = RangeCoder::new_encoder(&mut body[..nb_compressed_bytes as usize]);
            &mut own_enc
        };
        // The limit applies before the coding starts, so that the checks for the bits left use the
        // real size. An empty packet keeps 2 bytes, and the CELT part of a hybrid packet can get 0.
        if vbr_rate > 0 && self.constrained_vbr {
            let vbr_bound: i32 = vbr_rate;
            let min_bytes = if tell == 1 { 2 } else { 0 };
            let max_allowed = min_bytes
                .max((vbr_rate + vbr_bound - self.vbr_reservoir) >> (3 + 3))
                .min(nb_available_bytes);
            if max_allowed < nb_available_bytes {
                nb_compressed_bytes = nb_filled_bytes + max_allowed;
                nb_available_bytes = max_allowed;
                enc.shrink(nb_compressed_bytes as usize);
            }
        }
        total_bits = nb_compressed_bytes * 8;
        let eff_end = end.min(mode.eff_ebands as usize);
        let range = BandRange {
            mode,
            start,
            end,
            lm,
            channels,
        };
        // The scratch leaves the encoder while the encoder writes it.
        let mut scratch = mem::take(&mut self.scratch);
        let (in_0, scratch_rest) = scratch.split_at_mut(coded_channels * (n + overlap));
        let main_len = coded_channels * (n - overlap) / self.upsample;
        let overlap_len = coded_channels * overlap / self.upsample;
        let main_max = maxabs16(&pcm[..main_len]);
        sample_max = if self.overlap_max > main_max {
            self.overlap_max
        } else {
            main_max
        };
        self.overlap_max = maxabs16(&pcm[main_len..main_len + overlap_len]);
        sample_max = if sample_max > self.overlap_max {
            sample_max
        } else {
            self.overlap_max
        };
        silence = sample_max <= 1_f32 / ((1) << self.lsb_depth) as f32;
        if tell == 1 {
            enc.encode_bit_logp(silence, 15);
        } else {
            silence = false;
        }
        if silence {
            if vbr_rate > 0 {
                nb_compressed_bytes = if nb_compressed_bytes < nb_filled_bytes + 2 {
                    nb_compressed_bytes
                } else {
                    nb_filled_bytes + 2
                };
                effective_bytes = nb_compressed_bytes;
                total_bits = nb_compressed_bytes * 8;
                nb_available_bytes = 2;
                enc.shrink(nb_compressed_bytes as usize);
            }
            #[cfg(feature = "qext")]
            if vbr_rate <= 0 && self.enable_qext {
                nb_compressed_bytes = nb_compressed_bytes.min(1275);
                nb_available_bytes = nb_compressed_bytes - nb_filled_bytes;
                total_bits = nb_compressed_bytes * 8;
                enc.shrink(nb_compressed_bytes as usize);
            }
            // All other bits of the packet are zeros already, so they count as written.
            tell = nb_compressed_bytes * 8;
            enc.skip_to(tell);
        }
        for (ch, input) in in_0.chunks_exact_mut(n + overlap).enumerate() {
            // `pcm` has a full scale of 1.0 here, so only input above 65536 times full scale is
            // clipped.
            let clipping = if self.clip && sample_max > 65536.0f32 {
                InputClipping::Clip
            } else {
                InputClipping::Pass
            };
            let (history, frame) = input.split_at_mut(overlap);
            preemphasis(
                &pcm[ch..],
                frame,
                coded_channels,
                self.upsample,
                &mode.preemph,
                &mut self.preemph_mem_e[ch],
                clipping,
            );
            // The detection of tones and transients also needs the samples before the frame.
            let history_end = ch * prefilter_stride(mode, max_period) + max_period;
            history.copy_from_slice(&self.prefilter_mem[history_end - overlap..history_end]);
        }
        let mut tone = tone_detect(in_0, coded_channels, n + overlap, mode.fs, scratch_rest);
        // At low bitrates, short blocks can make the energies of fricatives unstable. Vowels still
        // need them.
        let is_low_rate_unvoiced =
            hybrid && effective_bytes < 15 && self.silk_info.signal_type != SignalType::Voiced;
        let TransientAnalysis {
            is_transient,
            is_weak: weak_transient,
            mut tf_estimate,
            mut tf_chan,
        } = if self.complexity >= 1 && !self.lfe {
            transient_analysis(
                in_0,
                n + overlap,
                coded_channels,
                if is_low_rate_unvoiced {
                    WeakTransients::LongBlock
                } else {
                    WeakTransients::ShortBlocks
                },
                tone,
                scratch_rest,
            )
        } else {
            TransientAnalysis::default()
        };
        tone.toneishness = tone.toneishness.min(1.0 - tf_estimate);

        let search = if (self.lfe && nb_available_bytes > 3 || nb_available_bytes > 12 * c)
            && !hybrid
            && !silence
            && tell + 16 <= total_bits
            && !self.disable_pf
        {
            PitchSearch::Run
        } else {
            PitchSearch::Skip
        };
        let prefilter_tapset = self.tapset_decision;
        let prefilter = self.run_prefilter(
            in_0,
            n,
            search,
            tf_estimate,
            nb_available_bytes,
            tone,
            scratch_rest,
        );
        let pitch = if (prefilter.gain > 0.4f32 || self.prefilter_gain > 0.4f32)
            && (!self.analysis.valid || f64::from(self.analysis.tonality) > 0.3f64)
            && (prefilter.period as f64 > 1.26f64 * self.prefilter_period as f64
                || (prefilter.period as f64) < 0.79f64 * self.prefilter_period as f64)
        {
            PitchTrack::Changed
        } else {
            PitchTrack::Steady
        };
        if prefilter.gain_index.is_some() || !hybrid && tell + 16 <= total_bits {
            enc.encode_bit_logp(prefilter.gain_index.is_some(), 1);
        }
        // The search only runs with enough bytes for these symbols.
        if let Some(gain_index) = prefilter.gain_index {
            let period = prefilter.period as u32 + 1;
            let octave = ilog(period) as u32 - 5;
            enc.encode_uint(octave, 6);
            enc.encode_bits(period - (16 << octave), 4 + octave);
            enc.encode_bits(gain_index, 3);
            enc.encode_icdf(prefilter_tapset as i32, &TAPSET_ICDF, 2);
        }
        let mut block_size = BlockSize::Long;
        if lm > 0 && enc.tell() + 3 <= total_bits {
            if is_transient {
                block_size = BlockSize::Short;
            }
        } else {
            transient_got_disabled = true;
        }
        // The transform of short block `b` takes the slice of `n` values from `b` on, so the buffer
        // has `m_stride - 1` more values than the spectrum.
        let spectrum_len = coded_channels * n + m_stride - 1;
        let freq = &mut scratch_rest[..spectrum_len];
        let mut band_e = [0.0f32; 2 * MAX_BANDS];
        let mut band_log_e = [0.0f32; 2 * MAX_BANDS];
        let second_mdct = block_size == BlockSize::Short && self.complexity >= 8;
        let mut band_log_e2 = [0.0f32; 2 * MAX_BANDS];
        if second_mdct {
            compute_mdcts(
                mode,
                BlockSize::Long,
                in_0,
                freq,
                channels,
                coded_channels,
                lm,
                self.upsample,
            );
            compute_band_energies(mode, freq, &mut band_e, eff_end, channels, lm, self.arch);
            amp2_log2(mode, eff_end, end, &band_e, &mut band_log_e2, channels);
            // The scaling of the transforms gives short blocks 3 dB more energy for each halving.
            for band_log_e2 in band_log_e2.chunks_mut(nb_ebands).take(channels) {
                for e in &mut band_log_e2[..end] {
                    *e += 0.5f32 * lm as f32;
                }
            }
        }
        compute_mdcts(
            mode,
            block_size,
            in_0,
            freq,
            channels,
            coded_channels,
            lm,
            self.upsample,
        );
        // The public encoders remove or reject a NaN in the input.
        assert!(!freq[0].is_nan() && (channels == 1 || !freq[n].is_nan()));
        if coded_channels == 2 && channels == 1 {
            tf_chan = 0;
        }
        compute_band_energies(mode, freq, &mut band_e, eff_end, channels, lm, self.arch);
        if self.lfe {
            for i in 2..end {
                band_e[i] = max32(min32(band_e[i], 1e-4f32 * band_e[0]), 1e-15f32);
            }
        }
        amp2_log2(mode, eff_end, end, &band_e, &mut band_log_e, channels);
        let mut surround_dynalloc = [0.0f32; MAX_BANDS];
        let energy_mask: Option<&[f32]> = if self.energy_mask_len == 0 {
            None
        } else {
            Some(&self.energy_mask[..coded_channels * nb_ebands])
        };
        // The masking by the other surround channels lowers the rate, and tilts the allocation. The
        // estimate is conservative, so a positive mask counts half, as does the slope.
        let mut surround_masking = energy_mask.map(|_| 0.0f32);
        if let Some(energy_mask) = energy_mask
            && !hybrid
            && !self.lfe
        {
            let mut mask_avg: f32 = 0 as f32;
            let mut diff: f32 = 0 as f32;
            let mut count: i32 = 0;
            let mask_end = self.last_coded_bands.max(2);
            for energy_mask in energy_mask.chunks(nb_ebands).take(channels) {
                for (i, &mask) in energy_mask[..mask_end].iter().enumerate() {
                    let mut mask = max32(min32(mask, 0.25f32), -2.0f32);
                    if mask > 0 as f32 {
                        mask *= 0.5f32;
                    }
                    let width = mode.band_width(i);
                    mask_avg += mask * width as f32;
                    count += width;
                    diff += mask * (1 + 2 * i as i32 - mask_end as i32) as f32;
                }
            }
            assert!(count > 0);
            mask_avg /= count as f32;
            mask_avg += 0.2f32;
            diff = diff * 6_f32 / (channels * (mask_end - 1) * (mask_end + 1) * mask_end) as f32;
            diff *= 0.5f32;
            diff = max32(min32(diff, 0.031f32), -0.031f32);
            let mut midband = 0;
            while mode.ebands[midband + 1] < mode.ebands[mask_end] / 2 {
                midband += 1;
            }
            let mut count_dynalloc = 0;
            for i in 0..mask_end {
                let lin: f32 = mask_avg + diff * (i as i32 - midband as i32) as f32;
                let mut unmask = energy_mask[i];
                if channels == 2 {
                    unmask = max32(unmask, energy_mask[nb_ebands + i]);
                }
                unmask = min32(unmask, 0.0f32);
                unmask -= lin;
                if unmask > 0.25f32 {
                    surround_dynalloc[i] = unmask - 0.25f32;
                    count_dynalloc += 1;
                }
            }
            // With 3 or more boosts, the average was probably too low, so it rises by 1.5 dB.
            if count_dynalloc >= 3 {
                mask_avg += 0.25f32;
                // The estimate is wrong if the average is positive now.
                if mask_avg > 0 as f32 {
                    mask_avg = 0 as f32;
                    diff = 0 as f32;
                    surround_dynalloc[..mask_end].fill(0.0);
                } else {
                    for boost in &mut surround_dynalloc[..mask_end] {
                        *boost = max32(0 as f32, *boost - 0.25f32);
                    }
                }
            }
            mask_avg += 0.2f32;
            // The trim takes the slope in units of 1/64.
            surround_trim = 64_f32 * diff;
            surround_masking = Some(mask_avg);
        }
        // In VBR below about 96 kb/s, a frame louder than the recent average gets more bits.
        if !self.lfe {
            let mut follow: f32 = -10.0f32;
            let mut frame_avg: f32 = 0 as f32;
            let offset: f32 = if block_size == BlockSize::Short {
                0.5f32 * lm as f32
            } else {
                0 as f32
            };
            for i in start..end {
                follow = max32(follow - 1.0f32, band_log_e[i] - offset);
                if channels == 2 {
                    follow = max32(follow, band_log_e[i + nb_ebands] - offset);
                }
                frame_avg += follow;
            }
            frame_avg /= (end - start) as f32;
            temporal_vbr = min32(3.0f32, max32(-1.5f32, frame_avg - self.spec_avg));
            self.spec_avg += 0.02f32 * temporal_vbr;
        }
        if !second_mdct {
            let len = channels * nb_ebands;
            band_log_e2[..len].copy_from_slice(&band_log_e[..len]);
        }
        // The energies can show a transient that the analysis of the samples missed.
        if lm > 0
            && enc.tell() + 3 <= total_bits
            && block_size == BlockSize::Long
            && self.complexity >= 5
            && !self.lfe
            && !hybrid
            && patch_transient_decision(&range, &band_log_e, &self.old_band_e)
        {
            block_size = BlockSize::Short;
            compute_mdcts(
                mode,
                block_size,
                in_0,
                freq,
                channels,
                coded_channels,
                lm,
                self.upsample,
            );
            compute_band_energies(mode, freq, &mut band_e, eff_end, channels, lm, self.arch);
            amp2_log2(mode, eff_end, end, &band_e, &mut band_log_e, channels);
            for band_log_e2 in band_log_e2.chunks_mut(nb_ebands).take(channels) {
                for e in &mut band_log_e2[..end] {
                    *e += 0.5f32 * lm as f32;
                }
            }
            tf_estimate = 0.2f32;
        }
        if lm > 0 && enc.tell() + 3 <= total_bits {
            enc.encode_bit_logp(block_size == BlockSize::Short, 3);
        }
        // Nothing reads the input after its last transform, so the normalized bands take its place.
        let x = &mut in_0[..channels * n];
        normalise_bands(mode, freq, x, &band_e, eff_end, channels, lm);
        // Only QEXT reads the spectrum again, so without it the band coding takes its place.
        #[cfg(feature = "qext")]
        let (freq, band_scratch) = scratch_rest.split_at_mut(spectrum_len);
        #[cfg(not(feature = "qext"))]
        let band_scratch = scratch_rest;
        let enable_tf_analysis = effective_bytes >= 15 * c
            && !hybrid
            && self.complexity >= 2
            && !self.lfe
            && tone.toneishness < 0.98;
        let DynamicAllocation {
            max_depth,
            mut offsets,
            tot_boost,
            importance,
            spread_weight,
        } = self.dynalloc_analysis(
            &range,
            &band_log_e,
            &band_log_e2,
            block_size,
            effective_bytes,
            &surround_dynalloc,
            tone,
        );
        let (tf_select, mut tf_res) = if enable_tf_analysis {
            let (tf_select, mut tf_res) = tf_analysis(
                mode,
                eff_end,
                block_size,
                80.max(20480 / effective_bytes + 2),
                &x[tf_chan * n..],
                lm,
                tf_estimate,
                &importance,
                band_scratch,
            );
            let last = tf_res[eff_end - 1];
            tf_res[eff_end..end].fill(last);
            (tf_select, tf_res)
        } else if hybrid && weak_transient {
            // The better time resolution in a long block is imperfect, so no energy collapses at
            // low bitrates.
            (0, [1; MAX_BANDS])
        } else if is_low_rate_unvoiced {
            // With short blocks, these frames have a time resolution of 5 ms instead of 2.5 ms.
            let tf_select = usize::from(block_size == BlockSize::Short);
            (tf_select, [0; MAX_BANDS])
        } else {
            (0, [i32::from(block_size == BlockSize::Short); MAX_BANDS])
        };
        let mut error = [0.0f32; 2 * MAX_BANDS];
        for ch in 0..channels {
            for idx in ch * nb_ebands + start..ch * nb_ebands + end {
                // A stable energy leans to the last error, because a constant error sounds better
                // than one that fluctuates.
                if (band_log_e[idx] - self.old_band_e[idx]).abs() < 2.0f32 {
                    band_log_e[idx] -= self.energy_error[idx] * 0.25f32;
                }
            }
        }
        quant_coarse_energy(
            &range,
            eff_end,
            &band_log_e,
            &mut self.old_band_e[..channels * nb_ebands],
            total_bits as u32,
            &mut error,
            enc,
            nb_available_bytes,
            prediction_choice,
            &mut self.delayed_intra,
            self.loss_rate,
            lfe,
        );
        tf_encode(&range, block_size, &mut tf_res, tf_select, enc);
        if enc.tell() + 4 <= total_bits {
            if self.lfe {
                self.tapset_decision = Tapset::Wide;
                self.spread_decision = Spread::Normal;
            } else if hybrid {
                if self.complexity == 0 {
                    self.spread_decision = Spread::None;
                } else if block_size == BlockSize::Short {
                    self.spread_decision = Spread::Normal;
                } else {
                    self.spread_decision = Spread::Aggressive;
                }
            } else if block_size == BlockSize::Short
                || self.complexity < 3
                || nb_available_bytes < 10 * c
            {
                if self.complexity == 0 {
                    self.spread_decision = Spread::None;
                } else {
                    self.spread_decision = Spread::Normal;
                }
            } else {
                let tapset_choice = if prefilter.gain_index.is_some() {
                    TapsetChoice::Update
                } else {
                    TapsetChoice::Keep
                };
                self.spread_decision =
                    self.spreading_decision(x, tapset_choice, eff_end, lm, &spread_weight);
            }
            enc.encode_icdf(self.spread_decision as i32, &SPREAD_ICDF, 5);
        } else {
            self.spread_decision = Spread::Normal;
        }
        // Everything of interest in an LFE channel is in the first band.
        if self.lfe {
            offsets[0] = 8.min(effective_bytes / 3);
        }
        let cap = init_caps(&range);
        dynalloc_logp = 6;
        total_bits <<= BITRES;
        total_boost = 0;
        tell = enc.tell_frac();
        for i in start..end {
            let width = (c * mode.band_width(i)) << lm;
            let quanta = (width << 3).min(width.max(6 << 3));
            let mut dynalloc_loop_logp = dynalloc_logp;
            let mut boost = 0;
            let mut j = 0;
            while tell + (dynalloc_loop_logp << BITRES) < total_bits - total_boost && boost < cap[i]
            {
                let flag = j < offsets[i];
                enc.encode_bit_logp(flag, dynalloc_loop_logp as u32);
                tell = enc.tell_frac();
                if !flag {
                    break;
                }
                boost += quanta;
                total_boost += quanta;
                dynalloc_loop_logp = 1;
                j += 1;
            }
            if j != 0 {
                dynalloc_logp = 2.max(dynalloc_logp - 1);
            }
            offsets[i] = boost;
        }
        if channels == 2 {
            // For each band, the bitrate in kb/s from which it is not in intensity stereo.
            const INTENSITY_THRESHOLDS: [f32; 21] = [
                1_f32, 2_f32, 3_f32, 4_f32, 5_f32, 6_f32, 7_f32, 8_f32, 16_f32, 24_f32, 36_f32,
                44_f32, 50_f32, 56_f32, 62_f32, 67_f32, 72_f32, 79_f32, 88_f32, 106_f32, 134_f32,
            ];
            const INTENSITY_HISTERESIS: [f32; 21] = [
                1_f32, 1_f32, 1_f32, 1_f32, 1_f32, 1_f32, 1_f32, 2_f32, 2_f32, 2_f32, 2_f32, 2_f32,
                2_f32, 2_f32, 3_f32, 3_f32, 4_f32, 5_f32, 6_f32, 8_f32, 8_f32,
            ];
            // The analysis is not good enough for frames of 2.5 ms, so they use mid-side stereo.
            if lm != 0 {
                stereo_coding = stereo_analysis(mode, x, lm);
            }
            self.intensity = hysteresis_decision(
                (equiv_rate / 1000) as f32,
                &INTENSITY_THRESHOLDS,
                &INTENSITY_HISTERESIS,
                self.intensity,
            );
            self.intensity = self.intensity.max(start).min(end);
        }
        alloc_trim = 5;
        if tell + ((6) << BITRES) <= total_bits - total_boost {
            if start > 0 || self.lfe {
                self.stereo_saving = 0 as f32;
                alloc_trim = 5;
            } else {
                alloc_trim = self.alloc_trim_analysis(
                    &range,
                    x,
                    &band_log_e,
                    tf_estimate,
                    surround_trim,
                    equiv_rate,
                );
            }
            enc.encode_icdf(alloc_trim, &TRIM_ICDF, 7);
            tell = enc.tell_frac();
        }
        // In VBR mode the frame must keep enough bytes that the decoder's bust-prevention logic has
        // not triggered yet, and in hybrid mode the 37 bits that signal a redundant frame.
        let mut min_allowed: i32 =
            ((tell + total_boost + ((1) << (BITRES + 3)) - 1) >> (BITRES + 3)) + 2;
        if hybrid {
            min_allowed = min_allowed
                .max((tell0_frac + ((37) << 3) + total_boost + ((1) << (3 + 3)) - 1) >> (3 + 3));
        }
        if vbr_rate > 0 {
            let mut delta: i32;
            let mut target: i32;
            let mut base_target: i32;
            let lm_diff = mode.max_lm as i32 - lm;
            // Frames under 20 ms get no higher bitrate, because the allocation cannot use more.
            nb_compressed_bytes = nb_compressed_bytes.min(packet_size_cap >> (3 - lm));
            if !hybrid {
                base_target = vbr_rate - ((40 * c + 20) << BITRES);
            } else {
                base_target = 0.max(vbr_rate - ((9 * c + 4) << 3));
            }
            if self.constrained_vbr {
                base_target += self.vbr_offset >> lm_diff;
            }
            if !hybrid {
                target = self.compute_vbr(
                    base_target,
                    lm,
                    equiv_rate,
                    tot_boost,
                    tf_estimate,
                    pitch,
                    max_depth,
                    surround_masking,
                    temporal_vbr,
                );
            } else {
                target = base_target;
                // Tonal frames need more bits than noisy ones.
                if self.silk_info.offset < 100 {
                    target += (12) << BITRES >> (3 - lm);
                }
                if self.silk_info.offset > 100 {
                    target -= (18) << BITRES >> (3 - lm);
                }
                // Transients need more bits, as do vowels with peaks in time.
                target += ((tf_estimate - 0.25f32) * ((50) << 3) as f32) as i32;
                // These bits code the first two bands of a strong transient, so that the others can
                // repeat them instead of noise.
                if tf_estimate > 0.7f32 {
                    target = if target > (50) << 3 {
                        target
                    } else {
                        (50) << 3
                    };
                }
            }
            target += tell;
            nb_available_bytes = (target + ((1) << (BITRES + 2))) >> (BITRES + 3);
            nb_available_bytes = if min_allowed > nb_available_bytes {
                min_allowed
            } else {
                nb_available_bytes
            };
            nb_available_bytes = if nb_compressed_bytes < nb_available_bytes {
                nb_compressed_bytes
            } else {
                nb_available_bytes
            };
            delta = target - vbr_rate;
            target = nb_available_bytes << (BITRES + 3);
            // The drift ignores silent frames, or the rate would be far too high after them. The
            // reservoir still refills.
            if silence {
                nb_available_bytes = 2;
                target = (2 * 8) << BITRES;
                delta = 0;
            }
            let alpha: f32 = if self.vbr_count < 970 {
                self.vbr_count += 1;
                1.0f32 / (self.vbr_count + 20) as f32
            } else {
                0.001f32
            };
            if self.constrained_vbr {
                self.vbr_reservoir += target - vbr_rate;
            }
            if self.constrained_vbr {
                self.vbr_drift += (alpha
                    * (delta * ((1) << lm_diff) - self.vbr_offset - self.vbr_drift) as f32)
                    as i32;
                self.vbr_offset = -self.vbr_drift;
            }
            // Later frames cannot use these bits, so this frame takes them unless it is silent.
            if self.constrained_vbr && self.vbr_reservoir < 0 {
                let adjust: i32 = -self.vbr_reservoir / ((8) << BITRES);
                nb_available_bytes += if silence { 0 } else { adjust };
                self.vbr_reservoir = 0;
            }
            nb_compressed_bytes = if nb_compressed_bytes < nb_available_bytes {
                nb_compressed_bytes
            } else {
                nb_available_bytes
            };
            enc.shrink(nb_compressed_bytes as usize);
        }
        #[cfg(feature = "qext")]
        if self.enable_qext {
            use crate::celt::{
                mode::tables_96000::QEXT_EXTENSION_ID, rate_control::bitrate_to_bits,
            };

            // QEXT gets no bits for the first 80 kb/s per channel, then 80% of the excess.
            let rate = channels as u32 * 80000;
            let offset = bitrate_to_bits(rate, mode.fs as u32, frame_size) as i32 / 8;
            qext_bytes =
                (nb_compressed_bytes - 1275).max(0.max((nb_compressed_bytes - offset) * 4 / 5));
            let padding_len_bytes = (qext_bytes + 253) / 254;
            qext_bytes = qext_bytes.min(nb_compressed_bytes - min_allowed - padding_len_bytes - 1);
            qext_padding_len_bytes = (qext_bytes + 253) / 254;
            if qext_bytes > 20 {
                // Upstream turns the frame into a code 3 packet with one frame and padding: the
                // padding length, the CELT frame, then the QEXT extension ID and payload.
                let header_bytes = 1 + qext_padding_len_bytes as usize;
                let new_compressed_bytes =
                    nb_compressed_bytes - qext_bytes - qext_padding_len_bytes - 1;
                if let Some(toc) = toc {
                    *toc |= 0x03;
                }
                let (header, ext) =
                    enc.shrink_and_move(new_compressed_bytes as usize, header_bytes);
                header[0] = 0x41;
                header[1..header_bytes - 1].fill(255);
                header[header_bytes - 1] = if qext_bytes % 254 == 0 {
                    254
                } else {
                    (qext_bytes % 254) as u8
                };
                ext[0] = (QEXT_EXTENSION_ID << 1) as u8;
                qext_bytes -= 1;
                let payload = &mut ext[1..1 + qext_bytes as usize];
                payload.fill(0);
                ext_enc = RangeCoder::new_encoder(payload);
                nb_compressed_bytes = new_compressed_bytes;
                if end == nb_ebands
                    && (mode.fs == 48000 || mode.fs == 96000)
                    && (mode.short_mdct_size == 120 * qext_scale
                        || mode.short_mdct_size == 90 * qext_scale)
                {
                    qext_mode = Some(mode.qext_mode());
                    ext_enc.encode_bit_logp(qext_scale == 2, 1);
                }
            } else {
                qext_bytes = 0;
                nb_compressed_bytes = nb_compressed_bytes.min(1275);
                enc.shrink(nb_compressed_bytes as usize);
            }
        }
        #[cfg(feature = "qext")]
        let qext_range = qext_mode.as_ref().map(|mode| BandRange {
            mode,
            start: 0,
            end: if qext_scale == 2 { NB_QEXT_BANDS } else { 2 },
            ..range
        });
        bits = ((nb_compressed_bytes * 8) << BITRES) - enc.tell_frac() - 1;
        let anti_collapse_rsv: i32 =
            if block_size == BlockSize::Short && lm >= 2 && bits >= (lm + 2) << BITRES {
                (1) << BITRES
            } else {
                0
            };
        bits -= anti_collapse_rsv;
        signal_bandwidth = end - 1;
        if self.analysis.valid {
            let min_bandwidth = if equiv_rate < 32000 * c {
                13
            } else if equiv_rate < 48000 * c {
                16
            } else if equiv_rate < 60000 * c {
                18
            } else if equiv_rate < 80000 * c {
                19
            } else {
                20
            };
            signal_bandwidth = min_bandwidth.max(self.analysis.bandwidth);
        }
        if self.lfe {
            signal_bandwidth = 1;
        }
        let mut allocation = compute_allocation(
            &range,
            &offsets,
            &cap,
            alloc_trim,
            bits,
            Some(&AllocationChoices {
                intensity: self.intensity,
                stereo_coding,
                prev_coded_bands: self.last_coded_bands,
                signal_bandwidth,
            }),
            enc,
        );
        self.intensity = allocation.intensity;
        let coded_bands = allocation.coded_bands;
        self.last_coded_bands = if self.last_coded_bands == 0 {
            coded_bands
        } else {
            coded_bands
                .max(self.last_coded_bands - 1)
                .min(self.last_coded_bands + 1)
        };
        quant_fine_energy(
            &range,
            &mut self.old_band_e[..channels * nb_ebands],
            &mut error,
            None,
            &allocation.fine_quant,
            enc,
        );
        #[cfg(feature = "qext")]
        {
            if let Some(qext_range) = &qext_range {
                let qm = qext_range.mode;
                let qext_end = qext_range.end;
                compute_band_energies(
                    qm,
                    freq,
                    &mut qext_band_e,
                    qext_end,
                    channels,
                    lm,
                    self.arch,
                );
                normalise_bands(qm, freq, x, &qext_band_e, qext_end, channels, lm);
                amp2_log2(
                    qm,
                    qext_end,
                    qext_end,
                    &qext_band_e,
                    &mut qext_band_log_e,
                    channels,
                );

                if channels == 2 {
                    qext_intensity = qext_end;
                    qext_stereo_coding = allocation.stereo_coding;
                    ext_enc.encode_uint(qext_intensity as u32, (qext_end + 1) as u32);
                    if qext_intensity != 0 {
                        ext_enc.encode_bit_logp(qext_stereo_coding == StereoCoding::Dual, 1);
                    }
                }

                let mut qext_delayed_intra: f32 = 0.0;
                quant_coarse_energy(
                    qext_range,
                    qext_end,
                    &qext_band_log_e,
                    &mut self.qext_old_band_e,
                    (qext_bytes * 8) as u32,
                    &mut qext_error,
                    &mut ext_enc,
                    qext_bytes,
                    prediction_choice,
                    &mut qext_delayed_intra,
                    self.loss_rate,
                    lfe,
                );
            }
        }

        self.energy_error[..nb_ebands * coded_channels].fill(0.0);
        #[cfg(feature = "qext")]
        let mut error_bak = [0.0f32; 2 * MAX_BANDS];
        #[cfg(feature = "qext")]
        let mut extra = {
            let qext_bits = ((qext_bytes * 8) << BITRES) - ext_enc.tell_frac() - 1;
            let analysis = DepthAnalysis {
                band_log_e: &band_log_e,
                qext_band_log_e: &qext_band_log_e,
                tone,
            };
            compute_extra_allocation(
                &range,
                qext_range.as_ref(),
                Some(&analysis),
                qext_bits,
                &mut ext_enc,
            )
        };
        #[cfg(feature = "qext")]
        {
            error_bak[..channels * nb_ebands].copy_from_slice(&error[..channels * nb_ebands]);
            if qext_bytes > 0 {
                quant_fine_energy(
                    &range,
                    &mut self.old_band_e[..channels * nb_ebands],
                    &mut error,
                    Some(&allocation.fine_quant),
                    &extra.fine_quant,
                    &mut ext_enc,
                );
            }
        }

        let mut collapse_masks = [0u8; 2 * MAX_BANDS];

        #[cfg(feature = "qext")]
        let ext_total_bits = if qext_bytes > 0 {
            qext_bytes * (8 << BITRES)
        } else {
            0
        };

        let phase_inversion = if self.disable_inv {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        };
        let blocks = match block_size {
            BlockSize::Long => 1,
            BlockSize::Short => m_stride,
        };
        let (left, right) = x.split_at_mut(n);
        quant_all_bands::<Float>(
            Direction::Encode,
            mode,
            start,
            end,
            left,
            (channels == 2).then_some(right),
            &mut collapse_masks,
            &band_e,
            &mut allocation.pulses,
            blocks,
            self.spread_decision,
            allocation.stereo_coding,
            self.intensity,
            &mut tf_res,
            nb_compressed_bytes * ((8) << BITRES) - anti_collapse_rsv,
            allocation.balance,
            enc,
            lm,
            coded_bands,
            &mut self.rng,
            self.complexity,
            self.arch,
            phase_inversion,
            band_scratch,
            #[cfg(feature = "qext")]
            &mut ext_enc,
            #[cfg(feature = "qext")]
            &extra.pulses,
            #[cfg(feature = "qext")]
            ext_total_bits,
            #[cfg(feature = "qext")]
            Some(&cap),
        );

        #[cfg(feature = "qext")]
        {
            if let Some(qext_range) = &qext_range {
                let mut qext_collapse_masks = [0u8; 2 * NB_QEXT_BANDS];
                let zeros = [0i32; MAX_BANDS];

                // The decoder has to compute the same balance.
                let mut ext_balance = qext_bytes * (8 << BITRES) - ext_enc.tell_frac();
                for j in 0..qext_range.end {
                    ext_balance -= extra.pulses[nb_ebands + j]
                        + c * (extra.fine_quant[nb_ebands + j] << BITRES);
                }

                quant_fine_energy(
                    qext_range,
                    &mut self.qext_old_band_e[..channels * NB_QEXT_BANDS],
                    &mut qext_error,
                    None,
                    &extra.fine_quant[nb_ebands..],
                    &mut ext_enc,
                );

                let mut dummy_enc = RangeCoder::new_encoder(&mut []);

                let (left, right) = x.split_at_mut(n);
                quant_all_bands::<Float>(
                    Direction::Encode,
                    qext_range.mode,
                    0,
                    qext_range.end,
                    left,
                    (channels == 2).then_some(right),
                    &mut qext_collapse_masks,
                    &qext_band_e,
                    &mut extra.pulses[nb_ebands..],
                    blocks,
                    self.spread_decision,
                    qext_stereo_coding,
                    qext_intensity,
                    &mut zeros.clone(),
                    qext_bytes * (8 << BITRES),
                    ext_balance,
                    &mut ext_enc,
                    lm,
                    qext_range.end,
                    &mut self.rng,
                    self.complexity,
                    self.arch,
                    phase_inversion,
                    band_scratch,
                    &mut dummy_enc,
                    &zeros,
                    0,
                    None,
                );
            }
        }

        self.scratch = scratch;

        if anti_collapse_rsv > 0 {
            enc.encode_bits(u32::from(self.consec_transient < 2), 1);
        }

        #[cfg(feature = "qext")]
        {
            if qext_bytes == 0 {
                quant_energy_finalise(
                    &range,
                    &mut self.old_band_e[..channels * nb_ebands],
                    &mut error,
                    &allocation,
                    nb_compressed_bytes * 8 - enc.tell(),
                    enc,
                );
            }
        }
        #[cfg(not(feature = "qext"))]
        {
            quant_energy_finalise(
                &range,
                &mut self.old_band_e[..channels * nb_ebands],
                &mut error,
                &allocation,
                nb_compressed_bytes * 8 - enc.tell(),
                enc,
            );
        }

        for ch in 0..channels {
            for idx in ch * nb_ebands + start..ch * nb_ebands + end {
                self.energy_error[idx] = error[idx].clamp(-0.5f32, 0.5f32);
            }
        }

        #[cfg(feature = "qext")]
        {
            if qext_bytes > 0 {
                // Only a decoder without QEXT uses these bits. They refine the energies it has, and
                // the state of the encoder follows the QEXT payload.
                quant_energy_finalise(
                    &range,
                    &mut [0.0f32; 42][..channels * nb_ebands],
                    &mut error_bak,
                    &allocation,
                    nb_compressed_bytes * 8 - enc.tell(),
                    enc,
                );
            }
        }
        if silence {
            self.old_band_e[..channels * nb_ebands].fill(-28.0f32);
        }
        self.prefilter_period = prefilter.period;
        self.prefilter_gain = prefilter.gain;
        self.prefilter_tapset = prefilter_tapset;
        if coded_channels == 2 && channels == 1 {
            self.old_band_e.copy_within(..nb_ebands, nb_ebands);
        }
        // The next frame may code other bands.
        for ch in 0..coded_channels {
            for i in (0..start).chain(end..nb_ebands) {
                self.old_band_e[ch * nb_ebands + i] = 0 as f32;
            }
        }
        if block_size == BlockSize::Short || transient_got_disabled {
            self.consec_transient += 1;
        } else {
            self.consec_transient = 0;
        }
        self.rng = enc.rng();
        enc.finish();
        #[cfg(feature = "qext")]
        {
            ext_enc.finish();
            if qext_bytes > 0 {
                nb_compressed_bytes += qext_padding_len_bytes + 2 + qext_bytes;
                self.rng ^= ext_enc.rng();
            }
            if ext_enc.error() {
                return Err(Error::InternalError);
            }
        }
        if wrote_custom_header {
            nb_compressed_bytes += 1;
        }
        if enc.error() {
            Err(Error::InternalError)
        } else {
            Ok(nb_compressed_bytes as usize)
        }
    }
}

/// Returns the samples of the longest frame in `mode`.
fn max_frame_len(mode: &CustomMode) -> usize {
    mode.short_mdct_size << mode.max_lm
}

/// Returns the samples of each channel in the encoder's `prefilter_mem`.
#[must_use]
pub(crate) fn prefilter_stride(mode: &CustomMode, max_period: usize) -> usize {
    max_period + max_frame_len(mode)
}

/// Returns the scratch values the longest frame needs.
fn scratch_len(mode: &CustomMode, channels: usize, max_period: usize) -> usize {
    let n = max_frame_len(mode);
    let input = channels * (n + mode.overlap);
    let prefilter = (max_period + n) / 2 + PITCH_SCRATCH_LEN;
    let spectrum = channels * n + (1 << mode.max_lm) - 1;
    let bands = encode_scratch_len(channels);
    let bands = if cfg!(feature = "qext") {
        spectrum + bands
    } else {
        spectrum.max(bands)
    };
    input + prefilter.max(bands)
}

/// Converts a custom header to an Opus TOC byte, or returns `None` for a bandwidth Opus lacks.
// Upstream C: celt/celt.h:toOpus
#[inline]
fn to_opus_header_byte(c: u8) -> Option<u8> {
    if c >= 0xA0 {
        return None;
    }
    let base = TO_OPUS_TABLE[(c >> 3) as usize];
    if base == 0 {
        None
    } else {
        Some(base | (c & 0x07))
    }
}

/// Applies the window and computes the MDCT for all sub-frames and all channels in a frame.
///
/// The bins of short blocks are interleaved. Stereo input becomes mono if
/// `channels` is 1. The spectrum of upsampled input ends at the bandwidth of
/// the input.
// Upstream C: celt/celt_encoder.c:compute_mdcts
fn compute_mdcts(
    mode: &CustomMode,
    block_size: BlockSize,
    in_0: &[f32],
    out: &mut [f32],
    channels: usize,
    coded_channels: usize,
    lm: i32,
    upsample: usize,
) {
    let overlap = mode.overlap;
    let short_len = mode.short_mdct_size;
    let (blocks, block_len, shift) = match block_size {
        BlockSize::Short => (1 << lm, short_len, mode.max_lm),
        BlockSize::Long => (1, short_len << lm, mode.max_lm - lm as usize),
    };
    let n = blocks * block_len;
    for c in 0..coded_channels {
        for b in 0..blocks {
            mode.mdct.forward(
                &in_0[c * (n + overlap) + b * block_len..][..block_len + overlap],
                &mut out[b + c * n..][..n],
                mode.window,
                overlap,
                shift,
                blocks,
            );
        }
    }
    if coded_channels == 2 && channels == 1 {
        for i in 0..n {
            out[i] = 0.5f32 * out[i] + 0.5f32 * out[n + i];
        }
    }
    if upsample != 1 {
        let bound = n / upsample;
        for out in out.chunks_mut(n).take(channels) {
            for f in &mut out[..bound] {
                *f *= upsample as f32;
            }
            out[bound..].fill(0.0);
        }
    }
}

/// Whether [`preemphasis`] limits its input.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum InputClipping {
    /// The input is used as it is.
    Pass,
    /// The input is clipped to twice full scale, to avoid encoding non-portable files.
    Clip,
}

/// Applies a pre-emphasis with the single coefficient `coef` to the first of `N` channels.
fn preemphasize_frames<const N: usize>(
    pcm: &[[f32; N]],
    out: &mut [f32],
    coef: f32,
    mem: &mut f32,
) {
    let scale = |frame: &[f32; N]| frame[0] * SIG_SCALE;
    let len = pcm.len().min(out.len());
    let (pcm, out) = (&pcm[..len], &mut out[..len]);
    let ([first, next @ ..], [first_out, next_out @ ..]) = (pcm, out) else {
        return;
    };
    *first_out = scale(first) - *mem;
    // Each sample computes the product of the one before it again. A product kept from sample to
    // sample would prevent the use of vectors.
    for ((out, x), previous) in next_out.iter_mut().zip(next).zip(pcm) {
        *out = scale(x) - coef * scale(previous);
    }
    *mem = coef * scale(next.last().unwrap_or(first));
}

/// Applies the pre-emphasis to the first channel of interleaved PCM, and writes a frame to `inp`.
///
/// `inp` has the rate of the mode, with zeros between the samples of upsampled
/// input.
// Upstream C: celt/celt_encoder.c:celt_preemphasis
pub(crate) fn preemphasis(
    pcmp: &[f32],
    inp: &mut [f32],
    channels: usize,
    upsample: usize,
    coef: &[f32],
    mem: &mut f32,
    clipping: InputClipping,
) {
    let coef0: f32 = coef[0];
    if coef[1] == 0 as f32 && upsample == 1 && clipping == InputClipping::Pass {
        if channels == 2 {
            // The second channel's slice starts one sample in, so its last frame is a lone sample.
            let (frames, last) = pcmp.as_chunks::<2>();
            let (inp, inp_last) = inp.split_at_mut(frames.len().min(inp.len()));
            preemphasize_frames(frames, inp, coef0, mem);
            preemphasize_frames(last.as_chunks::<1>().0, inp_last, coef0, mem);
        } else {
            preemphasize_frames(pcmp.as_chunks::<1>().0, inp, coef0, mem);
        }
        return;
    }
    let mut m = *mem;
    if upsample != 1 {
        inp.fill(0.0);
    }
    for i in 0..inp.len() / upsample {
        let mut x = pcmp[channels * i] * SIG_SCALE;
        if clipping == InputClipping::Clip {
            x = max32(-65536.0f32, min32(65536.0f32, x));
        }
        inp[i * upsample] = x;
    }
    if coef[1] != 0.0 {
        // Only the 96 kHz mode has a non-zero coef[1], and it uses an IIR pre-emphasis.
        let coef1 = coef[1];
        let coef2 = coef[2];
        for x in inp {
            let tmp = coef2 * *x;
            *x = tmp + m;
            m = coef1 * *x - coef0 * tmp;
        }
    } else {
        for x in inp {
            let x_0 = *x;
            *x = x_0 - m;
            m = coef0 * x_0;
        }
    }
    *mem = m;
}

#[cfg(all(test, feature = "qext"))]
mod tests {
    use super::*;
    use crate::arch::Arch;

    #[test]
    fn encoder_sets_qext_scale_from_mode() {
        let enc_96k = Encoder::new(96000, 2, Arch::Scalar).unwrap();
        assert_eq!(enc_96k.qext_scale, 2);

        let enc_48k = Encoder::new(48000, 2, Arch::Scalar).unwrap();
        assert_eq!(enc_48k.qext_scale, 1);
    }

    #[test]
    fn encoder_reset_clears_qext_history() {
        let mut enc = Encoder::new(96000, 2, Arch::Scalar).unwrap();
        enc.qext_old_band_e.fill(1.0);
        enc.reset();
        assert!(enc.qext_old_band_e.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn encoder_prefilter_mem_capacity_scales_for_qext() {
        let enc_96k = Encoder::new(96000, 2, Arch::Scalar).unwrap();
        let needed_96k = COMBFILTER_MAXPERIOD * enc_96k.qext_scale * enc_96k.channels;
        assert!(enc_96k.prefilter_mem.len() >= needed_96k);

        let enc_48k = Encoder::new(48000, 2, Arch::Scalar).unwrap();
        let needed_48k = COMBFILTER_MAXPERIOD * enc_48k.qext_scale * enc_48k.channels;
        assert!(enc_48k.prefilter_mem.len() >= needed_48k);
    }

    #[test]
    fn encoder_new_invalid_sampling_rate_returns_bad_arg() {
        assert!(matches!(
            Encoder::new(12345, 2, Arch::Scalar),
            Err(Error::BadArg)
        ));
    }

    #[test]
    fn encoder_new_invalid_channels_returns_bad_arg() {
        assert!(matches!(
            Encoder::new(48000, 3, Arch::Scalar),
            Err(Error::BadArg)
        ));
    }
}
