//! CELT encoder.
//!
//! Upstream C: `celt/celt_encoder.c`

use std::mem;

#[cfg(feature = "qext")]
use crate::celt::allocation::compute_extra_allocation;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::NB_QEXT_BANDS;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_PACKET_SIZE_CAP;
use crate::{
    arch::Arch,
    celt::{
        allocation::{TRIM_ICDF, compute_allocation, init_caps},
        band_quantizer::{BAND_ENCODE_SCRATCH_LEN, StereoCoding, quant_all_bands},
        bands::{
            SPREAD_AGGRESSIVE, SPREAD_ICDF, SPREAD_NONE, SPREAD_NORMAL, compute_band_energies,
            hysteresis_decision, normalise_bands, spreading_decision,
        },
        comb_filter::{COMBFILTER_MAXPERIOD, COMBFILTER_MINPERIOD, TAPSET_ICDF},
        energy_quantizer::{
            amp2_log2, quant_coarse_energy, quant_energy_finalise, quant_fine_energy,
        },
        float_cast::SIG_SCALE,
        math::{ilog, maxabs16},
        mode::{CustomMode, resampling_factor},
        pitch::{PITCH_SEARCH_SCRATCH_SIZE, REMOVE_DOUBLING_SCRATCH_SIZE},
        range_coder::{BITRES, Direction, RangeCoder},
        rate_control::{alloc_trim_analysis, compute_vbr, dynalloc_analysis, stereo_analysis},
        time_frequency::{tf_analysis, tf_encode},
        tone::tone_detect,
        transient::{patch_transient_decision, transient_analysis},
    },
    enums::{Bitrate, OPUS_BITRATE_MAX, PhaseInversion},
    error::Error,
};

/// Bands of every mode, without the bands of the quality extension.
pub(crate) const MAX_BANDS: usize = 21;

/// Values of the scratch the prefilter's pitch search and pitch doubling check share.
const PITCH_SCRATCH_LEN: usize = if PITCH_SEARCH_SCRATCH_SIZE > REMOVE_DOUBLING_SCRATCH_SIZE {
    PITCH_SEARCH_SCRATCH_SIZE
} else {
    REMOVE_DOUBLING_SCRATCH_SIZE
};

/// Upstream C: celt/celt.h:toOpusTable
const TO_OPUS_TABLE: [u8; 20] = [
    0xE0, 0xE8, 0xF0, 0xF8, 0xC0, 0xC8, 0xD0, 0xD8, 0xA0, 0xA8, 0xB0, 0xB8, 0x00, 0x00, 0x00, 0x00,
    0x80, 0x88, 0x90, 0x98,
];

pub(crate) const LEAK_BANDS: i32 = 19;

#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub(crate) struct AnalysisInfo {
    pub valid: i32,
    pub tonality: f32,
    pub tonality_slope: f32,
    pub noisiness: f32,
    pub activity: f32,
    pub music_prob: f32,
    pub music_prob_min: f32,
    pub music_prob_max: f32,
    pub bandwidth: i32,
    pub activity_probability: f32,
    pub max_pitch_ratio: f32,
    pub leak_boost: [u8; 19],
}

/// Upstream C: celt/celt.h:SILKInfo
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub(crate) struct SilkInfo {
    pub signal_type: i32,
    pub offset: i32,
}

///
/// The C version uses a flexible array member (`in_mem[1]`) at the end of the struct
/// to store overlap memory, prefilter memory, and band energy arrays in a contiguous
/// allocation. This Rust version uses fixed-size arrays sized for the maximum case
/// (2 channels, overlap=240 with QEXT 96 kHz, nb_ebands=21, COMBFILTER_MAXPERIOD=1024).
/// Upstream C: celt/celt_encoder.c:OpusCustomEncoder
#[derive(Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct Encoder {
    pub(crate) mode: &'static CustomMode,
    pub(crate) channels: i32,
    pub(crate) stream_channels: i32,
    pub(crate) force_intra: i32,
    pub(crate) clip: i32,
    pub(crate) disable_pf: i32,
    pub(crate) complexity: i32,
    pub(crate) upsample: i32,
    pub(crate) start: i32,
    pub(crate) end: i32,
    pub(crate) bitrate: i32,
    pub(crate) vbr: i32,
    pub(crate) signalling: i32,
    pub(crate) constrained_vbr: i32,
    pub(crate) loss_rate: i32,
    pub(crate) lsb_depth: i32,
    pub(crate) lfe: i32,
    pub(crate) disable_inv: i32,
    pub(crate) arch: Arch,
    pub(crate) rng: u32,
    pub(crate) spread_decision: i32,
    pub(crate) delayed_intra: f32,
    pub(crate) tonal_average: i32,
    pub(crate) last_coded_bands: i32,
    pub(crate) hf_average: i32,
    pub(crate) tapset_decision: i32,
    pub(crate) prefilter_period: i32,
    pub(crate) prefilter_gain: f32,
    pub(crate) prefilter_tapset: i32,
    pub(crate) consec_transient: i32,
    pub(crate) analysis: AnalysisInfo,
    pub(crate) silk_info: SilkInfo,
    #[debug(skip)]
    pub(crate) preemph_mem_e: [f32; 2],
    #[debug(skip)]
    pub(crate) preemph_mem_d: [f32; 2],
    pub(crate) vbr_reservoir: i32,
    pub(crate) vbr_drift: i32,
    pub(crate) vbr_offset: i32,
    pub(crate) vbr_count: i32,
    pub(crate) overlap_max: f32,
    pub(crate) stereo_saving: f32,
    pub(crate) intensity: i32,
    /// Energy mask for surround encoding (set by multistream encoder).
    /// `energy_mask_len == 0` means no mask is active.
    #[debug(skip)]
    pub(crate) energy_mask: [f32; 2 * 21],
    pub(crate) energy_mask_len: usize,
    pub(crate) spec_avg: f32,
    /// Overlap memory, size = channels * overlap (max 2*240 = 480)
    #[debug(skip)]
    pub(crate) in_mem: [f32; 2 * 240],
    /// For each channel, the last QEXT_SCALE(COMBFILTER_MAXPERIOD) samples before the prefilter
    /// and room for a frame after them.
    #[debug(skip)]
    pub(crate) prefilter_mem: Vec<f32>,
    /// Old band energies, size = channels * nb_ebands (max 2*21 = 42)
    #[debug(skip)]
    pub(crate) old_band_e: [f32; 2 * 21],
    /// Old log energies, size = channels * nb_ebands (max 2*21 = 42)
    #[debug(skip)]
    pub(crate) old_log_e: [f32; 2 * 21],
    /// Old log energies (2 frames ago), size = channels * nb_ebands (max 2*21 = 42)
    #[debug(skip)]
    pub(crate) old_log_e2: [f32; 2 * 21],
    /// Energy quantization error, size = channels * nb_ebands (max 2*21 = 42)
    #[debug(skip)]
    pub(crate) energy_error: [f32; 2 * 21],
    /// Scratch for a frame's input and its analysis, and then for its spectrum and the coding of
    /// its bands. Every user writes the values it reads.
    #[debug(skip)]
    pub(crate) scratch: Vec<f32>,
    /// QEXT: enable quality extension encoding
    #[cfg(feature = "qext")]
    pub(crate) enable_qext: i32,
    /// QEXT: scaling factor (1 for 48 kHz, 2 for 96 kHz)
    #[cfg(feature = "qext")]
    pub(crate) qext_scale: i32,
    /// QEXT: old band energies for extension bands
    #[cfg(feature = "qext")]
    #[debug(skip)]
    pub(crate) qext_old_band_e: [f32; 2 * NB_QEXT_BANDS],
}

impl Encoder {
    /// Create a new CELT encoder. Returns Err(Error::InternalError as i32) on failure.
    ///
    /// Upstream C: celt/celt_encoder.c:celt_encoder_init
    pub(crate) fn new(sampling_rate: i32, channels: i32, arch: Arch) -> Result<Self, i32> {
        if !(0..=2).contains(&channels) {
            return Err(Error::BadArg as i32);
        }
        #[cfg(feature = "qext")]
        let (mode, upsample) = if sampling_rate == 96000 {
            (CustomMode::find(96000, 1920).map_err(|e| e as i32)?, 1)
        } else {
            (
                CustomMode::find(48000, 960).map_err(|e| e as i32)?,
                resampling_factor(sampling_rate),
            )
        };
        #[cfg(not(feature = "qext"))]
        let (mode, upsample) = (
            CustomMode::find(48000, 960).map_err(|e| e as i32)?,
            resampling_factor(sampling_rate),
        );
        #[cfg(feature = "qext")]
        let qext_scale = mode.qext_scale();
        if upsample == 0 {
            return Err(Error::BadArg as i32);
        }
        #[cfg(feature = "qext")]
        let max_period = (COMBFILTER_MAXPERIOD as i32 * qext_scale) as usize;
        #[cfg(not(feature = "qext"))]
        let max_period = COMBFILTER_MAXPERIOD;

        let mut st = Self {
            mode,
            channels,
            stream_channels: channels,
            force_intra: 0,
            clip: 1,
            disable_pf: 0,
            complexity: 5,
            upsample,
            start: 0,
            end: mode.eff_ebands,
            bitrate: OPUS_BITRATE_MAX,
            vbr: 0,
            signalling: 1,
            constrained_vbr: 1,
            loss_rate: 0,
            lsb_depth: 24,
            lfe: 0,
            disable_inv: 0,
            arch,
            rng: 0,
            spread_decision: 0,
            delayed_intra: 0.0,
            tonal_average: 0,
            last_coded_bands: 0,
            hf_average: 0,
            tapset_decision: 0,
            prefilter_period: 0,
            prefilter_gain: 0.0,
            prefilter_tapset: 0,
            consec_transient: 0,
            analysis: AnalysisInfo {
                valid: 0,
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
                leak_boost: [0; 19],
            },
            silk_info: SilkInfo {
                signal_type: 0,
                offset: 0,
            },
            preemph_mem_e: [0.0; 2],
            preemph_mem_d: [0.0; 2],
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
            in_mem: [0.0; 2 * 240],
            prefilter_mem: vec![0.0; channels as usize * prefilter_stride(mode, max_period)],
            old_band_e: [0.0; 2 * 21],
            old_log_e: [0.0; 2 * 21],
            old_log_e2: [0.0; 2 * 21],
            energy_error: [0.0; 2 * 21],
            scratch: vec![0.0; scratch_len(mode, channels as usize, max_period)],
            #[cfg(feature = "qext")]
            enable_qext: 0,
            #[cfg(feature = "qext")]
            qext_scale,
            #[cfg(feature = "qext")]
            qext_old_band_e: [0.0; 2 * NB_QEXT_BANDS],
        };
        st.reset();
        Ok(st)
    }

    /// Reset the encoder state to initial defaults.
    ///
    /// Zeros all transient state fields (rng, prefilter memory, band energies,
    /// VBR state, etc.) while preserving configuration fields (mode, channels,
    /// complexity, bitrate, etc.).
    ///
    /// Upstream C: celt/celt_encoder.c:opus_custom_encoder_ctl
    pub(crate) fn reset(&mut self) {
        let nb_ebands = self.mode.nb_ebands;
        let cc = self.channels as usize;
        let overlap = self.mode.overlap;
        self.rng = 0;
        self.spread_decision = SPREAD_NORMAL;
        self.delayed_intra = 1_f32;
        self.tonal_average = 256;
        self.last_coded_bands = 0;
        self.hf_average = 0;
        self.tapset_decision = 0;
        self.prefilter_period = 0;
        self.prefilter_gain = 0.0;
        self.prefilter_tapset = 0;
        self.consec_transient = 0;
        self.analysis = AnalysisInfo {
            valid: 0,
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
            leak_boost: [0; 19],
        };
        self.silk_info = SilkInfo {
            signal_type: 0,
            offset: 0,
        };
        self.preemph_mem_e = [0.0; 2];
        self.preemph_mem_d = [0.0; 2];
        self.vbr_reservoir = 0;
        self.vbr_drift = 0;
        self.vbr_offset = 0;
        self.vbr_count = 0;
        self.overlap_max = 0.0;
        self.stereo_saving = 0.0;
        self.intensity = 0;
        self.energy_mask_len = 0;
        self.spec_avg = 0.0;
        (&mut self.in_mem)[..cc * overlap].fill(0.0);
        self.prefilter_mem.fill(0.0);
        (&mut self.old_band_e)[..cc * nb_ebands].fill(0.0);
        (&mut self.old_log_e)[..cc * nb_ebands].fill(-28.0);
        (&mut self.old_log_e2)[..cc * nb_ebands].fill(-28.0);
        (&mut self.energy_error)[..cc * nb_ebands].fill(0.0);
        #[cfg(feature = "qext")]
        self.qext_old_band_e.fill(0.0);
    }

    /// Sets the bitrate, clamped to 750 kb/s per channel, as upstream's `OPUS_SET_BITRATE` does.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for [`Bitrate::Auto`] and rates of 500 b/s or less.
    ///
    /// Upstream C: celt/celt_encoder.c:opus_custom_encoder_ctl
    pub(crate) fn set_bitrate(&mut self, bitrate: Bitrate) -> Result<(), Error> {
        let bitrate = i32::from(bitrate);
        if bitrate <= 500 && bitrate != OPUS_BITRATE_MAX {
            return Err(Error::BadArg);
        }
        self.bitrate = bitrate.min(750000 * self.channels);
        Ok(())
    }

    /// Upstream C: celt/celt_encoder.c:celt_encode_with_ec
    pub(crate) fn encode<'b>(
        &mut self,
        pcm: &[f32],
        mut frame_size: i32,
        compressed: &'b mut [u8],
        mut nb_compressed_bytes: i32,
        mut enc: Option<&mut RangeCoder<'b>>,
        #[cfg(feature = "qext")] mut toc: Option<&'b mut u8>,
    ) -> i32 {
        let mut i: i32;
        let mut c: i32;

        let mut bits: i32;
        let mut _enc: RangeCoder<'_> = RangeCoder {
            buf: &mut [],
            storage: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: 0,
            offs: 0,
            rng: 0,
            val: 0,
            ext: 0,
            rem: 0,
            error: 0,
        };

        let mut short_blocks: i32;
        let mut is_transient: i32;
        let coded_channels: i32 = self.channels;
        let channels: i32 = self.stream_channels;
        let mut lm: i32;

        let tf_select: i32;
        let nb_filled_bytes: i32;
        let mut nb_available_bytes: i32;

        let mut end: i32;
        let mut eff_end: i32;

        let mut alloc_trim: i32;
        let mut pitch_index: i32 = COMBFILTER_MINPERIOD as i32;
        let mut gain1: f32 = 0 as f32;
        let mut dual_stereo: i32 = 0;
        let mut effective_bytes: i32;
        let mut dynalloc_logp: i32;
        let mut vbr_rate: i32;
        let mut total_bits: i32;
        let mut total_boost: i32;
        let mut balance: i32 = 0;
        let mut tell: i32;
        let tell0_frac: i32;

        let pf_on: i32;

        let anti_collapse_on: i32;
        let mut silence: i32;
        let mut tf_chan: i32 = 0;
        let mut tf_estimate: f32;

        let mut toneishness: f32 = 0.0;
        let mut pitch_change: i32 = 0;
        let mut tot_boost: i32 = 0;
        let mut sample_max: f32;

        let mut wrote_custom_header = false;
        let mut compressed_offset = 0usize;

        let mut signal_bandwidth: i32;
        let mut transient_got_disabled: i32 = 0;
        let mut surround_masking: f32 = 0 as f32;
        let mut temporal_vbr: f32 = 0 as f32;
        let mut surround_trim: f32 = 0 as f32;
        let mut equiv_rate: i32;

        let mut weak_transient: i32 = 0;

        #[cfg(feature = "qext")]
        let qext_scale = self.qext_scale;
        #[cfg(not(feature = "qext"))]
        let qext_scale = 1;
        let max_period = COMBFILTER_MAXPERIOD as i32 * qext_scale;
        // The QEXT payload coder stays empty until the QEXT budget is known.
        #[cfg(feature = "qext")]
        let mut ext_enc = RangeCoder::new_encoder(&mut []);
        #[cfg(feature = "qext")]
        let mut qext_bytes: i32 = 0;
        #[cfg(feature = "qext")]
        let mut qext_padding_len_bytes: i32 = 0;
        #[cfg(feature = "qext")]
        let mut qext_end: i32 = 0;
        #[cfg(feature = "qext")]
        let mut qext_intensity: i32 = 0;
        #[cfg(feature = "qext")]
        let mut qext_dual_stereo: i32 = 0;
        #[cfg(feature = "qext")]
        let mut qext_mode: Option<CustomMode> = None;
        #[cfg(feature = "qext")]
        let mut qext_band_e = [0.0f32; 2 * NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let mut qext_band_log_e = [0.0f32; 2 * NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let mut qext_error = [0.0f32; 2 * NB_QEXT_BANDS];
        let mode: &'static CustomMode = self.mode;
        let nb_ebands: i32 = mode.nb_ebands as i32;
        let overlap: i32 = mode.overlap as i32;
        let ebands: &[i16] = mode.ebands;
        let start: i32 = self.start;
        end = self.end;
        let hybrid: i32 = i32::from(start != 0);
        tf_estimate = 0 as f32;
        if nb_compressed_bytes < 2 || pcm.is_empty() {
            return Error::BadArg as i32;
        }
        frame_size *= self.upsample;
        lm = 0;
        while lm <= mode.max_lm {
            if mode.short_mdct_size << lm == frame_size {
                break;
            }
            lm += 1;
        }
        if lm > mode.max_lm {
            return Error::BadArg as i32;
        }
        let m_stride: i32 = (1) << lm;
        let n_i32: i32 = m_stride * mode.short_mdct_size;
        if let Some(enc) = enc.as_mut() {
            tell0_frac = enc.tell_frac() as i32;
            tell = enc.tell();
            nb_filled_bytes = (tell + 4) >> 3;
        } else {
            tell = 1;
            tell0_frac = tell;
            nb_filled_bytes = 0;
        }
        if self.signalling != 0 && enc.is_none() {
            let tmp = (mode.eff_ebands - end) >> 1;
            end = 1.max(mode.eff_ebands - tmp);
            self.end = end;
            if nb_compressed_bytes < 2 || compressed.is_empty() {
                return Error::BadArg as i32;
            }
            let mut c0: u8 = ((tmp << 5) | (lm << 3) | (i32::from(channels == 2) << 2)) as u8;
            if mode.has_opus_header() {
                let Some(opus_c0) = to_opus_header_byte(c0) else {
                    return Error::BadArg as i32;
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
        let packet_size_cap = if self.enable_qext != 0 {
            QEXT_PACKET_SIZE_CAP
        } else {
            1275
        };
        #[cfg(not(feature = "qext"))]
        let packet_size_cap = 1275;
        nb_compressed_bytes = nb_compressed_bytes.min(packet_size_cap);
        if self.vbr != 0 && self.bitrate != OPUS_BITRATE_MAX {
            vbr_rate = (self.bitrate * 6 / (6 * mode.fs / frame_size)) << BITRES;
            if self.signalling != 0 {
                vbr_rate -= 8 << BITRES;
            }
            effective_bytes = vbr_rate >> (3 + BITRES);
        } else {
            let mut tmp: i32;
            vbr_rate = 0;
            // Upstream's `opus_int32` arithmetic overflows for 96 kHz frames at high bitrates, and
            // optimized builds wrap it.
            tmp = self.bitrate.wrapping_mul(frame_size);
            if tell > 1 {
                tmp = tmp.wrapping_add(tell * mode.fs);
            }
            if self.bitrate != OPUS_BITRATE_MAX {
                let budget =
                    tmp.wrapping_add(4 * mode.fs) / (8 * mode.fs) - i32::from(self.signalling != 0);
                // Upstream raises the budget to 2 bytes even when a custom header leaves 1, and then
                // writes past the caller's buffer.
                nb_compressed_bytes =
                    nb_compressed_bytes.min(2.max(nb_compressed_bytes.min(budget)));
                if let Some(enc) = enc.as_mut() {
                    enc.shrink(nb_compressed_bytes as u32);
                }
            }
            effective_bytes = nb_compressed_bytes - nb_filled_bytes;
        }
        nb_available_bytes = nb_compressed_bytes - nb_filled_bytes;
        equiv_rate = ((nb_compressed_bytes * 8 * 50) << (3 - lm))
            - (40 * channels + 20) * ((400 >> lm) - 50);
        if self.bitrate != OPUS_BITRATE_MAX {
            equiv_rate = if equiv_rate < self.bitrate - (40 * channels + 20) * ((400 >> lm) - 50) {
                equiv_rate
            } else {
                self.bitrate - (40 * channels + 20) * ((400 >> lm) - 50)
            };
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
            _enc = RangeCoder::new_encoder(&mut body[..nb_compressed_bytes as usize]);
            &mut _enc
        };
        if vbr_rate > 0 && self.constrained_vbr != 0 {
            let vbr_bound: i32 = vbr_rate;
            let max_allowed: i32 = if (if (if tell == 1 { 2 } else { 0 })
                > (vbr_rate + vbr_bound - self.vbr_reservoir) >> (3 + 3)
            {
                if tell == 1 { 2 } else { 0 }
            } else {
                (vbr_rate + vbr_bound - self.vbr_reservoir) >> (3 + 3)
            }) < nb_available_bytes
            {
                if (if tell == 1 { 2 } else { 0 })
                    > (vbr_rate + vbr_bound - self.vbr_reservoir) >> (3 + 3)
                {
                    if tell == 1 { 2 } else { 0 }
                } else {
                    (vbr_rate + vbr_bound - self.vbr_reservoir) >> (3 + 3)
                }
            } else {
                nb_available_bytes
            };
            if max_allowed < nb_available_bytes {
                nb_compressed_bytes = nb_filled_bytes + max_allowed;
                nb_available_bytes = max_allowed;
                enc.shrink(nb_compressed_bytes as u32);
            }
        }
        total_bits = nb_compressed_bytes * 8;
        eff_end = end;
        if eff_end > mode.eff_ebands {
            eff_end = mode.eff_ebands;
        }
        // The scratch leaves the encoder while the encoder writes it.
        let mut scratch = mem::take(&mut self.scratch);
        let (in_0, scratch_rest) =
            scratch.split_at_mut((coded_channels * (n_i32 + overlap)) as usize);
        let main_len = (channels * (n_i32 - overlap) / self.upsample) as usize;
        let overlap_len = (channels * overlap / self.upsample) as usize;
        // Upstream's MAX32 macro evaluates the maximum twice; once gives the same value.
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
        silence = i32::from(sample_max <= 1_f32 / ((1) << self.lsb_depth) as f32);
        if tell == 1 {
            enc.encode_bit_logp(silence, 15);
        } else {
            silence = 0;
        }
        if silence != 0 {
            if vbr_rate > 0 {
                nb_compressed_bytes = if nb_compressed_bytes < nb_filled_bytes + 2 {
                    nb_compressed_bytes
                } else {
                    nb_filled_bytes + 2
                };
                effective_bytes = nb_compressed_bytes;
                total_bits = nb_compressed_bytes * 8;
                nb_available_bytes = 2;
                enc.shrink(nb_compressed_bytes as u32);
            }
            #[cfg(feature = "qext")]
            if vbr_rate <= 0 && self.enable_qext != 0 {
                nb_compressed_bytes = nb_compressed_bytes.min(1275);
                nb_available_bytes = nb_compressed_bytes - nb_filled_bytes;
                total_bits = nb_compressed_bytes * 8;
                enc.shrink(nb_compressed_bytes as u32);
            }
            tell = nb_compressed_bytes * 8;
            enc.nbits_total += tell - enc.tell();
        }
        c = 0;
        loop {
            let need_clip: i32 = i32::from(self.clip != 0 && sample_max > 65536.0f32);
            preemphasis(
                &pcm[c as usize..],
                &mut in_0[(c * (n_i32 + overlap) + overlap) as usize..],
                n_i32,
                coded_channels,
                self.upsample,
                &mode.preemph,
                &mut self.preemph_mem_e[c as usize],
                need_clip,
            );
            // Copy overlap from prefilter_mem into in_0 (must be before tone_detect/transient_analysis)
            let in_dst = (c * (n_i32 + overlap)) as usize;
            let stride = prefilter_stride(mode, max_period as usize);
            let pfm_src = c as usize * stride + (max_period - overlap) as usize;
            in_0[in_dst..in_dst + overlap as usize]
                .copy_from_slice(&self.prefilter_mem[pfm_src..pfm_src + overlap as usize]);
            c += 1;
            if c >= coded_channels {
                break;
            }
        }
        // Tone detection — must be before transient_analysis and run_prefilter.
        let tone_freq: f32 = tone_detect(
            in_0,
            coded_channels,
            n_i32 + overlap,
            &mut toneishness,
            mode.fs,
            scratch_rest,
        );
        is_transient = 0;
        short_blocks = 0;
        if self.complexity >= 1 && self.lfe == 0 {
            let allow_weak_transients: i32 =
                i32::from(hybrid != 0 && effective_bytes < 15 && self.silk_info.signal_type != 2);
            is_transient = transient_analysis(
                in_0,
                n_i32 + overlap,
                coded_channels,
                &mut tf_estimate,
                &mut tf_chan,
                allow_weak_transients,
                &mut weak_transient,
                tone_freq,
                toneishness,
                scratch_rest,
            );
        }
        toneishness = toneishness.min(1.0 - tf_estimate);

        let mut qg: i32 = 0;
        let enabled: i32 = i32::from(
            (self.lfe != 0 && nb_available_bytes > 3 || nb_available_bytes > 12 * channels)
                && hybrid == 0
                && silence == 0
                && tell + 16 <= total_bits
                && self.disable_pf == 0,
        );
        let prefilter_tapset: i32 = self.tapset_decision;
        {
            let analysis = self.analysis;
            pf_on = self.run_prefilter(
                in_0,
                coded_channels,
                n_i32,
                prefilter_tapset,
                &mut pitch_index,
                &mut gain1,
                &mut qg,
                enabled,
                tf_estimate,
                nb_available_bytes,
                &analysis,
                tone_freq,
                toneishness,
                scratch_rest,
            );
        }
        if (gain1 > 0.4f32 || self.prefilter_gain > 0.4f32)
            && (self.analysis.valid == 0 || f64::from(self.analysis.tonality) > 0.3f64)
            && (f64::from(pitch_index) > 1.26f64 * f64::from(self.prefilter_period)
                || f64::from(pitch_index) < 0.79f64 * f64::from(self.prefilter_period))
        {
            pitch_change = 1;
        }
        if pf_on == 0 {
            if hybrid == 0 && tell + 16 <= total_bits {
                enc.encode_bit_logp(0, 1);
            }
        } else {
            enc.encode_bit_logp(1, 1);
            pitch_index += 1;
            let octave: i32 = ilog(pitch_index as u32) - 5;
            enc.encode_uint(octave as u32, 6);
            enc.encode_bits((pitch_index - ((16) << octave)) as u32, (4 + octave) as u32);
            pitch_index -= 1;
            enc.encode_bits(qg as u32, 3);
            enc.encode_icdf(prefilter_tapset, &TAPSET_ICDF, 2);
        }
        if lm > 0 && enc.tell() + 3 <= total_bits {
            if is_transient != 0 {
                short_blocks = m_stride;
            }
        } else {
            is_transient = 0;
            transient_got_disabled = 1;
        }
        // Allocate n_i32 + m_stride - 1 elements so that strided calls of `Mdct::forward`
        // can form slices freq[b..b + n_i32*B] for b in 0..B without going
        // out of bounds. The extra elements are never read (stride skips them).
        let (freq, band_scratch) =
            scratch_rest.split_at_mut((coded_channels * n_i32 + m_stride - 1) as usize);
        let mut band_e = [0.0f32; 2 * MAX_BANDS];
        let mut band_log_e = [0.0f32; 2 * MAX_BANDS];
        let second_mdct: i32 = i32::from(short_blocks != 0 && self.complexity >= 8);
        let mut band_log_e2 = [0.0f32; 2 * MAX_BANDS];
        if second_mdct != 0 {
            compute_mdcts(
                mode,
                0,
                in_0,
                freq,
                channels,
                coded_channels,
                lm,
                self.upsample,
            );
            compute_band_energies(mode, freq, &mut band_e, eff_end, channels, lm, self.arch);
            amp2_log2(mode, eff_end, end, &band_e, &mut band_log_e2, channels);
            c = 0;
            while c < channels {
                i = 0;
                while i < end {
                    band_log_e2[(nb_ebands * c + i) as usize] += 0.5f32 * lm as f32;
                    i += 1;
                }
                c += 1;
            }
        }
        compute_mdcts(
            mode,
            short_blocks,
            in_0,
            freq,
            channels,
            coded_channels,
            lm,
            self.upsample,
        );
        assert!(!freq[0].is_nan() && (channels == 1 || !freq[n_i32 as usize].is_nan()));
        if coded_channels == 2 && channels == 1 {
            tf_chan = 0;
        }
        compute_band_energies(mode, freq, &mut band_e, eff_end, channels, lm, self.arch);
        if self.lfe != 0 {
            i = 2;
            while i < end {
                band_e[i as usize] = if band_e[i as usize] < 1e-4f32 * band_e[0_usize] {
                    band_e[i as usize]
                } else {
                    1e-4f32 * band_e[0_usize]
                };
                band_e[i as usize] = if band_e[i as usize] > 1e-15f32 {
                    band_e[i as usize]
                } else {
                    1e-15f32
                };
                i += 1;
            }
        }
        amp2_log2(mode, eff_end, end, &band_e, &mut band_log_e, channels);
        let mut surround_dynalloc = [0.0f32; MAX_BANDS];
        let energy_mask: Option<&[f32]> = if self.energy_mask_len == 0 {
            None
        } else {
            Some(&self.energy_mask[..(coded_channels * nb_ebands) as usize])
        };
        if let Some(energy_mask) = energy_mask
            && hybrid == 0
            && self.lfe == 0
        {
            let mut midband: i32;
            let mut count_dynalloc: i32;
            let mut mask_avg: f32 = 0 as f32;
            let mut diff: f32 = 0 as f32;
            let mut count: i32 = 0;
            let mask_end: i32 = if 2 > self.last_coded_bands {
                2
            } else {
                self.last_coded_bands
            };
            c = 0;
            while c < channels {
                i = 0;
                while i < mask_end {
                    let mut mask: f32;
                    mask = if (if energy_mask[(nb_ebands * c + i) as usize] < 0.25f32 {
                        energy_mask[(nb_ebands * c + i) as usize]
                    } else {
                        0.25f32
                    }) > -2.0f32
                    {
                        if energy_mask[(nb_ebands * c + i) as usize] < 0.25f32 {
                            energy_mask[(nb_ebands * c + i) as usize]
                        } else {
                            0.25f32
                        }
                    } else {
                        -2.0f32
                    };
                    if mask > 0 as f32 {
                        mask *= 0.5f32;
                    }
                    mask_avg += mask
                        * (i32::from(ebands[(i + 1) as usize]) - i32::from(ebands[i as usize]))
                            as f32;
                    count += i32::from(ebands[(i + 1) as usize]) - i32::from(ebands[i as usize]);
                    diff += mask * (1 + 2 * i - mask_end) as f32;
                    i += 1;
                }
                c += 1;
            }
            assert!(count > 0);
            mask_avg /= count as f32;
            mask_avg += 0.2f32;
            diff = diff * 6_f32 / (channels * (mask_end - 1) * (mask_end + 1) * mask_end) as f32;
            diff *= 0.5f32;
            diff = if (if diff < 0.031f32 { diff } else { 0.031f32 }) > -0.031f32 {
                if diff < 0.031f32 { diff } else { 0.031f32 }
            } else {
                -0.031f32
            };
            midband = 0;
            while i32::from(ebands[(midband + 1) as usize])
                < i32::from(ebands[mask_end as usize]) / 2
            {
                midband += 1;
            }
            count_dynalloc = 0;
            i = 0;
            while i < mask_end {
                let mut unmask: f32;
                let lin: f32 = mask_avg + diff * (i - midband) as f32;
                if channels == 2 {
                    unmask = if energy_mask[i as usize] > energy_mask[(nb_ebands + i) as usize] {
                        energy_mask[i as usize]
                    } else {
                        energy_mask[(nb_ebands + i) as usize]
                    };
                } else {
                    unmask = energy_mask[i as usize];
                }
                unmask = if unmask < 0.0f32 { unmask } else { 0.0f32 };
                unmask -= lin;
                if unmask > 0.25f32 {
                    surround_dynalloc[i as usize] = unmask - 0.25f32;
                    count_dynalloc += 1;
                }
                i += 1;
            }
            if count_dynalloc >= 3 {
                mask_avg += 0.25f32;
                if mask_avg > 0 as f32 {
                    mask_avg = 0 as f32;
                    diff = 0 as f32;
                    surround_dynalloc[..mask_end as usize].fill(0.0);
                } else {
                    i = 0;
                    while i < mask_end {
                        surround_dynalloc[i as usize] =
                            if 0 as f32 > surround_dynalloc[i as usize] - 0.25f32 {
                                0 as f32
                            } else {
                                surround_dynalloc[i as usize] - 0.25f32
                            };
                        i += 1;
                    }
                }
            }
            mask_avg += 0.2f32;
            surround_trim = 64_f32 * diff;
            surround_masking = mask_avg;
        }
        if self.lfe == 0 {
            let mut follow: f32 = -10.0f32;
            let mut frame_avg: f32 = 0 as f32;
            let offset: f32 = if short_blocks != 0 {
                0.5f32 * lm as f32
            } else {
                0 as f32
            };
            i = start;
            while i < end {
                follow = if follow - 1.0f32 > band_log_e[i as usize] - offset {
                    follow - 1.0f32
                } else {
                    band_log_e[i as usize] - offset
                };
                if channels == 2 {
                    follow = if follow > band_log_e[(i + nb_ebands) as usize] - offset {
                        follow
                    } else {
                        band_log_e[(i + nb_ebands) as usize] - offset
                    };
                }
                frame_avg += follow;
                i += 1;
            }
            frame_avg /= (end - start) as f32;
            temporal_vbr = frame_avg - self.spec_avg;
            temporal_vbr = if 3.0f32
                < (if -1.5f32 > temporal_vbr {
                    -1.5f32
                } else {
                    temporal_vbr
                }) {
                3.0f32
            } else if -1.5f32 > temporal_vbr {
                -1.5f32
            } else {
                temporal_vbr
            };
            self.spec_avg += 0.02f32 * temporal_vbr;
        }
        if second_mdct == 0 {
            let len = (channels * nb_ebands) as usize;
            band_log_e2[..len].copy_from_slice(&band_log_e[..len]);
        }
        if lm > 0
            && enc.tell() + 3 <= total_bits
            && is_transient == 0
            && self.complexity >= 5
            && self.lfe == 0
            && hybrid == 0
            && patch_transient_decision(
                &band_log_e,
                &self.old_band_e[..(channels * nb_ebands) as usize],
                nb_ebands,
                start,
                end,
                channels,
            ) != 0
        {
            is_transient = 1;
            short_blocks = m_stride;
            compute_mdcts(
                mode,
                short_blocks,
                in_0,
                freq,
                channels,
                coded_channels,
                lm,
                self.upsample,
            );
            compute_band_energies(mode, freq, &mut band_e, eff_end, channels, lm, self.arch);
            amp2_log2(mode, eff_end, end, &band_e, &mut band_log_e, channels);
            c = 0;
            while c < channels {
                i = 0;
                while i < end {
                    band_log_e2[(nb_ebands * c + i) as usize] += 0.5f32 * lm as f32;
                    i += 1;
                }
                c += 1;
            }
            tf_estimate = 0.2f32;
        }
        if lm > 0 && enc.tell() + 3 <= total_bits {
            enc.encode_bit_logp(is_transient, 3);
        }
        // Nothing reads the input after its last transform, so the normalized bands take its place.
        let x = &mut in_0[..(channels * n_i32) as usize];
        normalise_bands(mode, freq, x, &band_e, eff_end, channels, m_stride);
        let enable_tf_analysis: i32 = i32::from(
            effective_bytes >= 15 * channels
                && hybrid == 0
                && self.complexity >= 2
                && self.lfe == 0
                && toneishness < 0.98,
        );
        let mut offsets = [0i32; MAX_BANDS];
        let mut importance = [0i32; MAX_BANDS];
        let mut spread_weight = [0i32; MAX_BANDS];
        let max_depth: f32 = dynalloc_analysis(
            &band_log_e,
            &band_log_e2,
            &self.old_band_e,
            nb_ebands,
            start,
            end,
            channels,
            &mut offsets,
            self.lsb_depth,
            mode.log_n,
            is_transient,
            self.vbr,
            self.constrained_vbr,
            mode.ebands,
            lm,
            effective_bytes,
            &mut tot_boost,
            self.lfe,
            &surround_dynalloc,
            &self.analysis,
            &mut importance,
            &mut spread_weight,
            tone_freq,
            toneishness,
            qext_scale,
        );
        let mut tf_res = [0i32; MAX_BANDS];
        if enable_tf_analysis != 0 {
            let lambda: i32 = if 80 > 20480 / effective_bytes + 2 {
                80
            } else {
                20480 / effective_bytes + 2
            };
            tf_select = tf_analysis(
                mode,
                eff_end,
                is_transient,
                &mut tf_res,
                lambda,
                x,
                n_i32,
                lm,
                tf_estimate,
                tf_chan,
                &importance,
                band_scratch,
            );
            i = eff_end;
            while i < end {
                tf_res[i as usize] = tf_res[(eff_end - 1) as usize];
                i += 1;
            }
        } else if hybrid != 0 && weak_transient != 0 {
            i = 0;
            while i < end {
                tf_res[i as usize] = 1;
                i += 1;
            }
            tf_select = 0;
        } else if hybrid != 0 && effective_bytes < 15 && self.silk_info.signal_type != 2 {
            i = 0;
            while i < end {
                tf_res[i as usize] = 0;
                i += 1;
            }
            tf_select = is_transient;
        } else {
            i = 0;
            while i < end {
                tf_res[i as usize] = is_transient;
                i += 1;
            }
            tf_select = 0;
        }
        let mut error = [0.0f32; 2 * MAX_BANDS];
        c = 0;
        loop {
            i = start;
            while i < end {
                let idx = (i + c * nb_ebands) as usize;
                if (band_log_e[idx] - self.old_band_e[idx]).abs() < 2.0f32 {
                    band_log_e[idx] -= self.energy_error[idx] * 0.25f32;
                }
                i += 1;
            }
            c += 1;
            if c >= channels {
                break;
            }
        }
        quant_coarse_energy(
            mode,
            start,
            end,
            eff_end,
            &band_log_e,
            &mut self.old_band_e[..(channels * nb_ebands) as usize],
            total_bits as u32,
            &mut error,
            enc,
            channels,
            lm,
            nb_available_bytes,
            self.force_intra,
            &mut self.delayed_intra,
            i32::from(self.complexity >= 4),
            self.loss_rate,
            self.lfe,
        );
        tf_encode(start, end, is_transient, &mut tf_res, lm, tf_select, enc);
        if enc.tell() + 4 <= total_bits {
            if self.lfe != 0 {
                self.tapset_decision = 0;
                self.spread_decision = SPREAD_NORMAL;
            } else if hybrid != 0 {
                if self.complexity == 0 {
                    self.spread_decision = SPREAD_NONE;
                } else if is_transient != 0 {
                    self.spread_decision = SPREAD_NORMAL;
                } else {
                    self.spread_decision = SPREAD_AGGRESSIVE;
                }
            } else if short_blocks != 0 || self.complexity < 3 || nb_available_bytes < 10 * channels
            {
                if self.complexity == 0 {
                    self.spread_decision = SPREAD_NONE;
                } else {
                    self.spread_decision = SPREAD_NORMAL;
                }
            } else {
                self.spread_decision = spreading_decision(
                    mode,
                    x,
                    &mut self.tonal_average,
                    self.spread_decision,
                    &mut self.hf_average,
                    &mut self.tapset_decision,
                    i32::from(pf_on != 0 && short_blocks == 0),
                    eff_end,
                    channels,
                    m_stride,
                    &spread_weight,
                );
            }
            enc.encode_icdf(self.spread_decision, &SPREAD_ICDF, 5);
        } else {
            self.spread_decision = SPREAD_NORMAL;
        }
        if self.lfe != 0 {
            offsets[0_usize] = if (8) < effective_bytes / 3 {
                8
            } else {
                effective_bytes / 3
            };
        }
        let mut cap = [0i32; MAX_BANDS];
        init_caps(mode, &mut cap, lm, channels);
        dynalloc_logp = 6;
        total_bits <<= BITRES;
        total_boost = 0;
        tell = enc.tell_frac() as i32;
        i = start;
        while i < end {
            let mut dynalloc_loop_logp: i32;
            let mut boost: i32;
            let mut j: i32;
            let width: i32 = (channels
                * (i32::from(ebands[(i + 1) as usize]) - i32::from(ebands[i as usize])))
                << lm;
            let quanta: i32 = if (width << 3) < (if (6) << 3 > width { (6) << 3 } else { width }) {
                width << 3
            } else if (6) << 3 > width {
                (6) << 3
            } else {
                width
            };
            dynalloc_loop_logp = dynalloc_logp;
            boost = 0;
            j = 0;
            while tell + (dynalloc_loop_logp << BITRES) < total_bits - total_boost
                && boost < cap[i as usize]
            {
                let flag: i32 = i32::from(j < offsets[i as usize]);
                enc.encode_bit_logp(flag, dynalloc_loop_logp as u32);
                tell = enc.tell_frac() as i32;
                if flag == 0 {
                    break;
                }
                boost += quanta;
                total_boost += quanta;
                dynalloc_loop_logp = 1;
                j += 1;
            }
            if j != 0 {
                dynalloc_logp = if 2 > dynalloc_logp - 1 {
                    2
                } else {
                    dynalloc_logp - 1
                };
            }
            offsets[i as usize] = boost;
            i += 1;
        }
        if channels == 2 {
            const INTENSITY_THRESHOLDS: [f32; 21] = [
                1_f32, 2_f32, 3_f32, 4_f32, 5_f32, 6_f32, 7_f32, 8_f32, 16_f32, 24_f32, 36_f32,
                44_f32, 50_f32, 56_f32, 62_f32, 67_f32, 72_f32, 79_f32, 88_f32, 106_f32, 134_f32,
            ];
            const INTENSITY_HISTERESIS: [f32; 21] = [
                1_f32, 1_f32, 1_f32, 1_f32, 1_f32, 1_f32, 1_f32, 2_f32, 2_f32, 2_f32, 2_f32, 2_f32,
                2_f32, 2_f32, 3_f32, 3_f32, 4_f32, 5_f32, 6_f32, 8_f32, 8_f32,
            ];
            if lm != 0 {
                dual_stereo = stereo_analysis(mode, x, lm, n_i32);
            }
            self.intensity = hysteresis_decision(
                (equiv_rate / 1000) as f32,
                &INTENSITY_THRESHOLDS,
                &INTENSITY_HISTERESIS,
                21,
                self.intensity,
            );
            self.intensity = if end
                < (if start > self.intensity {
                    start
                } else {
                    self.intensity
                }) {
                end
            } else if start > self.intensity {
                start
            } else {
                self.intensity
            };
        }
        alloc_trim = 5;
        if tell + ((6) << BITRES) <= total_bits - total_boost {
            if start > 0 || self.lfe != 0 {
                self.stereo_saving = 0 as f32;
                alloc_trim = 5;
            } else {
                alloc_trim = alloc_trim_analysis(
                    mode,
                    x,
                    &band_log_e,
                    end,
                    lm,
                    channels,
                    n_i32,
                    &self.analysis,
                    &mut self.stereo_saving,
                    tf_estimate,
                    self.intensity,
                    surround_trim,
                    equiv_rate,
                    self.arch,
                );
            }
            enc.encode_icdf(alloc_trim, &TRIM_ICDF, 7);
            tell = enc.tell_frac() as i32;
        }
        // In VBR mode the frame must keep enough bytes that the decoder's bust-prevention logic has
        // not triggered yet, and in hybrid mode the 37 bits that signal a redundant frame.
        let mut min_allowed: i32 =
            ((tell + total_boost + ((1) << (BITRES + 3)) - 1) >> (BITRES + 3)) + 2;
        if hybrid != 0 {
            min_allowed = min_allowed
                .max((tell0_frac + ((37) << 3) + total_boost + ((1) << (3 + 3)) - 1) >> (3 + 3));
        }
        if vbr_rate > 0 {
            let mut delta: i32;
            let mut target: i32;
            let mut base_target: i32;
            let lm_diff: i32 = mode.max_lm - lm;
            nb_compressed_bytes = nb_compressed_bytes.min(packet_size_cap >> (3 - lm));
            if hybrid == 0 {
                base_target = vbr_rate - ((40 * channels + 20) << BITRES);
            } else {
                base_target = if 0 > vbr_rate - ((9 * channels + 4) << 3) {
                    0
                } else {
                    vbr_rate - ((9 * channels + 4) << 3)
                };
            }
            if self.constrained_vbr != 0 {
                base_target += self.vbr_offset >> lm_diff;
            }
            if hybrid == 0 {
                target = compute_vbr(
                    mode,
                    &self.analysis,
                    base_target,
                    lm,
                    equiv_rate,
                    self.last_coded_bands,
                    channels,
                    self.intensity,
                    self.constrained_vbr,
                    self.stereo_saving,
                    tot_boost,
                    tf_estimate,
                    pitch_change,
                    max_depth,
                    self.lfe,
                    i32::from(energy_mask.is_some()),
                    surround_masking,
                    temporal_vbr,
                    #[cfg(feature = "qext")]
                    self.enable_qext,
                );
            } else {
                target = base_target;
                if self.silk_info.offset < 100 {
                    target += (12) << BITRES >> (3 - lm);
                }
                if self.silk_info.offset > 100 {
                    target -= (18) << BITRES >> (3 - lm);
                }
                target += ((tf_estimate - 0.25f32) * ((50) << 3) as f32) as i32;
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
            if silence != 0 {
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
            if self.constrained_vbr != 0 {
                self.vbr_reservoir += target - vbr_rate;
            }
            if self.constrained_vbr != 0 {
                self.vbr_drift += (alpha
                    * (delta * ((1) << lm_diff) - self.vbr_offset - self.vbr_drift) as f32)
                    as i32;
                self.vbr_offset = -self.vbr_drift;
            }
            if self.constrained_vbr != 0 && self.vbr_reservoir < 0 {
                let adjust: i32 = -self.vbr_reservoir / ((8) << BITRES);
                nb_available_bytes += if silence != 0 { 0 } else { adjust };
                self.vbr_reservoir = 0;
            }
            nb_compressed_bytes = if nb_compressed_bytes < nb_available_bytes {
                nb_compressed_bytes
            } else {
                nb_available_bytes
            };
            enc.shrink(nb_compressed_bytes as u32);
        }
        #[cfg(feature = "qext")]
        if self.enable_qext != 0 {
            use crate::celt::{
                mode::tables_96000::QEXT_EXTENSION_ID, rate_control::bitrate_to_bits,
            };

            // QEXT gets no bits for the first 80 kb/s per channel, then 80% of the excess.
            let offset = bitrate_to_bits(channels * 80000, mode.fs, frame_size) / 8;
            qext_bytes =
                (nb_compressed_bytes - 1275).max(0.max((nb_compressed_bytes - offset) * 4 / 5));
            if qext_bytes > 20 {
                let mut target: i32 = ((nb_compressed_bytes - qext_bytes / 3) * 8) << BITRES;
                if vbr_rate == 0 {
                    target -= (40 * channels + 20) << BITRES;
                    let tf_estimate2 = 1.0f32.min(2.0 * tf_estimate);
                    target = compute_vbr(
                        mode,
                        &self.analysis,
                        target,
                        lm,
                        equiv_rate,
                        self.last_coded_bands,
                        channels,
                        self.intensity,
                        self.constrained_vbr,
                        self.stereo_saving,
                        tot_boost,
                        tf_estimate2,
                        pitch_change,
                        max_depth,
                        self.lfe,
                        i32::from(energy_mask.is_some()),
                        surround_masking,
                        temporal_vbr,
                        self.enable_qext,
                    );
                    target += tell;
                }
                let scale = 1.0f32 - toneishness * toneishness;
                qext_bytes = (qext_bytes as f32
                    + scale * ((nb_compressed_bytes - target / (8 << BITRES)) - qext_bytes) as f32)
                    as i32;
                qext_bytes = (nb_compressed_bytes - 1275).max(21.max(qext_bytes));
            }
            let padding_len_bytes = (qext_bytes + 253) / 254;
            qext_bytes = qext_bytes.min(nb_compressed_bytes - min_allowed - padding_len_bytes - 1);
            qext_padding_len_bytes = (qext_bytes + 253) / 254;
            if qext_bytes > 20 {
                // Upstream turns the frame into a code 3 packet with one frame and padding: the
                // padding length, the CELT frame, then the QEXT extension ID and payload.
                let header_bytes = 1 + qext_padding_len_bytes as usize;
                let new_compressed_bytes =
                    nb_compressed_bytes - qext_bytes - qext_padding_len_bytes - 1;
                enc.shrink(new_compressed_bytes as u32);
                if let Some(toc) = toc {
                    *toc |= 0x03;
                }
                let buf = mem::take(&mut enc.buf);
                let frame_len = new_compressed_bytes as usize;
                buf.copy_within(..frame_len, header_bytes);
                let (header, rest) = buf.split_at_mut(header_bytes);
                header[0] = 0x41;
                header[1..header_bytes - 1].fill(255);
                header[header_bytes - 1] = if qext_bytes % 254 == 0 {
                    254
                } else {
                    (qext_bytes % 254) as u8
                };
                let (frame, ext) = rest.split_at_mut(frame_len);
                enc.buf = frame;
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
                    qext_end = if qext_scale == 2 {
                        NB_QEXT_BANDS as i32
                    } else {
                        2
                    };
                    ext_enc.encode_bit_logp(i32::from(qext_end == NB_QEXT_BANDS as i32), 1);
                }
            } else {
                qext_bytes = 0;
            }
        }
        let mut fine_quant = [0i32; MAX_BANDS];
        let mut pulses = [0i32; MAX_BANDS];
        let mut fine_priority = [0i32; MAX_BANDS];
        bits = (((nb_compressed_bytes * 8) << BITRES) as u32)
            .wrapping_sub(enc.tell_frac())
            .wrapping_sub(1) as i32;
        let anti_collapse_rsv: i32 = if is_transient != 0 && lm >= 2 && bits >= (lm + 2) << BITRES {
            (1) << BITRES
        } else {
            0
        };
        bits -= anti_collapse_rsv;
        signal_bandwidth = end - 1;
        if self.analysis.valid != 0 {
            let min_bandwidth: i32 = if equiv_rate < 32000 * channels {
                13
            } else if equiv_rate < 48000 * channels {
                16
            } else if equiv_rate < 60000 * channels {
                18
            } else if equiv_rate < 80000 * channels {
                19
            } else {
                20
            };
            signal_bandwidth = if self.analysis.bandwidth > min_bandwidth {
                self.analysis.bandwidth
            } else {
                min_bandwidth
            };
        }
        if self.lfe != 0 {
            signal_bandwidth = 1;
        }
        let coded_bands: i32 = compute_allocation(
            mode,
            start,
            end,
            &offsets,
            &cap,
            alloc_trim,
            &mut self.intensity,
            &mut dual_stereo,
            bits,
            &mut balance,
            &mut pulses,
            &mut fine_quant,
            &mut fine_priority,
            channels,
            lm,
            enc,
            1,
            self.last_coded_bands,
            signal_bandwidth,
        );
        if self.last_coded_bands != 0 {
            self.last_coded_bands = if (self.last_coded_bands + 1)
                < (if self.last_coded_bands - 1 > coded_bands {
                    self.last_coded_bands - 1
                } else {
                    coded_bands
                }) {
                self.last_coded_bands + 1
            } else if self.last_coded_bands - 1 > coded_bands {
                self.last_coded_bands - 1
            } else {
                coded_bands
            };
        } else {
            self.last_coded_bands = coded_bands;
        }
        quant_fine_energy(
            mode,
            start,
            end,
            &mut self.old_band_e[..(channels * nb_ebands) as usize],
            &mut error,
            None,
            &fine_quant,
            enc,
            channels,
        );
        // QEXT: Compute band energies after first-pass fine energy
        #[cfg(feature = "qext")]
        {
            if let Some(ref qm) = qext_mode {
                // Compute band energies at higher frequency resolution
                compute_band_energies(
                    qm,
                    freq,
                    &mut qext_band_e,
                    qext_end,
                    channels,
                    lm,
                    self.arch,
                );
                normalise_bands(qm, freq, x, &qext_band_e, qext_end, channels, m_stride);
                amp2_log2(
                    qm,
                    qext_end,
                    qext_end,
                    &qext_band_e,
                    &mut qext_band_log_e,
                    channels,
                );

                // Encode stereo params for QEXT bands
                if channels == 2 {
                    qext_intensity = qext_end;
                    qext_dual_stereo = dual_stereo;
                    ext_enc.encode_uint(qext_intensity as u32, (qext_end + 1) as u32);
                    if qext_intensity != 0 {
                        ext_enc.encode_bit_logp(qext_dual_stereo, 1);
                    }
                }

                // Coarse quantization of QEXT band energies
                let mut qext_delayed_intra: f32 = 0.0;
                quant_coarse_energy(
                    qm,
                    0,
                    qext_end,
                    qext_end,
                    &qext_band_log_e,
                    &mut self.qext_old_band_e,
                    (qext_bytes * 8) as u32,
                    &mut qext_error,
                    &mut ext_enc,
                    channels,
                    lm,
                    qext_bytes,
                    self.force_intra,
                    &mut qext_delayed_intra,
                    i32::from(self.complexity >= 4),
                    self.loss_rate,
                    self.lfe,
                );
            }
        }

        // QEXT: Compute extra allocation and second-pass fine energy
        self.energy_error[..(nb_ebands * coded_channels) as usize].fill(0.0);
        #[cfg(feature = "qext")]
        let mut extra_pulses = [0i32; MAX_BANDS + NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let mut extra_quant = [0i32; MAX_BANDS + NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let mut error_bak = [0.0f32; 2 * MAX_BANDS];
        #[cfg(feature = "qext")]
        {
            // Upstream subtracts the main coder's position, as the decoder does.
            let qext_bits = ((qext_bytes * 8) << BITRES) - enc.tell_frac() as i32 - 1;
            compute_extra_allocation(
                mode,
                qext_mode.as_ref(),
                start,
                end,
                qext_end,
                Some(&band_log_e),
                if qext_mode.is_some() {
                    Some(&qext_band_log_e)
                } else {
                    None
                },
                qext_bits,
                &mut extra_pulses,
                &mut extra_quant,
                channels,
                lm,
                &mut ext_enc,
                tone_freq,
                toneishness,
            );
            error_bak[..(channels * nb_ebands) as usize]
                .copy_from_slice(&error[..(channels * nb_ebands) as usize]);
            if qext_bytes > 0 {
                quant_fine_energy(
                    mode,
                    start,
                    end,
                    &mut self.old_band_e[..(channels * nb_ebands) as usize],
                    &mut error,
                    Some(&fine_quant),
                    &extra_quant[..nb_ebands as usize],
                    &mut ext_enc,
                    channels,
                );
            }
        }

        // Residual quantisation
        let mut collapse_masks = [0u8; 2 * MAX_BANDS];

        #[cfg(feature = "qext")]
        let ext_total_bits = if qext_bytes > 0 {
            qext_bytes * (8 << BITRES)
        } else {
            0
        };

        let stereo_coding = if dual_stereo != 0 {
            StereoCoding::Dual
        } else {
            StereoCoding::Joint
        };
        let phase_inversion = if self.disable_inv != 0 {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        };
        // A frame without short blocks is one long block.
        let blocks = short_blocks.max(1) as usize;
        if channels == 2 {
            let (x_part, y_part) = x.split_at_mut(n_i32 as usize);
            quant_all_bands(
                Direction::Encode,
                mode,
                start as usize,
                end as usize,
                x_part,
                Some(y_part),
                &mut collapse_masks,
                &band_e,
                &mut pulses,
                blocks,
                self.spread_decision,
                stereo_coding,
                self.intensity as usize,
                &mut tf_res,
                nb_compressed_bytes * ((8) << BITRES) - anti_collapse_rsv,
                balance,
                enc,
                lm,
                coded_bands as usize,
                &mut self.rng,
                self.complexity,
                self.arch,
                phase_inversion,
                band_scratch,
                #[cfg(feature = "qext")]
                &mut ext_enc,
                #[cfg(feature = "qext")]
                &extra_pulses,
                #[cfg(feature = "qext")]
                ext_total_bits,
                #[cfg(feature = "qext")]
                &cap,
            );
        } else {
            quant_all_bands(
                Direction::Encode,
                mode,
                start as usize,
                end as usize,
                x,
                None,
                &mut collapse_masks,
                &band_e,
                &mut pulses,
                blocks,
                self.spread_decision,
                stereo_coding,
                self.intensity as usize,
                &mut tf_res,
                nb_compressed_bytes * ((8) << BITRES) - anti_collapse_rsv,
                balance,
                enc,
                lm,
                coded_bands as usize,
                &mut self.rng,
                self.complexity,
                self.arch,
                phase_inversion,
                band_scratch,
                #[cfg(feature = "qext")]
                &mut ext_enc,
                #[cfg(feature = "qext")]
                &extra_pulses,
                #[cfg(feature = "qext")]
                ext_total_bits,
                #[cfg(feature = "qext")]
                &cap,
            );
        }

        // QEXT: Second quant_all_bands for QEXT residual bands
        #[cfg(feature = "qext")]
        {
            if let Some(ref qm) = qext_mode {
                let mut qext_collapse_masks = [0u8; 2 * NB_QEXT_BANDS];
                let zeros = [0i32; MAX_BANDS];

                // Compute ext_balance
                let mut ext_balance = qext_bytes * (8 << BITRES) - ext_enc.tell_frac() as i32;
                for j in 0..qext_end {
                    ext_balance -= extra_pulses[nb_ebands as usize + j as usize]
                        + channels * (extra_quant[nb_ebands as usize + 1] << BITRES);
                }

                // Fine energy for QEXT bands
                quant_fine_energy(
                    qm,
                    0,
                    qext_end,
                    &mut self.qext_old_band_e[..(channels * NB_QEXT_BANDS as i32) as usize],
                    &mut qext_error,
                    None,
                    &extra_quant[nb_ebands as usize..],
                    &mut ext_enc,
                    channels,
                );

                // Dummy encoder for the nested ext_enc arg of quant_all_bands
                let mut dummy_buf = [0u8; 4];
                let mut dummy_enc = RangeCoder {
                    buf: &mut dummy_buf,
                    storage: 4,
                    end_offs: 0,
                    end_window: 0,
                    nend_bits: 0,
                    nbits_total: 32,
                    offs: 0,
                    rng: 0x80000000,
                    val: 0,
                    ext: 0,
                    rem: 0,
                    error: 0,
                };

                let qext_stereo_coding = if qext_dual_stereo != 0 {
                    StereoCoding::Dual
                } else {
                    StereoCoding::Joint
                };
                if channels == 2 {
                    let (x_part, y_part) = x.split_at_mut(n_i32 as usize);
                    quant_all_bands(
                        Direction::Encode,
                        qm,
                        0,
                        qext_end as usize,
                        x_part,
                        Some(y_part),
                        &mut qext_collapse_masks,
                        &qext_band_e,
                        &mut extra_pulses[nb_ebands as usize..],
                        blocks,
                        self.spread_decision,
                        qext_stereo_coding,
                        qext_intensity as usize,
                        &mut zeros.clone(),
                        qext_bytes * (8 << BITRES),
                        ext_balance,
                        &mut ext_enc,
                        lm,
                        qext_end as usize,
                        &mut self.rng,
                        self.complexity,
                        self.arch,
                        phase_inversion,
                        band_scratch,
                        &mut dummy_enc,
                        &zeros,
                        0,
                        &[],
                    );
                } else {
                    quant_all_bands(
                        Direction::Encode,
                        qm,
                        0,
                        qext_end as usize,
                        x,
                        None,
                        &mut qext_collapse_masks,
                        &qext_band_e,
                        &mut extra_pulses[nb_ebands as usize..],
                        blocks,
                        self.spread_decision,
                        qext_stereo_coding,
                        qext_intensity as usize,
                        &mut zeros.clone(),
                        qext_bytes * (8 << BITRES),
                        ext_balance,
                        &mut ext_enc,
                        lm,
                        qext_end as usize,
                        &mut self.rng,
                        self.complexity,
                        self.arch,
                        phase_inversion,
                        band_scratch,
                        &mut dummy_enc,
                        &zeros,
                        0,
                        &[],
                    );
                }
            }
        }

        self.scratch = scratch;

        if anti_collapse_rsv > 0 {
            anti_collapse_on = i32::from(self.consec_transient < 2);
            enc.encode_bits(anti_collapse_on as u32, 1);
        }

        // Energy finalisation: skip when QEXT is active (use error_bak instead)
        #[cfg(feature = "qext")]
        {
            if qext_bytes == 0 {
                quant_energy_finalise(
                    mode,
                    start,
                    end,
                    &mut self.old_band_e[..(channels * nb_ebands) as usize],
                    &mut error,
                    &fine_quant,
                    &fine_priority,
                    nb_compressed_bytes * 8 - enc.tell(),
                    enc,
                    channels,
                );
            }
        }
        #[cfg(not(feature = "qext"))]
        {
            quant_energy_finalise(
                mode,
                start,
                end,
                &mut self.old_band_e[..(channels * nb_ebands) as usize],
                &mut error,
                &fine_quant,
                &fine_priority,
                nb_compressed_bytes * 8 - enc.tell(),
                enc,
                channels,
            );
        }

        c = 0;
        loop {
            i = start;
            while i < end {
                let idx = (i + c * nb_ebands) as usize;
                self.energy_error[idx] = error[idx].clamp(-0.5f32, 0.5f32);
                i += 1;
            }
            c += 1;
            if c >= channels {
                break;
            }
        }

        // QEXT: When qext_bytes > 0, run finalise with error_bak (original error before QEXT fine energy)
        #[cfg(feature = "qext")]
        {
            if qext_bytes > 0 {
                // Pass NULL for old_band_e (don't update), use error_bak
                quant_energy_finalise(
                    mode,
                    start,
                    end,
                    &mut [0.0f32; 42][..(channels * nb_ebands) as usize], // dummy, won't be used meaningfully
                    &mut error_bak,
                    &fine_quant,
                    &fine_priority,
                    nb_compressed_bytes * 8 - enc.tell(),
                    enc,
                    channels,
                );
            }
        }
        if silence != 0 {
            i = 0;
            while i < channels * nb_ebands {
                self.old_band_e[i as usize] = -28.0f32;
                i += 1;
            }
        }
        self.prefilter_period = pitch_index;
        self.prefilter_gain = gain1;
        self.prefilter_tapset = prefilter_tapset;
        if coded_channels == 2 && channels == 1 {
            let nb = nb_ebands as usize;
            self.old_band_e.copy_within(..nb, nb);
        }
        if is_transient == 0 {
            let len = (coded_channels * nb_ebands) as usize;
            self.old_log_e2[..len].copy_from_slice(&self.old_log_e[..len]);
            self.old_log_e[..len].copy_from_slice(&self.old_band_e[..len]);
        } else {
            i = 0;
            while i < coded_channels * nb_ebands {
                let idx = i as usize;
                self.old_log_e[idx] = if self.old_log_e[idx] < self.old_band_e[idx] {
                    self.old_log_e[idx]
                } else {
                    self.old_band_e[idx]
                };
                i += 1;
            }
        }
        c = 0;
        loop {
            i = 0;
            while i < start {
                let idx = (c * nb_ebands + i) as usize;
                self.old_band_e[idx] = 0 as f32;
                self.old_log_e2[idx] = -28.0f32;
                self.old_log_e[idx] = -28.0f32;
                i += 1;
            }
            i = end;
            while i < nb_ebands {
                let idx = (c * nb_ebands + i) as usize;
                self.old_band_e[idx] = 0 as f32;
                self.old_log_e2[idx] = -28.0f32;
                self.old_log_e[idx] = -28.0f32;
                i += 1;
            }
            c += 1;
            if c >= coded_channels {
                break;
            }
        }
        if is_transient != 0 || transient_got_disabled != 0 {
            self.consec_transient += 1;
        } else {
            self.consec_transient = 0;
        }
        self.rng = enc.rng;
        enc.finish();
        // QEXT: finalize the payload, count it in the packet and fold its range into the state.
        #[cfg(feature = "qext")]
        {
            ext_enc.finish();
            if qext_bytes > 0 {
                nb_compressed_bytes += qext_padding_len_bytes + 2 + qext_bytes;
                self.rng ^= ext_enc.rng;
            }
            if ext_enc.error() != 0 {
                return Error::InternalError as i32;
            }
        }
        if wrote_custom_header {
            nb_compressed_bytes += 1;
        }
        if enc.error() != 0 {
            Error::InternalError as i32
        } else {
            nb_compressed_bytes
        }
    }
}

/// Returns the samples of the longest frame in `mode`.
fn max_frame_len(mode: &CustomMode) -> usize {
    (mode.short_mdct_size as usize) << mode.max_lm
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
    input + prefilter.max(spectrum + BAND_ENCODE_SCRATCH_LEN)
}

/// Upstream C: celt/celt.h:toOpus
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

/// Upstream C: celt/celt_encoder.c:compute_mdcts
fn compute_mdcts(
    mode: &CustomMode,
    short_blocks: i32,
    in_0: &mut [f32],
    out: &mut [f32],
    channels: i32,
    coded_channels: i32,
    lm: i32,
    upsample: i32,
) {
    let overlap: i32 = mode.overlap as i32;
    let n_i32: i32;
    let blocks: i32;
    let shift: i32;
    let mut i: i32;
    let mut b: i32;
    let mut c: i32;
    if short_blocks != 0 {
        blocks = short_blocks;
        n_i32 = mode.short_mdct_size;
        shift = mode.max_lm;
    } else {
        blocks = 1;
        n_i32 = mode.short_mdct_size << lm;
        shift = mode.max_lm - lm;
    }
    c = 0;
    loop {
        b = 0;
        while b < blocks {
            /* Interleaving the sub-frames while doing the MDCTs */
            let in_base = (c * (blocks * n_i32 + overlap) + b * n_i32) as usize;
            let in_len = (n_i32 + overlap) as usize;
            let out_base = (b + c * n_i32 * blocks) as usize;
            let out_len = (n_i32 * blocks) as usize;

            mode.mdct.forward(
                &in_0[in_base..in_base + in_len],
                &mut out[out_base..out_base + out_len],
                mode.window,
                overlap as usize,
                shift as usize,
                blocks as usize,
            );
            b += 1;
        }
        c += 1;
        if c >= coded_channels {
            break;
        }
    }
    if coded_channels == 2 && channels == 1 {
        i = 0;
        while i < blocks * n_i32 {
            out[i as usize] =
                0.5f32 * out[i as usize] + 0.5f32 * out[(blocks * n_i32 + i) as usize];
            i += 1;
        }
    }
    if upsample != 1 {
        c = 0;
        loop {
            let bound: i32 = blocks * n_i32 / upsample;
            i = 0;
            while i < bound {
                out[(c * blocks * n_i32 + i) as usize] *= upsample as f32;
                i += 1;
            }
            let base = (c * blocks * n_i32 + bound) as usize;
            let len = (blocks * n_i32 - bound) as usize;
            out[base..base + len].fill(0.0);
            c += 1;
            if c >= channels {
                break;
            }
        }
    }
}

/// Upstream C: celt/celt_encoder.c:celt_preemphasis
pub(crate) fn preemphasis(
    pcmp: &[f32],
    inp: &mut [f32],
    n_i32: i32,
    coded_channels: i32,
    upsample: i32,
    coef: &[f32],
    mem: &mut f32,
    clip: i32,
) {
    let mut i: i32;

    let mut m: f32;

    let coef0: f32 = coef[0];
    m = *mem;
    if coef[1] == 0 as f32 && upsample == 1 && clip == 0 {
        let inp = &mut inp[..n_i32 as usize];
        let mut filter = |out: &mut f32, pcm: f32| {
            let x = pcm * SIG_SCALE;
            *out = x - m;
            m = coef0 * x;
        };
        if coded_channels == 2 {
            // The second channel's slice starts one sample in, so its last frame is a lone sample.
            let (frames, last) = pcmp.as_chunks::<2>();
            for (out, &[pcm, _]) in inp.iter_mut().zip(frames) {
                filter(out, pcm);
            }
            for (out, &pcm) in inp.iter_mut().skip(frames.len()).zip(last) {
                filter(out, pcm);
            }
        } else {
            for (out, &pcm) in inp.iter_mut().zip(pcmp) {
                filter(out, pcm);
            }
        }
        *mem = m;
        return;
    }
    let n_upsampled: i32 = n_i32 / upsample;
    if upsample != 1 {
        inp[..n_i32 as usize].fill(0.0);
    }
    i = 0;
    while i < n_upsampled {
        inp[(i * upsample) as usize] = pcmp[(coded_channels * i) as usize] * SIG_SCALE;
        i += 1;
    }
    if clip != 0 {
        i = 0;
        while i < n_upsampled {
            inp[(i * upsample) as usize] = if -65536.0f32
                > (if 65536.0f32 < inp[(i * upsample) as usize] {
                    65536.0f32
                } else {
                    inp[(i * upsample) as usize]
                }) {
                -65536.0f32
            } else if 65536.0f32 < inp[(i * upsample) as usize] {
                65536.0f32
            } else {
                inp[(i * upsample) as usize]
            };
            i += 1;
        }
    }
    if coef[1] != 0.0 {
        // Only the 96 kHz mode has a non-zero coef[1], and it uses an IIR pre-emphasis.
        let coef1 = coef[1];
        let coef2 = coef[2];
        for x in &mut inp[..n_i32 as usize] {
            let tmp = coef2 * *x;
            *x = tmp + m;
            m = coef1 * *x - coef0 * tmp;
        }
    } else {
        i = 0;
        while i < n_i32 {
            let x_0: f32 = inp[i as usize];
            inp[i as usize] = x_0 - m;
            m = coef0 * x_0;
            i += 1;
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
        let needed_96k =
            (COMBFILTER_MAXPERIOD as i32 * enc_96k.qext_scale) as usize * enc_96k.channels as usize;
        assert!(enc_96k.prefilter_mem.len() >= needed_96k);

        let enc_48k = Encoder::new(48000, 2, Arch::Scalar).unwrap();
        let needed_48k =
            (COMBFILTER_MAXPERIOD as i32 * enc_48k.qext_scale) as usize * enc_48k.channels as usize;
        assert!(enc_48k.prefilter_mem.len() >= needed_48k);
    }

    #[test]
    fn encoder_new_invalid_sampling_rate_returns_bad_arg() {
        assert!(matches!(
            Encoder::new(12345, 2, Arch::Scalar),
            Err(code) if code == Error::BadArg as i32
        ));
    }

    #[test]
    fn encoder_new_invalid_channels_returns_bad_arg() {
        assert!(matches!(
            Encoder::new(48000, 3, Arch::Scalar),
            Err(code) if code == Error::BadArg as i32
        ));
    }
}
