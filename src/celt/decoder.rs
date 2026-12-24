//! CELT decoder.
//!
//! Upstream C: `celt/celt_decoder.c`

#[cfg(feature = "qext")]
use crate::celt::allocation::compute_extra_allocation;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::NB_QEXT_BANDS;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_EXTENSION_ID;
#[cfg(feature = "deep-plc")]
use crate::celt::plc::PLC_UPDATE_SAMPLES;
#[cfg(feature = "deep-plc")]
use crate::dnn::plc::PlcState;
use crate::{
    arch::{Arch, select_arch},
    celt::{
        allocation::{TRIM_ICDF, compute_allocation, init_caps},
        band_quantizer::{BAND_SCRATCH_LEN, StereoCoding, quant_all_bands},
        bands::{SPREAD_ICDF, Spread, anti_collapse, denormalise_bands},
        comb_filter::{CombTaps, TAPSET_ICDF, Tapset, comb_filter_inplace},
        energy_quantizer::{
            EnergyPrediction, unquant_coarse_energy, unquant_energy_finalise, unquant_fine_energy,
        },
        float_cast::SIG_SCALE,
        lpc::LPC_ORDER,
        math::VERY_SMALL,
        mode::{CustomMode, MAX_PERIOD, resampling_factor},
        pitch,
        plc::{PLC_PITCH_LAG_MAX, PLC_PITCH_LAG_MIN},
        range_coder::{BITRES, Direction, RangeCoder},
        time_frequency::{BlockSize, tf_decode},
    },
    enums::PhaseInversion,
    error::Error,
};

/// Upstream C: celt/celt_decoder.c:DECODE_BUFFER_SIZE
pub(crate) const DECODE_BUFFER_SIZE: usize = 2048;

/// Scratch values the concealment's excitation filters need. The windowed autocorrelation and the
/// IIR filter use it too, the filter for up to N + overlap + LPC_ORDER values.
#[cfg(not(feature = "qext"))]
pub(crate) const PLC_FILTER_SCRATCH_SIZE: usize = 2048 + LPC_ORDER;

#[cfg(feature = "qext")]
pub(crate) const PLC_FILTER_SCRATCH_SIZE: usize = 1920 + 240 + LPC_ORDER;

/// The concealment's filters and its pitch search take turns with one buffer.
const PLC_SCRATCH_SIZE: usize = if pitch::PITCH_SEARCH_SCRATCH_SIZE > PLC_FILTER_SCRATCH_SIZE {
    pitch::PITCH_SEARCH_SCRATCH_SIZE
} else {
    PLC_FILTER_SCRATCH_SIZE
};

/// Upstream C: celt/celt.h:fromOpusTable
const FROM_OPUS_TABLE: [u8; 16] = [
    0x80, 0x88, 0x90, 0x98, 0x40, 0x48, 0x50, 0x58, 0x20, 0x28, 0x30, 0x38, 0x00, 0x08, 0x10, 0x18,
];

/// Source of the audio in a decoded frame.
///
/// Upstream C: celt/celt_decoder.c:FRAME_NONE
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum FrameType {
    /// No frame since the last reset.
    None,
    /// A packet.
    Normal,
    /// Concealment with noise.
    PlcNoise,
    /// Concealment with the last pitch period.
    PlcPeriodic,
    /// Concealment with the neural vocoder.
    #[cfg(feature = "deep-plc")]
    PlcNeural,
    /// Deep redundancy from a later packet.
    #[cfg(feature = "dred")]
    Dred,
}

#[cfg(feature = "deep-plc")]
impl FrameType {
    /// Returns whether the neural vocoder produced the frame.
    #[must_use]
    pub(crate) fn is_neural(self) -> bool {
        match self {
            Self::PlcNeural => true,
            #[cfg(feature = "dred")]
            Self::Dred => true,
            _ => false,
        }
    }
}

/// How a frame gets into the output.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum OutputMode {
    /// It replaces the samples there.
    Overwrite,
    /// It is added to the samples there.
    Add,
}

/// Content of a frame's spectrum.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum FrameContent {
    /// The normalized bands and their energies.
    Bands,
    Silence,
}

/// Upstream C: celt/celt_decoder.c:OpusCustomDecoder
#[derive(Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct Decoder {
    // TODO: a lot of the stuff from the mode should become constants
    // we only have one "opus custom mode" after all
    pub(crate) mode: &'static CustomMode,
    pub(crate) overlap: usize,
    pub(crate) channels: usize,
    pub(crate) stream_channels: usize,
    pub(crate) downsample: i32,
    pub(crate) start: i32,
    pub(crate) end: i32,
    pub(crate) signalling: bool,
    pub(crate) disable_inv: bool,
    pub(crate) complexity: i32,
    pub(crate) arch: Arch,
    pub(crate) rng: u32,
    pub(crate) error: bool,
    pub(crate) last_pitch_index: i32,
    pub(crate) loss_duration: i32,
    pub(crate) plc_duration: i32,
    pub(crate) last_frame_type: FrameType,
    pub(crate) skip_plc: bool,
    pub(crate) postfilter_period: i32,
    pub(crate) postfilter_period_old: i32,
    pub(crate) postfilter_gain: f32,
    pub(crate) postfilter_gain_old: f32,
    pub(crate) postfilter_tapset: Tapset,
    pub(crate) postfilter_tapset_old: Tapset,
    pub(crate) prefilter_and_fold: bool,
    #[debug(skip)]
    pub(crate) preemph_mem_d: [f32; 2],
    /// 16 kHz neural PLC output not yet resampled.
    #[cfg(feature = "deep-plc")]
    #[debug(skip)]
    pub(crate) plc_pcm: [i16; PLC_UPDATE_SAMPLES],
    #[cfg(feature = "deep-plc")]
    pub(crate) plc_fill: usize,
    #[cfg(feature = "deep-plc")]
    #[debug(skip)]
    pub(crate) plc_preemphasis_mem: f32,

    #[debug(skip)]
    pub(crate) decode_mem: Vec<f32>, /* Size = channels*(QEXT_SCALE(DECODE_BUFFER_SIZE)+mode->overlap) */
    #[debug(skip)]
    pub(crate) lpc: [f32; 2 * LPC_ORDER], /* Size = channels*LPC_ORDER */
    #[debug(skip)]
    pub(crate) old_ebands: [f32; 2 * 21], /* Size = 2*mode->nb_ebands */
    #[debug(skip)]
    pub(crate) old_log_e: [f32; 2 * 21], /* Size = 2*mode->nb_ebands */
    #[debug(skip)]
    pub(crate) old_log_e2: [f32; 2 * 21], /* Size = 2*mode->nb_ebands */
    #[debug(skip)]
    pub(crate) background_log_e: [f32; 2 * 21], /* Size = 2*mode->nb_ebands */
    /// Scratch for a frame's spectrum and the decoding of its bands, for the concealment's pitch
    /// search and excitation filters, or for deemphasis. Every user writes the values it reads.
    #[debug(skip)]
    pub(crate) scratch: Vec<f32>,
    /// QEXT: scaling factor (1 for 48 kHz, 2 for 96 kHz)
    #[cfg(feature = "qext")]
    pub(crate) qext_scale: i32,
    /// QEXT: old band energies for extension bands
    #[cfg(feature = "qext")]
    #[debug(skip)]
    pub(crate) qext_old_band_e: [f32; 2 * NB_QEXT_BANDS],
}

impl Decoder {
    /// Initialize a CELT decoder in the standard Opus configuration and derive the
    /// output downsampling factor from the caller sample rate.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for more than two channels, and for a rate CELT cannot resample.
    ///
    /// Upstream C: celt/celt_decoder.c:celt_decoder_init
    pub(crate) fn new(sampling_rate: i32, channels: usize) -> Result<Self, Error> {
        #[cfg(feature = "qext")]
        let (mode, downsample) = if sampling_rate == 96000 {
            (CustomMode::find(96000, 1920)?, 1)
        } else {
            (
                CustomMode::find(48000, 960)?,
                resampling_factor(sampling_rate),
            )
        };
        #[cfg(not(feature = "qext"))]
        let (mode, downsample) = (
            CustomMode::find(48000, 960)?,
            resampling_factor(sampling_rate),
        );
        let mut st = Self::with_mode(mode, channels)?;
        st.downsample = downsample;
        if st.downsample == 0 {
            return Err(Error::BadArg);
        }

        Ok(st)
    }

    /// Initialize a CELT decoder for a specific custom mode.
    ///
    /// Mirrors the upstream flow:
    /// 1. Validate channel count.
    /// 2. Fill static configuration from `mode`.
    /// 3. Reset dynamic decode state.
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decoder_init
    #[inline]
    fn with_mode(mode: &'static CustomMode, channels: usize) -> Result<Self, Error> {
        if channels > 2 {
            return Err(Error::BadArg);
        }
        #[cfg(feature = "qext")]
        let qext_scale = mode.qext_scale();
        #[cfg(not(feature = "qext"))]
        let qext_scale = 1;

        let mut st = Self {
            mode,
            overlap: mode.overlap,
            channels,
            stream_channels: channels,
            downsample: 1,
            start: 0,
            end: mode.eff_ebands,
            signalling: true,
            disable_inv: channels == 1,
            complexity: 0,
            arch: select_arch(),

            rng: 0,
            error: false,
            last_pitch_index: 0,
            loss_duration: 0,
            plc_duration: 0,
            last_frame_type: FrameType::None,
            skip_plc: false,
            postfilter_period: 0,
            postfilter_period_old: 0,
            postfilter_gain: 0.0,
            postfilter_gain_old: 0.0,
            postfilter_tapset: Tapset::Wide,
            postfilter_tapset_old: Tapset::Wide,
            prefilter_and_fold: false,
            preemph_mem_d: [0.0; 2],
            #[cfg(feature = "deep-plc")]
            plc_pcm: [0; PLC_UPDATE_SAMPLES],
            #[cfg(feature = "deep-plc")]
            plc_fill: 0,
            #[cfg(feature = "deep-plc")]
            plc_preemphasis_mem: 0.0,

            decode_mem: vec![
                0.0;
                channels * (qext_scale as usize * DECODE_BUFFER_SIZE + mode.overlap)
            ],
            lpc: [0.0; 2 * LPC_ORDER],
            old_ebands: [0.0; 2 * 21],
            old_log_e: [0.0; 2 * 21],
            old_log_e2: [0.0; 2 * 21],
            background_log_e: [0.0; 2 * 21],
            scratch: vec![0.0; PLC_SCRATCH_SIZE.max(spectrum_len(mode) + BAND_SCRATCH_LEN)],
            #[cfg(feature = "qext")]
            qext_scale,
            #[cfg(feature = "qext")]
            qext_old_band_e: [0.0; 2 * NB_QEXT_BANDS],
        };

        st.reset();

        Ok(st)
    }

    #[inline]
    #[must_use]
    pub(crate) fn qext_scale(&self) -> i32 {
        #[cfg(feature = "qext")]
        {
            self.qext_scale
        }
        #[cfg(not(feature = "qext"))]
        {
            let _ = self;
            1
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn buffer_size(&self) -> usize {
        DECODE_BUFFER_SIZE * self.qext_scale() as usize
    }

    #[inline]
    #[must_use]
    pub(crate) fn max_period(&self) -> i32 {
        MAX_PERIOD * self.qext_scale()
    }

    /// Make basic checks on the CELT state to ensure we don't end up writing all
    /// over memory.
    ///
    /// Upstream C: celt/celt_decoder.c:validate_celt_decoder
    fn validate(&self) {
        #[cfg(feature = "qext")]
        debug_assert!(self.mode.fs == 48000 || self.mode.fs == 96000);
        #[cfg(not(feature = "qext"))]
        debug_assert_eq!(self.mode.fs, 48000);
        debug_assert_eq!(self.overlap, self.mode.overlap);
        debug_assert!(self.channels == 1 || self.channels == 2);
        debug_assert!(self.stream_channels == 1 || self.stream_channels == 2);
        debug_assert!(self.downsample > 0);
        debug_assert!(self.start == 0 || self.start == 17);
        debug_assert!(self.start < self.end);
        debug_assert!(self.end <= self.mode.eff_ebands);
        // arch is now an enum — no range check needed
        debug_assert!(self.last_pitch_index <= PLC_PITCH_LAG_MAX * self.qext_scale());
        debug_assert!(
            self.last_pitch_index >= PLC_PITCH_LAG_MIN * self.qext_scale()
                || self.last_pitch_index == 0
        );
        let max_period = self.max_period();
        debug_assert!(self.postfilter_period < max_period);
        debug_assert!(self.postfilter_period >= 15 || self.postfilter_period == 0);
        debug_assert!(self.postfilter_period_old < max_period);
        debug_assert!(self.postfilter_period_old >= 15 || self.postfilter_period_old == 0);
    }

    /// Returns the postfilter settings of the last two frames, the older one first.
    #[must_use]
    pub(crate) fn postfilter_taps(&self) -> [CombTaps; 2] {
        [
            CombTaps {
                period: self.postfilter_period_old as usize,
                gain: self.postfilter_gain_old,
                tapset: self.postfilter_tapset_old,
            },
            CombTaps {
                period: self.postfilter_period as usize,
                gain: self.postfilter_gain,
                tapset: self.postfilter_tapset,
            },
        ]
    }

    /// Reset the decoder state to initial defaults.
    ///
    /// Zeros all transient state fields (rng, error, postfilter, decode memory,
    /// LPC, band energies, etc.) while preserving configuration fields (mode,
    /// channels, overlap, downsample, start, end, signalling, disable_inv, arch).
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decoder_ctl (OPUS_RESET_STATE path)
    pub(crate) fn reset(&mut self) {
        self.rng = 0;
        self.error = false;
        self.last_pitch_index = 0;
        self.loss_duration = 0;
        self.plc_duration = 0;
        self.last_frame_type = FrameType::None;
        self.skip_plc = true;
        self.postfilter_period = 0;
        self.postfilter_period_old = 0;
        self.postfilter_gain = 0.0;
        self.postfilter_gain_old = 0.0;
        self.postfilter_tapset = Tapset::Wide;
        self.postfilter_tapset_old = Tapset::Wide;
        self.prefilter_and_fold = false;
        self.preemph_mem_d = [0.0; 2];
        #[cfg(feature = "deep-plc")]
        {
            self.plc_pcm.fill(0);
            self.plc_fill = 0;
            self.plc_preemphasis_mem = 0.0;
        }
        self.decode_mem.fill(0.0);
        self.lpc.fill(0.0);
        self.old_ebands.fill(0.0);
        self.old_log_e.fill(-28.0);
        self.old_log_e2.fill(-28.0);
        self.background_log_e.fill(0.0);
        #[cfg(feature = "qext")]
        self.qext_old_band_e.fill(0.0);
    }

    /// Decodes a frame, or conceals a lost one without `data`, and returns the samples per channel.
    ///
    /// The frame comes from `dec`, or from `data` without a coder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for an unsupported frame size or packet length,
    /// [`Error::InvalidPacket`] and [`Error::BufferTooSmall`] for the header of a custom packet,
    /// and [`Error::InternalError`] if the frame needs more bits than the packet has.
    ///
    /// Upstream C: celt/celt_decoder.c:celt_decode_with_ec / celt_decode_with_ec_dred
    pub(crate) fn decode(
        &mut self,
        data: Option<&[u8]>,
        pcm: &mut [f32],
        mut frame_size: i32,
        dec: Option<&mut RangeCoder<'_>>,
        output_mode: OutputMode,
        #[cfg(feature = "deep-plc")] lpcnet: Option<&mut PlcState>,
        #[cfg(feature = "qext")] qext_payload: Option<&[u8]>,
    ) -> Result<usize, Error> {
        #[cfg(feature = "qext")]
        let mut qext_payload: Option<&[u8]> = qext_payload;
        let coded_channels: i32 = self.channels as i32;
        let mut channels: i32 = self.stream_channels as i32;
        let mut len: i32 = data.map_or(0, |d| d.len() as i32);
        self.validate();
        let mode = self.mode;
        let nb_ebands = mode.nb_ebands as i32;
        let overlap = mode.overlap as i32;
        let ebands = &mode.ebands;
        let start = self.start;
        let mut end = self.end;
        let decode_buffer_size = self.buffer_size();
        frame_size *= self.downsample;
        let chan_stride = decode_buffer_size + overlap as usize;
        let mut packet_data = data;

        let mut lm: i32 = 0;
        if self.signalling {
            if let Some(d) = packet_data {
                let mut cursor = 0usize;
                let mut data0 = d[cursor];
                if mode.has_opus_header() {
                    let Some(v) = from_opus_header_byte(data0) else {
                        return Err(Error::InvalidPacket);
                    };
                    data0 = v;
                }
                end = 1.max(mode.eff_ebands - 2 * (i32::from(data0) >> 5));
                self.end = end;
                lm = (i32::from(data0) >> 3) & 0x3;
                channels = 1 + ((i32::from(data0) >> 2) & 0x1);
                if (d[0] & 0x03) == 0x03 {
                    cursor += 1;
                    len -= 1;
                    if len <= 0 {
                        return Err(Error::InvalidPacket);
                    }
                    if d[cursor] & 0x40 != 0 {
                        cursor += 1;
                        len -= 1;
                        let mut p: i32;
                        let mut padding = 0i32;
                        loop {
                            if len <= 0 || cursor >= d.len() {
                                return Err(Error::InvalidPacket);
                            }
                            p = i32::from(d[cursor]);
                            cursor += 1;
                            len -= 1;
                            let tmp = if p == 255 { 254 } else { p };
                            len -= tmp;
                            padding += tmp;
                            if p != 255 {
                                break;
                            }
                        }
                        padding -= 1;
                        if len <= 0 || padding < 0 {
                            return Err(Error::InvalidPacket);
                        }
                        // The padding carries a QEXT payload after its extension ID byte.
                        #[cfg(feature = "qext")]
                        {
                            let id = cursor + len as usize;
                            qext_payload = match d.get(id) {
                                Some(&byte) if i32::from(byte) == QEXT_EXTENSION_ID << 1 => {
                                    d.get(id + 1..id + 1 + padding as usize)
                                }
                                _ => None,
                            };
                        }
                    }
                } else {
                    cursor += 1;
                    len -= 1;
                }
                if lm > mode.max_lm {
                    return Err(Error::InvalidPacket);
                }
                if frame_size < (mode.short_mdct_size << lm) {
                    return Err(Error::BufferTooSmall);
                }
                frame_size = mode.short_mdct_size << lm;
                if len < 0 || cursor + len as usize > d.len() {
                    return Err(Error::InvalidPacket);
                }
                packet_data = Some(&d[cursor..cursor + len as usize]);
            } else {
                while lm <= mode.max_lm {
                    if mode.short_mdct_size << lm == frame_size {
                        break;
                    }
                    lm += 1;
                }
                if lm > mode.max_lm {
                    return Err(Error::BadArg);
                }
            }
        } else {
            while lm <= mode.max_lm {
                if mode.short_mdct_size << lm == frame_size {
                    break;
                }
                lm += 1;
            }
            if lm > mode.max_lm {
                return Err(Error::BadArg);
            }
        }
        let m_stride: i32 = (1) << lm;
        if !(0..=1275).contains(&len) {
            return Err(Error::BadArg);
        }
        let n_i32: i32 = m_stride * mode.short_mdct_size;
        let n = n_i32 as usize;
        let out_syn_off = decode_buffer_size - n;
        let mut eff_end: i32 = end;
        if eff_end > mode.eff_ebands {
            eff_end = mode.eff_ebands;
        }
        let Some(data_slice) = packet_data.filter(|_| len > 1) else {
            self.decode_lost(
                n_i32,
                lm,
                #[cfg(feature = "deep-plc")]
                lpcnet,
            );
            {
                let pcm_len = (frame_size / self.downsample * coded_channels) as usize;
                deemphasis(
                    &self.decode_mem,
                    chan_stride,
                    out_syn_off,
                    &mut pcm[..pcm_len],
                    n_i32,
                    coded_channels,
                    self.downsample,
                    &mode.preemph,
                    &mut self.preemph_mem_d,
                    output_mode,
                    &mut self.scratch,
                );
            }
            return Ok((frame_size / self.downsample) as usize);
        };
        // Upstream clears `blend` here so the Opus layer knows concealment has ended.
        #[cfg(feature = "deep-plc")]
        if let Some(lpcnet) = lpcnet {
            lpcnet.blend = false;
        }
        if self.loss_duration == 0 {
            self.skip_plc = false;
        }
        // When the caller provides a dec, use it; otherwise create a local one.
        // These are separate scopes to avoid lifetime unification between the
        // caller-provided coder and the locally-owned one (self-referential borrow).
        if let Some(dec) = dec {
            return self.decode_body(
                pcm,
                frame_size,
                dec,
                output_mode,
                channels,
                coded_channels,
                len,
                n_i32,
                n,
                lm,
                m_stride,
                start,
                end,
                eff_end,
                nb_ebands,
                overlap,
                mode,
                ebands,
                out_syn_off,
                decode_buffer_size,
                chan_stride,
                #[cfg(feature = "qext")]
                qext_payload,
            );
        }
        // Copy data into a stack buffer so `RangeCoder::new_decoder` can take &mut [u8] without
        // a const-to-mut cast. Max 1275 bytes per validation above.
        let mut data_copy = [0u8; 1275];
        data_copy[..data_slice.len()].copy_from_slice(data_slice);
        let mut _dec = RangeCoder::new_decoder(&mut data_copy[..data_slice.len()]);
        self.decode_body(
            pcm,
            frame_size,
            &mut _dec,
            output_mode,
            channels,
            coded_channels,
            len,
            n_i32,
            n,
            lm,
            m_stride,
            start,
            end,
            eff_end,
            nb_ebands,
            overlap,
            mode,
            ebands,
            out_syn_off,
            decode_buffer_size,
            chan_stride,
            #[cfg(feature = "qext")]
            qext_payload,
        )
    }

    /// Core entropy decode path shared by packet and external-decoder entry points.
    ///
    /// Extracted from the main upstream decode routine.
    ///
    /// Upstream C: celt/celt_decoder.c:celt_decode_with_ec_dred
    #[inline]
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    fn decode_body(
        &mut self,
        pcm: &mut [f32],
        frame_size: i32,
        dec: &mut RangeCoder<'_>,
        output_mode: OutputMode,
        channels: i32,
        coded_channels: i32,
        len: i32,
        n_i32: i32,
        n: usize,
        lm: i32,
        m_stride: i32,
        start: i32,
        end: i32,
        eff_end: i32,
        nb_ebands: i32,
        overlap: i32,
        mode: &'static CustomMode,
        ebands: &[i16],
        out_syn_off: usize,
        decode_buffer_size: usize,
        chan_stride: usize,
        #[cfg(feature = "qext")] qext_payload: Option<&[u8]>,
    ) -> Result<usize, Error> {
        let mut c: i32;
        let mut i: i32;
        let mut bits: i32;

        let mut postfilter_pitch: i32;
        let mut postfilter_gain: f32;
        let mut total_bits: i32;
        let mut tell: i32;
        let mut dynalloc_logp: i32;
        let mut postfilter_tapset = Tapset::Wide;
        if channels == 1 {
            i = 0;
            let nb = nb_ebands as usize;
            while i < nb_ebands {
                self.old_ebands[i as usize] =
                    if self.old_ebands[i as usize] > self.old_ebands[nb + i as usize] {
                        self.old_ebands[i as usize]
                    } else {
                        self.old_ebands[nb + i as usize]
                    };
                i += 1;
            }
        }
        total_bits = len * 8;
        tell = dec.tell();
        let silence = tell >= total_bits || tell == 1 && dec.decode_bit_logp(15);
        if silence {
            // Pretend we've read all the remaining bits.
            tell = len * 8;
            dec.nbits_total += tell - dec.tell();
        }
        postfilter_gain = 0 as f32;
        postfilter_pitch = 0;
        if start == 0 && tell + 16 <= total_bits {
            if dec.decode_bit_logp(1) {
                let octave: i32 = dec.decode_uint(6) as i32;
                postfilter_pitch = (((16) << octave) as u32)
                    .wrapping_add(dec.decode_bits((4 + octave) as u32))
                    .wrapping_sub(1) as i32;
                let qg: i32 = dec.decode_bits(3) as i32;
                if dec.tell() + 2 <= total_bits {
                    postfilter_tapset = Tapset::from_symbol(dec.decode_icdf(&TAPSET_ICDF, 2));
                }
                postfilter_gain = 0.09375f32 * (qg + 1) as f32;
            }
            tell = dec.tell();
        }
        let mut block_size = BlockSize::Long;
        if lm > 0 && tell + 3 <= total_bits {
            if dec.decode_bit_logp(3) {
                block_size = BlockSize::Short;
            }
            tell = dec.tell();
        }
        // Decode the global flags (first symbols in the stream).
        let energy_prediction = if tell + 3 <= total_bits && dec.decode_bit_logp(3) {
            EnergyPrediction::Intra
        } else {
            EnergyPrediction::Inter
        };
        // If recovering from packet loss, make sure we make the energy prediction safe to reduce the
        // risk of getting loud artifacts.
        if energy_prediction == EnergyPrediction::Inter && self.loss_duration != 0 {
            c = 0;
            loop {
                let safety: f32 = if lm == 0 {
                    1.5f32
                } else if lm == 1 {
                    0.5f32
                } else {
                    0.0f32
                };
                let missing = 10i32.min(self.loss_duration >> lm);
                i = start;
                while i < end {
                    let idx = (c * nb_ebands + i) as usize;
                    if self.old_ebands[idx]
                        < if self.old_log_e[idx] > self.old_log_e2[idx] {
                            self.old_log_e[idx]
                        } else {
                            self.old_log_e2[idx]
                        }
                    {
                        // If energy is going down already, continue the trend.
                        let e0 = self.old_ebands[idx];
                        let e1 = self.old_log_e[idx];
                        let e2 = self.old_log_e2[idx];
                        let slope = if e1 - e0 > 0.5f32 * (e2 - e0) {
                            e1 - e0
                        } else {
                            0.5f32 * (e2 - e0)
                        };
                        let slope = slope.min(2.0f32);
                        let new_e = e0
                            - (if 0.0f32 > (1 + missing) as f32 * slope {
                                0.0f32
                            } else {
                                (1 + missing) as f32 * slope
                            });
                        self.old_ebands[idx] = if -20.0f32 > new_e { -20.0f32 } else { new_e };
                    } else {
                        // Otherwise take the min of the last frames.
                        self.old_ebands[idx] = self.old_ebands[idx]
                            .min(self.old_log_e[idx])
                            .min(self.old_log_e2[idx]);
                    }
                    // Shorter frames have more natural fluctuations -- play it safe.
                    self.old_ebands[idx] -= safety;
                    i += 1;
                }
                c += 1;
                if c >= 2 {
                    break;
                }
            }
        }
        // Get band energies.
        unquant_coarse_energy(
            mode,
            start,
            end,
            &mut self.old_ebands[..(channels * nb_ebands) as usize],
            energy_prediction,
            dec,
            channels,
            lm,
        );

        // QEXT: Set up extension decoder and decode QEXT band energies
        #[cfg(feature = "qext")]
        let qext_bytes: i32;
        #[cfg(feature = "qext")]
        let mut qext_end: i32 = 0;
        #[cfg(feature = "qext")]
        let mut qext_intensity: i32 = 0;
        #[cfg(feature = "qext")]
        let mut qext_stereo_coding = StereoCoding::Joint;
        #[cfg(feature = "qext")]
        let _qext_band_e = [0.0f32; 2 * NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let _qext_band_log_e = [0.0f32; 2 * NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let mut ext_dec_buf: Vec<u8>;
        #[cfg(feature = "qext")]
        let mut ext_dec: RangeCoder<'_>;
        #[cfg(feature = "qext")]
        let qext_mode: Option<CustomMode>;
        #[cfg(feature = "qext")]
        {
            use crate::celt::mode::tables_96000::{NB_QEXT_BANDS, QEXT_PAYLOAD_SIZE_CAP};

            if let Some(payload) = qext_payload.filter(|p| p.len() <= QEXT_PAYLOAD_SIZE_CAP) {
                ext_dec_buf = payload.to_vec();
                ext_dec = RangeCoder::new_decoder(&mut ext_dec_buf);
                qext_bytes = payload.len() as i32;
            } else {
                ext_dec_buf = Vec::new();
                ext_dec = RangeCoder::new_decoder(&mut ext_dec_buf);
                qext_bytes = 0;
            }

            if qext_bytes > 0
                && end == nb_ebands
                && (mode.fs == 48000 || mode.fs == 96000)
                && (mode.short_mdct_size == 120 * self.qext_scale
                    || mode.short_mdct_size == 90 * self.qext_scale)
            {
                let qext_mode_struct = mode.qext_mode();
                qext_end = if ext_dec.decode_bit_logp(1) {
                    NB_QEXT_BANDS as i32
                } else {
                    2
                };
                if channels == 2 {
                    qext_intensity = ext_dec.decode_uint((qext_end + 1) as u32) as i32;
                    if qext_intensity != 0 && ext_dec.decode_bit_logp(1) {
                        qext_stereo_coding = StereoCoding::Dual;
                    }
                }
                let qext_energy_prediction =
                    if ext_dec.tell() + 3 <= qext_bytes * 8 && ext_dec.decode_bit_logp(3) {
                        EnergyPrediction::Intra
                    } else {
                        EnergyPrediction::Inter
                    };
                unquant_coarse_energy(
                    &qext_mode_struct,
                    0,
                    qext_end,
                    &mut self.qext_old_band_e[..(channels * NB_QEXT_BANDS as i32) as usize],
                    qext_energy_prediction,
                    &mut ext_dec,
                    channels,
                    lm,
                );
                qext_mode = Some(qext_mode_struct);
            } else {
                qext_mode = None;
            }
        }

        let mut tf_res = [0i32; 21];
        tf_decode(start, end, block_size, &mut tf_res, lm, dec);
        tell = dec.tell();
        let spread = if tell + 4 <= total_bits {
            Spread::from_symbol(dec.decode_icdf(&SPREAD_ICDF, 5))
        } else {
            Spread::Normal
        };
        let mut cap = [0i32; 21];
        init_caps(mode, &mut cap, lm, channels);
        let mut offsets = [0i32; 21];
        dynalloc_logp = 6;
        total_bits <<= BITRES;
        tell = dec.tell_frac() as i32;
        i = start;
        while i < end {
            let mut dynalloc_loop_logp: i32;
            let mut boost: i32;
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
            while tell + (dynalloc_loop_logp << BITRES) < total_bits && boost < cap[i as usize] {
                let flag = dec.decode_bit_logp(dynalloc_loop_logp as u32);
                tell = dec.tell_frac() as i32;
                if !flag {
                    break;
                }
                boost += quanta;
                total_bits -= quanta;
                dynalloc_loop_logp = 1;
            }
            offsets[i as usize] = boost;
            if boost > 0 {
                dynalloc_logp = if 2 > dynalloc_logp - 1 {
                    2
                } else {
                    dynalloc_logp - 1
                };
            }
            i += 1;
        }
        let mut fine_quant = [0i32; 21];
        let alloc_trim: i32 = if tell + ((6) << BITRES) <= total_bits {
            dec.decode_icdf(&TRIM_ICDF, 7)
        } else {
            5
        };
        bits = (((len * 8) << BITRES) as u32)
            .wrapping_sub(dec.tell_frac())
            .wrapping_sub(1) as i32;
        let anti_collapse_rsv: i32 =
            if block_size == BlockSize::Short && lm >= 2 && bits >= (lm + 2) << BITRES {
                (1) << BITRES
            } else {
                0
            };
        bits -= anti_collapse_rsv;
        let mut pulses = [0i32; 21];
        let mut fine_priority = [false; 21];
        let allocation = compute_allocation(
            mode,
            start,
            end,
            &offsets,
            &cap,
            alloc_trim,
            0,
            StereoCoding::Joint,
            bits,
            &mut pulses,
            &mut fine_quant,
            &mut fine_priority,
            channels,
            lm,
            dec,
            Direction::Decode,
            0,
            0,
        );
        unquant_fine_energy(
            mode,
            start,
            end,
            &mut self.old_ebands[..(channels * nb_ebands) as usize],
            None,
            &fine_quant,
            dec,
            channels,
        );

        // QEXT: Compute extra allocation and decode QEXT fine energy
        // The mode's 21 bands and the QEXT bands.
        #[cfg(feature = "qext")]
        let extra_len = nb_ebands as usize + NB_QEXT_BANDS;
        #[cfg(feature = "qext")]
        let mut extra_pulses = [0i32; 21 + NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let extra_pulses = &mut extra_pulses[..extra_len];
        #[cfg(feature = "qext")]
        let mut extra_quant = [0i32; 21 + NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let extra_quant = &mut extra_quant[..extra_len];
        #[cfg(feature = "qext")]
        {
            let qext_bits = ((qext_bytes * 8) << BITRES) - dec.tell_frac() as i32 - 1;
            compute_extra_allocation(
                mode,
                qext_mode.as_ref(),
                start,
                end,
                qext_end,
                None, // bandLogE (encoder only)
                None, // qext_bandLogE (encoder only)
                qext_bits,
                extra_pulses,
                extra_quant,
                channels,
                lm,
                &mut ext_dec,
                0.0, // tone_freq (encoder only)
                0.0, // toneishness (encoder only)
            );
            if qext_bytes > 0 {
                unquant_fine_energy(
                    mode,
                    start,
                    end,
                    &mut self.old_ebands[..(channels * nb_ebands) as usize],
                    Some(&fine_quant),
                    &extra_quant[..nb_ebands as usize],
                    &mut ext_dec,
                    channels,
                );
            }
        }

        c = 0;
        loop {
            let ch_off = c as usize * chan_stride;
            let shift_len = decode_buffer_size - n + overlap as usize;
            self.decode_mem
                .copy_within(ch_off + n..ch_off + n + shift_len, ch_off);
            c += 1;
            if c >= coded_channels {
                break;
            }
        }
        let mut collapse_masks = [0u8; 42];
        let (x, band_scratch) = self.scratch.split_at_mut((channels * n_i32) as usize);
        let phase_inversion = if self.disable_inv {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        };
        let blocks = match block_size {
            BlockSize::Long => 1,
            BlockSize::Short => m_stride as usize,
        };
        let (left, right) = x.split_at_mut(n_i32 as usize);
        quant_all_bands(
            Direction::Decode,
            mode,
            start as usize,
            end as usize,
            left,
            (channels == 2).then_some(right),
            &mut collapse_masks,
            &[],
            &mut pulses,
            blocks,
            spread,
            allocation.stereo_coding,
            allocation.intensity as usize,
            &mut tf_res,
            len * ((8) << BITRES) - anti_collapse_rsv,
            allocation.balance,
            dec,
            lm,
            allocation.coded_bands as usize,
            &mut self.rng,
            0,
            self.arch,
            phase_inversion,
            band_scratch,
            #[cfg(feature = "qext")]
            &mut ext_dec,
            #[cfg(feature = "qext")]
            extra_pulses,
            #[cfg(feature = "qext")]
            (qext_bytes * (8 << BITRES)),
            #[cfg(feature = "qext")]
            &cap,
        );
        // QEXT: Decode high-frequency band residuals
        #[cfg(feature = "qext")]
        {
            use crate::celt::mode::tables_96000::NB_QEXT_BANDS;

            if let Some(ref qm) = qext_mode {
                let mut qext_collapse_masks = [0u8; 2 * NB_QEXT_BANDS];
                let mut dummy_buf = [0u8; 0];
                let mut dummy_dec = RangeCoder::new_decoder(&mut dummy_buf);
                let zeros = [0i32; 21];
                let zeros = &zeros[..nb_ebands as usize];
                let mut tf_res = [0i32; 21];
                let tf_res = &mut tf_res[..nb_ebands as usize];
                let ext_balance = {
                    let mut bal = qext_bytes * (8 << BITRES) - ext_dec.tell_frac() as i32;
                    for j in 0..qext_end {
                        bal -= extra_pulses[nb_ebands as usize + j as usize]
                            + channels * (extra_quant[nb_ebands as usize + 1] << BITRES);
                    }
                    bal
                };
                unquant_fine_energy(
                    qm,
                    0,
                    qext_end,
                    &mut self.qext_old_band_e[..(channels * NB_QEXT_BANDS as i32) as usize],
                    None,
                    &extra_quant[nb_ebands as usize..],
                    &mut ext_dec,
                    channels,
                );
                let (left, right) = x.split_at_mut(n_i32 as usize);
                quant_all_bands(
                    Direction::Decode,
                    qm,
                    0,
                    qext_end as usize,
                    left,
                    (channels == 2).then_some(right),
                    &mut qext_collapse_masks,
                    &[],
                    &mut extra_pulses[nb_ebands as usize..],
                    blocks,
                    spread,
                    qext_stereo_coding,
                    qext_intensity as usize,
                    tf_res,
                    qext_bytes * (8 << BITRES),
                    ext_balance,
                    &mut ext_dec,
                    lm,
                    qext_end as usize,
                    &mut self.rng,
                    0,
                    self.arch,
                    phase_inversion,
                    band_scratch,
                    #[cfg(feature = "qext")]
                    &mut dummy_dec,
                    #[cfg(feature = "qext")]
                    zeros,
                    #[cfg(feature = "qext")]
                    0,
                    #[cfg(feature = "qext")]
                    &[],
                );
            }
        }

        let anti_collapse_on = anti_collapse_rsv > 0 && dec.decode_bits(1) != 0;
        #[cfg(feature = "qext")]
        {
            if qext_bytes > 0 {
                // Upstream passes NULL old_band_e when QEXT payload is present:
                // keep base-band history unchanged during finalise.
                let mut dummy_old = [0.0f32; 2 * 21];
                unquant_energy_finalise(
                    mode,
                    start,
                    end,
                    &mut dummy_old[..(channels * nb_ebands) as usize],
                    &fine_quant,
                    &fine_priority,
                    len * 8 - dec.tell(),
                    dec,
                    channels,
                );
            } else {
                unquant_energy_finalise(
                    mode,
                    start,
                    end,
                    &mut self.old_ebands[..(channels * nb_ebands) as usize],
                    &fine_quant,
                    &fine_priority,
                    len * 8 - dec.tell(),
                    dec,
                    channels,
                );
            }
        }
        #[cfg(not(feature = "qext"))]
        unquant_energy_finalise(
            mode,
            start,
            end,
            &mut self.old_ebands[..(channels * nb_ebands) as usize],
            &fine_quant,
            &fine_priority,
            len * 8 - dec.tell(),
            dec,
            channels,
        );
        if anti_collapse_on {
            anti_collapse(
                mode,
                &mut self.scratch[..(channels * n_i32) as usize],
                &mut collapse_masks,
                lm,
                channels,
                n_i32,
                start,
                end,
                &self.old_ebands[..(2 * nb_ebands) as usize],
                &self.old_log_e[..(2 * nb_ebands) as usize],
                &self.old_log_e2[..(2 * nb_ebands) as usize],
                &pulses,
                self.rng,
                self.arch,
            );
        }
        if silence {
            i = 0;
            while i < channels * nb_ebands {
                self.old_ebands[i as usize] = -28.0f32;
                i += 1;
            }
        }
        if self.prefilter_and_fold {
            self.prefilter_and_fold(n_i32);
        }
        {
            let out_syn_len = n + overlap as usize;
            let (ch0, ch1_region) = self.decode_mem.split_at_mut(chan_stride);
            synthesize(
                mode,
                &mut self.scratch,
                &mut ch0[out_syn_off..out_syn_off + out_syn_len],
                if coded_channels >= 2 {
                    &mut ch1_region[out_syn_off..out_syn_off + out_syn_len]
                } else {
                    &mut []
                },
                &self.old_ebands[..(2 * nb_ebands) as usize],
                start,
                eff_end,
                channels,
                coded_channels,
                block_size,
                lm,
                self.downsample,
                if silence {
                    FrameContent::Silence
                } else {
                    FrameContent::Bands
                },
                #[cfg(feature = "qext")]
                qext_mode.as_ref(),
                #[cfg(feature = "qext")]
                &self.qext_old_band_e,
                #[cfg(feature = "qext")]
                qext_end,
            );
        }
        c = 0;
        loop {
            self.postfilter_period = if self.postfilter_period > 15 {
                self.postfilter_period
            } else {
                15
            };
            self.postfilter_period_old = if self.postfilter_period_old > 15 {
                self.postfilter_period_old
            } else {
                15
            };
            {
                let ch_off = c as usize * chan_stride;
                let [old, current] = self.postfilter_taps();
                let dm_slice = &mut self.decode_mem[ch_off..ch_off + chan_stride];
                comb_filter_inplace(
                    &mut dm_slice[..out_syn_off + mode.short_mdct_size as usize],
                    out_syn_off,
                    old,
                    current,
                    &mode.window[..overlap as usize],
                    self.arch,
                );
                if lm != 0 {
                    comb_filter_inplace(
                        &mut dm_slice[..out_syn_off + n_i32 as usize],
                        out_syn_off + mode.short_mdct_size as usize,
                        current,
                        CombTaps {
                            period: postfilter_pitch as usize,
                            gain: postfilter_gain,
                            tapset: postfilter_tapset,
                        },
                        &mode.window[..overlap as usize],
                        self.arch,
                    );
                }
            }
            c += 1;
            if c >= coded_channels {
                break;
            }
        }
        self.postfilter_period_old = self.postfilter_period;
        self.postfilter_gain_old = self.postfilter_gain;
        self.postfilter_tapset_old = self.postfilter_tapset;
        self.postfilter_period = postfilter_pitch;
        self.postfilter_gain = postfilter_gain;
        self.postfilter_tapset = postfilter_tapset;
        if lm != 0 {
            self.postfilter_period_old = self.postfilter_period;
            self.postfilter_gain_old = self.postfilter_gain;
            self.postfilter_tapset_old = self.postfilter_tapset;
        }
        let nb = nb_ebands as usize;
        if channels == 1 {
            self.old_ebands.copy_within(0..nb, nb);
        }
        if block_size == BlockSize::Long {
            let nb2 = (2 * nb_ebands) as usize;
            self.old_log_e2[..nb2].copy_from_slice(&self.old_log_e[..nb2]);
            self.old_log_e[..nb2].copy_from_slice(&self.old_ebands[..nb2]);
        } else {
            i = 0;
            while i < 2 * nb_ebands {
                self.old_log_e[i as usize] =
                    if self.old_log_e[i as usize] < self.old_ebands[i as usize] {
                        self.old_log_e[i as usize]
                    } else {
                        self.old_ebands[i as usize]
                    };
                i += 1;
            }
        }
        let max_background_increase: f32 =
            (160_i32.min(self.loss_duration + m_stride) as f32) * 0.001f32;
        i = 0;
        while i < 2 * nb_ebands {
            self.background_log_e[i as usize] = if self.background_log_e[i as usize]
                + max_background_increase
                < self.old_ebands[i as usize]
            {
                self.background_log_e[i as usize] + max_background_increase
            } else {
                self.old_ebands[i as usize]
            };
            i += 1;
        }
        c = 0;
        loop {
            i = 0;
            while i < start {
                self.old_ebands[(c * nb_ebands + i) as usize] = 0 as f32;
                self.old_log_e2[(c * nb_ebands + i) as usize] = -28.0f32;
                self.old_log_e[(c * nb_ebands + i) as usize] = -28.0f32;
                i += 1;
            }
            i = end;
            while i < nb_ebands {
                self.old_ebands[(c * nb_ebands + i) as usize] = 0 as f32;
                self.old_log_e2[(c * nb_ebands + i) as usize] = -28.0f32;
                self.old_log_e[(c * nb_ebands + i) as usize] = -28.0f32;
                i += 1;
            }
            c += 1;
            if c >= 2 {
                break;
            }
        }
        self.rng = dec.rng;
        #[cfg(feature = "qext")]
        if qext_bytes > 0 {
            self.rng ^= ext_dec.rng;
        }
        {
            let pcm_len = (frame_size / self.downsample * coded_channels) as usize;
            deemphasis(
                &self.decode_mem,
                chan_stride,
                out_syn_off,
                &mut pcm[..pcm_len],
                n_i32,
                coded_channels,
                self.downsample,
                &mode.preemph,
                &mut self.preemph_mem_d,
                output_mode,
                &mut self.scratch,
            );
        }
        self.loss_duration = 0;
        self.plc_duration = 0;
        self.last_frame_type = FrameType::Normal;
        self.prefilter_and_fold = false;
        if dec.tell() > 8 * len {
            return Err(Error::InternalError);
        }
        if dec.error() {
            self.error = true;
        }
        Ok((frame_size / self.downsample) as usize)
    }
}

/// Returns the values [`synthesize`] needs for the spectrum of a stereo frame in `mode`.
fn spectrum_len(mode: &CustomMode) -> usize {
    ((2 * mode.short_mdct_size as usize + 1) << mode.max_lm) - 1
}

/// Upstream C: celt/celt.h:fromOpus
#[inline]
fn from_opus_header_byte(c: u8) -> Option<u8> {
    if c < 0x80 {
        None
    } else {
        Some(FROM_OPUS_TABLE[((c >> 3) - 16) as usize] | (c & 0x07))
    }
}

/// Upstream C: celt/celt_decoder.c:deemphasis_stereo_simple
#[inline]
fn deemphasis_stereo_simple(
    ch0: &[f32],
    ch1: &[f32],
    pcm: &mut [f32],
    n_i32: i32,
    coef0: f32,
    mem: &mut [f32; 2],
) {
    let mut m0: f32 = mem[0];
    let mut m1: f32 = mem[1];
    let n = n_i32 as usize;
    for ((&c0, &c1), out) in ch0[..n]
        .iter()
        .zip(&ch1[..n])
        .zip(pcm[..2 * n].chunks_exact_mut(2))
    {
        let tmp0: f32 = c0 + VERY_SMALL + m0;
        let tmp1: f32 = c1 + VERY_SMALL + m1;
        m0 = coef0 * tmp0;
        m1 = coef0 * tmp1;
        out[0] = tmp0 * (1_f32 / SIG_SCALE);
        out[1] = tmp1 * (1_f32 / SIG_SCALE);
    }
    mem[0] = m0;
    mem[1] = m1;
}

/// Channel `c` of the input is `n_i32` samples of `decode_mem` from `c * chan_stride + offset`.
/// `scratch` holds at least `n_i32` values.
///
/// Upstream C: celt/celt_decoder.c:deemphasis
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub fn deemphasis(
    decode_mem: &[f32],
    chan_stride: usize,
    offset: usize,
    pcm: &mut [f32],
    n_i32: i32,
    channels: i32,
    downsample: i32,
    coef: &[f32],
    mem: &mut [f32; 2],
    output_mode: OutputMode,
    scratch: &mut [f32],
) {
    let mut apply_downsampling = false;
    #[cfg(feature = "qext")]
    let use_custom_iir = coef.len() > 1 && coef[1] != 0.0;
    #[cfg(not(feature = "qext"))]
    let use_custom_iir = false;

    if downsample == 1 && channels == 2 && output_mode == OutputMode::Overwrite && !use_custom_iir {
        let n = n_i32 as usize;
        deemphasis_stereo_simple(
            &decode_mem[offset..offset + n],
            &decode_mem[chan_stride + offset..chan_stride + offset + n],
            pcm,
            n_i32,
            coef[0],
            mem,
        );
        return;
    }
    let scratch = &mut scratch[..n_i32 as usize];
    let coef0: f32 = coef[0];
    let n_down: i32 = n_i32 / downsample;
    let mut c = 0;
    loop {
        let mut j: i32;
        let mut m: f32 = mem[c as usize];
        let x = &decode_mem[c as usize * chan_stride + offset..][..n_i32 as usize];
        #[cfg(feature = "qext")]
        if use_custom_iir {
            let coef1: f32 = coef[1];
            let coef3: f32 = coef.get(3).copied().unwrap_or(0.0);
            j = 0;
            while j < n_i32 {
                let tmp: f32 = x[j as usize] + m + VERY_SMALL;
                m = coef0 * tmp - coef1 * x[j as usize];
                scratch[j as usize] = coef3 * tmp;
                j += 1;
            }
            apply_downsampling = true;
        } else if downsample > 1 {
            j = 0;
            while j < n_i32 {
                let tmp: f32 = x[j as usize] + VERY_SMALL + m;
                m = coef0 * tmp;
                scratch[j as usize] = tmp;
                j += 1;
            }
            apply_downsampling = true;
        } else if output_mode == OutputMode::Add {
            j = 0;
            while j < n_i32 {
                let tmp: f32 = x[j as usize] + m + VERY_SMALL;
                m = coef0 * tmp;
                pcm[(c + j * channels) as usize] += tmp * (1_f32 / SIG_SCALE);
                j += 1;
            }
        } else {
            j = 0;
            while j < n_i32 {
                let tmp_0: f32 = x[j as usize] + VERY_SMALL + m;
                m = coef0 * tmp_0;
                pcm[(c + j * channels) as usize] = tmp_0 * (1_f32 / SIG_SCALE);
                j += 1;
            }
        }
        #[cfg(not(feature = "qext"))]
        if downsample > 1 {
            j = 0;
            while j < n_i32 {
                let tmp: f32 = x[j as usize] + VERY_SMALL + m;
                m = coef0 * tmp;
                scratch[j as usize] = tmp;
                j += 1;
            }
            apply_downsampling = true;
        } else if output_mode == OutputMode::Add {
            j = 0;
            while j < n_i32 {
                let tmp: f32 = x[j as usize] + m + VERY_SMALL;
                m = coef0 * tmp;
                pcm[(c + j * channels) as usize] += tmp * (1_f32 / SIG_SCALE);
                j += 1;
            }
        } else {
            j = 0;
            while j < n_i32 {
                let tmp_0: f32 = x[j as usize] + VERY_SMALL + m;
                m = coef0 * tmp_0;
                pcm[(c + j * channels) as usize] = tmp_0 * (1_f32 / SIG_SCALE);
                j += 1;
            }
        }
        mem[c as usize] = m;
        if apply_downsampling {
            if output_mode == OutputMode::Add {
                j = 0;
                while j < n_down {
                    pcm[(c + j * channels) as usize] +=
                        scratch[(j * downsample) as usize] * (1_f32 / SIG_SCALE);
                    j += 1;
                }
            } else {
                j = 0;
                while j < n_down {
                    pcm[(c + j * channels) as usize] =
                        scratch[(j * downsample) as usize] * (1_f32 / SIG_SCALE);
                    j += 1;
                }
            }
        }
        c += 1;
        if c >= channels {
            break;
        }
    }
}

/// Synthesizes a frame from the spectrum in `x`, and overwrites that spectrum.
///
/// `x` holds the bins of every channel, then a further `(1 << lm) - 1` values.
///
/// Upstream C: celt/celt_decoder.c:celt_synthesis
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn synthesize(
    mode: &CustomMode,
    x: &mut [f32],
    out_syn_ch0: &mut [f32],
    out_syn_ch1: &mut [f32],
    old_band_e: &[f32],
    start: i32,
    eff_end: i32,
    channels: i32,
    coded_channels: i32,
    block_size: BlockSize,
    lm: i32,
    downsample: i32,
    content: FrameContent,
    #[cfg(feature = "qext")] qext_mode: Option<&CustomMode>,
    #[cfg(feature = "qext")] qext_band_log_e: &[f32],
    #[cfg(feature = "qext")] mut qext_end: i32,
) {
    let blocks: usize;
    let nb: usize;
    let shift: usize;
    let overlap = mode.overlap;
    let n = (mode.short_mdct_size << lm) as usize;
    let m_stride: i32 = (1) << lm;
    #[cfg(feature = "qext")]
    let qext_stride = NB_QEXT_BANDS;
    #[cfg(feature = "qext")]
    if mode.fs != 96000 {
        qext_end = 2;
    }
    if block_size == BlockSize::Short {
        blocks = m_stride as usize;
        nb = mode.short_mdct_size as usize;
        shift = mode.max_lm as usize;
    } else {
        blocks = 1;
        nb = n;
        shift = (mode.max_lm - lm) as usize;
    }
    let mdct_sub_len = (mode.mdct.n >> shift) / 2;
    // Nothing reads the normalized spectrum afterwards, so its bands are scaled in place.
    for c in 0..channels as usize {
        let freq = &mut x[c * n..(c + 1) * n];
        if content == FrameContent::Silence {
            freq.fill(0.0);
            continue;
        }
        #[cfg(feature = "qext")]
        let freq = if let Some(qm) = qext_mode {
            denormalise_bands(
                qm,
                freq,
                &qext_band_log_e[c * qext_stride..(c + 1) * qext_stride],
                0,
                qext_end,
                m_stride,
                downsample,
            );
            // The mode's own bands end where the QEXT bands start.
            &mut freq[..(m_stride * i32::from(qm.ebands[0])) as usize]
        } else {
            freq
        };
        denormalise_bands(
            mode,
            freq,
            &old_band_e[c * mode.nb_ebands..(c + 1) * mode.nb_ebands],
            start,
            eff_end,
            m_stride,
            downsample,
        );
    }
    let inverse_mdct = |freq: &[f32], out_syn: &mut [f32]| {
        for b in 0..blocks {
            mode.mdct.backward(
                &freq[b..b + mdct_sub_len * blocks],
                &mut out_syn[nb * b..nb * b + mdct_sub_len + overlap],
                mode.window,
                overlap,
                shift,
                blocks,
            );
        }
    };
    if coded_channels == 2 && channels == 1 {
        inverse_mdct(x, out_syn_ch0);
        inverse_mdct(x, out_syn_ch1);
    } else if coded_channels == 1 && channels == 2 {
        let (left, right) = x.split_at_mut(n);
        for (l, &r) in left.iter_mut().zip(&*right) {
            *l = 0.5f32 * *l + 0.5f32 * r;
        }
        inverse_mdct(x, out_syn_ch0);
    } else {
        inverse_mdct(x, out_syn_ch0);
        if coded_channels >= 2 {
            inverse_mdct(&x[n..], out_syn_ch1);
        }
    }
}

#[cfg(all(test, feature = "qext"))]
mod tests {
    use super::*;
    use crate::celt::mode::CustomMode;

    #[test]
    fn decoder_sets_qext_scale_from_mode() {
        let mode_96k = CustomMode::find(96000, 1920).unwrap();
        let dec_96k = Decoder::with_mode(mode_96k, 2).unwrap();
        assert_eq!(dec_96k.qext_scale, 2);

        let mode_48k = CustomMode::find(48000, 960).unwrap();
        let dec_48k = Decoder::with_mode(mode_48k, 2).unwrap();
        assert_eq!(dec_48k.qext_scale, 1);
    }

    #[test]
    fn decoder_reset_clears_qext_history() {
        let mode_96k = CustomMode::find(96000, 1920).unwrap();
        let mut dec = Decoder::with_mode(mode_96k, 2).unwrap();
        dec.qext_old_band_e.fill(1.0);
        dec.reset();
        assert!(dec.qext_old_band_e.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn validate_accepts_96k_qext_decoder_state() {
        let dec = Decoder::new(96000, 2).unwrap();
        dec.validate();
    }

    #[test]
    fn decoder_qext_scales_buffer_size_and_period() {
        let dec_96k = Decoder::new(96000, 2).unwrap();
        assert_eq!(dec_96k.qext_scale(), 2);
        assert_eq!(dec_96k.buffer_size(), 2 * DECODE_BUFFER_SIZE);
        assert_eq!(dec_96k.max_period(), 2 * MAX_PERIOD);

        let dec_48k = Decoder::new(48000, 2).unwrap();
        assert_eq!(dec_48k.qext_scale(), 1);
        assert_eq!(dec_48k.buffer_size(), DECODE_BUFFER_SIZE);
        assert_eq!(dec_48k.max_period(), MAX_PERIOD);
    }

    #[test]
    fn decoder_init_invalid_sampling_rate_returns_bad_arg() {
        assert!(matches!(Decoder::new(12345, 2), Err(Error::BadArg)));
    }

    #[test]
    fn decoder_init_invalid_channel_count_returns_bad_arg() {
        assert!(matches!(Decoder::new(48000, 3), Err(Error::BadArg)));
    }

    #[test]
    fn deemphasis_uses_qext_custom_iir_branch() {
        let x = [1000.0f32, -500.0, 250.0, -125.0];
        let mut pcm = [0.0f32; 4];
        let mut mem = [0.0f32; 2];
        let coef = [0.85f32, 0.1f32, 0.0f32, 0.5f32];

        deemphasis(
            &x,
            x.len(),
            0,
            &mut pcm,
            x.len() as i32,
            1,
            1,
            &coef,
            &mut mem,
            OutputMode::Overwrite,
            &mut [f32::NAN; 4],
        );

        let mut m = 0.0f32;
        let mut expected = [0.0f32; 4];
        for (i, &xi) in x.iter().enumerate() {
            let tmp = xi + m + VERY_SMALL;
            m = coef[0] * tmp - coef[1] * xi;
            let scratch = coef[3] * tmp;
            expected[i] = scratch * (1.0 / SIG_SCALE);
        }

        for i in 0..x.len() {
            let d = (pcm[i] - expected[i]).abs();
            assert!(
                d <= 1e-6,
                "sample {} mismatch: got {}, want {}",
                i,
                pcm[i],
                expected[i]
            );
        }
        assert!(
            (mem[0] - m).abs() <= 1e-6,
            "mem mismatch: got {}, want {}",
            mem[0],
            m
        );
    }
}
