//! CELT decoder.
// Upstream C: `celt/celt_decoder.c`

use alloc::{vec, vec::Vec};

use bytemuck::Zeroable;

#[cfg(feature = "qext")]
use crate::celt::allocation::compute_extra_allocation;
#[cfg(feature = "qext")]
use crate::celt::band_quantizer::StereoCoding;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::NB_QEXT_BANDS;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_EXTENSION_ID;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_PAYLOAD_SIZE_CAP;
#[cfg(feature = "deep-plc")]
use crate::celt::plc::PLC_UPDATE_SAMPLES;
#[cfg(feature = "deep-plc")]
use crate::dnn::plc::PlcState;
use crate::{
    arch::{Arch, select_arch},
    arithmetic::Float,
    celt::{
        allocation::{TRIM_ICDF, compute_allocation, init_caps},
        arithmetic::{Celt, Sample},
        band_quantizer::{decode_scratch_len, quant_all_bands},
        bands::{SPREAD_ICDF, Spread},
        comb_filter::{COMBFILTER_MINPERIOD, CombTaps, TAPSET_ICDF, Tapset},
        energy_quantizer::{
            EnergyPrediction, unquant_coarse_energy, unquant_energy_finalise, unquant_fine_energy,
        },
        float_cast::SIG_SCALE,
        lpc::LPC_ORDER,
        math::VERY_SMALL,
        mode::{BandRange, CustomMode, MAX_PERIOD, resampling_factor},
        pitch,
        pitch::{max32, min32},
        plc::{MAX_EXC_LENGTH, PLC_PITCH_LAG_MAX, PLC_PITCH_LAG_MIN},
        range_coder::{BITRES, Direction, RangeCoder},
        time_frequency::{BlockSize, tf_decode},
    },
    enums::PhaseInversion,
    error::Error,
};

/// Samples of decoded audio each channel keeps at 48 kHz.
// Upstream C: celt/celt_decoder.c:DECODE_BUFFER_SIZE
pub(crate) const DECODE_BUFFER_SIZE: usize = 2048;

/// Length of the scratch that the concealment's excitation and its pitch search share.
const PLC_SCRATCH_SIZE: usize = if pitch::PITCH_SEARCH_SCRATCH_SIZE > MAX_EXC_LENGTH {
    pitch::PITCH_SEARCH_SCRATCH_SIZE
} else {
    MAX_EXC_LENGTH
};

/// Custom header of each CELT configuration in an Opus TOC byte, without the lower 3 bits.
// Upstream C: celt/celt.h:fromOpusTable
const FROM_OPUS_TABLE: [u8; 16] = [
    0x80, 0x88, 0x90, 0x98, 0x40, 0x48, 0x50, 0x58, 0x20, 0x28, 0x30, 0x38, 0x00, 0x08, 0x10, 0x18,
];

/// Source of the audio in a decoded frame.
// Upstream C: celt/celt_decoder.c:FRAME_NONE
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum FrameType {
    /// No frame since the last reset.
    None,
    /// A packet.
    Normal,
    /// Noise-based PLC/CNG.
    PlcNoise,
    /// Pitch-based PLC, which repeats the last pitch periods.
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

/// State of the CELT decoder.
///
/// One decoder state is needed for each stream. It is initialized once at the
/// beginning of the stream. Do *not* re-initialize the state for every frame.
///
/// The band energies have the unit of [`amp2_log2`](crate::celt::energy_quantizer::amp2_log2), and
/// each array of them holds the bands of two channels. A mono frame sets both, but only the first
/// one for the QEXT bands.
// Upstream C: celt/celt_decoder.c:OpusCustomDecoder
#[derive(Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct Decoder<A: Celt = Float> {
    pub(crate) mode: &'static CustomMode,
    pub(crate) overlap: usize,
    pub(crate) channels: usize,
    pub(crate) stream_channels: usize,
    /// Samples of the mode for each output sample.
    pub(crate) downsample: usize,
    /// First coded band, 17 in a hybrid frame.
    pub(crate) start: usize,
    /// First band after the coded ones.
    pub(crate) end: usize,
    /// Packets start with a header byte.
    pub(crate) signalling: bool,
    pub(crate) disable_inv: bool,
    /// A loaded model conceals losses at 5 or more.
    pub(crate) complexity: u8,
    pub(crate) arch: Arch,
    /// SIMD level of the de-emphasis.
    pub(crate) deemphasis_arch: Arch,
    /// Final state of the entropy coder in the last frame, and seed of the noise in the next one.
    ///
    /// The encoder and decoder state should be identical after coding a payload
    /// (assuming no data corruption or software bugs).
    pub(crate) rng: u32,
    /// The range coder reported an error in a frame.
    pub(crate) error: bool,
    /// Pitch lag of the concealment in samples.
    pub(crate) last_pitch_index: usize,
    /// Gain of the concealment from one pitch period to the next in each channel.
    #[debug(skip)]
    pub(crate) plc_decay: [A::Val16; 2],
    /// Time since the last packet in units of 2.5 ms, at most 10000.
    pub(crate) loss_duration: usize,
    /// Time since the last packet or DRED frame, in the same unit.
    pub(crate) plc_duration: usize,
    pub(crate) last_frame_type: FrameType,
    /// Skips regular PLC until we get two consecutive packets, so noise conceals a loss.
    ///
    /// A DRED frame clears the flag too.
    pub(crate) skip_plc: bool,
    pub(crate) postfilter_period: usize,
    pub(crate) postfilter_period_old: usize,
    pub(crate) postfilter_gain: A::Val16,
    pub(crate) postfilter_gain_old: A::Val16,
    pub(crate) postfilter_tapset: Tapset,
    pub(crate) postfilter_tapset_old: Tapset,
    /// The next frame calls [`Self::prefilter_and_fold`] first.
    pub(crate) prefilter_and_fold: bool,
    /// State of the deemphasis filter of each channel.
    #[debug(skip)]
    pub(crate) preemph_mem_d: [A::Val32; 2],
    /// 16 kHz neural PLC output not yet resampled.
    #[cfg(feature = "deep-plc")]
    #[debug(skip)]
    pub(crate) plc_pcm: [i16; PLC_UPDATE_SAMPLES],
    /// Number of samples in `plc_pcm`.
    #[cfg(feature = "deep-plc")]
    pub(crate) plc_fill: usize,
    /// Last sample before the pre-emphasis of the neural concealment.
    #[cfg(feature = "deep-plc")]
    #[debug(skip)]
    pub(crate) plc_preemphasis_mem: f32,

    /// The last [`Self::buffer_size`] samples of each channel before the deemphasis.
    ///
    /// The overlap with the next frame follows them.
    #[debug(skip)]
    pub(crate) decode_mem: Vec<A::Val32>,
    /// Coefficients of the concealment, [`LPC_ORDER`] for each channel.
    #[debug(skip)]
    pub(crate) lpc: [A::Val16; 2 * LPC_ORDER],
    /// Band energies of the last frame.
    #[debug(skip)]
    pub(crate) old_ebands: [A::Val32; 2 * 21],
    /// Lowest band energies since the last long block, including that block.
    #[debug(skip)]
    pub(crate) old_log_e: [A::Val32; 2 * 21],
    /// The values `old_log_e` had before the last long block.
    #[debug(skip)]
    pub(crate) old_log_e2: [A::Val32; 2 * 21],
    /// Band energies of the background noise.
    #[debug(skip)]
    pub(crate) background_log_e: [A::Val32; 2 * 21],
    /// Scratch for a frame's spectrum and its bands, for the concealment, or for the deemphasis.
    ///
    /// Every user writes the values it reads.
    #[debug(skip)]
    pub(crate) scratch: Vec<A::Val32>,
    /// Rate of the mode in units of 48 kHz.
    #[cfg(feature = "qext")]
    pub(crate) qext_scale: usize,
    /// Energies of the QEXT bands in the last frame.
    #[cfg(feature = "qext")]
    #[debug(skip)]
    pub(crate) qext_old_band_e: [A::Val32; 2 * NB_QEXT_BANDS],
}

impl<A: Celt> Decoder<A> {
    /// Creates a decoder of the Opus mode with output at `sampling_rate`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for more than two channels, and for a rate CELT cannot resample.
    // Upstream C: celt/celt_decoder.c:celt_decoder_init
    pub(crate) fn new(sampling_rate: u32, channels: usize) -> Result<Self, Error> {
        #[cfg(feature = "qext")]
        if sampling_rate == 96000 {
            return Self::with_mode(CustomMode::find(96000, 1920)?, channels);
        }
        let mut st = Self::with_mode(CustomMode::find(48000, 960)?, channels)?;
        st.downsample = resampling_factor(sampling_rate);
        if st.downsample == 0 {
            return Err(Error::BadArg);
        }

        Ok(st)
    }

    /// Creates a decoder of `mode` with output at the rate of the mode.
    // Upstream C: celt/celt_decoder.c:opus_custom_decoder_init
    #[inline]
    fn with_mode(mode: &'static CustomMode, channels: usize) -> Result<Self, Error> {
        if channels > 2 {
            return Err(Error::BadArg);
        }
        #[cfg(feature = "qext")]
        let qext_scale = mode.qext_scale();
        #[cfg(not(feature = "qext"))]
        let qext_scale = 1;

        let arch = select_arch();
        let mut st = Self {
            mode,
            overlap: mode.overlap,
            channels,
            stream_channels: channels,
            downsample: 1,
            start: 0,
            end: mode.eff_ebands as usize,
            signalling: true,
            disable_inv: channels == 1,
            complexity: 0,
            arch,
            deemphasis_arch: arch,

            rng: 0,
            error: false,
            last_pitch_index: 0,
            plc_decay: [A::Val16::zeroed(); 2],
            loss_duration: 0,
            plc_duration: 0,
            last_frame_type: FrameType::None,
            skip_plc: false,
            postfilter_period: 0,
            postfilter_period_old: 0,
            postfilter_gain: A::Val16::zeroed(),
            postfilter_gain_old: A::Val16::zeroed(),
            postfilter_tapset: Tapset::Wide,
            postfilter_tapset_old: Tapset::Wide,
            prefilter_and_fold: false,
            preemph_mem_d: [A::Val32::zeroed(); 2],
            #[cfg(feature = "deep-plc")]
            plc_pcm: [0; PLC_UPDATE_SAMPLES],
            #[cfg(feature = "deep-plc")]
            plc_fill: 0,
            #[cfg(feature = "deep-plc")]
            plc_preemphasis_mem: 0.0,

            decode_mem: vec![
                A::Val32::zeroed();
                channels * (qext_scale * DECODE_BUFFER_SIZE + mode.overlap)
            ],
            lpc: [A::Val16::zeroed(); 2 * LPC_ORDER],
            old_ebands: [A::Val32::zeroed(); 2 * 21],
            old_log_e: [A::Val32::zeroed(); 2 * 21],
            old_log_e2: [A::Val32::zeroed(); 2 * 21],
            background_log_e: [A::Val32::zeroed(); 2 * 21],
            scratch: vec![
                A::Val32::zeroed();
                PLC_SCRATCH_SIZE.max(spectrum_len(mode) + decode_scratch_len(2))
            ],
            #[cfg(feature = "qext")]
            qext_scale,
            #[cfg(feature = "qext")]
            qext_old_band_e: [A::Val32::zeroed(); 2 * NB_QEXT_BANDS],
        };

        st.reset();

        Ok(st)
    }

    /// Returns the rate of the mode in units of 48 kHz.
    #[inline]
    #[must_use]
    pub(crate) fn qext_scale(&self) -> usize {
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

    /// Returns the samples of decoded audio each channel keeps.
    #[inline]
    #[must_use]
    pub(crate) fn buffer_size(&self) -> usize {
        DECODE_BUFFER_SIZE * self.qext_scale()
    }

    /// Returns the longest pitch period in samples.
    #[inline]
    #[must_use]
    pub(crate) fn max_period(&self) -> usize {
        MAX_PERIOD * self.qext_scale()
    }

    /// Makes basic checks on the CELT state in debug builds.
    // Upstream C: celt/celt_decoder.c:validate_celt_decoder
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
        debug_assert!(self.end <= self.mode.eff_ebands as usize);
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

    /// Returns the postfilter settings the next 2.5 ms start with and those they end with.
    #[must_use]
    pub(crate) fn postfilter_taps(&self) -> [CombTaps<A::Val16>; 2] {
        [
            CombTaps {
                period: self.postfilter_period_old,
                gain: self.postfilter_gain_old,
                tapset: self.postfilter_tapset_old,
            },
            CombTaps {
                period: self.postfilter_period,
                gain: self.postfilter_gain,
                tapset: self.postfilter_tapset,
            },
        ]
    }

    /// Resets the state to be equivalent to a freshly initialized one, and keeps the settings.
    ///
    /// This should be called when switching streams in order to prevent the
    /// back to back decoding from giving different results from one at a time
    /// decoding.
    // Upstream C: celt/celt_decoder.c:opus_custom_decoder_ctl (OPUS_RESET_STATE path)
    pub(crate) fn reset(&mut self) {
        self.rng = 0;
        self.error = false;
        self.last_pitch_index = 0;
        self.plc_decay = [A::Val16::zeroed(); 2];
        self.loss_duration = 0;
        self.plc_duration = 0;
        self.last_frame_type = FrameType::None;
        self.skip_plc = true;
        self.postfilter_period = 0;
        self.postfilter_period_old = 0;
        self.postfilter_gain = A::Val16::zeroed();
        self.postfilter_gain_old = A::Val16::zeroed();
        self.postfilter_tapset = Tapset::Wide;
        self.postfilter_tapset_old = Tapset::Wide;
        self.prefilter_and_fold = false;
        self.preemph_mem_d = [A::Val32::zeroed(); 2];
        #[cfg(feature = "deep-plc")]
        {
            self.plc_pcm.fill(0);
            self.plc_fill = 0;
            self.plc_preemphasis_mem = 0.0;
        }
        self.decode_mem.fill(A::Val32::zeroed());
        self.lpc.fill(A::Val16::zeroed());
        self.old_ebands.fill(A::Val32::zeroed());
        self.old_log_e.fill(-A::glog(28.0));
        self.old_log_e2.fill(-A::glog(28.0));
        self.background_log_e.fill(A::Val32::zeroed());
        #[cfg(feature = "qext")]
        self.qext_old_band_e.fill(A::Val32::zeroed());
    }

    /// Decodes a frame, and returns the number of decoded samples per channel.
    ///
    /// Use a `data` of `None` to indicate packet loss. A payload of less than 2
    /// bytes counts as lost. `pcm` receives the output signal (interleaved if 2
    /// channels). The frame comes from `dec`, or from `data` without a coder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for an unsupported frame size or packet length,
    /// [`Error::InvalidPacket`] and [`Error::BufferTooSmall`] for the header of a custom packet,
    /// and [`Error::InternalError`] if the frame or its QEXT payload needs more bits than the packet
    /// has.
    // Upstream C: celt/celt_decoder.c:celt_decode_with_ec / celt_decode_with_ec_dred
    pub(crate) fn decode<S: Sample<A>>(
        &mut self,
        data: Option<&[u8]>,
        pcm: &mut [S],
        frame_size: usize,
        dec: Option<&mut RangeCoder<'_>>,
        output_mode: OutputMode,
        #[cfg(feature = "deep-plc")] lpcnet: Option<&mut PlcState>,
        #[cfg(feature = "qext")] qext_payload: Option<&[u8]>,
    ) -> Result<usize, Error> {
        #[cfg(feature = "qext")]
        let mut qext_payload = qext_payload;
        self.validate();
        let mode = self.mode;
        let short_mdct_size = mode.short_mdct_size;
        let frame_size = frame_size * self.downsample;
        let mut channels = self.stream_channels;
        let mut data = data;
        let lm: i32;
        if let Some(packet) = data.filter(|_| self.signalling) {
            let mut header = packet[0];
            if mode.has_opus_header() {
                header = from_opus_header_byte(header).ok_or(Error::InvalidPacket)?;
            }
            self.end = 1.max(mode.eff_ebands - 2 * i32::from(header >> 5)) as usize;
            lm = i32::from((header >> 3) & 0x3);
            channels = 1 + usize::from((header >> 2) & 0x1);
            let mut frame = &packet[1..];
            if packet[0] & 0x03 == 0x03 {
                let Some((&frame_count, mut rest)) = frame.split_first() else {
                    return Err(Error::InvalidPacket);
                };
                if frame_count & 0x40 != 0 {
                    let mut padding = 0;
                    loop {
                        if rest.len() <= padding {
                            return Err(Error::InvalidPacket);
                        }
                        let size = rest[0];
                        rest = &rest[1..];
                        if size != 255 {
                            padding += usize::from(size);
                            break;
                        }
                        padding += 254;
                    }
                    if padding == 0 || rest.len() <= padding {
                        return Err(Error::InvalidPacket);
                    }
                    frame = &rest[..rest.len() - padding];
                    // The padding carries a QEXT payload after its extension ID byte.
                    #[cfg(feature = "qext")]
                    {
                        qext_payload = match &rest[frame.len()..] {
                            [id, payload @ ..] if i32::from(*id) == QEXT_EXTENSION_ID << 1 => {
                                Some(payload)
                            }
                            _ => None,
                        };
                    }
                }
            }
            if lm > mode.max_lm as i32 {
                return Err(Error::InvalidPacket);
            }
            if frame_size < short_mdct_size << lm {
                return Err(Error::BufferTooSmall);
            }
            data = Some(frame);
        } else {
            lm = (0..=mode.max_lm as i32)
                .find(|&lm| short_mdct_size << lm == frame_size)
                .ok_or(Error::BadArg)?;
        }
        if data.is_some_and(|data| data.len() > 1275) {
            return Err(Error::BadArg);
        }
        let Some(data) = data.filter(|data| data.len() > 1) else {
            self.decode_lost(
                lm,
                #[cfg(feature = "deep-plc")]
                lpcnet,
            );
            return Ok(self.write_output(pcm, lm, output_mode));
        };
        // Upstream clears `blend` here so the Opus layer knows concealment has ended.
        #[cfg(feature = "deep-plc")]
        if let Some(lpcnet) = lpcnet {
            lpcnet.blend = false;
        }
        if self.loss_duration == 0 {
            self.skip_plc = false;
        }
        // The two coders borrow for different lifetimes, so each has a call of its own.
        let result = if let Some(dec) = dec {
            self.decode_body(
                dec,
                data.len(),
                channels,
                lm,
                #[cfg(feature = "qext")]
                qext_payload,
            )
        } else {
            self.decode_body(
                &mut RangeCoder::new_decoder(data),
                data.len(),
                channels,
                lm,
                #[cfg(feature = "qext")]
                qext_payload,
            )
        };
        // A frame that needs too many bits has output too.
        let samples = self.write_output(pcm, lm, output_mode);
        result.map(|()| samples)
    }

    /// Writes the frame at the end of `decode_mem` to `pcm`, and returns its samples per channel.
    #[inline]
    fn write_output<S: Sample<A>>(
        &mut self,
        pcm: &mut [S],
        lm: i32,
        output_mode: OutputMode,
    ) -> usize {
        let mode = self.mode;
        let decode_buffer_size = self.buffer_size();
        let n = mode.short_mdct_size << lm;
        let samples = n / self.downsample;
        S::deemphasis(
            &self.decode_mem[decode_buffer_size - n..],
            decode_buffer_size + mode.overlap,
            &mut pcm[..samples * self.channels],
            self.channels,
            self.downsample,
            A::preemphasis(mode),
            &mut self.preemph_mem_d,
            output_mode,
            &mut self.scratch,
            self.deemphasis_arch,
        );
        samples
    }

    /// Decodes a frame of `len` bytes from `dec`, without the de-emphasis.
    // Upstream C: celt/celt_decoder.c:celt_decode_with_ec_dred
    #[inline]
    fn decode_body(
        &mut self,
        dec: &mut RangeCoder<'_>,
        len: usize,
        channels: usize,
        lm: i32,
        #[cfg(feature = "qext")] qext_payload: Option<&[u8]>,
    ) -> Result<(), Error> {
        let mode = self.mode;
        let nb_ebands = mode.nb_ebands;
        let ebands = mode.ebands;
        let overlap = mode.overlap;
        let short_mdct_size = mode.short_mdct_size;
        let n = short_mdct_size << lm;
        let coded_channels = self.channels;
        let (start, end) = (self.start, self.end);
        let decode_buffer_size = self.buffer_size();
        let chan_stride = decode_buffer_size + overlap;
        let out_syn_off = decode_buffer_size - n;
        let packet_bits = 8 * len as i32;

        // The energies of a mono frame are predicted from the louder channel.
        if channels == 1 {
            for i in 0..nb_ebands {
                self.old_ebands[i] = if self.old_ebands[i] > self.old_ebands[nb_ebands + i] {
                    self.old_ebands[i]
                } else {
                    self.old_ebands[nb_ebands + i]
                };
            }
        }
        let mut total_bits = packet_bits;
        let mut tell = dec.tell();
        let silence = tell >= total_bits || tell == 1 && dec.decode_bit_logp(15);
        if silence {
            // Pretend we've read all the remaining bits.
            tell = packet_bits;
            dec.skip_to(tell);
        }
        let mut postfilter_gain = A::Val16::zeroed();
        let mut postfilter_pitch = 0;
        let mut postfilter_tapset = Tapset::Wide;
        if start == 0 && tell + 16 <= total_bits {
            if dec.decode_bit_logp(1) {
                let octave = dec.decode_uint(6);
                postfilter_pitch = (16 << octave) + dec.decode_bits(4 + octave) as usize - 1;
                let qg = dec.decode_bits(3);
                if dec.tell() + 2 <= total_bits {
                    postfilter_tapset = Tapset::from_symbol(dec.decode_icdf(&TAPSET_ICDF, 2));
                }
                postfilter_gain = A::postfilter_gain(qg + 1);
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
        let energy_prediction = if tell + 3 <= total_bits && dec.decode_bit_logp(3) {
            EnergyPrediction::Intra
        } else {
            EnergyPrediction::Inter
        };
        // A prediction from energies that are too high causes loud artifacts, so the energies fall
        // before the first frame after a loss.
        if energy_prediction == EnergyPrediction::Inter && self.loss_duration != 0 {
            let safety = match lm {
                0 => A::glog(1.5),
                1 => A::glog(0.5),
                _ => A::Val32::zeroed(),
            };
            let missing = 10.min(self.loss_duration >> lm);
            for c in 0..2 {
                for i in start..end {
                    let idx = c * nb_ebands + i;
                    if self.old_ebands[idx]
                        < if self.old_log_e[idx] > self.old_log_e2[idx] {
                            self.old_log_e[idx]
                        } else {
                            self.old_log_e2[idx]
                        }
                    {
                        // The energy was already falling, so it continues with the same slope.
                        let e0 = self.old_ebands[idx];
                        let e1 = self.old_log_e[idx];
                        let e2 = self.old_log_e2[idx];
                        let slope = min32(max32(e1 - e0, A::halve(e2 - e0)), A::glog(2.0));
                        let fall =
                            max32(A::Val32::zeroed(), A::multiple(1 + missing as i32, slope));
                        self.old_ebands[idx] = max32(-A::glog(20.0), e0 - fall);
                    } else {
                        self.old_ebands[idx] = min32(
                            min32(self.old_ebands[idx], self.old_log_e[idx]),
                            self.old_log_e2[idx],
                        );
                    }
                    // The energies of short frames vary more.
                    self.old_ebands[idx] -= safety;
                }
            }
        }
        let range = BandRange {
            mode,
            start,
            end,
            lm,
            channels,
        };
        unquant_coarse_energy::<A>(
            &range,
            &mut self.old_ebands[..channels * nb_ebands],
            energy_prediction,
            dec,
        );

        #[cfg(feature = "qext")]
        let mut qext_end = 0;
        #[cfg(feature = "qext")]
        let mut qext_intensity = 0;
        #[cfg(feature = "qext")]
        let mut qext_stereo_coding = StereoCoding::Joint;
        #[cfg(feature = "qext")]
        let ext_payload = qext_payload
            .filter(|payload| payload.len() <= QEXT_PAYLOAD_SIZE_CAP)
            .unwrap_or_default();
        #[cfg(feature = "qext")]
        let qext_packet_bits = 8 * ext_payload.len() as i32;
        #[cfg(feature = "qext")]
        let mut ext_dec = RangeCoder::new_decoder(ext_payload);
        #[cfg(feature = "qext")]
        let qext_mode: Option<CustomMode>;
        #[cfg(feature = "qext")]
        {
            if qext_packet_bits > 0
                && end == nb_ebands
                && (mode.fs == 48000 || mode.fs == 96000)
                && (short_mdct_size == 120 * self.qext_scale
                    || short_mdct_size == 90 * self.qext_scale)
            {
                let qext_mode_struct = mode.qext_mode();
                qext_end = if ext_dec.decode_bit_logp(1) {
                    NB_QEXT_BANDS
                } else {
                    2
                };
                if channels == 2 {
                    qext_intensity = ext_dec.decode_uint(qext_end as u32 + 1) as usize;
                    if qext_intensity != 0 && ext_dec.decode_bit_logp(1) {
                        qext_stereo_coding = StereoCoding::Dual;
                    }
                }
                let qext_energy_prediction =
                    if ext_dec.tell() + 3 <= qext_packet_bits && ext_dec.decode_bit_logp(3) {
                        EnergyPrediction::Intra
                    } else {
                        EnergyPrediction::Inter
                    };
                unquant_coarse_energy::<A>(
                    &BandRange {
                        mode: &qext_mode_struct,
                        start: 0,
                        end: qext_end,
                        ..range
                    },
                    &mut self.qext_old_band_e[..channels * NB_QEXT_BANDS],
                    qext_energy_prediction,
                    &mut ext_dec,
                );
                qext_mode = Some(qext_mode_struct);
            } else {
                qext_mode = None;
            }
        }
        #[cfg(feature = "qext")]
        let qext_range = qext_mode.as_ref().map(|mode| BandRange {
            mode,
            start: 0,
            end: qext_end,
            ..range
        });

        let mut tf_res = tf_decode(&range, block_size, dec);
        tell = dec.tell();
        let spread = if tell + 4 <= total_bits {
            Spread::from_symbol(dec.decode_icdf(&SPREAD_ICDF, 5))
        } else {
            Spread::Normal
        };
        let cap = init_caps(&range);
        let mut offsets = [0i32; 21];
        let mut dynalloc_logp = 6;
        total_bits <<= BITRES;
        tell = dec.tell_frac();
        for i in start..end {
            let bins = i32::from(ebands[i + 1]) - i32::from(ebands[i]);
            let width = (channels as i32 * bins) << lm;
            // A step of a boost has 6 bits, but at most 1 bit and at least 1/8 bit for each bin.
            let quanta = (width << BITRES).min((6 << BITRES).max(width));
            let mut dynalloc_loop_logp = dynalloc_logp;
            let mut boost = 0;
            while tell + (dynalloc_loop_logp << BITRES) < total_bits && boost < cap[i] {
                let flag = dec.decode_bit_logp(dynalloc_loop_logp as u32);
                tell = dec.tell_frac();
                if !flag {
                    break;
                }
                boost += quanta;
                total_bits -= quanta;
                dynalloc_loop_logp = 1;
            }
            offsets[i] = boost;
            if boost > 0 {
                dynalloc_logp = 2.max(dynalloc_logp - 1);
            }
        }
        let alloc_trim: i32 = if tell + ((6) << BITRES) <= total_bits {
            dec.decode_icdf(&TRIM_ICDF, 7)
        } else {
            5
        };
        let mut bits = (packet_bits << BITRES) - dec.tell_frac() - 1;
        let anti_collapse_rsv: i32 =
            if block_size == BlockSize::Short && lm >= 2 && bits >= (lm + 2) << BITRES {
                (1) << BITRES
            } else {
                0
            };
        bits -= anti_collapse_rsv;
        let mut allocation =
            compute_allocation(&range, &offsets, &cap, alloc_trim, bits, None, dec);
        unquant_fine_energy::<A>(
            &range,
            &mut self.old_ebands[..channels * nb_ebands],
            None,
            &allocation.fine_quant,
            dec,
        );

        #[cfg(feature = "qext")]
        let mut extra = {
            let qext_bits = (qext_packet_bits << BITRES) - ext_dec.tell_frac() - 1;
            compute_extra_allocation(&range, qext_range.as_ref(), None, qext_bits, &mut ext_dec)
        };
        #[cfg(feature = "qext")]
        {
            if qext_packet_bits > 0 {
                unquant_fine_energy::<A>(
                    &range,
                    &mut self.old_ebands[..channels * nb_ebands],
                    Some(&allocation.fine_quant),
                    &extra.fine_quant,
                    &mut ext_dec,
                );
            }
        }

        for c in 0..coded_channels {
            let ch_off = c * chan_stride;
            self.decode_mem
                .copy_within(ch_off + n..ch_off + chan_stride, ch_off);
        }
        let mut collapse_masks = [0u8; 42];
        let (x, band_scratch) = self.scratch.split_at_mut(channels * n);
        let phase_inversion = if self.disable_inv {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        };
        let blocks = match block_size {
            BlockSize::Long => 1,
            BlockSize::Short => 1 << lm,
        };
        let (left, right) = x.split_at_mut(n);
        quant_all_bands::<A>(
            Direction::Decode,
            mode,
            start,
            end,
            left,
            (channels == 2).then_some(right),
            &mut collapse_masks,
            &[],
            &mut allocation.pulses,
            blocks,
            spread,
            allocation.stereo_coding,
            allocation.intensity,
            &mut tf_res,
            (packet_bits << BITRES) - anti_collapse_rsv,
            allocation.balance,
            dec,
            lm,
            allocation.coded_bands,
            &mut self.rng,
            0,
            self.arch,
            phase_inversion,
            band_scratch,
            #[cfg(feature = "qext")]
            &mut ext_dec,
            #[cfg(feature = "qext")]
            &extra.pulses,
            #[cfg(feature = "qext")]
            (qext_packet_bits << BITRES),
            #[cfg(feature = "qext")]
            Some(&cap),
        );
        #[cfg(feature = "qext")]
        {
            if let Some(qext_range) = &qext_range {
                let mut qext_collapse_masks = [0u8; 2 * NB_QEXT_BANDS];
                let mut dummy_dec = RangeCoder::new_decoder(&[]);
                let zeros = [0i32; 21];
                let zeros = &zeros[..nb_ebands];
                let mut tf_res = [0i32; 21];
                let tf_res = &mut tf_res[..nb_ebands];
                let ext_balance = {
                    let mut bal = (qext_packet_bits << BITRES) - ext_dec.tell_frac();
                    for j in 0..qext_range.end {
                        bal -= extra.pulses[nb_ebands + j]
                            + channels as i32 * (extra.fine_quant[nb_ebands + j] << BITRES);
                    }
                    bal
                };
                unquant_fine_energy::<A>(
                    qext_range,
                    &mut self.qext_old_band_e[..channels * NB_QEXT_BANDS],
                    None,
                    &extra.fine_quant[nb_ebands..],
                    &mut ext_dec,
                );
                let (left, right) = x.split_at_mut(n);
                quant_all_bands::<A>(
                    Direction::Decode,
                    qext_range.mode,
                    0,
                    qext_range.end,
                    left,
                    (channels == 2).then_some(right),
                    &mut qext_collapse_masks,
                    &[],
                    &mut extra.pulses[nb_ebands..],
                    blocks,
                    spread,
                    qext_stereo_coding,
                    qext_intensity,
                    tf_res,
                    qext_packet_bits << BITRES,
                    ext_balance,
                    &mut ext_dec,
                    lm,
                    qext_range.end,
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
                    None,
                );
            }
        }

        let anti_collapse_on = anti_collapse_rsv > 0 && dec.decode_bits(1) != 0;
        #[cfg(feature = "qext")]
        {
            if qext_packet_bits > 0 {
                // The QEXT payload refined the energies already, so these bits have no effect.
                let mut dummy_old = [A::Val32::zeroed(); 2 * 21];
                unquant_energy_finalise::<A>(
                    &range,
                    &mut dummy_old[..channels * nb_ebands],
                    &allocation,
                    packet_bits - dec.tell(),
                    dec,
                );
            } else {
                unquant_energy_finalise::<A>(
                    &range,
                    &mut self.old_ebands[..channels * nb_ebands],
                    &allocation,
                    packet_bits - dec.tell(),
                    dec,
                );
            }
        }
        #[cfg(not(feature = "qext"))]
        unquant_energy_finalise::<A>(
            &range,
            &mut self.old_ebands[..channels * nb_ebands],
            &allocation,
            packet_bits - dec.tell(),
            dec,
        );
        if anti_collapse_on {
            A::anti_collapse(
                &range,
                &mut self.scratch[..channels * n],
                &collapse_masks,
                &self.old_ebands[..2 * nb_ebands],
                &self.old_log_e[..2 * nb_ebands],
                &self.old_log_e2[..2 * nb_ebands],
                &allocation.pulses,
                self.rng,
                self.arch,
            );
        }
        if silence {
            self.old_ebands[..channels * nb_ebands].fill(-A::glog(28.0));
        }
        if self.prefilter_and_fold {
            self.prefilter_and_fold(n);
        }
        let (ch0, ch1) = self.decode_mem.split_at_mut(chan_stride);
        synthesize::<A>(
            &BandRange {
                end: end.min(mode.eff_ebands as usize),
                ..range
            },
            &mut self.scratch,
            &mut ch0[out_syn_off..],
            (coded_channels == 2).then(|| &mut ch1[out_syn_off..]),
            &self.old_ebands,
            block_size,
            self.downsample,
            if silence {
                FrameContent::Silence
            } else {
                FrameContent::Bands
            },
            self.arch,
            #[cfg(feature = "qext")]
            qext_range
                .as_ref()
                .map(|range| (range, &self.qext_old_band_e)),
        );
        let spacing = mode.tap_spacing();
        for c in 0..coded_channels {
            // The output lags the input of the encoder by the overlap, so the settings of a frame
            // apply after its first 2.5 ms.
            self.postfilter_period = self.postfilter_period.max(COMBFILTER_MINPERIOD);
            self.postfilter_period_old = self.postfilter_period_old.max(COMBFILTER_MINPERIOD);
            let [old, current] = self.postfilter_taps();
            let channel = &mut self.decode_mem[c * chan_stride..(c + 1) * chan_stride];
            A::comb_filter_inplace(
                &mut channel[..out_syn_off + short_mdct_size],
                out_syn_off,
                old,
                current,
                &A::window(mode)[..overlap],
                self.arch,
                spacing,
            );
            if lm != 0 {
                A::comb_filter_inplace(
                    &mut channel[..out_syn_off + n],
                    out_syn_off + short_mdct_size,
                    current,
                    CombTaps {
                        period: postfilter_pitch,
                        gain: postfilter_gain,
                        tapset: postfilter_tapset,
                    },
                    &A::window(mode)[..overlap],
                    self.arch,
                    spacing,
                );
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
        if channels == 1 {
            self.old_ebands.copy_within(0..nb_ebands, nb_ebands);
        }
        if block_size == BlockSize::Long {
            self.old_log_e2[..2 * nb_ebands].copy_from_slice(&self.old_log_e[..2 * nb_ebands]);
            self.old_log_e[..2 * nb_ebands].copy_from_slice(&self.old_ebands[..2 * nb_ebands]);
        } else {
            for i in 0..2 * nb_ebands {
                self.old_log_e[i] = if self.old_log_e[i] < self.old_ebands[i] {
                    self.old_log_e[i]
                } else {
                    self.old_ebands[i]
                };
            }
        }
        // The background noise rises by at most 2.4 dB per second. A frame after a loss or DTX also
        // covers the time without packets, up to 400 ms.
        let max_background_increase = A::multiple(
            160.min(self.loss_duration + (1 << lm)) as i32,
            A::glog(0.001),
        );
        for i in 0..2 * nb_ebands {
            self.background_log_e[i] =
                if self.background_log_e[i] + max_background_increase < self.old_ebands[i] {
                    self.background_log_e[i] + max_background_increase
                } else {
                    self.old_ebands[i]
                };
        }
        // The next frame may code other bands.
        for c in 0..2 {
            for i in (0..start).chain(end..nb_ebands) {
                self.old_ebands[c * nb_ebands + i] = A::Val32::zeroed();
                self.old_log_e2[c * nb_ebands + i] = -A::glog(28.0);
                self.old_log_e[c * nb_ebands + i] = -A::glog(28.0);
            }
        }
        self.rng = dec.rng();
        #[cfg(feature = "qext")]
        if qext_packet_bits > 0 {
            self.rng ^= ext_dec.rng();
        }
        self.loss_duration = 0;
        self.plc_duration = 0;
        self.last_frame_type = FrameType::Normal;
        self.prefilter_and_fold = false;
        if dec.tell() > packet_bits {
            return Err(Error::InternalError);
        }
        #[cfg(feature = "qext")]
        if qext_packet_bits > 0 && ext_dec.tell() > qext_packet_bits {
            return Err(Error::InternalError);
        }
        if dec.error() {
            self.error = true;
        }
        Ok(())
    }
}

/// Returns the values [`synthesize`] needs for the spectrum of a stereo frame in `mode`.
fn spectrum_len(mode: &CustomMode) -> usize {
    ((2 * mode.short_mdct_size + 1) << mode.max_lm) - 1
}

/// Converts the TOC byte of an Opus packet to a custom header, or returns `None` without CELT.
///
/// The header has half the number of missing bands in bits 5 to 7, the base-2 logarithm of the
/// frame size in units of 2.5 ms in bits 3 and 4, and a stereo flag in bit 2.
// Upstream C: celt/celt.h:fromOpus
#[inline]
fn from_opus_header_byte(c: u8) -> Option<u8> {
    if c < 0x80 {
        None
    } else {
        Some(FROM_OPUS_TABLE[((c >> 3) - 16) as usize] | (c & 0x07))
    }
}

/// Runs [`deemphasis`] on a single channel, and returns the filter state after the last sample.
///
/// There is no downsampling and no accumulation.
// Upstream C: celt/pitch.h:celt_deemphasis
#[inline]
#[must_use]
pub fn deemphasis_mono(x: &[f32], y: &mut [f32], coef0: f32, m: f32, arch: Arch) -> f32 {
    #[cfg(feature = "simd")]
    return super::simd::deemphasis_mono(x, y, coef0, m, arch);
    #[cfg(not(feature = "simd"))]
    {
        let _ = arch;
        deemphasis_mono_scalar(x, y, coef0, m)
    }
}

/// Runs [`deemphasis_mono`] one sample at a time.
// Upstream C: celt/celt_decoder.c:celt_deemphasis_c
#[inline]
pub(crate) fn deemphasis_mono_scalar(x: &[f32], y: &mut [f32], coef0: f32, mut m: f32) -> f32 {
    for (y, &x) in y.iter_mut().zip(x) {
        let tmp = x + VERY_SMALL + m;
        m = coef0 * tmp;
        *y = tmp * (1.0 / SIG_SCALE);
    }
    m
}

/// Runs [`deemphasis`] for the special case of stereo with no downsampling and no accumulation.
///
/// This is quite common, and we can make it faster by processing both channels
/// in the same loop.
// Upstream C: celt/pitch.h:deemphasis_stereo_simple
#[inline]
pub fn deemphasis_stereo(
    ch0: &[f32],
    ch1: &[f32],
    pcm: &mut [f32],
    coef0: f32,
    mem: &mut [f32; 2],
    arch: Arch,
) {
    #[cfg(feature = "simd")]
    super::simd::deemphasis_stereo(ch0, ch1, pcm, coef0, mem, arch);
    #[cfg(not(feature = "simd"))]
    {
        let _ = arch;
        deemphasis_stereo_scalar(ch0, ch1, pcm, coef0, mem);
    }
}

/// Runs [`deemphasis_stereo`] one sample of both channels at a time.
///
/// This reduces the overhead due to the dependency loop in the IIR filter.
// Upstream C: celt/celt_decoder.c:deemphasis_stereo_simple_c
#[inline(never)] // Inlined, the loop computes the address of the second channel for every sample.
pub(crate) fn deemphasis_stereo_scalar(
    ch0: &[f32],
    ch1: &[f32],
    pcm: &mut [f32],
    coef0: f32,
    mem: &mut [f32; 2],
) {
    let mut m0: f32 = mem[0];
    let mut m1: f32 = mem[1];
    let n = ch0.len();
    let (frames, _) = pcm.as_chunks_mut::<2>();
    for ((&c0, &c1), out) in ch0.iter().zip(&ch1[..n]).zip(&mut frames[..n]) {
        // Only the second sum waits for the last sample.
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

/// Reverts the pre-emphasis of the encoder, and writes the output to the interleaved `pcm`.
///
/// Channel `c` of the input starts at `c * chan_stride` in `decode_mem`, and it has `downsample`
/// samples for each one of the output. `scratch` holds at least as many values.
// Upstream C: celt/celt_decoder.c:deemphasis
pub fn deemphasis(
    decode_mem: &[f32],
    chan_stride: usize,
    pcm: &mut [f32],
    channels: usize,
    downsample: usize,
    coef: &[f32],
    mem: &mut [f32; 2],
    output_mode: OutputMode,
    scratch: &mut [f32],
    arch: Arch,
) {
    let n = pcm.len() / channels * downsample;
    #[cfg(feature = "qext")]
    let use_custom_iir = coef.len() > 1 && coef[1] != 0.0;
    #[cfg(not(feature = "qext"))]
    let use_custom_iir = false;

    if downsample == 1 && output_mode == OutputMode::Overwrite && !use_custom_iir {
        let ch0 = &decode_mem[..n];
        if channels == 2 {
            let ch1 = &decode_mem[chan_stride..chan_stride + n];
            deemphasis_stereo(ch0, ch1, pcm, coef[0], mem, arch);
        } else {
            mem[0] = deemphasis_mono(ch0, pcm, coef[0], mem[0], arch);
        }
        return;
    }
    let scratch = &mut scratch[..n];
    let coef0: f32 = coef[0];
    for c in 0..channels {
        let mut m: f32 = mem[c];
        let x = &decode_mem[c * chan_stride..][..n];
        if use_custom_iir {
            let coef1: f32 = coef[1];
            let coef3: f32 = coef.get(3).copied().unwrap_or(0.0);
            for (out, &x) in scratch.iter_mut().zip(x) {
                let tmp: f32 = x + VERY_SMALL + m;
                m = coef0 * tmp - coef1 * x;
                *out = coef3 * tmp;
            }
        } else if downsample > 1 {
            for (out, &x) in scratch.iter_mut().zip(x) {
                let tmp: f32 = x + VERY_SMALL + m;
                m = coef0 * tmp;
                *out = tmp;
            }
        } else {
            // `OutputMode::Overwrite` returned above.
            for (frame, &x) in pcm.chunks_exact_mut(channels).zip(x) {
                let tmp: f32 = x + VERY_SMALL + m;
                m = coef0 * tmp;
                frame[c] += tmp * (1_f32 / SIG_SCALE);
            }
        }
        mem[c] = m;
        if use_custom_iir || downsample > 1 {
            let output = pcm.chunks_exact_mut(channels);
            let input = scratch.chunks_exact(downsample);
            if output_mode == OutputMode::Add {
                for (frame, x) in output.zip(input) {
                    frame[c] += x[0] * (1_f32 / SIG_SCALE);
                }
            } else {
                for (frame, x) in output.zip(input) {
                    frame[c] = x[0] * (1_f32 / SIG_SCALE);
                }
            }
        }
    }
}

/// Synthesizes a frame from the spectrum in `x`, and overwrites that spectrum.
///
/// `x` holds the bins of every channel, then a further `(1 << lm) - 1` values.
/// A mono stream is copied to two channels if `out_syn_ch1` is present, and a
/// stereo stream is downmixed to mono without it. `qext` holds the QEXT bands
/// and their log energies.
// Upstream C: celt/celt_decoder.c:celt_synthesis
pub(crate) fn synthesize<A: Celt>(
    range: &BandRange<'_>,
    x: &mut [A::Val32],
    out_syn_ch0: &mut [A::Val32],
    out_syn_ch1: Option<&mut [A::Val32]>,
    old_band_e: &[A::Val32],
    block_size: BlockSize,
    downsample: usize,
    content: FrameContent,
    arch: Arch,
    #[cfg(feature = "qext")] qext: Option<(&BandRange<'_>, &[A::Val32; 2 * NB_QEXT_BANDS])>,
) {
    let &BandRange {
        mode,
        start,
        end,
        lm,
        channels,
    } = range;
    let overlap = mode.overlap;
    let short_mdct_size = mode.short_mdct_size;
    let n = short_mdct_size << lm;
    let m_stride = 1 << lm;
    let (blocks, nb, shift) = match block_size {
        BlockSize::Short => (m_stride, short_mdct_size, mode.max_lm),
        BlockSize::Long => (1, n, mode.max_lm - lm as usize),
    };
    let mdct_sub_len = (mode.mdct.n >> shift) / 2;
    // Nothing reads the normalized spectrum afterwards, so its bands are scaled in place.
    for c in 0..channels {
        let freq = &mut x[c * n..(c + 1) * n];
        if content == FrameContent::Silence {
            freq.fill(A::Val32::zeroed());
            continue;
        }
        #[cfg(feature = "qext")]
        let freq = if let Some((qext_range, qext_band_log_e)) = qext {
            let qext_mode = qext_range.mode;
            let qext_end = if mode.fs == 96000 { qext_range.end } else { 2 };
            A::denormalise_bands(
                qext_mode,
                freq,
                &qext_band_log_e[c * NB_QEXT_BANDS..(c + 1) * NB_QEXT_BANDS],
                0..qext_end,
                m_stride,
                downsample,
            );
            // The mode's own bands end where the QEXT bands start.
            &mut freq[..m_stride * qext_mode.ebands[0] as usize]
        } else {
            freq
        };
        A::denormalise_bands(
            mode,
            freq,
            &old_band_e[c * mode.nb_ebands..(c + 1) * mode.nb_ebands],
            start..end,
            m_stride,
            downsample,
        );
    }
    let inverse_mdct = |freq: &[A::Val32], out_syn: &mut [A::Val32]| {
        for b in 0..blocks {
            A::inverse_mdct(
                mode,
                &freq[b..b + mdct_sub_len * blocks],
                &mut out_syn[nb * b..nb * b + mdct_sub_len + overlap],
                shift,
                blocks,
                arch,
            );
        }
        for sample in &mut out_syn[..n] {
            *sample = A::saturate_signal(*sample);
        }
    };
    match out_syn_ch1 {
        Some(out_syn_ch1) => {
            let second = if channels == 2 { &x[n..] } else { &*x };
            inverse_mdct(x, out_syn_ch0);
            inverse_mdct(second, out_syn_ch1);
        }
        None => {
            if channels == 2 {
                let (left, right) = x.split_at_mut(n);
                for (l, &r) in left.iter_mut().zip(&*right) {
                    *l = A::halve(*l) + A::halve(r);
                }
            }
            inverse_mdct(x, out_syn_ch0);
        }
    }
}

#[cfg(all(test, feature = "qext"))]
mod tests {
    use super::*;
    use crate::celt::mode::CustomMode;

    type Decoder = super::Decoder;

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
    fn deemphasis_is_silent_where_a_sample_cancels_the_filter() {
        for (coef, output_mode) in [
            ([0.85, 0.0, 0.0, 0.0], OutputMode::Add),
            ([0.85, 0.1, 0.0, 0.5], OutputMode::Overwrite),
        ] {
            let filtered: f32 = coef[0] - coef[1];
            let mut pcm = [0.0; 2];
            deemphasis(
                &[1.0, -filtered],
                2,
                &mut pcm,
                1,
                1,
                &coef,
                &mut [0.0; 2],
                output_mode,
                &mut [f32::NAN; 2],
                Arch::Scalar,
            );
            assert_eq!(pcm[1], 0.0, "{output_mode:?}, {coef:?}");
        }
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
            &mut pcm,
            1,
            1,
            &coef,
            &mut mem,
            OutputMode::Overwrite,
            &mut [f32::NAN; 4],
            Arch::Scalar,
        );

        let mut m = 0.0f32;
        let mut expected = [0.0f32; 4];
        for (i, &xi) in x.iter().enumerate() {
            let tmp = xi + VERY_SMALL + m;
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
