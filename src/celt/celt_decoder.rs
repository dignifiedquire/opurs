//! CELT decoder.
//!
//! Upstream C: `celt/celt_decoder.c`

use crate::celt::bands::{
    anti_collapse, celt_lcg_rand, denormalise_bands, quant_all_bands, SPREAD_NORMAL,
};
use crate::celt::celt_lpc::{_celt_autocorr, _celt_lpc, celt_fir_c, celt_iir, LPC_ORDER};
use crate::celt::common::{
    comb_filter, comb_filter_inplace, init_caps, resampling_factor, COMBFILTER_MINPERIOD,
    SPREAD_ICDF, TAPSET_ICDF, TF_SELECT_TABLE, TRIM_ICDF,
};
use crate::celt::entcode::{ec_get_error, ec_tell, ec_tell_frac, BITRES};
use crate::celt::entdec::{
    ec_dec_bit_logp, ec_dec_bits, ec_dec_icdf, ec_dec_init, ec_dec_uint, EcDec,
};
use crate::celt::float_cast::{float2int, float2int16};
use crate::celt::mathops::celt_sqrt;
use crate::celt::mdct::mdct_backward;
#[cfg(feature = "qext")]
use crate::celt::modes::data_96000::QEXT_EXTENSION_ID;
use crate::celt::modes::{opus_custom_mode_create, OpusCustomMode, MAX_PERIOD};
use crate::celt::pitch;
use crate::celt::quant_bands::{
    unquant_coarse_energy, unquant_energy_finalise, unquant_fine_energy,
};
use crate::celt::rate::clt_compute_allocation;
use crate::celt::vq::renormalise_vector;

use crate::arch::{opus_select_arch, Arch};
use crate::error::ErrorCode;
use crate::opus::opus_defines::{
    OPUS_BAD_ARG, OPUS_BUFFER_TOO_SMALL, OPUS_INTERNAL_ERROR, OPUS_INVALID_PACKET,
};

const Q15ONE: f32 = 1.0;
const VERY_SMALL: f32 = 1e-30;
const CELT_SIG_SCALE: f32 = 32768.0;

#[derive(Copy, Clone)]
#[repr(C)]
pub struct OpusCustomDecoder {
    // TODO: a lot of the stuff from the mode should become constants
    // we only have one "opus custom mode" after all
    pub(crate) mode: &'static OpusCustomMode,
    pub(crate) overlap: usize,
    pub(crate) channels: usize,
    pub(crate) stream_channels: usize,
    pub(crate) downsample: i32,
    pub(crate) start: i32,
    pub(crate) end: i32,
    pub(crate) signalling: i32,
    pub(crate) disable_inv: i32,
    pub(crate) complexity: i32,
    pub(crate) arch: Arch,
    pub(crate) rng: u32,
    pub(crate) error: i32,
    pub(crate) last_pitch_index: i32,
    pub(crate) loss_duration: i32,
    pub(crate) plc_duration: i32,
    pub(crate) last_frame_type: i32,
    pub(crate) skip_plc: i32,
    pub(crate) postfilter_period: i32,
    pub(crate) postfilter_period_old: i32,
    pub(crate) postfilter_gain: f32,
    pub(crate) postfilter_gain_old: f32,
    pub(crate) postfilter_tapset: i32,
    pub(crate) postfilter_tapset_old: i32,
    pub(crate) prefilter_and_fold: i32,
    pub(crate) preemph_mem_d: [f32; 2],
    /// 16 kHz neural PLC output not yet resampled.
    #[cfg(feature = "deep-plc")]
    pub(crate) plc_pcm: [i16; PLC_UPDATE_SAMPLES],
    #[cfg(feature = "deep-plc")]
    pub(crate) plc_fill: usize,
    #[cfg(feature = "deep-plc")]
    pub(crate) plc_preemphasis_mem: f32,

    pub(crate) decode_mem: [f32; 2 * (2 * DECODE_BUFFER_SIZE + 240)], /* Size = channels*(QEXT_SCALE(DECODE_BUFFER_SIZE)+mode->overlap), max qext_scale=2, overlap=240 */
    pub(crate) lpc: [f32; 2 * LPC_ORDER], /* Size = channels*LPC_ORDER */
    pub(crate) old_ebands: [f32; 2 * 21], /* Size = 2*mode->nb_ebands */
    pub(crate) old_log_e: [f32; 2 * 21],  /* Size = 2*mode->nb_ebands */
    pub(crate) old_log_e2: [f32; 2 * 21], /* Size = 2*mode->nb_ebands */
    pub(crate) background_log_e: [f32; 2 * 21], /* Size = 2*mode->nb_ebands */
    /// QEXT: scaling factor (1 for 48 kHz, 2 for 96 kHz)
    #[cfg(feature = "qext")]
    pub(crate) qext_scale: i32,
    /// QEXT: old band energies for extension bands
    #[cfg(feature = "qext")]
    pub(crate) qext_old_band_e: [f32; 2 * crate::celt::modes::data_96000::NB_QEXT_BANDS],
}

#[cfg(feature = "qext")]
#[inline]
fn qext_scale_for_mode(mode: &OpusCustomMode) -> i32 {
    if mode.fs == 96000 && (mode.short_mdct_size == 240 || mode.short_mdct_size == 180) {
        2
    } else {
        1
    }
}

#[cfg(feature = "qext")]
#[inline]
fn qext_trace_enabled() -> bool {
    std::env::var_os("OPURS_QEXT_TRACE").is_some()
}

#[cfg(feature = "qext")]
#[inline]
fn qext_hash_slice(x: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &v in x {
        for b in v.to_ne_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

pub const PLC_PITCH_LAG_MAX: i32 = 720;
pub const PLC_PITCH_LAG_MIN: i32 = 100;
pub const DECODE_BUFFER_SIZE: usize = 2048;
const FROM_OPUS_TABLE: [u8; 16] = [
    0x80, 0x88, 0x90, 0x98, 0x40, 0x48, 0x50, 0x58, 0x20, 0x28, 0x30, 0x38, 0x00, 0x08, 0x10, 0x18,
];

/// Returns `x` unchanged, as upstream's float `SATURATE` does.
#[inline]
fn saturate_sig(x: f32) -> f32 {
    x
}

#[inline]
fn should_convert_custom_signalling_header(mode: &OpusCustomMode) -> bool {
    #[cfg(feature = "qext")]
    {
        let _ = mode;
        true
    }
    #[cfg(not(feature = "qext"))]
    {
        mode.fs == 48000 && mode.short_mdct_size == 120
    }
}

#[inline]
fn from_opus_header_byte(c: u8) -> Option<u8> {
    if c < 0x80 {
        None
    } else {
        Some(FROM_OPUS_TABLE[((c >> 3) - 16) as usize] | (c & 0x07))
    }
}

#[inline]
fn decoder_qext_scale(st: &OpusCustomDecoder) -> i32 {
    #[cfg(feature = "qext")]
    {
        st.qext_scale
    }
    #[cfg(not(feature = "qext"))]
    {
        let _ = st;
        1
    }
}

#[inline]
fn decoder_buffer_size(st: &OpusCustomDecoder) -> usize {
    DECODE_BUFFER_SIZE * decoder_qext_scale(st) as usize
}

#[inline]
fn decoder_max_period(st: &OpusCustomDecoder) -> i32 {
    MAX_PERIOD * decoder_qext_scale(st)
}

const FRAME_NONE: i32 = 0;
const FRAME_NORMAL: i32 = 1;
const FRAME_PLC_NOISE: i32 = 2;
const FRAME_PLC_PERIODIC: i32 = 3;
#[cfg(feature = "deep-plc")]
const FRAME_PLC_NEURAL: i32 = 4;
#[cfg(feature = "deep-plc")]
const FRAME_DRED: i32 = 5;

/// 10 ms frames of 16 kHz audio fed to the neural PLC when it takes over.
#[cfg(feature = "deep-plc")]
const PLC_UPDATE_FRAMES: usize = 4;
#[cfg(feature = "deep-plc")]
const PLC_UPDATE_SAMPLES: usize = PLC_UPDATE_FRAMES * crate::dnn::freq::FRAME_SIZE;
#[cfg(feature = "deep-plc")]
const SINC_ORDER: usize = 48;
/// The 3:1 resampling filter between 48 kHz and 16 kHz.
///
/// Upstream C: celt/celt_decoder.c:sinc_filter
#[cfg(feature = "deep-plc")]
#[allow(clippy::excessive_precision)]
const SINC_FILTER: [f32; SINC_ORDER + 1] = [
    4.2931e-05,
    -0.000190293,
    -0.000816132,
    -0.000637162,
    0.00141662,
    0.00354764,
    0.00184368,
    -0.00428274,
    -0.00856105,
    -0.0034003,
    0.00930201,
    0.0159616,
    0.00489785,
    -0.0169649,
    -0.0259484,
    -0.00596856,
    0.0286551,
    0.0405872,
    0.00649994,
    -0.0509284,
    -0.0716655,
    -0.00665212,
    0.134336,
    0.278927,
    0.339995,
    0.278927,
    0.134336,
    -0.00665212,
    -0.0716655,
    -0.0509284,
    0.00649994,
    0.0405872,
    0.0286551,
    -0.00596856,
    -0.0259484,
    -0.0169649,
    0.00489785,
    0.0159616,
    0.00930201,
    -0.0034003,
    -0.00856105,
    -0.00428274,
    0.00184368,
    0.00354764,
    0.00141662,
    -0.000637162,
    -0.000816132,
    -0.000190293,
    4.2931e-05,
];

/// Make basic checks on the CELT state to ensure we don't end up writing all
/// over memory.
///
/// Upstream C: celt/celt_decoder.c:validate_celt_decoder
pub fn validate_celt_decoder(st: &OpusCustomDecoder) {
    #[cfg(feature = "qext")]
    debug_assert!(st.mode.fs == 48000 || st.mode.fs == 96000);
    #[cfg(not(feature = "qext"))]
    debug_assert_eq!(st.mode.fs, 48000);
    debug_assert_eq!(st.overlap, st.mode.overlap);
    debug_assert!(st.channels == 1 || st.channels == 2);
    debug_assert!(st.stream_channels == 1 || st.stream_channels == 2);
    debug_assert!(st.downsample > 0);
    debug_assert!(st.start == 0 || st.start == 17);
    debug_assert!(st.start < st.end);
    debug_assert!(st.end <= st.mode.eff_ebands);
    // arch is now an enum — no range check needed
    debug_assert!(st.last_pitch_index <= PLC_PITCH_LAG_MAX * decoder_qext_scale(st));
    debug_assert!(
        st.last_pitch_index >= PLC_PITCH_LAG_MIN * decoder_qext_scale(st)
            || st.last_pitch_index == 0
    );
    let max_period = decoder_max_period(st);
    debug_assert!(st.postfilter_period < max_period);
    debug_assert!(st.postfilter_period >= 15 || st.postfilter_period == 0);
    debug_assert!(st.postfilter_period_old < max_period);
    debug_assert!(st.postfilter_period_old >= 15 || st.postfilter_period_old == 0);
    debug_assert!(st.postfilter_tapset <= 2);
    debug_assert!(st.postfilter_tapset >= 0);
    debug_assert!(st.postfilter_tapset_old <= 2);
    debug_assert!(st.postfilter_tapset_old >= 0);
}

/// Initialize a CELT decoder in the standard Opus configuration and derive the
/// output downsampling factor from the caller sample rate.
///
/// Upstream C: celt/celt_decoder.c:celt_decoder_init
pub fn celt_decoder_init(sampling_rate: i32, channels: usize) -> Result<OpusCustomDecoder, i32> {
    #[cfg(feature = "qext")]
    let (mode, downsample) = if sampling_rate == 96000 {
        (opus_custom_mode_create(96000, 1920).unwrap(), 1)
    } else {
        (
            opus_custom_mode_create(48000, 960).unwrap(),
            resampling_factor(sampling_rate),
        )
    };
    #[cfg(not(feature = "qext"))]
    let (mode, downsample) = (
        opus_custom_mode_create(48000, 960).unwrap(),
        resampling_factor(sampling_rate),
    );
    let mut st = opus_custom_decoder_init(mode, channels)?;
    st.downsample = downsample;
    if st.downsample == 0 {
        return Err(OPUS_BAD_ARG);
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
fn opus_custom_decoder_init(
    mode: &'static OpusCustomMode,
    channels: usize,
) -> Result<OpusCustomDecoder, i32> {
    if channels > 2 {
        return Err(OPUS_BAD_ARG);
    }
    #[cfg(feature = "qext")]
    let qext_scale = qext_scale_for_mode(mode);

    let mut st = OpusCustomDecoder {
        mode,
        overlap: mode.overlap,
        channels,
        stream_channels: channels,
        downsample: 1,
        start: 0,
        end: mode.eff_ebands,
        signalling: 1,
        disable_inv: (channels == 1) as i32,
        complexity: 0,
        arch: opus_select_arch(),

        rng: 0,
        error: 0,
        last_pitch_index: 0,
        loss_duration: 0,
        plc_duration: 0,
        last_frame_type: FRAME_NONE,
        skip_plc: 0,
        postfilter_period: 0,
        postfilter_period_old: 0,
        postfilter_gain: 0.0,
        postfilter_gain_old: 0.0,
        postfilter_tapset: 0,
        postfilter_tapset_old: 0,
        prefilter_and_fold: 0,
        preemph_mem_d: [0.0; 2],
        #[cfg(feature = "deep-plc")]
        plc_pcm: [0; PLC_UPDATE_SAMPLES],
        #[cfg(feature = "deep-plc")]
        plc_fill: 0,
        #[cfg(feature = "deep-plc")]
        plc_preemphasis_mem: 0.0,

        decode_mem: [0.0; 2 * (2 * DECODE_BUFFER_SIZE + 240)],
        lpc: [0.0; 2 * LPC_ORDER],
        old_ebands: [0.0; 2 * 21],
        old_log_e: [0.0; 2 * 21],
        old_log_e2: [0.0; 2 * 21],
        background_log_e: [0.0; 2 * 21],
        #[cfg(feature = "qext")]
        qext_scale,
        #[cfg(feature = "qext")]
        qext_old_band_e: [0.0; 2 * crate::celt::modes::data_96000::NB_QEXT_BANDS],
    };

    st.reset();

    Ok(st)
}

impl OpusCustomDecoder {
    /// Upstream C: celt/celt_decoder.c:celt_decoder_init
    pub fn new(sampling_rate: i32, channels: usize, arch: Arch) -> Result<Self, i32> {
        let mut st = celt_decoder_init(sampling_rate, channels)?;
        st.arch = arch;
        Ok(st)
    }

    /// Reset the decoder state to initial defaults.
    ///
    /// Zeros all transient state fields (rng, error, postfilter, decode memory,
    /// LPC, band energies, etc.) while preserving configuration fields (mode,
    /// channels, overlap, downsample, start, end, signalling, disable_inv, arch).
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decoder_ctl (OPUS_RESET_STATE path)
    pub fn reset(&mut self) {
        self.rng = 0;
        self.error = 0;
        self.last_pitch_index = 0;
        self.loss_duration = 0;
        self.plc_duration = 0;
        self.last_frame_type = FRAME_NONE;
        self.skip_plc = 1;
        self.postfilter_period = 0;
        self.postfilter_period_old = 0;
        self.postfilter_gain = 0.0;
        self.postfilter_gain_old = 0.0;
        self.postfilter_tapset = 0;
        self.postfilter_tapset_old = 0;
        self.prefilter_and_fold = 0;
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

    /// Decode compressed CELT into interleaved `i16` PCM.
    ///
    /// Returns number of decoded samples per channel on success.
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decode
    pub fn decode(
        &mut self,
        data: &[u8],
        pcm: &mut [i16],
        frame_size: i32,
    ) -> Result<usize, ErrorCode> {
        if frame_size <= 0 {
            return Err(ErrorCode::BadArg);
        }
        let channels = self.channels;
        let required = match (frame_size as usize).checked_mul(channels) {
            Some(v) => v,
            None => return Err(ErrorCode::BadArg),
        };
        if pcm.len() < required {
            return Err(ErrorCode::BadArg);
        }
        let mut out = vec![0.0f32; required];
        let packet = if data.is_empty() { None } else { Some(data) };
        let ret = celt_decode_with_ec(
            self,
            packet,
            &mut out[..required],
            frame_size,
            None,
            0,
            #[cfg(feature = "deep-plc")]
            None,
            #[cfg(feature = "qext")]
            None,
        );
        if ret < 0 {
            Err(ErrorCode::from(ret))
        } else {
            // Upstream converts each sample with `RES2INT16`, never the SIMD batch conversion.
            let n = ret as usize * channels;
            for (sample, &x) in pcm[..n].iter_mut().zip(&out[..n]) {
                *sample = float2int16(x);
            }
            Ok(ret as usize)
        }
    }

    /// Decode compressed CELT into interleaved `f32` PCM.
    ///
    /// Returns number of decoded samples per channel on success.
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decode_float
    pub fn decode_float(
        &mut self,
        data: &[u8],
        pcm: &mut [f32],
        frame_size: i32,
    ) -> Result<usize, ErrorCode> {
        if frame_size <= 0 {
            return Err(ErrorCode::BadArg);
        }
        let channels = self.channels;
        let required = match (frame_size as usize).checked_mul(channels) {
            Some(v) => v,
            None => return Err(ErrorCode::BadArg),
        };
        if pcm.len() < required {
            return Err(ErrorCode::BadArg);
        }
        let packet = if data.is_empty() { None } else { Some(data) };
        let ret = celt_decode_with_ec(
            self,
            packet,
            &mut pcm[..required],
            frame_size,
            None,
            0,
            #[cfg(feature = "deep-plc")]
            None,
            #[cfg(feature = "qext")]
            None,
        );
        if ret < 0 {
            Err(ErrorCode::from(ret))
        } else {
            Ok(ret as usize)
        }
    }

    /// Decode compressed CELT into interleaved 24-bit `i32` PCM.
    ///
    /// Returns number of decoded samples per channel on success.
    ///
    /// Upstream C: celt/celt_decoder.c:opus_custom_decode24
    pub fn decode24(
        &mut self,
        data: &[u8],
        pcm: &mut [i32],
        frame_size: i32,
    ) -> Result<usize, ErrorCode> {
        if frame_size <= 0 {
            return Err(ErrorCode::BadArg);
        }
        let channels = self.channels;
        let required = match (frame_size as usize).checked_mul(channels) {
            Some(v) => v,
            None => return Err(ErrorCode::BadArg),
        };
        if pcm.len() < required {
            return Err(ErrorCode::BadArg);
        }
        let mut out = vec![0.0f32; required];
        let packet = if data.is_empty() { None } else { Some(data) };
        let ret = celt_decode_with_ec(
            self,
            packet,
            &mut out[..required],
            frame_size,
            None,
            0,
            #[cfg(feature = "deep-plc")]
            None,
            #[cfg(feature = "qext")]
            None,
        );
        if ret < 0 {
            Err(ErrorCode::from(ret))
        } else {
            for i in 0..(ret as usize * channels) {
                pcm[i] = float2int(32768.0f32 * 256.0f32 * out[i]);
            }
            Ok(ret as usize)
        }
    }

    pub fn set_signalling(&mut self, signalling: i32) {
        self.signalling = signalling;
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
        let tmp0: f32 = saturate_sig(c0 + VERY_SMALL + m0);
        let tmp1: f32 = saturate_sig(c1 + VERY_SMALL + m1);
        m0 = coef0 * tmp0;
        m1 = coef0 * tmp1;
        out[0] = tmp0 * (1_f32 / CELT_SIG_SCALE);
        out[1] = tmp1 * (1_f32 / CELT_SIG_SCALE);
    }
    mem[0] = m0;
    mem[1] = m1;
}
/// Upstream C: celt/celt_decoder.c:deemphasis
#[inline]
fn deemphasis(
    in_channels: &[&[f32]],
    pcm: &mut [f32],
    n_i32: i32,
    channels: i32,
    downsample: i32,
    coef: &[f32],
    mem: &mut [f32],
    accum: i32,
) {
    let mut apply_downsampling: i32 = 0;
    #[cfg(feature = "qext")]
    let use_custom_iir = coef.len() > 1 && coef[1] != 0.0;
    #[cfg(not(feature = "qext"))]
    let use_custom_iir = false;

    if downsample == 1 && channels == 2 && accum == 0 && !use_custom_iir {
        deemphasis_stereo_simple(
            in_channels[0],
            in_channels[1],
            pcm,
            n_i32,
            coef[0],
            mem.try_into().unwrap(),
        );
        return;
    }
    // n_i32 max is 1920 (QEXT 96kHz).
    const MAX_SCRATCH: usize = 1920;
    debug_assert!((n_i32 as usize) <= MAX_SCRATCH);
    let mut scratch = [0.0f32; MAX_SCRATCH];
    let coef0: f32 = coef[0];
    let n_down: i32 = n_i32 / downsample;
    let mut c = 0;
    loop {
        let mut j: i32;
        let mut m: f32 = mem[c as usize];
        let x = in_channels[c as usize];
        #[cfg(feature = "qext")]
        if use_custom_iir {
            let coef1: f32 = coef[1];
            let coef3: f32 = coef.get(3).copied().unwrap_or(0.0);
            j = 0;
            while j < n_i32 {
                let tmp: f32 = saturate_sig(x[j as usize] + m + VERY_SMALL);
                m = coef0 * tmp - coef1 * x[j as usize];
                scratch[j as usize] = coef3 * tmp;
                j += 1;
            }
            apply_downsampling = 1;
        } else if downsample > 1 {
            j = 0;
            while j < n_i32 {
                let tmp: f32 = saturate_sig(x[j as usize] + VERY_SMALL + m);
                m = coef0 * tmp;
                scratch[j as usize] = tmp;
                j += 1;
            }
            apply_downsampling = 1;
        } else if accum != 0 {
            j = 0;
            while j < n_i32 {
                let tmp: f32 = saturate_sig(x[j as usize] + m + VERY_SMALL);
                m = coef0 * tmp;
                pcm[(c + j * channels) as usize] += tmp * (1_f32 / CELT_SIG_SCALE);
                j += 1;
            }
        } else {
            j = 0;
            while j < n_i32 {
                let tmp_0: f32 = saturate_sig(x[j as usize] + VERY_SMALL + m);
                m = coef0 * tmp_0;
                pcm[(c + j * channels) as usize] = tmp_0 * (1_f32 / CELT_SIG_SCALE);
                j += 1;
            }
        }
        #[cfg(not(feature = "qext"))]
        if downsample > 1 {
            j = 0;
            while j < n_i32 {
                let tmp: f32 = saturate_sig(x[j as usize] + VERY_SMALL + m);
                m = coef0 * tmp;
                scratch[j as usize] = tmp;
                j += 1;
            }
            apply_downsampling = 1;
        } else if accum != 0 {
            j = 0;
            while j < n_i32 {
                let tmp: f32 = saturate_sig(x[j as usize] + m + VERY_SMALL);
                m = coef0 * tmp;
                pcm[(c + j * channels) as usize] += tmp * (1_f32 / CELT_SIG_SCALE);
                j += 1;
            }
        } else {
            j = 0;
            while j < n_i32 {
                let tmp_0: f32 = saturate_sig(x[j as usize] + VERY_SMALL + m);
                m = coef0 * tmp_0;
                pcm[(c + j * channels) as usize] = tmp_0 * (1_f32 / CELT_SIG_SCALE);
                j += 1;
            }
        }
        mem[c as usize] = m;
        if apply_downsampling != 0 {
            if accum != 0 {
                j = 0;
                while j < n_down {
                    pcm[(c + j * channels) as usize] +=
                        scratch[(j * downsample) as usize] * (1_f32 / CELT_SIG_SCALE);
                    j += 1;
                }
            } else {
                j = 0;
                while j < n_down {
                    pcm[(c + j * channels) as usize] =
                        scratch[(j * downsample) as usize] * (1_f32 / CELT_SIG_SCALE);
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
/// Upstream C: celt/celt_decoder.c:celt_synthesis
#[allow(clippy::too_many_arguments)]
fn celt_synthesis(
    mode: &OpusCustomMode,
    x: &[f32],
    out_syn_ch0: &mut [f32],
    out_syn_ch1: &mut [f32],
    old_band_e: &[f32],
    start: i32,
    eff_end: i32,
    channels: i32,
    coded_channels: i32,
    is_transient: i32,
    lm: i32,
    downsample: i32,
    silence: i32,
    _arch: Arch,
    #[cfg(feature = "qext")] qext_mode: Option<&OpusCustomMode>,
    #[cfg(feature = "qext")] qext_band_log_e: &[f32],
    #[cfg(feature = "qext")] mut qext_end: i32,
) {
    let mut b: i32;
    let blocks: i32;
    let nb: i32;
    let shift: i32;
    let overlap = mode.overlap as i32;
    let nb_ebands = mode.nb_ebands as i32;
    let n_i32 = mode.short_mdct_size << lm;
    let n = n_i32 as usize;
    let m_stride: i32 = (1) << lm;
    #[cfg(feature = "qext")]
    let qext_stride = crate::celt::modes::data_96000::NB_QEXT_BANDS;
    #[cfg(feature = "qext")]
    let synth_trace = qext_trace_enabled() && qext_mode.is_some();
    #[cfg(feature = "qext")]
    if mode.fs != 96000 {
        qext_end = 2;
    }
    // Allocate n_i32 + m_stride - 1 elements so that strided mdct_backward calls
    // can form slices freq[b..b + n2*blocks] for b in 0..blocks without going
    // out of bounds. The extra elements are never read (stride skips them).
    // Max: n_i32=1920 (QEXT 96kHz) + m_stride-1=7 = 1927.
    const MAX_FREQ: usize = 1928;
    debug_assert!(n + m_stride as usize - 1 <= MAX_FREQ);
    let mut freq = [0.0f32; MAX_FREQ];
    if is_transient != 0 {
        blocks = m_stride;
        nb = mode.short_mdct_size;
        shift = mode.max_lm;
    } else {
        blocks = 1;
        nb = mode.short_mdct_size << lm;
        shift = mode.max_lm - lm;
    }
    let mdct_sub_len = (mode.mdct.n >> shift as usize) / 2;
    let overlap_u = overlap as usize;
    if coded_channels == 2 && channels == 1 {
        denormalise_bands(
            mode,
            &x[..(channels * n_i32) as usize],
            &mut freq,
            &old_band_e[..(channels * nb_ebands) as usize],
            start,
            eff_end,
            m_stride,
            downsample,
            silence,
        );
        #[cfg(feature = "qext")]
        if let Some(qm) = qext_mode {
            denormalise_bands(
                qm,
                &x[..n],
                &mut freq,
                &qext_band_log_e[..qext_stride],
                0,
                qext_end,
                m_stride,
                downsample,
                silence,
            );
        }
        // Use a temporary array for freq2 instead of borrowing out_syn_ch1
        let mut freq2 = [0.0f32; MAX_FREQ];
        freq2[..n].copy_from_slice(&freq[..n]);
        b = 0;
        while b < blocks {
            let bu = b as usize;
            mdct_backward(
                &mode.mdct,
                &freq2[bu..bu + mdct_sub_len * blocks as usize],
                &mut out_syn_ch0[nb as usize * bu..nb as usize * bu + mdct_sub_len + overlap_u],
                mode.window,
                overlap_u,
                shift as usize,
                blocks as usize,
            );
            b += 1;
        }
        b = 0;
        while b < blocks {
            let bu = b as usize;
            mdct_backward(
                &mode.mdct,
                &freq[bu..bu + mdct_sub_len * blocks as usize],
                &mut out_syn_ch1[nb as usize * bu..nb as usize * bu + mdct_sub_len + overlap_u],
                mode.window,
                overlap_u,
                shift as usize,
                blocks as usize,
            );
            b += 1;
        }
    } else if coded_channels == 1 && channels == 2 {
        denormalise_bands(
            mode,
            &x[..(channels * n_i32) as usize],
            &mut freq,
            &old_band_e[..(channels * nb_ebands) as usize],
            start,
            eff_end,
            m_stride,
            downsample,
            silence,
        );
        // freq2 for the second channel
        let mut freq2 = [0.0f32; MAX_FREQ];
        denormalise_bands(
            mode,
            &x[n..2 * n],
            &mut freq2,
            &old_band_e[nb_ebands as usize..2 * nb_ebands as usize],
            start,
            eff_end,
            m_stride,
            downsample,
            silence,
        );
        #[cfg(feature = "qext")]
        if let Some(qm) = qext_mode {
            denormalise_bands(
                qm,
                &x[..n],
                &mut freq,
                &qext_band_log_e[..qext_stride],
                0,
                qext_end,
                m_stride,
                downsample,
                silence,
            );
            denormalise_bands(
                qm,
                &x[n..2 * n],
                &mut freq2,
                &qext_band_log_e[qext_stride..2 * qext_stride],
                0,
                qext_end,
                m_stride,
                downsample,
                silence,
            );
        }
        let mut i = 0;
        while i < n {
            freq[i] = 0.5f32 * freq[i] + 0.5f32 * freq2[i];
            i += 1;
        }
        b = 0;
        while b < blocks {
            let bu = b as usize;
            mdct_backward(
                &mode.mdct,
                &freq[bu..bu + mdct_sub_len * blocks as usize],
                &mut out_syn_ch0[nb as usize * bu..nb as usize * bu + mdct_sub_len + overlap_u],
                mode.window,
                overlap_u,
                shift as usize,
                blocks as usize,
            );
            b += 1;
        }
    } else {
        // coded_channels==channels case (mono or stereo matching)
        // Process channel 0
        denormalise_bands(
            mode,
            &x[..n],
            &mut freq,
            &old_band_e[..nb_ebands as usize],
            start,
            eff_end,
            m_stride,
            downsample,
            silence,
        );
        #[cfg(feature = "qext")]
        if synth_trace {
            eprintln!(
                "[rust synth] ch0 base_h={:016x}",
                qext_hash_slice(&freq[..n])
            );
        }
        #[cfg(feature = "qext")]
        if let Some(qm) = qext_mode {
            denormalise_bands(
                qm,
                &x[..n],
                &mut freq,
                &qext_band_log_e[..qext_stride],
                0,
                qext_end,
                m_stride,
                downsample,
                silence,
            );
            if synth_trace {
                eprintln!(
                    "[rust synth] ch0 qext_h={:016x}",
                    qext_hash_slice(&freq[..n])
                );
            }
        }
        b = 0;
        while b < blocks {
            let bu = b as usize;
            mdct_backward(
                &mode.mdct,
                &freq[bu..bu + mdct_sub_len * blocks as usize],
                &mut out_syn_ch0[nb as usize * bu..nb as usize * bu + mdct_sub_len + overlap_u],
                mode.window,
                overlap_u,
                shift as usize,
                blocks as usize,
            );
            b += 1;
        }
        #[cfg(feature = "qext")]
        if synth_trace {
            eprintln!(
                "[rust synth] ch0 out_h={:016x}",
                qext_hash_slice(&out_syn_ch0[..n])
            );
        }
        // Process channel 1 (if stereo)
        if coded_channels >= 2 {
            denormalise_bands(
                mode,
                &x[n..2 * n],
                &mut freq,
                &old_band_e[nb_ebands as usize..2 * nb_ebands as usize],
                start,
                eff_end,
                m_stride,
                downsample,
                silence,
            );
            #[cfg(feature = "qext")]
            if synth_trace {
                eprintln!(
                    "[rust synth] ch1 base_h={:016x}",
                    qext_hash_slice(&freq[..n])
                );
            }
            #[cfg(feature = "qext")]
            if let Some(qm) = qext_mode {
                denormalise_bands(
                    qm,
                    &x[n..2 * n],
                    &mut freq,
                    &qext_band_log_e[qext_stride..2 * qext_stride],
                    0,
                    qext_end,
                    m_stride,
                    downsample,
                    silence,
                );
                if synth_trace {
                    eprintln!(
                        "[rust synth] ch1 qext_h={:016x}",
                        qext_hash_slice(&freq[..n])
                    );
                }
            }
            b = 0;
            while b < blocks {
                let bu = b as usize;
                mdct_backward(
                    &mode.mdct,
                    &freq[bu..bu + mdct_sub_len * blocks as usize],
                    &mut out_syn_ch1[nb as usize * bu..nb as usize * bu + mdct_sub_len + overlap_u],
                    mode.window,
                    overlap_u,
                    shift as usize,
                    blocks as usize,
                );
                b += 1;
            }
            #[cfg(feature = "qext")]
            if synth_trace {
                eprintln!(
                    "[rust synth] ch1 out_h={:016x}",
                    qext_hash_slice(&out_syn_ch1[..n])
                );
            }
        }
    }
    // Saturate IMDCT output so that we can't overflow in the pitch postfilter
    // and in deemphasis.
    for v in &mut out_syn_ch0[..n] {
        *v = saturate_sig(*v);
    }
    if coded_channels >= 2 {
        for v in &mut out_syn_ch1[..n] {
            *v = saturate_sig(*v);
        }
    }
}
/// Upstream C: celt/celt_decoder.c:tf_decode
fn tf_decode(
    start: i32,
    end: i32,
    is_transient: i32,
    tf_res: &mut [i32],
    lm: i32,
    dec: &mut EcDec,
) {
    let mut curr: i32;
    let mut tf_select: i32;
    let mut tf_changed: i32;
    let mut logp: i32;
    let mut budget: u32 = dec.storage.wrapping_mul(8);
    let mut tell: u32 = ec_tell(dec) as u32;
    logp = if is_transient != 0 { 2 } else { 4 };
    let tf_select_rsv: i32 =
        (lm > 0 && tell.wrapping_add(logp as u32).wrapping_add(1) <= budget) as i32;
    budget = budget.wrapping_sub(tf_select_rsv as u32);
    curr = 0;
    tf_changed = curr;
    let mut i = start;
    while i < end {
        if tell.wrapping_add(logp as u32) <= budget {
            curr ^= ec_dec_bit_logp(dec, logp as u32);
            tell = ec_tell(dec) as u32;
            tf_changed |= curr;
        }
        tf_res[i as usize] = curr;
        logp = if is_transient != 0 { 4 } else { 5 };
        i += 1;
    }
    tf_select = 0;
    if tf_select_rsv != 0
        && TF_SELECT_TABLE[lm as usize][((4 * is_transient) + tf_changed) as usize] as i32
            != TF_SELECT_TABLE[lm as usize][(4 * is_transient + 2 + tf_changed) as usize] as i32
    {
        tf_select = ec_dec_bit_logp(dec, 1);
    }
    i = start;
    while i < end {
        tf_res[i as usize] = TF_SELECT_TABLE[lm as usize]
            [(4 * is_transient + 2 * tf_select + tf_res[i as usize]) as usize]
            as i32;
        i += 1;
    }
}
/// Upstream C: celt/celt_decoder.c:celt_plc_pitch_search
fn celt_plc_pitch_search(ch0: &[f32], ch1: Option<&[f32]>, qext_scale: i32, _arch: Arch) -> i32 {
    let mut lp_pitch_buf: [f32; DECODE_BUFFER_SIZE >> 1] = [0.; DECODE_BUFFER_SIZE >> 1];
    let ds_len = DECODE_BUFFER_SIZE >> 1;
    let factor = (2 * qext_scale) as usize;
    if let Some(ch1) = ch1 {
        pitch::pitch_downsample(
            &[&ch0[..ds_len * factor], &ch1[..ds_len * factor]],
            &mut lp_pitch_buf,
            ds_len,
            factor,
            _arch,
        );
    } else {
        pitch::pitch_downsample(
            &[&ch0[..ds_len * factor]],
            &mut lp_pitch_buf,
            ds_len,
            factor,
            _arch,
        );
    }
    let mut pitch_index = pitch::pitch_search(
        &lp_pitch_buf[(PLC_PITCH_LAG_MAX >> 1) as usize..],
        &lp_pitch_buf,
        DECODE_BUFFER_SIZE as i32 - PLC_PITCH_LAG_MAX,
        PLC_PITCH_LAG_MAX - PLC_PITCH_LAG_MIN,
        _arch,
    );
    pitch_index = PLC_PITCH_LAG_MAX - pitch_index;
    qext_scale * pitch_index
}
/// Upstream C: celt/celt_decoder.c:prefilter_and_fold
fn prefilter_and_fold(st: &mut OpusCustomDecoder, n_i32: i32) {
    let coded_channels = st.channels as i32;
    let mode = st.mode;
    let overlap = mode.overlap as i32;
    let overlap_u = overlap as usize;
    let decode_buffer_size = decoder_buffer_size(st);
    let chan_stride = decode_buffer_size + overlap_u;
    let n = n_i32 as usize;

    let mut c = 0;
    loop {
        let ch_off = c as usize * chan_stride;
        let mut etmp = vec![0.0f32; overlap_u];

        // Apply the pre-filter to the MDCT overlap for the next frame because
        // the post-filter will be re-applied in the decoder after the MDCT overlap.
        comb_filter(
            &mut etmp,
            0,
            &st.decode_mem[ch_off..ch_off + chan_stride],
            decode_buffer_size - n,
            st.postfilter_period_old,
            st.postfilter_period,
            overlap,
            -st.postfilter_gain_old,
            -st.postfilter_gain,
            st.postfilter_tapset_old,
            st.postfilter_tapset,
            &[],
            0,
            st.arch,
        );

        // Simulate TDAC on the concealed audio so that it blends with the
        // MDCT of the next frame.
        for i in 0..overlap_u / 2 {
            st.decode_mem[ch_off + decode_buffer_size - n + i] =
                mode.window[i] * etmp[overlap_u - 1 - i] + mode.window[overlap_u - i - 1] * etmp[i];
        }

        c += 1;
        if c >= coded_channels {
            break;
        }
    }
}

/// Feeds the last 40 ms of decoded audio, resampled to 16 kHz, to the neural PLC.
///
/// Upstream C: celt/celt_decoder.c:update_plc_state
#[cfg(feature = "deep-plc")]
fn update_plc_state(
    lpcnet: &mut crate::dnn::lpcnet::LPCNetPLCState,
    decode_mem: &[f32],
    chan_stride: usize,
    plc_preemphasis_mem: &mut f32,
    channels: usize,
) {
    use crate::dnn::freq::{FRAME_SIZE, PREEMPHASIS};

    let mut buf48k = [0f32; DECODE_BUFFER_SIZE];
    if channels == 1 {
        buf48k.copy_from_slice(&decode_mem[..DECODE_BUFFER_SIZE]);
    } else {
        for (i, sample) in buf48k.iter_mut().enumerate() {
            // Upstream halves the sum with the double `.5`.
            *sample = (0.5 * f64::from(decode_mem[i] + decode_mem[chan_stride + i])) as f32;
        }
    }
    for i in 1..DECODE_BUFFER_SIZE {
        buf48k[i] += PREEMPHASIS * buf48k[i - 1];
    }
    *plc_preemphasis_mem = buf48k[DECODE_BUFFER_SIZE - 1];
    let offset = DECODE_BUFFER_SIZE - SINC_ORDER - 1 - 3 * (PLC_UPDATE_SAMPLES - 1);
    let mut buf16k = [0i16; PLC_UPDATE_SAMPLES];
    for (i, out) in buf16k.iter_mut().enumerate() {
        let mut sum = 0f32;
        for (j, &tap) in SINC_FILTER.iter().enumerate() {
            sum += buf48k[3 * i + j + offset] * tap;
        }
        let low = if -32767.0 > sum { -32767.0 } else { sum };
        let clamped = if 32767.0 < low { 32767.0 } else { low };
        *out = float2int(clamped) as i16;
    }
    let fec_read_pos = lpcnet.fec_read_pos;
    let fec_skip = lpcnet.fec_skip;
    for frame in buf16k.chunks_exact(FRAME_SIZE) {
        crate::dnn::lpcnet::lpcnet_plc_update(lpcnet, frame);
    }
    lpcnet.fec_read_pos = fec_read_pos;
    lpcnet.fec_skip = fec_skip;
}

/// Upstream C: celt/celt_decoder.c:celt_decode_lost
#[cold]
#[inline(never)]
fn celt_decode_lost(
    st: &mut OpusCustomDecoder,
    n_i32: i32,
    lm: i32,
    #[cfg(feature = "deep-plc")] mut lpcnet: Option<&mut crate::dnn::lpcnet::LPCNetPLCState>,
) {
    let channels: i32 = st.channels as i32;
    let mode = st.mode;
    let nb_ebands = mode.nb_ebands as i32;
    let overlap = mode.overlap as i32;
    let overlap_u = overlap as usize;
    let e_bands = &mode.e_bands;
    let decode_buffer_size = decoder_buffer_size(st);
    let max_period = decoder_max_period(st);
    let qext_scale = decoder_qext_scale(st);
    let chan_stride = decode_buffer_size + overlap_u;
    let n = n_i32 as usize;

    let loss_duration = st.loss_duration;
    let start = st.start;
    let mut curr_frame_type = FRAME_PLC_PERIODIC;
    if st.plc_duration >= 40 || start != 0 || st.skip_plc != 0 {
        curr_frame_type = FRAME_PLC_NOISE;
    }
    #[cfg(feature = "deep-plc")]
    if start == 0 {
        if let Some(ref lpcnet) = lpcnet {
            if lpcnet.loaded && mode.fs != 96000 {
                if st.complexity >= 5 && st.plc_duration < 80 && st.skip_plc == 0 {
                    curr_frame_type = FRAME_PLC_NEURAL;
                }
                #[cfg(feature = "dred")]
                if lpcnet.fec_fill_pos > lpcnet.fec_read_pos {
                    curr_frame_type = FRAME_DRED;
                }
            }
        }
    }
    if curr_frame_type == FRAME_PLC_NOISE {
        let end = st.end;
        let eff_end = if start
            > (if end < mode.eff_ebands {
                end
            } else {
                mode.eff_ebands
            }) {
            start
        } else if end < mode.eff_ebands {
            end
        } else {
            mode.eff_ebands
        };
        // channels*n_i32 max: 2*1920 = 3840 (QEXT 96kHz stereo).
        const MAX_X_PLC: usize = 3840;
        debug_assert!(((channels * n_i32) as usize) <= MAX_X_PLC);
        let mut x = [0.0f32; MAX_X_PLC];
        // Shift decode_mem for each channel (before energy decay)
        let mut c = 0;
        loop {
            let ch_off = c as usize * chan_stride;
            let shift_len = decode_buffer_size - n + overlap_u;
            st.decode_mem
                .copy_within(ch_off + n..ch_off + n + shift_len, ch_off);
            c += 1;
            if c >= channels {
                break;
            }
        }

        if st.prefilter_and_fold != 0 {
            prefilter_and_fold(st, n_i32);
        }

        let decay: f32 = if loss_duration == 0 { 1.5f32 } else { 0.5f32 };
        c = 0;
        loop {
            let mut i = start;
            while i < end {
                let idx = (c * nb_ebands + i) as usize;
                st.old_ebands[idx] = if st.background_log_e[idx] > st.old_ebands[idx] - decay {
                    st.background_log_e[idx]
                } else {
                    st.old_ebands[idx] - decay
                };
                i += 1;
            }
            c += 1;
            if c >= channels {
                break;
            }
        }
        let mut seed = st.rng;
        c = 0;
        while c < channels {
            let mut i = start;
            while i < eff_end {
                let boffs = (n_i32 * c + ((e_bands[i as usize] as i32) << lm)) as usize;
                let blen = ((e_bands[(i + 1) as usize] as i32 - e_bands[i as usize] as i32) << lm)
                    as usize;
                let mut j = 0;
                while j < blen {
                    seed = celt_lcg_rand(seed);
                    x[boffs + j] = (seed as i32 >> 20) as f32;
                    j += 1;
                }
                renormalise_vector(&mut x[boffs..boffs + blen], blen as i32, Q15ONE, st.arch);
                i += 1;
            }
            c += 1;
        }
        st.rng = seed;
        {
            let out_syn_off = decode_buffer_size - n;
            let (ch0, ch1_region) = st.decode_mem.split_at_mut(chan_stride);
            celt_synthesis(
                mode,
                &x,
                &mut ch0[out_syn_off..],
                if channels >= 2 {
                    &mut ch1_region[out_syn_off..chan_stride]
                } else {
                    &mut []
                },
                &st.old_ebands[..(channels * nb_ebands) as usize],
                start,
                eff_end,
                channels,
                channels,
                0,
                lm,
                st.downsample,
                0,
                st.arch,
                #[cfg(feature = "qext")]
                None,
                #[cfg(feature = "qext")]
                &[],
                #[cfg(feature = "qext")]
                0,
            );
        }
        // Run the postfilter with the last parameters
        {
            let mut c = 0;
            loop {
                st.postfilter_period = st.postfilter_period.max(COMBFILTER_MINPERIOD);
                st.postfilter_period_old = st.postfilter_period_old.max(COMBFILTER_MINPERIOD);
                let ch_off = c as usize * chan_stride;
                let out_syn_off = decode_buffer_size - n;
                let dm_slice = &mut st.decode_mem[ch_off..ch_off + chan_stride];
                comb_filter_inplace(
                    dm_slice,
                    out_syn_off,
                    st.postfilter_period_old,
                    st.postfilter_period,
                    mode.short_mdct_size,
                    st.postfilter_gain_old,
                    st.postfilter_gain,
                    st.postfilter_tapset_old,
                    st.postfilter_tapset,
                    &mode.window[..overlap as usize],
                    overlap,
                    st.arch,
                );
                if lm != 0 {
                    comb_filter_inplace(
                        dm_slice,
                        out_syn_off + mode.short_mdct_size as usize,
                        st.postfilter_period,
                        st.postfilter_period,
                        n_i32 - mode.short_mdct_size,
                        st.postfilter_gain,
                        st.postfilter_gain,
                        st.postfilter_tapset,
                        st.postfilter_tapset,
                        &mode.window[..overlap as usize],
                        overlap,
                        st.arch,
                    );
                }
                c += 1;
                if c >= channels {
                    break;
                }
            }
            st.postfilter_period_old = st.postfilter_period;
            st.postfilter_gain_old = st.postfilter_gain;
            st.postfilter_tapset_old = st.postfilter_tapset;
        }
        st.prefilter_and_fold = 0;
        // Skip regular PLC until we get two consecutive packets.
        st.skip_plc = 1;
    } else {
        let mut fade: f32 = Q15ONE;
        let pitch_index: i32;
        #[cfg(feature = "deep-plc")]
        let curr_neural = curr_frame_type == FRAME_PLC_NEURAL || curr_frame_type == FRAME_DRED;
        #[cfg(feature = "deep-plc")]
        let last_neural =
            st.last_frame_type == FRAME_PLC_NEURAL || st.last_frame_type == FRAME_DRED;
        let need_pitch_search = {
            #[cfg(feature = "deep-plc")]
            {
                st.last_frame_type != FRAME_PLC_PERIODIC && !(last_neural && curr_neural)
            }
            #[cfg(not(feature = "deep-plc"))]
            {
                st.last_frame_type != FRAME_PLC_PERIODIC
            }
        };
        if need_pitch_search {
            let (ch0, ch1_region) = st.decode_mem.split_at_mut(chan_stride);
            pitch_index = celt_plc_pitch_search(
                &ch0[..decode_buffer_size],
                if channels == 2 {
                    Some(&ch1_region[..decode_buffer_size])
                } else {
                    None
                },
                qext_scale,
                st.arch,
            );
            st.last_pitch_index = pitch_index;
        } else {
            pitch_index = st.last_pitch_index;
            fade = 0.8f32;
        }
        #[cfg(feature = "deep-plc")]
        if curr_neural && !last_neural {
            if let Some(lpcnet) = lpcnet.as_deref_mut() {
                update_plc_state(
                    lpcnet,
                    &st.decode_mem,
                    chan_stride,
                    &mut st.plc_preemphasis_mem,
                    channels as usize,
                );
            }
        }
        let exc_length: i32 = if 2 * pitch_index < max_period {
            2 * pitch_index
        } else {
            max_period
        };
        // max_period: 1024 (std) or 2048 (QEXT). LPC_ORDER=24. Max: 2048+24=2072.
        const MAX_EXC: usize = 2072;
        debug_assert!((max_period as usize) + LPC_ORDER <= MAX_EXC);
        let mut _exc = [0.0f32; MAX_EXC];
        debug_assert!((exc_length as usize) <= MAX_EXC);
        let mut fir_tmp = [0.0f32; MAX_EXC];
        // exc = _exc[LPC_ORDER..], so exc[i] = _exc[LPC_ORDER + i]
        let exc_off = LPC_ORDER;
        let window = mode.window;
        let mut c = 0;
        loop {
            let ch_off = c as usize * chan_stride;
            // Copy exc data from decode_mem channel
            {
                let mut i = 0;
                while i < max_period as usize + LPC_ORDER {
                    _exc[i] = st.decode_mem
                        [ch_off + decode_buffer_size - max_period as usize - LPC_ORDER + i];
                    i += 1;
                }
            }
            if need_pitch_search {
                let mut ac: [f32; 25] = [0.; 25];
                _celt_autocorr(
                    &_exc[exc_off..exc_off + max_period as usize],
                    &mut ac,
                    Some(&window[..overlap_u]),
                    overlap_u,
                    LPC_ORDER,
                    st.arch,
                );
                ac[0] *= 1.0001f32;
                let mut i = 1i32;
                while i <= LPC_ORDER as i32 {
                    ac[i as usize] -= ac[i as usize] * (0.008f32 * 0.008f32) * i as f32 * i as f32;
                    i += 1;
                }
                let lpc_start = c as usize * LPC_ORDER;
                _celt_lpc(&mut st.lpc[lpc_start..lpc_start + LPC_ORDER], &ac);
            }
            {
                let fir_n = exc_length as usize;
                let fir_start = max_period as usize - fir_n;
                let fir_x = &_exc[fir_start..fir_start + LPC_ORDER + fir_n];
                let lpc_start = c as usize * LPC_ORDER;
                celt_fir_c(
                    fir_x,
                    &st.lpc[lpc_start..lpc_start + LPC_ORDER],
                    &mut fir_tmp[..fir_n],
                    LPC_ORDER,
                    st.arch,
                );
            }
            // Copy filtered result back to exc buffer
            {
                let dst_start = exc_off + max_period as usize - exc_length as usize;
                _exc[dst_start..dst_start + exc_length as usize]
                    .copy_from_slice(&fir_tmp[..exc_length as usize]);
            }
            let mut e1: f32 = 1.0;
            let mut e2: f32 = 1.0;
            let decay_length = exc_length >> 1;
            {
                let mut i = 0;
                while i < decay_length {
                    let e = _exc[exc_off + (max_period - decay_length + i) as usize];
                    e1 += e * e;
                    let e = _exc[exc_off + (max_period - 2 * decay_length + i) as usize];
                    e2 += e * e;
                    i += 1;
                }
            }
            e1 = if e1 < e2 { e1 } else { e2 };
            let decay_0: f32 = celt_sqrt(e1 / e2);
            st.decode_mem
                .copy_within(ch_off + n..ch_off + decode_buffer_size, ch_off);
            let extrapolation_offset = max_period - pitch_index;
            let extrapolation_len = n_i32 + overlap;
            let mut attenuation: f32 = fade * decay_0;
            let mut j_0 = 0i32;
            let mut i = j_0;
            let mut s1: f32 = 0.0;
            while i < extrapolation_len {
                if j_0 >= pitch_index {
                    j_0 -= pitch_index;
                    attenuation *= decay_0;
                }
                st.decode_mem[ch_off + decode_buffer_size - n + i as usize] =
                    attenuation * _exc[exc_off + (extrapolation_offset + j_0) as usize];
                let tmp = st.decode_mem[ch_off + decode_buffer_size - max_period as usize - n
                    + (extrapolation_offset + j_0) as usize];
                s1 += tmp * tmp;
                i += 1;
                j_0 += 1;
            }
            let mut lpc_mem: [f32; 24] = [0.; 24];
            {
                let mut i = 0;
                while i < LPC_ORDER {
                    lpc_mem[i] = st.decode_mem[ch_off + decode_buffer_size - n - 1 - i];
                    i += 1;
                }
            }
            {
                let lpc_start = c as usize * LPC_ORDER;
                let iir_start = ch_off + decode_buffer_size - n;
                let iir_buf = &mut st.decode_mem[iir_start..iir_start + extrapolation_len as usize];
                celt_iir(
                    iir_buf,
                    extrapolation_len as usize,
                    &st.lpc[lpc_start..lpc_start + LPC_ORDER],
                    LPC_ORDER,
                    &mut lpc_mem,
                    st.arch,
                );
            }
            let mut s2: f32 = 0.0;
            {
                let mut i = 0;
                while i < extrapolation_len {
                    let tmp_0: f32 = st.decode_mem[ch_off + decode_buffer_size - n + i as usize];
                    s2 += tmp_0 * tmp_0;
                    i += 1;
                }
            }
            if s1.partial_cmp(&(0.2f32 * s2)) != Some(std::cmp::Ordering::Greater) {
                let mut i = 0;
                while i < extrapolation_len {
                    st.decode_mem[ch_off + decode_buffer_size - n + i as usize] = 0.0;
                    i += 1;
                }
            } else if s1 < s2 {
                // Upstream's SHR32(S1,1) is a no-op in the float build.
                let ratio: f32 = celt_sqrt((s1 + 1.0) / (s2 + 1.0));
                let mut i = 0;
                while i < overlap {
                    let tmp_g: f32 = Q15ONE - window[i as usize] * (1.0f32 - ratio);
                    st.decode_mem[ch_off + decode_buffer_size - n + i as usize] *= tmp_g;
                    i += 1;
                }
                i = overlap;
                while i < extrapolation_len {
                    st.decode_mem[ch_off + decode_buffer_size - n + i as usize] *= ratio;
                    i += 1;
                }
            }
            c += 1;
            if c >= channels {
                break;
            }
        }
        #[cfg(feature = "deep-plc")]
        if curr_neural {
            if let Some(lpcnet) = lpcnet {
                use crate::dnn::freq::{FRAME_SIZE, PREEMPHASIS};

                let base = decode_buffer_size - n;
                // The periodic concealment's first `overlap` samples, kept for the cross-fade.
                let mut buf_copy = [0f32; 2 * 240];
                for c in 0..channels as usize {
                    let start = c * chan_stride + base;
                    buf_copy[c * overlap_u..(c + 1) * overlap_u]
                        .copy_from_slice(&st.decode_mem[start..start + overlap_u]);
                }
                // The PLC covers the frame, the resampling delay and the overlap at the end.
                let samples_needed16k = (n + SINC_ORDER + overlap_u) / 3;
                if !last_neural {
                    st.plc_fill = 0;
                }
                while st.plc_fill < samples_needed16k {
                    let fill = st.plc_fill;
                    crate::dnn::lpcnet::lpcnet_plc_conceal(
                        lpcnet,
                        &mut st.plc_pcm[fill..fill + FRAME_SIZE],
                        st.arch,
                    );
                    st.plc_fill += FRAME_SIZE;
                }
                let buf = &mut st.decode_mem[..chan_stride];
                let pcm16k = &st.plc_pcm;
                let tap = |pcm: i16, coef: f32| (3 * i32::from(pcm)) as f32 * coef;
                for i in 0..(n + overlap_u) / 3 {
                    let mut sum = 0f32;
                    for j in 0..17 {
                        sum += tap(pcm16k[i + j], SINC_FILTER[3 * j]);
                    }
                    buf[base + 3 * i] = sum;
                    let mut sum = 0f32;
                    for j in 0..16 {
                        sum += tap(pcm16k[i + j + 1], SINC_FILTER[3 * j + 2]);
                    }
                    buf[base + 3 * i + 1] = sum;
                    let mut sum = 0f32;
                    for j in 0..16 {
                        sum += tap(pcm16k[i + j + 1], SINC_FILTER[3 * j + 1]);
                    }
                    buf[base + 3 * i + 2] = sum;
                }
                st.plc_pcm.copy_within(n / 3..st.plc_fill, 0);
                st.plc_fill -= n / 3;
                let buf = &mut st.decode_mem[..chan_stride];
                for sample in &mut buf[base..base + n] {
                    let tmp = *sample;
                    *sample -= PREEMPHASIS * st.plc_preemphasis_mem;
                    st.plc_preemphasis_mem = tmp;
                }
                let mut overlap_mem = st.plc_preemphasis_mem;
                for sample in &mut buf[decode_buffer_size..decode_buffer_size + overlap_u] {
                    let tmp = *sample;
                    *sample -= PREEMPHASIS * overlap_mem;
                    overlap_mem = tmp;
                }
                // The neural PLC is mono, so both channels get its output.
                if channels == 2 {
                    st.decode_mem
                        .copy_within(..decode_buffer_size + overlap_u, chan_stride);
                }
                // The first neural frame fades in from the periodic concealment over 2.5 ms.
                if !last_neural {
                    for c in 0..channels as usize {
                        let start = c * chan_stride + base;
                        for i in 0..overlap_u {
                            st.decode_mem[start + i] = (1.0 - window[i])
                                * buf_copy[c * overlap_u + i]
                                + window[i] * st.decode_mem[start + i];
                        }
                    }
                }
            }
        }
        st.prefilter_and_fold = 1;
    }
    st.loss_duration = 10000_i32.min(loss_duration + (1 << lm));
    st.plc_duration = 10000_i32.min(st.plc_duration + (1 << lm));
    #[cfg(feature = "dred")]
    if curr_frame_type == FRAME_DRED {
        st.plc_duration = 0;
        st.skip_plc = 0;
    }
    st.last_frame_type = curr_frame_type;
}
/// Upstream C: celt/celt_decoder.c:celt_decode_with_ec / celt_decode_with_ec_dred
pub fn celt_decode_with_ec(
    st: &mut OpusCustomDecoder,
    data: Option<&[u8]>,
    pcm: &mut [f32],
    mut frame_size: i32,
    dec: Option<&mut EcDec>,
    accum: i32,
    #[cfg(feature = "deep-plc")] lpcnet: Option<&mut crate::dnn::lpcnet::LPCNetPLCState>,
    #[cfg(feature = "qext")] qext_payload: Option<&[u8]>,
) -> i32 {
    #[cfg(feature = "qext")]
    let mut qext_payload: Option<&[u8]> = qext_payload;
    let coded_channels: i32 = st.channels as i32;
    let mut channels: i32 = st.stream_channels as i32;
    let mut len: i32 = data.map_or(0, |d| d.len() as i32);
    validate_celt_decoder(&*st);
    let mode = st.mode;
    let nb_ebands = mode.nb_ebands as i32;
    let overlap = mode.overlap as i32;
    let e_bands = &mode.e_bands;
    let start = st.start;
    let mut end = st.end;
    let decode_buffer_size = decoder_buffer_size(st);
    frame_size *= st.downsample;
    let chan_stride = decode_buffer_size + overlap as usize;
    let mut packet_data = data;

    let mut lm: i32 = 0;
    if st.signalling != 0 {
        if let Some(d) = packet_data {
            let mut cursor = 0usize;
            let mut data0 = d[cursor];
            if should_convert_custom_signalling_header(mode) {
                let Some(v) = from_opus_header_byte(data0) else {
                    return OPUS_INVALID_PACKET;
                };
                data0 = v;
            }
            end = 1.max(mode.eff_ebands - 2 * ((data0 as i32) >> 5));
            st.end = end;
            lm = ((data0 as i32) >> 3) & 0x3;
            channels = 1 + (((data0 as i32) >> 2) & 0x1);
            if (d[0] & 0x03) == 0x03 {
                cursor += 1;
                len -= 1;
                if len <= 0 {
                    return OPUS_INVALID_PACKET;
                }
                if d[cursor] & 0x40 != 0 {
                    cursor += 1;
                    len -= 1;
                    let mut p: i32;
                    let mut padding = 0i32;
                    loop {
                        if len <= 0 || cursor >= d.len() {
                            return OPUS_INVALID_PACKET;
                        }
                        p = d[cursor] as i32;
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
                        return OPUS_INVALID_PACKET;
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
                return OPUS_INVALID_PACKET;
            }
            if frame_size < (mode.short_mdct_size << lm) {
                return OPUS_BUFFER_TOO_SMALL;
            }
            frame_size = mode.short_mdct_size << lm;
            if len < 0 || cursor + len as usize > d.len() {
                return OPUS_INVALID_PACKET;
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
                return OPUS_BAD_ARG;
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
            return OPUS_BAD_ARG;
        }
    }
    let m_stride: i32 = (1) << lm;
    if !(0..=1275).contains(&len) {
        return OPUS_BAD_ARG;
    }
    let n_i32: i32 = m_stride * mode.short_mdct_size;
    let n = n_i32 as usize;
    let out_syn_off = decode_buffer_size - n;
    let mut eff_end: i32 = end;
    if eff_end > mode.eff_ebands {
        eff_end = mode.eff_ebands;
    }
    if packet_data.is_none() || len <= 1 {
        celt_decode_lost(
            st,
            n_i32,
            lm,
            #[cfg(feature = "deep-plc")]
            lpcnet,
        );
        {
            let in_ch: Vec<&[f32]> = (0..coded_channels as usize)
                .map(|c| {
                    &st.decode_mem[c * chan_stride + out_syn_off..c * chan_stride + out_syn_off + n]
                })
                .collect();
            let pcm_len = (frame_size / st.downsample * coded_channels) as usize;
            deemphasis(
                &in_ch,
                &mut pcm[..pcm_len],
                n_i32,
                coded_channels,
                st.downsample,
                &mode.preemph,
                &mut st.preemph_mem_d,
                accum,
            );
        }
        return frame_size / st.downsample;
    }
    // Upstream clears `blend` here so the Opus layer knows concealment has ended.
    #[cfg(feature = "deep-plc")]
    if let Some(lpcnet) = lpcnet {
        lpcnet.blend = 0;
    }
    if st.loss_duration == 0 {
        st.skip_plc = 0;
    }
    // Copy data into a stack buffer so ec_dec_init can take &mut [u8] without
    // a const-to-mut cast. Max 1275 bytes per validation above.
    let data_slice = packet_data.unwrap();
    let mut data_copy = [0u8; 1275];
    data_copy[..data_slice.len()].copy_from_slice(data_slice);
    // When the caller provides a dec, use it; otherwise create a local one.
    // These are separate scopes to avoid lifetime unification between the
    // caller-provided ec_dec and the locally-owned one (self-referential borrow).
    if let Some(dec) = dec {
        return celt_decode_body(
            st,
            pcm,
            frame_size,
            dec,
            accum,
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
            e_bands,
            out_syn_off,
            decode_buffer_size,
            chan_stride,
            #[cfg(feature = "qext")]
            qext_payload,
        );
    }
    let mut _dec = ec_dec_init(&mut data_copy[..data_slice.len()]);
    celt_decode_body(
        st,
        pcm,
        frame_size,
        &mut _dec,
        accum,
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
        e_bands,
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
#[allow(clippy::too_many_arguments)]
fn celt_decode_body(
    st: &mut OpusCustomDecoder,
    pcm: &mut [f32],
    frame_size: i32,
    dec: &mut EcDec,
    accum: i32,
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
    mode: &'static OpusCustomMode,
    e_bands: &[i16],
    out_syn_off: usize,
    decode_buffer_size: usize,
    chan_stride: usize,
    #[cfg(feature = "qext")] qext_payload: Option<&[u8]>,
) -> i32 {
    let mut c: i32;
    let mut i: i32;
    let mut spread_decision: i32;
    let mut bits: i32;

    let mut postfilter_pitch: i32;
    let mut postfilter_gain: f32;
    let mut intensity: i32 = 0;
    let mut dual_stereo: i32 = 0;
    let mut total_bits: i32;
    let mut balance: i32 = 0;
    let mut tell: i32;
    let mut dynalloc_logp: i32;
    let mut postfilter_tapset: i32;
    let mut anti_collapse_on: i32 = 0;
    if channels == 1 {
        i = 0;
        let nb = nb_ebands as usize;
        while i < nb_ebands {
            st.old_ebands[i as usize] =
                if st.old_ebands[i as usize] > st.old_ebands[nb + i as usize] {
                    st.old_ebands[i as usize]
                } else {
                    st.old_ebands[nb + i as usize]
                };
            i += 1;
        }
    }
    total_bits = len * 8;
    tell = ec_tell(dec);
    let silence: i32 = if tell >= total_bits {
        1
    } else if tell == 1 {
        ec_dec_bit_logp(dec, 15)
    } else {
        0
    };
    if silence != 0 {
        // Pretend we've read all the remaining bits.
        tell = len * 8;
        dec.nbits_total += tell - ec_tell(dec);
    }
    postfilter_gain = 0 as f32;
    postfilter_pitch = 0;
    postfilter_tapset = 0;
    if start == 0 && tell + 16 <= total_bits {
        if ec_dec_bit_logp(dec, 1) != 0 {
            let octave: i32 = ec_dec_uint(dec, 6) as i32;
            postfilter_pitch = (((16) << octave) as u32)
                .wrapping_add(ec_dec_bits(dec, (4 + octave) as u32))
                .wrapping_sub(1) as i32;
            let qg: i32 = ec_dec_bits(dec, 3) as i32;
            if ec_tell(dec) + 2 <= total_bits {
                postfilter_tapset = ec_dec_icdf(dec, &TAPSET_ICDF, 2);
            }
            postfilter_gain = 0.09375f32 * (qg + 1) as f32;
        }
        tell = ec_tell(dec);
    }
    let is_transient: i32 = if lm > 0 && tell + 3 <= total_bits {
        let v = ec_dec_bit_logp(dec, 3);
        tell = ec_tell(dec);
        v
    } else {
        0
    };
    let short_blocks: i32 = if is_transient != 0 { m_stride } else { 0 };
    // Decode the global flags (first symbols in the stream).
    let intra_ener: i32 = if tell + 3 <= total_bits {
        ec_dec_bit_logp(dec, 3)
    } else {
        0
    };
    // If recovering from packet loss, make sure we make the energy prediction safe to reduce the
    // risk of getting loud artifacts.
    if intra_ener == 0 && st.loss_duration != 0 {
        c = 0;
        loop {
            let safety: f32 = if lm == 0 {
                1.5f32
            } else if lm == 1 {
                0.5f32
            } else {
                0.0f32
            };
            let missing = 10i32.min(st.loss_duration >> lm);
            i = start;
            while i < end {
                let idx = (c * nb_ebands + i) as usize;
                if st.old_ebands[idx]
                    < if st.old_log_e[idx] > st.old_log_e2[idx] {
                        st.old_log_e[idx]
                    } else {
                        st.old_log_e2[idx]
                    }
                {
                    // If energy is going down already, continue the trend.
                    let e0 = st.old_ebands[idx];
                    let e1 = st.old_log_e[idx];
                    let e2 = st.old_log_e2[idx];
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
                    st.old_ebands[idx] = if -20.0f32 > new_e { -20.0f32 } else { new_e };
                } else {
                    // Otherwise take the min of the last frames.
                    st.old_ebands[idx] = st.old_ebands[idx]
                        .min(st.old_log_e[idx])
                        .min(st.old_log_e2[idx]);
                }
                // Shorter frames have more natural fluctuations -- play it safe.
                st.old_ebands[idx] -= safety;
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
        &mut st.old_ebands[..(channels * nb_ebands) as usize],
        intra_ener,
        dec,
        channels,
        lm,
    );
    #[cfg(feature = "qext")]
    let qext_trace = qext_trace_enabled();

    // QEXT: Set up extension decoder and decode QEXT band energies
    #[cfg(feature = "qext")]
    let qext_bytes: i32;
    #[cfg(feature = "qext")]
    let mut qext_end: i32 = 0;
    #[cfg(feature = "qext")]
    let mut qext_intensity: i32 = 0;
    #[cfg(feature = "qext")]
    let mut qext_dual_stereo: i32 = 0;
    #[cfg(feature = "qext")]
    let _qext_band_e = [0.0f32; 2 * crate::celt::modes::data_96000::NB_QEXT_BANDS];
    #[cfg(feature = "qext")]
    let _qext_band_log_e = [0.0f32; 2 * crate::celt::modes::data_96000::NB_QEXT_BANDS];
    #[cfg(feature = "qext")]
    let mut ext_dec_buf: Vec<u8>;
    #[cfg(feature = "qext")]
    let mut ext_dec: EcDec;
    #[cfg(feature = "qext")]
    let qext_mode: Option<OpusCustomMode>;
    #[cfg(feature = "qext")]
    {
        use crate::celt::modes::compute_qext_mode;
        use crate::celt::modes::data_96000::NB_QEXT_BANDS;

        if let Some(payload) = qext_payload {
            ext_dec_buf = payload.to_vec();
            ext_dec = ec_dec_init(&mut ext_dec_buf);
            qext_bytes = payload.len() as i32;
        } else {
            ext_dec_buf = Vec::new();
            ext_dec = ec_dec_init(&mut ext_dec_buf);
            qext_bytes = 0;
        }
        if qext_trace && qext_bytes > 0 {
            eprintln!(
                "[rust qext] init bytes={} tell_frac={} rng={}",
                qext_bytes,
                ec_tell_frac(&ext_dec),
                ext_dec.rng
            );
        }

        if qext_bytes > 0
            && end == nb_ebands
            && (mode.fs == 48000 || mode.fs == 96000)
            && (mode.short_mdct_size == 120 * st.qext_scale
                || mode.short_mdct_size == 90 * st.qext_scale)
        {
            let qext_mode_struct = compute_qext_mode(mode);
            qext_end = if ec_dec_bit_logp(&mut ext_dec, 1) != 0 {
                NB_QEXT_BANDS as i32
            } else {
                2
            };
            if channels == 2 {
                qext_intensity = ec_dec_uint(&mut ext_dec, (qext_end + 1) as u32) as i32;
                if qext_intensity != 0 {
                    qext_dual_stereo = ec_dec_bit_logp(&mut ext_dec, 1);
                }
            }
            let qext_intra_ener = if ec_tell(&ext_dec) + 3 <= qext_bytes * 8 {
                ec_dec_bit_logp(&mut ext_dec, 3)
            } else {
                0
            };
            unquant_coarse_energy(
                &qext_mode_struct,
                0,
                qext_end,
                &mut st.qext_old_band_e[..(channels * NB_QEXT_BANDS as i32) as usize],
                qext_intra_ener,
                &mut ext_dec,
                channels,
                lm,
            );
            if qext_trace {
                eprintln!(
                    "[rust qext] after coarse end={} intensity={} dual={} tell_frac={} rng={}",
                    qext_end,
                    qext_intensity,
                    qext_dual_stereo,
                    ec_tell_frac(&ext_dec),
                    ext_dec.rng
                );
            }
            qext_mode = Some(qext_mode_struct);
        } else {
            qext_mode = None;
        }
    }

    let mut tf_res = [0i32; 21];
    tf_decode(start, end, is_transient, &mut tf_res, lm, dec);
    tell = ec_tell(dec);
    spread_decision = SPREAD_NORMAL;
    if tell + 4 <= total_bits {
        spread_decision = ec_dec_icdf(dec, &SPREAD_ICDF, 5);
    }
    let mut cap = [0i32; 21];
    init_caps(mode, &mut cap, lm, channels);
    let mut offsets = [0i32; 21];
    dynalloc_logp = 6;
    total_bits <<= BITRES;
    tell = ec_tell_frac(dec) as i32;
    i = start;
    while i < end {
        let mut dynalloc_loop_logp: i32;
        let mut boost: i32;
        let width: i32 =
            (channels * (e_bands[(i + 1) as usize] as i32 - e_bands[i as usize] as i32)) << lm;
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
            let flag: i32 = ec_dec_bit_logp(dec, dynalloc_loop_logp as u32);
            tell = ec_tell_frac(dec) as i32;
            if flag == 0 {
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
        ec_dec_icdf(dec, &TRIM_ICDF, 7)
    } else {
        5
    };
    bits = (((len * 8) << BITRES) as u32)
        .wrapping_sub(ec_tell_frac(dec))
        .wrapping_sub(1) as i32;
    let anti_collapse_rsv: i32 = if is_transient != 0 && lm >= 2 && bits >= (lm + 2) << BITRES {
        (1) << BITRES
    } else {
        0
    };
    bits -= anti_collapse_rsv;
    let mut pulses = [0i32; 21];
    let mut fine_priority = [0i32; 21];
    let coded_bands: i32 = clt_compute_allocation(
        mode,
        start,
        end,
        &offsets,
        &cap,
        alloc_trim,
        &mut intensity,
        &mut dual_stereo,
        bits,
        &mut balance,
        &mut pulses,
        &mut fine_quant,
        &mut fine_priority,
        channels,
        lm,
        dec,
        0,
        0,
        0,
    );
    unquant_fine_energy(
        mode,
        start,
        end,
        &mut st.old_ebands[..(channels * nb_ebands) as usize],
        None,
        &fine_quant,
        dec,
        channels,
    );

    // QEXT: Compute extra allocation and decode QEXT fine energy
    #[cfg(feature = "qext")]
    let mut extra_pulses =
        vec![0i32; nb_ebands as usize + crate::celt::modes::data_96000::NB_QEXT_BANDS];
    #[cfg(feature = "qext")]
    let mut extra_quant =
        vec![0i32; nb_ebands as usize + crate::celt::modes::data_96000::NB_QEXT_BANDS];
    #[cfg(feature = "qext")]
    {
        let qext_bits = ((qext_bytes * 8) << BITRES) - ec_tell_frac(dec) as i32 - 1;
        crate::celt::rate::clt_compute_extra_allocation(
            mode,
            qext_mode.as_ref(),
            start,
            end,
            qext_end,
            None, // bandLogE (encoder only)
            None, // qext_bandLogE (encoder only)
            qext_bits,
            &mut extra_pulses,
            &mut extra_quant,
            channels,
            lm,
            &mut ext_dec,
            0,   // encode=0
            0.0, // tone_freq (encoder only)
            0.0, // toneishness (encoder only)
        );
        if qext_trace && qext_bytes > 0 {
            eprintln!(
                "[rust qext] after extra alloc tell_frac={} rng={} p0={} q0={}",
                ec_tell_frac(&ext_dec),
                ext_dec.rng,
                extra_pulses.get(start as usize).copied().unwrap_or(0),
                extra_quant.get(start as usize).copied().unwrap_or(0)
            );
        }
        if qext_bytes > 0 {
            unquant_fine_energy(
                mode,
                start,
                end,
                &mut st.old_ebands[..(channels * nb_ebands) as usize],
                Some(&fine_quant),
                &extra_quant[..nb_ebands as usize],
                &mut ext_dec,
                channels,
            );
            if qext_trace {
                eprintln!(
                    "[rust qext] after base fine tell_frac={} rng={}",
                    ec_tell_frac(&ext_dec),
                    ext_dec.rng
                );
            }
        }
    }

    c = 0;
    loop {
        let ch_off = c as usize * chan_stride;
        let shift_len = decode_buffer_size - n + overlap as usize;
        st.decode_mem
            .copy_within(ch_off + n..ch_off + n + shift_len, ch_off);
        c += 1;
        if c >= coded_channels {
            break;
        }
    }
    let mut collapse_masks = [0u8; 42];
    // channels*n_i32 max: 2*1920 = 3840 (QEXT 96kHz stereo).
    const MAX_X: usize = 3840;
    debug_assert!(((channels * n_i32) as usize) <= MAX_X);
    let mut x = [0.0f32; MAX_X];
    if channels == 2 {
        let (x_part, y_part) = x.split_at_mut(n_i32 as usize);
        quant_all_bands(
            0,
            mode,
            start,
            end,
            x_part,
            Some(y_part),
            &mut collapse_masks,
            &[],
            &mut pulses,
            short_blocks,
            spread_decision,
            dual_stereo,
            intensity,
            &mut tf_res,
            len * ((8) << BITRES) - anti_collapse_rsv,
            balance,
            dec,
            lm,
            coded_bands,
            &mut st.rng,
            0,
            st.arch,
            st.disable_inv,
            #[cfg(feature = "qext")]
            &mut ext_dec,
            #[cfg(feature = "qext")]
            &extra_pulses,
            #[cfg(feature = "qext")]
            (qext_bytes * (8 << BITRES)),
            #[cfg(feature = "qext")]
            &cap,
        );
    } else {
        quant_all_bands(
            0,
            mode,
            start,
            end,
            &mut x,
            None,
            &mut collapse_masks,
            &[],
            &mut pulses,
            short_blocks,
            spread_decision,
            dual_stereo,
            intensity,
            &mut tf_res,
            len * ((8) << BITRES) - anti_collapse_rsv,
            balance,
            dec,
            lm,
            coded_bands,
            &mut st.rng,
            0,
            st.arch,
            st.disable_inv,
            #[cfg(feature = "qext")]
            &mut ext_dec,
            #[cfg(feature = "qext")]
            &extra_pulses,
            #[cfg(feature = "qext")]
            (qext_bytes * (8 << BITRES)),
            #[cfg(feature = "qext")]
            &cap,
        );
    }
    #[cfg(feature = "qext")]
    if qext_trace && qext_bytes > 0 {
        eprintln!(
            "[rust qext] after base bands tell_frac={} rng={} st_rng={} x_hash={:016x}",
            ec_tell_frac(&ext_dec),
            ext_dec.rng,
            st.rng,
            qext_hash_slice(&x[..(channels * n_i32) as usize]),
        );
    }
    // QEXT: Decode high-frequency band residuals
    #[cfg(feature = "qext")]
    {
        use crate::celt::modes::data_96000::NB_QEXT_BANDS;

        if let Some(ref qm) = qext_mode {
            let mut qext_collapse_masks = [0u8; 2 * NB_QEXT_BANDS];
            let mut dummy_buf = [0u8; 0];
            let mut dummy_dec = ec_dec_init(&mut dummy_buf);
            let zeros = vec![0i32; nb_ebands as usize];
            let ext_balance = {
                let mut bal = qext_bytes * (8 << BITRES) - ec_tell_frac(&ext_dec) as i32;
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
                &mut st.qext_old_band_e[..(channels * NB_QEXT_BANDS as i32) as usize],
                None,
                &extra_quant[nb_ebands as usize..],
                &mut ext_dec,
                channels,
            );
            if qext_trace {
                eprintln!(
                    "[rust qext] after qext fine tell_frac={} rng={}",
                    ec_tell_frac(&ext_dec),
                    ext_dec.rng
                );
            }
            if channels == 2 {
                let (x_part, y_part) = x.split_at_mut(n_i32 as usize);
                quant_all_bands(
                    0,
                    qm,
                    0,
                    qext_end,
                    x_part,
                    Some(y_part),
                    &mut qext_collapse_masks,
                    &[],
                    &mut extra_pulses[nb_ebands as usize..],
                    short_blocks,
                    spread_decision,
                    qext_dual_stereo,
                    qext_intensity,
                    &mut zeros.clone(),
                    qext_bytes * (8 << BITRES),
                    ext_balance,
                    &mut ext_dec,
                    lm,
                    qext_end,
                    &mut st.rng,
                    0,
                    st.arch,
                    st.disable_inv,
                    #[cfg(feature = "qext")]
                    &mut dummy_dec,
                    #[cfg(feature = "qext")]
                    &zeros,
                    #[cfg(feature = "qext")]
                    0,
                    #[cfg(feature = "qext")]
                    &[],
                );
            } else {
                quant_all_bands(
                    0,
                    qm,
                    0,
                    qext_end,
                    &mut x,
                    None,
                    &mut qext_collapse_masks,
                    &[],
                    &mut extra_pulses[nb_ebands as usize..],
                    short_blocks,
                    spread_decision,
                    qext_dual_stereo,
                    qext_intensity,
                    &mut zeros.clone(),
                    qext_bytes * (8 << BITRES),
                    ext_balance,
                    &mut ext_dec,
                    lm,
                    qext_end,
                    &mut st.rng,
                    0,
                    st.arch,
                    st.disable_inv,
                    #[cfg(feature = "qext")]
                    &mut dummy_dec,
                    #[cfg(feature = "qext")]
                    &zeros,
                    #[cfg(feature = "qext")]
                    0,
                    #[cfg(feature = "qext")]
                    &[],
                );
            }
            if qext_trace {
                eprintln!(
                    "[rust qext] after qext bands tell_frac={} rng={} st_rng={} x_hash={:016x}",
                    ec_tell_frac(&ext_dec),
                    ext_dec.rng,
                    st.rng,
                    qext_hash_slice(&x[..(channels * n_i32) as usize]),
                );
            }
        }
    }

    if anti_collapse_rsv > 0 {
        anti_collapse_on = ec_dec_bits(dec, 1) as i32;
    }
    #[cfg(feature = "qext")]
    {
        if qext_bytes > 0 {
            // Upstream passes NULL old_band_e when QEXT payload is present:
            // keep base-band history unchanged during finalise.
            let mut dummy_old = vec![0.0f32; (channels * nb_ebands) as usize];
            unquant_energy_finalise(
                mode,
                start,
                end,
                &mut dummy_old,
                &fine_quant,
                &fine_priority,
                len * 8 - ec_tell(dec),
                dec,
                channels,
            );
        } else {
            unquant_energy_finalise(
                mode,
                start,
                end,
                &mut st.old_ebands[..(channels * nb_ebands) as usize],
                &fine_quant,
                &fine_priority,
                len * 8 - ec_tell(dec),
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
        &mut st.old_ebands[..(channels * nb_ebands) as usize],
        &fine_quant,
        &fine_priority,
        len * 8 - ec_tell(dec),
        dec,
        channels,
    );
    if anti_collapse_on != 0 {
        anti_collapse(
            mode,
            &mut x,
            &mut collapse_masks,
            lm,
            channels,
            n_i32,
            start,
            end,
            &st.old_ebands[..(2 * nb_ebands) as usize],
            &st.old_log_e[..(2 * nb_ebands) as usize],
            &st.old_log_e2[..(2 * nb_ebands) as usize],
            &pulses,
            st.rng,
            0, // encode=0 for decoder
            st.arch,
        );
    }
    if silence != 0 {
        i = 0;
        while i < channels * nb_ebands {
            st.old_ebands[i as usize] = -28.0f32;
            i += 1;
        }
    }
    if st.prefilter_and_fold != 0 {
        prefilter_and_fold(st, n_i32);
    }
    {
        let out_syn_len = n + overlap as usize;
        #[cfg(feature = "qext")]
        if qext_trace && qext_bytes > 0 {
            let old_h = qext_hash_slice(&st.old_ebands[..(2 * nb_ebands) as usize]);
            let qext_h = qext_hash_slice(&st.qext_old_band_e[..]);
            eprintln!(
                "[rust qext] pre synth x_hash={:016x} old_h={:016x} qext_h={:016x} qext_end={}",
                qext_hash_slice(&x[..(channels * n_i32) as usize]),
                old_h,
                qext_h,
                qext_end
            );
        }
        let (ch0, ch1_region) = st.decode_mem.split_at_mut(chan_stride);
        celt_synthesis(
            mode,
            &x,
            &mut ch0[out_syn_off..out_syn_off + out_syn_len],
            if coded_channels >= 2 {
                &mut ch1_region[out_syn_off..out_syn_off + out_syn_len]
            } else {
                &mut []
            },
            &st.old_ebands[..(2 * nb_ebands) as usize],
            start,
            eff_end,
            channels,
            coded_channels,
            is_transient,
            lm,
            st.downsample,
            silence,
            st.arch,
            #[cfg(feature = "qext")]
            qext_mode.as_ref(),
            #[cfg(feature = "qext")]
            &st.qext_old_band_e,
            #[cfg(feature = "qext")]
            qext_end,
        );
        #[cfg(feature = "qext")]
        if qext_trace && qext_bytes > 0 {
            let h0 = qext_hash_slice(&ch0[out_syn_off..out_syn_off + n]);
            if coded_channels >= 2 {
                let h1 = qext_hash_slice(&ch1_region[out_syn_off..out_syn_off + n]);
                eprintln!(
                    "[rust qext] post synth ch0_hash={:016x} ch1_hash={:016x}",
                    h0, h1
                );
            } else {
                eprintln!("[rust qext] post synth ch0_hash={:016x}", h0);
            }
        }
    }
    c = 0;
    loop {
        st.postfilter_period = if st.postfilter_period > 15 {
            st.postfilter_period
        } else {
            15
        };
        st.postfilter_period_old = if st.postfilter_period_old > 15 {
            st.postfilter_period_old
        } else {
            15
        };
        {
            let ch_off = c as usize * chan_stride;
            let dm_slice = &mut st.decode_mem[ch_off..ch_off + chan_stride];
            #[cfg(feature = "qext")]
            if qext_trace && qext_bytes > 0 {
                eprintln!(
                    "[rust qext] pf pre ch={} h={:016x} p0={} p1={} n0={} g0={:.9} g1={:.9} t0={} t1={}",
                    c,
                    qext_hash_slice(&dm_slice[out_syn_off..out_syn_off + n]),
                    st.postfilter_period_old,
                    st.postfilter_period,
                    mode.short_mdct_size,
                    st.postfilter_gain_old,
                    st.postfilter_gain,
                    st.postfilter_tapset_old,
                    st.postfilter_tapset
                );
            }
            comb_filter_inplace(
                dm_slice,
                out_syn_off,
                st.postfilter_period_old,
                st.postfilter_period,
                mode.short_mdct_size,
                st.postfilter_gain_old,
                st.postfilter_gain,
                st.postfilter_tapset_old,
                st.postfilter_tapset,
                &mode.window[..overlap as usize],
                overlap,
                st.arch,
            );
            #[cfg(feature = "qext")]
            if qext_trace && qext_bytes > 0 {
                eprintln!(
                    "[rust qext] pf post0 ch={} h={:016x}",
                    c,
                    qext_hash_slice(&dm_slice[out_syn_off..out_syn_off + n])
                );
            }
            if lm != 0 {
                comb_filter_inplace(
                    dm_slice,
                    out_syn_off + mode.short_mdct_size as usize,
                    st.postfilter_period,
                    postfilter_pitch,
                    n_i32 - mode.short_mdct_size,
                    st.postfilter_gain,
                    postfilter_gain,
                    st.postfilter_tapset,
                    postfilter_tapset,
                    &mode.window[..overlap as usize],
                    overlap,
                    st.arch,
                );
                #[cfg(feature = "qext")]
                if qext_trace && qext_bytes > 0 {
                    eprintln!(
                        "[rust qext] pf post1 ch={} h={:016x} p0={} p1={} n1={} g0={:.9} g1={:.9} t0={} t1={}",
                        c,
                        qext_hash_slice(&dm_slice[out_syn_off..out_syn_off + n]),
                        st.postfilter_period,
                        postfilter_pitch,
                        n_i32 - mode.short_mdct_size,
                        st.postfilter_gain,
                        postfilter_gain,
                        st.postfilter_tapset,
                        postfilter_tapset
                    );
                }
            }
        }
        c += 1;
        if c >= coded_channels {
            break;
        }
    }
    st.postfilter_period_old = st.postfilter_period;
    st.postfilter_gain_old = st.postfilter_gain;
    st.postfilter_tapset_old = st.postfilter_tapset;
    st.postfilter_period = postfilter_pitch;
    st.postfilter_gain = postfilter_gain;
    st.postfilter_tapset = postfilter_tapset;
    if lm != 0 {
        st.postfilter_period_old = st.postfilter_period;
        st.postfilter_gain_old = st.postfilter_gain;
        st.postfilter_tapset_old = st.postfilter_tapset;
    }
    let nb = nb_ebands as usize;
    if channels == 1 {
        st.old_ebands.copy_within(0..nb, nb);
    }
    if is_transient == 0 {
        let nb2 = (2 * nb_ebands) as usize;
        st.old_log_e2[..nb2].copy_from_slice(&st.old_log_e[..nb2]);
        st.old_log_e[..nb2].copy_from_slice(&st.old_ebands[..nb2]);
    } else {
        i = 0;
        while i < 2 * nb_ebands {
            st.old_log_e[i as usize] = if st.old_log_e[i as usize] < st.old_ebands[i as usize] {
                st.old_log_e[i as usize]
            } else {
                st.old_ebands[i as usize]
            };
            i += 1;
        }
    }
    let max_background_increase: f32 = (160_i32.min(st.loss_duration + m_stride) as f32) * 0.001f32;
    i = 0;
    while i < 2 * nb_ebands {
        st.background_log_e[i as usize] = if st.background_log_e[i as usize]
            + max_background_increase
            < st.old_ebands[i as usize]
        {
            st.background_log_e[i as usize] + max_background_increase
        } else {
            st.old_ebands[i as usize]
        };
        i += 1;
    }
    c = 0;
    loop {
        i = 0;
        while i < start {
            st.old_ebands[(c * nb_ebands + i) as usize] = 0 as f32;
            st.old_log_e2[(c * nb_ebands + i) as usize] = -28.0f32;
            st.old_log_e[(c * nb_ebands + i) as usize] = -28.0f32;
            i += 1;
        }
        i = end;
        while i < nb_ebands {
            st.old_ebands[(c * nb_ebands + i) as usize] = 0 as f32;
            st.old_log_e2[(c * nb_ebands + i) as usize] = -28.0f32;
            st.old_log_e[(c * nb_ebands + i) as usize] = -28.0f32;
            i += 1;
        }
        c += 1;
        if c >= 2 {
            break;
        }
    }
    st.rng = dec.rng;
    #[cfg(feature = "qext")]
    if qext_bytes > 0 {
        if qext_trace {
            eprintln!(
                "[rust qext] final prexor dec_rng={} ext_rng={} st_rng_before={}",
                dec.rng, ext_dec.rng, st.rng
            );
        }
        st.rng ^= ext_dec.rng;
    }
    {
        let in_ch: Vec<&[f32]> = (0..coded_channels as usize)
            .map(|c| {
                &st.decode_mem[c * chan_stride + out_syn_off..c * chan_stride + out_syn_off + n]
            })
            .collect();
        #[cfg(feature = "qext")]
        if qext_trace && qext_bytes > 0 {
            let h0 = qext_hash_slice(in_ch[0]);
            if coded_channels >= 2 {
                let h1 = qext_hash_slice(in_ch[1]);
                eprintln!(
                    "[rust qext] pre deemph ch0_hash={:016x} ch1_hash={:016x}",
                    h0, h1
                );
            } else {
                eprintln!("[rust qext] pre deemph ch0_hash={:016x}", h0);
            }
            eprintln!(
                "[rust qext] deemph cfg n={} c={} downsample={} accum={} coef0={:.9} coef1={:.9} coef2={:.9} coef3={:.9}",
                n_i32,
                coded_channels,
                st.downsample,
                accum,
                mode.preemph[0],
                mode.preemph[1],
                mode.preemph[2],
                mode.preemph[3]
            );
        }
        let pcm_len = (frame_size / st.downsample * coded_channels) as usize;
        deemphasis(
            &in_ch,
            &mut pcm[..pcm_len],
            n_i32,
            coded_channels,
            st.downsample,
            &mode.preemph,
            &mut st.preemph_mem_d,
            accum,
        );
        #[cfg(feature = "qext")]
        if qext_trace && qext_bytes > 0 {
            let head = pcm_len.min(12);
            eprintln!(
                "[rust qext] post deemph pcm_h={:016x} mem0={:016x}",
                qext_hash_slice(&pcm[..pcm_len]),
                qext_hash_slice(&st.preemph_mem_d[..coded_channels as usize])
            );
            eprintln!("[rust qext] post deemph head={:?}", &pcm[..head]);
        }
    }
    st.loss_duration = 0;
    st.plc_duration = 0;
    st.last_frame_type = FRAME_NORMAL;
    st.prefilter_and_fold = 0;
    if ec_tell(dec) > 8 * len {
        return OPUS_INTERNAL_ERROR;
    }
    if ec_get_error(dec) != 0 {
        st.error = 1;
    }
    frame_size / st.downsample
}

#[cfg(all(test, feature = "qext"))]
mod tests {
    use super::*;
    use crate::celt::modes::opus_custom_mode_create;

    #[test]
    fn decoder_sets_qext_scale_from_mode() {
        let mode_96k = opus_custom_mode_create(96000, 1920).unwrap();
        let dec_96k = opus_custom_decoder_init(mode_96k, 2).unwrap();
        assert_eq!(dec_96k.qext_scale, 2);

        let mode_48k = opus_custom_mode_create(48000, 960).unwrap();
        let dec_48k = opus_custom_decoder_init(mode_48k, 2).unwrap();
        assert_eq!(dec_48k.qext_scale, 1);
    }

    #[test]
    fn decoder_reset_clears_qext_history() {
        let mode_96k = opus_custom_mode_create(96000, 1920).unwrap();
        let mut dec = opus_custom_decoder_init(mode_96k, 2).unwrap();
        dec.qext_old_band_e.fill(1.0);
        dec.reset();
        assert!(dec.qext_old_band_e.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn validate_accepts_96k_qext_decoder_state() {
        let dec = celt_decoder_init(96000, 2).unwrap();
        validate_celt_decoder(&dec);
    }

    #[test]
    fn decoder_qext_scales_buffer_size_and_period() {
        let dec_96k = celt_decoder_init(96000, 2).unwrap();
        assert_eq!(decoder_qext_scale(&dec_96k), 2);
        assert_eq!(decoder_buffer_size(&dec_96k), 2 * DECODE_BUFFER_SIZE);
        assert_eq!(decoder_max_period(&dec_96k), 2 * MAX_PERIOD);

        let dec_48k = celt_decoder_init(48000, 2).unwrap();
        assert_eq!(decoder_qext_scale(&dec_48k), 1);
        assert_eq!(decoder_buffer_size(&dec_48k), DECODE_BUFFER_SIZE);
        assert_eq!(decoder_max_period(&dec_48k), MAX_PERIOD);
    }

    #[test]
    fn decoder_init_invalid_sampling_rate_returns_bad_arg() {
        assert!(matches!(celt_decoder_init(12345, 2), Err(OPUS_BAD_ARG)));
    }

    #[test]
    fn decoder_init_invalid_channel_count_returns_bad_arg() {
        assert!(matches!(celt_decoder_init(48000, 3), Err(OPUS_BAD_ARG)));
    }

    #[test]
    fn deemphasis_uses_qext_custom_iir_branch() {
        let x = [1000.0f32, -500.0, 250.0, -125.0];
        let in_channels: [&[f32]; 1] = [&x];
        let mut pcm = [0.0f32; 4];
        let mut mem = [0.0f32; 1];
        let coef = [0.85f32, 0.1f32, 0.0f32, 0.5f32];

        deemphasis(
            &in_channels,
            &mut pcm,
            x.len() as i32,
            1,
            1,
            &coef,
            &mut mem,
            0,
        );

        let mut m = 0.0f32;
        let mut expected = [0.0f32; 4];
        for (i, &xi) in x.iter().enumerate() {
            let tmp = xi + m + VERY_SMALL;
            m = coef[0] * tmp - coef[1] * xi;
            let scratch = coef[3] * tmp;
            expected[i] = scratch * (1.0 / CELT_SIG_SCALE);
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
