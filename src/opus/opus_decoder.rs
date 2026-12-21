//! Opus decoder.
//!
//! Upstream C: `src/opus_decoder.c`

#[cfg(feature = "dred")]
use crate::celt::float_cast::{double_to_int, float2int16};
#[cfg(feature = "osce")]
use crate::enums::OsceBwe;
#[cfg(feature = "dred")]
use crate::opus::opus_defines::OPUS_OK;
use crate::{
    arch::opus_select_arch,
    celt::{
        celt_decoder::{OpusCustomDecoder, celt_decode_with_ec, celt_decoder_init},
        entcode::ec_tell,
        entdec::{EcDec, ec_dec_bit_logp, ec_dec_init, ec_dec_uint},
        float_cast::{celt_float2int16, float2int},
        mathops::celt_exp2,
    },
    enums::{Bandwidth, Channels, Complexity, Extensions, Mode, PhaseInversion, SampleRate},
    error::Error,
    opus::packet::{opus_packet_parse, opus_packet_parse_impl, opus_pcm_soft_clip_impl},
    opus_packet_get_samples_per_frame,
    silk::dec_api::{
        silk_DecControlStruct, silk_decode, silk_decoder, silk_init_decoder, silk_reset_decoder,
    },
};
#[cfg(feature = "dred")]
use crate::{
    dnn::dred::{
        config::{
            DRED_EXPERIMENTAL_BYTES, DRED_EXPERIMENTAL_VERSION, DRED_EXTENSION_ID,
            DRED_NUM_FEATURES, DRED_NUM_REDUNDANCY_FRAMES,
        },
        decoder::{
            OpusDRED, OpusDREDDecoder, dred_ec_decode, opus_dred_process as dred_process_impl,
        },
    },
    dnn::lpcnet::{lpcnet_plc_fec_add, lpcnet_plc_fec_clear},
};

#[derive(Clone)]
#[repr(C)]
/// Opus decoder state.
///
/// This contains the complete decoder state and can be reused across calls.
///
/// Upstream C: include/opus.h:OpusDecoder
pub struct OpusDecoder {
    pub(crate) celt_dec: OpusCustomDecoder,
    pub(crate) silk_dec: silk_decoder,
    pub(crate) channels: i32,
    pub(crate) fs: i32,
    pub(crate) dec_control: silk_DecControlStruct,
    pub(crate) decode_gain: i32,
    pub(crate) complexity: i32,
    #[cfg(feature = "deep-plc")]
    pub(crate) lpcnet: crate::dnn::lpcnet::LPCNetPLCState,
    pub(crate) stream_channels: i32,
    pub(crate) bandwidth: i32,
    pub(crate) mode: i32,
    pub(crate) prev_mode: i32,
    pub(crate) frame_size: i32,
    pub(crate) prev_redundancy: i32,
    pub(crate) last_packet_duration: i32,
    pub(crate) softclip_mem: [f32; 2],
    pub(crate) range_final: u32,
    pub(crate) ignore_extensions: bool,
}
impl OpusDecoder {
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn channels(&self) -> Channels {
        if self.channels == 2 {
            Channels::Stereo
        } else {
            Channels::Mono
        }
    }
    /// Upstream C: src/opus_decoder.c:opus_decoder_init
    pub fn new(sample_rate: SampleRate, channels: Channels) -> Result<OpusDecoder, Error> {
        let fs: i32 = sample_rate.into();
        let channels: i32 = channels.into();

        let mut st = OpusDecoder {
            celt_dec: celt_decoder_init(fs, channels as usize).map_err(Error::from_code)?,
            silk_dec: silk_init_decoder(),
            channels,
            fs,
            dec_control: silk_DecControlStruct {
                n_channels_api: channels as usize,
                n_channels_internal: 0,
                api_sample_rate: fs,
                internal_sample_rate: 0,
                payload_size_ms: 0,
                prev_pitch_lag: 0,
                enable_deep_plc: false,
                #[cfg(feature = "osce")]
                osce_method: 0,
                #[cfg(feature = "osce")]
                enable_osce_bwe: false,
                #[cfg(feature = "osce")]
                osce_extended_mode: 0,
                #[cfg(feature = "osce")]
                prev_osce_extended_mode: 0,
            },
            decode_gain: 0,
            complexity: 0,
            #[cfg(feature = "deep-plc")]
            lpcnet: crate::dnn::lpcnet::LPCNetPLCState::new(),
            stream_channels: channels,
            bandwidth: 0,
            mode: 0,
            prev_mode: 0,
            frame_size: fs / 400,
            prev_redundancy: 0,
            last_packet_duration: 0,
            softclip_mem: [0.0; 2],
            range_final: 0,
            ignore_extensions: false,
        };

        st.celt_dec.signalling = 0;
        st.celt_dec.arch = opus_select_arch();
        // Upstream's init loads the built-in OSCE models in `silk_InitDecoder` and the PLC,
        // FARGAN and PitchDNN models in `lpcnet_plc_init`.
        #[cfg(feature = "builtin-weights")]
        st.load_dnn_weights()?;

        Ok(st)
    }

    /// Check whether an Opus packet carries LBRR (in-band FEC) data.
    ///
    /// Returns:
    /// Returns `Ok(true)` if LBRR is present, `Ok(false)` if not.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_has_lbrr
    pub fn packet_has_lbrr(packet: &[u8]) -> Result<bool, Error> {
        if packet.is_empty() {
            return Err(Error::BadArg);
        }

        let packet_mode = opus_packet_get_mode(packet);
        if packet_mode == Mode::CeltOnly as i32 {
            return Ok(false);
        }

        let packet_frame_size = opus_packet_get_samples_per_frame(packet[0], 48_000);
        let mut nb_frames = 1;
        if packet_frame_size > 960 {
            nb_frames = packet_frame_size / 960;
        }

        let packet_stream_channels = opus_packet_get_nb_channels_raw(packet[0]);
        let parsed = opus_packet_parse(packet)?;
        if parsed.frames.is_empty() || parsed.frames[0].size == 0 {
            return Ok(false);
        }

        let frame0_offset = parsed.frames[0].offset;
        let mut lbrr = ((packet[frame0_offset] >> (7 - nb_frames)) & 0x1) as i32;
        if packet_stream_channels == 2 {
            lbrr |= ((packet[frame0_offset] >> (6 - 2 * nb_frames)) & 0x1) as i32;
        }
        Ok(lbrr != 0)
    }

    /// Decode an Opus packet into interleaved `i16` PCM samples.
    ///
    /// `data` is the compressed Opus packet. `pcm` must be large enough to
    /// hold `frame_size * channels` samples. `frame_size` is the maximum
    /// number of samples per channel to decode.
    ///
    /// Returns the number of decoded samples per channel on success.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decode
    pub fn decode(
        &mut self,
        data: &[u8],
        pcm: &mut [i16],
        frame_size: i32,
        decode_fec: bool,
    ) -> Result<usize, Error> {
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let mut frame_size = frame_size;
        if !data.is_empty() && !decode_fec {
            let nb_samples = opus_packet_get_nb_samples_raw(data, self.fs);
            if nb_samples > 0 {
                frame_size = frame_size.min(nb_samples);
            } else {
                return Err(Error::InvalidPacket);
            }
        }
        debug_assert!(self.channels == 1 || self.channels == 2);
        let vla = (frame_size * self.channels) as usize;
        let mut out: Vec<f32> = vec![0.0; vla];
        let ret = self.decode_native(
            data,
            &mut out,
            frame_size,
            decode_fec as i32,
            false,
            None,
            1,
            None,
            0,
        );
        if ret < 0 {
            Err(Error::from_code(ret))
        } else {
            celt_float2int16(&out, pcm, (ret * self.channels) as usize);
            Ok(ret as usize)
        }
    }

    /// Decode an Opus packet into interleaved `f32` PCM samples.
    ///
    /// `data` is the compressed Opus packet. `pcm` must be large enough to
    /// hold `frame_size * channels` samples. `frame_size` is the maximum
    /// number of samples per channel to decode.
    ///
    /// Returns the number of decoded samples per channel on success.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decode_float
    pub fn decode_float(
        &mut self,
        data: &[u8],
        pcm: &mut [f32],
        frame_size: i32,
        decode_fec: bool,
    ) -> Result<usize, Error> {
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let ret = self.decode_native(
            data,
            pcm,
            frame_size,
            decode_fec as i32,
            false,
            None,
            0,
            None,
            0,
        );
        if ret < 0 {
            Err(Error::from_code(ret))
        } else {
            Ok(ret as usize)
        }
    }

    /// Decode an Opus packet into interleaved 24-bit PCM samples in `i32`.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decode24
    pub fn decode24(
        &mut self,
        data: &[u8],
        pcm: &mut [i32],
        frame_size: i32,
        decode_fec: bool,
    ) -> Result<usize, Error> {
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let mut frame_size = frame_size;
        if !data.is_empty() && !decode_fec {
            let nb_samples = opus_packet_get_nb_samples_raw(data, self.fs);
            if nb_samples > 0 {
                frame_size = frame_size.min(nb_samples);
            } else {
                return Err(Error::InvalidPacket);
            }
        }
        debug_assert!(self.channels == 1 || self.channels == 2);
        let vla = (frame_size * self.channels) as usize;
        let mut out: Vec<f32> = vec![0.0; vla];
        let ret = self.decode_native(
            data,
            &mut out,
            frame_size,
            decode_fec as i32,
            false,
            None,
            0,
            None,
            0,
        );
        if ret < 0 {
            Err(Error::from_code(ret))
        } else {
            for i in 0..(ret * self.channels) as usize {
                pcm[i] = float2int(32768.0f32 * 256.0f32 * out[i]);
            }
            Ok(ret as usize)
        }
    }

    /// Decode PLC audio using a pre-parsed DRED state into interleaved `i16`.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_dred_decode
    #[cfg(feature = "dred")]
    pub fn decode_dred(
        &mut self,
        dred: &OpusDRED,
        dred_offset: i32,
        pcm: &mut [i16],
        frame_size: i32,
    ) -> Result<usize, Error> {
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        debug_assert!(self.channels == 1 || self.channels == 2);
        let mut out = vec![0.0f32; (frame_size * self.channels) as usize];
        let ret = self.decode_native(
            &[],
            &mut out,
            frame_size,
            0,
            false,
            None,
            1,
            Some(dred),
            dred_offset,
        );
        if ret < 0 {
            Err(Error::from_code(ret))
        } else {
            // Upstream converts each sample with `RES2INT16`, never the SIMD batch conversion.
            let n = (ret * self.channels) as usize;
            for (sample, &x) in pcm[..n].iter_mut().zip(&out[..n]) {
                *sample = float2int16(x);
            }
            Ok(ret as usize)
        }
    }

    /// Decode PLC audio using a pre-parsed DRED state into interleaved `i32` (24-bit range).
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_dred_decode24
    #[cfg(feature = "dred")]
    pub fn decode_dred24(
        &mut self,
        dred: &OpusDRED,
        dred_offset: i32,
        pcm: &mut [i32],
        frame_size: i32,
    ) -> Result<usize, Error> {
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        debug_assert!(self.channels == 1 || self.channels == 2);
        let mut out = vec![0.0f32; (frame_size * self.channels) as usize];
        let ret = self.decode_native(
            &[],
            &mut out,
            frame_size,
            0,
            false,
            None,
            1,
            Some(dred),
            dred_offset,
        );
        if ret < 0 {
            Err(Error::from_code(ret))
        } else {
            for i in 0..(ret * self.channels) as usize {
                pcm[i] = float2int(32768.0f32 * 256.0f32 * out[i]);
            }
            Ok(ret as usize)
        }
    }

    /// Decode PLC audio using a pre-parsed DRED state into interleaved `f32`.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_dred_decode_float
    #[cfg(feature = "dred")]
    pub fn decode_dred_float(
        &mut self,
        dred: &OpusDRED,
        dred_offset: i32,
        pcm: &mut [f32],
        frame_size: i32,
    ) -> Result<usize, Error> {
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let ret = self.decode_native(
            &[],
            pcm,
            frame_size,
            0,
            false,
            None,
            0,
            Some(dred),
            dred_offset,
        );
        if ret < 0 {
            Err(Error::from_code(ret))
        } else {
            Ok(ret as usize)
        }
    }

    /// Return decoded sample count for a packet using the decoder sample rate.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_get_nb_samples
    pub fn nb_samples(&self, packet: &[u8]) -> Result<usize, Error> {
        opus_packet_get_nb_samples(packet, self.fs)
    }

    // -- Type-safe CTL getters and setters --

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn set_gain(&mut self, gain: i32) -> Result<(), Error> {
        if !(-32768..=32767).contains(&gain) {
            return Err(Error::BadArg);
        }
        self.decode_gain = gain;
        Ok(())
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn gain(&self) -> i32 {
        self.decode_gain
    }

    /// Returns the bandwidth of the last packet, or `None` before the first packet.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        Bandwidth::try_from(self.bandwidth).ok()
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn sample_rate(&self) -> SampleRate {
        // `new` takes a `SampleRate`, so the fallback is never used.
        SampleRate::try_from(self.fs).unwrap_or(SampleRate::Hz48000)
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn final_range(&self) -> u32 {
        self.range_final
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn pitch(&mut self) -> i32 {
        if self.prev_mode == Mode::CeltOnly as i32 {
            self.celt_dec.postfilter_period
        } else {
            self.dec_control.prev_pitch_lag
        }
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn last_packet_duration(&self) -> i32 {
        self.last_packet_duration
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.celt_dec.disable_inv = i32::from(phase_inversion);
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn phase_inversion(&self) -> PhaseInversion {
        if self.celt_dec.disable_inv != 0 {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        }
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        let complexity = i32::from(complexity.get());
        self.complexity = complexity;
        self.celt_dec.complexity = complexity;
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn complexity(&self) -> Complexity {
        Complexity::saturating_from(self.complexity)
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn set_extensions(&mut self, extensions: Extensions) {
        self.ignore_extensions = extensions == Extensions::Disabled;
    }

    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn extensions(&self) -> Extensions {
        if self.ignore_extensions {
            Extensions::Disabled
        } else {
            Extensions::Enabled
        }
    }

    /// Enable or disable OSCE bandwidth extension (BWE).
    ///
    /// When enabled and conditions are met (complexity >= 4, 48kHz output,
    /// 16kHz internal, SILK-only mode), the decoder extends SILK wideband
    /// audio to fullband using a neural network.
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[cfg(feature = "osce")]
    pub fn set_osce_bwe(&mut self, bwe: OsceBwe) {
        self.dec_control.enable_osce_bwe = bwe == OsceBwe::Enabled;
    }

    /// Returns whether OSCE bandwidth extension is enabled.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[cfg(feature = "osce")]
    pub fn osce_bwe(&self) -> OsceBwe {
        if self.dec_control.enable_osce_bwe {
            OsceBwe::Enabled
        } else {
            OsceBwe::Disabled
        }
    }

    /// Loads the built-in deep PLC and OSCE models, replacing any loaded from a blob.
    ///
    /// [`OpusDecoder::new`] already loads them, as upstream's decoder init does.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_init
    #[cfg(feature = "builtin-weights")]
    pub fn load_dnn_weights(&mut self) -> Result<(), Error> {
        if !self.lpcnet.load_builtin() {
            return Err(Error::InternalError);
        }
        #[cfg(feature = "osce")]
        if !crate::dnn::osce::osce_load_builtin_models(&mut self.silk_dec.osce_model) {
            return Err(Error::InternalError);
        }
        Ok(())
    }

    /// Load DNN models from an external binary weight blob.
    ///
    /// The blob must be in the upstream "DNNw" format.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[cfg(feature = "deep-plc")]
    pub fn set_dnn_blob(&mut self, data: &[u8]) -> Result<(), Error> {
        let arrays = crate::dnn::weights::load_weights(data).ok_or(Error::BadArg)?;
        self.load_dnn_from_arrays(&arrays)
    }

    #[cfg(feature = "deep-plc")]
    fn load_dnn_from_arrays(
        &mut self,
        arrays: &[crate::dnn::nnet::WeightArray],
    ) -> Result<(), Error> {
        if !self.lpcnet.load_model(arrays) {
            return Err(Error::InternalError);
        }
        #[cfg(feature = "osce")]
        {
            if !crate::dnn::osce::osce_load_models_from_arrays(
                &mut self.silk_dec.osce_model,
                arrays,
            ) {
                return Err(Error::InternalError);
            }
        }
        Ok(())
    }

    /// Reset decoder state to the post-init baseline.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn reset(&mut self) {
        self.celt_dec.reset();
        silk_reset_decoder(&mut self.silk_dec);
        #[cfg(feature = "deep-plc")]
        crate::dnn::lpcnet::lpcnet_plc_reset(&mut self.lpcnet);
        self.stream_channels = self.channels;
        self.bandwidth = 0;
        self.mode = 0;
        self.prev_mode = 0;
        self.frame_size = self.fs / 400;
        self.prev_redundancy = 0;
        self.last_packet_duration = 0;
        self.softclip_mem = [0.0; 2];
        self.range_final = 0;
    }
}

/// Internal decoder invariant checks used in debug builds.
///
/// Upstream C: src/opus_decoder.c:validate_opus_decoder
fn validate_opus_decoder(st: &OpusDecoder) {
    debug_assert!(st.channels == 1 || st.channels == 2);
    debug_assert!(
        st.fs == 48000
            || st.fs == 24000
            || st.fs == 16000
            || st.fs == 12000
            || st.fs == 8000
            || cfg!(feature = "qext") && st.fs == 96000
    );
    debug_assert!(st.dec_control.api_sample_rate == st.fs);
    debug_assert!(
        st.dec_control.internal_sample_rate == 0
            || st.dec_control.internal_sample_rate == 16000
            || st.dec_control.internal_sample_rate == 12000
            || st.dec_control.internal_sample_rate == 8000
    );
    debug_assert!(st.dec_control.n_channels_api == st.channels as usize);
    debug_assert!(
        st.dec_control.n_channels_internal == 0
            || st.dec_control.n_channels_internal == 1
            || st.dec_control.n_channels_internal == 2
    );
    debug_assert!(
        st.dec_control.payload_size_ms == 0
            || st.dec_control.payload_size_ms == 10
            || st.dec_control.payload_size_ms == 20
            || st.dec_control.payload_size_ms == 40
            || st.dec_control.payload_size_ms == 60
    );
    debug_assert!(st.stream_channels == 1 || st.stream_channels == 2);
}

/// Blend two overlapping signal segments using the CELT overlap window.
///
/// Upstream C: src/opus_decoder.c:smooth_fade
fn smooth_fade(
    in1: &[f32],
    in2: &[f32],
    out: &mut [f32],
    overlap: i32,
    channels: i32,
    window: &[f32],
    fs: i32,
) {
    let inc: i32 = 48000 / fs;
    let mut c: i32 = 0;
    while c < channels {
        let mut i: i32 = 0;
        while i < overlap {
            let w: f32 = window[(i * inc) as usize] * window[(i * inc) as usize];
            out[(i * channels + c) as usize] = w * in2[(i * channels + c) as usize]
                + (1.0f32 - w) * in1[(i * channels + c) as usize];
            i += 1;
        }
        c += 1;
    }
}
/// Decode the packet mode from the TOC byte.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_mode
fn opus_packet_get_mode(data: &[u8]) -> i32 {
    if data[0] as i32 & 0x80 != 0 {
        Mode::CeltOnly as i32
    } else if data[0] as i32 & 0x60 == 0x60 {
        Mode::Hybrid as i32
    } else {
        Mode::SilkOnly as i32
    }
}
/// Upstream C: src/opus_decoder.c:opus_decode_frame
fn opus_decode_frame(
    st: &mut OpusDecoder,
    data: Option<&[u8]>,
    pcm: &mut [f32],
    mut frame_size: i32,
    decode_fec: i32,
    #[cfg(feature = "qext")] qext_payload: Option<&[u8]>,
) -> i32 {
    let mut i: i32;
    let mut silk_ret: i32;
    let mut celt_ret: i32 = 0;
    // f2_5 * channels max: 240 * 2 = 480 (QEXT 96kHz stereo).
    const MAX_F2_5_CH: usize = 480;
    // data_copy must be declared before dec so it outlives the borrow.
    // ec_dec_init requires &mut [u8]; decoder only reads from it.
    // Use stack buffer to avoid heap allocation. Max 1275 bytes per standard packet,
    // up to QEXT_PACKET_SIZE_CAP (3825) with QEXT.
    #[cfg(feature = "qext")]
    const MAX_DATA_COPY: usize = 3825; // QEXT_PACKET_SIZE_CAP
    #[cfg(not(feature = "qext"))]
    const MAX_DATA_COPY: usize = 1275;
    let mut data_copy = [0u8; MAX_DATA_COPY];
    let data_copy_len = match data {
        Some(d) if d.len() > MAX_DATA_COPY => return Error::InvalidPacket as i32,
        Some(d) => {
            data_copy[..d.len()].copy_from_slice(d);
            d.len()
        }
        None => 0,
    };
    let mut dec: EcDec = EcDec {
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
    let mut silk_frame_size: i32 = 0;

    let mut pcm_transition_silk_size: i32;
    let mut pcm_transition_celt_size: i32;

    let mut audiosize: i32;
    let mode: i32;
    let bandwidth: i32;
    let mut transition: i32 = 0;
    let mut start_band: i32;
    let mut redundancy: i32 = 0;
    let mut redundancy_bytes: i32 = 0;
    let mut celt_to_silk: i32 = 0;
    let mut c: i32;

    let mut redundant_rng: u32 = 0;

    let mut len = data.map_or(0i32, |d| d.len() as i32);
    let data = if len <= 1 { None } else { data };
    let f20: i32 = st.fs / 50;
    let f10: i32 = f20 >> 1;
    let f5: i32 = f10 >> 1;
    let f2_5: i32 = f5 >> 1;
    if frame_size < f2_5 {
        return Error::BufferTooSmall as i32;
    }
    frame_size = if frame_size < st.fs / 25 * 3 {
        frame_size
    } else {
        st.fs / 25 * 3
    };
    if data.is_none() {
        frame_size = if frame_size < st.frame_size {
            frame_size
        } else {
            st.frame_size
        };
    }
    if data.is_some() {
        audiosize = st.frame_size;
        mode = st.mode;
        bandwidth = st.bandwidth;
        dec = ec_dec_init(&mut data_copy[..data_copy_len]);
    } else {
        audiosize = frame_size;
        mode = if st.prev_redundancy != 0 {
            Mode::CeltOnly as i32
        } else {
            st.prev_mode
        };
        bandwidth = 0;
        if mode == 0 {
            for sample in pcm[..(audiosize * st.channels) as usize].iter_mut() {
                *sample = 0 as f32;
            }
            return audiosize;
        }
        if audiosize > f20 {
            let mut pcm_off: usize = 0;
            loop {
                let ret: i32 = opus_decode_frame(
                    st,
                    None,
                    &mut pcm[pcm_off..],
                    if audiosize < f20 { audiosize } else { f20 },
                    0,
                    #[cfg(feature = "qext")]
                    None,
                );
                if ret < 0 {
                    return ret;
                }
                pcm_off += (ret * st.channels) as usize;
                audiosize -= ret;
                if audiosize <= 0 {
                    break;
                }
            }
            return frame_size;
        } else if audiosize < f20 {
            if audiosize > f10 {
                audiosize = f10;
            } else if mode != Mode::SilkOnly as i32 && audiosize > f5 && audiosize < f10 {
                audiosize = f5;
            }
        }
    }
    let celt_accum: i32 = (mode != Mode::CeltOnly as i32) as i32;
    pcm_transition_silk_size = 1;
    pcm_transition_celt_size = 1;
    if data.is_some()
        && st.prev_mode > 0
        && (mode == Mode::CeltOnly as i32
            && st.prev_mode != Mode::CeltOnly as i32
            && st.prev_redundancy == 0
            || mode != Mode::CeltOnly as i32 && st.prev_mode == Mode::CeltOnly as i32)
    {
        transition = 1;
        if mode == Mode::CeltOnly as i32 {
            pcm_transition_celt_size = f5 * st.channels;
        } else {
            pcm_transition_silk_size = f5 * st.channels;
        }
    }
    // f5 * channels max: 480 * 2 = 960 (QEXT 96kHz stereo).
    const MAX_F5_CH: usize = 960;
    let vla = pcm_transition_celt_size as usize;
    debug_assert!(vla <= MAX_F5_CH);
    let mut pcm_transition_celt = [0.0f32; MAX_F5_CH];
    if transition != 0 && mode == Mode::CeltOnly as i32 {
        opus_decode_frame(
            st,
            None,
            &mut pcm_transition_celt,
            if f5 < audiosize { f5 } else { audiosize },
            0,
            #[cfg(feature = "qext")]
            None,
        );
    }
    if audiosize > frame_size {
        return Error::BadArg as i32;
    } else {
        frame_size = audiosize;
    }
    // In hybrid/SILK mode, SILK decodes directly into pcm (float).
    // If frame_size < f10, we need a temp buffer since SILK needs at least f10.
    let pcm_too_small = frame_size < f10;
    let pcm_silk_size: i32 = if mode != Mode::CeltOnly as i32 && pcm_too_small {
        f10 * st.channels
    } else {
        1
    };
    // f10 * channels max: 960 * 2 = 1920 (QEXT 96kHz stereo).
    const MAX_F10_CH: usize = 1920;
    let vla_0 = pcm_silk_size as usize;
    debug_assert!(vla_0 <= MAX_F10_CH);
    let mut pcm_silk = [0.0f32; MAX_F10_CH];
    if mode != Mode::CeltOnly as i32 {
        let mut decoded_samples: i32;
        let mut pcm_ptr_off: usize = 0;
        if st.prev_mode == Mode::CeltOnly as i32 {
            silk_reset_decoder(&mut st.silk_dec);
        }
        st.dec_control.payload_size_ms = if 10 > 1000 * audiosize / st.fs {
            10
        } else {
            1000 * audiosize / st.fs
        };
        if data.is_some() {
            st.dec_control.n_channels_internal = st.stream_channels;
            if mode == Mode::SilkOnly as i32 {
                if bandwidth == Bandwidth::Narrowband as i32 {
                    st.dec_control.internal_sample_rate = 8000;
                } else if bandwidth == Bandwidth::Mediumband as i32 {
                    st.dec_control.internal_sample_rate = 12000;
                } else if bandwidth == Bandwidth::Wideband as i32 {
                    st.dec_control.internal_sample_rate = 16000;
                } else {
                    st.dec_control.internal_sample_rate = 16000;
                    debug_assert!(false, "libopus: assert(0) called");
                }
            } else {
                st.dec_control.internal_sample_rate = 16000;
            }
        }
        // Set DNN control parameters based on complexity
        st.dec_control.enable_deep_plc = st.complexity >= 5;
        #[cfg(feature = "osce")]
        {
            st.dec_control.osce_method = 0; // OSCE_METHOD_NONE
            if st.complexity >= 6 {
                st.dec_control.osce_method = 1; // OSCE_METHOD_LACE
            }
            if st.complexity >= 7 {
                st.dec_control.osce_method = 2; // OSCE_METHOD_NOLACE
            }

            // BWE mode selection
            if st.complexity >= 4
                && st.dec_control.enable_osce_bwe
                && st.fs == 48000
                && st.dec_control.internal_sample_rate == 16000
                && (mode == Mode::SilkOnly as i32 || data.is_none())
            {
                // Request WB -> FB signal extension
                st.dec_control.osce_extended_mode = crate::dnn::osce::OSCE_MODE_SILK_BBWE;
            } else {
                // At this point, mode can only be Mode::SilkOnly or Mode::Hybrid
                st.dec_control.osce_extended_mode = if mode == Mode::SilkOnly as i32 {
                    crate::dnn::osce::OSCE_MODE_SILK_ONLY
                } else {
                    crate::dnn::osce::OSCE_MODE_HYBRID
                };
            }
            if st.prev_mode == Mode::CeltOnly as i32 {
                // Update extended mode for CELT->SILK transition
                st.dec_control.prev_osce_extended_mode = crate::dnn::osce::OSCE_MODE_CELT_ONLY;
            }
        }

        let lost_flag: i32 = if data.is_none() {
            1
        } else {
            2 * (decode_fec != 0) as i32
        };
        decoded_samples = 0;
        loop {
            let first_frame: i32 = (decoded_samples == 0) as i32;
            // SILK decodes into pcm directly, or pcm_silk if frame is too small
            let silk_out: &mut [f32] = if pcm_too_small {
                &mut pcm_silk[pcm_ptr_off..]
            } else {
                &mut pcm[pcm_ptr_off..]
            };
            silk_ret = silk_decode(
                &mut st.silk_dec,
                &mut st.dec_control,
                lost_flag,
                first_frame,
                &mut dec,
                silk_out,
                &mut silk_frame_size,
                #[cfg(feature = "deep-plc")]
                Some(&mut st.lpcnet),
                st.celt_dec.arch,
            );
            if silk_ret != 0 {
                if lost_flag != 0 {
                    silk_frame_size = frame_size;
                    let silk_out: &mut [f32] = if pcm_too_small {
                        &mut pcm_silk[pcm_ptr_off..]
                    } else {
                        &mut pcm[pcm_ptr_off..]
                    };
                    for s in silk_out[..(frame_size * st.channels) as usize].iter_mut() {
                        *s = 0.;
                    }
                } else {
                    return Error::InternalError as i32;
                }
            }
            pcm_ptr_off += (silk_frame_size * st.channels) as usize;
            decoded_samples += silk_frame_size;
            if decoded_samples >= frame_size {
                break;
            }
        }
        if pcm_too_small {
            pcm[..(frame_size * st.channels) as usize]
                .copy_from_slice(&pcm_silk[..(frame_size * st.channels) as usize]);
        }
    }
    start_band = 0;
    if decode_fec == 0
        && mode != Mode::CeltOnly as i32
        && data.is_some()
        && ec_tell(&dec) + 17 + 20 * (mode == Mode::Hybrid as i32) as i32 <= 8 * len
    {
        if mode == Mode::Hybrid as i32 {
            redundancy = ec_dec_bit_logp(&mut dec, 12);
        } else {
            redundancy = 1;
        }
        if redundancy != 0 {
            celt_to_silk = ec_dec_bit_logp(&mut dec, 1);
            redundancy_bytes = if mode == Mode::Hybrid as i32 {
                ec_dec_uint(&mut dec, 256) as i32 + 2
            } else {
                len - ((ec_tell(&dec) + 7) >> 3)
            };
            len -= redundancy_bytes;
            if (len * 8) < ec_tell(&dec) {
                len = 0;
                redundancy_bytes = 0;
                redundancy = 0;
            }
            dec.storage = (dec.storage as u32).wrapping_sub(redundancy_bytes as u32) as u32 as u32;
        }
    }
    if mode != Mode::CeltOnly as i32 {
        start_band = 17;
    }
    if redundancy != 0 {
        transition = 0;
        pcm_transition_silk_size = 1;
    }
    let vla_1 = pcm_transition_silk_size as usize;
    debug_assert!(vla_1 <= MAX_F5_CH);
    let mut pcm_transition_silk = [0.0f32; MAX_F5_CH];
    if transition != 0 && mode != Mode::CeltOnly as i32 {
        opus_decode_frame(
            st,
            None,
            &mut pcm_transition_silk,
            if f5 < audiosize { f5 } else { audiosize },
            0,
            #[cfg(feature = "qext")]
            None,
        );
    }

    let celt_dec = &mut st.celt_dec;

    if bandwidth != 0 {
        let mut endband: i32 = 21;
        match Bandwidth::try_from(bandwidth) {
            Ok(Bandwidth::Narrowband) => {
                endband = 13;
            }
            Ok(Bandwidth::Mediumband | Bandwidth::Wideband) => {
                endband = 17;
            }
            Ok(Bandwidth::Superwideband) => {
                endband = 19;
            }
            Ok(Bandwidth::Fullband) => {
                endband = 21;
            }
            Err(_) => {
                debug_assert!(false, "libopus: assert(0) called");
            }
        }
        celt_dec.end = endband;
    }
    celt_dec.stream_channels = st.stream_channels as usize;
    let redundant_audio_size: i32 = if redundancy != 0 { f5 * st.channels } else { 1 };
    let vla_2 = redundant_audio_size as usize;
    debug_assert!(vla_2 <= MAX_F5_CH);
    let mut redundant_audio = [0.0f32; MAX_F5_CH];
    if redundancy != 0 && celt_to_silk != 0 {
        celt_dec.start = 0;
        celt_decode_with_ec(
            celt_dec,
            Some(&data.unwrap()[len as usize..len as usize + redundancy_bytes as usize]),
            &mut redundant_audio,
            f5,
            None,
            0,
            #[cfg(feature = "deep-plc")]
            None,
            #[cfg(feature = "qext")]
            None,
        );
        redundant_rng = celt_dec.rng;
    }
    celt_dec.start = start_band;
    #[cfg(feature = "osce")]
    let celt_decode_enabled = mode != Mode::SilkOnly as i32
        && st.dec_control.osce_extended_mode != crate::dnn::osce::OSCE_MODE_SILK_BBWE;
    #[cfg(not(feature = "osce"))]
    let celt_decode_enabled = mode != Mode::SilkOnly as i32;
    if celt_decode_enabled {
        let celt_frame_size: i32 = if f20 < frame_size { f20 } else { frame_size };
        if mode != st.prev_mode && st.prev_mode > 0 && st.prev_redundancy == 0 {
            celt_dec.reset();
        }
        celt_ret = celt_decode_with_ec(
            celt_dec,
            if decode_fec != 0 {
                None
            } else {
                data.as_ref().map(|d| &d[..len as usize])
            },
            &mut pcm[..(celt_frame_size * st.channels) as usize],
            celt_frame_size,
            Some(&mut dec),
            celt_accum,
            #[cfg(feature = "deep-plc")]
            Some(&mut st.lpcnet),
            #[cfg(feature = "qext")]
            qext_payload,
        );
        st.range_final = celt_dec.rng;
    } else {
        let silence: [u8; 2] = [0xff, 0xff];
        if celt_accum == 0 {
            for sample in pcm[..(frame_size * st.channels) as usize].iter_mut() {
                *sample = 0 as f32;
            }
        }
        if st.prev_mode == Mode::Hybrid as i32
            && !(redundancy != 0 && celt_to_silk != 0 && st.prev_redundancy != 0)
        {
            celt_dec.start = 0;
            celt_decode_with_ec(
                celt_dec,
                Some(&silence[..2]),
                &mut pcm[..(f2_5 * st.channels) as usize],
                f2_5,
                None,
                celt_accum,
                #[cfg(feature = "deep-plc")]
                None,
                #[cfg(feature = "qext")]
                None,
            );
        }
        st.range_final = dec.rng;
    }
    // In older C code: SILK decoded to int16 buffer, then mixed here.
    // In C 1.6.1: SILK decodes to float directly into pcm, CELT accumulates on top.
    // The mixing loop is no longer needed.
    let celt_mode = celt_dec.mode;
    let window = &celt_mode.window;
    if redundancy != 0 && celt_to_silk == 0 {
        celt_dec.reset();
        celt_dec.start = 0;
        celt_decode_with_ec(
            celt_dec,
            Some(&data.unwrap()[len as usize..len as usize + redundancy_bytes as usize]),
            &mut redundant_audio,
            f5,
            None,
            0,
            #[cfg(feature = "deep-plc")]
            None,
            #[cfg(feature = "qext")]
            None,
        );
        redundant_rng = celt_dec.rng;
        let fade_off = (st.channels * (frame_size - f2_5)) as usize;
        let red_off = (st.channels * f2_5) as usize;
        // Need a temporary copy for the in1 argument since pcm is also out
        let copy_len = (f2_5 * st.channels) as usize;
        debug_assert!(copy_len <= MAX_F2_5_CH);
        let mut in1_copy = [0.0f32; MAX_F2_5_CH];
        in1_copy[..copy_len].copy_from_slice(&pcm[fade_off..fade_off + copy_len]);
        smooth_fade(
            &in1_copy,
            &redundant_audio[red_off..],
            &mut pcm[fade_off..],
            f2_5,
            st.channels,
            window,
            st.fs,
        );
    }
    if redundancy != 0
        && celt_to_silk != 0
        && (st.prev_mode != Mode::SilkOnly as i32 || st.prev_redundancy != 0)
    {
        c = 0;
        while c < st.channels {
            i = 0;
            while i < f2_5 {
                pcm[(st.channels * i + c) as usize] =
                    redundant_audio[(st.channels * i + c) as usize];
                i += 1;
            }
            c += 1;
        }
        let red_off = (st.channels * f2_5) as usize;
        // Need a temporary copy for the in2 argument since pcm is also out
        let copy_len2 = (f2_5 * st.channels) as usize;
        debug_assert!(copy_len2 <= MAX_F2_5_CH);
        let mut in2_copy = [0.0f32; MAX_F2_5_CH];
        in2_copy[..copy_len2].copy_from_slice(&pcm[red_off..red_off + copy_len2]);
        smooth_fade(
            &redundant_audio[red_off..],
            &in2_copy[..copy_len2],
            &mut pcm[red_off..],
            f2_5,
            st.channels,
            window,
            st.fs,
        );
    }
    if transition != 0 {
        let pcm_transition: &[f32] = if mode == Mode::CeltOnly as i32 {
            &pcm_transition_celt
        } else {
            &pcm_transition_silk
        };
        if audiosize >= f5 {
            let ch_f2_5 = (st.channels * f2_5) as usize;
            pcm[..ch_f2_5].copy_from_slice(&pcm_transition[..ch_f2_5]);
            // Need a temporary copy for the in2 argument since pcm is also out
            debug_assert!(ch_f2_5 <= MAX_F2_5_CH);
            let mut in2_copy = [0.0f32; MAX_F2_5_CH];
            in2_copy[..ch_f2_5].copy_from_slice(&pcm[ch_f2_5..ch_f2_5 * 2]);
            smooth_fade(
                &pcm_transition[ch_f2_5..],
                &in2_copy,
                &mut pcm[ch_f2_5..],
                f2_5,
                st.channels,
                window,
                st.fs,
            );
        } else {
            // Need a temporary copy since pcm is both in2 and out
            let fade_len = (f2_5 * st.channels) as usize;
            debug_assert!(fade_len <= MAX_F2_5_CH);
            let mut in2_copy = [0.0f32; MAX_F2_5_CH];
            in2_copy[..fade_len].copy_from_slice(&pcm[..fade_len]);
            smooth_fade(
                pcm_transition,
                &in2_copy[..fade_len],
                pcm,
                f2_5,
                st.channels,
                window,
                st.fs,
            );
        }
    }
    if st.decode_gain != 0 {
        let gain: f32 = celt_exp2(6.488_141e-4_f32 * st.decode_gain as f32);
        i = 0;
        while i < frame_size * st.channels {
            pcm[i as usize] *= gain;
            i += 1;
        }
    }
    if len <= 1 {
        st.range_final = 0;
    } else {
        st.range_final ^= redundant_rng;
    }
    st.prev_mode = mode;
    st.prev_redundancy = (redundancy != 0 && celt_to_silk == 0) as i32;
    if celt_ret < 0 { celt_ret } else { audiosize }
}

#[cfg(feature = "dred")]
/// Queue DRED features for decode-time PLC/FEC synthesis.
///
/// Upstream C: src/opus_decoder.c:opus_decode_native
fn stage_dred_features_for_decode(
    st: &mut OpusDecoder,
    frame_size: i32,
    dred: &OpusDRED,
    dred_offset: i32,
) {
    // Upstream C: src/opus_decoder.c:opus_decode_native (ENABLE_DRED block)
    if dred.process_stage != 2 {
        return;
    }

    lpcnet_plc_fec_clear(&mut st.lpcnet);
    let f10 = st.fs / 100;
    let init_frames = if st.lpcnet.blend == 0 { 2 } else { 0 };
    let features_per_frame = 1.max(frame_size / f10);
    let needed_feature_frames = init_frames + features_per_frame;
    // Upstream adds in float, so offsets beyond 2^24 samples round.
    let dred_shift = (dred_offset as f32 + (dred.dred_offset * f10 / 4) as f32) / f10 as f32;
    let dred_frame_shift = double_to_int(f64::from(dred_shift).floor());

    for i in 0..needed_feature_frames {
        // Floor matches upstream; 5 ms overlap compensates for the 0.5 rounding.
        let feature_offset = init_frames - i - 2 + dred_frame_shift;
        if feature_offset >= 0 && feature_offset < 4 * dred.nb_latents {
            let start = feature_offset as usize * DRED_NUM_FEATURES;
            let end = start + DRED_NUM_FEATURES;
            if end <= dred.fec_features.len() {
                lpcnet_plc_fec_add(&mut st.lpcnet, Some(&dred.fec_features[start..end]));
            } else {
                debug_assert!(
                    false,
                    "libopus: DRED feature buffer bounds mismatch (start={start}, end={end}, len={})",
                    dred.fec_features.len()
                );
                lpcnet_plc_fec_add(&mut st.lpcnet, None);
            }
        } else if feature_offset >= 0 {
            lpcnet_plc_fec_add(&mut st.lpcnet, None);
        }
    }
}

impl OpusDecoder {
    /// Core decode path shared by the typed decode entry points.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decode_native
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_native(
        &mut self,
        data: &[u8],
        pcm: &mut [f32],
        frame_size: i32,
        decode_fec: i32,
        self_delimited: bool,
        packet_offset: Option<&mut i32>,
        soft_clip: i32,
        #[cfg(feature = "dred")] dred: Option<&OpusDRED>,
        #[cfg(not(feature = "dred"))] _dred: Option<&()>,
        dred_offset: i32,
    ) -> i32 {
        let mut i: i32;
        let mut nb_samples: usize = 0;
        let mut offset: i32 = 0;
        let mut toc: u8 = 0;
        let mut size: [i16; 48] = [0; 48];
        validate_opus_decoder(&*self);
        if !(0..=1).contains(&decode_fec) {
            return Error::BadArg as i32;
        }
        if (decode_fec != 0 || data.is_empty()) && frame_size % (self.fs / 400) != 0 {
            return Error::BadArg as i32;
        }
        #[cfg(feature = "dred")]
        if let Some(dred) = dred {
            stage_dred_features_for_decode(self, frame_size, dred, dred_offset);
        }
        #[cfg(not(feature = "dred"))]
        let _ = dred_offset;

        if data.is_empty() {
            let mut pcm_count: i32 = 0;
            loop {
                let ret = opus_decode_frame(
                    self,
                    None,
                    &mut pcm[(pcm_count * self.channels) as usize..],
                    frame_size - pcm_count,
                    0,
                    #[cfg(feature = "qext")]
                    None,
                );
                if ret < 0 {
                    return ret;
                }
                pcm_count += ret;
                if pcm_count >= frame_size {
                    break;
                }
            }
            debug_assert_eq!(pcm_count, frame_size);
            self.last_packet_duration = pcm_count;
            return pcm_count;
        }

        let packet_mode = opus_packet_get_mode(data);
        let packet_bandwidth = opus_packet_get_bandwidth_raw(data[0]);
        let packet_frame_size = opus_packet_get_samples_per_frame(data[0], self.fs);
        let packet_stream_channels = opus_packet_get_nb_channels_raw(data[0]);
        let mut padding_len: i32 = 0;
        let mut parsed_packet_offset: i32 = 0;
        let count = opus_packet_parse_impl(
            data,
            self_delimited,
            Some(&mut toc),
            None,
            &mut size,
            Some(&mut offset),
            Some(&mut parsed_packet_offset),
            Some(&mut padding_len),
        );
        if let Some(out_offset) = packet_offset {
            *out_offset = parsed_packet_offset;
        }
        if count < 0 {
            return count;
        }
        // For self-delimited multistream packets, extensions belong to the current
        // sub-packet, not the whole remaining payload.
        #[cfg(feature = "qext")]
        let padding_data = if padding_len > 0 && !self.ignore_extensions {
            let packet_len = if self_delimited && parsed_packet_offset > 0 {
                parsed_packet_offset as usize
            } else {
                data.len()
            };
            if packet_len >= padding_len as usize && packet_len <= data.len() {
                &data[packet_len - padding_len as usize..packet_len]
            } else {
                &[] as &[u8]
            }
        } else {
            &[] as &[u8]
        };
        let mut data = &data[offset as usize..];
        if decode_fec != 0 {
            let duration_copy: i32 = self.last_packet_duration;
            let mut ret_0: i32;
            if frame_size < packet_frame_size
                || packet_mode == Mode::CeltOnly as i32
                || self.mode == Mode::CeltOnly as i32
            {
                return self.decode_native(
                    &[][..],
                    pcm,
                    frame_size,
                    0,
                    false,
                    None,
                    soft_clip,
                    None,
                    0,
                );
            }
            if frame_size - packet_frame_size != 0 {
                ret_0 = self.decode_native(
                    &[][..],
                    pcm,
                    frame_size - packet_frame_size,
                    0,
                    false,
                    None,
                    soft_clip,
                    None,
                    0,
                );
                if ret_0 < 0 {
                    self.last_packet_duration = duration_copy;
                    return ret_0;
                }
                debug_assert_eq!(ret_0, frame_size - packet_frame_size);
            }
            self.mode = packet_mode;
            self.bandwidth = packet_bandwidth;
            self.frame_size = packet_frame_size;
            self.stream_channels = packet_stream_channels;
            ret_0 = opus_decode_frame(
                self,
                Some(&data[..size[0] as usize]),
                &mut pcm[(self.channels * (frame_size - packet_frame_size)) as usize..],
                packet_frame_size,
                1,
                #[cfg(feature = "qext")]
                None,
            );
            if ret_0 < 0 {
                return ret_0;
            } else {
                self.last_packet_duration = frame_size;
                return frame_size;
            }
        }
        if count * packet_frame_size > frame_size {
            return Error::BufferTooSmall as i32;
        }
        self.mode = packet_mode;
        self.bandwidth = packet_bandwidth;
        self.frame_size = packet_frame_size;
        self.stream_channels = packet_stream_channels;
        #[cfg(feature = "qext")]
        let mut iter = if !padding_data.is_empty() && !self.ignore_extensions {
            Some(crate::opus::extensions::OpusExtensionIterator::new(
                padding_data,
                count,
            ))
        } else {
            None
        };
        i = 0;
        while i < count {
            // Per-frame QEXT extension lookup
            #[cfg(feature = "qext")]
            let qext_payload_vec: Option<Vec<u8>>;
            #[cfg(feature = "qext")]
            {
                let mut ext_data: Option<crate::opus::extensions::ExtensionRef> = None;
                if let Some(ref mut it) = iter {
                    // Search forward until we find an extension for frame >= i,
                    // matching the C pattern of saving/restoring iterator state.
                    loop {
                        let frame_of_ext = ext_data.as_ref().map_or(-1, |e| e.frame);
                        if frame_of_ext >= i {
                            break;
                        }
                        let it_copy = it.clone();
                        match it.find(crate::celt::modes::data_96000::QEXT_EXTENSION_ID) {
                            Ok(Some(ext)) => {
                                if ext.frame > i {
                                    // Went past our frame — restore iterator
                                    *it = it_copy;
                                    ext_data = Some(ext);
                                    break;
                                }
                                ext_data = Some(ext);
                            }
                            _ => break,
                        }
                    }
                }
                qext_payload_vec = ext_data.and_then(|ext| {
                    if ext.frame == i {
                        Some(padding_data[ext.data_offset..ext.data_offset + ext.len].to_vec())
                    } else {
                        None
                    }
                });
            }
            let ret_1 = opus_decode_frame(
                self,
                Some(&data[..size[i as usize] as usize]),
                &mut pcm[(nb_samples * self.channels as usize)..],
                frame_size - nb_samples as i32,
                0,
                #[cfg(feature = "qext")]
                qext_payload_vec.as_deref(),
            );
            if ret_1 < 0 {
                return ret_1;
            }
            debug_assert_eq!(ret_1, packet_frame_size);
            data = &data[size[i as usize] as usize..];
            nb_samples += ret_1 as usize;
            i += 1;
        }
        self.last_packet_duration = nb_samples as i32;
        if soft_clip != 0 {
            opus_pcm_soft_clip_impl(
                pcm,
                nb_samples,
                self.channels as usize,
                &mut self.softclip_mem,
                self.celt_dec.arch,
            );
        } else {
            self.softclip_mem[1_usize] = 0 as f32;
            self.softclip_mem[0_usize] = self.softclip_mem[1_usize];
        }
        nb_samples as i32
    }
}

#[cfg(feature = "dred")]
fn dred_find_payload(data: &[u8]) -> Result<Option<(usize, usize, i32)>, i32> {
    let mut sizes = [0i16; 48];
    let mut packet_offset = 0i32;
    let mut padding_len = 0i32;
    let nb_frames = opus_packet_parse_impl(
        data,
        false,
        None,
        None,
        &mut sizes,
        None,
        Some(&mut packet_offset),
        Some(&mut padding_len),
    );
    if nb_frames < 0 {
        return Err(nb_frames);
    }
    if padding_len <= 0 {
        return Ok(None);
    }

    let packet_len = if packet_offset > 0 {
        packet_offset as usize
    } else {
        data.len()
    };
    if packet_len > data.len() || packet_len < padding_len as usize {
        return Err(Error::InvalidPacket as i32);
    }
    let padding_start = packet_len - padding_len as usize;
    let padding = &data[padding_start..packet_len];
    let frame_size = opus_packet_get_samples_per_frame(data[0], 48_000);
    let mut iter = crate::opus::extensions::OpusExtensionIterator::new(padding, nb_frames);

    loop {
        match iter.find(DRED_EXTENSION_ID).map_err(Error::code)? {
            None => return Ok(None),
            Some(ext) => {
                let payload_start = ext.data_offset;
                let payload_end = payload_start + ext.len;
                let payload = &padding[payload_start..payload_end];
                if payload.len() > DRED_EXPERIMENTAL_BYTES
                    && payload[0] == b'D'
                    && payload[1] == DRED_EXPERIMENTAL_VERSION as u8
                {
                    let dred_frame_offset = ext.frame * frame_size / 120;
                    return Ok(Some((
                        padding_start + payload_start + DRED_EXPERIMENTAL_BYTES,
                        payload.len() - DRED_EXPERIMENTAL_BYTES,
                        dred_frame_offset,
                    )));
                }
            }
        }
    }
}

#[cfg(feature = "dred")]
impl OpusDREDDecoder {
    /// Parse DRED data from a packet.
    ///
    /// Upstream C: src/opus_decoder.c:opus_dred_parse
    pub fn parse(
        &mut self,
        dred: &mut OpusDRED,
        data: &[u8],
        max_dred_samples: i32,
        sampling_rate: i32,
        dred_end: Option<&mut i32>,
        defer_processing: bool,
    ) -> i32 {
        if sampling_rate <= 0 {
            return Error::BadArg as i32;
        }
        if !self.loaded {
            return Error::Unimplemented as i32;
        }

        dred.process_stage = -1;
        let payload = match dred_find_payload(data) {
            Ok(payload) => payload,
            Err(err) => return err,
        };

        let Some((start, payload_len, dred_frame_offset)) = payload else {
            if let Some(end) = dred_end {
                *end = 0;
            }
            return 0;
        };

        // Upstream's int arithmetic wraps on extreme arguments.
        let offset = 100i32.wrapping_mul(max_dred_samples) / sampling_rate;
        let min_feature_frames = 2i32
            .wrapping_add(offset)
            .min((2 * DRED_NUM_REDUNDANCY_FRAMES) as i32)
            .max(0) as usize;
        dred_ec_decode(
            dred,
            &data[start..start + payload_len],
            payload_len,
            min_feature_frames,
            dred_frame_offset,
        );
        if !defer_processing {
            if dred.process_stage == 1 {
                dred_process_impl(self, dred);
            } else if dred.process_stage != 2 {
                return Error::BadArg as i32;
            }
        }
        if let Some(end) = dred_end {
            *end = 0.max(dred.dred_offset.wrapping_neg().wrapping_mul(sampling_rate) / 400);
        }
        let latent_samples = dred.nb_latents.wrapping_mul(sampling_rate) / 25;
        let offset_samples = dred.dred_offset.wrapping_mul(sampling_rate) / 400;
        0.max(latent_samples.wrapping_sub(offset_samples))
    }

    /// Process parsed DRED data: run RDOVAE decoder to reconstruct features.
    ///
    /// Upstream C: src/opus_decoder.c:opus_dred_process
    pub fn process(&self, src: &OpusDRED, dst: &mut OpusDRED) -> i32 {
        if src.process_stage != 1 && src.process_stage != 2 {
            return Error::BadArg as i32;
        }
        if !self.loaded {
            return Error::Unimplemented as i32;
        }

        if !std::ptr::eq(src as *const OpusDRED, dst as *const OpusDRED) {
            *dst = src.clone();
        }
        if dst.process_stage == 2 {
            return OPUS_OK;
        }
        dred_process_impl(self, dst);
        OPUS_OK
    }
}

/// Return packet bandwidth from the TOC byte (raw `i32` for internal use).
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_bandwidth
pub(crate) fn opus_packet_get_bandwidth_raw(toc: u8) -> i32 {
    let mut bandwidth: i32;
    if toc as i32 & 0x80 != 0 {
        bandwidth = Bandwidth::Mediumband as i32 + (toc as i32 >> 5 & 0x3);
        if bandwidth == Bandwidth::Mediumband as i32 {
            bandwidth = Bandwidth::Narrowband as i32;
        }
    } else if toc as i32 & 0x60 == 0x60 {
        bandwidth = if toc as i32 & 0x10 != 0 {
            Bandwidth::Fullband as i32
        } else {
            Bandwidth::Superwideband as i32
        };
    } else {
        bandwidth = Bandwidth::Narrowband as i32 + (toc as i32 >> 5 & 0x3);
    }
    bandwidth
}

/// Return packet bandwidth from the TOC byte.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_bandwidth
pub fn opus_packet_get_bandwidth(toc: u8) -> crate::enums::Bandwidth {
    // All branches produce valid OPUS_BANDWIDTH_* constants
    crate::enums::Bandwidth::try_from(opus_packet_get_bandwidth_raw(toc)).unwrap()
}

/// Return the stream channel count from the TOC byte (raw `i32` for internal use).
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_channels
pub(crate) fn opus_packet_get_nb_channels_raw(toc: u8) -> i32 {
    if toc as i32 & 0x4 != 0 { 2 } else { 1 }
}

/// Return the stream channel count encoded in the TOC byte.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_channels
pub fn opus_packet_get_nb_channels(toc: u8) -> crate::enums::Channels {
    if toc as i32 & 0x4 != 0 {
        crate::enums::Channels::Stereo
    } else {
        crate::enums::Channels::Mono
    }
}

/// Return the number of frames in an Opus packet (raw `i32` for internal use).
///
/// Returns a negative `OPUS_*` code on malformed/truncated headers.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_frames
pub(crate) fn opus_packet_get_nb_frames_raw(packet: &[u8]) -> i32 {
    if packet.is_empty() {
        return Error::BadArg as i32;
    }
    let count = packet[0] & 0x3;
    if count == 0 {
        1
    } else if count != 3 {
        2
    } else if packet.len() < 2 {
        Error::InvalidPacket as i32
    } else {
        (packet[1] & 0x3f) as i32
    }
}

/// Return the number of frames in an Opus packet.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_frames
pub fn opus_packet_get_nb_frames(packet: &[u8]) -> Result<usize, crate::error::Error> {
    let ret = opus_packet_get_nb_frames_raw(packet);
    if ret < 0 {
        Err(crate::error::Error::from_code(ret))
    } else {
        Ok(ret as usize)
    }
}

/// Return decoded sample count for a packet at the given sample rate (raw `i32` for internal use).
///
/// Enforces the Opus 120 ms maximum packet duration.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_samples
pub(crate) fn opus_packet_get_nb_samples_raw(packet: &[u8], fs: i32) -> i32 {
    let count: i32 = opus_packet_get_nb_frames_raw(packet);
    if count < 0 {
        return count;
    }
    let samples = count * opus_packet_get_samples_per_frame(packet[0], fs);
    if samples * 25 > fs * 3 {
        Error::InvalidPacket as i32
    } else {
        samples
    }
}

/// Return decoded sample count for a packet at the given sample rate.
///
/// Enforces the Opus 120 ms maximum packet duration.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_samples
pub fn opus_packet_get_nb_samples(packet: &[u8], fs: i32) -> Result<usize, crate::error::Error> {
    let ret = opus_packet_get_nb_samples_raw(packet, fs);
    if ret < 0 {
        Err(crate::error::Error::from_code(ret))
    } else {
        Ok(ret as usize)
    }
}

#[cfg(all(test, feature = "dred"))]
mod tests {
    use super::*;
    use crate::dnn::dred::config::DRED_MAX_LATENTS;
    #[test]
    fn stage_dred_features_blend_zero_queues_expected_frames() {
        let mut dec = OpusDecoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        dec.lpcnet.blend = 0;

        let mut dred = OpusDRED::new();
        dred.process_stage = 2;
        dred.nb_latents = 1;
        for frame_idx in 0..4 {
            let start = frame_idx * DRED_NUM_FEATURES;
            dred.fec_features[start] = frame_idx as f32;
        }

        stage_dred_features_for_decode(&mut dec, 960, &dred, 960);

        assert_eq!(dec.lpcnet.fec_fill_pos, 3);
        assert_eq!(dec.lpcnet.fec_skip, 0);
        assert_eq!(dec.lpcnet.fec[0][0], 2.0);
        assert_eq!(dec.lpcnet.fec[1][0], 1.0);
        assert_eq!(dec.lpcnet.fec[2][0], 0.0);
    }

    #[test]
    fn stage_dred_features_queues_every_frame_of_a_full_packet() {
        let mut dec = OpusDecoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        dec.lpcnet.blend = 0;

        let mut dred = OpusDRED::new();
        dred.process_stage = 2;
        dred.nb_latents = DRED_MAX_LATENTS as i32;
        for frame_idx in 0..4 * DRED_MAX_LATENTS {
            dred.fec_features[frame_idx * DRED_NUM_FEATURES] = frame_idx as f32;
        }

        stage_dred_features_for_decode(&mut dec, 102 * 480, &dred, 103 * 480);

        assert_eq!(dec.lpcnet.fec_fill_pos, 4 * DRED_MAX_LATENTS);
        assert_eq!(dec.lpcnet.fec[0][0], 103.0);
        assert_eq!(dec.lpcnet.fec[103][0], 0.0);
    }

    #[test]
    fn stage_dred_features_non_processed_noop() {
        let mut dec = OpusDecoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        dec.lpcnet.fec_fill_pos = 2;
        dec.lpcnet.fec_skip = 7;

        let dred = OpusDRED::new();
        stage_dred_features_for_decode(&mut dec, 960, &dred, 0);

        assert_eq!(dec.lpcnet.fec_fill_pos, 2);
        assert_eq!(dec.lpcnet.fec_skip, 7);
    }

    #[test]
    fn dred_process_rejects_invalid_stage() {
        let dred_dec = OpusDREDDecoder::new();
        let mut src = OpusDRED::new();
        src.process_stage = 0;
        let mut dst = OpusDRED::new();
        let ret = dred_dec.process(&src, &mut dst);
        assert_eq!(ret, Error::BadArg as i32);
    }

    #[test]
    fn dred_process_requires_loaded_decoder() {
        let dred_dec = OpusDREDDecoder::new();
        let mut src = OpusDRED::new();
        src.process_stage = 2;
        let mut dst = OpusDRED::new();
        let ret = dred_dec.process(&src, &mut dst);
        assert_eq!(ret, Error::Unimplemented as i32);
    }

    #[cfg(feature = "builtin-weights")]
    #[test]
    fn dred_parse_empty_packet_is_invalid() {
        let mut dred_dec = OpusDREDDecoder::create().expect("dred decoder");
        let mut dred = OpusDRED::new();
        let mut dred_end = -1;
        let ret = dred_dec.parse(&mut dred, &[], 960, 48_000, Some(&mut dred_end), false);
        assert_eq!(ret, Error::InvalidPacket as i32);
        assert_eq!(dred_end, -1);
    }

    #[cfg(feature = "builtin-weights")]
    #[test]
    fn dred_process_copies_src_when_dst_is_distinct() {
        let dred_dec = OpusDREDDecoder::create().expect("dred decoder");
        let mut src = OpusDRED::new();
        src.process_stage = 2;
        src.nb_latents = 3;
        src.dred_offset = -7;
        src.fec_features[0] = 1.5;
        src.state[0] = -2.0;

        let mut dst = OpusDRED::new();
        let ret = dred_dec.process(&src, &mut dst);
        assert_eq!(ret, OPUS_OK);
        assert_eq!(dst.process_stage, 2);
        assert_eq!(dst.nb_latents, 3);
        assert_eq!(dst.dred_offset, -7);
        assert_eq!(dst.fec_features[0], 1.5);
        assert_eq!(dst.state[0], -2.0);
    }
}
