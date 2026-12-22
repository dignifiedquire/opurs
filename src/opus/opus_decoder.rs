//! Opus decoder.
//!
//! Upstream C: `src/opus_decoder.c`

use std::{fmt, mem};

#[cfg(feature = "dred")]
use crate::celt::float_cast::{double_to_int, float2int16};
#[cfg(all(feature = "builtin-weights", feature = "osce"))]
use crate::dnn::osce::osce_load_builtin_models;
#[cfg(all(feature = "deep-plc", feature = "osce"))]
use crate::dnn::osce::osce_load_models_from_arrays;
#[cfg(feature = "osce")]
use crate::dnn::osce::{
    OSCE_MODE_CELT_ONLY, OSCE_MODE_HYBRID, OSCE_MODE_SILK_BBWE, OSCE_MODE_SILK_ONLY,
};
#[cfg(feature = "deep-plc")]
use crate::dnn::{
    lpcnet::{LPCNetPLCState, lpcnet_plc_reset},
    nnet::WeightArray,
    weights::load_weights,
};
#[cfg(feature = "osce")]
use crate::enums::OsceBwe;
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
    opus::packet::{
        opus_packet_get_bandwidth, opus_packet_get_mode, opus_packet_get_nb_channels,
        opus_packet_get_nb_samples, opus_packet_get_nb_samples_raw,
        opus_packet_get_samples_per_frame, opus_packet_parse_impl, opus_pcm_soft_clip_impl,
    },
    silk::dec_api::{
        silk_DecControlStruct, silk_decode, silk_decoder, silk_init_decoder, silk_reset_decoder,
    },
};
#[cfg(feature = "qext")]
use crate::{celt::modes::data_96000::QEXT_EXTENSION_ID, opus::extensions::ExtensionRef};
#[cfg(feature = "dred")]
use crate::{
    dnn::dred::{
        config::{
            DRED_EXPERIMENTAL_BYTES, DRED_EXPERIMENTAL_VERSION, DRED_EXTENSION_ID,
            DRED_NUM_FEATURES, DRED_NUM_REDUNDANCY_FRAMES,
        },
        decoder::{
            Dred, DredDecoder, DredSpan, Processing, dred_ec_decode,
            opus_dred_process as dred_process_impl,
        },
    },
    dnn::lpcnet::{lpcnet_plc_fec_add, lpcnet_plc_fec_clear},
};

/// The input of a decode call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Input<'a> {
    /// A received packet. An empty packet is concealed as [`Input::Lost`] is.
    Packet(&'a [u8]),
    /// A lost packet, concealed for the duration of the output.
    Lost,
    /// A lost packet, recovered from the in-band FEC data of the packet after it.
    Fec(&'a [u8]),
}

impl<'a> Input<'a> {
    /// Returns the packet bytes, and the part of the packet to decode.
    pub(crate) fn into_parts(self) -> (&'a [u8], PacketPart) {
        match self {
            Input::Packet(data) => (data, PacketPart::Audio),
            Input::Lost => (&[], PacketPart::Audio),
            Input::Fec(data) => (data, PacketPart::Fec),
        }
    }
}

/// The part of a packet a decode reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PacketPart {
    /// The packet's own frames.
    Audio,
    /// The in-band FEC data for the frame before the packet.
    Fec,
}

/// The clipping a decode applies to its float output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Clip {
    /// The output is left as decoded.
    None,
    /// The output passes through the soft clipper.
    Soft,
}

#[derive(Clone)]
#[repr(C)]
/// A codec state decoding Opus packets into mono or stereo audio.
///
/// # Examples
///
/// ```
/// use opurs::{Application, Channels, Decoder, Encoder, Input, SampleRate};
///
/// let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)?;
/// let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo)?;
/// let mut packet = [0u8; 1500];
/// let mut pcm = [0i16; 2 * 960];
///
/// let len = encoder.encode(&pcm, &mut packet)?;
/// let samples = decoder.decode(Input::Packet(&packet[..len]), &mut pcm)?;
/// assert_eq!(samples, 960);
///
/// // A lost packet is concealed for the duration of the output, here 10 ms.
/// assert_eq!(decoder.decode(Input::Lost, &mut pcm[..2 * 480])?, 480);
///
/// // The packet after a lost one recovers it from its FEC data, and is then decoded itself.
/// let len = encoder.encode(&pcm, &mut packet)?;
/// decoder.decode(Input::Fec(&packet[..len]), &mut pcm)?;
/// decoder.decode(Input::Packet(&packet[..len]), &mut pcm)?;
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// Upstream C: include/opus.h:OpusDecoder
pub struct Decoder {
    pub(crate) celt_dec: OpusCustomDecoder,
    pub(crate) silk_dec: silk_decoder,
    pub(crate) channels: Channels,
    pub(crate) fs: SampleRate,
    pub(crate) dec_control: silk_DecControlStruct,
    pub(crate) decode_gain: i32,
    pub(crate) complexity: Complexity,
    #[cfg(feature = "deep-plc")]
    pub(crate) lpcnet: LPCNetPLCState,
    pub(crate) stream_channels: Channels,
    pub(crate) bandwidth: Option<Bandwidth>,
    pub(crate) mode: Option<Mode>,
    pub(crate) prev_mode: Option<Mode>,
    pub(crate) frame_size: i32,
    pub(crate) prev_redundancy: bool,
    pub(crate) last_packet_duration: i32,
    pub(crate) softclip_mem: [f32; 2],
    pub(crate) range_final: u32,
    pub(crate) ignore_extensions: bool,
    /// The float output of the integer decode calls.
    pcm_out: Vec<f32>,
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("sample_rate", &self.sample_rate())
            .field("channels", &self.channels)
            .finish_non_exhaustive()
    }
}
impl Decoder {
    /// Returns the channel count of the output.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn channels(&self) -> Channels {
        self.channels
    }
    /// Creates a decoder producing audio at `sample_rate`.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_init
    pub fn new(sample_rate: SampleRate, channels: Channels) -> Result<Self, Error> {
        let fs = i32::from(sample_rate);

        let mut st = Self {
            celt_dec: celt_decoder_init(fs, channels as usize).map_err(Error::from_code)?,
            silk_dec: silk_init_decoder(),
            channels,
            fs: sample_rate,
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
            complexity: Complexity::saturating_from(0),
            #[cfg(feature = "deep-plc")]
            lpcnet: LPCNetPLCState::new(),
            stream_channels: channels,
            bandwidth: None,
            mode: None,
            prev_mode: None,
            frame_size: fs / 400,
            prev_redundancy: false,
            last_packet_duration: 0,
            softclip_mem: [0.0; 2],
            range_final: 0,
            ignore_extensions: false,
            // C keeps this buffer on the stack.
            pcm_out: Vec::new(),
        };

        st.celt_dec.signalling = 0;
        st.celt_dec.arch = opus_select_arch();
        // Upstream's init loads the built-in OSCE models in `silk_InitDecoder` and the PLC,
        // FARGAN and PitchDNN models in `lpcnet_plc_init`.
        #[cfg(feature = "builtin-weights")]
        st.load_dnn_weights()?;

        Ok(st)
    }

    /// Decodes `input` into interleaved `i16` samples, and returns the samples per channel written.
    ///
    /// The frame size is `pcm.len()` divided by the channel count. It caps the samples decoded
    /// from a packet, and is the duration produced for [`Input::Lost`] and [`Input::Fec`], where
    /// it must be a multiple of 2.5 ms.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decode
    pub fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> Result<usize, Error> {
        let mut frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let (data, part) = input.into_parts();
        if !data.is_empty() && part == PacketPart::Audio {
            let nb_samples = opus_packet_get_nb_samples_raw(data, i32::from(self.fs));
            if nb_samples > 0 {
                frame_size = frame_size.min(nb_samples);
            } else {
                return Err(Error::InvalidPacket);
            }
        }
        let channels = i32::from(self.channels);
        let arch = self.celt_dec.arch;
        self.decode_through_scratch(
            (frame_size * channels) as usize,
            |st, out| {
                st.decode_native(
                    data,
                    out,
                    frame_size,
                    part,
                    false,
                    None,
                    Clip::Soft,
                    None,
                    0,
                )
            },
            |out, ret| celt_float2int16(out, pcm, (ret * channels) as usize, arch),
        )
    }

    /// Decodes `input` into interleaved `f32` samples, and returns the samples per channel written.
    ///
    /// The frame size is as for [`decode`](Self::decode).
    ///
    /// Upstream C: src/opus_decoder.c:opus_decode_float
    pub fn decode_float(&mut self, input: Input<'_>, pcm: &mut [f32]) -> Result<usize, Error> {
        let frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let (data, part) = input.into_parts();
        let ret = self.decode_native(
            data,
            pcm,
            frame_size,
            part,
            false,
            None,
            Clip::None,
            None,
            0,
        )?;
        Ok(ret as usize)
    }

    /// Decodes `input` into interleaved 24-bit samples in `i32`, and returns the samples per
    /// channel written.
    ///
    /// The frame size is as for [`decode`](Self::decode).
    ///
    /// Upstream C: src/opus_decoder.c:opus_decode24
    pub fn decode24(&mut self, input: Input<'_>, pcm: &mut [i32]) -> Result<usize, Error> {
        let mut frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let (data, part) = input.into_parts();
        if !data.is_empty() && part == PacketPart::Audio {
            let nb_samples = opus_packet_get_nb_samples_raw(data, i32::from(self.fs));
            if nb_samples > 0 {
                frame_size = frame_size.min(nb_samples);
            } else {
                return Err(Error::InvalidPacket);
            }
        }
        let channels = i32::from(self.channels);
        self.decode_through_scratch(
            (frame_size * channels) as usize,
            |st, out| {
                st.decode_native(
                    data,
                    out,
                    frame_size,
                    part,
                    false,
                    None,
                    Clip::None,
                    None,
                    0,
                )
            },
            |out, ret| {
                for i in 0..(ret * channels) as usize {
                    pcm[i] = float2int(32768.0f32 * 256.0f32 * out[i]);
                }
            },
        )
    }

    /// Conceals lost audio from `dred` into interleaved `i16` samples, and returns the samples
    /// per channel written.
    ///
    /// `offset` counts the samples from the start of the concealed audio to the start of the
    /// packet `dred` was parsed from. An `offset` above `i32::MAX` returns [`Error::BadArg`]. The
    /// frame size is as for [`Input::Lost`] in [`decode`](Self::decode).
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_dred_decode
    #[cfg(feature = "dred")]
    pub fn decode_dred(
        &mut self,
        dred: &Dred,
        offset: usize,
        pcm: &mut [i16],
    ) -> Result<usize, Error> {
        let dred_offset = i32::try_from(offset).map_err(|_| Error::BadArg)?;
        let frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let channels = i32::from(self.channels);
        self.decode_through_scratch(
            (frame_size * channels) as usize,
            |st, out| {
                st.decode_native(
                    &[],
                    out,
                    frame_size,
                    PacketPart::Audio,
                    false,
                    None,
                    Clip::Soft,
                    Some(dred),
                    dred_offset,
                )
            },
            |out, ret| {
                // Upstream converts each sample with `RES2INT16`, never the SIMD batch conversion.
                let n = (ret * channels) as usize;
                for (sample, &x) in pcm[..n].iter_mut().zip(&out[..n]) {
                    *sample = float2int16(x);
                }
            },
        )
    }

    /// Conceals lost audio from `dred` into interleaved 24-bit samples in `i32`, as
    /// [`decode_dred`](Self::decode_dred) does.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_dred_decode24
    #[cfg(feature = "dred")]
    pub fn decode_dred24(
        &mut self,
        dred: &Dred,
        offset: usize,
        pcm: &mut [i32],
    ) -> Result<usize, Error> {
        let dred_offset = i32::try_from(offset).map_err(|_| Error::BadArg)?;
        let frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let channels = i32::from(self.channels);
        self.decode_through_scratch(
            (frame_size * channels) as usize,
            |st, out| {
                st.decode_native(
                    &[],
                    out,
                    frame_size,
                    PacketPart::Audio,
                    false,
                    None,
                    Clip::Soft,
                    Some(dred),
                    dred_offset,
                )
            },
            |out, ret| {
                for i in 0..(ret * channels) as usize {
                    pcm[i] = float2int(32768.0f32 * 256.0f32 * out[i]);
                }
            },
        )
    }

    /// Conceals lost audio from `dred` into interleaved `f32` samples, as
    /// [`decode_dred`](Self::decode_dred) does.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_dred_decode_float
    #[cfg(feature = "dred")]
    pub fn decode_dred_float(
        &mut self,
        dred: &Dred,
        offset: usize,
        pcm: &mut [f32],
    ) -> Result<usize, Error> {
        let dred_offset = i32::try_from(offset).map_err(|_| Error::BadArg)?;
        let frame_size = self.channels.frame_size(pcm.len())?;
        if frame_size <= 0 {
            return Err(Error::BadArg);
        }
        let ret = self.decode_native(
            &[],
            pcm,
            frame_size,
            PacketPart::Audio,
            false,
            None,
            Clip::None,
            Some(dred),
            dred_offset,
        )?;
        Ok(ret as usize)
    }

    /// Decodes `samples` floats into the output scratch with `decode`, and passes them to
    /// `convert` with the samples per channel decoded.
    fn decode_through_scratch(
        &mut self,
        samples: usize,
        decode: impl FnOnce(&mut Self, &mut [f32]) -> Result<i32, Error>,
        convert: impl FnOnce(&[f32], i32),
    ) -> Result<usize, Error> {
        // The scratch leaves the decoder while the decoder writes it, and grows to the largest
        // frame decoded.
        let mut out = mem::take(&mut self.pcm_out);
        if out.len() < samples {
            out.reserve_exact(samples - out.len());
            out.resize(samples, 0.0);
        }
        let result = decode(self, &mut out[..samples]);
        if let Ok(ret) = result {
            convert(&out[..samples], ret);
        }
        self.pcm_out = out;
        result.map(|ret| ret as usize)
    }

    /// Returns the samples per channel in `packet` at the decoder's sample rate.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPacket`] if `packet` is malformed.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_get_nb_samples
    pub fn nb_samples(&self, packet: &[u8]) -> Result<usize, Error> {
        opus_packet_get_nb_samples(packet, i32::from(self.fs))
    }

    // -- Type-safe CTL getters and setters --

    /// Sets the output gain in Q8 dB, so 256 raises the output by 1 dB.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn set_gain(&mut self, gain: i16) {
        self.decode_gain = i32::from(gain);
    }

    /// Returns the output gain in Q8 dB.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn gain(&self) -> i16 {
        // `set_gain` is the only writer, so the gain fits `i16`.
        self.decode_gain as i16
    }

    /// Returns the bandwidth of the last packet, or `None` before the first packet.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn bandwidth(&self) -> Option<Bandwidth> {
        self.bandwidth
    }

    /// Returns the sample rate of the output.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.fs
    }

    /// Returns the range coder state after the last packet.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.range_final
    }

    /// Returns the pitch period of the last frame, in samples.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn pitch(&self) -> usize {
        let pitch = if self.prev_mode == Some(Mode::CeltOnly) {
            self.celt_dec.postfilter_period
        } else {
            self.dec_control.prev_pitch_lag
        };
        // Both periods are lengths, never negative.
        pitch as usize
    }

    /// Returns the samples per channel of the last packet decoded or concealed.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn last_packet_duration(&self) -> usize {
        // Every write stores a frame size, never negative.
        self.last_packet_duration as usize
    }

    /// Sets whether intensity stereo may invert the phase of a channel.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn set_phase_inversion(&mut self, phase_inversion: PhaseInversion) {
        self.celt_dec.disable_inv = i32::from(phase_inversion);
    }

    /// Returns the phase inversion setting.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn phase_inversion(&self) -> PhaseInversion {
        if self.celt_dec.disable_inv != 0 {
            PhaseInversion::Disabled
        } else {
            PhaseInversion::Enabled
        }
    }

    /// Sets the complexity.
    ///
    /// With the DNN features, it enables deep PLC from 5, LACE at 6 and NoLACE from 7.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn set_complexity(&mut self, complexity: Complexity) {
        self.complexity = complexity;
        self.celt_dec.complexity = i32::from(complexity.get());
    }

    /// Returns the complexity.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn complexity(&self) -> Complexity {
        self.complexity
    }

    /// Sets whether the decoder reads the extensions in packet padding.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn set_extensions(&mut self, extensions: Extensions) {
        self.ignore_extensions = extensions == Extensions::Disabled;
    }

    /// Returns the extension setting.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[must_use]
    pub fn extensions(&self) -> Extensions {
        if self.ignore_extensions {
            Extensions::Disabled
        } else {
            Extensions::Enabled
        }
    }

    /// Sets whether OSCE extends wideband SILK audio to fullband.
    ///
    /// The extension runs only at complexity 4 and above, with 48 kHz output.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[cfg(feature = "osce")]
    pub fn set_osce_bwe(&mut self, bwe: OsceBwe) {
        self.dec_control.enable_osce_bwe = bwe == OsceBwe::Enabled;
    }

    /// Returns whether OSCE bandwidth extension is enabled.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[cfg(feature = "osce")]
    #[must_use]
    pub fn osce_bwe(&self) -> OsceBwe {
        if self.dec_control.enable_osce_bwe {
            OsceBwe::Enabled
        } else {
            OsceBwe::Disabled
        }
    }

    /// Loads the built-in deep PLC and OSCE models, replacing any loaded from a blob.
    ///
    /// [`Decoder::new`] already loads them, as upstream's decoder init does.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_init
    #[cfg(feature = "builtin-weights")]
    pub fn load_dnn_weights(&mut self) -> Result<(), Error> {
        if !self.lpcnet.load_builtin() {
            return Err(Error::InternalError);
        }
        #[cfg(feature = "osce")]
        if !osce_load_builtin_models(&mut self.silk_dec.osce_model) {
            return Err(Error::InternalError);
        }
        Ok(())
    }

    /// Loads the deep PLC and OSCE models from a weight blob in the upstream "DNNw" format.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `data` is not a weight blob or lacks a model.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    #[cfg(feature = "deep-plc")]
    pub fn set_dnn_blob(&mut self, data: &[u8]) -> Result<(), Error> {
        let arrays = load_weights(data).ok_or(Error::BadArg)?;
        self.load_dnn_from_arrays(&arrays)
    }

    #[cfg(feature = "deep-plc")]
    fn load_dnn_from_arrays(&mut self, arrays: &[WeightArray]) -> Result<(), Error> {
        let plc_loaded = self.lpcnet.load_model(arrays);
        // Upstream loads the OSCE models even after the PLC models fail, and a failed OSCE load
        // disables OSCE.
        #[cfg(feature = "osce")]
        let osce_loaded = osce_load_models_from_arrays(&mut self.silk_dec.osce_model, arrays);
        #[cfg(not(feature = "osce"))]
        let osce_loaded = true;
        // Upstream signals this failure with 1, a value outside the Opus error codes.
        if plc_loaded && osce_loaded {
            Ok(())
        } else {
            Err(Error::BadArg)
        }
    }

    /// Clears the state carried between packets, keeping the settings.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decoder_ctl
    pub fn reset(&mut self) {
        self.celt_dec.reset();
        silk_reset_decoder(&mut self.silk_dec);
        #[cfg(feature = "deep-plc")]
        lpcnet_plc_reset(&mut self.lpcnet);
        self.stream_channels = self.channels;
        self.bandwidth = None;
        self.mode = None;
        self.prev_mode = None;
        self.frame_size = i32::from(self.fs) / 400;
        self.prev_redundancy = false;
        self.last_packet_duration = 0;
        self.softclip_mem = [0.0; 2];
        self.range_final = 0;
    }
}

/// Internal decoder invariant checks used in debug builds.
///
/// Upstream C: src/opus_decoder.c:validate_opus_decoder
fn validate_opus_decoder(st: &Decoder) {
    debug_assert!(st.dec_control.api_sample_rate == i32::from(st.fs));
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
}

/// Blend two overlapping signal segments using the CELT overlap window.
///
/// Upstream C: src/opus_decoder.c:smooth_fade
fn smooth_fade(
    in1: &[f32],
    in2: &[f32],
    out: &mut [f32],
    overlap: i32,
    channels: Channels,
    window: &[f32],
    fs: SampleRate,
) {
    let channels = i32::from(channels);
    let inc: i32 = 48000 / i32::from(fs);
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
/// Upstream C: src/opus_decoder.c:opus_decode_frame
fn opus_decode_frame(
    st: &mut Decoder,
    data: Option<&[u8]>,
    pcm: &mut [f32],
    mut frame_size: i32,
    part: PacketPart,
    #[cfg(feature = "qext")] qext_payload: Option<&[u8]>,
) -> Result<i32, Error> {
    let mut i: i32;
    let mut silk_ret: i32;
    let mut celt_ret: i32 = 0;
    // The longest frames are 96 kHz stereo with QEXT, and 48 kHz stereo without it.
    #[cfg(feature = "qext")]
    const MAX_F2_5_CH: usize = 480;
    #[cfg(not(feature = "qext"))]
    const MAX_F2_5_CH: usize = 240;
    const MAX_F5_CH: usize = 2 * MAX_F2_5_CH;
    const MAX_F10_CH: usize = 4 * MAX_F2_5_CH;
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
        Some(d) if d.len() > MAX_DATA_COPY => return Err(Error::InvalidPacket),
        Some(d) => {
            data_copy[..d.len()].copy_from_slice(d);
            d.len()
        }
        None => 0,
    };
    let mut dec: EcDec<'_> = EcDec {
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

    let mut audiosize: i32;
    let mode: Option<Mode>;
    let bandwidth: Option<Bandwidth>;
    let mut transition: i32 = 0;
    let mut start_band: i32;
    let mut redundancy: i32 = 0;
    let mut redundancy_bytes: i32 = 0;
    let mut celt_to_silk: i32 = 0;
    let mut c: i32;

    let mut redundant_rng: u32 = 0;

    let mut len = data.map_or(0i32, |d| d.len() as i32);
    let data = if len <= 1 { None } else { data };
    let channels = i32::from(st.channels);
    let fs = i32::from(st.fs);
    let f20: i32 = fs / 50;
    let f10: i32 = f20 >> 1;
    let f5: i32 = f10 >> 1;
    let f2_5: i32 = f5 >> 1;
    if frame_size < f2_5 {
        return Err(Error::BufferTooSmall);
    }
    frame_size = if frame_size < fs / 25 * 3 {
        frame_size
    } else {
        fs / 25 * 3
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
        mode = if st.prev_redundancy {
            Some(Mode::CeltOnly)
        } else {
            st.prev_mode
        };
        bandwidth = None;
        if mode.is_none() {
            for sample in pcm[..(audiosize * channels) as usize].iter_mut() {
                *sample = 0 as f32;
            }
            return Ok(audiosize);
        }
        if audiosize > f20 {
            let mut pcm_off: usize = 0;
            loop {
                let ret: i32 = opus_decode_frame(
                    st,
                    None,
                    &mut pcm[pcm_off..],
                    if audiosize < f20 { audiosize } else { f20 },
                    PacketPart::Audio,
                    #[cfg(feature = "qext")]
                    None,
                )?;
                pcm_off += (ret * channels) as usize;
                audiosize -= ret;
                if audiosize <= 0 {
                    break;
                }
            }
            return Ok(frame_size);
        } else if audiosize < f20 {
            if audiosize > f10 {
                audiosize = f10;
            } else if mode != Some(Mode::SilkOnly) && audiosize > f5 && audiosize < f10 {
                audiosize = f5;
            }
        }
    }
    let celt_accum: i32 = (mode != Some(Mode::CeltOnly)) as i32;
    if data.is_some()
        && st.prev_mode.is_some()
        && (mode == Some(Mode::CeltOnly)
            && st.prev_mode != Some(Mode::CeltOnly)
            && !st.prev_redundancy
            || mode != Some(Mode::CeltOnly) && st.prev_mode == Some(Mode::CeltOnly))
    {
        transition = 1;
    }
    let mut pcm_transition = None;
    if transition != 0 && mode == Some(Mode::CeltOnly) {
        // Upstream ignores the result of the transition frame.
        let _ = opus_decode_frame(
            st,
            None,
            pcm_transition.insert([0.0f32; MAX_F5_CH]),
            if f5 < audiosize { f5 } else { audiosize },
            PacketPart::Audio,
            #[cfg(feature = "qext")]
            None,
        );
    }
    if audiosize > frame_size {
        return Err(Error::BadArg);
    } else {
        frame_size = audiosize;
    }
    // In hybrid/SILK mode, SILK decodes directly into pcm (float).
    // If frame_size < f10, we need a temp buffer since SILK needs at least f10.
    let pcm_too_small = frame_size < f10;
    if mode != Some(Mode::CeltOnly) {
        let mut pcm_silk = if pcm_too_small {
            Some([0.0f32; MAX_F10_CH])
        } else {
            None
        };
        let mut decoded_samples: i32;
        let mut pcm_ptr_off: usize = 0;
        if st.prev_mode == Some(Mode::CeltOnly) {
            silk_reset_decoder(&mut st.silk_dec);
        }
        st.dec_control.payload_size_ms = if 10 > 1000 * audiosize / fs {
            10
        } else {
            1000 * audiosize / fs
        };
        if data.is_some() {
            st.dec_control.n_channels_internal = i32::from(st.stream_channels);
            if mode == Some(Mode::SilkOnly) {
                st.dec_control.internal_sample_rate = match bandwidth {
                    Some(Bandwidth::Narrowband) => 8000,
                    Some(Bandwidth::Mediumband) => 12000,
                    Some(Bandwidth::Wideband) => 16000,
                    _ => {
                        debug_assert!(false, "libopus: assert(0) called");
                        16000
                    }
                };
            } else {
                st.dec_control.internal_sample_rate = 16000;
            }
        }
        // Set DNN control parameters based on complexity
        st.dec_control.enable_deep_plc = st.complexity.get() >= 5;
        #[cfg(feature = "osce")]
        {
            st.dec_control.osce_method = 0; // OSCE_METHOD_NONE
            if st.complexity.get() >= 6 {
                st.dec_control.osce_method = 1; // OSCE_METHOD_LACE
            }
            if st.complexity.get() >= 7 {
                st.dec_control.osce_method = 2; // OSCE_METHOD_NOLACE
            }

            // BWE mode selection
            if st.complexity.get() >= 4
                && st.dec_control.enable_osce_bwe
                && fs == 48000
                && st.dec_control.internal_sample_rate == 16000
                && (mode == Some(Mode::SilkOnly) || data.is_none())
            {
                // Request WB -> FB signal extension
                st.dec_control.osce_extended_mode = OSCE_MODE_SILK_BBWE;
            } else {
                // At this point, mode can only be Mode::SilkOnly or Mode::Hybrid
                st.dec_control.osce_extended_mode = if mode == Some(Mode::SilkOnly) {
                    OSCE_MODE_SILK_ONLY
                } else {
                    OSCE_MODE_HYBRID
                };
            }
            if st.prev_mode == Some(Mode::CeltOnly) {
                // Update extended mode for CELT->SILK transition
                st.dec_control.prev_osce_extended_mode = OSCE_MODE_CELT_ONLY;
            }
        }

        let lost_flag: i32 = if data.is_none() {
            1
        } else {
            2 * (part == PacketPart::Fec) as i32
        };
        decoded_samples = 0;
        loop {
            let first_frame: i32 = (decoded_samples == 0) as i32;
            // SILK decodes into pcm directly, or pcm_silk if frame is too small
            let silk_out: &mut [f32] = match &mut pcm_silk {
                Some(pcm_silk) => &mut pcm_silk[pcm_ptr_off..],
                None => &mut pcm[pcm_ptr_off..],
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
                    // Earlier sub-frames already filled the start of the frame.
                    silk_frame_size = frame_size - decoded_samples;
                    let silk_out: &mut [f32] = match &mut pcm_silk {
                        Some(pcm_silk) => &mut pcm_silk[pcm_ptr_off..],
                        None => &mut pcm[pcm_ptr_off..],
                    };
                    for s in silk_out[..(silk_frame_size * channels) as usize].iter_mut() {
                        *s = 0.;
                    }
                } else {
                    return Err(Error::InternalError);
                }
            }
            pcm_ptr_off += (silk_frame_size * channels) as usize;
            decoded_samples += silk_frame_size;
            if decoded_samples >= frame_size {
                break;
            }
        }
        if let Some(pcm_silk) = &pcm_silk {
            pcm[..(frame_size * channels) as usize]
                .copy_from_slice(&pcm_silk[..(frame_size * channels) as usize]);
        }
    }
    start_band = 0;
    if part == PacketPart::Audio
        && mode != Some(Mode::CeltOnly)
        && data.is_some()
        && ec_tell(&dec) + 17 + 20 * (mode == Some(Mode::Hybrid)) as i32 <= 8 * len
    {
        if mode == Some(Mode::Hybrid) {
            redundancy = ec_dec_bit_logp(&mut dec, 12);
        } else {
            redundancy = 1;
        }
        if redundancy != 0 {
            celt_to_silk = ec_dec_bit_logp(&mut dec, 1);
            redundancy_bytes = if mode == Some(Mode::Hybrid) {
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
            dec.storage = dec.storage.wrapping_sub(redundancy_bytes as u32);
        }
    }
    if mode != Some(Mode::CeltOnly) {
        start_band = 17;
    }
    if redundancy != 0 {
        transition = 0;
    }
    if transition != 0 && mode != Some(Mode::CeltOnly) {
        // Upstream ignores the result of the transition frame.
        let _ = opus_decode_frame(
            st,
            None,
            pcm_transition.insert([0.0f32; MAX_F5_CH]),
            if f5 < audiosize { f5 } else { audiosize },
            PacketPart::Audio,
            #[cfg(feature = "qext")]
            None,
        );
    }

    let celt_dec = &mut st.celt_dec;

    if let Some(bandwidth) = bandwidth {
        celt_dec.end = match bandwidth {
            Bandwidth::Narrowband => 13,
            Bandwidth::Mediumband | Bandwidth::Wideband => 17,
            Bandwidth::Superwideband => 19,
            Bandwidth::Fullband => 21,
        };
    }
    celt_dec.stream_channels = st.stream_channels as usize;
    let mut redundant_audio = if redundancy != 0 {
        Some([0.0f32; MAX_F5_CH])
    } else {
        None
    };
    if let Some(redundant_audio) = &mut redundant_audio
        && celt_to_silk != 0
    {
        celt_dec.start = 0;
        celt_decode_with_ec(
            celt_dec,
            data.map(|data| &data[len as usize..len as usize + redundancy_bytes as usize]),
            redundant_audio,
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
    let celt_decode_enabled =
        mode != Some(Mode::SilkOnly) && st.dec_control.osce_extended_mode != OSCE_MODE_SILK_BBWE;
    #[cfg(not(feature = "osce"))]
    let celt_decode_enabled = mode != Some(Mode::SilkOnly);
    if celt_decode_enabled {
        let celt_frame_size: i32 = if f20 < frame_size { f20 } else { frame_size };
        if mode != st.prev_mode && st.prev_mode.is_some() && !st.prev_redundancy {
            celt_dec.reset();
        }
        celt_ret = celt_decode_with_ec(
            celt_dec,
            if part == PacketPart::Fec {
                None
            } else {
                data.as_ref().map(|d| &d[..len as usize])
            },
            &mut pcm[..(celt_frame_size * channels) as usize],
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
            for sample in pcm[..(frame_size * channels) as usize].iter_mut() {
                *sample = 0 as f32;
            }
        }
        if st.prev_mode == Some(Mode::Hybrid)
            && !(redundancy != 0 && celt_to_silk != 0 && st.prev_redundancy)
        {
            celt_dec.start = 0;
            celt_decode_with_ec(
                celt_dec,
                Some(&silence[..2]),
                &mut pcm[..(f2_5 * channels) as usize],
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
    // SILK decodes into `pcm` and CELT accumulates on top of it, so nothing is mixed here.
    let celt_mode = celt_dec.mode;
    let window = &celt_mode.window;
    if let Some(redundant_audio) = &mut redundant_audio
        && celt_to_silk == 0
    {
        celt_dec.reset();
        celt_dec.start = 0;
        celt_decode_with_ec(
            celt_dec,
            data.map(|data| &data[len as usize..len as usize + redundancy_bytes as usize]),
            redundant_audio,
            f5,
            None,
            0,
            #[cfg(feature = "deep-plc")]
            None,
            #[cfg(feature = "qext")]
            None,
        );
        redundant_rng = celt_dec.rng;
        let fade_off = (channels * (frame_size - f2_5)) as usize;
        let red_off = (channels * f2_5) as usize;
        // Need a temporary copy for the in1 argument since pcm is also out
        let copy_len = (f2_5 * channels) as usize;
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
    if let Some(redundant_audio) = &redundant_audio
        && celt_to_silk != 0
        && (st.prev_mode != Some(Mode::SilkOnly) || st.prev_redundancy)
    {
        c = 0;
        while c < channels {
            i = 0;
            while i < f2_5 {
                pcm[(channels * i + c) as usize] = redundant_audio[(channels * i + c) as usize];
                i += 1;
            }
            c += 1;
        }
        let red_off = (channels * f2_5) as usize;
        // Need a temporary copy for the in2 argument since pcm is also out
        let copy_len2 = (f2_5 * channels) as usize;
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
    if let Some(pcm_transition) = &pcm_transition {
        if audiosize >= f5 {
            let ch_f2_5 = (channels * f2_5) as usize;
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
            let fade_len = (f2_5 * channels) as usize;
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
        while i < frame_size * channels {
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
    st.prev_redundancy = redundancy != 0 && celt_to_silk == 0;
    if celt_ret < 0 {
        Err(Error::from_code(celt_ret))
    } else {
        Ok(audiosize)
    }
}

#[cfg(feature = "dred")]
/// Queue DRED features for decode-time PLC/FEC synthesis.
///
/// Upstream C: src/opus_decoder.c:opus_decode_native
fn stage_dred_features_for_decode(
    st: &mut Decoder,
    frame_size: i32,
    dred: &Dred,
    dred_offset: i32,
) {
    // Upstream C: src/opus_decoder.c:opus_decode_native (ENABLE_DRED block)
    if dred.process_stage != 2 {
        return;
    }

    lpcnet_plc_fec_clear(&mut st.lpcnet);
    let f10 = i32::from(st.fs) / 100;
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

impl Decoder {
    /// Core decode path shared by the typed decode entry points.
    ///
    /// Upstream C: src/opus_decoder.c:opus_decode_native
    pub(crate) fn decode_native(
        &mut self,
        data: &[u8],
        pcm: &mut [f32],
        frame_size: i32,
        part: PacketPart,
        self_delimited: bool,
        packet_offset: Option<&mut i32>,
        clip: Clip,
        #[cfg(feature = "dred")] dred: Option<&Dred>,
        #[cfg(not(feature = "dred"))] _dred: Option<&()>,
        dred_offset: i32,
    ) -> Result<i32, Error> {
        let mut i: i32;
        let mut nb_samples: usize = 0;
        let mut offset: i32 = 0;
        let mut toc: u8 = 0;
        let mut size: [i16; 48] = [0; 48];
        validate_opus_decoder(&*self);
        let channels = i32::from(self.channels);
        let fs = i32::from(self.fs);
        if (part == PacketPart::Fec || data.is_empty()) && frame_size % (fs / 400) != 0 {
            return Err(Error::BadArg);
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
                    &mut pcm[(pcm_count * channels) as usize..],
                    frame_size - pcm_count,
                    PacketPart::Audio,
                    #[cfg(feature = "qext")]
                    None,
                )?;
                pcm_count += ret;
                if pcm_count >= frame_size {
                    break;
                }
            }
            debug_assert_eq!(pcm_count, frame_size);
            self.last_packet_duration = pcm_count;
            return Ok(pcm_count);
        }

        let packet_mode = opus_packet_get_mode(data[0]);
        let packet_bandwidth = opus_packet_get_bandwidth(data[0]);
        let packet_frame_size = opus_packet_get_samples_per_frame(data[0], fs);
        let packet_stream_channels = opus_packet_get_nb_channels(data[0]);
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
            return Err(Error::from_code(count));
        }
        // For self-delimited multistream packets, extensions belong to the current
        // sub-packet, not the whole remaining payload.
        #[cfg(feature = "qext")]
        let padding_data: &[u8] = if padding_len > 0 && !self.ignore_extensions {
            let packet_len = if self_delimited && parsed_packet_offset > 0 {
                parsed_packet_offset as usize
            } else {
                data.len()
            };
            if packet_len >= padding_len as usize && packet_len <= data.len() {
                &data[packet_len - padding_len as usize..packet_len]
            } else {
                &[]
            }
        } else {
            &[]
        };
        let mut data = &data[offset as usize..];
        if part == PacketPart::Fec {
            let duration_copy: i32 = self.last_packet_duration;
            if frame_size < packet_frame_size
                || packet_mode == Mode::CeltOnly
                || self.mode == Some(Mode::CeltOnly)
            {
                return self.decode_native(
                    &[][..],
                    pcm,
                    frame_size,
                    PacketPart::Audio,
                    false,
                    None,
                    clip,
                    None,
                    0,
                );
            }
            if frame_size - packet_frame_size != 0 {
                let ret_0 = match self.decode_native(
                    &[][..],
                    pcm,
                    frame_size - packet_frame_size,
                    PacketPart::Audio,
                    false,
                    None,
                    clip,
                    None,
                    0,
                ) {
                    Ok(ret_0) => ret_0,
                    Err(err) => {
                        self.last_packet_duration = duration_copy;
                        return Err(err);
                    }
                };
                debug_assert_eq!(ret_0, frame_size - packet_frame_size);
            }
            self.mode = Some(packet_mode);
            self.bandwidth = Some(packet_bandwidth);
            self.frame_size = packet_frame_size;
            self.stream_channels = packet_stream_channels;
            opus_decode_frame(
                self,
                Some(&data[..size[0] as usize]),
                &mut pcm[(channels * (frame_size - packet_frame_size)) as usize..],
                packet_frame_size,
                PacketPart::Fec,
                #[cfg(feature = "qext")]
                None,
            )?;
            self.last_packet_duration = frame_size;
            return Ok(frame_size);
        }
        if count * packet_frame_size > frame_size {
            return Err(Error::BufferTooSmall);
        }
        self.mode = Some(packet_mode);
        self.bandwidth = Some(packet_bandwidth);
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
            let qext_payload: Option<&[u8]>;
            #[cfg(feature = "qext")]
            {
                let mut ext_data: Option<ExtensionRef> = None;
                if let Some(ref mut it) = iter {
                    // Search forward until we find an extension for frame >= i,
                    // matching the C pattern of saving/restoring iterator state.
                    loop {
                        let frame_of_ext = ext_data.as_ref().map_or(-1, |e| e.frame);
                        if frame_of_ext >= i {
                            break;
                        }
                        let it_copy = it.clone();
                        match it.find(QEXT_EXTENSION_ID) {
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
                qext_payload = ext_data.and_then(|ext| {
                    if ext.frame == i {
                        Some(&padding_data[ext.data_offset..ext.data_offset + ext.len])
                    } else {
                        None
                    }
                });
            }
            let ret_1 = opus_decode_frame(
                self,
                Some(&data[..size[i as usize] as usize]),
                &mut pcm[(nb_samples * channels as usize)..],
                frame_size - nb_samples as i32,
                PacketPart::Audio,
                #[cfg(feature = "qext")]
                qext_payload,
            )?;
            debug_assert_eq!(ret_1, packet_frame_size);
            data = &data[size[i as usize] as usize..];
            nb_samples += ret_1 as usize;
            i += 1;
        }
        self.last_packet_duration = nb_samples as i32;
        if clip == Clip::Soft {
            opus_pcm_soft_clip_impl(
                pcm,
                nb_samples,
                channels as usize,
                &mut self.softclip_mem,
                self.celt_dec.arch,
            );
        } else {
            self.softclip_mem[1_usize] = 0 as f32;
            self.softclip_mem[0_usize] = self.softclip_mem[1_usize];
        }
        Ok(nb_samples as i32)
    }
}

#[cfg(feature = "dred")]
fn dred_find_payload(data: &[u8]) -> Result<Option<(usize, usize, i32)>, Error> {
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
        return Err(Error::from_code(nb_frames));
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
        return Err(Error::InvalidPacket);
    }
    let padding_start = packet_len - padding_len as usize;
    let padding = &data[padding_start..packet_len];
    let frame_size = opus_packet_get_samples_per_frame(data[0], 48_000);
    let mut iter = crate::opus::extensions::OpusExtensionIterator::new(padding, nb_frames);

    loop {
        match iter.find(DRED_EXTENSION_ID)? {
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
impl DredDecoder {
    /// Parses the DRED extension of `packet` into `dred`, and returns the audio it covers.
    ///
    /// `max_samples` and the returned span count samples at `rate`, independent of any decoder's
    /// rate. The parse decodes no more redundancy than `max_samples` needs, and a packet without
    /// DRED returns an empty span. A `max_samples` above `i32::MAX` returns [`Error::BadArg`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unimplemented`] if no model is loaded, and [`Error::InvalidPacket`] if
    /// `packet` is malformed.
    ///
    /// Upstream C: src/opus_decoder.c:opus_dred_parse
    pub fn parse(
        &self,
        packet: &[u8],
        max_samples: usize,
        rate: SampleRate,
        processing: Processing,
        dred: &mut Dred,
    ) -> Result<DredSpan, Error> {
        let max_dred_samples = i32::try_from(max_samples).map_err(|_| Error::BadArg)?;
        if !self.loaded {
            return Err(Error::Unimplemented);
        }
        let sampling_rate = i32::from(rate);

        dred.process_stage = -1;
        let Some((start, payload_len, dred_frame_offset)) = dred_find_payload(packet)? else {
            return Ok(DredSpan::default());
        };

        // Upstream's int arithmetic wraps on extreme arguments.
        let offset = 100i32.wrapping_mul(max_dred_samples) / sampling_rate;
        let min_feature_frames = 2i32
            .wrapping_add(offset)
            .min((2 * DRED_NUM_REDUNDANCY_FRAMES) as i32)
            .max(0) as usize;
        dred_ec_decode(
            dred,
            &packet[start..start + payload_len],
            payload_len,
            min_feature_frames,
            dred_frame_offset,
        );
        if processing == Processing::Now {
            if dred.process_stage == 1 {
                dred_process_impl(self, dred);
            } else if dred.process_stage != 2 {
                return Err(Error::BadArg);
            }
        }
        let end = 0.max(dred.dred_offset.wrapping_neg().wrapping_mul(sampling_rate) / 400);
        let latent_samples = dred.nb_latents.wrapping_mul(sampling_rate) / 25;
        let offset_samples = dred.dred_offset.wrapping_mul(sampling_rate) / 400;
        let available = 0.max(latent_samples.wrapping_sub(offset_samples));
        Ok(DredSpan {
            available: available as usize,
            end: end as usize,
        })
    }

    /// Decodes the features of a parse made with [`Processing::Deferred`].
    ///
    /// A `dred` already processed stays unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `dred` holds no parse, and [`Error::Unimplemented`] if no
    /// model is loaded.
    ///
    /// Upstream C: src/opus_decoder.c:opus_dred_process
    pub fn process(&self, dred: &mut Dred) -> Result<(), Error> {
        if dred.process_stage != 1 && dred.process_stage != 2 {
            return Err(Error::BadArg);
        }
        if !self.loaded {
            return Err(Error::Unimplemented);
        }
        dred_process_impl(self, dred);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "dred")]
    use std::sync::Arc;

    use super::*;
    #[cfg(feature = "dred")]
    use crate::dnn::dred::config::DRED_MAX_LATENTS;
    #[cfg(all(feature = "osce", feature = "builtin-weights"))]
    use crate::dnn::{nnet::write_weights, pitchdnn_data::pitchdnn_arrays};
    use crate::{Application, Bitrate, Encoder, celt::bands::celt_lcg_rand};

    #[test]
    fn decoder_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Decoder>();
    }

    #[test]
    fn decode_rejects_a_partial_frame() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Stereo).expect("decoder");
        assert_eq!(dec.decode(Input::Lost, &mut [0; 961]), Err(Error::BadArg));
        assert_eq!(
            dec.decode_float(Input::Lost, &mut [0.0; 961]),
            Err(Error::BadArg)
        );
        assert_eq!(dec.decode24(Input::Lost, &mut [0; 961]), Err(Error::BadArg));
    }

    #[test]
    fn decode_lost_conceals_the_duration_of_the_output() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Stereo).expect("decoder");
        assert_eq!(dec.decode(Input::Lost, &mut [0; 2 * 240]), Ok(240));
        assert_eq!(
            dec.decode(Input::Lost, &mut [0; 2 * 100]),
            Err(Error::BadArg)
        );
    }

    #[test]
    fn decode_ignores_stale_scratch() {
        for (coded, rate, channels, frame_size) in [
            (Channels::Stereo, SampleRate::Hz48000, Channels::Stereo, 960),
            (Channels::Stereo, SampleRate::Hz48000, Channels::Stereo, 480),
            (Channels::Stereo, SampleRate::Hz48000, Channels::Stereo, 120),
            (Channels::Stereo, SampleRate::Hz16000, Channels::Mono, 960),
            (Channels::Mono, SampleRate::Hz24000, Channels::Stereo, 960),
            (Channels::Mono, SampleRate::Hz48000, Channels::Mono, 240),
        ] {
            let mut enc =
                Encoder::new(SampleRate::Hz48000, coded, Application::Voip).expect("encoder");
            let mut clean = Decoder::new(rate, channels).expect("decoder");
            let mut stale = Decoder::new(rate, channels).expect("decoder");
            let mut seed = 1;
            let mut modes = Vec::new();
            for i in 0..60 {
                let bitrate = [12_000, 36_000, 128_000][i / 5 % 3];
                enc.set_bitrate(Bitrate::try_from(bitrate).expect("bitrate"));
                let input: Vec<f32> = (0..frame_size * coded as usize)
                    .map(|_| {
                        seed = celt_lcg_rand(seed);
                        seed as i32 as f32 / 2.0f32.powi(33)
                    })
                    .collect();
                let mut packet = [0; 1500];
                let len = enc.encode_float(&input, &mut packet).expect("packet");
                let input = if i % 7 == 6 {
                    Input::Lost
                } else {
                    Input::Packet(&packet[..len])
                };
                let samples = frame_size * rate as usize / 48_000 * channels as usize;
                let mut expected = vec![0.0; samples];
                let mut actual = vec![0.0; samples];
                stale.celt_dec.scratch.fill(f32::NAN);
                assert_eq!(
                    stale.decode_float(input, &mut actual),
                    clean.decode_float(input, &mut expected)
                );
                assert_eq!(actual, expected, "packet {i} at {rate:?}");
                modes.push(stale.mode);
            }
            if frame_size == 960 {
                for mode in [Mode::SilkOnly, Mode::Hybrid, Mode::CeltOnly] {
                    assert!(modes.contains(&Some(mode)), "no {mode:?} packet");
                }
            }
        }
    }

    #[cfg(all(feature = "osce", feature = "builtin-weights"))]
    #[test]
    fn set_dnn_blob_without_osce_layers_unloads_osce() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        assert!(dec.silk_dec.osce_model.loaded);
        let blob = write_weights(&pitchdnn_arrays());
        assert_eq!(dec.set_dnn_blob(&blob), Err(Error::BadArg));
        assert!(!dec.silk_dec.osce_model.loaded);
    }

    #[cfg(feature = "dred")]
    #[test]
    fn stage_dred_features_blend_zero_queues_expected_frames() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        dec.lpcnet.blend = 0;

        let mut dred = Dred::new();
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

    #[cfg(feature = "dred")]
    #[test]
    fn stage_dred_features_queues_every_frame_of_a_full_packet() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        dec.lpcnet.blend = 0;

        let mut dred = Dred::new();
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

    #[cfg(feature = "dred")]
    #[test]
    fn stage_dred_features_non_processed_noop() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        dec.lpcnet.fec_fill_pos = 2;
        dec.lpcnet.fec_skip = 7;

        let dred = Dred::new();
        stage_dred_features_for_decode(&mut dec, 960, &dred, 0);

        assert_eq!(dec.lpcnet.fec_fill_pos, 2);
        assert_eq!(dec.lpcnet.fec_skip, 7);
    }

    #[cfg(feature = "dred")]
    #[test]
    fn dred_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DredDecoder>();
        assert_send_sync::<Dred>();
    }

    #[cfg(feature = "dred")]
    #[test]
    fn decode_dred_rejects_an_offset_above_i32_max() {
        let mut dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder");
        let dred = Dred::new();
        let offset = i32::MAX as usize + 1;
        assert_eq!(
            dec.decode_dred(&dred, offset, &mut [0; 960]),
            Err(Error::BadArg)
        );
        assert_eq!(
            dec.decode_dred24(&dred, offset, &mut [0; 960]),
            Err(Error::BadArg)
        );
        assert_eq!(
            dec.decode_dred_float(&dred, offset, &mut [0.0; 960]),
            Err(Error::BadArg)
        );
    }

    #[cfg(feature = "dred")]
    #[test]
    fn dred_parse_rejects_max_samples_above_i32_max() {
        let dred_dec = DredDecoder::new().expect("dred decoder");
        let mut dred = Dred::new();
        let ret = dred_dec.parse(
            &[],
            i32::MAX as usize + 1,
            SampleRate::Hz48000,
            Processing::Now,
            &mut dred,
        );
        assert_eq!(ret, Err(Error::BadArg));
    }

    #[cfg(feature = "dred")]
    #[test]
    fn dred_process_rejects_invalid_stage() {
        let dred_dec = DredDecoder::new().expect("dred decoder");
        let mut dred = Dred::new();
        assert_eq!(dred_dec.process(&mut dred), Err(Error::BadArg));
    }

    #[cfg(feature = "dred")]
    #[test]
    fn dred_process_requires_loaded_decoder() {
        let dred_dec = DredDecoder {
            model: Arc::default(),
            loaded: false,
        };
        let mut dred = Dred::new();
        dred.process_stage = 2;
        assert_eq!(dred_dec.process(&mut dred), Err(Error::Unimplemented));
    }

    #[cfg(all(feature = "dred", feature = "builtin-weights"))]
    #[test]
    fn dred_parse_empty_packet_is_invalid() {
        let dred_dec = DredDecoder::new().expect("dred decoder");
        let mut dred = Dred::new();
        let ret = dred_dec.parse(&[], 960, SampleRate::Hz48000, Processing::Now, &mut dred);
        assert_eq!(ret, Err(Error::InvalidPacket));
    }

    #[cfg(all(feature = "dred", feature = "builtin-weights"))]
    #[test]
    fn dred_process_keeps_a_processed_state() {
        let dred_dec = DredDecoder::new().expect("dred decoder");
        let mut dred = Dred::new();
        dred.process_stage = 2;
        dred.nb_latents = 3;
        dred.dred_offset = -7;
        dred.fec_features[0] = 1.5;
        dred.state[0] = -2.0;

        assert_eq!(dred_dec.process(&mut dred), Ok(()));
        assert_eq!(dred.process_stage, 2);
        assert_eq!(dred.nb_latents, 3);
        assert_eq!(dred.dred_offset, -7);
        assert_eq!(dred.fec_features[0], 1.5);
        assert_eq!(dred.state[0], -2.0);
    }
}
