//! Codec internals and test hooks for the parity harness, tests and benchmarks.

/// Whether the float functions are those of std.
pub const HAS_STD: bool = cfg!(feature = "std");

#[cfg(feature = "simd")]
pub use crate::celt::simd::{comb_filter_const, comb_filter_const_inplace};
#[cfg(feature = "qext")]
pub use crate::celt::{
    allocation::{DepthAnalysis, ExtraAllocation, compute_extra_allocation},
    tone::Tone,
};
#[cfg(feature = "dred")]
pub use crate::dnn::dred::{
    config::{DRED_EXPERIMENTAL_VERSION, DRED_EXTENSION_ID},
    encoder::DredEncoder,
    rdovae_dec::RdovaeDec,
    rdovae_enc::{RdovaeEnc, RdovaeEncState},
};
#[cfg(all(
    feature = "builtin-weights",
    any(feature = "deep-plc", feature = "osce")
))]
pub use crate::dnn::weights::builtin_weights;
#[cfg(feature = "osce")]
pub use crate::dnn::{
    adaptive_filter::{
        ADACOMB_MAX_FRAME_SIZE, ADACOMB_MAX_KERNEL_SIZE, ADACOMB_MAX_LAG, ADACONV_MAX_KERNEL_SIZE,
        AdaCombState, AdaConvState, AdaShapeState, FILTER_SCRATCH_SIZE, compute_overlap_window,
        scale_kernel,
    },
    osce::{
        OsceBweState, OsceModel,
        bbwenet::{BbweNet, BbweNetLayers, BbweNetState, UpsamplerState},
        features::{OSCE_BWE_FEATURE_DIM, OSCE_BWE_MAX_INSTAFREQ_BIN, OsceBweFeatureState},
        lace::{
            LACE_AF1_FILTER_GAIN_A, LACE_AF1_FILTER_GAIN_B, LACE_AF1_IN_CHANNELS,
            LACE_AF1_KERNEL_SIZE, LACE_AF1_LEFT_PADDING, LACE_AF1_OUT_CHANNELS,
            LACE_AF1_SHAPE_GAIN, LACE_CF1_FILTER_GAIN_A, LACE_CF1_FILTER_GAIN_B,
            LACE_CF1_KERNEL_SIZE, LACE_CF1_LEFT_PADDING, LACE_CF1_LOG_GAIN_LIMIT, LACE_COND_DIM,
            LACE_FRAME_SIZE, LACE_OVERLAP_SIZE, Lace, LaceLayers,
        },
        nolace::{
            NOLACE_AF1_FILTER_GAIN_A, NOLACE_AF1_FILTER_GAIN_B, NOLACE_AF1_IN_CHANNELS,
            NOLACE_AF1_KERNEL_SIZE, NOLACE_AF1_LEFT_PADDING, NOLACE_AF1_OUT_CHANNELS,
            NOLACE_AF1_SHAPE_GAIN, NOLACE_AF2_FILTER_GAIN_A, NOLACE_AF2_FILTER_GAIN_B,
            NOLACE_AF2_IN_CHANNELS, NOLACE_AF2_KERNEL_SIZE, NOLACE_AF2_LEFT_PADDING,
            NOLACE_AF2_OUT_CHANNELS, NOLACE_AF2_SHAPE_GAIN, NOLACE_AF4_FILTER_GAIN_A,
            NOLACE_AF4_FILTER_GAIN_B, NOLACE_AF4_IN_CHANNELS, NOLACE_AF4_KERNEL_SIZE,
            NOLACE_AF4_LEFT_PADDING, NOLACE_AF4_OUT_CHANNELS, NOLACE_AF4_SHAPE_GAIN,
            NOLACE_COND_DIM, NOLACE_FRAME_SIZE, NOLACE_OVERLAP_SIZE, NOLACE_TDSHAPE1_AVG_POOL_K,
            NOLACE_TDSHAPE1_FEATURE_DIM, NOLACE_TDSHAPE1_FRAME_SIZE, NoLace, NoLaceLayers,
        },
        osce_float2int16,
    },
};
#[cfg(feature = "deep-plc")]
pub use crate::dnn::{
    fargan::{FARGAN_CONT_SAMPLES, FARGAN_FRAME_SIZE, Fargan, FarganState},
    features::FeatureExtractor,
    layers::Conv2dLayer,
    pitchdnn::{NB_XCORR_FEATURES, PitchDnn, PitchDnnState},
    plc::{PlcModel, PlcState},
    spectrum::NB_FEATURES,
};
#[cfg(any(feature = "deep-plc", feature = "osce"))]
pub use crate::dnn::{
    kernels::{
        SparseIndex, cgemv8x4, cgemv8x4_scalar, sgemv, sgemv_scalar, softmax, softmax_scalar,
        sparse_cgemv8x4, sparse_cgemv8x4_scalar, sparse_sgemv8x4, sparse_sgemv8x4_scalar,
        vec_sigmoid, vec_sigmoid_scalar, vec_tanh, vec_tanh_scalar,
    },
    layers::{Activation, LinearLayer, compute_activation, compute_gru},
    weights::{
        AlignedVec, WEIGHT_TYPE_FLOAT, WEIGHT_TYPE_INT, WeightArray, parse_weights, write_weights,
    },
};
#[cfg(feature = "simd")]
pub use crate::silk::simd::lpc_inverse_pred_gain;
#[cfg(feature = "simd")]
pub use crate::silk::simd::vad_energy;
#[cfg(feature = "simd")]
pub use crate::silk::simd::vq_wmat_ec;
use crate::{
    Arithmetic, Encoder, Mode, Result,
    celt::vq::{self, PVQ_SEARCH_SCRATCH_LEN},
};
pub use crate::{
    arch::{Arch, detect_arch, select_arch, set_arch_cap},
    celt::{
        allocation::get_pulses,
        band_quantizer::{bitexact_cos, bitexact_log2tan},
        bands::Spread,
        comb_filter::{CombTaps, TapSpacing, Tapset, comb_filter, comb_filter_const_scalar},
        decoder::{deemphasis_mono, deemphasis_stereo},
        energy_quantizer::E_PROB_MODEL,
        fft::FftState,
        float_cast::{float2int16, float2int16_slice},
        laplace::{LAPLACE_MINP, LAPLACE_NMIN},
        math::{Peaks, atan2p_norm, cos_norm2, exp2, limit_and_find_peaks, log2, sqrt},
        mdct::Mdct,
        mode::{BandRange, CustomMode},
        pitch::{
            dual_inner_prod, inner_prod, inner_prod_scalar, pitch_downsample, pitch_search,
            pitch_xcorr, pitch_xcorr_scalar, remove_doubling, xcorr_kernel, xcorr_kernel_scalar,
        },
        pulses::{cwrsi, icwrs, pvq_v},
        range_coder::{RangeCoder, RangeCoderSnapshot},
        vq::{Rotation, exp_rotation},
    },
    enums::Lfe,
    opus::{
        downmix::{AnalysisInput, DownmixInput, MixedChannels},
        extensions::{
            ExtensionData, count_extensions, count_extensions_per_frame, generate_extensions,
            parse_extensions, parse_extensions_by_frame,
        },
        packet::{FrameLayout, Framing, parse_frames},
        projection::matrix::MappingMatrix,
        repacketizer::{Fill, pad_with_extensions},
    },
    silk::{
        energy::inner_prod_aligned_scale,
        errors::SilkError,
        fixed_point::MAX_FILTER_ORDER,
        float::{
            lpc::burg_modified,
            ltp::{corr_matrix, corr_vector},
            math::{inner_product, inner_product_scalar, vector_energy},
        },
        lpc::lpc_inverse_pred_gain_scalar,
        ltp::{VqWmatEcParams, VqWmatEcResult, vq_wmat_ec_scalar},
        nlsf::a2nlsf,
        nsq::{
            PredictionCoefs, noise_shape_quantizer_short_prediction,
            noise_shape_quantizer_short_prediction_scalar, nsq_noise_shape_feedback_loop,
            nsq_noise_shape_feedback_loop_scalar,
        },
        resampler::{ResamplerState, ResamplerUser},
        vad::vad_energy_scalar,
    },
};

/// Forces the coding mode, or lets the encoder choose with `None`.
///
/// The restricted applications keep their mode, and frames below 10 ms still
/// use CELT.
pub fn set_force_mode<A: Arithmetic>(encoder: &mut Encoder<A>, mode: Option<Mode>) {
    encoder.set_force_mode(mode);
}

/// Sets whether the encoder codes a low-frequency effects channel.
pub fn set_lfe<A: Arithmetic>(encoder: &mut Encoder<A>, lfe: Lfe) {
    encoder.set_lfe(lfe);
}

/// Sets the band energies of the surround masking analysis, or clears them with `None`.
pub fn set_energy_mask<A: Arithmetic>(
    encoder: &mut Encoder<A>,
    mask: Option<&[f32]>,
) -> Result<()> {
    encoder.set_energy_mask(mask)
}

/// Finds the `k` pulses closest to `x`, and returns the energy of the pulse vector.
// Upstream C: celt/vq.c:op_pvq_search_c
pub fn pvq_search(x: &mut [f32], iy: &mut [i32], k: i32, arch: Arch) -> f32 {
    vq::pvq_search(x, iy, k, arch, &mut [0.0; PVQ_SEARCH_SCRATCH_LEN])
}

/// Steps of the encoders whose results the tests compare with C.
// These exports need the feature for the reason given at `hot_functions`.
#[cfg(feature = "__hot-functions")]
pub mod frame_analysis {
    pub use crate::{
        celt::encoder::AnalysisInfo,
        opus::analysis::TonalityAnalysisState,
        silk::{
            encoder::EncoderControl,
            encoder_state::CommonEncoderState,
            fixed_point::{div32_varq, inverse32_varq},
            float::{
                encoder_state::{EncoderFrameParams, EncoderState, ShapeState},
                math::short2float_array,
            },
            indices::{CodingMode, QuantOffsetType, SideInfoIndices, SignalType},
            lpc::lpc_fit,
            nlsf::nlsf_stabilize,
            nlsf_codebook::NlsfCodebook,
            nsq::{NsqConfig, NsqState},
            pitch_lags::PitchComplexity,
            resampler::{ResamplerState, ResamplerUser},
            vad::{OpusActivity, VadState},
            variable_cutoff::LowPassState,
        },
    };
}

/// Access to the state that the encoders keep between packets.
#[cfg(feature = "__hot-functions")]
pub mod encoder_state {
    use crate::{
        Bandwidth, Channels, Encoder, Mode, multistream, opus::analysis::TonalityAnalysisState,
    };
    pub use crate::{
        celt::encoder::Encoder as CeltEncoder,
        opus::stereo_width::StereoWidthState,
        silk::{encoder::Encoder as SilkEncoder, stereo::StereoEncoderState},
    };

    /// The state of an Opus encoder without its SILK and CELT encoders.
    #[derive(Debug)]
    pub struct OpusState<'a> {
        pub voice_ratio: Option<u8>,
        pub detected_bandwidth: Option<Bandwidth>,
        pub peak_signal_energy: f32,
        pub width_mem: StereoWidthState,
        pub stream_channels: Channels,
        pub mode: Mode,
        pub bandwidth: Bandwidth,
        pub auto_bandwidth: Option<Bandwidth>,
        pub variable_hp_smth2_q15: i32,
        pub hp_mem: [f32; 4],
        pub delay_buffer: &'a [f32],
        pub prev_hb_gain: f32,
        pub hybrid_stereo_width_q14: i16,
        pub nb_no_activity_ms_q1: u32,
    }

    /// Returns the CELT encoder, which exists for every application.
    #[must_use]
    pub fn celt_encoder(encoder: &Encoder) -> &CeltEncoder {
        &encoder.celt_enc
    }

    /// Returns the SILK encoder. Every application has one.
    #[must_use]
    pub fn silk_encoder(encoder: &Encoder) -> &SilkEncoder {
        &encoder.state.silk_enc
    }

    /// Returns the state of the tonality analysis.
    #[must_use]
    pub fn analysis_state(encoder: &Encoder) -> &TonalityAnalysisState {
        &encoder.state.analysis
    }

    /// Returns the overlap and the pre-emphasis memory of the surround analysis.
    ///
    /// Both are empty without surround masking.
    #[must_use]
    pub fn surround_state(encoder: &multistream::Encoder) -> (&[f32], &[f32]) {
        (&encoder.window_mem, &encoder.preemph_mem)
    }

    /// Returns the state of the Opus encoder.
    #[must_use]
    pub fn opus_state(encoder: &Encoder) -> OpusState<'_> {
        let delay_len = encoder.encoder_buffer * encoder.channels as usize;
        OpusState {
            voice_ratio: encoder.voice_ratio,
            detected_bandwidth: encoder.detected_bandwidth,
            peak_signal_energy: encoder.peak_signal_energy,
            width_mem: encoder.width_mem,
            stream_channels: encoder.stream_channels,
            mode: encoder.mode,
            bandwidth: encoder.bandwidth,
            auto_bandwidth: encoder.auto_bandwidth,
            variable_hp_smth2_q15: encoder.variable_hp_smth2_q15,
            hp_mem: encoder.hp_mem,
            delay_buffer: &encoder.delay_buffer[..delay_len],
            prev_hb_gain: encoder.prev_hb_gain,
            hybrid_stereo_width_q14: encoder.hybrid_stereo_width_q14,
            nb_no_activity_ms_q1: encoder.nb_no_activity_ms_q1,
        }
    }
}

/// Access to the state that a decoder keeps between packets.
#[cfg(feature = "__hot-functions")]
pub mod decoder_state {
    use crate::Decoder;
    pub use crate::silk::{
        cng::ComfortNoiseState, decoder::Decoder as SilkDecoder, decoder_state::DecoderState,
        plc::ConcealmentState, stereo::StereoDecoderState,
    };

    /// Returns the SILK decoder.
    #[must_use]
    pub fn silk_decoder(decoder: &Decoder) -> &SilkDecoder {
        &decoder.silk_dec
    }
}

/// Functions the `hot_functions` benchmark times.
// Exporting a private function can stop the compiler from inlining it in the codec. These exports
// therefore have a feature of their own.
#[cfg(feature = "__hot-functions")]
pub mod hot_functions {
    use core::mem;

    pub use num_complex::Complex32;

    use crate::{
        arch::{Arch, select_arch},
        arithmetic::Float,
        celt::{
            band_quantizer, bands::Spread, encoder, encoder::Encoder, mode::CustomMode,
            prefilter::PitchSearch, range_coder::RangeCoder, vq, vq::PVQ_SEARCH_SCRATCH_LEN,
        },
        enums::PhaseInversion,
        error::Error,
        multistream,
        opus::multistream::encoder::ChannelSource,
    };
    pub use crate::{
        celt::{
            allocation::{bits2pulses, pulses2bits},
            band_quantizer::{StereoCoding, encode_scratch_len},
            decoder::{OutputMode, deemphasis},
            encoder::InputClipping,
            pulses::{decode_pulses, encode_pulses},
            range_coder::Direction,
            tone::{TONE_PADDING, Tone, tone_detect},
            transient::{TransientAnalysis, WeakTransients, transient_analysis},
        },
        opus::filters::{dc_reject, hp_cutoff},
        silk::{
            float::noise_shaping::warped_autocorrelation,
            indices::{QuantOffsetType, SideInfoIndices, SignalType},
            lpc::lpc_analysis_filter,
            nsq::{NsqConfig, NsqState},
            resampler::{ResamplerState, ResamplerUser},
        },
    };

    /// Applies the CELT pre-emphasis to one channel of interleaved PCM.
    pub fn preemphasis(
        pcm: &[f32],
        out: &mut [f32],
        channels: usize,
        upsample: usize,
        coef: &[f32],
        mem: &mut f32,
        clipping: InputClipping,
    ) {
        encoder::preemphasis(pcm, out, channels, upsample, coef, mem, clipping);
    }

    /// Encodes or decodes the residual spectrum of the bands from `start` to `end - 1`.
    // Upstream C: celt/bands.c:quant_all_bands
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    pub fn quant_all_bands<'a>(
        direction: Direction,
        m: &'a CustomMode,
        start: usize,
        end: usize,
        x: &mut [f32],
        y: Option<&mut [f32]>,
        collapse_masks: &mut [u8],
        band_e: &'a [f32],
        pulses: &mut [i32],
        blocks: usize,
        spread: Spread,
        stereo_coding: StereoCoding,
        intensity: usize,
        tf_res: &mut [i32],
        total_bits: i32,
        balance: i32,
        ec: &mut RangeCoder<'_>,
        lm: i32,
        coded_bands: usize,
        seed: &mut u32,
        complexity: u8,
        arch: Arch,
        phase_inversion: PhaseInversion,
        scratch: &mut [f32],
        #[cfg(feature = "qext")] ext_ec: &mut RangeCoder<'a>,
        #[cfg(feature = "qext")] extra_pulses: &[i32],
        #[cfg(feature = "qext")] ext_total_bits: i32,
        #[cfg(feature = "qext")] cap: Option<&[i32]>,
    ) {
        band_quantizer::quant_all_bands::<Float>(
            direction,
            m,
            start,
            end,
            x,
            y,
            collapse_masks,
            band_e,
            pulses,
            blocks,
            spread,
            stereo_coding,
            intensity,
            tf_res,
            total_bits,
            balance,
            ec,
            lm,
            coded_bands,
            seed,
            complexity,
            arch,
            phase_inversion,
            scratch,
            #[cfg(feature = "qext")]
            ext_ec,
            #[cfg(feature = "qext")]
            extra_pulses,
            #[cfg(feature = "qext")]
            ext_total_bits,
            #[cfg(feature = "qext")]
            cap,
        );
    }

    /// Computes the band energies of each channel relative to the masking of its side.
    ///
    /// `band_log_e` holds 21 bands per channel, and `encoder` has surround masking.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] for a bad mixing matrix, which plain samples never have.
    pub fn surround_analysis(
        encoder: &mut multistream::Encoder,
        mode: &CustomMode,
        pcm: &[f32],
        frame_size: usize,
        band_log_e: &mut [f32],
    ) -> Result<(), Error> {
        encoder.surround_analysis(mode, &ChannelSource::Float(pcm), frame_size, band_log_e)
    }

    /// The pitch prefilter of a CELT encoder, with the state it keeps between frames.
    #[derive(Debug)]
    pub struct Prefilter(Encoder);

    impl Prefilter {
        /// Creates the prefilter of a 48 kHz encoder, or returns `None` for a bad channel count.
        #[must_use]
        pub fn new(channels: usize) -> Option<Self> {
            let encoder = Encoder::new(48000, channels, select_arch()).ok()?;
            Some(Self(encoder))
        }

        /// Filters a frame of `n` samples per channel in place, and returns its pitch and gain.
        pub fn run(&mut self, frame: &mut [f32], n: usize) -> (usize, f32) {
            let encoder = &mut self.0;
            let mut scratch = mem::take(&mut encoder.scratch);
            let prefilter = encoder.run_prefilter(
                frame,
                n,
                PitchSearch::Run,
                0.0,
                160,
                Tone {
                    freq: -1.0,
                    toneishness: 0.0,
                },
                &mut scratch,
            );
            encoder.scratch = scratch;
            encoder.prefilter_period = prefilter.period;
            encoder.prefilter_gain = prefilter.gain;
            (prefilter.period, prefilter.gain)
        }
    }

    /// A PVQ search in scratch kept across bands, as the encoder runs it.
    #[derive(derive_more::Debug)]
    pub struct PvqSearch(#[debug(skip)] [f32; PVQ_SEARCH_SCRATCH_LEN]);

    impl Default for PvqSearch {
        fn default() -> Self {
            Self([0.0; PVQ_SEARCH_SCRATCH_LEN])
        }
    }

    impl PvqSearch {
        /// Finds the `k` pulses closest to `x`, and returns the energy of the pulse vector.
        pub fn search(&mut self, x: &mut [f32], iy: &mut [i32], k: i32, arch: Arch) -> f32 {
            vq::pvq_search(x, iy, k, arch, &mut self.0)
        }
    }
}

/// The kernels of CELT in fixed point.
#[cfg(feature = "__fixed-point")]
pub mod fixed {
    pub use num_complex::Complex;

    pub use crate::celt::fixed::{
        DB_SHIFT, EPSILON, FAST_INT64, NORM_SHIFT, Q15ONE, Q31ONE, SIG_SAT, SIG_SHIFT,
        comb_filter::{CombTaps, comb_filter, comb_filter_inplace},
        fft::FftState,
        lpc::{autocorrelation, compute_lpc, fir, iir},
        math::{
            atan_norm, atan2p_norm, cos_norm, exp2, exp2_db, exp2_db_frac, exp2_frac, frac_div32,
            frac_div32_q29, gconst, ilog2, log2, log2_db, mac16_32_q15, maxabs16, maxabs32,
            mult16_16, mult16_16_p15, mult16_16_q14, mult16_16_q15, mult16_32_p16, mult16_32_q15,
            mult16_32_q16, mult32_32_q16, mult32_32_q31, pshr32, pshr32_wrapping, qconst16,
            qconst32, rcp, rcp_norm32, rsqrt_norm, rsqrt_norm32, sqrt, sqrt32, sround16, vshr32,
            zlog2,
        },
        mdct::Mdct,
        pitch::{
            dual_inner_prod, inner_prod, pitch_downsample, pitch_search, pitch_xcorr,
            remove_doubling, xcorr_kernel,
        },
        tables::{MDCT48000_960, PREEMPH48000, WINDOW120},
    };
}
