//! Codec internals and test hooks for the parity harness, tests and benchmarks.

#[cfg(feature = "simd")]
pub use crate::celt::simd::op_pvq_search;
#[cfg(feature = "simd")]
pub use crate::celt::simd::{comb_filter_const, comb_filter_const_inplace};
#[cfg(feature = "dred")]
pub use crate::dnn::dred::{
    config::{DRED_EXPERIMENTAL_VERSION, DRED_EXTENSION_ID},
    encoder::{DREDEnc, dred_compute_latents, dred_encode_silk_frame},
    rdovae_dec::init_rdovaedec,
    rdovae_enc::init_rdovaeenc,
};
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
pub use crate::dnn::dred::{rdovae_dec_data::rdovaedec_arrays, rdovae_enc_data::rdovaeenc_arrays};
#[cfg(all(feature = "osce", feature = "builtin-weights"))]
pub use crate::dnn::osce_lace_data::lacelayers_arrays;
#[cfg(all(feature = "osce", feature = "builtin-weights"))]
pub use crate::dnn::osce_nolace_data::nolacelayers_arrays;
#[cfg(all(feature = "deep-plc", feature = "simd"))]
pub use crate::dnn::simd::tanh_approx;
#[cfg(feature = "builtin-weights")]
pub use crate::dnn::weights::compiled_weights;
#[cfg(feature = "osce")]
pub use crate::dnn::{
    adaptive_filter::{
        ADACOMB_MAX_FRAME_SIZE, ADACOMB_MAX_KERNEL_SIZE, ADACOMB_MAX_LAG, ADACONV_MAX_KERNEL_SIZE,
        AdaCombState, AdaConvState, AdaShapeState, adacomb_process_frame, adaconv_process_frame,
        adashape_process_frame, compute_overlap_window, scale_kernel,
    },
    osce::{
        OSCEBWE, OSCEModel,
        features::{OSCE_BWE_FEATURE_DIM, OSCE_BWE_MAX_INSTAFREQ_BIN, osce_bwe_calculate_features},
        lace::{
            LACE, LACE_AF1_FILTER_GAIN_A, LACE_AF1_FILTER_GAIN_B, LACE_AF1_IN_CHANNELS,
            LACE_AF1_KERNEL_SIZE, LACE_AF1_LEFT_PADDING, LACE_AF1_OUT_CHANNELS,
            LACE_AF1_SHAPE_GAIN, LACE_CF1_FILTER_GAIN_A, LACE_CF1_FILTER_GAIN_B,
            LACE_CF1_KERNEL_SIZE, LACE_CF1_LEFT_PADDING, LACE_CF1_LOG_GAIN_LIMIT, LACE_COND_DIM,
            LACE_FRAME_SIZE, LACE_OVERLAP_SIZE, init_lace,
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
            NOLACE_TDSHAPE1_FEATURE_DIM, NOLACE_TDSHAPE1_FRAME_SIZE, NoLACE, init_nolace,
        },
        osce_bwe_reset, osce_load_models, osce_load_models_from_arrays,
    },
};
#[cfg(feature = "deep-plc")]
pub use crate::dnn::{
    fargan::{
        FARGAN_CONT_SAMPLES, FARGAN_FRAME_SIZE, FARGANState, fargan_cont, fargan_synthesize_int,
    },
    features::LPCNetEncState,
    kernels::{
        SparseIndex, cgemv8x4, cgemv8x4_scalar, sgemv, sgemv_scalar, softmax, softmax_scalar,
        sparse_cgemv8x4, sparse_cgemv8x4_scalar, sparse_sgemv8x4, sparse_sgemv8x4_scalar,
        vec_sigmoid, vec_sigmoid_scalar, vec_tanh, vec_tanh_scalar,
    },
    layers::{
        ACTIVATION_EXP, ACTIVATION_LINEAR, ACTIVATION_RELU, ACTIVATION_SIGMOID, ACTIVATION_SOFTMAX,
        ACTIVATION_SWISH, ACTIVATION_TANH, Conv2dLayer, LinearLayer, compute_activation,
        compute_conv2d, compute_generic_dense, compute_generic_gru, compute_linear,
    },
    pitchdnn::{NB_XCORR_FEATURES, PitchDNNState, compute_pitchdnn, init_pitchdnn},
    plc::{LPCNetPLCState, init_plcmodel, lpcnet_plc_conceal, lpcnet_plc_update},
    spectrum::NB_FEATURES,
    weights::{
        WEIGHT_TYPE_FLOAT, WEIGHT_TYPE_INT, WEIGHT_TYPE_INT8, WEIGHT_TYPE_QWEIGHT, WeightArray,
        parse_weights, write_weights,
    },
};
#[cfg(feature = "builtin-weights")]
pub use crate::dnn::{
    fargan_data::fargan_arrays, pitchdnn_data::pitchdnn_arrays, plc_data::plcmodel_arrays,
};
#[cfg(feature = "simd")]
pub use crate::silk::simd::silk_lpc_inverse_pred_gain;
#[cfg(feature = "simd")]
pub use crate::silk::simd::silk_vq_wmat_ec;
#[cfg(feature = "simd")]
pub use crate::silk::simd::{silk_vad_energy, silk_vad_energy_scalar};
use crate::{Encoder, Mode, Result};
pub use crate::{
    arch::{Arch, detect_arch, opus_select_arch, set_arch_cap},
    celt::{
        bands::{SPREAD_NORMAL, bitexact_cos, bitexact_log2tan},
        common::{comb_filter, comb_filter_const_c, opus_strerror},
        cwrs::{cwrsi, icwrs, pvq_v},
        entcode::{ec_tell, ec_tell_frac},
        entdec::{
            ec_dec_bit_logp, ec_dec_bits, ec_dec_icdf, ec_dec_init, ec_dec_uint, ec_dec_update,
            ec_decode, ec_decode_bin,
        },
        entenc::{
            ec_enc_bit_logp, ec_enc_bits, ec_enc_done, ec_enc_icdf, ec_enc_init,
            ec_enc_patch_initial_bits, ec_enc_uint, ec_encode, ec_encode_bin,
        },
        float_cast::{celt_float2int16, float2int16},
        kiss_fft::{KissFftState, opus_fft_c, opus_fft_impl},
        laplace::{LAPLACE_MINP, LAPLACE_NMIN, ec_laplace_decode, ec_laplace_encode},
        mathops::{celt_atan2p_norm, celt_cos_norm2, celt_exp2, celt_log2, celt_sqrt},
        mdct::{mdct_backward, mdct_forward},
        modes::{OpusCustomMode, opus_custom_mode_create},
        pitch::{
            celt_inner_prod, celt_inner_prod_scalar, celt_pitch_xcorr, celt_pitch_xcorr_scalar,
            dual_inner_prod, dual_inner_prod_scalar, pitch_downsample, pitch_search,
            remove_doubling, xcorr_kernel, xcorr_kernel_scalar,
        },
        rate::get_pulses,
        vq::{exp_rotation, op_pvq_search_c},
    },
    enums::Lfe,
    opus::{
        analysis::DownmixInput,
        extensions::{
            OpusExtensionData, opus_packet_extensions_count, opus_packet_extensions_count_ext,
            opus_packet_extensions_generate, opus_packet_extensions_parse,
            opus_packet_extensions_parse_ext,
        },
        mapping_matrix::MappingMatrix,
        packet::opus_packet_parse_impl,
        repacketizer::opus_packet_pad_impl,
    },
    silk::{
        float::{
            burg_modified_flp::silk_burg_modified_flp,
            corr_matrix_flp::{silk_corr_matrix_flp, silk_corr_vector_flp},
            energy_flp::silk_energy_flp,
            inner_product_flp::{silk_inner_product_flp, silk_inner_product_flp_scalar},
            residual_energy_flp::silk_residual_energy_covar_flp,
        },
        inner_prod_aligned::silk_inner_prod_aligned_scale,
        lpc_inv_pred_gain::silk_lpc_inverse_pred_gain_c,
        nsq::{
            silk_noise_shape_quantizer_short_prediction,
            silk_noise_shape_quantizer_short_prediction_c, silk_nsq_noise_shape_feedback_loop,
            silk_nsq_noise_shape_feedback_loop_c,
        },
        sigproc_fix::SILK_MAX_ORDER_LPC,
        vq_wmat_ec::{SilkVqWmatEcParams, silk_vq_wmat_ec_c},
    },
};

/// Forces the coding mode of every frame, or lets the encoder choose with `None`.
pub fn set_force_mode(encoder: &mut Encoder, mode: Option<Mode>) {
    encoder.set_force_mode(mode);
}

/// Sets whether the encoder codes a low-frequency effects channel.
pub fn set_lfe(encoder: &mut Encoder, lfe: Lfe) {
    encoder.set_lfe(lfe);
}

/// Sets the band energies of the surround masking analysis, or clears them with `None`.
pub fn set_energy_mask(encoder: &mut Encoder, mask: Option<&[f32]>) -> Result<()> {
    encoder.set_energy_mask(mask)
}

/// Functions the `hot_functions` benchmark times.
// Exporting a private function can stop the compiler from inlining it in the codec. These exports
// therefore have a feature of their own.
#[cfg(feature = "hot-functions")]
pub mod hot_functions {
    use std::mem;

    #[cfg(feature = "simd")]
    use crate::celt::simd::op_pvq_search_in;
    #[cfg(not(feature = "simd"))]
    use crate::celt::vq::op_pvq_search_c_in;
    use crate::{
        arch::{Arch, opus_select_arch},
        celt::{
            celt_encoder::{self, OpusCustomEncoder},
            vq::PVQ_SEARCH_SCRATCH_LEN,
        },
    };
    pub use crate::{
        celt::{
            bands::{BAND_ENCODE_SCRATCH_LEN, quant_all_bands},
            celt_decoder::deemphasis,
            celt_encoder::transient_analysis,
            cwrs::{decode_pulses, encode_pulses},
            kiss_fft::KissFftCpx,
            rate::{bits2pulses, pulses2bits},
        },
        opus::{
            analysis::downmix_and_resample,
            opus_encoder::{dc_reject, hp_cutoff},
        },
        silk::{
            float::warped_autocorrelation_flp::silk_warped_autocorrelation_flp,
            lpc_analysis_filter::silk_lpc_analysis_filter,
            nsq_del_dec::silk_nsq_del_dec,
            resampler::{ResamplerState, silk_resampler, silk_resampler_init},
            structs::{NsqConfig, SideInfoIndices, silk_nsq_state},
        },
    };

    /// Applies the CELT pre-emphasis to one channel of interleaved PCM.
    pub fn celt_preemphasis(
        pcm: &[f32],
        out: &mut [f32],
        n: i32,
        channels: i32,
        upsample: i32,
        coef: &[f32],
        mem: &mut f32,
        clip: i32,
    ) {
        celt_encoder::celt_preemphasis(pcm, out, n, channels, upsample, coef, mem, clip);
    }

    /// The pitch prefilter of a CELT encoder, with the state it keeps between frames.
    #[derive(Debug)]
    pub struct Prefilter(OpusCustomEncoder);

    impl Prefilter {
        /// Creates the prefilter of a 48 kHz encoder, or returns `None` for a bad channel count.
        pub fn new(channels: i32) -> Option<Self> {
            let encoder = OpusCustomEncoder::new(48000, channels, opus_select_arch()).ok()?;
            Some(Self(encoder))
        }

        /// Filters a frame of `n` samples per channel in place, and returns its pitch and gain.
        pub fn run(&mut self, frame: &mut [f32], n: i32) -> (i32, f32) {
            let encoder = &mut self.0;
            let analysis = encoder.analysis;
            let mut scratch = mem::take(&mut encoder.scratch);
            let (mut pitch, mut gain, mut quantized_gain) = (0, 0.0, 0);
            celt_encoder::run_prefilter(
                encoder,
                frame,
                encoder.channels,
                n,
                0,
                &mut pitch,
                &mut gain,
                &mut quantized_gain,
                1,
                0.0,
                160,
                &analysis,
                -1.0,
                0.0,
                &mut scratch,
            );
            encoder.scratch = scratch;
            encoder.prefilter_period = pitch;
            encoder.prefilter_gain = gain;
            (pitch, gain)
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
        pub fn search(&mut self, x: &mut [f32], iy: &mut [i32], k: i32, n: i32, arch: Arch) -> f32 {
            #[cfg(feature = "simd")]
            return op_pvq_search_in(x, iy, k, n, arch, &mut self.0);
            #[cfg(not(feature = "simd"))]
            {
                let _ = arch;
                op_pvq_search_c_in(x, iy, k, n, &mut self.0)
            }
        }
    }
}
