//! Pure Rust implementation of the Opus audio codec, bit-exact with libopus 1.6.1.

extern crate core;

mod enums;
mod error;

mod celt;
mod opus;
mod silk;

#[cfg(feature = "deep-plc")]
pub mod dnn;

pub mod arch;

#[cfg(feature = "dred")]
pub use enums::DredDuration;
#[cfg(feature = "osce")]
pub use enums::OsceBwe;
#[cfg(feature = "qext")]
pub use enums::Qext;
pub use enums::{
    Application, Bandwidth, Bitrate, ChannelCount, Channels, Complexity, Dtx, Extensions,
    FrameDuration, InbandFec, LsbDepth, Mode, PacketLoss, PhaseInversion, Prediction, RateControl,
    SampleRate, Signal,
};
pub use error::{Error, Result};

// =====
// opus_custom.h
// =====
pub use crate::celt::celt_decoder::OpusCustomDecoder;
// opus_libinfo
pub use crate::celt::common::{opus_get_version_string, opus_strerror};
// NOTE: we don't support opus custom modes, so no opus_custom_destroy here
pub use crate::celt::modes::{OpusCustomMode, opus_custom_mode_create};
#[cfg(feature = "dred")]
pub use crate::dnn::dred::decoder::{OpusDRED, OpusDREDDecoder};
// Public API types
pub use crate::opus::mapping_matrix::MappingMatrix;
// expose opus_private
pub use crate::opus::opus_private;
pub use crate::{
    celt::celt_encoder::OpusCustomEncoder,
    opus::{
        opus_decoder::{
            OpusDecoder, opus_packet_get_bandwidth, opus_packet_get_nb_channels,
            opus_packet_get_nb_frames, opus_packet_get_nb_samples,
        },
        opus_encoder::OpusEncoder,
        opus_multistream::{OpusMultistreamConfig, OpusMultistreamLayout},
        opus_multistream_decoder::OpusMSDecoder,
        opus_multistream_encoder::OpusMSEncoder,
        opus_projection_decoder::OpusProjectionDecoder,
        opus_projection_encoder::OpusProjectionEncoder,
        packet::{
            PacketFrame, ParsedPacket, opus_packet_get_samples_per_frame, opus_packet_parse,
            opus_pcm_soft_clip,
        },
        repacketizer::{
            OpusRepacketizer, opus_multistream_packet_pad, opus_multistream_packet_unpad,
            opus_packet_pad, opus_packet_unpad,
        },
    },
};

// =====
// Internal re-exports for unit tests
// =====
// These expose CELT/SILK internals that are needed by tests in tests/.
// Prefer pub(crate) in the source modules; these re-exports make them
// accessible to integration tests without making the celt/silk modules public.
pub mod internals {
    #[cfg(feature = "internals")]
    pub use crate::arch::{detect_arch, set_arch_cap};
    #[cfg(feature = "simd")]
    pub use crate::celt::simd::op_pvq_search;
    #[cfg(feature = "simd")]
    pub use crate::celt::simd::{comb_filter_const, comb_filter_const_inplace};
    #[cfg(feature = "deep-plc")]
    pub use crate::dnn::vec::{
        SparseIndex, cgemv8x4, cgemv8x4_scalar, sgemv, sgemv_scalar, softmax, softmax_scalar,
        sparse_cgemv8x4, sparse_cgemv8x4_scalar, sparse_sgemv8x4, sparse_sgemv8x4_scalar,
        vec_sigmoid, vec_sigmoid_scalar, vec_tanh, vec_tanh_scalar,
    };
    #[cfg(feature = "simd")]
    pub use crate::silk::simd::silk_lpc_inverse_pred_gain;
    #[cfg(feature = "simd")]
    pub use crate::silk::simd::silk_vq_wmat_ec;
    #[cfg(feature = "simd")]
    pub use crate::silk::simd::{silk_vad_energy, silk_vad_energy_scalar};
    pub use crate::{
        arch::{Arch, opus_select_arch},
        celt::{
            bands::{SPREAD_NORMAL, bitexact_cos, bitexact_log2tan},
            common::{comb_filter, comb_filter_const_c},
            cwrs::{cwrsi, decode_pulses, encode_pulses, icwrs, pvq_v},
            entcode::{EcCtx, ec_get_error, ec_tell, ec_tell_frac},
            entdec::{
                EcDec, ec_dec_bit_logp, ec_dec_bits, ec_dec_icdf, ec_dec_init, ec_dec_uint,
                ec_dec_update, ec_decode, ec_decode_bin,
            },
            entenc::{
                EcEnc, ec_enc_bit_logp, ec_enc_bits, ec_enc_done, ec_enc_icdf, ec_enc_init,
                ec_enc_patch_initial_bits, ec_enc_shrink, ec_enc_uint, ec_encode, ec_encode_bin,
            },
            float_cast::{celt_float2int16, float2int16},
            kiss_fft::{KissFftState, opus_fft_c, opus_fft_impl},
            laplace::{LAPLACE_MINP, LAPLACE_NMIN, ec_laplace_decode, ec_laplace_encode},
            mathops::{
                celt_atan2p_norm, celt_cos_norm, celt_cos_norm2, celt_exp2, celt_log2, celt_sqrt,
                isqrt32,
            },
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
        opus::{
            analysis::DownmixInput,
            extensions::{
                OpusExtensionData, opus_packet_extensions_count, opus_packet_extensions_count_ext,
                opus_packet_extensions_generate, opus_packet_extensions_parse,
                opus_packet_extensions_parse_ext,
            },
            opus_defines::{
                OPUS_ALLOC_FAIL, OPUS_APPLICATION_AUDIO, OPUS_APPLICATION_RESTRICTED_CELT,
                OPUS_APPLICATION_RESTRICTED_LOWDELAY, OPUS_APPLICATION_RESTRICTED_SILK,
                OPUS_APPLICATION_VOIP, OPUS_AUTO, OPUS_BAD_ARG, OPUS_BANDWIDTH_FULLBAND,
                OPUS_BANDWIDTH_MEDIUMBAND, OPUS_BANDWIDTH_NARROWBAND, OPUS_BANDWIDTH_SUPERWIDEBAND,
                OPUS_BANDWIDTH_WIDEBAND, OPUS_BITRATE_MAX, OPUS_BUFFER_TOO_SMALL,
                OPUS_FRAMESIZE_2_5_MS, OPUS_FRAMESIZE_5_MS, OPUS_FRAMESIZE_10_MS,
                OPUS_FRAMESIZE_20_MS, OPUS_FRAMESIZE_40_MS, OPUS_FRAMESIZE_60_MS,
                OPUS_FRAMESIZE_80_MS, OPUS_FRAMESIZE_100_MS, OPUS_FRAMESIZE_120_MS,
                OPUS_FRAMESIZE_ARG, OPUS_GET_APPLICATION_REQUEST, OPUS_GET_BANDWIDTH_REQUEST,
                OPUS_GET_BITRATE_REQUEST, OPUS_GET_COMPLEXITY_REQUEST,
                OPUS_GET_DRED_DURATION_REQUEST, OPUS_GET_DTX_REQUEST,
                OPUS_GET_EXPERT_FRAME_DURATION_REQUEST, OPUS_GET_FINAL_RANGE_REQUEST,
                OPUS_GET_FORCE_CHANNELS_REQUEST, OPUS_GET_GAIN_REQUEST,
                OPUS_GET_IGNORE_EXTENSIONS_REQUEST, OPUS_GET_IN_DTX_REQUEST,
                OPUS_GET_INBAND_FEC_REQUEST, OPUS_GET_LAST_PACKET_DURATION_REQUEST,
                OPUS_GET_LOOKAHEAD_REQUEST, OPUS_GET_LSB_DEPTH_REQUEST,
                OPUS_GET_MAX_BANDWIDTH_REQUEST, OPUS_GET_OSCE_BWE_REQUEST,
                OPUS_GET_PACKET_LOSS_PERC_REQUEST, OPUS_GET_PHASE_INVERSION_DISABLED_REQUEST,
                OPUS_GET_PITCH_REQUEST, OPUS_GET_PREDICTION_DISABLED_REQUEST,
                OPUS_GET_QEXT_REQUEST, OPUS_GET_SAMPLE_RATE_REQUEST, OPUS_GET_SIGNAL_REQUEST,
                OPUS_GET_VBR_CONSTRAINT_REQUEST, OPUS_GET_VBR_REQUEST, OPUS_INTERNAL_ERROR,
                OPUS_INVALID_PACKET, OPUS_INVALID_STATE,
                OPUS_MULTISTREAM_GET_DECODER_STATE_REQUEST,
                OPUS_MULTISTREAM_GET_ENCODER_STATE_REQUEST, OPUS_OK,
                OPUS_PROJECTION_GET_DEMIXING_MATRIX_GAIN_REQUEST,
                OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
                OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST, OPUS_RESET_STATE,
                OPUS_SET_APPLICATION_REQUEST, OPUS_SET_BANDWIDTH_REQUEST, OPUS_SET_BITRATE_REQUEST,
                OPUS_SET_COMPLEXITY_REQUEST, OPUS_SET_DNN_BLOB_REQUEST,
                OPUS_SET_DRED_DURATION_REQUEST, OPUS_SET_DTX_REQUEST,
                OPUS_SET_EXPERT_FRAME_DURATION_REQUEST, OPUS_SET_FORCE_CHANNELS_REQUEST,
                OPUS_SET_GAIN_REQUEST, OPUS_SET_IGNORE_EXTENSIONS_REQUEST,
                OPUS_SET_INBAND_FEC_REQUEST, OPUS_SET_LSB_DEPTH_REQUEST,
                OPUS_SET_MAX_BANDWIDTH_REQUEST, OPUS_SET_OSCE_BWE_REQUEST,
                OPUS_SET_PACKET_LOSS_PERC_REQUEST, OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST,
                OPUS_SET_PREDICTION_DISABLED_REQUEST, OPUS_SET_QEXT_REQUEST,
                OPUS_SET_SIGNAL_REQUEST, OPUS_SET_VBR_CONSTRAINT_REQUEST, OPUS_SET_VBR_REQUEST,
                OPUS_SIGNAL_MUSIC, OPUS_SIGNAL_VOICE, OPUS_UNIMPLEMENTED,
            },
            packet::opus_packet_parse_impl,
            repacketizer::opus_packet_pad_impl,
        },
        silk::{
            float::{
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
            vq_wmat_ec::{SilkVqWmatEcParams, SilkVqWmatEcResult, silk_vq_wmat_ec_c},
        },
    };
}
