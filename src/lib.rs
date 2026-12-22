//! A Rust port of libopus 1.6.1, bit-exact with the C reference's float build.
//!
//! [`Encoder`] compresses interleaved PCM into Opus packets, and [`Decoder`] turns packets back
//! into PCM. The frame size of each call is the length of its PCM slice divided by the channel
//! count. Settings take typed values such as [`Bitrate`] and [`Complexity`].
//!
//! ```
//! use opurs::{Application, Bitrate, Channels, Decoder, Encoder, Input, SampleRate};
//!
//! let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip)?;
//! encoder.set_bitrate(Bitrate::BitsPerSecond(24_000));
//! let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Mono)?;
//!
//! // A 20 ms frame at 48 kHz.
//! let mut packet = [0u8; 1500];
//! let len = encoder.encode(&[0i16; 960], &mut packet)?;
//!
//! let mut pcm = [0i16; 960];
//! let samples = decoder.decode(Input::Packet(&packet[..len]), &mut pcm)?;
//! assert_eq!(samples, 960);
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! The modules hold the other codecs and the packet tools:
//!
//! - [`multistream`]: several mono and stereo streams in one packet, for surround audio.
//! - [`projection`]: Ambisonics coded through mixing and demixing matrices.
//! - [`packet`]: packet parsing, repacketizing, padding and soft clipping.
//! - `dred` (feature `dred`): neural redundancy for recovering lost packets.
//! - [`custom`]: the CELT-only Opus Custom codec.

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}

extern crate core;

mod enums;
mod error;

mod celt;
pub mod custom;
#[cfg(feature = "dred")]
pub mod dred;
pub mod multistream;
mod opus;
pub mod packet;
pub mod projection;
mod silk;
#[cfg(test)]
#[path = "../tests/test_common/rng.rs"]
mod test_rng;

#[cfg(feature = "deep-plc")]
pub mod dnn;

pub mod arch;

#[cfg(feature = "dred")]
pub use enums::DredDuration;
#[doc(hidden)]
pub use enums::Lfe;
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

// opus_libinfo
pub use crate::celt::common::{opus_get_version_string, opus_strerror};
// expose opus_private
pub use crate::opus::opus_private;
pub use crate::opus::{
    opus_decoder::{Decoder, Input},
    opus_encoder::Encoder,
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
            mapping_matrix::MappingMatrix,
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
