//! Weight loading helpers for DNN models.
//!
//! Provides compiled-in weight data (from the `*_data.rs` modules) and
//! runtime loading via `parse_weights()`.

#[cfg(feature = "builtin-weights")]
use std::{
    collections::HashSet,
    sync::{Arc, OnceLock},
};

use super::nnet::{WeightArray, parse_weights};

#[cfg(feature = "builtin-weights")]
#[inline]
fn mirrored_int8_name(name: &str) -> Option<String> {
    let stem = name.strip_suffix("_weights_float")?;
    Some(format!("{stem}_weights_int8"))
}

#[cfg(feature = "builtin-weights")]
pub(crate) fn strip_debug_float_mirrors(mut arrays: Vec<WeightArray>) -> Vec<WeightArray> {
    // Upstream DISABLE_DEBUG_FLOAT omits only the float mirrors for quantized
    // layers (those that also provide *_weights_int8). Keep pure-float layers.
    let names: HashSet<String> = arrays.iter().map(|a| a.name.clone()).collect();
    arrays.retain(|a| {
        if let Some(int8_name) = mirrored_int8_name(&a.name) {
            !names.contains(int8_name.as_str())
        } else {
            true
        }
    });
    arrays
}

/// Return all compiled-in weight arrays.
///
/// This collects weights from all enabled DNN feature modules.
/// The returned arrays can be passed to `load_model()` on any DNN model struct.
///
/// Requires the `builtin-weights` feature.
#[cfg(feature = "builtin-weights")]
pub fn compiled_weights() -> Vec<WeightArray> {
    let mut arrays = Vec::new();
    arrays.extend(super::pitchdnn_data::pitchdnn_arrays());
    arrays.extend(super::fargan_data::fargan_arrays());
    arrays.extend(super::plc_data::plcmodel_arrays());
    #[cfg(feature = "dred")]
    {
        arrays.extend(super::dred::rdovae_enc_data::rdovaeenc_arrays());
        arrays.extend(super::dred::rdovae_dec_data::rdovaedec_arrays());
    }
    #[cfg(feature = "osce")]
    {
        arrays.extend(super::osce_lace_data::lacelayers_arrays());
        arrays.extend(super::osce_nolace_data::nolacelayers_arrays());
        arrays.extend(super::bbwenet_data::bbwenetlayers_arrays());
    }
    strip_debug_float_mirrors(arrays)
}

/// Parse a binary weight blob into weight arrays.
///
/// The blob must be in the upstream "DNNw" format (as produced by
/// `write_lpcnet_weights` or `write_weights()`).
pub fn load_weights(data: &[u8]) -> Option<Vec<WeightArray>> {
    parse_weights(data)
}

/// Builds a built-in model on first use and returns the shared instance.
///
/// Upstream points its models at static weight arrays, so every codec shares them.
#[cfg(feature = "builtin-weights")]
fn shared_builtin<M>(
    cell: &'static OnceLock<Option<Arc<M>>>,
    arrays: fn() -> Vec<WeightArray>,
    init: fn(&[WeightArray]) -> Option<M>,
) -> Option<Arc<M>> {
    cell.get_or_init(|| init(&strip_debug_float_mirrors(arrays())).map(Arc::new))
        .clone()
}

/// Returns the shared built-in PitchDNN model.
///
/// Upstream C: dnn/pitchdnn.c:pitchdnn_init
#[cfg(feature = "builtin-weights")]
pub(crate) fn builtin_pitchdnn() -> Option<Arc<super::pitchdnn::PitchDNN>> {
    static MODEL: OnceLock<Option<Arc<super::pitchdnn::PitchDNN>>> = OnceLock::new();
    shared_builtin(
        &MODEL,
        super::pitchdnn_data::pitchdnn_arrays,
        super::pitchdnn::init_pitchdnn,
    )
}

/// Returns the shared built-in FARGAN model.
///
/// Upstream C: dnn/fargan.c:fargan_init
#[cfg(feature = "builtin-weights")]
pub(crate) fn builtin_fargan() -> Option<Arc<super::fargan::FARGAN>> {
    static MODEL: OnceLock<Option<Arc<super::fargan::FARGAN>>> = OnceLock::new();
    shared_builtin(
        &MODEL,
        super::fargan_data::fargan_arrays,
        super::fargan::init_fargan,
    )
}

/// Returns the shared built-in PLC model.
///
/// Upstream C: dnn/lpcnet_plc.c:lpcnet_plc_init
#[cfg(feature = "builtin-weights")]
pub(crate) fn builtin_plcmodel() -> Option<Arc<super::lpcnet::PLCModel>> {
    static MODEL: OnceLock<Option<Arc<super::lpcnet::PLCModel>>> = OnceLock::new();
    shared_builtin(
        &MODEL,
        super::plc_data::plcmodel_arrays,
        super::lpcnet::init_plcmodel,
    )
}

/// Returns the shared built-in RDOVAE encoder model.
///
/// Upstream C: dnn/dred_encoder.c:dred_encoder_init
#[cfg(all(feature = "builtin-weights", feature = "dred"))]
pub(crate) fn builtin_rdovae_enc() -> Option<Arc<super::dred::rdovae_enc::RDOVAEEnc>> {
    static MODEL: OnceLock<Option<Arc<super::dred::rdovae_enc::RDOVAEEnc>>> = OnceLock::new();
    shared_builtin(
        &MODEL,
        super::dred::rdovae_enc_data::rdovaeenc_arrays,
        super::dred::rdovae_enc::init_rdovaeenc,
    )
}

/// Returns the shared built-in RDOVAE decoder model.
///
/// Upstream C: src/opus_decoder.c:opus_dred_decoder_init
#[cfg(all(feature = "builtin-weights", feature = "dred"))]
pub(crate) fn builtin_rdovae_dec() -> Option<Arc<super::dred::rdovae_dec::RDOVAEDec>> {
    static MODEL: OnceLock<Option<Arc<super::dred::rdovae_dec::RDOVAEDec>>> = OnceLock::new();
    shared_builtin(
        &MODEL,
        super::dred::rdovae_dec_data::rdovaedec_arrays,
        super::dred::rdovae_dec::init_rdovaedec,
    )
}

/// Returns the shared built-in LACE model.
///
/// Upstream C: dnn/osce.c:osce_load_models
#[cfg(all(feature = "builtin-weights", feature = "osce"))]
pub(crate) fn builtin_lace() -> Option<Arc<super::osce::LACE>> {
    static MODEL: OnceLock<Option<Arc<super::osce::LACE>>> = OnceLock::new();
    shared_builtin(
        &MODEL,
        super::osce_lace_data::lacelayers_arrays,
        super::osce::init_lace,
    )
}

/// Returns the shared built-in NoLACE model.
///
/// Upstream C: dnn/osce.c:osce_load_models
#[cfg(all(feature = "builtin-weights", feature = "osce"))]
pub(crate) fn builtin_nolace() -> Option<Arc<super::osce::NoLACE>> {
    static MODEL: OnceLock<Option<Arc<super::osce::NoLACE>>> = OnceLock::new();
    shared_builtin(
        &MODEL,
        super::osce_nolace_data::nolacelayers_arrays,
        super::osce::init_nolace,
    )
}

/// Returns the shared built-in BBWENet model.
///
/// Upstream C: dnn/osce.c:osce_load_models
#[cfg(all(feature = "builtin-weights", feature = "osce"))]
pub(crate) fn builtin_bbwenet() -> Option<Arc<super::osce::BBWENet>> {
    static MODEL: OnceLock<Option<Arc<super::osce::BBWENet>>> = OnceLock::new();
    shared_builtin(
        &MODEL,
        super::bbwenet_data::bbwenetlayers_arrays,
        super::osce::init_bbwenet,
    )
}
