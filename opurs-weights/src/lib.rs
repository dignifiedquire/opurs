//! Neural network models of libopus for the crate opurs.
//!
//! Each model is a blob in the format that libopus loads with
//! `OPUS_SET_DNN_BLOB`.

#![no_std]

/// PitchDNN, the pitch estimator of deep PLC and DRED.
// Upstream C: dnn/pitchdnn_data.c:pitchdnn_arrays
#[cfg(feature = "deep-plc")]
pub static PITCHDNN: &[u8] = include_bytes!("../data/pitchdnn.bin");

/// FARGAN, the vocoder of deep PLC.
// Upstream C: dnn/fargan_data.c:fargan_arrays
#[cfg(feature = "deep-plc")]
pub static FARGAN: &[u8] = include_bytes!("../data/fargan.bin");

/// PLC model, the predictor of the features of a lost frame.
// Upstream C: dnn/plc_data.c:plcmodel_arrays
#[cfg(feature = "deep-plc")]
pub static PLC: &[u8] = include_bytes!("../data/plc.bin");

/// RDOVAE encoder of DRED.
// Upstream C: dnn/dred_rdovae_enc_data.c:rdovaeenc_arrays
#[cfg(feature = "dred")]
pub static RDOVAE_ENC: &[u8] = include_bytes!("../data/rdovae_enc.bin");

/// RDOVAE decoder of DRED.
// Upstream C: dnn/dred_rdovae_dec_data.c:rdovaedec_arrays
#[cfg(feature = "dred")]
pub static RDOVAE_DEC: &[u8] = include_bytes!("../data/rdovae_dec.bin");

/// LACE, the smaller of the two speech enhancement models of OSCE.
// Upstream C: dnn/lace_data.c:lacelayers_arrays
#[cfg(feature = "osce")]
pub static LACE: &[u8] = include_bytes!("../data/lace.bin");

/// NoLACE, the larger of the two speech enhancement models of OSCE.
// Upstream C: dnn/nolace_data.c:nolacelayers_arrays
#[cfg(feature = "osce")]
pub static NOLACE: &[u8] = include_bytes!("../data/nolace.bin");

/// BBWENet, the bandwidth extension model of OSCE.
// Upstream C: dnn/bbwenet_data.c:bbwenetlayers_arrays
#[cfg(feature = "osce")]
pub static BBWENET: &[u8] = include_bytes!("../data/bbwenet.bin");
