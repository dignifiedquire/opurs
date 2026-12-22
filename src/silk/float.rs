//! SILK floating-point processing variants.
//!
//! Upstream c: `silk/float/`

pub(crate) mod apply_sine_window_flp;
pub(crate) mod autocorrelation_flp;
pub(crate) mod burg_modified_flp;
pub(crate) mod bwexpander_flp;
pub(crate) mod corr_matrix_flp;
pub(crate) mod encode_frame_flp;
pub(crate) mod energy_flp;
pub(crate) mod find_lpc_flp;
pub(crate) mod find_ltp_flp;
pub(crate) mod find_pitch_lags_flp;
pub(crate) mod find_pred_coefs_flp;
pub(crate) mod inner_product_flp;
pub(crate) mod k2a_flp;
pub(crate) mod lpc_analysis_filter_flp;
pub(crate) mod ltp_analysis_filter_flp;
pub(crate) mod ltp_scale_ctrl_flp;
pub(crate) mod noise_shape_analysis_flp;
pub(crate) mod pitch_analysis_core_flp;
pub(crate) mod process_gains_flp;
pub(crate) mod residual_energy_flp;
pub(crate) mod scale_copy_vector_flp;
pub(crate) mod schur_flp;
pub(crate) mod sigproc_flp;
pub(crate) mod sort_flp;
pub(crate) mod structs_flp;
pub(crate) mod warped_autocorrelation_flp;
pub(crate) mod wrappers_flp;
