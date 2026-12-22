//! Neural network analysis (MLP).
//!
//! Upstream C: `src/mlp.c`

#![forbid(
    unsafe_code,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unused_assignments
)]

pub(crate) mod analysis_mlp;
mod layers;
mod tansig;
