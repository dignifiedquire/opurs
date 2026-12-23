//! Compares the hot functions of the codec with their C counterparts, one Criterion group each.
//!
//! The inputs come from speech and music in `opus_newvectors/`, at the sizes the codec uses. Both
//! sides select their SIMD level at run time, and must return identical output before they are
//! timed.
//!
//! Run one with:
//! `cargo bench -p opurs-tools --features hot-functions --bench hot_functions -- mdct_forward`

#![allow(unsafe_code, reason = "calls the C reference library")]

mod celt;
#[path = "../common/clip.rs"]
mod clip;
mod compare;
mod projection;
mod signal;
mod silk;
#[path = "../../../tests/test_common/rng.rs"]
mod test_rng;

use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

criterion_group! {
    name = benches;
    config = Criterion::default()
        .without_plots()
        .sample_size(20)
        .nresamples(10_000)
        .warm_up_time(Duration::from_millis(100))
        .measurement_time(Duration::from_millis(400));
    targets =
        celt::bench_dc_reject,
        celt::bench_hp_cutoff,
        celt::bench_downmix_and_resample,
        celt::bench_celt_preemphasis,
        celt::bench_transient_analysis,
        celt::bench_pitch_downsample,
        celt::bench_run_prefilter,
        celt::bench_opus_fft,
        celt::bench_mdct_forward,
        celt::bench_op_pvq_search,
        celt::bench_encode_pulses,
        celt::bench_decode_pulses,
        celt::bench_bits2pulses,
        celt::bench_quant_all_bands,
        celt::bench_mdct_backward,
        celt::bench_deemphasis,
        celt::bench_soft_clip,
        celt::bench_float2int16,
        projection::bench_multiply_channel_in,
        projection::bench_multiply_channel_out,
        silk::bench_silk_warped_autocorrelation,
        silk::bench_silk_burg_modified,
        silk::bench_silk_nsq_del_dec,
        silk::bench_silk_lpc_analysis_filter,
        silk::bench_silk_resampler,
}
criterion_main!(benches);
