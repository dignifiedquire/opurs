//! Comparison of the state that the encoders keep between packets.

use std::{
    iter,
    mem::MaybeUninit,
    ptr::{self, NonNull},
    slice,
};

use libopus_sys as c;
use opurs::{
    Application, Bandwidth, Encoder,
    internals::encoder_state::{CeltEncoder, OpusState, celt_encoder, opus_state, surround_state},
    multistream,
};

use super::{Divergence, saturate};

/// The struct `opurs_encoder_internals` of `hot_functions.c`, which has the same layout.
#[repr(C)]
struct CEncoderInternals {
    delay_buffer: *const f32,
    in_mem: *const f32,
    prefilter_mem: *const f32,
    old_band_e: *const f32,
    energy_error: *const f32,
    qext_old_band_e: *const f32,
    delay_len: i32,
    overlap: i32,
    max_period: i32,
    bands: i32,

    voice_ratio: i32,
    detected_bandwidth: i32,
    peak_signal_energy: f32,
    width_mem: [f32; 5],
    stream_channels: i32,
    mode: i32,
    bandwidth: i32,
    auto_bandwidth: i32,
    variable_hp_smth2_q15: i32,
    hp_mem: [f32; 4],
    prev_hb_gain: f32,
    hybrid_stereo_width_q14: i32,
    nb_no_activity_ms_q1: i32,

    preemph_mem_e: [f32; 2],
    overlap_max: f32,
    prefilter_period: i32,
    prefilter_gain: f32,
    prefilter_tapset: i32,
    consec_transient: i32,
    spec_avg: f32,
    stereo_saving: f32,
    tonal_average: i32,
    hf_average: i32,
    spread_decision: i32,
    tapset_decision: i32,
    delayed_intra: f32,
    intensity: i32,
    last_coded_bands: i32,
    vbr_reservoir: i32,
    vbr_drift: i32,
    vbr_offset: i32,
    vbr_count: i32,
    rng: u32,
}

unsafe extern "C" {
    fn opurs_encoder_internals_size() -> usize;
    fn opurs_read_encoder_internals(st: *const c::OpusEncoder, out: *mut CEncoderInternals);
    fn opurs_surround_state(
        st: *mut c::OpusMSEncoder,
        window_mem: *mut *const f32,
        preemph_mem: *mut *const f32,
    ) -> i32;
}

/// Returns the first difference between the bits of `rust` and `c`.
fn compare_bits(
    field: &'static str,
    rust: impl ExactSizeIterator<Item = u32>,
    c: impl ExactSizeIterator<Item = u32>,
) -> Result<(), Divergence> {
    assert_eq!(rust.len(), c.len(), "length of {field}");
    match rust.zip(c).enumerate().find(|(_, (rust, c))| rust != c) {
        Some((index, (rust, c))) => Err(Divergence::PrivateEncoderState {
            field,
            index,
            rust,
            c,
        }),
        None => Ok(()),
    }
}

fn compare_floats(field: &'static str, rust: &[f32], c: &[f32]) -> Result<(), Divergence> {
    // The bits of a NaN depend on the instructions the compiler chose.
    let to_bits = |x: &f32| if x.is_nan() { f32::NAN } else { *x }.to_bits();
    compare_bits(field, rust.iter().map(to_bits), c.iter().map(to_bits))
}

fn compare_int(field: &'static str, rust: impl TryInto<i32>, c: i32) -> Result<(), Divergence> {
    let [rust, c] = [saturate(rust), c].map(|x| iter::once(x.cast_unsigned()));
    compare_bits(field, rust, c)
}

fn compare_opus_state(rust: &OpusState<'_>, c: &CEncoderInternals) -> Result<(), Divergence> {
    let bandwidth = |bandwidth: Option<Bandwidth>| bandwidth.map_or(0, i32::from);
    let width = &rust.width_mem;
    let width = [
        width.xx,
        width.xy,
        width.yy,
        width.smoothed_width,
        width.max_follower,
    ];
    // SAFETY: `delay_buffer` points to `delay_len` samples of the encoder.
    let c_delay_buffer = unsafe { slice(c.delay_buffer, c.delay_len) };

    compare_int(
        "voice_ratio",
        rust.voice_ratio.map_or(-1, i32::from),
        c.voice_ratio,
    )?;
    compare_int(
        "detected_bandwidth",
        bandwidth(rust.detected_bandwidth),
        c.detected_bandwidth,
    )?;
    compare_floats(
        "peak_signal_energy",
        &[rust.peak_signal_energy],
        &[c.peak_signal_energy],
    )?;
    compare_floats("width_mem", &width, &c.width_mem)?;
    compare_int("stream_channels", rust.stream_channels, c.stream_channels)?;
    compare_int("mode", rust.mode, c.mode)?;
    compare_int("bandwidth", rust.bandwidth, c.bandwidth)?;
    compare_int(
        "auto_bandwidth",
        bandwidth(rust.auto_bandwidth),
        c.auto_bandwidth,
    )?;
    compare_int(
        "variable_hp_smth2_q15",
        rust.variable_hp_smth2_q15,
        c.variable_hp_smth2_q15,
    )?;
    compare_floats("hp_mem", &rust.hp_mem, &c.hp_mem)?;
    compare_floats("delay_buffer", rust.delay_buffer, c_delay_buffer)?;
    compare_floats("prev_hb_gain", &[rust.prev_hb_gain], &[c.prev_hb_gain])?;
    compare_int(
        "hybrid_stereo_width_q14",
        rust.hybrid_stereo_width_q14,
        c.hybrid_stereo_width_q14,
    )?;
    compare_int(
        "nb_no_activity_ms_q1",
        rust.nb_no_activity_ms_q1,
        c.nb_no_activity_ms_q1,
    )
}

fn compare_celt_state(rust: &CeltEncoder, c: &CEncoderInternals) -> Result<(), Divergence> {
    let channels = rust.channels;
    let channel_count = saturate(channels);
    // SAFETY: `in_mem` points to `overlap` samples for each channel of the encoder.
    let c_in_mem = unsafe { slice(c.in_mem, channel_count * c.overlap) };
    // SAFETY: `prefilter_mem` points to `max_period` samples for each channel of the encoder.
    let c_prefilter_mem = unsafe { slice(c.prefilter_mem, channel_count * c.max_period) };
    // SAFETY: `old_band_e` points to `bands` values for each channel of the encoder.
    let c_old_band_e = unsafe { slice(c.old_band_e, channel_count * c.bands) };
    // SAFETY: `energy_error` points to `bands` values for each channel of the encoder.
    let c_energy_error = unsafe { slice(c.energy_error, channel_count * c.bands) };

    compare_floats("preemph_mem_e", &rust.preemph_mem_e, &c.preemph_mem_e)?;
    compare_floats("overlap_max", &[rust.overlap_max], &[c.overlap_max])?;
    compare_int(
        "prefilter_period",
        rust.prefilter_period,
        c.prefilter_period,
    )?;
    compare_floats(
        "prefilter_gain",
        &[rust.prefilter_gain],
        &[c.prefilter_gain],
    )?;
    compare_int(
        "prefilter_tapset",
        rust.prefilter_tapset as i32,
        c.prefilter_tapset,
    )?;
    // opurs keeps room for a frame after the samples of each channel.
    let prefilter_mem = rust
        .prefilter_mem
        .chunks(rust.prefilter_mem.len() / channels);
    let c_prefilter_mem = c_prefilter_mem.chunks(c_prefilter_mem.len() / channels);
    for (rust, c) in prefilter_mem.zip(c_prefilter_mem) {
        compare_floats("prefilter_mem", &rust[..c.len()], c)?;
    }
    compare_floats("in_mem", &rust.in_mem[..c_in_mem.len()], c_in_mem)?;
    compare_int(
        "consec_transient",
        rust.consec_transient,
        c.consec_transient,
    )?;
    compare_floats("spec_avg", &[rust.spec_avg], &[c.spec_avg])?;
    compare_floats("stereo_saving", &[rust.stereo_saving], &[c.stereo_saving])?;
    compare_int("tonal_average", rust.tonal_average, c.tonal_average)?;
    compare_int("hf_average", rust.hf_average, c.hf_average)?;
    compare_int(
        "spread_decision",
        rust.spread_decision as i32,
        c.spread_decision,
    )?;
    compare_int(
        "tapset_decision",
        rust.tapset_decision as i32,
        c.tapset_decision,
    )?;
    compare_floats("delayed_intra", &[rust.delayed_intra], &[c.delayed_intra])?;
    compare_int("intensity", rust.intensity, c.intensity)?;
    compare_int(
        "last_coded_bands",
        rust.last_coded_bands,
        c.last_coded_bands,
    )?;
    compare_int("vbr_reservoir", rust.vbr_reservoir, c.vbr_reservoir)?;
    compare_int("vbr_drift", rust.vbr_drift, c.vbr_drift)?;
    compare_int("vbr_offset", rust.vbr_offset, c.vbr_offset)?;
    compare_int("vbr_count", rust.vbr_count, c.vbr_count)?;
    let bands = c_old_band_e.len();
    compare_floats("energy_error", &rust.energy_error[..bands], c_energy_error)?;
    compare_floats("old_band_e", &rust.old_band_e[..bands], c_old_band_e)?;
    #[cfg(feature = "qext")]
    {
        let bands = rust.qext_old_band_e.len() / 2 * channels;
        // SAFETY: with QEXT, the encoder ends with NB_QEXT_BANDS values for each channel, and
        // `qext_old_band_e` has room for two channels.
        let c = unsafe { slice(c.qext_old_band_e, saturate(bands)) };
        compare_floats("qext_old_band_e", &rust.qext_old_band_e[..bands], c)?;
    }
    compare_bits("rng", iter::once(rust.rng), iter::once(c.rng))
}

/// Returns the `len` values at `data`, or an empty slice if `len` is 0.
///
/// # Safety
///
/// `data` has to point to `len` floats that nothing changes during `'a`, unless `len` is 0.
unsafe fn slice<'a>(data: *const f32, len: i32) -> &'a [f32] {
    match usize::try_from(len) {
        Ok(0) | Err(_) => &[],
        // SAFETY: the caller guarantees `len` floats at `data` that nothing changes.
        Ok(len) => unsafe { slice::from_raw_parts(data, len) },
    }
}

/// Compares the state of both encoders, which SILK and the tonality analysis are not part of.
///
/// # Safety
///
/// `encoder` has to be initialized, and nothing may change it during the call.
pub(super) unsafe fn compare(
    rust: &Encoder,
    encoder: NonNull<c::OpusEncoder>,
) -> Result<(), Divergence> {
    // SAFETY: the function takes no arguments.
    let c_size = unsafe { opurs_encoder_internals_size() };
    assert_eq!(size_of::<CEncoderInternals>(), c_size);
    let mut c = MaybeUninit::<CEncoderInternals>::zeroed();
    // SAFETY: the caller guarantees an initialized encoder, and `c` has the size and layout of C's
    // struct.
    unsafe { opurs_read_encoder_internals(encoder.as_ptr(), c.as_mut_ptr()) };
    // SAFETY: the struct holds only pointers, integers and floats, for which zeros are valid, and C
    // writes values of the same types.
    let c = unsafe { c.assume_init() };

    compare_opus_state(&opus_state(rust), &c)?;
    if rust.application() == Application::RestrictedSilk {
        // C has no CELT encoder for this application.
        return Ok(());
    }
    compare_celt_state(celt_encoder(rust), &c)
}

/// Compares the state of the surround analysis of both encoders.
///
/// # Safety
///
/// `encoder` has to be initialized, and nothing may change it during the call.
pub(super) unsafe fn compare_surround(
    rust: &multistream::Encoder,
    encoder: NonNull<c::OpusMSEncoder>,
) -> Result<(), Divergence> {
    let (window_mem, preemph_mem) = surround_state(rust);
    let (mut c_window_mem, mut c_preemph_mem) = (ptr::null(), ptr::null());
    // SAFETY: the caller guarantees an initialized encoder, and C writes one pointer through each
    // of the other arguments, which point to local variables.
    let len = unsafe {
        opurs_surround_state(
            encoder.as_ptr(),
            &raw mut c_window_mem,
            &raw mut c_preemph_mem,
        )
    };
    let channels = if len == 0 {
        0
    } else {
        saturate(preemph_mem.len())
    };
    // SAFETY: C returned the length of the array `c_window_mem` points to.
    let c_window_mem = unsafe { slice(c_window_mem, len) };
    // SAFETY: with surround masking, C has a value for each channel, and opurs has as many
    // channels as C.
    let c_preemph_mem = unsafe { slice(c_preemph_mem, channels) };
    compare_floats("window_mem", window_mem, c_window_mem)?;
    compare_floats("preemph_mem", preemph_mem, c_preemph_mem)
}
