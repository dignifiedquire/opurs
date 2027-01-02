//! Parts of CELT that depend on the arithmetic.
// Upstream C: `celt/arch.h`

use core::{
    fmt::Debug,
    ops::{Add, AddAssign, Neg, Range, Sub, SubAssign},
};

use bytemuck::Pod;

#[cfg(feature = "qext")]
use crate::celt::{band_quantizer::BandCtx, range_coder::RangeCoder, vq::Resynthesis};
use crate::{
    arch::Arch,
    arithmetic::Float,
    celt::{
        band_quantizer::{self, SplitCtx},
        bands::{self, Spread},
        comb_filter::{self, CombTaps, TapSpacing},
        decoder::{self, OutputMode},
        encoder::MAX_BANDS,
        energy_quantizer::{self, EnergyPrediction},
        lpc,
        mode::{BandRange, CustomMode},
        pitch, plc, time_frequency,
        vq::{self, Rotation, Split},
    },
};
#[cfg(feature = "deep-plc")]
use crate::{celt::decoder::Decoder, dnn::plc::PlcState};

/// A number that CELT computes with.
pub(crate) trait Number:
    Pod
    + Debug
    + PartialOrd
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
{
}

impl Number for f32 {}

/// The numbers of an arithmetic, and the functions of CELT that differ between arithmetics.
///
/// The codec calls them through this trait, and has the rest of its code once.
pub(crate) trait Celt: Copy + Debug + Send + Sync + 'static {
    /// A gain, a coefficient, or a sample of less precision.
    // Upstream C: celt/arch.h:opus_val16
    type Val16: Number;
    /// A sample of a signal or of a spectrum, an energy, or a log energy.
    // Upstream C: celt/arch.h:opus_val32
    type Val32: Number;
    /// A sum of log energies.
    // Upstream C: celt/arch.h:opus_val64
    type Val64: Number;

    /// A gain of 1.
    // Upstream C: celt/arch.h:Q15ONE
    const Q15ONE: Self::Val16;
    /// A gain of 1 with more precision.
    // Upstream C: celt/arch.h:Q31ONE
    const Q31ONE: Self::Val32;
    /// A normalized coefficient of 1.
    // Upstream C: celt/arch.h:NORM_SCALING
    const NORM_ONE: Self::Val32;
    /// An amplitude below which a channel takes the coefficients of the other one.
    // Upstream C: celt/bands.c:MIN_STEREO_ENERGY
    const MIN_STEREO_ENERGY: Self::Val32;

    /// Converts a constant to a gain.
    // Upstream C: celt/arch.h:QCONST16
    fn q15(x: f32) -> Self::Val16;
    /// Converts a constant to a log energy.
    // Upstream C: celt/arch.h:GCONST
    fn glog(x: f32) -> Self::Val32;
    /// Converts a sample of a signal to less precision.
    // Upstream C: celt/arch.h:SROUND16
    fn round_signal(x: Self::Val32) -> Self::Val16;
    /// Converts the samples of `x` to less precision, as [`round_signal`](Self::round_signal) does.
    fn round_signals(out: &mut [Self::Val16], x: &[Self::Val32]);
    /// Limits a sample of a signal to the range that later sums need.
    // Upstream C: celt/arch.h:SATURATE
    fn saturate_signal(x: Self::Val32) -> Self::Val32;
    /// Returns the product with a gain.
    // Upstream C: celt/arch.h:MULT16_32_Q15
    fn scale(gain: Self::Val16, x: Self::Val32) -> Self::Val32;
    /// Returns the product of two gains, or of two normalized coefficients.
    // Upstream C: celt/arch.h:MULT32_32_Q31
    fn multiply(a: Self::Val32, b: Self::Val32) -> Self::Val32;
    /// Returns the product with an integer.
    fn multiple(n: i32, x: Self::Val32) -> Self::Val32;
    /// Returns half of `x`.
    // Upstream C: celt/arch.h:HALF32
    fn halve(x: Self::Val32) -> Self::Val32;
    /// Returns the postfilter gain for a level from 1 to 8.
    fn postfilter_gain(level: u32) -> Self::Val16;

    /// Returns the rising half of the window of `mode`.
    fn window(mode: &CustomMode) -> &'static [Self::Val16];
    /// Returns the coefficients of the pre-emphasis of `mode`.
    fn preemphasis(mode: &'static CustomMode) -> &'static [Self::Val16; 4];

    /// Returns the factor for the energy of the last frame, and that for the step of the band below.
    // Upstream C: celt/quant_bands.c:unquant_coarse_energy
    fn prediction_coefs(lm: i32, prediction: EnergyPrediction) -> (Self::Val16, Self::Val16);
    /// Adds the coarse step `qi` to the prediction of an energy.
    ///
    /// `old_e` goes from the energy of the last frame to the new one. `prev` is the prediction from
    /// the bands below.
    // Upstream C: celt/quant_bands.c:unquant_coarse_energy
    fn add_energy_step(
        old_e: &mut Self::Val32,
        prev: &mut Self::Val64,
        coefs: (Self::Val16, Self::Val16),
        qi: i32,
    );
    /// Returns the offset that the fine step `q2` with `bits` bits adds to an energy.
    ///
    /// `prev` is the number of bits of earlier fine steps.
    // Upstream C: celt/quant_bands.c:unquant_fine_energy
    fn fine_energy(q2: i32, bits: i32, prev: i32) -> Self::Val32;
    /// Returns the offset that the last bit `q2` adds to an energy with `fine_quant` fine bits.
    // Upstream C: celt/quant_bands.c:unquant_energy_finalise
    fn last_energy(q2: i32, fine_quant: i32) -> Self::Val32;

    // Upstream C: celt/vq.c:op_pvq_search_c
    fn pvq_search(
        x: &mut [Self::Val32],
        iy: &mut [i32],
        k: i32,
        arch: Arch,
        scratch: &mut [Self::Val32],
    ) -> Self::Val32;
    /// Converts the energy of a vector of pulses.
    // Upstream C: celt/cwrs.c:decode_pulses
    fn pulse_energy(energy: i32) -> Self::Val32;
    // Upstream C: celt/vq.c:normalise_residual
    fn normalise_residual(iy: &[i32], x: &mut [Self::Val32], ryy: Self::Val32, gain: Self::Val32);
    // Upstream C: celt/vq.c:exp_rotation
    fn exp_rotation(
        x: &mut [Self::Val32],
        rotation: Rotation,
        stride: usize,
        k: i32,
        spread: Spread,
    );
    // Upstream C: celt/vq.c:stereo_itheta
    fn stereo_itheta(x: &[Self::Val32], y: &[Self::Val32], split: Split, arch: Arch) -> i32;
    // Upstream C: celt/bands.c:haar1
    fn haar1(x: &mut [Self::Val32], stride: usize);
    /// Returns the gains of both vectors of a split.
    fn split_gains(split: &SplitCtx) -> (Self::Val32, Self::Val32);
    /// Fills `x` with noise, and returns the new state of the noise generator.
    // Upstream C: celt/bands.c:quant_partition
    fn fill_noise(x: &mut [Self::Val32], seed: u32) -> u32;
    /// Copies `lowband` with a bit of noise, and returns the new state of the noise generator.
    // Upstream C: celt/bands.c:quant_partition
    fn fold(x: &mut [Self::Val32], lowband: &[Self::Val32], seed: u32) -> u32;
    /// Returns the value to fold from of a band with the single sample `x`.
    // Upstream C: celt/bands.c:quant_band_n1
    fn folding_sample(x: Self::Val32) -> Self::Val32;
    /// Copies a band for folding, scaled from a norm of 1 to an RMS of 1.
    // Upstream C: celt/bands.c:quant_band
    fn scale_folding(out: &mut [Self::Val32], x: &[Self::Val32]);
    /// Replaces the folding values of the first channel by the mean of both channels.
    // Upstream C: celt/bands.c:quant_all_bands
    fn average_norms(norm: &mut [Self::Val32], norm2: &[Self::Val32]);
    // Upstream C: celt/bands.c:intensity_stereo
    fn intensity_stereo(
        m: &CustomMode,
        x: &mut [Self::Val32],
        y: &[Self::Val32],
        band_e: &[Self::Val32],
        i: usize,
    );
    // Upstream C: celt/bands.c:stereo_split
    fn stereo_split(x: &mut [Self::Val32], y: &mut [Self::Val32]);
    // Upstream C: celt/bands.c:stereo_merge
    fn stereo_merge(x: &mut [Self::Val32], y: &mut [Self::Val32], mid: Self::Val32, arch: Arch);
    /// Replaces mid and side by left and right, in a band with two samples.
    // Upstream C: celt/bands.c:quant_band_stereo
    fn merge_pair(
        x: &mut [Self::Val32],
        y: &mut [Self::Val32],
        mid: Self::Val32,
        side: Self::Val32,
    );
    // Upstream C: celt/bands.c:compute_channel_weights
    fn compute_channel_weights(ex: Self::Val32, ey: Self::Val32, w: &mut [Self::Val16]);
    /// Returns the inner product of `x` and `y`, multiplied by `w`.
    // Upstream C: celt/bands.c:quant_all_bands
    fn weighted_product(
        w: Self::Val16,
        x: &[Self::Val32],
        y: &[Self::Val32],
        arch: Arch,
    ) -> Self::Val32;
    /// Codes `k` pulses in the main stream and their refinement in the quality extension.
    // Upstream C: celt/vq.c:alg_quant
    #[cfg(feature = "qext")]
    fn quant_refined(
        x: &mut [Self::Val32],
        iy: &mut [i32],
        k: i32,
        b: usize,
        enc: &mut RangeCoder<'_>,
        gain: Self::Val32,
        resynth: Resynthesis,
        ext_enc: &mut RangeCoder<'_>,
        extra_bits: i32,
    ) -> u32;
    /// Decodes the refinement of the `k` pulses in `iy`, and normalizes the result to `x`.
    // Upstream C: celt/vq.c:alg_unquant
    #[cfg(feature = "qext")]
    fn unquant_refined(
        x: &mut [Self::Val32],
        iy: &mut [i32],
        k: i32,
        gain: Self::Val32,
        ext_dec: &mut RangeCoder<'_>,
        extra_bits: i32,
    );
    // Upstream C: celt/vq.c:cubic_quant
    #[cfg(feature = "qext")]
    fn cubic_quant(
        x: &mut [Self::Val32],
        res: i32,
        b: usize,
        enc: &mut RangeCoder<'_>,
        gain: Self::Val32,
        resynth: Resynthesis,
    ) -> u32;
    // Upstream C: celt/vq.c:cubic_unquant
    #[cfg(feature = "qext")]
    fn cubic_unquant(
        x: &mut [Self::Val32],
        res: i32,
        b: usize,
        dec: &mut RangeCoder<'_>,
        gain: Self::Val32,
    ) -> u32;
    // Upstream C: celt/bands.c:cubic_quant_partition
    #[cfg(feature = "qext")]
    fn cubic_quant_partition(
        ctx: &mut BandCtx<'_, '_, Self>,
        x: &mut [Self::Val32],
        b: i32,
        blocks: usize,
        ec: &mut RangeCoder<'_>,
        lm: i32,
        gain: Self::Val32,
    ) -> u32;

    // Upstream C: celt/bands.c:anti_collapse
    fn anti_collapse(
        range: &BandRange<'_>,
        x: &mut [Self::Val32],
        collapse_masks: &[u8],
        log_e: &[Self::Val32],
        prev1log_e: &[Self::Val32],
        prev2log_e: &[Self::Val32],
        pulses: &[i32; MAX_BANDS],
        seed: u32,
        arch: Arch,
    );
    // Upstream C: celt/bands.c:denormalise_bands
    fn denormalise_bands(
        m: &CustomMode,
        freq: &mut [Self::Val32],
        band_log_e: &[Self::Val32],
        bands: Range<usize>,
        blocks: usize,
        downsample: usize,
    );
    // Upstream C: celt/vq.c:renormalise_vector
    fn renormalise_vector(x: &mut [Self::Val32], gain: Self::Val32, arch: Arch);
    /// Transforms one block of `mode`, and adds the first half of its overlap to `out`.
    // Upstream C: celt/mdct.c:clt_mdct_backward_c
    fn inverse_mdct(
        mode: &CustomMode,
        input: &[Self::Val32],
        out: &mut [Self::Val32],
        shift: usize,
        stride: usize,
        arch: Arch,
    );

    // Upstream C: celt/celt.c:comb_filter
    fn comb_filter(
        y: &mut [Self::Val32],
        x: &[Self::Val32],
        x_start: usize,
        old: CombTaps<Self::Val16>,
        new: CombTaps<Self::Val16>,
        window: &[Self::Val16],
        arch: Arch,
        spacing: TapSpacing,
    );
    // Upstream C: celt/celt.c:comb_filter
    fn comb_filter_inplace(
        buf: &mut [Self::Val32],
        start: usize,
        old: CombTaps<Self::Val16>,
        new: CombTaps<Self::Val16>,
        window: &[Self::Val16],
        arch: Arch,
        spacing: TapSpacing,
    );

    // Upstream C: celt/pitch.c:pitch_downsample
    fn pitch_downsample(
        x: &[&[Self::Val32]],
        x_lp: &mut [Self::Val16],
        len: usize,
        factor: usize,
        scratch: &mut [Self::Val32],
        arch: Arch,
    );
    // Upstream C: celt/pitch.c:pitch_search
    fn pitch_search(
        x_lp: &[Self::Val16],
        y: &[Self::Val16],
        len: usize,
        max_pitch: usize,
        scratch: &mut [Self::Val32],
        arch: Arch,
    ) -> usize;
    // Upstream C: celt/celt_lpc.c:celt_fir_c
    fn fir<const ORDER: usize>(
        x: &[Self::Val16],
        num: &[Self::Val16],
        y: &mut [Self::Val16],
        arch: Arch,
    );
    // Upstream C: celt/celt_lpc.c:celt_iir
    fn iir<const ORDER: usize>(
        buf: &mut [Self::Val32],
        n: usize,
        den: &[Self::Val16],
        mem: &mut [Self::Val16],
        scratch: &mut [Self::Val16],
        arch: Arch,
    );

    /// Computes the coefficients of the concealment from the last decoded audio.
    // Upstream C: celt/celt_decoder.c:celt_decode_lost
    fn plc_lpc(
        lpc: &mut [Self::Val16],
        sig: &[Self::Val16],
        window: &[Self::Val16],
        qext_scale: usize,
        scratch: &mut [Self::Val16],
        arch: Arch,
    );
    /// Returns how many periods at the end of `exc` have an energy similar to that of the last one.
    ///
    /// `decay` receives the gain from the second last period to the last one.
    // Upstream C: celt/celt_decoder.c:celt_decode_lost
    fn similar_periods(
        exc: &[Self::Val16],
        period: usize,
        decay: Option<&mut Self::Val16>,
    ) -> usize;
    /// Fills `out` with copies of the excitation that fade by `decay`, and returns the energy of
    /// `sig` with the same fade.
    ///
    /// The second number is the shift of the energy to the right, and 0 in floating point.
    // Upstream C: celt/celt_decoder.c:celt_decode_lost
    fn repeat_excitation(
        out: &mut [Self::Val32],
        exc: &[Self::Val16],
        sig: &[Self::Val16],
        fade: Self::Val16,
        decay: Self::Val16,
    ) -> (Self::Val32, i32);
    /// Attenuates the output of the synthesis filter if it has more energy than `expected`, a result
    /// of [`repeat_excitation`](Self::repeat_excitation).
    ///
    /// Before that, it limits the samples to the range of a signal if the arithmetic needs it. Fixed
    /// point does, because the filter does not limit its output.
    // Upstream C: celt/celt_decoder.c:celt_decode_lost
    fn limit_energy(out: &mut [Self::Val32], expected: (Self::Val32, i32), window: &[Self::Val16]);
    /// Folds the extrapolation in `etmp`, and overlaps it with the folded audio in `old_overlap`.
    ///
    /// `old_overlap` has half the length of the other slices. A damaged packet can give it samples
    /// that overflow the sums in fixed point, and these wrap as in C.
    // Upstream C: celt/celt_decoder.c:celt_decode_lost
    fn blend_overlap(
        out: &mut [Self::Val32],
        old_overlap: &[Self::Val32],
        etmp: &[Self::Val32],
        window: &[Self::Val16],
    );
    /// Feeds the last decoded audio to the neural PLC.
    // Upstream C: celt/celt_decoder.c:update_plc_state
    #[cfg(feature = "deep-plc")]
    fn update_plc_state(
        lpcnet: &mut PlcState,
        decode_mem: &[Self::Val32],
        chan_stride: usize,
        plc_preemphasis_mem: &mut f32,
        channels: usize,
    );
    /// Replaces the last `n` samples and the overlap by the output of the neural PLC.
    // Upstream C: celt/celt_decoder.c:celt_decode_lost
    #[cfg(feature = "deep-plc")]
    fn conceal_neural(decoder: &mut Decoder<Self>, n: usize, lpcnet: &mut PlcState);
}

/// A sample of the output of the decoder.
// Upstream C: celt/arch.h:opus_res
pub(crate) trait Sample<A: Celt>: Copy {
    // Upstream C: celt/celt_decoder.c:deemphasis
    fn deemphasis(
        decode_mem: &[A::Val32],
        chan_stride: usize,
        pcm: &mut [Self],
        channels: usize,
        downsample: usize,
        coef: &[A::Val16],
        mem: &mut [A::Val32; 2],
        output_mode: OutputMode,
        scratch: &mut [A::Val32],
        arch: Arch,
    );
}

#[allow(
    clippy::use_self,
    reason = "only the output has the type of the sample"
)]
impl Sample<Float> for f32 {
    #[inline(always)]
    fn deemphasis(
        decode_mem: &[f32],
        chan_stride: usize,
        pcm: &mut [f32],
        channels: usize,
        downsample: usize,
        coef: &[f32],
        mem: &mut [f32; 2],
        output_mode: OutputMode,
        scratch: &mut [f32],
        arch: Arch,
    ) {
        decoder::deemphasis(
            decode_mem,
            chan_stride,
            pcm,
            channels,
            downsample,
            coef,
            mem,
            output_mode,
            scratch,
            arch,
        );
    }
}

impl Celt for Float {
    type Val16 = f32;
    type Val32 = f32;
    type Val64 = f32;

    const Q15ONE: f32 = 1.0;
    const Q31ONE: f32 = 1.0;
    const NORM_ONE: f32 = 1.0;
    const MIN_STEREO_ENERGY: f32 = 1e-10;

    #[inline(always)]
    fn q15(x: f32) -> f32 {
        x
    }
    #[inline(always)]
    fn glog(x: f32) -> f32 {
        x
    }
    #[inline(always)]
    fn round_signal(x: f32) -> f32 {
        x
    }
    #[inline(always)]
    fn round_signals(out: &mut [f32], x: &[f32]) {
        out.copy_from_slice(x);
    }
    #[inline(always)]
    fn saturate_signal(x: f32) -> f32 {
        x
    }
    #[inline(always)]
    fn scale(gain: f32, x: f32) -> f32 {
        gain * x
    }
    #[inline(always)]
    fn multiply(a: f32, b: f32) -> f32 {
        a * b
    }
    #[inline(always)]
    fn multiple(n: i32, x: f32) -> f32 {
        n as f32 * x
    }
    #[inline(always)]
    fn halve(x: f32) -> f32 {
        0.5 * x
    }
    #[inline(always)]
    fn postfilter_gain(level: u32) -> f32 {
        0.09375 * level as f32
    }

    #[inline(always)]
    fn window(mode: &CustomMode) -> &'static [f32] {
        mode.window
    }
    #[inline(always)]
    fn preemphasis(mode: &'static CustomMode) -> &'static [f32; 4] {
        &mode.preemph
    }

    #[inline(always)]
    fn prediction_coefs(lm: i32, prediction: EnergyPrediction) -> (f32, f32) {
        energy_quantizer::prediction_coefs(lm, prediction)
    }
    #[inline(always)]
    fn add_energy_step(old_e: &mut f32, prev: &mut f32, coefs: (f32, f32), qi: i32) {
        energy_quantizer::add_energy_step(old_e, prev, coefs, qi);
    }
    #[inline(always)]
    fn fine_energy(q2: i32, bits: i32, prev: i32) -> f32 {
        energy_quantizer::fine_energy(q2, bits, prev)
    }
    #[inline(always)]
    fn last_energy(q2: i32, fine_quant: i32) -> f32 {
        energy_quantizer::last_energy(q2, fine_quant)
    }

    #[inline(always)]
    fn pvq_search(x: &mut [f32], iy: &mut [i32], k: i32, arch: Arch, scratch: &mut [f32]) -> f32 {
        vq::pvq_search(x, iy, k, arch, scratch)
    }
    #[inline(always)]
    fn pulse_energy(energy: i32) -> f32 {
        energy as f32
    }
    #[inline(always)]
    fn normalise_residual(iy: &[i32], x: &mut [f32], ryy: f32, gain: f32) {
        vq::normalise_residual(iy, x, ryy, gain);
    }
    #[inline(always)]
    fn exp_rotation(x: &mut [f32], rotation: Rotation, stride: usize, k: i32, spread: Spread) {
        vq::exp_rotation(x, rotation, stride, k, spread);
    }
    #[inline(always)]
    fn stereo_itheta(x: &[f32], y: &[f32], split: Split, arch: Arch) -> i32 {
        vq::stereo_itheta(x, y, split, arch)
    }
    #[inline(always)]
    fn haar1(x: &mut [f32], stride: usize) {
        time_frequency::haar1(x, stride);
    }
    #[inline(always)]
    fn split_gains(split: &SplitCtx) -> (f32, f32) {
        band_quantizer::split_gains(split)
    }
    #[inline(always)]
    fn fill_noise(x: &mut [f32], seed: u32) -> u32 {
        band_quantizer::fill_noise(x, seed)
    }
    #[inline(always)]
    fn fold(x: &mut [f32], lowband: &[f32], seed: u32) -> u32 {
        band_quantizer::fold(x, lowband, seed)
    }
    #[inline(always)]
    fn folding_sample(x: f32) -> f32 {
        x
    }
    #[inline(always)]
    fn scale_folding(out: &mut [f32], x: &[f32]) {
        band_quantizer::scale_folding(out, x);
    }
    #[inline(always)]
    fn average_norms(norm: &mut [f32], norm2: &[f32]) {
        band_quantizer::average_norms(norm, norm2);
    }
    #[inline(always)]
    fn intensity_stereo(m: &CustomMode, x: &mut [f32], y: &[f32], band_e: &[f32], i: usize) {
        band_quantizer::intensity_stereo(m, x, y, band_e, i);
    }
    #[inline(always)]
    fn stereo_split(x: &mut [f32], y: &mut [f32]) {
        band_quantizer::stereo_split(x, y);
    }
    #[inline(always)]
    fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32, arch: Arch) {
        band_quantizer::stereo_merge(x, y, mid, arch);
    }
    #[inline(always)]
    fn merge_pair(x: &mut [f32], y: &mut [f32], mid: f32, side: f32) {
        band_quantizer::merge_pair(x, y, mid, side);
    }
    #[inline(always)]
    fn compute_channel_weights(ex: f32, ey: f32, w: &mut [f32]) {
        band_quantizer::compute_channel_weights(ex, ey, w);
    }
    #[inline(always)]
    fn weighted_product(w: f32, x: &[f32], y: &[f32], arch: Arch) -> f32 {
        band_quantizer::weighted_product(w, x, y, arch)
    }
    #[cfg(feature = "qext")]
    #[inline(always)]
    fn quant_refined(
        x: &mut [f32],
        iy: &mut [i32],
        k: i32,
        b: usize,
        enc: &mut RangeCoder<'_>,
        gain: f32,
        resynth: Resynthesis,
        ext_enc: &mut RangeCoder<'_>,
        extra_bits: i32,
    ) -> u32 {
        vq::quant_refined(x, iy, k, b, enc, gain, resynth, ext_enc, extra_bits)
    }
    #[cfg(feature = "qext")]
    #[inline(always)]
    fn unquant_refined(
        x: &mut [f32],
        iy: &mut [i32],
        k: i32,
        gain: f32,
        ext_dec: &mut RangeCoder<'_>,
        extra_bits: i32,
    ) {
        vq::unquant_refined(x, iy, k, gain, ext_dec, extra_bits);
    }
    #[cfg(feature = "qext")]
    #[inline(always)]
    fn cubic_quant(
        x: &mut [f32],
        res: i32,
        b: usize,
        enc: &mut RangeCoder<'_>,
        gain: f32,
        resynth: Resynthesis,
    ) -> u32 {
        vq::cubic_quant(x, res, b, enc, gain, resynth)
    }
    #[cfg(feature = "qext")]
    #[inline(always)]
    fn cubic_unquant(
        x: &mut [f32],
        res: i32,
        b: usize,
        dec: &mut RangeCoder<'_>,
        gain: f32,
    ) -> u32 {
        vq::cubic_unquant(x, res, b, dec, gain)
    }
    #[cfg(feature = "qext")]
    #[inline(always)]
    fn cubic_quant_partition(
        ctx: &mut BandCtx<'_, '_, Self>,
        x: &mut [f32],
        b: i32,
        blocks: usize,
        ec: &mut RangeCoder<'_>,
        lm: i32,
        gain: f32,
    ) -> u32 {
        ctx.cubic_quant_partition(x, b, blocks, ec, lm, gain)
    }
    #[inline(always)]
    fn anti_collapse(
        range: &BandRange<'_>,
        x: &mut [f32],
        collapse_masks: &[u8],
        log_e: &[f32],
        prev1log_e: &[f32],
        prev2log_e: &[f32],
        pulses: &[i32; MAX_BANDS],
        seed: u32,
        arch: Arch,
    ) {
        bands::anti_collapse(
            range,
            x,
            collapse_masks,
            log_e,
            prev1log_e,
            prev2log_e,
            pulses,
            seed,
            arch,
        );
    }
    #[inline(always)]
    fn denormalise_bands(
        m: &CustomMode,
        freq: &mut [f32],
        band_log_e: &[f32],
        bands: Range<usize>,
        blocks: usize,
        downsample: usize,
    ) {
        bands::denormalise_bands(m, freq, band_log_e, bands, blocks, downsample);
    }
    #[inline(always)]
    fn renormalise_vector(x: &mut [f32], gain: f32, arch: Arch) {
        vq::renormalise_vector(x, gain, arch);
    }
    #[inline(always)]
    fn inverse_mdct(
        mode: &CustomMode,
        input: &[f32],
        out: &mut [f32],
        shift: usize,
        stride: usize,
        arch: Arch,
    ) {
        mode.mdct
            .backward(input, out, mode.window, mode.overlap, shift, stride, arch);
    }

    #[inline(always)]
    fn comb_filter(
        y: &mut [f32],
        x: &[f32],
        x_start: usize,
        old: CombTaps,
        new: CombTaps,
        window: &[f32],
        arch: Arch,
        spacing: TapSpacing,
    ) {
        comb_filter::comb_filter(y, x, x_start, old, new, window, arch, spacing);
    }
    #[inline(always)]
    fn comb_filter_inplace(
        buf: &mut [f32],
        start: usize,
        old: CombTaps,
        new: CombTaps,
        window: &[f32],
        arch: Arch,
        spacing: TapSpacing,
    ) {
        comb_filter::comb_filter_inplace(buf, start, old, new, window, arch, spacing);
    }

    #[inline(always)]
    fn pitch_downsample(
        x: &[&[f32]],
        x_lp: &mut [f32],
        len: usize,
        factor: usize,
        _scratch: &mut [f32],
        arch: Arch,
    ) {
        pitch::pitch_downsample(x, x_lp, len, factor, arch);
    }
    #[inline(always)]
    fn pitch_search(
        x_lp: &[f32],
        y: &[f32],
        len: usize,
        max_pitch: usize,
        scratch: &mut [f32],
        arch: Arch,
    ) -> usize {
        pitch::pitch_search(x_lp, y, len, max_pitch, scratch, arch)
    }
    #[inline(always)]
    fn fir<const ORDER: usize>(x: &[f32], num: &[f32], y: &mut [f32], arch: Arch) {
        lpc::fir::<ORDER>(x, num, y, arch);
    }
    #[inline(always)]
    fn iir<const ORDER: usize>(
        buf: &mut [f32],
        n: usize,
        den: &[f32],
        mem: &mut [f32],
        scratch: &mut [f32],
        arch: Arch,
    ) {
        lpc::iir::<ORDER>(buf, n, den, mem, scratch, arch);
    }

    #[inline(always)]
    fn plc_lpc(
        lpc: &mut [f32],
        sig: &[f32],
        window: &[f32],
        qext_scale: usize,
        scratch: &mut [f32],
        arch: Arch,
    ) {
        plc::plc_lpc(lpc, sig, window, qext_scale, scratch, arch);
    }
    #[inline(always)]
    fn similar_periods(exc: &[f32], period: usize, decay: Option<&mut f32>) -> usize {
        plc::similar_periods(exc, period, decay)
    }
    #[inline(always)]
    fn repeat_excitation(
        out: &mut [f32],
        exc: &[f32],
        sig: &[f32],
        fade: f32,
        decay: f32,
    ) -> (f32, i32) {
        (plc::repeat_excitation(out, exc, sig, fade, decay), 0)
    }
    #[inline(always)]
    fn limit_energy(out: &mut [f32], (expected, _): (f32, i32), window: &[f32]) {
        plc::limit_energy(out, expected, window);
    }
    #[inline(always)]
    fn blend_overlap(out: &mut [f32], old_overlap: &[f32], etmp: &[f32], window: &[f32]) {
        plc::blend_overlap(out, old_overlap, etmp, window);
    }
    #[cfg(feature = "deep-plc")]
    #[inline(always)]
    fn update_plc_state(
        lpcnet: &mut PlcState,
        decode_mem: &[f32],
        chan_stride: usize,
        plc_preemphasis_mem: &mut f32,
        channels: usize,
    ) {
        plc::update_plc_state(
            lpcnet,
            decode_mem,
            chan_stride,
            plc_preemphasis_mem,
            channels,
        );
    }
    #[cfg(feature = "deep-plc")]
    #[inline(always)]
    fn conceal_neural(decoder: &mut Decoder, n: usize, lpcnet: &mut PlcState) {
        decoder.conceal_neural(n, lpcnet);
    }
}
