//! Parts of CELT that depend on the arithmetic.
// Upstream C: `celt/arch.h`

use core::{
    fmt::Debug,
    ops::{Add, AddAssign, Neg, Range, Sub, SubAssign},
};

use bytemuck::Pod;

use crate::{
    arch::Arch,
    arithmetic::Float,
    celt::{
        allocation::Allocation,
        band_quantizer::{self, StereoCoding},
        bands::{self, Spread},
        comb_filter::{self, CombTaps, TapSpacing},
        decoder::{self, OutputMode},
        encoder::MAX_BANDS,
        energy_quantizer::{self, EnergyPrediction},
        lpc,
        mode::{BandRange, CustomMode},
        pitch, plc,
        range_coder::{Direction, RangeCoder},
        vq,
    },
    enums::PhaseInversion,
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
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors C functions, and Clippy 1.101 ignores this on a function with a `cfg` in its arguments"
)]
pub(crate) trait Celt: Copy + Debug + Send + Sync + 'static {
    /// A gain, a coefficient, or a sample of less precision.
    // Upstream C: celt/arch.h:opus_val16
    type Val16: Number;
    /// A sample of a signal or of a spectrum, an energy, or a log energy.
    // Upstream C: celt/arch.h:opus_val32
    type Val32: Number;

    /// A gain of 1.
    // Upstream C: celt/arch.h:Q15ONE
    const Q15ONE: Self::Val16;
    /// A gain of 1 with more precision.
    // Upstream C: celt/arch.h:Q31ONE
    const Q31ONE: Self::Val32;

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
    /// Returns the product with an integer.
    fn multiple(n: i32, x: Self::Val32) -> Self::Val32;
    /// Returns half of `x`.
    // Upstream C: celt/arch.h:HALF32
    fn halve(x: Self::Val32) -> Self::Val32;
    /// Returns a random coefficient of a spectrum for the state of the random number generator.
    fn noise(seed: u32) -> Self::Val32;
    /// Returns the postfilter gain for a level from 1 to 8.
    fn postfilter_gain(level: u32) -> Self::Val16;

    /// Returns the rising half of the window of `mode`.
    fn window(mode: &CustomMode) -> &'static [Self::Val16];
    /// Returns the coefficients of the pre-emphasis of `mode`.
    fn preemphasis(mode: &'static CustomMode) -> &'static [Self::Val16; 4];

    // Upstream C: celt/quant_bands.c:unquant_coarse_energy
    fn unquant_coarse_energy(
        range: &BandRange<'_>,
        old_ebands: &mut [Self::Val32],
        prediction: EnergyPrediction,
        dec: &mut RangeCoder<'_>,
    );
    // Upstream C: celt/quant_bands.c:unquant_fine_energy
    fn unquant_fine_energy(
        range: &BandRange<'_>,
        old_ebands: &mut [Self::Val32],
        prev_quant: Option<&[i32]>,
        extra_quant: &[i32],
        dec: &mut RangeCoder<'_>,
    );
    // Upstream C: celt/quant_bands.c:unquant_energy_finalise
    fn unquant_energy_finalise(
        range: &BandRange<'_>,
        old_ebands: &mut [Self::Val32],
        allocation: &Allocation,
        bits_left: i32,
        dec: &mut RangeCoder<'_>,
    );

    // Upstream C: celt/bands.c:quant_all_bands
    fn quant_all_bands<'a>(
        direction: Direction,
        m: &'a CustomMode,
        start: usize,
        end: usize,
        x: &mut [Self::Val32],
        y: Option<&mut [Self::Val32]>,
        collapse_masks: &mut [u8],
        band_e: &'a [Self::Val32],
        pulses: &mut [i32],
        blocks: usize,
        spread: Spread,
        stereo_coding: StereoCoding,
        intensity: usize,
        tf_res: &mut [i32],
        total_bits: i32,
        balance: i32,
        ec: &mut RangeCoder<'_>,
        lm: i32,
        coded_bands: usize,
        seed: &mut u32,
        complexity: u8,
        arch: Arch,
        phase_inversion: PhaseInversion,
        scratch: &mut [Self::Val32],
        #[cfg(feature = "qext")] ext_ec: &mut RangeCoder<'a>,
        #[cfg(feature = "qext")] extra_pulses: &[i32],
        #[cfg(feature = "qext")] ext_total_bits: i32,
        #[cfg(feature = "qext")] cap: Option<&[i32]>,
    );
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

    const Q15ONE: f32 = 1.0;
    const Q31ONE: f32 = 1.0;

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
    fn multiple(n: i32, x: f32) -> f32 {
        n as f32 * x
    }
    #[inline(always)]
    fn halve(x: f32) -> f32 {
        0.5 * x
    }
    #[inline(always)]
    fn noise(seed: u32) -> f32 {
        (seed as i32 >> 20) as f32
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
    fn unquant_coarse_energy(
        range: &BandRange<'_>,
        old_ebands: &mut [f32],
        prediction: EnergyPrediction,
        dec: &mut RangeCoder<'_>,
    ) {
        energy_quantizer::unquant_coarse_energy(range, old_ebands, prediction, dec);
    }
    #[inline(always)]
    fn unquant_fine_energy(
        range: &BandRange<'_>,
        old_ebands: &mut [f32],
        prev_quant: Option<&[i32]>,
        extra_quant: &[i32],
        dec: &mut RangeCoder<'_>,
    ) {
        energy_quantizer::unquant_fine_energy(range, old_ebands, prev_quant, extra_quant, dec);
    }
    #[inline(always)]
    fn unquant_energy_finalise(
        range: &BandRange<'_>,
        old_ebands: &mut [f32],
        allocation: &Allocation,
        bits_left: i32,
        dec: &mut RangeCoder<'_>,
    ) {
        energy_quantizer::unquant_energy_finalise(range, old_ebands, allocation, bits_left, dec);
    }

    #[inline(always)]
    fn quant_all_bands<'a>(
        direction: Direction,
        m: &'a CustomMode,
        start: usize,
        end: usize,
        x: &mut [f32],
        y: Option<&mut [f32]>,
        collapse_masks: &mut [u8],
        band_e: &'a [f32],
        pulses: &mut [i32],
        blocks: usize,
        spread: Spread,
        stereo_coding: StereoCoding,
        intensity: usize,
        tf_res: &mut [i32],
        total_bits: i32,
        balance: i32,
        ec: &mut RangeCoder<'_>,
        lm: i32,
        coded_bands: usize,
        seed: &mut u32,
        complexity: u8,
        arch: Arch,
        phase_inversion: PhaseInversion,
        scratch: &mut [f32],
        #[cfg(feature = "qext")] ext_ec: &mut RangeCoder<'a>,
        #[cfg(feature = "qext")] extra_pulses: &[i32],
        #[cfg(feature = "qext")] ext_total_bits: i32,
        #[cfg(feature = "qext")] cap: Option<&[i32]>,
    ) {
        band_quantizer::quant_all_bands(
            direction,
            m,
            start,
            end,
            x,
            y,
            collapse_masks,
            band_e,
            pulses,
            blocks,
            spread,
            stereo_coding,
            intensity,
            tf_res,
            total_bits,
            balance,
            ec,
            lm,
            coded_bands,
            seed,
            complexity,
            arch,
            phase_inversion,
            scratch,
            #[cfg(feature = "qext")]
            ext_ec,
            #[cfg(feature = "qext")]
            extra_pulses,
            #[cfg(feature = "qext")]
            ext_total_bits,
            #[cfg(feature = "qext")]
            cap,
        );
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
