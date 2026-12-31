//! FIR downsampling filter.
// Upstream C: `silk/resampler_private_down_FIR.c`

use core::{array, iter};

#[cfg(feature = "simd")]
use crate::silk::simd::down_fir_interpol;
use crate::{
    arch::Arch,
    silk::{
        fixed_point::{rshift_round, sat16},
        resampler::{
            RESAMPLER_MAX_BATCH_SIZE_IN, RESAMPLER_MAX_FIR_ORDER, ResamplerParams,
            decimate::ar2,
            tables::{
                RESAMPLER_DOWN_ORDER_FIR0, RESAMPLER_DOWN_ORDER_FIR1, RESAMPLER_DOWN_ORDER_FIR2,
            },
        },
    },
};

/// The most fractions a filter of the first order interpolates between.
pub(crate) const MAX_FIR_FRACS: usize = 3;

#[derive(Copy, Clone, derive_more::Debug, PartialEq)]
pub(crate) struct ResamplerDownFirParams {
    pub(crate) fir_order: usize,
    pub(crate) fir_fracs: i32,
    #[debug(skip)]
    pub(crate) coefs: &'static [i16],
}

#[derive(Copy, Clone, derive_more::Debug, PartialEq)]
pub(super) struct ResamplerDownFirState {
    #[debug(skip)]
    ar2_state: [i32; 2],
    #[debug(skip)]
    fir_state: [i32; RESAMPLER_MAX_FIR_ORDER],
}

impl ResamplerDownFirState {
    /// Resamples with a 2nd order AR filter followed by FIR interpolation.
    ///
    /// This overwrites `buf`.
    // Upstream C: silk/resampler_private_down_FIR.c:silk_resampler_private_down_FIR
    pub(super) fn resample(
        &mut self,
        resampler_params: &ResamplerParams,
        params: &ResamplerDownFirParams,
        buf: &mut DownFirBuffer,
        mut out: &mut [i16],
        mut in_0: &[i16],
        arch: Arch,
    ) {
        let mut n_samples_in: usize;

        buf[..params.fir_order].copy_from_slice(&self.fir_state[..params.fir_order]);

        let index_increment_q16 = resampler_params.inv_ratio_q16;
        loop {
            n_samples_in = in_0.len().min(resampler_params.batch_size);
            ar2(
                &mut self.ar2_state,
                &mut buf[params.fir_order..][..n_samples_in],
                &in_0[..n_samples_in],
                &params.coefs[..2],
            );
            let max_index_q16 = ((n_samples_in as u32) << 16) as i32;
            out = down_fir_interpol(out, buf, params, max_index_q16, index_increment_q16, arch);
            in_0 = &in_0[n_samples_in..];
            if in_0.is_empty() {
                break;
            }

            buf.copy_within(n_samples_in..n_samples_in + params.fir_order, 0);
        }
        self.fir_state[..params.fir_order]
            .copy_from_slice(&buf[n_samples_in..n_samples_in + params.fir_order]);
    }
}

// can't derive Default because of the array size
impl Default for ResamplerDownFirState {
    fn default() -> Self {
        Self {
            ar2_state: [0; 2],
            fir_state: [0; RESAMPLER_MAX_FIR_ORDER],
        }
    }
}

/// Computes an output from each window of `ORDER` samples, and returns the rest of `out`.
///
/// `filter` gets the window and the fractional part of its position in Q16.
// Only code inlined into an AVX2 function can inline its filter.
#[inline(always)]
pub(crate) fn downsample<'a, const ORDER: usize>(
    mut out: &'a mut [i16],
    buf: &[i32],
    max_index_q16: i32,
    index_increment_q16: i32,
    filter: impl Fn(&[i32], i32) -> i32,
) -> &'a mut [i16] {
    let mut index_q16 = 0;
    while index_q16 < max_index_q16 {
        // The integer part selects the first sample of the window.
        let window = &buf[(index_q16 >> 16) as usize..][..ORDER];
        let res_q6 = filter(window, index_q16 & 0xffff);

        /* Scale down, saturate and store in output array */
        out[0] = sat16(rshift_round(res_q6, 6)) as i16;
        out = &mut out[1..];

        index_q16 += index_increment_q16;
    }
    out
}

/// Downsamples with a symmetric filter of twice `HALF_ORDER` taps.
#[inline]
fn downsample_symmetric<'a, const ORDER: usize, const HALF_ORDER: usize>(
    out: &'a mut [i16],
    buf: &[i32],
    fir_coefs: &[i16],
    max_index_q16: i32,
    index_increment_q16: i32,
) -> &'a mut [i16] {
    // The products are 64 bits wide.
    let coefs: [i64; HALF_ORDER] = array::from_fn(|tap| i64::from(fir_coefs[tap]));
    downsample::<ORDER>(out, buf, max_index_q16, index_increment_q16, |window, _| {
        let (first, last) = window.split_at(HALF_ORDER);
        iter::zip(first, last.iter().rev())
            .zip(&coefs)
            .map(|((&first, &last), &coef)| ((i64::from(first + last) * coef) >> 16) as i32)
            .sum()
    })
}

/// Calls [`down_fir_interpol_scalar`], in a build without SIMD.
// Upstream C: silk/resampler_private_down_FIR.c:silk_resampler_private_down_FIR_INTERPOL
#[cfg(not(feature = "simd"))]
#[inline]
fn down_fir_interpol<'a>(
    out: &'a mut [i16],
    buf: &[i32],
    params: &ResamplerDownFirParams,
    max_index_q16: i32,
    index_increment_q16: i32,
    _arch: Arch,
) -> &'a mut [i16] {
    down_fir_interpol_scalar(out, buf, params, max_index_q16, index_increment_q16)
}

/// Downsamples a batch with the FIR filter of `params`, and returns the rest of `out`.
// Upstream C: silk/resampler_private_down_FIR.c:silk_resampler_private_down_FIR_INTERPOL
#[inline]
pub(crate) fn down_fir_interpol_scalar<'a>(
    out: &'a mut [i16],
    buf: &[i32],
    params: &ResamplerDownFirParams,
    max_index_q16: i32,
    index_increment_q16: i32,
) -> &'a mut [i16] {
    let fir_coefs = &params.coefs[2..];
    let fir_fracs = params.fir_fracs;
    match params.fir_order {
        RESAMPLER_DOWN_ORDER_FIR0 => {
            // Each fraction has both halves of its filter in one row. The second half is the first
            // half of the opposite fraction, reversed.
            const HALF_ORDER: usize = RESAMPLER_DOWN_ORDER_FIR0 / 2;
            let mut filters = [[0i64; RESAMPLER_DOWN_ORDER_FIR0]; MAX_FIR_FRACS];
            let filters = &mut filters[..fir_fracs as usize];
            for (fraction, coefs) in fir_coefs[..filters.len() * HALF_ORDER]
                .chunks_exact(HALF_ORDER)
                .enumerate()
            {
                for (tap, &coef) in coefs.iter().enumerate() {
                    filters[fraction][tap] = i64::from(coef);
                    filters[filters.len() - 1 - fraction][RESAMPLER_DOWN_ORDER_FIR0 - 1 - tap] =
                        i64::from(coef);
                }
            }
            downsample::<RESAMPLER_DOWN_ORDER_FIR0>(
                out,
                buf,
                max_index_q16,
                index_increment_q16,
                |window, fraction_q16| {
                    /* Fractional part gives interpolation coefficients */
                    let interpol_ind = (i64::from(fraction_q16) * i64::from(fir_fracs)) >> 16;
                    iter::zip(window, &filters[interpol_ind as usize])
                        .map(|(&sample, &coef)| ((i64::from(sample) * coef) >> 16) as i32)
                        .sum()
                },
            )
        }
        RESAMPLER_DOWN_ORDER_FIR1 => downsample_symmetric::<
            RESAMPLER_DOWN_ORDER_FIR1,
            { RESAMPLER_DOWN_ORDER_FIR1 / 2 },
        >(
            out, buf, fir_coefs, max_index_q16, index_increment_q16
        ),
        RESAMPLER_DOWN_ORDER_FIR2 => downsample_symmetric::<
            RESAMPLER_DOWN_ORDER_FIR2,
            { RESAMPLER_DOWN_ORDER_FIR2 / 2 },
        >(
            out, buf, fir_coefs, max_index_q16, index_increment_q16
        ),
        _ => {
            debug_assert!(false, "libopus: assert(0) called");
            out
        }
    }
}

/// The filter's history followed by a batch of input samples after the AR filter, in Q8.
pub(super) type DownFirBuffer = [i32; RESAMPLER_MAX_BATCH_SIZE_IN + RESAMPLER_MAX_FIR_ORDER];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arch::select_arch,
        silk::resampler::{ResamplerMode, ResamplerState, ResamplerUser},
    };

    #[test]
    fn extreme_samples_have_exact_products() {
        let mut seed = 1u32;
        let mut next = |limit: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) % limit
        };
        for (fs_in, fs_out) in [
            (16000, 12000),
            (24000, 16000),
            (24000, 12000),
            (48000, 16000),
            (48000, 12000),
            (48000, 8000),
        ] {
            let mut state = ResamplerState::default();
            state.init(fs_in, fs_out, ResamplerUser::Encoder).unwrap();
            let ResamplerMode::DownFir(params, _) = &state.mode else {
                panic!("{fs_in} to {fs_out} Hz has no filter");
            };
            // The symmetric filters add two samples before the product.
            let shift = u32::from(params.fir_order != RESAMPLER_DOWN_ORDER_FIR0);
            let extremes = [i32::MIN >> shift, i32::MAX >> shift];
            for _ in 0..50 {
                // A result fits into 16 bits only if few samples are extreme.
                let buf: DownFirBuffer = array::from_fn(|_| match next(30) {
                    k @ 0..2 => extremes[k as usize],
                    _ => next(1 << 12) as i32 - (1 << 11),
                });
                let max_index_q16 = (state.params.batch_size as i32) << 16;
                // Without AVX2, both runs are the same function.
                let run = |arch| {
                    let mut out = [0; RESAMPLER_MAX_BATCH_SIZE_IN];
                    let increment = state.params.inv_ratio_q16;
                    down_fir_interpol(&mut out, &buf, params, max_index_q16, increment, arch);
                    out
                };
                assert_eq!(
                    run(select_arch()),
                    run(Arch::Scalar),
                    "{fs_in} to {fs_out} Hz"
                );
            }
        }
    }
}
