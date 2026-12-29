//! Pitch analysis.
// Upstream C: `silk/float/pitch_analysis_core_FLP.c`
// Upstream C: `silk/float/find_pitch_lags_FLP.c`
// Upstream C: `silk/float/sort_FLP.c`

use crate::{
    arch::Arch,
    celt::pitch::pitch_xcorr,
    silk::{
        float::{
            encoder_state::{EncoderFrameParams, EncoderState},
            lpc::{bwexpander, k2a, lpc_analysis_filter, schur},
            math::{
                autocorrelation, float2short_array, inner_product, log2, short2float_array,
                vector_energy,
            },
            noise_shaping::{Slope, apply_sine_window},
        },
        indices::SignalType,
        pitch_lags::{
            CB_LAGS_STAGE2, CB_LAGS_STAGE2_10_MS, CB_LAGS_STAGE3, CB_LAGS_STAGE3_10_MS,
            LAG_RANGE_STAGE3, LAG_RANGE_STAGE3_10_MS, NB_CBK_SEARCHS_STAGE3, PE_FLATCONTOUR_BIAS,
            PE_LTP_MEM_LENGTH_MS, PE_MAX_LAG_MS, PE_MAX_NB_SUBFR, PE_MIN_LAG_MS, PE_NB_CBKS_STAGE2,
            PE_NB_CBKS_STAGE2_10MS, PE_NB_CBKS_STAGE2_EXT, PE_NB_CBKS_STAGE3_10MS,
            PE_NB_CBKS_STAGE3_MAX, PE_NB_STAGE3_LAGS, PE_PREVLAG_BIAS, PE_SHORTLAG_BIAS,
            PE_SUBFR_LENGTH_MS, PitchComplexity,
        },
        resampler::{resampler_down2, resampler_down2_3},
        tuning_parameters::{FIND_PITCH_BANDWIDTH_EXPANSION, FIND_PITCH_WHITE_NOISE_FRACTION},
    },
};

/// Lag index and pitch contour index of a voiced frame, for the entropy coder.
#[derive(Copy, Clone, Debug, Default)]
struct PitchIndices {
    lag: i16,
    contour: i8,
}

/// Performs the core pitch analysis of a frame, and returns `None` if it is unvoiced.
///
/// `frame` holds 20 ms of history and `nb_subfr` subframes of 5 ms. The search
/// runs at 4 kHz, at 8 kHz and at a higher `fs_khz`. `pitch_out` receives a
/// pitch lag for each subframe.
///
/// `ltp_corr` is the normalized correlation of the previous frame, and receives
/// the new one. `prev_lag` is the last lag of the previous frame, or 0 if it
/// was unvoiced. `search_thres1` is the first stage threshold for lag
/// candidates, relative to the best correlation. `search_thres2` is the final
/// threshold for the normalized correlation, averaged over the subframes. Both
/// lie between 0 and 1.
// Upstream C: silk/float/pitch_analysis_core_FLP.c:silk_pitch_analysis_core_FLP
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn pitch_analysis_core(
    frame: &[f32],
    pitch_out: &mut [usize],
    ltp_corr: &mut f32,
    mut prev_lag: usize,
    search_thres1: f32,
    search_thres2: f32,
    fs_khz: usize,
    complexity: PitchComplexity,
    nb_subfr: usize,
    arch: Arch,
) -> Option<PitchIndices> {
    let mut _i: usize;
    let mut k: usize;
    let mut d: usize;
    let mut j: usize;
    let mut frame_8khz: [f32; 320] = [0.; 320];
    let mut frame_4khz: [f32; 160] = [0.; 160];
    let mut frame_8_fix: [i16; 320] = [0; 320];
    let mut frame_4_fix: [i16; 160] = [0; 160];
    let mut filt_state: [i32; 6] = [0; 6];

    let contour_bias: f32;
    let mut c: [[f32; 149]; 4] = [[0.; 149]; 4];
    let mut xcorr: [f32; 65] = [0.; 65];
    let mut cc: [f32; 11] = [0.; 11];
    let mut cross_corr: f64;
    let mut normalizer: f64;
    let mut energy: f64;
    let mut energy_tmp: f64;
    let mut d_srch: [usize; 24] = [0; 24];
    let mut d_comp: [i16; 149] = [0; 149];
    let mut length_d_srch: usize;
    let mut length_d_comp: usize;

    let mut ccmax: f32;
    let mut ccmax_b: f32;
    let mut ccmax_new_b: f32;
    let mut ccmax_new: f32;
    let mut cbimax: usize;
    let mut cbimax_new: usize;
    let mut found_lag: Option<usize>;
    let start_lag: usize;
    let end_lag: usize;
    let mut lag_new: usize;
    let mut cbk_size: usize;
    let mut lag_log2: f32;

    let mut delta_lag_log2_sqr: f32;
    let mut lag_counter: usize;

    let mut nb_cbk_search: usize;
    let lag_cb: &[i8];
    debug_assert!(fs_khz == 8 || fs_khz == 12 || fs_khz == 16);
    let frame_length = (PE_LTP_MEM_LENGTH_MS + nb_subfr * PE_SUBFR_LENGTH_MS) * fs_khz;
    let frame_length_4khz = (PE_LTP_MEM_LENGTH_MS + nb_subfr * PE_SUBFR_LENGTH_MS) * 4;
    let frame_length_8khz = (PE_LTP_MEM_LENGTH_MS + nb_subfr * PE_SUBFR_LENGTH_MS) * 8;
    let sf_length = PE_SUBFR_LENGTH_MS * fs_khz;
    let sf_length_4khz = PE_SUBFR_LENGTH_MS * 4;
    let sf_length_8khz = PE_SUBFR_LENGTH_MS * 8;
    let min_lag = PE_MIN_LAG_MS * fs_khz;
    let min_lag_4khz = PE_MIN_LAG_MS * 4;
    let min_lag_8khz = PE_MIN_LAG_MS * 8;
    let max_lag = PE_MAX_LAG_MS * fs_khz - 1;
    let max_lag_4khz = PE_MAX_LAG_MS * 4;
    let max_lag_8khz = PE_MAX_LAG_MS * 8 - 1;
    if fs_khz == 16 {
        let mut frame_16_fix: [i16; 640] = [0; 640];
        float2short_array(&mut frame_16_fix[..frame_length], &frame[..frame_length]);
        let [filt_state @ .., _, _, _, _] = &mut filt_state;
        filt_state.fill(0);
        resampler_down2(
            filt_state,
            &mut frame_8_fix[..frame_length_8khz],
            &frame_16_fix[..frame_length],
        );
        short2float_array(
            &mut frame_8khz[..frame_length_8khz],
            &frame_8_fix[..frame_length_8khz],
        );
    } else if fs_khz == 12 {
        let mut frame_12_fix: [i16; 480] = [0; 480];
        float2short_array(&mut frame_12_fix[..frame_length], &frame[..frame_length]);
        filt_state.fill(0);
        resampler_down2_3(
            &mut filt_state,
            &mut frame_8_fix[..frame_length_8khz],
            &frame_12_fix[..frame_length],
        );
        short2float_array(
            &mut frame_8khz[..frame_length_8khz],
            &frame_8_fix[..frame_length_8khz],
        );
    } else {
        debug_assert!(fs_khz == 8);
        float2short_array(
            &mut frame_8_fix[..frame_length_8khz],
            &frame[..frame_length_8khz],
        );
    }
    {
        let [filt_state @ .., _, _, _, _] = &mut filt_state;
        filt_state.fill(0);
        resampler_down2(
            filt_state,
            &mut frame_4_fix[..frame_length_4khz],
            &frame_8_fix[..frame_length_8khz],
        );
    }
    // Low-pass filter
    let frame_4_fix = &frame_4_fix[..frame_length_4khz];
    frame_4khz[0] = f32::from(frame_4_fix[0]);
    for (out, pair) in frame_4khz[1..].iter_mut().zip(frame_4_fix.windows(2)) {
        *out = f32::from(pair[0].saturating_add(pair[1]));
    }
    // c is already zero-initialized above
    // target_off tracks position in frame_4khz
    let mut target_off: usize = sf_length_4khz << 2;
    k = 0;
    while k < nb_subfr >> 1 {
        debug_assert!(target_off + sf_length_8khz <= frame_length_4khz);
        let basis_off = target_off - min_lag_4khz;
        debug_assert!(basis_off + sf_length_8khz <= frame_length_4khz);
        {
            let xcorr_len = max_lag_4khz - min_lag_4khz + 1;
            pitch_xcorr(
                &frame_4khz[target_off..target_off + sf_length_8khz],
                &frame_4khz[target_off - max_lag_4khz
                    ..target_off - max_lag_4khz + sf_length_8khz + xcorr_len],
                &mut xcorr[..xcorr_len],
                sf_length_8khz,
                arch,
            );
        }
        cross_corr = f64::from(xcorr[max_lag_4khz - min_lag_4khz]);
        normalizer = vector_energy(&frame_4khz[target_off..target_off + sf_length_8khz])
            + vector_energy(&frame_4khz[basis_off..basis_off + sf_length_8khz])
            + f64::from(sf_length_8khz as f32 * 4000.0f32);
        c[0][min_lag_4khz] += (2_f64 * cross_corr / normalizer) as f32;
        // basis_off_d starts at basis_off and decrements
        let mut basis_off_d = basis_off;
        d = min_lag_4khz + 1;
        while d <= max_lag_4khz {
            basis_off_d -= 1;
            cross_corr = f64::from(xcorr[max_lag_4khz - d]);
            normalizer += f64::from(frame_4khz[basis_off_d]) * f64::from(frame_4khz[basis_off_d])
                - f64::from(frame_4khz[basis_off_d + sf_length_8khz])
                    * f64::from(frame_4khz[basis_off_d + sf_length_8khz]);
            c[0][d] += (2_f64 * cross_corr / normalizer) as f32;
            d += 1;
        }
        target_off += sf_length_8khz;
        k += 1;
    }
    _i = max_lag_4khz;
    while _i >= min_lag_4khz {
        c[0_usize][_i] -= c[0_usize][_i] * _i as f32 / 4096.0f32;
        _i -= 1;
    }
    length_d_srch = 4 + 2 * complexity as usize;
    debug_assert!(3 * length_d_srch <= 24);
    insertion_sort_decreasing(
        &mut c[0][min_lag_4khz..],
        &mut d_srch,
        max_lag_4khz - min_lag_4khz + 1,
        length_d_srch,
    );
    let cmax: f32 = c[0][min_lag_4khz];
    if cmax < 0.2f32 {
        pitch_out[..nb_subfr].fill(0);
        *ltp_corr = 0.0f32;
        return None;
    }
    let threshold: f32 = search_thres1 * cmax;
    _i = 0;
    while _i < length_d_srch {
        if c[0_usize][min_lag_4khz + _i] > threshold {
            d_srch[_i] = (d_srch[_i] + min_lag_4khz) << 1;
            _i += 1;
        } else {
            length_d_srch = _i;
            break;
        }
    }
    debug_assert!(length_d_srch > 0);
    _i = min_lag_8khz - 5;
    while _i < max_lag_8khz + 5 {
        d_comp[_i] = 0;
        _i += 1;
    }
    _i = 0;
    while _i < length_d_srch {
        d_comp[d_srch[_i]] = 1;
        _i += 1;
    }
    _i = max_lag_8khz + 3;
    while _i >= min_lag_8khz {
        d_comp[_i] = (i32::from(d_comp[_i])
            + (i32::from(d_comp[_i - 1]) + i32::from(d_comp[_i - 2]))) as i16;
        _i -= 1;
    }
    length_d_srch = 0;
    _i = min_lag_8khz;
    while _i < max_lag_8khz + 1 {
        if i32::from(d_comp[_i + 1]) > 0 {
            d_srch[length_d_srch] = _i;
            length_d_srch += 1;
        }
        _i += 1;
    }
    _i = max_lag_8khz + 3;
    while _i >= min_lag_8khz {
        d_comp[_i] = (i32::from(d_comp[_i])
            + (i32::from(d_comp[_i - 1]) + i32::from(d_comp[_i - 2]) + i32::from(d_comp[_i - 3])))
            as i16;
        _i -= 1;
    }
    length_d_comp = 0;
    _i = min_lag_8khz;
    while _i < max_lag_8khz + 4 {
        if i32::from(d_comp[_i]) > 0 {
            d_comp[length_d_comp] = (_i - 2) as i16;
            length_d_comp += 1;
        }
        _i += 1;
    }
    c = [[0.; 149]; 4];
    // For stage 2, use frame_8khz (or frame directly if 8kHz)
    let frame_8: &[f32] = if fs_khz == 8 { frame } else { &frame_8khz };
    target_off = PE_LTP_MEM_LENGTH_MS * 8;
    k = 0;
    while k < nb_subfr {
        energy_tmp = vector_energy(&frame_8[target_off..target_off + sf_length_8khz]) + 1.0f64;
        j = 0;
        while j < length_d_comp {
            d = d_comp[j] as usize;
            let basis_off = target_off - d;
            cross_corr = inner_product(
                &frame_8[basis_off..basis_off + sf_length_8khz],
                &frame_8[target_off..target_off + sf_length_8khz],
                arch,
            );
            if cross_corr > f64::from(0.0f32) {
                energy = vector_energy(&frame_8[basis_off..basis_off + sf_length_8khz]);
                c[k][d] = (2_f64 * cross_corr / (energy + energy_tmp)) as f32;
            } else {
                c[k][d] = 0.0f32;
            }
            j += 1;
        }
        target_off += sf_length_8khz;
        k += 1;
    }
    ccmax = 0.0f32;
    ccmax_b = -1000.0f32;
    cbimax = 0;
    found_lag = None;
    let prev_lag_log2: f32 = if prev_lag > 0 {
        if fs_khz == 12 {
            prev_lag = (prev_lag << 1) / 3;
        } else if fs_khz == 16 {
            prev_lag >>= 1;
        }
        log2(f64::from(prev_lag as f32))
    } else {
        0 as f32
    };
    if nb_subfr == PE_MAX_NB_SUBFR {
        cbk_size = PE_NB_CBKS_STAGE2_EXT;
        lag_cb = &CB_LAGS_STAGE2;
        // At 8 kHz this is the last stage, so the search covers the whole codebook.
        if fs_khz == 8 && complexity != PitchComplexity::Min {
            nb_cbk_search = PE_NB_CBKS_STAGE2_EXT;
        } else {
            nb_cbk_search = PE_NB_CBKS_STAGE2;
        }
    } else {
        cbk_size = PE_NB_CBKS_STAGE2_10MS;
        lag_cb = &CB_LAGS_STAGE2_10_MS;
        nb_cbk_search = PE_NB_CBKS_STAGE2_10MS;
    }
    k = 0;
    while k < length_d_srch {
        d = d_srch[k];
        j = 0;
        while j < nb_cbk_search {
            cc[j] = 0.0f32;
            _i = 0;
            while _i < nb_subfr {
                cc[j] += c[_i][d.wrapping_add_signed(isize::from(lag_cb[_i * cbk_size + j]))];
                _i += 1;
            }
            j += 1;
        }
        ccmax_new = -1000.0f32;
        cbimax_new = 0;
        _i = 0;
        while _i < nb_cbk_search {
            if cc[_i] > ccmax_new {
                ccmax_new = cc[_i];
                cbimax_new = _i;
            }
            _i += 1;
        }
        lag_log2 = log2(f64::from(d as f32));
        ccmax_new_b = ccmax_new - PE_SHORTLAG_BIAS * nb_subfr as f32 * lag_log2;
        if prev_lag > 0 {
            delta_lag_log2_sqr = lag_log2 - prev_lag_log2;
            delta_lag_log2_sqr *= delta_lag_log2_sqr;
            ccmax_new_b -= PE_PREVLAG_BIAS * nb_subfr as f32 * (*ltp_corr) * delta_lag_log2_sqr
                / (delta_lag_log2_sqr + 0.5f32);
        }
        if ccmax_new_b > ccmax_b && ccmax_new > nb_subfr as f32 * search_thres2 {
            ccmax_b = ccmax_new_b;
            ccmax = ccmax_new;
            found_lag = Some(d);
            cbimax = cbimax_new;
        }
        k += 1;
    }
    let Some(mut lag) = found_lag else {
        pitch_out[..nb_subfr].fill(0);
        *ltp_corr = 0.0f32;
        return None;
    };
    *ltp_corr = ccmax / nb_subfr as f32;
    let indices = if fs_khz > 8 {
        if fs_khz == 12 {
            lag = ((lag * 3) >> 1) + ((lag * 3) & 1);
        } else {
            lag <<= 1;
        }
        lag = if min_lag > max_lag {
            if lag > min_lag {
                min_lag
            } else if lag < max_lag {
                max_lag
            } else {
                lag
            }
        } else if lag > max_lag {
            max_lag
        } else if lag < min_lag {
            min_lag
        } else {
            lag
        };
        start_lag = (lag - 2).max(min_lag);
        end_lag = (lag + 2).min(max_lag);
        lag_new = lag;
        cbimax = 0;
        ccmax = -1000.0f32;
        let mut energies_st3 = [[[0.0; 5]; 34]; 4];
        let mut cross_corr_st3 = [[[0.0; 5]; 34]; 4];
        calc_corr_st3(
            &mut cross_corr_st3,
            frame,
            start_lag,
            sf_length,
            nb_subfr,
            complexity,
            arch,
        );
        calc_energy_st3(
            &mut energies_st3,
            frame,
            start_lag,
            sf_length,
            nb_subfr,
            complexity,
        );
        lag_counter = 0;
        contour_bias = PE_FLATCONTOUR_BIAS / lag as f32;
        let lag_cb: &[i8];
        if nb_subfr == PE_MAX_NB_SUBFR {
            nb_cbk_search = NB_CBK_SEARCHS_STAGE3[complexity as usize] as usize;
            cbk_size = PE_NB_CBKS_STAGE3_MAX;
            lag_cb = &CB_LAGS_STAGE3;
        } else {
            nb_cbk_search = PE_NB_CBKS_STAGE3_10MS;
            cbk_size = PE_NB_CBKS_STAGE3_10MS;
            lag_cb = &CB_LAGS_STAGE3_10_MS;
        }
        let target_st3 = PE_LTP_MEM_LENGTH_MS * fs_khz;
        energy_tmp =
            vector_energy(&frame[target_st3..target_st3 + (nb_subfr * sf_length)]) + 1.0f64;
        d = start_lag;
        while d <= end_lag {
            j = 0;
            while j < nb_cbk_search {
                cross_corr = 0.0f64;
                energy = energy_tmp;
                k = 0;
                while k < nb_subfr {
                    cross_corr += f64::from(cross_corr_st3[k][j][lag_counter]);
                    energy += f64::from(energies_st3[k][j][lag_counter]);
                    k += 1;
                }
                if cross_corr > 0.0f64 {
                    ccmax_new = (2_f64 * cross_corr / energy) as f32;
                    ccmax_new *= 1.0f32 - contour_bias * j as f32;
                } else {
                    ccmax_new = 0.0f32;
                }
                if ccmax_new > ccmax
                    && d.wrapping_add_signed(isize::from(CB_LAGS_STAGE3[j])) <= max_lag
                {
                    ccmax = ccmax_new;
                    lag_new = d;
                    cbimax = j;
                }
                j += 1;
            }
            lag_counter += 1;
            d += 1;
        }
        k = 0;
        while k < nb_subfr {
            pitch_out[k] = lag_new.wrapping_add_signed(isize::from(lag_cb[k * cbk_size + cbimax]));
            pitch_out[k] = if min_lag > 18 * fs_khz {
                if pitch_out[k] > min_lag {
                    min_lag
                } else if pitch_out[k] < 18 * fs_khz {
                    18 * fs_khz
                } else {
                    pitch_out[k]
                }
            } else if pitch_out[k] > 18 * fs_khz {
                18 * fs_khz
            } else if pitch_out[k] < min_lag {
                min_lag
            } else {
                pitch_out[k]
            };
            k += 1;
        }
        PitchIndices {
            lag: (lag_new - min_lag) as i16,
            contour: cbimax as i8,
        }
    } else {
        k = 0;
        while k < nb_subfr {
            pitch_out[k] = lag.wrapping_add_signed(isize::from(lag_cb[k * cbk_size + cbimax]));
            pitch_out[k] = if min_lag_8khz > 18 * 8 {
                if pitch_out[k] > min_lag_8khz {
                    min_lag_8khz
                } else if pitch_out[k] < 18 * 8 {
                    18 * 8
                } else {
                    pitch_out[k]
                }
            } else if pitch_out[k] > 18 * 8 {
                18 * 8
            } else if pitch_out[k] < min_lag_8khz {
                min_lag_8khz
            } else {
                pitch_out[k]
            };
            k += 1;
        }
        PitchIndices {
            lag: (lag - min_lag_8khz) as i16,
            contour: cbimax as i8,
        }
    };
    debug_assert!(indices.lag >= 0);
    Some(indices)
}

/// Calculates the correlations used in stage 3 search.
///
/// They are indexed by the subframe, the codebook entry and the lag relative to
/// `start_lag`. The entries share lags within [`LAG_RANGE_STAGE3`], so each
/// correlation is computed once and copied.
// Upstream C: silk/float/pitch_analysis_core_FLP.c:silk_P_Ana_calc_corr_st3
fn calc_corr_st3(
    cross_corr_st3: &mut [[[f32; 5]; 34]; 4],
    frame: &[f32],
    start_lag: usize,
    sf_length: usize,
    nb_subfr: usize,
    complexity: PitchComplexity,
    _arch: Arch,
) {
    let mut _i: usize;
    let mut j: usize;
    let mut k: usize;
    let mut lag_counter: usize;
    let mut lag_low: i32;
    let mut lag_high: i32;
    let nb_cbk_search: usize;
    let mut delta: isize;
    let mut idx: usize;
    let cbk_size: usize;
    let mut scratch_mem: [f32; 22] = [0.; 22];
    let mut xcorr: [f32; 22] = [0.; 22];
    let lag_range: &[[i8; 2]];
    let lag_cb: &[i8];
    if nb_subfr == PE_MAX_NB_SUBFR {
        lag_range = &LAG_RANGE_STAGE3[complexity as usize];
        lag_cb = &CB_LAGS_STAGE3;
        nb_cbk_search = NB_CBK_SEARCHS_STAGE3[complexity as usize] as usize;
        cbk_size = PE_NB_CBKS_STAGE3_MAX;
    } else {
        debug_assert!(nb_subfr == 4 >> 1);
        lag_range = &LAG_RANGE_STAGE3_10_MS;
        lag_cb = &CB_LAGS_STAGE3_10_MS;
        nb_cbk_search = PE_NB_CBKS_STAGE3_10MS;
        cbk_size = PE_NB_CBKS_STAGE3_10MS;
    }
    let mut target_off: usize = sf_length << 2;
    k = 0;
    while k < nb_subfr {
        lag_counter = 0;
        lag_low = i32::from(lag_range[k][0]);
        lag_high = i32::from(lag_range[k][1]);
        {
            let xcorr_len = (lag_high - lag_low + 1) as usize;
            let basis_start = target_off - start_lag - lag_high as usize;
            pitch_xcorr(
                &frame[target_off..target_off + sf_length],
                &frame[basis_start..basis_start + sf_length + xcorr_len],
                &mut xcorr[..xcorr_len],
                sf_length,
                _arch,
            );
        }
        let lags = (lag_high - lag_low + 1) as usize;
        while lag_counter < lags {
            scratch_mem[lag_counter] = xcorr[lags - 1 - lag_counter];
            lag_counter += 1;
        }
        delta = isize::from(lag_range[k][0]);
        _i = 0;
        while _i < nb_cbk_search {
            idx = (isize::from(lag_cb[k * cbk_size + _i]) - delta) as usize;
            j = 0;
            while j < PE_NB_STAGE3_LAGS {
                cross_corr_st3[k][_i][j] = scratch_mem[idx + j];
                j += 1;
            }
            _i += 1;
        }
        target_off += sf_length;
        k += 1;
    }
}

/// Calculates the energies used in stage 3 search, in the layout of [`calc_corr_st3`].
///
/// The energies are calculated recursively, from one lag to the next.
// Upstream C: silk/float/pitch_analysis_core_FLP.c:silk_P_Ana_calc_energy_st3
fn calc_energy_st3(
    energies_st3: &mut [[[f32; 5]; 34]; 4],
    frame: &[f32],
    start_lag: usize,
    sf_length: usize,
    nb_subfr: usize,
    complexity: PitchComplexity,
) {
    let mut energy: f64;
    let mut k: usize;
    let mut _i: usize;
    let mut j: usize;
    let mut lag_counter: usize;
    let nb_cbk_search: usize;
    let mut delta: isize;
    let mut idx: usize;
    let cbk_size: usize;
    let mut lag_diff: usize;
    let mut scratch_mem: [f32; 22] = [0.; 22];
    let lag_range: &[[i8; 2]];
    let lag_cb: &[i8];
    if nb_subfr == PE_MAX_NB_SUBFR {
        lag_range = &LAG_RANGE_STAGE3[complexity as usize];
        lag_cb = &CB_LAGS_STAGE3;
        nb_cbk_search = NB_CBK_SEARCHS_STAGE3[complexity as usize] as usize;
        cbk_size = PE_NB_CBKS_STAGE3_MAX;
    } else {
        debug_assert!(nb_subfr == 4 >> 1);
        lag_range = &LAG_RANGE_STAGE3_10_MS;
        lag_cb = &CB_LAGS_STAGE3_10_MS;
        nb_cbk_search = PE_NB_CBKS_STAGE3_10MS;
        cbk_size = PE_NB_CBKS_STAGE3_10MS;
    }
    let mut target_off: usize = sf_length << 2;
    k = 0;
    while k < nb_subfr {
        lag_counter = 0;
        let basis_off = target_off - start_lag.wrapping_add_signed(isize::from(lag_range[k][0]));
        energy = vector_energy(&frame[basis_off..basis_off + sf_length]) + 1e-3f64;
        scratch_mem[lag_counter] = energy as f32;
        lag_counter += 1;
        lag_diff = (i32::from(lag_range[k][1]) - i32::from(lag_range[k][0]) + 1) as usize;
        _i = 1;
        while _i < lag_diff {
            // basis_ptr.offset(sf_length - _i) => frame[basis_off + sf_length - _i]
            // basis_ptr.offset(-_i) => frame[basis_off - _i]
            energy -= f64::from(frame[basis_off + (sf_length - _i)])
                * f64::from(frame[basis_off + (sf_length - _i)]);
            energy += f64::from(frame[basis_off - _i]) * f64::from(frame[basis_off - _i]);
            scratch_mem[lag_counter] = energy as f32;
            lag_counter += 1;
            _i += 1;
        }
        delta = isize::from(lag_range[k][0]);
        _i = 0;
        while _i < nb_cbk_search {
            idx = (isize::from(lag_cb[k * cbk_size + _i]) - delta) as usize;
            j = 0;
            while j < PE_NB_STAGE3_LAGS {
                energies_st3[k][_i][j] = scratch_mem[idx + j];
                j += 1;
            }
            _i += 1;
        }
        target_off += sf_length;
        k += 1;
    }
}

impl EncoderState {
    // Upstream C: silk/float/find_pitch_lags_FLP.c:silk_find_pitch_lags_FLP
    pub fn find_pitch_lags(
        &mut self,
        ps_enc_ctrl: &mut EncoderFrameParams,
        res: &mut [f32],
        x: &[f32],
        arch: Arch,
    ) {
        let mut thrhld: f32;

        let mut auto_corr: [f32; 17] = [0.; 17];
        let mut a: [f32; 16] = [0.; 16];
        let mut refl_coef: [f32; 16] = [0.; 16];
        let mut wsig: [f32; 384] = [0.; 384];
        let buf_len = self.common.la_pitch + self.common.frame_length + self.common.ltp_mem_length;
        debug_assert!(buf_len >= self.common.pitch_lpc_win_length);
        // x starts at offset 0, covers ltp_mem_length + frame_length + la_pitch = buf_len
        let x_buf = x;
        let la = self.common.la_pitch;
        let win_len = self.common.pitch_lpc_win_length;
        let x_buf_off = buf_len - win_len;
        // Apply first half sine window
        apply_sine_window(
            &mut wsig[..la],
            &x_buf[x_buf_off..x_buf_off + la],
            Slope::Rising,
            la,
        );
        // Copy flat middle section
        let flat_len = win_len - (la << 1);
        wsig[la..la + flat_len].copy_from_slice(&x_buf[x_buf_off + la..x_buf_off + la + flat_len]);
        // Apply second half sine window
        let shift = la + flat_len;
        apply_sine_window(
            &mut wsig[shift..shift + la],
            &x_buf[x_buf_off + shift..x_buf_off + shift + la],
            Slope::Falling,
            la,
        );
        autocorrelation(
            &mut auto_corr[..=self.common.pitch_estimation_lpc_order],
            &wsig[..self.common.pitch_lpc_win_length],
            arch,
        );
        auto_corr[0_usize] += auto_corr[0_usize] * FIND_PITCH_WHITE_NOISE_FRACTION + 1_f32;
        let res_nrg: f32 = schur(
            &mut refl_coef,
            &auto_corr,
            self.common.pitch_estimation_lpc_order,
        );
        ps_enc_ctrl.pred_gain =
            auto_corr[0_usize] / (if res_nrg > 1.0f32 { res_nrg } else { 1.0f32 });
        k2a(&mut a, &refl_coef, self.common.pitch_estimation_lpc_order);
        bwexpander(
            &mut a,
            self.common.pitch_estimation_lpc_order,
            FIND_PITCH_BANDWIDTH_EXPANSION,
        );
        lpc_analysis_filter(
            &mut res[..buf_len],
            &a,
            x_buf,
            buf_len,
            self.common.pitch_estimation_lpc_order,
        );
        if self.common.indices.signal_type != SignalType::NoVoiceActivity
            && !self.common.first_frame_after_reset
        {
            thrhld = 0.6f32;
            thrhld -= 0.004f32 * self.common.pitch_estimation_lpc_order as f32;
            thrhld -= 0.1f32 * self.common.speech_activity_q8 as f32 * (1.0f32 / 256.0f32);
            thrhld -=
                0.15f32 * f32::from(u8::from(self.common.prev_signal_type == SignalType::Voiced));
            thrhld -= 0.1f32 * self.common.input_tilt_q15 as f32 * (1.0f32 / 32768.0f32);
            let indices = pitch_analysis_core(
                res,
                &mut ps_enc_ctrl.pitch_l,
                &mut self.ltp_corr,
                self.common.prev_lag,
                self.common.pitch_estimation_threshold_q16 as f32 / 65536.0f32,
                thrhld,
                self.common.fs_khz,
                self.common.pitch_estimation_complexity,
                self.common.nb_subfr,
                arch,
            );
            self.common.indices.signal_type = if indices.is_some() {
                SignalType::Voiced
            } else {
                SignalType::Unvoiced
            };
            let indices = indices.unwrap_or_default();
            self.common.indices.lag_index = indices.lag;
            self.common.indices.contour_index = indices.contour;
        } else {
            ps_enc_ctrl.pitch_l.fill(0);
            self.common.indices.lag_index = 0;
            self.common.indices.contour_index = 0;
            self.ltp_corr = 0 as f32;
        };
    }
}

/// Sorts the `k` largest of `l` values to the front of `a`, and writes their positions to `idx`.
///
/// This is an insertion sort, fast for already almost sorted arrays. Values
/// displaced from the front are lost.
// Upstream C: silk/float/sort_FLP.c:silk_insertion_sort_decreasing_FLP
fn insertion_sort_decreasing(a: &mut [f32], idx: &mut [usize], l: usize, k: usize) {
    let mut value: f32;
    let mut _i: usize;
    let mut j: usize;
    debug_assert!(k > 0);
    debug_assert!(l > 0);
    debug_assert!(l >= k);
    _i = 0;
    while _i < k {
        idx[_i] = _i;
        _i += 1;
    }
    _i = 1;
    while _i < k {
        value = a[_i];
        j = _i;
        while j > 0 && value > a[j - 1] {
            a[j] = a[j - 1];
            idx[j] = idx[j - 1];
            j -= 1;
        }
        a[j] = value;
        idx[j] = _i;
        _i += 1;
    }
    _i = k;
    while _i < l {
        value = a[_i];
        if value > a[k - 1] {
            j = k - 1;
            while j > 0 && value > a[j - 1] {
                a[j] = a[j - 1];
                idx[j] = idx[j - 1];
                j -= 1;
            }
            a[j] = value;
            idx[j] = _i;
        }
        _i += 1;
    }
}
