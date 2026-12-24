//! Time and frequency resolution of the bands.
//!
//! Upstream C: `celt/celt_encoder.c`
//! Upstream C: `celt/celt_decoder.c`
//! Upstream C: `celt/bands.c`
//! Upstream C: `celt/celt.c`

use std::{array, f32::consts::FRAC_1_SQRT_2};

use crate::celt::{
    band_quantizer::MAX_BAND, encoder::MAX_BANDS, mode::CustomMode, range_coder::RangeCoder,
};

/// Levels of time-frequency resolution [`tf_analysis`] compares at most.
const TF_LEVELS: usize = 5;

/// Upstream C: celt/bands.c:ordery_table
const ORDERY_TABLE: [usize; 30] = [
    1, 0, 3, 0, 2, 1, 7, 0, 4, 3, 6, 1, 5, 2, 15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
];

/// Upstream C: celt/celt.c:tf_select_table
const TF_SELECT_TABLE: [[i8; 8]; 4] = [
    [0, -1, 0, -1, 0, -1, 0, -1],
    [0, -1, 0, -2, 1, 0, 1, -1],
    [0, -2, 0, -3, 2, 0, 1, -1],
    [0, -2, 0, -3, 3, 0, 1, -1],
];

/// Returns the sum of the first `len` magnitudes of each signal, added in order.
// Every sum waits for its own previous value, so all of them together take as long as one.
#[must_use]
pub(crate) fn sum_magnitudes<const N: usize>(signals: [&[f32]; N], len: usize) -> [f32; N] {
    // `map` is not inlined in every build, and the loop then checks every index.
    let signals: [&[f32]; N] = array::from_fn(|k| &signals[k][..len]);
    let mut sums = [0.0f32; N];
    for i in 0..len {
        for k in 0..N {
            sums[k] += signals[k][i].abs();
        }
    }
    sums
}

/// Chooses the time-frequency resolution of each band. `scratch` holds at least
/// `TF_LEVELS * MAX_BAND` values.
///
/// Upstream C: celt/celt_encoder.c:tf_analysis
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn tf_analysis(
    m: &CustomMode,
    len: i32,
    is_transient: i32,
    tf_res: &mut [i32],
    lambda: i32,
    x: &[f32],
    n0: i32,
    lm: i32,
    tf_estimate: f32,
    tf_chan: i32,
    importance: &[i32],
    scratch: &mut [f32],
) -> i32 {
    let mut i: i32;
    let mut cost0: i32;
    let mut cost1: i32;
    let mut sel: i32;
    let mut selcost: [i32; 2] = [0; 2];
    let mut tf_select: i32;

    let bias: f32 = 0.04f32
        * (if -0.25f32 > 0.5f32 - tf_estimate {
            -0.25f32
        } else {
            0.5f32 - tf_estimate
        });
    let mut metric = [0i32; MAX_BANDS];
    let levels = &mut scratch.as_chunks_mut::<MAX_BAND>().0[..TF_LEVELS];
    let mut path0 = [0i32; MAX_BANDS];
    let mut path1 = [0i32; MAX_BANDS];
    i = 0;
    while i < len {
        let mut best_level: i32 = 0;
        let n_i32: i32 =
            (i32::from(m.ebands[(i + 1) as usize]) - i32::from(m.ebands[i as usize])) << lm;
        let narrow: i32 =
            i32::from(i32::from(m.ebands[(i + 1) as usize]) - i32::from(m.ebands[i as usize]) == 1);
        let x_offset = (tf_chan * n0 + (i32::from(m.ebands[i as usize]) << lm)) as usize;
        let n = n_i32 as usize;
        levels[0][..n].copy_from_slice(&x[x_offset..x_offset + n]);
        let halvings = (lm + i32::from(!(is_transient != 0 || narrow != 0))) as usize;
        for k in 0..halvings {
            let (done, next) = levels.split_at_mut(k + 1);
            next[0][..n].copy_from_slice(&done[k][..n]);
            haar1(&mut next[0][..n], 1 << k);
        }
        // Transients have no fourth halving, so its place holds the level below the first.
        let has_level_below = is_transient != 0 && narrow == 0;
        if has_level_below {
            let (first, rest) = levels.split_at_mut(1);
            rest[TF_LEVELS - 2][..n].copy_from_slice(&first[0][..n]);
            haar1(&mut rest[TF_LEVELS - 2][..n], 1 << lm);
        }
        let sums: [f32; TF_LEVELS] = sum_magnitudes(array::from_fn(|k| &levels[k][..]), n);
        let l1 = |sum: f32, blocks: i32| sum + blocks as f32 * bias * sum;
        let mut best_l1 = l1(sums[0], if is_transient != 0 { lm } else { 0 });
        if has_level_below {
            let l1 = l1(sums[TF_LEVELS - 1], lm + 1);
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = -1;
            }
        }
        for (k, &sum) in (0..).zip(&sums[1..=halvings]) {
            let l1 = l1(sum, if is_transient != 0 { lm - k - 1 } else { k + 1 });
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = k + 1;
            }
        }
        if is_transient != 0 {
            metric[i as usize] = 2 * best_level;
        } else {
            metric[i as usize] = -(2) * best_level;
        }
        if narrow != 0 && (metric[i as usize] == 0 || metric[i as usize] == -(2) * lm) {
            metric[i as usize] -= 1;
        }
        i += 1;
    }
    tf_select = 0;
    sel = 0;
    while sel < 2 {
        cost0 = importance[0]
            * (metric[0]
                - 2 * i32::from(
                    TF_SELECT_TABLE[lm as usize][(4 * is_transient + 2 * sel) as usize],
                ))
            .abs();
        cost1 = importance[0]
            * (metric[0]
                - 2 * i32::from(
                    TF_SELECT_TABLE[lm as usize][(4 * is_transient + 2 * sel + 1) as usize],
                ))
            .abs()
            + (if is_transient != 0 { 0 } else { lambda });
        i = 1;
        while i < len {
            let curr0: i32 = if cost0 < cost1 + lambda {
                cost0
            } else {
                cost1 + lambda
            };
            let curr1: i32 = if cost0 + lambda < cost1 {
                cost0 + lambda
            } else {
                cost1
            };
            cost0 = curr0
                + importance[i as usize]
                    * (metric[i as usize]
                        - 2 * i32::from(
                            TF_SELECT_TABLE[lm as usize][(4 * is_transient + 2 * sel) as usize],
                        ))
                    .abs();
            cost1 = curr1
                + importance[i as usize]
                    * (metric[i as usize]
                        - 2 * i32::from(
                            TF_SELECT_TABLE[lm as usize][(4 * is_transient + 2 * sel + 1) as usize],
                        ))
                    .abs();
            i += 1;
        }
        cost0 = if cost0 < cost1 { cost0 } else { cost1 };
        selcost[sel as usize] = cost0;
        sel += 1;
    }
    if selcost[1_usize] < selcost[0_usize] && is_transient != 0 {
        tf_select = 1;
    }
    cost0 = importance[0]
        * (metric[0]
            - 2 * i32::from(
                TF_SELECT_TABLE[lm as usize][(4 * is_transient + 2 * tf_select) as usize],
            ))
        .abs();
    cost1 = importance[0]
        * (metric[0]
            - 2 * i32::from(
                TF_SELECT_TABLE[lm as usize][(4 * is_transient + 2 * tf_select + 1) as usize],
            ))
        .abs()
        + (if is_transient != 0 { 0 } else { lambda });
    i = 1;
    while i < len {
        let curr0_0: i32;
        let curr1_0: i32;
        let mut from0: i32;
        let mut from1: i32;
        from0 = cost0;
        from1 = cost1 + lambda;
        if from0 < from1 {
            curr0_0 = from0;
            path0[i as usize] = 0;
        } else {
            curr0_0 = from1;
            path0[i as usize] = 1;
        }
        from0 = cost0 + lambda;
        from1 = cost1;
        if from0 < from1 {
            curr1_0 = from0;
            path1[i as usize] = 0;
        } else {
            curr1_0 = from1;
            path1[i as usize] = 1;
        }
        cost0 = curr0_0
            + importance[i as usize]
                * (metric[i as usize]
                    - 2 * i32::from(
                        TF_SELECT_TABLE[lm as usize][(4 * is_transient + 2 * tf_select) as usize],
                    ))
                .abs();
        cost1 = curr1_0
            + importance[i as usize]
                * (metric[i as usize]
                    - 2 * i32::from(
                        TF_SELECT_TABLE[lm as usize]
                            [(4 * is_transient + 2 * tf_select + 1) as usize],
                    ))
                .abs();
        i += 1;
    }
    tf_res[(len - 1) as usize] = if cost0 < cost1 { 0 } else { 1 };
    i = len - 2;
    while i >= 0 {
        if tf_res[(i + 1) as usize] == 1 {
            tf_res[i as usize] = path1[(i + 1) as usize];
        } else {
            tf_res[i as usize] = path0[(i + 1) as usize];
        }
        i -= 1;
    }
    tf_select
}

/// Upstream C: celt/celt_encoder.c:tf_encode
pub(crate) fn tf_encode(
    start: i32,
    end: i32,
    is_transient: i32,
    tf_res: &mut [i32],
    lm: i32,
    mut tf_select: i32,
    enc: &mut RangeCoder<'_>,
) {
    let mut curr: i32;
    let mut i: i32;

    let mut tf_changed: i32;
    let mut logp: i32;
    let mut budget: u32;
    let mut tell: u32;
    budget = enc.storage.wrapping_mul(8);
    tell = enc.tell() as u32;
    logp = if is_transient != 0 { 2 } else { 4 };
    let tf_select_rsv: i32 =
        i32::from(lm > 0 && tell.wrapping_add(logp as u32).wrapping_add(1) <= budget);
    budget = budget.wrapping_sub(tf_select_rsv as u32);
    tf_changed = 0;
    curr = tf_changed;
    i = start;
    while i < end {
        if tell.wrapping_add(logp as u32) <= budget {
            enc.encode_bit_logp(tf_res[i as usize] ^ curr, logp as u32);
            tell = enc.tell() as u32;
            curr = tf_res[i as usize];
            tf_changed |= curr;
        } else {
            tf_res[i as usize] = curr;
        }
        logp = if is_transient != 0 { 4 } else { 5 };
        i += 1;
    }
    if tf_select_rsv != 0
        && i32::from(TF_SELECT_TABLE[lm as usize][((4 * is_transient) + tf_changed) as usize])
            != i32::from(TF_SELECT_TABLE[lm as usize][(4 * is_transient + 2 + tf_changed) as usize])
    {
        enc.encode_bit_logp(tf_select, 1);
    } else {
        tf_select = 0;
    }
    i = start;
    while i < end {
        tf_res[i as usize] = i32::from(
            TF_SELECT_TABLE[lm as usize]
                [(4 * is_transient + 2 * tf_select + tf_res[i as usize]) as usize],
        );
        i += 1;
    }
}

/// Upstream C: celt/celt_decoder.c:tf_decode
pub(crate) fn tf_decode(
    start: i32,
    end: i32,
    is_transient: i32,
    tf_res: &mut [i32],
    lm: i32,
    dec: &mut RangeCoder<'_>,
) {
    let mut curr: i32;
    let mut tf_select: i32;
    let mut tf_changed: i32;
    let mut logp: i32;
    let mut budget: u32 = dec.storage.wrapping_mul(8);
    let mut tell: u32 = dec.tell() as u32;
    logp = if is_transient != 0 { 2 } else { 4 };
    let tf_select_rsv: i32 =
        i32::from(lm > 0 && tell.wrapping_add(logp as u32).wrapping_add(1) <= budget);
    budget = budget.wrapping_sub(tf_select_rsv as u32);
    curr = 0;
    tf_changed = curr;
    let mut i = start;
    while i < end {
        if tell.wrapping_add(logp as u32) <= budget {
            curr ^= dec.decode_bit_logp(logp as u32);
            tell = dec.tell() as u32;
            tf_changed |= curr;
        }
        tf_res[i as usize] = curr;
        logp = if is_transient != 0 { 4 } else { 5 };
        i += 1;
    }
    tf_select = 0;
    if tf_select_rsv != 0
        && i32::from(TF_SELECT_TABLE[lm as usize][((4 * is_transient) + tf_changed) as usize])
            != i32::from(TF_SELECT_TABLE[lm as usize][(4 * is_transient + 2 + tf_changed) as usize])
    {
        tf_select = dec.decode_bit_logp(1);
    }
    i = start;
    while i < end {
        tf_res[i as usize] = i32::from(
            TF_SELECT_TABLE[lm as usize]
                [(4 * is_transient + 2 * tf_select + tf_res[i as usize]) as usize],
        );
        i += 1;
    }
}

/// Order of the short blocks in a band after [`deinterleave_hadamard`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum BlockOrder {
    /// The order of the blocks in the frame.
    Time,
    /// The order of [`ORDERY_TABLE`], for blocks that Haar steps split from a long block.
    Hadamard,
}

/// Upstream C: celt/bands.c:deinterleave_hadamard
#[inline]
pub(crate) fn deinterleave_hadamard(
    x: &mut [f32],
    n0: usize,
    stride: usize,
    order: BlockOrder,
    tmp: &mut [f32],
) {
    let n = n0 * stride;
    debug_assert!(stride > 0);
    let tmp = &mut tmp[..n];
    let x_in = &x[..n];
    if order == BlockOrder::Hadamard {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            let dst_base = ordery[i] * n0;
            for j in 0..n0 {
                tmp[dst_base + j] = x_in[j * stride + i];
            }
        }
    } else {
        for i in 0..stride {
            let dst_base = i * n0;
            for j in 0..n0 {
                tmp[dst_base + j] = x_in[j * stride + i];
            }
        }
    }
    x[..n].copy_from_slice(tmp);
}

/// Upstream C: celt/bands.c:interleave_hadamard
#[inline]
pub(crate) fn interleave_hadamard(
    x: &mut [f32],
    n0: usize,
    stride: usize,
    order: BlockOrder,
    tmp: &mut [f32],
) {
    let n = n0 * stride;
    let tmp = &mut tmp[..n];
    let x_in = &x[..n];
    if order == BlockOrder::Hadamard {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            let src_base = ordery[i] * n0;
            for j in 0..n0 {
                tmp[j * stride + i] = x_in[src_base + j];
            }
        }
    } else {
        for i in 0..stride {
            let src_base = i * n0;
            for j in 0..n0 {
                tmp[j * stride + i] = x_in[src_base + j];
            }
        }
    }
    x[..n].copy_from_slice(tmp);
}

/// Upstream C: celt/bands.c:haar1
#[inline]
pub(crate) fn haar1(x: &mut [f32], stride: usize) {
    match stride {
        1 => haar1_stride::<1>(x),
        2 => haar1_stride::<2>(x),
        4 => haar1_stride::<4>(x),
        8 => haar1_stride::<8>(x),
        _ => {
            for pair in x.chunks_exact_mut(2 * stride) {
                let (first, second) = pair.split_at_mut(stride);
                haar1_pair(first, second);
            }
        }
    }
}

/// Runs `haar1` with a stride of `STRIDE`.
// A constant stride lets the loop vectorize.
fn haar1_stride<const STRIDE: usize>(x: &mut [f32]) {
    let (pairs, _) = x.as_chunks_mut::<STRIDE>().0.as_chunks_mut::<2>();
    for [first, second] in pairs {
        haar1_pair(first, second);
    }
}

#[inline(always)]
fn haar1_pair(first: &mut [f32], second: &mut [f32]) {
    for (a, b) in first.iter_mut().zip(second) {
        let tmp1 = FRAC_1_SQRT_2 * *a;
        let tmp2 = FRAC_1_SQRT_2 * *b;
        *a = tmp1 + tmp2;
        *b = tmp1 - tmp2;
    }
}
