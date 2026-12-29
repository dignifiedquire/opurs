//! Time and frequency resolution of the bands.
// Upstream C: `celt/celt_encoder.c`
// Upstream C: `celt/celt_decoder.c`
// Upstream C: `celt/bands.c`
// Upstream C: `celt/celt.c`

use core::{array, f32::consts::FRAC_1_SQRT_2};

use crate::celt::{
    band_quantizer::MAX_BAND,
    encoder::MAX_BANDS,
    mode::{BandRange, CustomMode},
    pitch::max32,
    range_coder::RangeCoder,
};

/// Levels of time-frequency resolution [`tf_analysis`] compares at most.
const TF_LEVELS: usize = 5;

/// Indexing table for converting from natural Hadamard to ordered Hadamard.
///
/// This is essentially a bit-reversed Gray code, on top of which we've added an
/// inversion of the order because we want the DC at the end rather than the
/// beginning. The rows are for 2, 4, 8 and 16 blocks.
// Upstream C: celt/bands.c:ordery_table
const ORDERY_TABLE: [usize; 30] = [
    1, 0, 3, 0, 2, 1, 7, 0, 4, 3, 6, 1, 5, 2, 15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
];

/// TF change table, by frame size, [`BlockSize`], `tf_select` and the flag of a band.
///
/// Positive values mean better frequency resolution (longer effective window),
/// whereas negative values mean better time resolution (shorter effective
/// window). Each step doubles the resolution.
// Upstream C: celt/celt.c:tf_select_table
const TF_SELECT_TABLE: [[[[i8; 2]; 2]; 2]; 4] = [
    [[[0, -1], [0, -1]], [[0, -1], [0, -1]]],
    [[[0, -1], [0, -2]], [[1, 0], [1, -1]]],
    [[[0, -2], [0, -3]], [[2, 0], [1, -1]]],
    [[[0, -2], [0, -3]], [[3, 0], [1, -1]]],
];

/// Size of the blocks a frame is transformed in.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum BlockSize {
    /// A single block for the whole frame.
    Long,
    /// Several short blocks, for a transient.
    Short,
}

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

/// Searches for the optimal tf resolution of the first `len` bands, including `tf_select`.
///
/// This returns `tf_select`, and 0 or 1 for each band. `x` holds the bins of a
/// single channel, and `scratch` at least `TF_LEVELS * MAX_BAND` values.
// Upstream C: celt/celt_encoder.c:tf_analysis
#[must_use]
pub(crate) fn tf_analysis(
    m: &CustomMode,
    len: usize,
    block_size: BlockSize,
    lambda: i32,
    x: &[f32],
    lm: i32,
    tf_estimate: f32,
    importance: &[i32; MAX_BANDS],
    scratch: &mut [f32],
) -> (usize, [i32; MAX_BANDS]) {
    let is_transient = block_size == BlockSize::Short;
    // A frame with small changes in time leans to a better frequency resolution, and one with a
    // `tf_estimate` above 0.5 to a better time resolution.
    let bias = 0.04f32 * max32(-0.25, 0.5 - tf_estimate);
    let mut metric = [0i32; MAX_BANDS];
    let levels = &mut scratch.as_chunks_mut::<MAX_BAND>().0[..TF_LEVELS];
    for i in 0..len {
        let mut best_level: i32 = 0;
        let narrow = m.band_width(i) == 1;
        let band = &x[m.band_bins(i, lm)];
        let n = band.len();
        levels[0][..n].copy_from_slice(band);
        let halvings = lm as usize + usize::from(!(is_transient || narrow));
        for k in 0..halvings {
            let (done, next) = levels.split_at_mut(k + 1);
            next[0][..n].copy_from_slice(&done[k][..n]);
            haar1(&mut next[0][..n], 1 << k);
        }
        // Transients have no fourth halving, so its place holds the level below the first.
        let has_level_below = is_transient && !narrow;
        if has_level_below {
            let (first, rest) = levels.split_at_mut(1);
            rest[TF_LEVELS - 2][..n].copy_from_slice(&first[0][..n]);
            haar1(&mut rest[TF_LEVELS - 2][..n], 1 << lm);
        }
        let sums: [f32; TF_LEVELS] = sum_magnitudes(array::from_fn(|k| &levels[k][..]), n);
        let l1 = |sum: f32, blocks: i32| sum + blocks as f32 * bias * sum;
        let mut best_l1 = l1(sums[0], if is_transient { lm } else { 0 });
        if has_level_below {
            let l1 = l1(sums[TF_LEVELS - 1], lm + 1);
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = -1;
            }
        }
        for (k, &sum) in (0..).zip(&sums[1..=halvings]) {
            let l1 = l1(sum, if is_transient { lm - k - 1 } else { k + 1 });
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = k + 1;
            }
        }
        // The metric counts half steps. A narrow band lacks a level, so it gets the half-way point
        // to that level and does not bias the choice.
        metric[i] = if is_transient {
            2 * best_level
        } else {
            -2 * best_level
        };
        if narrow && (metric[i] == 0 || metric[i] == -2 * lm) {
            metric[i] -= 1;
        }
    }
    let changes = &TF_SELECT_TABLE[lm as usize][block_size as usize];
    let cost = |i: usize, change: i8| importance[i] * (metric[i] - 2 * i32::from(change)).abs();
    let first_lambda = if is_transient { 0 } else { lambda };
    let mut selcost = [0; 2];
    for (changes, selcost) in changes.iter().zip(&mut selcost) {
        let mut cost0 = cost(0, changes[0]);
        let mut cost1 = cost(0, changes[1]) + first_lambda;
        for i in 1..len {
            let curr0 = cost0.min(cost1 + lambda);
            let curr1 = (cost0 + lambda).min(cost1);
            cost0 = curr0 + cost(i, changes[0]);
            cost1 = curr1 + cost(i, changes[1]);
        }
        *selcost = cost0.min(cost1);
    }
    // Upstream is conservative, and allows a `tf_select` of 1 only for transients.
    let tf_select = usize::from(selcost[1] < selcost[0] && is_transient);
    let changes = &changes[tf_select];
    // The best choice for the band before each band, if the band itself takes 0 or 1.
    let mut path0 = [0; MAX_BANDS];
    let mut path1 = [0; MAX_BANDS];
    let mut cost0 = cost(0, changes[0]);
    let mut cost1 = cost(0, changes[1]) + first_lambda;
    for i in 1..len {
        path0[i] = i32::from(cost0 >= cost1 + lambda);
        path1[i] = i32::from(cost0 + lambda >= cost1);
        let curr0 = cost0.min(cost1 + lambda);
        let curr1 = (cost0 + lambda).min(cost1);
        cost0 = curr0 + cost(i, changes[0]);
        cost1 = curr1 + cost(i, changes[1]);
    }
    let mut tf_res = [0; MAX_BANDS];
    tf_res[len - 1] = i32::from(cost0 >= cost1);
    for i in (1..len).rev() {
        tf_res[i - 1] = if tf_res[i] == 1 { path1[i] } else { path0[i] };
    }
    (tf_select, tf_res)
}

/// Encodes `tf_res`, 0 or 1 for each band, and replaces it with the changes of the resolution.
// Upstream C: celt/celt_encoder.c:tf_encode
pub(crate) fn tf_encode(
    range: &BandRange<'_>,
    block_size: BlockSize,
    tf_res: &mut [i32; MAX_BANDS],
    mut tf_select: usize,
    enc: &mut RangeCoder<'_>,
) {
    let &BandRange { start, end, lm, .. } = range;
    let is_transient = block_size == BlockSize::Short;
    let changes = &TF_SELECT_TABLE[lm as usize][block_size as usize];
    let mut budget: u32 = enc.buffer_bits() as u32;
    let mut tell = enc.tell() as u32;
    let mut logp: u32 = if is_transient { 2 } else { 4 };
    let reserves_tf_select = lm > 0 && tell.wrapping_add(logp).wrapping_add(1) <= budget;
    budget = budget.wrapping_sub(u32::from(reserves_tf_select));
    let mut tf_changed = false;
    let mut curr = false;
    for res in &mut tf_res[start..end] {
        if tell.wrapping_add(logp) <= budget {
            let is_changed = *res != 0;
            enc.encode_bit_logp(is_changed != curr, logp);
            tell = enc.tell() as u32;
            curr = is_changed;
            tf_changed |= curr;
        } else {
            *res = i32::from(curr);
        }
        logp = if is_transient { 4 } else { 5 };
    }
    let tf_changed = usize::from(tf_changed);
    if reserves_tf_select && changes[0][tf_changed] != changes[1][tf_changed] {
        enc.encode_bit_logp(tf_select != 0, 1);
    } else {
        tf_select = 0;
    }
    for res in &mut tf_res[start..end] {
        *res = i32::from(changes[tf_select][*res as usize]);
    }
}

/// Decodes the change of the resolution of each band.
// Upstream C: celt/celt_decoder.c:tf_decode
#[must_use]
pub(crate) fn tf_decode(
    range: &BandRange<'_>,
    block_size: BlockSize,
    dec: &mut RangeCoder<'_>,
) -> [i32; MAX_BANDS] {
    let &BandRange { start, end, lm, .. } = range;
    let is_transient = block_size == BlockSize::Short;
    let changes = &TF_SELECT_TABLE[lm as usize][block_size as usize];
    let mut budget: u32 = dec.buffer_bits() as u32;
    let mut tell = dec.tell() as u32;
    let mut logp: u32 = if is_transient { 2 } else { 4 };
    let reserves_tf_select = lm > 0 && tell.wrapping_add(logp).wrapping_add(1) <= budget;
    budget = budget.wrapping_sub(u32::from(reserves_tf_select));
    let mut curr = false;
    let mut tf_changed = false;
    let mut tf_res = [0; MAX_BANDS];
    for res in &mut tf_res[start..end] {
        if tell.wrapping_add(logp) <= budget {
            curr ^= dec.decode_bit_logp(logp);
            tell = dec.tell() as u32;
            tf_changed |= curr;
        }
        *res = i32::from(curr);
        logp = if is_transient { 4 } else { 5 };
    }
    let tf_changed = usize::from(tf_changed);
    let tf_select = usize::from(
        reserves_tf_select
            && changes[0][tf_changed] != changes[1][tf_changed]
            && dec.decode_bit_logp(1),
    );
    for res in &mut tf_res[start..end] {
        *res = i32::from(changes[tf_select][*res as usize]);
    }
    tf_res
}

/// Order of the short blocks in a band after [`deinterleave_hadamard`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum BlockOrder {
    /// The order of the blocks in the frame.
    Time,
    /// The order of [`ORDERY_TABLE`], for blocks that Haar steps split from a long block.
    Hadamard,
}

/// Groups the bins of `stride` interleaved blocks by block, with `n0` bins for each.
// Upstream C: celt/bands.c:deinterleave_hadamard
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

/// Interleaves the bins of the blocks again after [`deinterleave_hadamard`].
// Upstream C: celt/bands.c:interleave_hadamard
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

/// Replaces each pair of bins `stride` apart by their sum and difference, over the root of 2.
// Upstream C: celt/bands.c:haar1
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
