//! WebAssembly kernels for SILK functions.
//!
//! libopus has none, so each returns exactly what its scalar function does.

use core::arch::wasm32::*;

use crate::silk::{
    constants::{
        DECISION_DELAY, HARM_SHAPE_FIR_TAPS, LTP_ORDER, MAX_DEL_DEC_STATES, MAX_FRAME_LENGTH,
        MAX_LPC_ORDER, MAX_SHAPE_LPC_ORDER, MAX_SUB_FRAME_LENGTH, NSQ_LPC_BUF_LENGTH,
        QUANT_LEVEL_ADJUST_Q10,
    },
    fixed_point::{
        RAND_INCREMENT, RAND_MULTIPLIER, div32_varq, rshift_round, smlawb, smlawt, smulwb, smulww,
    },
    indices::{SideInfoIndices, SignalType},
    lpc::lpc_analysis_filter,
    nsq::{NsqConfig, NsqState},
    nsq_del_dec::{nsq_del_dec_scale_states_scalar, rshift_round_sat16},
};

/// Added to the cost of states that lost against the winner.
const PENALTY_Q10: i32 = i32::MAX >> 4;

/// For lane `to` and then lane `from`, the bytes for `i8x16_swizzle` that copy `from` to `to`.
const LANE_COPIES: [[[u8; 16]; MAX_DEL_DEC_STATES]; MAX_DEL_DEC_STATES] = {
    let mut copies = [[[0; 16]; MAX_DEL_DEC_STATES]; MAX_DEL_DEC_STATES];
    let mut i = 0;
    while i < 16 * 16 {
        let (to, from, byte) = (i / 64, i / 16 % 4, i % 16);
        let lane = if byte / 4 == to { from } else { byte / 4 };
        copies[to][from][byte] = (4 * lane + byte % 4) as u8;
        i += 1;
    }
    copies
};

#[inline]
fn from_lanes(x: [i32; 4]) -> v128 {
    i32x4(x[0], x[1], x[2], x[3])
}

#[inline]
fn to_lanes(x: v128) -> [i32; 4] {
    [
        i32x4_extract_lane::<0>(x),
        i32x4_extract_lane::<1>(x),
        i32x4_extract_lane::<2>(x),
        i32x4_extract_lane::<3>(x),
    ]
}

/// Returns `smulwb(a, b)` for each lane, where the lanes of `b` are in the range of `i16`.
// LLVM separates the extensions of `i64x2_extmul_low_i32x4` from the product if `b` is a splat, and
// a full 64-bit product takes more instructions than these.
#[inline]
fn smulwb_lanes(a: v128, b: v128) -> v128 {
    let high = i32x4_mul(i32x4_shr(a, 16), b);
    let low = i32x4_mul(v128_and(a, i32x4_splat(0xffff)), b);
    i32x4_add(high, i32x4_shr(low, 16))
}

/// Returns `smlawb(a, b, c)` for each lane, where the lanes of `c` are in the range of `i16`.
#[inline]
fn smlawb_lanes(a: v128, b: v128, c: v128) -> v128 {
    i32x4_add(a, smulwb_lanes(b, c))
}

/// Returns `smulww(a, b)` for each lane of `a`.
#[inline]
fn smulww_lanes(a: v128, b: i32) -> v128 {
    let (b_high, b_low) = (i32x4_splat(b >> 16), i32x4_splat(b & 0xffff));
    let high = i32x4_add(i32x4_mul(a, b_high), i32x4_mul(i32x4_shr(a, 16), b_low));
    let low = i32x4_mul(v128_and(a, i32x4_splat(0xffff)), b_low);
    i32x4_add(high, u32x4_shr(low, 16))
}

/// Returns `sum` where it did not overflow, and the limit on the side of `a` elsewhere.
///
/// The sign bits of `overflow` mark the lanes that overflowed.
#[inline]
fn saturate(sum: v128, a: v128, overflow: v128) -> v128 {
    let limit = v128_xor(i32x4_shr(a, 31), i32x4_splat(i32::MAX));
    v128_bitselect(limit, sum, i32x4_shr(overflow, 31))
}

#[inline]
fn add_sat(a: v128, b: v128) -> v128 {
    let sum = i32x4_add(a, b);
    saturate(sum, a, v128_andnot(v128_xor(a, sum), v128_xor(a, b)))
}

#[inline]
fn sub_sat(a: v128, b: v128) -> v128 {
    let difference = i32x4_sub(a, b);
    let overflow = v128_and(v128_xor(a, difference), v128_xor(a, b));
    saturate(difference, a, overflow)
}

#[inline]
fn rshift_round_lanes(a: v128, shift: u32) -> v128 {
    i32x4_shr(i32x4_add(i32x4_shr(a, shift - 1), i32x4_splat(1)), 1)
}

/// Negates the lanes of `a` where `sign` is -1. It is 0 elsewhere.
#[inline]
fn negate_where(a: v128, sign: v128) -> v128 {
    i32x4_sub(v128_xor(a, sign), sign)
}

/// Returns the smallest lane and the index of the first lane that holds it.
#[inline]
fn first_min(a: v128) -> (i32, usize) {
    let min = i32x4_min(a, i32x4_shuffle::<2, 3, 0, 1>(a, a));
    let min = i32x4_min(min, i32x4_shuffle::<1, 0, 3, 2>(min, min));
    let index = i32x4_bitmask(i32x4_eq(a, min)).trailing_zeros();
    (i32x4_extract_lane::<0>(min), index as usize)
}

/// Returns the largest lane and the index of the first lane that holds it.
#[inline]
fn first_max(a: v128) -> (i32, usize) {
    let max = i32x4_max(a, i32x4_shuffle::<2, 3, 0, 1>(a, a));
    let max = i32x4_max(max, i32x4_shuffle::<1, 0, 3, 2>(max, max));
    let index = i32x4_bitmask(i32x4_eq(a, max)).trailing_zeros();
    (i32x4_extract_lane::<0>(max), index as usize)
}

/// A quantized sample of every state that no pulse was chosen for yet.
#[derive(Clone, Copy, Debug, Default)]
struct DelayedSample {
    rand_state: [i32; MAX_DEL_DEC_STATES],
    q_q10: [i32; MAX_DEL_DEC_STATES],
    xq_q14: [i32; MAX_DEL_DEC_STATES],
    pred_q15: [i32; MAX_DEL_DEC_STATES],
    shape_q14: [i32; MAX_DEL_DEC_STATES],
}

/// The delayed decision states, with one lane each.
// Upstream C: silk/NSQ_del_dec.c:NSQ_del_dec_struct
#[derive(derive_more::Debug)]
struct DelDecStates {
    #[debug(skip)]
    s_lpc_q14: [v128; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
    #[debug(skip)]
    samples: [DelayedSample; DECISION_DELAY],
    /// For each state, the lane of its history in every delayed sample.
    ///
    /// The delayed samples stay in place when a state replaces another, and only this changes.
    #[debug(skip)]
    origins: [[u8; DECISION_DELAY]; MAX_DEL_DEC_STATES],
    #[debug(skip)]
    s_ar2_q14: [v128; MAX_SHAPE_LPC_ORDER],
    lf_ar_q14: v128,
    diff_q14: v128,
    seed: v128,
    seed_init: v128,
    rd_q10: v128,
    /// Has all bits set in the lanes of the states in use, and none in the others.
    active: v128,
}

impl DelDecStates {
    /// Starts `count` states from the end of the last frame.
    fn new(nsq: &NsqState, count: usize, seed: i8, ltp_mem_len: usize) -> Self {
        let mut s_lpc_q14 = [i32x4_splat(0); MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH];
        for (lanes, &x) in s_lpc_q14
            .iter_mut()
            .zip(&nsq.s_lpc_q14[..NSQ_LPC_BUF_LENGTH])
        {
            *lanes = i32x4_splat(x);
        }
        let mut samples = [DelayedSample::default(); DECISION_DELAY];
        samples[0].shape_q14 = [nsq.s_ltp_shp_q14[ltp_mem_len - 1]; MAX_DEL_DEC_STATES];
        let index = i32x4(0, 1, 2, 3);
        let seed = i32x4_add(index, i32x4_splat(i32::from(seed)));
        let seed = v128_and(seed, i32x4_splat(3));
        Self {
            s_lpc_q14,
            samples,
            origins: [0, 1, 2, 3].map(|lane| [lane; DECISION_DELAY]),
            s_ar2_q14: nsq.s_ar2_q14.map(|x| i32x4_splat(x)),
            lf_ar_q14: i32x4_splat(nsq.s_lf_ar_shp_q14),
            diff_q14: i32x4_splat(nsq.s_diff_shp_q14),
            seed,
            seed_init: seed,
            rd_q10: i32x4_splat(0),
            active: i32x4_lt(index, i32x4_splat(count as i32)),
        }
    }

    /// Returns the first state with the lowest cost.
    fn winner(&self) -> usize {
        first_min(self.active_or(self.rd_q10, i32::MAX)).1
    }

    /// Returns `lanes` with `value` in the lanes that no state uses.
    #[inline]
    fn active_or(&self, lanes: v128, value: i32) -> v128 {
        v128_bitselect(lanes, i32x4_splat(value), self.active)
    }

    /// Writes the last `delay` samples of `winner` to the output of the quantizer.
    ///
    /// They end before `pulses_end`, `xq_end` and `nsq.s_ltp_shp_buf_idx`. `ring_index` is the
    /// position of the newest sample, and `gain` has a fraction of `shift + 2` bits.
    #[allow(
        clippy::too_many_arguments,
        reason = "the C function has this code twice"
    )]
    fn write_delayed_samples(
        &self,
        winner: usize,
        ring_index: usize,
        delay: usize,
        gain: i32,
        shift: i32,
        pulses: &mut [i8],
        xq: &mut [i16],
        shape_q14: &mut [i32],
    ) {
        for i in 0..delay {
            let ring_index = (ring_index + delay - 1 - i) % DECISION_DELAY;
            let sample = &self.samples[ring_index];
            let lane = usize::from(self.origins[winner][ring_index]);
            pulses[i] = rshift_round(sample.q_q10[lane], 10) as i8;
            xq[i] = rshift_round_sat16(smulww(sample.xq_q14[lane], gain), shift);
            shape_q14[i] = sample.shape_q14[lane];
        }
    }

    /// Multiplies every signal of the states by `gain_q16`.
    // Upstream C: silk/NSQ_del_dec.c:silk_nsq_del_dec_scale_states
    fn scale(&mut self, gain_q16: i32) {
        self.lf_ar_q14 = smulww_lanes(self.lf_ar_q14, gain_q16);
        self.diff_q14 = smulww_lanes(self.diff_q14, gain_q16);
        let s_lpc_q14 = &mut self.s_lpc_q14[..NSQ_LPC_BUF_LENGTH];
        for lanes in s_lpc_q14.iter_mut().chain(&mut self.s_ar2_q14) {
            *lanes = smulww_lanes(*lanes, gain_q16);
        }
        for sample in &mut self.samples {
            for lanes in [&mut sample.pred_q15, &mut sample.shape_q14] {
                *lanes = to_lanes(smulww_lanes(from_lanes(*lanes), gain_q16));
            }
        }
    }

    /// Runs the warped noise shaping filter of every state, and returns the outputs in Q11.
    ///
    /// The filter has as many sections as `ar_shp_lanes_q13`, whose lanes hold one coefficient each.
    #[inline]
    fn apply_shaping_filters(
        &mut self,
        ar_shp_lanes_q13: &[v128],
        warping_lanes_q16: v128,
    ) -> v128 {
        let s_ar2_q14 = &mut self.s_ar2_q14[..ar_shp_lanes_q13.len()];
        let mut input = smlawb_lanes(self.diff_q14, s_ar2_q14[0], warping_lanes_q16);
        let mut n_ar_q11 = i32x4_splat(ar_shp_lanes_q13.len() as i32 >> 1);
        for j in 0..ar_shp_lanes_q13.len() - 1 {
            let difference = i32x4_sub(s_ar2_q14[j + 1], input);
            let output = smlawb_lanes(s_ar2_q14[j], difference, warping_lanes_q16);
            n_ar_q11 = smlawb_lanes(n_ar_q11, input, ar_shp_lanes_q13[j]);
            s_ar2_q14[j] = input;
            input = output;
        }
        let last = ar_shp_lanes_q13.len() - 1;
        s_ar2_q14[last] = input;
        smlawb_lanes(n_ar_q11, input, ar_shp_lanes_q13[last])
    }
}

/// Quantizes one subframe with noise shaping, with one lane for each state.
///
/// `pulses_off` and `xq_off` are the positions of the subframe in `pulses` and `nsq.xq`.
// Upstream C: silk/NSQ_del_dec.c:silk_noise_shape_quantizer_del_dec
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn noise_shape_quantizer_del_dec(
    nsq: &mut NsqState,
    states: &mut DelDecStates,
    signal_type: SignalType,
    x_q10: &[i32],
    pulses: &mut [i8],
    pulses_off: usize,
    xq_off: usize,
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    lag: usize,
    harm_shape_fir_packed_q14: i32,
    tilt_q14: i32,
    lf_shp_q14: i32,
    gain_q16: i32,
    lambda_q10: i32,
    offset_q10: i32,
    subfr: usize,
    warping_q16: i32,
    smpl_buf_idx: &mut usize,
    decision_delay: usize,
) {
    let mut shp_lag_idx = nsq.s_ltp_shp_buf_idx - lag + HARM_SHAPE_FIR_TAPS / 2;
    let mut pred_lag_idx = nsq.s_ltp_buf_idx - lag + LTP_ORDER / 2;
    let gain_q10 = gain_q16 >> 6;

    let predict_lpc_order = a_q12.len();
    let mut a_lanes_q12 = [i32x4_splat(0); MAX_LPC_ORDER];
    for (lanes, &a_q12) in a_lanes_q12.iter_mut().zip(a_q12.iter().rev()) {
        *lanes = i32x4_splat(i32::from(a_q12));
    }
    let a_lanes_q12 = &a_lanes_q12[..predict_lpc_order];
    let mut ar_shp_lanes_q13 = [i32x4_splat(0); MAX_SHAPE_LPC_ORDER];
    for (lanes, &ar_shp_q13) in ar_shp_lanes_q13.iter_mut().zip(ar_shp_q13) {
        *lanes = i32x4_splat(i32::from(ar_shp_q13));
    }
    let ar_shp_lanes_q13 = &ar_shp_lanes_q13[..ar_shp_q13.len()];
    let warping_lanes_q16 = i32x4_splat(i32::from(warping_q16 as i16));
    let tilt_lanes_q14 = i32x4_splat(i32::from(tilt_q14 as i16));
    let lf_shp_low_q14 = i32x4_splat(i32::from(lf_shp_q14 as i16));
    let lf_shp_high_q14 = i32x4_splat(lf_shp_q14 >> 16);

    let offsets_q10 = i32x4_splat(offset_q10);
    let lambdas_q10 = i32x4_splat(i32::from(lambda_q10 as i16));
    let rdo_offset_q10 = lambda_q10 / 2 - 512;

    let mut newest_shape_q14 = from_lanes(states.samples[*smpl_buf_idx].shape_q14);

    for (i, &x_q10) in x_q10.iter().enumerate() {
        let mut ltp_pred_q14 = 0;
        if signal_type == SignalType::Voiced {
            // This offsets the bias of five `smlawb` calls, because each one rounds down.
            ltp_pred_q14 = 2;
            let window = &s_ltp_q15[pred_lag_idx - (LTP_ORDER - 1)..=pred_lag_idx];
            for (&x, &b_q14) in window.iter().rev().zip(b_q14) {
                ltp_pred_q14 = smlawb(ltp_pred_q14, x, i32::from(b_q14));
            }
            ltp_pred_q14 <<= 1;
            pred_lag_idx += 1;
        }
        let mut n_ltp_q14 = 0;
        if lag > 0 {
            let [oldest, middle, newest] = [2, 1, 0].map(|k| nsq.s_ltp_shp_q14[shp_lag_idx - k]);
            n_ltp_q14 = smulwb(newest.saturating_add(oldest), harm_shape_fir_packed_q14);
            n_ltp_q14 = smlawt(n_ltp_q14, middle, harm_shape_fir_packed_q14);
            n_ltp_q14 = ltp_pred_q14.wrapping_sub(n_ltp_q14 << 2);
            shp_lag_idx += 1;
        }

        states.seed = i32x4_add(
            i32x4_mul(states.seed, i32x4_splat(RAND_MULTIPLIER)),
            i32x4_splat(RAND_INCREMENT),
        );

        // This offsets the bias of the products, because each one rounds down.
        let mut lpc_pred_q14 = i32x4_splat(predict_lpc_order as i32 >> 1);
        let newest_end = NSQ_LPC_BUF_LENGTH + i;
        let history = &states.s_lpc_q14[newest_end - predict_lpc_order..newest_end];
        for (&x, &a_lanes_q12) in history.iter().zip(a_lanes_q12) {
            lpc_pred_q14 = smlawb_lanes(lpc_pred_q14, x, a_lanes_q12);
        }
        let mut lpc_pred_q14 = i32x4_shl(lpc_pred_q14, 4);

        let n_ar_q12 = i32x4_shl(
            states.apply_shaping_filters(ar_shp_lanes_q13, warping_lanes_q16),
            1,
        );
        let mut n_ar_q14 = i32x4_shl(smlawb_lanes(n_ar_q12, states.lf_ar_q14, tilt_lanes_q14), 2);
        let n_lf_q12 = smulwb_lanes(newest_shape_q14, lf_shp_low_q14);
        let mut n_lf_q14 = i32x4_shl(smlawb_lanes(n_lf_q12, states.lf_ar_q14, lf_shp_high_q14), 2);

        let noise_q14 = add_sat(n_ar_q14, n_lf_q14);
        let pred_q14 = i32x4_add(i32x4_splat(n_ltp_q14), lpc_pred_q14);
        let target_q10 = rshift_round_lanes(sub_sat(pred_q14, noise_q14), 4);
        let r_q10 = i32x4_sub(i32x4_splat(x_q10), target_q10);
        let r_q10 = negate_where(r_q10, i32x4_shr(states.seed, 31));
        let r_q10 = i32x4_max(r_q10, i32x4_splat(-(31 << 10)));
        let r_q10 = i32x4_min(r_q10, i32x4_splat(30 << 10));

        // The two candidates are the levels below and above the residual.
        let q_q10 = i32x4_sub(r_q10, offsets_q10);
        let level = if lambda_q10 > 2048 {
            // Half of lambda is more than a pulse here.
            let rdo_offsets_q10 = i32x4_splat(rdo_offset_q10);
            let above = i32x4_gt(q_q10, rdo_offsets_q10);
            let below = i32x4_lt(q_q10, i32x4_neg(rdo_offsets_q10));
            let nearer_q10 = v128_bitselect(
                i32x4_sub(q_q10, rdo_offsets_q10),
                i32x4_add(q_q10, rdo_offsets_q10),
                above,
            );
            v128_bitselect(
                i32x4_shr(nearer_q10, 10),
                i32x4_shr(q_q10, 31),
                v128_or(above, below),
            )
        } else {
            i32x4_shr(q_q10, 10)
        };
        // Levels other than 0 are nearer to 0 by the adjustment.
        let is_negative = i32x4_shr(level, 31);
        let adjustment_q10 = i32x4_splat(QUANT_LEVEL_ADJUST_Q10);
        let q1_q10 = i32x4_add(i32x4_shl(level, 10), offsets_q10);
        let q1_q10 = i32x4_sub(
            q1_q10,
            v128_and(i32x4_gt(level, i32x4_splat(0)), adjustment_q10),
        );
        let q1_q10 = i32x4_add(q1_q10, v128_and(is_negative, adjustment_q10));
        // The step is smaller if one of the two levels is 0.
        let is_next_to_zero = i32x4_eq(level, is_negative);
        let step_q10 = i32x4_sub(i32x4_splat(1024), v128_and(is_next_to_zero, adjustment_q10));
        let q2_q10 = i32x4_add(q1_q10, step_q10);
        // The scalar code multiplies only the low 16 bits of the level and the error. The limits of
        // `r_q10` keep the level from -32656 to 30880, and the error from -31984 to 30688.
        let cost_q10 = |q_q10| {
            let rate = i32x4_mul(i32x4_abs(q_q10), lambdas_q10);
            let error_q10 = i32x4_sub(r_q10, q_q10);
            i32x4_shr(i32x4_add(rate, i32x4_mul(error_q10, error_q10)), 10)
        };
        let (rd1_q10, rd2_q10) = (cost_q10(q1_q10), cost_q10(q2_q10));
        let is_first_better = i32x4_lt(rd1_q10, rd2_q10);
        let mut best_q_q10 = v128_bitselect(q1_q10, q2_q10, is_first_better);
        let second_q_q10 = v128_bitselect(q2_q10, q1_q10, is_first_better);
        let mut best_rd_q10 = i32x4_add(states.rd_q10, i32x4_min(rd1_q10, rd2_q10));
        let mut second_rd_q10 = i32x4_add(states.rd_q10, i32x4_max(rd1_q10, rd2_q10));

        *smpl_buf_idx = (*smpl_buf_idx + DECISION_DELAY - 1) % DECISION_DELAY;
        let last_smple_idx = (*smpl_buf_idx + decision_delay) % DECISION_DELAY;
        let (_, winner) = first_min(states.active_or(best_rd_q10, i32::MAX));

        // States whose delayed sample is another one than that of the winner cannot win.
        let rand_states = {
            let sample = &states.samples[last_smple_idx];
            let lane = |state: usize| usize::from(states.origins[state][last_smple_idx] & 3);
            [0, 1, 2, 3].map(|state| sample.rand_state[lane(state)])
        };
        let differs = i32x4_ne(from_lanes(rand_states), i32x4_splat(rand_states[winner]));
        let penalties_q10 = v128_and(differs, i32x4_splat(PENALTY_Q10));
        best_rd_q10 = i32x4_add(best_rd_q10, penalties_q10);
        second_rd_q10 = i32x4_add(second_rd_q10, penalties_q10);

        // Replace the worst state by the best second candidate, if that costs less.
        let (max_rd_q10, to) = first_max(states.active_or(best_rd_q10, i32::MIN));
        let (min_rd_q10, from) = first_min(states.active_or(second_rd_q10, i32::MAX));
        if min_rd_q10 < max_rd_q10 {
            let copy = LANE_COPIES[to][from];
            let copy = u8x16(
                copy[0], copy[1], copy[2], copy[3], copy[4], copy[5], copy[6], copy[7], copy[8],
                copy[9], copy[10], copy[11], copy[12], copy[13], copy[14], copy[15],
            );
            let is_to = i32x4_eq(i32x4(0, 1, 2, 3), i32x4_splat(to as i32));
            best_q_q10 = v128_bitselect(i8x16_swizzle(second_q_q10, copy), best_q_q10, is_to);
            best_rd_q10 = v128_bitselect(i8x16_swizzle(second_rd_q10, copy), best_rd_q10, is_to);
            if to != from {
                // The next prediction does not read the LPC samples up to `i`, and the sections
                // after the order are equal in all states.
                let s_lpc_q14 = &mut states.s_lpc_q14[i + 1..][..NSQ_LPC_BUF_LENGTH - 1];
                let s_ar2_q14 = &mut states.s_ar2_q14[..ar_shp_lanes_q13.len()];
                for lanes in s_lpc_q14.iter_mut().chain(s_ar2_q14).chain([
                    &mut states.seed,
                    &mut states.seed_init,
                    &mut lpc_pred_q14,
                    &mut n_ar_q14,
                    &mut n_lf_q14,
                ]) {
                    *lanes = i8x16_swizzle(*lanes, copy);
                }
                states.origins[to] = states.origins[from];
            }
        }

        if subfr > 0 || i >= decision_delay {
            let sample = &states.samples[last_smple_idx];
            let lane = usize::from(states.origins[winner][last_smple_idx]);
            pulses[pulses_off + i - decision_delay] = rshift_round(sample.q_q10[lane], 10) as i8;
            let xq = smulww(sample.xq_q14[lane], delayed_gain_q10[last_smple_idx]);
            nsq.xq[xq_off + i - decision_delay] = rshift_round_sat16(xq, 8);
            nsq.s_ltp_shp_q14[nsq.s_ltp_shp_buf_idx - decision_delay] = sample.shape_q14[lane];
            s_ltp_q15[nsq.s_ltp_buf_idx - decision_delay] = sample.pred_q15[lane];
        }
        nsq.s_ltp_shp_buf_idx += 1;
        nsq.s_ltp_buf_idx += 1;

        // Only the chosen candidates need the other signals.
        let exc_q14 = negate_where(i32x4_shl(best_q_q10, 4), i32x4_shr(states.seed, 31));
        let lpc_exc_q14 = i32x4_add(exc_q14, i32x4_splat(ltp_pred_q14));
        let xq_q14 = i32x4_add(lpc_exc_q14, lpc_pred_q14);
        states.diff_q14 = i32x4_sub(xq_q14, i32x4_splat(x_q10 << 4));
        states.lf_ar_q14 = i32x4_sub(states.diff_q14, n_ar_q14);
        newest_shape_q14 = sub_sat(states.lf_ar_q14, n_lf_q14);
        states.s_lpc_q14[newest_end] = xq_q14;
        states.seed = i32x4_add(states.seed, rshift_round_lanes(best_q_q10, 10));
        states.rd_q10 = best_rd_q10;
        states.samples[*smpl_buf_idx] = DelayedSample {
            rand_state: to_lanes(states.seed),
            q_q10: to_lanes(best_q_q10),
            xq_q14: to_lanes(xq_q14),
            pred_q15: to_lanes(i32x4_shl(lpc_exc_q14, 1)),
            shape_q14: to_lanes(newest_shape_q14),
        };
        for (lane, origins) in (0..).zip(&mut states.origins) {
            origins[*smpl_buf_idx] = lane;
        }
        delayed_gain_q10[*smpl_buf_idx] = gain_q10;
    }

    let length = x_q10.len();
    states
        .s_lpc_q14
        .copy_within(length..length + NSQ_LPC_BUF_LENGTH, 0);
}

/// Quantizes a frame like [`nsq_del_dec_scalar`], with one lane for each state.
///
/// [`nsq_del_dec_scalar`]: crate::silk::nsq_del_dec::nsq_del_dec_scalar
// Upstream C: silk/NSQ_del_dec.c:silk_NSQ_del_dec_c
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn nsq_del_dec_simd128(
    ps_enc_c: &NsqConfig,
    nsq: &mut NsqState,
    ps_indices: &mut SideInfoIndices,
    x16: &[i16],
    pulses: &mut [i8],
    pred_coef_q12: &[i16],
    ltp_coef_q14: &[i16],
    ar_q13: &[i16],
    harm_shape_gain_q14: &[i32],
    tilt_q14: &[i32],
    lf_shp_q14: &[i32],
    gains_q16: &[i32],
    pitch_l: &[usize],
    lambda_q10: i32,
    ltp_scale_q14: i32,
) {
    let ltp_mem_len = ps_enc_c.ltp_mem_length;
    let frame_len = ps_enc_c.frame_length;
    let subfr_len = ps_enc_c.subfr_length;
    let mut lag = nsq.lag_prev;

    let count = ps_enc_c.n_states_delayed_decision;
    let mut states = DelDecStates::new(nsq, count, ps_indices.seed, ltp_mem_len);

    let offset_q10 = ps_indices.quant_offset_q10();
    let mut smpl_buf_idx = 0;
    // The LTP filter reads samples from `lag - LTP_ORDER / 2` back, and these must be decided.
    let mut decision_delay = DECISION_DELAY.min(subfr_len);
    if ps_indices.signal_type == SignalType::Voiced {
        for &pitch_l in &pitch_l[..ps_enc_c.nb_subfr] {
            decision_delay = decision_delay.min(pitch_l - LTP_ORDER / 2 - 1);
        }
    } else if lag > 0 {
        decision_delay = decision_delay.min(lag - LTP_ORDER / 2 - 1);
    }
    let lsf_interpolation_flag = usize::from(ps_indices.nlsf_interp_coef_q2 != 4);

    let mut s_ltp_q15 = [0; 2 * MAX_FRAME_LENGTH];
    let mut s_ltp = [0; 2 * MAX_FRAME_LENGTH];
    let mut x_sc_q10 = [0; MAX_SUB_FRAME_LENGTH];
    let mut delayed_gain_q10 = [0; DECISION_DELAY];

    nsq.s_ltp_shp_buf_idx = ltp_mem_len;
    nsq.s_ltp_buf_idx = ltp_mem_len;
    let mut subfr = 0;
    for k in 0..ps_enc_c.nb_subfr {
        let (pulses_off, xq_off) = (k * subfr_len, ltp_mem_len + k * subfr_len);
        let a_q12 = &pred_coef_q12[((k >> 1) | (1 - lsf_interpolation_flag)) * MAX_LPC_ORDER..];
        let a_q12 = &a_q12[..ps_enc_c.predict_lpc_order];
        let b_q14 = &ltp_coef_q14[k * LTP_ORDER..][..LTP_ORDER];
        let ar_shp_q13 = &ar_q13[k * MAX_SHAPE_LPC_ORDER..][..ps_enc_c.shaping_lpc_order];
        let harm_shape_fir_packed_q14 =
            (harm_shape_gain_q14[k] >> 2) | ((harm_shape_gain_q14[k] >> 1) << 16);

        nsq.rewhite_flag = false;
        if ps_indices.signal_type == SignalType::Voiced {
            lag = pitch_l[k];
            if k & (3 - (lsf_interpolation_flag << 1)) == 0 {
                if k == 2 {
                    // The new coefficients need all samples before them, so the winner is chosen.
                    let winner = states.winner();
                    let is_winner = i32x4_eq(i32x4(0, 1, 2, 3), i32x4_splat(winner as i32));
                    let penalties_q10 = v128_andnot(i32x4_splat(PENALTY_Q10), is_winner);
                    states.rd_q10 = i32x4_add(states.rd_q10, penalties_q10);
                    let shape_off = nsq.s_ltp_shp_buf_idx - decision_delay;
                    states.write_delayed_samples(
                        winner,
                        smpl_buf_idx,
                        decision_delay,
                        gains_q16[1],
                        14,
                        &mut pulses[pulses_off - decision_delay..],
                        &mut nsq.xq[xq_off - decision_delay..],
                        &mut nsq.s_ltp_shp_q14[shape_off..],
                    );
                    subfr = 0;
                }
                let start_idx = ltp_mem_len - lag - ps_enc_c.predict_lpc_order - LTP_ORDER / 2;
                debug_assert!(start_idx > 0);
                lpc_analysis_filter(
                    &mut s_ltp[start_idx..ltp_mem_len],
                    &nsq.xq[start_idx + k * subfr_len..][..ltp_mem_len - start_idx],
                    a_q12,
                );
                nsq.s_ltp_buf_idx = ltp_mem_len;
                nsq.rewhite_flag = true;
            }
        }

        let prev_gain_q16 = nsq.prev_gain_q16;
        nsq_del_dec_scale_states_scalar(
            ps_enc_c,
            nsq,
            &mut [],
            &x16[k * subfr_len..][..subfr_len],
            &mut x_sc_q10,
            &s_ltp,
            &mut s_ltp_q15,
            k,
            0,
            ltp_scale_q14,
            gains_q16,
            pitch_l,
            ps_indices.signal_type,
            decision_delay,
        );
        if gains_q16[k] != prev_gain_q16 {
            states.scale(div32_varq(prev_gain_q16, gains_q16[k], 16));
        }

        noise_shape_quantizer_del_dec(
            nsq,
            &mut states,
            ps_indices.signal_type,
            &x_sc_q10[..subfr_len],
            pulses,
            pulses_off,
            xq_off,
            &mut s_ltp_q15,
            &mut delayed_gain_q10,
            a_q12,
            b_q14,
            ar_shp_q13,
            lag,
            harm_shape_fir_packed_q14,
            tilt_q14[k],
            lf_shp_q14[k],
            gains_q16[k],
            lambda_q10,
            offset_q10,
            subfr,
            ps_enc_c.warping_q16,
            &mut smpl_buf_idx,
            decision_delay,
        );
        subfr += 1;
    }

    let winner = states.winner();
    ps_indices.seed = to_lanes(states.seed_init)[winner] as i8;
    let shape_off = nsq.s_ltp_shp_buf_idx - decision_delay;
    states.write_delayed_samples(
        winner,
        smpl_buf_idx,
        decision_delay,
        gains_q16[ps_enc_c.nb_subfr - 1] >> 6,
        8,
        &mut pulses[frame_len - decision_delay..],
        &mut nsq.xq[ltp_mem_len + frame_len - decision_delay..],
        &mut nsq.s_ltp_shp_q14[shape_off..],
    );
    for (x, &lanes) in nsq
        .s_lpc_q14
        .iter_mut()
        .zip(&states.s_lpc_q14[..NSQ_LPC_BUF_LENGTH])
    {
        *x = to_lanes(lanes)[winner];
    }
    nsq.s_ar2_q14 = states.s_ar2_q14.map(|lanes| to_lanes(lanes)[winner]);
    nsq.s_lf_ar_shp_q14 = to_lanes(states.lf_ar_q14)[winner];
    nsq.s_diff_shp_q14 = to_lanes(states.diff_q14)[winner];
    nsq.lag_prev = pitch_l[ps_enc_c.nb_subfr - 1];

    nsq.xq.copy_within(frame_len..frame_len + ltp_mem_len, 0);
    nsq.s_ltp_shp_q14
        .copy_within(frame_len..frame_len + ltp_mem_len, 0);
}

/// Returns the sum of the products of `x` and `y`.
#[inline]
#[must_use]
pub(crate) fn inner_product_simd128(x: &[i16; 8], y: &[i16; 8]) -> i32 {
    let x = i16x8(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
    let y = i16x8(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
    let [a, b, c, d] = to_lanes(i32x4_dot_i16x8(x, y));
    a + b + c + d
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arch::Arch,
        silk::{
            constants::MAX_NB_SUBFR, fixed_point::sat16, indices::QuantOffsetType,
            nsq_del_dec::nsq_del_dec_scalar,
        },
    };

    /// Values at the limits of the intermediate results.
    const EDGES: [i32; 12] = [
        0,
        1,
        -1,
        0x7fff,
        -0x8000,
        0x8000,
        0xffff,
        0x1_0000,
        -0x1_0000,
        i32::MAX,
        i32::MIN,
        0x1234_5678,
    ];

    struct Random(u32);

    impl Random {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }

        /// Returns a value from `-limit` to `limit`.
        fn signed(&mut self, limit: i32) -> i32 {
            let range = 2 * i64::from(limit) + 1;
            (i64::from(self.next()) % range - i64::from(limit)) as i32
        }

        fn pick<T: Copy>(&mut self, values: &[T]) -> T {
            values[self.next() as usize % values.len()]
        }
    }

    #[test]
    fn products_and_saturating_sums_match_the_scalar_functions() {
        let mut random = Random(1);
        for round in 0..10_000 {
            let mut lanes = || {
                [0; 4].map(|_: i32| {
                    if round % 2 == 0 {
                        random.pick(&EDGES)
                    } else {
                        random.next().cast_signed()
                    }
                })
            };
            let (a, b) = (lanes(), lanes());
            let c = b[0] as i16;
            let expect = |f: fn(i32, i32) -> i32, b: [i32; 4]| [0, 1, 2, 3].map(|k| f(a[k], b[k]));
            let (a_lanes, b_lanes) = (from_lanes(a), from_lanes(b));
            let c_lanes = i32x4_splat(i32::from(c));
            assert_eq!(
                to_lanes(smulwb_lanes(a_lanes, c_lanes)),
                expect(smulwb, [i32::from(c); 4])
            );
            assert_eq!(
                to_lanes(smulww_lanes(a_lanes, b[0])),
                expect(smulww, [b[0]; 4])
            );
            assert_eq!(
                to_lanes(add_sat(a_lanes, b_lanes)),
                expect(i32::saturating_add, b)
            );
            assert_eq!(
                to_lanes(sub_sat(a_lanes, b_lanes)),
                expect(i32::saturating_sub, b)
            );
        }
    }

    #[test]
    fn inner_product_is_the_sum_of_all_products() {
        let mut random = Random(5);
        for _ in 0..1000 {
            let x = [0; 8].map(|_| random.signed(32_767) as i16);
            let y = [0; 8].map(|_| random.signed(8000) as i16);
            let sum = x
                .iter()
                .zip(y)
                .map(|(&x, y)| i32::from(x) * i32::from(y))
                .sum::<i32>();
            assert_eq!(inner_product_simd128(&x, &y), sum);
        }
    }

    #[test]
    fn extreme_lane_is_the_first_of_equal_ones() {
        let mut random = Random(2);
        for _ in 0..1000 {
            let a = [0; 4].map(|_| random.signed(2));
            let (min, max) = (*a.iter().min().unwrap(), *a.iter().max().unwrap());
            let first = |x| a.iter().position(|&a| a == x).unwrap();
            assert_eq!(first_min(from_lanes(a)), (min, first(min)), "{a:?}");
            assert_eq!(first_max(from_lanes(a)), (max, first(max)), "{a:?}");
        }
    }

    #[test]
    fn delayed_samples_come_from_every_ring_position() {
        let mut random = Random(3);
        let mut states = DelDecStates::new(&NsqState::default(), 4, 0, 320);
        for sample in &mut states.samples {
            sample.q_q10 = [0; 4].map(|_| random.signed(30 << 10));
            sample.xq_q14 = [0; 4].map(|_| random.signed(i32::MAX));
            sample.shape_q14 = [0; 4].map(|_| random.signed(i32::MAX));
        }
        states.origins = states.origins.map(|x| x.map(|_| random.next() as u8 % 4));
        for (winner, origins) in states.origins.iter().enumerate() {
            for ring_index in 0..DECISION_DELAY {
                for delay in 1..=DECISION_DELAY {
                    let gain = random.signed(1 << 20);
                    let mut pulses = [0; DECISION_DELAY];
                    let mut xq = [0; DECISION_DELAY];
                    let mut shape_q14 = [0; DECISION_DELAY];
                    states.write_delayed_samples(
                        winner,
                        ring_index,
                        delay,
                        gain,
                        8,
                        &mut pulses,
                        &mut xq,
                        &mut shape_q14,
                    );
                    for i in 0..delay {
                        let position = (ring_index + delay - 1 - i) % DECISION_DELAY;
                        let lane = usize::from(origins[position]);
                        let sample = &states.samples[position];
                        let expected = rshift_round(smulww(sample.xq_q14[lane], gain), 8);
                        assert_eq!(i32::from(xq[i]), sat16(expected));
                        assert_eq!(pulses[i], rshift_round(sample.q_q10[lane], 10) as i8);
                        assert_eq!(shape_q14[i], sample.shape_q14[lane]);
                    }
                }
            }
        }
    }

    /// The largest magnitudes of the arguments of the quantizer.
    #[derive(Clone, Copy)]
    struct Limits {
        input: i32,
        a_q12: i32,
        b_q14: i32,
        ar_q13: i32,
        shape_q14: i32,
        state: i32,
        gain_q16: i32,
    }

    /// Limits where the scalar code does not overflow.
    const SPEECH: Limits = Limits {
        input: 12_000,
        a_q12: 900,
        b_q14: 3000,
        ar_q13: 700,
        shape_q14: 8000,
        state: 1 << 20,
        gain_q16: 1 << 24,
    };

    /// Limits where sums overflow and saturate.
    #[cfg(not(debug_assertions))]
    const EXTREME: Limits = Limits {
        input: 32_767,
        a_q12: 32_767,
        b_q14: 32_767,
        ar_q13: 32_767,
        shape_q14: 32_767,
        state: i32::MAX,
        gain_q16: i32::MAX,
    };

    /// Quantizes frames in a row with both functions, and compares all they write.
    fn compare(
        random: &mut Random,
        fs_khz: usize,
        shaping_order: usize,
        count: usize,
        limits: Limits,
    ) {
        let nb_subfr = random.pick(&[2, MAX_NB_SUBFR]);
        let config = NsqConfig {
            nb_subfr,
            frame_length: nb_subfr * 5 * fs_khz,
            subfr_length: 5 * fs_khz,
            ltp_mem_length: 20 * fs_khz,
            predict_lpc_order: if fs_khz == 16 { 16 } else { 10 },
            shaping_lpc_order: shaping_order,
            n_states_delayed_decision: count,
            warping_q16: random.pick(&[0, 983 * fs_khz as i32]),
            arch: Arch::Scalar,
        };
        let mut nsq = NsqState::default();
        nsq.xq = nsq.xq.map(|_| random.signed(limits.input) as i16);
        nsq.s_ltp_shp_q14 = nsq.s_ltp_shp_q14.map(|_| random.signed(limits.state));
        nsq.s_lpc_q14 = nsq.s_lpc_q14.map(|_| random.signed(limits.state));
        nsq.s_ar2_q14 = nsq.s_ar2_q14.map(|_| random.signed(limits.state));
        nsq.s_lf_ar_shp_q14 = random.signed(limits.state);
        nsq.s_diff_shp_q14 = random.signed(limits.state);
        nsq.prev_gain_q16 = 1 << 16;
        nsq.lag_prev = random.pick(&[0, 100]);
        let mut from_simd = nsq;
        for _ in 0..3 {
            let mut indices = SideInfoIndices {
                gains_indices: [0; 4],
                ltp_index: [0; 4],
                nlsf_indices: [0; 17],
                lag_index: 0,
                contour_index: 0,
                signal_type: random.pick(&[SignalType::Voiced, SignalType::Unvoiced]),
                quant_offset_type: random.pick(&[QuantOffsetType::Low, QuantOffsetType::High]),
                nlsf_interp_coef_q2: random.pick(&[0, 4]),
                per_index: 0,
                ltp_scale_index: 0,
                seed: random.next() as i8 & 3,
            };
            let mut simd_indices = indices;
            let x16 = [0; MAX_FRAME_LENGTH].map(|_| random.signed(limits.input) as i16);
            let a_q12 = [0; 2 * MAX_LPC_ORDER].map(|_| random.signed(limits.a_q12) as i16);
            let b_q14 = [0; 4 * LTP_ORDER].map(|_| random.signed(limits.b_q14) as i16);
            let ar_q13 = [0; 4 * MAX_SHAPE_LPC_ORDER].map(|_| random.signed(limits.ar_q13) as i16);
            let harm_shape_gain_q14 = [0; 4].map(|_| random.signed(limits.shape_q14).abs());
            let tilt_q14 = [0; 4].map(|_| random.signed(limits.shape_q14));
            let lf_shp_q14 = [0; 4].map(|_| {
                (random.signed(limits.shape_q14) << 16) | (random.signed(limits.shape_q14) & 0xffff)
            });
            let gain = random.signed(limits.gain_q16).abs().max(1 << 16);
            let gains_q16 = [0; 4].map(|_| random.pick(&[gain, gain / 2 + 1, gain - gain / 8]));
            let lag = 2 * fs_khz + 1 + random.next() as usize % (16 * fs_khz - 8);
            let pitch_l = [0; 4].map(|_| lag + random.next() as usize % 4);
            // Rate-distortion optimization starts above 2048.
            let lambda_q10 = random.pick(&[300, 1200, 2048, 2049, 3000, 5000]);
            let ltp_scale_q14 = random.pick(&[15_565, 12_288, 8192]);
            let mut pulses = [0; MAX_FRAME_LENGTH];
            let mut simd_pulses = [0; MAX_FRAME_LENGTH];
            nsq_del_dec_scalar(
                &config,
                &mut nsq,
                &mut indices,
                &x16,
                &mut pulses,
                &a_q12,
                &b_q14,
                &ar_q13,
                &harm_shape_gain_q14,
                &tilt_q14,
                &lf_shp_q14,
                &gains_q16,
                &pitch_l,
                lambda_q10,
                ltp_scale_q14,
            );
            nsq_del_dec_simd128(
                &config,
                &mut from_simd,
                &mut simd_indices,
                &x16,
                &mut simd_pulses,
                &a_q12,
                &b_q14,
                &ar_q13,
                &harm_shape_gain_q14,
                &tilt_q14,
                &lf_shp_q14,
                &gains_q16,
                &pitch_l,
                lambda_q10,
                ltp_scale_q14,
            );
            assert_eq!(simd_pulses, pulses, "{config:?}");
            assert_eq!(simd_indices.seed, indices.seed, "{config:?}");
            assert_eq!(from_simd.xq, nsq.xq, "{config:?}");
            assert_eq!(from_simd.s_ltp_shp_q14, nsq.s_ltp_shp_q14, "{config:?}");
            assert_eq!(from_simd.s_lpc_q14, nsq.s_lpc_q14, "{config:?}");
            assert_eq!(from_simd.s_ar2_q14, nsq.s_ar2_q14, "{config:?}");
            assert_eq!(from_simd.s_lf_ar_shp_q14, nsq.s_lf_ar_shp_q14, "{config:?}");
            assert_eq!(from_simd.s_diff_shp_q14, nsq.s_diff_shp_q14, "{config:?}");
            assert_eq!(from_simd.prev_gain_q16, nsq.prev_gain_q16, "{config:?}");
            assert_eq!(from_simd.lag_prev, nsq.lag_prev, "{config:?}");
        }
    }

    fn compare_all(limits: Limits) {
        let mut random = Random(4);
        for fs_khz in [8, 12, 16] {
            for shaping_order in (12..=MAX_SHAPE_LPC_ORDER).step_by(2) {
                for count in 1..=MAX_DEL_DEC_STATES {
                    for _ in 0..8 {
                        compare(&mut random, fs_khz, shaping_order, count, limits);
                    }
                }
            }
        }
    }

    #[test]
    fn quantizer_matches_the_scalar_one_on_speech_levels() {
        compare_all(SPEECH);
    }

    // The scalar code checks for overflow in debug builds, as C does not define it.
    #[cfg(not(debug_assertions))]
    #[test]
    fn quantizer_matches_the_scalar_one_where_sums_overflow() {
        compare_all(EXTREME);
    }
}
