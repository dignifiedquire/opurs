//! Vector quantization and PVQ rotation.
// Upstream C: `celt/vq.c`

#[cfg(feature = "qext")]
use crate::float;
use crate::{
    arch::Arch,
    celt::{
        arithmetic::Celt,
        bands::Spread,
        float_cast::floor_to_int,
        math::{EPSILON, atan2p_norm, cold_path, cos_norm, rsqrt, sqrt, udiv},
        pitch::inner_prod,
        pulses::{decode_pulses, encode_pulses},
        range_coder::RangeCoder,
    },
};

/// Values each PVQ search scratch array holds: the largest CELT band plus the SSE2 padding.
pub(crate) const PVQ_SCRATCH_LEN: usize = 176 + 3;

/// Scratch values a PVQ search needs. It writes them before it reads them.
pub(crate) const PVQ_SEARCH_SCRATCH_LEN: usize = 3 * PVQ_SCRATCH_LEN;

/// Rotation of a band by [`exp_rotation`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Rotation {
    /// Spreads the energy of a band before the pulse search.
    Forward,
    /// Undoes [`Rotation::Forward`] on the quantized band.
    Inverse,
}

/// Whether an encoder also computes the band a decoder reconstructs.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Resynthesis {
    Skip,
    Run,
}

/// The two vectors a coded angle lies between.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Split {
    /// The lower and the upper half of a band.
    Halves,
    /// The mid and the side of a band, computed from its left and right channel.
    Stereo,
}

/// Searches the pulse vector closest to `x` with the implementation for `arch`.
// Upstream C: celt/vq.h:op_pvq_search
#[cfg(feature = "simd")]
#[inline]
pub(crate) fn pvq_search(
    x: &mut [f32],
    iy: &mut [i32],
    k: i32,
    arch: Arch,
    scratch: &mut [f32],
) -> f32 {
    super::simd::pvq_search(x, iy, k, arch, scratch)
}

/// Searches the pulse vector closest to `x`.
// Upstream C: celt/vq.h:op_pvq_search
#[cfg(not(feature = "simd"))]
#[inline]
pub(crate) fn pvq_search(
    x: &mut [f32],
    iy: &mut [i32],
    k: i32,
    _arch: Arch,
    scratch: &mut [f32],
) -> f32 {
    pvq_search_scalar(x, iy, k, scratch)
}

/// Rotates all pairs of values `stride` apart by the angle with the cosine `c` and the sine `s`.
// Upstream C: celt/vq.c:exp_rotation1
fn exp_rotation1(x: &mut [f32], stride: usize, c: f32, s: f32) {
    let ms: f32 = -s;
    if stride == 1 {
        exp_rotation1_stride1(x, c, s, ms);
        return;
    }
    debug_assert!(2 * stride <= x.len());
    // Values `stride` apart form chains that do not affect each other. The loops follow one chain
    // at a time, so the value a step passes on stays in a register.
    for start in 0..stride {
        // Forward pass
        let mut i = start;
        let mut x1 = x[i];
        while i + stride < x.len() {
            let x2 = x[i + stride];
            x[i] = c * x1 + ms * x2;
            x1 = c * x2 + s * x1;
            i += stride;
        }
        x[i] = x1;
        // Backward pass, without the last value of the chain
        i -= stride;
        let mut x2 = x[i];
        while i >= stride {
            let x1 = x[i - stride];
            x[i] = c * x2 + s * x1;
            x2 = c * x1 + ms * x2;
            i -= stride;
        }
        x[i] = x2;
    }
}

/// Runs `exp_rotation1` with a stride of 1.
// Every step reads a value of the previous one. Keeping it in a register spares a round trip
// through memory.
#[inline]
fn exp_rotation1_stride1(x: &mut [f32], c: f32, s: f32, ms: f32) {
    let len = x.len();
    if len < 2 {
        return;
    }
    // Forward pass: step i writes x[i] for good and x[i + 1] for step i + 1 to read.
    let mut x1 = x[0];
    for i in 0..len - 1 {
        let x2 = x[i + 1];
        let next = c * x2 + s * x1;
        x[i] = c * x1 + ms * x2;
        x1 = next;
    }
    x[len - 1] = x1;
    // Backward pass: step i writes x[i + 1] for good and x[i] for step i - 1 to read.
    if len < 3 {
        return;
    }
    let mut x2 = x[len - 2];
    for i in (0..len - 2).rev() {
        let x1 = x[i];
        x[i + 1] = c * x2 + s * x1;
        x2 = c * x1 + ms * x2;
    }
    x[0] = x2;
}

/// Spreads the energy of a band over its bins, or undoes that.
///
/// `stride` is the number of short blocks, and each one is rotated on its own.
/// A band with at least half as many pulses `k` as bins stays unchanged.
// Upstream C: celt/vq.c:exp_rotation
#[inline(always)]
pub fn exp_rotation(x: &mut [f32], rotation: Rotation, stride: usize, k: i32, spread: Spread) {
    let mut stride2 = 0;
    let n = x.len() as i32;
    // Most bands end here at high bitrates, and a call would cost more than this check.
    if 2 * k >= n {
        return;
    }
    let factor = match spread {
        Spread::None => return,
        Spread::Light => 15,
        Spread::Normal => 10,
        Spread::Aggressive => 5,
    };
    let gain: f32 = 1.0f32 * n as f32 / (n + factor * k) as f32;
    let theta: f32 = 0.5f32 * (gain * gain);
    let c = cos_norm(theta);
    let s = cos_norm(1.0f32 - theta);
    let len = x.len();
    if len >= 8 * stride {
        stride2 = 1;
        // Equivalent to rounding `sqrt(len / stride)`.
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }
    let len = udiv(len as u32, stride as u32) as usize;
    for i in 0..stride {
        let sub = &mut x[i * len..][..len];
        if rotation == Rotation::Inverse {
            if stride2 != 0 {
                exp_rotation1(sub, stride2, s, c);
            }
            exp_rotation1(sub, 1, c, s);
        } else {
            exp_rotation1(sub, 1, c, -s);
            if stride2 != 0 {
                exp_rotation1(sub, stride2, s, -c);
            }
        }
    }
}

/// Normalizes the decoded integer PVQ codeword `iy` to a norm of `gain`.
///
/// `ryy` is the energy of `iy`, and `x` receives the result.
// Upstream C: celt/vq.c:normalise_residual
#[inline]
pub(crate) fn normalise_residual(iy: &[i32], x: &mut [f32], ryy: f32, gain: f32) {
    let g = rsqrt(ryy) * gain;
    for (x, &iy) in x.iter_mut().zip(iy) {
        *x = g * iy as f32;
    }
}

/// Returns a mask indicating which of the `b` blocks in the band received pulses.
///
/// The mask has a bit for each block, and is 1 for a single block.
// Upstream C: celt/vq.c:extract_collapse_mask
fn extract_collapse_mask(iy: &[i32], b: usize) -> u32 {
    if b <= 1 {
        return 1;
    }
    let n0 = udiv(iy.len() as u32, b as u32) as usize;
    let mut collapse_mask: u32 = 0;
    for i in 0..b {
        let mut tmp: u32 = 0;
        for &iy in &iy[i * n0..][..n0] {
            tmp |= iy as u32;
        }
        collapse_mask |= u32::from(tmp != 0) << i;
    }
    collapse_mask
}

/// Searches the pulse vector closest to `x`, and returns its energy.
///
/// `iy` receives `k` pulses with the signs of `x`. The contents of `x` are
/// lost.
// Upstream C: celt/vq.c:op_pvq_search_c
#[inline]
pub(crate) fn pvq_search_scalar(x: &mut [f32], iy: &mut [i32], k: i32, scratch: &mut [f32]) -> f32 {
    let mut sum: f32 = 0.0;
    let mut xy: f32;
    let mut yy: f32;
    let n = x.len();
    // Max CELT band size is 176.
    debug_assert!(n <= 176);
    // Pre-slice to hoist bounds checks out of the hot loops.
    let iy = &mut iy[..n];
    let (y, signx) = scratch.split_at_mut(PVQ_SCRATCH_LEN);
    let y = &mut y[..n];
    let signx: &mut [i32] = &mut bytemuck::cast_slice_mut(signx)[..n];

    for j in 0..n {
        signx[j] = i32::from(x[j] < 0.0);
        x[j] = x[j].abs();
        iy[j] = 0;
        y[j] = 0.0;
    }
    yy = 0.0;
    xy = 0.0;
    let mut pulses_left = k;
    if k > (n >> 1) as i32 {
        for xj in x.iter() {
            sum += xj;
        }
        // Infinity or NaN would give too many pulses, and NaN fails both comparisons. The sum of a
        // valid band is far below 64.
        if !(sum > EPSILON && sum < 64.0) {
            x[0] = 1.0;
            for xj in x[1..].iter_mut() {
                *xj = 0.0;
            }
            sum = 1.0;
        }
        // An offset below 1 never gives more than `k` pulses.
        let rcp: f32 = (k as f32 + 0.8f32) * (1.0f32 / sum);
        for j in 0..n {
            iy[j] = floor_to_int(rcp * x[j]);
            y[j] = iy[j] as f32;
            yy += y[j] * y[j];
            xy += x[j] * y[j];
            // Another pulse at `j` adds `2 * iy[j] + 1` to the energy, so `y` holds twice the
            // pulses from here on.
            y[j] *= 2.0;
            pulses_left -= iy[j];
        }
    }
    // This is only a safeguard, because the steps above leave fewer pulses.
    if pulses_left > n as i32 + 3 {
        let tmp: f32 = pulses_left as f32;
        yy += tmp * tmp;
        yy += tmp * y[0];
        iy[0] += pulses_left;
        pulses_left = 0;
    }
    for _i in 0..pulses_left {
        let mut best_id: usize = 0;
        let mut best_num: f32;
        let mut best_den: f32;
        yy += 1.0;
        let rxy = xy + x[0];
        let ryy = yy + y[0];
        // The best position maximizes `rxy / sqrt(ryy)`. Both are positive, so their squares have
        // the same order.
        best_den = ryy;
        best_num = rxy * rxy;
        for j in 1..n {
            let rxy = xy + x[j];
            let ryy = yy + y[j];
            let rxy2 = rxy * rxy;
            // Upstream marks the update `opus_unlikely`, so it stays a rarely taken branch. As a
            // conditional select it would chain every iteration to the previous one's best values.
            if best_den * rxy2 > ryy * best_num {
                cold_path();
                best_den = ryy;
                best_num = rxy2;
                best_id = j;
            }
        }
        xy += x[best_id];
        yy += y[best_id];
        y[best_id] += 2.0;
        iy[best_id] += 1;
    }
    for j in 0..n {
        iy[j] = (iy[j] ^ -signx[j]) + signx[j];
    }
    yy
}

// ---------------------------------------------------------------------------
// QEXT PVQ extensions: upsampled search, refinement, cubic quantization
// ---------------------------------------------------------------------------

/// Searches `k` pulses and `up * k` pulses for a band with two samples.
///
/// Returns the energy of `up_iy`, and the refinement to code for it.
// Upstream C: celt/vq.c:op_pvq_search_N2
#[cfg(feature = "qext")]
fn pvq_search_n2(x: &[f32], iy: &mut [i32], up_iy: &mut [i32], k: i32, up: i32) -> (f32, i32) {
    let sum = x[0].abs() + x[1].abs();
    if sum < EPSILON {
        iy[0] = k;
        up_iy[0] = up * k;
        iy[1] = 0;
        up_iy[1] = 0;
        return (k as f32 * k as f32 * up as f32 * up as f32, 0);
    }
    let rcp_sum = 1.0f32 / sum;
    iy[0] = floor_to_int(0.5 + k as f32 * x[0] * rcp_sum);
    up_iy[0] = floor_to_int(0.5 + (up * k) as f32 * x[0] * rcp_sum);
    // The refinement is coded as one of `up` values, so its magnitude is at most `(up - 1) / 2`.
    up_iy[0] = (up * iy[0] - (up - 1) / 2).max((up * iy[0] + (up - 1) / 2).min(up_iy[0]));
    let offset = up_iy[0] - up * iy[0];
    iy[1] = k - iy[0].abs();
    up_iy[1] = up * k - up_iy[0].abs();
    let refine = if x[1] < 0.0 {
        iy[1] = -iy[1];
        up_iy[1] = -up_iy[1];
        -offset
    } else {
        offset
    };
    // `opus_val64` is a float in the float build.
    let yy = up_iy[0] as f32 * up_iy[0] as f32 + up_iy[1] as f32 * up_iy[1] as f32;
    (yy, refine)
}

/// Rounds `k * xn` to integers with the sum `k`, and returns whether that failed.
///
/// `xn` holds absolute values with the sum 1. Every result is less than `up`
/// away from `up * iy0`. `iy0` is `None` where upstream passes `iy` as its own
/// reference.
// Upstream C: celt/vq.c:op_pvq_refine
#[cfg(feature = "qext")]
fn pvq_refine(
    xn: &[f32],
    iy: &mut [i32],
    iy0: Option<&[i32]>,
    k: i32,
    up: i32,
    margin: i32,
) -> bool {
    let mut rounding = [0.0f32; PVQ_SCRATCH_LEN];
    let rounding = &mut rounding[..xn.len()];
    // `iy` can be longer than the band, and holds pulses of other bands behind it.
    let iy = &mut iy[..xn.len()];
    let mut iysum: i32 = 0;

    for ((&x_n, iy_i), rounding_i) in xn.iter().zip(iy.iter_mut()).zip(rounding.iter_mut()) {
        // The float build's `SHL32` does not shift, so `tmp` is `k * xn[i]` in pulses, and the
        // rounding adds the double `.5`.
        let tmp = k as f32 * x_n;
        *iy_i = float::floor(0.5 + f64::from(tmp)) as i32;
        *rounding_i = tmp - *iy_i as f32;
    }
    if let Some(iy0) = iy0 {
        for (iy_i, &iy0_i) in iy.iter_mut().zip(iy0.iter()) {
            *iy_i = (up * iy0_i + up - 1).min((up * iy0_i - up + 1).max(*iy_i));
        }
    }
    iysum += iy.iter().sum::<i32>();
    if (iysum - k).abs() > 32 {
        return true; // failed
    }
    let dir: i32 = if iysum < k { 1 } else { -1 };
    while iysum != k {
        let mut roundval: f32 = -1000000.0 * dir as f32;
        let mut roundpos: usize = 0;
        for (i, &rounding_i) in rounding.iter().enumerate() {
            // Where `iy0` is `iy` itself, the distance is always 0.
            let base = iy0.map_or(iy[i], |iy0| iy0[i]);
            if (rounding_i - roundval) * dir as f32 > 0.0
                && (iy[i] - up * base).abs() < (margin - 1)
                && !(dir == -1 && iy[i] == 0)
            {
                roundval = rounding_i;
                roundpos = i;
            }
        }
        iy[roundpos] += dir;
        rounding[roundpos] -= dir as f32;
        iysum += dir;
    }
    false // success
}

/// Searches `k` pulses and `up * k` pulses for a band, and returns the energy of `up_iy`.
///
/// `refine` receives `up_iy - up * iy`.
// Upstream C: celt/vq.c:op_pvq_search_extra
#[cfg(feature = "qext")]
fn pvq_search_extra(
    x: &[f32],
    iy: &mut [i32],
    up_iy: &mut [i32],
    k: i32,
    up: i32,
    refine: &mut [i32],
) -> f32 {
    let mut failed = false;
    let n = x.len();

    let sum: f32 = x.iter().map(|x| x.abs()).sum();
    let mut xn = [0.0f32; PVQ_SCRATCH_LEN];
    let xn = &mut xn[..n];
    if sum < EPSILON {
        failed = true;
    } else {
        let rcp_sum = 1.0f32 / sum;
        for (x_n, x_i) in xn.iter_mut().zip(x.iter()) {
            *x_n = x_i.abs() * rcp_sum;
        }
    }
    // Upstream refines `iy` against itself, then `up_iy` against the refined `iy`.
    failed = failed || pvq_refine(xn, iy, None, k, 1, k + 1);
    failed = failed || pvq_refine(xn, up_iy, Some(&iy[..n]), up * k, up, up);
    if failed {
        iy[0] = k;
        iy[1..].fill(0);
        up_iy[0] = up * k;
        up_iy[1..].fill(0);
    }
    // `opus_val64` is a float in the float build.
    let mut yy: f32 = 0.0;
    for (((&x_i, iy_i), up_iy_i), refine_i) in x
        .iter()
        .zip(iy.iter_mut())
        .zip(up_iy.iter_mut())
        .zip(refine.iter_mut())
    {
        yy += *up_iy_i as f32 * *up_iy_i as f32;
        if x_i < 0.0 {
            *iy_i = -*iy_i;
            *up_iy_i = -*up_iy_i;
        }
        *refine_i = *up_iy_i - up * *iy_i;
    }
    yy
}

impl RangeCoder<'_> {
    /// Encodes the difference between a fine pulse count and `up` times the coarse one.
    ///
    /// This takes advantage of the fact that "large" refine values are much
    /// less likely than smaller ones. A flag with a probability of
    /// `2^-large_logp` marks a magnitude above `up / 2`, and `extra_bits` bits
    /// follow in both cases.
    // Upstream C: celt/vq.c:ec_enc_refine
    #[cfg(feature = "qext")]
    fn encode_refinement(&mut self, refine: i32, up: i32, extra_bits: i32, large_logp: u32) {
        // A second call of `abs` can become a branch on the sign, and the sign is random.
        let magnitude = refine.abs();
        // Both forms can hold `up / 2 + 1`, and the small one has a shorter code.
        let large = magnitude > up / 2 && refine != up / 2 + 1;
        self.encode_bit_logp(large, large_logp);
        if large {
            self.encode_bits(u32::from(refine < 0), 1);
            self.encode_bits((magnitude - up / 2 - 1) as u32, extra_bits as u32 - 1);
        } else {
            self.encode_bits((refine + up / 2) as u32, extra_bits as u32);
        }
    }

    /// Decodes a value coded by [`Self::encode_refinement`].
    // Upstream C: celt/vq.c:ec_dec_refine
    #[cfg(feature = "qext")]
    fn decode_refinement(&mut self, up: i32, extra_bits: i32, large_logp: u32) -> i32 {
        if self.decode_bit_logp(large_logp) {
            let sign = self.decode_bits(1);
            let mut refine = self.decode_bits(extra_bits as u32 - 1) as i32 + up / 2 + 1;
            if sign != 0 {
                refine = -refine;
            }
            refine
        } else {
            self.decode_bits(extra_bits as u32) as i32 - up / 2
        }
    }
}

/// Writes the unit vector of a cube point to `x`, scaled by `gain`.
///
/// The point has the coordinate `face_value` at index `face`, either `k` or `-k`.
// Upstream C: celt/vq.c:cubic_synthesis
#[cfg(feature = "qext")]
fn cubic_synthesis(x: &mut [f32], iy: &[i32], k: i32, face: usize, face_value: f32, gain: f32) {
    for (x_i, &iy_i) in x.iter_mut().zip(iy) {
        *x_i = (1 + 2 * iy_i) as f32 - k as f32;
    }
    x[face] = face_value;
    let sum: f32 = x.iter().map(|x| x * x).sum();
    // Match upstream float path semantics: C computes `1.f/sqrt(sum)` with `sqrt`
    // operating in double precision before rounding back to float.
    let mag = (1.0f64 / float::sqrt(f64::from(sum))) as f32;
    for x_i in x.iter_mut() {
        *x_i *= mag * gain;
    }
}

/// Encodes a band as a point on the surface of a cube, and returns the collapse mask.
///
/// The largest value selects the face, and each of the others takes `res` bits.
/// With [`Resynthesis::Run`], `x` becomes the decoded band with a norm of
/// `gain`.
// Upstream C: celt/vq.c:cubic_quant
#[cfg(feature = "qext")]
pub(crate) fn cubic_quant(
    x: &mut [f32],
    res: i32,
    b: usize,
    enc: &mut RangeCoder<'_>,
    gain: f32,
    resynth: Resynthesis,
) -> u32 {
    let n = x.len();
    let mut k = 1 << res;
    // An odd number of steps includes 0, so silence before a transient stays silent.
    if b != 1 {
        k = 1.max(k - 1);
    }
    if k == 1 {
        if resynth == Resynthesis::Run {
            x.fill(0.0);
        }
        return 0;
    }
    let mut face: usize = 0;
    let mut faceval: f32 = -1.0;
    for (i, &x_i) in x.iter().enumerate() {
        if x_i.abs() > faceval {
            faceval = x_i.abs();
            face = i;
        }
    }
    let sign = x[face] < 0.0;
    enc.encode_uint(face as u32, n as u32);
    enc.encode_bits(u32::from(sign), 1);
    let norm = 0.5 * k as f32 / (faceval + EPSILON);
    let mut iy = [0i32; PVQ_SCRATCH_LEN];
    let iy = &mut iy[..n];
    for (iy_i, &x_i) in iy.iter_mut().zip(x.iter()) {
        *iy_i = (k - 1).min(floor_to_int((x_i + faceval) * norm));
    }
    for (i, &iy_i) in iy.iter().enumerate() {
        if i != face {
            enc.encode_bits(iy_i as u32, res as u32);
        }
    }
    if resynth == Resynthesis::Run {
        let face_value = if sign { -(k as f32) } else { k as f32 };
        cubic_synthesis(x, iy, k, face, face_value, gain);
    }
    (1u32 << b) - 1
}

/// Decodes a band coded by [`cubic_quant`], and returns the collapse mask.
// Upstream C: celt/vq.c:cubic_unquant
#[cfg(feature = "qext")]
pub(crate) fn cubic_unquant(
    x: &mut [f32],
    res: i32,
    b: usize,
    dec: &mut RangeCoder<'_>,
    gain: f32,
) -> u32 {
    let n = x.len();
    let mut k = 1 << res;
    if b != 1 {
        k = 1.max(k - 1);
    }
    if k == 1 {
        x.fill(0.0);
        return 0;
    }
    let face = dec.decode_uint(n as u32) as usize;
    let sign = dec.decode_bits(1) != 0;
    let mut iy = [0i32; PVQ_SCRATCH_LEN];
    let iy = &mut iy[..n];
    for (i, iy_i) in iy.iter_mut().enumerate() {
        if i != face {
            *iy_i = dec.decode_bits(res as u32) as i32;
        }
    }
    iy[face] = 0;
    let face_value = if sign { -(k as f32) } else { k as f32 };
    cubic_synthesis(x, iy, k, face, face_value, gain);
    (1u32 << b) - 1
}

/// Codes `k` pulses in the main stream and their refinement in the quality extension.
///
/// The result and the other parameters are those of [`alg_quant`], but `x` stays rotated.
// Upstream C: celt/vq.c:alg_quant
#[cfg(feature = "qext")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn quant_refined(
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
    let n = x.len();
    let up = (1 << extra_bits) - 1;
    if n == 2 {
        let mut up_iy = [0i32; 2];
        let (yy, refine) = pvq_search_n2(x, iy, &mut up_iy, k, up);
        let collapse_mask = extract_collapse_mask(&up_iy, b);
        encode_pulses(&iy[..n], k, enc);
        ext_enc.encode_uint((refine + (up - 1) / 2) as u32, up as u32);
        if resynth == Resynthesis::Run {
            normalise_residual(&up_iy, x, yy, gain);
        }
        collapse_mask
    } else {
        let mut up_iy = [0i32; PVQ_SCRATCH_LEN];
        let up_iy = &mut up_iy[..n];
        let mut refine = [0i32; PVQ_SCRATCH_LEN];
        let refine = &mut refine[..n];
        let yy = pvq_search_extra(x, iy, up_iy, k, up, refine);
        let collapse_mask = extract_collapse_mask(up_iy, b);
        encode_pulses(&iy[..n], k, enc);
        let bits_left = ext_enc.buffer_bits() - ext_enc.tell();
        let large_logp = if bits_left > (n as i32 - 1) * (extra_bits + 3) + 1 {
            3
        } else {
            1
        };
        for &refine_i in refine.iter().take(n - 1) {
            ext_enc.encode_refinement(refine_i, up, extra_bits, large_logp);
        }
        if iy[n - 1] == 0 {
            ext_enc.encode_bits(u32::from(up_iy[n - 1] < 0), 1);
        }
        if resynth == Resynthesis::Run {
            normalise_residual(up_iy, x, yy, gain);
        }
        collapse_mask
    }
}

/// Encodes a band with the algebraic pulse-vector quantizer, using `k` pulses.
///
/// This returns a mask indicating which of the `b` blocks in the band received
/// pulses.
///
/// With [`Resynthesis::Run`], the signal `x` is replaced by a combination of
/// pulses such that its norm is equal to `gain`. Its contents are lost in any
/// case. `iy` is scratch of at least `n + 3` values.
// Upstream C: celt/vq.c:alg_quant
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn alg_quant<A: Celt>(
    x: &mut [A::Val32],
    iy: &mut [i32],
    search: &mut [A::Val32],
    k: i32,
    spread: Spread,
    b: usize,
    enc: &mut RangeCoder<'_>,
    gain: A::Val32,
    resynth: Resynthesis,
    arch: Arch,
    #[cfg(feature = "qext")] ext_enc: &mut RangeCoder<'_>,
    #[cfg(feature = "qext")] extra_bits: i32,
) -> u32 {
    let n = x.len();
    debug_assert!(k > 0);
    debug_assert!(n > 1);
    // The SSE2 search writes groups of 4 pulses.
    debug_assert!(n + 3 <= iy.len());
    A::exp_rotation(x, Rotation::Forward, b, k, spread);

    #[cfg(feature = "qext")]
    if extra_bits >= 2 {
        let collapse_mask = A::quant_refined(x, iy, k, b, enc, gain, resynth, ext_enc, extra_bits);
        if resynth == Resynthesis::Run {
            A::exp_rotation(x, Rotation::Inverse, b, k, spread);
        }
        return collapse_mask;
    }

    let yy = A::pvq_search(x, iy, k, arch, search);
    let collapse_mask = extract_collapse_mask(&iy[..n], b);
    encode_pulses(&iy[..n], k, enc);
    if resynth == Resynthesis::Run {
        A::normalise_residual(iy, x, yy, gain);
        A::exp_rotation(x, Rotation::Inverse, b, k, spread);
    }
    collapse_mask
}

/// Decodes the refinement of the `k` pulses in `iy`, and normalizes the result to `x`.
// Upstream C: celt/vq.c:alg_unquant
#[cfg(feature = "qext")]
pub(crate) fn unquant_refined(
    x: &mut [f32],
    iy: &mut [i32],
    k: i32,
    gain: f32,
    ext_dec: &mut RangeCoder<'_>,
    extra_bits: i32,
) {
    let n = iy.len();
    let up = (1 << extra_bits) - 1;
    let ryy = if n == 2 {
        let refine = ext_dec.decode_uint(up as u32) as i32 - (up - 1) / 2;
        iy[0] *= up;
        iy[1] *= up;
        if iy[1] == 0 {
            iy[1] = if iy[0] > 0 { -refine } else { refine };
            iy[0] += if i64::from(refine) * i64::from(iy[0]) > 0 {
                -refine
            } else {
                refine
            };
        } else if iy[1] > 0 {
            iy[0] += refine;
            iy[1] -= refine * if iy[0] > 0 { 1 } else { -1 };
        } else {
            iy[0] -= refine;
            iy[1] -= refine * if iy[0] > 0 { 1 } else { -1 };
        }
        iy[0] as f32 * iy[0] as f32 + iy[1] as f32 * iy[1] as f32
    } else {
        let bits_left = ext_dec.buffer_bits() - ext_dec.tell();
        let large_logp = if bits_left > (n as i32 - 1) * (extra_bits + 3) + 1 {
            3
        } else {
            1
        };
        let mut refine = [0i32; PVQ_SCRATCH_LEN];
        let refine = &mut refine[..n];
        for refine_i in refine.iter_mut().take(n - 1) {
            *refine_i = ext_dec.decode_refinement(up, extra_bits, large_logp);
        }
        let sign = if iy[n - 1] == 0 {
            ext_dec.decode_bits(1) != 0
        } else {
            iy[n - 1] < 0
        };
        for (iy_i, &refine_i) in iy.iter_mut().zip(refine.iter()).take(n - 1) {
            *iy_i = *iy_i * up + refine_i;
        }
        iy[n - 1] = up * k;
        let tail_abs_sum: i32 = iy.iter().take(n - 1).map(|v| v.abs()).sum();
        iy[n - 1] -= tail_abs_sum;
        if sign {
            iy[n - 1] = -iy[n - 1];
        }
        let mut yy64: f32 = 0.0;
        for iy_i in iy.iter().take(n) {
            yy64 += *iy_i as f32 * *iy_i as f32;
        }
        yy64
    };
    normalise_residual(iy, x, ryy, gain);
}

/// Decodes the pulse vector of [`alg_quant`] to produce the final normalized signal in the band.
///
/// The norm of `x` becomes `gain`. This returns a mask indicating which of the
/// `b` blocks in the band received pulses. `iy` is scratch of at least `n`
/// values, overwritten with the decoded pulses.
// Upstream C: celt/vq.c:alg_unquant
#[inline]
pub(crate) fn alg_unquant<A: Celt>(
    x: &mut [A::Val32],
    iy: &mut [i32],
    k: i32,
    spread: Spread,
    b: usize,
    dec: &mut RangeCoder<'_>,
    gain: A::Val32,
    #[cfg(feature = "qext")] ext_dec: &mut RangeCoder<'_>,
    #[cfg(feature = "qext")] extra_bits: i32,
) -> u32 {
    let n = x.len();
    debug_assert!(k > 0);
    debug_assert!(n > 1);
    let ryy = A::pulse_energy(decode_pulses(&mut iy[..n], k, dec));
    #[cfg(feature = "qext")]
    if extra_bits >= 2 {
        A::unquant_refined(x, &mut iy[..n], k, gain, ext_dec, extra_bits);
    } else {
        A::normalise_residual(iy, x, ryy, gain);
    }
    #[cfg(not(feature = "qext"))]
    A::normalise_residual(iy, x, ryy, gain);
    A::exp_rotation(x, Rotation::Inverse, b, k, spread);
    extract_collapse_mask(&iy[..n], b)
}

/// Scales `x` to a norm of `gain`.
// Upstream C: celt/vq.c:renormalise_vector
#[inline]
pub(crate) fn renormalise_vector(x: &mut [f32], gain: f32, _arch: Arch) {
    let energy = EPSILON + inner_prod(x, x, x.len(), _arch);
    let g = rsqrt(energy) * gain;
    for xi in x.iter_mut() {
        *xi *= g;
    }
}

/// Returns the angle between two vectors in Q30.
///
/// It goes from 0 for a silent second vector to 2^30 for a silent first one.
// Upstream C: celt/vq.c:stereo_itheta
#[inline(never)]
#[must_use]
pub(crate) fn stereo_itheta(x: &[f32], y: &[f32], split: Split, _arch: Arch) -> i32 {
    let mut emid: f32 = 0.0;
    let mut eside: f32 = 0.0;
    let n = x.len();
    let y = &y[..n];
    if split == Split::Stereo {
        for i in 0..n {
            let m = x[i] + y[i];
            let s = x[i] - y[i];
            emid += m * m;
            eside += s * s;
        }
    } else {
        emid += inner_prod(x, x, n, _arch);
        eside += inner_prod(y, y, n, _arch);
    }
    let mid = sqrt(emid);
    let side = sqrt(eside);
    floor_to_int(0.5f32 + 65536.0 * 16384.0 * atan2p_norm(side, mid))
}

#[cfg(all(test, feature = "qext"))]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    #[test]
    fn rotation_by_chains_equals_rotation_by_pairs() {
        let (c, s) = (0.8, 0.6);
        for len in 8..=64 {
            for stride in 1..=len / 2 {
                let mut chains: Vec<f32> = (0..len).map(|i| (1.7 * i as f32).sin()).collect();
                let mut pairs = chains.clone();
                for i in (0..len - stride).chain((0..len - 2 * stride).rev()) {
                    let (x1, x2) = (pairs[i], pairs[i + stride]);
                    pairs[i + stride] = c * x2 + s * x1;
                    pairs[i] = c * x1 - s * x2;
                }
                exp_rotation1(&mut chains, stride, c, s);
                assert_eq!(chains, pairs, "length {len}, stride {stride}");
            }
        }
    }

    #[test]
    fn refine_rounds_halves_in_double_as_upstream_does() {
        let mut iy = [0i32; 3];
        let failed = pvq_refine(&[0.49999997, 0.49999997, 6e-8], &mut iy, None, 1, 1, 2);
        assert!(!failed);
        assert_eq!(iy, [1, 0, 0]);
    }

    #[test]
    fn search_extra_sums_energy_in_float_as_upstream_does() {
        let x = [0.44199997, 0.545, 0.268, -0.12500001, -0.20200002];
        let mut iy = [0i32; 5];
        let mut up_iy = [0i32; 5];
        let mut refine = [0i32; 5];
        let yy = pvq_search_extra(&x, &mut iy, &mut up_iy, 5, 2047, &mut refine);
        assert_eq!(up_iy, [2859, 3526, 1734, -809, -1307]);
        assert_eq!(yy, 25976040.0);
    }
}
