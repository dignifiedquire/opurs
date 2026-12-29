//! Burg's method for LPC (Linear Predictive Coding) estimation.
//!
//! Computes LPC coefficients from input signal using Burg's algorithm,
//! which jointly minimizes forward and backward prediction error.
// Upstream C: `dnn/burg.c`

use crate::float;

/// The largest `subfr_length * nb_subfr`, (0.005 * 16000 + 16) * 4 = 384.
///
/// These are 4 subframes of 5 ms at 16 kHz, each with 16 preceding samples.
const MAX_FRAME_SIZE: usize = 384;
const SILK_MAX_ORDER_LPC: usize = 16;
/// Upstream defines this as the float `1e-5f`.
const FIND_LPC_COND_FAC: f32 = 1e-5;

/// Returns the sum of squares of an `f32` slice, with the result as `f64`.
// Upstream C: dnn/burg.c:silk_energy_FLP
fn energy(data: &[f32]) -> f64 {
    let mut result: f64 = 0.0;
    // 4x unrolled loop
    let chunks = data.chunks_exact(4);
    let remainder = chunks.remainder();
    for chunk in chunks {
        result += f64::from(chunk[0]) * f64::from(chunk[0])
            + f64::from(chunk[1]) * f64::from(chunk[1])
            + f64::from(chunk[2]) * f64::from(chunk[2])
            + f64::from(chunk[3]) * f64::from(chunk[3]);
    }
    for &x in remainder {
        result += f64::from(x) * f64::from(x);
    }
    #[cfg(feature = "assertions")]
    assert!(result >= 0.0);
    result
}

/// Returns the inner product of two `f32` slices, with the result as `f64`.
// Upstream C: dnn/burg.c:silk_inner_product_FLP
fn inner_product(data1: &[f32], data2: &[f32]) -> f64 {
    let n = data1.len().min(data2.len());
    let mut result: f64 = 0.0;
    // 4x unrolled loop
    let mut i = 0;
    while i + 3 < n {
        result += f64::from(data1[i]) * f64::from(data2[i])
            + f64::from(data1[i + 1]) * f64::from(data2[i + 1])
            + f64::from(data1[i + 2]) * f64::from(data2[i + 2])
            + f64::from(data1[i + 3]) * f64::from(data2[i + 3]);
        i += 4;
    }
    while i < n {
        result += f64::from(data1[i]) * f64::from(data2[i]);
        i += 1;
    }
    result
}

/// Computes `d` LPC coefficients with Burg's method, and returns the residual energy.
///
/// `x` holds `nb_subfr` subframes of `subfr_length` samples, and each one starts
/// with the `d` samples preceding it. The inverse prediction gain never falls
/// below `min_inv_gain`.
// Upstream C: dnn/burg.c:silk_burg_analysis
pub(crate) fn burg_analysis(
    a: &mut [f32],
    x: &[f32],
    min_inv_gain: f32,
    subfr_length: usize,
    nb_subfr: usize,
    d: usize,
) -> f32 {
    debug_assert!(subfr_length * nb_subfr <= MAX_FRAME_SIZE);
    debug_assert!(d <= SILK_MAX_ORDER_LPC);

    // Compute autocorrelations, added over subframes
    let mut c0 = energy(&x[..nb_subfr * subfr_length]);
    let mut c_first_row = [0.0f64; SILK_MAX_ORDER_LPC];
    for s in 0..nb_subfr {
        let x_ptr = &x[s * subfr_length..];
        for n in 1..d + 1 {
            c_first_row[n - 1] +=
                inner_product(&x_ptr[..subfr_length - n], &x_ptr[n..subfr_length]);
        }
    }
    let mut c_last_row = c_first_row;

    // Initialize
    let mut caf = [0.0f64; SILK_MAX_ORDER_LPC + 1];
    let mut cab = [0.0f64; SILK_MAX_ORDER_LPC + 1];
    caf[0] = c0 + f64::from(FIND_LPC_COND_FAC) * c0 + f64::from(1e-9f32);
    cab[0] = caf[0];
    let mut inv_gain: f64 = 1.0;
    let mut reached_max_gain = false;
    let mut af = [0.0f64; SILK_MAX_ORDER_LPC];

    for n in 0..d {
        // Update correlation matrices and C * Af / C * flipud(Af)
        for s in 0..nb_subfr {
            let x_ptr = &x[s * subfr_length..];
            let mut tmp1 = f64::from(x_ptr[n]);
            let mut tmp2 = f64::from(x_ptr[subfr_length - n - 1]);
            for k in 0..n {
                // Upstream multiplies these sample pairs in float.
                c_first_row[k] -= f64::from(x_ptr[n] * x_ptr[n - k - 1]);
                c_last_row[k] -=
                    f64::from(x_ptr[subfr_length - n - 1] * x_ptr[subfr_length - n + k]);
                let atmp = af[k];
                tmp1 += f64::from(x_ptr[n - k - 1]) * atmp;
                tmp2 += f64::from(x_ptr[subfr_length - n + k]) * atmp;
            }
            for k in 0..=n {
                caf[k] -= tmp1 * f64::from(x_ptr[n - k]);
                cab[k] -= tmp2 * f64::from(x_ptr[subfr_length - n + k - 1]);
            }
        }
        let mut tmp1 = c_first_row[n];
        let mut tmp2 = c_last_row[n];
        for k in 0..n {
            let atmp = af[k];
            tmp1 += c_last_row[n - k - 1] * atmp;
            tmp2 += c_first_row[n - k - 1] * atmp;
        }
        caf[n + 1] = tmp1;
        cab[n + 1] = tmp2;

        // Calculate nominator and denominator for reflection coefficient
        let mut num = cab[n + 1];
        let mut nrg_b = cab[0];
        let mut nrg_f = caf[0];
        for k in 0..n {
            let atmp = af[k];
            num += cab[n - k] * atmp;
            nrg_b += cab[k + 1] * atmp;
            nrg_f += caf[k + 1] * atmp;
        }
        #[cfg(feature = "assertions")]
        assert!(nrg_f > 0.0);
        #[cfg(feature = "assertions")]
        assert!(nrg_b > 0.0);

        // Calculate reflection coefficient
        let mut rc = -2.0 * num / (nrg_f + nrg_b);
        #[cfg(feature = "assertions")]
        assert!(rc > -1.0 && rc < 1.0);

        // Update inverse prediction gain
        let tmp1 = inv_gain * (1.0 - rc * rc);
        if tmp1 <= f64::from(min_inv_gain) {
            // Max prediction gain exceeded
            rc = float::sqrt(1.0 - f64::from(min_inv_gain) / inv_gain);
            // The root is positive, and the coefficient has the opposite sign of `num`.
            if num > 0.0 {
                rc = -rc;
            }
            inv_gain = f64::from(min_inv_gain);
            reached_max_gain = true;
        } else {
            inv_gain = tmp1;
        }

        // Update AR coefficients
        for k in 0..(n + 1) >> 1 {
            let t1 = af[k];
            let t2 = af[n - k - 1];
            af[k] = t1 + rc * t2;
            af[n - k - 1] = t2 + rc * t1;
        }
        af[n] = rc;

        if reached_max_gain {
            for coeff in af.iter_mut().take(d).skip(n + 1) {
                *coeff = 0.0;
            }
            break;
        }

        // Update C * Af and C * Ab
        for k in 0..=n + 1 {
            let t1 = caf[k];
            caf[k] += rc * cab[n + 1 - k];
            cab[n + 1 - k] += rc * t1;
        }
    }

    let nrg_f = if reached_max_gain {
        // Convert to float
        for k in 0..d {
            a[k] = -af[k] as f32;
        }
        // Subtract energy of preceding samples from C0
        for s in 0..nb_subfr {
            c0 -= energy(&x[s * subfr_length..s * subfr_length + d]);
        }
        // Approximate residual energy
        c0 * inv_gain
    } else {
        // Compute residual energy and store coefficients
        let mut nrg = caf[0];
        let mut tmp1 = 1.0f64;
        for k in 0..d {
            let atmp = af[k];
            nrg += caf[k + 1] * atmp;
            tmp1 += atmp * atmp;
            a[k] = -atmp as f32;
        }
        nrg - f64::from(FIND_LPC_COND_FAC) * c0 * tmp1
    };

    // Upstream converts to float before comparing, so a tiny negative energy stays -0.0.
    let nrg_f = nrg_f as f32;
    if 0.0 > nrg_f { 0.0 } else { nrg_f }
}

#[cfg(all(test, not(feature = "assertions")))]
mod tests {
    use super::*;

    #[test]
    fn silk_burg_analysis_accepts_nan_input() {
        let mut a = [0.0; SILK_MAX_ORDER_LPC];
        let mut x = [0.0; 160];
        x[10] = f32::NAN;
        burg_analysis(&mut a, &x, 1e-3, x.len(), 1, SILK_MAX_ORDER_LPC);
    }
}
