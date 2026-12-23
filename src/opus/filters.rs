//! High-pass filters of the encoder's input.
//!
//! Upstream C: `src/opus_encoder.c`

use crate::celt::math::VERY_SMALL;

/// Upstream C: src/opus_encoder.c:silk_biquad_res
fn silk_biquad_float(
    in_0: &[f32],
    b_q28: &[i32],
    a_q28: &[i32],
    s: &mut [f32],
    out: &mut [f32],
    len: i32,
    stride: i32,
) {
    let mut k: i32;
    let mut vout: f32;
    let mut inval: f32;
    let mut a: [f32; 2] = [0.; 2];
    let mut b: [f32; 3] = [0.; 3];
    a[0_usize] = a_q28[0] as f32 * (1.0f32 / ((1) << 28) as f32);
    a[1_usize] = a_q28[1] as f32 * (1.0f32 / ((1) << 28) as f32);
    b[0_usize] = b_q28[0] as f32 * (1.0f32 / ((1) << 28) as f32);
    b[1_usize] = b_q28[1] as f32 * (1.0f32 / ((1) << 28) as f32);
    b[2_usize] = b_q28[2] as f32 * (1.0f32 / ((1) << 28) as f32);
    k = 0;
    while k < len {
        inval = in_0[(k * stride) as usize];
        vout = s[0] + b[0_usize] * inval;
        s[0] = s[1] - vout * a[0_usize] + b[1_usize] * inval;
        s[1] = -vout * a[1_usize] + b[2_usize] * inval + VERY_SMALL;
        out[(k * stride) as usize] = vout;
        k += 1;
    }
}

/// Upstream C: src/opus_encoder.c:hp_cutoff
pub fn hp_cutoff(
    in_0: &[f32],
    cutoff_hz: i32,
    out: &mut [f32],
    hp_mem: &mut [f32],
    len: i32,
    channels: i32,
    fs: i32,
) {
    let mut b_q28: [i32; 3] = [0; 3];
    let mut a_q28: [i32; 2] = [0; 2];
    #[allow(clippy::approx_constant, reason = "C writes pi as 3.14159")]
    let pi_approx = 3.14159f64;
    let fc_q19: i32 =
        i32::from((1.5f64 * pi_approx / 1000_f64 * f64::from((1) << 19) + 0.5f64) as i32 as i16)
            * i32::from(cutoff_hz as i16)
            / (fs / 1000);
    let r_q28: i32 = (1.0f64 * f64::from((1) << 28) + 0.5f64) as i32
        - (0.92f64 * f64::from((1) << 9) + 0.5f64) as i32 * fc_q19;
    b_q28[0_usize] = r_q28;
    b_q28[1_usize] = ((-r_q28 as u32) << 1) as i32;
    b_q28[2_usize] = r_q28;
    let r_q22: i32 = r_q28 >> 6;
    a_q28[0_usize] = ((i64::from(r_q22)
        * i64::from(
            ((i64::from(fc_q19) * i64::from(fc_q19)) >> 16) as i32
                - (2.0f64 * f64::from((1) << 22) + 0.5f64) as i32,
        ))
        >> 16) as i32;
    a_q28[1_usize] = ((i64::from(r_q22) * i64::from(r_q22)) >> 16) as i32;
    silk_biquad_float(in_0, &b_q28, &a_q28, hp_mem, out, len, channels);
    if channels == 2 {
        silk_biquad_float(
            &in_0[1..],
            &b_q28,
            &a_q28,
            &mut hp_mem[2..],
            &mut out[1..],
            len,
            channels,
        );
    }
}

/// Upstream C: src/opus_encoder.c:dc_reject
pub fn dc_reject(
    in_0: &[f32],
    cutoff_hz: i32,
    out: &mut [f32],
    hp_mem: &mut [f32],
    len: i32,
    channels: i32,
    fs: i32,
) {
    let coef: f32 = 6.3f32 * cutoff_hz as f32 / fs as f32;
    let coef2: f32 = 1_f32 - coef;
    if channels == 2 {
        let mut m0: f32;
        let mut m2: f32;
        m0 = hp_mem[0];
        m2 = hp_mem[2];
        let (in_0, _) = in_0[..2 * len as usize].as_chunks::<2>();
        let (out, _) = out[..2 * len as usize].as_chunks_mut::<2>();
        for (out, &[x0, x1]) in out.iter_mut().zip(in_0) {
            *out = [x0 - m0, x1 - m2];
            m0 = coef * x0 + VERY_SMALL + coef2 * m0;
            m2 = coef * x1 + VERY_SMALL + coef2 * m2;
        }
        hp_mem[0] = m0;
        hp_mem[2] = m2;
    } else {
        let mut m0_0: f32 = hp_mem[0];
        for (out, &x) in out[..len as usize].iter_mut().zip(&in_0[..len as usize]) {
            *out = x - m0_0;
            m0_0 = coef * x + VERY_SMALL + coef2 * m0_0;
        }
        hp_mem[0] = m0_0;
    };
}
