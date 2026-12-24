//! Resamplers for fixed ratios below 1.
//!
//! Upstream C: `silk/resampler_down2_3.c`
//! Upstream C: `silk/resampler_down2.c`
//! Upstream C: `silk/resampler_private_AR2.c`

use crate::silk::{
    fixed_point::{smlawb, smulwb},
    resampler::{
        RESAMPLER_MAX_BATCH_SIZE_IN,
        tables::{RESAMPLER_2_3_COEFS_LQ, RESAMPLER_DOWN2_0, RESAMPLER_DOWN2_1},
    },
};

const ORDER_FIR: usize = 4;

/// Downsamples by 2/3 with low quality.
///
/// `out` gets 2 samples for every 3 of `in_0`. `state` has the last 4 filtered
/// samples in Q8, and then the state of [`ar2`].
///
/// Upstream C: silk/resampler_down2_3.c:silk_resampler_down2_3
pub(crate) fn resampler_down2_3(state: &mut [i32; 6], mut out: &mut [i16], mut in_0: &[i16]) {
    let mut n_samples_in: usize;
    let mut res_q6: i32;
    let mut buf: [i32; RESAMPLER_MAX_BATCH_SIZE_IN + ORDER_FIR] =
        [0; RESAMPLER_MAX_BATCH_SIZE_IN + ORDER_FIR];

    let s = state;

    buf[..ORDER_FIR].copy_from_slice(&s[..ORDER_FIR]);

    loop {
        n_samples_in = in_0.len().min(RESAMPLER_MAX_BATCH_SIZE_IN);
        let [_, _, _, _, ar2_state @ ..] = &mut *s;
        ar2(
            ar2_state,
            &mut buf[ORDER_FIR..][..n_samples_in],
            &in_0[..n_samples_in],
            &RESAMPLER_2_3_COEFS_LQ,
        );
        let mut buf_ptr = buf.as_mut_slice();
        let mut counter = n_samples_in;
        while counter > 2 {
            res_q6 = smulwb(buf_ptr[0], i32::from(RESAMPLER_2_3_COEFS_LQ[2]));
            res_q6 = smlawb(res_q6, buf_ptr[1], i32::from(RESAMPLER_2_3_COEFS_LQ[3]));
            res_q6 = smlawb(res_q6, buf_ptr[2], i32::from(RESAMPLER_2_3_COEFS_LQ[5]));
            res_q6 = smlawb(res_q6, buf_ptr[3], i32::from(RESAMPLER_2_3_COEFS_LQ[4]));

            out[0] = (if (if 6 == 1 {
                (res_q6 >> 1) + (res_q6 & 1)
            } else {
                ((res_q6 >> (6 - 1)) + 1) >> 1
            }) > i32::from(i16::MAX)
            {
                i32::from(i16::MAX)
            } else if (if 6 == 1 {
                (res_q6 >> 1) + (res_q6 & 1)
            } else {
                ((res_q6 >> (6 - 1)) + 1) >> 1
            }) < i32::from(i16::MIN)
            {
                i32::from(i16::MIN)
            } else if 6 == 1 {
                (res_q6 >> 1) + (res_q6 & 1)
            } else {
                ((res_q6 >> (6 - 1)) + 1) >> 1
            }) as i16;
            out = &mut out[1..];

            res_q6 = smulwb(buf_ptr[1], i32::from(RESAMPLER_2_3_COEFS_LQ[4]));
            res_q6 = smlawb(res_q6, buf_ptr[2], i32::from(RESAMPLER_2_3_COEFS_LQ[5]));
            res_q6 = smlawb(res_q6, buf_ptr[3], i32::from(RESAMPLER_2_3_COEFS_LQ[3]));
            res_q6 = smlawb(res_q6, buf_ptr[4], i32::from(RESAMPLER_2_3_COEFS_LQ[2]));

            out[0] = (if (if 6 == 1 {
                (res_q6 >> 1) + (res_q6 & 1)
            } else {
                ((res_q6 >> (6 - 1)) + 1) >> 1
            }) > i32::from(i16::MAX)
            {
                i32::from(i16::MAX)
            } else if (if 6 == 1 {
                (res_q6 >> 1) + (res_q6 & 1)
            } else {
                ((res_q6 >> (6 - 1)) + 1) >> 1
            }) < i32::from(i16::MIN)
            {
                i32::from(i16::MIN)
            } else if 6 == 1 {
                (res_q6 >> 1) + (res_q6 & 1)
            } else {
                ((res_q6 >> (6 - 1)) + 1) >> 1
            }) as i16;
            out = &mut out[1..];

            buf_ptr = &mut buf_ptr[3..];
            counter -= 3;
        }

        in_0 = &in_0[n_samples_in..];
        if in_0.is_empty() {
            break;
        }

        buf.copy_within(n_samples_in..n_samples_in + ORDER_FIR, 0);
    }

    s[..ORDER_FIR].copy_from_slice(&buf[n_samples_in..][..ORDER_FIR]);
}

/// Downsamples by 2 with mediocre quality. The state `s` is in Q10.
///
/// Upstream C: silk/resampler_down2.c:silk_resampler_down2
pub(crate) fn resampler_down2(s: &mut [i32; 2], out: &mut [i16], in_0: &[i16]) {
    debug_assert_eq!(out.len() * 2, in_0.len());

    debug_assert!(i32::from(RESAMPLER_DOWN2_0) > 0);
    debug_assert!(i32::from(RESAMPLER_DOWN2_1) < 0);
    for k in 0..out.len() {
        let in32 = i32::from(in_0[2 * k]) << 10;
        let y = in32 - s[0];
        let x = smlawb(y, y, i32::from(RESAMPLER_DOWN2_1));
        let mut out32 = s[0] + x;
        s[0] = in32 + x;

        let in32 = i32::from(in_0[2 * k + 1]) << 10;
        let y = in32 - s[1];
        let x = smulwb(y, i32::from(RESAMPLER_DOWN2_0));
        out32 += s[1];
        out32 += x;
        s[1] = in32 + x;

        out[k] = (if (if 11 == 1 {
            (out32 >> 1) + (out32 & 1)
        } else {
            ((out32 >> (11 - 1)) + 1) >> 1
        }) > i32::from(i16::MAX)
        {
            i32::from(i16::MAX)
        } else if (if 11 == 1 {
            (out32 >> 1) + (out32 & 1)
        } else {
            ((out32 >> (11 - 1)) + 1) >> 1
        }) < i32::from(i16::MIN)
        {
            i32::from(i16::MIN)
        } else if 11 == 1 {
            (out32 >> 1) + (out32 & 1)
        } else {
            ((out32 >> (11 - 1)) + 1) >> 1
        }) as i16;
    }
}

/* Second Order AR filter with single delay elements */
/// Upstream C: silk/resampler_private_AR2.c:silk_resampler_private_AR2
pub(super) fn ar2(state: &mut [i32; 2], out_q8: &mut [i32], in_0: &[i16], a_q14: &[i16]) {
    assert_eq!(out_q8.len(), in_0.len());

    for k in 0..in_0.len() {
        let out32 = state[0] + (i32::from(in_0[k]) << 8);
        out_q8[k] = out32;

        let out32 = out32 << 2;
        state[0] = smlawb(state[1], out32, i32::from(a_q14[0]));
        state[1] = smulwb(out32, i32::from(a_q14[1]));
    }
}
