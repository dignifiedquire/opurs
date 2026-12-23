//! Excitation pulses in the bitstream.
//!
//! Upstream C: `silk/encode_pulses.c`
//! Upstream C: `silk/decode_pulses.c`
//! Upstream C: `silk/shell_coder.c`
//! Upstream C: `silk/code_signs.c`
//! Upstream C: `silk/tables_pulses_per_block.c`

#![forbid(unsafe_code)]

use std::{cmp, iter};

use crate::{
    celt::{
        entdec::{EcDec, ec_dec_icdf},
        entenc::{EcEnc, ec_enc_icdf},
    },
    silk::constants::{MAX_FRAME_LENGTH, N_RATE_LEVELS, SHELL_CODEC_FRAME_LENGTH, SILK_MAX_PULSES},
};

pub(crate) const SILK_LSB_ICDF: [u8; 2] = [120, 0];

pub(crate) const SILK_MAX_PULSES_TABLE: [u8; 4] = [8, 10, 12, 16];

pub(crate) const SILK_PULSES_PER_BLOCK_ICDF: [[u8; SILK_MAX_PULSES + 2]; N_RATE_LEVELS] = [
    [
        125, 51, 26, 18, 15, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    ],
    [
        198, 105, 45, 22, 15, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    ],
    [
        213, 162, 116, 83, 59, 43, 32, 24, 18, 15, 12, 9, 7, 6, 5, 3, 2, 0,
    ],
    [
        239, 187, 116, 59, 28, 16, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    ],
    [
        250, 229, 188, 135, 86, 51, 30, 19, 13, 10, 8, 6, 5, 4, 3, 2, 1, 0,
    ],
    [
        249, 235, 213, 185, 156, 128, 103, 83, 66, 53, 42, 33, 26, 21, 17, 13, 10, 0,
    ],
    [
        254, 249, 235, 206, 164, 118, 77, 46, 27, 16, 10, 7, 5, 4, 3, 2, 1, 0,
    ],
    [
        255, 253, 249, 239, 220, 191, 156, 119, 85, 57, 37, 23, 15, 10, 6, 4, 2, 0,
    ],
    [
        255, 253, 251, 246, 237, 223, 203, 179, 152, 124, 98, 75, 55, 40, 29, 21, 15, 0,
    ],
    [
        255, 254, 253, 247, 220, 162, 106, 67, 42, 28, 18, 12, 9, 6, 4, 3, 2, 0,
    ],
];

pub(crate) const SILK_PULSES_PER_BLOCK_BITS_Q5: [[u8; SILK_MAX_PULSES + 2]; N_RATE_LEVELS - 1] = [
    [
        31, 57, 107, 160, 205, 205, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    ],
    [
        69, 47, 67, 111, 166, 205, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    ],
    [
        82, 74, 79, 95, 109, 128, 145, 160, 173, 205, 205, 205, 224, 255, 255, 224, 255, 224,
    ],
    [
        125, 74, 59, 69, 97, 141, 182, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    ],
    [
        173, 115, 85, 73, 76, 92, 115, 145, 173, 205, 224, 224, 255, 255, 255, 255, 255, 255,
    ],
    [
        166, 134, 113, 102, 101, 102, 107, 118, 125, 138, 145, 155, 166, 182, 192, 192, 205, 150,
    ],
    [
        224, 182, 134, 101, 83, 79, 85, 97, 120, 145, 173, 205, 224, 255, 255, 255, 255, 255,
    ],
    [
        255, 224, 192, 150, 120, 101, 92, 89, 93, 102, 118, 134, 160, 182, 192, 224, 224, 224,
    ],
    [
        255, 224, 224, 182, 155, 134, 118, 109, 104, 102, 106, 111, 118, 131, 145, 160, 173, 131,
    ],
];

pub(crate) const SILK_RATE_LEVELS_ICDF: [[u8; N_RATE_LEVELS - 1]; 2] = [
    [241, 190, 178, 132, 87, 74, 41, 14, 0],
    [223, 193, 157, 140, 106, 57, 39, 18, 0],
];

pub(crate) const SILK_RATE_LEVELS_BITS_Q5: [[u8; N_RATE_LEVELS - 1]; 2] = [
    [131, 74, 141, 79, 80, 138, 95, 104, 134],
    [95, 99, 91, 125, 93, 76, 123, 115, 123],
];

pub(crate) const SILK_SHELL_CODE_TABLE0: [u8; 152] = [
    128, 0, 214, 42, 0, 235, 128, 21, 0, 244, 184, 72, 11, 0, 248, 214, 128, 42, 7, 0, 248, 225,
    170, 80, 25, 5, 0, 251, 236, 198, 126, 54, 18, 3, 0, 250, 238, 211, 159, 82, 35, 15, 5, 0, 250,
    231, 203, 168, 128, 88, 53, 25, 6, 0, 252, 238, 216, 185, 148, 108, 71, 40, 18, 4, 0, 253, 243,
    225, 199, 166, 128, 90, 57, 31, 13, 3, 0, 254, 246, 233, 212, 183, 147, 109, 73, 44, 23, 10, 2,
    0, 255, 250, 240, 223, 198, 166, 128, 90, 58, 33, 16, 6, 1, 0, 255, 251, 244, 231, 210, 181,
    146, 110, 75, 46, 25, 12, 5, 1, 0, 255, 253, 248, 238, 221, 196, 164, 128, 92, 60, 35, 18, 8,
    3, 1, 0, 255, 253, 249, 242, 229, 208, 180, 146, 110, 76, 48, 27, 14, 7, 3, 1, 0,
];

pub(crate) const SILK_SHELL_CODE_TABLE1: [u8; 152] = [
    129, 0, 207, 50, 0, 236, 129, 20, 0, 245, 185, 72, 10, 0, 249, 213, 129, 42, 6, 0, 250, 226,
    169, 87, 27, 4, 0, 251, 233, 194, 130, 62, 20, 4, 0, 250, 236, 207, 160, 99, 47, 17, 3, 0, 255,
    240, 217, 182, 131, 81, 41, 11, 1, 0, 255, 254, 233, 201, 159, 107, 61, 20, 2, 1, 0, 255, 249,
    233, 206, 170, 128, 86, 50, 23, 7, 1, 0, 255, 250, 238, 217, 186, 148, 108, 70, 39, 18, 6, 1,
    0, 255, 252, 243, 226, 200, 166, 128, 90, 56, 30, 13, 4, 1, 0, 255, 252, 245, 231, 209, 180,
    146, 110, 76, 47, 25, 11, 4, 1, 0, 255, 253, 248, 237, 219, 194, 163, 128, 93, 62, 37, 19, 8,
    3, 1, 0, 255, 254, 250, 241, 226, 205, 177, 145, 111, 79, 51, 30, 15, 6, 2, 1, 0,
];

pub(crate) const SILK_SHELL_CODE_TABLE2: [u8; 152] = [
    129, 0, 203, 54, 0, 234, 129, 23, 0, 245, 184, 73, 10, 0, 250, 215, 129, 41, 5, 0, 252, 232,
    173, 86, 24, 3, 0, 253, 240, 200, 129, 56, 15, 2, 0, 253, 244, 217, 164, 94, 38, 10, 1, 0, 253,
    245, 226, 189, 132, 71, 27, 7, 1, 0, 253, 246, 231, 203, 159, 105, 56, 23, 6, 1, 0, 255, 248,
    235, 213, 179, 133, 85, 47, 19, 5, 1, 0, 255, 254, 243, 221, 194, 159, 117, 70, 37, 12, 2, 1,
    0, 255, 254, 248, 234, 208, 171, 128, 85, 48, 22, 8, 2, 1, 0, 255, 254, 250, 240, 220, 189,
    149, 107, 67, 36, 16, 6, 2, 1, 0, 255, 254, 251, 243, 227, 201, 166, 128, 90, 55, 29, 13, 5, 2,
    1, 0, 255, 254, 252, 246, 234, 213, 183, 147, 109, 73, 43, 22, 10, 4, 2, 1, 0,
];

pub(crate) const SILK_SHELL_CODE_TABLE3: [u8; 152] = [
    130, 0, 200, 58, 0, 231, 130, 26, 0, 244, 184, 76, 12, 0, 249, 214, 130, 43, 6, 0, 252, 232,
    173, 87, 24, 3, 0, 253, 241, 203, 131, 56, 14, 2, 0, 254, 246, 221, 167, 94, 35, 8, 1, 0, 254,
    249, 232, 193, 130, 65, 23, 5, 1, 0, 255, 251, 239, 211, 162, 99, 45, 15, 4, 1, 0, 255, 251,
    243, 223, 186, 131, 74, 33, 11, 3, 1, 0, 255, 252, 245, 230, 202, 158, 105, 57, 24, 8, 2, 1, 0,
    255, 253, 247, 235, 214, 179, 132, 84, 44, 19, 7, 2, 1, 0, 255, 254, 250, 240, 223, 196, 159,
    112, 69, 36, 15, 6, 2, 1, 0, 255, 254, 253, 245, 231, 209, 176, 136, 93, 55, 27, 11, 3, 2, 1,
    0, 255, 254, 253, 252, 239, 221, 194, 158, 117, 76, 42, 18, 4, 3, 2, 1, 0,
];

pub(crate) const SILK_SHELL_CODE_TABLE_OFFSETS: [u8; 17] = [
    0, 0, 2, 5, 9, 14, 20, 27, 35, 44, 54, 65, 77, 90, 104, 119, 135,
];

pub(crate) const SILK_SIGN_ICDF: [u8; 42] = [
    254, 49, 67, 77, 82, 93, 99, 198, 11, 18, 24, 31, 36, 45, 255, 46, 66, 78, 87, 94, 104, 208,
    14, 21, 32, 42, 51, 66, 255, 94, 104, 109, 112, 115, 118, 248, 53, 69, 80, 88, 95, 102,
];

/// Upstream C: silk/encode_pulses.c:combine_and_check
#[inline]
fn combine_and_check(pulses_comb: &mut [i32], max_pulses: u8) -> Option<&mut [i32]> {
    let len = pulses_comb.len() / 2;

    for k in 0..len {
        let sum = pulses_comb[2 * k] + pulses_comb[2 * k + 1];
        if sum > i32::from(max_pulses) {
            return None;
        }
        pulses_comb[k] = sum;
    }

    Some(&mut pulses_comb[..len])
}

///
/// Encode quantization indices of excitation
/// Upstream C: silk/encode_pulses.c:silk_encode_pulses
pub(crate) fn silk_encode_pulses(
    ps_range_enc: &mut EcEnc<'_>,
    signal_type: i32,
    quant_offset_type: i32,
    pulses_buffer: &mut [i8],
    frame_length: usize,
) {
    /****************************/
    /* Prepare for shell coding */
    /****************************/
    /* Calculate number of shell blocks */
    let mut iter = frame_length / SHELL_CODEC_FRAME_LENGTH;
    // special case for 10 ms @ 12 kHz: the frame length is not a multiple of SHELL_CODEC_FRAME_LENGTH
    // we expand the frame length to the next multiple of SHELL_CODEC_FRAME_LENGTH, filling the extra space with zeros
    if iter * SHELL_CODEC_FRAME_LENGTH < frame_length {
        debug_assert_eq!(frame_length, 12 * 10); /* Make sure only happens for 10 ms @ 12 kHz */
        iter += 1;
    }
    let iter = iter;
    let padded_frame_length = iter * SHELL_CODEC_FRAME_LENGTH;
    debug_assert!(frame_length <= pulses_buffer.len());
    // padded_frame_length max: 320
    const MAX_PADDED: usize = 320;
    debug_assert!(padded_frame_length <= MAX_PADDED);
    let mut pulses_padded_storage = [0i8; MAX_PADDED];
    let pulses_frame = if padded_frame_length <= pulses_buffer.len() {
        let pulses_frame = &mut pulses_buffer[..padded_frame_length];
        if frame_length < padded_frame_length {
            // 10 ms @ 12 kHz uses a partial shell frame; upstream pads this region with zeros.
            pulses_frame[frame_length..].fill(0);
        }
        pulses_frame
    } else {
        debug_assert_eq!(pulses_buffer.len(), frame_length);
        pulses_padded_storage[..frame_length].copy_from_slice(&pulses_buffer[..frame_length]);
        &mut pulses_padded_storage[..padded_frame_length]
    };

    /* Take the absolute value of the pulses */
    let mut abs_pulses = [0i32; MAX_PADDED];
    for (dst, src) in abs_pulses[..padded_frame_length]
        .iter_mut()
        .zip(pulses_frame.iter())
    {
        *dst = i32::from(*src).abs();
    }

    /* Calc sum pulses per shell code frame */
    // iter max: MAX_PADDED / SHELL_CODEC_FRAME_LENGTH = 320 / 16 = 20
    const MAX_ITER: usize = 20;
    debug_assert!(iter <= MAX_ITER);
    let mut sum_pulses = [0i32; MAX_ITER];
    let mut n_rshifts = [0i32; MAX_ITER];

    for ((abs_pulses_ptr, n_rshifts), sum_pulses) in abs_pulses[..padded_frame_length]
        .chunks_exact_mut(SHELL_CODEC_FRAME_LENGTH)
        .zip(n_rshifts[..iter].iter_mut())
        .zip(sum_pulses[..iter].iter_mut())
    {
        *n_rshifts = 0;
        loop {
            let mut pulses_comb: [i32; SHELL_CODEC_FRAME_LENGTH] = [0; 16];

            pulses_comb.copy_from_slice(abs_pulses_ptr);

            let Some(pulses_comb) = Some(pulses_comb.as_mut_slice())
                /* 1+1 -> 2 */
                .and_then(|pulses_comb| combine_and_check(pulses_comb, SILK_MAX_PULSES_TABLE[0]))
                /* 2+2 -> 4 */
                .and_then(|pulses_comb| combine_and_check(pulses_comb, SILK_MAX_PULSES_TABLE[1]))
                /* 4+4 -> 8 */
                .and_then(|pulses_comb| combine_and_check(pulses_comb, SILK_MAX_PULSES_TABLE[2]))
                /* 8+8 -> 16 */
                .and_then(|pulses_comb| combine_and_check(pulses_comb, SILK_MAX_PULSES_TABLE[3]))
            else {
                /* We need to downscale the quantization signal */
                *n_rshifts += 1;

                for v in abs_pulses_ptr.iter_mut() {
                    *v >>= 1;
                }

                continue;
            };

            debug_assert_eq!(pulses_comb.len(), 1);

            // it all went fine
            *sum_pulses = pulses_comb[0];

            break;
        }
    }

    /**************/
    /* Rate level */
    /**************/
    /* find rate level that leads to fewest bits for coding of pulses per block info */

    let rate_level_index = {
        let mut rate_level_index = 0;
        let mut min_sum_bits_q5 = i32::MAX;

        for (k, (n_bits_ptr, sum_bits_q5)) in SILK_PULSES_PER_BLOCK_BITS_Q5
            .iter()
            .zip(SILK_RATE_LEVELS_BITS_Q5[(signal_type >> 1) as usize])
            .enumerate()
        {
            let mut sum_bits_q5 = i32::from(sum_bits_q5);

            for (&n_rshifts, &sum_pulses) in n_rshifts[..iter].iter().zip(&sum_pulses[..iter]) {
                sum_bits_q5 += i32::from(
                    n_bits_ptr[if n_rshifts > 0 {
                        SILK_MAX_PULSES + 1
                    } else {
                        sum_pulses as usize
                    }],
                );
            }

            if sum_bits_q5 < min_sum_bits_q5 {
                min_sum_bits_q5 = sum_bits_q5;
                rate_level_index = k;
            }
        }

        rate_level_index
    };

    ec_enc_icdf(
        ps_range_enc,
        rate_level_index as i32,
        &SILK_RATE_LEVELS_ICDF[(signal_type >> 1) as usize],
        8,
    );

    /***************************************************/
    /* Sum-Weighted-Pulses Encoding                    */
    /***************************************************/
    let cdf_ptr = &SILK_PULSES_PER_BLOCK_ICDF[rate_level_index];
    for (&sum_pulse, &n_rshifts) in sum_pulses[..iter].iter().zip(&n_rshifts[..iter]) {
        if n_rshifts == 0 {
            ec_enc_icdf(ps_range_enc, sum_pulse, cdf_ptr, 8);
        } else {
            ec_enc_icdf(ps_range_enc, SILK_MAX_PULSES as i32 + 1, cdf_ptr, 8);

            for _ in 0..n_rshifts - 1 {
                ec_enc_icdf(
                    ps_range_enc,
                    SILK_MAX_PULSES as i32 + 1,
                    &SILK_PULSES_PER_BLOCK_ICDF[N_RATE_LEVELS - 1],
                    8,
                );
            }

            ec_enc_icdf(
                ps_range_enc,
                sum_pulse,
                &SILK_PULSES_PER_BLOCK_ICDF[N_RATE_LEVELS - 1],
                8,
            );
        }
    }

    /******************/
    /* Shell Encoding */
    /******************/
    for (&sum_pulses, abs_pulses_frame) in sum_pulses[..iter]
        .iter()
        .zip(abs_pulses[..padded_frame_length].chunks_exact(SHELL_CODEC_FRAME_LENGTH))
    {
        if sum_pulses > 0 {
            silk_shell_encoder(ps_range_enc, abs_pulses_frame);
        }
    }

    /****************/
    /* LSB Encoding */
    /****************/
    for (pulse_frame, &n_rshifts) in pulses_frame
        .chunks_exact(SHELL_CODEC_FRAME_LENGTH)
        .zip(&n_rshifts[..iter])
    {
        if n_rshifts > 0 {
            let n_ls = n_rshifts - 1;

            for &q in pulse_frame {
                let abs_q = i32::from(q).abs();

                for j in (1..=n_ls).rev() {
                    let bit = abs_q >> j & 1;
                    ec_enc_icdf(ps_range_enc, bit, &SILK_LSB_ICDF, 8);
                }
                let bit = abs_q & 1;
                ec_enc_icdf(ps_range_enc, bit, &SILK_LSB_ICDF, 8);
            }
        }
    }

    /****************/
    /* Encode signs */
    /****************/
    silk_encode_signs(
        ps_range_enc,
        pulses_frame,
        signal_type,
        quant_offset_type,
        &sum_pulses[..iter],
    );
}

///
/// Decode quantization indices of excitation
///
/// NB: when operating on 10ms frame size @ 12 kHz, the `pulses` should be larger than the frame size (to make it contain a whole amount of shell frames)
///
/// ```text
/// ps_range_dec        _i/O   Compressor data structure
/// pulses[]          O     Excitation signal
/// signal_type        _i     Sigtype
/// quant_offset_type   _i     quant_offset_type
/// frame_length      _i     Frame length
/// ```
/// Upstream C: silk/decode_pulses.c:silk_decode_pulses
#[inline]
pub(crate) fn silk_decode_pulses(
    ps_range_dec: &mut EcDec<'_>,
    pulses: &mut [i16],
    signal_type: i32,
    quant_offset_type: i32,
) {
    /*********************/
    /* Decode rate level */
    /*********************/
    let rate_level_index = ec_dec_icdf(
        ps_range_dec,
        &(SILK_RATE_LEVELS_ICDF[(signal_type >> 1) as usize]),
        8,
    );
    let frame_length = pulses.len();
    let mut iter = frame_length / SHELL_CODEC_FRAME_LENGTH;
    if iter * SHELL_CODEC_FRAME_LENGTH < frame_length {
        debug_assert_eq!(frame_length, 12 * 10);
        iter += 1;
    }

    let mut sum_pulses: [i32; 20] = [0; 20];
    let mut n_lshifts: [i32; 20] = [0; 20];

    let sum_pulses = &mut sum_pulses[..iter];
    let n_lshifts = &mut n_lshifts[..iter];

    /***************************************************/
    /* Sum-Weighted-Pulses Decoding                    */
    /***************************************************/
    let cdf_ptr = &SILK_PULSES_PER_BLOCK_ICDF[rate_level_index as usize];
    for (out_n_lshifts, out_sum_pulse) in n_lshifts.iter_mut().zip(sum_pulses.iter_mut()) {
        let mut n_lshifts = 0;
        let mut sum_pulses = ec_dec_icdf(ps_range_dec, cdf_ptr, 8);
        /* LSB indication */
        while sum_pulses == SILK_MAX_PULSES as i32 + 1 {
            n_lshifts += 1;
            /* When we've already got 10 LSBs, we shift the table to not allow (SILK_MAX_PULSES + 1) */
            sum_pulses = ec_dec_icdf(
                ps_range_dec,
                &SILK_PULSES_PER_BLOCK_ICDF[N_RATE_LEVELS - 1]
                    [i32::from(n_lshifts == 10) as usize..],
                8,
            );
        }

        *out_n_lshifts = n_lshifts;
        *out_sum_pulse = sum_pulses;
    }

    let mut decode_pulse_blocks = |pulses_buf: &mut [i16]| {
        /***************************************************/
        /* Shell decoding                                  */
        /***************************************************/
        for (&sum_pulses, pulses_frame) in sum_pulses
            .iter()
            .zip(pulses_buf.chunks_exact_mut(SHELL_CODEC_FRAME_LENGTH))
        {
            if sum_pulses > 0 {
                silk_shell_decoder(pulses_frame, ps_range_dec, sum_pulses);
            } else {
                pulses_frame.fill(0);
            }
        }

        /***************************************************/
        /* LSB Decoding                                    */
        /***************************************************/
        for ((&n_lshifts, sum_pulses), pulses_frame) in n_lshifts
            .iter()
            .zip(sum_pulses.iter_mut())
            .zip(pulses_buf.chunks_exact_mut(SHELL_CODEC_FRAME_LENGTH))
        {
            if n_lshifts > 0 {
                for pulse in pulses_frame {
                    let mut abs_q = i32::from(*pulse);

                    for _ in 0..n_lshifts {
                        abs_q = ((abs_q as u32) << 1) as i32;
                        abs_q += ec_dec_icdf(ps_range_dec, &SILK_LSB_ICDF, 8);
                    }

                    *pulse = abs_q as i16;
                }

                /* Mark the number of pulses non-zero for sign decoding. */
                *sum_pulses |= n_lshifts << 5;
            }
        }

        /****************************************/
        /* Decode and add signs to pulse signal */
        /****************************************/
        silk_decode_signs(
            ps_range_dec,
            pulses_buf,
            signal_type,
            quant_offset_type,
            &sum_pulses[..iter],
        );
    };

    let padded_frame_length = iter * SHELL_CODEC_FRAME_LENGTH;
    if padded_frame_length == frame_length {
        decode_pulse_blocks(pulses);
    } else {
        let mut pulses_padded = [0i16; MAX_FRAME_LENGTH];
        decode_pulse_blocks(&mut pulses_padded[..padded_frame_length]);
        pulses.copy_from_slice(&pulses_padded[..frame_length]);
    }
}

/// Upstream C: silk/shell_coder.c:combine_pulses
#[inline]
fn combine_pulses(out: &mut [i32], in_: &[i32]) {
    debug_assert_eq!(out.len() * 2, in_.len());

    for (out, in_) in out.iter_mut().zip(in_.chunks_exact(2)) {
        *out = in_.iter().sum::<i32>();
    }
}

/// Upstream C: silk/shell_coder.c:encode_split
#[inline]
fn encode_split(ps_range_enc: &mut EcEnc<'_>, p_child1: i32, p: i32, shell_table: &[u8]) {
    if p > 0 {
        ec_enc_icdf(
            ps_range_enc,
            p_child1,
            &shell_table[SILK_SHELL_CODE_TABLE_OFFSETS[p as usize] as usize..],
            8,
        );
    }
}

/// Splits `p` pulses between the two halves of a block.
///
/// Upstream C: silk/shell_coder.c:decode_split
#[inline]
fn decode_split(ps_range_dec: &mut EcDec<'_>, p: i16, shell_table: &[u8]) -> [i16; 2] {
    if p <= 0 {
        return [0; 2];
    }
    let icdf = &shell_table[SILK_SHELL_CODE_TABLE_OFFSETS[p as usize] as usize..];
    let first = ec_dec_icdf(ps_range_dec, icdf, 8) as i16;
    [first, p - first]
}

///
/// Shell encoder, operates on one shell code frame of 16 pulses
/// Upstream C: silk/shell_coder.c:silk_shell_encoder
pub(crate) fn silk_shell_encoder(ps_range_enc: &mut EcEnc<'_>, pulses0: &[i32]) {
    let mut pulses1: [i32; 8] = [0; 8];
    let mut pulses2: [i32; 4] = [0; 4];
    let mut pulses3: [i32; 2] = [0; 2];
    let mut pulses4: [i32; 1] = [0; 1];

    debug_assert_eq!(pulses0.len(), SHELL_CODEC_FRAME_LENGTH);
    debug_assert_eq!(SHELL_CODEC_FRAME_LENGTH, 16);

    combine_pulses(&mut pulses1, pulses0);
    combine_pulses(&mut pulses2, &pulses1);
    combine_pulses(&mut pulses3, &pulses2);
    combine_pulses(&mut pulses4, &pulses3);
    encode_split(
        ps_range_enc,
        pulses3[0],
        pulses4[0],
        &SILK_SHELL_CODE_TABLE3,
    );
    encode_split(
        ps_range_enc,
        pulses2[0],
        pulses3[0],
        &SILK_SHELL_CODE_TABLE2,
    );
    encode_split(
        ps_range_enc,
        pulses1[0],
        pulses2[0],
        &SILK_SHELL_CODE_TABLE1,
    );
    encode_split(
        ps_range_enc,
        pulses0[0],
        pulses1[0],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses0[2],
        pulses1[1],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses1[2],
        pulses2[1],
        &SILK_SHELL_CODE_TABLE1,
    );
    encode_split(
        ps_range_enc,
        pulses0[4],
        pulses1[2],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses0[6],
        pulses1[3],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses2[2],
        pulses3[1],
        &SILK_SHELL_CODE_TABLE2,
    );
    encode_split(
        ps_range_enc,
        pulses1[4],
        pulses2[2],
        &SILK_SHELL_CODE_TABLE1,
    );
    encode_split(
        ps_range_enc,
        pulses0[8],
        pulses1[4],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses0[10],
        pulses1[5],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses1[6],
        pulses2[3],
        &SILK_SHELL_CODE_TABLE1,
    );
    encode_split(
        ps_range_enc,
        pulses0[12],
        pulses1[6],
        &SILK_SHELL_CODE_TABLE0,
    );
    encode_split(
        ps_range_enc,
        pulses0[14],
        pulses1[7],
        &SILK_SHELL_CODE_TABLE0,
    );
}

/// Upstream C: silk/shell_coder.c:silk_shell_decoder
#[inline]
pub(crate) fn silk_shell_decoder(pulses0: &mut [i16], ps_range_dec: &mut EcDec<'_>, pulses4: i32) {
    debug_assert_eq!(pulses0.len(), SHELL_CODEC_FRAME_LENGTH);
    debug_assert_eq!(SHELL_CODEC_FRAME_LENGTH, 16);

    // Every block without pulses is skipped with all of its halves.
    pulses0.fill(0);
    let pulses3 = decode_split(ps_range_dec, pulses4 as i16, &SILK_SHELL_CODE_TABLE3);
    for (pulses0, p) in pulses0.chunks_exact_mut(8).zip(pulses3) {
        if p == 0 {
            continue;
        }
        let pulses2 = decode_split(ps_range_dec, p, &SILK_SHELL_CODE_TABLE2);
        for (pulses0, p) in pulses0.chunks_exact_mut(4).zip(pulses2) {
            if p == 0 {
                continue;
            }
            let pulses1 = decode_split(ps_range_dec, p, &SILK_SHELL_CODE_TABLE1);
            for (pulses0, p) in pulses0.chunks_exact_mut(2).zip(pulses1) {
                pulses0.copy_from_slice(&decode_split(ps_range_dec, p, &SILK_SHELL_CODE_TABLE0));
            }
        }
    }
}

// shifting avoids if-statement
/// Maps negative numbers to `0` and positive numbers to `1`
///
/// Unused for `0`, but maps it to `1`
fn silk_enc_map(a: i8) -> i32 {
    (i32::from(a) >> 15) + 1
}

/// Maps `0` to `-1` and `1` to `1`
fn silk_dec_map(a: i32) -> i16 {
    ((a << 1) - 1) as i16
}

///
/// Encodes signs of excitation
///
/// ```text
/// ps_range_enc                          I/O   Compressor data structure
/// pulses[]                            I     pulse signal
/// length                              I     length of input
/// signal_type                          I     Signal type
/// quant_offset_type                     I     Quantization offset type
/// sum_pulses[ MAX_NB_SHELL_BLOCKS ]   I     Sum of absolute pulses per block
/// ```
/// Upstream C: silk/code_signs.c:silk_encode_signs
pub(crate) fn silk_encode_signs(
    ps_range_enc: &mut EcEnc<'_>,
    pulses: &[i8],
    signal_type: i32,
    quant_offset_type: i32,
    sum_pulses: &[i32],
) {
    assert_eq!(pulses.len(), sum_pulses.len() * SHELL_CODEC_FRAME_LENGTH);

    let icdf_ix = 7 * (quant_offset_type + (signal_type << 1)) as usize;
    let icdf_ptr = &SILK_SIGN_ICDF[icdf_ix..];

    for (&p, q_ptr) in iter::zip(sum_pulses, pulses.chunks(SHELL_CODEC_FRAME_LENGTH)) {
        if p > 0 {
            let icdf = [icdf_ptr[cmp::min(p & 0x1f, 6) as usize], 0];
            for &q_ptr in q_ptr {
                if q_ptr != 0 {
                    ec_enc_icdf(ps_range_enc, silk_enc_map(q_ptr), &icdf, 8);
                }
            }
        }
    }
}

///
/// Decodes signs of excitation
///
/// ```text
/// ps_range_dec                          I/O   Compressor data structure
/// pulses[]                            I/O   pulse signal
/// length                              I     length of input
/// signal_type                          I     Signal type
/// quant_offset_type                     I     Quantization offset type
/// sum_pulses[ MAX_NB_SHELL_BLOCKS ]   I     Sum of absolute pulses per block
/// ```
/// Upstream C: silk/code_signs.c:silk_decode_signs
#[inline]
pub(crate) fn silk_decode_signs(
    ps_range_dec: &mut EcDec<'_>,
    pulses: &mut [i16],
    signal_type: i32,
    quant_offset_type: i32,
    sum_pulses: &[i32],
) {
    assert_eq!(pulses.len(), sum_pulses.len() * SHELL_CODEC_FRAME_LENGTH);

    let icdf_ix = 7 * (quant_offset_type + (signal_type << 1)) as usize;
    let icdf_ptr = &SILK_SIGN_ICDF[icdf_ix..];

    for (&p, q_ptr) in iter::zip(sum_pulses, pulses.chunks_mut(SHELL_CODEC_FRAME_LENGTH)) {
        if p > 0 {
            let icdf = [icdf_ptr[cmp::min(p & 0x1f, 6) as usize], 0];
            for q_ptr in q_ptr[..SHELL_CODEC_FRAME_LENGTH].iter_mut() {
                if *q_ptr > 0 {
                    *q_ptr *= silk_dec_map(ec_dec_icdf(ps_range_dec, &icdf, 8));
                }
            }
        }
    }
}
