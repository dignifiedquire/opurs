//! Pulse sign coding.
//!
//! Upstream c: `silk/code_signs.c`

use std::{cmp, iter};

use crate::{
    celt::{
        entdec::{EcDec, ec_dec_icdf},
        entenc::{EcEnc, ec_enc_icdf},
    },
    silk::{define::SHELL_CODEC_FRAME_LENGTH, tables_pulses_per_block::SILK_SIGN_ICDF},
};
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
/// Upstream c: silk/code_signs.c:silk_encode_signs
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
/// Upstream c: silk/code_signs.c:silk_decode_signs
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
