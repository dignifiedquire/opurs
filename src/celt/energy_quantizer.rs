//! Band energy quantization.
// Upstream C: `celt/quant_bands.c`

use core::ops::Range;

use bytemuck::Zeroable;

use crate::{
    celt::{
        allocation::{Allocation, MAX_FINE_BITS},
        arithmetic::Celt,
        float_cast::floor_to_int,
        math::log2,
        mode::{BandRange, CustomMode},
        range_coder::RangeCoder,
    },
    enums::Lfe,
};

/// Prediction of the coarse energy of a frame.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum EnergyPrediction {
    /// From the frame before and the band below.
    Inter,
    /// From the band below.
    Intra,
}

/// Choice of the [`EnergyPrediction`] in the encoder.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum PredictionChoice {
    /// Always [`Intra`](EnergyPrediction::Intra).
    Intra,
    /// Estimated from the energies, so that they are coded once.
    OnePass,
    /// The better one after coding the energies in both ways.
    TwoPass,
}

/// Mean energy in each band, quantized in Q4 and converted back to float.
///
/// This is the base-2 logarithm of the amplitude of the band.
// Upstream C: celt/quant_bands.c:eMeans
pub(crate) const E_MEANS: [f32; 25] = [
    6.437_5_f32,
    6.25_f32,
    5.75_f32,
    5.312_5_f32,
    5.062_5_f32,
    4.812_5_f32,
    4.5_f32,
    4.375_f32,
    4.875_f32,
    4.687_5_f32,
    4.562_5_f32,
    4.437_5_f32,
    4.875_f32,
    4.625_f32,
    4.312_5_f32,
    4.5_f32,
    4.375_f32,
    4.625_f32,
    4.75_f32,
    4.437_5_f32,
    3.75_f32,
    3.75_f32,
    3.75_f32,
    3.75_f32,
    3.75_f32,
];

/// Prediction coefficients of the energy of the last frame, by frame size.
///
/// The values are about 0.9, 0.8, 0.65 and 0.5.
// Upstream C: celt/quant_bands.c:pred_coef
const PRED_COEF: [f32; 4] = [
    (29440_f64 / 32768.0f64) as f32,
    (26112_f64 / 32768.0f64) as f32,
    (21248_f64 / 32768.0f64) as f32,
    (16384_f64 / 32768.0f64) as f32,
];

/// Part of a coded step that the prediction of the bands above leaves out, by frame size.
// Upstream C: celt/quant_bands.c:beta_coef
const BETA_COEF: [f32; 4] = [
    (30147_f64 / 32768.0f64) as f32,
    (22282_f64 / 32768.0f64) as f32,
    (12124_f64 / 32768.0f64) as f32,
    (6554_f64 / 32768.0f64) as f32,
];

/// The value of [`BETA_COEF`] for [`EnergyPrediction::Intra`].
// Upstream C: celt/quant_bands.c:beta_intra
const BETA_INTRA: f32 = (4915_f64 / 32768.0f64) as f32;

/// Parameters of the Laplace-like probability models used for the coarse energy.
///
/// There is one pair of parameters for each frame size, prediction type
/// (inter/intra), and band number. The first number of each pair is the
/// probability of 0, and the second is the decay rate, both in Q8 precision.
// Upstream C: celt/quant_bands.c:e_prob_model
pub static E_PROB_MODEL: [[[u8; 42]; 2]; 4] = [
    [
        [
            72, 127, 65, 129, 66, 128, 65, 128, 64, 128, 62, 128, 64, 128, 64, 128, 92, 78, 92, 79,
            92, 78, 90, 79, 116, 41, 115, 40, 114, 40, 132, 26, 132, 26, 145, 17, 161, 12, 176, 10,
            177, 11,
        ],
        [
            24, 179, 48, 138, 54, 135, 54, 132, 53, 134, 56, 133, 55, 132, 55, 132, 61, 114, 70,
            96, 74, 88, 75, 88, 87, 74, 89, 66, 91, 67, 100, 59, 108, 50, 120, 40, 122, 37, 97, 43,
            78, 50,
        ],
    ],
    [
        [
            83, 78, 84, 81, 88, 75, 86, 74, 87, 71, 90, 73, 93, 74, 93, 74, 109, 40, 114, 36, 117,
            34, 117, 34, 143, 17, 145, 18, 146, 19, 162, 12, 165, 10, 178, 7, 189, 6, 190, 8, 177,
            9,
        ],
        [
            23, 178, 54, 115, 63, 102, 66, 98, 69, 99, 74, 89, 71, 91, 73, 91, 78, 89, 86, 80, 92,
            66, 93, 64, 102, 59, 103, 60, 104, 60, 117, 52, 123, 44, 138, 35, 133, 31, 97, 38, 77,
            45,
        ],
    ],
    [
        [
            61, 90, 93, 60, 105, 42, 107, 41, 110, 45, 116, 38, 113, 38, 112, 38, 124, 26, 132, 27,
            136, 19, 140, 20, 155, 14, 159, 16, 158, 18, 170, 13, 177, 10, 187, 8, 192, 6, 175, 9,
            159, 10,
        ],
        [
            21, 178, 59, 110, 71, 86, 75, 85, 84, 83, 91, 66, 88, 73, 87, 72, 92, 75, 98, 72, 105,
            58, 107, 54, 115, 52, 114, 55, 112, 56, 129, 51, 132, 40, 150, 33, 140, 29, 98, 35, 77,
            42,
        ],
    ],
    [
        [
            42, 121, 96, 66, 108, 43, 111, 40, 117, 44, 123, 32, 120, 36, 119, 33, 127, 33, 134,
            34, 139, 21, 147, 23, 152, 20, 158, 25, 154, 26, 166, 21, 173, 16, 184, 13, 184, 10,
            150, 13, 139, 15,
        ],
        [
            22, 178, 63, 114, 74, 82, 84, 83, 92, 82, 103, 62, 96, 72, 96, 67, 101, 73, 107, 72,
            113, 55, 118, 52, 125, 52, 118, 52, 117, 55, 135, 49, 137, 39, 157, 32, 145, 29, 97,
            33, 77, 40,
        ],
    ],
];

/// Distribution of the energy steps 0, -1 and 1 if fewer than 15 bits are left.
// Upstream C: celt/quant_bands.c:small_energy_icdf
const SMALL_ENERGY_ICDF: [u8; 3] = [2, 1, 0];

/// Returns the squared distance of the energies from those of the last frame, at most 200.
// Upstream C: celt/quant_bands.c:loss_distortion
fn loss_distortion(
    ebands: &[f32],
    old_ebands: &[f32],
    bands: Range<usize>,
    len: usize,
    channels: usize,
) -> f32 {
    let mut dist: f32 = 0.0;
    for ch in 0..channels {
        for i in bands.clone() {
            let d = ebands[i + ch * len] - old_ebands[i + ch * len];
            dist += d * d;
        }
    }
    dist.min(200.0)
}

/// Limits an energy step to something safe if we don't have enough bits to encode all the energy.
#[cold]
#[inline(never)]
fn limit_to_bits(step: i32, bits_left: i32) -> i32 {
    match bits_left {
        24.. => step,
        16..24 => step.min(1),
        _ => step.clamp(-1, 1),
    }
}

/// Limits the energy step of a band above the LFE range.
#[cold]
#[inline(never)]
fn limit_lfe(step: i32) -> i32 {
    step.min(0)
}

/// Encodes the energies at a fixed coarse resolution of 6 dB.
///
/// This leaves the rest of each energy in `error`. It returns the sum of the
/// changes that the limited bits force on the steps, or 0 for LFE.
// Upstream C: celt/quant_bands.c:quant_coarse_energy_impl
fn quant_coarse_energy_impl(
    range: &BandRange<'_>,
    ebands: &[f32],
    old_ebands: &mut [f32],
    budget: i32,
    mut tell: i32,
    error: &mut [f32],
    enc: &mut RangeCoder<'_>,
    prediction: EnergyPrediction,
    max_decay: f32,
    lfe: Lfe,
) -> i32 {
    let &BandRange {
        mode: &CustomMode { nb_ebands, .. },
        start,
        end,
        lm,
        channels,
    } = range;
    let prob_model = &E_PROB_MODEL[lm as usize][prediction as usize];
    let mut badness: i32 = 0;
    let mut prev: [f32; 2] = [0.0, 0.0];
    if tell + 3 <= budget {
        enc.encode_bit_logp(prediction == EnergyPrediction::Intra, 3);
    }
    let (coef, beta) = prediction_coefs(lm, prediction);
    for i in start..end {
        for ch in 0..channels {
            let band = i + ch * nb_ebands;
            let x = ebands[band];
            let old_e = (-9.0f32).max(old_ebands[band]);
            let f = x - coef * old_e - prev[ch];
            // This has to be the nearest step, because the fine energy covers half a step at most.
            let mut qi = floor_to_int(0.5f32 + f);
            // An energy falls by no more than about `max_decay`, for example in a band of one bin.
            let decay_bound = (-28.0f32).max(old_ebands[band]) - max_decay;
            if qi < 0 && x < decay_bound {
                qi += (decay_bound - x) as i32;
                if qi > 0 {
                    qi = 0;
                }
            }
            let qi0 = qi;
            tell = enc.tell();
            let bits_left = budget - tell - 3 * (channels * (end - i)) as i32;
            // Both limits are rare, and as calls they stay branches. As selects, they would make
            // every step wait for the bit count of the step before.
            if i != start && bits_left < 30 {
                qi = limit_to_bits(qi, bits_left);
            }
            if lfe == Lfe::Enabled && i >= 2 {
                qi = limit_lfe(qi);
            }
            if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                qi = enc.encode_laplace(
                    qi,
                    u32::from(prob_model[pi]) << 7,
                    i32::from(prob_model[pi + 1]) << 6,
                );
            } else if budget - tell >= 2 {
                qi = (-1).max(qi.min(1));
                enc.encode_icdf((2 * qi) ^ -i32::from(qi < 0), &SMALL_ENERGY_ICDF, 2);
            } else if budget - tell >= 1 {
                qi = 0.min(qi);
                enc.encode_bit_logp(qi < 0, 1);
            } else {
                qi = -1;
            }
            error[band] = f - qi as f32;
            badness += (qi0 - qi).abs();
            let q = qi as f32;
            old_ebands[band] = coef * old_e + prev[ch] + q;
            prev[ch] = prev[ch] + q - beta * q;
        }
    }
    if lfe == Lfe::Enabled { 0 } else { badness }
}

/// Encodes the energies at a fixed coarse resolution of 6 dB, with the prediction of `choice`.
///
/// `old_ebands` goes from the energies of the last frame to the coded ones, and `error` receives
/// the rest. `delayed_intra` tracks the distortion a loss would cause.
// Upstream C: celt/quant_bands.c:quant_coarse_energy
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn quant_coarse_energy(
    range: &BandRange<'_>,
    eff_end: usize,
    ebands: &[f32],
    old_ebands: &mut [f32],
    budget: u32,
    error: &mut [f32],
    enc: &mut RangeCoder<'_>,
    nb_available_bytes: i32,
    choice: PredictionChoice,
    delayed_intra: &mut f32,
    loss_rate: u8,
    lfe: Lfe,
) {
    let &BandRange {
        mode: &CustomMode { nb_ebands, .. },
        start,
        end,
        lm,
        channels,
    } = range;
    let mut badness1: i32 = 0;
    let band_size = channels * nb_ebands;
    let coded_values = (channels * (end - start)) as i32;

    let mut two_pass = choice == PredictionChoice::TwoPass;
    let mut intra = choice == PredictionChoice::Intra
        || !two_pass
            && *delayed_intra > (2 * coded_values) as f32
            && nb_available_bytes > coded_values;
    // The expected distortion after a loss counts as bits of the inter prediction, in eighths.
    let intra_bias =
        (budget as f32 * *delayed_intra * f32::from(loss_rate) / (channels * 512) as f32) as i32;
    let new_distortion = loss_distortion(ebands, old_ebands, start..eff_end, nb_ebands, channels);
    let tell = enc.tell() as u32;
    if tell.wrapping_add(3) > budget {
        intra = false;
        two_pass = false;
    }
    let mut max_decay: f32 = 16.0f32;
    if end - start > 10 {
        max_decay = max_decay.min(0.125f32 * nb_available_bytes as f32);
    }
    if lfe == Lfe::Enabled {
        max_decay = 3.0f32;
    }
    let enc_start_state = enc.snapshot();
    let nstart_bytes = enc.range_bytes();
    // A frame has at most 2 * 21 = 42 band energies, so the buffers are on the stack.
    const MAX_BAND_SIZE: usize = 48;
    debug_assert!(band_size <= MAX_BAND_SIZE);
    let mut old_ebands_intra = [0.0f32; MAX_BAND_SIZE];
    let mut error_intra = [0.0f32; MAX_BAND_SIZE];
    old_ebands_intra[..band_size].copy_from_slice(&old_ebands[..band_size]);

    if two_pass || intra {
        badness1 = quant_coarse_energy_impl(
            range,
            ebands,
            &mut old_ebands_intra,
            budget as i32,
            tell as i32,
            &mut error_intra,
            enc,
            EnergyPrediction::Intra,
            max_decay,
            lfe,
        );
    }
    if !intra {
        let tell_intra = enc.tell_frac();
        let enc_intra_state = enc.snapshot();
        let nintra_bytes = enc.range_bytes();
        let save_bytes = if nintra_bytes - nstart_bytes == 0 {
            1
        } else {
            nintra_bytes - nstart_bytes
        };
        // save_bytes bounded by Opus max packet size (~1275 bytes).
        const MAX_SAVE: usize = 1280;
        debug_assert!(save_bytes <= MAX_SAVE);
        let mut intra_bits = [0u8; MAX_SAVE];
        intra_bits[..nintra_bytes - nstart_bytes]
            .copy_from_slice(&enc.buffer()[nstart_bytes..nintra_bytes]);

        enc.restore(enc_start_state);
        let badness2 = quant_coarse_energy_impl(
            range,
            ebands,
            old_ebands,
            budget as i32,
            tell as i32,
            error,
            enc,
            EnergyPrediction::Inter,
            max_decay,
            lfe,
        );
        if two_pass
            && (badness1 < badness2
                || badness1 == badness2 && enc.tell_frac() + intra_bias > tell_intra)
        {
            enc.restore(enc_intra_state);
            enc.buffer_mut()[nstart_bytes..nintra_bytes]
                .copy_from_slice(&intra_bits[..nintra_bytes - nstart_bytes]);
            old_ebands[..band_size].copy_from_slice(&old_ebands_intra[..band_size]);
            error[..band_size].copy_from_slice(&error_intra[..band_size]);
            intra = true;
        }
    } else {
        old_ebands[..band_size].copy_from_slice(&old_ebands_intra[..band_size]);
        error[..band_size].copy_from_slice(&error_intra[..band_size]);
    }
    if intra {
        *delayed_intra = new_distortion;
    } else {
        *delayed_intra =
            PRED_COEF[lm as usize] * PRED_COEF[lm as usize] * *delayed_intra + new_distortion;
    };
}

/// Encodes the energies at a finer resolution, by the bits of each band in `extra_quant`.
///
/// This updates `error`. `prev_quant` holds the bits of an earlier call for the
/// same frame.
// Upstream C: celt/quant_bands.c:quant_fine_energy
pub(crate) fn quant_fine_energy(
    range: &BandRange<'_>,
    old_ebands: &mut [f32],
    error: &mut [f32],
    prev_quant: Option<&[i32]>,
    extra_quant: &[i32],
    enc: &mut RangeCoder<'_>,
) {
    let &BandRange {
        mode: &CustomMode { nb_ebands, .. },
        start,
        end,
        channels,
        ..
    } = range;
    for i in start..end {
        let extra_bits = extra_quant[i];
        if !(1..=14).contains(&extra_bits) {
            continue;
        }
        let extra = 1i32 << extra_bits;
        if enc.tell() + channels as i32 * extra_bits > enc.buffer_bits() {
            continue;
        }
        let prev = prev_quant.map_or(0, |pq| pq[i]);
        if !(0..=14).contains(&prev) {
            continue;
        }
        for ch in 0..channels {
            let band = i + ch * nb_ebands;
            let mut q2 = floor_to_int((error[band] * (1 << prev) as f32 + 0.5f32) * extra as f32);
            if q2 > extra - 1 {
                q2 = extra - 1;
            }
            if q2 < 0 {
                q2 = 0;
            }
            enc.encode_bits(q2 as u32, extra_bits as u32);
            let mut offset =
                (q2 as f32 + 0.5f32) * ((1) << (14 - extra_bits)) as f32 * (1.0f32 / 16384.0)
                    - 0.5f32;
            offset *= (1 << (14 - prev)) as f32 * (1.0f32 / 16384.0);
            old_ebands[band] += offset;
            error[band] -= offset;
        }
    }
}

/// Uses up the remaining `bits_left` bits of a frame on the energies, at most one for each.
// Upstream C: celt/quant_bands.c:quant_energy_finalise
pub(crate) fn quant_energy_finalise(
    range: &BandRange<'_>,
    old_ebands: &mut [f32],
    error: &mut [f32],
    allocation: &Allocation,
    mut bits_left: i32,
    enc: &mut RangeCoder<'_>,
) {
    let &BandRange {
        mode: &CustomMode { nb_ebands, .. },
        start,
        end,
        channels,
        ..
    } = range;
    for priority in [false, true] {
        for i in start..end {
            if bits_left < channels as i32 {
                break;
            }
            let fine_quant = allocation.fine_quant[i];
            if fine_quant >= MAX_FINE_BITS || allocation.fine_priority[i] != priority {
                continue;
            }
            for ch in 0..channels {
                let band = i + ch * nb_ebands;
                let q2 = if error[band] < 0.0 { 0 } else { 1 };
                enc.encode_bits(q2 as u32, 1);
                let offset =
                    (q2 as f32 - 0.5f32) * (1 << (14 - fine_quant - 1)) as f32 * (1.0f32 / 16384.0);
                old_ebands[band] += offset;
                error[band] -= offset;
                bits_left -= 1;
            }
        }
    }
}

/// Returns the factor for the energy of the last frame, and that for the step of the band below.
// Upstream C: celt/quant_bands.c:unquant_coarse_energy
#[inline]
#[must_use]
pub(crate) fn prediction_coefs(lm: i32, prediction: EnergyPrediction) -> (f32, f32) {
    match prediction {
        EnergyPrediction::Intra => (0.0, BETA_INTRA),
        EnergyPrediction::Inter => (PRED_COEF[lm as usize], BETA_COEF[lm as usize]),
    }
}

/// Adds the coarse step `qi` to the prediction of an energy.
///
/// `old_e` goes from the energy of the last frame to the new one. `prev` is the prediction from the
/// bands below.
// Upstream C: celt/quant_bands.c:unquant_coarse_energy
#[inline]
pub(crate) fn add_energy_step(old_e: &mut f32, prev: &mut f32, (coef, beta): (f32, f32), qi: i32) {
    let q = qi as f32;
    *old_e = coef * (-9.0f32).max(*old_e) + *prev + q;
    *prev = *prev + q - beta * q;
}

/// Returns the offset that the fine step `q2` with `bits` bits adds to an energy.
///
/// `prev` is the number of bits of earlier fine steps.
// Upstream C: celt/quant_bands.c:unquant_fine_energy
#[inline]
#[must_use]
pub(crate) fn fine_energy(q2: i32, bits: i32, prev: i32) -> f32 {
    let offset = (q2 as f32 + 0.5f32) * ((1) << (14 - bits)) as f32 * (1.0f32 / 16384.0) - 0.5f32;
    offset * ((1 << (14 - prev)) as f32 * (1.0f32 / 16384.0))
}

/// Returns the offset that the last bit `q2` adds to an energy with `fine_quant` fine bits.
// Upstream C: celt/quant_bands.c:unquant_energy_finalise
#[inline]
#[must_use]
pub(crate) fn last_energy(q2: i32, fine_quant: i32) -> f32 {
    (q2 as f32 - 0.5f32) * (1 << (14 - fine_quant - 1)) as f32 * (1.0f32 / 16384.0)
}

/// Decodes the energies of [`quant_coarse_energy`] at a fixed coarse resolution of 6 dB.
///
/// `old_ebands` goes from the energies of the last frame to the decoded ones.
// Upstream C: celt/quant_bands.c:unquant_coarse_energy
#[inline]
pub(crate) fn unquant_coarse_energy<A: Celt>(
    range: &BandRange<'_>,
    old_ebands: &mut [A::Val32],
    prediction: EnergyPrediction,
    dec: &mut RangeCoder<'_>,
) {
    let &BandRange {
        mode: &CustomMode { nb_ebands, .. },
        start,
        end,
        lm,
        channels,
    } = range;
    let prob_model = &E_PROB_MODEL[lm as usize][prediction as usize];
    let mut prev = [A::Val64::zeroed(); 2];
    let coefs = A::prediction_coefs(lm, prediction);
    let budget = dec.buffer_bits();
    for i in start..end {
        for ch in 0..channels {
            let tell = dec.tell();
            let qi: i32 = if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                dec.decode_laplace(
                    u32::from(prob_model[pi]) << 7,
                    i32::from(prob_model[pi + 1]) << 6,
                )
            } else if budget - tell >= 2 {
                let raw = dec.decode_icdf(&SMALL_ENERGY_ICDF, 2);
                raw >> 1 ^ -(raw & 1)
            } else if budget - tell >= 1 {
                -i32::from(dec.decode_bit_logp(1))
            } else {
                -1
            };
            A::add_energy_step(
                &mut old_ebands[i + ch * nb_ebands],
                &mut prev[ch],
                coefs,
                qi,
            );
        }
    }
}

/// Decodes the energies of [`quant_fine_energy`] at a finer resolution.
// Upstream C: celt/quant_bands.c:unquant_fine_energy
#[inline]
pub(crate) fn unquant_fine_energy<A: Celt>(
    range: &BandRange<'_>,
    old_ebands: &mut [A::Val32],
    prev_quant: Option<&[i32]>,
    extra_quant: &[i32],
    dec: &mut RangeCoder<'_>,
) {
    let &BandRange {
        mode: &CustomMode { nb_ebands, .. },
        start,
        end,
        channels,
        ..
    } = range;
    for i in start..end {
        let extra = extra_quant[i];
        if extra <= 0 || dec.tell() + channels as i32 * extra > dec.buffer_bits() {
            continue;
        }
        let prev = prev_quant.map_or(0, |pq| pq[i]);
        for ch in 0..channels {
            let q2 = dec.decode_bits(extra as u32) as i32;
            old_ebands[i + ch * nb_ebands] += A::fine_energy(q2, extra, prev);
        }
    }
}

/// Uses up the remaining `bits_left` bits of a frame, as [`quant_energy_finalise`] coded them.
// Upstream C: celt/quant_bands.c:unquant_energy_finalise
#[inline]
pub(crate) fn unquant_energy_finalise<A: Celt>(
    range: &BandRange<'_>,
    old_ebands: &mut [A::Val32],
    allocation: &Allocation,
    mut bits_left: i32,
    dec: &mut RangeCoder<'_>,
) {
    let &BandRange {
        mode: &CustomMode { nb_ebands, .. },
        start,
        end,
        channels,
        ..
    } = range;
    for priority in [false, true] {
        for i in start..end {
            if bits_left < channels as i32 {
                break;
            }
            let fine_quant = allocation.fine_quant[i];
            if fine_quant >= MAX_FINE_BITS || allocation.fine_priority[i] != priority {
                continue;
            }
            for ch in 0..channels {
                let q2 = dec.decode_bits(1) as i32;
                old_ebands[i + ch * nb_ebands] += A::last_energy(q2, fine_quant);
                bits_left -= 1;
            }
        }
    }
}

/// Converts the amplitudes in `band_e` to energies, their base-2 logarithms minus [`E_MEANS`].
///
/// A step of 1 is 6 dB. The bands from `eff_end` to `end` get an energy of -14.
// Upstream C: celt/quant_bands.c:amp2Log2
pub(crate) fn amp2_log2(
    m: &CustomMode,
    eff_end: usize,
    end: usize,
    band_e: &[f32],
    band_log_e: &mut [f32],
    channels: usize,
) {
    for ch in 0..channels {
        let first = ch * m.nb_ebands;
        for i in 0..eff_end {
            band_log_e[first + i] = log2(band_e[first + i]) - E_MEANS[i];
        }
        band_log_e[first + eff_end..first + end].fill(-14.0);
    }
}
