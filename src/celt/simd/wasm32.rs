//! WebAssembly kernels for CELT functions.
//!
//! libopus has none, so each returns exactly what its scalar function does.
// The products of a sum are added in the scalar order, so only several sums at once gain from SIMD.

use core::arch::wasm32::*;

use crate::celt::{float_cast::SIG_SCALE, pitch::pitch_xcorr_scalar};

#[inline]
fn from_lanes(x: &[f32; 4]) -> v128 {
    f32x4(x[0], x[1], x[2], x[3])
}

#[inline]
fn to_lanes(x: v128) -> [f32; 4] {
    [
        f32x4_extract_lane::<0>(x),
        f32x4_extract_lane::<1>(x),
        f32x4_extract_lane::<2>(x),
        f32x4_extract_lane::<3>(x),
    ]
}

/// Computes the correlations of `x` and `y`, 16 lags at a time.
// Upstream C: celt/pitch.c:celt_pitch_xcorr_c
pub(crate) fn pitch_xcorr_simd128(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize) {
    let (blocks, rest) = xcorr.as_chunks_mut::<16>();
    let rest_lag = 16 * blocks.len();
    for (lag, block) in (0..).step_by(16).zip(blocks) {
        let mut sums = [f32x4_splat(0.0); 4];
        let windows = y[lag..][..len + 15].windows(16);
        for (&x, y) in x[..len].iter().zip(windows) {
            for (sum, y) in sums.iter_mut().zip(y.as_chunks::<4>().0) {
                *sum = f32x4_add(*sum, f32x4_mul(f32x4_splat(x), from_lanes(y)));
            }
        }
        for (xcorr, sum) in block.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
            *xcorr = to_lanes(sum);
        }
    }
    if !rest.is_empty() {
        pitch_xcorr_scalar(x, &y[rest_lag..], rest, len);
    }
}

/// Converts samples to 16 bits, rounds ties to even, and saturates. NaN becomes -32768.
// Upstream C: celt/mathops.c:celt_float2int16_c
pub(crate) fn float2int16_blocks_simd128(input: &[[f32; 8]], output: &mut [[i16; 8]]) {
    for (y, x) in output.iter_mut().zip(input) {
        let [low, high] = [[x[0], x[1], x[2], x[3]], [x[4], x[5], x[6], x[7]]].map(|x| {
            let x = f32x4_mul(from_lanes(&x), f32x4_splat(SIG_SCALE));
            // These return the first argument if the second one is NaN.
            let x = f32x4_pmax(f32x4_splat(-32768.0), x);
            let x = f32x4_pmin(f32x4_splat(32767.0), x);
            // The low 16 bits of the sum are the sample, as in `float2int16`.
            f32x4_add(x, f32x4_splat(12_582_912.0))
        });
        let samples = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(low, high);
        *y = [
            i16x8_extract_lane::<0>(samples),
            i16x8_extract_lane::<1>(samples),
            i16x8_extract_lane::<2>(samples),
            i16x8_extract_lane::<3>(samples),
            i16x8_extract_lane::<4>(samples),
            i16x8_extract_lane::<5>(samples),
            i16x8_extract_lane::<6>(samples),
            i16x8_extract_lane::<7>(samples),
        ];
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::celt::float_cast::float2int16;

    const EDGES: [f32; 14] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        f32::MIN_POSITIVE,
        1e-45,
        -1e-45,
        1e-20,
        1e20,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];

    #[derive(Clone, Copy)]
    enum Values {
        /// Values between -1 and 1.
        Audio,
        /// A few values between -1 and 1, so that many results are equal.
        Ties,
        /// Limits of the format, subnormals, infinities and NaN.
        Edges,
        /// All bit patterns.
        Bits,
    }

    struct Random(u32);

    impl Random {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }

        fn value(&mut self, values: Values) -> f32 {
            let bits = self.next();
            match values {
                Values::Audio => bits.cast_signed() as f32 / 2f32.powi(31),
                Values::Ties => (bits % 5) as f32 * 0.5 - 1.0,
                Values::Edges => EDGES[bits as usize % EDGES.len()],
                Values::Bits => f32::from_bits(bits),
            }
        }

        fn values(&mut self, values: Values, len: usize) -> Vec<f32> {
            (0..len).map(|_| self.value(values)).collect()
        }
    }

    const ALL_VALUES: [Values; 4] = [Values::Audio, Values::Ties, Values::Edges, Values::Bits];

    /// Returns the bits of all values, with the same ones for each NaN.
    // WebAssembly does not define the sign and the payload of a NaN that an operation returns.
    fn bits(values: &[f32]) -> Vec<u32> {
        values
            .iter()
            .map(|x| if x.is_nan() { f32::NAN } else { *x }.to_bits())
            .collect()
    }

    #[test]
    fn correlations_add_in_the_scalar_order() {
        let mut random = Random(4);
        for values in ALL_VALUES {
            for lags in 1..70 {
                for len in [3, 4, 5, 31, 64, 121] {
                    let x = random.values(values, len);
                    let y = random.values(values, len + lags);
                    let (mut simd, mut scalar) = ([0.0; 70], [0.0; 70]);
                    pitch_xcorr_simd128(&x, &y, &mut simd[..lags], len);
                    pitch_xcorr_scalar(&x, &y, &mut scalar[..lags], len);
                    assert_eq!(bits(&simd), bits(&scalar));
                }
            }
        }
    }

    #[test]
    fn samples_convert_as_in_the_scalar_code() {
        let mut random = Random(5);
        let mut input = Vec::new();
        for limit in [
            0.0f32, 0.5, 1.5, 32766.5, 32767.0, 32767.5, 32768.0, 65536.0,
        ] {
            for x in [limit, -limit] {
                let x = x / SIG_SCALE;
                input.extend([x.next_down().next_down(), x.next_down(), x]);
                input.extend([x.next_up(), x.next_up().next_up()]);
            }
        }
        input.extend(EDGES);
        input.push(f32::from_bits(0xffc0_0001));
        for values in ALL_VALUES {
            input.extend(random.values(values, 4000));
        }
        let (blocks, _) = input.as_chunks::<8>();
        let mut output = [[0; 8]; 3000];
        float2int16_blocks_simd128(blocks, &mut output[..blocks.len()]);
        for (x, y) in blocks.iter().zip(output) {
            assert_eq!(y, x.map(float2int16), "{x:?}");
        }
    }
}
