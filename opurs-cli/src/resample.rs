//! Changes the sample rate, a port of the Speex resampler.

use std::{array, f64::consts::PI};

// These are the values for the quality 5.
const FILTER_LEN: usize = 80;
const DOWN_BANDWIDTH: f32 = 0.922;
const UP_BANDWIDTH: f32 = 0.940;

/// A half of the Kaiser window, with 32 steps.
const WINDOW: [f64; 36] = [
    0.99537781, 1.00000000, 0.99537781, 0.98162644, 0.95908712, 0.92831446, 0.89005583, 0.84522401,
    0.79486424, 0.74011713, 0.68217934, 0.62226347, 0.56155915, 0.50119680, 0.44221549, 0.38553619,
    0.33194107, 0.28205962, 0.23636152, 0.19515633, 0.15859932, 0.12670280, 0.09935205, 0.07632451,
    0.05731132, 0.04193980, 0.02979584, 0.02044510, 0.01345224, 0.00839739, 0.00488951, 0.00257636,
    0.00115101, 0.00035515, 0.00000000, 0.00000000,
];

/// Changes the sample rate of interleaved audio.
#[derive(Debug)]
pub(crate) struct Resampler {
    /// The ratio of the rates without common factors.
    from: usize,
    to: usize,
    filter_len: usize,
    /// A filter for each position between two input samples.
    filters: Vec<f32>,
    /// The input of each channel from the start of the next filter on.
    inputs: Vec<Vec<f32>>,
    /// The start of the filter for the next output sample, and its position in steps of `1 / to`.
    next: usize,
    position: usize,
}

impl Resampler {
    // Upstream C: opus-tools/src/resample.c:update_filter, opus-tools/src/resample.c:speex_resampler_skip_zeros
    pub(crate) fn new(channels: u8, from: u32, to: u32) -> Self {
        let factor = common_factor(from, to);
        let (num, den) = (from / factor, to / factor);
        let (from, to) = (num as usize, den as usize);
        let (filter_len, cutoff) = if from > to {
            let len = FILTER_LEN * from / to;
            (
                len.next_multiple_of(8),
                DOWN_BANDWIDTH * den as f32 / num as f32,
            )
        } else {
            (FILTER_LEN, UP_BANDWIDTH)
        };
        let first = 1.0 - (filter_len / 2) as f32;
        let filters = (0..to).flat_map(|position| {
            let shift = position as f32 / den as f32;
            (0..filter_len).map(move |i| sinc(cutoff, first + i as f32 - shift, filter_len))
        });
        let mut resampler = Self {
            from,
            to,
            filter_len,
            filters: filters.collect(),
            inputs: vec![Vec::new(); channels.into()],
            next: 0,
            position: 0,
        };
        resampler.reset();
        resampler
    }

    /// Forgets all samples. Only the filters stay, because they take long to compute.
    pub(crate) fn reset(&mut self) {
        for input in &mut self.inputs {
            input.clear();
            input.resize(self.filter_len - 1, 0.0);
        }
        // The first output sample belongs to the first input sample.
        self.next = self.filter_len / 2;
        self.position = 0;
    }

    /// Returns how many samples after the last one are necessary for the end of the output.
    // Upstream C: opus-tools/src/resample.c:speex_resampler_get_input_latency
    pub(crate) fn latency(&self) -> usize {
        self.filter_len / 2
    }

    /// Returns how many samples at the end of the output come from input after the last one.
    // Upstream C: opus-tools/src/resample.c:speex_resampler_get_output_latency
    pub(crate) fn output_latency(&self) -> usize {
        (self.filter_len / 2 * self.to + self.from / 2) / self.from
    }

    // Upstream C: opus-tools/src/resample.c:speex_resampler_process_interleaved_float
    pub(crate) fn resample(&mut self, pcm: &[f32]) -> Vec<f32> {
        let channels = self.inputs.len();
        for (channel, input) in self.inputs.iter_mut().enumerate() {
            input.extend(pcm.iter().skip(channel).step_by(channels));
        }
        let frames = pcm.len() / channels;
        let mut out = Vec::new();
        while self.next < frames {
            let start = self.position * self.filter_len;
            let filter = self.filters.get(start..).unwrap_or_default();
            for input in &self.inputs {
                let input = input.get(self.next..).unwrap_or_default();
                out.push(multiply(input, filter, self.filter_len));
            }
            self.position += self.from;
            self.next += self.position / self.to;
            self.position %= self.to;
        }
        self.next -= frames;
        for input in &mut self.inputs {
            input.drain(..frames);
        }
        out
    }
}

// Upstream C: opus-tools/src/resample.c:compute_gcd
fn common_factor(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Sums the products in the order of the SSE code, because the order decides the rounding.
// Upstream C: opus-tools/src/resample_sse.h:inner_product_single
fn multiply(input: &[f32], filter: &[f32], len: usize) -> f32 {
    let (input, filter) = (input.as_chunks::<4>().0, filter.as_chunks::<4>().0);
    let pairs = input.iter().zip(filter).take(len / 4);
    let [a, b, c, d] = pairs.fold([0.0; 4], |sums: [f32; 4], (input, filter)| {
        array::from_fn(|i| sums[i] + input[i] * filter[i])
    });
    (a + c) + (b + d)
}

// Upstream C: opus-tools/src/resample.c:sinc
fn sinc(cutoff: f32, x: f32, filter_len: usize) -> f32 {
    let distance = f64::from(x.abs());
    let filter_len = filter_len as f64;
    if distance < 1e-6 {
        return cutoff;
    }
    if distance > 0.5 * filter_len {
        return 0.0;
    }
    let angle = PI * f64::from(x * cutoff);
    let window = window((2.0 * f64::from(x) / filter_len).abs() as f32);
    (f64::from(cutoff) * angle.sin() / angle * window) as f32
}

/// Returns the window at a place from 0 in the middle to 1 at the end.
// Upstream C: opus-tools/src/resample.c:compute_func
fn window(x: f32) -> f64 {
    let y = x * 32.0;
    let index = y.floor();
    let part = y - index;
    let square = f64::from(part * part);
    let cube = f64::from(part * part * part);
    let part = f64::from(part);
    let d = -0.1666666667 * part + 0.1666666667 * cube;
    let c = part + 0.5 * square - 0.5 * cube;
    let a = -0.3333333333 * part + 0.5 * square - 0.1666666667 * cube;
    let b = 1.0 - d - c - a;
    let points = WINDOW.get(index as usize..).unwrap_or_default();
    let &[p0, p1, p2, p3, ..] = points else {
        return 0.0;
    };
    a * p0 + b * p1 + c * p2 + d * p3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signal::{hash, noise};

    #[test]
    fn the_samples_equal_those_of_opusdec() {
        for (rate, frames, expected) in [
            (44_100, 8780, 0xca58_207b_4d0c_cd19),
            (8000, 1560, 0x40a6_bec4_7816_487b),
            (11_025, 2165, 0xaf08_c5d7_ca3a_a5fd),
            (16_000, 3160, 0x3667_b0fe_db6c_fc45),
            (24_000, 4760, 0x092e_69c0_62a4_9b5b),
            (32_000, 6360, 0x7a3e_9e07_7f14_9be9),
            (96_000, 19_120, 0xf2e0_6ba1_1a1d_aa10),
            (192_000, 38_240, 0x37b2_3033_3681_af2c),
            (37_800, 7520, 0x3fa8_a543_9f60_8372),
        ] {
            let mut resampler = Resampler::new(2, 48_000, rate);
            let mut seed = 1;
            let packets = (0..10).flat_map(|_| resampler.resample(&noise(&mut seed, 0.5, 2 * 960)));
            let out = packets.collect::<Vec<_>>();
            assert_eq!(out.len(), 2 * frames, "{rate} Hz");
            let bytes = out.into_iter().flat_map(f32::to_le_bytes);
            assert_eq!(hash(&bytes.collect::<Vec<_>>()), expected, "{rate} Hz");
        }
    }

    #[test]
    fn the_samples_equal_those_of_libopusenc() {
        for (rate, frames, latency, expected) in [
            (8000, 57_360, 240, 0xc627_d35c_ffbd_6f42),
            (11_025, 41_622, 174, 0xc0b9_e597_c3b4_3616),
            (44_100, 10_406, 44, 0x7dc4_1af6_e494_8b3a),
            (88_200, 5184, 41, 0x8f0a_7949_96c1_f121),
            (192_000, 2360, 40, 0x8f8b_aaf4_9276_ae73),
            (768_000, 560, 40, 0xb46b_fcb1_d079_e232),
        ] {
            let mut resampler = Resampler::new(2, rate, 48_000);
            assert_eq!(resampler.output_latency(), latency, "{rate} Hz");
            let out = resampler.resample(&noise(&mut 1, 0.5, 2 * 9600));
            assert_eq!(out.len(), 2 * frames, "{rate} Hz");
            let bytes = out.into_iter().flat_map(f32::to_le_bytes);
            assert_eq!(hash(&bytes.collect::<Vec<_>>()), expected, "{rate} Hz");
        }
    }
}
