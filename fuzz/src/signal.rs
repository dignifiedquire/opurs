//! Test signals for encoders.

use std::f64::consts::TAU;

use libfuzzer_sys::arbitrary::{Result, Unstructured};
use opurs::SampleRate;
use opurs_tools::parity::Pcm;

/// The most samples of a frame with raw bits from the input.
const MAX_RAW_SAMPLES: usize = 8;

/// The test signal both encoders receive.
#[derive(Clone, Copy, Debug)]
pub struct Signal {
    rate: i32,
    channels: usize,
    /// The most input bytes that a frame takes as samples, repeated if it is longer.
    max_input_bytes: usize,
    /// The samples per channel rendered so far.
    clock: u64,
}

impl Signal {
    /// Creates a signal whose frames take at most `max_input_bytes` bytes of the input as samples.
    #[must_use]
    pub fn new(sample_rate: SampleRate, channels: usize, max_input_bytes: usize) -> Self {
        Self {
            rate: i32::from(sample_rate),
            channels,
            max_input_bytes,
            clock: 0,
        }
    }

    /// Returns this signal with `channels` channels.
    #[must_use]
    pub fn with_channels(self, channels: usize) -> Self {
        Self { channels, ..self }
    }

    /// Returns the samples per channel of `units` times 2.5 ms.
    #[must_use]
    pub fn frame_size(&self, units: usize) -> usize {
        usize::try_from(self.rate / 400).unwrap_or(0) * units
    }

    /// Returns the next frame, with a duration from `units` or a raw length, in a drawn format.
    pub fn next_frame(&mut self, u: &mut Unstructured<'_>, units: &[usize]) -> Result<Pcm> {
        let frame_size = if u.ratio(1, 9)? {
            usize::from(u.int_in_range(0..=6_000u16)?)
        } else {
            self.frame_size(*u.choose(units)?)
        };
        let samples = self.render(u, frame_size)?;
        let mut pcm = match u.int_in_range(0..=5)? {
            0 => Pcm::I16(samples),
            1 => Pcm::I24(to_int(samples, 256)),
            2 => Pcm::F32(to_float(samples, 1.0)),
            // Floats past full scale overdrive the input.
            3 => Pcm::F32(to_float(samples, 4.0)),
            // 65536 makes integers of 32 bits from those of 16.
            4 => Pcm::I24(to_int(samples, u.int_in_range(1..=65536)?)),
            // From subnormal samples to those near `f32::MAX`.
            _ => {
                let exponent = u.int_in_range(-149..=127)?;
                Pcm::F32(to_float(samples, 2f64.powi(exponent) as f32))
            }
        };
        if !pcm.is_empty() && u.ratio(1, 6)? {
            for _ in 0..u.int_in_range(1..=MAX_RAW_SAMPLES)? {
                let index = u.choose_index(pcm.len())?;
                pcm.set_bits(index, u.arbitrary()?);
            }
        }
        Ok(pcm)
    }

    /// Renders `frame_size` samples per channel of silence, a sine, noise or raw input bytes.
    fn render(&mut self, u: &mut Unstructured<'_>, frame_size: usize) -> Result<Vec<i16>> {
        let len = frame_size * self.channels;
        let samples = match u.int_in_range(0..=3)? {
            0 => vec![0; len],
            1 => {
                let hz = f64::from(u.int_in_range(20..=20_000u16)?);
                let amplitude = f64::from(u.arbitrary::<i16>()?);
                (0..len)
                    .map(|i| {
                        let t = (self.clock + (i / self.channels) as u64) as f64;
                        let hz = hz * (1.0 + 0.5 * (i % self.channels) as f64);
                        (amplitude * (TAU * hz * t / f64::from(self.rate)).sin()) as i16
                    })
                    .collect()
            }
            2 => {
                let amplitude = i32::from(u.arbitrary::<i16>()?);
                let mut state = u.arbitrary::<u32>()? | 1;
                (0..len)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        let noise = i32::from(state as u16 as i16);
                        (noise * amplitude / 32768) as i16
                    })
                    .collect()
            }
            _ => {
                let bytes = u.bytes(u.len().min(len * 2).min(self.max_input_bytes))?;
                let raw: Vec<i16> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&pair| i16::from_le_bytes(pair))
                    .collect();
                if raw.is_empty() {
                    vec![0; len]
                } else {
                    raw.into_iter().cycle().take(len).collect()
                }
            }
        };
        self.clock += frame_size as u64;
        Ok(samples)
    }
}

fn to_int(samples: Vec<i16>, factor: i32) -> Vec<i32> {
    samples.into_iter().map(|s| i32::from(s) * factor).collect()
}

fn to_float(samples: Vec<i16>, scale: f32) -> Vec<f32> {
    samples
        .into_iter()
        .map(|s| f32::from(s) / 32768.0 * scale)
        .collect()
}
