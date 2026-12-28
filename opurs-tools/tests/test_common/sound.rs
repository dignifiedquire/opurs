//! Mono audio that changes between speech, music, noise and silence.

use std::f32::consts::TAU;

use proptest::prelude::*;

/// The length of the filter of [`Sound::Muffled`]. It is even, so no coefficient divides by zero.
const LOW_PASS_LEN: usize = 48;

/// A kind of audio, with amplitudes on the scale of `i16`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Sound {
    Silence,
    /// Pulses at a slowly changing pitch through two resonances, like a vowel.
    Voiced {
        hz: f32,
        amplitude: f32,
    },
    /// A vowel that stops and starts again every 50 ms.
    Syllables {
        hz: f32,
        amplitude: f32,
    },
    /// Noise without low frequencies, like a fricative.
    Unvoiced {
        amplitude: f32,
    },
    Noise {
        amplitude: f32,
    },
    /// Noise without frequencies above `hz`, like audio from a lower sample rate.
    Muffled {
        hz: f32,
        amplitude: f32,
    },
    Tone {
        hz: f32,
        amplitude: f32,
    },
    Chord {
        hz: f32,
        amplitude: f32,
    },
}

/// Generates a kind of audio at any level, from less than a step of `i16` to clipping.
pub(crate) fn sound() -> impl Strategy<Value = Sound> {
    let amplitude = || (-2.0..17.0f32).prop_map(f32::exp2);
    prop_oneof![
        2 => Just(Sound::Silence),
        4 => (60.0..450.0f32, amplitude()).prop_map(|(hz, amplitude)| Sound::Voiced { hz, amplitude }),
        2 => (60.0..450.0f32, amplitude()).prop_map(|(hz, amplitude)| Sound::Syllables { hz, amplitude }),
        2 => amplitude().prop_map(|amplitude| Sound::Unvoiced { amplitude }),
        1 => amplitude().prop_map(|amplitude| Sound::Noise { amplitude }),
        2 => (200.0..6_000.0f32, amplitude())
            .prop_map(|(hz, amplitude)| Sound::Muffled { hz, amplitude }),
        1 => (30.0..12_000.0f32, amplitude()).prop_map(|(hz, amplitude)| Sound::Tone { hz, amplitude }),
        2 => (100.0..2_000.0f32, amplitude()).prop_map(|(hz, amplitude)| Sound::Chord { hz, amplitude }),
    ]
}

/// Returns a coefficient of a low-pass filter with the edge `cutoff`, relative to the sample rate.
fn low_pass_tap(i: u8, cutoff: f32) -> f32 {
    let position = (f32::from(i) + 0.5) / LOW_PASS_LEN as f32;
    let blackman = 0.42 - 0.5 * (TAU * position).cos() + 0.08 * (2.0 * TAU * position).cos();
    let t = (position - 0.5) * LOW_PASS_LEN as f32;
    blackman * (TAU * cutoff * t).sin() / (TAU / 2.0 * t)
}

/// A two-pole resonance.
#[derive(Default)]
struct Resonance {
    y: [f32; 2],
}

impl Resonance {
    fn filter(&mut self, x: f32, hz: f32, rate: f32) -> f32 {
        let radius = 1.0 - TAU * 40.0 / rate;
        let [y1, y2] = self.y;
        let y = x + 2.0 * radius * (TAU * hz / rate).cos() * y1 - radius * radius * y2;
        self.y = [y, y1];
        y
    }
}

/// Renders [`Sound`]s one after another, without a gap in the phases and filters.
pub(crate) struct SoundRenderer {
    rate: f32,
    phase: f32,
    vibrato: f32,
    /// The position in the 100 ms of a syllable and its pause.
    syllable: f32,
    resonances: [Resonance; 2],
    last_noise: f32,
    /// The noise of the last samples, the newest one first.
    noise: [f32; LOW_PASS_LEN],
    seed: u32,
}

impl SoundRenderer {
    pub(crate) fn new(rate: usize) -> Self {
        Self {
            rate: rate as f32,
            phase: 0.0,
            vibrato: 0.0,
            syllable: 0.0,
            resonances: Default::default(),
            last_noise: 0.0,
            noise: [0.0; LOW_PASS_LEN],
            seed: 0x2545_f491,
        }
    }

    /// Returns a value from -1 to 1.
    fn draw_noise(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.seed as f32 / u32::MAX as f32 * 2.0 - 1.0
    }

    /// Returns the next sample, clipped to the range of `i16`.
    pub(crate) fn render(&mut self, sound: Sound) -> f32 {
        let noise = self.draw_noise();
        let mut advance = |hz: f32| {
            self.phase += hz / self.rate;
            let is_wrapped = self.phase >= 1.0;
            self.phase = self.phase.fract();
            is_wrapped
        };
        let sample = match sound {
            Sound::Silence => 0.0,
            Sound::Voiced { hz, amplitude } | Sound::Syllables { hz, amplitude } => {
                self.vibrato = (self.vibrato + 5.0 / self.rate).fract();
                let is_pulse = advance(hz * (1.0 + 0.03 * (TAU * self.vibrato).sin()));
                let x = f32::from(u8::from(is_pulse)) + 0.002 * noise;
                let [first, second] = &mut self.resonances;
                let y = first.filter(x, 600.0, self.rate) + second.filter(x, 1700.0, self.rate);
                self.syllable = (self.syllable + 10.0 / self.rate).fract();
                let is_pause = matches!(sound, Sound::Syllables { .. }) && self.syllable >= 0.5;
                amplitude * if is_pause { 0.002 } else { 0.2 } * y
            }
            Sound::Unvoiced { amplitude } => {
                let y = noise - self.last_noise;
                self.last_noise = noise;
                amplitude * 0.5 * y
            }
            Sound::Noise { amplitude } => amplitude * noise,
            Sound::Muffled { hz, amplitude } => {
                self.noise.rotate_right(1);
                self.noise[0] = noise;
                let y: f32 = (0..)
                    .zip(&self.noise)
                    .map(|(i, x)| x * low_pass_tap(i, hz / self.rate))
                    .sum();
                amplitude * y
            }
            Sound::Tone { hz, amplitude } => {
                advance(hz);
                amplitude * (TAU * self.phase).sin()
            }
            Sound::Chord { hz, amplitude } => {
                advance(hz / 4.0);
                let y: f32 = [4.0, 5.0, 6.0]
                    .iter()
                    .map(|ratio| (TAU * self.phase * ratio).sin())
                    .sum();
                amplitude * 0.3 * y
            }
        };
        sample.clamp(-32768.0, 32767.0)
    }
}
