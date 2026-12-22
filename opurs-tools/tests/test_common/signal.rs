//! Test signals for encoders.

use std::f64::consts::TAU;

use proptest::prelude::*;

/// A test signal the encoder compresses.
#[derive(Clone, Debug)]
pub(crate) enum Signal {
    Silence,
    Sine { hz: u16, amplitude: i16 },
    Square { hz: u16, amplitude: i16 },
    Noise { amplitude: i16 },
    Impulses { period: u16, amplitude: i16 },
}

/// Generates a test signal.
pub(crate) fn signal() -> impl Strategy<Value = Signal> {
    prop_oneof![
        Just(Signal::Silence),
        (20..20_000u16, any::<i16>()).prop_map(|(hz, amplitude)| Signal::Sine { hz, amplitude }),
        (20..5_000u16, any::<i16>()).prop_map(|(hz, amplitude)| Signal::Square { hz, amplitude }),
        any::<i16>().prop_map(|amplitude| Signal::Noise { amplitude }),
        (1..2_000u16, any::<i16>())
            .prop_map(|(period, amplitude)| Signal::Impulses { period, amplitude }),
    ]
}

/// Renders one frame of interleaved PCM, advancing the sample clock `t`.
pub(crate) fn render(
    signal: &Signal,
    frame_size: usize,
    channels: usize,
    rate: i32,
    t: &mut u64,
) -> Vec<i16> {
    let mut noise = (*t as u32).wrapping_mul(2_654_435_761) | 1;
    let mut pcm = Vec::with_capacity(frame_size * channels);
    for _ in 0..frame_size {
        let phase = *t as f64 / f64::from(rate);
        for channel in 0..channels {
            let hz_scale = 1.0 + 0.5 * channel as f64;
            let sample = match *signal {
                Signal::Silence => 0.0,
                Signal::Sine { hz, amplitude } => {
                    f64::from(amplitude) * (TAU * f64::from(hz) * hz_scale * phase).sin()
                }
                Signal::Square { hz, amplitude } => {
                    let s = (TAU * f64::from(hz) * hz_scale * phase).sin();
                    f64::from(amplitude) * s.signum()
                }
                Signal::Noise { amplitude } => {
                    noise ^= noise << 13;
                    noise ^= noise >> 17;
                    noise ^= noise << 5;
                    f64::from(amplitude) * (f64::from(noise) / f64::from(u32::MAX) * 2.0 - 1.0)
                }
                Signal::Impulses { period, amplitude } => {
                    if *t % u64::from(period) == channel as u64 {
                        f64::from(amplitude)
                    } else {
                        0.0
                    }
                }
            };
            pcm.push(sample as i16);
        }
        *t += 1;
    }
    pcm
}
