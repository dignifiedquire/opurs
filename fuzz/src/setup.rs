//! Draws the settings that most targets start with.

use libfuzzer_sys::arbitrary::{Result, Unstructured};
use opurs::{Application, Channels, SampleRate};
use opurs_tools::parity;

/// The sample rates of encoders and decoders.
pub const SAMPLE_RATES: &[SampleRate] = &[
    SampleRate::Hz8000,
    SampleRate::Hz12000,
    SampleRate::Hz16000,
    SampleRate::Hz24000,
    SampleRate::Hz48000,
    #[cfg(feature = "qext")]
    SampleRate::Hz96000,
];
/// The applications of an encoder.
pub const APPLICATIONS: [Application; 5] = [
    Application::Voip,
    Application::Audio,
    Application::RestrictedLowDelay,
    Application::RestrictedSilk,
    Application::RestrictedCelt,
];
/// Valid frame durations, in units of 2.5 ms.
pub const FRAME_UNITS: [usize; 9] = [1, 2, 4, 8, 16, 24, 32, 40, 48];

/// Caps both sides at a drawn SIMD level.
pub fn draw_arch_cap(u: &mut Unstructured<'_>) -> Result<()> {
    let levels = parity::arch_levels();
    parity::set_arch_cap(*u.choose(&levels)?);
    Ok(())
}

/// Returns mono or stereo.
pub fn draw_channels(u: &mut Unstructured<'_>) -> Result<Channels> {
    Ok(if u.arbitrary()? {
        Channels::Stereo
    } else {
        Channels::Mono
    })
}

/// Returns the size of an output buffer, mostly `large` and else at most `small` bytes.
pub fn draw_buffer_size(u: &mut Unstructured<'_>, small: u16, large: u16) -> Result<u16> {
    if u.ratio(1, 7)? {
        u.int_in_range(0..=small)
    } else {
        Ok(large)
    }
}
