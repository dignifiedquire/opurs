//! Input and hashes for tests with values from C.

/// Returns noise up to `gain`, the same on every platform.
pub(crate) fn noise(seed: &mut u32, gain: f32, len: usize) -> Vec<f32> {
    let samples = (0..len).map(|_| {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((*seed >> 8) as f32 / 8_388_608.0 - 1.0) * gain
    });
    samples.collect()
}

/// Returns the FNV-1a hash.
pub(crate) fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}
