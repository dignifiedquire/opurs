//! Clips of the decoded IETF test vectors in `opus_newvectors/`.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const SAMPLES_PER_MS: usize = 48;

/// Reads `len_ms` milliseconds of 48 kHz stereo from `start_ms` in a test vector.
pub(crate) fn read_clip(vector: &str, start_ms: usize, len_ms: usize) -> Vec<[i16; 2]> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../opus_newvectors")
        .join(vector);
    let mut bytes = vec![0; len_ms * SAMPLES_PER_MS * 4];
    File::open(&path)
        .and_then(|mut file| {
            file.seek(SeekFrom::Start((start_ms * SAMPLES_PER_MS * 4) as u64))?;
            file.read_exact(&mut bytes)
        })
        .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            [
                i16::from_le_bytes([b[0], b[1]]),
                i16::from_le_bytes([b[2], b[3]]),
            ]
        })
        .collect()
}

/// Mixes a stereo clip down to mono.
pub(crate) fn mix_down(clip: &[[i16; 2]]) -> Vec<i16> {
    clip.iter().map(|[l, r]| l.midpoint(*r)).collect()
}
