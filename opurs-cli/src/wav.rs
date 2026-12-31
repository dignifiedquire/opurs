//! The header and the channel order of WAV files.

/// The format of the samples in the output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Format {
    Signed16,
    Float32,
}

impl Format {
    pub(crate) fn sample_len(self) -> u8 {
        match self {
            Self::Signed16 => 2,
            Self::Float32 => 4,
        }
    }
}

/// The length if it is not known, as in a pipe. Known lengths are smaller.
pub(crate) const UNKNOWN_LEN: u32 = 0x7fff_ffff;

/// The speakers for one to eight channels.
const SPEAKERS: [u32; 8] = [0x4, 0x3, 0x7, 0x33, 0x37, 0x3f, 0x70f, 0x63f];

/// The end of a format identifier. The code of the format is in front of it.
const SUBFORMAT: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];

/// Returns the header for a file of unknown length.
// Upstream C: opus-tools/src/wav_io.c:write_wav_header
pub(crate) fn header(rate: u32, family: u8, channels: u8, format: Format) -> Vec<u8> {
    let speakers = usize::from(channels)
        .checked_sub(1)
        .and_then(|i| SPEAKERS.get(i));
    let is_surround = family == 1 && channels > 2 && speakers.is_some();
    let is_extensible = is_surround || format == Format::Float32;
    let code: u16 = match format {
        Format::Signed16 => 1,
        Format::Float32 => 3,
    };
    let sample_len = u16::from(format.sample_len());
    let frame_len = sample_len * u16::from(channels);
    let mut header = b"RIFF".to_vec();
    header.extend(UNKNOWN_LEN.to_le_bytes());
    header.extend(b"WAVEfmt ");
    header.extend(if is_extensible { 40u32 } else { 16 }.to_le_bytes());
    header.extend(if is_extensible { 0xfffe } else { code }.to_le_bytes());
    header.extend(u16::from(channels).to_le_bytes());
    header.extend(rate.to_le_bytes());
    header.extend((u32::from(frame_len) * rate).to_le_bytes());
    header.extend(frame_len.to_le_bytes());
    header.extend((8 * sample_len).to_le_bytes());
    if is_extensible {
        header.extend(22u16.to_le_bytes());
        header.extend((8 * sample_len).to_le_bytes());
        header.extend(speakers.copied().unwrap_or_default().to_le_bytes());
        header.extend(code.to_le_bytes());
        header.extend(SUBFORMAT);
    }
    header.extend(b"data");
    header.extend(UNKNOWN_LEN.to_le_bytes());
    header
}

/// Returns the decoded channel for each channel of a WAV file, or `None` if the order is the same.
// Upstream C: opus-tools/src/wav_io.c:adjust_wav_mapping
pub(crate) fn channel_order(family: u8, channels: u8) -> Option<&'static [usize]> {
    let order: &[usize] = match (family, channels) {
        (1, 3) => &[0, 2, 1],
        (1, 5) => &[0, 2, 1, 3, 4],
        (1, 6) => &[0, 2, 1, 5, 3, 4],
        (1, 7) => &[0, 2, 1, 6, 5, 3, 4],
        (1, 8) => &[0, 2, 1, 7, 5, 6, 3, 4],
        _ => return None,
    };
    Some(order)
}

/// Returns the channel of a WAV file for each channel of Opus, or `None` if the order is the same.
// Upstream C: opus-tools/src/opus_header.c:wav_permute_matrix
pub(crate) fn vorbis_order(channels: u16) -> Option<&'static [usize]> {
    let order: &[usize] = match channels {
        3 => &[0, 2, 1],
        5 => &[0, 2, 1, 3, 4],
        6 => &[0, 2, 1, 4, 5, 3],
        7 => &[0, 2, 1, 5, 6, 4, 3],
        8 => &[0, 2, 1, 6, 7, 4, 5, 3],
        _ => return None,
    };
    Some(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_and_decoding_have_opposite_orders() {
        for channels in 1..=9 {
            match (vorbis_order(channels.into()), channel_order(1, channels)) {
                (Some(encoded), Some(decoded)) => {
                    let both = decoded.iter().map(|&i| encoded[i]).collect::<Vec<_>>();
                    assert!(both.into_iter().eq(0..channels.into()), "{channels}");
                }
                (None, None) => {}
                other => panic!("{channels}: {other:?}"),
            }
        }
    }

    #[test]
    fn the_header_equals_that_of_opusdec() {
        let expected = b"RIFF\xff\xff\xff\x7fWAVEfmt \x10\0\0\0\x01\0\x02\0\x44\xac\0\0\
            \x10\xb1\x02\0\x04\0\x10\0data\xff\xff\xff\x7f";
        assert_eq!(header(44_100, 0, 2, Format::Signed16), expected);
        let expected = b"RIFF\xff\xff\xff\x7fWAVEfmt \x28\0\0\0\xfe\xff\x02\0\x80\xbb\0\0\
            \0\xdc\x05\0\x08\0\x20\0\x16\0\x20\0\x03\0\0\0\
            \x03\0\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71data\xff\xff\xff\x7f";
        assert_eq!(header(48_000, 0, 2, Format::Float32), expected);
        let expected = b"RIFF\xff\xff\xff\x7fWAVEfmt \x28\0\0\0\xfe\xff\x06\0\x80\xbb\0\0\
            \0\xca\x08\0\x0c\0\x10\0\x16\0\x10\0\x3f\0\0\0\
            \x01\0\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71data\xff\xff\xff\x7f";
        assert_eq!(header(48_000, 1, 6, Format::Signed16), expected);
    }

    #[test]
    fn surround_has_the_order_of_wav() {
        const VORBIS: [&[&str]; 8] = [
            &["C"],
            &["FL", "FR"],
            &["FL", "C", "FR"],
            &["FL", "FR", "RL", "RR"],
            &["FL", "C", "FR", "RL", "RR"],
            &["FL", "C", "FR", "RL", "RR", "LFE"],
            &["FL", "C", "FR", "SL", "SR", "RC", "LFE"],
            &["FL", "C", "FR", "SL", "SR", "RL", "RR", "LFE"],
        ];
        // This is the order of the bits in the header.
        const WAV: [&str; 9] = ["FL", "FR", "C", "LFE", "RL", "RR", "RC", "SL", "SR"];
        for (channels, vorbis) in (1..).zip(VORBIS) {
            let order = channel_order(1, channels).map_or_else(
                || vorbis.to_vec(),
                |order| order.iter().map(|&i| vorbis[i]).collect(),
            );
            let expected = WAV
                .iter()
                .copied()
                .filter(|speaker| vorbis.contains(speaker));
            assert_eq!(order, expected.collect::<Vec<_>>());
        }
    }
}
