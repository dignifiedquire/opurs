//! Mixes all channels down to stereo.

/// The share of each channel in the left and the right output, for three to eight channels.
const MATRICES: [&[[f32; 2]]; 6] = [
    &[[0.5858, 0.0], [0.4142, 0.4142], [0.0, 0.5858]],
    &[
        [0.4226, 0.0],
        [0.0, 0.4226],
        [0.366, 0.2114],
        [0.2114, 0.366],
    ],
    &[
        [0.651, 0.0],
        [0.46, 0.46],
        [0.0, 0.651],
        [0.5636, 0.3254],
        [0.3254, 0.5636],
    ],
    &[
        [0.529, 0.0],
        [0.3741, 0.3741],
        [0.0, 0.529],
        [0.4582, 0.2645],
        [0.2645, 0.4582],
        [0.3741, 0.3741],
    ],
    &[
        [0.4553, 0.0],
        [0.322, 0.322],
        [0.0, 0.4553],
        [0.3943, 0.2277],
        [0.2277, 0.3943],
        [0.2788, 0.2788],
        [0.322, 0.322],
    ],
    &[
        [0.3886, 0.0],
        [0.2748, 0.2748],
        [0.0, 0.3886],
        [0.3366, 0.1943],
        [0.1943, 0.3366],
        [0.3366, 0.1943],
        [0.1943, 0.3366],
        [0.2748, 0.2748],
    ],
];

/// Returns interleaved stereo for interleaved samples with up to eight channels.
// Upstream C: opusfile/src/opusfile.c:op_stereo_filter
pub(crate) fn mix_to_stereo(pcm: &[f32], channels: usize) -> Vec<f32> {
    if channels == 1 {
        return pcm.iter().flat_map(|&sample| [sample; 2]).collect();
    }
    let matrix = channels.checked_sub(3).and_then(|i| MATRICES.get(i));
    let Some(matrix) = matrix else {
        return pcm.to_vec();
    };
    let frames = pcm.chunks_exact(channels).flat_map(|frame| {
        let shares = frame.iter().zip(*matrix);
        shares.fold([0.0; 2], |[left, right], (sample, share)| {
            [left + share[0] * sample, right + share[1] * sample]
        })
    });
    frames.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RFC 7845, section 5.1.1.5.
    #[test]
    fn the_shares_are_those_of_the_rfc() {
        const EXPECTED: [&[[f32; 2]]; 6] = [
            &[[0.585786, 0.0], [0.414214, 0.414214], [0.0, 0.585786]],
            &[
                [0.422650, 0.0],
                [0.0, 0.422650],
                [0.366025, 0.211325],
                [0.211325, 0.366025],
            ],
            &[
                [0.650802, 0.0],
                [0.460186, 0.460186],
                [0.0, 0.650802],
                [0.563611, 0.325401],
                [0.325401, 0.563611],
            ],
            &[
                [0.529067, 0.0],
                [0.374107, 0.374107],
                [0.0, 0.529067],
                [0.458186, 0.264534],
                [0.264534, 0.458186],
                [0.374107, 0.374107],
            ],
            &[
                [0.455310, 0.0],
                [0.321953, 0.321953],
                [0.0, 0.455310],
                [0.394310, 0.227655],
                [0.227655, 0.394310],
                [0.278819, 0.278819],
                [0.321953, 0.321953],
            ],
            &[
                [0.388631, 0.0],
                [0.274804, 0.274804],
                [0.0, 0.388631],
                [0.336565, 0.194316],
                [0.194316, 0.336565],
                [0.336565, 0.194316],
                [0.194316, 0.336565],
                [0.274804, 0.274804],
            ],
        ];
        for (channels, shares) in (3..).zip(EXPECTED) {
            for (channel, share) in shares.iter().enumerate() {
                let mut pcm = vec![0.0; channels];
                pcm[channel] = 1.0;
                let mixed = mix_to_stereo(&pcm, channels);
                let is_close = mixed.iter().zip(share).all(|(a, b)| (a - b).abs() < 2e-4);
                assert!(is_close, "{channel} of {channels}: {mixed:?} {share:?}");
            }
        }
    }

    #[test]
    fn mono_and_stereo_stay_as_they_are() {
        assert_eq!(mix_to_stereo(&[0.5, -0.25], 1), [0.5, 0.5, -0.25, -0.25]);
        assert_eq!(mix_to_stereo(&[0.5, -0.25], 2), [0.5, -0.25]);
    }
}
