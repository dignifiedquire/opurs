//! Mono downmix of the input for the tonality analysis.
//!
//! Upstream C: `src/analysis.c`
//! Upstream C: `src/opus_encoder.c`

use crate::{celt::float_cast::SIG_SCALE, opus::analysis::ANALYSIS_BUF_SIZE};

/// At most `ANALYSIS_BUF_SIZE` samples at 24 kHz, so twice that at 48 kHz, and the same once the
/// 16 kHz input is tripled.
pub(crate) const DOWNMIX_BUF_SIZE: usize = 2 * ANALYSIS_BUF_SIZE as usize;

/// Safe representation of interleaved PCM input for downmixing.
#[derive(derive_more::Debug)]
pub enum DownmixInput<'a> {
    Float(#[debug(skip)] &'a [f32]),
    Int(#[debug(skip)] &'a [i16]),
    Int24(#[debug(skip)] &'a [i32]),
    /// 24-bit samples read as 16-bit samples in memory order, two per sample.
    Int24AsInt(#[debug(skip)] &'a [i32]),
}

impl<'a> DownmixInput<'a> {
    /// Downmix interleaved input into a mono output buffer.
    ///
    /// - `y`: output buffer (length >= `subframe`)
    /// - `subframe`: number of output samples to produce
    /// - `offset`: sample offset into the interleaved input
    /// - `c1`: first channel index
    /// - `c2`: second channel index (-1 = none, -2 = all channels)
    /// - `channels`: total number of channels
    pub fn downmix(
        &self,
        y: &mut [f32],
        subframe: i32,
        offset: i32,
        c1: i32,
        c2: i32,
        channels: i32,
    ) {
        match self {
            DownmixInput::Float(x) => {
                let mut j = 0;
                while j < subframe {
                    y[j as usize] = x[((j + offset) * channels + c1) as usize] * SIG_SCALE;
                    j += 1;
                }
                if c2 > -1 {
                    j = 0;
                    while j < subframe {
                        y[j as usize] += x[((j + offset) * channels + c2) as usize] * SIG_SCALE;
                        j += 1;
                    }
                } else if c2 == -2 {
                    let mut c_idx = 1;
                    while c_idx < channels {
                        j = 0;
                        while j < subframe {
                            y[j as usize] +=
                                x[((j + offset) * channels + c_idx) as usize] * SIG_SCALE;
                            j += 1;
                        }
                        c_idx += 1;
                    }
                }
                // Saturate and replace NaN to prevent downstream issues
                for sample in y.iter_mut().take(subframe as usize) {
                    *sample = sample.clamp(-65536.0, 65536.0);
                    if sample.is_nan() {
                        *sample = 0.0;
                    }
                }
            }
            DownmixInput::Int(x) => {
                downmix_int(|i| x[i], y, subframe, offset, c1, c2, channels);
            }
            DownmixInput::Int24AsInt(x) => {
                let x = |i: usize| {
                    let [b0, b1, b2, b3] = x[i / 2].to_ne_bytes();
                    let half = if i.is_multiple_of(2) {
                        [b0, b1]
                    } else {
                        [b2, b3]
                    };
                    i16::from_ne_bytes(half)
                };
                downmix_int(x, y, subframe, offset, c1, c2, channels);
            }
            DownmixInput::Int24(x) => {
                let mut j = 0;
                while j < subframe {
                    y[j as usize] = x[((j + offset) * channels + c1) as usize] as f32 / 256.0;
                    j += 1;
                }
                if c2 > -1 {
                    j = 0;
                    while j < subframe {
                        y[j as usize] += x[((j + offset) * channels + c2) as usize] as f32 / 256.0;
                        j += 1;
                    }
                } else if c2 == -2 {
                    let mut c_idx = 1;
                    while c_idx < channels {
                        j = 0;
                        while j < subframe {
                            y[j as usize] +=
                                x[((j + offset) * channels + c_idx) as usize] as f32 / 256.0;
                            j += 1;
                        }
                        c_idx += 1;
                    }
                }
            }
        }
    }

    /// `buf` is scratch of at least [`DOWNMIX_BUF_SIZE`] values, and its contents on entry do not
    /// matter.
    ///
    /// Upstream C: src/analysis.c:downmix_and_resample
    pub fn downmix_and_resample(
        &self,
        y: &mut [f32],
        s: &mut [f32; 3],
        buf: &mut [f32],
        mut subframe: i32,
        mut offset: i32,
        c1: i32,
        c2: i32,
        c: i32,
        fs: i32,
    ) -> f32 {
        let mut j: i32;
        let mut ret: f32 = 0 as f32;
        if subframe == 0 {
            return 0 as f32;
        }
        debug_assert!(
            matches!(fs, 16000 | 24000 | 48000),
            "libopus: assert(fs == 48000 || fs == 24000 || fs == 16000) called"
        );
        if fs == 48000 {
            subframe *= 2;
            offset *= 2;
        } else if fs == 16000 {
            subframe = subframe * 2 / 3;
            offset = offset * 2 / 3;
        }
        let tmp = &mut buf[..subframe as usize];
        self.downmix(tmp, subframe, offset, c1, c2, c);
        if (c2 == -2 && c == 2) || c2 > -1 {
            j = 0;
            while j < subframe {
                tmp[j as usize] *= 0.5f32;
                j += 1;
            }
        }
        if fs == 48000 {
            ret = resampler_down2_hp(s, y, tmp, subframe);
        } else if fs == 24000 {
            y[..subframe as usize].copy_from_slice(&tmp[..subframe as usize]);
        } else if fs == 16000 {
            // C copies each sample three times into a second buffer. This triples them in place, from
            // the end, so every sample is read before it is overwritten.
            let n = subframe as usize;
            for j in (0..n).rev() {
                let v = buf[j];
                buf[3 * j..3 * j + 3].fill(v);
            }
            resampler_down2_hp(s, y, &buf[..3 * n], 3 * subframe);
        }
        ret *= 1.0f32 / 32768.0 / 32768.0;
        ret
    }
}

/// Downmixes interleaved 16-bit input, reading sample `i` as `x(i)`.
///
/// Upstream C: src/opus_encoder.c:downmix_int
fn downmix_int(
    x: impl Fn(usize) -> i16,
    y: &mut [f32],
    subframe: i32,
    offset: i32,
    c1: i32,
    c2: i32,
    channels: i32,
) {
    let mut j = 0;
    while j < subframe {
        y[j as usize] = f32::from(x(((j + offset) * channels + c1) as usize));
        j += 1;
    }
    if c2 > -1 {
        j = 0;
        while j < subframe {
            y[j as usize] += i32::from(x(((j + offset) * channels + c2) as usize)) as f32;
            j += 1;
        }
    } else if c2 == -2 {
        let mut c_idx = 1;
        while c_idx < channels {
            j = 0;
            while j < subframe {
                y[j as usize] += i32::from(x(((j + offset) * channels + c_idx) as usize)) as f32;
                j += 1;
            }
            c_idx += 1;
        }
    }
}

/// Upstream C: src/analysis.c:silk_resampler_down2_hp
fn resampler_down2_hp(s: &mut [f32; 3], out: &mut [f32], in_0: &[f32], in_len: i32) -> f32 {
    let len2: i32 = in_len / 2;
    let mut in32: f32;
    let mut out32: f32;
    let mut out32_hp: f32;
    let mut y: f32;
    let mut x: f32;
    let mut hp_ener: f32 = 0 as f32;
    let mut k = 0;
    while k < len2 {
        in32 = in_0[(2 * k) as usize];
        y = in32 - s[0];
        x = 0.6074371f32 * y;
        out32 = s[0] + x;
        s[0] = in32 + x;
        out32_hp = out32;
        in32 = in_0[(2 * k + 1) as usize];
        y = in32 - s[1];
        x = 0.15063f32 * y;
        out32 += s[1];
        out32 += x;
        s[1] = in32 + x;
        y = -in32 - s[2];
        x = 0.15063f32 * y;
        out32_hp += s[2];
        out32_hp += x;
        s[2] = -in32 + x;
        hp_ener += out32_hp * out32_hp;
        out[k as usize] = 0.5f32 * out32;
        k += 1;
    }
    hp_ener
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_and_resample_24k_passthrough_matches_downmix_scale() {
        let input_pcm = vec![0.25f32; 16];
        let input = DownmixInput::Float(&input_pcm);
        let mut y = vec![0.0f32; 8];
        let mut s = [0.0f32; 3];

        let hp = input.downmix_and_resample(
            &mut y,
            &mut s,
            &mut [0.0; DOWNMIX_BUF_SIZE],
            8,
            0,
            0,
            -1,
            1,
            24000,
        );
        assert_eq!(hp, 0.0);
        for &v in &y {
            assert!((v - 8192.0).abs() < 1e-3, "unexpected sample {v}");
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic]
    fn downmix_and_resample_unsupported_fs_triggers_debug_assert() {
        let input_pcm = vec![0.25f32; 8];
        let input = DownmixInput::Float(&input_pcm);
        let mut y = vec![0.0f32; 4];
        let mut s = [0.0f32; 3];
        let _ = input.downmix_and_resample(
            &mut y,
            &mut s,
            &mut [0.0; DOWNMIX_BUF_SIZE],
            4,
            0,
            0,
            -1,
            1,
            44100,
        );
    }
}
