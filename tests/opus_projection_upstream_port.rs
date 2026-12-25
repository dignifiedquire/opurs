//! Direct Rust port of upstream C projection tests.
//!
//! Upstream C: `tests/test_opus_projection.c`

mod test_common;

use std::{
    f64::consts::{SQRT_2, TAU},
    sync::{Mutex, MutexGuard, OnceLock, PoisonError},
};

use opurs::{
    Application, Bitrate, Error, Input, SampleRate, internals::MappingMatrix,
    multistream::MappingFamily, projection,
};
use rand_core::Rng;
use test_common::TestRng;

const BUFFER_SIZE: usize = 960;
const MAX_DATA_BYTES: usize = 32768;
const MAX_FRAME_SAMPLES: usize = 5760;
const ERROR_TOLERANCE: i32 = 1;

const MAX_AMBISONIC_ORDER: i32 = 5;
const NB_TEST_FRAMES: usize = 4;
const MATRIX_ROUNDTRIP_MIN_SNR_DB: f64 = 35.0;
const CODEC_ROUNDTRIP_MIN_SNR_DB: f64 = 12.0;

const SIMPLE_MATRIX_ROWS: usize = 4;
const SIMPLE_MATRIX_COLS: usize = 3;
const SIMPLE_MATRIX_SIZE: usize = 12;
const SIMPLE_MATRIX_FRAME_SIZE: usize = 10;
const SIMPLE_MATRIX_INPUT_SIZE: usize = 30;
const SIMPLE_MATRIX_OUTPUT_SIZE: usize = 40;

const SIMPLE_MATRIX_DATA: [i16; SIMPLE_MATRIX_SIZE] =
    [0, 32767, 0, 0, 32767, 0, 0, 0, 0, 0, 0, 32767];
const SIMPLE_MATRIX_INPUT_I16: [i16; SIMPLE_MATRIX_INPUT_SIZE] = [
    32767, 0, -32768, 29491, -3277, -29491, 26214, -6554, -26214, 22938, -9830, -22938, 19661,
    -13107, -19661, 16384, -16384, -16384, 13107, -19661, -13107, 9830, -22938, -9830, 6554,
    -26214, -6554, 3277, -29491, -3277,
];
const SIMPLE_MATRIX_EXPECTED_I16: [i16; SIMPLE_MATRIX_OUTPUT_SIZE] = [
    0, 32767, 0, -32768, -3277, 29491, 0, -29491, -6554, 26214, 0, -26214, -9830, 22938, 0, -22938,
    -13107, 19661, 0, -19661, -16384, 16384, 0, -16384, -19661, 13107, 0, -13107, -22938, 9830, 0,
    -9830, -26214, 6554, 0, -6554, -29491, 3277, 0, -3277,
];

fn test_guard() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn res_to_i16(sample: f32) -> i16 {
    ((sample * 32768.0).round() as i32).clamp(-32768, 32767) as i16
}

fn assert_res_eq_i16(got: &[f32], expected: &[i16], tolerance: i32, context: &str) {
    assert_eq!(got.len(), expected.len());
    for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let g_i16 = i32::from(res_to_i16(g));
        let e_i16 = i32::from(e);
        assert!(
            (g_i16 - e_i16).abs() <= tolerance,
            "{context} mismatch at index {idx}: got {g_i16}, expected {e_i16}"
        );
    }
}

fn assert_i16_eq(got: &[i16], expected: &[i16], tolerance: i32, context: &str) {
    assert_eq!(got.len(), expected.len());
    for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (i32::from(g) - i32::from(e)).abs() <= tolerance,
            "{context} mismatch at index {idx}: got {g}, expected {e}"
        );
    }
}

/// Upstream C: `tests/test_opus_projection.c:test_simple_matrix`.
#[test]
fn projection_upstream_simple_matrix() {
    let _guard = test_guard();

    let matrix = MappingMatrix::new(
        SIMPLE_MATRIX_ROWS,
        SIMPLE_MATRIX_COLS,
        0,
        &SIMPLE_MATRIX_DATA,
    )
    .expect("mapping matrix init");

    let input_res = SIMPLE_MATRIX_INPUT_I16
        .iter()
        .map(|&v| f32::from(v) / 32768.0)
        .collect::<Vec<_>>();

    let mut out_in_short = vec![0f32; SIMPLE_MATRIX_OUTPUT_SIZE];
    for row in 0..SIMPLE_MATRIX_ROWS {
        matrix
            .multiply_channel_in_short(
                &SIMPLE_MATRIX_INPUT_I16,
                SIMPLE_MATRIX_COLS,
                &mut out_in_short[row..],
                row,
                SIMPLE_MATRIX_ROWS,
                SIMPLE_MATRIX_FRAME_SIZE,
            )
            .expect("multiply_channel_in_short");
    }
    assert_res_eq_i16(
        &out_in_short,
        &SIMPLE_MATRIX_EXPECTED_I16,
        ERROR_TOLERANCE,
        "mapping_matrix_multiply_channel_in_short",
    );

    let mut out_short = vec![0i16; SIMPLE_MATRIX_OUTPUT_SIZE];
    for col in 0..SIMPLE_MATRIX_COLS {
        matrix
            .multiply_channel_out_short(
                &input_res[col..],
                col,
                SIMPLE_MATRIX_COLS,
                &mut out_short,
                SIMPLE_MATRIX_ROWS,
                SIMPLE_MATRIX_FRAME_SIZE,
            )
            .expect("multiply_channel_out_short");
    }
    assert_i16_eq(
        &out_short,
        &SIMPLE_MATRIX_EXPECTED_I16,
        ERROR_TOLERANCE,
        "mapping_matrix_multiply_channel_out_short",
    );

    let mut out_in_float = vec![0f32; SIMPLE_MATRIX_OUTPUT_SIZE];
    for row in 0..SIMPLE_MATRIX_ROWS {
        matrix
            .multiply_channel_in_float(
                &input_res,
                SIMPLE_MATRIX_COLS,
                &mut out_in_float[row..],
                row,
                SIMPLE_MATRIX_ROWS,
                SIMPLE_MATRIX_FRAME_SIZE,
            )
            .expect("multiply_channel_in_float");
    }
    assert_res_eq_i16(
        &out_in_float,
        &SIMPLE_MATRIX_EXPECTED_I16,
        ERROR_TOLERANCE,
        "mapping_matrix_multiply_channel_in_float",
    );

    let mut out_out_float = vec![0f32; SIMPLE_MATRIX_OUTPUT_SIZE];
    for col in 0..SIMPLE_MATRIX_COLS {
        matrix
            .multiply_channel_out_float(
                &input_res[col..],
                col,
                SIMPLE_MATRIX_COLS,
                &mut out_out_float,
                SIMPLE_MATRIX_ROWS,
                SIMPLE_MATRIX_FRAME_SIZE,
            )
            .expect("mapping_matrix_multiply_channel_out_float");
    }
    assert_res_eq_i16(
        &out_out_float,
        &SIMPLE_MATRIX_EXPECTED_I16,
        ERROR_TOLERANCE,
        "mapping_matrix_multiply_channel_out_float",
    );
}

fn expected_creation_error(channels: i32) -> Option<Error> {
    let order_plus_one = f64::from(channels).sqrt().floor() as i32;
    let nondiegetic_channels = channels - order_plus_one * order_plus_one;
    if !(1..=15).contains(&order_plus_one)
        || (nondiegetic_channels != 0 && nondiegetic_channels != 2)
    {
        Some(Error::BadArg)
    } else if (2..=MAX_AMBISONIC_ORDER + 1).contains(&order_plus_one) {
        None
    } else {
        Some(Error::Unimplemented)
    }
}

/// Upstream C: `tests/test_opus_projection.c:test_creation_arguments`.
#[test]
fn projection_upstream_creation_arguments() {
    let _guard = test_guard();

    for channels in 0..=254u8 {
        let error = match projection::Encoder::new(
            SampleRate::Hz48000,
            channels,
            MappingFamily::AmbisonicsProjection,
            Application::Audio,
        ) {
            Ok(enc) => {
                let matrix = enc.demixing_matrix();
                assert!(
                    !matrix.as_bytes().is_empty(),
                    "demixing matrix size must be positive"
                );
                projection::Decoder::new(SampleRate::Hz48000, enc.layout(), &matrix).err()
            }
            Err(error) => Some(error),
        };

        assert_eq!(
            error,
            expected_creation_error(i32::from(channels)),
            "creation-argument mismatch: channels={channels}"
        );
    }
}

/// Upstream C: `tests/test_opus_projection.c:generate_music`.
fn projection_generate_music(buf: &mut [i16], len: usize, channels: usize, rng: &mut TestRng) {
    let mut a = vec![0i32; channels];
    let mut b = vec![0i32; channels];
    let mut c = vec![0i32; channels];
    let mut d = vec![0i32; channels];
    let mut j = 0i32;

    for i in 0..len {
        for k in 0..channels {
            let term = (j >> 12) ^ (((j >> 10) | (j >> 12)) & 26 & (j >> 7));
            let mut v = ((j.wrapping_mul(term) & 128) + 128) << 15;

            let r0 = rng.next_u32();
            v = (v as u32).wrapping_add(r0 & 65535) as i32;
            v = (v as u32).wrapping_sub(r0 >> 16) as i32;
            let r1 = rng.next_u32();
            v = (v as u32).wrapping_add(r1 & 65535) as i32;
            v = (v as u32).wrapping_sub(r1 >> 16) as i32;

            b[k] = v
                .wrapping_sub(a[k])
                .wrapping_add((b[k].wrapping_mul(61).wrapping_add(32)) >> 6);
            a[k] = v;
            c[k] = (30i32
                .wrapping_mul(c[k].wrapping_add(b[k]).wrapping_add(d[k]))
                .wrapping_add(32))
                >> 6;
            d[k] = b[k];
            let sample = ((c[k] + 128) >> 8).clamp(-32768, 32767) as i16;
            buf[i * channels + k] = sample;

            if i % 6 == 0 {
                j = j.wrapping_add(1);
            }
        }
    }
}

/// Upstream C: `tests/test_opus_projection.c:test_encode_decode`.
#[test]
fn projection_upstream_encode_decode_pipeline() {
    let _guard = test_guard();

    let channels = 18u8;
    let mut enc = projection::Encoder::new(
        SampleRate::Hz48000,
        channels,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder create");

    let coded_channels = enc.layout().streams() + enc.layout().coupled_streams();
    let bitrate_bps = (64 * 18) * 1000 * coded_channels as i32;
    enc.set_bitrate(Bitrate::try_from(bitrate_bps).unwrap());

    let matrix = enc.demixing_matrix();
    assert!(
        !matrix.as_bytes().is_empty(),
        "demixing matrix size must be positive"
    );

    let mut dec = projection::Decoder::new(SampleRate::Hz48000, enc.layout(), &matrix)
        .expect("projection decoder create");

    let mut rng = TestRng::new(0);
    let mut buffer_in = vec![0i16; BUFFER_SIZE * channels as usize];
    projection_generate_music(&mut buffer_in, BUFFER_SIZE, channels as usize, &mut rng);

    let mut packet = vec![0u8; MAX_DATA_BYTES];
    let len = enc
        .encode(&buffer_in, &mut packet)
        .expect("opus_projection_encode failed");
    assert!(
        len > 0 && len <= MAX_DATA_BYTES,
        "opus_projection_encode returned {len}"
    );

    let mut buffer_out = vec![0i16; MAX_FRAME_SAMPLES * channels as usize];
    let out_samples = dec
        .decode(Input::Packet(&packet[..len]), &mut buffer_out)
        .unwrap();
    assert_eq!(out_samples, BUFFER_SIZE);
}

/// Upstream C: `tests/test_opus_projection.c:test_source_azimuth` and `test_source_elevation`.
const TEST_SOURCE_DIRECTIONS: [[(f64, f64); 4]; 2] = [
    [(0.35, 0.20), (2.20, -0.55), (-1.40, 0.95), (-2.85, -0.15)],
    [(1.10, -0.80), (-0.62, 0.40), (2.90, 0.10), (0.05, 1.30)],
];

/// Upstream C: `tests/test_opus_projection.c:sh_acn_sn3d`.
fn sh_acn_sn3d(order: i32, azimuth: f64, elevation: f64) -> Vec<f64> {
    let (ct, st) = elevation.sin_cos();
    let mut y = vec![0.0; ((order + 1) * (order + 1)) as usize];
    for m in 0..=order {
        let (sin_maz, cos_maz) = (f64::from(m) * azimuth).sin_cos();
        let pmm: f64 = (1..=m).map(|k| f64::from(2 * k - 1) * st).product();
        let mut p_prev1 = 0.0;
        let mut p_prev2 = 0.0;
        for n in m..=order {
            let p = if n == m {
                pmm
            } else if n == m + 1 {
                ct * f64::from(2 * m + 1) * pmm
            } else {
                (f64::from(2 * n - 1) * ct * p_prev1 - f64::from(n + m - 1) * p_prev2)
                    / f64::from(n - m)
            };
            let mut norm = if m == 0 { 1.0 } else { SQRT_2 };
            for k in n - m + 1..=n + m {
                norm /= f64::from(k).sqrt();
            }
            y[(n * n + n + m) as usize] = norm * p * cos_maz;
            if m > 0 {
                y[(n * n + n - m) as usize] = norm * p * sin_maz;
            }
            p_prev2 = p_prev1;
            p_prev1 = p;
        }
    }
    y
}

/// Upstream C: `tests/test_opus_projection.c:generate_tone`.
fn generate_tone(frame_size: usize, f0: f64, amplitude: f64) -> Vec<f64> {
    let partials: Vec<_> = (1..)
        .map(|partial| f0 * f64::from(partial))
        .zip([1.0, 0.5, 0.33, 0.2])
        .take_while(|(hz, _)| *hz <= 18000.0)
        .collect();
    let norm: f64 = partials.iter().map(|(_, gain)| gain).sum();
    (0..frame_size)
        .map(|i| {
            partials
                .iter()
                .map(|(hz, gain)| {
                    amplitude * 32767.0 * gain / norm * (TAU * hz / 48000.0 * i as f64).sin()
                })
                .sum()
        })
        .collect()
}

/// Upstream C: `tests/test_opus_projection.c:generate_ambisonic`.
fn generate_ambisonic(
    frame_size: usize,
    channels: usize,
    order: i32,
    directions: &[(f64, f64)],
) -> Vec<i16> {
    let mut acc = vec![0.0; frame_size * channels];
    for (s, &(azimuth, elevation)) in directions.iter().enumerate() {
        let src = generate_tone(
            frame_size,
            220.0 * 2f64.powf(0.5 * s as f64),
            0.25 / directions.len() as f64,
        );
        let y = sh_acn_sn3d(order, azimuth, elevation);
        for (frame, sample) in acc.chunks_exact_mut(channels).zip(src) {
            for (out, gain) in frame.iter_mut().zip(&y) {
                *out += gain * sample;
            }
            if let Some(out) = frame.get_mut(y.len() + s) {
                *out += sample;
            }
        }
    }
    acc.into_iter().map(|v| (v + 0.5).floor() as i16).collect()
}

/// Upstream C: `tests/test_opus_projection.c:compute_snr`.
fn compute_snr(reference: &[i16], test: &[i16], gain: f64) -> f64 {
    let mut signal = 0.0;
    let mut noise = 0.0;
    for (&r, &t) in reference.iter().zip(test) {
        let r = f64::from(r);
        signal += r * r;
        noise += (gain * f64::from(t) - r).powi(2);
    }
    assert!(signal > 0.0);
    10.0 * (signal / noise).log10()
}

/// Upstream C: `tests/test_opus_projection.c:generate_ambisonic_diffuse`.
fn generate_ambisonic_diffuse(frame_size: usize, channels: usize) -> Vec<i16> {
    let tones: Vec<_> = (0..channels)
        .map(|c| generate_tone(frame_size, 150.0 + 31.0 * c as f64, 1.0 / 16.0))
        .collect();
    (0..frame_size)
        .flat_map(|i| tones.iter().map(move |tone| (tone[i] + 0.5).floor() as i16))
        .collect()
}

/// Upstream C: `tests/test_opus_projection.c:test_matrix_roundtrip`.
#[test]
fn projection_upstream_matrix_roundtrip() {
    let _guard = test_guard();

    for order in 1..=MAX_AMBISONIC_ORDER {
        let channels = ((order + 1) * (order + 1) + 2) as u8;
        let enc = projection::Encoder::new(
            SampleRate::Hz48000,
            channels,
            MappingFamily::AmbisonicsProjection,
            Application::Audio,
        )
        .expect("projection encoder create");
        let matrix = enc.demixing_matrix();
        assert_eq!(matrix.gain(), 0);

        let channels = usize::from(channels);
        let demixing_matrix =
            MappingMatrix::from_bytes_le(channels, channels, 0, matrix.as_bytes()).unwrap();
        let mixing_matrix = demixing_matrix.transpose();
        let input = generate_ambisonic_diffuse(BUFFER_SIZE, channels);
        let mut sectors = vec![0f32; BUFFER_SIZE * channels];
        let mut output = vec![0i16; BUFFER_SIZE * channels];
        for i in 0..channels {
            let sector = &mut sectors[i..];
            mixing_matrix
                .multiply_channel_in_short(&input, channels, sector, i, channels, BUFFER_SIZE)
                .expect("multiply_channel_in_short");
        }
        for i in 0..channels {
            let sector = &sectors[i..];
            demixing_matrix
                .multiply_channel_out_short(sector, i, channels, &mut output, channels, BUFFER_SIZE)
                .expect("multiply_channel_out_short");
        }
        let snr = compute_snr(&input, &output, 1.0);
        assert!(
            snr >= MATRIX_ROUNDTRIP_MIN_SNR_DB,
            "order {order}: matrix round trip is only {snr:.2} dB"
        );
    }
}

/// Upstream C: `tests/test_opus_projection.c:ambisonic_codec_snr`.
fn ambisonic_codec_snr(order: i32, nondiegetic: u8, directions: &[(f64, f64)]) -> f64 {
    let channels = ((order + 1) * (order + 1)) as u8 + nondiegetic;
    let total_samples = NB_TEST_FRAMES * BUFFER_SIZE;
    let mut enc = projection::Encoder::new(
        SampleRate::Hz48000,
        channels,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder create");
    enc.set_bitrate(Bitrate::try_from(64000 * i32::from(channels)).unwrap());
    let matrix = enc.demixing_matrix();
    let mut dec = projection::Decoder::new(SampleRate::Hz48000, enc.layout(), &matrix)
        .expect("projection decoder create");

    let channels = usize::from(channels);
    let input = generate_ambisonic(total_samples, channels, order, directions);
    let mut output = vec![0i16; total_samples * channels];
    let mut packet = vec![0u8; channels * 1500 + 1024];
    let frame = BUFFER_SIZE * channels;
    for (input, output) in input
        .chunks_exact(frame)
        .zip(output.chunks_exact_mut(frame))
    {
        let len = enc.encode(input, &mut packet).unwrap();
        let out_samples = dec.decode(Input::Packet(&packet[..len]), output).unwrap();
        assert_eq!(out_samples, BUFFER_SIZE);
    }

    let gain = 10f64.powf(f64::from(matrix.gain()) / (256.0 * 20.0));
    compute_snr(
        &input[frame..],
        &output[frame + enc.lookahead() * channels..],
        gain,
    )
}

/// Upstream C: `tests/test_opus_projection.c:test_ambisonic_encode_decode`.
#[test]
fn projection_upstream_ambisonic_encode_decode() {
    let _guard = test_guard();

    for order in 1..=MAX_AMBISONIC_ORDER {
        for nondiegetic in [2, 0] {
            let snr: f64 = TEST_SOURCE_DIRECTIONS
                .iter()
                .map(|directions| ambisonic_codec_snr(order, nondiegetic, directions))
                .sum();
            let mean = snr / TEST_SOURCE_DIRECTIONS.len() as f64;
            assert!(
                mean >= CODEC_ROUNDTRIP_MIN_SNR_DB,
                "order {order}: codec round trip is only {mean:.2} dB"
            );
        }
    }
}
