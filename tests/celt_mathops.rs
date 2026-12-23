use std::{
    f32::consts::FRAC_2_PI,
    f64::consts::{LOG2_E, PI},
};

/// Tests for CELT math operations matching upstream `celt/tests/test_unit_mathops.c`.
///
/// This is the floating-point (non-FIXED_POINT) variant. The upstream C test
/// conditionally compiles different test bodies; we test the float path since
/// this Rust port uses f32 throughout.
///
/// Upstream C: celt/tests/test_unit_mathops.c
use opurs::internals::{
    bitexact_cos, bitexact_log2tan, celt_atan2p_norm, celt_cos_norm2, celt_exp2, celt_float2int16,
    celt_log2, celt_sqrt, float2int16, opus_select_arch,
};

///
/// Validates the bitexact_cos() lookup/interpolation table by computing a
/// running checksum and tracking min/max deltas between consecutive outputs.
/// Upstream C: testbitexactcos()
#[test]
fn test_bitexact_cos() {
    let mut chk: i32 = 0;
    let mut max_d: i32 = 0;
    let mut min_d: i32 = 32767;
    let mut last: i32 = 32767;

    for i in 64..=16320 {
        let q = i32::from(bitexact_cos(i as i16));
        chk ^= q * i;
        let d = last - q;
        if d > max_d {
            max_d = d;
        }
        if d < min_d {
            min_d = d;
        }
        last = q;
    }

    assert_eq!(chk, 89408644, "bitexact_cos checksum mismatch: got {chk}");
    assert_eq!(max_d, 5, "bitexact_cos max delta: got {max_d}");
    assert_eq!(min_d, 0, "bitexact_cos min delta: got {min_d}");
    assert_eq!(
        i32::from(bitexact_cos(64)),
        32767,
        "bitexact_cos(64) failed"
    );
    assert_eq!(
        i32::from(bitexact_cos(16320)),
        200,
        "bitexact_cos(16320) failed"
    );
    assert_eq!(
        i32::from(bitexact_cos(8192)),
        23171,
        "bitexact_cos(8192) failed"
    );
}

///
/// Validates bitexact_log2tan() using cos/sin pairs and checks symmetry,
/// running checksum, and min/max deltas.
/// Upstream C: testbitexactlog2tan()
#[test]
fn test_bitexact_log2tan() {
    let mut chk: i32 = 0;
    let mut max_d: i32 = 0;
    let mut min_d: i32 = 15059;
    let mut last: i32 = 15059;
    let mut fail = false;

    for i in 64..8193 {
        let mid = i32::from(bitexact_cos(i as i16));
        let side = i32::from(bitexact_cos((16384 - i) as i16));
        let q = bitexact_log2tan(mid, side);
        chk ^= q * i;
        let d = last - q;

        // Symmetry: log2tan(mid, side) == -log2tan(side, mid)
        if q != -bitexact_log2tan(side, mid) {
            fail = true;
        }

        if d > max_d {
            max_d = d;
        }
        if d < min_d {
            min_d = d;
        }
        last = q;
    }

    assert!(!fail, "bitexact_log2tan symmetry check failed");
    assert_eq!(
        chk, 15821257,
        "bitexact_log2tan checksum mismatch: got {chk}"
    );
    assert_eq!(max_d, 61, "bitexact_log2tan max delta: got {max_d}");
    assert_eq!(min_d, -2, "bitexact_log2tan min delta: got {min_d}");
    assert_eq!(
        bitexact_log2tan(32767, 200),
        15059,
        "bitexact_log2tan(32767, 200) failed"
    );
    assert_eq!(
        bitexact_log2tan(30274, 12540),
        2611,
        "bitexact_log2tan(30274, 12540) failed"
    );
    assert_eq!(
        bitexact_log2tan(23171, 23171),
        0,
        "bitexact_log2tan(23171, 23171) failed"
    );
}

///
/// Tests celt_sqrt() accuracy over a wide range with adaptive step sizes.
/// Allows up to 0.05% relative error or 2 unit absolute error.
/// Upstream C: testsqrt() (float path)
#[test]
fn test_celt_sqrt() {
    let mut i: i64 = 1;
    while i <= 1_000_000_000 {
        let val = celt_sqrt(i as f32);
        let expected = (i as f64).sqrt();
        let ratio = f64::from(val) / expected;
        assert!(
            (ratio - 1.0).abs() <= 0.0005 || (f64::from(val) - expected).abs() <= 2.0,
            "celt_sqrt({i}) = {val}, expected ~{expected:.4}, ratio = {ratio:.6}"
        );
        i += i >> 10;
        i = i.max(i + 1); // ensure progress even for small i
    }
}

///
/// Tests celt_log2() against reference log2 over a wide positive range.
/// Upstream C: testlog2() (float path)
#[test]
fn test_celt_log2() {
    let mut x: f32 = 0.001;
    while x < 1_677_700.0 {
        let expected = LOG2_E * f64::from(x).ln();
        let actual = celt_log2(x);
        let error = (expected - f64::from(actual)).abs() as f32;
        assert!(
            error <= 2.2e-6,
            "celt_log2({x}) = {actual}, expected {expected}, error = {error}"
        );
        x += x / 8.0;
    }
}

///
/// Tests celt_exp2() by verifying log2(exp2(x)) ≈ x.
/// Upstream C: testexp2() (float path)
#[test]
fn test_celt_exp2() {
    let mut x: f32 = -11.0;
    while x < 24.0 {
        let result = celt_exp2(x);
        let error = (f64::from(x) - LOG2_E * f64::from(result).ln()).abs() as f32;
        assert!(
            error <= 2.3e-7,
            "celt_exp2({x}) = {result}, roundtrip error = {error}"
        );
        x += 0.0007;
    }
}

///
/// Tests roundtrip: celt_log2(celt_exp2(x)) ≈ x.
/// Upstream C: testexp2log2() (float path)
#[test]
fn test_celt_exp2_log2_roundtrip() {
    let mut x: f32 = -11.0;
    while x < 24.0 {
        let error = (x - celt_log2(celt_exp2(x))).abs();
        assert!(
            error <= 2.0e-6,
            "exp2/log2 roundtrip failed: x={x}, error={error}"
        );
        x += 0.0007;
    }
}

/// Upstream C: test_cos()
#[test]
fn celt_cos_norm2_approximates_cos_of_half_pi_x() {
    let mut x: f32 = -4.0;
    while x < 4.0 {
        let actual = celt_cos_norm2(x);
        let error = ((0.5 * PI * f64::from(x)).cos() as f32 - actual).abs();
        assert!(
            error <= 6.0e-7,
            "celt_cos_norm2({x}) = {actual}, error = {error}"
        );
        x += 0.0007;
    }
}

/// Upstream C: test_atan2()
#[test]
fn celt_atan2p_norm_approximates_two_over_pi_atan2() {
    let mut x: f32 = 0.0;
    while x < 1.0 {
        let mut y: f32 = 0.0;
        while y < 1.0 {
            if x != 0.0 || y != 0.0 {
                let actual = celt_atan2p_norm(y, x);
                let error = (FRAC_2_PI * f64::from(y).atan2(f64::from(x)) as f32 - actual).abs();
                assert!(
                    error <= 1.5e-7,
                    "celt_atan2p_norm({y}, {x}) = {actual}, error = {error}"
                );
            }
            y += 0.007;
        }
        x += 0.007;
    }
}

/// Upstream C: testcelt_float2int16()
#[test]
fn celt_float2int16_converts_like_float2int16_and_writes_only_cnt_samples() {
    const MAX_BUFFER_SIZE: usize = 2080;
    const PATTERN: [f32; 15] = [
        77777.0, 33000.0, 32768.0, 32767.4, 32766.6, 0.501, 0.499, 0.0, -0.499, -0.501, -32767.6,
        -32768.4, -32769.0, -33000.0, -77777.0,
    ];
    let scale = 1.0f32 / 32768.0;

    for buffer_size in [1, 32, 127, 1031] {
        let mut input = Vec::with_capacity(buffer_size);
        while input.len() + 15 < buffer_size && input.len() < buffer_size / 2 {
            input.extend(PATTERN.map(|value| value * scale));
        }
        while input.len() < buffer_size {
            let i = input.len();
            let mut value = (i * 7) as f32 + 0.5;
            value = (f64::from(value) + if i & 1 != 0 { 0.1 } else { -0.1 }) as f32;
            value *= if i & 2 != 0 { 1.0 } else { -1.0 };
            input.push(value * scale);
        }

        let mut output = [42i16; MAX_BUFFER_SIZE];
        celt_float2int16(&input, &mut output, input.len(), opus_select_arch());

        for (i, (&x, &converted)) in input.iter().zip(&output).enumerate() {
            assert_eq!(
                converted,
                float2int16(x),
                "sample {i} of {buffer_size} converted {x}"
            );
        }
        assert!(
            output[input.len()..].iter().all(|&sample| sample == 42),
            "celt_float2int16 wrote past {buffer_size} samples"
        );
    }
}
