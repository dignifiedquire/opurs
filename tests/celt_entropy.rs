/// Tests for CELT entropy coder matching upstream `celt/tests/test_unit_entropy.c`.
///
/// The upstream test is a single main() with multiple phases. We split it into
/// focused #[test] functions while preserving the exact test logic.
///
/// Upstream C: celt/tests/test_unit_entropy.c
mod test_common;

use std::f64::consts::LOG2_E;

use opurs::internals::RangeCoder;
use rand_core::Rng;
use test_common::TestRng;

const DATA_SIZE: usize = 10_000_000;
const DATA_SIZE2: usize = 10_000;
const M_LOG2E: f64 = LOG2_E;

/// C RAND_MAX is typically 2^31-1. The upstream test uses rand() which returns
/// values in [0, RAND_MAX]. Our TestRng returns u32, so we mask to i31 range
/// to match the C arithmetic and avoid overflow.
const RAND_MAX: u32 = 0x7FFF_FFFF;

fn crand(rng: &mut TestRng) -> u32 {
    rng.next_u32() & RAND_MAX
}

/// Phase 1: Raw bit encoding/decoding.
///
/// Encodes all values for frequency tables 2..1023 via `encode_uint`, then
/// raw bits for 1..15 bit widths. Decodes and verifies roundtrip.
#[test]
fn test_entropy_raw_encoding_decoding() {
    let mut buf = vec![0u8; DATA_SIZE];
    let mut _entropy: f64 = 0.0;

    // Encode: frequency tables
    let mut enc = RangeCoder::new_encoder(&mut buf);
    for ft in 2..1024 {
        for i in 0..ft {
            _entropy += f64::from(ft).ln() * M_LOG2E;
            enc.encode_uint(i, ft);
        }
    }

    // Encode: raw bits
    for ftb in 1u32..16 {
        for i in 0..(1u32 << ftb) {
            _entropy += f64::from(ftb);
            let nbits = enc.tell();
            enc.encode_bits(i, ftb);
            let nbits2 = enc.tell();
            assert_eq!(
                nbits2 - nbits,
                ftb as i32,
                "Used {} bits to encode {} bits directly",
                nbits2 - nbits,
                ftb
            );
        }
    }

    let nbits_enc = enc.tell_frac();
    enc.finish();

    // Decode: frequency tables
    let mut dec = RangeCoder::new_decoder(&buf);
    for ft in 2u32..1024 {
        for i in 0..ft {
            let sym = dec.decode_uint(ft);
            assert_eq!(sym, i, "Decoded {sym} instead of {i} with ft of {ft}");
        }
    }

    // Decode: raw bits
    for ftb in 1u32..16 {
        for i in 0..(1u32 << ftb) {
            let sym = dec.decode_bits(ftb);
            assert_eq!(sym, i, "Decoded {sym} instead of {i} with ftb of {ftb}");
        }
    }

    let nbits_dec = dec.tell_frac();
    assert_eq!(
        nbits_enc,
        nbits_dec,
        "Reported bits used: enc={:.2}, dec={:.2}",
        f64::from(nbits_enc) / 8.0,
        f64::from(nbits_dec) / 8.0
    );
}

/// Phase 2: Encoder overflow handling.
///
/// Tests that when a small buffer overflows, range coder data takes priority
/// over raw bits.
#[test]
fn test_entropy_encoder_overflow() {
    let mut buf = vec![0u8; 2];

    // Start with a 16-bit (2-byte) buffer
    let mut enc = RangeCoder::new_encoder(&mut buf);
    // Write 7 raw bits
    enc.encode_bits(0x55, 7);
    // Write ~12.3 bits of range coder data
    enc.encode_uint(1, 2);
    enc.encode_uint(1, 3);
    enc.encode_uint(1, 4);
    enc.encode_uint(1, 5);
    enc.encode_uint(2, 6);
    enc.encode_uint(6, 7);
    enc.finish();

    // The encoder should have errored (buffer overflow)
    assert!(enc.error(), "Encoder should have set error on overflow");

    let mut dec = RangeCoder::new_decoder(&buf);
    // The raw bits should have been overwritten by range coder data
    assert_eq!(
        dec.decode_bits(7),
        0x05,
        "Raw bits were not correctly overwritten"
    );
    // All range coder data should have been encoded correctly
    assert_eq!(dec.decode_uint(2), 1);
    assert_eq!(dec.decode_uint(3), 1);
    assert_eq!(dec.decode_uint(4), 1);
    assert_eq!(dec.decode_uint(5), 1);
    assert_eq!(dec.decode_uint(6), 2);
    assert_eq!(dec.decode_uint(7), 6);
}

/// Phase 3: Random stream encoding/decoding (409,600 iterations).
///
/// Uses a seeded RNG to generate random frequency tables and data,
/// encodes then decodes, verifying roundtrip and `tell_frac` consistency.
#[test]
fn test_entropy_random_streams() {
    let seed = test_common::get_test_seed();
    let mut rng = TestRng::new(seed);

    let mut buf = vec![0u8; DATA_SIZE2];

    for i in 0..409_600u32 {
        let ft = crand(&mut rng) / ((RAND_MAX >> (crand(&mut rng) % 11)) + 1) + 10;
        let sz = (crand(&mut rng) / ((RAND_MAX >> (crand(&mut rng) % 9)) + 1)) as usize;

        let mut data = vec![0u32; sz];
        let mut tell = vec![0; sz + 1];

        let mut enc = RangeCoder::new_encoder(&mut buf);
        let zeros = crand(&mut rng).is_multiple_of(13);
        tell[0] = enc.tell_frac();

        for j in 0..sz {
            if zeros {
                data[j] = 0;
            } else {
                data[j] = crand(&mut rng) % ft;
            }
            enc.encode_uint(data[j], ft);
            tell[j + 1] = enc.tell_frac();
        }

        if crand(&mut rng).is_multiple_of(2) {
            while enc.tell() % 8 != 0 {
                enc.encode_uint(crand(&mut rng) % 2, 2);
            }
        }

        let tell_bits = enc.tell() as usize;
        enc.finish();

        assert_eq!(
            enc.tell() as usize,
            tell_bits,
            "tell() changed after finish(): {} instead of {} (seed: {seed}, iter: {i})",
            enc.tell(),
            tell_bits,
        );

        let range_bytes = enc.range_bytes();
        assert!(
            tell_bits.div_ceil(8) >= range_bytes,
            "tell() lied, there's {range_bytes} bytes instead of {} (seed: {seed}, iter: {i})",
            tell_bits.div_ceil(8),
        );

        let mut dec = RangeCoder::new_decoder(&buf);
        assert_eq!(
            dec.tell_frac(),
            tell[0],
            "Tell mismatch at symbol 0: {} instead of {} (seed: {seed}, iter: {i})",
            dec.tell_frac(),
            tell[0],
        );

        for j in 0..sz {
            let sym = dec.decode_uint(ft);
            assert_eq!(
                sym, data[j],
                "Decoded {sym} instead of {} with ft={ft} at pos {j}/{sz} (seed: {seed}, iter: {i})",
                data[j],
            );
            assert_eq!(
                dec.tell_frac(),
                tell[j + 1],
                "Tell mismatch at symbol {}: {} instead of {} (seed: {seed}, iter: {i})",
                j + 1,
                dec.tell_frac(),
                tell[j + 1],
            );
        }
    }
}

/// Phase 4: Cross-method compatibility (409,600 iterations).
///
/// Tests that encoding with one method (`encode`, `encode_bin`,
/// `encode_bit_logp`, `encode_icdf`) can be decoded by a different method.
#[test]
fn test_entropy_cross_method_compatibility() {
    let seed = test_common::get_test_seed();
    let mut rng = TestRng::new(seed);

    let mut buf = vec![0u8; DATA_SIZE2];

    for i in 0..409_600u32 {
        let sz = (crand(&mut rng) / ((RAND_MAX >> (crand(&mut rng) % 9)) + 1)) as usize;

        let mut logp1 = vec![0u32; sz];
        let mut data = vec![0u32; sz];
        let mut tell = vec![0; sz + 1];
        let mut enc_method = vec![0u32; sz];

        let mut enc = RangeCoder::new_encoder(&mut buf);
        tell[0] = enc.tell_frac();

        for j in 0..sz {
            data[j] = crand(&mut rng) / ((RAND_MAX >> 1) + 1);
            logp1[j] = (crand(&mut rng) % 15) + 1;
            enc_method[j] = crand(&mut rng) / ((RAND_MAX >> 2) + 1);

            let p = 1u32 << logp1[j];
            let fl = if data[j] != 0 { p - 1 } else { 0 };
            let fh = p - if data[j] != 0 { 0 } else { 1 };

            match enc_method[j] {
                0 => enc.encode(fl, fh, p),
                1 => enc.encode_bin(fl, fh, logp1[j]),
                2 => enc.encode_bit_logp(data[j] != 0, logp1[j]),
                3 => {
                    let icdf: [u8; 2] = [1, 0];
                    enc.encode_icdf(data[j] as i32, &icdf, logp1[j]);
                }
                _ => unreachable!(),
            }
            tell[j + 1] = enc.tell_frac();
        }

        enc.finish();

        let range_bytes = enc.range_bytes();
        let tell_bits = enc.tell() as usize;
        assert!(
            tell_bits.div_ceil(8) >= range_bytes,
            "tell() lied, there's {range_bytes} bytes instead of {} (seed: {seed}, iter: {i})",
            tell_bits.div_ceil(8),
        );

        let mut dec = RangeCoder::new_decoder(&buf);
        assert_eq!(
            dec.tell_frac(),
            tell[0],
            "Tell mismatch at symbol 0 (seed: {seed}, iter: {i})"
        );

        for j in 0..sz {
            let dec_method = crand(&mut rng) / ((RAND_MAX >> 2) + 1);
            let p = 1u32 << logp1[j];

            let sym = match dec_method {
                0 => {
                    let fs = dec.decode(p);
                    let s = u32::from(fs >= p - 1);
                    dec.update_decoder(
                        if s != 0 { p - 1 } else { 0 },
                        p - if s != 0 { 0 } else { 1 },
                        p,
                    );
                    s
                }
                1 => {
                    let fs = dec.decode_bin(logp1[j]);
                    let s = u32::from(fs >= p - 1);
                    dec.update_decoder(
                        if s != 0 { p - 1 } else { 0 },
                        p - if s != 0 { 0 } else { 1 },
                        p,
                    );
                    s
                }
                2 => u32::from(dec.decode_bit_logp(logp1[j])),
                3 => {
                    let icdf: [u8; 2] = [1, 0];
                    dec.decode_icdf(&icdf, logp1[j]) as u32
                }
                _ => unreachable!(),
            };

            assert_eq!(
                sym, data[j],
                "Decoded {sym} instead of {} with logp1={} at pos {j}/{sz} (seed: {seed}, iter: {i}, enc_method={}, dec_method={dec_method})",
                data[j], logp1[j], enc_method[j],
            );
            assert_eq!(
                dec.tell_frac(),
                tell[j + 1],
                "Tell mismatch at symbol {} (seed: {seed}, iter: {i})",
                j + 1,
            );
        }
    }
}

/// Phase 5: `patch_initial_bits` tests.
///
/// Tests patching the initial bits of an encoded stream.
#[test]
fn test_entropy_patch_initial_bits() {
    let mut buf = vec![0u8; DATA_SIZE2];

    // Test 1: patch 2 bits to value 3
    {
        let mut enc = RangeCoder::new_encoder(&mut buf);
        enc.encode_bit_logp(false, 1);
        enc.encode_bit_logp(false, 1);
        enc.encode_bit_logp(false, 1);
        enc.encode_bit_logp(false, 1);
        enc.encode_bit_logp(false, 2);
        enc.patch_initial_bits(3, 2);
        assert!(!enc.error(), "patch_initial_bits failed");

        // Patching 5 bits should fail (not enough data)
        enc.patch_initial_bits(0, 5);
        assert!(
            enc.error(),
            "patch_initial_bits didn't fail when it should have"
        );

        enc.finish();
        assert_eq!(
            enc.range_bytes(),
            1,
            "Expected 1 byte after patch_initial_bits"
        );
        assert_eq!(buf[0], 192, "Got {} when expecting 192", buf[0]);
    }

    // Test 2: another patch scenario
    {
        let mut enc = RangeCoder::new_encoder(&mut buf);
        enc.encode_bit_logp(false, 1);
        enc.encode_bit_logp(false, 1);
        enc.encode_bit_logp(true, 6);
        enc.encode_bit_logp(false, 2);
        enc.patch_initial_bits(0, 2);
        assert!(!enc.error(), "patch_initial_bits failed (test 2)");

        enc.finish();
        assert_eq!(
            enc.range_bytes(),
            2,
            "Expected 2 bytes after patch_initial_bits"
        );
        assert_eq!(buf[0], 63, "Got {} when expecting 63", buf[0]);
    }
}

/// Phase 5 continued: Raw bits overflow detection.
///
/// Tests that writing too many raw bits is detected as an error.
#[test]
fn test_entropy_raw_bits_overflow() {
    let mut buf = vec![0u8; 2];

    // Test 1: 48 raw bits + 1 range bit should overflow 2 bytes
    {
        let mut enc = RangeCoder::new_encoder(&mut buf);
        enc.encode_bit_logp(false, 2);
        for _ in 0..48 {
            enc.encode_bits(0, 1);
        }
        enc.finish();
        assert!(
            enc.error(),
            "Raw bits overfill didn't fail when it should have"
        );
    }

    // Test 2: 17 raw bits should overflow 2 bytes
    {
        let mut enc = RangeCoder::new_encoder(&mut buf);
        for _ in 0..17 {
            enc.encode_bits(0, 1);
        }
        enc.finish();
        assert!(
            enc.error(),
            "17 raw bits encoded in two bytes without error"
        );
    }
}

#[test]
fn encoding_with_a_decoder_sets_the_error() {
    let encode: [fn(&mut RangeCoder<'_>); 4] = [
        |dec| (0..8).for_each(|_| dec.encode_bit_logp(true, 8)),
        |dec| (0..8).for_each(|_| dec.encode_bits(1, 8)),
        |dec| dec.patch_initial_bits(1, 1),
        |dec| dec.finish(),
    ];
    for (i, encode) in encode.iter().enumerate() {
        let mut dec = RangeCoder::new_decoder(&[0x55; 16]);
        assert!(!dec.error());
        encode(&mut dec);
        assert!(dec.error(), "case {i}");
    }
}

#[test]
fn decoding_past_the_end_reads_zeros() {
    let data = [0xa5, 0x3c, 0x71];
    let mut padded = [0; 64];
    padded[..data.len()].copy_from_slice(&data);

    let mut dec = RangeCoder::new_decoder(&data);
    let mut dec_padded = RangeCoder::new_decoder(&padded);
    for _ in 0..40 {
        assert_eq!(dec.decode_uint(200), dec_padded.decode_uint(200));
    }
    assert_eq!(dec.rng(), dec_padded.rng());

    let mut dec = RangeCoder::new_decoder(&data);
    let raw = [0; 6].map(|_| dec.decode_bits(8));
    assert_eq!(raw, [0x71, 0x3c, 0xa5, 0, 0, 0]);
}
