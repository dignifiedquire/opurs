//! Integration tests for the Opus decoder.
//!
//!
//! Split from the original monolithic `test_decoder_code0()` and `test_soft_clip()`.
//! The fuzz sections that depend on chained RNG state remain in a single test
//! to preserve the exact random sequence from the upstream C test.
// Upstream C: tests/test_opus_decode.c

mod test_common;

use std::{collections::HashSet, env};

use opurs::{
    Application, Bitrate, Channels, Decoder, Encoder, Error, InbandFec, Input, PacketLoss,
    SampleRate, Signal,
    multistream::{self, Layout, MappingFamily},
    packet::{Packet, SoftClip},
    projection,
};
use rand_core::Rng;
use test_common::{TestRng, debruijn2, error_code, opus_decode};

/// Convert a Result<usize, Error> to i32, matching the C API convention.
fn res_to_i32(r: Result<usize, Error>) -> i32 {
    match r {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    }
}

/// Returns the samples per channel `decoder` produces for the valid `packet`.
fn decoded_samples(decoder: &Decoder, packet: &[u8]) -> i32 {
    let packet = Packet::parse(packet).unwrap();
    packet.samples(decoder.sample_rate()) as i32
}

/// Sample rates used by the decoder tests (matching upstream fsv[]).
const SAMPLE_RATES: [i32; 5] = [48000, 24000, 16000, 12000, 8000];

/// Number of decoders: 5 sample rates × 2 channel configs.
const NUM_DECODERS: usize = 10;

/// Sentinel value for guard band checking.
const GUARD_VALUE: i16 = 32749;

/// Guard band size in samples per channel.
const GUARD_SAMPLES: usize = 8;

/// Maximum output frame in samples.
const MAX_FRAME: i32 = 5760;

/// The fixed seed used by the upstream test (passed as argv[1]).
const TEST_SEED: u32 = 42;

// ---------------------------------------------------------------------------
// Helper: create all 10 decoders with clone-and-drop verification
// ---------------------------------------------------------------------------

/// Create 10 decoders (5 sample rates × {mono, stereo}), verifying each
/// can be cloned and the clone works after dropping the original.
///
/// Returns a Vec of decoders and a backup decoder (mono, for FEC/PLC tests).
fn create_test_decoders() -> (Vec<Decoder>, Decoder) {
    let mut decoders: Vec<Decoder> = Vec::with_capacity(NUM_DECODERS);

    for t in 0..NUM_DECODERS {
        let fs = SAMPLE_RATES[t >> 1];
        let c = (t as i32 & 1) + 1;
        let dec = Decoder::new(
            SampleRate::try_from(fs).unwrap(),
            Channels::try_from(c).unwrap(),
        )
        .unwrap_or_else(|err| panic!("Decoder::new({fs}, {c}) failed: err={err}"));

        // Clone decoder, use clone (original dropped at end of iteration)
        let copy = dec.clone();

        decoders.push(copy);
    }

    // Backup decoder (mono, for FEC/PLC tests)
    let decbak = Decoder::new(SampleRate::Hz48000, Channels::Mono).unwrap();

    (decoders, decbak)
}

// ---------------------------------------------------------------------------
// Test: decoder creation and copy
// ---------------------------------------------------------------------------

// Upstream C: tests/test_opus_decode.c:test_decoder_code0 (decoder creation section)
#[test]
fn test_decoder_creation_and_copy() {
    let (decoders, _) = create_test_decoders();
    assert_eq!(decoders.len(), NUM_DECODERS);
    // Decoders are valid if creation succeeded (asserts inside create_test_decoders)
}

// ---------------------------------------------------------------------------
// Test: initial PLC frames
// ---------------------------------------------------------------------------

// Upstream C: tests/test_opus_decode.c:test_decoder_code0 (initial PLC section, lines 106–163)
#[test]
fn test_decoder_initial_plc() {
    let (mut decoders, _) = create_test_decoders();
    let mut outbuf_storage = vec![GUARD_VALUE; (MAX_FRAME as usize + 2 * GUARD_SAMPLES) * 2];
    let outbuf = &mut outbuf_storage[GUARD_SAMPLES * 2..];
    let packet = vec![0u8; 1500];

    for t in 0..NUM_DECODERS {
        let factor = 48000 / SAMPLE_RATES[t >> 1];
        let dec = &mut decoders[t];

        for fec in 0..2 {
            // PLC with minimum frame size
            let out_samples = res_to_i32(opus_decode(dec, &[], outbuf, 120 / factor, fec));
            assert_eq!(
                out_samples,
                120 / factor,
                "dec[{t}] PLC fec={fec}: expected {}, got {out_samples}",
                120 / factor
            );

            let dur = dec.last_packet_duration() as i32;
            assert_eq!(dur, 120 / factor, "dec[{t}] duration mismatch after PLC");

            // Non-multiple-of-2.5ms should fail
            let out_samples = res_to_i32(opus_decode(dec, &[], outbuf, 120 / factor + 2, fec));
            assert_eq!(
                out_samples, -1,
                "dec[{t}] non-2.5ms-multiple should fail, got {out_samples}"
            );

            let dur = dec.last_packet_duration() as i32;
            assert_eq!(
                dur,
                120 / factor,
                "dec[{t}] duration should be unchanged after bad frame size"
            );

            // Empty packet slice
            let out_samples = res_to_i32(opus_decode(dec, &packet[..0], outbuf, 120 / factor, fec));
            assert_eq!(
                out_samples,
                120 / factor,
                "dec[{t}] empty packet PLC: expected {}, got {out_samples}",
                120 / factor
            );

            // Zero-length decode
            outbuf[0] = GUARD_VALUE;
            let out_samples = res_to_i32(opus_decode(dec, &packet[..0], outbuf, 0, fec));
            assert!(
                out_samples <= 0,
                "dec[{t}] zero-length decode should return <= 0, got {out_samples}"
            );

            // Null output with zero length
            let out_samples = res_to_i32(opus_decode(dec, &packet[..0], &mut [], 0, fec));
            assert!(
                out_samples <= 0,
                "dec[{t}] null output zero-length should return <= 0, got {out_samples}"
            );
            assert_eq!(
                outbuf[0], GUARD_VALUE,
                "dec[{t}] output buffer was modified when it shouldn't have been"
            );

            // `Input` carries FEC, so invalid integer FEC values are unrepresentable.

            dec.reset();
        }
    }
}

// ---------------------------------------------------------------------------
// Test: all 2-byte prefixes for all 64 modes
// ---------------------------------------------------------------------------

// Upstream C: tests/test_opus_decode.c:test_decoder_code0 (2-byte prefix section, lines 167–219)
#[test]
fn test_decoder_all_2byte_prefixes() {
    let (mut decoders, _) = create_test_decoders();
    let mut outbuf = vec![0i16; MAX_FRAME as usize * 2];
    let mut packet = vec![0u8; 1500];

    for i in 0..64 {
        let mut expected = [0i32; NUM_DECODERS];
        packet[0] = (i << 2) as u8;
        packet[1] = 255;
        packet[2] = 255;

        // Verify channel count from packet header
        let nb_channels = i32::from(Packet::parse(&packet[..1]).unwrap().channels());
        assert_eq!(
            nb_channels,
            (i & 1) + 1,
            "mode {i}: expected {} channels, got {nb_channels}",
            (i & 1) + 1
        );

        // Get expected sample counts
        for t in 0..NUM_DECODERS {
            expected[t] = decoded_samples(&decoders[t], &packet[..1]);
            assert!(
                expected[t] <= 2880,
                "dec[{t}] mode {i}: {} samples > 2880",
                expected[t]
            );
        }

        // Test all 256 second-byte values
        for j in 0..256u16 {
            packet[1] = j as u8;
            let mut dec_final_range2 = 0u32;

            for t in 0..NUM_DECODERS {
                let dec = &mut decoders[t];
                let out_samples =
                    res_to_i32(opus_decode(dec, &packet[..3], &mut outbuf, MAX_FRAME, 0));
                assert_eq!(
                    out_samples, expected[t],
                    "dec[{t}] mode {i} byte {j}: expected {}, got {out_samples}",
                    expected[t]
                );

                let dur = dec.last_packet_duration() as i32;
                assert_eq!(dur, out_samples, "dec[{t}] duration != out_samples");

                let dec_final_range1 = dec.final_range();

                if t == 0 {
                    dec_final_range2 = dec_final_range1;
                } else {
                    assert_eq!(
                        dec_final_range1, dec_final_range2,
                        "dec[{t}] final range mismatch vs dec[0] for mode {i} byte {j}"
                    );
                }
            }
        }

        // PLC recovery after decoding
        for t in 0..NUM_DECODERS {
            let factor = 48000 / SAMPLE_RATES[t >> 1];
            let dec = &mut decoders[t];

            // 6 PLC frames at the expected size
            for _ in 0..6 {
                let out_samples = res_to_i32(opus_decode(dec, &[], &mut outbuf, expected[t], 0));
                assert_eq!(
                    out_samples, expected[t],
                    "dec[{t}] PLC recovery: expected {}, got {out_samples}",
                    expected[t]
                );
                let dur = dec.last_packet_duration() as i32;
                assert_eq!(dur, out_samples);
            }

            // Reset to minimum frame size if needed
            if expected[t] != 120 / factor {
                let out_samples = res_to_i32(opus_decode(dec, &[], &mut outbuf, 120 / factor, 0));
                assert_eq!(out_samples, 120 / factor);
                let dur = dec.last_packet_duration() as i32;
                assert_eq!(dur, out_samples);
            }

            // Undersized buffer should fail
            let out_samples = res_to_i32(opus_decode(
                dec,
                &packet[..2],
                &mut outbuf,
                expected[t] - 1,
                0,
            ));
            assert!(
                out_samples <= 0,
                "dec[{t}] undersized buffer should fail, got {out_samples}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Test: decoder fuzzing with chained RNG state
// ---------------------------------------------------------------------------

///
/// This test preserves the exact RNG sequence from the upstream C test
/// (seed=42) because the checksum regression values depend on it.
/// Sections included:
/// - CELT 3-byte prefix checksums (65536 iterations)
/// - Long-packet 3-byte prefix checksums (65536 iterations)
/// - Random packets, all 64 modes
/// - De Bruijn mode pairs (4096)
/// - De Bruijn mode pairs ×10
/// - Pre-selected random packets
// Upstream C: tests/test_opus_decode.c:test_decoder_code0 (fuzz sections)
#[test]
fn test_decoder_fuzz() {
    if env::var("TEST_OPUS_NOFUZZ").is_ok() {
        eprintln!("Skipping decoder fuzz tests (TEST_OPUS_NOFUZZ is set)");
        return;
    }

    let (mut decoders, _) = create_test_decoders();
    let mut decbak;
    let mut rng = TestRng::from_iseed(TEST_SEED);

    // Consume one RNG value to match upstream: fast_rand() % 65535 in the header print
    let _ = rng.next_u32() % 65535;

    let mut outbuf_storage = vec![GUARD_VALUE; (MAX_FRAME as usize + 2 * GUARD_SAMPLES) * 2];
    let outbuf = &mut outbuf_storage[GUARD_SAMPLES * 2..];
    let mut packet = vec![0u8; 1500];
    let mut modes = [0u8; 4096];

    // --- CELT 3-byte prefix checksum test ---
    let cmodes: [i32; 4] = [16, 20, 24, 28];
    let cres: [u32; 4] = [116290185, 2172123586, 2172123586, 2172123586];

    let mode = rng.next_u32().wrapping_rem(4) as usize;
    packet[0] = (cmodes[mode] << 3) as u8;
    let mut dec_final_acc: u32 = 0;
    let t = rng.next_u32().wrapping_rem(10) as usize;

    for i in 0..65536u32 {
        let factor = 48000 / SAMPLE_RATES[t >> 1];
        packet[1] = (i >> 8) as u8;
        packet[2] = (i & 255) as u8;
        packet[3] = 255;
        let out_samples = res_to_i32(opus_decode(
            &mut decoders[t],
            &packet[..4],
            outbuf,
            MAX_FRAME,
            0,
        ));
        assert_eq!(
            out_samples,
            120 / factor,
            "CELT 3-byte prefix: dec[{t}] i={i}: expected {}, got {out_samples}",
            120 / factor
        );
        let dec_final_range = decoders[t].final_range();
        dec_final_acc = dec_final_acc.wrapping_add(dec_final_range);
    }
    assert_eq!(
        dec_final_acc, cres[mode],
        "CELT 3-byte prefix checksum: mode {} expected {}, got {dec_final_acc}",
        cmodes[mode], cres[mode]
    );

    // --- Long-packet 3-byte prefix checksum test ---
    let lmodes: [i32; 3] = [0, 4, 8];
    let lres: [u32; 3] = [3285687739, 1481572662, 694350475];

    let mode = rng.next_u32().wrapping_rem(3) as usize;
    packet[0] = (lmodes[mode] << 3) as u8;
    dec_final_acc = 0;
    let t = rng.next_u32().wrapping_rem(10) as usize;

    for i in 0..65536u32 {
        let factor = 48000 / SAMPLE_RATES[t >> 1];
        packet[1] = (i >> 8) as u8;
        packet[2] = (i & 255) as u8;
        packet[3] = 255;
        let out_samples = res_to_i32(opus_decode(
            &mut decoders[t],
            &packet[..4],
            outbuf,
            MAX_FRAME,
            0,
        ));
        assert_eq!(
            out_samples,
            480 / factor,
            "Long 3-byte prefix: dec[{t}] i={i}: expected {}, got {out_samples}",
            480 / factor
        );
        let dec_final_range = decoders[t].final_range();
        dec_final_acc = dec_final_acc.wrapping_add(dec_final_range);
    }
    assert_eq!(
        dec_final_acc, lres[mode],
        "Long 3-byte prefix checksum: mode {} expected {}, got {dec_final_acc}",
        lmodes[mode], lres[mode]
    );

    // --- Random packets, all 64 modes ---
    let skip = rng.next_u32().wrapping_rem(7) as i32;
    for i in 0..64 {
        let mut expected = [0i32; NUM_DECODERS];
        packet[0] = (i << 2) as u8;

        for t in 0..NUM_DECODERS {
            expected[t] = decoded_samples(&decoders[t], &packet[..1]);
        }

        let mut j = 2 + skip;
        while j < 1275 {
            for jj in 0..j {
                packet[(jj + 1) as usize] = (rng.next_u32() & 255) as u8;
            }
            let mut dec_final_range2 = 0u32;
            for t in 0..NUM_DECODERS {
                let out_samples = res_to_i32(opus_decode(
                    &mut decoders[t],
                    &packet[..(j + 1) as usize],
                    outbuf,
                    MAX_FRAME,
                    0,
                ));
                assert_eq!(
                    out_samples, expected[t],
                    "Random packets: dec[{t}] mode {i} len {j}: expected {}, got {out_samples}",
                    expected[t]
                );
                let dec_final_range1 = decoders[t].final_range();
                if t == 0 {
                    dec_final_range2 = dec_final_range1;
                } else {
                    assert_eq!(
                        dec_final_range1, dec_final_range2,
                        "Random packets: dec[{t}] final range mismatch vs dec[0]"
                    );
                }
            }
            j += 4;
        }
    }

    // --- De Bruijn mode pairs (4096) with FEC ---
    debruijn2(64, &mut modes);

    let plen = rng
        .next_u32()
        .wrapping_rem(18)
        .wrapping_add(3)
        .wrapping_mul(8)
        .wrapping_add(skip as u32)
        .wrapping_add(3) as i32;

    for i in 0..4096 {
        let mut expected = [0i32; NUM_DECODERS];
        packet[0] = (i32::from(modes[i]) * 4) as u8;

        for t in 0..NUM_DECODERS {
            expected[t] = decoded_samples(&decoders[t], &packet[..plen as usize]);
        }

        for j in 0..plen {
            packet[(j + 1) as usize] = ((rng.next_u32() | rng.next_u32()) & 255) as u8;
        }

        // FEC test with backup decoder
        decbak = decoders[0].clone();
        let out = res_to_i32(opus_decode(
            &mut decbak,
            &packet[..(plen + 1) as usize],
            outbuf,
            expected[0],
            1,
        ));
        assert_eq!(
            out, expected[0],
            "De Bruijn FEC decode: mode pair {i}: expected {}, got {out}",
            expected[0]
        );

        // PLC with FEC=1
        decbak = decoders[0].clone();
        let out = res_to_i32(opus_decode(&mut decbak, &[], outbuf, MAX_FRAME, 1));
        assert!(out >= 20, "De Bruijn PLC fec=1: got {out}");

        // PLC with FEC=0
        decbak = decoders[0].clone();
        let out = res_to_i32(opus_decode(&mut decbak, &[], outbuf, MAX_FRAME, 0));
        assert!(out >= 20, "De Bruijn PLC fec=0: got {out}");

        // Normal decode on all decoders
        for t in 0..NUM_DECODERS {
            let out_samples = res_to_i32(opus_decode(
                &mut decoders[t],
                &packet[..(plen + 1) as usize],
                outbuf,
                MAX_FRAME,
                0,
            ));
            assert_eq!(
                out_samples, expected[t],
                "De Bruijn decode: dec[{t}] mode pair {i}: expected {}, got {out_samples}",
                expected[t]
            );
            let dur = decoders[t].last_packet_duration() as i32;
            assert_eq!(dur, out_samples);
        }
    }

    // --- De Bruijn mode pairs ×10, single decoder ---
    let plen = rng
        .next_u32()
        .wrapping_rem(18)
        .wrapping_add(3)
        .wrapping_mul(8)
        .wrapping_add(skip as u32)
        .wrapping_add(3) as i32;

    // C draws this index from rand(), which it never seeds, so each C library picks one fixed
    // decoder. A separate generator keeps fast_rand()'s sequence as in C.
    let t = (TestRng::new(TEST_SEED).next_u32() & 3) as usize;

    for i in 0..4096 {
        packet[0] = (i32::from(modes[i]) * 4) as u8;
        let expected = decoded_samples(&decoders[t], &packet[..plen as usize]);

        for _ in 0..10 {
            for j in 0..plen {
                packet[(j + 1) as usize] = ((rng.next_u32() | rng.next_u32()) & 255) as u8;
            }
            let out_samples = res_to_i32(opus_decode(
                &mut decoders[t],
                &packet[..(plen + 1) as usize],
                outbuf,
                MAX_FRAME,
                0,
            ));
            assert_eq!(
                out_samples, expected,
                "De Bruijn ×10: dec[{t}] mode pair {i}: expected {expected}, got {out_samples}"
            );
        }
    }

    // --- Pre-selected random packets ---
    let tmodes: [i32; 1] = [25 << 2];
    let tseeds: [u32; 1] = [140441];
    let tlen: [i32; 1] = [157];
    let tret: [i32; 1] = [480];

    let t = (rng.next_u32() & 1) as usize;
    for i in 0..1 {
        packet[0] = tmodes[i] as u8;
        // Re-seed RNG for this specific test vector
        let mut local_rng = TestRng::from_iseed(tseeds[i]);
        for j in 1..tlen[i] {
            packet[j as usize] = (local_rng.next_u32() & 255) as u8;
        }
        let out_samples = res_to_i32(opus_decode(
            &mut decoders[t],
            &packet[..tlen[i] as usize],
            outbuf,
            MAX_FRAME,
            0,
        ));
        assert_eq!(
            out_samples, tret[i],
            "Pre-selected packet {i}: dec[{t}] expected {}, got {out_samples}",
            tret[i]
        );
    }

    // --- Guard band check ---
    let mut guard_err = false;
    for val in &outbuf_storage[..(GUARD_SAMPLES * 2)] {
        if *val != GUARD_VALUE {
            guard_err = true;
        }
    }
    for val in &outbuf_storage[(GUARD_SAMPLES * 2 + MAX_FRAME as usize * 2)
        ..(GUARD_SAMPLES * 2 + (MAX_FRAME as usize + GUARD_SAMPLES) * 2)]
    {
        if *val != GUARD_VALUE {
            guard_err = true;
        }
    }
    assert!(!guard_err, "Output buffer guard bands were overwritten");
}

// ---------------------------------------------------------------------------
// Test: opus_pcm_soft_clip
// ---------------------------------------------------------------------------

// Upstream C: tests/test_opus_decode.c:test_soft_clip
#[test]
fn test_soft_clip() {
    let mut x = [0f32; 1024];

    // Single-channel soft clip at varying offsets
    let mut mono = SoftClip::new(1);
    for i in 0..1024usize {
        for j in 0..1024 {
            x[j] = (j & 255) as f32 * (1.0 / 32.0) - 4.0;
        }
        mono.apply(&mut x[i..]);
        for j in i..1024 {
            assert!(
                x[j] <= 1.0,
                "soft_clip single-channel offset={i}: x[{j}]={} > 1.0",
                x[j]
            );
            assert!(
                x[j] >= -1.0,
                "soft_clip single-channel offset={i}: x[{j}]={} < -1.0",
                x[j]
            );
        }
    }

    // Multi-channel soft clip
    for channels in 1usize..9 {
        for j in 0..1024 {
            x[j] = (j & 255) as f32 * (1.0 / 32.0) - 4.0;
        }
        SoftClip::new(channels).apply(&mut x);
        for j in 0..(1024 / channels * channels) {
            assert!(
                x[j] <= 1.0,
                "soft_clip ch={channels}: x[{j}]={} > 1.0",
                x[j]
            );
            assert!(
                x[j] >= -1.0,
                "soft_clip ch={channels}: x[{j}]={} < -1.0",
                x[j]
            );
        }
    }

    // Edge cases: zero samples, zero channels
    let before = x;
    SoftClip::new(1).apply(&mut []);
    SoftClip::new(0).apply(&mut x);
    assert_eq!(before, x);
}

fn clip_two_frames(frame: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut clip = SoftClip::new(1);
    let (mut first, mut second) = (frame.to_vec(), vec![0.25; 8]);
    clip.apply(&mut first);
    clip.apply(&mut second);
    (first, second)
}

#[test]
fn concealment_ends_in_noise_that_goes_on() {
    for (application, quietest) in [
        (Application::RestrictedSilk, -60.0),
        (Application::RestrictedCelt, -25.0),
    ] {
        let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, application).unwrap();
        let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Mono).unwrap();
        let mut rng = TestRng::from_iseed(1);
        let mut pcm = [0.0; 960];
        for _ in 0..50 {
            let noise = [0; 960].map(|_: i16| rng.next_u32() as i16 / 4);
            let mut packet = [0; 1500];
            let len = encoder.encode(&noise, &mut packet).unwrap();
            decoder
                .decode_float(Input::Packet(&packet[..len]), &mut pcm)
                .unwrap();
        }
        let energy = |pcm: &[f32]| pcm.iter().map(|x| x * x).sum::<f32>();
        let before = energy(&pcm);
        let levels: Vec<_> = (0..150)
            .map(|_| {
                decoder.decode_float(Input::Lost, &mut pcm).unwrap();
                10.0 * (energy(&pcm) / before).log10()
            })
            .collect();
        assert!(levels[1..5].is_sorted_by(|a, b| a > b), "{levels:?}");
        assert!(levels[149] > quietest, "{levels:?}");
        for level in &levels[25..] {
            assert!((level - levels[149]).abs() < 3.0, "{levels:?}");
        }
    }
}

#[test]
fn rejected_calls_leave_the_decoder_as_it_was() {
    let mut encoder =
        Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio).unwrap();
    encoder.set_packet_loss(PacketLoss::try_from(20).unwrap());
    let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo).unwrap();
    let mut undisturbed = decoder.clone();
    let mut rng = TestRng::from_iseed(1);
    let (mut modes, mut bandwidths, mut channels) =
        (HashSet::new(), HashSet::new(), HashSet::new());
    for (kbps, signal, fec) in [
        (12, Signal::Voice, InbandFec::Enabled),
        (40, Signal::Voice, InbandFec::Enabled),
        (20, Signal::Voice, InbandFec::Disabled),
        (8, Signal::Voice, InbandFec::Disabled),
        (14, Signal::Voice, InbandFec::Disabled),
        (96, Signal::Music, InbandFec::Disabled),
        (24, Signal::Voice, InbandFec::Enabled),
        (64, Signal::Music, InbandFec::Disabled),
        (9, Signal::Voice, InbandFec::Disabled),
        (20, Signal::Music, InbandFec::Disabled),
    ] {
        encoder.set_inband_fec(fec);
        encoder.set_bitrate(Bitrate::try_from(kbps * 1000).unwrap());
        encoder.set_signal(Some(signal));
        for i in 0..40 {
            let pcm: Vec<i16> = (0..2 * 960).map(|_| rng.next_u32() as i16 / 4).collect();
            let mut packet = [0; 1500];
            let len = encoder.encode(&pcm, &mut packet).unwrap();
            let packet = &packet[..len];
            let parsed = Packet::parse(packet).unwrap();
            modes.insert(parsed.mode());
            bandwidths.insert(parsed.bandwidth());
            channels.insert(parsed.channels());
            let inputs = match i % 8 {
                5 => &[Input::Lost][..],
                6 => &[Input::Fec(packet), Input::Packet(packet)],
                _ => &[Input::Packet(packet)],
            };
            for &input in inputs {
                reject_calls(&mut decoder);
                assert_eq!(format!("{decoder:?}"), format!("{undisturbed:?}"));
                let (mut pcm, mut expected) = ([0.0; 2 * 960], [0.0; 2 * 960]);
                assert_eq!(undisturbed.decode_float(input, &mut expected), Ok(960));
                assert_eq!(decoder.decode_float(input, &mut pcm), Ok(960));
                assert_eq!(pcm, expected, "{kbps} kb/s, {signal:?}, packet {i}");
                assert_eq!(decoder.final_range(), undisturbed.final_range());
            }
        }
    }
    assert_eq!((modes.len(), channels.len()), (3, 2));
    assert!(bandwidths.len() >= 3, "{bandwidths:?}");
}

fn reject_calls(decoder: &mut Decoder) {
    for (input, samples, error) in [
        (Input::Packet(&[]), 960, Error::InvalidPacket),
        (Input::Fec(&[]), 960, Error::InvalidPacket),
        (Input::Packet(&[0xff][..]), 960, Error::InvalidPacket),
        (Input::Packet(&[0x03, 0x00]), 960, Error::InvalidPacket),
        (
            Input::Packet(&[0xff, 0x3f, 0x01]),
            960,
            Error::InvalidPacket,
        ),
        (Input::Fec(&[0x03, 0x00]), 960, Error::InvalidPacket),
        (Input::Packet(&[0x18, 0, 0]), 960, Error::BufferTooSmall),
        (
            Input::Packet(&[0xe3, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            960,
            Error::BufferTooSmall,
        ),
        (Input::Lost, 961, Error::BadArg),
    ] {
        let mut output = vec![0.0; 2 * samples];
        assert_eq!(decoder.decode_float(input, &mut output), Err(error));
    }
}

/// Checks that every decode call rejects an empty packet, and leaves the decoder and the output.
macro_rules! reject_empty_packets {
    ($decoder:expr, $packet:expr, $channels:literal) => {
        let (mut decoder, packet) = ($decoder, Input::Packet($packet));
        assert_eq!(
            decoder.decode_float(packet, &mut [0.0; $channels * 960]),
            Ok(960)
        );
        let mut undisturbed = decoder.clone();
        for input in [Input::Packet(&[]), Input::Fec(&[])] {
            let mut pcm16 = [7; $channels * 960];
            let mut pcm24 = [7; $channels * 960];
            let mut pcm = [7.0; $channels * 960];
            assert_eq!(decoder.decode(input, &mut pcm16), Err(Error::InvalidPacket));
            assert_eq!(
                decoder.decode24(input, &mut pcm24),
                Err(Error::InvalidPacket)
            );
            assert_eq!(
                decoder.decode_float(input, &mut pcm),
                Err(Error::InvalidPacket)
            );
            assert_eq!(pcm16, [7; $channels * 960]);
            assert_eq!(pcm24, [7; $channels * 960]);
            assert_eq!(pcm, [7.0; $channels * 960]);
        }
        for input in [Input::Lost, packet] {
            let (mut pcm, mut expected) = ([0.0; $channels * 960], [0.0; $channels * 960]);
            assert_eq!(undisturbed.decode_float(input, &mut expected), Ok(960));
            assert_eq!(decoder.decode_float(input, &mut pcm), Ok(960));
            assert_eq!(pcm, expected);
            assert_eq!(decoder.final_range(), undisturbed.final_range());
        }
    };
}

#[test]
fn every_decoder_rejects_an_empty_packet() {
    let rate = SampleRate::Hz48000;
    let application = Application::Audio;
    let mut packet = [0; 4000];
    let tone: Vec<f32> = (0..4 * 960)
        .map(|i| (i as f32 / 40.0).sin() / 2.0)
        .collect();

    let mut encoder = Encoder::new(rate, Channels::Stereo, application).unwrap();
    let len = encoder.encode_float(&tone[..2 * 960], &mut packet).unwrap();
    let decoder = Decoder::new(rate, Channels::Stereo).unwrap();
    reject_empty_packets!(decoder, &packet[..len], 2);

    let layout = Layout::new(2, 1, &[0, 1, 2]).unwrap();
    let mut encoder = multistream::Encoder::new(rate, &layout, application).unwrap();
    let len = encoder.encode_float(&tone[..3 * 960], &mut packet).unwrap();
    let decoder = multistream::Decoder::new(rate, &layout).unwrap();
    reject_empty_packets!(decoder, &packet[..len], 3);

    let family = MappingFamily::AmbisonicsProjection;
    let mut encoder = projection::Encoder::new(rate, 4, family, application).unwrap();
    let len = encoder.encode_float(&tone, &mut packet).unwrap();
    let matrix = encoder.demixing_matrix();
    let decoder = projection::Decoder::new(rate, encoder.layout(), &matrix).unwrap();
    reject_empty_packets!(decoder, &packet[..len], 4);
}

#[test]
fn soft_clip_finds_a_peak_beside_a_nan_sample() {
    const FRAME: usize = 40;
    for peak in 0..FRAME {
        for nan in (0..FRAME).filter(|&nan| nan != peak) {
            let mut frame = [0.25; FRAME];
            frame[peak] = 1.5;
            frame[nan] = -0.1;
            let (mut expected, expected_next) = clip_two_frames(&frame);
            assert!(expected[peak] <= 1.0);
            expected[nan] = f32::NAN;
            frame[nan] = f32::NAN;
            let (clipped, next) = clip_two_frames(&frame);
            assert_eq!(
                clipped.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "peak {peak}, NaN {nan}"
            );
            assert_eq!(next, expected_next, "peak {peak}, NaN {nan}");
        }
    }
}

#[test]
fn soft_clip_treats_infinity_as_two() {
    for infinity in [f32::INFINITY, f32::NEG_INFINITY] {
        for i in 0..40 {
            let mut frame = [0.25; 40];
            frame[i] = 2f32.copysign(infinity);
            let expected = clip_two_frames(&frame);
            frame[i] = infinity;
            assert_eq!(clip_two_frames(&frame), expected, "sample {i}");
        }
    }
}

#[test]
fn soft_clip_ends_its_curve_in_a_frame_without_peaks() {
    let mut clip = SoftClip::new(1);
    clip.apply(&mut [0.5, 1.5]);
    let mut next = [0.8, 0.4, -0.3];
    clip.apply(&mut next);
    assert!(
        next[0] < 0.8 && next[1] < 0.4 && next[2] == -0.3,
        "{next:?}"
    );
    let mut last = [0.8, 0.4, -0.3];
    clip.apply(&mut last);
    assert_eq!(last, [0.8, 0.4, -0.3]);
}
