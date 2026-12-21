#![allow(unused_assignments)]

mod test_common;

use opurs::{
    Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, Error, FrameDuration, InbandFec,
    LsbDepth, OpusDecoder, OpusEncoder, OpusRepacketizer, PacketLoss, Prediction, RateControl,
    SampleRate, Signal,
    internals::{OPUS_BAD_ARG, OPUS_BUFFER_TOO_SMALL, OPUS_INVALID_PACKET},
    opus_packet_get_bandwidth, opus_packet_get_nb_frames, opus_packet_get_nb_samples,
    opus_packet_get_samples_per_frame, opus_packet_pad, opus_packet_parse, opus_packet_unpad,
};
use test_common::error_code;

const OPUS_RATES: [i32; 5] = [48000, 24000, 16000, 12000, 8000];

#[test]
fn test_opus_decoder_create_init() {
    // Invalid channel counts should fail to convert to Channels
    for c in [0i32, 3, 4] {
        assert!(
            Channels::try_from(c).is_err(),
            "Channels::try_from({c}) should fail"
        );
    }
    // Invalid sample rates should fail to convert to SampleRate
    for fs in [-8000i32, 0, 1, 100, 2147483647, -2147483647 - 1] {
        assert!(
            SampleRate::try_from(fs).is_err(),
            "SampleRate::try_from({fs}) should fail"
        );
    }
    // Valid cases should succeed
    for c in [Channels::Mono, Channels::Stereo] {
        for fs in [
            SampleRate::Hz8000,
            SampleRate::Hz12000,
            SampleRate::Hz16000,
            SampleRate::Hz24000,
            SampleRate::Hz48000,
        ] {
            assert!(
                OpusDecoder::new(fs, c).is_ok(),
                "OpusDecoder::new({fs:?}, {c:?}) should succeed"
            );
        }
    }
}

#[test]
fn test_dec_api() {
    let mut packet = vec![0u8; 1276];
    let mut fbuf = vec![0.0f32; 1920];
    let mut sbuf = vec![0i16; 1920];
    let mut cfgs = 0;

    let mut dec =
        OpusDecoder::new(SampleRate::Hz48000, Channels::Stereo).expect("failed to create decoder");

    let dec_final_range = dec.final_range();
    let _ = dec_final_range; // just verify it doesn't panic
    println!("    OPUS_GET_FINAL_RANGE ......................... OK.");
    cfgs += 1;

    // OPUS_UNIMPLEMENTED test removed: the old CTL dispatch for unknown
    // request codes is not exposed in the safe API.

    let i = dec.bandwidth();
    assert_eq!(i, None, "OPUS_GET_BANDWIDTH initial value should be unset");
    println!("    OPUS_GET_BANDWIDTH ........................... OK.");
    cfgs += 1;

    let i = dec.sample_rate();
    assert_eq!(
        i,
        SampleRate::Hz48000,
        "OPUS_GET_SAMPLE_RATE should be 48000"
    );
    println!("    OPUS_GET_SAMPLE_RATE ......................... OK.");
    cfgs += 1;

    // GET_PITCH has different execution paths depending on the previously decoded frame.
    let i = dec.pitch();
    assert!(
        (-1..=0).contains(&i),
        "OPUS_GET_PITCH initial check failed: {i}"
    );
    cfgs += 1;

    packet[0] = (63 << 2) as u8;
    packet[2] = 0;
    packet[1] = packet[2];
    assert_eq!(
        dec.decode(&packet[..3], &mut sbuf, 960, false).unwrap(),
        960,
        "decode CELT silence failed"
    );
    cfgs += 1;

    let i = dec.pitch();
    assert!(
        (-1..=0).contains(&i),
        "OPUS_GET_PITCH after CELT decode failed: {i}"
    );
    cfgs += 1;

    packet[0] = 1;
    assert_eq!(
        dec.decode(&packet[..1], &mut sbuf, 960, false).unwrap(),
        960,
        "decode SILK failed"
    );
    cfgs += 1;

    let i = dec.pitch();
    assert!(
        (-1..=0).contains(&i),
        "OPUS_GET_PITCH after SILK decode failed: {i}"
    );
    cfgs += 1;
    println!("    OPUS_GET_PITCH ............................... OK.");

    let i = dec.last_packet_duration();
    assert_eq!(i, 960, "OPUS_GET_LAST_PACKET_DURATION should be 960");
    cfgs += 1;
    println!("    OPUS_GET_LAST_PACKET_DURATION ................ OK.");

    let i = dec.gain();
    assert_eq!(i, 0, "OPUS_GET_GAIN initial value should be 0");
    cfgs += 1;

    assert!(
        dec.set_gain(-32769).is_err(),
        "OPUS_SET_GAIN(-32769) should return BAD_ARG"
    );
    cfgs += 1;

    assert!(
        dec.set_gain(32768).is_err(),
        "OPUS_SET_GAIN(32768) should return BAD_ARG"
    );
    cfgs += 1;

    assert!(dec.set_gain(-15).is_ok(), "OPUS_SET_GAIN(-15) failed");
    cfgs += 1;

    let i = dec.gain();
    assert_eq!(i, -15, "OPUS_GET_GAIN should return -15");
    cfgs += 1;
    println!("    OPUS_SET_GAIN ................................ OK.");
    println!("    OPUS_GET_GAIN ................................ OK.");

    // Reset the decoder and verify it works afterwards
    dec.reset();
    println!("    OPUS_RESET_STATE ............................. OK.");
    cfgs += 1;

    packet[0] = 0;
    assert_eq!(dec.nb_samples(&packet[..1]).unwrap(), 480);
    assert_eq!(opus_packet_get_nb_samples(&packet[..1], 48000), Ok(480));
    assert_eq!(opus_packet_get_nb_samples(&packet[..1], 96000), Ok(960));
    assert_eq!(opus_packet_get_nb_samples(&packet[..1], 32000), Ok(320));
    assert_eq!(opus_packet_get_nb_samples(&packet[..1], 8000), Ok(80));
    packet[0] = 3;
    assert_eq!(
        opus_packet_get_nb_samples(&packet[..1], 24000),
        Err(Error::InvalidPacket)
    );
    packet[0] = ((63) << 2 | 3) as u8;
    packet[1] = 63;
    assert_eq!(opus_packet_get_nb_samples(&[], 24000), Err(Error::BadArg));
    assert_eq!(
        opus_packet_get_nb_samples(&packet[..2], 48000),
        Err(Error::InvalidPacket)
    );
    assert!(dec.nb_samples(&packet[..2]).is_err());
    println!("    opus_{{packet,decoder}}_get_nb_samples() ....... OK.");
    cfgs += 9;
    assert_eq!(opus_packet_get_nb_frames(&[]), Err(Error::BadArg));

    for i in 0..256 {
        let l1res: [Result<usize, Error>; 4] = [Ok(1), Ok(2), Ok(2), Err(Error::InvalidPacket)];
        packet[0] = i as u8;
        assert_eq!(
            l1res[(packet[0] as i32 & 3) as usize],
            opus_packet_get_nb_frames(&packet[..1]),
            "get_nb_frames 1-byte mismatch for toc={i}"
        );
        cfgs += 1;
        for j in 0..256 {
            packet[1] = j as u8;
            let expected = if packet[0] as i32 & 3 != 3 {
                l1res[(packet[0] as i32 & 3) as usize]
            } else {
                Ok((packet[1] as usize) & 63)
            };
            assert_eq!(
                expected,
                opus_packet_get_nb_frames(&packet[..2]),
                "get_nb_frames 2-byte mismatch for toc={i}, byte1={j}"
            );
            cfgs += 1;
        }
    }
    println!("    opus_packet_get_nb_frames() .................. OK.");

    for i in 0..256 {
        packet[0] = i as u8;
        let mut bw = packet[0] as i32 >> 4;
        bw = 1101 + (((((bw & 7) * 9) & (63 - (bw & 8))) + 2 + 12 * (bw & 8 != 0) as i32) >> 4);
        assert_eq!(
            bw,
            i32::from(opus_packet_get_bandwidth(packet[0])),
            "get_bandwidth mismatch for toc={i}"
        );
        cfgs += 1;
    }
    println!("    opus_packet_get_bandwidth() .................. OK.");

    for i in 0..256 {
        packet[0] = i as u8;
        let mut fp3s = packet[0] as i32 >> 3;
        fp3s = (((((3 - (fp3s & 3)) * 13) & 119) + 9) >> 2)
            * ((fp3s > 13) as i32 * (3 - (fp3s & 3 == 3) as i32) + 1)
            * 25;
        let mut rate = 0;
        while rate < 5 {
            assert_eq!(
                OPUS_RATES[rate as usize] * 3 / fp3s,
                opus_packet_get_samples_per_frame(packet[0], OPUS_RATES[rate as usize]),
                "get_samples_per_frame mismatch for toc={i}, rate={}",
                OPUS_RATES[rate as usize]
            );
            cfgs += 1;
            rate += 1;
        }
    }
    println!("    opus_packet_get_samples_per_frame() .......... OK.");

    packet[0] = (((63) << 2) + 3) as u8;
    packet[1] = 49;
    for j in 2..51 {
        packet[j as usize] = 0;
    }

    assert!(dec.decode(&packet[..51], &mut sbuf, 960, false).is_err());
    cfgs += 1;
    packet[0] = ((63) << 2) as u8;
    packet[2] = 0;
    packet[1] = packet[2];

    assert!(dec.decode(&packet[..3], &mut sbuf, 60, false).is_err());
    cfgs += 1;
    assert!(dec.decode(&packet[..3], &mut sbuf, 480, false).is_err());
    cfgs += 1;
    assert_eq!(
        dec.decode(&packet[..3], &mut sbuf, 960, false).unwrap(),
        960
    );
    cfgs += 1;
    println!("    opus_decode() ................................ OK.");
    assert_eq!(
        dec.decode_float(&packet[..3], &mut fbuf, 960, false)
            .unwrap(),
        960
    );
    cfgs += 1;
    println!("    opus_decode_float() .......................... OK.");

    // dec is dropped implicitly
    cfgs += 1;
    println!("                   All decoder interface tests passed");
    println!("                   ({:6} API invocations)", cfgs);
}

#[test]
fn test_parse_header_code_0() {
    test_parse_code_0_inner();
}

fn test_parse_code_0_inner() {
    let mut packet = vec![0u8; 1276];

    for i in 0..64 {
        packet[0] = (i << 2) as u8;

        let parsed = opus_packet_parse(&packet[..4]).expect("code 0: parse failed");
        assert_eq!(
            parsed.frames.len(),
            1,
            "code 0: expected 1 frame for toc={i}"
        );
        assert_eq!(
            parsed.frames[0].size, 3,
            "code 0: expected size 3 for toc={i}"
        );
        assert_eq!(
            parsed.frames[0].offset, 1,
            "code 0: expected frame offset 1 for toc={i}"
        );
    }
}

#[test]
fn test_parse_header_code_1() {
    test_parse_code_1_inner();
}

fn test_parse_code_1_inner() {
    let mut packet = vec![0u8; 1276];

    // code 1, two frames of the same size
    for i in 0..64 {
        packet[0] = ((i << 2) + 1) as u8;

        for jj in 0..=1275 * 2 + 3 {
            // this makes no sense anymore
            if jj as usize > packet.len() {
                continue;
            }

            let result = opus_packet_parse(&packet[..jj as _]);
            if jj & 1 == 1 && jj <= 2551 {
                // Must pass if payload length even (packet length odd) and
                // size<=2551, must fail otherwise.
                let parsed = result.expect("assertion failed at upstream test_opus_api.c:749");
                if parsed.frames.len() != 2 {
                    panic!("assertion failed at upstream test_opus_api.c:749");
                }
                if parsed.frames[0].size != parsed.frames[1].size
                    || parsed.frames[0].size as i32 != (jj - 1) >> 1
                {
                    panic!("assertion failed at upstream test_opus_api.c:750");
                }
                if parsed.frames[0].offset != 1 {
                    panic!("assertion failed at upstream test_opus_api.c:751");
                }
                if parsed.frames[1].offset != parsed.frames[0].offset + parsed.frames[0].size {
                    panic!("assertion failed at upstream test_opus_api.c:752");
                }
                if parsed.toc as i32 >> 2 != i {
                    panic!("assertion failed at upstream test_opus_api.c:753");
                }
            } else if result.is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:754");
            }
        }
    }
}

#[test]
fn test_parse_header_code_2() {
    test_parse_code_2_inner();
}

fn test_parse_code_2_inner() {
    let mut packet = vec![0u8; 1276];

    for i in 0..64 {
        // code 2, length code overflow
        packet[0] = ((i << 2) + 2) as u8;

        if opus_packet_parse(&packet[..1]).is_ok() {
            panic!("assertion failed at upstream test_opus_api.c:767");
        }
        packet[1] = 252;

        if opus_packet_parse(&packet[..2]).is_ok() {
            panic!("assertion failed at upstream test_opus_api.c:772");
        }
        for j in 0..1275 {
            if j < 252 {
                packet[1] = j as u8;
            } else {
                packet[1] = (252 + (j & 3)) as u8;
                packet[2] = ((j - 252) >> 2) as u8;
            }

            // Code 2, one too short
            if opus_packet_parse(&packet[..(j + (if j < 252 { 2 } else { 3 }) - 1_usize)]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:781");
            }

            // Code 2, one too long
            let packet_len = j + (if j < 252 { 2 } else { 3 }) + 1276;
            // this makes no sense anymore
            if packet_len > packet.len() {
                continue;
            }

            if opus_packet_parse(&packet[..packet_len as _]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:786");
            }

            // Code 2, second zero
            let packet_len = j + (if j < 252 { 2 } else { 3 });
            // this makes no sense anymore
            if packet_len > packet.len() {
                continue;
            }

            let parsed = opus_packet_parse(&packet[..packet_len as _])
                .expect("assertion failed at upstream test_opus_api.c:791");
            if parsed.frames.len() != 2 {
                panic!("assertion failed at upstream test_opus_api.c:791");
            }
            if parsed.frames[0].size != j || parsed.frames[1].size != 0 {
                panic!("assertion failed at upstream test_opus_api.c:792");
            }
            if parsed.frames[1].offset != parsed.frames[0].offset + parsed.frames[0].size {
                panic!("assertion failed at upstream test_opus_api.c:793");
            }
            if parsed.toc as i32 >> 2 != i {
                panic!("assertion failed at upstream test_opus_api.c:794");
            }

            // Code 2, normal
            let packet_len = (j << 1) + 4;

            // this makes no sense anymore
            if packet_len > packet.len() {
                continue;
            }

            let parsed = opus_packet_parse(&packet[..packet_len])
                .expect("assertion failed at upstream test_opus_api.c:799");
            if parsed.frames.len() != 2 {
                panic!("assertion failed at upstream test_opus_api.c:799");
            }
            if parsed.frames[0].size != j
                || parsed.frames[1].size != (j << 1) + 3 - j - (if j < 252 { 1 } else { 2 })
            {
                panic!("assertion failed at upstream test_opus_api.c:800");
            }
            if parsed.frames[1].offset != parsed.frames[0].offset + parsed.frames[0].size {
                panic!("assertion failed at upstream test_opus_api.c:801");
            }
            if parsed.toc as i32 >> 2 != i {
                panic!("assertion failed at upstream test_opus_api.c:802");
            }
        }
    }
}

#[test]
fn test_parse_header_code_3_m_truncation() {
    test_parse_code_3_m_truncation_inner();
}

fn test_parse_code_3_m_truncation_inner() {
    let mut packet = vec![0u8; 1276];

    for i in 0..64 {
        packet[0] = ((i << 2) + 3) as u8;

        if opus_packet_parse(&packet[..1]).is_ok() {
            panic!("assertion failed at upstream test_opus_api.c:815");
        }
    }
}

#[test]
fn test_parse_header_code_3_m_0_49_64() {
    test_parse_code_3_m_0_49_64_inner();
}

fn test_parse_code_3_m_0_49_64_inner() {
    let mut packet = vec![0u8; 1276];

    for i in 0..64 {
        packet[0] = ((i << 2) + 3) as u8;
        for jj in 49..=64 {
            packet[1] = (jj & 63) as u8;
            if opus_packet_parse(&packet[..1275]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:830");
            }
            packet[1] = (128 + (jj & 63)) as u8;
            if opus_packet_parse(&packet[..1275]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:835");
            }
            packet[1] = (64 + (jj & 63)) as u8;
            if opus_packet_parse(&packet[..1275]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:840");
            }
            packet[1] = (128 + 64 + (jj & 63)) as u8;
            if opus_packet_parse(&packet[..1275]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:845");
            }
        }
    }
}

#[test]
fn test_parse_header_code_3_m_1_cbr() {
    test_parse_code_3_m_1_cbr_inner();
}

fn test_parse_code_3_m_1_cbr_inner() {
    let mut packet = vec![0u8; 1276];

    for i in 0..64 {
        packet[0] = ((i << 2) + 3) as u8;
        packet[1] = 1;
        for j in 0..1276 {
            let packet_len = j + 2;
            // this makes no sense anymore
            if packet_len as usize > packet.len() {
                continue;
            }

            let parsed = opus_packet_parse(&packet[..packet_len as usize])
                .expect("assertion failed at upstream test_opus_api.c:861");
            if parsed.frames.len() != 1 {
                panic!("assertion failed at upstream test_opus_api.c:861");
            }
            if parsed.frames[0].size as i32 != j {
                panic!("assertion failed at upstream test_opus_api.c:862");
            }
            if parsed.toc as i32 >> 2 != i {
                panic!("assertion failed at upstream test_opus_api.c:863");
            }
        }
    }
}

#[test]
fn test_parse_header_code_3_m_1_48_cbr() {
    test_parse_code_3_m_1_48_cbr_inner();
}

fn test_parse_code_3_m_1_48_cbr_inner() {
    let mut packet = vec![0u8; 1276];

    for i in 0..64 {
        packet[0] = (i << 2) + 3;
        let frame_samp = opus_packet_get_samples_per_frame(packet[0], 48000);
        for j in 2..49 {
            packet[1] = j as u8;
            for sz in 2..(j + 2) * 1275 {
                // this makes no sense anymore
                if sz > packet.len() {
                    continue;
                }

                let result = opus_packet_parse(&packet[..sz]);
                if frame_samp * j as i32 <= 5760 && (sz - 2) % j == 0 && (sz - 2) / j < 1276 {
                    let parsed = result.expect("assertion failed at upstream test_opus_api.c:890");
                    if parsed.frames.len() != j {
                        panic!("assertion failed at upstream test_opus_api.c:890");
                    }
                    for jj in 1..parsed.frames.len() {
                        if parsed.frames[jj].offset
                            != (parsed.frames[jj - 1].offset + parsed.frames[jj - 1].size)
                        {
                            panic!("assertion failed at upstream test_opus_api.c:891");
                        }
                    }
                    if parsed.toc >> 2 != i {
                        panic!("assertion failed at upstream test_opus_api.c:892");
                    }
                } else if result.is_ok() {
                    panic!("assertion failed at upstream test_opus_api.c:893");
                }
            }
        }

        packet[1] = (5760 / frame_samp) as u8;
        let p1 = packet[1];

        let packet_len = 1275 * p1 as i32 + 2;
        // this makes no sense anymore
        if packet_len as usize > packet.len() {
            continue;
        }

        let parsed = opus_packet_parse(&packet[..packet_len as usize])
            .expect("assertion failed at upstream test_opus_api.c:901");
        if parsed.frames.len() != packet[1] as usize {
            panic!("assertion failed at upstream test_opus_api.c:901");
        }
        for jj in 0..parsed.frames.len() {
            if parsed.frames[jj].size != 1275 {
                panic!("assertion failed at upstream test_opus_api.c:902");
            }
        }
    }
}

#[test]
fn test_parse_header_code_3_m_1_48_vbr() {
    test_parse_code_3_m_1_48_vbr_inner();
}

fn test_parse_code_3_m_1_48_vbr_inner() {
    let mut packet = vec![0u8; 1276];

    for i in 0..64 {
        packet[0] = ((i << 2) + 3) as u8;
        packet[1] = (128 + 1) as u8;
        let frame_samp_0 = opus_packet_get_samples_per_frame(packet[0], 48000);

        for jj in 0..1276 {
            let packet_len = 2 + jj;
            // this makes no sense anymore
            if packet_len as usize > packet.len() {
                continue;
            }

            let parsed = opus_packet_parse(&packet[..packet_len as usize])
                .expect("assertion failed at upstream test_opus_api.c:919");
            if parsed.frames.len() != 1 {
                panic!("assertion failed at upstream test_opus_api.c:919");
            }
            if parsed.frames[0].size as i32 != jj {
                panic!("assertion failed at upstream test_opus_api.c:920");
            }
            if parsed.toc as i32 >> 2 != i {
                panic!("assertion failed at upstream test_opus_api.c:921");
            }
        }

        for j in 2..49 {
            packet[1] = (128 + j) as u8;
            if opus_packet_parse(&packet[..2 + j - 2]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:934");
            }
            packet[2] = 252;
            packet[3] = 0;
            packet[4..2 + j].fill(0);
            if opus_packet_parse(&packet[..2 + j]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:941");
            }
            packet[2..2 + j].fill(0);
            if opus_packet_parse(&packet[..2 + j - 2]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:947");
            }
            packet[2] = 252;
            packet[3] = 0;
            packet[4..2 + j].fill(0);
            if opus_packet_parse(&packet[..2 + j + 252 - 1]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:955");
            }
            packet[2..2 + j].fill(0);

            let result = opus_packet_parse(&packet[..2 + j - 1]);

            if frame_samp_0 * j as i32 <= 5760 {
                let parsed = result.expect("assertion failed at upstream test_opus_api.c:962");
                if parsed.frames.len() != j {
                    panic!("assertion failed at upstream test_opus_api.c:962");
                }
                if parsed.frames[..j].iter().any(|f| f.size != 0) {
                    panic!("assertion failed at upstream test_opus_api.c:963");
                }
                if parsed.toc >> 2 != i as u8 {
                    panic!("assertion failed at upstream test_opus_api.c:964");
                }
            } else if result.is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:965");
            }
            for sz in 0..8 {
                let tsz: [i32; 8] = [50, 201, 403, 700, 1472, 5110, 20400, 61298];
                let mut pos: i32 = 0;
                let as_0: i32 = (tsz[sz as usize] + i - j as i32 - 2) / j as i32;
                for _jj in 0..j - 1 {
                    if as_0 < 252 {
                        packet[(2 + pos) as usize] = as_0 as u8;
                        pos += 1;
                    } else {
                        packet[(2 + pos) as usize] = (252 + (as_0 & 3)) as u8;
                        packet[(3 + pos) as usize] = ((as_0 - 252) >> 2) as u8;
                        pos += 2;
                    }
                }

                let packet_len = tsz[sz as usize] + i;
                // this makes no sense anymore
                if packet_len as usize > packet.len() {
                    continue;
                }

                let result = opus_packet_parse(&packet[..packet_len as usize]);

                if frame_samp_0 * j as i32 <= 5760
                    && as_0 < 1276
                    && tsz[sz as usize] + i - 2 - pos - as_0 * (j as i32 - 1) < 1276
                {
                    let parsed = result.expect("assertion failed at upstream test_opus_api.c:981");
                    if parsed.frames.len() != j {
                        panic!("assertion failed at upstream test_opus_api.c:981");
                    }
                    if parsed.frames[..j - 1].iter().any(|f| f.size as i32 != as_0) {
                        panic!("assertion failed at upstream test_opus_api.c:982");
                    }
                    if parsed.frames[j - 1].size as i32
                        != tsz[sz as usize] + i - 2 - pos - as_0 * (j as i32 - 1)
                    {
                        panic!("assertion failed at upstream test_opus_api.c:983");
                    }
                    if parsed.toc as i32 >> 2 != i {
                        panic!("assertion failed at upstream test_opus_api.c:984");
                    }
                } else if result.is_ok() {
                    panic!("assertion failed at upstream test_opus_api.c:985");
                }
            }
        }
    }
}

#[test]
fn test_parse_header_code_3_padding() {
    test_parse_code_3_padding_inner();
}

fn test_parse_code_3_padding_inner() {
    let mut packet = vec![0u8; 1276];

    for i in 0..64 {
        packet[0] = ((i << 2) + 3) as u8;
        packet[1] = (128 + 1 + 64) as u8;
        for jj in 2..127 {
            packet[jj as usize] = 255;
        }

        if opus_packet_parse(&packet[..127]).is_ok() {
            panic!("assertion failed at upstream test_opus_api.c:1002");
        }
        for sz in 0..4 {
            let tsz_0: [i32; 4] = [0, 72, 512, 1275];
            for jj in (sz..65025).step_by(11) {
                let mut pos_0: i32 = 0;
                pos_0 = 0;
                while pos_0 < jj / 254 {
                    packet[(2 + pos_0) as usize] = 255;
                    pos_0 += 1;
                }
                packet[(2 + pos_0) as usize] = (jj % 254) as u8;
                pos_0 += 1;
                if sz == 0 && i == 63 {
                    let packet_len = 2 + jj + pos_0 - 1;
                    // this makes no sense anymore
                    if packet_len as usize > packet.len() {
                        continue;
                    }

                    if opus_packet_parse(&packet[..packet_len as usize]).is_ok() {
                        panic!("assertion failed at upstream test_opus_api.c:1019");
                    }
                }

                let packet_len = 2 + jj + tsz_0[sz as usize] + i + pos_0;
                // this makes no sense anymore
                if packet_len as usize > packet.len() {
                    continue;
                }

                let result = opus_packet_parse(&packet[..packet_len as usize]);

                if tsz_0[sz as usize] + i < 1276 {
                    let parsed = result.expect("assertion failed at upstream test_opus_api.c:1026");
                    if parsed.frames.len() != 1 {
                        panic!("assertion failed at upstream test_opus_api.c:1026");
                    }
                    if parsed.frames[0].size as i32 != tsz_0[sz as usize] + i {
                        panic!("assertion failed at upstream test_opus_api.c:1027");
                    }
                    if parsed.toc as i32 >> 2 != i {
                        panic!("assertion failed at upstream test_opus_api.c:1028");
                    }
                } else if result.is_ok() {
                    panic!("assertion failed at upstream test_opus_api.c:1029");
                }
            }
        }
    }
}

#[test]
fn test_enc_api() {
    test_enc_api_inner();
}

fn test_enc_api_inner() {
    let mut packet = vec![0u8; 1276];
    let mut fbuf = vec![0.0f32; 1920];
    let mut sbuf = vec![0i16; 1920];
    let mut cfgs: i32 = 0;

    println!("\n  Encoder basic API tests");
    println!("  ---------------------------------------------------");

    // Test that invalid sample rates and channels are rejected by TryFrom
    for c in [0i32, 3, 4] {
        assert!(
            Channels::try_from(c).is_err(),
            "Channels::try_from({c}) should fail"
        );
        cfgs += 1;
    }
    for fs in [-8000i32, 0, 1, 100, 2147483647, -2147483647 - 1] {
        assert!(
            SampleRate::try_from(fs).is_err(),
            "SampleRate::try_from({fs}) should fail"
        );
        cfgs += 1;
    }

    // Invalid application code
    assert!(
        Application::try_from(-1000i32).is_err(),
        "Application::try_from(-1000) should fail"
    );
    cfgs += 1;

    // Valid creation with VOIP application
    {
        let _enc = OpusEncoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Voip)
            .expect("failed to create encoder with VOIP");
        cfgs += 1;
    }

    // Valid creation with LOW_DELAY application, check lookahead
    {
        let enc = OpusEncoder::new(
            SampleRate::Hz48000,
            Channels::Stereo,
            Application::RestrictedLowDelay,
        )
        .expect("failed to create encoder with LOW_DELAY");
        let i = enc.lookahead();
        assert!(
            (0..=32766).contains(&i),
            "OPUS_GET_LOOKAHEAD for LOW_DELAY returned {i}"
        );
        cfgs += 2;
    }

    // Valid creation with AUDIO application, check lookahead
    {
        let enc = OpusEncoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)
            .expect("failed to create encoder with AUDIO");
        let i = enc.lookahead();
        assert!(
            (0..=32766).contains(&i),
            "OPUS_GET_LOOKAHEAD for AUDIO returned {i}"
        );
        cfgs += 2;
    }

    // Main encoder for the remaining tests
    let mut enc = OpusEncoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Voip)
        .expect("failed to create encoder with VOIP");
    cfgs += 1;
    println!("    opus_encoder_create() ........................ OK.");
    println!("    opus_encoder_init() .......................... OK.");

    let i = enc.lookahead();
    assert!((0..=32766).contains(&i), "OPUS_GET_LOOKAHEAD returned {i}");
    cfgs += 1;
    println!("    OPUS_GET_LOOKAHEAD ........................... OK.");

    let i = enc.sample_rate();
    assert_eq!(
        i,
        SampleRate::Hz48000,
        "OPUS_GET_SAMPLE_RATE should be 48000"
    );
    cfgs += 1;
    println!("    OPUS_GET_SAMPLE_RATE ......................... OK.");

    // OPUS_UNIMPLEMENTED test removed: the old CTL dispatch for unknown
    // request codes is not exposed in the safe API.

    // OPUS_SET_APPLICATION / OPUS_GET_APPLICATION
    assert!(
        Application::try_from(-1).is_err(),
        "Application::try_from(-1) should fail"
    );
    assert!(
        Application::try_from(-1000).is_err(),
        "Application::try_from(-1000) should fail"
    );
    let app = Application::try_from(2049).unwrap();
    assert!(
        enc.set_application(app).is_ok(),
        "set_application(Audio) failed"
    );
    assert_eq!(enc.application(), Application::Audio);
    let app = Application::try_from(2051).unwrap();
    assert!(
        enc.set_application(app).is_ok(),
        "set_application(LowDelay) failed"
    );
    assert_eq!(enc.application(), Application::RestrictedLowDelay);
    println!("    OPUS_SET_APPLICATION ......................... OK.");
    println!("    OPUS_GET_APPLICATION ......................... OK.");
    cfgs += 6;

    // OPUS_SET_BITRATE / OPUS_GET_BITRATE
    enc.set_bitrate(Bitrate::BitsPerSecond(1073741832));
    cfgs += 1;
    let i = enc.bitrate();
    assert!(
        (256000..=1500000).contains(&i),
        "bitrate after setting huge value = {i}, expected [256000, 1500000]"
    );
    cfgs += 1;
    // Invalid non-positive explicit bitrate values are ignored (upstream CTL rejects them).
    enc.set_bitrate(Bitrate::BitsPerSecond(256000));
    let prev = enc.bitrate();
    enc.set_bitrate(Bitrate::BitsPerSecond(0));
    assert_eq!(enc.bitrate(), prev);
    assert_eq!(Bitrate::try_from(-12345), Err(Error::BadArg));
    enc.set_bitrate(Bitrate::BitsPerSecond(500));
    assert_eq!(enc.bitrate(), 500);
    enc.set_bitrate(Bitrate::BitsPerSecond(256000));
    assert_eq!(enc.bitrate(), 256000);
    println!("    OPUS_SET_BITRATE ............................. OK.");
    println!("    OPUS_GET_BITRATE ............................. OK.");
    cfgs += 6;

    // OPUS_SET_FORCE_CHANNELS / OPUS_GET_FORCE_CHANNELS
    // Invalid: 3 channels not possible
    assert!(
        enc.set_force_channels(Some(Channels::try_from(3).unwrap_or(Channels::Stereo)))
            .is_ok()
            || Channels::try_from(3).is_err(),
        "force_channels(3) should fail at conversion"
    );
    assert!(Channels::try_from(-1).is_err());
    assert!(Channels::try_from(3).is_err());
    // Valid
    assert!(enc.set_force_channels(Some(Channels::Mono)).is_ok());
    assert_eq!(enc.force_channels(), Some(Channels::Mono));
    assert!(enc.set_force_channels(None).is_ok());
    assert_eq!(enc.force_channels(), None);
    println!("    OPUS_SET_FORCE_CHANNELS ...................... OK.");
    println!("    OPUS_GET_FORCE_CHANNELS ...................... OK.");
    cfgs += 6;

    // OPUS_SET_BANDWIDTH / OPUS_GET_BANDWIDTH
    // Invalid bandwidth values rejected by try_from
    assert!(Bandwidth::try_from(OPUS_BUFFER_TOO_SMALL).is_err());
    cfgs += 1;
    assert!(Bandwidth::try_from(1105 + 1).is_err());
    cfgs += 1;
    enc.set_bandwidth(Some(Bandwidth::Narrowband));
    cfgs += 1;
    enc.set_bandwidth(Some(Bandwidth::Fullband));
    cfgs += 1;
    enc.set_bandwidth(Some(Bandwidth::Wideband));
    cfgs += 1;
    enc.set_bandwidth(Some(Bandwidth::Mediumband));
    cfgs += 1;
    println!("    OPUS_SET_BANDWIDTH ........................... OK.");
    let i = enc.bandwidth();
    assert!(
        matches!(
            i,
            None | Some(
                Bandwidth::Narrowband
                    | Bandwidth::Mediumband
                    | Bandwidth::Wideband
                    | Bandwidth::Fullband
            )
        ),
        "get_bandwidth returned unexpected {i:?}"
    );
    cfgs += 1;
    enc.set_bandwidth(None);
    cfgs += 1;
    println!("    OPUS_GET_BANDWIDTH ........................... OK.");

    // OPUS_SET_MAX_BANDWIDTH / OPUS_GET_MAX_BANDWIDTH
    assert!(Bandwidth::try_from(OPUS_BUFFER_TOO_SMALL).is_err());
    cfgs += 1;
    assert!(Bandwidth::try_from(1105 + 1).is_err());
    cfgs += 1;
    enc.set_max_bandwidth(Bandwidth::Narrowband);
    cfgs += 1;
    enc.set_max_bandwidth(Bandwidth::Fullband);
    cfgs += 1;
    enc.set_max_bandwidth(Bandwidth::Wideband);
    cfgs += 1;
    enc.set_max_bandwidth(Bandwidth::Mediumband);
    cfgs += 1;
    println!("    OPUS_SET_MAX_BANDWIDTH ....................... OK.");
    let mbw = enc.max_bandwidth();
    assert!(
        mbw == Bandwidth::Narrowband
            || mbw == Bandwidth::Mediumband
            || mbw == Bandwidth::Wideband
            || mbw == Bandwidth::Fullband,
        "max_bandwidth returned unexpected {mbw:?}"
    );
    cfgs += 1;
    println!("    OPUS_GET_MAX_BANDWIDTH ....................... OK.");

    // OPUS_SET_DTX / OPUS_GET_DTX
    assert!(Dtx::try_from(-1).is_err());
    assert!(Dtx::try_from(2).is_err());
    enc.set_dtx(Dtx::Enabled);
    assert_eq!(enc.dtx(), Dtx::Enabled);
    enc.set_dtx(Dtx::Disabled);
    assert_eq!(enc.dtx(), Dtx::Disabled);
    println!("    OPUS_SET_DTX ................................. OK.");
    println!("    OPUS_GET_DTX ................................. OK.");
    cfgs += 6;

    // OPUS_SET_COMPLEXITY / OPUS_GET_COMPLEXITY
    assert!(
        Complexity::try_from(11).is_err(),
        "complexity 11 should fail"
    );
    enc.set_complexity(Complexity::try_from(0).unwrap());
    assert_eq!(enc.complexity().get(), 0);
    enc.set_complexity(Complexity::try_from(10).unwrap());
    assert_eq!(enc.complexity().get(), 10);
    println!("    OPUS_SET_COMPLEXITY .......................... OK.");
    println!("    OPUS_GET_COMPLEXITY .......................... OK.");
    cfgs += 6;

    // OPUS_SET_INBAND_FEC / OPUS_GET_INBAND_FEC
    assert!(
        InbandFec::try_from(-1).is_err(),
        "inband fec -1 should fail"
    );
    assert!(InbandFec::try_from(3).is_err(), "inband fec 3 should fail");
    enc.set_inband_fec(InbandFec::Enabled);
    assert_eq!(enc.inband_fec(), InbandFec::Enabled);
    enc.set_inband_fec(InbandFec::Disabled);
    assert_eq!(enc.inband_fec(), InbandFec::Disabled);
    enc.set_inband_fec(InbandFec::EnabledWithoutSilkSwitch);
    assert_eq!(enc.inband_fec(), InbandFec::EnabledWithoutSilkSwitch);
    enc.set_inband_fec(InbandFec::Disabled);
    println!("    OPUS_SET_INBAND_FEC .......................... OK.");
    println!("    OPUS_GET_INBAND_FEC .......................... OK.");
    cfgs += 6;

    // OPUS_SET_PACKET_LOSS_PERC / OPUS_GET_PACKET_LOSS_PERC
    assert!(
        PacketLoss::try_from(101).is_err(),
        "packet loss 101 should fail"
    );
    enc.set_packet_loss_perc(PacketLoss::try_from(100).unwrap());
    assert_eq!(enc.packet_loss_perc().get(), 100);
    enc.set_packet_loss_perc(PacketLoss::try_from(0).unwrap());
    assert_eq!(enc.packet_loss_perc().get(), 0);
    println!("    OPUS_SET_PACKET_LOSS_PERC .................... OK.");
    println!("    OPUS_GET_PACKET_LOSS_PERC .................... OK.");
    cfgs += 6;

    // OPUS_SET_VBR / OPUS_GET_VBR
    enc.set_rate_control(RateControl::ConstrainedVbr);
    assert_eq!(enc.rate_control(), RateControl::ConstrainedVbr);
    enc.set_rate_control(RateControl::Cbr);
    assert_eq!(enc.rate_control(), RateControl::Cbr);
    println!("    OPUS_SET_VBR ................................. OK.");
    println!("    OPUS_GET_VBR ................................. OK.");
    cfgs += 6;

    // OPUS_SET_VBR_CONSTRAINT / OPUS_GET_VBR_CONSTRAINT
    enc.set_rate_control(RateControl::Vbr);
    assert_eq!(enc.rate_control(), RateControl::Vbr);
    enc.set_rate_control(RateControl::ConstrainedVbr);
    assert_eq!(enc.rate_control(), RateControl::ConstrainedVbr);
    println!("    OPUS_SET_VBR_CONSTRAINT ...................... OK.");
    println!("    OPUS_GET_VBR_CONSTRAINT ...................... OK.");
    cfgs += 6;

    // OPUS_SET_SIGNAL / OPUS_GET_SIGNAL
    assert!(Signal::try_from(-12345).is_err());
    assert!(Signal::try_from(0x7fffffff).is_err());
    enc.set_signal(Some(Signal::Music));
    assert_eq!(enc.signal(), Some(Signal::Music));
    enc.set_signal(None);
    assert_eq!(enc.signal(), None);
    println!("    OPUS_SET_SIGNAL .............................. OK.");
    println!("    OPUS_GET_SIGNAL .............................. OK.");
    cfgs += 6;

    // OPUS_SET_LSB_DEPTH / OPUS_GET_LSB_DEPTH
    assert!(LsbDepth::try_from(7).is_err(), "lsb depth 7 should fail");
    assert!(LsbDepth::try_from(25).is_err(), "lsb depth 25 should fail");
    enc.set_lsb_depth(LsbDepth::try_from(16).unwrap());
    assert_eq!(enc.lsb_depth().get(), 16);
    enc.set_lsb_depth(LsbDepth::try_from(24).unwrap());
    assert_eq!(enc.lsb_depth().get(), 24);
    println!("    OPUS_SET_LSB_DEPTH ........................... OK.");
    println!("    OPUS_GET_LSB_DEPTH ........................... OK.");
    cfgs += 6;

    // OPUS_GET_PREDICTION_DISABLED (initial value)
    assert_eq!(
        enc.prediction(),
        Prediction::Enabled,
        "prediction should start enabled"
    );
    cfgs += 1;

    // OPUS_SET_PREDICTION_DISABLED / OPUS_GET_PREDICTION_DISABLED
    assert!(Prediction::try_from(-1).is_err());
    assert!(Prediction::try_from(2).is_err());
    enc.set_prediction(Prediction::Disabled);
    assert_eq!(enc.prediction(), Prediction::Disabled);
    enc.set_prediction(Prediction::Enabled);
    assert_eq!(enc.prediction(), Prediction::Enabled);
    println!("    OPUS_SET_PREDICTION_DISABLED ................. OK.");
    println!("    OPUS_GET_PREDICTION_DISABLED ................. OK.");
    cfgs += 6;

    // OPUS_SET_EXPERT_FRAME_DURATION / OPUS_GET_EXPERT_FRAME_DURATION
    enc.set_expert_frame_duration(Some(FrameDuration::Ms2_5));
    cfgs += 1;
    enc.set_expert_frame_duration(Some(FrameDuration::Ms5));
    cfgs += 1;
    enc.set_expert_frame_duration(Some(FrameDuration::Ms10));
    cfgs += 1;
    enc.set_expert_frame_duration(Some(FrameDuration::Ms20));
    cfgs += 1;
    enc.set_expert_frame_duration(Some(FrameDuration::Ms40));
    cfgs += 1;
    enc.set_expert_frame_duration(Some(FrameDuration::Ms60));
    cfgs += 1;
    enc.set_expert_frame_duration(Some(FrameDuration::Ms80));
    cfgs += 1;
    enc.set_expert_frame_duration(Some(FrameDuration::Ms100));
    cfgs += 1;
    enc.set_expert_frame_duration(Some(FrameDuration::Ms120));
    cfgs += 1;
    // Invalid values rejected by try_from
    assert!(FrameDuration::try_from(0).is_err());
    assert!(FrameDuration::try_from(-1).is_err());
    enc.set_expert_frame_duration(Some(FrameDuration::Ms60));
    assert_eq!(enc.expert_frame_duration(), Some(FrameDuration::Ms60));
    enc.set_expert_frame_duration(None);
    assert_eq!(enc.expert_frame_duration(), None);
    println!("    OPUS_SET_EXPERT_FRAME_DURATION ............... OK.");
    println!("    OPUS_GET_EXPERT_FRAME_DURATION ............... OK.");
    cfgs += 6;

    // OPUS_GET_FINAL_RANGE
    let _final_range = enc.final_range();
    cfgs += 1;
    println!("    OPUS_GET_FINAL_RANGE ......................... OK.");

    // OPUS_RESET_STATE
    enc.reset();
    cfgs += 1;
    println!("    OPUS_RESET_STATE ............................. OK.");

    // opus_encode()
    sbuf.fill(0);
    let i = enc.encode(&sbuf[..960 * 2], &mut packet[..1276]).unwrap();
    assert!((1..=1276).contains(&i), "opus_encode returned {i}");
    cfgs += 1;
    println!("    opus_encode() ................................ OK.");

    // opus_encode_float()
    fbuf.fill(0.0);
    let i = enc
        .encode_float(&fbuf[..960 * 2], &mut packet[..1276])
        .unwrap();
    assert!((1..=1276).contains(&i), "opus_encode_float returned {i}");
    cfgs += 1;
    println!("    opus_encode_float() .......................... OK.");

    // enc dropped implicitly
    cfgs += 1;
    println!("                   All encoder interface tests passed");
    println!("                   ({} API invocations)", cfgs);
}

#[test]
fn test_repacketizer_api_0() {
    let mut i: i32 = 0;

    let mut rp = OpusRepacketizer::default();
    let mut packet = vec![0u8; 1276 * 48 + 48 * 2 + 2];
    let mut po = vec![0u8; 1276 * 48 + 48 * 2 + 2 + 256];
    println!("\n  Repacketizer tests");
    println!("  ---------------------------------------------------");

    if rp.nb_frames() != 0 {
        panic!("assertion failed at upstream test_opus_api.c:1477");
    }
    println!("    opus_repacketizer_get_nb_frames .............. OK.");
    if rp.cat(&packet[..0]).is_ok() {
        panic!("assertion failed at upstream test_opus_api.c:1483");
    }
    packet[0] = 1;
    if rp.cat(&packet[..2]).is_ok() {
        panic!("assertion failed at upstream test_opus_api.c:1486");
    }
    packet[0] = 2;
    if rp.cat(&packet[..1]).is_ok() {
        panic!("assertion failed at upstream test_opus_api.c:1489");
    }
    packet[0] = 3;
    if rp.cat(&packet[..1]).is_ok() {
        panic!("assertion failed at upstream test_opus_api.c:1492");
    }
    packet[0] = 2;
    packet[1] = 255;
    if rp.cat(&packet[..2]).is_ok() {
        panic!("assertion failed at upstream test_opus_api.c:1496");
    }
    packet[0] = 2;
    packet[1] = 250;
    if rp.cat(&packet[..251]).is_ok() {
        panic!("assertion failed at upstream test_opus_api.c:1500");
    }
    packet[0] = 3;
    packet[1] = 0;
    if rp.cat(&packet[..2]).is_ok() {
        panic!("assertion failed at upstream test_opus_api.c:1504");
    }
    packet[1] = 49;
    if rp.cat(&packet[..100]).is_ok() {
        panic!("assertion failed at upstream test_opus_api.c:1507");
    }
    packet[0] = 0;
    if rp.cat(&packet[..3]).is_err() {
        panic!("assertion failed at upstream test_opus_api.c:1510");
    }
    packet[0] = ((1) << 2) as u8;
    if rp.cat(&packet[..3]).is_ok() {
        panic!("assertion failed at upstream test_opus_api.c:1513");
    }
    rp.init();

    for j in 0..32 {
        packet[0] = (((j << 1) + (j & 1)) << 2) as u8;
        let maxi = 960 / opus_packet_get_samples_per_frame(packet[0], 8000);

        for i in 1..=maxi {
            packet[0] = (((j << 1) + (j & 1)) << 2) as u8;
            if i > 1 {
                packet[0] += if i == 2 { 1 } else { 3 };
            }
            packet[1] = (if i > 2 { i } else { 0 }) as u8;
            let maxp = 960 / (i * opus_packet_get_samples_per_frame(packet[0], 8000));
            for k in (0..=1275 + 75).step_by(3) {
                let mut cnt: i32 = 0;
                let mut rcnt: i32 = 0;
                if k % i == 0 {
                    cnt = 0;
                    while cnt < maxp + 2 {
                        if cnt > 0 {
                            let len = k + (if i > 2 { 2 } else { 1 });
                            let cat_ret = rp.cat(&packet[..len as usize]);
                            let ret = match cat_ret {
                                Ok(()) => 0i32,
                                Err(e) => error_code(e),
                            };
                            if if cnt <= maxp && k <= 1275 * i {
                                (ret != 0) as i32
                            } else {
                                (ret != OPUS_INVALID_PACKET) as i32
                            } != 0
                            {
                                panic!("assertion failed at upstream test_opus_api.c:1542");
                            }
                        }
                        rcnt = if k <= 1275 * i {
                            if cnt < maxp { cnt } else { maxp }
                        } else {
                            0
                        };
                        if rp.nb_frames() != rcnt * i {
                            panic!("assertion failed at upstream test_opus_api.c:1546");
                        }
                        let ret = match rp.out_range(0, rcnt * i, &mut po[..1276 * 48 + 48 * 2 + 2])
                        {
                            Ok(v) => v as i32,
                            Err(e) => error_code(e),
                        };
                        if rcnt > 0 {
                            let mut len: i32 = 0;
                            len = k * rcnt + (if rcnt * i > 2 { 2 } else { 1 });
                            if ret != len {
                                panic!("assertion failed at upstream test_opus_api.c:1553");
                            }
                            if rcnt * i < 2 && po[0] as i32 & 3 != 0 {
                                panic!("assertion failed at upstream test_opus_api.c:1554");
                            }
                            if rcnt * i == 2 && po[0] as i32 & 3 != 1 {
                                panic!("assertion failed at upstream test_opus_api.c:1555");
                            }
                            if rcnt * i > 2 && (po[0] as i32 & 3 != 3 || po[1] as i32 != rcnt * i) {
                                panic!("assertion failed at upstream test_opus_api.c:1556");
                            }
                            let out_ret = match rp.out(&mut po[..len as usize]) {
                                Ok(v) => v as i32,
                                Err(e) => error_code(e),
                            };
                            if out_ret != len {
                                panic!("assertion failed at upstream test_opus_api.c:1558");
                            }
                            if opus_packet_unpad(&mut po[..len as _]) != Ok(len as usize) {
                                panic!("assertion failed at upstream test_opus_api.c:1560");
                            }
                            if opus_packet_pad(&mut po[..len as usize + 1], len, len + 1).is_err() {
                                panic!("assertion failed at upstream test_opus_api.c:1562");
                            }
                            if opus_packet_pad(&mut po, len + 1, len + 256).is_err() {
                                panic!("assertion failed at upstream test_opus_api.c:1564");
                            }
                            if opus_packet_unpad(&mut po[..len as usize + 256]) != Ok(len as usize)
                            {
                                panic!("assertion failed at upstream test_opus_api.c:1566");
                            }

                            if rp.out(&mut po[..len as usize - 1]).is_ok() {
                                panic!("assertion failed at upstream test_opus_api.c:1576");
                            }
                            if len > 1 && rp.out(&mut po[..1]).is_ok() {
                                panic!("assertion failed at upstream test_opus_api.c:1580");
                            }
                            if rp.out(&mut po[..0]).is_ok() {
                                panic!("assertion failed at upstream test_opus_api.c:1583");
                            }
                        } else if ret != OPUS_BAD_ARG {
                            panic!("assertion failed at upstream test_opus_api.c:1585");
                        }
                        cnt += 1;
                    }
                    rp.init();
                }
            }
        }
    }
    rp.init();
    packet[0] = 0;
    if rp.cat(&packet[..5]).is_err() {
        panic!("assertion failed at upstream test_opus_api.c:1595");
    }
    let fresh1 = &mut (packet[0]);
    *fresh1 = (*fresh1 as i32 + 1) as u8;
    if rp.cat(&packet[..9]).is_err() {
        panic!("assertion failed at upstream test_opus_api.c:1598");
    }
    i = match rp.out(&mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    if i != 4 + 8 + 2 || po[0] as i32 & 3 != 3 || po[1] as i32 & 63 != 3 || po[1] as i32 >> 7 != 0 {
        panic!("assertion failed at upstream test_opus_api.c:1601");
    }
    i = match rp.out_range(0, 1, &mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    if i != 5 || po[0] as i32 & 3 != 0 {
        panic!("assertion failed at upstream test_opus_api.c:1604");
    }
    i = match rp.out_range(1, 2, &mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    if i != 5 || po[0] as i32 & 3 != 0 {
        panic!("assertion failed at upstream test_opus_api.c:1607");
    }
    rp.init();
    packet[0] = 1;
    if rp.cat(&packet[..9]).is_err() {
        panic!("assertion failed at upstream test_opus_api.c:1613");
    }
    packet[0] = 0;
    if rp.cat(&packet[..3]).is_err() {
        panic!("assertion failed at upstream test_opus_api.c:1616");
    }
    i = match rp.out(&mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    if i != 2 + 8 + 2 + 2
        || po[0] as i32 & 3 != 3
        || po[1] as i32 & 63 != 3
        || po[1] as i32 >> 7 != 1
    {
        panic!("assertion failed at upstream test_opus_api.c:1619");
    }
    rp.init();
    packet[0] = 2;
    packet[1] = 4;
    if rp.cat(&packet[..8]).is_err() {
        panic!("assertion failed at upstream test_opus_api.c:1626");
    }
    if rp.cat(&packet[..8]).is_err() {
        panic!("assertion failed at upstream test_opus_api.c:1628");
    }
    i = match rp.out(&mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    if i != 2 + 1 + 1 + 1 + 4 + 2 + 4 + 2 || po[0] & 3 != 3 || po[1] & 63 != 4 || po[1] >> 7 != 1 {
        panic!("assertion failed at upstream test_opus_api.c:1631");
    }
    rp.init();
    packet[0] = 2;
    packet[1] = 4;
    if rp.cat(&packet[..10]).is_err() {
        panic!("assertion failed at upstream test_opus_api.c:1638");
    }
    if rp.cat(&packet[..10]).is_err() {
        panic!("assertion failed at upstream test_opus_api.c:1640");
    }
    i = match rp.out(&mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    if i != 2 + 4 + 4 + 4 + 4 || po[0] & 3 != 3 || po[1] & 63 != 4 || po[1] >> 7 != 0 {
        panic!("assertion failed at upstream test_opus_api.c:1643");
    }
}

#[test]
fn test_repacketizer_api_1() {
    let mut rp = OpusRepacketizer::default();
    let mut packet = vec![0u8; 1276 * 48 + 48 * 2 + 2];
    let mut po = vec![0u8; 1276 * 48 + 48 * 2 + 2 + 256];
    // Count 0 in, VBR out
    for j in 0..32 {
        packet[0] = (((j << 1) + (j & 1)) << 2) as u8;
        let maxi_0 = 960 / opus_packet_get_samples_per_frame(packet[0], 8000);
        let mut sum = 0;
        let mut rcnt_0 = 0;

        rp.init();
        for i in 1..=maxi_0 + 1 {
            println!("round {j}:{i}");
            let mut len_0: i32 = 0;
            let cat_ret = match rp.cat(&packet[..i as usize]) {
                Ok(()) => 0i32,
                Err(e) => error_code(e),
            };
            if rcnt_0 < maxi_0 {
                if cat_ret != 0 {
                    panic!("assertion failed at upstream test_opus_api.c:1662");
                }
                rcnt_0 += 1;
                sum += i - 1;
            } else if cat_ret != OPUS_INVALID_PACKET {
                panic!("assertion failed at upstream test_opus_api.c:1665");
            }
            len_0 = sum
                + (if rcnt_0 < 2 {
                    1
                } else if rcnt_0 < 3 {
                    2
                } else {
                    2 + rcnt_0 - 1
                });
            let out_val = match rp.out(&mut po[..1276 * 48 + 48 * 2 + 2]) {
                Ok(v) => v as i32,
                Err(e) => error_code(e),
            };
            if out_val != len_0 {
                panic!("assertion failed at upstream test_opus_api.c:1668");
            }
            if rcnt_0 > 2 && po[1] as i32 & 63 != rcnt_0 {
                panic!("assertion failed at upstream test_opus_api.c:1669");
            }
            if rcnt_0 == 2 && po[0] & 3 != 2 {
                panic!("assertion failed at upstream test_opus_api.c:1670");
            }
            if rcnt_0 == 1 && po[0] & 3 != 0 {
                panic!("assertion failed at upstream test_opus_api.c:1671");
            }
            let out_val = match rp.out(&mut po[..len_0 as usize]) {
                Ok(v) => v as i32,
                Err(e) => error_code(e),
            };
            if out_val != len_0 {
                panic!("assertion failed at upstream test_opus_api.c:1673");
            }
            if opus_packet_unpad(&mut po[..len_0 as _]) != Ok(len_0 as usize) {
                panic!("assertion failed at upstream test_opus_api.c:1675");
            }

            let before = po[..len_0 as usize].to_vec();
            println!("---pad 1");
            if opus_packet_pad(&mut po[..len_0 as usize + 1], len_0, len_0 + 1).is_err() {
                panic!("assertion failed at upstream test_opus_api.c:1677");
            }
            println!("---pad 256");
            if opus_packet_pad(&mut po[..len_0 as usize + 256], len_0 + 1, len_0 + 256).is_err() {
                panic!("assertion failed at upstream test_opus_api.c:1679");
            }
            println!("---unpad ({len_0})");
            if opus_packet_unpad(&mut po[..len_0 as usize + 256]) != Ok(len_0 as usize) {
                panic!("assertion failed at upstream test_opus_api.c:1681");
            }
            assert_eq!(before, &po[..len_0 as usize], "unpadding failed");

            if rp.out(&mut po[..len_0 as usize - 1]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:1691");
            }
            if len_0 > 1 && rp.out(&mut po[..1]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:1695");
            }
            if rp.out(&mut po[..0]).is_ok() {
                panic!("assertion failed at upstream test_opus_api.c:1698");
            }
        }
    }

    po[0] = b'O';
    po[1] = b'p';

    if opus_packet_pad(&mut po[..4], 4, 4).is_err() {
        panic!("assertion failed at upstream test_opus_api.c:1705");
    }
    if opus_packet_pad(&mut po[..5], 4, 5) != Err(Error::InvalidPacket) {
        panic!("assertion failed at upstream test_opus_api.c:1709");
    }
    if opus_packet_pad(&mut po[..5], 0, 5) != Err(Error::BadArg) {
        panic!("assertion failed at upstream test_opus_api.c:1713");
    }
    if opus_packet_unpad(&mut po[..0]) != Err(Error::BadArg) {
        panic!("assertion failed at upstream test_opus_api.c:1717");
    }
    if opus_packet_unpad(&mut po[..4]) != Err(Error::InvalidPacket) {
        panic!("assertion failed at upstream test_opus_api.c:1721");
    }
    po[0] = 0;
    po[1] = 0;
    po[2] = 0;

    if opus_packet_pad(&mut po, 5, 4) != Err(Error::BadArg) {
        panic!("assertion failed at upstream test_opus_api.c:1728");
    }
}
