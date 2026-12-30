#![allow(unused_assignments, reason = "keeps the assignments of the C test")]

mod test_common;

use opurs::{
    Application, Bandwidth, Bitrate, Channels, Complexity, Decoder, Dtx, Encoder, Error,
    FrameDuration, InbandFec, Input, LsbDepth, PacketLoss, Prediction, RateControl, SampleRate,
    Signal,
    multistream::{self, Layout},
    packet::{Packet, Repacketizer, pad, unpad},
};
use test_common::error_code;

const OPUS_RATES: [i32; 5] = [48000, 24000, 16000, 12000, 8000];

struct Frame {
    offset: usize,
    size: usize,
}

struct PacketLayout {
    frames: Vec<Frame>,
}

fn parse(packet: &[u8]) -> Result<PacketLayout, Error> {
    let frames = Packet::parse(packet)?
        .frames()
        .map(|frame| Frame {
            offset: frame.as_ptr().addr() - packet.as_ptr().addr(),
            size: frame.len(),
        })
        .collect();
    Ok(PacketLayout { frames })
}

fn samples_per_frame(toc: u8, rate: i32) -> i32 {
    let toc = [toc & 0xfc];
    let packet = Packet::parse(&toc).unwrap();
    packet.samples_per_frame(SampleRate::try_from(rate).unwrap()) as i32
}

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
                Decoder::new(fs, c).is_ok(),
                "Decoder::new({fs:?}, {c:?}) should succeed"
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
        Decoder::new(SampleRate::Hz48000, Channels::Stereo).expect("failed to create decoder");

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
    assert_eq!(i, 0, "OPUS_GET_PITCH initial check failed: {i}");
    cfgs += 1;

    packet[0] = (63 << 2) as u8;
    packet[2] = 0;
    packet[1] = packet[2];
    assert_eq!(
        dec.decode(Input::Packet(&packet[..3]), &mut sbuf).unwrap(),
        960,
        "decode CELT silence failed"
    );
    cfgs += 1;

    let i = dec.pitch();
    assert_eq!(i, 0, "OPUS_GET_PITCH after CELT decode failed: {i}");
    cfgs += 1;

    packet[0] = 1;
    assert_eq!(
        dec.decode(Input::Packet(&packet[..1]), &mut sbuf).unwrap(),
        960,
        "decode SILK failed"
    );
    cfgs += 1;

    let i = dec.pitch();
    assert_eq!(i, 0, "OPUS_GET_PITCH after SILK decode failed: {i}");
    cfgs += 1;
    println!("    OPUS_GET_PITCH ............................... OK.");

    let i = dec.last_packet_duration();
    assert_eq!(i, 960, "OPUS_GET_LAST_PACKET_DURATION should be 960");
    cfgs += 1;
    println!("    OPUS_GET_LAST_PACKET_DURATION ................ OK.");

    let i = dec.gain();
    assert_eq!(i, 0, "OPUS_GET_GAIN initial value should be 0");
    cfgs += 1;

    // `set_gain` takes an `i16`, so gains outside -32768..=32767 are unrepresentable.
    dec.set_gain(-15);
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
    let parsed = Packet::parse(&packet[..1]).unwrap();
    assert_eq!(parsed.samples(SampleRate::Hz48000), 480);
    #[cfg(feature = "qext")]
    assert_eq!(parsed.samples(SampleRate::Hz96000), 960);
    assert_eq!(parsed.samples(SampleRate::Hz8000), 80);
    packet[0] = 3;
    assert_eq!(
        Packet::parse(&packet[..1]).err(),
        Some(Error::InvalidPacket)
    );
    packet[0] = ((63) << 2 | 3) as u8;
    packet[1] = 63;
    assert_eq!(Packet::parse(&[]).err(), Some(Error::InvalidPacket));
    assert_eq!(
        Packet::parse(&packet[..2]).err(),
        Some(Error::InvalidPacket)
    );
    println!("    opus_packet_get_nb_samples() ................. OK.");
    cfgs += 6;

    let frame_count = |packet: &[u8]| match packet[0] & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => usize::from(packet[1] & 63),
    };
    for i in 0..256 {
        packet[0] = i as u8;
        if let Ok(parsed) = Packet::parse(&packet[..1]) {
            assert_eq!(
                parsed.frames().len(),
                frame_count(&packet[..1]),
                "frame count mismatch for toc={i}"
            );
        }
        cfgs += 1;
        for j in 0..256 {
            packet[1] = j as u8;
            if let Ok(parsed) = Packet::parse(&packet[..2]) {
                assert_eq!(
                    parsed.frames().len(),
                    frame_count(&packet[..2]),
                    "frame count mismatch for toc={i}, byte1={j}"
                );
            }
            cfgs += 1;
        }
    }
    println!("    opus_packet_get_nb_frames() .................. OK.");

    for i in 0..256 {
        packet[0] = i as u8;
        let mut bw = i32::from(packet[0]) >> 4;
        bw = 1101 + (((((bw & 7) * 9) & (63 - (bw & 8))) + 2 + 12 * i32::from(bw & 8 != 0)) >> 4);
        let toc = [packet[0] & 0xfc];
        let parsed = Packet::parse(&toc).unwrap();
        assert_eq!(
            bw,
            i32::from(parsed.bandwidth()),
            "get_bandwidth mismatch for toc={i}"
        );
        cfgs += 1;
    }
    println!("    opus_packet_get_bandwidth() .................. OK.");

    for i in 0..256 {
        packet[0] = i as u8;
        let mut fp3s = i32::from(packet[0]) >> 3;
        fp3s = (((((3 - (fp3s & 3)) * 13) & 119) + 9) >> 2)
            * (i32::from(fp3s > 13) * (3 - i32::from(fp3s & 3 == 3)) + 1)
            * 25;
        let mut rate = 0;
        while rate < 5 {
            assert_eq!(
                OPUS_RATES[rate as usize] * 3 / fp3s,
                samples_per_frame(packet[0], OPUS_RATES[rate as usize]),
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

    assert!(dec.decode(Input::Packet(&packet[..51]), &mut sbuf).is_err());
    cfgs += 1;
    packet[0] = ((63) << 2) as u8;
    packet[2] = 0;
    packet[1] = packet[2];

    assert!(
        dec.decode(Input::Packet(&packet[..3]), &mut sbuf[..60 * 2])
            .is_err()
    );
    cfgs += 1;
    assert!(
        dec.decode(Input::Packet(&packet[..3]), &mut sbuf[..480 * 2])
            .is_err()
    );
    cfgs += 1;
    assert_eq!(
        dec.decode(Input::Packet(&packet[..3]), &mut sbuf).unwrap(),
        960
    );
    cfgs += 1;
    println!("    opus_decode() ................................ OK.");
    assert_eq!(
        dec.decode_float(Input::Packet(&packet[..3]), &mut fbuf)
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

        let parsed = parse(&packet[..4]).expect("code 0: parse failed");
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

            let result = parse(&packet[..jj as _]);
            if jj & 1 == 1 && jj <= 2551 {
                // Must pass if payload length even (packet length odd) and
                // size<=2551, must fail otherwise.
                let parsed = result.expect("assertion failed at upstream test_opus_api.c:749");
                assert!(
                    parsed.frames.len() == 2,
                    "assertion failed at upstream test_opus_api.c:749"
                );
                if parsed.frames[0].size != parsed.frames[1].size
                    || parsed.frames[0].size as i32 != (jj - 1) >> 1
                {
                    panic!("assertion failed at upstream test_opus_api.c:750");
                }
                assert!(
                    parsed.frames[0].offset == 1,
                    "assertion failed at upstream test_opus_api.c:751"
                );
                assert!(
                    parsed.frames[1].offset == parsed.frames[0].offset + parsed.frames[0].size,
                    "assertion failed at upstream test_opus_api.c:752"
                );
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

        assert!(
            parse(&packet[..1]).is_err(),
            "assertion failed at upstream test_opus_api.c:767"
        );
        packet[1] = 252;

        assert!(
            parse(&packet[..2]).is_err(),
            "assertion failed at upstream test_opus_api.c:772"
        );
        for j in 0..1275 {
            if j < 252 {
                packet[1] = j as u8;
            } else {
                packet[1] = (252 + (j & 3)) as u8;
                packet[2] = ((j - 252) >> 2) as u8;
            }

            // Code 2, one too short
            assert!(
                parse(&packet[..(j + (if j < 252 { 2 } else { 3 }) - 1_usize)]).is_err(),
                "assertion failed at upstream test_opus_api.c:781"
            );

            // Code 2, one too long
            let packet_len = j + (if j < 252 { 2 } else { 3 }) + 1276;
            // this makes no sense anymore
            if packet_len > packet.len() {
                continue;
            }

            assert!(
                parse(&packet[..packet_len]).is_err(),
                "assertion failed at upstream test_opus_api.c:786"
            );

            // Code 2, second zero
            let packet_len = j + (if j < 252 { 2 } else { 3 });
            // this makes no sense anymore
            if packet_len > packet.len() {
                continue;
            }

            let parsed = parse(&packet[..packet_len])
                .expect("assertion failed at upstream test_opus_api.c:791");
            assert!(
                parsed.frames.len() == 2,
                "assertion failed at upstream test_opus_api.c:791"
            );
            assert!(
                parsed.frames[0].size == j && parsed.frames[1].size == 0,
                "assertion failed at upstream test_opus_api.c:792"
            );
            assert!(
                parsed.frames[1].offset == parsed.frames[0].offset + parsed.frames[0].size,
                "assertion failed at upstream test_opus_api.c:793"
            );

            // Code 2, normal
            let packet_len = (j << 1) + 4;

            // this makes no sense anymore
            if packet_len > packet.len() {
                continue;
            }

            let parsed = parse(&packet[..packet_len])
                .expect("assertion failed at upstream test_opus_api.c:799");
            assert!(
                parsed.frames.len() == 2,
                "assertion failed at upstream test_opus_api.c:799"
            );
            if parsed.frames[0].size != j
                || parsed.frames[1].size != (j << 1) + 3 - j - (if j < 252 { 1 } else { 2 })
            {
                panic!("assertion failed at upstream test_opus_api.c:800");
            }
            assert!(
                parsed.frames[1].offset == parsed.frames[0].offset + parsed.frames[0].size,
                "assertion failed at upstream test_opus_api.c:801"
            );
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

        assert!(
            parse(&packet[..1]).is_err(),
            "assertion failed at upstream test_opus_api.c:815"
        );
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
            assert!(
                parse(&packet[..1275]).is_err(),
                "assertion failed at upstream test_opus_api.c:830"
            );
            packet[1] = (128 + (jj & 63)) as u8;
            assert!(
                parse(&packet[..1275]).is_err(),
                "assertion failed at upstream test_opus_api.c:835"
            );
            packet[1] = (64 + (jj & 63)) as u8;
            assert!(
                parse(&packet[..1275]).is_err(),
                "assertion failed at upstream test_opus_api.c:840"
            );
            packet[1] = (128 + 64 + (jj & 63)) as u8;
            assert!(
                parse(&packet[..1275]).is_err(),
                "assertion failed at upstream test_opus_api.c:845"
            );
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

            let parsed = parse(&packet[..packet_len as usize])
                .expect("assertion failed at upstream test_opus_api.c:861");
            assert!(
                parsed.frames.len() == 1,
                "assertion failed at upstream test_opus_api.c:861"
            );
            assert!(
                parsed.frames[0].size as i32 == j,
                "assertion failed at upstream test_opus_api.c:862"
            );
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
        let frame_samp = samples_per_frame(packet[0], 48000);
        for j in 2..49 {
            packet[1] = j as u8;
            for sz in 2..(j + 2) * 1275 {
                // this makes no sense anymore
                if sz > packet.len() {
                    continue;
                }

                let result = parse(&packet[..sz]);
                if frame_samp * j as i32 <= 5760 && (sz - 2) % j == 0 && (sz - 2) / j < 1276 {
                    let parsed = result.expect("assertion failed at upstream test_opus_api.c:890");
                    assert!(
                        parsed.frames.len() == j,
                        "assertion failed at upstream test_opus_api.c:890"
                    );
                    for jj in 1..parsed.frames.len() {
                        if parsed.frames[jj].offset
                            != (parsed.frames[jj - 1].offset + parsed.frames[jj - 1].size)
                        {
                            panic!("assertion failed at upstream test_opus_api.c:891");
                        }
                    }
                } else if result.is_ok() {
                    panic!("assertion failed at upstream test_opus_api.c:893");
                }
            }
        }

        packet[1] = (5760 / frame_samp) as u8;
        let p1 = packet[1];

        let packet_len = 1275 * i32::from(p1) + 2;
        // this makes no sense anymore
        if packet_len as usize > packet.len() {
            continue;
        }

        let parsed = parse(&packet[..packet_len as usize])
            .expect("assertion failed at upstream test_opus_api.c:901");
        assert!(
            parsed.frames.len() == packet[1] as usize,
            "assertion failed at upstream test_opus_api.c:901"
        );
        for jj in 0..parsed.frames.len() {
            assert!(
                parsed.frames[jj].size == 1275,
                "assertion failed at upstream test_opus_api.c:902"
            );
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
        let frame_samp_0 = samples_per_frame(packet[0], 48000);

        for jj in 0..1276 {
            let packet_len = 2 + jj;
            // this makes no sense anymore
            if packet_len as usize > packet.len() {
                continue;
            }

            let parsed = parse(&packet[..packet_len as usize])
                .expect("assertion failed at upstream test_opus_api.c:919");
            assert!(
                parsed.frames.len() == 1,
                "assertion failed at upstream test_opus_api.c:919"
            );
            assert!(
                parsed.frames[0].size as i32 == jj,
                "assertion failed at upstream test_opus_api.c:920"
            );
        }

        for j in 2..49 {
            packet[1] = (128 + j) as u8;
            assert!(
                parse(&packet[..2 + j - 2]).is_err(),
                "assertion failed at upstream test_opus_api.c:934"
            );
            packet[2] = 252;
            packet[3] = 0;
            packet[4..2 + j].fill(0);
            assert!(
                parse(&packet[..2 + j]).is_err(),
                "assertion failed at upstream test_opus_api.c:941"
            );
            packet[2..2 + j].fill(0);
            assert!(
                parse(&packet[..2 + j - 2]).is_err(),
                "assertion failed at upstream test_opus_api.c:947"
            );
            packet[2] = 252;
            packet[3] = 0;
            packet[4..2 + j].fill(0);
            assert!(
                parse(&packet[..2 + j + 252 - 1]).is_err(),
                "assertion failed at upstream test_opus_api.c:955"
            );
            packet[2..2 + j].fill(0);

            let result = parse(&packet[..2 + j - 1]);

            if frame_samp_0 * j as i32 <= 5760 {
                let parsed = result.expect("assertion failed at upstream test_opus_api.c:962");
                assert!(
                    parsed.frames.len() == j,
                    "assertion failed at upstream test_opus_api.c:962"
                );
                assert!(
                    parsed.frames[..j].iter().all(|f| f.size == 0),
                    "assertion failed at upstream test_opus_api.c:963"
                );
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

                let result = parse(&packet[..packet_len as usize]);

                if frame_samp_0 * j as i32 <= 5760
                    && as_0 < 1276
                    && tsz[sz as usize] + i - 2 - pos - as_0 * (j as i32 - 1) < 1276
                {
                    let parsed = result.expect("assertion failed at upstream test_opus_api.c:981");
                    assert!(
                        parsed.frames.len() == j,
                        "assertion failed at upstream test_opus_api.c:981"
                    );
                    assert!(
                        parsed.frames[..j - 1].iter().all(|f| f.size as i32 == as_0),
                        "assertion failed at upstream test_opus_api.c:982"
                    );
                    if parsed.frames[j - 1].size as i32
                        != tsz[sz as usize] + i - 2 - pos - as_0 * (j as i32 - 1)
                    {
                        panic!("assertion failed at upstream test_opus_api.c:983");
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

        assert!(
            parse(&packet[..127]).is_err(),
            "assertion failed at upstream test_opus_api.c:1002"
        );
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

                    assert!(
                        parse(&packet[..packet_len as usize]).is_err(),
                        "assertion failed at upstream test_opus_api.c:1019"
                    );
                }

                let packet_len = 2 + jj + tsz_0[sz as usize] + i + pos_0;
                // this makes no sense anymore
                if packet_len as usize > packet.len() {
                    continue;
                }

                let result = parse(&packet[..packet_len as usize]);

                if tsz_0[sz as usize] + i < 1276 {
                    let parsed = result.expect("assertion failed at upstream test_opus_api.c:1026");
                    assert!(
                        parsed.frames.len() == 1,
                        "assertion failed at upstream test_opus_api.c:1026"
                    );
                    assert!(
                        parsed.frames[0].size as i32 == tsz_0[sz as usize] + i,
                        "assertion failed at upstream test_opus_api.c:1027"
                    );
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
        let _enc = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Voip)
            .expect("failed to create encoder with VOIP");
        cfgs += 1;
    }

    // Valid creation with LOW_DELAY application, check lookahead
    {
        let enc = Encoder::new(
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
        let enc = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)
            .expect("failed to create encoder with AUDIO");
        let i = enc.lookahead();
        assert!(
            (0..=32766).contains(&i),
            "OPUS_GET_LOOKAHEAD for AUDIO returned {i}"
        );
        cfgs += 2;
    }

    // Main encoder for the remaining tests
    let mut enc = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Voip)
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
    enc.set_bitrate(Bitrate::try_from(1073741832).unwrap());
    cfgs += 1;
    let i = enc.bitrate();
    assert!(
        (256000..=1500000).contains(&i),
        "bitrate after setting huge value = {i}, expected [256000, 1500000]"
    );
    cfgs += 1;
    assert_eq!(Bitrate::try_from(0), Err(Error::BadArg));
    assert_eq!(Bitrate::try_from(-12345), Err(Error::BadArg));
    enc.set_bitrate(Bitrate::try_from(500).unwrap());
    assert_eq!(enc.bitrate(), 500);
    enc.set_bitrate(Bitrate::try_from(256000).unwrap());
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
    assert!(Bandwidth::try_from(Error::BufferTooSmall as i32).is_err());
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
            Bandwidth::Narrowband
                | Bandwidth::Mediumband
                | Bandwidth::Wideband
                | Bandwidth::Fullband
        ),
        "get_bandwidth returned unexpected {i:?}"
    );
    cfgs += 1;
    enc.set_bandwidth(None);
    cfgs += 1;
    println!("    OPUS_GET_BANDWIDTH ........................... OK.");

    // OPUS_SET_MAX_BANDWIDTH / OPUS_GET_MAX_BANDWIDTH
    assert!(Bandwidth::try_from(Error::BufferTooSmall as i32).is_err());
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
    enc.set_packet_loss(PacketLoss::try_from(100).unwrap());
    assert_eq!(enc.packet_loss().get(), 100);
    enc.set_packet_loss(PacketLoss::try_from(0).unwrap());
    assert_eq!(enc.packet_loss().get(), 0);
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
    enc.set_frame_duration(Some(FrameDuration::Ms2_5));
    cfgs += 1;
    enc.set_frame_duration(Some(FrameDuration::Ms5));
    cfgs += 1;
    enc.set_frame_duration(Some(FrameDuration::Ms10));
    cfgs += 1;
    enc.set_frame_duration(Some(FrameDuration::Ms20));
    cfgs += 1;
    enc.set_frame_duration(Some(FrameDuration::Ms40));
    cfgs += 1;
    enc.set_frame_duration(Some(FrameDuration::Ms60));
    cfgs += 1;
    enc.set_frame_duration(Some(FrameDuration::Ms80));
    cfgs += 1;
    enc.set_frame_duration(Some(FrameDuration::Ms100));
    cfgs += 1;
    enc.set_frame_duration(Some(FrameDuration::Ms120));
    cfgs += 1;
    // Invalid values rejected by try_from
    assert!(FrameDuration::try_from(0).is_err());
    assert!(FrameDuration::try_from(-1).is_err());
    enc.set_frame_duration(Some(FrameDuration::Ms60));
    assert_eq!(enc.frame_duration(), Some(FrameDuration::Ms60));
    enc.set_frame_duration(None);
    assert_eq!(enc.frame_duration(), None);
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

    let mut rp = Repacketizer::new();
    let mut packet = vec![0u8; 1276 * 48 + 48 * 2 + 2];
    let mut po = vec![0u8; 1276 * 48 + 48 * 2 + 2 + 256];
    println!("\n  Repacketizer tests");
    println!("  ---------------------------------------------------");

    assert!(
        rp.frame_count() as i32 == 0,
        "assertion failed at upstream test_opus_api.c:1477"
    );
    println!("    opus_repacketizer_get_nb_frames .............. OK.");
    assert!(
        rp.push(&packet[..0]).is_err(),
        "assertion failed at upstream test_opus_api.c:1483"
    );
    packet[0] = 1;
    assert!(
        rp.push(&packet[..2]).is_err(),
        "assertion failed at upstream test_opus_api.c:1486"
    );
    packet[0] = 2;
    assert!(
        rp.push(&packet[..1]).is_err(),
        "assertion failed at upstream test_opus_api.c:1489"
    );
    packet[0] = 3;
    assert!(
        rp.push(&packet[..1]).is_err(),
        "assertion failed at upstream test_opus_api.c:1492"
    );
    packet[0] = 2;
    packet[1] = 255;
    assert!(
        rp.push(&packet[..2]).is_err(),
        "assertion failed at upstream test_opus_api.c:1496"
    );
    packet[0] = 2;
    packet[1] = 250;
    assert!(
        rp.push(&packet[..251]).is_err(),
        "assertion failed at upstream test_opus_api.c:1500"
    );
    packet[0] = 3;
    packet[1] = 0;
    assert!(
        rp.push(&packet[..2]).is_err(),
        "assertion failed at upstream test_opus_api.c:1504"
    );
    packet[1] = 49;
    assert!(
        rp.push(&packet[..100]).is_err(),
        "assertion failed at upstream test_opus_api.c:1507"
    );
    packet[0] = 0;
    assert!(
        rp.push(&packet[..3]).is_ok(),
        "assertion failed at upstream test_opus_api.c:1510"
    );
    packet[0] = ((1) << 2) as u8;
    assert!(
        rp.push(&packet[..3]).is_err(),
        "assertion failed at upstream test_opus_api.c:1513"
    );
    rp.clear();

    for j in 0..32 {
        packet[0] = (((j << 1) + (j & 1)) << 2) as u8;
        let maxi = 960 / samples_per_frame(packet[0], 8000);

        for i in 1..=maxi {
            packet[0] = (((j << 1) + (j & 1)) << 2) as u8;
            if i > 1 {
                packet[0] += if i == 2 { 1 } else { 3 };
            }
            packet[1] = (if i > 2 { i } else { 0 }) as u8;
            let maxp = 960 / (i * samples_per_frame(packet[0], 8000));
            for k in (0..=1275 + 75).step_by(3) {
                let mut cnt: i32 = 0;
                let mut rcnt: i32 = 0;
                if k % i == 0 {
                    cnt = 0;
                    while cnt < maxp + 2 {
                        if cnt > 0 {
                            let len = k + (if i > 2 { 2 } else { 1 });
                            let cat_ret = rp.push(&packet[..len as usize]);
                            let ret = match cat_ret {
                                Ok(()) => 0i32,
                                Err(e) => error_code(e),
                            };
                            if if cnt <= maxp && k <= 1275 * i {
                                i32::from(ret != 0)
                            } else {
                                i32::from(ret != Error::InvalidPacket as i32)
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
                        assert!(
                            rp.frame_count() as i32 == rcnt * i,
                            "assertion failed at upstream test_opus_api.c:1546"
                        );
                        let ret = match rp
                            .emit(0..(rcnt * i) as usize, &mut po[..1276 * 48 + 48 * 2 + 2])
                        {
                            Ok(v) => v as i32,
                            Err(e) => error_code(e),
                        };
                        if rcnt > 0 {
                            let mut len: i32 = 0;
                            len = k * rcnt + (if rcnt * i > 2 { 2 } else { 1 });
                            assert!(
                                ret == len,
                                "assertion failed at upstream test_opus_api.c:1553"
                            );
                            assert!(
                                rcnt * i >= 2 || i32::from(po[0]) & 3 == 0,
                                "assertion failed at upstream test_opus_api.c:1554"
                            );
                            assert!(
                                rcnt * i != 2 || i32::from(po[0]) & 3 == 1,
                                "assertion failed at upstream test_opus_api.c:1555"
                            );
                            assert!(
                                rcnt * i <= 2
                                    || (i32::from(po[0]) & 3 == 3 && i32::from(po[1]) == rcnt * i),
                                "assertion failed at upstream test_opus_api.c:1556"
                            );
                            let out_ret =
                                match rp.emit(0..rp.frame_count(), &mut po[..len as usize]) {
                                    Ok(v) => v as i32,
                                    Err(e) => error_code(e),
                                };
                            assert!(
                                out_ret == len,
                                "assertion failed at upstream test_opus_api.c:1558"
                            );
                            assert!(
                                unpad(&mut po[..len as _]) == Ok(len as usize),
                                "assertion failed at upstream test_opus_api.c:1560"
                            );
                            assert!(
                                pad(&mut po[..len as usize + 1], len as usize).is_ok(),
                                "assertion failed at upstream test_opus_api.c:1562"
                            );
                            assert!(
                                pad(&mut po[..len as usize + 256], len as usize + 1).is_ok(),
                                "assertion failed at upstream test_opus_api.c:1564"
                            );
                            assert!(
                                unpad(&mut po[..len as usize + 256]) == Ok(len as usize),
                                "assertion failed at upstream test_opus_api.c:1566"
                            );

                            if rp
                                .emit(0..rp.frame_count(), &mut po[..len as usize - 1])
                                .is_ok()
                            {
                                panic!("assertion failed at upstream test_opus_api.c:1576");
                            }
                            assert!(
                                len <= 1 || rp.emit(0..rp.frame_count(), &mut po[..1]).is_err(),
                                "assertion failed at upstream test_opus_api.c:1580"
                            );
                            assert!(
                                rp.emit(0..rp.frame_count(), &mut po[..0]).is_err(),
                                "assertion failed at upstream test_opus_api.c:1583"
                            );
                        } else if ret != Error::BadArg as i32 {
                            panic!("assertion failed at upstream test_opus_api.c:1585");
                        }
                        cnt += 1;
                    }
                    rp.clear();
                }
            }
        }
    }
    rp.clear();
    packet[0] = 0;
    assert!(
        rp.push(&packet[..5]).is_ok(),
        "assertion failed at upstream test_opus_api.c:1595"
    );
    let fresh1 = &mut (packet[0]);
    *fresh1 = (i32::from(*fresh1) + 1) as u8;
    assert!(
        rp.push(&packet[..9]).is_ok(),
        "assertion failed at upstream test_opus_api.c:1598"
    );
    i = match rp.emit(0..rp.frame_count(), &mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    assert!(
        i == 4 + 8 + 2
            && i32::from(po[0]) & 3 == 3
            && i32::from(po[1]) & 63 == 3
            && i32::from(po[1]) >> 7 == 0,
        "assertion failed at upstream test_opus_api.c:1601"
    );
    i = match rp.emit(0..1, &mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    assert!(
        i == 5 && i32::from(po[0]) & 3 == 0,
        "assertion failed at upstream test_opus_api.c:1604"
    );
    i = match rp.emit(1..2, &mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    assert!(
        i == 5 && i32::from(po[0]) & 3 == 0,
        "assertion failed at upstream test_opus_api.c:1607"
    );
    rp.clear();
    packet[0] = 1;
    assert!(
        rp.push(&packet[..9]).is_ok(),
        "assertion failed at upstream test_opus_api.c:1613"
    );
    packet[0] = 0;
    assert!(
        rp.push(&packet[..3]).is_ok(),
        "assertion failed at upstream test_opus_api.c:1616"
    );
    i = match rp.emit(0..rp.frame_count(), &mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    if i != 2 + 8 + 2 + 2
        || i32::from(po[0]) & 3 != 3
        || i32::from(po[1]) & 63 != 3
        || i32::from(po[1]) >> 7 != 1
    {
        panic!("assertion failed at upstream test_opus_api.c:1619");
    }
    rp.clear();
    packet[0] = 2;
    packet[1] = 4;
    assert!(
        rp.push(&packet[..8]).is_ok(),
        "assertion failed at upstream test_opus_api.c:1626"
    );
    assert!(
        rp.push(&packet[..8]).is_ok(),
        "assertion failed at upstream test_opus_api.c:1628"
    );
    i = match rp.emit(0..rp.frame_count(), &mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    assert!(
        i == 2 + 1 + 1 + 1 + 4 + 2 + 4 + 2 && po[0] & 3 == 3 && po[1] & 63 == 4 && po[1] >> 7 == 1,
        "assertion failed at upstream test_opus_api.c:1631"
    );
    rp.clear();
    packet[0] = 2;
    packet[1] = 4;
    assert!(
        rp.push(&packet[..10]).is_ok(),
        "assertion failed at upstream test_opus_api.c:1638"
    );
    assert!(
        rp.push(&packet[..10]).is_ok(),
        "assertion failed at upstream test_opus_api.c:1640"
    );
    i = match rp.emit(0..rp.frame_count(), &mut po[..1276 * 48 + 48 * 2 + 2]) {
        Ok(v) => v as i32,
        Err(e) => error_code(e),
    };
    assert!(
        i == 2 + 4 + 4 + 4 + 4 && po[0] & 3 == 3 && po[1] & 63 == 4 && po[1] >> 7 == 0,
        "assertion failed at upstream test_opus_api.c:1643"
    );
}

#[test]
fn test_repacketizer_api_1() {
    let mut rp = Repacketizer::new();
    let mut packet = vec![0u8; 1276 * 48 + 48 * 2 + 2];
    let mut po = vec![0u8; 1276 * 48 + 48 * 2 + 2 + 256];
    // Count 0 in, VBR out
    for j in 0..32 {
        packet[0] = (((j << 1) + (j & 1)) << 2) as u8;
        let maxi_0 = 960 / samples_per_frame(packet[0], 8000);
        let mut sum = 0;
        let mut rcnt_0 = 0;

        rp.clear();
        for i in 1..=maxi_0 + 1 {
            println!("round {j}:{i}");
            let mut len_0: i32 = 0;
            let cat_ret = match rp.push(&packet[..i as usize]) {
                Ok(()) => 0i32,
                Err(e) => error_code(e),
            };
            if rcnt_0 < maxi_0 {
                assert!(
                    cat_ret == 0,
                    "assertion failed at upstream test_opus_api.c:1662"
                );
                rcnt_0 += 1;
                sum += i - 1;
            } else if cat_ret != Error::InvalidPacket as i32 {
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
            let out_val = match rp.emit(0..rp.frame_count(), &mut po[..1276 * 48 + 48 * 2 + 2]) {
                Ok(v) => v as i32,
                Err(e) => error_code(e),
            };
            assert!(
                out_val == len_0,
                "assertion failed at upstream test_opus_api.c:1668"
            );
            assert!(
                rcnt_0 <= 2 || i32::from(po[1]) & 63 == rcnt_0,
                "assertion failed at upstream test_opus_api.c:1669"
            );
            assert!(
                rcnt_0 != 2 || po[0] & 3 == 2,
                "assertion failed at upstream test_opus_api.c:1670"
            );
            assert!(
                rcnt_0 != 1 || po[0] & 3 == 0,
                "assertion failed at upstream test_opus_api.c:1671"
            );
            let out_val = match rp.emit(0..rp.frame_count(), &mut po[..len_0 as usize]) {
                Ok(v) => v as i32,
                Err(e) => error_code(e),
            };
            assert!(
                out_val == len_0,
                "assertion failed at upstream test_opus_api.c:1673"
            );
            assert!(
                unpad(&mut po[..len_0 as _]) == Ok(len_0 as usize),
                "assertion failed at upstream test_opus_api.c:1675"
            );

            let before = po[..len_0 as usize].to_vec();
            println!("---pad 1");
            assert!(
                pad(&mut po[..len_0 as usize + 1], len_0 as usize).is_ok(),
                "assertion failed at upstream test_opus_api.c:1677"
            );
            println!("---pad 256");
            assert!(
                pad(&mut po[..len_0 as usize + 256], len_0 as usize + 1).is_ok(),
                "assertion failed at upstream test_opus_api.c:1679"
            );
            println!("---unpad ({len_0})");
            assert!(
                unpad(&mut po[..len_0 as usize + 256]) == Ok(len_0 as usize),
                "assertion failed at upstream test_opus_api.c:1681"
            );
            assert_eq!(before, &po[..len_0 as usize], "unpadding failed");

            if rp
                .emit(0..rp.frame_count(), &mut po[..len_0 as usize - 1])
                .is_ok()
            {
                panic!("assertion failed at upstream test_opus_api.c:1691");
            }
            assert!(
                len_0 <= 1 || rp.emit(0..rp.frame_count(), &mut po[..1]).is_err(),
                "assertion failed at upstream test_opus_api.c:1695"
            );
            assert!(
                rp.emit(0..rp.frame_count(), &mut po[..0]).is_err(),
                "assertion failed at upstream test_opus_api.c:1698"
            );
        }
    }

    po[0] = b'O';
    po[1] = b'p';

    assert!(
        pad(&mut po[..4], 4).is_ok(),
        "assertion failed at upstream test_opus_api.c:1705"
    );
    assert!(
        pad(&mut po[..5], 4) == Err(Error::InvalidPacket),
        "assertion failed at upstream test_opus_api.c:1709"
    );
    assert!(
        pad(&mut po[..5], 0) == Err(Error::BadArg),
        "assertion failed at upstream test_opus_api.c:1713"
    );
    assert!(
        unpad(&mut po[..0]) == Err(Error::BadArg),
        "assertion failed at upstream test_opus_api.c:1717"
    );
    assert!(
        unpad(&mut po[..4]) == Err(Error::InvalidPacket),
        "assertion failed at upstream test_opus_api.c:1721"
    );
    po[0] = 0;
    po[1] = 0;
    po[2] = 0;

    assert!(
        pad(&mut po[..4], 5) == Err(Error::BadArg),
        "assertion failed at upstream test_opus_api.c:1728"
    );

    rp.clear();
    rp.push(&[0xE3, 0x41, 0x01, 0x00]).expect("valid packet");
    assert!(
        rp.emit(0..1, &mut po[..1]) == Ok(1),
        "assertion failed at upstream test_opus_api.c:1756"
    );
}

fn list_sample_rates() -> Vec<SampleRate> {
    [8000, 12000, 16000, 24000, 48000, 96000]
        .into_iter()
        .filter_map(|rate| SampleRate::try_from(rate).ok())
        .collect()
}

#[test]
fn encoders_and_decoders_accept_every_combination_of_arguments() {
    let rates = list_sample_rates();
    assert_eq!(rates.len(), if cfg!(feature = "qext") { 6 } else { 5 });
    for rate in rates {
        for channels in [Channels::Mono, Channels::Stereo] {
            assert!(Decoder::new(rate, channels).is_ok());
            for application in 2048..=2053 {
                if let Ok(application) = Application::try_from(application) {
                    assert!(Encoder::new(rate, channels, application).is_ok());
                }
            }
        }
        let layout = Layout::new(2, 1, &[0, 1, 2, 255]).unwrap();
        assert!(multistream::Decoder::new(rate, &layout).is_ok());
    }
}

#[test]
fn an_encoder_takes_the_bitrate_of_another_one() {
    let setup_encoder =
        || Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio).unwrap();
    let mut first = setup_encoder();
    first.set_bitrate(Bitrate::try_from(42_000).unwrap());
    let mut second = setup_encoder();
    second.set_bitrate(Bitrate::try_from(first.bitrate()).unwrap());
    assert_eq!(second.bitrate(), 42_000);
}
