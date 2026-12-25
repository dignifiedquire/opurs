#![cfg(feature = "qext")]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::ptr;

use libopus_sys::{OpusCustomMode, opus_custom_mode_create};
use opurs::internals::{
    BandRange, CustomMode, DepthAnalysis, RangeCoder, Tone, compute_extra_allocation,
};
use rand_core::Rng;
use test_common::TestRng;

const BASE_BANDS: usize = 21;
const QEXT_BANDS: usize = 14;
/// `NB_QEXT_BANDS` or 2, the numbers of QEXT bands at 96 and 48 kHz.
const QEXT_ENDS: [usize; 2] = [QEXT_BANDS, 2];

/// Memory for C's `OpusCustomMode`, which has 16 numbers and 15 pointers.
#[repr(C, align(16))]
struct CQextMode([u8; 512]);

/// C's `ec_ctx`.
#[repr(C)]
struct CRangeCoder {
    buf: *mut u8,
    storage: u32,
    end_offs: u32,
    end_window: u32,
    nend_bits: i32,
    nbits_total: i32,
    offs: u32,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    error: i32,
}

unsafe extern "C" {
    fn compute_qext_mode(qext: *mut CQextMode, m: *const OpusCustomMode);
    fn ec_enc_init(this: *mut CRangeCoder, buf: *mut u8, size: u32);
    fn ec_enc_done(this: *mut CRangeCoder);
    fn ec_dec_init(this: *mut CRangeCoder, buf: *mut u8, size: u32);
    fn clt_compute_extra_allocation(
        m: *const OpusCustomMode,
        qext_mode: *const CQextMode,
        start: i32,
        end: i32,
        qext_end: i32,
        band_log_e: *const f32,
        qext_band_log_e: *const f32,
        total: i32,
        extra_pulses: *mut i32,
        extra_equant: *mut i32,
        c: i32,
        lm: i32,
        ec: *mut CRangeCoder,
        encode: i32,
        tone_freq: f32,
        toneishness: f32,
    );
}

#[derive(Debug)]
struct Case {
    sample_rate: i32,
    channels: usize,
    lm: i32,
    start: usize,
    end: usize,
    /// The QEXT bands, or 0 without a QEXT mode.
    qext_end: usize,
    band_log_e: Vec<f32>,
    qext_band_log_e: Vec<f32>,
    tone: Tone,
    total: i32,
    payload_len: usize,
}

#[derive(Clone, Copy)]
enum Pass {
    Encode,
    Decode,
}

/// The pulses and the fine bits of the bands from `start` to the last QEXT band.
type Bits = (Vec<i32>, Vec<i32>);

fn pick(rng: &mut TestRng, len: usize) -> usize {
    rng.next_u32() as usize % len
}

/// Returns the energies of two channels around a random level and slope.
fn generate_energies(rng: &mut TestRng, bands: usize) -> Vec<f32> {
    let (level, slope, spread) = (
        20.0 * rng.next_f32(),
        0.5 * rng.next_f32(),
        4.0 + 4.0 * rng.next_f32(),
    );
    (0..2 * bands)
        .map(|i| level + slope * (i % bands) as f32 + spread * rng.next_f32())
        .collect()
}

fn generate_case(rng: &mut TestRng) -> Case {
    let has_qext_bands = pick(rng, 4) != 0;
    let end = if has_qext_bands {
        BASE_BANDS
    } else {
        4 + pick(rng, BASE_BANDS - 3)
    };
    let payload_len = 1 + (8000.0 * rng.next_f32().abs().powi(3)) as usize;
    Case {
        sample_rate: [48_000, 96_000][pick(rng, 2)],
        channels: 1 + pick(rng, 2),
        lm: pick(rng, 4) as i32,
        start: [0, pick(rng, end)][pick(rng, 2)],
        end,
        qext_end: if has_qext_bands {
            QEXT_ENDS[pick(rng, 2)]
        } else {
            0
        },
        band_log_e: generate_energies(rng, BASE_BANDS),
        qext_band_log_e: generate_energies(rng, QEXT_BANDS),
        tone: Tone {
            freq: 1.33 + 1.5 * rng.next_f32(),
            toneishness: [0.0, 1.0, 0.98, rng.next_f32().abs()][pick(rng, 4)],
        },
        total: if pick(rng, 4) == 0 {
            pick(rng, 400_000) as i32 - 100
        } else {
            64 * payload_len as i32 - 9
        },
        payload_len,
    }
}

/// Returns the bits opurs allocates. `payload` receives the depths, or holds them for the decoder.
fn allocate_in_rust(case: &Case, payload: &mut [u8], pass: Pass) -> Bits {
    let mode = CustomMode::find(case.sample_rate, case.sample_rate / 50).expect("valid mode");
    let qext_mode = mode.qext_mode();
    let range = BandRange {
        mode,
        start: case.start,
        end: case.end,
        lm: case.lm,
        channels: case.channels,
    };
    let qext_range = (case.qext_end > 0).then_some(BandRange {
        mode: &qext_mode,
        start: 0,
        end: case.qext_end,
        ..range
    });
    let analysis = DepthAnalysis {
        band_log_e: &case.band_log_e,
        qext_band_log_e: &case.qext_band_log_e,
        tone: case.tone,
    };
    let (mut coder, analysis) = match pass {
        Pass::Encode => (RangeCoder::new_encoder(payload), Some(&analysis)),
        Pass::Decode => (RangeCoder::new_decoder(payload), None),
    };
    let allocation = compute_extra_allocation(
        &range,
        qext_range.as_ref(),
        analysis,
        case.total,
        &mut coder,
    );
    if matches!(pass, Pass::Encode) {
        coder.finish();
    }
    let bands = case.start..case.end + case.qext_end;
    (
        allocation.pulses[bands.clone()].to_vec(),
        allocation.fine_quant[bands].to_vec(),
    )
}

/// Returns the bits C allocates. `payload` receives the depths, or holds them for the decoder.
fn allocate_in_c(case: &Case, payload: &mut [u8], pass: Pass) -> Bits {
    // SAFETY: the function takes any numbers, and a null pointer turns off its error code.
    let mode = unsafe {
        opus_custom_mode_create(case.sample_rate, case.sample_rate / 50, ptr::null_mut())
    };
    assert!(!mode.is_null());
    let mut qext_mode = CQextMode([0; 512]);
    // SAFETY: `mode` is a static mode of C, and `qext_mode` is larger and more aligned than one.
    unsafe { compute_qext_mode(&raw mut qext_mode, mode) };
    let mut coder = CRangeCoder {
        buf: ptr::null_mut(),
        storage: 0,
        end_offs: 0,
        end_window: 0,
        nend_bits: 0,
        nbits_total: 0,
        offs: 0,
        rng: 0,
        val: 0,
        ext: 0,
        rem: 0,
        error: 0,
    };
    let init = match pass {
        Pass::Encode => ec_enc_init,
        Pass::Decode => ec_dec_init,
    };
    // SAFETY: `coder` has the layout of `ec_ctx`, and `payload` holds the length passed.
    unsafe { init(&raw mut coder, payload.as_mut_ptr(), payload.len() as u32) };
    let mut pulses = [0; BASE_BANDS + QEXT_BANDS];
    let mut fine_quant = [0; BASE_BANDS + QEXT_BANDS];
    let qext_mode = if case.qext_end > 0 {
        &raw const qext_mode
    } else {
        ptr::null()
    };
    // SAFETY: both modes are valid, and a null QEXT mode means no QEXT bands. The energies hold two
    // channels of all bands, and `pulses` and `fine_quant` hold all bands. `coder` still refers to
    // `payload`, which nothing else uses. `end` is at least 4, as C needs to raise the last bands.
    unsafe {
        clt_compute_extra_allocation(
            mode,
            qext_mode,
            case.start as i32,
            case.end as i32,
            case.qext_end as i32,
            case.band_log_e.as_ptr(),
            case.qext_band_log_e.as_ptr(),
            case.total,
            pulses.as_mut_ptr(),
            fine_quant.as_mut_ptr(),
            case.channels as i32,
            case.lm,
            &raw mut coder,
            i32::from(matches!(pass, Pass::Encode)),
            case.tone.freq,
            case.tone.toneishness,
        );
    }
    if matches!(pass, Pass::Encode) {
        // SAFETY: `coder` still refers to `payload`, which nothing else uses.
        unsafe { ec_enc_done(&raw mut coder) };
    }
    let bands = case.start..case.end + case.qext_end;
    (pulses[bands.clone()].to_vec(), fine_quant[bands].to_vec())
}

#[test]
fn extra_allocation_matches_c() {
    let mut rng = TestRng::from_iseed(0xe7a1);
    for _ in 0..20_000 {
        let case = generate_case(&mut rng);
        let mut payload = vec![0; case.payload_len];
        let mut c_payload = payload.clone();
        let bits = allocate_in_rust(&case, &mut payload, Pass::Encode);
        assert_eq!(
            bits,
            allocate_in_c(&case, &mut c_payload, Pass::Encode),
            "{case:?}"
        );
        assert_eq!(payload, c_payload, "{case:?}");
        for allocate in [allocate_in_rust, allocate_in_c] {
            assert_eq!(
                bits,
                allocate(&case, &mut payload, Pass::Decode),
                "{case:?}"
            );
        }
    }
}
