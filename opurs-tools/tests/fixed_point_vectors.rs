//! Checks the samples that the fixed-point builds of C decode from the test vectors.
//!
//! `opus_demo` of a fixed-point build of upstream writes the same samples.

#![allow(unsafe_code, reason = "calls C")]

use std::{
    array,
    fs::File,
    io::{BufReader, Read},
    os::raw::{c_int, c_uchar},
};

use libopus_sys::OpusDecoder;
use opurs_tools::demo::read_packet_header;

const VECTORS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../opus_newvectors");
const SAMPLE_RATE: i32 = 48_000;
/// 120 ms, the longest packet.
const MAX_FRAME_LEN: usize = 5760;

/// Digests of the 12 vectors. C multiplies with 32 bits on 32-bit CPUs, which changes the output.
struct Digests {
    products32: [u64; 12],
    products64: [u64; 12],
}

const DIGESTS24: Digests = Digests {
    products32: [
        0x1d32_9676_b140_9ce4,
        0x5eac_01cc_cc93_301c,
        0x9c7f_7e10_3fca_8b5f,
        0xf24e_9c3a_21a8_902d,
        0x1365_802f_3a27_3158,
        0xb8bc_0b16_d9fc_7de6,
        0x321d_fd4e_5830_ef99,
        0xbb3f_e33e_42bc_8490,
        0x6a7f_865e_e0d9_3d55,
        0xfafd_6901_8f36_1e9f,
        0xbd9d_a1c4_c8f4_9fb4,
        0xa232_69f1_b925_6c2d,
    ],
    products64: [
        0x7dcc_4d38_4abf_b3f8,
        0x5eac_01cc_cc93_301c,
        0x9c7f_7e10_3fca_8b5f,
        0xf24e_9c3a_21a8_902d,
        0x142e_a4ec_c50d_dd2f,
        0x371c_2527_0a2c_523b,
        0x84be_92cb_244a_dadf,
        0x428b_7d3f_1c99_a7d3,
        0xdf78_03d6_2acf_3386,
        0x88ce_25c0_bffb_7d71,
        0xb5b7_eb4e_d469_9cbd,
        0x7bc1_ac29_925c_2b2d,
    ],
};

const DIGESTS16: Digests = Digests {
    products32: [
        0xebb5_0cdf_cbb7_ec4c,
        0x5eac_01cc_cc93_301c,
        0x9c7f_7e10_3fca_8b5f,
        0xf24e_9c3a_21a8_902d,
        0x7c09_0a49_912d_ce35,
        0x72c5_ccdd_ecd4_fff1,
        0x056a_d7db_490b_d5e5,
        0xff16_5447_09e9_48d7,
        0x0527_693c_3f25_9240,
        0x9a4b_785c_e99d_41e2,
        0xe4ca_fb5e_6863_9430,
        0x9c5a_d89e_d039_7831,
    ],
    products64: [
        0x0302_d769_0368_764a,
        0x5eac_01cc_cc93_301c,
        0x9c7f_7e10_3fca_8b5f,
        0xf24e_9c3a_21a8_902d,
        0xea5b_53c8_2837_4244,
        0xf165_114f_2eef_cf53,
        0x1179_5ea6_6da2_a042,
        0x9b6a_a219_dc26_689d,
        0xca98_1f98_a0de_dee4,
        0x6f9c_df64_3a99_031f,
        0xf39e_5464_a08b_a234,
        0x4e16_8c39_87b9_4351,
    ],
};

struct Library {
    create: unsafe extern "C" fn(i32, c_int, *mut c_int) -> *mut OpusDecoder,
    decode: unsafe extern "C" fn(
        *mut OpusDecoder,
        *const c_uchar,
        i32,
        *mut i16,
        c_int,
        c_int,
    ) -> c_int,
    destroy: unsafe extern "C" fn(*mut OpusDecoder),
}

impl Library {
    /// Decodes a vector to stereo at 48 kHz, and returns the FNV-1a digest of the samples.
    fn digest(&self, vector: usize) -> u64 {
        let path = format!("{VECTORS}/testvector{vector:02}.bit");
        let mut file = BufReader::new(File::open(&path).expect(&path));
        let mut error = 0;
        // SAFETY: `create` is declared as in `opus.h`, and `error` is valid for the write of the error
        // code.
        let decoder = unsafe { (self.create)(SAMPLE_RATE, 2, &raw mut error) };
        assert!(!decoder.is_null(), "no decoder, error {error}");

        let mut pcm = vec![0i16; 2 * MAX_FRAME_LEN];
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        while let Ok((len, _)) = read_packet_header(&mut file) {
            let mut packet = vec![0; len as usize];
            file.read_exact(&mut packet).expect(&path);
            // SAFETY: `decode` is declared as in `opus.h`, and `decoder` is a live decoder of the
            // same library for two channels. `packet` is valid for reads of its length, and `pcm`
            // holds `MAX_FRAME_LEN` samples for each of both channels.
            let samples = unsafe {
                (self.decode)(
                    decoder,
                    packet.as_ptr(),
                    packet.len() as i32,
                    pcm.as_mut_ptr(),
                    MAX_FRAME_LEN as i32,
                    0,
                )
            };
            assert!(samples > 0, "{path}: error {samples}");
            for byte in pcm[..2 * samples as usize]
                .iter()
                .flat_map(|x| x.to_le_bytes())
            {
                digest = (digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        // SAFETY: `destroy` is declared as in `opus.h`. `decoder` comes from `create` of the same
        // library, and nothing uses it after this.
        unsafe { (self.destroy)(decoder) };
        digest
    }
}

macro_rules! library {
    ($prefix:literal) => {{
        unsafe extern "C" {
            #[link_name = concat!($prefix, "opus_decoder_create")]
            fn create(sample_rate: i32, channels: c_int, error: *mut c_int) -> *mut OpusDecoder;
            #[link_name = concat!($prefix, "opus_decode")]
            fn decode(
                decoder: *mut OpusDecoder,
                data: *const c_uchar,
                len: i32,
                pcm: *mut i16,
                frame_len: c_int,
                decode_fec: c_int,
            ) -> c_int;
            #[link_name = concat!($prefix, "opus_decoder_destroy")]
            fn destroy(decoder: *mut OpusDecoder);
        }
        Library {
            create,
            decode,
            destroy,
        }
    }};
}

fn check_digests(library: &Library, digests: &Digests) {
    let digests = if cfg!(any(
        target_pointer_width = "32",
        feature = "__fixed-point-32-bit"
    )) {
        digests.products32
    } else {
        digests.products64
    };
    let decoded: [u64; 12] = array::from_fn(|i| library.digest(i + 1));
    assert_eq!(decoded, digests, "decoded {decoded:#018x?}");
}

#[test]
fn vectors_give_the_stored_samples_with_24_bits() {
    check_digests(&library!("fixed24_"), &DIGESTS24);
}

#[test]
fn vectors_give_the_stored_samples_with_16_bits() {
    check_digests(&library!("fixed16_"), &DIGESTS16);
}
