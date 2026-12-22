#![allow(unsafe_code, reason = "calls the C reference library")]

use std::{num::NonZeroU32, ptr};

use libopus_sys::{
    OPUS_APPLICATION_AUDIO, OPUS_APPLICATION_RESTRICTED_CELT, OPUS_APPLICATION_RESTRICTED_SILK,
    OPUS_APPLICATION_VOIP, OPUS_AUTO, OPUS_BAD_ARG, OPUS_BITRATE_MAX, OPUS_GET_BITRATE_REQUEST,
    OPUS_OK, OPUS_SET_APPLICATION_REQUEST, OPUS_SET_BITRATE_REQUEST, OpusEncoder as COpusEncoder,
    opus_encode as c_opus_encode, opus_encoder_create as c_opus_encoder_create,
    opus_encoder_ctl as c_opus_encoder_ctl, opus_encoder_destroy as c_opus_encoder_destroy,
};
use opurs::{
    Application, Bitrate, Channels, Encoder, Error, SampleRate,
    internals::{self, Lfe},
};

const OPUS_SET_LFE_REQUEST: i32 = 10024;
const OPUS_SET_ENERGY_MASK_REQUEST: i32 = 10026;

struct CEncoder(*mut COpusEncoder);

impl CEncoder {
    fn new(application: i32) -> Self {
        let mut err = 0i32;
        // SAFETY: C validates every argument, and it writes its status into the live local `err`.
        let ptr = unsafe { c_opus_encoder_create(48_000, 1, application, &raw mut err) };
        assert!(
            !ptr.is_null(),
            "C opus_encoder_create failed: app={application}, err={err}"
        );
        Self(ptr)
    }

    fn encode(&mut self, pcm: &[i16], output: &mut [u8]) -> i32 {
        // SAFETY: `new` asserts that `self.0` is a live encoder, and only `drop` frees it. It is
        // mono, so C reads the `pcm.len()` samples of `pcm`, and `output` is writable for its whole
        // length.
        unsafe {
            c_opus_encode(
                self.0,
                pcm.as_ptr(),
                pcm.len() as i32,
                output.as_mut_ptr(),
                output.len() as i32,
            )
        }
    }

    fn set_application(&mut self, application: i32) -> i32 {
        // SAFETY: `new` asserts that `self.0` is a live encoder, and only `drop` frees it. This
        // request reads exactly one `opus_int32`.
        unsafe { c_opus_encoder_ctl(self.0, OPUS_SET_APPLICATION_REQUEST, application) }
    }

    fn set_bitrate(&mut self, bitrate: i32) -> i32 {
        // SAFETY: `new` asserts that `self.0` is a live encoder, and only `drop` frees it. This
        // request reads exactly one `opus_int32`.
        unsafe { c_opus_encoder_ctl(self.0, OPUS_SET_BITRATE_REQUEST, bitrate) }
    }

    fn set_lfe(&mut self, lfe: Lfe) -> i32 {
        // SAFETY: `new` asserts that `self.0` is a live encoder, only `drop` frees it, and
        // `OPUS_SET_LFE` reads a single `opus_int32` argument.
        unsafe { c_opus_encoder_ctl(self.0, OPUS_SET_LFE_REQUEST, i32::from(lfe)) }
    }

    fn set_energy_mask(&mut self, mask: Option<&[f32]>) -> i32 {
        let ptr = mask.map_or(ptr::null(), <[f32]>::as_ptr);
        // SAFETY: `new` asserts that `self.0` is a live encoder, and only `drop` frees it. C keeps
        // the pointer it reads here, and the caller keeps the 21 values of `mask` live until the
        // next call or its last encode.
        unsafe { c_opus_encoder_ctl(self.0, OPUS_SET_ENERGY_MASK_REQUEST, ptr) }
    }

    fn bitrate(&mut self) -> i32 {
        let mut bitrate = 0i32;
        // SAFETY: `new` asserts that `self.0` is a live encoder, and only `drop` frees it. This
        // request writes exactly one `opus_int32` into the live local `bitrate`.
        let ret = unsafe { c_opus_encoder_ctl(self.0, OPUS_GET_BITRATE_REQUEST, &mut bitrate) };
        assert_eq!(ret, 0, "C OPUS_GET_BITRATE_REQUEST failed: {ret}");
        bitrate
    }
}

impl Drop for CEncoder {
    fn drop(&mut self) {
        // SAFETY: `new` asserts that `self.0` is a live encoder, and `drop` runs once, so it is
        // freed exactly once.
        unsafe { c_opus_encoder_destroy(self.0) };
    }
}

#[test]
fn restricted_silk_sub_10ms_encode_matches_c() {
    let mut rust_enc = Encoder::new(
        SampleRate::Hz48000,
        Channels::Mono,
        Application::RestrictedSilk,
    )
    .expect("rust create");
    let mut c_enc = CEncoder::new(OPUS_APPLICATION_RESTRICTED_SILK);

    let pcm_5ms = vec![0i16; 240];
    let mut rust_packet = vec![0u8; 1276];
    let mut c_packet = vec![0u8; 1276];

    let rust_ret = rust_enc.encode(&pcm_5ms, &mut rust_packet);
    let c_ret = c_enc.encode(&pcm_5ms, &mut c_packet);
    let rust_ret_i32 = match rust_ret {
        Ok(v) => v as i32,
        Err(e) => i32::from(e),
    };

    assert_eq!(rust_ret_i32, c_ret, "restricted SILK 5ms encode mismatch");
    assert!(rust_ret.is_err(), "restricted SILK 5ms should be rejected");
}

#[test]
fn set_application_restricted_modes_match_c() {
    let mut rust_enc =
        Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip).expect("rust create");
    let mut c_enc = CEncoder::new(OPUS_APPLICATION_VOIP);

    for restricted in [
        OPUS_APPLICATION_RESTRICTED_SILK,
        OPUS_APPLICATION_RESTRICTED_CELT,
    ] {
        let rust_app = Application::try_from(restricted).expect("restricted app convert");
        let rust_ret = match rust_enc.set_application(rust_app) {
            Ok(()) => 0,
            Err(e) => i32::from(e),
        };
        let c_ret = c_enc.set_application(restricted);
        assert_eq!(
            rust_ret, c_ret,
            "set_application restricted mismatch for app={restricted}"
        );
        assert_eq!(rust_ret, OPUS_BAD_ARG, "restricted app should be rejected");
    }

    let mut rust_restricted = Encoder::new(
        SampleRate::Hz48000,
        Channels::Mono,
        Application::RestrictedSilk,
    )
    .expect("rust create");
    let mut c_restricted = CEncoder::new(OPUS_APPLICATION_RESTRICTED_SILK);

    let rust_ret = match rust_restricted.set_application(Application::Audio) {
        Ok(()) => 0,
        Err(e) => i32::from(e),
    };
    let c_ret = c_restricted.set_application(OPUS_APPLICATION_AUDIO);
    assert_eq!(
        rust_ret, c_ret,
        "restricted instance application-change mismatch"
    );
    assert_eq!(
        rust_ret, OPUS_BAD_ARG,
        "restricted instance should reject application change"
    );
}

#[test]
fn bitrate_ctl_semantics_match_c() {
    let mut rust_enc =
        Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio).expect("rust create");
    let mut c_enc = CEncoder::new(OPUS_APPLICATION_AUDIO);

    fn set_and_compare(rust_enc: &mut Encoder, c_enc: &mut CEncoder, input: Bitrate) {
        let raw: i32 = input.into();
        rust_enc.set_bitrate(input);
        assert_eq!(c_enc.set_bitrate(raw), OPUS_OK, "C rejects {input:?}");
        let rust_bitrate = i32::try_from(rust_enc.bitrate()).expect("bitrate fits i32");
        let c_bitrate = c_enc.bitrate();
        assert_eq!(
            rust_bitrate, c_bitrate,
            "bitrate mismatch after input {raw}: rust={rust_bitrate}, c={c_bitrate}"
        );
    }

    let explicit = Bitrate::try_from(64_000).expect("valid bitrate");
    set_and_compare(&mut rust_enc, &mut c_enc, explicit);
    let baseline = rust_enc.bitrate();

    for rejected in [0, -12_345] {
        assert_eq!(Bitrate::try_from(rejected), Err(Error::BadArg));
        assert_eq!(c_enc.set_bitrate(rejected), OPUS_BAD_ARG);
        assert_eq!(i32::try_from(baseline), Ok(c_enc.bitrate()));
    }

    let lowest = Bitrate::BitsPerSecond(NonZeroU32::MIN);
    set_and_compare(&mut rust_enc, &mut c_enc, lowest);
    assert_eq!(rust_enc.bitrate(), 500);

    let highest = Bitrate::BitsPerSecond(NonZeroU32::MAX);
    set_and_compare(&mut rust_enc, &mut c_enc, highest);
    assert_eq!(rust_enc.bitrate(), 750_000);

    set_and_compare(&mut rust_enc, &mut c_enc, Bitrate::Auto);
    assert_ne!(rust_enc.bitrate(), 0);
    set_and_compare(&mut rust_enc, &mut c_enc, Bitrate::Max);
    assert_ne!(rust_enc.bitrate(), 0);

    // Raw special values must map to the same semantic as the enum variants.
    let c_ret_auto = c_enc.set_bitrate(OPUS_AUTO);
    rust_enc.set_bitrate(Bitrate::Auto);
    assert_eq!(c_ret_auto, 0);
    assert_eq!(i32::try_from(rust_enc.bitrate()), Ok(c_enc.bitrate()));

    let c_ret_max = c_enc.set_bitrate(OPUS_BITRATE_MAX);
    rust_enc.set_bitrate(Bitrate::Max);
    assert_eq!(c_ret_max, 0);
    assert_eq!(i32::try_from(rust_enc.bitrate()), Ok(c_enc.bitrate()));
}

#[test]
fn lfe_ctl_semantics_match_c() {
    let mut rust_enc = Encoder::new(
        SampleRate::Hz48000,
        Channels::Mono,
        Application::RestrictedCelt,
    )
    .expect("rust create");
    let mut c_enc = CEncoder::new(OPUS_APPLICATION_RESTRICTED_CELT);
    let pcm = vec![0i16; 960];
    let mut rust_packet = vec![0u8; 1276];
    let mut c_packet = vec![0u8; 1276];

    internals::set_lfe(&mut rust_enc, Lfe::Enabled);
    assert_eq!(c_enc.set_lfe(Lfe::Enabled), 0, "C OPUS_SET_LFE(1) failed");

    let rust_len = rust_enc
        .encode(&pcm, &mut rust_packet)
        .expect("LFE encode failed");
    let c_len = c_enc.encode(&pcm, &mut c_packet);
    assert_eq!(rust_len as i32, c_len, "LFE encode length mismatch");
    assert_eq!(
        &rust_packet[..rust_len],
        &c_packet[..c_len as usize],
        "LFE encode payload mismatch"
    );

    internals::set_lfe(&mut rust_enc, Lfe::Disabled);
    assert_eq!(c_enc.set_lfe(Lfe::Disabled), 0, "C OPUS_SET_LFE(0) failed");

    let rust_len = rust_enc
        .encode(&pcm, &mut rust_packet)
        .expect("LFE-clear encode failed");
    let c_len = c_enc.encode(&pcm, &mut c_packet);
    assert_eq!(rust_len as i32, c_len, "LFE-clear encode length mismatch");
    assert_eq!(
        &rust_packet[..rust_len],
        &c_packet[..c_len as usize],
        "LFE-clear encode payload mismatch"
    );
}

#[test]
fn energy_mask_ctl_semantics_match_c() {
    let mut rust_enc = Encoder::new(
        SampleRate::Hz48000,
        Channels::Mono,
        Application::RestrictedCelt,
    )
    .expect("rust create");
    let mut c_enc = CEncoder::new(OPUS_APPLICATION_RESTRICTED_CELT);
    let pcm = vec![0i16; 960];
    let mut rust_packet = vec![0u8; 1276];
    let mut c_packet = vec![0u8; 1276];

    let mut mask = vec![0.0f32; 21];
    for (i, value) in mask.iter_mut().enumerate() {
        *value = -0.2 + i as f32 * 0.01;
    }

    internals::set_energy_mask(&mut rust_enc, Some(&mask)).expect("rust set_energy_mask");
    assert_eq!(
        c_enc.set_energy_mask(Some(&mask)),
        0,
        "C OPUS_SET_ENERGY_MASK failed"
    );

    let rust_len = rust_enc
        .encode(&pcm, &mut rust_packet)
        .expect("energy-mask encode failed");
    let c_len = c_enc.encode(&pcm, &mut c_packet);
    assert_eq!(rust_len as i32, c_len, "energy-mask encode length mismatch");
    assert_eq!(
        &rust_packet[..rust_len],
        &c_packet[..c_len as usize],
        "energy-mask encode payload mismatch"
    );

    internals::set_energy_mask(&mut rust_enc, None).expect("rust clear energy_mask");
    assert_eq!(
        c_enc.set_energy_mask(None),
        0,
        "C OPUS_SET_ENERGY_MASK(NULL) failed"
    );

    let rust_len = rust_enc
        .encode(&pcm, &mut rust_packet)
        .expect("energy-mask-clear encode failed");
    let c_len = c_enc.encode(&pcm, &mut c_packet);
    assert_eq!(
        rust_len as i32, c_len,
        "energy-mask-clear encode length mismatch"
    );
    assert_eq!(
        &rust_packet[..rust_len],
        &c_packet[..c_len as usize],
        "energy-mask-clear encode payload mismatch"
    );
}
