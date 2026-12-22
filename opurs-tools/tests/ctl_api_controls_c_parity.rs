#![allow(unsafe_code, reason = "calls the C reference library")]

#[cfg(feature = "qext")]
use std::ffi::c_void;

#[cfg(feature = "qext")]
use libopus_sys::{
    OPUS_APPLICATION_AUDIO, opus_decode as c_opus_decode,
    opus_encoder_create as c_opus_encoder_create, opus_encoder_ctl as c_opus_encoder_ctl,
    opus_encoder_destroy as c_opus_encoder_destroy,
    opus_multistream_decode as c_opus_multistream_decode,
    opus_multistream_decoder_create as c_opus_multistream_decoder_create,
    opus_multistream_decoder_ctl as c_opus_multistream_decoder_ctl,
    opus_multistream_decoder_destroy as c_opus_multistream_decoder_destroy,
    opus_multistream_encoder_create as c_opus_multistream_encoder_create,
    opus_multistream_encoder_ctl as c_opus_multistream_encoder_ctl,
    opus_multistream_encoder_destroy as c_opus_multistream_encoder_destroy,
};
#[cfg(feature = "qext")]
use libopus_sys::{
    OPUS_GET_FINAL_RANGE_REQUEST, OPUS_GET_IGNORE_EXTENSIONS_REQUEST, OPUS_GET_QEXT_REQUEST,
    OPUS_SET_IGNORE_EXTENSIONS_REQUEST, OPUS_SET_QEXT_REQUEST,
};
#[cfg(all(feature = "osce", feature = "dnn"))]
use libopus_sys::{OPUS_GET_OSCE_BWE_REQUEST, OPUS_SET_OSCE_BWE_REQUEST};
#[cfg(any(feature = "qext", all(feature = "dnn", feature = "osce")))]
use libopus_sys::{
    opus_decoder_create as c_opus_decoder_create, opus_decoder_ctl as c_opus_decoder_ctl,
    opus_decoder_destroy as c_opus_decoder_destroy,
};
#[cfg(all(feature = "osce", feature = "dnn"))]
use opurs::OsceBwe;
#[cfg(feature = "qext")]
use opurs::internals::{
    OpusExtensionData, opus_packet_extensions_generate, opus_packet_extensions_parse,
    opus_packet_parse_impl,
};
#[cfg(feature = "qext")]
use opurs::internals::{
    ec_dec_bit_logp as r_ec_dec_bit_logp, ec_dec_init as r_ec_dec_init,
    ec_dec_uint as r_ec_dec_uint, ec_tell_frac as r_ec_tell_frac,
};
#[cfg(feature = "qext")]
use opurs::packet::{pad, unpad, unpad_multistream};
#[cfg(feature = "qext")]
use opurs::{
    Application, Bitrate, Encoder, Input,
    multistream::{self, Layout, MappingFamily},
    projection::{self, DemixingMatrix},
};
#[cfg(any(feature = "qext", feature = "dnn"))]
use opurs::{Channels, Decoder, SampleRate};
#[cfg(feature = "qext")]
use opurs::{Complexity, Extensions, Qext};

#[cfg(feature = "qext")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct COpusExtensionData {
    id: i32,
    frame: i32,
    data: *const u8,
    len: i32,
}

#[cfg(feature = "qext")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CEcCtx {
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

#[cfg(feature = "qext")]
unsafe extern "C" {
    #[link_name = "opus_packet_extensions_parse"]
    fn c_opus_packet_extensions_parse(
        data: *const u8,
        len: i32,
        extensions: *mut COpusExtensionData,
        nb_extensions: *mut i32,
        nb_frames: i32,
    ) -> i32;
    #[link_name = "ec_dec_init"]
    fn c_ec_dec_init(dec: *mut CEcCtx, buf: *mut u8, storage: u32);
    #[link_name = "ec_dec_bit_logp"]
    fn c_ec_dec_bit_logp(dec: *mut CEcCtx, logp: u32) -> i32;
    #[link_name = "ec_dec_uint"]
    fn c_ec_dec_uint(dec: *mut CEcCtx, ft: u32) -> u32;
    #[link_name = "ec_tell_frac"]
    fn c_ec_tell_frac(dec: *mut CEcCtx) -> u32;
    fn opus_projection_decoder_create(
        Fs: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        demixing_matrix: *const u8,
        demixing_matrix_size: i32,
        error: *mut i32,
    ) -> *mut c_void;
    fn opus_projection_decoder_ctl(st: *mut c_void, request: i32, ...) -> i32;
    fn opus_projection_decode(
        st: *mut c_void,
        data: *const u8,
        len: i32,
        pcm: *mut i16,
        frame_size: i32,
        decode_fec: i32,
    ) -> i32;
    fn opus_projection_decoder_destroy(st: *mut c_void);
}

#[cfg(feature = "qext")]
const SAMPLE_RATE_96K: i32 = 96_000;
#[cfg(feature = "qext")]
const FRAME_SIZE_20MS_96K: i32 = 1920;
#[cfg(feature = "qext")]
const QEXT_EXTENSION_ID: i32 = 124;

#[cfg(feature = "qext")]
fn stereo_pcm(seed: u32) -> Vec<i16> {
    let samples = FRAME_SIZE_20MS_96K as usize * 2;
    (0..samples)
        .map(|i| {
            let x = seed.wrapping_mul(1103515245).wrapping_add(i as u32 * 12345);
            ((x >> 7) as i16).wrapping_sub(16384)
        })
        .collect()
}

#[cfg(feature = "qext")]
fn quad_pcm(seed: u32) -> Vec<i16> {
    let samples = FRAME_SIZE_20MS_96K as usize * 4;
    (0..samples)
        .map(|i| {
            let x = seed
                .wrapping_mul(1664525)
                .wrapping_add((i as u32).wrapping_mul(1013904223));
            ((x >> 8) as i16).wrapping_sub(8192)
        })
        .collect()
}

#[cfg(feature = "qext")]
fn parse_padding_extensions(packet: &[u8]) -> Vec<i32> {
    let mut toc = 0u8;
    let mut sizes = [0i16; 48];
    let mut packet_offset = 0i32;
    let mut padding_len = 0i32;

    let nb_frames = opus_packet_parse_impl(
        packet,
        false,
        Some(&mut toc),
        None,
        &mut sizes,
        None,
        Some(&mut packet_offset),
        Some(&mut padding_len),
    );
    assert!(nb_frames > 0, "failed to parse opus packet");
    assert!(padding_len > 0, "packet has no padding/extensions");

    let padding_start = (packet_offset - padding_len) as usize;
    let padding_end = packet_offset as usize;
    let exts = opus_packet_extensions_parse(&packet[padding_start..padding_end], 64, nb_frames)
        .expect("failed to parse packet extensions");

    exts.into_iter().map(|e| e.id).collect()
}

#[cfg(feature = "qext")]
fn first_qext_payload(packet: &[u8]) -> Option<Vec<u8>> {
    let mut toc = 0u8;
    let mut sizes = [0i16; 48];
    let mut packet_offset = 0i32;
    let mut padding_len = 0i32;
    let nb_frames = opus_packet_parse_impl(
        packet,
        false,
        Some(&mut toc),
        None,
        &mut sizes,
        None,
        Some(&mut packet_offset),
        Some(&mut padding_len),
    );
    if nb_frames <= 0 || padding_len <= 0 {
        return None;
    }
    let padding_start = (packet_offset - padding_len) as usize;
    let padding_end = packet_offset as usize;
    let exts =
        opus_packet_extensions_parse(&packet[padding_start..padding_end], 64, nb_frames).ok()?;
    exts.into_iter()
        .find(|e| e.id == QEXT_EXTENSION_ID && e.frame == 0)
        .map(|e| e.data)
}

#[cfg(feature = "qext")]
fn first_qext_payload_c(packet: &[u8]) -> Option<Vec<u8>> {
    let mut toc = 0u8;
    let mut sizes = [0i16; 48];
    let mut packet_offset = 0i32;
    let mut padding_len = 0i32;
    let nb_frames = opus_packet_parse_impl(
        packet,
        false,
        Some(&mut toc),
        None,
        &mut sizes,
        None,
        Some(&mut packet_offset),
        Some(&mut padding_len),
    );
    if nb_frames <= 0 || padding_len <= 0 {
        return None;
    }
    let padding_start = (packet_offset - padding_len) as usize;
    let padding_end = packet_offset as usize;
    let padding = &packet[padding_start..padding_end];
    let mut exts = [COpusExtensionData::default(); 64];
    let mut nb_exts = exts.len() as i32;
    // SAFETY: `padding` is readable for its whole length, and C writes at most `nb_exts` entries,
    // the length of `exts`.
    let ret = unsafe {
        c_opus_packet_extensions_parse(
            padding.as_ptr(),
            padding.len() as i32,
            exts.as_mut_ptr(),
            &mut nb_exts,
            nb_frames,
        )
    };
    if ret != 0 || nb_exts < 0 {
        return None;
    }
    for ext in exts.iter().take(nb_exts as usize) {
        if ext.id == QEXT_EXTENSION_ID && ext.frame == 0 && !ext.data.is_null() && ext.len >= 0 {
            // SAFETY: C set `ext.data` to `ext.len` bytes inside `padding`, which is still
            // borrowed, and the checks above exclude a null pointer and a negative length.
            let bytes = unsafe { std::slice::from_raw_parts(ext.data, ext.len as usize) }.to_vec();
            return Some(bytes);
        }
    }
    None
}

#[cfg(feature = "qext")]
fn ilog_u32(v: u32) -> i32 {
    32 - v.leading_zeros() as i32
}

#[cfg(feature = "qext")]
fn decode_qext_header_rust(payload: &[u8]) -> (i32, i32, i32, i32, i32, u32) {
    let mut buf = payload.to_vec();
    let mut dec = r_ec_dec_init(&mut buf);
    let qext_end = if r_ec_dec_bit_logp(&mut dec, 1) != 0 {
        14
    } else {
        2
    };
    let qext_intensity = r_ec_dec_uint(&mut dec, (qext_end + 1) as u32) as i32;
    let qext_dual = if qext_intensity != 0 {
        r_ec_dec_bit_logp(&mut dec, 1)
    } else {
        0
    };
    let tell = dec.nbits_total - ilog_u32(dec.rng);
    let qext_intra = if tell + 3 <= payload.len() as i32 * 8 {
        r_ec_dec_bit_logp(&mut dec, 3)
    } else {
        0
    };
    (
        qext_end,
        qext_intensity,
        qext_dual,
        qext_intra,
        r_ec_tell_frac(&dec) as i32,
        dec.rng,
    )
}

#[cfg(feature = "qext")]
fn decode_qext_header_c(payload: &[u8]) -> (i32, i32, i32, i32, i32, u32) {
    let mut buf = payload.to_vec();
    let mut dec = CEcCtx::default();
    // SAFETY: `dec` is a live local, `buf` has the length given here, and it outlives every use of
    // `dec`.
    unsafe {
        c_ec_dec_init(&mut dec, buf.as_mut_ptr(), buf.len() as u32);
    }
    // SAFETY: `dec` was initialized over `buf`, which is still live, and C reads no byte past the
    // length it was given.
    let qext_end = if unsafe { c_ec_dec_bit_logp(&mut dec, 1) } != 0 {
        14
    } else {
        2
    };
    // SAFETY: `dec` was initialized over `buf`, which is still live, and C reads no byte past the
    // length it was given. The range is at least 3, and C requires more than 1.
    let qext_intensity = unsafe { c_ec_dec_uint(&mut dec, (qext_end + 1) as u32) } as i32;
    let qext_dual = if qext_intensity != 0 {
        // SAFETY: `dec` was initialized over `buf`, which is still live, and C reads no byte past
        // the length it was given.
        unsafe { c_ec_dec_bit_logp(&mut dec, 1) }
    } else {
        0
    };
    let tell = dec.nbits_total - ilog_u32(dec.rng);
    let qext_intra = if tell + 3 <= payload.len() as i32 * 8 {
        // SAFETY: `dec` was initialized over `buf`, which is still live, and C reads no byte past
        // the length it was given.
        unsafe { c_ec_dec_bit_logp(&mut dec, 3) }
    } else {
        0
    };
    (
        qext_end,
        qext_intensity,
        qext_dual,
        qext_intra,
        // SAFETY: C only reads the live local `dec`.
        unsafe { c_ec_tell_frac(&mut dec) } as i32,
        dec.rng,
    )
}

#[cfg(feature = "qext")]
fn decode_single_raw(
    packet: &[u8],
    extensions: Extensions,
) -> (Result<usize, opurs::Error>, Vec<i16>, u32) {
    let mut dec = Decoder::new(SampleRate::Hz96000, Channels::Stereo).expect("decoder create");
    dec.set_extensions(extensions);

    let mut pcm = vec![0i16; FRAME_SIZE_20MS_96K as usize * 2];
    let ret = dec.decode(Input::Packet(packet), &mut pcm);
    (ret, pcm, dec.final_range())
}

#[cfg(feature = "qext")]
fn decode_single_c(packet: &[u8], extensions: Extensions) -> (i32, Vec<i16>, u32) {
    let mut err = 0i32;
    // SAFETY: C validates every argument, and it writes its status into the live local `err`.
    let dec = unsafe { c_opus_decoder_create(SAMPLE_RATE_96K, 2, &mut err as *mut _) };
    assert!(!dec.is_null(), "c decoder create failed: {err}");
    if extensions == Extensions::Disabled {
        // SAFETY: `dec` is a live C decoder, and this request reads exactly one `opus_int32`.
        let set_ret = unsafe { c_opus_decoder_ctl(dec, OPUS_SET_IGNORE_EXTENSIONS_REQUEST, 1i32) };
        assert_eq!(set_ret, 0, "c set ignore_extensions failed: {set_ret}");
    }
    let mut pcm = vec![0i16; FRAME_SIZE_20MS_96K as usize * 2];
    // SAFETY: `dec` is a live C decoder, `packet` is readable for its whole length, and `pcm` has
    // room for `FRAME_SIZE_20MS_96K` samples per channel.
    let ret = unsafe {
        c_opus_decode(
            dec,
            packet.as_ptr(),
            packet.len() as i32,
            pcm.as_mut_ptr(),
            FRAME_SIZE_20MS_96K,
            0,
        )
    };
    let mut rng = 0u32;
    let rng_ret =
        // SAFETY: `dec` is a live C decoder, and this request writes exactly one `opus_uint32` into
        // the live local `rng`.
        unsafe { c_opus_decoder_ctl(dec, OPUS_GET_FINAL_RANGE_REQUEST, &mut rng as *mut _) };
    assert_eq!(rng_ret, 0, "c get final range failed: {rng_ret}");
    // SAFETY: `dec` is a live C decoder, and nothing uses it after this call.
    unsafe { c_opus_decoder_destroy(dec) };
    (ret, pcm, rng)
}

#[cfg(feature = "qext")]
fn decode_single(packet: &[u8], extensions: Extensions) -> (Vec<i16>, u32) {
    let (ret, pcm, final_range) = decode_single_raw(packet, extensions);
    assert_eq!(
        ret.unwrap(),
        FRAME_SIZE_20MS_96K as usize,
        "single decode failed"
    );
    (pcm, final_range)
}

#[cfg(feature = "qext")]
fn decode_ms_raw(
    packet: &[u8],
    extensions: Extensions,
) -> (Result<usize, opurs::Error>, Vec<i16>, u32) {
    let layout = Layout::new(1, 1, &[0, 1]).expect("layout");
    let mut dec =
        multistream::Decoder::new(SampleRate::Hz96000, &layout).expect("ms decoder create");
    dec.stream_mut(0)
        .expect("stream decoder")
        .set_extensions(extensions);

    let mut pcm = vec![0i16; FRAME_SIZE_20MS_96K as usize * 2];
    let ret = dec.decode(Input::Packet(packet), &mut pcm);
    (ret, pcm, dec.final_range())
}

#[cfg(feature = "qext")]
fn decode_ms_c(packet: &[u8], extensions: Extensions) -> (i32, Vec<i16>, u32) {
    let mut err = 0i32;
    let mapping = [0u8, 1u8];
    // SAFETY: C validates the counts before it reads the entries of `mapping`, one per channel, and
    // it writes its status into the live local `err`.
    let dec = unsafe {
        c_opus_multistream_decoder_create(SAMPLE_RATE_96K, 2, 1, 1, mapping.as_ptr(), &mut err)
    };
    assert!(!dec.is_null(), "c ms decoder create failed: {err}");
    if extensions == Extensions::Disabled {
        // SAFETY: `dec` is a live C multistream decoder, and this request reads exactly one
        // `opus_int32`.
        let set_ret = unsafe {
            c_opus_multistream_decoder_ctl(dec, OPUS_SET_IGNORE_EXTENSIONS_REQUEST, 1i32)
        };
        assert_eq!(set_ret, 0, "c ms set ignore_extensions failed: {set_ret}");
    }
    let mut pcm = vec![0i16; FRAME_SIZE_20MS_96K as usize * 2];
    // SAFETY: `dec` is a live C multistream decoder, `packet` is readable for its whole length, and
    // `pcm` has room for `FRAME_SIZE_20MS_96K` samples per channel.
    let ret = unsafe {
        c_opus_multistream_decode(
            dec,
            packet.as_ptr(),
            packet.len() as i32,
            pcm.as_mut_ptr(),
            FRAME_SIZE_20MS_96K,
            0,
        )
    };
    let mut rng = 0u32;
    // SAFETY: `dec` is a live C multistream decoder, and this request writes exactly one
    // `opus_uint32` into the live local `rng`.
    let rng_ret = unsafe {
        c_opus_multistream_decoder_ctl(dec, OPUS_GET_FINAL_RANGE_REQUEST, &mut rng as *mut _)
    };
    assert_eq!(rng_ret, 0, "c ms get final range failed: {rng_ret}");
    // SAFETY: `dec` is a live C multistream decoder, and nothing uses it after this call.
    unsafe { c_opus_multistream_decoder_destroy(dec) };
    (ret, pcm, rng)
}

#[cfg(feature = "qext")]
fn decode_ms(packet: &[u8], extensions: Extensions) -> (Vec<i16>, u32) {
    let (ret, pcm, final_range) = decode_ms_raw(packet, extensions);
    assert_eq!(
        ret.unwrap(),
        FRAME_SIZE_20MS_96K as usize,
        "multistream decode failed"
    );
    (pcm, final_range)
}

#[cfg(feature = "qext")]
fn make_projection_codec_pair() -> (projection::Encoder, i32, i32, Vec<u8>) {
    let enc = projection::Encoder::new(
        SampleRate::Hz96000,
        4,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder create");
    let streams = enc.layout().streams() as i32;
    let coupled_streams = enc.layout().coupled_streams() as i32;
    let demixing = enc.demixing_matrix().as_bytes().to_vec();

    (enc, streams, coupled_streams, demixing)
}

#[cfg(feature = "qext")]
fn decode_projection(
    packet: &[u8],
    streams: i32,
    coupled_streams: i32,
    demixing: &[u8],
    extensions: Extensions,
) -> (Vec<i16>, u32) {
    let (ret, pcm, final_range) =
        decode_projection_raw(packet, streams, coupled_streams, demixing, extensions);
    assert_eq!(
        ret.unwrap(),
        FRAME_SIZE_20MS_96K as usize,
        "projection decode failed"
    );
    (pcm, final_range)
}

#[cfg(feature = "qext")]
fn decode_projection_raw(
    packet: &[u8],
    streams: i32,
    coupled_streams: i32,
    demixing: &[u8],
    extensions: Extensions,
) -> (Result<usize, opurs::Error>, Vec<i16>, u32) {
    let layout = Layout::new(streams as u8, coupled_streams as u8, &[0, 1, 2, 3]).expect("layout");
    let matrix = DemixingMatrix::new(demixing, 0);
    let mut dec = projection::Decoder::new(SampleRate::Hz96000, &layout, &matrix)
        .expect("projection decoder create");
    for stream in 0..layout.streams() {
        dec.stream_mut(stream)
            .expect("stream decoder")
            .set_extensions(extensions);
    }

    let mut pcm = vec![0i16; FRAME_SIZE_20MS_96K as usize * 4];
    let ret = dec.decode(Input::Packet(packet), &mut pcm);
    (ret, pcm, dec.final_range())
}

#[cfg(feature = "qext")]
fn decode_projection_c(
    packet: &[u8],
    streams: i32,
    coupled_streams: i32,
    demixing: &[u8],
    extensions: Extensions,
) -> (i32, Vec<i16>, u32) {
    let mut err = 0i32;
    // SAFETY: C only reads `demixing`, for the `demixing.len()` bytes given here, and writes its
    // status into the live local `err`.
    let dec = unsafe {
        opus_projection_decoder_create(
            SAMPLE_RATE_96K,
            4,
            streams,
            coupled_streams,
            demixing.as_ptr(),
            demixing.len() as i32,
            &mut err as *mut _,
        )
    };
    assert!(!dec.is_null(), "c projection decoder create failed: {err}");
    if extensions == Extensions::Disabled {
        let set_ret =
            // SAFETY: `dec` is a live C projection decoder, and this request reads exactly one
            // `opus_int32`.
            unsafe { opus_projection_decoder_ctl(dec, OPUS_SET_IGNORE_EXTENSIONS_REQUEST, 1i32) };
        assert_eq!(
            set_ret, 0,
            "c projection set ignore_extensions failed: {set_ret}"
        );
    }
    let mut pcm = vec![0i16; FRAME_SIZE_20MS_96K as usize * 4];
    // SAFETY: `dec` is a live C projection decoder, `packet` is readable for its whole length, and
    // `pcm` has room for `FRAME_SIZE_20MS_96K` samples per channel.
    let ret = unsafe {
        opus_projection_decode(
            dec,
            packet.as_ptr(),
            packet.len() as i32,
            pcm.as_mut_ptr(),
            FRAME_SIZE_20MS_96K,
            0,
        )
    };
    let mut rng = 0u32;
    // SAFETY: `dec` is a live C projection decoder, and this request writes exactly one
    // `opus_uint32` into the live local `rng`.
    let rng_ret = unsafe {
        opus_projection_decoder_ctl(dec, OPUS_GET_FINAL_RANGE_REQUEST, &mut rng as *mut _)
    };
    assert_eq!(rng_ret, 0, "c projection get final range failed: {rng_ret}");
    // SAFETY: `dec` is a live C projection decoder, and nothing uses it after this call.
    unsafe { opus_projection_decoder_destroy(dec) };
    (ret, pcm, rng)
}

#[cfg(feature = "qext")]
fn packet_padding_bounds(packet: &[u8]) -> Option<(usize, usize, i32)> {
    let mut toc = 0u8;
    let mut sizes = [0i16; 48];
    let mut packet_offset = 0i32;
    let mut padding_len = 0i32;
    let nb_frames = opus_packet_parse_impl(
        packet,
        false,
        Some(&mut toc),
        None,
        &mut sizes,
        None,
        Some(&mut packet_offset),
        Some(&mut padding_len),
    );
    if nb_frames <= 0 || padding_len <= 0 {
        return None;
    }

    let start = (packet_offset - padding_len) as usize;
    let end = packet_offset as usize;
    if end <= start || end > packet.len() {
        return None;
    }
    Some((start, end, nb_frames))
}

#[cfg(feature = "qext")]
fn find_malformed_extension_packet(packet: &[u8]) -> Option<Vec<u8>> {
    let (padding_start, padding_end, nb_frames) = packet_padding_bounds(packet)?;
    let xor_masks = [0x01u8, 0x20, 0x40, 0x80, 0xFF];
    let set_values = [0x00u8, 0x01, 0x20, 0x40, 0x7F, 0x80, 0xFF];
    let pair_values = [(0x00u8, 0xFFu8), (0xFF, 0x00), (0xFF, 0xFF), (0x7F, 0x80)];

    for idx in padding_start..padding_end {
        for mask in xor_masks {
            let mut mutated = packet.to_vec();
            mutated[idx] ^= mask;
            if mutated[idx] == packet[idx] {
                continue;
            }
            if opus_packet_extensions_parse(&mutated[padding_start..padding_end], 64, nb_frames)
                .is_err()
            {
                return Some(mutated);
            }
        }
        for value in set_values {
            if value == packet[idx] {
                continue;
            }
            let mut mutated = packet.to_vec();
            mutated[idx] = value;
            if opus_packet_extensions_parse(&mutated[padding_start..padding_end], 64, nb_frames)
                .is_err()
            {
                return Some(mutated);
            }
        }
        if idx + 1 < padding_end {
            for (a, b) in pair_values {
                let mut mutated = packet.to_vec();
                mutated[idx] = a;
                mutated[idx + 1] = b;
                if opus_packet_extensions_parse(&mutated[padding_start..padding_end], 64, nb_frames)
                    .is_err()
                {
                    return Some(mutated);
                }
            }
        }
    }
    None
}

#[cfg(feature = "qext")]
fn mutate_extension_packet(packet: &[u8]) -> Option<Vec<u8>> {
    let (padding_start, _padding_end, _nb_frames) = packet_padding_bounds(packet)?;
    let mut mutated = packet.to_vec();
    mutated[padding_start] ^= 0x80;
    if mutated[padding_start] == packet[padding_start] {
        mutated[padding_start] = packet[padding_start].wrapping_add(1);
    }
    Some(mutated)
}

#[cfg(feature = "qext")]
fn locate_last_stream(packet: &[u8], nb_streams: i32) -> Option<(usize, usize)> {
    let mut offset = 0usize;
    let mut remaining = packet.len() as i32;
    for _ in 0..nb_streams - 1 {
        if remaining <= 0 {
            return None;
        }
        let mut toc = 0u8;
        let mut sizes = [0i16; 48];
        let mut packet_offset = 0i32;
        let ret = opus_packet_parse_impl(
            &packet[offset..offset + remaining as usize],
            true,
            Some(&mut toc),
            None,
            &mut sizes,
            None,
            Some(&mut packet_offset),
            None,
        );
        if ret < 0 || packet_offset <= 0 || packet_offset > remaining {
            return None;
        }
        offset += packet_offset as usize;
        remaining -= packet_offset;
    }
    Some((offset, packet.len()))
}

#[cfg(feature = "qext")]
fn build_projection_packet_with_forced_qext(
    enc: &mut projection::Encoder,
    streams: i32,
    seed: u32,
) -> Option<Vec<u8>> {
    let pcm = quad_pcm(seed);
    let mut packet = vec![0u8; 6000];
    let len = match enc.encode(&pcm, &mut packet) {
        Ok(l) => l,
        Err(_) => return None,
    };
    if len == 0 {
        return None;
    }
    packet.truncate(len);

    let (last_off, last_end) = locate_last_stream(&packet, streams)?;
    let old_last_len = last_end - last_off;
    let new_last_len = old_last_len + 64;
    let mut padded = vec![0u8; packet.len() + 64];
    padded[..packet.len()].copy_from_slice(&packet);
    if pad(&mut padded[last_off..last_off + new_last_len], old_last_len).is_err() {
        return None;
    }
    padded.truncate(last_off + new_last_len);

    let (padding_start, padding_end, nb_frames) = packet_padding_bounds(&padded[last_off..])?;
    let padding = &mut padded[last_off + padding_start..last_off + padding_end];
    let exts = [OpusExtensionData {
        id: QEXT_EXTENSION_ID,
        frame: 0,
        data: vec![0x11, 0x22, 0x33, 0x44],
    }];
    if opus_packet_extensions_generate(padding, &exts, nb_frames, true).is_err() {
        return None;
    }
    let ids = opus_packet_extensions_parse(padding, 64, nb_frames)
        .ok()?
        .into_iter()
        .map(|e| e.id)
        .collect::<Vec<_>>();
    if !ids.contains(&QEXT_EXTENSION_ID) {
        return None;
    }
    Some(padded)
}

#[cfg(feature = "qext")]
#[test]
fn qext_and_ignore_extensions_ctl_get_path_matches_c() {
    let mut rust_enc = Encoder::new(SampleRate::Hz96000, Channels::Stereo, Application::Audio)
        .expect("encoder create");
    let mut c_err = 0i32;
    let c_enc =
        // SAFETY: C validates every argument, and it writes its status into the live local `c_err`.
        unsafe { c_opus_encoder_create(SAMPLE_RATE_96K, 2, OPUS_APPLICATION_AUDIO, &mut c_err) };
    assert!(!c_enc.is_null(), "c encoder create failed: {c_err}");

    for qext in [Qext::Disabled, Qext::Enabled, Qext::Disabled] {
        rust_enc.set_qext(qext);
        // SAFETY: `c_enc` is a live C encoder, and this request reads exactly one `opus_int32`.
        let set_ret = unsafe { c_opus_encoder_ctl(c_enc, OPUS_SET_QEXT_REQUEST, i32::from(qext)) };
        assert_eq!(set_ret, 0, "c encoder set qext failed: {set_ret}");

        let mut c_qext = 0i32;
        // SAFETY: `c_enc` is a live C encoder, and this request writes exactly one `opus_int32`
        // into the live local `c_qext`.
        let get_ret = unsafe { c_opus_encoder_ctl(c_enc, OPUS_GET_QEXT_REQUEST, &mut c_qext) };
        assert_eq!(get_ret, 0, "c encoder get qext failed: {get_ret}");
        assert_eq!(i32::from(rust_enc.qext()), c_qext);
    }
    // SAFETY: `c_enc` is a live C encoder, and nothing uses it after this call.
    unsafe { c_opus_encoder_destroy(c_enc) };

    let mut rust_dec = Decoder::new(SampleRate::Hz96000, Channels::Stereo).expect("decoder create");
    // SAFETY: C validates every argument, and it writes its status into the live local `c_err`.
    let c_dec = unsafe { c_opus_decoder_create(SAMPLE_RATE_96K, 2, &mut c_err) };
    assert!(!c_dec.is_null(), "c decoder create failed: {c_err}");

    for extensions in [
        Extensions::Enabled,
        Extensions::Disabled,
        Extensions::Enabled,
    ] {
        rust_dec.set_extensions(extensions);
        let request = OPUS_SET_IGNORE_EXTENSIONS_REQUEST;
        // SAFETY: `c_dec` is a live C decoder, and this request reads exactly one `opus_int32`.
        let set_ret = unsafe { c_opus_decoder_ctl(c_dec, request, i32::from(extensions)) };
        assert_eq!(
            set_ret, 0,
            "c decoder set ignore_extensions failed: {set_ret}"
        );

        let mut c_ignore = 0i32;
        let get_ret =
            // SAFETY: `c_dec` is a live C decoder, and this request writes exactly one `opus_int32`
            // into the live local `c_ignore`.
            unsafe { c_opus_decoder_ctl(c_dec, OPUS_GET_IGNORE_EXTENSIONS_REQUEST, &mut c_ignore) };
        assert_eq!(
            get_ret, 0,
            "c decoder get ignore_extensions failed: {get_ret}"
        );
        assert_eq!(i32::from(rust_dec.extensions()), c_ignore);
    }
    // SAFETY: `c_dec` is a live C decoder, and nothing uses it after this call.
    unsafe { c_opus_decoder_destroy(c_dec) };

    let mapping = [0u8, 1u8];
    let layout = Layout::new(1, 1, &mapping).expect("layout");
    let mut rust_ms_enc =
        multistream::Encoder::new(SampleRate::Hz96000, &layout, Application::Audio)
            .expect("ms encoder create");
    // SAFETY: C validates the counts before it reads the entries of `mapping`, one per channel, and
    // it writes its status into the live local `c_err`.
    let c_ms_enc = unsafe {
        c_opus_multistream_encoder_create(
            SAMPLE_RATE_96K,
            2,
            1,
            1,
            mapping.as_ptr(),
            OPUS_APPLICATION_AUDIO,
            &mut c_err,
        )
    };
    assert!(!c_ms_enc.is_null(), "c ms encoder create failed: {c_err}");

    for qext in [Qext::Disabled, Qext::Enabled, Qext::Disabled] {
        rust_ms_enc.set_qext(qext);
        // SAFETY: `c_ms_enc` is a live C multistream encoder, and this request reads exactly one
        // `opus_int32`.
        let set_ret = unsafe {
            c_opus_multistream_encoder_ctl(c_ms_enc, OPUS_SET_QEXT_REQUEST, i32::from(qext))
        };
        assert_eq!(set_ret, 0, "c ms encoder set qext failed: {set_ret}");

        let mut c_qext = 0i32;
        let get_ret =
            // SAFETY: `c_ms_enc` is a live C multistream encoder, and this request writes exactly
            // one `opus_int32` into the live local `c_qext`.
            unsafe { c_opus_multistream_encoder_ctl(c_ms_enc, OPUS_GET_QEXT_REQUEST, &mut c_qext) };
        assert_eq!(get_ret, 0, "c ms encoder get qext failed: {get_ret}");
        assert_eq!(i32::from(rust_ms_enc.qext()), c_qext);
    }
    // SAFETY: `c_ms_enc` is a live C multistream encoder, and nothing uses it after this call.
    unsafe { c_opus_multistream_encoder_destroy(c_ms_enc) };
}

#[cfg(feature = "qext")]
#[test]
fn decoder_ignore_extensions_matches_unpadded_decode_for_real_qext_packets() {
    for seed in 1..=40u32 {
        let mut enc = Encoder::new(SampleRate::Hz96000, Channels::Stereo, Application::Audio)
            .expect("encoder create");
        enc.set_bitrate(Bitrate::BitsPerSecond(128_000));
        enc.set_complexity(Complexity::try_from(10).unwrap());
        enc.set_qext(Qext::Enabled);

        let pcm = stereo_pcm(seed);
        let mut packet = vec![0u8; 4000];
        let len = enc.encode(&pcm, &mut packet).expect("encode failed");
        assert!(len > 0, "encode returned zero");
        packet.truncate(len);

        let ext_ids = parse_padding_extensions(&packet);
        if !ext_ids.contains(&QEXT_EXTENSION_ID) {
            continue;
        }

        let mut unpadded = packet.clone();
        let unpadded_len = unpad(&mut unpadded).expect("packet unpad failed");
        unpadded.truncate(unpadded_len);

        let (pcm_with_ext, rng_with_ext) = decode_single(&packet, Extensions::Enabled);
        let (pcm_ignored, rng_ignored) = decode_single(&packet, Extensions::Disabled);
        let (pcm_unpadded, rng_unpadded) = decode_single(&unpadded, Extensions::Enabled);
        {
            let (c_ret_with_ext, c_pcm_with_ext, c_rng_with_ext) =
                decode_single_c(&packet, Extensions::Enabled);
            assert_eq!(c_ret_with_ext, FRAME_SIZE_20MS_96K);
            let (c_ret_ignore, c_pcm_ignore, c_rng_ignore) =
                decode_single_c(&packet, Extensions::Disabled);
            assert_eq!(c_ret_ignore, FRAME_SIZE_20MS_96K);
            if pcm_with_ext != c_pcm_with_ext {
                let first_diff = pcm_with_ext
                    .iter()
                    .zip(c_pcm_with_ext.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(usize::MAX);
                let mut diff_count = 0usize;
                let mut max_abs_diff = 0i32;
                for (a, b) in pcm_with_ext.iter().zip(c_pcm_with_ext.iter()) {
                    let d = (*a as i32 - *b as i32).abs();
                    if d != 0 {
                        diff_count += 1;
                        max_abs_diff = max_abs_diff.max(d);
                    }
                }
                panic!(
                    "single-stream with-ext PCM mismatch (rust vs c): \
first_diff={first_diff}, rust_sample={}, c_sample={}, \
diff_count={diff_count}, max_abs_diff={max_abs_diff}, \
rust_with_ext_eq_ignore={}, rust_with_ext_eq_unpadded={}, \
c_with_ext_eq_ignore={}, rust_rng_with_ext={rng_with_ext}, c_rng_with_ext={c_rng_with_ext}, \
rust_rng_ignore={rng_ignored}, c_rng_ignore={c_rng_ignore}, seed={seed}, \
qext_payload_len={qext_len}, qext_payload_head={qext_head:?}, \
c_qext_payload_len={c_qext_len}, c_qext_payload_head={c_qext_head:?}, payloads_equal={payloads_equal}, \
rust_qext_hdr={rust_hdr:?}, c_qext_hdr={c_hdr:?}",
                    pcm_with_ext.get(first_diff).copied().unwrap_or(0),
                    c_pcm_with_ext.get(first_diff).copied().unwrap_or(0),
                    pcm_with_ext == pcm_ignored,
                    pcm_with_ext == pcm_unpadded,
                    c_pcm_with_ext == c_pcm_ignore,
                    qext_len = first_qext_payload(&packet).as_ref().map_or(0, |p| p.len()),
                    qext_head = first_qext_payload(&packet)
                        .map(|p| p.into_iter().take(16).collect::<Vec<_>>())
                        .unwrap_or_default(),
                    c_qext_len = first_qext_payload_c(&packet)
                        .as_ref()
                        .map_or(0, |p| p.len()),
                    c_qext_head = first_qext_payload_c(&packet)
                        .map(|p| p.into_iter().take(16).collect::<Vec<_>>())
                        .unwrap_or_default(),
                    payloads_equal = first_qext_payload(&packet) == first_qext_payload_c(&packet),
                    rust_hdr = first_qext_payload(&packet)
                        .map(|p| decode_qext_header_rust(&p))
                        .unwrap_or((0, 0, 0, 0, 0, 0)),
                    c_hdr = first_qext_payload_c(&packet)
                        .map(|p| decode_qext_header_c(&p))
                        .unwrap_or((0, 0, 0, 0, 0, 0)),
                );
            }
            assert_eq!(rng_with_ext, c_rng_with_ext);
            assert_eq!(pcm_ignored, c_pcm_ignore);
            assert_eq!(rng_ignored, c_rng_ignore);

            let (c_ret_unpadded, c_pcm_unpadded, c_rng_unpadded) =
                decode_single_c(&unpadded, Extensions::Enabled);
            assert_eq!(c_ret_unpadded, FRAME_SIZE_20MS_96K);
            assert_eq!(pcm_unpadded, c_pcm_unpadded);
            assert_eq!(rng_unpadded, c_rng_unpadded);
        }

        assert_eq!(
            pcm_ignored, pcm_unpadded,
            "ignore_extensions decode should match unpadded decode"
        );
        assert_eq!(
            rng_ignored, rng_unpadded,
            "ignore_extensions final range should match unpadded decode"
        );

        if pcm_with_ext != pcm_unpadded || rng_with_ext != rng_unpadded {
            return;
        }
    }

    panic!("failed to find a QEXT packet where extension-aware decode differs from unpadded");
}

#[cfg(feature = "qext")]
#[test]
fn ms_decoder_ignore_extensions_matches_unpadded_decode_for_real_qext_packets() {
    for seed in 1..=40u32 {
        let layout = Layout::new(1, 1, &[0, 1]).expect("layout");
        let mut enc = multistream::Encoder::new(SampleRate::Hz96000, &layout, Application::Audio)
            .expect("ms encoder create");
        enc.set_bitrate(Bitrate::BitsPerSecond(128_000));
        enc.set_complexity(Complexity::try_from(10).unwrap());
        enc.set_qext(Qext::Enabled);

        let pcm = stereo_pcm(seed.wrapping_add(1000));
        let mut packet = vec![0u8; 4000];
        let len = enc
            .encode(&pcm, &mut packet)
            .expect("multistream encode failed");
        assert!(len > 0, "multistream encode returned zero");
        packet.truncate(len);

        let ext_ids = parse_padding_extensions(&packet);
        if !ext_ids.contains(&QEXT_EXTENSION_ID) {
            continue;
        }

        let mut unpadded = packet.clone();
        let unpadded_len =
            unpad_multistream(&mut unpadded, 1).expect("multistream packet unpad failed");
        unpadded.truncate(unpadded_len);

        let (pcm_with_ext, rng_with_ext) = decode_ms(&packet, Extensions::Enabled);
        let (pcm_ignored, rng_ignored) = decode_ms(&packet, Extensions::Disabled);
        let (pcm_unpadded, rng_unpadded) = decode_ms(&unpadded, Extensions::Enabled);
        {
            let (c_ret_with_ext, c_pcm_with_ext, c_rng_with_ext) =
                decode_ms_c(&packet, Extensions::Enabled);
            assert_eq!(c_ret_with_ext, FRAME_SIZE_20MS_96K);
            assert_eq!(pcm_with_ext, c_pcm_with_ext);
            assert_eq!(rng_with_ext, c_rng_with_ext);

            let (c_ret_unpadded, c_pcm_unpadded, c_rng_unpadded) =
                decode_ms_c(&unpadded, Extensions::Enabled);
            assert_eq!(c_ret_unpadded, FRAME_SIZE_20MS_96K);
            assert_eq!(pcm_unpadded, c_pcm_unpadded);
            assert_eq!(rng_unpadded, c_rng_unpadded);
            assert_eq!(pcm_ignored, c_pcm_unpadded);
            assert_eq!(rng_ignored, c_rng_unpadded);
        }

        assert_eq!(
            pcm_ignored, pcm_unpadded,
            "multistream ignore_extensions decode should match unpadded decode"
        );
        assert_eq!(
            rng_ignored, rng_unpadded,
            "multistream ignore_extensions final range should match unpadded decode"
        );

        if pcm_with_ext != pcm_unpadded || rng_with_ext != rng_unpadded {
            return;
        }
    }

    panic!(
        "failed to find a multistream QEXT packet where extension-aware decode differs from unpadded"
    );
}

#[cfg(feature = "qext")]
#[test]
fn projection_decoder_ignore_extensions_matches_unpadded_decode_for_real_qext_packets() {
    let (mut enc, streams, coupled_streams, demixing) = make_projection_codec_pair();
    enc.set_bitrate(Bitrate::BitsPerSecond(256_000));
    enc.set_complexity(Complexity::try_from(10).unwrap());
    enc.set_qext(Qext::Enabled);

    for seed in 1..=60u32 {
        let pcm = quad_pcm(seed.wrapping_add(2000));
        let mut packet = vec![0u8; 6000];
        let len = enc
            .encode(&pcm, &mut packet)
            .expect("projection encode failed");
        assert!(len > 0, "projection encode returned zero");
        packet.truncate(len);

        let mut unpadded = packet.clone();
        let unpadded_len = match unpad_multistream(&mut unpadded, streams as usize) {
            Ok(len) if len < packet.len() => len,
            _ => continue,
        };
        unpadded.truncate(unpadded_len);

        let (pcm_with_ext, rng_with_ext) = decode_projection(
            &packet,
            streams,
            coupled_streams,
            &demixing,
            Extensions::Enabled,
        );
        let (pcm_ignored, rng_ignored) = decode_projection(
            &packet,
            streams,
            coupled_streams,
            &demixing,
            Extensions::Disabled,
        );
        let (pcm_unpadded, rng_unpadded) = decode_projection(
            &unpadded,
            streams,
            coupled_streams,
            &demixing,
            Extensions::Enabled,
        );
        {
            let (c_ret_with_ext, c_pcm_with_ext, c_rng_with_ext) = decode_projection_c(
                &packet,
                streams,
                coupled_streams,
                &demixing,
                Extensions::Enabled,
            );
            assert_eq!(c_ret_with_ext, FRAME_SIZE_20MS_96K);
            assert_eq!(pcm_with_ext, c_pcm_with_ext);
            assert_eq!(rng_with_ext, c_rng_with_ext);

            let (c_ret_unpadded, c_pcm_unpadded, c_rng_unpadded) = decode_projection_c(
                &unpadded,
                streams,
                coupled_streams,
                &demixing,
                Extensions::Enabled,
            );
            assert_eq!(c_ret_unpadded, FRAME_SIZE_20MS_96K);
            assert_eq!(pcm_unpadded, c_pcm_unpadded);
            assert_eq!(rng_unpadded, c_rng_unpadded);
            assert_eq!(pcm_ignored, c_pcm_unpadded);
            assert_eq!(rng_ignored, c_rng_unpadded);
        }

        assert_eq!(
            pcm_ignored, pcm_unpadded,
            "projection ignore_extensions decode should match unpadded decode"
        );
        assert_eq!(
            rng_ignored, rng_unpadded,
            "projection ignore_extensions final range should match unpadded decode"
        );

        if pcm_with_ext != pcm_unpadded || rng_with_ext != rng_unpadded {
            return;
        }
    }

    panic!("failed to find a projection packet where extension-aware decode differs from unpadded");
}

#[cfg(feature = "qext")]
#[test]
fn malformed_qext_extensions_fallback_matches_ignore_extensions_decode() {
    for seed in 1..=80u32 {
        let mut enc = Encoder::new(SampleRate::Hz96000, Channels::Stereo, Application::Audio)
            .expect("encoder create");
        enc.set_bitrate(Bitrate::BitsPerSecond(128_000));
        enc.set_complexity(Complexity::try_from(10).unwrap());
        enc.set_qext(Qext::Enabled);

        let pcm = stereo_pcm(seed.wrapping_add(5000));
        let mut packet = vec![0u8; 4000];
        let len = enc.encode(&pcm, &mut packet).expect("encode failed");
        assert!(len > 0, "encode returned zero");
        packet.truncate(len);

        let ext_ids = parse_padding_extensions(&packet);
        if !ext_ids.contains(&QEXT_EXTENSION_ID) {
            continue;
        }

        let malformed = match find_malformed_extension_packet(&packet)
            .or_else(|| mutate_extension_packet(&packet))
        {
            Some(m) => m,
            None => continue,
        };

        let (ret_ignore, pcm_ignore, rng_ignore) =
            decode_single_raw(&malformed, Extensions::Disabled);
        assert_eq!(
            ret_ignore.unwrap(),
            FRAME_SIZE_20MS_96K as usize,
            "ignore_extensions decode failed on malformed extension packet"
        );
        let (ret_with_ext_a, pcm_with_ext_a, rng_with_ext_a) =
            decode_single_raw(&malformed, Extensions::Enabled);
        let (ret_with_ext_b, pcm_with_ext_b, rng_with_ext_b) =
            decode_single_raw(&malformed, Extensions::Enabled);
        assert_eq!(
            ret_with_ext_a, ret_with_ext_b,
            "extension-aware decode return code should be deterministic on malformed extensions"
        );
        assert!(
            ret_with_ext_a.as_ref().copied() == Ok(FRAME_SIZE_20MS_96K as usize)
                || ret_with_ext_a.is_err(),
            "unexpected extension-aware decode return code on malformed extension packet: {ret_with_ext_a:?}"
        );
        if ret_with_ext_a.as_ref().copied() == Ok(FRAME_SIZE_20MS_96K as usize) {
            assert_eq!(
                pcm_with_ext_a, pcm_with_ext_b,
                "extension-aware decode output should be deterministic on malformed extensions"
            );
            assert_eq!(
                rng_with_ext_a, rng_with_ext_b,
                "extension-aware decode final range should be deterministic on malformed extensions"
            );
        }
        assert_eq!(
            ret_ignore.unwrap(),
            FRAME_SIZE_20MS_96K as usize,
            "ignore_extensions decode return code should stay valid for malformed extension packets"
        );
        let (_ret_ignore_b, pcm_ignore_b, rng_ignore_b) =
            decode_single_raw(&malformed, Extensions::Disabled);
        assert_eq!(
            pcm_ignore, pcm_ignore_b,
            "ignore_extensions decode output should be deterministic on malformed extensions"
        );
        assert_eq!(
            rng_ignore, rng_ignore_b,
            "ignore_extensions decode final range should be deterministic on malformed extensions"
        );
        {
            let (c_ret_with_ext, c_pcm_with_ext, c_rng_with_ext) =
                decode_single_c(&malformed, Extensions::Enabled);
            let (c_ret_ignore, c_pcm_ignore, c_rng_ignore) =
                decode_single_c(&malformed, Extensions::Disabled);
            let ret_with_ext_a_i32 = match ret_with_ext_a {
                Ok(v) => v as i32,
                Err(e) => i32::from(e),
            };
            assert_eq!(
                ret_with_ext_a_i32, c_ret_with_ext,
                "single-stream malformed extension-aware return code mismatch (rust vs c)"
            );
            if ret_with_ext_a.as_ref().copied() == Ok(FRAME_SIZE_20MS_96K as usize) {
                if pcm_with_ext_a != c_pcm_with_ext {
                    let first_diff = pcm_with_ext_a
                        .iter()
                        .zip(c_pcm_with_ext.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(usize::MAX);
                    let mut diff_count = 0usize;
                    let mut max_abs_diff = 0i32;
                    for (a, b) in pcm_with_ext_a.iter().zip(c_pcm_with_ext.iter()) {
                        let d = (*a as i32 - *b as i32).abs();
                        if d != 0 {
                            diff_count += 1;
                            max_abs_diff = max_abs_diff.max(d);
                        }
                    }
                    panic!(
                        "single-stream malformed extension-aware PCM mismatch (rust vs c): \
first_diff={first_diff}, rust_sample={}, c_sample={}, \
diff_count={diff_count}, max_abs_diff={max_abs_diff}, \
rust_with_ext_eq_ignore={}, c_with_ext_eq_ignore={}, \
rust_rng_with_ext={rng_with_ext_a}, c_rng_with_ext={c_rng_with_ext}, \
rust_rng_ignore={rng_ignore}, c_rng_ignore={c_rng_ignore}",
                        pcm_with_ext_a.get(first_diff).copied().unwrap_or(0),
                        c_pcm_with_ext.get(first_diff).copied().unwrap_or(0),
                        pcm_with_ext_a == pcm_ignore,
                        c_pcm_with_ext == c_pcm_ignore,
                    );
                }
                assert_eq!(
                    rng_with_ext_a, c_rng_with_ext,
                    "single-stream malformed extension-aware final range mismatch (rust vs c)"
                );
            }
            let ret_ignore_i32 = match ret_ignore {
                Ok(v) => v as i32,
                Err(e) => i32::from(e),
            };
            assert_eq!(
                ret_ignore_i32, c_ret_ignore,
                "single-stream malformed ignore_extensions return code mismatch (rust vs c)"
            );
            assert_eq!(
                pcm_ignore, c_pcm_ignore,
                "single-stream malformed ignore_extensions PCM mismatch (rust vs c)"
            );
            assert_eq!(
                rng_ignore, c_rng_ignore,
                "single-stream malformed ignore_extensions final range mismatch (rust vs c)"
            );
        }
        return;
    }

    panic!("failed to synthesize a malformed QEXT extension packet");
}

#[cfg(feature = "qext")]
#[test]
fn malformed_qext_extensions_multistream_decode_path_is_deterministic() {
    for seed in 1..=80u32 {
        let layout = Layout::new(1, 1, &[0, 1]).expect("layout");
        let mut enc = multistream::Encoder::new(SampleRate::Hz96000, &layout, Application::Audio)
            .expect("ms encoder create");
        enc.set_bitrate(Bitrate::BitsPerSecond(128_000));
        enc.set_complexity(Complexity::try_from(10).unwrap());
        enc.set_qext(Qext::Enabled);

        let pcm = stereo_pcm(seed.wrapping_add(6000));
        let mut packet = vec![0u8; 4000];
        let len = enc
            .encode(&pcm, &mut packet)
            .expect("multistream encode failed");
        assert!(len > 0, "multistream encode returned zero");
        packet.truncate(len);

        let malformed = match find_malformed_extension_packet(&packet)
            .or_else(|| mutate_extension_packet(&packet))
        {
            Some(m) => m,
            None => continue,
        };

        let (ret_ignore, pcm_ignore_a, rng_ignore_a) =
            decode_ms_raw(&malformed, Extensions::Disabled);
        assert_eq!(
            ret_ignore.unwrap(),
            FRAME_SIZE_20MS_96K as usize,
            "multistream ignore_extensions decode failed on malformed extension packet"
        );
        let (_ret_ignore_b, pcm_ignore_b, rng_ignore_b) =
            decode_ms_raw(&malformed, Extensions::Disabled);
        assert_eq!(
            pcm_ignore_a,
            pcm_ignore_b,
            "multistream ignore_extensions decode output should be deterministic (seed={seed}, packet_len={})",
            malformed.len()
        );
        assert_eq!(
            rng_ignore_a,
            rng_ignore_b,
            "multistream ignore_extensions decode final range should be deterministic (seed={seed}, packet_len={})",
            malformed.len()
        );

        let (ret_with_ext_a, pcm_with_ext_a, rng_with_ext_a) =
            decode_ms_raw(&malformed, Extensions::Enabled);
        let (ret_with_ext_b, pcm_with_ext_b, rng_with_ext_b) =
            decode_ms_raw(&malformed, Extensions::Enabled);
        assert_eq!(
            ret_with_ext_a, ret_with_ext_b,
            "multistream extension-aware decode return code should be deterministic"
        );
        assert!(
            ret_with_ext_a.as_ref().copied() == Ok(FRAME_SIZE_20MS_96K as usize)
                || ret_with_ext_a.is_err(),
            "unexpected multistream extension-aware decode return code: {ret_with_ext_a:?}"
        );
        if ret_with_ext_a.as_ref().copied() == Ok(FRAME_SIZE_20MS_96K as usize) {
            assert_eq!(
                pcm_with_ext_a, pcm_with_ext_b,
                "multistream extension-aware decode output should be deterministic"
            );
            assert_eq!(
                rng_with_ext_a, rng_with_ext_b,
                "multistream extension-aware decode final range should be deterministic"
            );
        }
        {
            let (c_ret_with_ext, c_pcm_with_ext, c_rng_with_ext) =
                decode_ms_c(&malformed, Extensions::Enabled);
            let ret_with_ext_a_i32 = match ret_with_ext_a {
                Ok(v) => v as i32,
                Err(e) => i32::from(e),
            };
            assert_eq!(
                ret_with_ext_a_i32, c_ret_with_ext,
                "multistream malformed extension-aware return code mismatch (rust vs c)"
            );
            if ret_with_ext_a.as_ref().copied() == Ok(FRAME_SIZE_20MS_96K as usize) {
                if pcm_with_ext_a != c_pcm_with_ext {
                    let first_diff = pcm_with_ext_a
                        .iter()
                        .zip(c_pcm_with_ext.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(usize::MAX);
                    panic!(
                        "multistream malformed extension-aware PCM mismatch (rust vs c): \
seed={seed}, packet_len={}, first_diff={}, rust_sample={}, c_sample={}, \
rust_rng_with_ext={}, c_rng_with_ext={}",
                        malformed.len(),
                        first_diff,
                        pcm_with_ext_a.get(first_diff).copied().unwrap_or(0),
                        c_pcm_with_ext.get(first_diff).copied().unwrap_or(0),
                        rng_with_ext_a,
                        c_rng_with_ext,
                    );
                }
                assert_eq!(
                    rng_with_ext_a, c_rng_with_ext,
                    "multistream malformed extension-aware final range mismatch (rust vs c)"
                );
            }
            let mut malformed_unpadded = malformed.clone();
            let malformed_unpadded_len = unpad_multistream(&mut malformed_unpadded, 1)
                .expect("multistream malformed packet unpad failed");
            malformed_unpadded.truncate(malformed_unpadded_len);

            let (c_ret_ignore, c_pcm_ignore, c_rng_ignore) =
                decode_ms_c(&malformed_unpadded, Extensions::Enabled);
            let ret_ignore_i32 = match ret_ignore {
                Ok(v) => v as i32,
                Err(e) => i32::from(e),
            };
            assert_eq!(
                ret_ignore_i32, c_ret_ignore,
                "multistream malformed ignore_extensions return code mismatch (rust vs c unpadded)"
            );
            assert_eq!(
                pcm_ignore_a, c_pcm_ignore,
                "multistream malformed ignore_extensions PCM mismatch (rust vs c unpadded)"
            );
            assert_eq!(
                rng_ignore_a, c_rng_ignore,
                "multistream malformed ignore_extensions final range mismatch (rust vs c unpadded)"
            );
        }
        return;
    }

    panic!("failed to synthesize malformed QEXT packet for multistream decode path");
}

#[cfg(feature = "qext")]
#[test]
fn malformed_qext_extensions_projection_decode_path_is_deterministic() {
    let (mut enc, streams, coupled_streams, demixing) = make_projection_codec_pair();
    enc.set_bitrate(Bitrate::BitsPerSecond(256_000));
    enc.set_complexity(Complexity::try_from(10).unwrap());
    enc.set_qext(Qext::Enabled);

    for seed in 1..=100u32 {
        let packet = match build_projection_packet_with_forced_qext(
            &mut enc,
            streams,
            seed.wrapping_add(7000),
        ) {
            Some(p) => p,
            None => continue,
        };
        let malformed = match find_malformed_extension_packet(&packet)
            .or_else(|| mutate_extension_packet(&packet))
        {
            Some(m) => m,
            None => continue,
        };

        let (ret_ignore, pcm_ignore_a, rng_ignore_a) = decode_projection_raw(
            &malformed,
            streams,
            coupled_streams,
            &demixing,
            Extensions::Disabled,
        );
        assert_eq!(
            ret_ignore.unwrap(),
            FRAME_SIZE_20MS_96K as usize,
            "projection ignore_extensions decode failed on mutated extension packet"
        );
        let (_ret_ignore_b, pcm_ignore_b, rng_ignore_b) = decode_projection_raw(
            &malformed,
            streams,
            coupled_streams,
            &demixing,
            Extensions::Disabled,
        );
        assert_eq!(
            pcm_ignore_a, pcm_ignore_b,
            "projection ignore_extensions decode output should be deterministic"
        );
        assert_eq!(
            rng_ignore_a, rng_ignore_b,
            "projection ignore_extensions decode final range should be deterministic"
        );

        let (ret_with_ext_a, pcm_with_ext_a, rng_with_ext_a) = decode_projection_raw(
            &malformed,
            streams,
            coupled_streams,
            &demixing,
            Extensions::Enabled,
        );
        let (ret_with_ext_b, pcm_with_ext_b, rng_with_ext_b) = decode_projection_raw(
            &malformed,
            streams,
            coupled_streams,
            &demixing,
            Extensions::Enabled,
        );
        assert_eq!(
            ret_with_ext_a, ret_with_ext_b,
            "projection extension-aware decode return code should be deterministic"
        );
        assert!(
            ret_with_ext_a.as_ref().copied() == Ok(FRAME_SIZE_20MS_96K as usize)
                || ret_with_ext_a.is_err(),
            "unexpected projection extension-aware decode return code: {ret_with_ext_a:?}"
        );
        if ret_with_ext_a.as_ref().copied() == Ok(FRAME_SIZE_20MS_96K as usize) {
            assert_eq!(
                pcm_with_ext_a, pcm_with_ext_b,
                "projection extension-aware decode output should be deterministic"
            );
            assert_eq!(
                rng_with_ext_a, rng_with_ext_b,
                "projection extension-aware decode final range should be deterministic"
            );
        }
        {
            let (c_ret_with_ext, c_pcm_with_ext, c_rng_with_ext) = decode_projection_c(
                &malformed,
                streams,
                coupled_streams,
                &demixing,
                Extensions::Enabled,
            );
            let ret_with_ext_a_i32 = match ret_with_ext_a {
                Ok(v) => v as i32,
                Err(e) => i32::from(e),
            };
            assert_eq!(
                ret_with_ext_a_i32, c_ret_with_ext,
                "projection malformed extension-aware return code mismatch (rust vs c)"
            );
            if ret_with_ext_a.as_ref().copied() == Ok(FRAME_SIZE_20MS_96K as usize) {
                assert_eq!(
                    pcm_with_ext_a, c_pcm_with_ext,
                    "projection malformed extension-aware PCM mismatch (rust vs c)"
                );
                assert_eq!(
                    rng_with_ext_a, c_rng_with_ext,
                    "projection malformed extension-aware final range mismatch (rust vs c)"
                );
            }
            let mut malformed_unpadded = malformed.clone();
            let malformed_unpadded_len =
                unpad_multistream(&mut malformed_unpadded, streams as usize)
                    .expect("projection malformed packet unpad failed");
            malformed_unpadded.truncate(malformed_unpadded_len);

            let (c_ret_ignore, c_pcm_ignore, c_rng_ignore) = decode_projection_c(
                &malformed_unpadded,
                streams,
                coupled_streams,
                &demixing,
                Extensions::Enabled,
            );
            let ret_ignore_i32 = match ret_ignore {
                Ok(v) => v as i32,
                Err(e) => i32::from(e),
            };
            assert_eq!(
                ret_ignore_i32, c_ret_ignore,
                "projection malformed ignore_extensions return code mismatch (rust vs c unpadded)"
            );
            assert_eq!(
                pcm_ignore_a, c_pcm_ignore,
                "projection malformed ignore_extensions PCM mismatch (rust vs c unpadded)"
            );
            assert_eq!(
                rng_ignore_a, c_rng_ignore,
                "projection malformed ignore_extensions final range mismatch (rust vs c unpadded)"
            );
        }
        return;
    }

    panic!("failed to synthesize mutated QEXT packet for projection decode path");
}

#[cfg(all(feature = "osce", feature = "dnn"))]
#[test]
fn osce_bwe_ctl_get_path_matches_c() {
    let mut rust_dec = Decoder::new(SampleRate::Hz48000, Channels::Mono).expect("decoder create");
    let mut c_err = 0i32;
    // SAFETY: C validates every argument, and it writes its status into the live local `c_err`.
    let c_dec = unsafe { c_opus_decoder_create(48_000, 1, &mut c_err) };
    assert!(!c_dec.is_null(), "c decoder create failed: {c_err}");

    for bwe in [OsceBwe::Disabled, OsceBwe::Enabled, OsceBwe::Disabled] {
        rust_dec.set_osce_bwe(bwe);
        let set_ret =
            // SAFETY: `c_dec` is a live C decoder, and this request reads exactly one `opus_int32`.
            unsafe { c_opus_decoder_ctl(c_dec, OPUS_SET_OSCE_BWE_REQUEST, i32::from(bwe)) };
        assert_eq!(set_ret, 0, "c decoder set osce_bwe failed: {set_ret}");

        let mut c_osce_bwe = 0i32;
        let get_ret =
            // SAFETY: `c_dec` is a live C decoder, and this request writes exactly one `opus_int32`
            // into the live local `c_osce_bwe`.
            unsafe { c_opus_decoder_ctl(c_dec, OPUS_GET_OSCE_BWE_REQUEST, &mut c_osce_bwe) };
        assert_eq!(get_ret, 0, "c decoder get osce_bwe failed: {get_ret}");
        assert_eq!(i32::from(rust_dec.osce_bwe()), c_osce_bwe);
    }
    // SAFETY: `c_dec` is a live C decoder, and nothing uses it after this call.
    unsafe { c_opus_decoder_destroy(c_dec) };
}
