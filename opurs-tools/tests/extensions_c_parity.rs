#![allow(unsafe_code, reason = "calls the C reference library")]

use std::slice;

use libopus_sys as _;
use opurs::internals::{
    ExtensionData, Fill, count_extensions, count_extensions_per_frame, generate_extensions,
    parse_extensions, parse_extensions_by_frame,
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct COpusExtensionData {
    id: i16,
    frame: i16,
    len: i32,
    data: *const u8,
}

unsafe extern "C" {
    #[link_name = "opus_packet_extensions_count"]
    fn c_opus_packet_extensions_count(data: *const u8, len: i32, nb_frames: i32) -> i32;
    #[link_name = "opus_packet_extensions_count_ext"]
    fn c_opus_packet_extensions_count_ext(
        data: *const u8,
        len: i32,
        nb_frame_exts: *mut i32,
        nb_frames: i32,
    ) -> i32;
    #[link_name = "opus_packet_extensions_parse"]
    fn c_opus_packet_extensions_parse(
        data: *const u8,
        len: i32,
        extensions: *mut COpusExtensionData,
        nb_extensions: *mut i32,
        nb_frames: i32,
    ) -> i32;
    #[link_name = "opus_packet_extensions_parse_ext"]
    fn c_opus_packet_extensions_parse_ext(
        data: *const u8,
        len: i32,
        extensions: *mut COpusExtensionData,
        nb_extensions: *mut i32,
        nb_frame_exts: *const i32,
        nb_frames: i32,
    ) -> i32;
}

#[test]
fn extension_count_parse_matches_upstream_c() {
    let exts = vec![
        ExtensionData {
            id: 3,
            frame: 0,
            data: vec![0x11],
        },
        ExtensionData {
            id: 3,
            frame: 1,
            data: vec![0x22],
        },
        ExtensionData {
            id: 35,
            frame: 0,
            data: vec![0x33, 0x44, 0x55],
        },
        ExtensionData {
            id: 35,
            frame: 1,
            data: vec![0x66, 0x77, 0x88],
        },
    ];
    let nb_frames = 2;
    let c_nb_frames = nb_frames as i32;

    let mut payload = vec![0u8; 128];
    let payload_len =
        generate_extensions(&mut payload, &exts, nb_frames, Fill::Extensions).expect("generate");
    payload.truncate(payload_len);

    let rust_count = count_extensions(&payload, nb_frames);
    // SAFETY: C reads at most the `payload.len()` bytes of `payload`.
    let c_count = unsafe {
        c_opus_packet_extensions_count(payload.as_ptr(), payload.len() as i32, c_nb_frames)
    };
    assert_eq!(rust_count as i32, c_count, "count mismatch");

    let mut rust_per_frame = [0; 2];
    let rust_count_ext = count_extensions_per_frame(&payload, &mut rust_per_frame);
    let mut c_per_frame = [0i32; 2];
    // SAFETY: C reads at most the `payload.len()` bytes of `payload`, and `c_per_frame` has one
    // entry for each of the `nb_frames` frames.
    let c_count_ext = unsafe {
        c_opus_packet_extensions_count_ext(
            payload.as_ptr(),
            payload.len() as i32,
            c_per_frame.as_mut_ptr(),
            c_nb_frames,
        )
    };
    assert_eq!(
        rust_count_ext as i32, c_count_ext,
        "count_ext total mismatch"
    );
    assert_eq!(
        rust_per_frame.map(|count| count as i32),
        c_per_frame,
        "count_ext frame counts mismatch"
    );

    let rust_parsed = parse_extensions(&payload, 64, nb_frames).expect("rust parse");
    let mut c_parsed = vec![COpusExtensionData::default(); 64];
    let mut c_nb_extensions = c_parsed.len() as i32;
    // SAFETY: C reads at most the `payload.len()` bytes of `payload`, and it writes at most
    // `c_nb_extensions` entries, the length of `c_parsed`.
    let c_parse_ret = unsafe {
        c_opus_packet_extensions_parse(
            payload.as_ptr(),
            payload.len() as i32,
            c_parsed.as_mut_ptr(),
            &raw mut c_nb_extensions,
            c_nb_frames,
        )
    };
    assert_eq!(c_parse_ret, 0, "c parse failed");
    c_parsed.truncate(c_nb_extensions as usize);

    assert_eq!(rust_parsed.len(), c_parsed.len(), "parse count mismatch");
    for (r, c) in rust_parsed.iter().zip(c_parsed.iter()) {
        // SAFETY: the parse succeeded, so C set `c.data` to `c.len` bytes inside `payload`, which
        // is still live.
        let c_data = unsafe { slice::from_raw_parts(c.data, c.len as usize) };
        assert_eq!(i16::from(r.id), c.id);
        assert_eq!(r.frame as i16, c.frame);
        assert_eq!(r.data.as_slice(), c_data);
    }

    let rust_parsed_ext =
        parse_extensions_by_frame(&payload, 64, &rust_per_frame).expect("rust parse_ext");
    let mut c_parsed_ext = vec![COpusExtensionData::default(); 64];
    let mut c_nb_extensions_ext = c_parsed_ext.len() as i32;
    // SAFETY: C reads at most the `payload.len()` bytes of `payload`, `c_per_frame` has one entry
    // for each of the `nb_frames` frames, and C writes only entries below `c_nb_extensions_ext`,
    // the length of `c_parsed_ext`.
    let c_parse_ext_ret = unsafe {
        c_opus_packet_extensions_parse_ext(
            payload.as_ptr(),
            payload.len() as i32,
            c_parsed_ext.as_mut_ptr(),
            &raw mut c_nb_extensions_ext,
            c_per_frame.as_ptr(),
            c_nb_frames,
        )
    };
    assert_eq!(c_parse_ext_ret, 0, "c parse_ext failed");
    c_parsed_ext.truncate(c_nb_extensions_ext as usize);

    assert_eq!(
        rust_parsed_ext.len(),
        c_parsed_ext.len(),
        "parse_ext count mismatch"
    );
    for (r, c) in rust_parsed_ext.iter().zip(c_parsed_ext.iter()) {
        // SAFETY: the parse succeeded, so C set `c.data` to `c.len` bytes inside `payload`, which
        // is still live.
        let c_data = unsafe { slice::from_raw_parts(c.data, c.len as usize) };
        assert_eq!(i16::from(r.id), c.id);
        assert_eq!(r.frame as i16, c.frame);
        assert_eq!(r.data.as_slice(), c_data);
    }
}
