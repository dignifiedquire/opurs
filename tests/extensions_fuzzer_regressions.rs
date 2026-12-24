use std::panic;

use opurs::{
    Channels, Decoder, Extensions, Input, SampleRate,
    internals::{
        Fill, count_extensions, count_extensions_per_frame, generate_extensions, parse_extensions,
        parse_extensions_by_frame,
    },
    packet::unpad,
};

const MAX_FRAMES: usize = 48;
const MAX_EXTENSIONS: i32 = 256;
const MAX_DECODE_FRAME_SIZE: i32 = 1920;

#[test]
fn extensions_fuzzer_crash_i_zict_ea_does_not_panic() {
    // CI fuzzer crash artifact:
    // fuzz/artifacts/extensions_fuzzer/crash-37dd2c7cb844105201b427a99ab8ddc18d6f69d9
    // Base64: iZICtEA=
    let data = [137u8, 146, 2, 180, 64];

    let run = panic::catch_unwind(|| {
        let nb_frames = i32::from(data[0] % MAX_FRAMES as u8 + 1);
        let payload = &data[1..];

        let _ = count_extensions(payload, nb_frames);

        let mut per_frame = [0i32; MAX_FRAMES];
        if let Ok(total) =
            count_extensions_per_frame(payload, &mut per_frame[..nb_frames as usize], nb_frames)
        {
            let max_ext = total.clamp(0, MAX_EXTENSIONS);
            let _ = parse_extensions_by_frame(
                payload,
                max_ext,
                &per_frame[..nb_frames as usize],
                nb_frames,
            );
        }

        if let Ok(exts) = parse_extensions(payload, MAX_EXTENSIONS, nb_frames) {
            let mut out = vec![0u8; payload.len().saturating_add(64)];
            let _ = generate_extensions(&mut out, &exts, nb_frames, Fill::Length);
        }

        let packet = payload.to_vec();
        let mut unpadded = packet.clone();
        if let Ok(unpadded_len) = unpad(&mut unpadded) {
            unpadded.truncate(unpadded_len);
        }

        for candidate in [&packet[..], &unpadded[..]] {
            for extensions in [Extensions::Enabled, Extensions::Disabled] {
                let Ok(sr) = SampleRate::try_from(96_000) else {
                    continue;
                };
                if let Ok(mut dec) = Decoder::new(sr, Channels::Stereo) {
                    dec.set_extensions(extensions);
                    let mut pcm = vec![0i16; MAX_DECODE_FRAME_SIZE as usize * 2];
                    let _ = dec.decode(Input::Packet(candidate), &mut pcm);
                }
            }
        }
    });

    assert!(
        run.is_ok(),
        "extensions_fuzzer regression input must not panic"
    );
}
