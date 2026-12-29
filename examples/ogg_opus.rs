//! Writes an `.opus` file, reads it back, and checks that length and start are exact.
//!
//! [RFC 7845](https://www.rfc-editor.org/rfc/rfc7845) describes these files. This program shows
//! only the parts that concern the codec. A complete program also needs tags such as the title,
//! files with several streams in a row, and jumps to a position. The reader expects positions that
//! start at 0, and it holds all audio in memory.

use std::{
    env,
    error::Error,
    f32::consts::TAU,
    fs::File,
    io::{BufReader, BufWriter, Write},
    iter,
    path::Path,
};

use ogg::{PacketReader, PacketWriteEndInfo, PacketWriter};
use opurs::{Application, Bitrate, Channels, Decoder, Encoder, Input, SampleRate};

/// 20 ms at 48 kHz, the rate at which these files count samples.
const FRAME: usize = 960;

fn main() -> Result<(), Box<dyn Error>> {
    // 2.34 s of stereo, so the last frame is not full.
    let audio: Vec<[f32; 2]> = (0..112_320)
        .map(|i| {
            let phase = TAU * i as f32 / 48_000.0;
            [0.4 * (440.0 * phase).sin(), 0.4 * (660.0 * phase).sin()]
        })
        .collect();

    let path = env::temp_dir().join("opurs_example.opus");
    write_opus(&path, &audio)?;
    let decoded = read_opus(&path)?;
    println!("wrote and read {}", path.display());

    assert_eq!(decoded.len(), audio.len());
    let (mut signal, mut noise) = (0.0, 0.0);
    for (x, y) in audio.iter().flatten().zip(decoded.iter().flatten()) {
        signal += x * x;
        noise += (x - y).powi(2);
    }
    let snr = 10.0 * (signal / noise).log10();
    println!("{} samples, SNR {snr:.1} dB", decoded.len());
    assert!(snr > 20.0);
    Ok(())
}

fn write_opus(path: &Path, audio: &[[f32; 2]]) -> Result<(), Box<dyn Error>> {
    let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)?;
    encoder.set_bitrate(Bitrate::try_from(96_000)?);
    let mut ogg = PacketWriter::new(BufWriter::new(File::create(path)?));
    // Each stream of a file needs its own number. For a single stream, any number will do.
    let serial = 1;

    // The codec delays the audio, and players skip this number of samples at the start.
    let pre_skip = encoder.lookahead();
    let mut head = b"OpusHead".to_vec();
    head.push(1); // Version
    head.push(2); // Channels
    head.extend(u16::try_from(pre_skip)?.to_le_bytes());
    head.extend(48_000u32.to_le_bytes()); // Sample rate before the encoder, for information
    head.extend(0i16.to_le_bytes()); // Gain
    head.push(0); // Mapping family of mono and stereo
    ogg.write_packet(head, serial, PacketWriteEndInfo::EndPage, 0)?;

    let vendor = opurs::version();
    let mut tags = b"OpusTags".to_vec();
    tags.extend(u32::try_from(vendor.len())?.to_le_bytes());
    tags.extend(vendor.as_bytes());
    tags.extend(0u32.to_le_bytes()); // Number of tags, such as the title
    ogg.write_packet(tags, serial, PacketWriteEndInfo::EndPage, 0)?;

    // Silence after the end pushes the last samples through the encoder.
    let end = pre_skip + audio.len();
    let packets = end.div_ceil(FRAME);
    let mut samples = audio.iter().copied().chain(iter::repeat([0.0; 2]));
    let mut packet = [0u8; 4000];
    for i in 1..=packets {
        let frame: Vec<f32> = samples.by_ref().take(FRAME).flatten().collect();
        let len = encoder.encode_float(&frame, &mut packet)?;
        // Each page tells how many samples there are up to its end. On the last page, this number
        // cuts off the silence.
        let (info, position) = if i == packets {
            (PacketWriteEndInfo::EndStream, end)
        } else if i % 50 == 0 {
            (PacketWriteEndInfo::EndPage, i * FRAME)
        } else {
            (PacketWriteEndInfo::NormalPacket, i * FRAME)
        };
        ogg.write_packet(packet[..len].to_vec(), serial, info, position as u64)?;
    }
    ogg.inner_mut().flush()?;
    Ok(())
}

fn read_opus(path: &Path) -> Result<Vec<[f32; 2]>, Box<dyn Error>> {
    let mut ogg = PacketReader::new(BufReader::new(File::open(path)?));
    let head = ogg.read_packet_expected()?.data;
    if head.len() < 19 || !head.starts_with(b"OpusHead") {
        return Err("not an Opus file".into());
    }
    // Versions up to 15 stay compatible with version 1.
    if head[8] > 15 {
        return Err("unknown version of the file format".into());
    }
    if head[18] != 0 {
        return Err("more than two channels need opurs::multistream".into());
    }
    let pre_skip = u16::from_le_bytes([head[10], head[11]]);
    let gain = i16::from_le_bytes([head[16], head[17]]);
    let _tags = ogg.read_packet_expected()?;

    // The decoder turns mono files into stereo.
    let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo)?;
    decoder.set_gain(gain);
    let mut audio = Vec::new();
    let mut end = 0;
    // 120 ms, the longest packet.
    let mut pcm = [0f32; 2 * 5760];
    while let Some(packet) = ogg.read_packet()? {
        end = usize::try_from(packet.absgp_page())?;
        // RFC 7845 counts a packet without data as malformed.
        if packet.data.is_empty() {
            continue;
        }
        let samples = decoder.decode_float(Input::Packet(&packet.data), &mut pcm)?;
        audio.extend_from_slice(&pcm.as_chunks::<2>().0[..samples]);
    }
    audio.truncate(end);
    Ok(audio.split_off(audio.len().min(pre_skip.into())))
}
