#![forbid(unsafe_code)]

use std::{
    fs::File,
    io::{self, Read, Seek, Write},
    path::PathBuf,
    process::ExitCode,
};

use clap::Parser;
use opurs::packet::Repacketizer;

#[derive(Parser)]
#[command(about = "Opus repacketizer demo")]
struct Args {
    /// Number of packets to merge (1-48)
    #[arg(long = "merge", default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=48))]
    merge: u8,

    /// Split packets into individual frames
    #[arg(long = "split")]
    split: bool,

    /// Input file
    input: PathBuf,

    /// Output file
    output: PathBuf,
}

#[derive(Debug, thiserror::Error)]
enum Error {
    #[error("opening input file {path}: {source}")]
    Open { path: PathBuf, source: io::Error },
    #[error("creating output file {path}: {source}")]
    Create { path: PathBuf, source: io::Error },
    #[error("reading the input: {0}")]
    Read(#[source] io::Error),
    #[error("writing the output: {0}")]
    Write(#[source] io::Error),
    #[error("invalid payload length {0}")]
    PayloadLength(i32),
}

fn is_eof(file: &mut File) -> io::Result<bool> {
    let position = file.stream_position()?;
    let end = file.seek(io::SeekFrom::End(0))?;
    file.seek(io::SeekFrom::Start(position))?;
    Ok(position == end)
}

/// Writes `packet` after its length and the encoder's final range, as `opus_demo` does.
fn write_packet(fout: &mut File, packet: &[u8], range: i32) -> io::Result<()> {
    fout.write_all(&(packet.len() as i32).to_be_bytes())?;
    fout.write_all(&range.to_be_bytes())?;
    fout.write_all(packet)
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> Result<(), Error> {
    let mut packets: [[u8; 1500]; 48] = [[0; 1500]; 48];
    let mut len: [i32; 48] = [0; 48];
    let mut rng: [i32; 48] = [0; 48];
    let mut output_packet: [u8; 32000] = [0; 32000];

    let mut fin = File::open(&args.input).map_err(|source| Error::Open {
        path: args.input.clone(),
        source,
    })?;
    let mut fout = File::create(&args.output).map_err(|source| Error::Create {
        path: args.output.clone(),
        source,
    })?;

    let mut rp = Repacketizer::new();
    let mut eof = false;
    while !eof {
        let mut nb_packets = usize::from(args.merge);
        rp.clear();
        let mut i: usize = 0;
        while i < nb_packets {
            let mut ch: [u8; 4] = [0; 4];
            fin.read_exact(&mut ch).map_err(Error::Read)?;
            len[i] = i32::from_be_bytes(ch);
            if len[i] > 1500 || len[i] < 0 {
                if is_eof(&mut fin).map_err(Error::Read)? {
                    eof = true;
                } else {
                    return Err(Error::PayloadLength(len[i]));
                }
                break;
            } else {
                fin.read_exact(&mut ch).map_err(Error::Read)?;
                rng[i] = i32::from_be_bytes(ch);
                fin.read_exact(&mut packets[i][..len[i] as usize])
                    .map_err(Error::Read)?;
                if is_eof(&mut fin).map_err(Error::Read)? {
                    eof = true;
                    break;
                } else if let Err(e) = rp.push(&packets[i][..len[i] as usize]) {
                    eprintln!("opus_repacketizer_cat() failed: {e}");
                    break;
                } else {
                    i += 1;
                }
            }
        }
        nb_packets = i;
        if eof {
            break;
        }
        if !args.split {
            match rp.emit(0..rp.frame_count(), &mut output_packet) {
                Ok(out_len) => {
                    write_packet(&mut fout, &output_packet[..out_len], rng[nb_packets - 1])
                        .map_err(Error::Write)?;
                }
                Err(e) => {
                    eprintln!("opus_repacketizer_out() failed: {e}");
                }
            }
        } else {
            let nb_frames = rp.frame_count();
            let mut i = 0;
            while i < nb_frames {
                match rp.emit(i..i + 1, &mut output_packet) {
                    Ok(out_len) => {
                        let range = if i == nb_frames - 1 {
                            rng[nb_packets - 1]
                        } else {
                            0
                        };
                        write_packet(&mut fout, &output_packet[..out_len], range)
                            .map_err(Error::Write)?;
                    }
                    Err(e) => {
                        eprintln!("opus_repacketizer_out_range() failed: {e}");
                    }
                }
                i += 1;
            }
        }
    }
    Ok(())
}
