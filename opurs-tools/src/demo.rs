//! This module implements a subset of the `opus_demo` functionality in a library form
//!
//! It can be used to do end-to-end tests of opus encoding and decoding
//!
//! For PCM files, it expects a raw 16-bit signed PCM stream
//!
//! Use it in `ffmpeg` or `ffplay` with `-f s16le -ar <sample_rate> -ac <channels> -i <file>`
//!
//! For opus-compressed files it uses a simplistic mux format. Each opus packet is prefixed with two 32-bit big-endian integers:
//! - packet length in bytes
//! - range coder state (something internal, used as an additional sanity check)
//!
//! Then the opus packet itself follows
//!
//! I am not aware of any tools (except opus_demo from the official distribution) supporting this format

mod backend;
mod error;
mod input;
pub mod program;
mod random;

use std::{
    fs, io,
    io::{Read, Write},
};

pub use input::{
    Application, Bandwidth, Channels, CommonOptions, Complexity as complexity, Complexity,
    DecodeArgs, DnnOptions, EncodeArgs, EncoderOptions, FrameSize, MultistreamDecodeArgs,
    MultistreamEncodeArgs, MultistreamLayout, SampleRate, parse_multistream_mapping,
};
use libopus_sys::{OPUS_AUTO, OPUS_FRAMESIZE_ARG, OPUS_UNIMPLEMENTED};
use opurs::{Float, internals::parse_extensions, packet::Packet};

use self::backend::{OpusBackendTrait, RustLibopusBackend, UpstreamLibopusBackend};
pub use self::{backend::OpusBackend, error::Error};
use crate::parity::Reference;

pub const MAX_PACKET: usize = 1500;
const MAX_FRAME_SIZE: usize = 48000 * 2;

// Upstream C: dnn/dred_config.h:DRED_EXTENSION_ID
const DRED_EXTENSION_ID: u8 = 126;

/// Reads an `opus_demo` packet header: the payload length and the encoder's final range.
pub fn read_packet_header(r: &mut impl Read) -> io::Result<(u32, u32)> {
    let mut header = [0u8; 8];
    r.read_exact(&mut header)?;
    let [l0, l1, l2, l3, f0, f1, f2, f3] = header;
    Ok((
        u32::from_be_bytes([l0, l1, l2, l3]),
        u32::from_be_bytes([f0, f1, f2, f3]),
    ))
}

/// Writes an `opus_demo` packet header.
pub fn write_packet_header(w: &mut impl Write, len: u32, final_range: u32) -> io::Result<()> {
    w.write_all(&len.to_be_bytes())?;
    w.write_all(&final_range.to_be_bytes())
}

/// Encode an opus stream, like `opus_demo -e`
///
/// See module documentation for the format of input and output data.
///
/// # Errors
///
/// If the options ask for in-band FEC or packet loss.
pub fn opus_demo_encode(
    backend: OpusBackend,
    data: &[u8],
    args: EncodeArgs,
    dnn: &DnnOptions,
) -> Result<(Vec<u8>, usize), Error> {
    opus_demo_encode_with::<Float>(backend, data, args, dnn)
}

/// Does the same as [`opus_demo_encode`] with an arithmetic.
///
/// # Errors
///
/// If the options ask for in-band FEC or packet loss.
pub fn opus_demo_encode_with<A: Reference>(
    backend: OpusBackend,
    data: &[u8],
    args: EncodeArgs,
    dnn: &DnnOptions,
) -> Result<(Vec<u8>, usize), Error> {
    match backend {
        OpusBackend::Rust => opus_demo_encode_impl::<RustLibopusBackend<A>>(data, args, dnn),
        OpusBackend::Upstream => {
            opus_demo_encode_impl::<UpstreamLibopusBackend<A>>(data, args, dnn)
        }
    }
}

/// Returns an error for the options these helpers do not simulate.
fn check_simulation(options: &CommonOptions) -> Result<(), Error> {
    if options.inbandfec {
        return Err(Error::Unsupported("in-band FEC"));
    }
    if options.loss != 0 {
        return Err(Error::Unsupported("packet loss simulation"));
    }
    Ok(())
}

/// Returns the contents of the weights file in `dnn`, if it names one.
fn read_weights(dnn: &DnnOptions) -> Result<Option<Vec<u8>>, Error> {
    dnn.weights_file
        .as_ref()
        .map(|path| {
            fs::read(path).map_err(|source| Error::WeightsFile {
                path: path.clone(),
                source,
            })
        })
        .transpose()
}

/// Returns the 16-bit samples of little-endian PCM `data`, padded with zeros to a multiple of
/// `frame_samples`.
fn read_pcm(data: &[u8], frame_samples: usize) -> Vec<i16> {
    let mut samples: Vec<i16> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&bytes| i16::from_le_bytes(bytes))
        .collect();
    let pad = (frame_samples - (samples.len() % frame_samples)) % frame_samples;
    samples.resize(samples.len() + pad, 0);
    samples
}

/// Appends a packet and its header to an `opus_demo` bitstream.
fn push_packet(stream: &mut Vec<u8>, packet: &[u8], final_range: u32) {
    stream.extend_from_slice(&(packet.len() as u32).to_be_bytes());
    stream.extend_from_slice(&final_range.to_be_bytes());
    stream.extend_from_slice(packet);
}

/// Returns the next packet of an `opus_demo` bitstream and its encoder's final range, or `None` at
/// its end.
fn next_packet<'a>(stream: &mut &'a [u8]) -> Result<Option<(&'a [u8], u32)>, Error> {
    if stream.is_empty() {
        return Ok(None);
    }
    let Some((&[l0, l1, l2, l3, f0, f1, f2, f3], rest)) = stream.split_first_chunk::<8>() else {
        return Err(Error::Truncated);
    };
    let len = u32::from_be_bytes([l0, l1, l2, l3]) as usize;
    let Some((packet, rest)) = rest.split_at_checked(len) else {
        return Err(Error::Truncated);
    };
    *stream = rest;
    Ok(Some((packet, u32::from_be_bytes([f0, f1, f2, f3]))))
}

/// Returns how many packets of an `opus_demo` bitstream have DRED, and how many it has in all.
///
/// # Errors
///
/// If the bitstream ends inside a packet.
pub fn count_dred_packets(mut stream: &[u8]) -> Result<(usize, usize), Error> {
    let mut with_dred = 0;
    let mut all = 0;
    while let Some((packet, _)) = next_packet(&mut stream)? {
        with_dred += usize::from(has_dred(packet));
        all += 1;
    }
    Ok((with_dred, all))
}

/// Returns true if `packet` has a DRED extension in its padding.
fn has_dred(packet: &[u8]) -> bool {
    Packet::parse(packet).is_ok_and(|packet| {
        parse_extensions(packet.padding(), usize::MAX, packet.frames().len())
            .is_ok_and(|extensions| extensions.iter().any(|ext| ext.id == DRED_EXTENSION_ID))
    })
}

fn opus_demo_encode_impl<B: OpusBackendTrait>(
    data: &[u8],
    EncodeArgs {
        sample_rate: sampling_rate,
        channels,
        application,
        bitrate,
        options,
    }: EncodeArgs,
    dnn: &DnnOptions,
) -> Result<(Vec<u8>, usize), Error> {
    let channels: usize = channels.into();
    check_simulation(&options.common)?;

    let mut enc = B::opus_encoder_create(
        usize::from(sampling_rate) as i32,
        channels as i32,
        application.into_opus(),
    )
    .map_err(Error::EncoderCreate)?;

    B::enc_set_bitrate(&mut enc, bitrate as i32);
    B::enc_set_bandwidth(
        &mut enc,
        options.bandwidth.map_or(OPUS_AUTO, Bandwidth::into_opus),
    );
    B::enc_set_vbr(&mut enc, i32::from(!options.cbr));
    B::enc_set_vbr_constraint(&mut enc, i32::from(options.cvbr));
    B::enc_set_complexity(&mut enc, i32::from(options.complexity));
    B::enc_set_force_channels(&mut enc, if options.forcemono { 1 } else { OPUS_AUTO });
    B::enc_set_packet_loss_perc(&mut enc, options.expected_loss as i32);
    B::enc_set_dtx(&mut enc, i32::from(options.dtx));
    B::enc_set_qext(&mut enc, i32::from(options.qext));
    let skip = B::enc_get_lookahead(&mut enc);
    B::enc_set_lsb_depth(&mut enc, 16);
    B::enc_set_expert_frame_duration(&mut enc, OPUS_FRAMESIZE_ARG);

    // DNN weight loading and DRED configuration
    if options.dred_duration > 0 {
        let loaded = match read_weights(dnn)? {
            Some(blob) => B::enc_set_dnn_blob(&mut enc, &blob),
            None if cfg!(all(feature = "dred", feature = "builtin-weights")) => Ok(()),
            None => Err(OPUS_UNIMPLEMENTED),
        };
        if let Err(code) = loaded {
            B::opus_encoder_destroy(enc);
            return Err(Error::Weights(code));
        }
        B::enc_set_dred_duration(&mut enc, options.dred_duration);
    }

    let frame_size: usize = options.framesize.samples_for_rate(sampling_rate);
    let samples = read_pcm(data, frame_size * channels);

    let mut output = Vec::<u8>::new();

    let mut buffer = vec![0u8; options.max_payload];
    for frame in samples.chunks_exact(frame_size * channels) {
        #[cfg(opurs_ent_dump)]
        let fpos = output.len();
        #[cfg(opurs_ent_dump)]
        eprintln!("START encoding packet @ 0x{:x}", fpos);

        let res = B::opus_encode(&mut enc, frame, frame_size as i32, &mut buffer);
        let Some(packet) = usize::try_from(res).ok().and_then(|len| buffer.get(..len)) else {
            B::opus_encoder_destroy(enc);
            return Err(Error::Encode(res));
        };

        let enc_final_range = B::enc_get_final_range(&mut enc);
        #[cfg(opurs_ent_dump)]
        eprintln!("END encoding packet @ 0x{:x}", fpos);

        push_packet(&mut output, packet, enc_final_range);
    }

    B::opus_encoder_destroy(enc);

    Ok((output, skip as usize))
}

/// Decode an opus stream, like `opus_demo -d`
///
/// See module documentation for the format of input and output data.
///
/// # Errors
///
/// If the stream ends inside a packet, or a packet's final range differs from its encoder's.
pub fn opus_demo_decode(
    backend: OpusBackend,
    data: &[u8],
    args: DecodeArgs,
    dnn: &DnnOptions,
) -> Result<Vec<u8>, Error> {
    opus_demo_decode_with::<Float>(backend, data, args, dnn)
}

/// Does the same as [`opus_demo_decode`] with an arithmetic.
///
/// # Errors
///
/// If the stream ends inside a packet, or a packet's final range differs from its encoder's.
pub fn opus_demo_decode_with<A: Reference>(
    backend: OpusBackend,
    data: &[u8],
    args: DecodeArgs,
    dnn: &DnnOptions,
) -> Result<Vec<u8>, Error> {
    match backend {
        OpusBackend::Rust => opus_demo_decode_impl::<RustLibopusBackend<A>>(data, args, dnn),
        OpusBackend::Upstream => {
            opus_demo_decode_impl::<UpstreamLibopusBackend<A>>(data, args, dnn)
        }
    }
}

fn opus_demo_decode_impl<B: OpusBackendTrait>(
    data: &[u8],
    DecodeArgs {
        sample_rate,
        channels,
        options,
        complexity,
    }: DecodeArgs,
    dnn: &DnnOptions,
) -> Result<Vec<u8>, Error> {
    let channels: usize = channels.into();
    check_simulation(&options)?;
    let dnn_blob = read_weights(dnn)?;

    let mut dec = B::opus_decoder_create(usize::from(sample_rate) as i32, channels as i32)
        .map_err(Error::DecoderCreate)?;
    let result = decode_stream::<B>(
        &mut dec,
        data,
        sample_rate,
        channels,
        options,
        complexity,
        dnn_blob.as_deref(),
    );
    B::opus_decoder_destroy(dec);
    result
}

fn decode_stream<B: OpusBackendTrait>(
    dec: &mut B::Decoder,
    mut data: &[u8],
    sample_rate: SampleRate,
    channels: usize,
    options: CommonOptions,
    complexity: Option<Complexity>,
    dnn_blob: Option<&[u8]>,
) -> Result<Vec<u8>, Error> {
    B::dec_set_ignore_extensions(dec, i32::from(options.ignore_extensions));

    if let Some(c) = complexity {
        B::dec_set_complexity(dec, i32::from(c));
    }
    if options.osce_bwe {
        B::dec_set_osce_bwe(dec, 1);
    }
    if let Some(blob) = dnn_blob {
        B::dec_set_dnn_blob(dec, blob).map_err(Error::Weights)?;
    }

    #[cfg(feature = "dred")]
    let mut dred_state = match (B::dred_decoder_create(), B::dred_alloc()) {
        (Ok(mut dred_dec), Ok(dred)) => {
            let loaded = dnn_blob.map(|blob| B::dred_set_dnn_blob(&mut dred_dec, blob));
            if let Some(Err(code)) = loaded {
                B::dred_free(dred);
                B::dred_decoder_destroy(dred_dec);
                return Err(Error::Weights(code));
            }
            Some((dred_dec, dred))
        }
        (Ok(dred_dec), Err(_)) => {
            B::dred_decoder_destroy(dred_dec);
            None
        }
        (Err(_), Ok(dred)) => {
            B::dred_free(dred);
            None
        }
        (Err(_), Err(_)) => None,
    };

    let mut frame_idx = 0;
    let mut lost_count = 0i32;
    let mut lost_prev = true;
    let mut samples = vec![0i32; MAX_FRAME_SIZE * channels];
    let mut output = Vec::<u8>::new();
    let result = 'decode: loop {
        let (packet_slice, enc_final_range) = match next_packet(&mut data) {
            Ok(Some(packet)) => packet,
            Ok(None) => break Ok(output),
            Err(error) => break Err(error),
        };
        let lost = packet_slice.is_empty();
        let run_decoder = if lost {
            lost_count += 1;
            0
        } else {
            1 + lost_count
        };

        #[cfg(feature = "dred")]
        let mut dred_input = 0i32;
        #[cfg(feature = "dred")]
        if !lost
            && lost_count > 0
            && let Some((dred_dec, dred)) = dred_state.as_mut()
        {
            let mut output_samples = B::dec_get_last_packet_duration(dec);
            if output_samples <= 0 {
                output_samples = (usize::from(sample_rate) as i32 / 50).max(1);
            }
            let max_dred_samples =
                (usize::from(sample_rate) as i32).min((lost_count * output_samples).max(0));
            let mut dred_end = 0;
            let ret = B::dred_parse(
                dred_dec,
                dred,
                packet_slice,
                max_dred_samples,
                usize::from(sample_rate) as i32,
                &mut dred_end,
            );
            dred_input = if ret > 0 { ret } else { 0 };
        }

        for fr in 0..run_decoder {
            let output_samples = if fr == lost_count - 1 && B::packet_has_lbrr(packet_slice) > 0 {
                // Upstream opus_demo prefers FEC decode for the final lost frame when LBRR is present.
                let mut frame_size = B::dec_get_last_packet_duration(dec);
                if frame_size <= 0 {
                    frame_size = (usize::from(sample_rate) as i32 / 50).max(1);
                }
                B::opus_decode24(dec, packet_slice, &mut samples, frame_size, 1)
            } else if fr < lost_count {
                // Mirror opus_demo loss handling: concealment decode uses
                // last packet duration rather than an oversized frame cap.
                let mut frame_size = B::dec_get_last_packet_duration(dec);
                if frame_size <= 0 {
                    frame_size = (usize::from(sample_rate) as i32 / 50).max(1);
                }
                #[cfg(feature = "dred")]
                {
                    if dred_input > 0 {
                        if let Some((_, dred)) = dred_state.as_ref() {
                            let dred_offset = (lost_count - fr) * frame_size;
                            B::dec_dred_decode24(dec, dred, dred_offset, &mut samples, frame_size)
                        } else {
                            B::opus_decode24(dec, &[][..], &mut samples, frame_size, 0)
                        }
                    } else {
                        B::opus_decode24(dec, &[][..], &mut samples, frame_size, 0)
                    }
                }
                #[cfg(not(feature = "dred"))]
                {
                    B::opus_decode24(dec, &[][..], &mut samples, frame_size, 0)
                }
            } else {
                B::opus_decode24(dec, packet_slice, &mut samples, MAX_FRAME_SIZE as i32, 0)
            };
            if output_samples < 0 {
                break 'decode Err(Error::Decode(output_samples));
            }
            for sample in samples.iter().take(output_samples as usize * channels) {
                let s = (*sample).clamp(-0x007fff00, 0x007fff00);
                let s16 = ((s + 128) >> 8) as i16;
                output.extend_from_slice(&s16.to_le_bytes());
            }
        }

        if enc_final_range != 0 && !lost && !lost_prev {
            let dec_final_range = B::dec_get_final_range(dec);
            if enc_final_range != dec_final_range {
                break Err(Error::RangeMismatch {
                    frame: frame_idx,
                    encoder: enc_final_range,
                    decoder: dec_final_range,
                });
            }
        }

        frame_idx += 1;
        lost_prev = lost;
        if !lost {
            lost_count = 0;
        }
    };

    #[cfg(feature = "dred")]
    if let Some((dred_dec, dred)) = dred_state {
        B::dred_free(dred);
        B::dred_decoder_destroy(dred_dec);
    }

    result
}

/// Trims decoded multistream PCM to its input: drops the encoder's `pre_skip` samples per channel
/// and pads or cuts the rest to `input_len` bytes.
pub fn opus_demo_adjust_length_multistream(
    data: &mut Vec<u8>,
    pre_skip: usize,
    input_len: usize,
    channels: i32,
) {
    let skip = pre_skip * channels as usize * 2;
    data.drain(..skip.min(data.len()));
    data.resize(input_len, 0);
}

/// Encode an Opus multistream stream using the same simple mux format as `opus_demo_encode`.
///
/// # Errors
///
/// If the layout is invalid, or the options ask for in-band FEC or loss.
pub fn opus_demo_encode_multistream(
    backend: OpusBackend,
    data: &[u8],
    args: MultistreamEncodeArgs,
) -> Result<(Vec<u8>, usize), Error> {
    opus_demo_encode_multistream_with::<Float>(backend, data, args)
}

/// Does the same as [`opus_demo_encode_multistream`] with an arithmetic.
///
/// # Errors
///
/// If the layout is invalid, or the options ask for in-band FEC or loss.
pub fn opus_demo_encode_multistream_with<A: Reference>(
    backend: OpusBackend,
    data: &[u8],
    args: MultistreamEncodeArgs,
) -> Result<(Vec<u8>, usize), Error> {
    match backend {
        OpusBackend::Rust => opus_demo_encode_multistream_impl::<RustLibopusBackend<A>>(data, args),
        OpusBackend::Upstream => {
            opus_demo_encode_multistream_impl::<UpstreamLibopusBackend<A>>(data, args)
        }
    }
}

/// Decode an Opus multistream stream produced by `opus_demo_encode_multistream`.
///
/// # Errors
///
/// If the layout is invalid, or the stream ends inside a packet.
pub fn opus_demo_decode_multistream(
    backend: OpusBackend,
    data: &[u8],
    args: MultistreamDecodeArgs,
) -> Result<Vec<u8>, Error> {
    opus_demo_decode_multistream_with::<Float>(backend, data, args)
}

/// Does the same as [`opus_demo_decode_multistream`] with an arithmetic.
///
/// # Errors
///
/// If the layout is invalid, or the stream ends inside a packet.
pub fn opus_demo_decode_multistream_with<A: Reference>(
    backend: OpusBackend,
    data: &[u8],
    args: MultistreamDecodeArgs,
) -> Result<Vec<u8>, Error> {
    match backend {
        OpusBackend::Rust => opus_demo_decode_multistream_impl::<RustLibopusBackend<A>>(data, args),
        OpusBackend::Upstream => {
            opus_demo_decode_multistream_impl::<UpstreamLibopusBackend<A>>(data, args)
        }
    }
}

fn opus_demo_encode_multistream_impl<B: OpusBackendTrait>(
    data: &[u8],
    MultistreamEncodeArgs {
        application,
        sample_rate,
        layout,
        bitrate,
        options,
    }: MultistreamEncodeArgs,
) -> Result<(Vec<u8>, usize), Error> {
    layout.validate().map_err(Error::Layout)?;
    let channels = layout.channels as usize;
    check_simulation(&options.common)?;

    let mut enc = B::opus_multistream_encoder_create(
        usize::from(sample_rate) as i32,
        layout.channels,
        layout.streams,
        layout.coupled_streams,
        &layout.mapping,
        application.into_opus(),
    )
    .map_err(Error::EncoderCreate)?;

    B::ms_enc_set_bitrate(&mut enc, bitrate as i32);
    B::ms_enc_set_bandwidth(
        &mut enc,
        options.bandwidth.map_or(OPUS_AUTO, Bandwidth::into_opus),
    );
    B::ms_enc_set_vbr(&mut enc, i32::from(!options.cbr));
    B::ms_enc_set_vbr_constraint(&mut enc, i32::from(options.cvbr));
    B::ms_enc_set_complexity(&mut enc, i32::from(options.complexity));
    B::ms_enc_set_inband_fec(&mut enc, i32::from(options.common.inbandfec));
    B::ms_enc_set_packet_loss_perc(&mut enc, options.expected_loss as i32);
    B::ms_enc_set_force_channels(&mut enc, if options.forcemono { 1 } else { OPUS_AUTO });
    B::ms_enc_set_dtx(&mut enc, i32::from(options.dtx));
    B::ms_enc_set_qext(&mut enc, i32::from(options.qext));
    let skip = B::ms_enc_get_lookahead(&mut enc);

    let frame_size = options.framesize.samples_for_rate(sample_rate);
    let samples = read_pcm(data, frame_size * channels);

    let mut output = Vec::<u8>::new();
    let mut buffer = vec![0u8; options.max_payload];
    for frame in samples.chunks_exact(frame_size * channels) {
        let res = B::opus_multistream_encode(&mut enc, frame, frame_size as i32, &mut buffer);
        let Some(packet) = usize::try_from(res).ok().and_then(|len| buffer.get(..len)) else {
            B::opus_multistream_encoder_destroy(enc);
            return Err(Error::Encode(res));
        };
        let enc_final_range = B::ms_enc_get_final_range(&mut enc);
        push_packet(&mut output, packet, enc_final_range);
    }

    B::opus_multistream_encoder_destroy(enc);

    Ok((output, skip as usize))
}

fn opus_demo_decode_multistream_impl<B: OpusBackendTrait>(
    mut data: &[u8],
    MultistreamDecodeArgs {
        sample_rate,
        layout,
        options,
        complexity,
    }: MultistreamDecodeArgs,
) -> Result<Vec<u8>, Error> {
    layout.validate().map_err(Error::Layout)?;
    let mut dec = B::opus_multistream_decoder_create(
        usize::from(sample_rate) as i32,
        layout.channels,
        layout.streams,
        layout.coupled_streams,
        &layout.mapping,
    )
    .map_err(Error::DecoderCreate)?;
    if let Some(c) = complexity {
        B::ms_dec_set_complexity(&mut dec, i32::from(c));
    }
    B::ms_dec_set_ignore_extensions(&mut dec, i32::from(options.ignore_extensions));

    let channels = layout.channels as usize;
    let mut samples = vec![0i16; MAX_FRAME_SIZE * channels];
    let mut output = Vec::<u8>::new();
    let result = loop {
        let (packet, _enc_final_range) = match next_packet(&mut data) {
            Ok(Some(packet)) => packet,
            Ok(None) => break Ok(output),
            Err(error) => break Err(error),
        };
        let decoded =
            B::opus_multistream_decode(&mut dec, packet, &mut samples, MAX_FRAME_SIZE as i32, 0);
        if decoded < 0 {
            break Err(Error::Decode(decoded));
        }
        for sample in samples.iter().take(decoded as usize * channels) {
            output.extend_from_slice(&sample.to_le_bytes());
        }
    };
    B::opus_multistream_decoder_destroy(dec);

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_reads_a_packet_larger_than_max_packet_whole() {
        let packet_len = MAX_PACKET + 1024;
        let mut stream = Vec::new();
        write_packet_header(&mut stream, packet_len as u32, 0).unwrap();
        stream.resize(stream.len() + packet_len, 0);

        let args = DecodeArgs {
            sample_rate: SampleRate::R48000,
            channels: Channels::Mono,
            options: CommonOptions::default(),
            complexity: None,
        };
        let dnn = DnnOptions::default();

        let result = opus_demo_decode(OpusBackend::Rust, &stream, args, &dnn);
        assert!(!matches!(result, Err(Error::Truncated)));
    }

    #[test]
    fn decode_reports_a_truncated_stream() {
        let mut stream = Vec::new();
        write_packet_header(&mut stream, 100, 0).unwrap();
        stream.resize(stream.len() + 99, 0);

        let args = DecodeArgs {
            sample_rate: SampleRate::R48000,
            channels: Channels::Mono,
            options: CommonOptions::default(),
            complexity: None,
        };
        let dnn = DnnOptions::default();

        let result = opus_demo_decode(OpusBackend::Rust, &stream, args, &dnn);
        assert!(matches!(result, Err(Error::Truncated)));
    }

    #[test]
    fn decode_with_a_complexity_needs_no_weights() {
        let args = DecodeArgs {
            sample_rate: SampleRate::R48000,
            channels: Channels::Mono,
            options: CommonOptions::default(),
            complexity: Some(Complexity::C5),
        };

        let result = opus_demo_decode(OpusBackend::Rust, &[], args, &DnnOptions::default());
        assert!(matches!(result.as_deref(), Ok([])), "{result:?}");
    }
}
