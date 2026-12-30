//! The largest packet and frame, for the sizes of buffers.

use crate::enums::{FrameDuration, SampleRate};

/// The length of the longest packet from a single [`Encoder`](crate::Encoder) call, in bytes.
///
/// It has room for 120 ms at any bitrate, and a longer output changes nothing. A
/// shorter output is valid too, because the encoder lowers the quality to fit it.
/// Upstream recommends 4000 bytes, and they have room for 60 ms at any bitrate.
///
/// A [`multistream`](crate::multistream) or [`projection`](crate::projection)
/// encoder needs this length for each of its streams. With the quality extension
/// (feature `qext`), packets above 40 ms can be longer. Three times this length has
/// room for all of them.
///
/// ```
/// use opurs::{Application, Channels, Encoder, MAX_PACKET_LEN, SampleRate};
///
/// let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)?;
/// let mut packet = [0u8; MAX_PACKET_LEN];
/// let len = encoder.encode(&[0i16; 960], &mut packet)?;
/// assert!(len <= MAX_PACKET_LEN);
/// # Ok::<(), opurs::Error>(())
/// ```
// Upstream C: src/opus_encoder.c:packet_size_cap
pub const MAX_PACKET_LEN: usize = 6 * 1276;

/// The samples per channel of the maximum packet duration, 120 ms at 48 kHz.
///
/// If a decode call has less space, it will not be capable of decoding some
/// packets. Lower sample rates need less. At 96 kHz (feature `qext`), the same
/// duration has twice as many samples, and [`FrameDuration::samples`] returns them
/// for every rate.
///
/// The space for a lost packet needs to be exactly the duration of audio that is
/// missing.
///
/// ```
/// use opurs::{
///     Application, Channels, Decoder, Encoder, Input, MAX_FRAME_SIZE, MAX_PACKET_LEN, SampleRate,
/// };
///
/// let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)?;
/// let packet = encoder.encode_vec(&[0i16; 2 * 960], MAX_PACKET_LEN)?;
///
/// let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo)?;
/// let mut pcm = [0i16; 2 * MAX_FRAME_SIZE];
/// let samples = decoder.decode(Input::Packet(&packet), &mut pcm)?;
/// assert_eq!(samples, 960);
/// # Ok::<(), opurs::Error>(())
/// ```
pub const MAX_FRAME_SIZE: usize = FrameDuration::Ms120.samples(SampleRate::Hz48000);
