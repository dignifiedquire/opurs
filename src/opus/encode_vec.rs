//! Encode calls that return the packet in a new vector.

use alloc::vec::Vec;

use bytemuck::allocation::try_zeroed_vec;

use crate::{
    arithmetic::Arithmetic,
    error::Error,
    opus::{
        encoder::{Encoder, MAX_FRAME_PACKET},
        multistream, projection,
    },
};

/// The most bytes a call of a single encoder writes, whatever the length of its output.
const MAX_OUTPUT: usize = 6 * MAX_FRAME_PACKET;

/// Returns the packet `encode` writes into an output of `max_len` bytes.
fn collect_packet(
    max_len: usize,
    encode: impl FnOnce(&mut [u8]) -> Result<usize, Error>,
) -> Result<Vec<u8>, Error> {
    // A program can pass any length. The allocator provides the zeros, and a length that it refuses
    // is an error.
    let mut packet = try_zeroed_vec(max_len).map_err(|()| Error::AllocFail)?;
    let len = encode(&mut packet)?;
    packet.truncate(len);
    // Most packets are much shorter than `max_len`, and programs store many of them.
    packet.shrink_to_fit();
    Ok(packet)
}

impl<A: Arithmetic> Encoder<A> {
    /// Encodes an Opus frame, and returns the packet in a new vector.
    ///
    /// - `pcm`: Input signal, as for [`encode`](Self::encode).
    /// - `max_len`: The maximum number of bytes in the packet. It acts as the length
    ///   of the output of [`encode`](Self::encode).
    ///   [`MAX_PACKET_LEN`](crate::MAX_PACKET_LEN) suits every frame, and
    ///   [`usize::MAX`] sets no limit.
    ///
    /// The vector holds only the packet. Every call allocates memory, and
    /// [`encode`](Self::encode) can reuse a buffer.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`encode`](Self::encode), and [`Error::AllocFail`] if the
    /// system has no memory for the packet.
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{
    ///     Application, Channels, Encoder, MAX_PACKET_LEN, SampleRate, packet::count_samples,
    /// };
    ///
    /// let rate = SampleRate::Hz48000;
    /// let mut encoder = Encoder::new(rate, Channels::Stereo, Application::Audio)?;
    /// let packet = encoder.encode_vec(&[0i16; 2 * 960], MAX_PACKET_LEN)?;
    /// assert_eq!(count_samples(&packet, rate)?, 960);
    /// # Ok::<(), opurs::Error>(())
    /// ```
    pub fn encode_vec(&mut self, pcm: &[i16], max_len: usize) -> Result<Vec<u8>, Error> {
        collect_packet(max_len.min(MAX_OUTPUT), |output| self.encode(pcm, output))
    }

    /// Encodes an Opus frame from floating point input, and returns the packet in a new vector.
    ///
    /// `pcm` is as for [`encode_float`](Self::encode_float). `max_len` and the errors
    /// are as for [`encode_vec`](Self::encode_vec).
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{Application, Channels, Encoder, MAX_PACKET_LEN, SampleRate};
    ///
    /// let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)?;
    /// let packet = encoder.encode_vec_float(&[0.0; 960], MAX_PACKET_LEN)?;
    /// assert!(!packet.is_empty());
    /// # Ok::<(), opurs::Error>(())
    /// ```
    pub fn encode_vec_float(&mut self, pcm: &[f32], max_len: usize) -> Result<Vec<u8>, Error> {
        collect_packet(max_len.min(MAX_OUTPUT), |output| {
            self.encode_float(pcm, output)
        })
    }

    /// Encodes an Opus frame from 24-bit input, and returns the packet in a new vector.
    ///
    /// `pcm` is as for [`encode24`](Self::encode24). `max_len` and the errors are as
    /// for [`encode_vec`](Self::encode_vec).
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{Application, Channels, Encoder, MAX_PACKET_LEN, SampleRate};
    ///
    /// let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Audio)?;
    /// let packet = encoder.encode_vec24(&[0; 960], MAX_PACKET_LEN)?;
    /// assert!(!packet.is_empty());
    /// # Ok::<(), opurs::Error>(())
    /// ```
    pub fn encode_vec24(&mut self, pcm: &[i32], max_len: usize) -> Result<Vec<u8>, Error> {
        collect_packet(max_len.min(MAX_OUTPUT), |output| self.encode24(pcm, output))
    }
}

impl<A: Arithmetic> multistream::Encoder<A> {
    /// Encodes a multistream Opus frame, and returns the packet in a new vector.
    ///
    /// - `pcm`: Input signal, as for [`encode`](Self::encode).
    /// - `max_len`: The maximum number of bytes in the packet. It acts as the length
    ///   of the output of [`encode`](Self::encode).
    ///   [`MAX_PACKET_LEN`](crate::MAX_PACKET_LEN) and 2 more bytes for each stream
    ///   suit every frame.
    ///
    /// With [`RateControl::Cbr`](crate::RateControl::Cbr) and
    /// [`Bitrate::Max`](crate::Bitrate::Max), the packet fills all of `max_len`.
    ///
    /// The vector holds only the packet. Every call allocates memory, and
    /// [`encode`](Self::encode) can reuse a buffer.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`encode`](Self::encode), and [`Error::AllocFail`] if the
    /// system does not provide `max_len` bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{
    ///     Application, Bitrate, MAX_PACKET_LEN, SampleRate,
    ///     multistream::{Encoder, MappingFamily},
    ///     packet::count_samples,
    /// };
    ///
    /// let rate = SampleRate::Hz48000;
    /// let mut encoder = Encoder::surround(rate, 6, MappingFamily::Vorbis, Application::Audio)?;
    /// encoder.set_bitrate(Bitrate::try_from(256_000)?);
    ///
    /// let max_len = usize::from(encoder.layout().streams()) * (MAX_PACKET_LEN + 2);
    /// let packet = encoder.encode_vec(&[0i16; 6 * 960], max_len)?;
    /// assert_eq!(count_samples(&packet, rate)?, 960);
    /// # Ok::<(), opurs::Error>(())
    /// ```
    pub fn encode_vec(&mut self, pcm: &[i16], max_len: usize) -> Result<Vec<u8>, Error> {
        collect_packet(max_len, |output| self.encode(pcm, output))
    }

    /// Encodes a multistream Opus frame from floating point input, and returns the packet in a new
    /// vector.
    ///
    /// `pcm` is as for [`encode_float`](Self::encode_float). `max_len` and the errors
    /// are as for [`encode_vec`](Self::encode_vec).
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{
    ///     Application, MAX_PACKET_LEN, SampleRate,
    ///     multistream::{Encoder, Layout},
    /// };
    ///
    /// // Two unrelated channels, each in a stream of its own.
    /// let layout = Layout::new(2, 0, &[0, 1])?;
    /// let mut encoder = Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)?;
    /// let packet = encoder.encode_vec_float(&[0.0; 2 * 960], 2 * (MAX_PACKET_LEN + 2))?;
    /// assert!(!packet.is_empty());
    /// # Ok::<(), opurs::Error>(())
    /// ```
    pub fn encode_vec_float(&mut self, pcm: &[f32], max_len: usize) -> Result<Vec<u8>, Error> {
        collect_packet(max_len, |output| self.encode_float(pcm, output))
    }

    /// Encodes a multistream Opus frame from 24-bit input, and returns the packet in a new vector.
    ///
    /// `pcm` is as for [`encode24`](Self::encode24). `max_len` and the errors are as
    /// for [`encode_vec`](Self::encode_vec).
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{
    ///     Application, MAX_PACKET_LEN, SampleRate,
    ///     multistream::{Encoder, Layout},
    /// };
    ///
    /// let layout = Layout::new(2, 0, &[0, 1])?;
    /// let mut encoder = Encoder::new(SampleRate::Hz48000, &layout, Application::Audio)?;
    /// let packet = encoder.encode_vec24(&[0; 2 * 960], 2 * (MAX_PACKET_LEN + 2))?;
    /// assert!(!packet.is_empty());
    /// # Ok::<(), opurs::Error>(())
    /// ```
    pub fn encode_vec24(&mut self, pcm: &[i32], max_len: usize) -> Result<Vec<u8>, Error> {
        collect_packet(max_len, |output| self.encode24(pcm, output))
    }
}

impl<A: Arithmetic> projection::encoder::Encoder<A> {
    /// Encodes a projection Opus frame, and returns the packet in a new vector.
    ///
    /// - `pcm`: Input signal, as for [`encode`](Self::encode).
    /// - `max_len`: The maximum number of bytes in the packet. It acts as the length
    ///   of the output of [`encode`](Self::encode).
    ///   [`MAX_PACKET_LEN`](crate::MAX_PACKET_LEN) and 2 more bytes for each stream
    ///   suit every frame.
    ///
    /// With [`RateControl::Cbr`](crate::RateControl::Cbr) and
    /// [`Bitrate::Max`](crate::Bitrate::Max), the packet fills all of `max_len`.
    ///
    /// The vector holds only the packet. Every call allocates memory, and
    /// [`encode`](Self::encode) can reuse a buffer.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`encode`](Self::encode), and [`Error::AllocFail`] if the
    /// system does not provide `max_len` bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{
    ///     Application, MAX_PACKET_LEN, SampleRate, multistream::MappingFamily, packet::count_samples,
    ///     projection::Encoder,
    /// };
    ///
    /// // First order Ambisonics.
    /// let rate = SampleRate::Hz48000;
    /// let family = MappingFamily::AmbisonicsProjection;
    /// let mut encoder = Encoder::new(rate, 4, family, Application::Audio)?;
    ///
    /// let max_len = usize::from(encoder.layout().streams()) * (MAX_PACKET_LEN + 2);
    /// let packet = encoder.encode_vec(&[0i16; 4 * 960], max_len)?;
    /// assert_eq!(count_samples(&packet, rate)?, 960);
    /// # Ok::<(), opurs::Error>(())
    /// ```
    pub fn encode_vec(&mut self, pcm: &[i16], max_len: usize) -> Result<Vec<u8>, Error> {
        collect_packet(max_len, |output| self.encode(pcm, output))
    }

    /// Encodes a projection Opus frame from floating point input, and returns the packet in a new
    /// vector.
    ///
    /// `pcm` is as for [`encode_float`](Self::encode_float). `max_len` and the errors
    /// are as for [`encode_vec`](Self::encode_vec).
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{
    ///     Application, MAX_PACKET_LEN, SampleRate, multistream::MappingFamily, projection::Encoder,
    /// };
    ///
    /// let family = MappingFamily::AmbisonicsProjection;
    /// let mut encoder = Encoder::new(SampleRate::Hz48000, 4, family, Application::Audio)?;
    /// let packet = encoder.encode_vec_float(&[0.0; 4 * 960], 2 * (MAX_PACKET_LEN + 2))?;
    /// assert!(!packet.is_empty());
    /// # Ok::<(), opurs::Error>(())
    /// ```
    pub fn encode_vec_float(&mut self, pcm: &[f32], max_len: usize) -> Result<Vec<u8>, Error> {
        collect_packet(max_len, |output| self.encode_float(pcm, output))
    }

    /// Encodes a projection Opus frame from 24-bit input, and returns the packet in a new vector.
    ///
    /// `pcm` is as for [`encode24`](Self::encode24). `max_len` and the errors are as
    /// for [`encode_vec`](Self::encode_vec).
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{
    ///     Application, MAX_PACKET_LEN, SampleRate, multistream::MappingFamily, projection::Encoder,
    /// };
    ///
    /// let family = MappingFamily::AmbisonicsProjection;
    /// let mut encoder = Encoder::new(SampleRate::Hz48000, 4, family, Application::Audio)?;
    /// let packet = encoder.encode_vec24(&[0; 4 * 960], 2 * (MAX_PACKET_LEN + 2))?;
    /// assert!(!packet.is_empty());
    /// # Ok::<(), opurs::Error>(())
    /// ```
    pub fn encode_vec24(&mut self, pcm: &[i32], max_len: usize) -> Result<Vec<u8>, Error> {
        collect_packet(max_len, |output| self.encode24(pcm, output))
    }
}
