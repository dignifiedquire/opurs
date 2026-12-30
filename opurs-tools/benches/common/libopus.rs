//! The encoder and the decoder of libopus, with checked calls.

use std::{
    ffi::c_int,
    ptr::{self, NonNull},
};

use libopus_sys as c;
use opurs::{Application, Channels, Input, SampleRate};

use crate::coding::{check_control, check_count};

pub(crate) struct CEncoder {
    state: NonNull<c::OpusEncoder>,
    channels: Channels,
}

impl CEncoder {
    pub(crate) fn new(rate: SampleRate, channels: Channels, application: Application) -> Self {
        let mut error = 0;
        // SAFETY: the arguments are plain integers, and `error` outlives the call.
        let state = unsafe {
            c::opus_encoder_create(
                rate as i32,
                channels as i32,
                application as i32,
                &raw mut error,
            )
        };
        let state = NonNull::new(state)
            .unwrap_or_else(|| panic!("creating the C encoder returned the error {error}"));
        Self { state, channels }
    }

    /// Applies a request with a single `opus_int32` as its argument.
    pub(crate) fn set(&mut self, request: c_int, value: i32) {
        // SAFETY: the encoder is live, and every caller passes a request reading one `opus_int32`.
        check_control(unsafe { c::opus_encoder_ctl(self.state.as_ptr(), request, value) });
    }

    pub(crate) fn encode(&mut self, frame: &[i16], packet: &mut [u8]) -> usize {
        let frame_size = frame.len() / self.channels as usize;
        // SAFETY: the encoder is live, `frame` holds `frame_size` samples for each of its channels,
        // and `packet` is writable for the length given.
        check_count(unsafe {
            c::opus_encode(
                self.state.as_ptr(),
                frame.as_ptr(),
                frame_size as i32,
                packet.as_mut_ptr(),
                packet.len() as i32,
            )
        })
    }
}

impl Drop for CEncoder {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `opus_encoder_create` and is destroyed only here.
        unsafe { c::opus_encoder_destroy(self.state.as_ptr()) }
    }
}

pub(crate) struct CDecoder {
    state: NonNull<c::OpusDecoder>,
    channels: Channels,
}

impl CDecoder {
    pub(crate) fn new(rate: SampleRate, channels: Channels) -> Self {
        let mut error = 0;
        // SAFETY: the arguments are plain integers, and `error` outlives the call.
        let state = unsafe { c::opus_decoder_create(rate as i32, channels as i32, &raw mut error) };
        let state = NonNull::new(state)
            .unwrap_or_else(|| panic!("creating the C decoder returned the error {error}"));
        Self { state, channels }
    }

    /// Applies a request with a single `opus_int32` as its argument.
    pub(crate) fn set(&mut self, request: c_int, value: i32) {
        // SAFETY: the decoder is live, and every caller passes a request reading one `opus_int32`.
        check_control(unsafe { c::opus_decoder_ctl(self.state.as_ptr(), request, value) });
    }

    pub(crate) fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> usize {
        let (packet, len, fec) = match input {
            Input::Packet(packet) => (packet.as_ptr(), packet.len(), 0),
            Input::Lost => (ptr::null(), 0, 0),
            Input::Fec(packet) => (packet.as_ptr(), packet.len(), 1),
            _ => panic!("libopus has no call for {input:?}"),
        };
        let frame_size = pcm.len() / self.channels as usize;
        // SAFETY: the decoder is live, `packet` is readable for `len` bytes or null for a loss, and
        // `pcm` has room for `frame_size` samples for each channel of the decoder.
        check_count(unsafe {
            c::opus_decode(
                self.state.as_ptr(),
                packet,
                len as i32,
                pcm.as_mut_ptr(),
                frame_size as i32,
                fec,
            )
        })
    }
}

impl Drop for CDecoder {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `opus_decoder_create` and is destroyed only here.
        unsafe { c::opus_decoder_destroy(self.state.as_ptr()) }
    }
}
