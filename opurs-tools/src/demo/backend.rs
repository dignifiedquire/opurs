use clap::ValueEnum;

pub(crate) trait OpusBackendTrait {
    type Encoder;
    type Decoder;
    type MSEncoder;
    type MSDecoder;
    #[cfg(feature = "dred")]
    type DredDecoder;
    #[cfg(feature = "dred")]
    type DredState;

    fn opus_encoder_create(fs: i32, channels: i32, application: i32) -> Result<Self::Encoder, i32>;
    fn enc_set_bitrate(st: &mut Self::Encoder, val: i32);
    fn enc_set_bandwidth(st: &mut Self::Encoder, val: i32);
    fn enc_set_vbr(st: &mut Self::Encoder, val: i32);
    fn enc_set_vbr_constraint(st: &mut Self::Encoder, val: i32);
    fn enc_set_complexity(st: &mut Self::Encoder, val: i32);
    fn enc_set_force_channels(st: &mut Self::Encoder, val: i32);
    fn enc_set_dtx(st: &mut Self::Encoder, val: i32);
    fn enc_set_lsb_depth(st: &mut Self::Encoder, val: i32);
    fn enc_set_expert_frame_duration(st: &mut Self::Encoder, val: i32);
    fn enc_set_qext(st: &mut Self::Encoder, val: i32);
    fn enc_set_inband_fec(st: &mut Self::Encoder, val: i32);
    fn enc_set_packet_loss_perc(st: &mut Self::Encoder, val: i32);
    fn enc_set_force_mode(st: &mut Self::Encoder, val: i32);
    fn enc_get_lookahead(st: &mut Self::Encoder) -> i32;
    fn enc_get_final_range(st: &mut Self::Encoder) -> u32;
    fn opus_encode(st: &mut Self::Encoder, pcm: &[i16], frame_size: i32, data: &mut [u8]) -> i32;
    /// Encodes the first `frame_size` samples per channel of `pcm`, and `pcm` must hold them.
    fn opus_encode24(st: &mut Self::Encoder, pcm: &[i32], frame_size: i32, data: &mut [u8]) -> i32;
    fn packet_samples(data: &[u8], fs: i32) -> i32;
    fn opus_encoder_destroy(st: Self::Encoder);

    fn enc_set_dred_duration(st: &mut Self::Encoder, val: i32);
    fn enc_set_dnn_blob(st: &mut Self::Encoder, data: &[u8]) -> Result<(), i32>;

    fn opus_decoder_create(fs: i32, channels: i32) -> Result<Self::Decoder, i32>;
    fn opus_decode24(
        st: &mut Self::Decoder,
        data: &[u8],
        pcm: &mut [i32],
        frame_size: i32,
        decode_fec: i32,
    ) -> i32;
    fn packet_has_lbrr(data: &[u8]) -> i32;
    fn dec_get_final_range(st: &mut Self::Decoder) -> u32;
    fn dec_get_last_packet_duration(st: &mut Self::Decoder) -> i32;
    fn dec_set_complexity(st: &mut Self::Decoder, val: i32);
    fn dec_set_ignore_extensions(st: &mut Self::Decoder, val: i32);
    fn dec_set_osce_bwe(st: &mut Self::Decoder, val: i32);
    fn dec_set_dnn_blob(st: &mut Self::Decoder, data: &[u8]) -> Result<(), i32>;
    fn opus_decoder_destroy(st: Self::Decoder);

    #[cfg(feature = "dred")]
    fn dred_decoder_create() -> Result<Self::DredDecoder, i32>;
    #[cfg(feature = "dred")]
    fn dred_decoder_destroy(st: Self::DredDecoder);
    #[cfg(feature = "dred")]
    fn dred_alloc() -> Result<Self::DredState, i32>;
    #[cfg(feature = "dred")]
    fn dred_free(st: Self::DredState);
    #[cfg(feature = "dred")]
    fn dred_set_dnn_blob(st: &mut Self::DredDecoder, data: &[u8]) -> Result<(), i32>;
    #[cfg(feature = "dred")]
    fn dred_parse(
        dred_dec: &mut Self::DredDecoder,
        dred: &mut Self::DredState,
        data: &[u8],
        max_dred_samples: i32,
        sampling_rate: i32,
        dred_end: &mut i32,
    ) -> i32;
    #[cfg(feature = "dred")]
    fn dec_dred_decode24(
        dec: &mut Self::Decoder,
        dred: &Self::DredState,
        dred_offset: i32,
        pcm: &mut [i32],
        frame_size: i32,
    ) -> i32;

    fn opus_multistream_encoder_create(
        fs: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
        application: i32,
    ) -> Result<Self::MSEncoder, i32>;
    fn ms_enc_set_bitrate(st: &mut Self::MSEncoder, val: i32);
    fn ms_enc_set_bandwidth(st: &mut Self::MSEncoder, val: i32);
    fn ms_enc_set_vbr(st: &mut Self::MSEncoder, val: i32);
    fn ms_enc_set_vbr_constraint(st: &mut Self::MSEncoder, val: i32);
    fn ms_enc_set_complexity(st: &mut Self::MSEncoder, val: i32);
    fn ms_enc_set_inband_fec(st: &mut Self::MSEncoder, val: i32);
    fn ms_enc_set_packet_loss_perc(st: &mut Self::MSEncoder, val: i32);
    fn ms_enc_set_force_channels(st: &mut Self::MSEncoder, val: i32);
    fn ms_enc_set_dtx(st: &mut Self::MSEncoder, val: i32);
    fn ms_enc_set_qext(st: &mut Self::MSEncoder, val: i32);
    fn ms_enc_get_lookahead(st: &mut Self::MSEncoder) -> i32;
    fn ms_enc_get_final_range(st: &mut Self::MSEncoder) -> u32;
    fn opus_multistream_encode(
        st: &mut Self::MSEncoder,
        pcm: &[i16],
        frame_size: i32,
        data: &mut [u8],
    ) -> i32;
    fn opus_multistream_encoder_destroy(st: Self::MSEncoder);

    fn opus_multistream_decoder_create(
        fs: i32,
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
    ) -> Result<Self::MSDecoder, i32>;
    fn opus_multistream_decode(
        st: &mut Self::MSDecoder,
        data: &[u8],
        pcm: &mut [i16],
        frame_size: i32,
        decode_fec: i32,
    ) -> i32;
    fn ms_dec_set_complexity(st: &mut Self::MSDecoder, val: i32);
    fn ms_dec_set_ignore_extensions(st: &mut Self::MSDecoder, val: i32);
    fn opus_multistream_decoder_destroy(st: Self::MSDecoder);
}

mod rust_backend {
    use std::marker::PhantomData;

    use libopus_sys::{OPUS_AUTO, OPUS_FRAMESIZE_ARG, OPUS_UNIMPLEMENTED};
    #[cfg(feature = "osce")]
    use opurs::OsceBwe;
    #[cfg(feature = "qext")]
    use opurs::Qext;
    #[cfg(feature = "dred")]
    use opurs::dred::{Dred, DredDecoder, Processing};
    use opurs::{
        Application, Bandwidth, Bitrate, Channels, Decoder, Dtx, Encoder, Error, Extensions, Float,
        FrameDuration, InbandFec, Input, Mode, RateControl, SampleRate,
        internals::set_force_mode,
        multistream::{self, Layout},
        packet::Packet,
    };

    use crate::parity::Reference;
    #[cfg(any(
        feature = "deep-plc",
        feature = "dred",
        feature = "osce",
        feature = "qext"
    ))]
    use crate::parity::as_float_mut;

    /// opurs with an arithmetic.
    pub(crate) struct RustLibopusBackend<A = Float>(PhantomData<A>);

    /// Converts a C control value to a `u8` value type, or returns `None` for a value C rejects.
    fn narrow<T: TryFrom<u8, Error = Error>>(value: i32) -> Option<T> {
        u8::try_from(value)
            .map_err(|_| Error::BadArg)
            .and_then(T::try_from)
            .ok()
    }

    /// Returns the first `frame_size` samples per channel of `pcm`, or `None` if it holds fewer.
    fn slice_frame(pcm: &mut [i32], frame_size: i32, channels: Channels) -> Option<&mut [i32]> {
        let len = usize::try_from(frame_size)
            .ok()?
            .checked_mul(usize::from(channels as u8))?;
        pcm.get_mut(..len)
    }

    /// Returns the mode `OPUS_SET_VBR(value)` selects for an encoder in `current`.
    ///
    /// A CBR encoder hides its constraint, so turning VBR on selects the constrained default.
    fn select_vbr(value: i32, current: RateControl) -> RateControl {
        match (value, current) {
            (0, _) => RateControl::Cbr,
            (_, RateControl::Vbr) => RateControl::Vbr,
            _ => RateControl::ConstrainedVbr,
        }
    }

    /// Returns the multistream layout of C's layout arguments, or the error C returns for them.
    fn ms_layout(
        channels: i32,
        streams: i32,
        coupled_streams: i32,
        mapping: &[u8],
    ) -> Result<Layout, i32> {
        let (Ok(channels), Ok(streams), Ok(coupled_streams)) = (
            usize::try_from(channels),
            u8::try_from(streams),
            u8::try_from(coupled_streams),
        ) else {
            return Err(i32::from(Error::BadArg));
        };
        let mapping = mapping
            .get(..channels)
            .ok_or_else(|| i32::from(Error::BadArg))?;
        Layout::new(streams, coupled_streams, mapping).map_err(i32::from)
    }

    /// Returns the VBR mode `OPUS_SET_VBR_CONSTRAINT(value)` selects.
    fn select_constraint(value: i32) -> RateControl {
        if value == 0 {
            RateControl::Vbr
        } else {
            RateControl::ConstrainedVbr
        }
    }

    impl<A: Reference> super::OpusBackendTrait for RustLibopusBackend<A> {
        type Encoder = Box<Encoder<A>>;
        type Decoder = Box<Decoder<A>>;
        type MSEncoder = Box<multistream::Encoder<A>>;
        type MSDecoder = Box<multistream::Decoder<A>>;
        #[cfg(feature = "dred")]
        type DredDecoder = DredDecoder;
        #[cfg(feature = "dred")]
        type DredState = Dred;

        fn opus_encoder_create(
            fs: i32,
            channels: i32,
            application: i32,
        ) -> Result<Box<Encoder<A>>, i32> {
            let sample_rate = SampleRate::try_from(fs).map_err(i32::from)?;
            let channels = Channels::try_from(channels).map_err(i32::from)?;
            let application = Application::try_from(application).map_err(i32::from)?;
            Encoder::with_arithmetic(A::VALUE, sample_rate, channels, application)
                .map(Box::new)
                .map_err(Into::into)
        }

        fn enc_set_bitrate(st: &mut Box<Encoder<A>>, val: i32) {
            if let Ok(bitrate) = Bitrate::try_from(val) {
                st.set_bitrate(bitrate);
            }
        }
        fn enc_set_bandwidth(st: &mut Box<Encoder<A>>, val: i32) {
            if val == OPUS_AUTO {
                st.set_bandwidth(None);
            } else if let Ok(bw) = Bandwidth::try_from(val) {
                st.set_bandwidth(Some(bw));
            }
        }
        fn enc_set_vbr(st: &mut Box<Encoder<A>>, val: i32) {
            st.set_rate_control(select_vbr(val, st.rate_control()));
        }
        fn enc_set_vbr_constraint(st: &mut Box<Encoder<A>>, val: i32) {
            let current = st.rate_control();
            st.set_rate_control(select_constraint(val));
            if current == RateControl::Cbr {
                st.set_rate_control(RateControl::Cbr);
            }
        }
        fn enc_set_complexity(st: &mut Box<Encoder<A>>, val: i32) {
            if let Some(value) = narrow(val) {
                st.set_complexity(value);
            }
        }
        fn enc_set_force_channels(st: &mut Box<Encoder<A>>, val: i32) {
            let ch = if val == OPUS_AUTO {
                None
            } else if let Ok(ch) = Channels::try_from(val) {
                Some(ch)
            } else {
                return;
            };
            // C rejects two channels on a mono encoder and keeps the setting, as this does.
            let _ = st.set_force_channels(ch);
        }
        fn enc_set_dtx(st: &mut Box<Encoder<A>>, val: i32) {
            st.set_dtx(if val != 0 {
                Dtx::Enabled
            } else {
                Dtx::Disabled
            });
        }
        fn enc_set_lsb_depth(st: &mut Box<Encoder<A>>, val: i32) {
            if let Some(value) = narrow(val) {
                st.set_lsb_depth(value);
            }
        }
        fn enc_set_expert_frame_duration(st: &mut Box<Encoder<A>>, val: i32) {
            if val == OPUS_FRAMESIZE_ARG {
                st.set_frame_duration(None);
            } else if let Ok(duration) = FrameDuration::try_from(val) {
                st.set_frame_duration(Some(duration));
            }
        }
        fn enc_set_qext(st: &mut Box<Encoder<A>>, val: i32) {
            #[cfg(feature = "qext")]
            if let Some(st) = as_float_mut::<Encoder>(&mut **st) {
                st.set_qext(if val != 0 {
                    Qext::Enabled
                } else {
                    Qext::Disabled
                });
            }
            // C without QEXT rejects the request and keeps its state.
            #[cfg(not(feature = "qext"))]
            let _ = (st, val);
        }
        fn enc_set_inband_fec(st: &mut Box<Encoder<A>>, val: i32) {
            if let Ok(fec) = InbandFec::try_from(val) {
                st.set_inband_fec(fec);
            }
        }
        fn enc_set_packet_loss_perc(st: &mut Box<Encoder<A>>, val: i32) {
            if let Some(loss) = narrow(val) {
                st.set_packet_loss(loss);
            }
        }
        fn enc_set_force_mode(st: &mut Box<Encoder<A>>, val: i32) {
            if val == OPUS_AUTO {
                set_force_mode(st, None);
            } else if let Ok(mode) = Mode::try_from(val) {
                set_force_mode(st, Some(mode));
            }
        }
        fn enc_get_lookahead(st: &mut Box<Encoder<A>>) -> i32 {
            st.lookahead() as i32
        }
        fn enc_get_final_range(st: &mut Box<Encoder<A>>) -> u32 {
            st.final_range()
        }

        fn opus_encode(
            st: &mut Box<Encoder<A>>,
            pcm: &[i16],
            frame_size: i32,
            data: &mut [u8],
        ) -> i32 {
            let len = usize::try_from(frame_size)
                .ok()
                .and_then(|frame_size| frame_size.checked_mul(usize::from(st.channels() as u8)));
            let Some(pcm) = len.and_then(|len| pcm.get(..len)) else {
                return i32::from(Error::BadArg);
            };
            match st.encode(pcm, data) {
                Ok(n) => n as i32,
                Err(e) => i32::from(e),
            }
        }

        fn opus_encode24(
            st: &mut Box<Encoder<A>>,
            pcm: &[i32],
            frame_size: i32,
            data: &mut [u8],
        ) -> i32 {
            let len = usize::try_from(frame_size)
                .ok()
                .and_then(|frame_size| frame_size.checked_mul(usize::from(st.channels() as u8)));
            let Some(pcm) = len.and_then(|len| pcm.get(..len)) else {
                return i32::from(Error::BadArg);
            };
            match st.encode24(pcm, data) {
                Ok(n) => n as i32,
                Err(e) => i32::from(e),
            }
        }

        fn packet_samples(data: &[u8], fs: i32) -> i32 {
            let rate = match SampleRate::try_from(fs) {
                Ok(rate) => rate,
                Err(e) => return i32::from(e),
            };
            match Packet::parse(data) {
                Ok(packet) => packet.samples(rate) as i32,
                Err(e) => i32::from(e),
            }
        }

        fn enc_set_dred_duration(st: &mut Box<Encoder<A>>, val: i32) {
            #[cfg(feature = "dred")]
            if let (Some(st), Some(duration)) = (as_float_mut::<Encoder>(&mut **st), narrow(val)) {
                st.set_dred_duration(duration);
            }
            // C without DRED rejects the request and keeps its state.
            #[cfg(not(feature = "dred"))]
            let _ = (st, val);
        }

        fn enc_set_dnn_blob(st: &mut Box<Encoder<A>>, data: &[u8]) -> Result<(), i32> {
            #[cfg(feature = "dred")]
            return as_float_mut::<Encoder>(&mut **st)
                .ok_or(OPUS_UNIMPLEMENTED)?
                .set_dnn_blob(data)
                .map_err(i32::from);
            #[cfg(not(feature = "dred"))]
            {
                let _ = (st, data);
                Err(OPUS_UNIMPLEMENTED)
            }
        }

        fn opus_encoder_destroy(_st: Box<Encoder<A>>) {}

        fn opus_decoder_create(fs: i32, channels: i32) -> Result<Box<Decoder<A>>, i32> {
            let sample_rate = SampleRate::try_from(fs).map_err(i32::from)?;
            let channels = Channels::try_from(channels).map_err(i32::from)?;
            Decoder::with_arithmetic(A::VALUE, sample_rate, channels)
                .map(Box::new)
                .map_err(Into::into)
        }

        fn opus_decode24(
            st: &mut Box<Decoder<A>>,
            data: &[u8],
            pcm: &mut [i32],
            frame_size: i32,
            decode_fec: i32,
        ) -> i32 {
            let input = match (decode_fec != 0, data.is_empty()) {
                (_, true) => Input::Lost,
                (true, false) => Input::Fec(data),
                (false, false) => Input::Packet(data),
            };
            let Some(pcm) = slice_frame(pcm, frame_size, st.channels()) else {
                return i32::from(Error::BadArg);
            };
            match st.decode24(input, pcm) {
                Ok(n) => n as i32,
                Err(e) => i32::from(e),
            }
        }

        fn packet_has_lbrr(data: &[u8]) -> i32 {
            match Packet::parse(data).map(|packet| packet.has_lbrr()) {
                Ok(true) => 1,
                Ok(false) => 0,
                Err(e) => i32::from(e),
            }
        }

        fn dec_get_final_range(st: &mut Box<Decoder<A>>) -> u32 {
            st.final_range()
        }

        fn dec_get_last_packet_duration(st: &mut Box<Decoder<A>>) -> i32 {
            st.last_packet_duration() as i32
        }

        fn dec_set_complexity(st: &mut Box<Decoder<A>>, val: i32) {
            if let Some(value) = narrow(val) {
                st.set_complexity(value);
            }
        }

        fn dec_set_ignore_extensions(st: &mut Box<Decoder<A>>, val: i32) {
            st.set_extensions(if val != 0 {
                Extensions::Disabled
            } else {
                Extensions::Enabled
            });
        }

        fn dec_set_osce_bwe(st: &mut Box<Decoder<A>>, val: i32) {
            #[cfg(feature = "osce")]
            if let Some(st) = as_float_mut::<Decoder>(&mut **st) {
                st.set_osce_bwe(if val != 0 {
                    OsceBwe::Enabled
                } else {
                    OsceBwe::Disabled
                });
            }
            #[cfg(not(feature = "osce"))]
            let _ = (st, val);
        }

        fn dec_set_dnn_blob(st: &mut Box<Decoder<A>>, data: &[u8]) -> Result<(), i32> {
            #[cfg(any(feature = "deep-plc", feature = "osce"))]
            return as_float_mut::<Decoder>(&mut **st)
                .ok_or(OPUS_UNIMPLEMENTED)?
                .set_dnn_blob(data)
                .map_err(i32::from);
            #[cfg(not(any(feature = "deep-plc", feature = "osce")))]
            {
                let _ = (st, data);
                Err(OPUS_UNIMPLEMENTED)
            }
        }

        fn opus_decoder_destroy(_st: Box<Decoder<A>>) {}

        #[cfg(feature = "dred")]
        fn dred_decoder_create() -> Result<Self::DredDecoder, i32> {
            DredDecoder::new().map_err(i32::from)
        }

        #[cfg(feature = "dred")]
        fn dred_decoder_destroy(st: Self::DredDecoder) {
            drop(st);
        }

        #[cfg(feature = "dred")]
        fn dred_alloc() -> Result<Self::DredState, i32> {
            Ok(Dred::new())
        }

        #[cfg(feature = "dred")]
        fn dred_free(_st: Self::DredState) {}

        #[cfg(feature = "dred")]
        fn dred_set_dnn_blob(st: &mut Self::DredDecoder, data: &[u8]) -> Result<(), i32> {
            st.set_dnn_blob(data).map_err(i32::from)
        }

        #[cfg(feature = "dred")]
        fn dred_parse(
            dred_dec: &mut Self::DredDecoder,
            dred: &mut Self::DredState,
            data: &[u8],
            max_dred_samples: i32,
            sampling_rate: i32,
            dred_end: &mut i32,
        ) -> i32 {
            let (Ok(max_samples), Ok(rate)) = (
                usize::try_from(max_dred_samples),
                SampleRate::try_from(sampling_rate),
            ) else {
                return i32::from(Error::BadArg);
            };
            match dred_dec.parse(data, max_samples, rate, Processing::Now, dred) {
                Ok(span) => {
                    *dred_end = span.end as i32;
                    span.available as i32
                }
                Err(e) => i32::from(e),
            }
        }

        #[cfg(feature = "dred")]
        fn dec_dred_decode24(
            dec: &mut Self::Decoder,
            dred: &Self::DredState,
            dred_offset: i32,
            pcm: &mut [i32],
            frame_size: i32,
        ) -> i32 {
            let Some(dec) = as_float_mut::<Decoder>(&mut **dec) else {
                return OPUS_UNIMPLEMENTED;
            };
            let (Some(pcm), Ok(offset)) = (
                slice_frame(pcm, frame_size, dec.channels()),
                usize::try_from(dred_offset),
            ) else {
                return i32::from(Error::BadArg);
            };
            match dec.decode_dred24(dred, offset, pcm) {
                Ok(n) => n as i32,
                Err(e) => i32::from(e),
            }
        }

        fn opus_multistream_encoder_create(
            fs: i32,
            channels: i32,
            streams: i32,
            coupled_streams: i32,
            mapping: &[u8],
            application: i32,
        ) -> Result<Self::MSEncoder, i32> {
            let sample_rate = SampleRate::try_from(fs).map_err(i32::from)?;
            let application = Application::try_from(application).map_err(i32::from)?;
            let layout = ms_layout(channels, streams, coupled_streams, mapping)?;
            multistream::Encoder::with_arithmetic(A::VALUE, sample_rate, &layout, application)
                .map(Box::new)
                .map_err(Into::into)
        }

        fn ms_enc_set_bitrate(st: &mut Self::MSEncoder, val: i32) {
            if let Ok(bitrate) = Bitrate::try_from(val) {
                st.set_bitrate(bitrate);
            }
        }

        fn ms_enc_set_bandwidth(st: &mut Self::MSEncoder, val: i32) {
            if val == OPUS_AUTO {
                st.set_bandwidth(None);
            } else if let Ok(bw) = Bandwidth::try_from(val) {
                st.set_bandwidth(Some(bw));
            }
        }

        fn ms_enc_set_vbr(st: &mut Self::MSEncoder, val: i32) {
            st.set_rate_control(select_vbr(val, st.rate_control()));
        }

        fn ms_enc_set_vbr_constraint(st: &mut Self::MSEncoder, val: i32) {
            let current = st.rate_control();
            st.set_rate_control(select_constraint(val));
            if current == RateControl::Cbr {
                st.set_rate_control(RateControl::Cbr);
            }
        }

        fn ms_enc_set_complexity(st: &mut Self::MSEncoder, val: i32) {
            if let Some(value) = narrow(val) {
                st.set_complexity(value);
            }
        }

        fn ms_enc_set_inband_fec(st: &mut Self::MSEncoder, val: i32) {
            if let Ok(fec) = InbandFec::try_from(val) {
                st.set_inband_fec(fec);
            }
        }

        fn ms_enc_set_packet_loss_perc(st: &mut Self::MSEncoder, val: i32) {
            if let Some(value) = narrow(val) {
                st.set_packet_loss(value);
            }
        }

        fn ms_enc_set_force_channels(st: &mut Self::MSEncoder, val: i32) {
            let ch = if val == OPUS_AUTO {
                None
            } else if let Ok(ch) = Channels::try_from(val) {
                Some(ch)
            } else {
                return;
            };
            // C rejects a channel count it cannot force and keeps the setting, as this does.
            let _ = st.set_force_channels(ch);
        }

        fn ms_enc_set_dtx(st: &mut Self::MSEncoder, val: i32) {
            st.set_dtx(if val != 0 {
                Dtx::Enabled
            } else {
                Dtx::Disabled
            });
        }

        fn ms_enc_set_qext(st: &mut Self::MSEncoder, val: i32) {
            #[cfg(feature = "qext")]
            if let Some(st) = as_float_mut::<multistream::Encoder>(&mut **st) {
                st.set_qext(if val != 0 {
                    Qext::Enabled
                } else {
                    Qext::Disabled
                });
            }
            // C without QEXT rejects the request and keeps its state.
            #[cfg(not(feature = "qext"))]
            let _ = (st, val);
        }

        fn ms_enc_get_lookahead(st: &mut Self::MSEncoder) -> i32 {
            st.lookahead() as i32
        }

        fn ms_enc_get_final_range(st: &mut Self::MSEncoder) -> u32 {
            st.final_range()
        }

        fn opus_multistream_encode(
            st: &mut Self::MSEncoder,
            pcm: &[i16],
            frame_size: i32,
            data: &mut [u8],
        ) -> i32 {
            let len = usize::try_from(frame_size)
                .ok()
                .and_then(|frame_size| frame_size.checked_mul(st.layout().channels()));
            let Some(pcm) = len.and_then(|len| pcm.get(..len)) else {
                return i32::from(Error::BadArg);
            };
            match st.encode(pcm, data) {
                Ok(n) => n as i32,
                Err(e) => i32::from(e),
            }
        }

        fn opus_multistream_encoder_destroy(_st: Self::MSEncoder) {}

        fn opus_multistream_decoder_create(
            fs: i32,
            channels: i32,
            streams: i32,
            coupled_streams: i32,
            mapping: &[u8],
        ) -> Result<Self::MSDecoder, i32> {
            let sample_rate = SampleRate::try_from(fs).map_err(i32::from)?;
            let layout = ms_layout(channels, streams, coupled_streams, mapping)?;
            multistream::Decoder::with_arithmetic(A::VALUE, sample_rate, &layout)
                .map(Box::new)
                .map_err(Into::into)
        }

        fn opus_multistream_decode(
            st: &mut Self::MSDecoder,
            data: &[u8],
            pcm: &mut [i16],
            frame_size: i32,
            decode_fec: i32,
        ) -> i32 {
            let input = match (decode_fec != 0, data.is_empty()) {
                (_, true) => Input::Lost,
                (true, false) => Input::Fec(data),
                (false, false) => Input::Packet(data),
            };
            let len = usize::try_from(frame_size)
                .ok()
                .and_then(|frame_size| frame_size.checked_mul(st.layout().channels()));
            let Some(pcm) = len.and_then(|len| pcm.get_mut(..len)) else {
                return i32::from(Error::BadArg);
            };
            match st.decode(input, pcm) {
                Ok(n) => n as i32,
                Err(e) => i32::from(e),
            }
        }

        fn ms_dec_set_complexity(st: &mut Self::MSDecoder, val: i32) {
            if let Some(value) = narrow(val) {
                st.set_complexity(value);
            }
        }

        fn ms_dec_set_ignore_extensions(st: &mut Self::MSDecoder, val: i32) {
            let extensions = if val != 0 {
                Extensions::Disabled
            } else {
                Extensions::Enabled
            };
            for stream in 0..usize::from(st.layout().streams()) {
                if let Some(decoder) = st.stream_mut(stream) {
                    decoder.set_extensions(extensions);
                }
            }
        }

        fn opus_multistream_decoder_destroy(_st: Self::MSDecoder) {}
    }
}
pub(crate) use rust_backend::RustLibopusBackend;

#[allow(unsafe_code, reason = "calls the C reference library")]
mod libopus {
    use std::marker::PhantomData;

    use libopus_sys::{
        OPUS_BAD_ARG, OPUS_GET_FINAL_RANGE_REQUEST, OPUS_GET_LAST_PACKET_DURATION_REQUEST,
        OPUS_GET_LOOKAHEAD_REQUEST, OPUS_SET_BANDWIDTH_REQUEST, OPUS_SET_BITRATE_REQUEST,
        OPUS_SET_COMPLEXITY_REQUEST, OPUS_SET_DNN_BLOB_REQUEST, OPUS_SET_DRED_DURATION_REQUEST,
        OPUS_SET_DTX_REQUEST, OPUS_SET_EXPERT_FRAME_DURATION_REQUEST,
        OPUS_SET_FORCE_CHANNELS_REQUEST, OPUS_SET_FORCE_MODE_REQUEST, OPUS_SET_INBAND_FEC_REQUEST,
        OPUS_SET_LSB_DEPTH_REQUEST, OPUS_SET_OSCE_BWE_REQUEST, OPUS_SET_PACKET_LOSS_PERC_REQUEST,
        OPUS_SET_VBR_CONSTRAINT_REQUEST, OPUS_SET_VBR_REQUEST, OpusDecoder, OpusEncoder,
        OpusMSDecoder, OpusMSEncoder, opus_packet_get_nb_frames, opus_packet_get_samples_per_frame,
        opus_packet_has_lbrr,
    };
    #[cfg(feature = "dred")]
    use libopus_sys::{
        OPUS_UNIMPLEMENTED, OpusDRED, OpusDREDDecoder, opus_decoder_dred_decode24, opus_dred_alloc,
        opus_dred_decoder_create, opus_dred_decoder_ctl, opus_dred_decoder_destroy, opus_dred_free,
        opus_dred_parse,
    };
    use opurs::Float;
    #[cfg(all(
        any(feature = "deep-plc", feature = "osce"),
        not(feature = "builtin-weights")
    ))]
    use opurs::internals::{parse_weights, write_weights};

    use crate::parity::Reference;

    const OPUS_SET_QEXT_REQUEST: i32 = 4056;
    const OPUS_SET_IGNORE_EXTENSIONS_REQUEST: i32 = 4058;

    /// The build of C with an arithmetic.
    pub(crate) struct UpstreamLibopusBackend<A = Float>(PhantomData<A>);

    /// Copies `data` for C, which reads a blob in place for as long as a codec uses it.
    ///
    /// Returns `None` for a blob that C would read out of bounds: C does not notice that a blob
    /// fails to parse, and it trusts the counts and positions of a sparse index.
    #[cfg(all(
        any(feature = "deep-plc", feature = "osce"),
        not(feature = "builtin-weights")
    ))]
    pub(super) fn leak_weights(data: &[u8]) -> Option<&'static [u64]> {
        let arrays = parse_weights(data)?;
        for array in arrays.iter().filter(|a| a.name.ends_with("_weights_idx")) {
            let words = array.data.as_chunks().0.iter().copied();
            let mut entries = words.map(|word| u32::try_from(i32::from_ne_bytes(word)).ok());
            while let Some(count) = entries.next() {
                for _ in 0..count? {
                    entries.next()??;
                }
            }
        }
        // Every record starts at a multiple of 64 bytes here, so `u64` aligns all arrays.
        let blob = write_weights(&arrays);
        let words: Vec<u64> = blob
            .as_chunks()
            .0
            .iter()
            .copied()
            .map(u64::from_ne_bytes)
            .collect();
        Some(words.leak())
    }

    /// Passes `data` to C through `set`, a call of `OPUS_SET_DNN_BLOB_REQUEST`.
    ///
    /// `set` gets a blob that C can read and keep, unless C rejects the request without reading it.
    fn set_weights(data: &[u8], set: impl FnOnce(*const u8, i32) -> i32) -> Result<(), i32> {
        #[cfg(all(
            any(feature = "deep-plc", feature = "osce"),
            not(feature = "builtin-weights")
        ))]
        let data = leak_weights(data).ok_or(OPUS_BAD_ARG)?;
        let ret = set(data.as_ptr().cast(), size_of_val(data) as i32);
        if ret < 0 { Err(ret) } else { Ok(()) }
    }

    impl<A: Reference> super::OpusBackendTrait for UpstreamLibopusBackend<A> {
        type Encoder = *mut OpusEncoder;
        type Decoder = *mut OpusDecoder;
        type MSEncoder = *mut OpusMSEncoder;
        type MSDecoder = *mut OpusMSDecoder;
        #[cfg(feature = "dred")]
        type DredDecoder = *mut OpusDREDDecoder;
        #[cfg(feature = "dred")]
        type DredState = *mut OpusDRED;

        fn opus_encoder_create(
            fs: i32,
            channels: i32,
            application: i32,
        ) -> Result<*mut OpusEncoder, i32> {
            let mut error = 0;
            // SAFETY: C validates every argument, and it writes its status into the live local
            // `error`.
            let res =
                unsafe { (A::C.opus_encoder_create)(fs, channels, application, &raw mut error) };
            if res.is_null() { Err(error) } else { Ok(res) }
        }

        fn enc_set_bitrate(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_BITRATE_REQUEST, val) };
        }
        fn enc_set_bandwidth(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_BANDWIDTH_REQUEST, val) };
        }
        fn enc_set_vbr(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_VBR_REQUEST, val) };
        }
        fn enc_set_vbr_constraint(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_VBR_CONSTRAINT_REQUEST, val) };
        }
        fn enc_set_complexity(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_COMPLEXITY_REQUEST, val) };
        }
        fn enc_set_force_channels(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_FORCE_CHANNELS_REQUEST, val) };
        }
        fn enc_set_dtx(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_DTX_REQUEST, val) };
        }
        fn enc_set_lsb_depth(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_LSB_DEPTH_REQUEST, val) };
        }
        fn enc_set_expert_frame_duration(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_EXPERT_FRAME_DURATION_REQUEST, val) };
        }
        fn enc_set_qext(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_QEXT_REQUEST, val) };
        }
        fn enc_set_inband_fec(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and the request takes one `opus_int32` argument.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_INBAND_FEC_REQUEST, val) };
        }
        fn enc_set_packet_loss_perc(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and the request takes one `opus_int32` argument.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_PACKET_LOSS_PERC_REQUEST, val) };
        }
        fn enc_set_force_mode(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and the request takes one `opus_int32` argument.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_FORCE_MODE_REQUEST, val) };
        }
        fn enc_get_lookahead(st: &mut *mut OpusEncoder) -> i32 {
            let mut val: i32 = 0;
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request writes exactly one `opus_int32` into the live local `val`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_GET_LOOKAHEAD_REQUEST, &raw mut val) };
            val
        }
        fn enc_get_final_range(st: &mut *mut OpusEncoder) -> u32 {
            let mut val: u32 = 0;
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request writes exactly one `opus_uint32` into the live local `val`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_GET_FINAL_RANGE_REQUEST, &raw mut val) };
            val
        }

        fn opus_encode(
            st: &mut *mut OpusEncoder,
            pcm: &[i16],
            frame_size: i32,
            data: &mut [u8],
        ) -> i32 {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value. Every caller passes `pcm` with the `frame_size` samples per channel C reads,
            // and `data` is writable for its whole length.
            unsafe {
                (A::C.opus_encode)(
                    *st,
                    pcm.as_ptr(),
                    frame_size,
                    data.as_mut_ptr(),
                    data.len() as i32,
                )
            }
        }

        fn opus_encode24(
            st: &mut *mut OpusEncoder,
            pcm: &[i32],
            frame_size: i32,
            data: &mut [u8],
        ) -> i32 {
            let Ok(max_data_bytes) = i32::try_from(data.len()) else {
                return OPUS_BAD_ARG;
            };
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value. Every caller passes `pcm` with at least `frame_size` samples per channel of
            // the encoder, which is all C reads, and `data` is writable for `max_data_bytes` bytes.
            unsafe {
                (A::C.opus_encode24)(
                    *st,
                    pcm.as_ptr(),
                    frame_size,
                    data.as_mut_ptr(),
                    max_data_bytes,
                )
            }
        }

        fn packet_samples(data: &[u8], fs: i32) -> i32 {
            let Ok(len) = i32::try_from(data.len()) else {
                return OPUS_BAD_ARG;
            };
            if len == 0 {
                return OPUS_BAD_ARG;
            }
            // SAFETY: `data` is readable for `len` bytes, and `len` is at least one, the TOC byte
            // `opus_packet_get_samples_per_frame` reads.
            unsafe {
                opus_packet_get_samples_per_frame(data.as_ptr(), fs)
                    * opus_packet_get_nb_frames(data.as_ptr(), len)
            }
        }

        fn enc_set_dred_duration(st: &mut *mut OpusEncoder, val: i32) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_DRED_DURATION_REQUEST, val) };
        }

        fn enc_set_dnn_blob(st: &mut *mut OpusEncoder, data: &[u8]) -> Result<(), i32> {
            set_weights(data, |blob, len| {
                // SAFETY: `st` came from `opus_encoder_create` of `A::C` and is destroyed only by
                // value, and `set_weights` passes a blob that C can read and keep.
                unsafe { (A::C.opus_encoder_ctl)(*st, OPUS_SET_DNN_BLOB_REQUEST, blob, len) }
            })
        }

        fn opus_encoder_destroy(st: *mut OpusEncoder) {
            // SAFETY: `st` came from `opus_encoder_create` of `A::C`, and taking it by value ends
            // its use.
            unsafe { (A::C.opus_encoder_destroy)(st) }
        }

        fn opus_decoder_create(fs: i32, channels: i32) -> Result<*mut OpusDecoder, i32> {
            let mut error = 0;
            // SAFETY: C validates every argument, and it writes its status into the live local
            // `error`.
            let res = unsafe { (A::C.opus_decoder_create)(fs, channels, &raw mut error) };
            if res.is_null() { Err(error) } else { Ok(res) }
        }

        fn opus_decode24(
            st: &mut *mut OpusDecoder,
            data: &[u8],
            pcm: &mut [i32],
            frame_size: i32,
            decode_fec: i32,
        ) -> i32 {
            // SAFETY: `st` came from `opus_decoder_create` of `A::C` and is destroyed only by
            // value. C reads at most the `data.len()` bytes of `data`, and every caller passes
            // `pcm` with room for `frame_size` samples per channel.
            unsafe {
                (A::C.opus_decode24)(
                    *st,
                    data.as_ptr(),
                    data.len() as i32,
                    pcm.as_mut_ptr(),
                    frame_size,
                    decode_fec,
                )
            }
        }

        fn packet_has_lbrr(data: &[u8]) -> i32 {
            // SAFETY: `data` is readable for its whole length, and every caller passes a packet
            // with at least the TOC byte, which C reads before it checks the length.
            unsafe { opus_packet_has_lbrr(data.as_ptr(), data.len() as i32) }
        }

        fn dec_get_final_range(st: &mut *mut OpusDecoder) -> u32 {
            let mut val: u32 = 0;
            // SAFETY: `st` came from `opus_decoder_create` of `A::C` and is destroyed only by
            // value, and this request writes exactly one `opus_uint32` into the live local `val`.
            unsafe { (A::C.opus_decoder_ctl)(*st, OPUS_GET_FINAL_RANGE_REQUEST, &raw mut val) };
            val
        }

        fn dec_get_last_packet_duration(st: &mut *mut OpusDecoder) -> i32 {
            let mut val: i32 = 0;
            // SAFETY: `st` came from `opus_decoder_create` of `A::C` and is destroyed only by
            // value, and this request writes exactly one `opus_int32` into the live local `val`.
            unsafe {
                (A::C.opus_decoder_ctl)(*st, OPUS_GET_LAST_PACKET_DURATION_REQUEST, &raw mut val)
            };
            val
        }

        fn dec_set_complexity(st: &mut *mut OpusDecoder, val: i32) {
            // SAFETY: `st` came from `opus_decoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_decoder_ctl)(*st, OPUS_SET_COMPLEXITY_REQUEST, val) };
        }

        fn dec_set_ignore_extensions(st: &mut *mut OpusDecoder, val: i32) {
            // SAFETY: `st` came from `opus_decoder_create` of `A::C` and is destroyed only by
            // value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_decoder_ctl)(*st, OPUS_SET_IGNORE_EXTENSIONS_REQUEST, val) };
        }

        fn dec_set_osce_bwe(st: &mut *mut OpusDecoder, val: i32) {
            // SAFETY: `st` came from `opus_decoder_create` of `A::C` and is destroyed only by
            // value, and the request takes one `opus_int32` argument.
            unsafe { (A::C.opus_decoder_ctl)(*st, OPUS_SET_OSCE_BWE_REQUEST, val) };
        }

        fn dec_set_dnn_blob(st: &mut *mut OpusDecoder, data: &[u8]) -> Result<(), i32> {
            set_weights(data, |blob, len| {
                // SAFETY: `st` came from `opus_decoder_create` of `A::C` and is destroyed only by
                // value, and `set_weights` passes a blob that C can read and keep.
                unsafe { (A::C.opus_decoder_ctl)(*st, OPUS_SET_DNN_BLOB_REQUEST, blob, len) }
            })
        }

        fn opus_decoder_destroy(st: *mut OpusDecoder) {
            // SAFETY: `st` came from `opus_decoder_create` of `A::C`, and taking it by value ends
            // its use.
            unsafe { (A::C.opus_decoder_destroy)(st) }
        }

        #[cfg(feature = "dred")]
        fn dred_decoder_create() -> Result<Self::DredDecoder, i32> {
            let mut error = 0;
            // SAFETY: C writes its status into the live local `error`.
            let dec = unsafe { opus_dred_decoder_create(&raw mut error) };
            if dec.is_null() { Err(error) } else { Ok(dec) }
        }

        #[cfg(feature = "dred")]
        fn dred_decoder_destroy(st: Self::DredDecoder) {
            // SAFETY: `st` came from `opus_dred_decoder_create`, and taking it by value ends its
            // use.
            unsafe { opus_dred_decoder_destroy(st) }
        }

        #[cfg(feature = "dred")]
        fn dred_alloc() -> Result<Self::DredState, i32> {
            let mut error = 0;
            // SAFETY: C writes its status into the live local `error`.
            let dred = unsafe { opus_dred_alloc(&raw mut error) };
            if dred.is_null() { Err(error) } else { Ok(dred) }
        }

        #[cfg(feature = "dred")]
        fn dred_free(st: Self::DredState) {
            // SAFETY: `st` came from `opus_dred_alloc`, and taking it by value ends its use.
            unsafe { opus_dred_free(st) }
        }

        #[cfg(feature = "dred")]
        fn dred_set_dnn_blob(st: &mut Self::DredDecoder, data: &[u8]) -> Result<(), i32> {
            set_weights(data, |blob, len| {
                // SAFETY: `st` came from `opus_dred_decoder_create` and is destroyed only by value,
                // and `set_weights` passes a blob that C can read and keep.
                unsafe { opus_dred_decoder_ctl(*st, OPUS_SET_DNN_BLOB_REQUEST, blob, len) }
            })
        }

        #[cfg(feature = "dred")]
        fn dred_parse(
            dred_dec: &mut Self::DredDecoder,
            dred: &mut Self::DredState,
            data: &[u8],
            max_dred_samples: i32,
            sampling_rate: i32,
            dred_end: &mut i32,
        ) -> i32 {
            // SAFETY: `dred_dec` and `dred` came from `opus_dred_decoder_create` and
            // `opus_dred_alloc` and are destroyed only by value. `data` is readable for its whole
            // length, and `dred_end` is a live reference C writes once.
            unsafe {
                opus_dred_parse(
                    *dred_dec,
                    *dred,
                    data.as_ptr(),
                    data.len() as i32,
                    max_dred_samples,
                    sampling_rate,
                    dred_end,
                    0,
                )
            }
        }

        #[cfg(feature = "dred")]
        fn dec_dred_decode24(
            dec: &mut Self::Decoder,
            dred: &Self::DredState,
            dred_offset: i32,
            pcm: &mut [i32],
            frame_size: i32,
        ) -> i32 {
            if !A::HAS_NEURAL {
                return OPUS_UNIMPLEMENTED;
            }
            // SAFETY: `dec` came from `opus_decoder_create` of `A::C`, which is the float library
            // because it has DRED, and `dred` from `opus_dred_alloc`. Both are destroyed only by
            // value, and every caller passes `pcm` with room for `frame_size` samples per channel.
            unsafe {
                opus_decoder_dred_decode24(*dec, *dred, dred_offset, pcm.as_mut_ptr(), frame_size)
            }
        }

        fn opus_multistream_encoder_create(
            fs: i32,
            channels: i32,
            streams: i32,
            coupled_streams: i32,
            mapping: &[u8],
            application: i32,
        ) -> Result<Self::MSEncoder, i32> {
            let mut error = 0;
            // SAFETY: C validates the counts before it reads `mapping`, every caller passes one
            // entry per channel, and C writes its status into the live local `error`.
            let res = unsafe {
                (A::C.opus_multistream_encoder_create)(
                    fs,
                    channels,
                    streams,
                    coupled_streams,
                    mapping.as_ptr(),
                    application,
                    &raw mut error,
                )
            };
            if res.is_null() { Err(error) } else { Ok(res) }
        }

        fn ms_enc_set_bitrate(st: &mut Self::MSEncoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_multistream_encoder_ctl)(*st, OPUS_SET_BITRATE_REQUEST, val) };
        }

        fn ms_enc_set_bandwidth(st: &mut Self::MSEncoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_multistream_encoder_ctl)(*st, OPUS_SET_BANDWIDTH_REQUEST, val) };
        }

        fn ms_enc_set_vbr(st: &mut Self::MSEncoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_multistream_encoder_ctl)(*st, OPUS_SET_VBR_REQUEST, val) };
        }

        fn ms_enc_set_vbr_constraint(st: &mut Self::MSEncoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe {
                (A::C.opus_multistream_encoder_ctl)(*st, OPUS_SET_VBR_CONSTRAINT_REQUEST, val)
            };
        }

        fn ms_enc_set_complexity(st: &mut Self::MSEncoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_multistream_encoder_ctl)(*st, OPUS_SET_COMPLEXITY_REQUEST, val) };
        }

        fn ms_enc_set_inband_fec(st: &mut Self::MSEncoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_multistream_encoder_ctl)(*st, OPUS_SET_INBAND_FEC_REQUEST, val) };
        }

        fn ms_enc_set_packet_loss_perc(st: &mut Self::MSEncoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe {
                (A::C.opus_multistream_encoder_ctl)(*st, OPUS_SET_PACKET_LOSS_PERC_REQUEST, val)
            };
        }

        fn ms_enc_set_force_channels(st: &mut Self::MSEncoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe {
                (A::C.opus_multistream_encoder_ctl)(*st, OPUS_SET_FORCE_CHANNELS_REQUEST, val)
            };
        }

        fn ms_enc_set_dtx(st: &mut Self::MSEncoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_multistream_encoder_ctl)(*st, OPUS_SET_DTX_REQUEST, val) };
        }

        fn ms_enc_set_qext(st: &mut Self::MSEncoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_multistream_encoder_ctl)(*st, OPUS_SET_QEXT_REQUEST, val) };
        }

        fn ms_enc_get_lookahead(st: &mut Self::MSEncoder) -> i32 {
            let mut val: i32 = 0;
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request writes exactly one `opus_int32` into the live local
            // `val`.
            unsafe {
                (A::C.opus_multistream_encoder_ctl)(*st, OPUS_GET_LOOKAHEAD_REQUEST, &raw mut val)
            };
            val
        }

        fn ms_enc_get_final_range(st: &mut Self::MSEncoder) -> u32 {
            let mut val: u32 = 0;
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value, and this request writes exactly one `opus_uint32` into the live local
            // `val`.
            unsafe {
                (A::C.opus_multistream_encoder_ctl)(*st, OPUS_GET_FINAL_RANGE_REQUEST, &raw mut val)
            };
            val
        }

        fn opus_multistream_encode(
            st: &mut Self::MSEncoder,
            pcm: &[i16],
            frame_size: i32,
            data: &mut [u8],
        ) -> i32 {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C` and is destroyed
            // only by value. Every caller passes `pcm` with the `frame_size` samples per channel C
            // reads, and `data` is writable for its whole length.
            unsafe {
                (A::C.opus_multistream_encode)(
                    *st,
                    pcm.as_ptr(),
                    frame_size,
                    data.as_mut_ptr(),
                    data.len() as i32,
                )
            }
        }

        fn opus_multistream_encoder_destroy(st: Self::MSEncoder) {
            // SAFETY: `st` came from `opus_multistream_encoder_create` of `A::C`, and taking it by
            // value ends its use.
            unsafe { (A::C.opus_multistream_encoder_destroy)(st) }
        }

        fn opus_multistream_decoder_create(
            fs: i32,
            channels: i32,
            streams: i32,
            coupled_streams: i32,
            mapping: &[u8],
        ) -> Result<Self::MSDecoder, i32> {
            let mut error = 0;
            // SAFETY: C validates the counts before it reads `mapping`, every caller passes one
            // entry per channel, and C writes its status into the live local `error`.
            let res = unsafe {
                (A::C.opus_multistream_decoder_create)(
                    fs,
                    channels,
                    streams,
                    coupled_streams,
                    mapping.as_ptr(),
                    &raw mut error,
                )
            };
            if res.is_null() { Err(error) } else { Ok(res) }
        }

        fn opus_multistream_decode(
            st: &mut Self::MSDecoder,
            data: &[u8],
            pcm: &mut [i16],
            frame_size: i32,
            decode_fec: i32,
        ) -> i32 {
            // SAFETY: `st` came from `opus_multistream_decoder_create` of `A::C` and is destroyed
            // only by value. C reads at most the `data.len()` bytes of `data`, and every caller
            // passes `pcm` with room for `frame_size` samples per channel.
            unsafe {
                (A::C.opus_multistream_decode)(
                    *st,
                    data.as_ptr(),
                    data.len() as i32,
                    pcm.as_mut_ptr(),
                    frame_size,
                    decode_fec,
                )
            }
        }

        fn ms_dec_set_complexity(st: &mut Self::MSDecoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_decoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe { (A::C.opus_multistream_decoder_ctl)(*st, OPUS_SET_COMPLEXITY_REQUEST, val) };
        }

        fn ms_dec_set_ignore_extensions(st: &mut Self::MSDecoder, val: i32) {
            // SAFETY: `st` came from `opus_multistream_decoder_create` of `A::C` and is destroyed
            // only by value, and this request reads exactly one `opus_int32`.
            unsafe {
                (A::C.opus_multistream_decoder_ctl)(*st, OPUS_SET_IGNORE_EXTENSIONS_REQUEST, val)
            };
        }

        fn opus_multistream_decoder_destroy(st: Self::MSDecoder) {
            // SAFETY: `st` came from `opus_multistream_decoder_create` of `A::C`, and taking it by
            // value ends its use.
            unsafe { (A::C.opus_multistream_decoder_destroy)(st) }
        }
    }
}
pub(crate) use libopus::UpstreamLibopusBackend;

/// The codec implementation a demo runs.
#[derive(Debug, Copy, Clone, Default, ValueEnum)]
pub enum OpusBackend {
    /// opurs
    #[default]
    Rust,
    /// The C reference
    #[value(name = "c")]
    Upstream,
}

#[cfg(all(
    test,
    any(feature = "deep-plc", feature = "osce"),
    not(feature = "builtin-weights")
))]
mod tests {
    use libopus_sys::OPUS_BAD_ARG;
    use opurs::internals::{WEIGHT_TYPE_INT, WeightArray, write_weights};

    use super::{OpusBackendTrait, UpstreamLibopusBackend};

    type Backend = UpstreamLibopusBackend;

    /// C dereferences a null pointer if a blob does not parse, and a sparse index with a negative
    /// or an excessive entry makes it read out of bounds.
    #[test]
    fn a_malformed_blob_never_reaches_c() {
        let mut dec = Backend::opus_decoder_create(48000, 1).unwrap();
        let result = Backend::dec_set_dnn_blob(&mut dec, &[0; 3]);
        Backend::opus_decoder_destroy(dec);
        assert_eq!(result, Err(OPUS_BAD_ARG));
        for index in [[1, -4], [-1, 0], [2, 0]] {
            let data = index
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>();
            let blob = write_weights(&[WeightArray {
                name: "plc_gru1_input_weights_idx".to_owned(),
                type_id: WEIGHT_TYPE_INT,
                size: data.len(),
                data,
            }]);
            assert_eq!(super::libopus::leak_weights(&blob), None, "{index:?}");
        }
    }
}
