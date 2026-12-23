//! The SILK decoder.
//!
//! Upstream C: `silk/dec_API.c`

#[cfg(feature = "osce")]
use crate::dnn::osce::OsceModel;
#[cfg(feature = "deep-plc")]
use crate::dnn::plc::PlcState;
use crate::{
    arch::Arch,
    celt::range_coder::{RangeCoder, ec_dec_bit_logp, ec_dec_icdf},
    silk::{
        constants::{
            CODE_CONDITIONALLY, CODE_INDEPENDENTLY, CODE_INDEPENDENTLY_NO_LTP_SCALING,
            MAX_API_FS_KHZ, MAX_FRAME_LENGTH, MAX_FRAME_LENGTH_MS, SHELL_CODEC_FRAME_LENGTH,
            TYPE_NO_VOICE_ACTIVITY, TYPE_VOICED,
        },
        decoder_state::DecoderState,
        errors::{DEC_INVALID_FRAME_SIZE, DEC_INVALID_SAMPLING_FREQUENCY, NO_ERROR},
        indices::LBRR_FLAGS_ICDF_PTR,
        pulses::decode_pulses,
        stereo::{StereoDecoderState, decode_mid_only, decode_pred},
    },
};

pub(crate) const FLAG_DECODE_NORMAL: i32 = 0;
pub(crate) const FLAG_DECODE_LBRR: i32 = 2;
const FLAG_PACKET_LOST: i32 = 1;

/// Upstream C: silk/control.h:silk_DecControlStruct
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub(crate) struct DecoderControl {
    pub n_channels_api: usize,
    pub n_channels_internal: i32,
    pub api_sample_rate: i32,
    pub internal_sample_rate: i32,
    pub payload_size_ms: i32,
    pub prev_pitch_lag: i32,
    /// Whether Deep PLC is enabled (complexity >= 5)
    pub enable_deep_plc: bool,
    /// OSCE enhancement method (0=none, 1=LACE, 2=NoLACE)
    #[cfg(feature = "osce")]
    pub osce_method: i32,
    /// Whether OSCE bandwidth extension is enabled
    #[cfg(feature = "osce")]
    pub enable_osce_bwe: bool,
    /// Current extended mode (from packet extensions)
    #[cfg(feature = "osce")]
    pub osce_extended_mode: i32,
    /// Previous extended mode
    #[cfg(feature = "osce")]
    pub prev_osce_extended_mode: i32,
}

/// Upstream C: silk/dec_API.c:silk_decoder
#[derive(Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct Decoder {
    pub channel_state: [DecoderState; 2],
    pub stereo: StereoDecoderState,
    pub n_channels_api: i32,
    pub n_channels_internal: i32,
    pub prev_decode_only_middle: bool,
    #[cfg(feature = "osce")]
    pub osce_model: OsceModel,
    /// Scratch for the enhancement of both channels, allocated when enhancement first runs.
    #[cfg(feature = "osce")]
    #[debug(skip)]
    pub osce_scratch: Vec<f32>,
    /// Scratch for the bandwidth extension of both channels, allocated when it is first enabled.
    #[cfg(feature = "osce")]
    #[debug(skip)]
    pub osce_bwe_scratch: Vec<f32>,
}

impl Decoder {
    /// Upstream C: silk/dec_API.c:silk_InitDecoder
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            channel_state: [DecoderState::new(), DecoderState::new()],
            stereo: StereoDecoderState::default(),
            n_channels_api: 0,
            n_channels_internal: 0,
            prev_decode_only_middle: false,
            #[cfg(feature = "osce")]
            osce_model: OsceModel::default(),
            #[cfg(feature = "osce")]
            osce_scratch: Vec::new(),
            #[cfg(feature = "osce")]
            osce_bwe_scratch: Vec::new(),
        }
    }

    /// Reset decoder state without full reinitialization.
    ///
    /// Upstream C: silk/dec_API.c:silk_ResetDecoder
    pub(crate) fn reset(&mut self) {
        for ch in self.channel_state.iter_mut() {
            ch.reset();
        }
        self.stereo = StereoDecoderState::default();
        self.prev_decode_only_middle = false;
    }

    /// Upstream C: silk/dec_API.c:silk_Decode
    pub(crate) fn decode(
        &mut self,
        dec_control: &mut DecoderControl,
        lost_flag: i32,
        new_packet_flag: i32,
        ps_range_dec: &mut RangeCoder<'_>,
        samples_out: &mut [f32],
        n_samples_out: &mut i32,
        #[cfg(feature = "deep-plc")] mut lpcnet: Option<&mut PlcState>,
        arch: Arch,
    ) -> i32 {
        let mut _i: i32;
        let mut n: i32;
        let mut decode_only_middle: bool = false;
        let mut ret: i32 = NO_ERROR;
        let mut n_samples_out_dec: i32 = 0;
        let mut lbrr_symbol: i32;
        let mut ms_pred_q13: [i32; 2] = [0, 0];
        let ps_dec = self;
        // Enhancement and bandwidth extension get their scratch the first time they are enabled.
        #[cfg(feature = "osce")]
        {
            use crate::dnn::osce::{OSCE_BWE_SCRATCH_SIZE, OSCE_METHOD_NONE, OSCE_SCRATCH_SIZE};
            if dec_control.osce_method != OSCE_METHOD_NONE && ps_dec.osce_scratch.is_empty() {
                ps_dec.osce_scratch = vec![0.0; OSCE_SCRATCH_SIZE];
            }
            if dec_control.enable_osce_bwe && ps_dec.osce_bwe_scratch.is_empty() {
                ps_dec.osce_bwe_scratch = vec![0.0; OSCE_BWE_SCRATCH_SIZE];
            }
        }
        let channel_state = &mut ps_dec.channel_state;

        debug_assert!(dec_control.n_channels_internal == 1 || dec_control.n_channels_internal == 2);
        if new_packet_flag != 0 {
            n = 0;
            while n < dec_control.n_channels_internal {
                channel_state[n as usize].n_frames_decoded = 0;
                n += 1;
            }
        }
        if dec_control.n_channels_internal > ps_dec.n_channels_internal {
            channel_state[1].reset_all();
        }
        let stereo_to_mono: i32 = i32::from(
            dec_control.n_channels_internal == 1
                && ps_dec.n_channels_internal == 2
                && dec_control.internal_sample_rate == 1000 * (channel_state[0]).fs_khz,
        );
        if (channel_state[0]).n_frames_decoded == 0 {
            n = 0;
            while n < dec_control.n_channels_internal {
                if dec_control.payload_size_ms == 0 || dec_control.payload_size_ms == 10 {
                    channel_state[n as usize].n_frames_per_packet = 1;
                    channel_state[n as usize].nb_subfr = 2;
                } else if dec_control.payload_size_ms == 20 {
                    channel_state[n as usize].n_frames_per_packet = 1;
                    channel_state[n as usize].nb_subfr = 4;
                } else if dec_control.payload_size_ms == 40 {
                    channel_state[n as usize].n_frames_per_packet = 2;
                    channel_state[n as usize].nb_subfr = 4;
                } else if dec_control.payload_size_ms == 60 {
                    channel_state[n as usize].n_frames_per_packet = 3;
                    channel_state[n as usize].nb_subfr = 4;
                } else {
                    return DEC_INVALID_FRAME_SIZE;
                }
                let fs_khz_dec: i32 = (dec_control.internal_sample_rate >> 10) + 1;
                if fs_khz_dec != 8 && fs_khz_dec != 12 && fs_khz_dec != 16 {
                    return DEC_INVALID_SAMPLING_FREQUENCY;
                }
                ret += channel_state[n as usize].set_fs(fs_khz_dec, dec_control.api_sample_rate);
                n += 1;
            }
        }
        if dec_control.n_channels_api == 2
            && dec_control.n_channels_internal == 2
            && (ps_dec.n_channels_api == 1 || ps_dec.n_channels_internal == 1)
        {
            ps_dec.stereo.pred_prev_q13.fill(0);
            ps_dec.stereo.s_side.fill(0);
            channel_state[1].resampler_state = channel_state[0].resampler_state;
        }
        ps_dec.n_channels_api = dec_control.n_channels_api as i32;
        ps_dec.n_channels_internal = dec_control.n_channels_internal;
        if dec_control.api_sample_rate > MAX_API_FS_KHZ * 1000 || dec_control.api_sample_rate < 8000
        {
            ret = DEC_INVALID_SAMPLING_FREQUENCY;
            return ret;
        }
        if lost_flag != FLAG_PACKET_LOST && (channel_state[0]).n_frames_decoded == 0 {
            n = 0;
            while n < dec_control.n_channels_internal {
                _i = 0;
                while _i < channel_state[n as usize].n_frames_per_packet {
                    channel_state[n as usize].vad_flags[_i as usize] =
                        ec_dec_bit_logp(ps_range_dec, 1);
                    _i += 1;
                }
                channel_state[n as usize].lbrr_flag = ec_dec_bit_logp(ps_range_dec, 1);
                n += 1;
            }
            n = 0;
            while n < dec_control.n_channels_internal {
                channel_state[n as usize].lbrr_flags.fill(0);
                if channel_state[n as usize].lbrr_flag != 0 {
                    if channel_state[n as usize].n_frames_per_packet == 1 {
                        channel_state[n as usize].lbrr_flags[0] = 1;
                    } else {
                        lbrr_symbol = ec_dec_icdf(
                            ps_range_dec,
                            LBRR_FLAGS_ICDF_PTR
                                [(channel_state[n as usize].n_frames_per_packet - 2) as usize],
                            8,
                        ) + 1;
                        _i = 0;
                        while _i < channel_state[n as usize].n_frames_per_packet {
                            channel_state[n as usize].lbrr_flags[_i as usize] =
                                lbrr_symbol >> _i & 1;
                            _i += 1;
                        }
                    }
                }
                n += 1;
            }
            if lost_flag == FLAG_DECODE_NORMAL {
                _i = 0;
                while _i < channel_state[0].n_frames_per_packet {
                    n = 0;
                    while n < dec_control.n_channels_internal {
                        if channel_state[n as usize].lbrr_flags[_i as usize] != 0 {
                            let mut pulses: [i16; 320] = [0; 320];
                            if dec_control.n_channels_internal == 2 && n == 0 {
                                decode_pred(ps_range_dec, &mut ms_pred_q13);
                                if channel_state[1].lbrr_flags[_i as usize] == 0 {
                                    decode_mid_only(ps_range_dec, &mut decode_only_middle);
                                }
                            }
                            let cond_coding: i32 = if _i > 0
                                && channel_state[n as usize].lbrr_flags[(_i - 1) as usize] != 0
                            {
                                CODE_CONDITIONALLY
                            } else {
                                CODE_INDEPENDENTLY
                            };
                            channel_state[n as usize].decode_indices(
                                ps_range_dec,
                                _i,
                                1,
                                cond_coding,
                            );

                            let frame_length = channel_state[n as usize].frame_length;
                            let mut shell_frames = frame_length / SHELL_CODEC_FRAME_LENGTH;
                            if shell_frames * SHELL_CODEC_FRAME_LENGTH < frame_length {
                                debug_assert_eq!(frame_length, 12 * 10);
                                shell_frames += 1;
                            }
                            let frame_buffer_length = shell_frames * SHELL_CODEC_FRAME_LENGTH;

                            decode_pulses(
                                ps_range_dec,
                                &mut pulses[..frame_buffer_length],
                                i32::from(channel_state[n as usize].indices.signal_type),
                                i32::from(channel_state[n as usize].indices.quant_offset_type),
                            );
                        }
                        n += 1;
                    }
                    _i += 1;
                }
            }
        }
        if dec_control.n_channels_internal == 2 {
            if lost_flag == FLAG_DECODE_NORMAL
                || lost_flag == FLAG_DECODE_LBRR
                    && channel_state[0].lbrr_flags[channel_state[0].n_frames_decoded as usize] == 1
            {
                decode_pred(ps_range_dec, &mut ms_pred_q13);
                if lost_flag == FLAG_DECODE_NORMAL
                    && channel_state[1].vad_flags[channel_state[0].n_frames_decoded as usize] == 0
                    || lost_flag == FLAG_DECODE_LBRR
                        && channel_state[1].lbrr_flags[channel_state[0].n_frames_decoded as usize]
                            == 0
                {
                    decode_mid_only(ps_range_dec, &mut decode_only_middle);
                } else {
                    decode_only_middle = false;
                }
            } else {
                n = 0;
                while n < 2 {
                    ms_pred_q13[n as usize] = i32::from(ps_dec.stereo.pred_prev_q13[n as usize]);
                    n += 1;
                }
            }
        }
        if dec_control.n_channels_internal == 2
            && !decode_only_middle
            && ps_dec.prev_decode_only_middle
        {
            channel_state[1].out_buf.fill(0);
            channel_state[1].s_lpc_q14_buf.fill(0);
            channel_state[1].lag_prev = 100;
            channel_state[1].last_gain_index = 10;
            channel_state[1].prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
            channel_state[1].first_frame_after_reset = 1;
        }

        // Temporary buffers for decoded samples. Each channel needs frame_length + 2 elements.
        // The first 2 elements are stereo prediction state, decoded samples start at offset 2.
        let frame_len = channel_state[0].frame_length;
        let ch_buf_len = frame_len + 2;
        let _n_channels_int = dec_control.n_channels_internal;

        // Always allocate the temp storage (simplifies logic vs. the c "delay_stack_alloc" trick)
        // Max: 2 channels * (320 frame + 2 stereo state) = 644
        let mut samples_out1_tmp_storage = [0i16; 2 * (MAX_FRAME_LENGTH + 2)];

        // Channel offsets into samples_out1_tmp_storage
        let ch0_off: usize = 0;
        let ch1_off: usize = ch_buf_len;

        let has_side: i32 = if lost_flag == FLAG_DECODE_NORMAL {
            i32::from(!decode_only_middle)
        } else {
            i32::from(
                !ps_dec.prev_decode_only_middle
                    || dec_control.n_channels_internal == 2
                        && lost_flag == FLAG_DECODE_LBRR
                        && channel_state[1].lbrr_flags[channel_state[1].n_frames_decoded as usize]
                            == 1,
            )
        };
        channel_state[0].plc.enable_deep_plc = dec_control.enable_deep_plc;
        n = 0;
        while n < dec_control.n_channels_internal {
            if n == 0 || has_side != 0 {
                let frame_index: i32 = channel_state[0].n_frames_decoded - n;
                let cond_coding_0: i32 = if frame_index <= 0 {
                    CODE_INDEPENDENTLY
                } else if lost_flag == FLAG_DECODE_LBRR {
                    if channel_state[n as usize].lbrr_flags[(frame_index - 1) as usize] != 0 {
                        CODE_CONDITIONALLY
                    } else {
                        CODE_INDEPENDENTLY
                    }
                } else if n > 0 && ps_dec.prev_decode_only_middle {
                    CODE_INDEPENDENTLY_NO_LTP_SCALING
                } else {
                    CODE_CONDITIONALLY
                };
                let ch_off = if n == 0 { ch0_off } else { ch1_off };
                let out_slice = &mut samples_out1_tmp_storage[ch_off + 2..ch_off + 2 + frame_len];

                // Reset OSCE state if method changed
                #[cfg(feature = "osce")]
                {
                    if channel_state[n as usize].osce.method != dec_control.osce_method {
                        channel_state[n as usize]
                            .osce
                            .reset(dec_control.osce_method);
                    }
                }

                // Only pass lpcnet for channel 0 (mid channel)
                #[cfg(feature = "deep-plc")]
                let lpcnet_ch = if n == 0 { lpcnet.as_deref_mut() } else { None };

                n_samples_out_dec = channel_state[n as usize].decode_frame(
                    ps_range_dec,
                    out_slice,
                    lost_flag,
                    cond_coding_0,
                    #[cfg(feature = "deep-plc")]
                    lpcnet_ch,
                    #[cfg(feature = "osce")]
                    &ps_dec.osce_model,
                    #[cfg(feature = "osce")]
                    &mut ps_dec.osce_scratch,
                    arch,
                );
            } else {
                let ch_off = if n == 0 { ch0_off } else { ch1_off };
                samples_out1_tmp_storage[ch_off + 2..ch_off + 2 + n_samples_out_dec as usize]
                    .fill(0);
            }
            channel_state[n as usize].n_frames_decoded += 1;
            n += 1;
        }

        if dec_control.n_channels_api == 2 && dec_control.n_channels_internal == 2 {
            let (ch0_slice, ch1_slice) = samples_out1_tmp_storage.split_at_mut(ch1_off);
            ps_dec.stereo.convert_to_left_right(
                &mut ch0_slice[ch0_off..ch0_off + n_samples_out_dec as usize + 2],
                &mut ch1_slice[..n_samples_out_dec as usize + 2],
                &ms_pred_q13,
                channel_state[0].fs_khz as usize,
                n_samples_out_dec,
            );
        } else {
            // Copy s_mid[0..2] to beginning of channel 0 buffer
            samples_out1_tmp_storage[ch0_off] = ps_dec.stereo.s_mid[0];
            samples_out1_tmp_storage[ch0_off + 1] = ps_dec.stereo.s_mid[1];
            // Save last 2 samples back to s_mid
            ps_dec.stereo.s_mid[0] = samples_out1_tmp_storage[ch0_off + n_samples_out_dec as usize];
            ps_dec.stereo.s_mid[1] =
                samples_out1_tmp_storage[ch0_off + n_samples_out_dec as usize + 1];
        }

        *n_samples_out = n_samples_out_dec * dec_control.api_sample_rate
            / (i32::from(channel_state[0].fs_khz as i16) * 1000);

        // Upstream sizes this to `*nSamplesOut`, at most a 20 ms frame at the API rate.
        let mut samples_out2_tmp = [0i16; MAX_FRAME_LENGTH_MS * MAX_API_FS_KHZ as usize];

        #[cfg(feature = "osce")]
        let mut resamp_buffer = [0i16; 3 * MAX_FRAME_LENGTH];

        n = 0;
        while n
            < (if (dec_control.n_channels_api as i32) < dec_control.n_channels_internal {
                dec_control.n_channels_api as i32
            } else {
                dec_control.n_channels_internal
            })
        {
            let ch_off = if n == 0 { ch0_off } else { ch1_off };
            let resample_input =
                &samples_out1_tmp_storage[ch_off + 1..ch_off + 1 + n_samples_out_dec as usize];

            // Always resample into temp buffer, then convert int16→float into samples_out
            let resample_out: &mut [i16] = &mut samples_out2_tmp;

            #[cfg(feature = "osce")]
            {
                use crate::dnn::osce::{
                    OSCE_MODE_HYBRID, OSCE_MODE_SILK_BBWE, OSCE_MODE_SILK_ONLY,
                    features::cross_fade_10ms_i16,
                };

                if dec_control.osce_extended_mode == OSCE_MODE_SILK_BBWE {
                    if dec_control.prev_osce_extended_mode != OSCE_MODE_SILK_BBWE {
                        channel_state[n as usize].osce_bwe.reset();
                    }

                    ps_dec.osce_model.extend_bandwidth(
                        &mut channel_state[n as usize].osce_bwe,
                        resample_out,
                        resample_input,
                        n_samples_out_dec as usize,
                        &mut ps_dec.osce_bwe_scratch,
                        arch,
                    );

                    if dec_control.prev_osce_extended_mode == OSCE_MODE_SILK_ONLY
                        || dec_control.prev_osce_extended_mode == OSCE_MODE_HYBRID
                    {
                        // Cross-fade with upsampled signal
                        channel_state[n as usize]
                            .resampler_state
                            .resample(&mut resamp_buffer, resample_input);
                        cross_fade_10ms_i16(resample_out, &resamp_buffer, 480);
                    }
                } else {
                    channel_state[n as usize]
                        .resampler_state
                        .resample(resample_out, resample_input);
                    if dec_control.prev_osce_extended_mode == OSCE_MODE_SILK_BBWE
                        && dec_control.internal_sample_rate == 16000
                    {
                        // Fade out: run BWE into temp buffer and crossfade
                        ps_dec.osce_model.extend_bandwidth(
                            &mut channel_state[n as usize].osce_bwe,
                            &mut resamp_buffer,
                            resample_input,
                            n_samples_out_dec as usize,
                            &mut ps_dec.osce_bwe_scratch,
                            arch,
                        );
                        cross_fade_10ms_i16(resample_out, &resamp_buffer, 480);
                    }
                }
            }

            #[cfg(not(feature = "osce"))]
            {
                channel_state[n as usize]
                    .resampler_state
                    .resample(resample_out, resample_input);
            }

            // Interleave if stereo output, or copy for mono; convert int16→float
            let resampled = &samples_out2_tmp[..*n_samples_out as usize];
            if dec_control.n_channels_api == 2 {
                for (frame, &sample) in samples_out.chunks_exact_mut(2).zip(resampled) {
                    frame[n as usize] = f32::from(sample) * (1.0 / 32768.0);
                }
            } else {
                for (out, &sample) in samples_out.iter_mut().zip(resampled) {
                    *out = f32::from(sample) * (1.0 / 32768.0);
                }
            }
            n += 1;
        }

        #[cfg(feature = "osce")]
        {
            dec_control.prev_osce_extended_mode = dec_control.osce_extended_mode;
        }

        // Create two channel output from mono stream
        if dec_control.n_channels_api == 2 && dec_control.n_channels_internal == 1 {
            if stereo_to_mono != 0 {
                let resample_input = &samples_out1_tmp_storage
                    [ch0_off + 1..ch0_off + 1 + n_samples_out_dec as usize];
                channel_state[1]
                    .resampler_state
                    .resample(&mut samples_out2_tmp, resample_input);
                let resampled = &samples_out2_tmp[..*n_samples_out as usize];
                for (frame, &sample) in samples_out.chunks_exact_mut(2).zip(resampled) {
                    frame[1] = f32::from(sample) * (1.0 / 32768.0);
                }
            } else {
                for frame in samples_out
                    .chunks_exact_mut(2)
                    .take(*n_samples_out as usize)
                {
                    frame[1] = frame[0];
                }
            }
        }

        if channel_state[0].prev_signal_type == TYPE_VOICED {
            let mult_tab: [i32; 3] = [6, 4, 3];
            dec_control.prev_pitch_lag =
                channel_state[0].lag_prev * mult_tab[((channel_state[0].fs_khz - 8) >> 2) as usize];
        } else {
            dec_control.prev_pitch_lag = 0;
        }

        if lost_flag == FLAG_PACKET_LOST {
            _i = 0;
            while _i < ps_dec.n_channels_internal {
                ps_dec.channel_state[_i as usize].last_gain_index = 10;
                _i += 1;
            }
        } else {
            ps_dec.prev_decode_only_middle = decode_only_middle;
        }
        ret
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arch::Arch, celt::range_coder::ec_dec_init};

    fn baseline_control() -> DecoderControl {
        DecoderControl {
            n_channels_api: 1,
            n_channels_internal: 1,
            api_sample_rate: 16_000,
            internal_sample_rate: 16_000,
            payload_size_ms: 20,
            prev_pitch_lag: 0,
            enable_deep_plc: false,
            #[cfg(feature = "osce")]
            osce_method: 0,
            #[cfg(feature = "osce")]
            enable_osce_bwe: false,
            #[cfg(feature = "osce")]
            osce_extended_mode: 0,
            #[cfg(feature = "osce")]
            prev_osce_extended_mode: 0,
        }
    }

    fn decode_once(dec: &mut Decoder, ctrl: &mut DecoderControl, out: &mut [f32]) -> i32 {
        let mut bytes = [0u8; 1];
        let mut range_dec = ec_dec_init(&mut bytes);
        let mut n_samples_out = 0;
        #[cfg(feature = "deep-plc")]
        {
            dec.decode(
                ctrl,
                FLAG_PACKET_LOST,
                1,
                &mut range_dec,
                out,
                &mut n_samples_out,
                None,
                Arch::default(),
            )
        }
        #[cfg(not(feature = "deep-plc"))]
        {
            dec.decode(
                ctrl,
                FLAG_PACKET_LOST,
                1,
                &mut range_dec,
                out,
                &mut n_samples_out,
                Arch::default(),
            )
        }
    }

    #[test]
    fn decode_rejects_invalid_payload_size() {
        let mut dec = Decoder::new();
        let mut ctrl = baseline_control();
        let mut out = [0.0f32; 960];
        ctrl.payload_size_ms = 15;
        let ret = decode_once(&mut dec, &mut ctrl, &mut out);
        assert_eq!(ret, DEC_INVALID_FRAME_SIZE);
    }

    #[test]
    fn decode_rejects_invalid_internal_sampling_frequency() {
        let mut dec = Decoder::new();
        let mut ctrl = baseline_control();
        let mut out = [0.0f32; 960];
        ctrl.internal_sample_rate = 44_100;
        let ret = decode_once(&mut dec, &mut ctrl, &mut out);
        assert_eq!(ret, DEC_INVALID_SAMPLING_FREQUENCY);
    }
}
