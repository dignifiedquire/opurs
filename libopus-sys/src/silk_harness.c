/* Access to the state of a SILK encoder channel for tests of opurs-tools, which call the analysis
   functions of a frame one by one. */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stddef.h>
#include <string.h>

#ifndef FIXED_POINT

#include "opus.h"
#include "celt/entenc.h"
#include "silk/control.h"
#include "silk/tuning_parameters.h"
#include "silk/float/main_FLP.h"

size_t opurs_silk_state_size(void)
{
   return sizeof(silk_encoder_state_FLP);
}

size_t opurs_silk_control_size(void)
{
   return sizeof(silk_encoder_control_FLP);
}

size_t opurs_silk_indices_size(void)
{
   return sizeof(SideInfoIndices);
}

size_t opurs_silk_shape_size(void)
{
   return sizeof(silk_shape_state_FLP);
}

/* Returns the state of a SILK decoder channel without its enhancement, and sets the size. */
const void *opurs_silk_decoder_channel(const OpusDecoder *st, int channel, size_t *size)
{
   /* The struct starts with the offsets of the CELT and of the SILK decoder. */
   int offset = ((const int *)st)[1];
   const silk_decoder_state *state = (const silk_decoder_state *)((const char *)st + offset) + channel;
   size_t start = offsetof(silk_decoder_state, SILK_DECODER_STATE_RESET_START);
   start -= start % sizeof(void *);
   *size = sizeof(*state) - start;
   return (const char *)state + start;
}

/* Configures the channel for the next packet, as silk_Encode does. */
int opurs_silk_configure(silk_encoder_state_FLP *st, int fs_khz, int packet_ms, int bitrate,
      int complexity, int packet_loss, int fec, int cbr)
{
   int ret;
   silk_EncControlStruct control;
   memset(&control, 0, sizeof(control));
   control.nChannelsAPI = 1;
   control.nChannelsInternal = 1;
   control.API_sampleRate = 16000;
   control.maxInternalSampleRate = fs_khz * 1000;
   control.minInternalSampleRate = fs_khz * 1000;
   control.desiredInternalSampleRate = fs_khz * 1000;
   control.payloadSize_ms = packet_ms;
   control.bitRate = bitrate;
   control.packetLossPercentage = packet_loss;
   control.complexity = complexity;
   control.useInBandFEC = fec;
   control.LBRR_coded = fec;
   control.useCBR = cbr;
   st->sCmn.nFramesEncoded = 0;
   ret = silk_control_encoder(st, &control, 0, 0, 0);
   silk_control_SNR(&st->sCmn, bitrate);
   return ret;
}

/* Copies the settings that the analysis functions read, in the order of the test. */
void opurs_silk_read_settings(const silk_encoder_state_FLP *st, int *out)
{
   const silk_encoder_state *s = &st->sCmn;
   const int settings[] = {
      s->fs_kHz, s->nb_subfr, s->frame_length, s->subfr_length, s->ltp_mem_length, s->la_pitch,
      s->la_shape, s->shapeWinLength, s->pitch_LPC_win_length, s->PacketSize_ms, s->nFramesPerPacket,
      s->Complexity, s->nStatesDelayedDecision, s->useInterpolatedNLSFs, s->shapingLPCOrder,
      s->predictLPCOrder, s->pitchEstimationComplexity, s->pitchEstimationLPCOrder,
      s->pitchEstimationThreshold_Q16, s->NLSF_MSVQ_Survivors, s->warping_Q16, s->useCBR,
      s->PacketLoss_perc, s->LBRR_enabled, s->LBRR_GainIncreases, s->SNR_dB_Q7, s->TargetRate_bps,
      s->first_frame_after_reset, s->prevLag, s->prevSignalType, s->sum_log_gain_Q7,
      s->speech_activity_Q8, s->input_tilt_Q15, s->input_quality_bands_Q15[0],
      s->input_quality_bands_Q15[1], s->input_quality_bands_Q15[2], s->input_quality_bands_Q15[3]
   };
   memcpy(out, settings, sizeof(settings));
}

/* Copies the results that the analysis functions leave in the state. */
void opurs_silk_read_results(const silk_encoder_state_FLP *st, SideInfoIndices *indices,
      silk_shape_state_FLP *shape, float *ltp_corr, opus_int32 *sum_log_gain_q7,
      opus_int16 *prev_nlsfq_q15)
{
   *indices = st->sCmn.indices;
   *shape = st->sShape;
   *ltp_corr = st->LTPCorr;
   *sum_log_gain_q7 = st->sCmn.sum_log_gain_Q7;
   memcpy(prev_nlsfq_q15, st->sCmn.prev_NLSFq_Q15, sizeof(st->sCmn.prev_NLSFq_Q15));
}

/* Copies a frame to the input buffer and detects its voice activity. */
void opurs_silk_detect_activity(silk_encoder_state_FLP *st, const opus_int16 *pcm, int activity)
{
   memcpy(st->sCmn.inputBuf + 1, pcm, st->sCmn.frame_length * sizeof(*pcm));
   silk_encode_do_VAD_FLP(st, activity);
}

/* Moves the input to x_buf as the start of silk_encode_frame_FLP does, and returns the frame.
   It does not set the seed of the frame, because no step reads it. */
float *opurs_silk_fill_x_buf(silk_encoder_state_FLP *st)
{
   int i;
   silk_float *x_frame = st->x_buf + st->sCmn.ltp_mem_length;
   silk_float *x_new = x_frame + LA_SHAPE_MS * st->sCmn.fs_kHz;
   silk_LP_variable_cutoff(&st->sCmn.sLP, st->sCmn.inputBuf + 1, st->sCmn.frame_length);
   silk_short2float_array(x_new, st->sCmn.inputBuf + 1, st->sCmn.frame_length);
   for (i = 0; i < 8; i++)
      x_new[i * (st->sCmn.frame_length >> 3)] += (1 - (i & 2)) * 1e-6f;
   return x_frame;
}

/* Encodes a frame to a packet of its own, and returns the size of the packet. */
int opurs_silk_encode_frame(silk_encoder_state_FLP *st, unsigned char *packet, int capacity,
      int cond_coding, int max_bits, int cbr, opus_uint32 *range)
{
   ec_enc enc;
   opus_int32 bytes = 0;
   ec_enc_init(&enc, packet, capacity);
   silk_encode_frame_FLP(st, &bytes, &enc, cond_coding, max_bits, cbr);
   st->sCmn.controlled_since_last_payload = 0;
   st->sCmn.nFramesEncoded++;
   *range = enc.rng;
   return bytes;
}

opus_int32 opurs_silk_div32_varq(opus_int32 a32, opus_int32 b32, int qres)
{
   return silk_DIV32_varQ(a32, b32, qres);
}

opus_int32 opurs_silk_inverse32_varq(opus_int32 b32, int qres)
{
   return silk_INVERSE32_varQ(b32, qres);
}

#endif
