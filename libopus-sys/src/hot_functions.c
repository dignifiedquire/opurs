/* Entry points for the hot_functions benchmark and the parity harness of opurs-tools. They use the
   static functions, private structs and dispatch macros of upstream files, which are compiled here
   as part of this file. */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stddef.h>

#ifdef FIXED_POINT
#error "hot_functions compares the float build"
#endif

/* Declares the custom decoder's functions, which celt_encoder.c alone does not. */
#define CELT_DECODER_C

#include "celt/celt_encoder.c"
#include "celt/celt_decoder.c"
#include "src/opus_encoder.c"
#include "src/opus_multistream_encoder.c"
/* dnn/freq.h declares another table of this name. */
#define dct_table analysis_dct_table
#include "src/analysis.c"
#undef dct_table
#include "silk/main.h"
#include "src/mapping_matrix.h"

/* Detection is slow, so the benchmark runs it once and passes the result to the functions below. */
int opurs_hot_arch(void)
{
   return opus_select_arch();
}

void opurs_hot_opus_fft(const CELTMode *mode, int shift, const float *in, float *out,
      int arch)
{
   opus_fft(mode->mdct.kfft[shift], (const kiss_fft_cpx *)in, (kiss_fft_cpx *)out, arch);
}

void opurs_hot_mdct_forward(const CELTMode *mode, int shift, int stride, float *in, float *out,
      int arch)
{
   clt_mdct_forward(&mode->mdct, in, out, mode->window, mode->overlap, shift, stride, arch);
}

void opurs_hot_mdct_backward(const CELTMode *mode, int shift, int stride, float *in, float *out,
      int arch)
{
   clt_mdct_backward(&mode->mdct, in, out, mode->window, mode->overlap, shift, stride, arch);
}

float opurs_hot_tone_detect(const float *in, int channels, int N, float *toneishness, int Fs)
{
   return tone_detect(in, channels, N, toneishness, Fs);
}

int opurs_hot_transient_analysis(const float *in, int len, int channels, float *tf_estimate,
      int *tf_chan, int allow_weak_transients, int *weak_transient, float tone_freq,
      float toneishness)
{
   return transient_analysis(in, len, channels, tf_estimate, tf_chan, allow_weak_transients,
         weak_transient, tone_freq, toneishness);
}

/* Computes the band energies relative to their masks for `len` samples of each channel. */
void opurs_hot_surround_analysis(const CELTMode *mode, const float *pcm, float *band_log_e,
      float *window_mem, float *preemph_mem, int len, int channels, int rate, int arch)
{
   surround_analysis(mode, pcm, band_log_e, window_mem, preemph_mem, len, mode->overlap, channels,
         rate, opus_copy_channel_in_float, arch);
}

/* Filters a frame in place and keeps its pitch and gain for the next, as the encoder does. */
void opurs_hot_run_prefilter(OpusCustomEncoder *st, float *in, int N, int *pitch, float *gain)
{
   int qg;
   celt_sig *prefilter_mem = st->in_mem + st->channels*st->mode->overlap;
   run_prefilter(st, in, prefilter_mem, st->channels, N, 0, pitch, gain, &qg, 1, st->complexity,
         0, 160, &st->analysis, -1, 0 ARG_QEXT(st->qext_scale));
   st->prefilter_period = *pitch;
   st->prefilter_gain = *gain;
}

void opurs_hot_deemphasis(float *in0, float *in1, float *pcm, int N, int channels,
      const float *coef, float *mem, int arch)
{
   celt_sig *in[2];
   in[0] = in0;
   in[1] = in1;
   deemphasis(in, pcm, N, channels, 1, coef, mem, 0, arch);
}

void opurs_hot_dc_reject(const float *in, float *out, float *hp_mem, int len, int channels)
{
   dc_reject(in, 3, out, hp_mem, len, channels, 48000);
}

void opurs_hot_hp_cutoff(const float *in, int cutoff_Hz, float *out, float *hp_mem, int len,
      int channels, int arch)
{
   hp_cutoff(in, cutoff_Hz, out, hp_mem, len, channels, 48000, arch);
}

float opurs_hot_downmix_and_resample(const short *in, float *out, float *state, int subframe,
      int channels)
{
   return downmix_and_resample(downmix_int, in, out, state, subframe, 0, 0, -2, channels, 48000);
}

/* Encodes pulse vectors of sizes N[] and pulse counts K[], stored one after another in y. */
opus_uint32 opurs_hot_encode_pulses(const int *y, const int *N, const int *K, int vectors,
      unsigned char *buf, int size)
{
   ec_enc enc;
   int i;
   ec_enc_init(&enc, buf, size);
   for (i=0;i<vectors;i++)
   {
      encode_pulses(y, N[i], K[i], &enc);
      y += N[i];
   }
   ec_enc_done(&enc);
   return enc.rng;
}

/* The inverse of opurs_hot_encode_pulses(). Returns the summed energy of the vectors. */
float opurs_hot_decode_pulses(int *y, const int *N, const int *K, int vectors,
      unsigned char *buf, int size)
{
   ec_dec dec;
   float energy = 0;
   int i;
   ec_dec_init(&dec, buf, size);
   for (i=0;i<vectors;i++)
   {
      energy += decode_pulses(y, N[i], K[i], &dec);
      y += N[i];
   }
   return energy;
}

float opurs_hot_pvq_search(float *X, int *iy, int K, int N, int arch)
{
   return op_pvq_search(X, iy, K, N, arch);
}

/* Converts each band's budgets of bits, `count` per band, to pulses and back to bits. */
int opurs_hot_bits2pulses(const CELTMode *mode, int LM, const int *bits, int count)
{
   int band, i, sum = 0;
   for (band=0;band<mode->nbEBands;band++)
   {
      for (i=0;i<count;i++)
      {
         int q = bits2pulses(mode, band, LM, *bits++);
         sum += pulses2bits(mode, band, LM, q);
      }
   }
   return sum;
}

/* Decodes the bands of a 20 ms stereo frame without transients. */
opus_uint32 opurs_hot_quant_all_bands(const CELTMode *mode, float *X, float *Y,
      unsigned char *collapse_masks, int *pulses, int intensity, int *tf_res, int coded_bands,
      unsigned char *buf, int size, int arch)
{
   ec_dec dec;
   opus_uint32 seed = 0;
#ifdef ENABLE_QEXT
   ec_dec ext_dec;
   static int zeros[2*21];
   ec_dec_init(&ext_dec, NULL, 0);
#endif
   ec_dec_init(&dec, buf, size);
   quant_all_bands(0, mode, 0, mode->nbEBands, X, Y, collapse_masks, NULL, pulses, 0,
         SPREAD_NORMAL, 0, intensity, tf_res, size*(8<<BITRES), 0, &dec, 3, coded_bands, &seed, 0,
         arch, 0 ARG_QEXT(&ext_dec) ARG_QEXT(zeros) ARG_QEXT(0) ARG_QEXT(zeros));
   return seed ^ dec.rng;
}

void opurs_hot_float2int16(const float *in, short *out, int count, int arch)
{
   celt_float2int16(in, out, count, arch);
}

/* The benchmark passes its own structs with these layouts, and asserts the same numbers. */
_Static_assert(sizeof(silk_nsq_state) == 4352 && offsetof(silk_nsq_state, lagPrev) == 4328,
      "layout of silk_nsq_state");
_Static_assert(sizeof(SideInfoIndices) == 36 && offsetof(SideInfoIndices, Seed) == 34,
      "layout of SideInfoIndices");

/* Quantizes a voiced 20 ms wideband frame as the encoder does at complexity 10. */
void opurs_hot_nsq_del_dec(void *nsq, void *indices, const short *x16, signed char *pulses,
      const short *pred_coef_Q12, const short *ltp_coef_Q14, const short *ar_Q13,
      const int *harm_shape_gain_Q14, const int *tilt_Q14, const int *lf_shp_Q14,
      const int *gains_Q16, const int *pitch_lags, int lambda_Q10, int ltp_scale_Q14,
      int arch)
{
   static silk_encoder_state state;
   state.nb_subfr = 4;
   state.frame_length = 320;
   state.subfr_length = 80;
   state.ltp_mem_length = 320;
   state.predictLPCOrder = 16;
   state.shapingLPCOrder = 24;
   state.nStatesDelayedDecision = 4;
   state.warping_Q16 = 15728;
   state.arch = arch;
   silk_NSQ_del_dec(&state, (silk_nsq_state *)nsq, (SideInfoIndices *)indices, x16, pulses,
         pred_coef_Q12, ltp_coef_Q14, ar_Q13, harm_shape_gain_Q14, tilt_Q14, lf_shp_Q14, gains_Q16,
         pitch_lags, lambda_Q10, ltp_scale_Q14, arch);
}

/* Creates a resampler of the encoder or the decoder. It is never freed. */
void *opurs_hot_resampler_create(int fs_in, int fs_out, int for_enc)
{
   silk_resampler_state_struct *S = calloc(1, sizeof(*S));
   silk_resampler_init(S, fs_in, fs_out, for_enc);
   return S;
}

/* Creates a mapping matrix without gain. It is never freed. */
void *opurs_hot_mapping_matrix_create(int rows, int cols, const short *data)
{
   MappingMatrix *matrix = malloc(mapping_matrix_get_size(rows, cols));
   mapping_matrix_init(matrix, rows, cols, 0, data, rows*cols*sizeof(*data));
   return matrix;
}

/* The state that an encoder keeps between packets, with the layout of `CEncoderInternals` in
   opurs-tools. The arrays point into the encoder. */
typedef struct {
   const float *delay_buffer;
   const float *in_mem;
   const float *prefilter_mem;
   const float *old_band_e;
   const float *energy_error;
   const float *qext_old_band_e;
   opus_int32 delay_len;
   opus_int32 overlap;
   opus_int32 max_period;
   opus_int32 bands;

   opus_int32 voice_ratio;
   opus_int32 detected_bandwidth;
   float peak_signal_energy;
   float width_mem[5];
   opus_int32 stream_channels;
   opus_int32 mode;
   opus_int32 bandwidth;
   opus_int32 auto_bandwidth;
   opus_int32 variable_hp_smth2_q15;
   float hp_mem[4];
   float prev_hb_gain;
   opus_int32 hybrid_stereo_width_q14;
   opus_int32 nb_no_activity_ms_q1;

   float preemph_mem_e[2];
   float overlap_max;
   opus_int32 prefilter_period;
   float prefilter_gain;
   opus_int32 prefilter_tapset;
   opus_int32 consec_transient;
   float spec_avg;
   float stereo_saving;
   opus_int32 tonal_average;
   opus_int32 hf_average;
   opus_int32 spread_decision;
   opus_int32 tapset_decision;
   float delayed_intra;
   opus_int32 intensity;
   opus_int32 last_coded_bands;
   opus_int32 vbr_reservoir;
   opus_int32 vbr_drift;
   opus_int32 vbr_offset;
   opus_int32 vbr_count;
   opus_uint32 rng;
} opurs_encoder_internals;

size_t opurs_encoder_internals_size(void)
{
   return sizeof(opurs_encoder_internals);
}

/* Copies the state. The CELT part stays as it is without a CELT encoder. */
void opurs_read_encoder_internals(const OpusEncoder *st, opurs_encoder_internals *out)
{
   const CELTEncoder *celt = (const CELTEncoder *)((const char *)st + st->celt_enc_offset);

   out->delay_buffer = st->delay_buffer;
   out->delay_len = st->channels * st->encoder_buffer;
   out->voice_ratio = st->voice_ratio;
   out->detected_bandwidth = st->detected_bandwidth;
   out->peak_signal_energy = st->peak_signal_energy;
   out->width_mem[0] = st->width_mem.XX;
   out->width_mem[1] = st->width_mem.XY;
   out->width_mem[2] = st->width_mem.YY;
   out->width_mem[3] = st->width_mem.smoothed_width;
   out->width_mem[4] = st->width_mem.max_follower;
   out->stream_channels = st->stream_channels;
   out->mode = st->mode;
   out->bandwidth = st->bandwidth;
   out->auto_bandwidth = st->auto_bandwidth;
   out->variable_hp_smth2_q15 = st->variable_HP_smth2_Q15;
   OPUS_COPY(out->hp_mem, st->hp_mem, 4);
   out->prev_hb_gain = st->prev_HB_gain;
   out->hybrid_stereo_width_q14 = st->hybrid_stereo_width_Q14;
   out->nb_no_activity_ms_q1 = st->nb_no_activity_ms_Q1;
   if (st->application == OPUS_APPLICATION_RESTRICTED_SILK)
      return;

   out->overlap = celt->mode->overlap;
#ifdef ENABLE_QEXT
   out->max_period = celt->qext_scale * COMBFILTER_MAXPERIOD;
#else
   out->max_period = COMBFILTER_MAXPERIOD;
#endif
   out->bands = celt->mode->nbEBands;
   out->in_mem = celt->in_mem;
   out->prefilter_mem = out->in_mem + celt->channels * out->overlap;
   out->old_band_e = out->prefilter_mem + celt->channels * out->max_period;
   out->energy_error = out->old_band_e + 3 * celt->channels * out->bands;
#ifdef ENABLE_QEXT
   out->qext_old_band_e = out->energy_error + celt->channels * out->bands;
#endif
   OPUS_COPY(out->preemph_mem_e, celt->preemph_memE, 2);
   out->overlap_max = celt->overlap_max;
   out->prefilter_period = celt->prefilter_period;
   out->prefilter_gain = celt->prefilter_gain;
   out->prefilter_tapset = celt->prefilter_tapset;
   out->consec_transient = celt->consec_transient;
   out->spec_avg = celt->spec_avg;
   out->stereo_saving = celt->stereo_saving;
   out->tonal_average = celt->tonal_average;
   out->hf_average = celt->hf_average;
   out->spread_decision = celt->spread_decision;
   out->tapset_decision = celt->tapset_decision;
   out->delayed_intra = celt->delayedIntra;
   out->intensity = celt->intensity;
   out->last_coded_bands = celt->lastCodedBands;
   out->vbr_reservoir = celt->vbr_reservoir;
   out->vbr_drift = celt->vbr_drift;
   out->vbr_offset = celt->vbr_offset;
   out->vbr_count = celt->vbr_count;
   out->rng = celt->rng;
}

/* Returns the state of the tonality analysis. */
const TonalityAnalysisState *opurs_analysis_state(const OpusEncoder *st)
{
   return &st->analysis;
}

/* Returns the SILK encoder and sets its size. An encoder restricted to CELT has none. */
const void *opurs_silk_encoder(const OpusEncoder *st, int *size)
{
   *size = st->celt_enc_offset - st->silk_enc_offset;
   if (st->application == OPUS_APPLICATION_RESTRICTED_CELT)
      return NULL;
   return (const char *)st + st->silk_enc_offset;
}

/* Returns the number of samples in `window_mem`, and pointers to the state of the surround analysis.
   An encoder without surround mapping has no such state. */
int opurs_surround_state(OpusMSEncoder *st, const float **window_mem, const float **preemph_mem)
{
   *window_mem = ms_get_window_mem(st);
   *preemph_mem = ms_get_preemph_mem(st);
   return st->mapping_type == MAPPING_TYPE_SURROUND ? st->layout.nb_channels * MAX_OVERLAP : 0;
}
