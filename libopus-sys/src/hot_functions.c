/* Entry points for the hot_functions benchmark of opurs-tools. They call the static functions
   and the dispatch macros of upstream files, which are compiled here as part of this file. */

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

int opurs_hot_transient_analysis(const float *in, int len, int channels, float *tf_estimate,
      int *tf_chan)
{
   int weak_transient;
   return transient_analysis(in, len, channels, tf_estimate, tf_chan, 0, &weak_transient, -1, 0);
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

/* Creates the decoder's resampler from 16 to 48 kHz. It is never freed. */
void *opurs_hot_resampler_create(void)
{
   silk_resampler_state_struct *S = calloc(1, sizeof(*S));
   silk_resampler_init(S, 16000, 48000, 0);
   return S;
}

/* Creates a mapping matrix without gain. It is never freed. */
void *opurs_hot_mapping_matrix_create(int rows, int cols, const short *data)
{
   MappingMatrix *matrix = malloc(mapping_matrix_get_size(rows, cols));
   mapping_matrix_init(matrix, rows, cols, 0, data, rows*cols*sizeof(*data));
   return matrix;
}
