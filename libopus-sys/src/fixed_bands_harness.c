/* Entry points for the tests of the fixed-point PVQ and band functions. They use static functions of
   upstream files, which are compiled here as part of this file. */

#include "config.h"

#include "celt/vq.c"
#include "celt/bands.c"

const CELTMode *FIXED_HARNESS(mode)(void)
{
   return opus_custom_mode_create(48000, 960, NULL);
}

const signed char *FIXED_HARNESS(e_means)(void)
{
   return eMeans;
}

void FIXED_HARNESS(normalise_residual)(int *iy, celt_norm *X, int N, opus_val32 Ryy,
      opus_val32 gain)
{
   normalise_residual(iy, X, N, Ryy, gain, 0);
}

void FIXED_HARNESS(stereo_merge)(celt_norm *X, celt_norm *Y, opus_val32 mid, int N)
{
   stereo_merge(X, Y, mid, N, 0);
}

void FIXED_HARNESS(compute_channel_weights)(opus_val32 Ex, opus_val32 Ey, opus_val16 *w)
{
   compute_channel_weights(Ex, Ey, w);
}

opus_val32 FIXED_HARNESS(weighted_product)(opus_val16 w, const celt_norm *X, const celt_norm *Y,
      int N)
{
   return MULT16_32_Q15(w, celt_inner_prod_norm_shift(X, Y, N, 0));
}

void FIXED_HARNESS(intensity_stereo)(celt_norm *X, const celt_norm *Y, const celt_ener *bandE,
      int bandID, int N)
{
   intensity_stereo(FIXED_HARNESS(mode)(), X, Y, bandE, bandID, N);
}

void FIXED_HARNESS(stereo_split)(celt_norm *X, celt_norm *Y, int N)
{
   stereo_split(X, Y, N);
}

static struct band_ctx decoder_of_band(int i, ec_dec *dec, opus_uint32 seed)
{
   struct band_ctx ctx = {0};
   ctx.resynth = 1;
   ctx.m = FIXED_HARNESS(mode)();
   ctx.i = i;
   ctx.intensity = ctx.m->nbEBands;
   ctx.spread = SPREAD_NORMAL;
   ctx.ec = dec;
   ctx.remaining_bits = 10000;
   ctx.seed = seed;
   ctx.disable_inv = 1;
   return ctx;
}

/* Fills a band without pulses with noise or `lowband`, and returns the next seed. */
opus_uint32 FIXED_HARNESS(fill_band)(celt_norm *X, int N, celt_norm *lowband, opus_val32 gain,
      opus_uint32 seed)
{
   struct band_ctx ctx = decoder_of_band(20, NULL, seed);
   quant_partition(&ctx, X, N, 0, 1, lowband, 3, gain, 1);
   return ctx.seed;
}

/* Fills a band with noise, and writes its folding data to `lowband_out`. */
void FIXED_HARNESS(scale_folding)(celt_norm *X, int N, celt_norm *lowband_out, opus_val32 gain)
{
   struct band_ctx ctx = decoder_of_band(20, NULL, 0);
   quant_band(&ctx, X, N, 0, 1, NULL, 3, lowband_out, gain, NULL, 1);
}

/* Decodes a band with two bins, and writes both channels with and without the merge of mid and
   side, and the gains of mid and side. */
void FIXED_HARNESS(merge_pair)(unsigned char *data, int size, celt_norm *merged,
      celt_norm *separate, opus_val32 *gains)
{
   enum {BAND = 8, BITS = 400};
   struct band_ctx ctx;
   struct split_ctx sctx;
   ec_dec dec;
   int b = BITS, fill = 0;

   ec_dec_init(&dec, data, size);
   ctx = decoder_of_band(BAND, &dec, 0);
   quant_band_stereo(&ctx, merged, merged+2, 2, BITS, 1, NULL, 0, NULL, NULL, 0);

   ec_dec_init(&dec, data, size);
   ctx = decoder_of_band(BAND, &dec, 0);
   ctx.resynth = 0;
   quant_band_stereo(&ctx, separate, separate+2, 2, BITS, 1, NULL, 0, NULL, NULL, 0);

   ec_dec_init(&dec, data, size);
   ctx = decoder_of_band(BAND, &dec, 0);
   compute_theta(&ctx, &sctx, merged, merged+2, 2, &b, 1, 1, 0, 1, &fill);
   gains[0] = SHL32(EXTEND32(sctx.imid), 16);
   gains[1] = SHL32(EXTEND32(sctx.iside), 16);
}
