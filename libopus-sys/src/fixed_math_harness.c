/* Entry points for the tests of the fixed-point arithmetic. They use macros, static functions and
   tables of CELT, and are part of each fixed-point library. */

#include "config.h"

#include "kiss_fft.h"
#include "mathops.h"
#include "mdct.h"
#include "modes.h"

#define FUNCTION(type, function, parameters, value) \
   type FIXED_HARNESS(function) parameters { return value; }

FUNCTION(int, fast_int64, (void), OPUS_FAST_INT64)
FUNCTION(int, sig_shift, (void), SIG_SHIFT)
FUNCTION(int, norm_shift, (void), NORM_SHIFT)
FUNCTION(int, db_shift, (void), DB_SHIFT)
FUNCTION(opus_val32, epsilon, (void), EPSILON)
FUNCTION(opus_val16, q15one, (void), Q15ONE)
FUNCTION(opus_val32, q31one, (void), Q31ONE)

FUNCTION(opus_val16, qconst16_float, (float x, int bits), QCONST16(x, bits))
FUNCTION(opus_val16, qconst16_double, (double x, int bits), QCONST16(x, bits))
FUNCTION(opus_val32, qconst32_float, (float x, int bits), QCONST32(x, bits))
FUNCTION(opus_val32, qconst32_double, (double x, int bits), QCONST32(x, bits))
FUNCTION(celt_glog, gconst_float, (float x), GCONST(x))

FUNCTION(opus_val32, pshr32, (opus_val32 a, int shift), PSHR32(a, shift))
FUNCTION(opus_val32, pshr32_ovflw, (opus_val32 a, int shift), PSHR32_ovflw(a, shift))
FUNCTION(opus_val32, vshr32, (opus_val32 a, int shift), VSHR32(a, shift))
FUNCTION(opus_val16, sround16, (opus_val32 a, int shift), SROUND16(a, shift))

FUNCTION(opus_val32, mult16_16, (opus_val16 a, opus_val16 b), MULT16_16(a, b))
FUNCTION(opus_val32, mult16_16_q14, (opus_val16 a, opus_val16 b), MULT16_16_Q14(a, b))
FUNCTION(opus_val32, mult16_16_q15, (opus_val16 a, opus_val16 b), MULT16_16_Q15(a, b))
FUNCTION(opus_val32, mult16_16_p15, (opus_val16 a, opus_val16 b), MULT16_16_P15(a, b))
FUNCTION(opus_val32, mult16_32_q15, (opus_val16 a, opus_val32 b), MULT16_32_Q15(a, b))
FUNCTION(opus_val32, mult16_32_q16, (opus_val16 a, opus_val32 b), MULT16_32_Q16(a, b))
FUNCTION(opus_val32, mult16_32_p16, (opus_val16 a, opus_val32 b), MULT16_32_P16(a, b))
FUNCTION(opus_val32, mult32_32_q16, (opus_val32 a, opus_val32 b), MULT32_32_Q16(a, b))
FUNCTION(opus_val32, mult32_32_q31, (opus_val32 a, opus_val32 b), MULT32_32_Q31(a, b))
FUNCTION(opus_val32, mac16_32_q15, (opus_val32 a, opus_val16 b, opus_val32 c),
      MAC16_32_Q15(a, b, c))

FUNCTION(opus_val32, maxabs16, (const opus_val16 *x, int len), celt_maxabs16(x, len))
FUNCTION(opus_val32, maxabs32, (const opus_val32 *x, int len), celt_maxabs32(x, len))
FUNCTION(opus_val32, maxabs_res, (const void *x, int len),
      celt_maxabs_res((const opus_res *)x, len))

FUNCTION(int, ilog2, (opus_int32 x), celt_ilog2(x))
FUNCTION(int, zlog2, (opus_val32 x), celt_zlog2(x))
FUNCTION(opus_val16, log2, (opus_val32 x), celt_log2(x))
FUNCTION(celt_glog, log2_db, (opus_val32 x), celt_log2_db(x))
FUNCTION(opus_val32, exp2_frac, (opus_val16 x), celt_exp2_frac(x))
FUNCTION(opus_val32, exp2_db_frac, (celt_glog x), celt_exp2_db_frac(x))
FUNCTION(opus_val32, exp2, (opus_val16 x), celt_exp2(x))
FUNCTION(opus_val32, exp2_db, (celt_glog x), celt_exp2_db(x))
FUNCTION(opus_val32, celt_frac_div32_q29, (opus_val32 a, opus_val32 b), frac_div32_q29(a, b))
FUNCTION(opus_val32, celt_frac_div32, (opus_val32 a, opus_val32 b), frac_div32(a, b))
FUNCTION(opus_val16, rsqrt_norm, (opus_val32 x), celt_rsqrt_norm(x))
FUNCTION(opus_val32, rsqrt_norm32, (opus_val32 x), celt_rsqrt_norm32(x))
FUNCTION(opus_val32, sqrt, (opus_val32 x), celt_sqrt(x))
FUNCTION(opus_val32, sqrt32, (opus_val32 x), celt_sqrt32(x))
FUNCTION(opus_val16, cos_norm, (opus_val32 x), celt_cos_norm(x))
FUNCTION(opus_val32, rcp, (opus_val32 x), celt_rcp(x))
FUNCTION(opus_val32, rcp_norm32, (opus_val32 x), celt_rcp_norm32(x))
FUNCTION(opus_val32, atan_norm, (opus_val32 x), celt_atan_norm(x))
FUNCTION(opus_val32, atan2p_norm, (opus_val32 y, opus_val32 x), celt_atan2p_norm(y, x))

static const CELTMode *mode(void)
{
   return opus_custom_mode_create(48000, 960, NULL);
}

static const kiss_fft_state *fft(int shift)
{
   return mode()->mdct.kfft[shift];
}

FUNCTION(const opus_val16 *, preemph, (void), mode()->preemph)
FUNCTION(const celt_coef *, window, (void), mode()->window)
FUNCTION(const celt_coef *, mdct_trig, (void), mode()->mdct.trig)
FUNCTION(int, mdct_n, (void), mode()->mdct.n)
FUNCTION(int, mdct_maxshift, (void), mode()->mdct.maxshift)
FUNCTION(int, fft_nfft, (int shift), fft(shift)->nfft)
FUNCTION(int, fft_scale, (int shift), fft(shift)->scale)
FUNCTION(int, fft_scale_shift, (int shift), fft(shift)->scale_shift)
FUNCTION(int, fft_shift, (int shift), fft(shift)->shift)
FUNCTION(const opus_int16 *, fft_factors, (int shift), fft(shift)->factors)
FUNCTION(const opus_int16 *, fft_bitrev, (int shift), fft(shift)->bitrev)
FUNCTION(const celt_coef *, fft_twiddles, (int shift), &fft(shift)->twiddles->r)
