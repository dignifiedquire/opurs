/* Entry points for the tests of the fixed-point pitch search. They use the static functions of
   pitch.h, and are part of each fixed-point library. */

#include "config.h"

#include "pitch.h"

void FIXED_HARNESS(xcorr_kernel)(const opus_val16 *x, const opus_val16 *y, opus_val32 *sum,
      int len)
{
   xcorr_kernel_c(x, y, sum, len);
}

opus_val32 FIXED_HARNESS(inner_prod)(const opus_val16 *x, const opus_val16 *y, int N)
{
   return celt_inner_prod_c(x, y, N);
}

void FIXED_HARNESS(dual_inner_prod)(const opus_val16 *x, const opus_val16 *y01,
      const opus_val16 *y02, int N, opus_val32 *xy1, opus_val32 *xy2)
{
   dual_inner_prod_c(x, y01, y02, N, xy1, xy2);
}
