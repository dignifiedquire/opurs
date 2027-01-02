/* Entry points for the tests of the fixed-point FFT and MDCT. They use the static mode for 48 kHz,
   and are part of each fixed-point library. */

#include "config.h"

#include "kiss_fft.h"
#include "mdct.h"
#include "modes.h"

static const CELTMode *mode(void)
{
   return opus_custom_mode_create(48000, 960, NULL);
}

void FIXED_HARNESS(fft_impl)(int shift, kiss_fft_cpx *fout, int downshift)
{
   opus_fft_impl(mode()->mdct.kfft[shift], fout, downshift);
}

void FIXED_HARNESS(fft)(int shift, const kiss_fft_cpx *fin, kiss_fft_cpx *fout)
{
   opus_fft_c(mode()->mdct.kfft[shift], fin, fout);
}

void FIXED_HARNESS(mdct_forward)(kiss_fft_scalar *in, kiss_fft_scalar *out, int shift, int stride)
{
   const CELTMode *m = mode();
   clt_mdct_forward_c(&m->mdct, in, out, m->window, m->overlap, shift, stride, 0);
}

void FIXED_HARNESS(mdct_backward)(kiss_fft_scalar *in, kiss_fft_scalar *out, int shift, int stride)
{
   const CELTMode *m = mode();
   clt_mdct_backward_c(&m->mdct, in, out, m->window, m->overlap, shift, stride, 0);
}
