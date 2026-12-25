/* The scalar exponential of the DNN code. The other files take a SIMD form on x86 with SSE2 and on
 * AArch64, so this file compiles the scalar one for every target. */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "arch.h"
#include "os_support.h"

/* vec.h takes the scalar kernels if the target has neither SSE2 nor NEON. */
#undef OPUS_X86_MAY_HAVE_SSE
#undef OPUS_X86_MAY_HAVE_SSE2
#undef __AVX__
#undef __SSE2__
#ifndef DISABLE_NEON
#define DISABLE_NEON
#endif
#include "vec.h"

/* Approximates the exponential of n floats. */
void opus_dnn_scalar_exp(float *out, const float *in, int n) { softmax(out, in, n); }
