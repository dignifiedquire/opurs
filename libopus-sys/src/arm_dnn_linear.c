/* Selects the linear layer for the detected level of a 32-bit ARM CPU. */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "nnet.h"

void (*const DNN_COMPUTE_LINEAR_IMPL[OPUS_ARCHMASK + 1])(const LinearLayer *linear, float *out,
   const float *in) = {
   compute_linear_c,
   compute_linear_c,
   compute_linear_c,
   compute_linear_neon,
   compute_linear_neon
};
