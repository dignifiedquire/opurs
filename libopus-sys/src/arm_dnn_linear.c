/* Defines the table of linear layers for 32-bit ARM. dnn_arm.h declares it for every build with
   NEON kernels, but arm_dnn_map.c defines it only for builds with DOTPROD kernels. */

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
