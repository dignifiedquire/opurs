/* Caps the tier opus_select_arch() returns, so a test can compare every tier the CPU
   supports with opurs. Without a cap, the detected tier is returned unchanged. The CPU
   detection file is compiled here, with its opus_select_arch() renamed. */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

static int opurs_arch_cap = -1;

/* Sets the highest tier opus_select_arch() returns, or removes the cap when negative. */
void opurs_set_arch_cap(int cap)
{
   opurs_arch_cap = cap;
}

#ifdef OPUS_HAVE_RTCD

#define opus_select_arch opurs_detected_arch
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#include "x86/x86cpu.c"
/* The same condition x86cpu.c defines opus_select_arch() under. */
#if (defined(OPUS_X86_MAY_HAVE_SSE) && !defined(OPUS_X86_PRESUME_SSE)) || \
  (defined(OPUS_X86_MAY_HAVE_SSE2) && !defined(OPUS_X86_PRESUME_SSE2)) || \
  (defined(OPUS_X86_MAY_HAVE_SSE4_1) && !defined(OPUS_X86_PRESUME_SSE4_1)) || \
  (defined(OPUS_X86_MAY_HAVE_AVX2) && !defined(OPUS_X86_PRESUME_AVX2))
#define OPURS_ARCH_CAP
#endif
#elif defined(__arm__) || defined(__aarch64__) || defined(_M_ARM) || defined(_M_ARM64)
#include "arm/armcpu.c"
#define OPURS_ARCH_CAP
#endif
#undef opus_select_arch

#ifdef OPURS_ARCH_CAP
int opus_select_arch(void)
{
   int arch = opurs_detected_arch();
   if (opurs_arch_cap >= 0 && arch > opurs_arch_cap)
      arch = opurs_arch_cap;
   return arch;
}
#endif

#endif
