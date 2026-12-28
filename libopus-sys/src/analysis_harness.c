/* Sizes of the structs of the tonality analysis, which tests of opurs-tools read field by field. */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stddef.h>

#include "src/analysis.h"

size_t opurs_analysis_state_size(void)
{
   return sizeof(TonalityAnalysisState);
}

size_t opurs_analysis_info_size(void)
{
   return sizeof(AnalysisInfo);
}
