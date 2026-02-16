#ifndef RAW_MONO_NATIVE_HYBRID_WAVELET_H
#define RAW_MONO_NATIVE_HYBRID_WAVELET_H

#include "raw_mono/amaze_hybrid_wavelet.h"  // HybridWaveletParams
#include "raw_mono/native_demosaic.h"       // NativeDemosaicParams
#include "raw_mono/pipeline.h"              // ProcessingBuffer

namespace raw_mono {

// Native hybrid wavelet fusion: extract detail from (direct − native) in the
// wavelet domain, notch-filter scale 1 in coloured areas, inject back into
// native output.  Same approach as amaze_hybrid_wavelet but simpler: both
// signals share the same ProcessingBuffer (no LibRaw call, no
// cross-normalisation).
MonoImage native_hybrid_wavelet(const ProcessingBuffer& buf,
                                const NativeDemosaicParams& native_params = {},
                                const HybridWaveletParams& wavelet_params = {});

} // namespace raw_mono

#endif // RAW_MONO_NATIVE_HYBRID_WAVELET_H
