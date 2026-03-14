#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

DemosaicResult bayer_to_mono(const ProcessingBuffer& buf)
{
    MonoImage out;
    out.width       = buf.width;
    out.height      = buf.height;
    out.white_level = buf.white_level;
    out.data.resize(static_cast<size_t>(buf.width) * buf.height);

    // Direct readout: after channel normalisation and colour filter
    // weighting, every Bayer pixel is already a luminance estimate — just copy.
    for (size_t i = 0; i < buf.data.size(); ++i)
        out.data[i] = buf.data[i];
    return {std::move(out), {}};
}


} // namespace raw_mono
