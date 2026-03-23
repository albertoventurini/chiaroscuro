#include "raw_mono/bayer_to_mono.h"

#include <algorithm>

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


DemosaicResult crop_demosaic_result(const DemosaicResult& src,
                                    int x, int y, int w, int h)
{
    DemosaicResult dst;

    // Crop mono
    if (!src.mono.data.empty()) {
        dst.mono.width = w;
        dst.mono.height = h;
        dst.mono.white_level = src.mono.white_level;
        dst.mono.data.resize(static_cast<size_t>(w) * h);
        for (int r = 0; r < h; ++r)
            std::copy_n(&src.mono.data[(r + y) * src.mono.width + x],
                        w, &dst.mono.data[r * w]);
    }

    // Crop RGB
    if (!src.rgb.data.empty()) {
        dst.rgb.width = w;
        dst.rgb.height = h;
        dst.rgb.white_level = src.rgb.white_level;
        dst.rgb.data.resize(static_cast<size_t>(w) * h * 3);
        for (int r = 0; r < h; ++r)
            std::copy_n(&src.rgb.data[((r + y) * src.rgb.width + x) * 3],
                        w * 3, &dst.rgb.data[r * w * 3]);
    }

    return dst;
}

} // namespace raw_mono
