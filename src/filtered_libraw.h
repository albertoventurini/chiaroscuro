#ifndef RAW_MONO_FILTERED_LIBRAW_H
#define RAW_MONO_FILTERED_LIBRAW_H

#include <algorithm>
#include <libraw/libraw.h>

namespace raw_mono {

// LibRaw subclass that applies colour filter weights in the Bayer domain
// via the pre_preinterpolate_cb callback. The callback fires after
// scale_colors() (WB + 0-65535 scaling) and before demosaic, which is
// exactly the right point for virtual colour filter application.
class FilteredLibRaw : public LibRaw {
public:
    float color_filter_weights[4] = {1.0f, 1.0f, 1.0f, 1.0f};

    // Set filter weights (RGGB order) and install the callback.
    // Only installs the callback if weights are non-uniform.
    void enable_color_filter(const float weights[4]) {
        bool uniform = true;
        for (int c = 1; c < 4; ++c) {
            if (weights[c] != weights[0]) {
                uniform = false;
                break;
            }
        }
        for (int c = 0; c < 4; ++c)
            color_filter_weights[c] = weights[c];

        if (!uniform)
            callbacks.pre_preinterpolate_cb = &apply_filter_cb;
    }

private:
    static void apply_filter_cb(void* ctx) {
        auto* self = static_cast<FilteredLibRaw*>(ctx);
        auto* image = self->imgdata.image;
        int w = self->imgdata.sizes.iwidth;
        int h = self->imgdata.sizes.iheight;
        for (int i = 0; i < w * h; ++i) {
            for (int c = 0; c < 4; ++c) {
                if (image[i][c] == 0) continue;
                float v = image[i][c] * self->color_filter_weights[c];
                image[i][c] = static_cast<ushort>(std::min(v, 65535.0f));
            }
        }
    }
};

} // namespace raw_mono

#endif // RAW_MONO_FILTERED_LIBRAW_H
