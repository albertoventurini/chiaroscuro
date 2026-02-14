#include "raw_mono/auto_radius.h"
#include "raw_mono/pipeline.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {

float estimate_psf_sigma(const ProcessingBuffer& buf)
{
    const int w = buf.width, h = buf.height;
    const float* data = buf.data.data();

    // Centre 60%: skip outer 20% on each side (darktable approach)
    const int x0 = std::max(4, w / 5);
    const int x1 = std::min(w - 4, w - w / 5);
    const int y0 = std::max(4, h / 5);
    const int y1 = std::min(h - 4, h - h / 5);

    if (x1 - x0 < 40 || y1 - y0 < 40)
        return 0.5f;  // image too small for reliable estimate

    const float lower_limit = 0.01f * buf.white_level;
    const float upper_limit = 0.90f * buf.white_level;

    float max_ratio = 1.0f;

    #pragma omp parallel for reduction(max:max_ratio) schedule(static)
    for (int row = y0; row < y1; ++row) {
        for (int col = x0; col < x1; ++col) {
            // Only green pixels
            int ch = buf.cfa_color(row, col);
            if (ch != 1 && ch != 3) continue;

            float val = data[row * w + col];
            if (val <= lower_limit) continue;

            // Diagonal neighbours: (row+1, col-1) and (row+1, col+1)
            for (int dc : {-1, 1}) {
                int nr = row + 1, nc = col + dc;
                if (nc < x0 || nc >= x1 || nr >= y1) continue;

                // Verify neighbour is green
                int nb_ch = buf.cfa_color(nr, nc);
                if (nb_ch != 1 && nb_ch != 3) continue;

                float nb = data[nr * w + nc];
                if (nb <= lower_limit) continue;

                float mx = std::max(val, nb);
                float mn = std::min(val, nb);

                if (mx <= max_ratio * mn) continue;  // not a new max
                if (mx >= upper_limit) continue;      // clipped

                // Check neighbours of the brighter pixel for clipping
                bool clipped = false;
                int br = (mx == val) ? row : nr;
                int bc = (mx == val) ? col : nc;
                for (int dy = -2; dy <= 2 && !clipped; dy += 2) {
                    for (int dx = -2; dx <= 2 && !clipped; dx += 2) {
                        if (dy == 0 && dx == 0) continue;
                        int cy = br + dy, cx = bc + dx;
                        if (cy < 0 || cy >= h || cx < 0 || cx >= w)
                            continue;
                        if (data[cy * w + cx] >= upper_limit)
                            clipped = true;
                    }
                }
                if (clipped) continue;

                max_ratio = mx / mn;
            }
        }
    }

    if (max_ratio <= 1.0f)
        return 0.5f;

    // The raw sigma from the max ratio represents the lens's best-case PSF.
    // Scale down by 0.8 to be conservative — under-sharpening is preferable
    // to ringing halos at high-contrast edges.
    float sigma = std::sqrt(1.0f / std::log(max_ratio)) * 0.8f;
    return std::clamp(sigma, 0.3f, 1.5f);
}

} // namespace raw_mono
