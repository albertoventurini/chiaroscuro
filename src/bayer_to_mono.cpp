#include "raw_mono/bayer_to_mono.h"

#include <algorithm>

namespace raw_mono {

MonoImage bayer_to_mono(const ProcessingBuffer& buf,
                        float strength,
                        int   kernel_size,
                        float centre_w,
                        float same_w,
                        float cross_w)
{
    MonoImage out;
    out.width       = buf.width;
    out.height      = buf.height;
    out.white_level = buf.white_level;
    out.data.resize(static_cast<size_t>(buf.width) * buf.height);

    // Direct readout: no filtering.  After channel normalisation and
    // colour filter weighting, every Bayer pixel is already a luminance
    // estimate — just copy.
    if (strength <= 0.0f) {
        for (size_t i = 0; i < buf.data.size(); ++i)
            out.data[i] = buf.data[i];
        return out;
    }

    // Anti-grid filter: CFA-aware weighted average blended with direct
    // readout.  The kernel assigns different weights depending on whether
    // a neighbour shares the same CFA channel as the centre pixel.
    //
    // In a 3×3 kernel no same-channel neighbours exist (Bayer spacing is
    // 2 in each direction), so all 8 neighbours get cross_w.  In a 5×5
    // kernel, same-channel pixels appear at distance 2 and get same_w.
    //
    // Border handling: neighbours outside the image are simply excluded
    // from the weighted sum (equivalent to renormalising the kernel at
    // each border pixel).

    strength = std::min(strength, 1.0f);
    int radius = (kernel_size >= 5) ? 2 : 1;

    for (int row = 0; row < buf.height; ++row) {
        for (int col = 0; col < buf.width; ++col) {
            int centre_ch = buf.cfa_color(row, col);

            float wsum = 0.0f;
            float vsum = 0.0f;

            for (int dr = -radius; dr <= radius; ++dr) {
                int r = row + dr;
                if (r < 0 || r >= buf.height) continue;

                for (int dc = -radius; dc <= radius; ++dc) {
                    int c = col + dc;
                    if (c < 0 || c >= buf.width) continue;

                    float w;
                    if (dr == 0 && dc == 0) {
                        w = centre_w;
                    } else {
                        int nb_ch = buf.cfa_color(r, c);
                        w = (nb_ch == centre_ch) ? same_w : cross_w;
                    }

                    wsum += w;
                    vsum += w * buf.data[r * buf.width + c];
                }
            }

            float filtered = vsum / wsum;
            float direct   = buf.data[row * buf.width + col];

            out.data[row * buf.width + col] =
                (1.0f - strength) * direct + strength * filtered;
        }
    }

    return out;
}

} // namespace raw_mono
