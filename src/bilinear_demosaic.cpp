// Fast bilinear CFA demosaic for progressive preview.
//
// For each pixel, the known channel comes from the CFA value; the two missing
// channels are bilinear averages of the nearest same-colour neighbours.
// Edge pixels use replicate-border (clamp indices).

#include "bilinear_demosaic.h"

#include <algorithm>
#include <vector>

namespace raw_mono {

DemosaicResult bilinear_demosaic(const ProcessingBuffer& buf)
{
    const int W = buf.width;
    const int H = buf.height;
    const size_t N = static_cast<size_t>(W) * H;
    const float* cfa = buf.data.data();

    // Pre-compute 2x2 CFA lookup: 0=R, 1=G, 2=B, 3=G2.
    // Map G2(3) → G(1) for RGB channel indexing.
    int cfa_lut[2][2];
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < 2; c++)
            cfa_lut[r][c] = buf.cfa_color(r, c);

    auto cfa_rgb = [](int cfa_val) { return cfa_val == 3 ? 1 : cfa_val; };
    auto is_green = [](int cfa_val) { return cfa_val == 1 || cfa_val == 3; };

    // Clamped pixel access.
    auto px = [&](int r, int c) -> float {
        r = std::clamp(r, 0, H - 1);
        c = std::clamp(c, 0, W - 1);
        return cfa[r * W + c];
    };

    // Output RGB (interleaved).
    DemosaicRgbImage rgb_out;
    rgb_out.width = W;
    rgb_out.height = H;
    rgb_out.white_level = buf.white_level;
    rgb_out.data.resize(N * 3);

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; r++) {
        for (int c = 0; c < W; c++) {
            const size_t i = static_cast<size_t>(r) * W + c;
            const int cfa_val = cfa_lut[r & 1][c & 1];
            const int ch = cfa_rgb(cfa_val);

            float R, G, B;

            if (is_green(cfa_val)) {
                // Green site: G is known.
                G = cfa[i];

                // Determine which non-green colour is in the same row.
                // Check the left/right neighbour's CFA colour.
                int h_cfa = cfa_rgb(cfa_lut[r & 1][(c ^ 1) & 1]);

                // Horizontal neighbours give one colour, vertical give the other.
                float h_avg = 0.5f * (px(r, c - 1) + px(r, c + 1));
                float v_avg = 0.5f * (px(r - 1, c) + px(r + 1, c));

                if (h_cfa == 0) { // R in same row
                    R = h_avg;
                    B = v_avg;
                } else { // B in same row
                    B = h_avg;
                    R = v_avg;
                }
            } else if (ch == 0) {
                // Red site: R is known.
                R = cfa[i];
                G = 0.25f * (px(r - 1, c) + px(r + 1, c)
                           + px(r, c - 1) + px(r, c + 1));
                B = 0.25f * (px(r - 1, c - 1) + px(r - 1, c + 1)
                           + px(r + 1, c - 1) + px(r + 1, c + 1));
            } else {
                // Blue site: B is known.
                B = cfa[i];
                G = 0.25f * (px(r - 1, c) + px(r + 1, c)
                           + px(r, c - 1) + px(r, c + 1));
                R = 0.25f * (px(r - 1, c - 1) + px(r - 1, c + 1)
                           + px(r + 1, c - 1) + px(r + 1, c + 1));
            }

            rgb_out.data[i * 3 + 0] = R;
            rgb_out.data[i * 3 + 1] = G;
            rgb_out.data[i * 3 + 2] = B;
        }
    }

    // Desaturate to mono (Rec.709 weights).
    MonoImage mono = desaturate_rgb(rgb_out);

    return {std::move(mono), std::move(rgb_out)};
}

} // namespace raw_mono
