#ifndef RAW_MONO_TEST_DEMOSAIC_TRUTH_H
#define RAW_MONO_TEST_DEMOSAIC_TRUTH_H

// Ground truth for demosaic tests: a picture whose full RGB is known, and the
// Bayer mosaic a sensor would have recorded of it.
//
// Each 4x4 block of a real mosaic holds 4 R, 8 G and 4 B samples; averaging
// them per channel gives one RGB pixel with nothing interpolated.  Sampling
// that picture through an RGGB pattern gives a mosaic whose right answer is
// known, so a demosaic can be scored by its error.  Measures without a
// reference (gradients, Laplacian energy) cannot tell detail from artefacts.
// Same method as scripts/demosaic_ground_truth.py, without added noise.

#include <cmath>
#include <cstddef>
#include <vector>

#include "raw_mono/pipeline.h"
#include "raw_mono/raw_image.h"

struct DemosaicTruth {
    std::vector<float> rgb;            // interleaved, in mosaic.white_level units
    raw_mono::ProcessingBuffer mosaic; // RGGB samples of rgb

    // The mono image w·RGB; {wr, wg, wb} should sum to 1.
    std::vector<float> mono(float wr, float wg, float wb) const
    {
        std::vector<float> out(rgb.size() / 3);
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = wr * rgb[i * 3] + wg * rgb[i * 3 + 1] + wb * rgb[i * 3 + 2];
        return out;
    }
};

// buf: the white-balanced mosaic of img.
inline DemosaicTruth make_demosaic_truth(const raw_mono::RawImage& img,
                                         const raw_mono::ProcessingBuffer& buf)
{
    constexpr int kBlock = 4;
    const int x0 = img.active_w > 0 ? img.active_x : 0;
    const int y0 = img.active_h > 0 ? img.active_y : 0;
    const int aw = img.active_w > 0 ? img.active_w : buf.width;
    const int ah = img.active_h > 0 ? img.active_h : buf.height;

    DemosaicTruth t;
    t.mosaic.width       = (aw / kBlock) & ~1;
    t.mosaic.height      = (ah / kBlock) & ~1;
    t.mosaic.filters     = 0x94949494u;  // RGGB
    t.mosaic.top_margin  = 0;
    t.mosaic.left_margin = 0;
    t.mosaic.white_level = buf.white_level;

    const int w = t.mosaic.width, h = t.mosaic.height;
    t.rgb.resize(static_cast<size_t>(w) * h * 3);
    t.mosaic.data.resize(static_cast<size_t>(w) * h);

    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            double sum[3] = {};
            int n[3] = {};
            for (int dy = 0; dy < kBlock; ++dy)
                for (int dx = 0; dx < kBlock; ++dx) {
                    int r = y0 + y * kBlock + dy;
                    int c = x0 + x * kBlock + dx;
                    int ch = buf.cfa_color(r, c);
                    if (ch == 3) ch = 1;
                    sum[ch] += buf.data[static_cast<size_t>(r) * buf.width + c];
                    ++n[ch];
                }
            size_t i = static_cast<size_t>(y) * w + x;
            for (int k = 0; k < 3; ++k)
                t.rgb[i * 3 + k] = static_cast<float>(sum[k] / n[k]);
            int ch = t.mosaic.cfa_color(y, x);
            t.mosaic.data[i] = t.rgb[i * 3 + (ch == 3 ? 1 : ch)];
        }
    return t;
}

// PSNR in dB of img against truth, peak = white_level.  One least-squares gain
// is applied to img first, so an overall scale (output range, exposure) is not
// counted as error.  A 10 px border is left out.
inline double psnr_vs_truth(const std::vector<float>& img,
                            const std::vector<float>& truth,
                            int w, int h, float white_level)
{
    constexpr int kBorder = 10;
    double xy = 0.0, xx = 0.0;
    for (int r = kBorder; r < h - kBorder; ++r)
        for (int c = kBorder; c < w - kBorder; ++c) {
            size_t i = static_cast<size_t>(r) * w + c;
            xy += static_cast<double>(img[i]) * truth[i];
            xx += static_cast<double>(img[i]) * img[i];
        }
    const double gain = xx > 0.0 ? xy / xx : 0.0;

    double err = 0.0;
    size_t n = 0;
    for (int r = kBorder; r < h - kBorder; ++r)
        for (int c = kBorder; c < w - kBorder; ++c) {
            size_t i = static_cast<size_t>(r) * w + c;
            double d = gain * img[i] - truth[i];
            err += d * d;
            ++n;
        }
    return 10.0 * std::log10(static_cast<double>(white_level) * white_level * n / err);
}

#endif // RAW_MONO_TEST_DEMOSAIC_TRUTH_H
