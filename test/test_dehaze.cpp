// Haze removal (dehaze_rgb).

#include "raw_mono/dehaze.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    name(); \
    std::printf(" OK\n"); \
} while(0)

using raw_mono::DemosaicRgbImage;

static DemosaicRgbImage make_image(int w, int h, float wl)
{
    DemosaicRgbImage img;
    img.width = w;
    img.height = h;
    img.white_level = wl;
    img.data.assign(static_cast<size_t>(w) * h * 3, 0.0f);
    return img;
}

// A wall around a dark object, with a patch of bright sky (the haze colour), as denoise leaves it: almost no
// brightness noise, while the colour noise is still there.
static DemosaicRgbImage make_wall(float wl)
{
    const int w = 160, h = 120;
    DemosaicRgbImage img = make_image(w, h, wl);
    std::mt19937 rng(3);
    std::normal_distribution<float> n(0.0f, 2e-5f), colour(0.0f, 0.005f);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const bool dark = x > 60 && x < 100 && y > 45 && y < 75;
            const float v = x < 28 && y < 28 ? 0.8f : dark ? 0.02f : 0.15f;
            const float l = v + n(rng), r = colour(rng), b = colour(rng);
            float* p = &img.data[(static_cast<size_t>(y) * w + x) * 3];
            p[0] = wl * (l + r);
            p[1] = wl * (l - (0.2126f * r + 0.0722f * b) / 0.7152f);
            p[2] = wl * (l + b);
        }
    return img;
}

static float luma(const DemosaicRgbImage& img, int x, int y)
{
    const float* p = &img.data[(static_cast<size_t>(y) * img.width + x) * 3];
    return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
}

static void test_strength_zero_is_noop()
{
    DemosaicRgbImage img = make_wall(4095.0f);
    const auto before = img.data;
    raw_mono::dehaze_rgb(img, 0.0f);
    assert(img.data == before);
}

// The haze map is smoothed with the photo as a guide.  Where the photo is
// almost flat, that must not blow its last bits of noise up into blocks.
static void test_flat_area_stays_flat()
{
    DemosaicRgbImage img = make_wall(16383.0f);
    raw_mono::dehaze_rgb(img, 0.6f, 1.0f);
    // Wall brightness varies by 2e-5 of white going in.
    float worst = 0.0f;
    for (int y = 1; y < img.height; ++y)
        for (int x = 1; x < img.width; ++x) {
            const bool near_object = x > 58 && x < 103 && y > 43 && y < 78;
            const bool near_sky = x < 70 && y < 70;   // the haze map changes here
            if (near_object || near_sky) continue;
            worst = std::max({worst, std::fabs(luma(img, x, y) - luma(img, x - 1, y)),
                              std::fabs(luma(img, x, y) - luma(img, x, y - 1))});
        }
    std::printf(" [largest step %.5f of white]", worst / img.white_level);
    assert(worst / img.white_level < 1e-3f);
}

// The result does not depend on the units or the exposure of the raw data.
static void test_scale_invariant()
{
    DemosaicRgbImage a = make_wall(4095.0f), b = a;
    const float k = 0.25f;
    for (float& v : b.data) v *= k;
    raw_mono::dehaze_rgb(a, 0.6f, 1.0f);
    raw_mono::dehaze_rgb(b, 0.6f, 1.0f);
    float worst = 0.0f;
    for (size_t i = 0; i < a.data.size(); ++i)
        worst = std::max(worst, std::fabs(b.data[i] / k - a.data[i]) / a.white_level);
    std::printf(" [largest difference %.5f]", worst);
    assert(worst < 1e-3f);
}

// Dehaze must still increase the contrast of a hazy scene.
static void test_increases_contrast()
{
    DemosaicRgbImage img = make_image(160, 120, 4095.0f);
    for (int y = 0; y < img.height; ++y)
        for (int x = 0; x < img.width; ++x)
            for (int c = 0; c < 3; ++c)
                img.data[(static_cast<size_t>(y) * img.width + x) * 3 + c] =
                    4095.0f * (0.5f + 0.05f * std::sin(x * 0.2f) + 0.1f * y / img.height);
    auto spread = [&] {
        auto [lo, hi] = std::minmax_element(img.data.begin(), img.data.end());
        return *hi - *lo;
    };
    const float before = spread();
    raw_mono::dehaze_rgb(img, 0.6f, 0.5f);
    std::printf(" [%.2fx]", spread() / before);
    assert(spread() > 1.03f * before);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("test_dehaze\n");
    RUN_TEST(test_strength_zero_is_noop);
    RUN_TEST(test_flat_area_stays_flat);
    RUN_TEST(test_scale_invariant);
    RUN_TEST(test_increases_contrast);
    std::printf("All dehaze tests passed.\n");
    return 0;
}
