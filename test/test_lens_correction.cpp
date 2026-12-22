// Lens correction: the warp must sample where one lensfun pass says.
//
// A ramp image (value = source coordinate) read back after correction gives
// the source position of every output pixel exactly, since Lanczos-3 with
// normalised weights reproduces linear functions.  Uses the lensfun
// database entry for the E-M10 sample (Lumix 14-140 at 14 mm, f/8); the
// test is skipped if the database lacks it.  A line grid checks the
// anti-ringing clamp.

#include "raw_mono/lens_correction.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    auto t0_ = std::chrono::steady_clock::now(); \
    name(); \
    std::printf(" OK (%.1f s)\n", std::chrono::duration<double>( \
        std::chrono::steady_clock::now() - t0_).count()); \
} while(0)

using raw_mono::DemosaicRgbImage;

namespace {

constexpr int W = 4640, H = 3472;   // E-M10 frame
const char* kMake = "Olympus";
const char* kModel = "E-M10";
const char* kLensModel = "LUMIX G VARIO 14-140/F3.5-5.6";

// axis 0: every channel holds x; axis 1: every channel holds y.
DemosaicRgbImage corrected_ramp(int axis)
{
    DemosaicRgbImage img;
    img.width = W;
    img.height = H;
    img.white_level = 65535.0f;
    img.data.resize(static_cast<size_t>(W) * H * 3);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c)
                img.data[(static_cast<size_t>(y) * W + x) * 3 + c] =
                    static_cast<float>(axis == 0 ? x : y);
    auto r = raw_mono::apply_lens_correction(img, kMake, kModel, "", kLensModel,
                                             14.0f, 8.0f);
    assert(r.profile_found);
    return img;
}

float at(const DemosaicRgbImage& img, int x, int y, int c)
{
    return img.data[(static_cast<size_t>(y) * W + x) * 3 + c];
}

DemosaicRgbImage& ramp_x() { static DemosaicRgbImage i = corrected_ramp(0); return i; }
DemosaicRgbImage& ramp_y() { static DemosaicRgbImage i = corrected_ramp(1); return i; }

// Green source positions, from one lensfun pass with the auto scale
// (1.002) applied.  Applied twice, (0, 0) sampled (226, 169); without the
// scale, (123.3, 92.2), and the middle of the top edge y = -0.21.
void test_single_pass_with_auto_scale()
{
    const auto& X = ramp_x();
    const auto& Y = ramp_y();
    struct P { int x, y; float sx, sy; };
    const P pts[] = {
        {0, 0, 127.15f, 95.14f},
        {W - 1, H - 1, 4511.85f, 3375.86f},
        {0, H / 2, 68.47f, 1735.99f},
        {W / 2, 0, 2320.00f, 2.97f},
    };
    for (const auto& p : pts) {
        float sx = at(X, p.x, p.y, 1), sy = at(Y, p.x, p.y, 1);
        if (std::fabs(sx - p.sx) > 0.05f || std::fabs(sy - p.sy) > 0.05f) {
            std::printf("\n  (%d,%d): G from (%.2f, %.2f), expected (%.2f, %.2f)\n",
                        p.x, p.y, sx, sy, p.sx, p.sy);
            std::fflush(stdout);
            assert(false);
        }
    }
}

// TCA: red and blue sample slightly outward of green in the corner
// (B-G -0.95 px at the top-left, R-G -0.19 px); twice would be ~-1.8.
void test_tca_once()
{
    const auto& X = ramp_x();
    float g = at(X, 0, 0, 1);
    float dr = at(X, 0, 0, 0) - g, db = at(X, 0, 0, 2) - g;
    assert(dr < -0.15f && dr > -0.25f);
    assert(db < -0.85f && db > -1.05f);
}

// Distortion is symmetric about the centre for this profile, so mirrored
// pixels must sample mirrored positions.  Row-wise lensfun calls broke this
// by up to 0.35 px (x drifts along the row).
void test_no_drift_along_rows()
{
    const auto& X = ramp_x();
    float worst = 0.0f;
    for (int y = 0; y < H; y += 97)
        for (int x = 0; x < W / 2; x += 31) {
            float a = at(X, x, y, 1), b = at(X, W - 1 - x, y, 1);
            worst = std::fmax(worst, std::fabs(a + b - (W - 1)));
        }
    if (worst > 0.05f) {
        std::printf("\n  mirror asymmetry %.3f px\n", worst);
        std::fflush(stdout);
        assert(false);
    }
}

// Ringing: bright one-pixel lines on a dark background.  Lanczos-3 alone
// undershoots beside them (and overshoots on them); the anti-ringing clamp
// keeps every output within the source range.
void test_no_ringing()
{
    DemosaicRgbImage img;
    img.width = W;
    img.height = H;
    img.white_level = 65535.0f;
    img.data.resize(static_cast<size_t>(W) * H * 3);
    const float lo = 10.0f, hi = 1000.0f;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c)
                img.data[(static_cast<size_t>(y) * W + x) * 3 + c] =
                    (x % 97 == 0 || y % 89 == 0) ? hi : lo;
    auto r = raw_mono::apply_lens_correction(img, kMake, kModel, "", kLensModel,
                                             14.0f, 8.0f);
    assert(r.profile_found);
    float mn = hi, mx = lo;
    for (float v : img.data) {
        mn = std::fmin(mn, v);
        mx = std::fmax(mx, v);
    }
    if (mn < lo || mx > hi) {
        std::printf("\n  output range [%.2f, %.2f], source [%.0f, %.0f]\n", mn, mx, lo, hi);
        std::fflush(stdout);
        assert(false);
    }
}

} // namespace

// BUGS.md Bug 8: with no lens name, only a fixed-lens camera identifies
// its lens; an interchangeable-lens body must get no profile, and neither
// may a photo with no focal length.
static void test_unknown_lens_has_no_profile()
{
    using raw_mono::find_lens_profile;
    assert(!find_lens_profile("OLYMPUS IMAGING CORP.", "E-M10", "", "", 25.0f, 4.0f).profile_found);
    assert(!find_lens_profile("OLYMPUS IMAGING CORP.", "E-M10", "", "", 0.0f, 0.0f).profile_found);
    assert(find_lens_profile("OLYMPUS IMAGING CORP.", "E-M10", "",
                             "LUMIX G VARIO 14-140/F3.5-5.6", 14.0f, 8.0f).profile_found);
    assert(!find_lens_profile("OLYMPUS IMAGING CORP.", "E-M10", "",
                              "LUMIX G VARIO 14-140/F3.5-5.6", 0.0f, 0.0f).profile_found);
    // Compacts carry no lens name but have exactly one lens.
    assert(find_lens_profile("Canon", "Canon PowerShot G16", "", "", 8.9f, 6.3f).profile_found);
    assert(find_lens_profile("FUJIFILM", "XF10", "", "", 18.5f, 9.0f).profile_found);
}

int main()
{
    std::printf("test_lens_correction\n");
    auto probe = raw_mono::find_lens_profile(kMake, kModel, "", kLensModel, 14.0f, 8.0f);
    if (!probe.profile_found) {
        std::printf("  skipped: no lensfun profile (or built without lensfun)\n");
        return 0;
    }
    RUN_TEST(test_unknown_lens_has_no_profile);
    RUN_TEST(test_single_pass_with_auto_scale);
    RUN_TEST(test_tca_once);
    RUN_TEST(test_no_drift_along_rows);
    RUN_TEST(test_no_ringing);
    std::printf("All lens correction tests passed.\n");
    return 0;
}
