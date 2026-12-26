#include "raw_mono/geometry.h"
#include "display_processing.h"

#include <cassert>
#include <cmath>
#include <cstdio>

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    name(); \
    std::printf(" OK\n"); \
} while(0)

// --- GeometryParams basics ---

static void test_identity_defaults() {
    raw_mono::GeometryParams g;
    assert(g.is_identity());
    assert(g.rotation == 0.0f);
    assert(g.perspective_v == 0.0f);
    assert(g.perspective_h == 0.0f);
}

static void test_non_identity() {
    raw_mono::GeometryParams g;
    g.rotation = 5.0f;
    assert(!g.is_identity());
}

static void test_equality() {
    raw_mono::GeometryParams a, b;
    assert(a == b);
    a.rotation = 1.0f;
    assert(a != b);
    b.rotation = 1.0f;
    assert(a == b);
}

// --- Homography ---

static void test_identity_homography() {
    raw_mono::GeometryParams g;
    float mat[3][3];
    raw_mono::build_inverse_homography(g, 100, 80, mat);
    // Should be identity matrix
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float expected = (i == j) ? 1.0f : 0.0f;
            assert(std::fabs(mat[i][j] - expected) < 1e-5f);
        }
}

static void test_rotation_homography_centre_fixed() {
    // Rotation should keep the centre (0.5, 0.5) mapped to itself
    raw_mono::GeometryParams g;
    g.rotation = 15.0f;
    float inv[3][3];
    raw_mono::build_inverse_homography(g, 100, 80, inv);

    // Apply inv to (0.5, 0.5) in centred coords: (0, 0)
    float sw = inv[2][0] * 0.0f + inv[2][1] * 0.0f + inv[2][2];
    float su = (inv[0][0] * 0.0f + inv[0][1] * 0.0f + inv[0][2]) / sw + 0.5f;
    float sv = (inv[1][0] * 0.0f + inv[1][1] * 0.0f + inv[1][2]) / sw + 0.5f;
    assert(std::fabs(su - 0.5f) < 1e-5f);
    assert(std::fabs(sv - 0.5f) < 1e-5f);
}

// --- Mono warp ---

static raw_mono::MonoImage make_test_mono(int w, int h) {
    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = 1.0f;
    img.data.resize(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = static_cast<float>(x + y * w) / (w * h);
    return img;
}

static void test_mono_identity_noop() {
    auto img = make_test_mono(64, 48);
    auto original = img.data;
    raw_mono::GeometryParams g;
    raw_mono::apply_geometry(img, g);
    assert(img.data == original);
    assert(img.width == 64);
    assert(img.height == 48);
}

static void test_mono_dimensions_preserved() {
    auto img = make_test_mono(100, 80);
    raw_mono::GeometryParams g;
    g.rotation = 10.0f;
    raw_mono::apply_geometry(img, g);
    assert(img.width == 100);
    assert(img.height == 80);
    assert(img.data.size() == 100 * 80);
}

static void test_mono_rotation_black_borders() {
    // A rotated image should have black (0.0) pixels in corners
    auto img = make_test_mono(100, 100);
    // Fill with 1.0 so we can detect black easily
    for (auto& v : img.data) v = 1.0f;

    raw_mono::GeometryParams g;
    g.rotation = 30.0f;
    raw_mono::apply_geometry(img, g);

    // Corner pixel (0,0) should be black
    assert(img.data[0] < 0.01f);
    // Centre should still be ~1.0
    assert(img.data[50 * 100 + 50] > 0.9f);
}

static void test_mono_180_rotation() {
    // 180-degree rotation: pixel at (x, y) should come from (w-1-x, h-1-y)
    // Due to interpolation, test with a uniform gradient
    int w = 32, h = 32;
    auto img = make_test_mono(w, h);

    // Create a known pattern: value = normalised x
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = static_cast<float>(x) / (w - 1);

    raw_mono::GeometryParams g;
    g.rotation = 180.0f;
    auto rotated = img;
    raw_mono::apply_geometry(rotated, g);

    // After 180° rotation, the gradient should be reversed (approximately)
    // Check centre row where boundary effects are minimal
    int cy = h / 2;
    float left_val = rotated.data[cy * w + w / 4];
    float right_val = rotated.data[cy * w + 3 * w / 4];
    assert(left_val > right_val);  // gradient is reversed
}

// --- RGB warp ---

static void test_rgb_identity_noop() {
    raw_mono::DemosaicRgbImage rgb;
    rgb.width = 32;
    rgb.height = 24;
    rgb.white_level = 1.0f;
    rgb.data.resize(32 * 24 * 3, 0.5f);
    auto original = rgb.data;

    raw_mono::GeometryParams g;
    raw_mono::apply_geometry(rgb, g);
    assert(rgb.data == original);
}

static void test_rgb_dimensions_preserved() {
    raw_mono::DemosaicRgbImage rgb;
    rgb.width = 64;
    rgb.height = 48;
    rgb.white_level = 1.0f;
    rgb.data.resize(64 * 48 * 3, 0.5f);

    raw_mono::GeometryParams g;
    g.perspective_v = 30.0f;
    raw_mono::apply_geometry(rgb, g);
    assert(rgb.width == 64);
    assert(rgb.height == 48);
    assert(rgb.data.size() == 64 * 48 * 3);
}

static void test_mono_rgb_consistency() {
    // Same rotation on a mono image should match the green channel of
    // an RGB image where R=G=B=mono_value
    int w = 32, h = 32;
    auto mono = make_test_mono(w, h);

    raw_mono::DemosaicRgbImage rgb;
    rgb.width = w;
    rgb.height = h;
    rgb.white_level = 1.0f;
    rgb.data.resize(w * h * 3);
    for (int i = 0; i < w * h; ++i) {
        rgb.data[i * 3 + 0] = mono.data[i];
        rgb.data[i * 3 + 1] = mono.data[i];
        rgb.data[i * 3 + 2] = mono.data[i];
    }

    raw_mono::GeometryParams g;
    g.rotation = 7.0f;
    g.perspective_v = 20.0f;
    raw_mono::apply_geometry(mono, g);
    raw_mono::apply_geometry(rgb, g);

    // Compare mono vs green channel of RGB
    float max_diff = 0.0f;
    for (int i = 0; i < w * h; ++i) {
        float diff = std::fabs(mono.data[i] - rgb.data[i * 3 + 1]);
        max_diff = std::max(max_diff, diff);
    }
    assert(max_diff < 1e-5f);
}

// --- Rotation round-trip ---

static void test_rotation_roundtrip_psnr() {
    // Rotate +5 then -5 and check PSNR > 30 dB
    int w = 64, h = 64;
    auto original = make_test_mono(w, h);
    auto img = original;

    raw_mono::GeometryParams g1;
    g1.rotation = 5.0f;
    raw_mono::apply_geometry(img, g1);

    raw_mono::GeometryParams g2;
    g2.rotation = -5.0f;
    raw_mono::apply_geometry(img, g2);

    // Compute MSE over inner region (avoid border artefacts)
    int margin = 10;
    double mse = 0.0;
    int count = 0;
    for (int y = margin; y < h - margin; ++y) {
        for (int x = margin; x < w - margin; ++x) {
            float diff = img.data[y * w + x] - original.data[y * w + x];
            mse += diff * diff;
            ++count;
        }
    }
    mse /= count;
    double psnr = -10.0 * std::log10(mse + 1e-10);
    std::printf("(PSNR=%.1fdB) ", psnr);
    assert(psnr > 30.0);
}

// --- Perspective ---

static void test_perspective_v_symmetry() {
    // perspective_v = +50 and -50 should produce results related by vertical flip.
    // Check multiple columns (not just centre) to verify the effect is on the
    // correct axis — the y-dependent projective term must vary with y, not x.
    //
    // The flip relation only holds for a vertically symmetric source, so this
    // test uses its own image: symmetric in y about the centre, and varying in
    // x so that off-centre columns see the projective x-scaling.  (The plain
    // make_test_mono ramp is not symmetric in y.)
    int w = 32, h = 32;
    raw_mono::MonoImage img_pos;
    img_pos.width = w;
    img_pos.height = h;
    img_pos.white_level = 1.0f;
    img_pos.data.resize(static_cast<size_t>(w) * h);
    const float yc = (h - 1) * 0.5f;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img_pos.data[y * w + x] = 0.5f * x / w + std::fabs(y - yc) / h;
    const auto img_orig = img_pos;
    auto img_neg = img_pos;

    raw_mono::GeometryParams gp, gn;
    gp.perspective_v = 50.0f;
    gn.perspective_v = -50.0f;
    raw_mono::apply_geometry(img_pos, gp);
    raw_mono::apply_geometry(img_neg, gn);

    // Check symmetry across several columns including off-centre ones
    int cols[] = { w / 4, w / 2, 3 * w / 4 };
    for (int cx : cols) {
        float max_diff = 0.0f;
        for (int y = 4; y < h - 4; ++y) {
            float diff = std::fabs(img_pos.data[y * w + cx]
                                 - img_neg.data[(h - 1 - y) * w + cx]);
            max_diff = std::max(max_diff, diff);
        }
        assert(max_diff < 1e-4f);  // exact up to float rounding
    }

    // Verify that perspective_v actually changes pixels along the vertical axis:
    // At the top and bottom rows, the image should differ from the original.
    bool has_vertical_effect = false;
    for (int x = 4; x < w - 4; ++x) {
        if (std::fabs(img_pos.data[2 * w + x] - img_orig.data[2 * w + x]) > 0.01f) {
            has_vertical_effect = true;
            break;
        }
    }
    assert(has_vertical_effect);
}

// --- Boundary handling ---

static void test_boundary_black() {
    // Large rotation should produce black pixels at edges
    int w = 64, h = 64;
    auto img = make_test_mono(w, h);
    for (auto& v : img.data) v = 1.0f;

    raw_mono::GeometryParams g;
    g.rotation = 40.0f;
    raw_mono::apply_geometry(img, g);

    // Top-left corner should be black
    assert(img.data[0] < 0.01f);
    // Top-right corner should be black
    assert(img.data[w - 1] < 0.01f);
}

// --- Auto-inscribed crop ---

// Lanczos-3 rings next to strong edges; beside a highlight far above the
// background its negative lobes used to pull pixels below zero (black dots
// in the output).  Inside the image, the warp must stay within the range
// of its neighbourhood.
static void test_no_ringing_beside_highlights() {
    const int w = 64, h = 64;
    raw_mono::MonoImage img;
    img.width = w; img.height = h; img.white_level = 1.0f;
    img.data.assign(static_cast<size_t>(w) * h, 0.1f);
    for (int y = 30; y < 33; ++y)
        for (int x = 30; x < 33; ++x)
            img.data[y * w + x] = 20.0f;   // specular highlight, unclipped
    raw_mono::GeometryParams g;
    g.rotation = 3.0f;
    raw_mono::apply_geometry(img, g);
    for (int y = 16; y < 48; ++y)
        for (int x = 16; x < 48; ++x) {
            float v = img.data[y * w + x];
            assert(v >= 0.1f - 1e-5f && v <= 20.0f + 1e-4f);
        }
}

static void test_auto_crop_identity() {
    raw_mono::GeometryParams g;
    auto crop = raw_mono::auto_inscribed_crop(100, 100, g);
    assert(crop.is_full());
}

static void test_auto_crop_small_rotation() {
    raw_mono::GeometryParams g;
    g.rotation = 5.0f;
    auto crop = raw_mono::auto_inscribed_crop(1000, 800, g);
    // Should be smaller than full
    assert(crop.left > 0.0f);
    assert(crop.top > 0.0f);
    assert(crop.right < 1.0f);
    assert(crop.bottom < 1.0f);
    // Should be centred
    assert(std::fabs((crop.left + crop.right) / 2.0f - 0.5f) < 1e-3f);
    assert(std::fabs((crop.top + crop.bottom) / 2.0f - 0.5f) < 1e-3f);
}

static void test_auto_crop_symmetric() {
    // Positive and negative rotation should give the same crop
    raw_mono::GeometryParams gp, gn;
    gp.rotation = 10.0f;
    gn.rotation = -10.0f;
    auto crop_pos = raw_mono::auto_inscribed_crop(100, 80, gp);
    auto crop_neg = raw_mono::auto_inscribed_crop(100, 80, gn);
    assert(std::fabs(crop_pos.left - crop_neg.left) < 1e-3f);
    assert(std::fabs(crop_pos.top - crop_neg.top) < 1e-3f);
    assert(std::fabs(crop_pos.right - crop_neg.right) < 1e-3f);
    assert(std::fabs(crop_pos.bottom - crop_neg.bottom) < 1e-3f);
}

static void test_auto_crop_perspective() {
    raw_mono::GeometryParams g;
    g.perspective_v = 50.0f;
    auto crop = raw_mono::auto_inscribed_crop(100, 80, g);
    // Should be smaller than full
    assert(crop.left > 0.0f || crop.top > 0.0f
        || crop.right < 1.0f || crop.bottom < 1.0f);
}

static void test_sampler_matches_warp() {
    using namespace raw_mono;
    MonoImage img;
    img.width = 90; img.height = 60; img.white_level = 1.0f;
    img.data.resize(90 * 60);
    for (int i = 0; i < 90 * 60; ++i)
        img.data[i] = 0.5f + 0.5f * std::sin(i * 0.37f) * std::cos(i * 0.011f);
    GeometryParams tilted;
    tilted.rotation = 7.0f; tilted.perspective_v = 60.0f; tilted.perspective_h = -30.0f;
    for (const GeometryParams& g : {GeometryParams{}, tilted}) {
        MonoImage sharp = img, quick = img;
        apply_geometry(sharp, g);
        apply_geometry_bilinear(quick, g);
        const WarpSampler s(img.data.data(), 90, 60, g);
        const WarpSampler q(img.data.data(), 90, 60, g, WarpQuality::bilinear);
        for (int y = 0; y < 60; ++y)
            for (int x = 0; x < 90; ++x) {
                assert(s.at(x, y) == sharp.data[y * 90 + x]);
                assert(q.at(x, y) == quick.data[y * 90 + x]);
            }
    }
}

int main() {
    std::printf("test_geometry:\n");

    RUN_TEST(test_identity_defaults);
    RUN_TEST(test_no_ringing_beside_highlights);
    RUN_TEST(test_non_identity);
    RUN_TEST(test_equality);

    RUN_TEST(test_identity_homography);
    RUN_TEST(test_rotation_homography_centre_fixed);

    RUN_TEST(test_mono_identity_noop);
    RUN_TEST(test_mono_dimensions_preserved);
    RUN_TEST(test_mono_rotation_black_borders);
    RUN_TEST(test_mono_180_rotation);

    RUN_TEST(test_rgb_identity_noop);
    RUN_TEST(test_rgb_dimensions_preserved);
    RUN_TEST(test_mono_rgb_consistency);

    RUN_TEST(test_rotation_roundtrip_psnr);
    RUN_TEST(test_perspective_v_symmetry);
    RUN_TEST(test_boundary_black);
    RUN_TEST(test_sampler_matches_warp);

    RUN_TEST(test_auto_crop_identity);
    RUN_TEST(test_auto_crop_small_rotation);
    RUN_TEST(test_auto_crop_symmetric);
    RUN_TEST(test_auto_crop_perspective);

    std::printf("All geometry tests passed.\n");
    return 0;
}
