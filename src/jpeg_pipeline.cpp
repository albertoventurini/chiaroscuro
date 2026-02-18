#include "raw_mono/jpeg_pipeline.h"
#include "raw_mono/gaussian_blur.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <jpeglib.h>

namespace raw_mono {

// ── Hable filmic tone mapping ───────────────────────────────────────────
//
// John Hable's Uncharted 2 filmic operator, parameterised via ToneCurve.
// The operator is:
//
//   f(x) = ((x*(A*x + C*B) + D*E) / (x*(A*x + B) + D*F)) - E/F
//
// where:
//   A = shoulder strength   B = linear strength
//   C = linear angle        D = toe strength
//   E = toe numerator       F = toe denominator
//
// The ToneCurve struct parameters map to these coefficients:
//   A ← shoulder_strength  (scaled to [0.05, 0.50])
//   B ← gamma              (scaled to [0.30, 0.70])
//   C   fixed at 0.10
//   D ← toe_strength       (scaled to [0.05, 0.40])
//   E ← toe_length         (controls toe shape, [0.01, 0.04])
//   F ← 1 - toe_length     (controls toe denominator, [0.10, 0.50])
//
// The curve maps [0, ∞) → [0, 1) and is normalised so that
// f(white_level) → 1.0.

static float hable_partial(float x,
                           float A, float B, float C,
                           float D, float E, float F)
{
    return ((x * (A * x + C * B) + D * E) /
            (x * (A * x + B) + D * F)) - E / F;
}

static void build_tone_lut(float* lut, int size,
                           const ToneCurve& tc,
                           float white_level,
                           float black_point,
                           float white_point,
                           float contrast)
{
    // Map ToneCurve parameters to Hable coefficients
    float A = 0.05f + tc.shoulder_strength * 0.45f;   // [0.05, 0.50]
    float B = 0.30f + (tc.gamma - 0.5f) * 0.40f;      // gamma=1 → B=0.50
    B = std::clamp(B, 0.20f, 0.80f);
    float C = 0.10f;
    float D = 0.05f + tc.toe_strength * 0.35f;        // [0.05, 0.40]
    float E = 0.01f + tc.toe_length * 0.03f;           // [0.01, 0.04]
    float F = 0.10f + (1.0f - tc.toe_length) * 0.40f; // [0.10, 0.50]

    // Shoulder length affects the white point used for normalisation.
    // A shorter shoulder means the curve reaches its maximum sooner,
    // compressing highlights more aggressively.
    float curve_white = 1.0f + tc.shoulder_length * 10.0f; // input mapped to 1.0

    float denom = hable_partial(curve_white, A, B, C, D, E, F);
    if (denom < 1e-6f) denom = 1e-6f;

    for (int i = 0; i < size; ++i) {
        // Map LUT index to scene-referred linear value
        float x = (static_cast<float>(i) / (size - 1)) * white_level;

        // Normalise input so that white_level maps to curve_white
        float xn = (x / white_level) * curve_white;

        // Apply Hable filmic
        float y = hable_partial(xn, A, B, C, D, E, F) / denom;

        // Apply gamma
        if (tc.gamma != 1.0f && y > 0.0f)
            y = std::pow(y, 1.0f / tc.gamma);

        // Apply additional contrast (centred S-curve via sigmoid)
        // contrast > 0: S-curve (increase contrast, like N+ development)
        // contrast < 0: inverse S-curve (decrease contrast, like N-)
        if (contrast != 0.0f) {
            float k = std::abs(contrast) * 5.0f;
            // Compute S-curve using |k| (always a contrast increase)
            float s = 1.0f / (1.0f + std::exp(-k * (y - 0.5f)));
            float s0 = 1.0f / (1.0f + std::exp(-k * (0.0f - 0.5f)));
            float s1 = 1.0f / (1.0f + std::exp(-k * (1.0f - 0.5f)));
            float y_scurve = (s - s0) / (s1 - s0);
            if (contrast > 0.0f)
                y = y_scurve;                // S-curve: increase contrast
            else
                y = y + (y - y_scurve);      // mirror across identity: decrease
        }

        // Apply black/white point mapping
        y = black_point + y * (white_point - black_point);

        // Clamp
        y = std::clamp(y, 0.0f, 1.0f);

        lut[i] = y;
    }
}

void apply_tone_curve(MonoImage& img, const ToneCurve& curve,
                      float black_point, float white_point,
                      float contrast)
{
    constexpr int LUT_SIZE = 65536;
    std::vector<float> lut(LUT_SIZE);

    build_tone_lut(lut.data(), LUT_SIZE, curve,
                   img.white_level, black_point, white_point, contrast);

    float scale = (LUT_SIZE - 1) / img.white_level;

    for (float& px : img.data) {
        // Map pixel value to LUT index
        float idx_f = px * scale;

        // Clamp to LUT range
        if (idx_f <= 0.0f) {
            px = lut[0];
            continue;
        }
        if (idx_f >= LUT_SIZE - 1) {
            px = lut[LUT_SIZE - 1];
            continue;
        }

        // Linear interpolation between adjacent LUT entries
        int idx = static_cast<int>(idx_f);
        float frac = idx_f - idx;
        px = lut[idx] + frac * (lut[idx + 1] - lut[idx]);
    }

    // Image is now display-referred [0, 1]
    img.white_level = 1.0f;
}

// ── Local contrast / clarity ────────────────────────────────────────────

void apply_clarity(MonoImage& img, float amount, float radius)
{
    if (amount == 0.0f)
        return;

    int n = img.width * img.height;
    std::vector<float> blurred(n);
    gaussian_blur(img.data.data(), blurred.data(), img.width, img.height, radius);

    for (int i = 0; i < n; ++i) {
        float detail = img.data[i] - blurred[i];
        img.data[i] = std::clamp(img.data[i] + amount * detail, 0.0f, 1.0f);
    }
}

// ── sRGB gamma encoding ─────────────────────────────────────────────────

static float srgb_transfer(float x)
{
    if (x <= 0.0031308f)
        return 12.92f * x;
    else
        return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

void apply_srgb_gamma(MonoImage& img)
{
    // Build LUT for [0, 1] → [0, 1]
    constexpr int LUT_SIZE = 4096;
    float lut[LUT_SIZE];
    for (int i = 0; i < LUT_SIZE; ++i) {
        float x = static_cast<float>(i) / (LUT_SIZE - 1);
        lut[i] = srgb_transfer(x);
    }

    float scale = LUT_SIZE - 1;

    for (float& px : img.data) {
        float idx_f = std::clamp(px, 0.0f, 1.0f) * scale;
        int idx = static_cast<int>(idx_f);
        if (idx >= LUT_SIZE - 1) {
            px = lut[LUT_SIZE - 1];
        } else {
            float frac = idx_f - idx;
            px = lut[idx] + frac * (lut[idx + 1] - lut[idx]);
        }
    }
}

// ── JPEG writer ─────────────────────────────────────────────────────────

void write_jpeg(const char* path, const MonoImage& img, int quality)
{
    FILE* fp = std::fopen(path, "wb");
    if (!fp)
        throw std::runtime_error(
            std::string("cannot open JPEG output file: ") + path);

    struct jpeg_compress_struct cinfo;
    struct jpeg_error_mgr jerr;

    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, fp);

    cinfo.image_width  = img.width;
    cinfo.image_height = img.height;
    cinfo.input_components = 1;
    cinfo.in_color_space = JCS_GRAYSCALE;

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);
    cinfo.optimize_coding = TRUE;

    jpeg_start_compress(&cinfo, TRUE);

    // Convert and write one row at a time
    std::vector<uint8_t> row(img.width);

    for (int y = 0; y < img.height; ++y) {
        const float* src = img.data.data() + y * img.width;
        for (int x = 0; x < img.width; ++x) {
            float v = std::clamp(src[x], 0.0f, 1.0f) * 255.0f + 0.5f;
            row[x] = static_cast<uint8_t>(v);
        }
        JSAMPROW row_ptr = row.data();
        jpeg_write_scanlines(&cinfo, &row_ptr, 1);
    }

    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    std::fclose(fp);
}

} // namespace raw_mono
