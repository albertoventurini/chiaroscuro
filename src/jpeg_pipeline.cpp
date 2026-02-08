#include "raw_mono/jpeg_pipeline.h"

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
        if (contrast != 0.0f) {
            float k = contrast * 5.0f;
            // Sigmoid centred at 0.5
            float s = 1.0f / (1.0f + std::exp(-k * (y - 0.5f)));
            // Renormalise: sigmoid(0) and sigmoid(1) aren't exactly 0 and 1
            float s0 = 1.0f / (1.0f + std::exp(-k * (0.0f - 0.5f)));
            float s1 = 1.0f / (1.0f + std::exp(-k * (1.0f - 0.5f)));
            y = (s - s0) / (s1 - s0);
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

// ── Gaussian blur utility ────────────────────────────────────────────────
//
// Two implementations selected automatically:
//   - Small sigma (<3): direct separable Gaussian convolution with
//     truncated kernel (radius = ceil(3 * sigma)).
//   - Large sigma (>=3): 3-pass iterated box blur (approximates Gaussian).
//
// Both use mirror-boundary (reflect at edges) to avoid dark borders.

// Mirror-reflect a coordinate into [0, size-1].
// Handles arbitrary out-of-range values safely.
static inline int mirror(int pos, int size)
{
    if (size <= 1) return 0;
    if (pos < 0) pos = -pos;
    if (pos >= size) pos = 2 * (size - 1) - pos;
    // Safety clamp for very large offsets relative to image size
    return std::clamp(pos, 0, size - 1);
}

// Direct separable Gaussian convolution — horizontal pass
static void gaussian_blur_h(const float* src, float* dst, int w, int h,
                            const float* kernel, int radius)
{
    for (int y = 0; y < h; ++y) {
        const float* row = src + y * w;
        float* out = dst + y * w;
        for (int x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += row[mirror(x + k, w)] * kernel[k + radius];
            out[x] = sum;
        }
    }
}

// Direct separable Gaussian convolution — vertical pass
static void gaussian_blur_v(const float* src, float* dst, int w, int h,
                            const float* kernel, int radius)
{
    for (int y = 0; y < h; ++y) {
        float* out = dst + y * w;
        for (int x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += src[mirror(y + k, h) * w + x] * kernel[k + radius];
            out[x] = sum;
        }
    }
}

// Box blur — horizontal pass (running sum with mirror boundary)
static void box_blur_h(const float* src, float* dst, int w, int h, int box_r)
{
    float inv = 1.0f / (2 * box_r + 1);
    for (int y = 0; y < h; ++y) {
        const float* row = src + y * w;
        float* out = dst + y * w;

        auto rd = [&](int x) -> float { return row[mirror(x, w)]; };

        // Initial sum for x=0
        float sum = 0.0f;
        for (int k = -box_r; k <= box_r; ++k)
            sum += rd(k);
        out[0] = sum * inv;

        for (int x = 1; x < w; ++x) {
            sum += rd(x + box_r) - rd(x - box_r - 1);
            out[x] = sum * inv;
        }
    }
}

// Box blur — vertical pass (running sum with mirror boundary)
static void box_blur_v(const float* src, float* dst, int w, int h, int box_r)
{
    float inv = 1.0f / (2 * box_r + 1);
    for (int x = 0; x < w; ++x) {
        auto rd = [&](int y) -> float { return src[mirror(y, h) * w + x]; };

        // Initial sum for y=0
        float sum = 0.0f;
        for (int k = -box_r; k <= box_r; ++k)
            sum += rd(k);
        dst[0 * w + x] = sum * inv;

        for (int y = 1; y < h; ++y) {
            sum += rd(y + box_r) - rd(y - box_r - 1);
            dst[y * w + x] = sum * inv;
        }
    }
}

void gaussian_blur(const float* src, float* dst, int w, int h, float sigma)
{
    if (sigma < 0.1f) {
        // Essentially no blur — copy src to dst
        std::copy(src, src + w * h, dst);
        return;
    }

    if (sigma < 3.0f) {
        // Direct separable Gaussian convolution
        int radius = static_cast<int>(std::ceil(3.0f * sigma));
        if (radius < 1) radius = 1;

        int ksize = 2 * radius + 1;
        std::vector<float> kernel(ksize);
        float ksum = 0.0f;
        for (int i = 0; i < ksize; ++i) {
            float d = static_cast<float>(i - radius);
            kernel[i] = std::exp(-0.5f * (d * d) / (sigma * sigma));
            ksum += kernel[i];
        }
        for (int i = 0; i < ksize; ++i)
            kernel[i] /= ksum;

        // Horizontal pass: src → dst
        // Vertical pass: dst → tmp → copy back to dst
        std::vector<float> tmp(w * h);
        gaussian_blur_h(src, tmp.data(), w, h, kernel.data(), radius);
        gaussian_blur_v(tmp.data(), dst, w, h, kernel.data(), radius);
    } else {
        // 3-pass iterated box blur (approximates Gaussian)
        // Box widths from: W = sqrt(12 * sigma^2 / n + 1), n=3 passes
        float sigma2 = sigma * sigma;
        float w_ideal = std::sqrt(12.0f * sigma2 / 3.0f + 1.0f);
        int wl = static_cast<int>(std::floor(w_ideal));
        if (wl % 2 == 0) wl--;  // must be odd
        if (wl < 1) wl = 1;
        int wu = wl + 2;

        // How many passes use wl vs wu to best approximate sigma
        float m_ideal = (12.0f * sigma2
                         - 3.0f * static_cast<float>(wl * wl)
                         - 12.0f * static_cast<float>(wl) - 9.0f)
                        / (-4.0f * static_cast<float>(wl) - 4.0f);
        int m = static_cast<int>(std::round(m_ideal));
        if (m < 0) m = 0;
        if (m > 3) m = 3;

        int box_sizes[3];
        for (int i = 0; i < 3; ++i)
            box_sizes[i] = (i < m) ? wl : wu;

        std::vector<float> tmp(w * h);

        // Pass 1: src → dst (via tmp)
        box_blur_h(src, tmp.data(), w, h, box_sizes[0] / 2);
        box_blur_v(tmp.data(), dst, w, h, box_sizes[0] / 2);

        // Pass 2: dst → tmp → dst
        box_blur_h(dst, tmp.data(), w, h, box_sizes[1] / 2);
        box_blur_v(tmp.data(), dst, w, h, box_sizes[1] / 2);

        // Pass 3: dst → tmp → dst
        box_blur_h(dst, tmp.data(), w, h, box_sizes[2] / 2);
        box_blur_v(tmp.data(), dst, w, h, box_sizes[2] / 2);
    }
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
