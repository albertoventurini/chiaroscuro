#include "raw_mono/jpeg_pipeline.h"
#include "raw_mono/gaussian_blur.h"
#include "raw_mono/local_laplacian.h"
#include "mask_composite.h"
#include "pyramid.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <jpeglib.h>

namespace raw_mono {

// ── Fritsch-Carlson monotone cubic Hermite interpolation ────────────────
//
// Builds a 65536-entry LUT from N (input, output) control points.
// Guarantees monotonicity using the Fritsch-Carlson method (1980).

void build_tone_lut(float* lut, int size,
                    const float* xi, const float* yi, int n,
                    float black_point, float white_point)
{
    // Compute secants (delta_k = (y_{k+1} - y_k) / (x_{k+1} - x_k))
    float delta[ToneCurve::MAX_POINTS];  // n-1 intervals (MAX_POINTS > max n-1)
    for (int k = 0; k < n - 1; ++k) {
        float dx = xi[k + 1] - xi[k];
        delta[k] = (dx > 1e-12f) ? (yi[k + 1] - yi[k]) / dx : 0.0f;
    }

    // Initial tangent estimates (3-point formula)
    float m[ToneCurve::MAX_POINTS];
    m[0] = delta[0];
    for (int k = 1; k < n - 1; ++k)
        m[k] = (delta[k - 1] + delta[k]) * 0.5f;
    m[n - 1] = delta[n - 2];

    // Fritsch-Carlson monotonicity correction
    for (int k = 0; k < n - 1; ++k) {
        if (std::fabs(delta[k]) < 1e-12f) {
            // Flat segment: zero tangents at both endpoints
            m[k] = 0.0f;
            m[k + 1] = 0.0f;
        } else {
            float alpha = m[k] / delta[k];
            float beta  = m[k + 1] / delta[k];
            // Restrict to monotonicity region
            float r2 = alpha * alpha + beta * beta;
            if (r2 > 9.0f) {
                float tau = 3.0f / std::sqrt(r2);
                m[k]     = tau * alpha * delta[k];
                m[k + 1] = tau * beta  * delta[k];
            }
        }
    }

    // Evaluate cubic Hermite at each LUT entry
    float inv_size = 1.0f / (size - 1);
    int seg = 0;

    for (int i = 0; i < size; ++i) {
        float x = static_cast<float>(i) * inv_size;  // normalised [0, 1]

        // Advance to correct segment
        while (seg < n - 2 && x > xi[seg + 1])
            ++seg;

        float h = xi[seg + 1] - xi[seg];
        float t = (h > 1e-12f) ? (x - xi[seg]) / h : 0.0f;
        t = std::clamp(t, 0.0f, 1.0f);

        // Cubic Hermite basis
        float t2 = t * t;
        float t3 = t2 * t;
        float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
        float h10 = t3 - 2.0f * t2 + t;
        float h01 = -2.0f * t3 + 3.0f * t2;
        float h11 = t3 - t2;

        float y = h00 * yi[seg] + h10 * h * m[seg]
                + h01 * yi[seg + 1] + h11 * h * m[seg + 1];

        // Apply black/white point mapping
        y = black_point + y * (white_point - black_point);
        lut[i] = std::clamp(y, 0.0f, 1.0f);
    }
}

void build_tone_lut(float* lut, int size, const ToneCurve& curve,
                    float black_point, float white_point)
{
    float xi[ToneCurve::MAX_POINTS], yi[ToneCurve::MAX_POINTS];
    for (int i = 0; i < curve.num_points; ++i) {
        xi[i] = curve.points[i].input;
        yi[i] = curve.points[i].output;
    }
    build_tone_lut(lut, size, xi, yi, curve.num_points,
                   black_point, white_point);
}

void apply_tone_curve(MonoImage& img, const ToneCurve& curve,
                      float black_point, float white_point)
{
    constexpr int LUT_SIZE = 65536;
    std::vector<float> lut(LUT_SIZE);

    build_tone_lut(lut.data(), LUT_SIZE, curve, black_point, white_point);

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

// ── Region-based parametric offset (applied to LUT) ─────────────────────

void apply_region_offsets_to_lut(float* lut, int size, const ParametricAdjust& pa)
{
    // Fast path: no adjustments
    bool all_zero = true;
    for (int r = 0; r < NUM_REGIONS; ++r)
        if (pa[r] != 0.0f) { all_zero = false; break; }
    if (all_zero) return;

    // Precompute region centres in log domain (stops from zone V / 18%)
    float log_centres[NUM_REGIONS];
    for (int r = 0; r < NUM_REGIONS; ++r)
        log_centres[r] = std::log2(std::max(region_centres[r], 1e-6f) / 0.18f);

    constexpr float pi = 3.14159265358979f;
    float inv_size = 1.0f / (size - 1);

    for (int i = 0; i < size; ++i) {
        float x = static_cast<float>(i) * inv_size;
        float log_x = std::log2(std::max(x, 1e-6f) / 0.18f);

        float offset = 0.0f;
        for (int r = 0; r < NUM_REGIONS; ++r) {
            float dist = std::fabs(log_x - log_centres[r]) / region_half_width;
            if (dist < 1.0f) {
                // Raised cosine: 0.5 * (1 + cos(pi * dist))
                float weight = 0.5f * (1.0f + std::cos(pi * dist));
                offset += pa[r] * weight;
            }
        }

        // Apply offset in perceptual (sqrt) space so that equal slider
        // values produce roughly equal perceived brightness changes across
        // shadows and highlights.
        float y_perc = std::sqrt(lut[i]);
        y_perc = std::clamp(y_perc + offset, 0.0f, 1.0f);
        lut[i] = y_perc * y_perc;
    }

    // Forward monotonicity pass
    for (int i = 1; i < size; ++i)
        if (lut[i] < lut[i - 1])
            lut[i] = lut[i - 1];
}

// ── Tonal shift (tone-aware brightness) ──────────────────────────
//
// Single-slider control: positive lifts shadows, negative darkens highlights.
// Weight function peaks at y=1/3 (positive) or y=2/3 (negative), anchoring
// endpoints. Offset applied in perceptual (sqrt) space, like parametric
// regions.

void apply_tonal_shift_to_lut(float* lut, int size, float amount)
{
    if (amount == 0.0f) return;

    // K = 27/4 normalises each weight function so peak = 1.0
    constexpr float K = 27.0f / 4.0f;
    // Maximum perceptual-space offset at peak weight, amount = ±1
    constexpr float max_shift = 0.15f;

    for (int i = 0; i < size; ++i) {
        float y = lut[i];

        // Asymmetric weight: shadow-biased for positive, highlight-biased for negative
        float w = (amount > 0.0f)
            ? K * y * (1.0f - y) * (1.0f - y)   // peaks at y=1/3
            : K * y * y * (1.0f - y);            // peaks at y=2/3

        float y_perc = std::sqrt(y);
        y_perc = std::clamp(y_perc + amount * max_shift * w, 0.0f, 1.0f);
        lut[i] = y_perc * y_perc;
    }

    // Forward monotonicity enforcement
    for (int i = 1; i < size; ++i)
        if (lut[i] < lut[i - 1])
            lut[i] = lut[i - 1];
}

void apply_contrast_to_lut(float* lut, int size, float contrast)
{
    if (contrast == 0.0f) return;

    // Find pivot: LUT value at Zone V (18% of input range)
    int pivot_idx = static_cast<int>(0.18f * (size - 1));
    float pivot = lut[pivot_idx];
    float scale = 1.0f + contrast;

    for (int i = 0; i < size; ++i)
        lut[i] = std::clamp(pivot + (lut[i] - pivot) * scale, 0.0f, 1.0f);

    // Re-enforce monotonicity
    for (int i = 1; i < size; ++i)
        if (lut[i] < lut[i - 1])
            lut[i] = lut[i - 1];
}

void apply_soft_contrast_to_lut(float* lut, int size, float strength)
{
    if (strength == 0.0f) return;

    for (int i = 0; i < size; ++i) {
        float x = lut[i];
        lut[i] = std::clamp(x + strength * x * (1.0f - x) * (2.0f * x - 1.0f),
                             0.0f, 1.0f);
    }

    // Re-enforce monotonicity
    for (int i = 1; i < size; ++i)
        if (lut[i] < lut[i - 1])
            lut[i] = lut[i - 1];
}

void apply_tone_curve(MonoImage& img, const ToneCurve& curve,
                      const ParametricAdjust& pa, float contrast,
                      float black_point, float white_point,
                      float soft_contrast, float tonal_shift)
{
    constexpr int LUT_SIZE = 65536;
    std::vector<float> lut(LUT_SIZE);

    build_tone_lut(lut.data(), LUT_SIZE, curve, black_point, white_point);

    apply_region_offsets_to_lut(lut.data(), LUT_SIZE, pa);
    apply_tonal_shift_to_lut(lut.data(), LUT_SIZE, tonal_shift);
    apply_contrast_to_lut(lut.data(), LUT_SIZE, contrast);
    apply_soft_contrast_to_lut(lut.data(), LUT_SIZE, soft_contrast);

    float scale = (LUT_SIZE - 1) / img.white_level;

    for (float& px : img.data) {
        float idx_f = px * scale;
        if (idx_f <= 0.0f) { px = lut[0]; continue; }
        if (idx_f >= LUT_SIZE - 1) { px = lut[LUT_SIZE - 1]; continue; }
        int idx = static_cast<int>(idx_f);
        float frac = idx_f - idx;
        px = lut[idx] + frac * (lut[idx + 1] - lut[idx]);
    }

    img.white_level = 1.0f;
}

// ── Fine details / local contrast (Local Laplacian) ─────────────────────

static constexpr int FINE_DETAIL_LEVELS = 3;  // levels 0-2

void apply_fine_details(MonoImage& img, const FineDetailsParams& params)
{
    if (params.is_zero()) return;
    ZonedAlpha za;
    za.global = params.global;
    for (int z = 0; z < 4; ++z)
        za.zones[z] = params[z];
    apply_local_laplacian_zoned(img, za, 0, FINE_DETAIL_LEVELS);
}

void apply_local_contrast(MonoImage& img, const LocalContrastParams& params)
{
    if (params.is_zero()) return;
    ZonedAlpha za;
    za.global = params.global;
    for (int z = 0; z < 4; ++z)
        za.zones[z] = params[z];
    int total = auto_levels(img.width, img.height);
    apply_local_laplacian_zoned(img, za, FINE_DETAIL_LEVELS, total);
}

// ── Structure (mid-frequency micro-contrast) ────────────────────────────

void apply_structure(MonoImage& img, const StructureParams& params)
{
    if (params.is_zero()) return;

    int n = img.width * img.height;
    std::vector<float> blurred(n);
    gaussian_blur(img.data.data(), blurred.data(), img.width, img.height, params.radius);

    constexpr float pi = 3.14159265f;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        float v = img.data[i];
        float detail = v - blurred[i];
        float strength = params.global;
        for (int z = 0; z < 4; ++z) {
            float dist = std::abs(v - structure_zone_centres[z]) / structure_zone_half_width;
            if (dist < 1.0f)
                strength += params[z] * 0.5f * (1.0f + std::cos(pi * dist));
        }
        // Clamp combined strength to [-1, +1] to prevent halo artifacts
        // from excessive USM when global + zone contributions stack up.
        strength = std::clamp(strength, -1.0f, 1.0f);
        img.data[i] = std::clamp(v + strength * detail, 0.0f, 1.0f);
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

// ── Split tone helpers ──────────────────────────────────────────────────

static void hsv_to_rgb_cpu(float h, float s, float v,
                           float& r, float& g, float& b)
{
    if (s <= 0.0f) { r = g = b = v; return; }
    float hh = h / 60.0f;
    if (hh >= 6.0f) hh = 0.0f;
    int i = static_cast<int>(hh);
    float f = hh - i;
    float p = v * (1.0f - s);
    float q = v * (1.0f - s * f);
    float t = v * (1.0f - s * (1.0f - f));
    switch (i) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default:r = v; g = p; b = q; break;
    }
}

void apply_split_tone_rgb(float v, const SplitToneParams& st,
                          float& r, float& g, float& b)
{
    constexpr float pi = 3.14159265358979f;
    constexpr float two_pi = 6.28318530717959f;
    constexpr float centres[4] = { 0.10f, 0.30f, 0.60f, 0.85f };
    constexpr float hw = 0.25f;

    float sx = 0.0f, sy = 0.0f, sw = 0.0f;

    for (int z = 0; z < 5; ++z) {
        float sat = st.zone(z).saturation;
        if (sat <= 0.0f) continue;
        float weight;
        if (z == 0) {
            weight = sat;  // global: flat weight
        } else {
            float dist = std::fabs(v - centres[z - 1]) / hw;
            if (dist >= 1.0f) continue;
            weight = 0.5f * (1.0f + std::cos(pi * dist)) * sat;
        }
        float hue_rad = st.zone(z).hue / 360.0f * two_pi;
        sx += weight * std::cos(hue_rad);
        sy += weight * std::sin(hue_rad);
        sw += weight;
    }

    if (sw > 0.0f) {
        float avg_hue = std::atan2(sy, sx) / two_pi;
        if (avg_hue < 0.0f) avg_hue += 1.0f;
        float blend = std::min(sw, 1.0f);
        float tr, tg, tb;
        hsv_to_rgb_cpu(avg_hue * 360.0f, 1.0f, v, tr, tg, tb);
        r = v + blend * (tr - v);
        g = v + blend * (tg - v);
        b = v + blend * (tb - v);
    } else {
        r = g = b = v;
    }
}

// ── JPEG writer ─────────────────────────────────────────────────────────

void write_jpeg(const char* path, const MonoImage& img, int quality,
                const SplitToneParams* split_tone)
{
    bool rgb_mode = split_tone && split_tone->is_active();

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

    if (rgb_mode) {
        cinfo.input_components = 3;
        cinfo.in_color_space = JCS_RGB;
    } else {
        cinfo.input_components = 1;
        cinfo.in_color_space = JCS_GRAYSCALE;
    }

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);
    cinfo.optimize_coding = TRUE;

    jpeg_start_compress(&cinfo, TRUE);

    if (rgb_mode) {
        std::vector<uint8_t> row(img.width * 3);
        for (int y = 0; y < img.height; ++y) {
            const float* src = img.data.data() + y * img.width;
            for (int x = 0; x < img.width; ++x) {
                float v = std::clamp(src[x], 0.0f, 1.0f);
                float r, g, b;
                apply_split_tone_rgb(v, *split_tone, r, g, b);
                row[x * 3 + 0] = static_cast<uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f + 0.5f);
                row[x * 3 + 1] = static_cast<uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f + 0.5f);
                row[x * 3 + 2] = static_cast<uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f + 0.5f);
            }
            JSAMPROW row_ptr = row.data();
            jpeg_write_scanlines(&cinfo, &row_ptr, 1);
        }
    } else {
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
    }

    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    std::fclose(fp);
}

void write_jpeg_rgb(const char* path, const RgbImage& img, int quality)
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
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_RGB;

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);
    cinfo.optimize_coding = TRUE;

    jpeg_start_compress(&cinfo, TRUE);

    std::vector<uint8_t> row(img.width * 3);
    for (int y = 0; y < img.height; ++y) {
        const float* src = img.data.data() + static_cast<size_t>(y) * img.width * 3;
        for (int x = 0; x < img.width; ++x) {
            row[x * 3 + 0] = static_cast<uint8_t>(std::clamp(src[x * 3 + 0], 0.0f, 1.0f) * 255.0f + 0.5f);
            row[x * 3 + 1] = static_cast<uint8_t>(std::clamp(src[x * 3 + 1], 0.0f, 1.0f) * 255.0f + 0.5f);
            row[x * 3 + 2] = static_cast<uint8_t>(std::clamp(src[x * 3 + 2], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
        JSAMPROW row_ptr = row.data();
        jpeg_write_scanlines(&cinfo, &row_ptr, 1);
    }

    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    std::fclose(fp);
}

} // namespace raw_mono
