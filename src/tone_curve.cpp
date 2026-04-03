#include "raw_mono/tone_curve.h"

#include <algorithm>
#include <cmath>
#include <vector>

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

void apply_deepen_blacks_to_lut(float* lut, int size, float amount)
{
    if (amount == 0.0f) return;

    // Anchor-based toe reshaping: everything below anchor gets scaled toward
    // black via a power curve. The anchor point stays fixed, above is untouched.
    // power = 1 + amount: at amount=1 → power=2 (moderate toe steepening),
    // at amount=2 → power=3 (strong toe crush).
    constexpr float anchor = 0.4f;
    float power = 1.0f + amount;

    for (int i = 0; i < size; ++i) {
        float y = lut[i];
        if (y < anchor) {
            float t = y / anchor;  // normalise to [0, 1] within shadow region
            lut[i] = anchor * std::pow(t, power);
        }
    }

    // Forward monotonicity enforcement
    for (int i = 1; i < size; ++i)
        if (lut[i] < lut[i - 1])
            lut[i] = lut[i - 1];
}

void apply_lift_whites_to_lut(float* lut, int size, float amount)
{
    if (amount == 0.0f) return;

    // Anchor-based shoulder reshaping: everything above the shoulder gets
    // scaled toward white via inverse power curve. The shoulder point stays
    // fixed, below is untouched.
    constexpr float shoulder = 0.4f;
    float anchor = 1.0f - shoulder;
    float power = 1.0f + amount;

    for (int i = 0; i < size; ++i) {
        float y = lut[i];
        if (y > shoulder) {
            float t = (1.0f - y) / anchor;  // normalise distance from white
            lut[i] = 1.0f - anchor * std::pow(t, power);
        }
    }

    // Forward monotonicity enforcement
    for (int i = 1; i < size; ++i)
        if (lut[i] < lut[i - 1])
            lut[i] = lut[i - 1];
}

void apply_tone_curve(MonoImage& img, const ToneCurve& curve,
                      const ParametricAdjust& pa, float contrast,
                      float black_point, float white_point,
                      float soft_contrast, float tonal_shift,
                      float lift_whites, float deepen_blacks)
{
    constexpr int LUT_SIZE = 65536;
    std::vector<float> lut(LUT_SIZE);

    build_tone_lut(lut.data(), LUT_SIZE, curve, black_point, white_point);

    apply_region_offsets_to_lut(lut.data(), LUT_SIZE, pa);
    apply_tonal_shift_to_lut(lut.data(), LUT_SIZE, tonal_shift);
    apply_contrast_to_lut(lut.data(), LUT_SIZE, contrast);
    apply_soft_contrast_to_lut(lut.data(), LUT_SIZE, soft_contrast);
    apply_lift_whites_to_lut(lut.data(), LUT_SIZE, lift_whites);
    apply_deepen_blacks_to_lut(lut.data(), LUT_SIZE, deepen_blacks);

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

} // namespace raw_mono
