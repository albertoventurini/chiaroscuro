#include "raw_mono/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace raw_mono {

// ── CFA helper (same formula as RawImage::cfa_color) ────────────────────

int ProcessingBuffer::cfa_color(int row, int col) const
{
    int r = row + top_margin;
    int c = col + left_margin;
    return static_cast<int>(
        (filters >> (((r << 1 & 14) | (c & 1)) << 1)) & 3);
}

// ── Stage 4: Linearisation ──────────────────────────────────────────────

void linearise(RawImage& raw)
{
    if (raw.linearisation_table.empty())
        return;

    const auto& lut = raw.linearisation_table;
    const size_t lut_size = lut.size();

    // Linearise pixel data.
    for (uint16_t& v : raw.data) {
        if (static_cast<size_t>(v) < lut_size)
            v = lut[v];
    }

    // Linearise black levels through the same table so they stay in the
    // same domain as the pixel data.  black_level[] values come from LibRaw
    // as raw ADC counts; after this they're in the linearised domain.
    for (int ch = 0; ch < 4; ++ch) {
        auto bl = static_cast<size_t>(raw.black_level[ch]);
        if (bl < lut_size)
            raw.black_level[ch] = static_cast<float>(lut[bl]);
    }

    // Adjust white level through the same table.
    auto wl = static_cast<size_t>(raw.white_level);
    if (wl < lut_size)
        raw.white_level = static_cast<float>(lut[wl]);
}

// ── Stage 3: Black level subtraction ────────────────────────────────────

ProcessingBuffer subtract_black(const RawImage& raw)
{
    ProcessingBuffer buf;
    buf.width       = raw.width;
    buf.height      = raw.height;
    buf.filters     = raw.filters;
    buf.top_margin  = raw.top_margin;
    buf.left_margin = raw.left_margin;
    buf.data.resize(static_cast<size_t>(raw.width) * raw.height);

    // Effective white level: subtract the minimum black level so that the
    // output range starts at 0.
    float min_black = *std::min_element(raw.black_level, raw.black_level + 4);
    buf.white_level = raw.white_level - min_black;

    for (int row = 0; row < raw.height; ++row) {
        for (int col = 0; col < raw.width; ++col) {
            int ch = raw.cfa_color(row, col);
            float val = static_cast<float>(raw.data[row * raw.width + col]);
            val -= raw.black_level[ch];
            if (val < 0.0f) val = 0.0f;
            buf.data[row * raw.width + col] = val;
        }
    }

    return buf;
}

// ── Stage 5: Channel normalisation ──────────────────────────────────

bool normalise_channels(ProcessingBuffer& buf, const float wb_mul[4],
                        NormMethod method)
{
    // Validate: all multipliers must be positive.
    bool valid = false;
    for (int c = 0; c < 4; ++c) {
        if (wb_mul[c] > 0.0f) valid = true;
    }
    if (!valid)
        return false;

    // Compute the divisor based on normalisation method.
    float divisor = 1.0f;
    switch (method) {
    case NormMethod::min_gain: {
        divisor = wb_mul[0];
        for (int c = 1; c < 4; ++c) {
            if (wb_mul[c] > 0.0f && wb_mul[c] < divisor)
                divisor = wb_mul[c];
        }
        break;
    }
    case NormMethod::green:
        // Green is channel 1; G2 is channel 3.  Use channel 1.
        divisor = wb_mul[1];
        if (divisor <= 0.0f) divisor = wb_mul[3];  // fallback to G2
        if (divisor <= 0.0f) return false;
        break;
    }

    // Normalised per-channel gains.
    float gain[4];
    for (int c = 0; c < 4; ++c)
        gain[c] = wb_mul[c] / divisor;

    // Apply gains.
    for (int row = 0; row < buf.height; ++row) {
        for (int col = 0; col < buf.width; ++col) {
            int ch = buf.cfa_color(row, col);
            buf.data[row * buf.width + col] *= gain[ch];
        }
    }

    // Update white level: the maximum possible value is now scaled by
    // the largest gain.
    float max_gain = *std::max_element(gain, gain + 4);
    buf.white_level *= max_gain;

    return true;
}

// ── Stage 5.5: Per-channel noise equalisation ──────────────────────

void equalise_channel_noise(ProcessingBuffer& buf, const NoiseEqParams& params)
{
    if (params.strength <= 0.0f)
        return;

    const float strength = std::clamp(params.strength, 0.0f, 1.0f);
    const int width  = buf.width;
    const int height = buf.height;

    // Map CFA channels 0-3 to RGB 0-2 (G2=3 → G=1)
    auto cfa_to_rgb = [](int cfa) { return (cfa == 3) ? 1 : cfa; };

    // Compute per-channel noise stddev at a representative mid-tone level.
    // sigma[ch] = sqrt(a[ch]*0.18 + b[ch]) * eff_gain[ch]
    // (0.18 = mid-grey in normalised [0,1] domain)
    float sigma[4];
    for (int c = 0; c < 4; ++c) {
        int rgb = cfa_to_rgb(c);
        double var_raw = params.coeffs.a[rgb] * 0.18 + params.coeffs.b[rgb];
        if (var_raw < 0.0) var_raw = 0.0;
        sigma[c] = static_cast<float>(std::sqrt(var_raw)) * params.eff_gain[c];
    }

    // Target = minimum sigma across channels (typically green)
    float target = sigma[0];
    for (int c = 1; c < 4; ++c) {
        if (sigma[c] < target) target = sigma[c];
    }

    // Per-channel attenuation: atten[ch] = min(target/sigma[ch], 1.0)
    float atten[4];
    bool any_attenuation = false;
    for (int c = 0; c < 4; ++c) {
        if (sigma[c] > 0.0f) {
            atten[c] = std::min(target / sigma[c], 1.0f);
        } else {
            atten[c] = 1.0f;
        }
        // Apply strength: blend between 1.0 (no attenuation) and atten[c]
        atten[c] = 1.0f + strength * (atten[c] - 1.0f);
        if (atten[c] < 0.999f)
            any_attenuation = true;
    }

    if (!any_attenuation)
        return;

    // Apply: for each pixel where atten < 1, blend toward local mean
    // of same-channel neighbours at distance 2.
    // Border pixels (within 2 of edge) are unchanged.
    constexpr int D = 2;  // same-channel neighbour distance

    // Work on a copy to avoid reading modified values
    std::vector<float> out = buf.data;

    for (int row = D; row < height - D; ++row) {
        for (int col = D; col < width - D; ++col) {
            int ch = buf.cfa_color(row, col);
            if (atten[ch] >= 0.999f)
                continue;

            float pixel = buf.data[row * width + col];

            // Local mean from 4 same-channel neighbours at distance 2
            float local_mean = 0.25f * (
                buf.data[(row - D) * width + col] +
                buf.data[(row + D) * width + col] +
                buf.data[row * width + (col - D)] +
                buf.data[row * width + (col + D)]
            );

            out[row * width + col] = local_mean + atten[ch] * (pixel - local_mean);
        }
    }

    buf.data = std::move(out);
}

// ── Stage 6: Virtual colour filter ──────────────────────────────────

void apply_colour_filter(ProcessingBuffer& buf, const float weights[4])
{
    for (int row = 0; row < buf.height; ++row) {
        for (int col = 0; col < buf.width; ++col) {
            int ch = buf.cfa_color(row, col);
            buf.data[row * buf.width + col] *= weights[ch];
        }
    }

    // Update white level: the maximum possible value is now scaled by
    // the largest weight.
    float max_w = weights[0];
    for (int c = 1; c < 4; ++c) {
        if (weights[c] > max_w) max_w = weights[c];
    }
    buf.white_level *= max_w;
}

} // namespace raw_mono
