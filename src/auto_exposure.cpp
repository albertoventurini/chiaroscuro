#include "raw_mono/auto_exposure.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace raw_mono {

AutoExposure compute_auto_exposure(const MonoImage& img)
{
    AutoExposure ae;

    const float wl = img.white_level;
    if (wl <= 0.0f || img.data.empty())
        return ae;

    const float log2_wl = std::log2(wl);
    if (log2_wl <= 0.0f)
        return ae;

    // ── Step 1: Build log2 histogram ──
    // 65536 bins spanning [0, log2(white_level)]
    constexpr int num_bins = 65536;
    const float bin_scale = static_cast<float>(num_bins) / log2_wl;

    std::vector<uint64_t> histogram(num_bins, 0);
    double log2_sum = 0.0;
    uint64_t valid_count = 0;

    constexpr float epsilon = 1.0f;

    for (float px : img.data) {
        float clamped = std::max(px, epsilon);
        float log_val = std::log2(clamped);
        int bin = static_cast<int>(log_val * bin_scale);
        bin = std::clamp(bin, 0, num_bins - 1);
        histogram[bin]++;
        log2_sum += static_cast<double>(log_val);
        valid_count++;
    }

    if (valid_count == 0)
        return ae;

    // ── Step 2: Measure the scene in zones ──
    // Percentiles in log2 space
    const uint64_t p_low_count  = static_cast<uint64_t>(valid_count * 0.005);
    const uint64_t p_high_count = static_cast<uint64_t>(valid_count * 0.995);

    float p_low  = 0.0f;
    float p_high = log2_wl;

    // Walk from low end to find 0.5th percentile
    {
        uint64_t cumulative = 0;
        for (int i = 0; i < num_bins; ++i) {
            cumulative += histogram[i];
            if (cumulative >= p_low_count) {
                p_low = (static_cast<float>(i) + 0.5f) / bin_scale;
                break;
            }
        }
    }

    // Walk from low end to find 99.5th percentile
    {
        uint64_t cumulative = 0;
        for (int i = 0; i < num_bins; ++i) {
            cumulative += histogram[i];
            if (cumulative >= p_high_count) {
                p_high = (static_cast<float>(i) + 0.5f) / bin_scale;
                break;
            }
        }
    }

    // Scene dynamic range in stops
    float scene_dr = p_high - p_low;
    ae.scene_dr = scene_dr;

    // Geometric mean = exp2(mean of log2 values)
    float mean_log2 = static_cast<float>(log2_sum / static_cast<double>(valid_count));
    float geo_mean = std::exp2(mean_log2);

    // ── Step 3: Assign zones and compute gain ──
    // Zone V placement: map geometric mean to 18% of white_level
    float target_zone_v = 0.18f * wl;
    float gain_for_zone_v = target_zone_v / geo_mean;
    float exposure_ev = std::log2(gain_for_zone_v);

    // Highlight protection: don't push 99.5th percentile above white_level
    float p_high_linear = std::exp2(p_high);
    float highlight_gain = wl / p_high_linear;
    float highlight_ev = std::log2(highlight_gain);

    // Final gain: most conservative of three limits
    exposure_ev = std::min(exposure_ev, highlight_ev);  // don't clip highlights
    exposure_ev = std::clamp(exposure_ev, 0.0f, 4.0f);  // never darken, cap +4 EV
    float gain = std::exp2(exposure_ev);

    ae.exposure_ev = exposure_ev;
    ae.gain = gain;

    // ── Step 4: Contrast adaptation (N+/N- development) ──
    constexpr float target_dr = 7.0f;
    constexpr float scale = 0.1f;

    if (scene_dr < 1.0f) {
        // Guard: near-constant image, no tonal variation to enhance
        ae.contrast = 0.0f;
    } else {
        ae.contrast = std::clamp((target_dr - scene_dr) * scale, -0.5f, 0.5f);
    }

    // ── Step 5: Black point ──
    ae.black_point = 0.0f;

    // ── Compute zone placements (diagnostic) ──
    // zone_v = scene value that becomes Zone V after gain
    float zone_v_scene = target_zone_v / gain;
    ae.zone_v    = zone_v_scene;
    ae.zone_iii  = zone_v_scene / 4.0f;   // 2 stops below Zone V
    ae.zone_vii  = zone_v_scene * 4.0f;   // 2 stops above Zone V
    ae.zone_ii   = zone_v_scene / 8.0f;   // 3 stops below Zone V
    ae.zone_viii = zone_v_scene * 8.0f;   // 3 stops above Zone V

    return ae;
}

void apply_exposure(MonoImage& img, float gain)
{
    if (gain == 1.0f)
        return;  // no-op fast path

    const float wl = img.white_level;
    for (float& px : img.data)
        px = std::min(px * gain, wl);
}

} // namespace raw_mono
