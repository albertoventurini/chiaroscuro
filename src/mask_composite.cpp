#include "mask_composite.h"

#include "raw_mono/auto_exposure.h"
#include "raw_mono/jpeg_pipeline.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {

void apply_display_chain_masked(const MonoImage& scene,
                                MonoImage& output,
                                const DisplayParams& dp,
                                float ev_offset,
                                MaskList& masks)
{
    // Global result
    output = scene;
    apply_display_chain(output, dp, ev_offset);

    int npx = output.width * output.height;

    for (auto& mask : masks.masks) {
        if (!mask.enabled || mask.shapes.empty() || mask.adjustments.is_zero())
            continue;

        // Ensure alpha is generated at scene resolution
        generate_mask_alpha(mask, scene.width, scene.height);

        // Build per-mask display params by adding deltas
        DisplayParams mask_dp = dp;
        float mask_ev = ev_offset + mask.adjustments.ev_offset;

        // Add parametric deltas
        for (int r = 0; r < NUM_REGIONS; ++r)
            mask_dp.parametric[r] += mask.adjustments.parametric[r];

        mask_dp.contrast += mask.adjustments.contrast;
        mask_dp.clarity  += mask.adjustments.clarity;
        if (mask.adjustments.clarity_radius != 60.0f)
            mask_dp.clarity_radius = mask.adjustments.clarity_radius;

        // Process mask result
        MonoImage mask_result = scene;

        // Fast path: skip clarity if mask doesn't change it
        bool needs_clarity = (mask_dp.clarity != 0.0f);
        float total_gain = mask_dp.base_gain * std::pow(2.0f, mask_ev);
        apply_exposure(mask_result, total_gain);
        apply_tone_curve(mask_result, mask_dp.base_curve, mask_dp.parametric,
                         mask_dp.contrast, mask_dp.black_point, mask_dp.white_point);
        if (needs_clarity)
            apply_clarity(mask_result, mask_dp.clarity, mask_dp.clarity_radius);
        apply_srgb_gamma(mask_result);

        // Blend
        const float* alpha = mask.alpha.data();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < npx; ++i) {
            float a = mask.inverted ? (1.0f - alpha[i]) : alpha[i];
            output.data[i] = (1.0f - a) * output.data[i] + a * mask_result.data[i];
        }
    }
}

} // namespace raw_mono
