#include "mask_composite.h"

#include "raw_mono/auto_exposure.h"
#include "raw_mono/jpeg_pipeline.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {

void apply_display_chain_masked(const MonoImage& scene,
                                MonoImage& output,
                                const DisplayParams& dp,
                                MaskList& masks)
{
    // Global result
    output = scene;
    apply_display_chain(output, dp);

    int npx = output.width * output.height;

    for (auto& mask : masks.masks) {
        if (!mask.enabled || mask.shapes.empty() || mask.adjustments.is_zero())
            continue;

        // Ensure alpha is generated at scene resolution
        SceneRef ref{scene.data.data(), scene.width, scene.height,
                     scene.white_level};
        generate_mask_alpha(mask, scene.width, scene.height, &ref);

        // Build per-mask display params by adding deltas
        DisplayParams mask_dp = dp;
        mask_dp.user.ev += mask.adjustments.ev_offset;

        for (int r = 0; r < NUM_REGIONS; ++r)
            mask_dp.user.parametric[r] += mask.adjustments.parametric[r];

        mask_dp.user.contrast += mask.adjustments.contrast;
        mask_dp.user.clarity  += mask.adjustments.clarity;
        if (mask.adjustments.clarity_radius != 60.0f)
            mask_dp.user.clarity_radius = mask.adjustments.clarity_radius;

        // Process mask result
        MonoImage mask_result = scene;
        apply_display_chain(mask_result, mask_dp);

        // Blend
        const float* alpha = mask.alpha.data();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < npx; ++i) {
            float a = alpha[i];
            output.data[i] = (1.0f - a) * output.data[i] + a * mask_result.data[i];
        }
    }
}

} // namespace raw_mono
