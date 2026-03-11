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

    // Save global result — mask deltas are relative to this baseline.
    // Using additive compositing (v += alpha * (mask_result - global)) so
    // masks accumulate without later masks overriding earlier ones.
    std::vector<float> global_result(output.data.begin(), output.data.end());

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

        // Merge structure: additive deltas for global and per-zone
        mask_dp.user.structure.global += mask.adjustments.structure.global;
        for (int z = 0; z < 4; ++z)
            mask_dp.user.structure[z] += mask.adjustments.structure[z];
        if (mask.adjustments.structure.radius != 10.0f)
            mask_dp.user.structure.radius = mask.adjustments.structure.radius;

        // Process mask result
        MonoImage mask_result = scene;
        apply_display_chain(mask_result, mask_dp);

        // Additive delta blend: each mask contributes its difference from global
        const float* alpha = mask.alpha.data();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < npx; ++i) {
            float a = alpha[i];
            output.data[i] = std::clamp(
                output.data[i] + a * (mask_result.data[i] - global_result[i]),
                0.0f, 1.0f);
        }
    }
}

} // namespace raw_mono
