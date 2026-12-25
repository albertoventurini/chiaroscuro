#include "mask_composite.h"

#include "raw_mono/auto_exposure.h"
#include "raw_mono/display_effects.h"
#include "raw_mono/grain.h"
#include "raw_mono/jpeg_writer.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {

bool uses_detail_noise(const UserParams& u, const MaskList& masks)
{
    if (uses_detail_noise(u)) return true;
    for (const auto& m : masks.masks)
        if (m.enabled && (m.adjustments.clarity != 0.0f
                          || !m.adjustments.structure.is_zero()))
            return true;
    return false;
}

namespace {

// Shares the progress equally between the runs of the display chain: one for
// the whole image and one per mask in use.
class ChainProgress {
public:
    ChainProgress(const Progress& p, const MaskList& masks) : p_(p)
    {
        for (const auto& m : masks.masks)
            runs_ += m.enabled && !m.shapes.empty() && !m.adjustments.is_zero();
    }
    Progress next()
    {
        const float from = static_cast<float>(run_++) / runs_;
        return p_.part(from, static_cast<float>(run_) / runs_);
    }

private:
    Progress p_;
    int runs_ = 1, run_ = 0;
};

} // namespace

void apply_display_chain_masked(const MonoImage& scene,
                                MonoImage& output,
                                const DisplayParams& dp,
                                MaskList& masks,
                                const AlphaViewportInfo* vp,
                                const Progress& progress)
{
    ChainProgress runs(progress, masks);

    // Grain is applied once, after mask blending (as display_chain.comp
    // does), so masks blend clean images and the grain stays a single layer.
    DisplayParams dp_clean = dp;
    dp_clean.user.grain = {};

    // Global result
    output = scene;
    apply_display_chain(output, dp_clean, nullptr, runs.next());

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
        generate_mask_alpha(mask, scene.width, scene.height, &ref, vp);

        // Build per-mask display params by adding deltas
        DisplayParams mask_dp = dp_clean;
        mask_dp.user.ev += mask.adjustments.ev_offset;

        for (int r = 0; r < NUM_REGIONS; ++r)
            mask_dp.user.parametric[r] += mask.adjustments.parametric[r];

        mask_dp.user.contrast      += mask.adjustments.contrast;
        mask_dp.user.soft_contrast += mask.adjustments.soft_contrast;
        mask_dp.user.lift_whites   += mask.adjustments.lift_whites;
        mask_dp.user.deepen_blacks += mask.adjustments.deepen_blacks;
        mask_dp.user.clarity       += mask.adjustments.clarity;
        if (mask.adjustments.clarity_radius != 60.0f)
            mask_dp.user.clarity_radius = mask.adjustments.clarity_radius;

        // Merge structure: additive deltas for global and per-zone
        mask_dp.user.structure.global += mask.adjustments.structure.global;
        for (int z = 0; z < 4; ++z)
            mask_dp.user.structure[z] += mask.adjustments.structure[z];
        if (mask.adjustments.structure.radius != 10.0f)
            mask_dp.user.structure.radius = mask.adjustments.structure.radius;

        // Merge fine details
        mask_dp.user.fine_details.global += mask.adjustments.fine_details.global;
        for (int z = 0; z < 4; ++z)
            mask_dp.user.fine_details[z] += mask.adjustments.fine_details[z];

        // Merge local contrast
        mask_dp.user.local_contrast.global += mask.adjustments.local_contrast.global;
        for (int z = 0; z < 4; ++z)
            mask_dp.user.local_contrast[z] += mask.adjustments.local_contrast[z];

        // Process mask result
        MonoImage mask_result = scene;
        apply_display_chain(mask_result, mask_dp, nullptr, runs.next());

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

    // Downsampled viewport regions (vp) have no full-resolution pixel grid
    // to place grain on; interactive previews skip grain.
    if (dp.user.grain.is_active() && !vp)
        apply_grain(output, dp.user.grain, dp.image_seed,
                    grain_output_width(dp, output.width));
}

RgbImage apply_display_chain_masked_rgb(const MonoImage& scene,
                                        const DisplayParams& dp,
                                        MaskList& masks,
                                        const Progress& progress)
{
    ChainProgress runs(progress, masks);

    // Global mono result
    MonoImage global_mono = scene;
    apply_display_chain(global_mono, dp, nullptr, runs.next());

    int npx = global_mono.width * global_mono.height;

    // Start with global mono → global RGB (using global split tone)
    RgbImage output;
    output.width = global_mono.width;
    output.height = global_mono.height;
    output.data.resize(static_cast<size_t>(npx) * 3);

    const auto& global_st = dp.user.split_tone;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < npx; ++i) {
        float v = std::clamp(global_mono.data[i], 0.0f, 1.0f);
        apply_split_tone_rgb(v, global_st,
                             output.data[i * 3 + 0],
                             output.data[i * 3 + 1],
                             output.data[i * 3 + 2]);
    }

    // Save global RGB for delta blending
    std::vector<float> global_rgb(output.data.begin(), output.data.end());

    for (auto& mask : masks.masks) {
        if (!mask.enabled || mask.shapes.empty() || mask.adjustments.is_zero())
            continue;

        // Ensure alpha at scene resolution
        SceneRef ref{scene.data.data(), scene.width, scene.height,
                     scene.white_level};
        generate_mask_alpha(mask, scene.width, scene.height, &ref);

        // Build per-mask display params
        DisplayParams mask_dp = dp;
        mask_dp.user.ev += mask.adjustments.ev_offset;
        for (int r = 0; r < NUM_REGIONS; ++r)
            mask_dp.user.parametric[r] += mask.adjustments.parametric[r];
        mask_dp.user.contrast      += mask.adjustments.contrast;
        mask_dp.user.soft_contrast += mask.adjustments.soft_contrast;
        mask_dp.user.lift_whites   += mask.adjustments.lift_whites;
        mask_dp.user.deepen_blacks += mask.adjustments.deepen_blacks;
        mask_dp.user.clarity       += mask.adjustments.clarity;
        if (mask.adjustments.clarity_radius != 60.0f)
            mask_dp.user.clarity_radius = mask.adjustments.clarity_radius;
        mask_dp.user.structure.global += mask.adjustments.structure.global;
        for (int z = 0; z < 4; ++z)
            mask_dp.user.structure[z] += mask.adjustments.structure[z];
        if (mask.adjustments.structure.radius != 10.0f)
            mask_dp.user.structure.radius = mask.adjustments.structure.radius;

        // Merge fine details
        mask_dp.user.fine_details.global += mask.adjustments.fine_details.global;
        for (int z = 0; z < 4; ++z)
            mask_dp.user.fine_details[z] += mask.adjustments.fine_details[z];

        // Merge local contrast
        mask_dp.user.local_contrast.global += mask.adjustments.local_contrast.global;
        for (int z = 0; z < 4; ++z)
            mask_dp.user.local_contrast[z] += mask.adjustments.local_contrast[z];

        // Process mask mono
        MonoImage mask_result = scene;
        apply_display_chain(mask_result, mask_dp, nullptr, runs.next());

        // Choose split tone: per-mask if active, else global
        const auto& mask_st = mask.adjustments.split_tone.is_active()
            ? mask.adjustments.split_tone : global_st;

        // Additive delta blend in RGB space
        const float* alpha = mask.alpha.data();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < npx; ++i) {
            float a = alpha[i];
            float v = std::clamp(mask_result.data[i], 0.0f, 1.0f);
            float mr, mg, mb;
            apply_split_tone_rgb(v, mask_st, mr, mg, mb);
            output.data[i * 3 + 0] = std::clamp(
                output.data[i * 3 + 0] + a * (mr - global_rgb[i * 3 + 0]), 0.0f, 1.0f);
            output.data[i * 3 + 1] = std::clamp(
                output.data[i * 3 + 1] + a * (mg - global_rgb[i * 3 + 1]), 0.0f, 1.0f);
            output.data[i * 3 + 2] = std::clamp(
                output.data[i * 3 + 2] + a * (mb - global_rgb[i * 3 + 2]), 0.0f, 1.0f);
        }
    }

    return output;
}

} // namespace raw_mono
