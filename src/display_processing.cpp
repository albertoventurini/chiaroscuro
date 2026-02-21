#include "display_processing.h"
#include "cli_options.h"

#include "raw_mono/auto_exposure.h"
#include "raw_mono/jpeg_pipeline.h"

#include <cmath>
#include <cstdio>

namespace raw_mono {

DisplayParams compute_display_params(const MonoImage& scene, const Options& opts)
{
    DisplayParams dp;
    dp.clarity        = opts.clarity;
    dp.clarity_radius = opts.clarity_radius;

    if (opts.has_manual_exposure) {
        dp.base_gain = std::pow(2.0f, opts.exposure_ev);
        if (opts.verbose)
            std::printf("  Exposure:   manual %+.2f EV (gain %.2f)\n",
                        opts.exposure_ev, dp.base_gain);
    } else if (!opts.no_auto_exposure) {
        auto ae = compute_auto_exposure(scene);
        dp.base_gain   = ae.gain;
        dp.contrast    = ae.contrast;
        dp.black_point = ae.black_point;
        if (opts.verbose)
            std::printf("  Auto-exposure: %+.2f EV (gain %.2f), "
                        "scene DR %.1f stops, contrast %+.2f\n"
                        "    Zone V at %.0f, Zone III at %.0f, "
                        "Zone VII at %.0f\n",
                        ae.exposure_ev, ae.gain, ae.scene_dr,
                        ae.contrast, ae.zone_v, ae.zone_iii,
                        ae.zone_vii);
    }

    return dp;
}

void apply_display_chain(MonoImage& working, const DisplayParams& dp,
                         float ev_offset)
{
    float total_gain = dp.base_gain * std::pow(2.0f, ev_offset);
    apply_exposure(working, total_gain);

    ToneCurve tc;
    apply_tone_curve(working, tc, dp.black_point, 1.0f, dp.contrast);

    if (dp.clarity != 0.0f)
        apply_clarity(working, dp.clarity, dp.clarity_radius);

    apply_srgb_gamma(working);
}

} // namespace raw_mono
