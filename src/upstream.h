#pragma once

// The upstream steps, shared by export and the preview so that both apply
// the same steps, in the same order, with the same parameters:
//
//   dehaze → adaptive denoise → desaturate → denoise → chroma denoise →
//   filter gain → hue field → hue mixer gain → apply gain →
//   capture sharpen → pixel sharpen
//
// Geometry comes after these, in the caller: render_mono() warps on the
// CPU, the preview on the GPU.  Running denoise and capture sharpen before
// the warp keeps them in sensor pixels, where the noise model and the PSF
// estimate are defined.
//
// update_upstream() is incremental: each step remembers the inputs it was
// last run with and reruns only when they change.  Export starts from an
// empty UpstreamState, so everything runs once; the preview keeps one per
// image.  Because both go through the same code, the only differences left
// are the optional GPU twins in UpstreamHooks.

#include "pipeline_runner.h"
#include "raw_mono/denoise_wavelet.h"
#include "raw_mono/hue_mixer.h"

#include <functional>
#include <vector>

struct UpstreamHooks {
    // Optional GPU twins.  wavelet_denoise returns an empty image when the
    // GPU is unavailable, and the CPU path runs instead.  It is only used
    // when no noise profile is loaded (the GPU version has no noise model).
    std::function<raw_mono::MonoImage(const raw_mono::MonoImage&, float sigma,
                                      const raw_mono::WaveletDenoiseParams&)>
        wavelet_denoise;
    std::function<void(raw_mono::DemosaicRgbImage&, float strength)>
        chroma_denoise;

    // Called with true before and false after each slow step (wait cursor).
    std::function<void(bool)> busy;

    bool debug_masks = false;   // keep the denoise and sharpen masks
    bool need_hue_field = false;  // keep the hue field even with the mixer at zero
    bool log_timing  = false;   // print each step's time
};

struct UpstreamState {
    raw_mono::MonoImage scene;        // output: the mono before geometry

    // Intermediates, kept for incremental updates and the debug views
    raw_mono::MonoImage denoised;     // empty when denoise is off
    std::vector<float> gain;          // strength-1 gain map; empty = neutral
    std::vector<float> mix;           // hue mixer gain, blend-fitted; empty = off
    raw_mono::HueField hue_field;     // hue and colour weight of base_rgb
    raw_mono::BlendFitGuide hue_guide;  // blend-fit guide (filter_neutral)
    bool mix_robust = false;          // mix has the robust (release) fit
    std::vector<float> adaptive_denoise_weight;
    std::vector<float> pixel_sharpen_mask;

    // The source (pre_dehaze_rgb or filter_neutral) changed: rerun all.
    void invalidate();

    // base_rgb and filter_neutral already hold dehaze and adaptive denoise
    // for u (load_and_process() applies them), so don't redo them.
    void mark_rgb_current(const raw_mono::UserParams& u);

    // Inputs each step last ran with; empty = never ran.
    std::vector<double> rgb_key, denoise_key, chroma_key, gain_key,
                        field_key, mix_key, filter_key, sharpen_key;
    double rgb_gen = 0, denoise_gen = 0, chroma_gen = 0, gain_gen = 0,
           field_gen = 0, mix_gen = 0;
};

struct UpstreamResult {
    bool scene_changed = false;   // scene was rebuilt
    bool gain_changed  = false;   // the gain map was recomputed or dropped
    bool pending       = false;   // a slow step was deferred (interacting)
};

// Bring st.scene up to date with u.  Also refreshes pi.base_rgb,
// pi.filter_neutral and pi.rgb.  While interacting, the slow steps are
// deferred and the scene is built from their previous results; call again
// with interacting = false to finish.
UpstreamResult update_upstream(UpstreamState& st, ProcessedImage& pi,
                               const raw_mono::UserParams& u,
                               bool interacting,
                               const UpstreamHooks& hooks = {});
