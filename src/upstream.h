#pragma once

// The upstream steps, shared by export and the preview so that both apply
// the same steps, in the same order, with the same parameters:
//
//   adaptive denoise → desaturate → denoise → shake removal → resulting
//   luminance back into the RGB → dehaze → desaturate → chroma denoise → filter gain →
//   hue field → hue mixer gain → apply gain → capture sharpen →
//   pixel sharpen
//
// Both denoisers come before dehaze, which amplifies noise unevenly.  Shake
// removal weighs the photo against its noise, so it too comes before dehaze;
// it comes after denoise, whose noise model describes the photo as shot.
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
#include "raw_mono/progress.h"

#include <functional>
#include <vector>

// The slow steps, in the order they run.
enum class WorkStep {
    lens_correction, adaptive_denoise, denoise, shake, dehaze,
    colour_filter, hue_mixer, capture_sharpen, pixel_sharpen,
    measure_noise,                      // for Structure and Clarity
    geometry, effects, write_file       // export only
};

struct UpstreamHooks {
    // Optional GPU twins.  wavelet_denoise returns an empty image when the
    // GPU is unavailable, and the CPU path runs instead.
    std::function<raw_mono::MonoImage(const raw_mono::MonoImage&, float sigma,
                                      const raw_mono::WaveletDenoiseParams&,
                                      const raw_mono::Progress&)>
        wavelet_denoise;
    std::function<void(raw_mono::DemosaicRgbImage&, float strength,
                       const raw_mono::Progress&)>
        chroma_denoise;

    // Called before each slow step.
    std::function<void(WorkStep)> step;
    // Every step reports to it, from 0 to 1, and stops on a cancel request.
    // A cancelled update throws raw_mono::OperationCancelled; the state stays
    // usable and the next update redoes what was lost.
    raw_mono::Progress progress;

    bool debug_masks = false;   // keep the denoise and sharpen masks
    bool need_hue_field = false;  // keep the hue field even with the mixer at zero
    bool log_timing  = false;   // print each step's time
};

struct UpstreamState {
    raw_mono::MonoImage scene;        // output: the mono before geometry

    // Intermediates, kept for incremental updates and the debug views
    raw_mono::DemosaicRgbImage adapted;  // after adaptive denoise; empty = off
    raw_mono::MonoImage denoised;     // before dehaze; empty when denoise is off
    raw_mono::ShakeRemoval shake;     // kept while switched off, to compare
    std::vector<float> gain;          // strength-1 gain map; empty = neutral
    std::vector<float> mix;           // hue mixer gain; empty = off
    raw_mono::HueField hue_field;     // hue and colour strength of base_rgb
    std::vector<float> adaptive_denoise_weight;
    std::vector<float> pixel_sharpen_mask;

    // The source (pre_dehaze_rgb or filter_neutral) changed: rerun all.
    void invalidate();

    // base_rgb and filter_neutral already hold dehaze for u
    // (load_and_process() applies it), so don't redo it.  No effect if u uses
    // a denoise or shake removal, which come before dehaze.
    void mark_rgb_current(const raw_mono::UserParams& u);

    // Inputs each step last ran with; empty = never ran.
    std::vector<double> adapt_key, rgb_key, denoise_key, shake_key, chroma_key, gain_key,
                        field_key, mix_key, filter_key, sharpen_key;
    double adapt_gen = 0, rgb_gen = 0, denoise_gen = 0, shake_gen = 0, chroma_gen = 0, gain_gen = 0,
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

// While interacting, every slow step waits for release except this one: the
// first use of a colour filter needs chroma denoise, as there is no earlier
// result to show.  True if update_upstream(interacting = true) would run it.
bool first_filter_pending(const UpstreamState& st, const ProcessedImage& pi,
                          const raw_mono::UserParams& u);

// True if `step`, running with settings `a`, is also what settings `b` need:
// neither it nor any step before it reads a setting that differs.
bool step_still_wanted(WorkStep step, const raw_mono::UserParams& a,
                       const raw_mono::UserParams& b, const ProcessedImage& pi);
