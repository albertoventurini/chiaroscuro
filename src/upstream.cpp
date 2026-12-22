#include "upstream.h"

#include "raw_mono/adaptive_denoise_rgb.h"
#include "raw_mono/capture_sharpen.h"
#include "raw_mono/colour_filter.h"
#include "raw_mono/dehaze.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/denoise.h"
#include "raw_mono/pixel_sharpen.h"

#include <chrono>
#include <cmath>
#include <cstdio>

namespace {

using raw_mono::UserParams;
using Key = std::vector<double>;

// Each key lists the inputs a step reads.  Settings that have no effect
// (a distance while strength is 0, say) are left out so that changing them
// does not rerun the step.

Key make_rgb_key(const UserParams& u)
{
    Key k;
    if (u.dehaze_strength > 0.0f)
        k.insert(k.end(), {u.dehaze_strength, u.dehaze_distance});
    else
        k.insert(k.end(), {0.0, 0.0});
    const auto& a = u.adaptive_denoise;
    if (a.is_active())
        k.insert(k.end(), {1.0, a.smooth_denoise, a.shadow_denoise,
                           a.shadow_threshold, a.detail_protect,
                           a.structure_radius, a.detail_threshold});
    else
        k.push_back(0.0);
    return k;
}

bool denoise_active(const UserParams& u)
{
    return u.denoise_enabled && u.denoise_strength > 0.0f;
}

Key denoise_key(const UserParams& u, double rgb_gen)
{
    if (!denoise_active(u))
        return {rgb_gen, 0.0};
    return {rgb_gen, 1.0, u.denoise_strength,
            static_cast<double>(u.denoise_mode), u.denoise_sigma,
            u.denoise_edge_aware ? 1.0 : 0.0,
            static_cast<double>(u.nlm_patch), static_cast<double>(u.nlm_search)};
}

bool filter_active(const UserParams& u)
{
    const float* w = u.filter_weights;
    const float* b = u.channel_brightness;
    bool weights_neutral = (w[0] == w[1] && w[1] == w[2]);
    bool brightness_neutral = (b[0] == 0.0f && b[1] == 0.0f && b[2] == 0.0f);
    return !weights_neutral || !brightness_neutral;
}

raw_mono::DenoiseParams denoise_params(const UserParams& u,
                                       const ProcessedImage& pi)
{
    raw_mono::DenoiseParams dp;
    dp.mode       = u.denoise_mode;
    dp.sigma      = u.denoise_sigma;
    dp.strength   = u.denoise_strength;
    dp.edge_aware = u.denoise_edge_aware;
    dp.nlm_patch  = u.nlm_patch;
    dp.nlm_search = u.nlm_search;
    if (pi.noise_profile_loaded) {
        dp.noise_coeffs    = &pi.noise_aware.coeffs;
        dp.raw_white_level = pi.raw_white_level;
        for (int c = 0; c < 4; ++c)
            dp.eff_gain[c] = pi.noise_aware.eff_gain[c];
    }
    return dp;
}

bool capture_sharpen_active(const UserParams& u)
{
    return u.sharpen_enabled && (u.sharpen_auto || u.sharpen_sigma > 0.0f);
}

raw_mono::CaptureSharpParams capture_sharpen_params(const UserParams& u,
                                                    const ProcessedImage& pi)
{
    raw_mono::CaptureSharpParams sp;
    sp.sigma = !u.sharpen_auto              ? u.sharpen_sigma
             : pi.auto_sharpen_sigma > 0.0f ? pi.auto_sharpen_sigma
                                            : 0.5f;
    sp.iterations      = u.sharpen_iterations;
    sp.damping         = u.sharpen_damping;
    sp.range_sigma     = u.sharpen_range_sigma;
    sp.verbose         = pi.opts.verbose;
    return sp;
}

Key sharpen_key(const UserParams& u, const ProcessedImage& pi)
{
    Key k;
    if (capture_sharpen_active(u)) {
        auto sp = capture_sharpen_params(u, pi);
        k.insert(k.end(), {sp.sigma, static_cast<double>(sp.iterations),
                           sp.damping, sp.range_sigma});
    } else {
        k.push_back(0.0);
    }
    k.push_back(u.pixel_sharpen_enabled ? u.pixel_sharpen_amount : 0.0f);
    return k;
}

const char* denoise_label(raw_mono::DenoiseMode m, bool gpu)
{
    using raw_mono::DenoiseMode;
    if (m == DenoiseMode::wavelet) return gpu ? "Wavelet (GPU)" : "Wavelet";
    if (m == DenoiseMode::bm3d_gpu) return "BM3D (GPU)";
    if (m == DenoiseMode::bm3d) return "BM3D (CPU)";
    if (m == DenoiseMode::nlm) return "NLM";
    return "Wavelet";
}

} // namespace

void UpstreamState::invalidate()
{
    rgb_key.clear();
    denoise_key.clear();
    chroma_key.clear();
    gain_key.clear();
    field_key.clear();
    mix_key.clear();
    filter_key.clear();
    sharpen_key.clear();
    adaptive_denoise_weight.clear();
}

void UpstreamState::mark_rgb_current(const raw_mono::UserParams& u)
{
    rgb_key = make_rgb_key(u);
    rgb_gen += 1;
}

namespace {

// Prints "[timing] <label> <ms>" when it goes out of scope, if enabled.
struct StepTimer {
    const char* label;
    bool on;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~StepTimer()
    {
        if (!on) return;
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::printf("  [timing] %-22s %7.1f ms\n", label, ms);
    }
};

} // namespace

UpstreamResult update_upstream(UpstreamState& st, ProcessedImage& pi,
                               const UserParams& u, bool interacting,
                               const UpstreamHooks& h)
{
    UpstreamResult r;
    auto busy = [&](bool b) { if (h.busy) h.busy(b); };

    // ── Dehaze → adaptive denoise → desaturate (RGB sources) ──
    if (pi.has_rgb) {
        Key k = make_rgb_key(u);
        bool need_weight = h.debug_masks && u.adaptive_denoise.is_active()
                        && st.adaptive_denoise_weight.empty();
        if ((k != st.rgb_key || need_weight) && !pi.pre_dehaze_rgb.data.empty()) {
            if (interacting) {
                r.pending = true;
            } else {
                busy(true);
                pi.base_rgb = pi.pre_dehaze_rgb;
                if (u.dehaze_strength > 0.0f) {
                    StepTimer t{"Dehaze", h.log_timing};
                    raw_mono::dehaze_rgb(pi.base_rgb, u.dehaze_strength,
                                         u.dehaze_distance);
                }
                st.adaptive_denoise_weight.clear();
                if (u.adaptive_denoise.is_active()) {
                    StepTimer t{"Adaptive denoise", h.log_timing};
                    raw_mono::adaptive_denoise_rgb(
                        pi.base_rgb, u.adaptive_denoise,
                        h.debug_masks ? &st.adaptive_denoise_weight : nullptr);
                }
                {
                    StepTimer t{"Desaturate", h.log_timing};
                    pi.filter_neutral = raw_mono::desaturate_rgb(pi.base_rgb);
                }
                st.rgb_key = std::move(k);
                st.rgb_gen += 1;
                busy(false);
            }
        }
    } else if (st.rgb_key.empty()) {
        // Grayscale source: filter_neutral is the input as loaded.
        st.rgb_key = {-1.0};
        st.rgb_gen += 1;
    }

    // ── Denoise (on the neutral mono) ──
    {
        Key k = denoise_key(u, st.rgb_gen);
        if (k != st.denoise_key) {
            if (interacting) {
                r.pending = true;
            } else if (!denoise_active(u)) {
                st.denoised = raw_mono::MonoImage{};
                st.denoise_key = std::move(k);
                st.denoise_gen += 1;
            } else {
                busy(true);
                auto t0 = std::chrono::steady_clock::now();
                raw_mono::DenoiseParams dp = denoise_params(u, pi);
                bool on_gpu = false;
                st.denoised = raw_mono::MonoImage{};
                if (u.denoise_mode == raw_mono::DenoiseMode::wavelet
                    && h.wavelet_denoise && !dp.noise_coeffs) {
                    float sigma = raw_mono::estimate_sigma(pi.filter_neutral, dp);
                    raw_mono::WaveletDenoiseParams wp;
                    wp.strength   = dp.strength;
                    wp.edge_aware = dp.edge_aware;
                    st.denoised = h.wavelet_denoise(pi.filter_neutral, sigma, wp);
                    on_gpu = !st.denoised.data.empty();
                }
                if (st.denoised.data.empty())
                    st.denoised = raw_mono::denoise(pi.filter_neutral, dp);
                if (h.log_timing) {
                    double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    std::printf("  [timing] Denoise %-14s %7.1f ms\n",
                                denoise_label(u.denoise_mode, on_gpu), ms);
                }
                st.denoise_key = std::move(k);
                st.denoise_gen += 1;
                busy(false);
            }
        }
    }

    // ── Chroma denoise → filter gain map (RGB sources, active filter) ──
    if (pi.has_rgb && filter_active(u)) {
        Key ck = {st.rgb_gen, u.chroma_denoise};
        // The first time a filter is used the chroma step must run even
        // while interacting: there is no previous result to fall back on.
        if (ck != st.chroma_key) {
            if (interacting && !st.chroma_key.empty()) {
                r.pending = true;
            } else {
                busy(true);
                pi.rgb = pi.base_rgb;
                if (u.chroma_denoise > 0.0f) {
                    StepTimer t{"Chroma denoise", h.log_timing};
                    if (h.chroma_denoise)
                        h.chroma_denoise(pi.rgb, u.chroma_denoise);
                    else
                        raw_mono::chroma_denoise_rgb(pi.rgb, u.chroma_denoise);
                }
                st.chroma_key = std::move(ck);
                st.chroma_gen += 1;
                busy(false);
            }
        }
        const float* w = u.filter_weights;
        const float* b = u.channel_brightness;
        Key gk = {st.chroma_gen, w[0], w[1], w[2], b[0], b[1], b[2]};
        if (gk != st.gain_key) {
            StepTimer t{"Filter gain map", h.log_timing};
            st.gain = raw_mono::compute_colour_gain_map(pi.rgb, w, b);
            st.gain_key = std::move(gk);
            st.gain_gen += 1;
            r.gain_changed = true;
        }
    } else if (st.gain_key != Key{-1.0}) {
        st.gain.clear();
        st.gain_key = {-1.0};
        st.gain_gen += 1;
        r.gain_changed = true;
    }

    // ── Hue field → hue mixer gain (RGB sources, non-zero mixer) ──
    // The field (hue and colour weight per pixel, plus the blend-fit guide)
    // depends only on base_rgb; it is computed on release the first time.
    // The gain is recomputed when an EV changes: with the single-pass blend
    // fit while dragging, the robust fit on release.
    const bool mixer_on = pi.has_rgb && !u.hue_mix.is_zero();
    if (pi.has_rgb && (mixer_on || h.need_hue_field)) {
        const Key fk = {st.rgb_gen};
        if (fk != st.field_key) {
            if (interacting) {
                r.pending = true;
            } else {
                busy(true);
                StepTimer t{"Hue field", h.log_timing};
                st.hue_field = raw_mono::compute_hue_field(pi.base_rgb, pi.rgb_to_srgb);
                st.hue_guide = raw_mono::blend_fit_guide(
                    pi.filter_neutral.data.data(), pi.filter_neutral.width,
                    pi.filter_neutral.height);
                st.field_key = fk;
                st.field_gen += 1;
                busy(false);
            }
        }
    }
    if (mixer_on) {
        const Key fk = {st.rgb_gen};
        if (st.field_key == fk) {
            Key mk = {st.field_gen};
            mk.insert(mk.end(), u.hue_mix.ev, u.hue_mix.ev + raw_mono::kHueBands);
            const bool redo = mk != st.mix_key || (!interacting && !st.mix_robust);
            if (redo) {
                raw_mono::BlendFitParams bp;
                bp.robust = !interacting;
                StepTimer t{bp.robust ? "Hue mixer gain" : "Hue mixer gain (fast)",
                            h.log_timing};
                if (bp.robust) busy(true);
                st.mix = raw_mono::compute_hue_mix_gain(st.hue_field, u.hue_mix);
                raw_mono::blend_fit_gain(st.hue_guide, st.mix, bp);
                if (bp.robust) busy(false);
                st.mix_robust = bp.robust;
                st.mix_key = std::move(mk);
                st.mix_gen += 1;
                r.gain_changed = true;
            }
            if (!st.mix_robust) r.pending = true;
        }
    } else if (st.mix_key != Key{-1.0}) {
        st.mix.clear();
        st.mix_key = {-1.0};
        st.mix_gen += 1;
        r.gain_changed = true;
    }

    // ── Apply the gain, then capture sharpen and pixel sharpen ──
    static const std::vector<float> no_gain;
    const bool use_filter = !st.gain.empty() && u.filter_strength != 0.0f;
    const bool use_gain = use_filter || !st.mix.empty();
    Key fk = {st.denoise_gen, st.gain_gen, st.mix_gen,
              use_filter ? u.filter_strength : 0.0f,
              use_gain ? u.gain_ceiling : 0.0f};
    Key sk = sharpen_key(u, pi);
    const bool filter_redo = (fk != st.filter_key);
    const bool sharpen_redo = filter_redo || sk != st.sharpen_key;
    if (!sharpen_redo)
        return r;
    if (!filter_redo && interacting) {
        // Only sharpening changed: keep the old scene until release.
        r.pending = true;
        return r;
    }

    const raw_mono::MonoImage& neutral =
        st.denoised.data.empty() ? pi.filter_neutral : st.denoised;
    if (use_gain) {
        StepTimer t{"Apply gain", h.log_timing};
        raw_mono::apply_gain_map(st.scene, neutral,
                                 use_filter ? st.gain : no_gain,
                                 u.filter_strength, u.gain_ceiling, st.mix);
    } else {
        st.scene = neutral;
    }
    st.filter_key = std::move(fk);
    r.scene_changed = true;

    if (interacting) {
        // Sharpen after release.
        st.sharpen_key.clear();
        r.pending = true;
        return r;
    }

    if (capture_sharpen_active(u)) {
        busy(true);
        StepTimer t{"Capture sharpen", h.log_timing};
        raw_mono::capture_sharpen(st.scene, capture_sharpen_params(u, pi));
        busy(false);
    }
    st.pixel_sharpen_mask.clear();
    if (u.pixel_sharpen_enabled && u.pixel_sharpen_amount > 0.0f) {
        StepTimer t{"Pixel sharpen", h.log_timing};
        raw_mono::pixel_sharpen(st.scene, u.pixel_sharpen_amount,
                                h.debug_masks ? &st.pixel_sharpen_mask : nullptr);
    }
    st.sharpen_key = std::move(sk);
    return r;
}
