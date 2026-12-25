#include "upstream.h"
#include "noise_estimate.h"

#include "raw_mono/adaptive_denoise_rgb.h"
#include "raw_mono/auto_radius.h"
#include "raw_mono/capture_sharpen.h"
#include "raw_mono/colour_filter.h"
#include "raw_mono/dehaze.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/denoise.h"
#include "raw_mono/pixel_sharpen.h"
#include "raw_mono/shake.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace {

using raw_mono::UserParams;
using Key = std::vector<double>;

// Each key lists the inputs a step reads.  Settings that have no effect
// (a distance while strength is 0, say) are left out so that changing them
// does not rerun the step.

Key make_adapt_key(const UserParams& u)
{
    const auto& a = u.adaptive_denoise;
    if (!a.is_active())
        return {0.0};
    return {1.0, a.smooth_denoise, a.shadow_denoise, a.shadow_threshold,
            a.detail_protect, a.structure_radius, a.detail_threshold};
}

bool shake_active(const UserParams& u)
{
    return u.shake_enabled && u.shake_strength > 0.0f;
}

// shake_gen: 0 when no shake was removed.
Key make_rgb_key(const UserParams& u, double adapt_gen, double denoise_gen,
                 double shake_gen)
{
    const bool haze = u.dehaze_strength > 0.0f, shake = shake_gen > 0;
    return {adapt_gen, denoise_gen, shake_gen,
            shake ? u.shake_strength : 0.0f, shake ? u.shake_grain : 0.0f,
            haze ? u.dehaze_strength : 0.0f, haze ? u.dehaze_distance : 0.0f};
}

bool denoise_active(const UserParams& u)
{
    return u.denoise_enabled && u.denoise_strength > 0.0f;
}

Key make_denoise_key(const UserParams& u, double adapt_gen)
{
    if (!denoise_active(u))
        return {adapt_gen, 0.0};
    return {adapt_gen, 1.0, u.denoise_strength,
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
    // The profile describes the noise of the demosaiced image.  A sigma set by
    // hand goes first, and adaptive denoise has already removed most of that
    // noise: then denoise measures what is left.
    if (pi.noise_profile_loaded && u.denoise_sigma <= 0.0f
        && !(pi.has_rgb && u.adaptive_denoise.is_active())) {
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
                                            : raw_mono::AUTO_RADIUS_FALLBACK;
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
    adapt_key.clear();
    rgb_key.clear();
    denoise_key.clear();
    shake_key.clear();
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
    // base_rgb depends on both; leave them to the first update.
    if (denoise_active(u) || shake_active(u) || u.adaptive_denoise.is_active())
        return;
    adapt_key = make_adapt_key(u);
    adapt_gen += 1;
    denoise_key = make_denoise_key(u, adapt_gen);
    denoise_gen += 1;
    rgb_key = make_rgb_key(u, adapt_gen, denoise_gen, 0);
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

// Give rgb the luminance of `to` instead of `from`, by adding the difference
// to all three channels.  Colour differences stay as they are.
void replace_luminance(raw_mono::DemosaicRgbImage& rgb,
                       const raw_mono::MonoImage& from,
                       const raw_mono::MonoImage& to)
{
    const size_t n = from.data.size();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const float d = to.data[i] - from.data[i];
        for (int c = 0; c < 3; ++c) {
            float& v = rgb.data[i * 3 + c];
            v = std::max(v + d, std::min(v, 0.0f));   // no new negatives
        }
    }
}

UpstreamResult run_steps(UpstreamState& st, ProcessedImage& pi,
                         const UserParams& u, bool interacting,
                         const UpstreamHooks& h)
{
    UpstreamResult r;
    auto begin = [&](WorkStep s) {
        h.progress.check();
        if (h.step) h.step(s);
    };

    const bool rgb_source = pi.has_rgb && !pi.pre_dehaze_rgb.data.empty();

    // ── Adaptive denoise (RGB sources) ──
    // First, because it fits a noise model to the image: noise must still
    // depend on brightness alone, which it no longer does after dehaze.
    {
        const bool active = pi.has_rgb && u.adaptive_denoise.is_active();
        Key k = make_adapt_key(u);
        const bool need_weight = h.debug_masks && active
                              && st.adaptive_denoise_weight.empty();
        if (k != st.adapt_key || need_weight) {
            if (interacting) {
                r.pending = true;
            } else {
                st.adapt_key.clear();   // redone if cancelled below
                st.adaptive_denoise_weight.clear();
                st.adapted = {};
                if (active && rgb_source) {
                    begin(WorkStep::adaptive_denoise);
                    StepTimer t{"Adaptive denoise", h.log_timing};
                    st.adapted = pi.pre_dehaze_rgb;
                    raw_mono::adaptive_denoise_rgb(
                        st.adapted, u.adaptive_denoise,
                        h.debug_masks ? &st.adaptive_denoise_weight : nullptr,
                        h.progress);
                }
                st.adapt_key = std::move(k);
                st.adapt_gen += 1;
            }
        }
    }
    const raw_mono::DemosaicRgbImage& source =
        st.adapted.data.empty() ? pi.pre_dehaze_rgb : st.adapted;

    // ── Denoise (on the neutral mono) ──
    // Before dehaze, which amplifies noise by a different amount at every
    // pixel: the noise profile and the measured noise describe the noise here.
    {
        Key k = make_denoise_key(u, st.adapt_gen);
        if (k != st.denoise_key) {
            if (interacting) {
                r.pending = true;
            } else if (!denoise_active(u)) {
                st.denoised = raw_mono::MonoImage{};
                st.denoise_key = std::move(k);
                st.denoise_gen += 1;
            } else {
                begin(WorkStep::denoise);
                st.denoise_key.clear();
                auto t0 = std::chrono::steady_clock::now();
                raw_mono::MonoImage from_rgb;
                if (rgb_source)
                    from_rgb = raw_mono::desaturate_rgb(source);
                const raw_mono::MonoImage& in = rgb_source ? from_rgb
                                                           : pi.filter_neutral;
                raw_mono::DenoiseParams dp = denoise_params(u, pi);
                // No profile and no sigma set by hand: measure the noise.
                // Without a usable block, denoise() falls back to MAD.
                raw_mono::NoiseCoeffs measured;
                // Its share of the time, for the progress: measured on a
                // 16 MP photo.  Only wavelet on the GPU is quick.
                const float noise_part =
                    u.denoise_mode == raw_mono::DenoiseMode::wavelet
                    && h.wavelet_denoise ? 0.25f : 0.04f;
                raw_mono::Progress progress = h.progress;
                if (dp.sigma <= 0.0f && !dp.noise_coeffs) {
                    const auto nm = raw_mono::noise::measure_flat_noise(
                        in, rgb_source ? &source : nullptr,
                        h.progress.part(0.0f, noise_part));
                    progress = h.progress.part(noise_part, 1.0f);
                    if (nm.valid()) {
                        measured.a.fill(static_cast<double>(nm.a) / in.white_level);
                        measured.b.fill(static_cast<double>(nm.b)
                                        / in.white_level / in.white_level);
                        dp.noise_coeffs    = &measured;
                        dp.raw_white_level = in.white_level;
                    }
                }
                bool on_gpu = false;
                st.denoised = raw_mono::MonoImage{};
                if (u.denoise_mode == raw_mono::DenoiseMode::wavelet
                    && h.wavelet_denoise) {
                    float sigma = raw_mono::estimate_sigma(in, dp);
                    st.denoised = h.wavelet_denoise(in, sigma,
                                                    raw_mono::wavelet_params(dp),
                                                    progress);
                    on_gpu = !st.denoised.data.empty();
                }
                if (st.denoised.data.empty())
                    st.denoised = raw_mono::denoise(in, dp, progress);
                if (h.log_timing) {
                    double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    std::printf("  [timing] Denoise %-14s %7.1f ms\n",
                                denoise_label(u.denoise_mode, on_gpu), ms);
                }
                st.denoise_key = std::move(k);
                st.denoise_gen += 1;
            }
        }
    }

    // ── Shake removal (on the neutral mono) ──
    // The path is measured on the source, so that it does not depend on the
    // denoise settings.  Strength and grain only mix the results.
    const Key shake_key = {st.adapt_gen, st.denoise_gen};
    if (shake_key != st.shake_key) {
        if (!shake_active(u)) {
            if (!interacting) {
                st.shake = {};
                st.shake_key.clear();
            }
        } else if (interacting) {
            r.pending = true;
        } else {
            begin(WorkStep::shake);
            st.shake_key.clear();
            st.shake = {};
            StepTimer t{"Shake removal", h.log_timing};
            const raw_mono::MonoImage as_shot =
                rgb_source ? raw_mono::desaturate_rgb(pi.pre_dehaze_rgb)
                           : pi.filter_neutral;
            const std::vector<uint8_t> clipped = raw_mono::shake_clip_mask(
                rgb_source ? pi.pre_dehaze_rgb.data.data() : as_shot.data.data(),
                rgb_source ? 3 : 1, as_shot.width, as_shot.height, pi.clip_level);
            const bool measure = !pi.shake_measured;
            if (measure) {
                // Diagonal of a 35 mm frame: 43.27 mm.
                const double focal = pi.metadata.focal_length_35 / 43.27
                                   * std::hypot(as_shot.width, as_shot.height);
                pi.shake_path = raw_mono::find_shake(as_shot, clipped, focal,
                                                     h.progress.part(0.0f, 0.3f),
                                                     pi.opts.verbose);
                pi.shake_measured = true;
                if (!pi.opts.quiet && !pi.shake_path.found)
                    std::printf("  Shake:      none found, photo left as it is\n");
            }
            if (pi.shake_path.found) {
                const raw_mono::MonoImage in = !st.denoised.data.empty() ? st.denoised
                    : rgb_source ? raw_mono::desaturate_rgb(source) : as_shot;
                st.shake = raw_mono::remove_shake(in, pi.shake_path, clipped,
                                                  h.progress.part(measure ? 0.3f : 0.0f, 1.0f));
            }
            st.shake_key = shake_key;
            st.shake_gen += 1;
        }
    }
    const bool use_shake = shake_active(u) && shake_key == st.shake_key
                        && !st.shake.sharp.data.empty();

    // ── New luminance → RGB, dehaze, desaturate (RGB sources) ──
    // base_rgb feeds the filter and the hue mixer, so they see the new
    // luminance too, with or without dehaze.
    if (rgb_source) {
        Key k = make_rgb_key(u, st.adapt_gen, st.denoise_gen,
                             use_shake ? st.shake_gen : 0);
        if (k != st.rgb_key) {
            if (interacting) {
                r.pending = true;
            } else {
                if (u.dehaze_strength > 0.0f) begin(WorkStep::dehaze);
                else h.progress.check();
                st.rgb_key.clear();
                pi.base_rgb = source;
                pi.filter_neutral = raw_mono::desaturate_rgb(source);
                if (use_shake || !st.denoised.data.empty()) {
                    raw_mono::MonoImage lum =
                        st.denoised.data.empty() ? pi.filter_neutral : st.denoised;
                    if (use_shake)
                        lum = raw_mono::apply_shake_removal(lum, st.shake, u.shake_strength,
                                                            u.shake_grain);
                    replace_luminance(pi.base_rgb, pi.filter_neutral, lum);
                    pi.filter_neutral = std::move(lum);
                }
                if (u.dehaze_strength > 0.0f) {
                    StepTimer t{"Dehaze", h.log_timing};
                    raw_mono::dehaze_rgb(pi.base_rgb, u.dehaze_strength,
                                         u.dehaze_distance, h.progress);
                    pi.filter_neutral = raw_mono::desaturate_rgb(pi.base_rgb);
                }
                st.rgb_key = std::move(k);
                st.rgb_gen += 1;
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
                begin(WorkStep::colour_filter);
                st.chroma_key.clear();
                pi.rgb = pi.base_rgb;
                if (u.chroma_denoise > 0.0f) {
                    StepTimer t{"Chroma denoise", h.log_timing};
                    if (h.chroma_denoise)
                        h.chroma_denoise(pi.rgb, u.chroma_denoise, h.progress);
                    else
                        raw_mono::chroma_denoise_rgb(pi.rgb, u.chroma_denoise,
                                                     h.progress);
                }
                st.chroma_key = std::move(ck);
                st.chroma_gen += 1;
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
    // The field (hue and colour strength per pixel) depends only on base_rgb;
    // it is computed on release the first time.  The gain is a table lookup
    // per pixel, so it follows the sliders while dragging.
    const bool mixer_on = pi.has_rgb && !u.hue_mix.is_zero();
    if (pi.has_rgb && (mixer_on || h.need_hue_field)) {
        const Key fk = {st.rgb_gen};
        if (fk != st.field_key) {
            if (interacting) {
                r.pending = true;
            } else {
                begin(WorkStep::hue_mixer);
                StepTimer t{"Hue field", h.log_timing};
                st.hue_field = raw_mono::compute_hue_field(pi.base_rgb, pi.rgb_to_srgb,
                                                       {}, h.progress);
                st.field_key = fk;
                st.field_gen += 1;
            }
        }
    }
    if (mixer_on) {
        const Key fk = {st.rgb_gen};
        if (st.field_key == fk) {
            Key mk = {st.field_gen};
            mk.insert(mk.end(), u.hue_mix.ev, u.hue_mix.ev + raw_mono::kHueBands);
            if (mk != st.mix_key) {
                StepTimer t{"Hue mixer gain", h.log_timing};
                st.mix = raw_mono::compute_hue_mix_gain(st.hue_field, u.hue_mix);
                st.mix_key = std::move(mk);
                st.mix_gen += 1;
                r.gain_changed = true;
            }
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
    Key fk = {st.rgb_gen, rgb_source ? 0.0 : st.denoise_gen, st.gain_gen, st.mix_gen,
              use_filter ? u.filter_strength : 0.0f,
              use_gain ? u.gain_ceiling : 0.0f};
    const bool gray_shake = !rgb_source && use_shake;
    fk.insert(fk.end(), {gray_shake ? st.shake_gen : 0.0,
                         gray_shake ? u.shake_strength : 0.0f,
                         gray_shake ? u.shake_grain : 0.0f});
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

    const raw_mono::MonoImage& luminance =
        rgb_source || st.denoised.data.empty() ? pi.filter_neutral : st.denoised;
    raw_mono::MonoImage steady;
    if (gray_shake)
        steady = raw_mono::apply_shake_removal(luminance, st.shake, u.shake_strength,
                                               u.shake_grain);
    const raw_mono::MonoImage& neutral = gray_shake ? steady : luminance;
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

    const bool pixel_sharpen_on =
        u.pixel_sharpen_enabled && u.pixel_sharpen_amount > 0.0f;
    if (interacting && (capture_sharpen_active(u) || pixel_sharpen_on)) {
        // Sharpen after release.
        st.sharpen_key.clear();
        r.pending = true;
        return r;
    }

    if (capture_sharpen_active(u)) {
        begin(WorkStep::capture_sharpen);
        StepTimer t{"Capture sharpen", h.log_timing};
        raw_mono::capture_sharpen(st.scene, capture_sharpen_params(u, pi),
                                  h.progress);
    }
    st.pixel_sharpen_mask.clear();
    if (pixel_sharpen_on) {
        begin(WorkStep::pixel_sharpen);
        StepTimer t{"Pixel sharpen", h.log_timing};
        raw_mono::pixel_sharpen(st.scene, u.pixel_sharpen_amount,
                                h.debug_masks ? &st.pixel_sharpen_mask : nullptr,
                                h.progress);
    }
    st.sharpen_key = std::move(sk);
    return r;
}

} // namespace

UpstreamResult update_upstream(UpstreamState& st, ProcessedImage& pi,
                               const UserParams& u, bool interacting,
                               const UpstreamHooks& h)
{
    try {
        return run_steps(st, pi, u, interacting, h);
    } catch (...) {
        // The scene may be half done, or missing: rebuild it next time.
        st.filter_key.clear();
        st.sharpen_key.clear();
        throw;
    }
}

bool first_filter_pending(const UpstreamState& st, const ProcessedImage& pi,
                          const UserParams& u)
{
    return pi.has_rgb && filter_active(u) && st.chroma_key.empty();
}

bool step_still_wanted(WorkStep step, const UserParams& a, const UserParams& b,
                       const ProcessedImage& pi)
{
    if (a.lens_correction != b.lens_correction) return false;
    if (step == WorkStep::lens_correction) return true;
    if (make_adapt_key(a) != make_adapt_key(b)) return false;
    if (step == WorkStep::adaptive_denoise) return true;
    if (make_denoise_key(a, 0) != make_denoise_key(b, 0)) return false;
    if (step == WorkStep::denoise) return true;
    if (step == WorkStep::shake) return shake_active(b);
    if (make_rgb_key(a, 0, 0, shake_active(a)) != make_rgb_key(b, 0, 0, shake_active(b)))
        return false;
    if (step == WorkStep::dehaze || step == WorkStep::hue_mixer) return true;
    if (a.chroma_denoise != b.chroma_denoise
        || filter_active(a) != filter_active(b)) return false;
    if (step == WorkStep::colour_filter) return true;
    for (int c = 0; c < 3; ++c)
        if (a.filter_weights[c] != b.filter_weights[c]
            || a.channel_brightness[c] != b.channel_brightness[c]) return false;
    return a.filter_strength == b.filter_strength
        && a.gain_ceiling == b.gain_ceiling
        && a.hue_mix == b.hue_mix
        && sharpen_key(a, pi) == sharpen_key(b, pi);
}
