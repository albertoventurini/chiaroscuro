// The upstream steps are shared by export (render_mono) and the preview
// (update_upstream with a persistent state).  The preview updates
// incrementally: each step reruns only when its inputs change, and during a
// drag the slow steps are deferred.  These tests check that, after any edit,
// the preview's incrementally updated scene is bit-identical to a fresh
// export render, so that a step that forgets one of its inputs (and shows a
// stale result) fails here.  They also check that each edit changes the
// output, so the comparison is not vacuous.

#include "pipeline_runner.h"
#include "background_job.h"
#include "upstream.h"
#include "noise_estimate.h"
#include "wavelet_utils.h"

#if HAS_PREVIEW
#include "denoise_wavelet_gpu.h"
#endif
#include "raw_mono/adaptive_denoise_rgb.h"
#include "raw_mono/dehaze.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/denoise.h"
#include "raw_mono/geometry.h"
#include "synthetic_raw.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <random>
#include <set>
#include <vector>

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    auto t0_ = std::chrono::steady_clock::now(); \
    name(); \
    std::printf(" OK (%.1f s)\n", std::chrono::duration<double>( \
        std::chrono::steady_clock::now() - t0_).count()); \
} while(0)

using raw_mono::UserParams;

namespace {

constexpr int W = 128, H = 96;
constexpr float WL = 4095.0f;
// GPU twins vs CPU: measured 137 dB with denoise, 132 dB without (12-bit,
// relative to white).  45 dB leaves room for driver differences.
constexpr double GPU_MIN_PSNR_DB = 45.0;

// Deterministic noise in [-1, 1]
float noise(uint32_t& s)
{
    s = s * 1664525u + 1013904223u;
    return static_cast<float>(s >> 8) / static_cast<float>(1u << 23) - 1.0f;
}

// The scenes are too small to measure shake on (test_shake does that), so
// they come with the camera's path.
void add_known_shake(ProcessedImage& pi)
{
    pi.shake_measured = true;
    pi.shake_path.found = true;
    pi.shake_path.width = W;
    pi.shake_path.height = H;
    pi.shake_path.focal_px = std::hypot(W, H);
    pi.shake_path.c = {2.0, 0.3, -1.0, 0.2, 0.5, 0.0};
    for (float& c : pi.clip_level) c = WL;
}

// A colour scene with gradients, edges and fine texture, plus noise.
ProcessedImage make_rgb_image()
{
    ProcessedImage pi;
    raw_mono::DemosaicRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.white_level = WL;
    rgb.data.resize(static_cast<size_t>(W) * H * 3);
    uint32_t s = 12345;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float fx = float(x) / W, fy = float(y) / H;
            float r = 0.15f + 0.6f * fx;
            float g = 0.2f + 0.5f * fy;
            float b = 0.5f - 0.3f * fx * fy;
            if (x > W / 2 && y > H / 3 && y < 2 * H / 3) { r = 0.8f; g = 0.2f; b = 0.1f; }
            float tex = 0.04f * std::sin(x * 1.3f) * std::sin(y * 0.9f);
            float* p = &rgb.data[(static_cast<size_t>(y) * W + x) * 3];
            p[0] = WL * std::max(0.0f, r + tex + 0.02f * noise(s));
            p[1] = WL * std::max(0.0f, g + tex + 0.02f * noise(s));
            p[2] = WL * std::max(0.0f, b + tex + 0.02f * noise(s));
        }
    }
    pi.has_rgb = true;
    pi.pre_dehaze_rgb = rgb;
    pi.base_rgb = rgb;
    pi.rgb = rgb;
    pi.filter_neutral = raw_mono::desaturate_rgb(rgb);
    pi.mono = pi.filter_neutral;
    pi.metadata.white_level = WL;
    pi.metadata.iso = 400.0f;
    add_known_shake(pi);
    return pi;
}

ProcessedImage make_gray_image()
{
    ProcessedImage pi;
    raw_mono::MonoImage m;
    m.width = W;
    m.height = H;
    m.white_level = WL;
    m.data.resize(static_cast<size_t>(W) * H);
    uint32_t s = 777;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            m.data[static_cast<size_t>(y) * W + x] =
                WL * (0.2f + 0.6f * float(x) / W + 0.03f * noise(s));
    pi.has_rgb = false;
    pi.filter_neutral = m;
    pi.mono = m;
    pi.metadata.white_level = WL;
    add_known_shake(pi);
    return pi;
}

// An edit with most steps on, so that every setting has something to act
// on.  Adaptive denoise is off: it has a fixed calibration cost of ~0.3 s
// per run, so only the edits that need it turn it on (Edit::adaptive).
UserParams busy_edit()
{
    UserParams u;
    u.dehaze_enabled = true;
    u.dehaze_strength = 0.3f;
    u.dehaze_distance = 0.2f;
    u.denoise_enabled = true;
    u.denoise_strength = 0.8f;
    u.filter_name = "red";
    u.filter_weights[0] = 0.7f;
    u.filter_weights[1] = 0.2f;
    u.filter_weights[2] = 0.1f;
    u.filter_strength = 1.0f;
    u.chroma_denoise = 1.0f;
    u.sharpen_enabled = true;
    u.sharpen_auto = false;
    u.sharpen_sigma = 0.7f;
    u.sharpen_iterations = 5;
    u.pixel_sharpen_enabled = true;
    u.pixel_sharpen_amount = 0.3f;
    return u;
}

raw_mono::MonoImage fresh(const ProcessedImage& src, const UserParams& u)
{
    ProcessedImage pi = src;
    UpstreamState st;
    update_upstream(st, pi, u, /*interacting=*/false);
    return st.scene;
}

bool same(const raw_mono::MonoImage& a, const raw_mono::MonoImage& b)
{
    return a.width == b.width && a.height == b.height && a.data == b.data;
}

struct Edit {
    const char* name;
    std::function<void(UserParams&)> apply;
    bool adaptive = false;   // start from busy_edit() with adaptive denoise on
};

// Every input of every step.  A new setting read by update_upstream()
// belongs here.
std::vector<Edit> all_edits()
{
    return {
        {"shake_enabled",        [](UserParams& u) { u.shake_enabled = true; }},
        {"shake_strength",       [](UserParams& u) { u.shake_enabled = true; u.shake_strength = 0.4f; }},
        {"shake_grain",          [](UserParams& u) { u.shake_enabled = true; u.shake_grain = 0.0f; }},
        {"dehaze_enabled",       [](UserParams& u) { u.dehaze_enabled = false; }},
        {"dehaze_strength",      [](UserParams& u) { u.dehaze_strength = 0.6f; }},
        {"dehaze_distance",      [](UserParams& u) { u.dehaze_distance = 0.6f; }},
        {"adaptive.enabled",     [](UserParams& u) { u.adaptive_denoise.enabled = false; }, true},
        {"adaptive.smooth",      [](UserParams& u) { u.adaptive_denoise.smooth_denoise = 0.3f; }, true},
        {"adaptive.shadow",      [](UserParams& u) { u.adaptive_denoise.shadow_denoise = 0.9f;
                                                     u.adaptive_denoise.smooth_denoise = 0.2f; }, true},
        {"adaptive.shadow_thr",  [](UserParams& u) { u.adaptive_denoise.shadow_threshold = 0.6f;
                                                     u.adaptive_denoise.smooth_denoise = 0.2f; }, true},
        {"adaptive.detail",      [](UserParams& u) { u.adaptive_denoise.detail_protect = 0.0f; }, true},
        {"adaptive.radius",      [](UserParams& u) { u.adaptive_denoise.structure_radius = 7.0f; }, true},
        {"adaptive.detail_thr",  [](UserParams& u) { u.adaptive_denoise.detail_threshold = 0.3f; }, true},
        {"denoise_enabled",      [](UserParams& u) { u.denoise_enabled = false; }},
        {"denoise_strength",     [](UserParams& u) { u.denoise_strength = 0.3f; }},
        {"denoise_mode nlm",     [](UserParams& u) { u.denoise_mode = raw_mono::DenoiseMode::nlm; }},
        {"denoise_mode bm3d",    [](UserParams& u) { u.denoise_mode = raw_mono::DenoiseMode::bm3d; }},
        {"denoise_sigma",        [](UserParams& u) { u.denoise_sigma = 200.0f; }},
        {"denoise_edge_aware",   [](UserParams& u) { u.denoise_edge_aware = !u.denoise_edge_aware; }},
        {"nlm_patch",            [](UserParams& u) { u.denoise_mode = raw_mono::DenoiseMode::nlm;
                                                     u.nlm_patch = 1; }},
        {"nlm_search",           [](UserParams& u) { u.denoise_mode = raw_mono::DenoiseMode::nlm;
                                                     u.nlm_search = 3; }},
        {"chroma_denoise",       [](UserParams& u) { u.chroma_denoise = 0.4f; }},
        {"filter_weights",       [](UserParams& u) { u.filter_weights[0] = 0.1f;
                                                     u.filter_weights[2] = 0.7f; }},
        {"filter neutral",       [](UserParams& u) { u.filter_weights[0] = u.filter_weights[1]
                                                         = u.filter_weights[2] = 1.0f; }},
        {"channel_brightness",   [](UserParams& u) { u.channel_brightness[1] = 0.7f; }},
        {"filter_strength",      [](UserParams& u) { u.filter_strength = 0.4f; }},
        {"filter_strength 0",    [](UserParams& u) { u.filter_strength = 0.0f; }},
        {"gain_ceiling",         [](UserParams& u) { u.filter_weights[0] = 1.4f;
                                                     u.gain_ceiling = 1.1f; }},
        {"hue_mix",              [](UserParams& u) { u.hue_mix.ev[5] = -1.5f;
                                                     u.hue_mix.ev[3] = 1.0f; }},
        {"hue_mix + ceiling",    [](UserParams& u) { u.hue_mix.ev[0] = 2.0f;
                                                     u.gain_ceiling = 1.2f; }},
        {"hue_mix, no filter",   [](UserParams& u) { u.hue_mix.ev[1] = -1.0f;
                                                     u.filter_strength = 0.0f; }},
        {"sharpen_enabled",      [](UserParams& u) { u.sharpen_enabled = false; }},
        {"sharpen_sigma",        [](UserParams& u) { u.sharpen_sigma = 1.2f; }},
        {"sharpen_iterations",   [](UserParams& u) { u.sharpen_iterations = 12; }},
        {"sharpen_damping",      [](UserParams& u) { u.sharpen_damping = 0.5f; }},
        {"sharpen_range_sigma",  [](UserParams& u) { u.sharpen_range_sigma = 0.0f; }},
        {"sharpen_auto",         [](UserParams& u) { u.sharpen_auto = true; u.sharpen_sigma = 0.0f; }},
        {"pixel_sharpen_enabled",[](UserParams& u) { u.pixel_sharpen_enabled = false; }},
        {"pixel_sharpen_amount", [](UserParams& u) { u.pixel_sharpen_amount = 0.8f; }},
    };
}

// The preview's sequence for one edit: some frames while dragging, then
// the release frame.
void preview_edit(UpstreamState& st, ProcessedImage& pi, const UserParams& u)
{
    update_upstream(st, pi, u, /*interacting=*/true);
    update_upstream(st, pi, u, /*interacting=*/true);
    update_upstream(st, pi, u, /*interacting=*/false);
}

} // namespace

// Each edit, applied to a preview state built for busy_edit(), gives the
// same scene as a fresh render, and differs from the scene before it.
static void check_each_edit(bool adaptive)
{
    const ProcessedImage src = make_rgb_image();

    // The preview state for the base edit, built once and copied.
    UserParams base_u = busy_edit();
    base_u.adaptive_denoise.enabled = adaptive;
    ProcessedImage base_pi = src;
    UpstreamState base_st;
    update_upstream(base_st, base_pi, base_u, false);
    const raw_mono::MonoImage& before = base_st.scene;
    assert(same(before, fresh(src, base_u)));

    bool ok = true;
    for (const auto& e : all_edits()) {
        if (e.adaptive != adaptive) continue;
        UserParams u = base_u;
        e.apply(u);

        ProcessedImage pi = base_pi;
        UpstreamState st = base_st;
        preview_edit(st, pi, u);

        const raw_mono::MonoImage want = fresh(src, u);
        if (same(want, before)) {
            std::printf("\n    edit '%s' has no effect", e.name);
            ok = false;
        }
        if (!same(st.scene, want)) {
            std::printf("\n    edit '%s': preview differs from export", e.name);
            ok = false;
        }
    }
    assert(ok);
}

static void test_each_edit_matches_fresh_render() { check_each_edit(false); }

static void test_each_adaptive_edit_matches_fresh_render() { check_each_edit(true); }

// All edits applied one after another to one preview state (as in a real
// session), then undone in reverse, matching a fresh render at every step.
// The adaptive denoise edits are left out for time; the test above has them.
static void test_edit_sequence_matches_fresh_render()
{
    const ProcessedImage src = make_rgb_image();
    UserParams u = busy_edit();
    ProcessedImage pi = src;
    UpstreamState st;
    update_upstream(st, pi, u, false);

    std::vector<Edit> edits;
    for (const auto& e : all_edits())
        if (!e.adaptive) edits.push_back(e);

    std::vector<UserParams> history{u};
    bool ok = true;
    for (const auto& e : edits) {
        e.apply(u);
        history.push_back(u);
        preview_edit(st, pi, u);
        if (!same(st.scene, fresh(src, u))) {
            std::printf("\n    after '%s': preview differs from export", e.name);
            ok = false;
        }
    }
    for (auto it = history.rbegin(); it != history.rend(); ++it) {
        preview_edit(st, pi, *it);
        if (!same(st.scene, fresh(src, *it))) {
            std::printf("\n    undo: preview differs from export");
            ok = false;
            break;
        }
    }
    assert(ok);
}

// Mid-drag, the scene is built from the previous slow-step results; after
// release it is complete.
static void test_drag_then_release()
{
    const ProcessedImage src = make_rgb_image();
    UserParams u = busy_edit();
    u.adaptive_denoise.enabled = true;
    ProcessedImage pi = src;
    UpstreamState st;
    update_upstream(st, pi, u, false);
    assert(same(st.scene, fresh(src, u)));

    u.denoise_strength = 0.2f;
    UpstreamResult r = update_upstream(st, pi, u, true);
    assert(r.pending);
    r = update_upstream(st, pi, u, false);
    assert(!r.pending && r.scene_changed);
    assert(same(st.scene, fresh(src, u)));

    // Nothing changed: nothing reruns.
    r = update_upstream(st, pi, u, false);
    assert(!r.pending && !r.scene_changed && !r.gain_changed);
}

// The hue mixer: the first field waits for release; after that the gain
// follows the slider while dragging.
static void test_hue_mix_drag_then_release()
{
    const ProcessedImage src = make_rgb_image();
    UserParams u = busy_edit();
    ProcessedImage pi = src;
    UpstreamState st;
    update_upstream(st, pi, u, false);
    const raw_mono::MonoImage before = st.scene;

    u.hue_mix.ev[5] = -1.0f;
    UpstreamResult r = update_upstream(st, pi, u, true);
    assert(r.pending && !r.scene_changed && st.mix.empty());
    assert(same(st.scene, before));
    r = update_upstream(st, pi, u, false);
    assert(!r.pending && r.scene_changed && !st.mix.empty());
    assert(same(st.scene, fresh(src, u)));

    u.hue_mix.ev[5] = -2.0f;
    r = update_upstream(st, pi, u, true);
    assert(r.scene_changed && r.gain_changed);
    const double drag_gen = st.mix_gen;
    r = update_upstream(st, pi, u, false);
    assert(!r.pending && st.mix_gen == drag_gen);   // already final
    assert(same(st.scene, fresh(src, u)));

    // Dragging another slider does not touch the mixer gain.
    const double gen = st.mix_gen;
    u.filter_strength = 0.5f;
    r = update_upstream(st, pi, u, true);
    assert(st.mix_gen == gen);

    // Back to zero: the mixer is dropped.
    u.filter_strength = busy_edit().filter_strength;
    u.hue_mix = {};
    update_upstream(st, pi, u, false);
    assert(st.mix.empty());
    assert(same(st.scene, fresh(src, u)));
}

// The preview starts from load_and_process()'s base_rgb, which already has
// dehaze but no denoise; mark_rgb_current() must not skip a change.
static void test_mark_rgb_current()
{
    for (bool denoise : {false, true}) {
        ProcessedImage src = make_rgb_image();
        UserParams loaded = busy_edit();
        loaded.denoise_enabled = denoise;
        // What load_and_process() leaves behind
        raw_mono::dehaze_rgb(src.base_rgb, loaded.dehaze_strength,
                             loaded.dehaze_distance);
        src.filter_neutral = raw_mono::desaturate_rgb(src.base_rgb);

        ProcessedImage pi = src;
        UpstreamState st;
        st.mark_rgb_current(loaded);
        update_upstream(st, pi, loaded, false);
        assert(same(st.scene, fresh(src, loaded)));

        // A snapshot restored over the loaded edit with different dehaze.
        UserParams restored = loaded;
        restored.dehaze_strength = 0.7f;
        ProcessedImage pi2 = src;
        UpstreamState st2;
        st2.mark_rgb_current(loaded);
        update_upstream(st2, pi2, restored, false);
        assert(same(st2.scene, fresh(src, restored)));

        // Denoise switched on or off after loading.
        restored = loaded;
        restored.denoise_enabled = !denoise;
        preview_edit(st, pi, restored);
        assert(same(st.scene, fresh(src, restored)));
    }
}

// The order of the noise-sensitive steps: adaptive denoise, denoise, dehaze.
// Dehaze amplifies noise unevenly, so both denoisers must come before it.
static raw_mono::MonoImage denoise_then_dehaze(raw_mono::DemosaicRgbImage rgb,
                                               const UserParams& u)
{
    if (u.adaptive_denoise.is_active())
        raw_mono::adaptive_denoise_rgb(rgb, u.adaptive_denoise);
    const raw_mono::MonoImage mono = raw_mono::desaturate_rgb(rgb);
    raw_mono::DenoiseParams dp;
    dp.strength = u.denoise_strength;
    raw_mono::NoiseCoeffs nc;
    const auto nm = raw_mono::noise::measure_flat_noise(mono);
    assert(nm.valid());
    nc.a.fill(nm.a / static_cast<double>(mono.white_level));
    nc.b.fill(nm.b / static_cast<double>(mono.white_level) / mono.white_level);
    dp.noise_coeffs = &nc;
    dp.raw_white_level = mono.white_level;
    const raw_mono::MonoImage clean = raw_mono::denoise(mono, dp);
    for (size_t i = 0; i < mono.data.size(); ++i)
        for (int c = 0; c < 3; ++c)
            rgb.data[i * 3 + c] += clean.data[i] - mono.data[i];
    raw_mono::dehaze_rgb(rgb, u.dehaze_strength, u.dehaze_distance);
    return raw_mono::desaturate_rgb(rgb);
}

static void check_order(bool adaptive)
{
    const ProcessedImage src = make_rgb_image();
    UserParams u;
    u.dehaze_enabled = true;
    u.dehaze_strength = 0.6f;
    u.dehaze_distance = 0.5f;
    u.denoise_enabled = true;
    u.denoise_strength = 1.0f;
    u.adaptive_denoise.enabled = adaptive;
    u.sharpen_enabled = false;
    u.pixel_sharpen_enabled = false;
    const raw_mono::MonoImage got = fresh(src, u);
    const raw_mono::MonoImage want = denoise_then_dehaze(src.pre_dehaze_rgb, u);
    float worst = 0.0f;
    for (size_t i = 0; i < got.data.size(); ++i)
        worst = std::max(worst, std::fabs(got.data[i] - want.data[i]) / WL);
    std::printf("[largest difference %.6f] ", worst);
    assert(worst < 1e-5f);
}

static void test_denoise_runs_before_dehaze() { check_order(false); }
static void test_adaptive_denoise_runs_first() { check_order(true); }

// The filter reads the denoised RGB, with dehaze off as well.
static void test_filter_reads_denoised_rgb()
{
    const ProcessedImage src = make_rgb_image();
    UserParams u = busy_edit();
    u.dehaze_strength = 0.0f;
    ProcessedImage pi = src;
    UpstreamState st;
    update_upstream(st, pi, u, false);
    const raw_mono::MonoImage lum = raw_mono::desaturate_rgb(pi.base_rgb);
    for (size_t i = 0; i < lum.data.size(); ++i)
        assert(std::fabs(lum.data[i] - st.denoised.data[i]) < 1e-3f * WL);
    const std::vector<float> gain = st.gain;
    u.denoise_enabled = false;
    preview_edit(st, pi, u);
    assert(st.gain != gain);
    assert(pi.base_rgb.data == src.pre_dehaze_rgb.data);
}

// Switched off, dehaze keeps its amount but does nothing.
static void test_dehaze_off_is_amount_zero()
{
    const ProcessedImage src = make_rgb_image();
    UserParams off = busy_edit(), zero = busy_edit();
    off.dehaze_enabled = false;
    zero.dehaze_strength = 0.0f;
    assert(same(fresh(src, off), fresh(src, zero)));
    assert(!same(fresh(src, off), fresh(src, busy_edit())));
}

// Dehaze comes after denoise, so its slider does not rerun denoise.
static void test_dehaze_does_not_rerun_denoise()
{
    const ProcessedImage src = make_rgb_image();
    UserParams u = busy_edit();
    ProcessedImage pi = src;
    UpstreamState st;
    update_upstream(st, pi, u, false);
    const double denoise_gen = st.denoise_gen, rgb_gen = st.rgb_gen;
    u.dehaze_strength = 0.7f;
    UpstreamResult r = update_upstream(st, pi, u, true);
    assert(r.pending && st.rgb_gen == rgb_gen);
    r = update_upstream(st, pi, u, false);
    assert(!r.pending && r.scene_changed);
    assert(st.rgb_gen != rgb_gen && st.denoise_gen == denoise_gen);
    assert(same(st.scene, fresh(src, u)));
}

// Grayscale sources skip the RGB steps but still denoise and sharpen.
static void test_grayscale_source()
{
    const ProcessedImage src = make_gray_image();
    UserParams u;
    u.denoise_enabled = false;
    u.sharpen_enabled = false;
    u.pixel_sharpen_enabled = false;
    const raw_mono::MonoImage plain = fresh(src, u);
    assert(same(plain, src.filter_neutral));

    ProcessedImage pi = src;
    UpstreamState st;
    update_upstream(st, pi, u, false);
    u.denoise_enabled = true;
    u.denoise_strength = 1.0f;
    preview_edit(st, pi, u);
    assert(!same(st.scene, plain));
    assert(same(st.scene, fresh(src, u)));

    u.sharpen_enabled = true;
    u.sharpen_auto = false;
    u.sharpen_sigma = 0.8f;
    preview_edit(st, pi, u);
    assert(same(st.scene, fresh(src, u)));
}

// Export is the shared steps followed by geometry.
static void test_render_mono_is_upstream_then_geometry()
{
    const ProcessedImage src = make_rgb_image();
    UserParams u = busy_edit();
    u.geometry.rotation = 3.0f;

    ProcessedImage pi = src;
    pi.display_params.user = u;
    render_mono(pi);

    raw_mono::MonoImage want = fresh(src, u);
    raw_mono::apply_geometry(want, u.geometry);
    assert(same(pi.mono, want));
}

// The same scene as if its camera had a noise profile.  a and b are large
// (and one b negative, as in some real profiles) so that the noise level
// varies strongly with brightness.
static ProcessedImage with_noise_profile(ProcessedImage pi)
{
    pi.noise_profile_loaded = true;
    pi.raw_white_level = WL;
    pi.noise_aware.raw_white_level = WL;
    pi.noise_aware.coeffs.a = {4e-4, 2e-4, 3e-4};
    pi.noise_aware.coeffs.b = {1e-6, -2e-5, 1e-6};
    const float gain[4] = {1.9f, 1.0f, 1.6f, 1.0f};
    for (int c = 0; c < 4; ++c) pi.noise_aware.eff_gain[c] = gain[c];
    return pi;
}

// --noise-profile must reach denoise whatever the demosaic, except where the
// profile does not describe the demosaiced data (LibRaw's own scaling).
static void test_noise_profile_loaded_for_every_demosaic()
{
    using FM = Options::FusionMode;
    // A Sony ILCE-7M3 file, a camera in the bundled database.
    synthetic_raw::TempFile f(synthetic_raw::make_arw2());
    auto loaded = [&](FM mode, bool profile) {
        Options opts;
        opts.quiet = true;
        opts.no_sidecar = true;
        opts.fusion = mode;
        opts.noise_profile = profile;
        ProcessedImage pi = load_and_process(f.path.c_str(), opts);
        assert(!pi.noise_profile_loaded || pi.noise_aware.coeffs.a[1] > 0.0);
        return pi.noise_profile_loaded;
    };
    assert(Options{}.fusion == FM::rcd);
    for (FM m : {FM::rcd, FM::amaze_native, FM::bilinear, FM::native})
        assert(loaded(m, true));
    assert(!loaded(FM::rcd, false));
    assert(!loaded(FM::libraw, true));
}

// The noise wavelet denoise assumes in each layer, against white noise that
// went through RCD and desaturation.  Both the detail layers (thresholds) and
// the image before each blur (edge-aware range).
static void test_wavelet_noise_matches_measurement()
{
    const int w = 1200, h = 1200, layers = 5, margin = 100;
    raw_mono::ProcessingBuffer buf;
    buf.width = w; buf.height = h;
    buf.filters = 0x94949494; buf.white_level = 16383;
    buf.data.resize(static_cast<size_t>(w) * h);
    std::mt19937 rng(3);
    std::normal_distribution<float> noise(4000.0f, 40.0f);
    for (auto& v : buf.data) v = noise(rng);
    std::vector<float> cur = raw_mono::desaturate_rgb(
        raw_mono::rcd_demosaic_native(buf, nullptr).rgb).data;

    auto sigma = [&](const std::vector<float>& a) {
        double sum = 0, sq = 0; size_t n = 0;
        for (int y = margin; y < h - margin; ++y)
            for (int x = margin; x < w - margin; ++x, ++n) {
                const double v = a[static_cast<size_t>(y) * w + x] - 4000.0;
                sum += v; sq += v * v;
            }
        return std::sqrt(sq / n - (sum / n) * (sum / n));
    };
    const auto kind = raw_mono::LayerNoise::demosaiced_mono;
    const double pixel = sigma(cur);
    double finest = 0;
    std::vector<float> next(cur.size()), tmp(cur.size()), detail(cur.size());
    for (int s = 0; s < layers; ++s) {
        const double before = sigma(cur);
        raw_mono::detail::atrous_blur(cur.data(), next.data(), tmp.data(), w, h, 1 << s);
        for (size_t i = 0; i < cur.size(); ++i) detail[i] = cur[i] - next[i];
        const double layer = sigma(detail);
        if (s == 0) finest = layer;
        auto near = [](double got, double want) { return std::fabs(got / want - 1) < 0.1; };
        // Relative to the pixel noise (profile) and to the finest layer (MAD)
        assert(near(raw_mono::detail::wavelet_range_noise(kind, s, true), before / pixel));
        assert(near(raw_mono::detail::wavelet_range_noise(kind, s, false), before / finest));
        assert(near(raw_mono::detail::wavelet_layer_noise(kind, s, true), layer / pixel));
        assert(near(raw_mono::detail::wavelet_layer_noise(kind, s, false), layer / finest));
        cur.swap(next);
    }
}

// A grey ramp with sensor noise (variance 2*Y + 400), through RCD.  With
// `texture`, fine texture covers all but a 48 px strip in every 256 rows.
struct NoisyRamp { raw_mono::DemosaicRgbImage clean, noisy; };

static NoisyRamp make_noisy_ramp(bool texture)
{
    const int w = 1280, h = 1024;
    raw_mono::ProcessingBuffer clean;
    clean.width = w; clean.height = h;
    clean.filters = 0x94949494; clean.white_level = 16383;
    clean.data.resize(static_cast<size_t>(w) * h);
    raw_mono::ProcessingBuffer noisy = clean;
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    // Texture with detail at several scales: smoothed white noise plus finer
    std::vector<float> fine(clean.data.size()), broad(fine.size()), tmp(fine.size());
    for (auto& v : fine) v = normal(rng);
    raw_mono::detail::atrous_blur(fine.data(), broad.data(), tmp.data(), w, h, 1);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            float v = 500.0f + 8000.0f * x / w;
            if (texture && y % 256 >= 48) v *= 1.0f + 0.4f * broad[i];
            clean.data[i] = v;
            noisy.data[i] = v + std::sqrt(2.0f * v + 400.0f) * normal(rng);
        }
    return {raw_mono::rcd_demosaic_native(clean, nullptr).rgb,
            raw_mono::rcd_demosaic_native(noisy, nullptr).rgb};
}

// The measured noise against the noise actually left after the demosaic, with
// and without texture.
static void test_flat_noise_measurement_ignores_texture()
{
    for (bool texture : {false, true}) {
        const NoisyRamp r = make_noisy_ramp(texture);
        const auto clean = raw_mono::desaturate_rgb(r.clean);
        const auto noisy = raw_mono::desaturate_rgb(r.noisy);
        const auto nm = raw_mono::noise::measure_flat_noise(noisy);
        assert(nm.valid());
        const int w = clean.width, h = clean.height;
        for (int x0 : {w / 8, w / 2, 7 * w / 8}) {
            double sq = 0, level = 0; size_t n = 0;
            for (int y = 16; y < h - 16; ++y)
                for (int x = x0 - 40; x < x0 + 40; ++x, ++n) {
                    // the flat strips only, where the noise has one level
                    if (texture && (y % 256 < 8 || y % 256 >= 40)) { --n; continue; }
                    const size_t i = static_cast<size_t>(y) * w + x;
                    const double d = noisy.data[i] - clean.data[i];
                    sq += d * d; level += clean.data[i];
                }
            const double want = std::sqrt(sq / n);
            const double got = std::sqrt(nm.a * level / n + nm.b);
            assert(std::fabs(got / want - 1) < 0.15);
        }
        // Not vacuous: the single MAD number does read the texture as noise
        const double mid = std::sqrt(nm.a * 4500.0 + nm.b);
        const double mad = raw_mono::estimate_sigma_mad(noisy) / 0.79;
        std::printf("[MAD/measured %.2f] ", mad / mid);
        if (texture) assert(mad > 1.5 * mid);
    }
}

// Clipped areas have lost their noise.  Taken as a sample they pulled the whole
// estimate towards zero, and denoise did nothing.
static void test_flat_noise_measurement_skips_clipped_areas()
{
    const NoisyRamp r = make_noisy_ramp(false);
    const auto noisy = raw_mono::desaturate_rgb(r.noisy);
    const auto want = raw_mono::noise::measure_flat_noise(noisy, &r.noisy);
    assert(want.valid());
    // The right fifth blown in all channels, or in green only.  0.8 of the
    // white level: white balance leaves blown areas below it.
    // Then green lost at black in the darkest fifth, noise and all.
    for (int kind : {0, 1, 2}) {
        raw_mono::DemosaicRgbImage rgb = r.noisy;
        const int x0 = kind == 2 ? 0 : rgb.width * 4 / 5;
        for (int y = 0; y < rgb.height; ++y)
            for (int x = x0; x < x0 + rgb.width / 5; ++x)
                for (int c = 0; c < 3; ++c)
                    if (kind == 0 || c == 1)
                        rgb.data[(static_cast<size_t>(y) * rgb.width + x) * 3 + c] =
                            kind == 2 ? 0.0f : 0.8f * rgb.white_level;
        const auto got = raw_mono::noise::measure_flat_noise(
            raw_mono::desaturate_rgb(rgb), &rgb);
        assert(got.valid());
        for (float level : {1000.0f, 4000.0f}) {
            const double ratio = std::sqrt((got.a * level + got.b)
                                           / (want.a * level + want.b));
            std::printf("[%.2f] ", ratio);
            assert(std::fabs(ratio - 1) < 0.1);
        }
    }
    // Blue carries hardly any of the luminance noise: losing it loses no block
    raw_mono::DemosaicRgbImage no_blue = r.noisy;
    for (size_t i = 2; i < no_blue.data.size(); i += 3) no_blue.data[i] = 0.0f;
    assert(raw_mono::noise::measure_flat_noise(
        raw_mono::desaturate_rgb(no_blue), &no_blue).valid());
}

// Where texture grows with brightness the best line would need negative noise
// at black.  The line must then still not pass above what was measured.
static void test_flat_noise_line_stays_on_the_measurements()
{
    const int w = 1280, h = 1024;
    raw_mono::MonoImage img;
    img.width = w; img.height = h; img.white_level = 16383;
    img.data.resize(static_cast<size_t>(w) * h);
    std::mt19937 rng(4);
    std::normal_distribution<float> normal;
    // sigma = 5 % of the level everywhere: variance is a parabola through 0
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float v = 500.0f + 8000.0f * x / w;
            img.data[static_cast<size_t>(y) * w + x] = v * (1.0f + 0.05f * normal(rng));
        }
    const auto nm = raw_mono::noise::measure_flat_noise(img);
    assert(nm.valid());
    // White noise: the finest layer holds 0.89 of it, not 0.79
    const double dark = std::sqrt(nm.a * 900.0 + nm.b) / (0.05 * 900.0 * 0.89 / 0.79);
    std::printf("[at the dark end %.2f] ", dark);
    assert(dark < 1.15);
}

// Without a profile, denoise must not remove fine texture as if it were noise:
// it has to come as close to the clean image as when told the exact noise.
// (Not closer than the noisy input: with this much texture, wavelet denoise
// does not manage that even with the exact noise.)
static void test_denoise_without_profile_keeps_texture()
{
    const NoisyRamp r = make_noisy_ramp(true);
    ProcessedImage pi;
    pi.has_rgb = true;
    pi.pre_dehaze_rgb = pi.base_rgb = pi.rgb = r.noisy;
    pi.filter_neutral = pi.mono = raw_mono::desaturate_rgb(r.noisy);
    pi.metadata.white_level = r.noisy.white_level;
    const auto clean = raw_mono::desaturate_rgb(r.clean);
    auto error = [&](const raw_mono::MonoImage& m) {
        double sq = 0;
        for (size_t i = 0; i < m.data.size(); ++i) {
            const double d = m.data[i] - clean.data[i];
            sq += d * d;
        }
        return std::sqrt(sq / m.data.size());
    };
    // The exact noise as a profile: 2*Y + 400, times what the demosaic leaves
    double level = 0;
    for (float v : clean.data) level += v;
    level /= clean.data.size();
    const double noisy_err = error(pi.mono);
    const double left = noisy_err * noisy_err / (2.0 * level + 400.0);
    ProcessedImage exact = pi;
    const double wl = r.noisy.white_level;
    exact.noise_profile_loaded = true;
    exact.raw_white_level = r.noisy.white_level;
    exact.noise_aware.coeffs.a.fill(2.0 * left / wl);
    exact.noise_aware.coeffs.b.fill(400.0 * left / wl / wl);
    for (float& g : exact.noise_aware.eff_gain) g = 1.0f;

    UserParams u;
    u.sharpen_enabled = u.pixel_sharpen_enabled = false;
    u.denoise_enabled = true;
    u.denoise_strength = 1.0f;
    const double best = error(fresh(exact, u));
    const double got = error(fresh(pi, u));
    std::printf("[rms error: input %.1f, exact noise %.1f, measured %.1f] ",
                noisy_err, best, got);
    assert(got < 1.05 * best);
}

// Denoise takes its noise level from the profile, unless a sigma is given.
static void test_denoise_uses_noise_profile()
{
    const ProcessedImage plain = make_rgb_image();
    const ProcessedImage prof = with_noise_profile(plain);
    UserParams u = busy_edit();
    assert(!same(fresh(prof, u), fresh(plain, u)));
    u.denoise_sigma = 60.0f;
    assert(same(fresh(prof, u), fresh(plain, u)));
}

// Adaptive denoise removes most of the noise first, so the profile no longer
// describes what is left: denoise measures the image instead.
static void test_adaptive_denoise_turns_profile_off()
{
    const ProcessedImage plain = make_rgb_image();
    const ProcessedImage prof = with_noise_profile(plain);
    UserParams u = busy_edit();
    u.adaptive_denoise.enabled = true;
    assert(same(fresh(prof, u), fresh(plain, u)));
}

#if HAS_PREVIEW
// The preview's GPU twins (wavelet denoise, chroma denoise) against the
// CPU path that export uses: different implementations, so equal within a
// tolerance rather than bit for bit.
static double psnr(const raw_mono::MonoImage& a, const raw_mono::MonoImage& b)
{
    double se = 0.0;
    for (size_t i = 0; i < a.data.size(); ++i) {
        double d = a.data[i] - b.data[i];
        se += d * d;
    }
    double mse = se / a.data.size();
    return mse > 0.0 ? 10.0 * std::log10(double(WL) * WL / mse) : 999.0;
}

static void test_gpu_twins_match_cpu()
{
    if (!raw_mono::wavelet_gpu_available()) {
        std::printf("(GPU unavailable, skipped) ");
        return;
    }
    UpstreamHooks gpu;
    gpu.wavelet_denoise = [](const raw_mono::MonoImage& in, float sigma,
                             const raw_mono::WaveletDenoiseParams& wp,
                             const raw_mono::Progress& p) {
        return raw_mono::denoise_wavelet_gpu(in, sigma, wp, p);
    };
    gpu.chroma_denoise = [](raw_mono::DemosaicRgbImage& rgb, float strength,
                            const raw_mono::Progress& p) {
        raw_mono::chroma_denoise_rgb_gpu(rgb, strength, p);
    };

    const ProcessedImage src = make_rgb_image();
    const UserParams u = busy_edit();   // wavelet denoise, filter, chroma
    const raw_mono::MonoImage cpu = fresh(src, u);

    ProcessedImage pi = src;
    UpstreamState st;
    update_upstream(st, pi, u, false, gpu);
    const double db = psnr(cpu, st.scene);
    std::printf("(PSNR %.1f dB) ", db);
    assert(db > GPU_MIN_PSNR_DB);

    // Denoise off: the GPU twins can only touch the gain map.
    UserParams u2 = u;
    u2.denoise_enabled = false;
    ProcessedImage pi2 = src;
    UpstreamState st2;
    update_upstream(st2, pi2, u2, false, gpu);
    const double db2 = psnr(fresh(src, u2), st2.scene);
    std::printf("(no denoise: PSNR %.1f dB) ", db2);
    assert(db2 > GPU_MIN_PSNR_DB);

    // Edge-aware off: the plain blur, on the mono denoise only.
    UserParams u3 = u;
    u3.denoise_edge_aware = false;
    const raw_mono::MonoImage cpu3 = fresh(src, u3);
    assert(!same(cpu3, cpu));
    ProcessedImage pi3 = src;
    UpstreamState st3;
    update_upstream(st3, pi3, u3, false, gpu);
    const double db3 = psnr(cpu3, st3.scene);
    std::printf("(not edge-aware: PSNR %.1f dB) ", db3);
    assert(db3 > GPU_MIN_PSNR_DB);

    // Noise profile: a threshold per pixel, still on the GPU.
    const ProcessedImage prof = with_noise_profile(src);
    const raw_mono::MonoImage cpu4 = fresh(prof, u);
    assert(!same(cpu4, cpu));
    int gpu_calls = 0;
    UpstreamHooks counted = gpu;
    counted.wavelet_denoise = [&](const raw_mono::MonoImage& in, float sigma,
                                  const raw_mono::WaveletDenoiseParams& wp,
                                  const raw_mono::Progress& p) {
        ++gpu_calls;
        return raw_mono::denoise_wavelet_gpu(in, sigma, wp, p);
    };
    ProcessedImage pi4 = prof;
    UpstreamState st4;
    update_upstream(st4, pi4, u, false, counted);
    const double db4 = psnr(cpu4, st4.scene);
    std::printf("(noise profile: PSNR %.1f dB, against no profile %.1f dB) ",
                db4, psnr(cpu4, cpu));
    assert(gpu_calls == 1);
    assert(db4 > GPU_MIN_PSNR_DB);
}
#endif

// Adaptive denoise has a fixed cost of ~0.3 s per run, so the tests that
// use it run separately (--adaptive, CTest upstream_adaptive, label slow).
// Sony ARW2 tone curve, from file to demosaiced RGB.  The curve used to be
// applied a second time after LibRaw's: levels just below 4096 jumped to
// 17000 while those above stayed, so a smooth ramp was no longer monotonic.
static void test_sony_ramp_stays_monotonic()
{
    synthetic_raw::TempFile f(synthetic_raw::make_arw2());
    Options opts;
    opts.quiet = true;
    opts.no_sidecar = true;
    opts.fusion = Options::FusionMode::bilinear;
    opts.wb_mode = Options::WbMode::none;  // the file has no white balance
    ProcessedImage pi = load_and_process(f.path.c_str(), opts);

    const auto& rgb = pi.raw_demosaic_rgb.data.empty() ? pi.base_rgb
                                                       : pi.raw_demosaic_rgb;
    assert(rgb.width == synthetic_raw::arw2_w && rgb.height == synthetic_raw::arw2_h);
    const int x = rgb.width / 2;
    auto green = [&](int y) {
        return rgb.data[(static_cast<size_t>(y) * rgb.width + x) * 3 + 1];
    };
    for (int y = 5; y < rgb.height - 4; ++y)
        assert(green(y) >= green(y - 1));
    assert(green(175) > 0.0f);

    // Levels stay proportional to the decoded raw across the old break
    // (rows 175 and 251 are 4000 and about 16000).
    auto level = [](int y) { return static_cast<float>(synthetic_raw::arw2_level(y)); };
    const float ratio = green(251) / green(175);
    std::printf(" [ratio %.3f, expected %.3f]", ratio, level(251) / level(175));
    assert(std::fabs(ratio / (level(251) / level(175)) - 1.0f) < 0.01f);
}

// ── Cancelling and background jobs ──

// Stop an update at its nth slow step, then finish it: same image as one
// that was never stopped.  The denoisers notice the request themselves; the
// other steps stop at the start of the next one.
static void check_cancel_and_resume(const UserParams& first, const UserParams& u)
{
    const ProcessedImage src = make_rgb_image();
    const raw_mono::MonoImage want = fresh(src, u);
    int cancelled = 0;
    for (int stop_at = 1; ; ++stop_at) {
        ProcessedImage pi = src;
        UpstreamState st;
        update_upstream(st, pi, first, false);

        raw_mono::ProgressState ps;
        int n = 0;
        UpstreamHooks h;
        h.progress = raw_mono::Progress(&ps);
        h.step = [&](WorkStep) { if (++n == stop_at) ps.cancel = true; };
        bool threw = false;
        try { update_upstream(st, pi, u, false, h); }
        catch (const raw_mono::OperationCancelled&) { threw = true; }
        if (n < stop_at) break;
        cancelled += threw;

        // Back to the old settings, whose results may be gone...
        ProcessedImage pi_back = pi;
        UpstreamState st_back = st;
        update_upstream(st_back, pi_back, first, true);
        update_upstream(st_back, pi_back, first, false);
        assert(same(st_back.scene, fresh(src, first)));
        // ...or on with the new ones.
        update_upstream(st, pi, u, false);
        assert(same(st.scene, want));
    }
    assert(cancelled >= 3);
}

static void test_cancel_and_resume()
{
    UserParams first = busy_edit();
    UserParams u = first;
    u.denoise_strength = 1.4f;
    u.hue_mix.ev[5] = -1.0f;
    for (auto m : {raw_mono::DenoiseMode::wavelet, raw_mono::DenoiseMode::nlm,
                   raw_mono::DenoiseMode::bm3d}) {
        u.denoise_mode = m;
        u.nlm_search = 3;
        check_cancel_and_resume(first, u);
    }
}

static void test_cancel_and_resume_adaptive()
{
    UserParams first = busy_edit();
    first.adaptive_denoise.enabled = true;
    UserParams u = first;
    u.adaptive_denoise.smooth_denoise = 0.3f;
    check_cancel_and_resume(first, u);
}

// The denoisers reach 100 % and never report more.
static void test_denoisers_report_progress()
{
    const raw_mono::MonoImage in = make_gray_image().filter_neutral;
    for (auto m : {raw_mono::DenoiseMode::wavelet, raw_mono::DenoiseMode::nlm,
                   raw_mono::DenoiseMode::bm3d}) {
        raw_mono::DenoiseParams dp;
        dp.mode = m;
        dp.nlm_search = 3;
        raw_mono::ProgressState ps;
        raw_mono::denoise(in, dp, raw_mono::Progress(&ps));
        assert(ps.fraction >= 0.89f && ps.fraction <= 1.0f);
        ps.cancel = true;
        bool threw = false;
        try { raw_mono::denoise(in, dp, raw_mono::Progress(&ps)); }
        catch (const raw_mono::OperationCancelled&) { threw = true; }
        assert(threw);
    }
}

// Shake removal works on RGB and grayscale sources alike, strength and grain
// follow without solving again, and switching it off gives the old photo back.
static void test_shake_removal()
{
    for (const ProcessedImage& src : {make_rgb_image(), make_gray_image()}) {
        UserParams off = busy_edit();
        if (!src.has_rgb) off.filter_strength = 0.0f;
        UserParams on = off;
        on.shake_enabled = true;
        ProcessedImage pi = src;
        UpstreamState st;
        preview_edit(st, pi, off);
        const raw_mono::MonoImage before = st.scene;
        preview_edit(st, pi, on);
        assert(same(st.scene, fresh(src, on)) && !same(st.scene, before));

        int solved = 0;
        UpstreamHooks h;
        h.step = [&](WorkStep s) { solved += s == WorkStep::shake; };
        UserParams u = on;
        u.shake_strength = 0.4f;
        update_upstream(st, pi, u, false, h);
        assert(same(st.scene, fresh(src, u)) && !same(st.scene, fresh(src, on)));
        u.shake_grain = 0.0f;
        update_upstream(st, pi, u, false, h);
        assert(same(st.scene, fresh(src, u)));
        update_upstream(st, pi, off, false, h);
        assert(same(st.scene, before));
        update_upstream(st, pi, on, false, h);
        assert(same(st.scene, fresh(src, on)));
        assert(solved == 0);

        // Another denoise strength needs another solution.
        u = on;
        u.denoise_strength = 0.3f;
        update_upstream(st, pi, u, false, h);
        assert(solved == 1 && same(st.scene, fresh(src, u)));

        // A photo without shake stays as it is.
        ProcessedImage still = src;
        still.shake_path.found = false;
        still.opts.quiet = true;
        assert(same(fresh(still, on), before));
    }
}

// Every slow step has a name of its own and reports how far it is: first
// something below the end, then (nearly) the end.  Capture sharpen may stop
// early, when it has converged.
static void test_every_step_reports_progress()
{
    ProcessedImage pi = make_rgb_image();
    UserParams u = busy_edit();
    u.adaptive_denoise.enabled = true;
    u.shake_enabled = true;
    u.hue_mix.ev[5] = -1.0f;
    UpstreamState st;
    raw_mono::ProgressState ps;
    std::vector<WorkStep> steps;
    std::vector<float> ends;
    UpstreamHooks h;
    h.progress = raw_mono::Progress(&ps);
    h.step = [&](WorkStep s) {
        if (!steps.empty()) ends.push_back(ps.fraction);
        steps.push_back(s);
        ps.fraction = 0.0f;
    };
    update_upstream(st, pi, u, false, h);
    ends.push_back(ps.fraction);

    const std::vector<WorkStep> want = {
        WorkStep::adaptive_denoise, WorkStep::denoise, WorkStep::shake,
        WorkStep::dehaze, WorkStep::colour_filter, WorkStep::hue_mixer,
        WorkStep::capture_sharpen, WorkStep::pixel_sharpen};
    assert(steps == want);
    std::set<std::string> names;
    for (size_t i = 0; i < steps.size(); ++i) {
        const char* name = work_step_label(steps[i]);
        names.insert(name);
        std::printf(" [%s %.0f%%]", name, 100.0f * ends[i]);
        assert(ends[i] >= (steps[i] == WorkStep::capture_sharpen ? 0.3f : 0.8f));
        assert(ends[i] <= 1.0f);
    }
    assert(names.size() == steps.size());
}

static void test_step_still_wanted()
{
    const ProcessedImage pi = make_rgb_image();
    const UserParams a = busy_edit();
    UserParams b = a;
    b.ev = 1.0f;                       // not an upstream setting
    assert(step_still_wanted(WorkStep::pixel_sharpen, a, b, pi));
    b.filter_strength = 0.4f;          // read after the denoise
    assert(step_still_wanted(WorkStep::denoise, a, b, pi));
    assert(!step_still_wanted(WorkStep::pixel_sharpen, a, b, pi));
    b = a;
    b.denoise_strength = 0.3f;
    assert(step_still_wanted(WorkStep::adaptive_denoise, a, b, pi));
    assert(!step_still_wanted(WorkStep::denoise, a, b, pi));
    assert(!step_still_wanted(WorkStep::pixel_sharpen, a, b, pi));
    b = a;
    b.shake_enabled = true;            // read after the denoise
    assert(step_still_wanted(WorkStep::denoise, a, b, pi));
    assert(!step_still_wanted(WorkStep::dehaze, a, b, pi));
    UserParams c = b;
    c.shake_grain = 0.1f;
    assert(step_still_wanted(WorkStep::shake, b, c, pi));
    assert(!step_still_wanted(WorkStep::dehaze, b, c, pi));
    assert(!step_still_wanted(WorkStep::shake, b, a, pi));
    b = a;
    b.lens_correction = !a.lens_correction;
    assert(!step_still_wanted(WorkStep::adaptive_denoise, a, b, pi));
}

static void test_edit_job()
{
    const ProcessedImage src = make_rgb_image();
    const UserParams u = busy_edit();
    ProcessedImage pi = src;
    UpstreamState st;
    st.scene = pi.mono;

    // Stopped at once: the old scene stays, and nothing is lost.
    auto j = start_edit_job(pi, st, u, {}, {});
    assert(same(st.scene, src.mono));     // the caller can still draw it
    j->job.cancel();
    if (!finish_edit_job(*j, pi, st))
        assert(same(st.scene, src.mono));
    assert(pi.pre_dehaze_rgb.data == src.pre_dehaze_rgb.data);

    EditJobOptions o;
    o.measure_noise = true;
    j = start_edit_job(pi, st, u, o, {});
    const bool new_scene = finish_edit_job(*j, pi, st);
    assert(new_scene || same(st.scene, fresh(src, u)));
    assert(j->job.succeeded() && j->job.finished());
    assert(same(st.scene, fresh(src, u)));

    // Nothing left to do.
    const UpstreamResult r = update_upstream(st, pi, u, true);
    assert(!r.pending && !r.scene_changed);

    // An error inside the job is reported, not thrown.
    BackgroundJob bad;
    bad.start(WorkStep::denoise, {}, [](const UpstreamHooks&) {
        throw std::runtime_error("no luck");
    });
    bad.wait();
    assert(!bad.succeeded() && bad.error() == "no luck");
}

static void test_export_job_leaves_photo_alone()
{
    ProcessedImage pi = make_rgb_image();
    pi.display_params.user = busy_edit();
    const ProcessedImage before = pi;
    ExportRequest rq;
    rq.display_params = pi.display_params;
    rq.src_path = "/nonexistent.orf";
    rq.out_path = "/tmp/test_export_job_" + std::to_string(getpid()) + ".jpg";
    auto j = start_export_job(pi, rq, pi.lens_correction_applied);
    j->job.wait();
    std::FILE* f = std::fopen(rq.out_path.c_str(), "rb");
    std::remove(rq.out_path.c_str());
    assert(f);
    std::fseek(f, 0, SEEK_END);
    assert(std::ftell(f) > 1000);
    std::fclose(f);
    assert(j->job.step() == WorkStep::write_file);
    assert(pi.base_rgb.data == before.base_rgb.data);
    assert(pi.rgb.data == before.rgb.data);
    assert(pi.pre_dehaze_rgb.data == before.pre_dehaze_rgb.data);
    assert(same(pi.filter_neutral, before.filter_neutral));
}

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // keep output if an assert aborts
    const std::string mode = argc > 1 ? argv[1] : "";
    std::printf("test_upstream %s\n", mode.c_str());
    if (mode == "--gpu") {
#if HAS_PREVIEW
        RUN_TEST(test_gpu_twins_match_cpu);
#endif
    } else if (mode == "--cancel") {   // ~7 s
        RUN_TEST(test_cancel_and_resume);
    } else if (mode == "--adaptive") {
        RUN_TEST(test_each_adaptive_edit_matches_fresh_render);
        RUN_TEST(test_drag_then_release);
        RUN_TEST(test_adaptive_denoise_turns_profile_off);
        RUN_TEST(test_adaptive_denoise_runs_first);
        RUN_TEST(test_cancel_and_resume_adaptive);
    } else {
        RUN_TEST(test_each_edit_matches_fresh_render);
        RUN_TEST(test_edit_sequence_matches_fresh_render);
        RUN_TEST(test_hue_mix_drag_then_release);
        RUN_TEST(test_denoisers_report_progress);
        RUN_TEST(test_every_step_reports_progress);
        RUN_TEST(test_step_still_wanted);
        RUN_TEST(test_edit_job);
        RUN_TEST(test_export_job_leaves_photo_alone);
        RUN_TEST(test_mark_rgb_current);
        RUN_TEST(test_denoise_runs_before_dehaze);
        RUN_TEST(test_filter_reads_denoised_rgb);
        RUN_TEST(test_dehaze_off_is_amount_zero);
    RUN_TEST(test_dehaze_does_not_rerun_denoise);
        RUN_TEST(test_shake_removal);
        RUN_TEST(test_grayscale_source);
        RUN_TEST(test_render_mono_is_upstream_then_geometry);
        RUN_TEST(test_sony_ramp_stays_monotonic);
        RUN_TEST(test_noise_profile_loaded_for_every_demosaic);
        RUN_TEST(test_denoise_uses_noise_profile);
        RUN_TEST(test_flat_noise_measurement_ignores_texture);
    RUN_TEST(test_flat_noise_measurement_skips_clipped_areas);
    RUN_TEST(test_flat_noise_line_stays_on_the_measurements);
        RUN_TEST(test_denoise_without_profile_keeps_texture);
        RUN_TEST(test_wavelet_noise_matches_measurement);
    }
    std::printf("All upstream tests passed.\n");
    return 0;
}
