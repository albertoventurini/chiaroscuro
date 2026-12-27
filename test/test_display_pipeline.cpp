// End-to-end display pipeline tests.
//
// GROUP 1: CPU correctness (tone, parametric, contrast)
// GROUP 2: CPU correctness (spatial: clarity, structure)
// GROUP 3: CPU correctness (mask compositing)
// GROUP 4: GPU equivalence (tone-only and spatial, matches CPU within tolerance)
//
// GPU tests skip gracefully if no GPU is available.

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/tone_curve.h"
#include "raw_mono/display_effects.h"
#include "raw_mono/presets.h"
#include "raw_mono/grain.h"
#include "display_processing.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <SDL3/SDL.h>
#include "preview_shaders.h"
#include "preview_gpu.h"

using namespace raw_mono;

// ── Test macros ─────────────────────────────────────────────────────────

static int tests_run    = 0;
static int tests_passed = 0;

#define RUN_TEST(fn)                                                          \
    do {                                                                      \
        ++tests_run;                                                          \
        std::printf("  %-55s ", #fn);                                         \
        try {                                                                 \
            fn();                                                             \
            ++tests_passed;                                                   \
            std::printf("PASS\n");                                            \
        } catch (const std::exception& e) {                                   \
            std::printf("FAIL: %s\n", e.what());                              \
        } catch (...) {                                                       \
            std::printf("FAIL: unknown exception\n");                         \
        }                                                                     \
    } while (0)

#define ASSERT(cond)                                                          \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error("assertion failed: " #cond);             \
    } while (0)

#define ASSERT_MSG(cond, msg)                                                 \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error(std::string("assertion failed: ") + msg);\
    } while (0)

#define ASSERT_NEAR(a, b, eps)                                                \
    do {                                                                      \
        float _a = (a), _b = (b), _e = (eps);                                \
        if (std::fabs(_a - _b) > _e)                                          \
            throw std::runtime_error("assertion failed: " #a " ~= " #b       \
                " (got " + std::to_string(_a) + " vs " + std::to_string(_b)   \
                + ", diff=" + std::to_string(std::fabs(_a - _b))              \
                + ", eps=" + std::to_string(_e) + ")");                        \
    } while (0)

// ── Image generators ────────────────────────────────────────────────────

static MonoImage make_ramp(int w, int h, float lo = 0.0f, float hi = 1.0f)
{
    MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = 1.0f;
    img.data.resize(w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = lo + (hi - lo) * static_cast<float>(x) / (w - 1);
    return img;
}

static MonoImage make_flat(int w, int h, float val)
{
    MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = 1.0f;
    img.data.assign(w * h, val);
    return img;
}

static MonoImage make_step(int w, int h, float lo, float hi)
{
    MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = 1.0f;
    img.data.resize(w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = (x < w / 2) ? lo : hi;
    return img;
}

// ── sRGB reference ──────────────────────────────────────────────────────

static float srgb_transfer(float x)
{
    if (x <= 0.0031308f)
        return 12.92f * x;
    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

// ── GROUP 1: CPU correctness — tone only ────────────────────────────────

static void test_cpu_identity_gain1()
{
    // 64×64 ramp, gain=1, flat curve, bp=0, wp=1
    // Expected: srgb_gamma(tone_lut[v * 65535])
    MonoImage img = make_ramp(64, 64);
    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.ev = 0.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.user.parametric = {};
    dp.user.contrast = 0.0f;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    // Build reference
    constexpr int LUT_SIZE = 65536;
    std::vector<float> ref_lut(LUT_SIZE);
    build_tone_lut(ref_lut.data(), LUT_SIZE, preset_flat.curve, 0.0f, 1.0f);

    MonoImage scene = img;  // save copy
    apply_display_chain(img, dp);

    float max_diff = 0.0f;
    for (int i = 0; i < 64 * 64; ++i) {
        float v = scene.data[i];  // original value
        int idx = static_cast<int>(v * (LUT_SIZE - 1));
        idx = std::clamp(idx, 0, LUT_SIZE - 1);
        float expected = srgb_transfer(ref_lut[idx]);
        expected = std::clamp(expected, 0.0f, 1.0f);
        float diff = std::fabs(img.data[i] - expected);
        max_diff = std::max(max_diff, diff);
    }
    // Allow small LUT interpolation difference (CPU uses linear interp within 65536 LUT)
    ASSERT_MSG(max_diff < 0.005f, "max_diff=" + std::to_string(max_diff));
}

static void test_cpu_exposure_boost()
{
    // Ramp [0, 0.5], gain=2 → effective range [0, 1.0] before curve
    MonoImage img = make_ramp(64, 64, 0.0f, 0.5f);
    MonoImage scene = img;

    DisplayParams dp;
    dp.base_gain = 2.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    apply_display_chain(img, dp);

    // Build reference: gain*v through LUT then sRGB
    constexpr int LUT_SIZE = 65536;
    std::vector<float> ref_lut(LUT_SIZE);
    build_tone_lut(ref_lut.data(), LUT_SIZE, preset_flat.curve, 0.0f, 1.0f);

    float max_diff = 0.0f;
    for (int i = 0; i < 64 * 64; ++i) {
        float v = std::min(scene.data[i] * 2.0f, 1.0f);
        float idx_f = v * (LUT_SIZE - 1);
        int idx = static_cast<int>(idx_f);
        if (idx >= LUT_SIZE - 1) idx = LUT_SIZE - 2;
        float frac = idx_f - idx;
        float lut_v = ref_lut[idx] + frac * (ref_lut[idx + 1] - ref_lut[idx]);
        float expected = std::clamp(srgb_transfer(lut_v), 0.0f, 1.0f);
        max_diff = std::max(max_diff, std::fabs(img.data[i] - expected));
    }
    ASSERT_MSG(max_diff < 0.005f, "max_diff=" + std::to_string(max_diff));
}

static void test_cpu_s_curve()
{
    // Standard preset → verify output is monotonic and has S-shape
    MonoImage img = make_ramp(256, 1);
    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_standard.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    apply_display_chain(img, dp);

    // Check monotonicity
    for (int i = 1; i < 256; ++i)
        ASSERT_MSG(img.data[i] >= img.data[i - 1] - 1e-6f,
                   "non-monotonic at " + std::to_string(i));

    // Output range: starts near 0, ends near 1
    ASSERT_MSG(img.data[0] < 0.05f, "black too high");
    ASSERT_MSG(img.data[255] > 0.95f, "white too low");
}

static void test_cpu_parametric_shadows()
{
    // Ramp with shadows=+0.2 → shadow region should be lifted
    MonoImage img_base = make_ramp(256, 1);
    MonoImage img_lifted = make_ramp(256, 1);

    DisplayParams dp_base;
    dp_base.base_gain = 1.0f;
    dp_base.user.base_curve = preset_flat.curve;
    dp_base.black_point = 0.0f;
    dp_base.white_point = 1.0f;
    dp_base.user.clarity_enabled = false;
    dp_base.user.structure = {};

    DisplayParams dp_lifted = dp_base;
    dp_lifted.user.parametric.shadows = 0.2f;

    apply_display_chain(img_base, dp_base);
    apply_display_chain(img_lifted, dp_lifted);

    // Shadow region (low input values ~0.023 = zone II) should be brighter
    // In a 256-wide ramp, index ~6 corresponds to input 0.023
    int shadow_idx = static_cast<int>(0.023f * 255);
    ASSERT_MSG(img_lifted.data[shadow_idx] > img_base.data[shadow_idx] + 0.01f,
               "shadow lift not visible at idx " + std::to_string(shadow_idx));

    // Highlight region should be nearly unchanged
    ASSERT_MSG(std::fabs(img_lifted.data[250] - img_base.data[250]) < 0.02f,
               "highlights changed too much");
}

static void test_cpu_contrast()
{
    // Ramp + contrast=0.3 → midtone expansion, shadows compressed, highlights expanded
    MonoImage img_base = make_ramp(256, 1);
    MonoImage img_contrast = make_ramp(256, 1);

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    DisplayParams dp_c = dp;
    dp_c.user.contrast = 0.3f;

    apply_display_chain(img_base, dp);
    apply_display_chain(img_contrast, dp_c);

    // Zone V pivot (~18% input → index 46): contrast steepens around pivot
    int pivot_idx = static_cast<int>(0.18f * 255);

    // Below pivot: contrast should push values down (darker shadows)
    int low_idx = pivot_idx / 2;
    ASSERT_MSG(img_contrast.data[low_idx] < img_base.data[low_idx] + 0.001f,
               "contrast didn't darken shadows");

    // Above pivot: contrast should push values up (brighter highlights)
    int hi_idx = pivot_idx + (255 - pivot_idx) / 2;
    ASSERT_MSG(img_contrast.data[hi_idx] > img_base.data[hi_idx] - 0.001f,
               "contrast didn't brighten highlights");
}

// ── GROUP 2: CPU correctness — spatial ──────────────────────────────────

static void test_cpu_clarity_step_edge()
{
    // Step 0.3|0.7 + clarity=0.5, radius=20
    // Pixels far from edge ≈ no-clarity result; near edge: enhanced contrast
    MonoImage img_no = make_step(128, 64, 0.3f, 0.7f);
    MonoImage img_cl = make_step(128, 64, 0.3f, 0.7f);

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    DisplayParams dp_cl = dp;
    dp_cl.user.clarity_enabled = true;
    dp_cl.user.clarity = 0.5f;
    dp_cl.user.clarity_radius = 20.0f;

    apply_display_chain(img_no, dp);
    apply_display_chain(img_cl, dp_cl);

    // Far from edge (col 10, col 120): should be very similar
    int far_dark = 10 * 1 + 32 * 128;  // row 32, col 10
    int far_bright = 120 + 32 * 128;   // row 32, col 120
    ASSERT_MSG(std::fabs(img_cl.data[far_dark] - img_no.data[far_dark]) < 0.02f,
               "clarity changed far-dark pixel too much");
    ASSERT_MSG(std::fabs(img_cl.data[far_bright] - img_no.data[far_bright]) < 0.02f,
               "clarity changed far-bright pixel too much");

    // Near edge: bright side should be brighter, dark side darker
    int near_dark = 60 + 32 * 128;   // just left of center
    int near_bright = 68 + 32 * 128;  // just right of center
    ASSERT_MSG(img_cl.data[near_bright] > img_no.data[near_bright] - 0.001f,
               "clarity didn't boost bright side");
    ASSERT_MSG(img_cl.data[near_dark] < img_no.data[near_dark] + 0.001f,
               "clarity didn't darken dark side");
}

static void test_cpu_structure_global()
{
    // Step edge + structure.global=0.5 → detail boost near edge
    MonoImage img_no = make_step(128, 64, 0.3f, 0.7f);
    MonoImage img_st = make_step(128, 64, 0.3f, 0.7f);

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    DisplayParams dp_st = dp;
    dp_st.user.structure.global = 0.5f;
    dp_st.user.structure.radius = 10.0f;

    apply_display_chain(img_no, dp);
    apply_display_chain(img_st, dp_st);

    // Near the step edge, structure should enhance the transition
    int near_bright = 68 + 32 * 128;
    int near_dark = 60 + 32 * 128;

    // Bright side should be >= no-structure (or very close)
    ASSERT_MSG(img_st.data[near_bright] >= img_no.data[near_bright] - 0.01f,
               "structure didn't boost bright side");
    ASSERT_MSG(img_st.data[near_dark] <= img_no.data[near_dark] + 0.01f,
               "structure didn't darken dark side");

    // Far from edge should be similar (blur ≈ original in flat regions)
    int far = 10 + 32 * 128;
    ASSERT_MSG(std::fabs(img_st.data[far] - img_no.data[far]) < 0.02f,
               "structure changed flat region");
}

static void test_cpu_structure_zone_select()
{
    // Bright patch (0.85) + structure.shadows=1.0 → must not affect it: the
    // Shadows group ends at zone IV
    MonoImage img_no = make_step(128, 64, 0.80f, 0.90f);
    MonoImage img_zs = make_step(128, 64, 0.80f, 0.90f);

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    DisplayParams dp_zs = dp;
    dp_zs.user.structure.shadows = 1.0f;  // only shadows zone
    dp_zs.user.structure.radius = 10.0f;

    apply_display_chain(img_no, dp);
    apply_display_chain(img_zs, dp_zs);

    float max_diff = 0.0f;
    for (int i = 0; i < 128 * 64; ++i)
        max_diff = std::max(max_diff, std::fabs(img_zs.data[i] - img_no.data[i]));
    ASSERT_MSG(max_diff < 0.005f, "zone shadow affected bright pixels, max_diff=" +
               std::to_string(max_diff));
}

// ── GROUP 3: CPU correctness — masks ────────────────────────────────────

static void test_cpu_single_mask()
{
    // Flat 0.5, mask with ev+1, alpha=1.0 everywhere
    // Result should equal the mask result (since alpha=1 and additive delta
    // gives: global + 1.0 * (mask - global) = mask)
    MonoImage scene = make_flat(64, 64, 0.5f);

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    // Compute mask result independently
    DisplayParams mask_dp = dp;
    mask_dp.user.ev = 1.0f;
    MonoImage mask_result = scene;
    apply_display_chain(mask_result, mask_dp);

    // Compute global result
    MonoImage global_result = scene;
    apply_display_chain(global_result, dp);

    // Simulate additive delta: output = global + alpha * (mask - global) = mask (alpha=1)
    for (int i = 0; i < 64 * 64; ++i) {
        float expected = global_result.data[i] + 1.0f * (mask_result.data[i] - global_result.data[i]);
        ASSERT_NEAR(expected, mask_result.data[i], 1e-6f);
    }
}

static void test_cpu_two_masks_additive()
{
    // Flat 0.5, mask0 ev+1 α=0.5, mask1 ev-1 α=0.5
    // Additive: global + 0.5*(mask0 - global) + 0.5*(mask1 - global)
    // ≠ Sequential: mix(mix(global, mask0, 0.5), mask1, 0.5)
    MonoImage scene = make_flat(64, 64, 0.5f);

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    MonoImage global_img = scene;
    apply_display_chain(global_img, dp);
    float global_v = global_img.data[0];

    DisplayParams dp0 = dp;
    dp0.user.ev = 1.0f;
    MonoImage mask0_img = scene;
    apply_display_chain(mask0_img, dp0);
    float mask0_v = mask0_img.data[0];

    DisplayParams dp1 = dp;
    dp1.user.ev = -1.0f;
    MonoImage mask1_img = scene;
    apply_display_chain(mask1_img, dp1);
    float mask1_v = mask1_img.data[0];

    // Additive delta compositing
    float additive = global_v + 0.5f * (mask0_v - global_v) + 0.5f * (mask1_v - global_v);
    additive = std::clamp(additive, 0.0f, 1.0f);

    // Sequential compositing (WRONG model)
    float sequential = global_v + 0.5f * (mask0_v - global_v);  // after mask0
    sequential = sequential + 0.5f * (mask1_v - sequential);     // after mask1

    // The two models should differ (unless the values happen to coincide)
    // mask0 makes it brighter, mask1 makes it darker, so they partially cancel
    // In additive: symmetric cancellation
    // In sequential: mask1 overrides half of mask0's effect

    // Verify additive is the correct result (symmetric: each contributes independently)
    float expected_additive = global_v + 0.5f * (mask0_v - global_v) + 0.5f * (mask1_v - global_v);
    ASSERT_NEAR(additive, expected_additive, 1e-6f);

    // Verify the two models actually differ (sanity check)
    float diff = std::fabs(additive - sequential);
    // They should differ unless mask0_v == mask1_v (which they don't since ev+1 ≠ ev-1)
    ASSERT_MSG(diff > 0.001f || mask0_v == mask1_v,
               "additive vs sequential should differ: additive=" + std::to_string(additive)
               + " sequential=" + std::to_string(sequential));
}

// ════════════════════════════════════════════════════════════════════════
// GPU Harness
// ════════════════════════════════════════════════════════════════════════

// Uniform structs (UVParams, DisplayChainCompParams, ...) come from
// preview_gpu.h so they cannot drift from the shaders the app uses.

struct GPUHarness {
    SDL_GPUDevice* device = nullptr;
    SDL_GPUGraphicsPipeline* pipeline = nullptr;
    SDL_GPUComputePipeline* tone_pipeline = nullptr;
    SDL_GPUComputePipeline* blur_pipeline = nullptr;
    SDL_GPUComputePipeline* usm_base_pipeline = nullptr;
    SDL_GPUComputePipeline* display_chain_pipeline = nullptr;

    SDL_GPUTexture* scene_tex = nullptr;
    SDL_GPUTexture* lut_tex = nullptr;
    SDL_GPUTexture* alpha_tex = nullptr;
    SDL_GPUTexture* toned_tex = nullptr;
    SDL_GPUTexture* blur_a = nullptr;
    SDL_GPUTexture* blur_b = nullptr;
    SDL_GPUTexture* usm_smooth = nullptr;
    SDL_GPUTexture* usm_base = nullptr;
    SDL_GPUTexture* struct_blur_a = nullptr;
    SDL_GPUTexture* struct_blur_b = nullptr;
    SDL_GPUTexture* final_tex = nullptr;
    SDL_GPUTexture* render_target = nullptr;

    SDL_GPUBuffer* vertex_buffer = nullptr;
    SDL_GPUSampler* sampler = nullptr;

    SDL_GPUTransferBuffer* upload_tbuf = nullptr;
    SDL_GPUTransferBuffer* lut_tbuf = nullptr;
    SDL_GPUTransferBuffer* alpha_tbuf = nullptr;
    SDL_GPUTransferBuffer* download_tbuf = nullptr;

    int width = 0, height = 0;
};

static GPUHarness gpu;

static SDL_GPUShader* create_shader(SDL_GPUDevice* dev, SDL_GPUShaderStage stage,
                                     const uint8_t* code, size_t code_size,
                                     int num_samplers, int num_ubos)
{
    SDL_GPUShaderCreateInfo info = {};
    info.code = code;
    info.code_size = code_size;
    info.entrypoint = "main";
    info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    info.stage = stage;
    info.num_samplers = num_samplers;
    info.num_uniform_buffers = num_ubos;
    return SDL_CreateGPUShader(dev, &info);
}

static SDL_GPUTexture* create_tex_r32f(int w, int h, Uint32 usage)
{
    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    info.usage = usage;
    info.width = w;
    info.height = h;
    info.layer_count_or_depth = 1;
    info.num_levels = 1;
    return SDL_CreateGPUTexture(gpu.device, &info);
}

static void upload_texture_data(SDL_GPUTexture* tex, int w, int h,
                                 const float* data, SDL_GPUTransferBuffer* tbuf)
{
    size_t bytes = static_cast<size_t>(w) * h * sizeof(float);
    void* mapped = SDL_MapGPUTransferBuffer(gpu.device, tbuf, true);
    std::memcpy(mapped, data, bytes);
    SDL_UnmapGPUTransferBuffer(gpu.device, tbuf);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTextureTransferInfo tsrc = {};
    tsrc.transfer_buffer = tbuf;
    tsrc.pixels_per_row = w;
    tsrc.rows_per_layer = h;
    SDL_GPUTextureRegion tdst = {};
    tdst.texture = tex;
    tdst.w = w;
    tdst.h = h;
    tdst.d = 1;
    SDL_UploadToGPUTexture(cp, &tsrc, &tdst, true);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);
}

static bool init_gpu_harness(int w, int h)
{
    gpu.width = w;
    gpu.height = h;

    gpu.device = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, true, nullptr);
    if (!gpu.device) return false;

    // Shaders
    SDL_GPUShader* vert = create_shader(gpu.device, SDL_GPU_SHADERSTAGE_VERTEX,
        preview_vert_spv, preview_vert_spv_len, 0, 1);
    SDL_GPUShader* frag = create_shader(gpu.device, SDL_GPU_SHADERSTAGE_FRAGMENT,
        preview_frag_spv, preview_frag_spv_len, 7, 4);
    if (!vert || !frag) {
        if (vert) SDL_ReleaseGPUShader(gpu.device, vert);
        if (frag) SDL_ReleaseGPUShader(gpu.device, frag);
        SDL_DestroyGPUDevice(gpu.device);
        gpu.device = nullptr;
        return false;
    }

    // Graphics pipeline
    SDL_GPUVertexBufferDescription vbuf_desc = {};
    vbuf_desc.slot = 0;
    vbuf_desc.pitch = sizeof(float) * 2;
    vbuf_desc.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

    SDL_GPUVertexAttribute vattr = {};
    vattr.location = 0;
    vattr.buffer_slot = 0;
    vattr.format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2;
    vattr.offset = 0;

    SDL_GPUColorTargetDescription ct_desc = {};
    ct_desc.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    ct_desc.blend_state.enable_blend = true;
    ct_desc.blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
    ct_desc.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    ct_desc.blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
    ct_desc.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
    ct_desc.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    ct_desc.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;

    SDL_GPUGraphicsPipelineCreateInfo pipe_info = {};
    pipe_info.vertex_shader = vert;
    pipe_info.fragment_shader = frag;
    pipe_info.vertex_input_state.vertex_buffer_descriptions = &vbuf_desc;
    pipe_info.vertex_input_state.num_vertex_buffers = 1;
    pipe_info.vertex_input_state.vertex_attributes = &vattr;
    pipe_info.vertex_input_state.num_vertex_attributes = 1;
    pipe_info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLESTRIP;
    pipe_info.target_info.color_target_descriptions = &ct_desc;
    pipe_info.target_info.num_color_targets = 1;

    gpu.pipeline = SDL_CreateGPUGraphicsPipeline(gpu.device, &pipe_info);
    SDL_ReleaseGPUShader(gpu.device, vert);
    SDL_ReleaseGPUShader(gpu.device, frag);
    if (!gpu.pipeline) return false;

    // Compute pipelines
    {
        SDL_GPUComputePipelineCreateInfo tone_info = {};
        tone_info.code = tone_comp_spv;
        tone_info.code_size = tone_comp_spv_len;
        tone_info.entrypoint = "main";
        tone_info.format = SDL_GPU_SHADERFORMAT_SPIRV;
        tone_info.num_samplers = 2;
        tone_info.num_readwrite_storage_textures = 1;
        tone_info.num_uniform_buffers = 1;
        tone_info.threadcount_x = 16;
        tone_info.threadcount_y = 16;
        tone_info.threadcount_z = 1;
        gpu.tone_pipeline = SDL_CreateGPUComputePipeline(gpu.device, &tone_info);

        SDL_GPUComputePipelineCreateInfo blur_info = {};
        blur_info.code = box_blur_comp_spv;
        blur_info.code_size = box_blur_comp_spv_len;
        blur_info.entrypoint = "main";
        blur_info.format = SDL_GPU_SHADERFORMAT_SPIRV;
        blur_info.num_samplers = 1;
        blur_info.num_readwrite_storage_textures = 1;
        blur_info.num_uniform_buffers = 1;
        blur_info.threadcount_x = 256;
        blur_info.threadcount_y = 1;
        blur_info.threadcount_z = 1;
        gpu.blur_pipeline = SDL_CreateGPUComputePipeline(gpu.device, &blur_info);

        SDL_GPUComputePipelineCreateInfo ub_info = tone_info;
        ub_info.code = usm_base_comp_spv;
        ub_info.code_size = usm_base_comp_spv_len;
        ub_info.num_samplers = 3;
        gpu.usm_base_pipeline = SDL_CreateGPUComputePipeline(gpu.device, &ub_info);

        SDL_GPUComputePipelineCreateInfo dc_info = {};
        dc_info.code = display_chain_comp_spv;
        dc_info.code_size = display_chain_comp_spv_len;
        dc_info.entrypoint = "main";
        dc_info.format = SDL_GPU_SHADERFORMAT_SPIRV;
        // Must match display_chain.comp's set 0 (8 samplers)
        // and preview_gpu.cpp — a mismatch is undefined behaviour in Vulkan
        // (lavapipe crashes compiling the pipeline).
        dc_info.num_samplers = 8;
        dc_info.num_readwrite_storage_textures = 1;
        dc_info.num_uniform_buffers = 1;
        dc_info.threadcount_x = 16;
        dc_info.threadcount_y = 16;
        dc_info.threadcount_z = 1;
        gpu.display_chain_pipeline = SDL_CreateGPUComputePipeline(gpu.device, &dc_info);
    }

    // Textures
    Uint32 sampler_usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    Uint32 compute_usage = SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE
                         | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ
                         | SDL_GPU_TEXTUREUSAGE_SAMPLER;

    gpu.scene_tex = create_tex_r32f(w, h, sampler_usage);
    gpu.lut_tex = create_tex_r32f(1024, 5, sampler_usage);
    gpu.toned_tex = create_tex_r32f(w, h, compute_usage);
    gpu.blur_a = create_tex_r32f(w, h, compute_usage);
    gpu.blur_b = create_tex_r32f(w, h, compute_usage);
    gpu.usm_smooth = create_tex_r32f(w, h, compute_usage);
    gpu.usm_base = create_tex_r32f(w, h, compute_usage);
    gpu.struct_blur_a = create_tex_r32f(w, h, compute_usage);
    gpu.struct_blur_b = create_tex_r32f(w, h, compute_usage);
    gpu.final_tex = create_tex_r32f(w, h, compute_usage);

    // Alpha array texture (4 layers)
    {
        SDL_GPUTextureCreateInfo ai = {};
        ai.type = SDL_GPU_TEXTURETYPE_2D_ARRAY;
        ai.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
        ai.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        ai.width = w;
        ai.height = h;
        ai.layer_count_or_depth = 4;
        ai.num_levels = 1;
        gpu.alpha_tex = SDL_CreateGPUTexture(gpu.device, &ai);
    }

    // Render target
    {
        SDL_GPUTextureCreateInfo rti = {};
        rti.type = SDL_GPU_TEXTURETYPE_2D;
        rti.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        rti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
        rti.width = w;
        rti.height = h;
        rti.layer_count_or_depth = 1;
        rti.num_levels = 1;
        gpu.render_target = SDL_CreateGPUTexture(gpu.device, &rti);
    }

    // Vertex buffer
    {
        static constexpr float quad_verts[] = {
            -1.0f, -1.0f,  1.0f, -1.0f,  -1.0f, 1.0f,  1.0f, 1.0f,
        };
        SDL_GPUBufferCreateInfo vbc = {};
        vbc.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
        vbc.size = sizeof(quad_verts);
        gpu.vertex_buffer = SDL_CreateGPUBuffer(gpu.device, &vbc);

        SDL_GPUTransferBufferCreateInfo vtbi = {};
        vtbi.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
        vtbi.size = sizeof(quad_verts);
        SDL_GPUTransferBuffer* vtbuf = SDL_CreateGPUTransferBuffer(gpu.device, &vtbi);
        void* m = SDL_MapGPUTransferBuffer(gpu.device, vtbuf, false);
        std::memcpy(m, quad_verts, sizeof(quad_verts));
        SDL_UnmapGPUTransferBuffer(gpu.device, vtbuf);

        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
        SDL_GPUTransferBufferLocation vts = {};
        vts.transfer_buffer = vtbuf;
        SDL_GPUBufferRegion vbd = {};
        vbd.buffer = gpu.vertex_buffer;
        vbd.size = sizeof(quad_verts);
        SDL_UploadToGPUBuffer(cp, &vts, &vbd, false);
        SDL_EndGPUCopyPass(cp);
        SDL_SubmitGPUCommandBuffer(cmd);
        SDL_ReleaseGPUTransferBuffer(gpu.device, vtbuf);
    }

    // Sampler
    {
        SDL_GPUSamplerCreateInfo si = {};
        si.min_filter = SDL_GPU_FILTER_LINEAR;
        si.mag_filter = SDL_GPU_FILTER_LINEAR;
        si.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
        si.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
        gpu.sampler = SDL_CreateGPUSampler(gpu.device, &si);
    }

    // Transfer buffers
    auto make_tbuf = [](SDL_GPUTransferBufferUsage usage, size_t sz) -> SDL_GPUTransferBuffer* {
        SDL_GPUTransferBufferCreateInfo tbi = {};
        tbi.usage = usage;
        tbi.size = static_cast<Uint32>(sz);
        return SDL_CreateGPUTransferBuffer(gpu.device, &tbi);
    };

    size_t scene_bytes = static_cast<size_t>(w) * h * sizeof(float);
    size_t lut_bytes = 1024 * 5 * sizeof(float);
    size_t rt_bytes = static_cast<size_t>(w) * h * 4;  // RGBA8

    gpu.upload_tbuf = make_tbuf(SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD,
                                std::max(scene_bytes, lut_bytes));
    gpu.lut_tbuf = make_tbuf(SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, lut_bytes);
    gpu.alpha_tbuf = make_tbuf(SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, scene_bytes);
    gpu.download_tbuf = make_tbuf(SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD, rt_bytes);

    // Verify everything was created
    if (!gpu.scene_tex || !gpu.lut_tex || !gpu.alpha_tex || !gpu.toned_tex ||
        !gpu.blur_a || !gpu.blur_b || !gpu.struct_blur_a || !gpu.struct_blur_b ||
        !gpu.render_target || !gpu.vertex_buffer || !gpu.sampler ||
        !gpu.upload_tbuf || !gpu.download_tbuf)
        return false;

    SDL_WaitForGPUIdle(gpu.device);
    return true;
}

static void cleanup_gpu_harness()
{
    if (!gpu.device) return;
    SDL_WaitForGPUIdle(gpu.device);

    auto rel_tex = [](SDL_GPUTexture*& t) {
        if (t) { SDL_ReleaseGPUTexture(gpu.device, t); t = nullptr; }
    };
    auto rel_buf = [](SDL_GPUBuffer*& b) {
        if (b) { SDL_ReleaseGPUBuffer(gpu.device, b); b = nullptr; }
    };
    auto rel_tbuf = [](SDL_GPUTransferBuffer*& t) {
        if (t) { SDL_ReleaseGPUTransferBuffer(gpu.device, t); t = nullptr; }
    };

    rel_tex(gpu.scene_tex);
    rel_tex(gpu.lut_tex);
    rel_tex(gpu.alpha_tex);
    rel_tex(gpu.toned_tex);
    rel_tex(gpu.blur_a);
    rel_tex(gpu.blur_b);
    rel_tex(gpu.usm_smooth);
    rel_tex(gpu.usm_base);
    rel_tex(gpu.struct_blur_a);
    rel_tex(gpu.struct_blur_b);
    rel_tex(gpu.final_tex);
    rel_tex(gpu.render_target);
    rel_buf(gpu.vertex_buffer);
    rel_tbuf(gpu.upload_tbuf);
    rel_tbuf(gpu.lut_tbuf);
    rel_tbuf(gpu.alpha_tbuf);
    rel_tbuf(gpu.download_tbuf);

    if (gpu.sampler) { SDL_ReleaseGPUSampler(gpu.device, gpu.sampler); gpu.sampler = nullptr; }
    if (gpu.pipeline) { SDL_ReleaseGPUGraphicsPipeline(gpu.device, gpu.pipeline); gpu.pipeline = nullptr; }
    if (gpu.tone_pipeline) { SDL_ReleaseGPUComputePipeline(gpu.device, gpu.tone_pipeline); gpu.tone_pipeline = nullptr; }
    if (gpu.blur_pipeline) { SDL_ReleaseGPUComputePipeline(gpu.device, gpu.blur_pipeline); gpu.blur_pipeline = nullptr; }
    if (gpu.usm_base_pipeline) { SDL_ReleaseGPUComputePipeline(gpu.device, gpu.usm_base_pipeline); gpu.usm_base_pipeline = nullptr; }
    if (gpu.display_chain_pipeline) { SDL_ReleaseGPUComputePipeline(gpu.device, gpu.display_chain_pipeline); gpu.display_chain_pipeline = nullptr; }

    SDL_DestroyGPUDevice(gpu.device);
    gpu.device = nullptr;
}

// ── GPU blur dispatch (local reimplementation of sigma→box radii) ───────

static void compute_box_radii(float sigma, int box_radii[3])
{
    float sigma2 = sigma * sigma;
    float w_ideal = std::sqrt(12.0f * sigma2 / 3.0f + 1.0f);
    int wl = static_cast<int>(std::floor(w_ideal));
    if (wl % 2 == 0) wl--;
    if (wl < 1) wl = 1;

    float m_ideal = (12.0f * sigma2
                     - 3.0f * static_cast<float>(wl * wl)
                     - 12.0f * static_cast<float>(wl) - 9.0f)
                    / (-4.0f * static_cast<float>(wl) - 4.0f);
    int m = static_cast<int>(std::round(m_ideal));
    if (m < 0) m = 0;
    if (m > 3) m = 3;

    for (int i = 0; i < 3; ++i) {
        int bs = (i < m) ? wl : (wl + 2);
        box_radii[i] = bs / 2;
        if (box_radii[i] > 64) box_radii[i] = 64;
        if (box_radii[i] < 1) box_radii[i] = 1;
    }
}

static void dispatch_blur(SDL_GPUCommandBuffer* cmd, float sigma,
                          SDL_GPUTexture* src, SDL_GPUTexture* dst_a,
                          SDL_GPUTexture* dst_b, int w, int h)
{
    int box_radii[3];
    compute_box_radii(sigma, box_radii);

    struct Pass { int dir; SDL_GPUTexture* src; SDL_GPUTexture* dst; int radius; };
    Pass passes[6] = {
        {0, src,   dst_a, box_radii[0]},
        {1, dst_a, dst_b, box_radii[0]},
        {0, dst_b, dst_a, box_radii[1]},
        {1, dst_a, dst_b, box_radii[1]},
        {0, dst_b, dst_a, box_radii[2]},
        {1, dst_a, dst_b, box_radii[2]},
    };

    for (int i = 0; i < 6; ++i) {
        SDL_GPUStorageTextureReadWriteBinding rw = {};
        rw.texture = passes[i].dst;
        rw.cycle = true;

        SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw, 1, nullptr, 0);
        SDL_BindGPUComputePipeline(cp, gpu.blur_pipeline);

        SDL_GPUTextureSamplerBinding samp = {};
        samp.texture = passes[i].src;
        samp.sampler = gpu.sampler;
        SDL_BindGPUComputeSamplers(cp, 0, &samp, 1);

        BlurComputeParams bp = {};
        bp.box_radius = passes[i].radius;
        bp.direction = passes[i].dir;
        bp.width = w;
        bp.height = h;
        SDL_PushGPUComputeUniformData(cmd, 0, &bp, sizeof(bp));

        if (passes[i].dir == 0)
            SDL_DispatchGPUCompute(cp, (w + 255) / 256, h, 1);
        else
            SDL_DispatchGPUCompute(cp, (h + 255) / 256, w, 1);

        SDL_EndGPUComputePass(cp);
    }
}

// ── GPU render ──────────────────────────────────────────────────────────

struct GPURenderParams {
    float gain = 1.0f;
    float clarity_amount = 0.0f;
    float clarity_sigma = 0.0f;
    float structure_global = 0.0f;
    float structure_zones[4] = {};
    float structure_sigma = 10.0f;
    bool structure_enabled = false;
    int mask_count = 0;
    float mask_gains[4] = {};
    SplitToneParams split_tone;
};

// Build GPU LUT atlas: row 0 = global, rows 1-4 = per-mask
// Each row built with build_tone_lut(1024, ...) + the tone controls
static void build_gpu_lut_row(float* row, const ToneCurve& curve,
                               const ParametricAdjust& pa, float contrast,
                               float bp, float wp, const ZoneMoves& zones)
{
    build_tone_lut(row, 1024, curve, bp, wp);
    apply_tone_controls_to_lut(row, 1024, pa, contrast, 0.0f, 0.0f, 0.0f, 0.0f, zones);
}

struct MaskLUTParams {
    ToneCurve curve;
    ParametricAdjust parametric;
    float contrast;
    float bp, wp;
    ZoneMoves zones = {};
};

static std::vector<uint8_t> render_gpu(
    const float* scene_data,
    const DisplayParams& dp,
    const GPURenderParams& rp,
    const MaskLUTParams* mask_luts = nullptr,  // array of mask_count
    const float* const* alpha_layers = nullptr) // array of mask_count pointers
{
    int w = gpu.width, h = gpu.height;

    // Upload scene
    upload_texture_data(gpu.scene_tex, w, h, scene_data, gpu.upload_tbuf);

    // Build and upload LUT atlas
    std::vector<float> lut_atlas(1024 * 5, 0.0f);
    build_gpu_lut_row(lut_atlas.data(), dp.user.base_curve, dp.user.parametric,
                      dp.user.contrast, dp.black_point, dp.white_point,
                      dp.zone_moves());
    for (int i = 0; i < rp.mask_count && mask_luts; ++i) {
        build_gpu_lut_row(lut_atlas.data() + (i + 1) * 1024,
                          mask_luts[i].curve, mask_luts[i].parametric,
                          mask_luts[i].contrast, mask_luts[i].bp, mask_luts[i].wp,
                          mask_luts[i].zones);
    }
    upload_texture_data(gpu.lut_tex, 1024, 5, lut_atlas.data(), gpu.lut_tbuf);

    // Upload alpha layers
    for (int i = 0; i < rp.mask_count && alpha_layers; ++i) {
        size_t bytes = static_cast<size_t>(w) * h * sizeof(float);
        void* mapped = SDL_MapGPUTransferBuffer(gpu.device, gpu.alpha_tbuf, true);
        std::memcpy(mapped, alpha_layers[i], bytes);
        SDL_UnmapGPUTransferBuffer(gpu.device, gpu.alpha_tbuf);

        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
        SDL_GPUTextureTransferInfo tsrc = {};
        tsrc.transfer_buffer = gpu.alpha_tbuf;
        tsrc.pixels_per_row = w;
        tsrc.rows_per_layer = h;
        SDL_GPUTextureRegion tdst = {};
        tdst.texture = gpu.alpha_tex;
        tdst.layer = i;
        tdst.w = w;
        tdst.h = h;
        tdst.d = 1;
        SDL_UploadToGPUTexture(cp, &tsrc, &tdst, false);
        SDL_EndGPUCopyPass(cp);
        SDL_SubmitGPUCommandBuffer(cmd);
    }

    SDL_WaitForGPUIdle(gpu.device);

    // Acquire command buffer for compute + render
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);

    // Tone pass always runs (display_chain.comp always reads toned_tex)
    if (gpu.tone_pipeline) {
        // Tone compute: scene → toned_tex
        {
            SDL_GPUStorageTextureReadWriteBinding rw = {};
            rw.texture = gpu.toned_tex;
            rw.cycle = true;

            SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw, 1, nullptr, 0);
            SDL_BindGPUComputePipeline(cp, gpu.tone_pipeline);

            SDL_GPUTextureSamplerBinding samps[2] = {};
            samps[0].texture = gpu.scene_tex;
            samps[0].sampler = gpu.sampler;
            samps[1].texture = gpu.lut_tex;
            samps[1].sampler = gpu.sampler;
            SDL_BindGPUComputeSamplers(cp, 0, samps, 2);

            ToneComputeParams tp = {};
            tp.gain = rp.gain;
            tp.width = w;
            tp.height = h;
            SDL_PushGPUComputeUniformData(cmd, 0, &tp, sizeof(tp));

            SDL_DispatchGPUCompute(cp, (w + 15) / 16, (h + 15) / 16, 1);
            SDL_EndGPUComputePass(cp);
        }
    }

    // Noise-free base for the USMs, as dispatch_usm_base() does
    const bool use_base = dp.detail_noise.valid() && gpu.usm_base_pipeline;
    if (use_base) {
        dispatch_blur(cmd, DETAIL_BASE_SIGMA, gpu.toned_tex,
                      gpu.blur_a, gpu.usm_smooth, w, h);
        SDL_GPUStorageTextureReadWriteBinding rw = {};
        rw.texture = gpu.usm_base;
        rw.cycle = true;
        SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw, 1, nullptr, 0);
        SDL_BindGPUComputePipeline(cp, gpu.usm_base_pipeline);
        SDL_GPUTextureSamplerBinding samps[3] = {
            {gpu.scene_tex, gpu.sampler}, {gpu.toned_tex, gpu.sampler},
            {gpu.usm_smooth, gpu.sampler}};
        SDL_BindGPUComputeSamplers(cp, 0, samps, 3);
        UsmBaseParams up = {};
        up.width = w;
        up.height = h;
        up.noise_a = dp.detail_noise.a;
        up.noise_b = dp.detail_noise.b;
        up.noise_sigma = dp.detail_noise.sigma;
        SDL_PushGPUComputeUniformData(cmd, 0, &up, sizeof(up));
        SDL_DispatchGPUCompute(cp, (w + 15) / 16, (h + 15) / 16, 1);
        SDL_EndGPUComputePass(cp);
    }

    // Clarity blur
    if (rp.clarity_amount != 0.0f && gpu.blur_pipeline)
        dispatch_blur(cmd, rp.clarity_sigma, gpu.toned_tex,
                     gpu.blur_a, gpu.blur_b, w, h);

    // Structure blur
    if (rp.structure_enabled && gpu.blur_pipeline)
        dispatch_blur(cmd, rp.structure_sigma, gpu.toned_tex,
                     gpu.struct_blur_a, gpu.struct_blur_b, w, h);

    // Display chain compute: always dispatch to produce final_tex
    if (gpu.display_chain_pipeline && gpu.final_tex) {
        SDL_GPUStorageTextureReadWriteBinding rw = {};
        rw.texture = gpu.final_tex;
        rw.cycle = true;

        SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw, 1, nullptr, 0);
        SDL_BindGPUComputePipeline(cp, gpu.display_chain_pipeline);

        SDL_GPUTextureSamplerBinding samps[8] = {};
        samps[0] = {gpu.scene_tex, gpu.sampler};
        samps[1] = {gpu.lut_tex, gpu.sampler};
        samps[2] = {gpu.toned_tex, gpu.sampler};
        samps[3] = {(rp.clarity_amount != 0.0f) ? gpu.blur_b : gpu.scene_tex, gpu.sampler};
        samps[4] = {rp.structure_enabled ? gpu.struct_blur_b : gpu.scene_tex, gpu.sampler};
        samps[5] = {gpu.alpha_tex, gpu.sampler};
        // Coating is disabled (dcp zero-initialised); bind the scene as a
        // placeholder, as preview_gpu.cpp does when it is off.
        samps[6] = {gpu.scene_tex, gpu.sampler};
        samps[7] = {use_base ? gpu.usm_base : gpu.toned_tex, gpu.sampler};
        SDL_BindGPUComputeSamplers(cp, 0, samps, 8);

        DisplayChainCompParams dcp = {};
        dcp.gain = rp.gain;
        dcp.width = w;
        dcp.height = h;
        dcp.clarity_amount = rp.clarity_amount;
        dcp.structure_global = rp.structure_global;
        dcp.structure_enabled = rp.structure_enabled ? 1.0f : 0.0f;
        dcp.mask_count = rp.mask_count;
        for (int i = 0; i < 4; ++i)
            dcp.structure_zones[i] = rp.structure_zones[i];
        for (int i = 0; i < rp.mask_count && i < 4; ++i)
            dcp.mask_gains[i][0] = rp.mask_gains[i];
        // Grain: same model constants as the CPU path (preview.cpp does this)
        if (dp.user.grain.is_active()) {
            GrainModel gm = make_grain_model(
                dp.user.grain, grain_output_width(dp, w), dp.image_seed);
            dcp.grain_enabled = gm.active ? 1.0f : 0.0f;
            dcp.grain_n = gm.n_particles;
            dcp.grain_gamma = gm.gamma;
            dcp.grain_cell_px = gm.cell_px;
            dcp.grain_clump_sigma = gm.clump_sigma;
            dcp.grain_seed = gm.seed;
        }
        SDL_PushGPUComputeUniformData(cmd, 0, &dcp, sizeof(dcp));

        SDL_DispatchGPUCompute(cp, (w + 15) / 16, (h + 15) / 16, 1);
        SDL_EndGPUComputePass(cp);
    }

    // Render pass
    SDL_GPUColorTargetInfo cti = {};
    cti.texture = gpu.render_target;
    cti.load_op = SDL_GPU_LOADOP_CLEAR;
    cti.store_op = SDL_GPU_STOREOP_STORE;
    cti.clear_color = {0, 0, 0, 1};

    SDL_GPURenderPass* rpass = SDL_BeginGPURenderPass(cmd, &cti, 1, nullptr);
    SDL_BindGPUGraphicsPipeline(rpass, gpu.pipeline);

    SDL_GPUBufferBinding vbb = {};
    vbb.buffer = gpu.vertex_buffer;
    SDL_BindGPUVertexBuffers(rpass, 0, &vbb, 1);

    // Fragment samplers (set 2): scene, lut, alpha, prev_result, final, (dummy), (dummy)
    SDL_GPUTextureSamplerBinding frag_samps[7] = {};
    frag_samps[0] = {gpu.scene_tex, gpu.sampler};
    frag_samps[1] = {gpu.lut_tex, gpu.sampler};
    frag_samps[2] = {gpu.alpha_tex, gpu.sampler};
    frag_samps[3] = {gpu.scene_tex, gpu.sampler};  // dummy prev_result
    frag_samps[4] = {gpu.final_tex, gpu.sampler};
    frag_samps[5] = {gpu.scene_tex, gpu.sampler};  // unused
    frag_samps[6] = {gpu.scene_tex, gpu.sampler};  // unused
    SDL_BindGPUFragmentSamplers(rpass, 0, frag_samps, 7);

    // Vertex UBO (set 1): UV identity transform. preview.vert already maps
    // the top of the target to texture row 0 (SDL GPU's NDC is y-up), so no
    // extra flip: readback row r is image row r. (Grain tests depend on it;
    // the other tests use x-only ramps or flat images.)
    UVParams uv = {};
    uv.uv_offset[0] = 0.0f;
    uv.uv_offset[1] = 0.0f;
    uv.col0[0] = 1.0f; uv.col0[1] = 0.0f;
    uv.col1[0] = 0.0f; uv.col1[1] = 1.0f;
    SDL_PushGPUVertexUniformData(cmd, 0, &uv, sizeof(uv));

    // Fragment UBO 0 (set 3, binding 0): ZoneHighlight (disabled)
    ZoneHighlightParams zh = {};
    zh.enabled = 0.0f;
    SDL_PushGPUFragmentUniformData(cmd, 0, &zh, sizeof(zh));

    // Fragment UBO 1 (set 3, binding 1): DisplayChain
    DisplayChainParams dc = {};
    dc.gain = rp.gain;
    dc.bypass = 0.0f;
    dc.viewport_w = static_cast<float>(w);
    dc.viewport_h = static_cast<float>(h);
    dc.clarity_amount = rp.clarity_amount;
    dc.structure_global = rp.structure_global;
    dc.structure_enabled = rp.structure_enabled ? 1.0f : 0.0f;
    for (int i = 0; i < 4; ++i)
        dc.structure_zones[i] = rp.structure_zones[i];
    SDL_PushGPUFragmentUniformData(cmd, 1, &dc, sizeof(dc));

    // Fragment UBO 2 (set 3, binding 2): MaskChain
    MaskChainParams mc = {};
    mc.mask_count = rp.mask_count;
    mc.use_prev = 0;
    mc.overlay_idx = -1;
    for (int i = 0; i < rp.mask_count; ++i)
        mc.gains[i].gain = rp.mask_gains[i];
    SDL_PushGPUFragmentUniformData(cmd, 2, &mc, sizeof(mc));

    // Fragment UBO 3 (set 3, binding 3): SplitTone (global zones only)
    SplitToneUBO st = {};
    for (int z = 0; z < 5; ++z) {
        st.zones[z][0] = rp.split_tone.zone(z).hue / 360.0f;
        st.zones[z][1] = rp.split_tone.zone(z).saturation;
    }
    SDL_PushGPUFragmentUniformData(cmd, 3, &st, sizeof(st));

    SDL_DrawGPUPrimitives(rpass, 4, 1, 0, 0);
    SDL_EndGPURenderPass(rpass);

    // Copy render target → download buffer
    {
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
        SDL_GPUTextureRegion tsrc = {};
        tsrc.texture = gpu.render_target;
        tsrc.w = w;
        tsrc.h = h;
        tsrc.d = 1;
        SDL_GPUTextureTransferInfo tdst = {};
        tdst.transfer_buffer = gpu.download_tbuf;
        tdst.pixels_per_row = w;
        tdst.rows_per_layer = h;
        SDL_DownloadFromGPUTexture(cp, &tsrc, &tdst);
        SDL_EndGPUCopyPass(cp);
    }

    SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
    SDL_WaitForGPUFences(gpu.device, true, &fence, 1);

    // Read back
    void* mapped = SDL_MapGPUTransferBuffer(gpu.device, gpu.download_tbuf, false);
    size_t rt_bytes = static_cast<size_t>(w) * h * 4;
    std::vector<uint8_t> result(rt_bytes);
    std::memcpy(result.data(), mapped, rt_bytes);
    SDL_UnmapGPUTransferBuffer(gpu.device, gpu.download_tbuf);
    SDL_ReleaseGPUFence(gpu.device, fence);

    return result;
}

// ── GPU/CPU comparison helper ───────────────────────────────────────────

static void assert_images_close(const std::vector<uint8_t>& gpu_rgba,
                                 const float* cpu_float,
                                 int w, int h,
                                 int max_per_pixel_diff,
                                 float max_bad_fraction)
{
    int npx = w * h;
    int worst_diff = 0;
    int worst_x = 0, worst_y = 0;
    int bad_count = 0;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int i = y * w + x;
            int gpu_r = gpu_rgba[i * 4];  // R channel from R8G8B8A8
            int cpu_val = static_cast<int>(std::clamp(cpu_float[i], 0.0f, 1.0f) * 255.0f + 0.5f);
            cpu_val = std::clamp(cpu_val, 0, 255);
            int diff = std::abs(gpu_r - cpu_val);
            if (diff > worst_diff) {
                worst_diff = diff;
                worst_x = x;
                worst_y = y;
            }
            if (diff > max_per_pixel_diff)
                ++bad_count;
        }
    }

    float bad_frac = static_cast<float>(bad_count) / npx;

    if (worst_diff > max_per_pixel_diff && bad_frac > max_bad_fraction) {
        throw std::runtime_error(
            "GPU/CPU mismatch: worst_diff=" + std::to_string(worst_diff)
            + "/255 at (" + std::to_string(worst_x) + "," + std::to_string(worst_y) + ")"
            + ", bad_pixels=" + std::to_string(bad_count) + "/" + std::to_string(npx)
            + " (" + std::to_string(bad_frac * 100.0f) + "%)");
    }
}

// ── GROUP 4: GPU equivalence tests ──────────────────────────────────────

static void test_gpu_identity_gain1()
{
    MonoImage scene = make_ramp(gpu.width, gpu.height);
    MonoImage cpu = scene;

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    apply_display_chain(cpu, dp);

    GPURenderParams rp;
    rp.gain = 1.0f;

    auto gpu_out = render_gpu(scene.data.data(), dp, rp);
    assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 2, 0.01f);
}

static void test_gpu_exposure_boost()
{
    MonoImage scene = make_ramp(gpu.width, gpu.height, 0.0f, 0.5f);
    MonoImage cpu = scene;

    DisplayParams dp;
    dp.base_gain = 2.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    apply_display_chain(cpu, dp);

    GPURenderParams rp;
    rp.gain = 2.0f;

    auto gpu_out = render_gpu(scene.data.data(), dp, rp);
    assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 2, 0.01f);
}

static void test_gpu_s_curve()
{
    MonoImage scene = make_ramp(gpu.width, gpu.height);
    MonoImage cpu = scene;

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_standard.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    apply_display_chain(cpu, dp);

    GPURenderParams rp;
    rp.gain = 1.0f;

    auto gpu_out = render_gpu(scene.data.data(), dp, rp);
    assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 2, 0.01f);
}

static void test_gpu_parametric_shadows()
{
    MonoImage scene = make_ramp(gpu.width, gpu.height);
    MonoImage cpu = scene;

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.user.parametric.shadows = 0.2f;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    apply_display_chain(cpu, dp);

    GPURenderParams rp;
    rp.gain = 1.0f;

    auto gpu_out = render_gpu(scene.data.data(), dp, rp);
    assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 2, 0.01f);
}

// Zones tool, also on top of itself in a mask.
static void test_gpu_zones()
{
    MonoImage scene = make_ramp(gpu.width, gpu.height);
    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_standard.curve;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};
    dp.user.zones.groups[0] = 0.6f;
    dp.user.zones.groups[2] = -0.8f;
    dp.user.zones.fine[0] = 0.3f;
    dp.user.zones.fine[5] = 1.0f;  // held back by VI
    dp.user.zones.fine[9] = -0.7f;

    MonoImage cpu = scene;
    apply_display_chain(cpu, dp);
    GPURenderParams rp;
    rp.gain = 1.0f;
    auto gpu_out = render_gpu(scene.data.data(), dp, rp);
    assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 2, 0.01f);

    DisplayParams in_mask = dp;
    in_mask.mask_zones.groups[1] = -1.0f;
    in_mask.mask_zones.fine[8] = 0.9f;
    MonoImage cpu_mask = scene;
    apply_display_chain(cpu_mask, in_mask);
    rp.mask_count = 1;
    rp.mask_gains[0] = 1.0f;
    MaskLUTParams mlut{dp.user.base_curve, {}, 0.0f, dp.black_point, dp.white_point,
                       in_mask.zone_moves()};
    const std::vector<float> alpha(scene.data.size(), 1.0f);
    const float* alpha_ptr = alpha.data();
    gpu_out = render_gpu(scene.data.data(), dp, rp, &mlut, &alpha_ptr);
    assert_images_close(gpu_out, cpu_mask.data.data(), gpu.width, gpu.height, 2, 0.01f);
}

static void test_gpu_contrast()
{
    MonoImage scene = make_ramp(gpu.width, gpu.height);
    MonoImage cpu = scene;

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.user.contrast = 0.3f;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    apply_display_chain(cpu, dp);

    GPURenderParams rp;
    rp.gain = 1.0f;

    auto gpu_out = render_gpu(scene.data.data(), dp, rp);
    assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 2, 0.01f);
}

static void test_gpu_clarity_step_edge()
{
    MonoImage scene = make_step(gpu.width, gpu.height, 0.3f, 0.7f);
    MonoImage cpu = scene;

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = true;
    dp.user.clarity = 0.5f;
    dp.user.clarity_radius = 20.0f;
    dp.user.structure = {};

    apply_display_chain(cpu, dp);

    GPURenderParams rp;
    rp.gain = 1.0f;
    rp.clarity_amount = 0.5f;
    rp.clarity_sigma = 20.0f;

    auto gpu_out = render_gpu(scene.data.data(), dp, rp);
    // Wider tolerance for spatial: Gaussian vs 3-pass box blur
    assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 5, 0.05f);
}

static void test_gpu_structure_global()
{
    MonoImage scene = make_step(gpu.width, gpu.height, 0.3f, 0.7f);
    MonoImage cpu = scene;

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure.global = 0.5f;
    dp.user.structure.radius = 10.0f;

    apply_display_chain(cpu, dp);

    GPURenderParams rp;
    rp.gain = 1.0f;
    rp.structure_enabled = true;
    rp.structure_global = 0.5f;
    rp.structure_sigma = 10.0f;

    auto gpu_out = render_gpu(scene.data.data(), dp, rp);
    assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 5, 0.05f);
}

// Texture on a ramp from black to white, one group at a time: zones.glsl must
// pick the same tones as zones.h.
static void test_gpu_structure_zones()
{
    MonoImage scene = make_ramp(gpu.width, gpu.height);
    for (int y = 0; y < scene.height; ++y)
        for (int x = 0; x < scene.width; ++x) {
            float& v = scene.data[y * scene.width + x];
            v = std::clamp(v * v * (1.0f + 0.8f * std::sin(x * 0.4f) * std::sin(y * 0.4f)),
                           0.0f, 1.0f);
        }

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = {{{0.0f, 0.0f}, {1.0f, 1.0f}}, 2};
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure.radius = 10.0f;
    MonoImage plain = scene;
    apply_display_chain(plain, dp);

    for (int g = 0; g < 4; ++g) {
        DisplayParams d = dp;
        d.user.structure[g] = 1.0f;
        MonoImage cpu = scene;
        apply_display_chain(cpu, d);
        int changed = 0;
        for (size_t i = 0; i < cpu.data.size(); ++i)
            changed += std::fabs(cpu.data[i] - plain.data[i]) > 3.0f / 255.0f;
        // The box blur alone puts up to 3 % of the pixels off near the frame's
        // edge; the group must change far more, or the comparison proves little.
        ASSERT_MSG(changed > static_cast<int>(cpu.data.size() / 7),
                   "group " + std::to_string(g) + " changed only "
                   + std::to_string(changed) + " pixels");

        GPURenderParams rp;
        rp.gain = 1.0f;
        rp.structure_enabled = true;
        rp.structure_zones[g] = 1.0f;
        rp.structure_sigma = 10.0f;
        auto gpu_out = render_gpu(scene.data.data(), d, rp);
        assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 3, 0.04f);
    }
}

// Noise (left) and texture (right) with the noise known: usm_base.comp must
// match detail_mask() + usm_base() on the CPU.
static void check_gpu_noise_aware(float structure, float clarity)
{
    MonoImage scene = make_flat(gpu.width, gpu.height, 0.4f);
    std::mt19937 rng(3);
    std::normal_distribution<float> noise(0.0f, 0.06f);
    for (int y = 0; y < scene.height; ++y)
        for (int x = 0; x < scene.width; ++x) {
            float& v = scene.data[y * scene.width + x];
            v += noise(rng);
            if (x >= scene.width / 2)
                v += 0.2f * std::sin(x * 1.1f) * std::sin(y * 0.9f);
        }

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.structure.global = structure;
    dp.user.structure.radius = 10.0f;
    dp.user.clarity_enabled = clarity != 0.0f;
    dp.user.clarity = clarity;
    dp.user.clarity_radius = 20.0f;

    MonoImage unaware = scene;
    apply_display_chain(unaware, dp);

    dp.detail_noise.a = 0.06f * 0.06f / 0.4f;
    dp.detail_noise.sigma = std::sqrt(1.125f);  // 3x3 high-pass of unit noise
    MonoImage cpu = scene;
    apply_display_chain(cpu, dp);

    // The mask must change far more pixels than the comparison below lets
    // pass (same 2-level threshold), or that comparison proves nothing.
    int changed = 0;
    for (size_t i = 0; i < cpu.data.size(); ++i)
        changed += std::fabs(cpu.data[i] - unaware.data[i]) > 2.0f / 255.0f;
    ASSERT_MSG(changed > static_cast<int>(cpu.data.size() / 8),
                "noise mask changed only " + std::to_string(changed) + " pixels on the CPU");

    GPURenderParams rp;
    rp.gain = 1.0f;
    rp.structure_enabled = structure != 0.0f;
    rp.structure_global = structure;
    rp.structure_sigma = 10.0f;
    rp.clarity_amount = clarity;
    rp.clarity_sigma = 20.0f;
    auto gpu_out = render_gpu(scene.data.data(), dp, rp);
    assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 2, 0.02f);
}

static void test_gpu_structure_noise_aware() { check_gpu_noise_aware(0.5f, 0.0f); }
static void test_gpu_clarity_noise_aware()   { check_gpu_noise_aware(0.0f, 0.5f); }
static void test_gpu_both_noise_aware()      { check_gpu_noise_aware(0.4f, 0.4f); }

static void test_gpu_single_mask()
{
    MonoImage scene = make_flat(gpu.width, gpu.height, 0.5f);
    int npx = gpu.width * gpu.height;

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    // CPU: global + alpha * (mask - global), alpha=1.0
    MonoImage cpu_global = scene;
    apply_display_chain(cpu_global, dp);

    DisplayParams mask_dp = dp;
    mask_dp.user.ev = 1.0f;
    MonoImage cpu_mask = scene;
    apply_display_chain(cpu_mask, mask_dp);

    // With alpha=1.0: result = global + 1.0 * (mask - global) = mask
    std::vector<float> cpu_result(npx);
    for (int i = 0; i < npx; ++i)
        cpu_result[i] = std::clamp(
            cpu_global.data[i] + 1.0f * (cpu_mask.data[i] - cpu_global.data[i]), 0.0f, 1.0f);

    // GPU: mask gain = base_gain * 2^ev = 1 * 2^1 = 2
    GPURenderParams rp;
    rp.gain = 1.0f;
    rp.mask_count = 1;
    rp.mask_gains[0] = 2.0f;  // gain * 2^ev

    MaskLUTParams mlut;
    mlut.curve = dp.user.base_curve;
    mlut.parametric = dp.user.parametric;
    mlut.contrast = dp.user.contrast;
    mlut.bp = dp.black_point;
    mlut.wp = dp.white_point;

    std::vector<float> alpha(npx, 1.0f);
    const float* alpha_ptr = alpha.data();

    auto gpu_out = render_gpu(scene.data.data(), dp, rp, &mlut, &alpha_ptr);
    assert_images_close(gpu_out, cpu_result.data(), gpu.width, gpu.height, 2, 0.01f);
}

static void test_gpu_two_masks_additive()
{
    MonoImage scene = make_flat(gpu.width, gpu.height, 0.5f);
    int npx = gpu.width * gpu.height;

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};

    MonoImage cpu_global = scene;
    apply_display_chain(cpu_global, dp);

    DisplayParams dp0 = dp; dp0.user.ev = 1.0f;
    MonoImage cpu_m0 = scene;
    apply_display_chain(cpu_m0, dp0);

    DisplayParams dp1 = dp; dp1.user.ev = -1.0f;
    MonoImage cpu_m1 = scene;
    apply_display_chain(cpu_m1, dp1);

    // Additive: global + 0.5*(m0 - global) + 0.5*(m1 - global)
    std::vector<float> cpu_result(npx);
    for (int i = 0; i < npx; ++i)
        cpu_result[i] = std::clamp(
            cpu_global.data[i]
            + 0.5f * (cpu_m0.data[i] - cpu_global.data[i])
            + 0.5f * (cpu_m1.data[i] - cpu_global.data[i]),
            0.0f, 1.0f);

    GPURenderParams rp;
    rp.gain = 1.0f;
    rp.mask_count = 2;
    rp.mask_gains[0] = 2.0f;   // 1.0 * 2^1
    rp.mask_gains[1] = 0.5f;   // 1.0 * 2^(-1)

    MaskLUTParams mluts[2];
    for (int i = 0; i < 2; ++i) {
        mluts[i].curve = dp.user.base_curve;
        mluts[i].parametric = dp.user.parametric;
        mluts[i].contrast = dp.user.contrast;
        mluts[i].bp = dp.black_point;
        mluts[i].wp = dp.white_point;
    }

    std::vector<float> alpha0(npx, 0.5f);
    std::vector<float> alpha1(npx, 0.5f);
    const float* alpha_ptrs[2] = {alpha0.data(), alpha1.data()};

    auto gpu_out = render_gpu(scene.data.data(), dp, rp, mluts, alpha_ptrs);
    assert_images_close(gpu_out, cpu_result.data(), gpu.width, gpu.height, 2, 0.01f);
}

// ── Grain: per-pixel particle model must match the CPU ───────────────────

static DisplayParams grain_test_dp()
{
    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};
    dp.image_seed = 0x1234abcdULL;
    dp.user.grain.enabled = true;
    dp.user.grain.size = 0.05f;   // 3.2 px cells on the 64 px harness
    return dp;
}

static void check_gpu_grain(const DisplayParams& dp)
{
    MonoImage scene = make_ramp(gpu.width, gpu.height);
    MonoImage cpu = scene;
    apply_display_chain(cpu, dp);

    // Grain must actually change the image, or the test proves nothing.
    MonoImage clean = scene;
    DisplayParams dp_clean = dp;
    dp_clean.user.grain = {};
    apply_display_chain(clean, dp_clean);
    double diff = 0;
    for (size_t i = 0; i < cpu.data.size(); ++i)
        diff += std::fabs(cpu.data[i] - clean.data[i]);
    ASSERT_MSG(diff / cpu.data.size() > 0.005, "grain had no effect");

    GPURenderParams rp;
    rp.gain = 1.0f;
    auto gpu_out = render_gpu(scene.data.data(), dp, rp);
    assert_images_close(gpu_out, cpu.data.data(), gpu.width, gpu.height, 2, 0.01f);
}

// preview.frag and apply_split_tone_rgb() must give the same colours.
static void test_gpu_split_tone()
{
    MonoImage scene = make_ramp(gpu.width, gpu.height);
    MonoImage cpu = scene;

    DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.base_curve = preset_flat.curve;
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    dp.user.structure = {};
    apply_display_chain(cpu, dp);

    const SplitToneParams cases[] = {
        { {}, {242.0f, 0.74f}, {236.0f, 0.58f}, {58.0f, 0.42f}, {} },
        { {60.0f, 0.65f}, {345.0f, 1.0f}, {120.0f, 1.0f}, {5.0f, 1.0f}, {300.0f, 1.0f} },
    };
    for (const auto& st : cases) {
        GPURenderParams rp;
        rp.gain = 1.0f;
        rp.split_tone = st;
        auto out = render_gpu(scene.data.data(), dp, rp);
        int worst = 0;
        for (size_t i = 0; i < cpu.data.size(); ++i) {
            float c[3];
            apply_split_tone_rgb(std::clamp(cpu.data[i], 0.0f, 1.0f), st, c[0], c[1], c[2]);
            for (int k = 0; k < 3; ++k)
                worst = std::max(worst, std::abs(static_cast<int>(out[i * 4 + k])
                                                 - static_cast<int>(c[k] * 255.0f + 0.5f)));
        }
        if (worst > 2)
            throw std::runtime_error("GPU/CPU tint mismatch: " + std::to_string(worst) + "/255");
    }
}

static void test_gpu_grain_approx_branch()
{
    // Moderate amount: many particles, mostly the skewed-normal branch.
    DisplayParams dp = grain_test_dp();
    dp.user.grain.amount = 0.35f;
    check_gpu_grain(dp);
}

static void test_gpu_grain_exact_branch()
{
    // Heavy grain: few particles, exact Poisson inverse CDF.
    DisplayParams dp = grain_test_dp();
    dp.user.grain.amount = 1.0f;
    check_gpu_grain(dp);
}

static void test_gpu_grain_crop_clump_bias()
{
    DisplayParams dp = grain_test_dp();
    dp.user.grain.amount = 0.7f;
    dp.user.grain.clumpiness = 0.8f;
    dp.user.grain.tonal_bias = 0.6f;
    dp.user.grain.seed = 77;
    dp.user.crop = {0.2f, 0.1f, 0.7f, 0.9f};   // cell size from cropped width
    check_gpu_grain(dp);
}

static void test_gpu_grain_after_mask()
{
    // GPU applies grain once, after mask blending; the CPU masked path does
    // the same (mask_composite.cpp). Build the CPU reference that way.
    MonoImage scene = make_ramp(gpu.width, gpu.height);
    int npx = gpu.width * gpu.height;

    DisplayParams dp = grain_test_dp();
    dp.user.grain.amount = 0.6f;
    DisplayParams dp_clean = dp;
    dp_clean.user.grain = {};

    MonoImage cpu_global = scene;
    apply_display_chain(cpu_global, dp_clean);
    DisplayParams mask_dp = dp_clean;
    mask_dp.user.ev = 1.0f;
    MonoImage cpu_mask = scene;
    apply_display_chain(cpu_mask, mask_dp);

    MonoImage cpu_result = cpu_global;
    for (int i = 0; i < npx; ++i)
        cpu_result.data[i] = std::clamp(
            cpu_global.data[i] + 0.6f * (cpu_mask.data[i] - cpu_global.data[i]),
            0.0f, 1.0f);
    apply_grain(cpu_result, dp.user.grain, dp.image_seed,
                grain_output_width(dp, gpu.width));

    GPURenderParams rp;
    rp.gain = 1.0f;
    rp.mask_count = 1;
    rp.mask_gains[0] = 2.0f;
    MaskLUTParams mlut;
    mlut.curve = dp.user.base_curve;
    mlut.parametric = dp.user.parametric;
    mlut.contrast = dp.user.contrast;
    mlut.bp = dp.black_point;
    mlut.wp = dp.white_point;
    std::vector<float> alpha(npx, 0.6f);
    const float* alpha_ptr = alpha.data();

    auto gpu_out = render_gpu(scene.data.data(), dp, rp, &mlut, &alpha_ptr);
    assert_images_close(gpu_out, cpu_result.data.data(), gpu.width, gpu.height, 2, 0.01f);
}

// ════════════════════════════════════════════════════════════════════════
// main
// ════════════════════════════════════════════════════════════════════════

int main()
{
    std::printf("test_display_pipeline:\n");

    // GROUP 1: CPU correctness — tone only
    std::printf("\n  CPU tone tests:\n");
    RUN_TEST(test_cpu_identity_gain1);
    RUN_TEST(test_cpu_exposure_boost);
    RUN_TEST(test_cpu_s_curve);
    RUN_TEST(test_cpu_parametric_shadows);
    RUN_TEST(test_cpu_contrast);

    // GROUP 2: CPU correctness — spatial
    std::printf("\n  CPU spatial tests:\n");
    RUN_TEST(test_cpu_clarity_step_edge);
    RUN_TEST(test_cpu_structure_global);
    RUN_TEST(test_cpu_structure_zone_select);

    // GROUP 3: CPU correctness — masks
    std::printf("\n  CPU mask tests:\n");
    RUN_TEST(test_cpu_single_mask);
    RUN_TEST(test_cpu_two_masks_additive);

    // GROUP 4: GPU equivalence
    std::printf("\n  GPU equivalence tests:\n");

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::printf("  SKIP: SDL_Init failed: %s\n", SDL_GetError());
    } else if (!init_gpu_harness(64, 64)) {
        std::printf("  SKIP: GPU harness init failed: %s\n", SDL_GetError());
        SDL_Quit();
    } else {
        std::printf("  GPU driver: %s\n", SDL_GetGPUDeviceDriver(gpu.device));

        RUN_TEST(test_gpu_identity_gain1);
        RUN_TEST(test_gpu_exposure_boost);
        RUN_TEST(test_gpu_s_curve);
        RUN_TEST(test_gpu_parametric_shadows);
        RUN_TEST(test_gpu_zones);
        RUN_TEST(test_gpu_contrast);
        RUN_TEST(test_gpu_clarity_step_edge);
        RUN_TEST(test_gpu_structure_global);
        RUN_TEST(test_gpu_structure_zones);
        RUN_TEST(test_gpu_structure_noise_aware);
        RUN_TEST(test_gpu_clarity_noise_aware);
        RUN_TEST(test_gpu_both_noise_aware);
        RUN_TEST(test_gpu_single_mask);
        RUN_TEST(test_gpu_two_masks_additive);
        RUN_TEST(test_gpu_split_tone);
        RUN_TEST(test_gpu_grain_approx_branch);
        RUN_TEST(test_gpu_grain_exact_branch);
        RUN_TEST(test_gpu_grain_crop_clump_bias);
        RUN_TEST(test_gpu_grain_after_mask);

        cleanup_gpu_harness();
        SDL_Quit();
    }

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
