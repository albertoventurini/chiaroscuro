#pragma once

#if HAS_PREVIEW

#include "preview_state.h"
#include <SDL3/SDL.h>

namespace raw_mono {

// UV uniform data matching the shader std140 layout.
// mat2 columns are each padded to vec4 (16 bytes) in std140.
struct UVParams {
    float uv_offset[2];  // offset 0
    float _pad0[2];       // offset 8  (align mat2 to 16)
    float col0[4];        // offset 16 (mat2 column 0: xy used, zw padding)
    float col1[4];        // offset 32 (mat2 column 1: xy used, zw padding)
};
static_assert(sizeof(UVParams) == 48, "UVParams must match std140 layout");

// Zone highlight uniform data matching the fragment shader's ZoneHighlight block.
struct ZoneHighlightParams {
    float zone_lo;
    float zone_hi;
    float enabled;
    float _pad;
    // Zones tool: tint finished tones from tint_lo to tint_hi (zones)
    float tint_lo;
    float tint_hi;
    float tint_enabled;  // >0.5 = on
    float tint_layer;    // only inside this alpha layer; < 0 = everywhere
};
static_assert(sizeof(ZoneHighlightParams) == 32, "ZoneHighlightParams must be 32 bytes");

// Display chain uniform data for GPU-side tone mapping.
struct DisplayChainParams {
    float gain;              // 2^(base_ev + user_ev) / white_level
    float bypass;            // >0.5 = skip GPU chain (CPU-processed texture)
    float viewport_w;        // for screen-space UV in multi-pass
    float viewport_h;
    float clarity_amount;    // 0.0 = off, positive = boost local contrast
    float structure_global;  // global structure amount
    float structure_enabled; // >0.5 = structure active
    float _pad;
    float structure_zones[4]; // per-zone structure amounts (shadows, darks, lights, highlights)
};
static_assert(sizeof(DisplayChainParams) == 48, "DisplayChainParams must be 48 bytes");

// Per-mask gain entry (std140: array elements aligned to vec4).
struct MaskGainEntry {
    float gain;
    float has_split_tone;  // >0.5 = use per-mask split tone zones
    float _pad[2];
};

// Mask chain uniform data for GPU-side mask blending.
struct MaskChainParams {
    int mask_count;
    int use_prev;      // >0: read base from prev_result instead of computing global chain
    int overlay_idx;   // -1 = no overlay, 0–3 = show this mask's alpha as red tint
    float any_mask_st; // >0.5 = at least one mask uses per-mask split tone → RGB blend
    MaskGainEntry gains[4];
};
static_assert(sizeof(MaskChainParams) == 80, "MaskChainParams must match std140");

// Toning uniform data for GPU-side colour tinting.
// [0-4] = global (global+4 per-zone), [5-9] = mask 0, [10-14] = mask 1, [15-19] = mask 2, [20-24] = mask 3
struct SplitToneUBO {
    float zones[25][4];  // [i] = { hue (0-1), saturation, pad, pad }
};
static_assert(sizeof(SplitToneUBO) == 400, "SplitToneUBO must be 400 bytes");

// GPU resource bundle for the preview window.
struct PreviewGPU {
    SDL_GPUDevice* device = nullptr;
    SDL_GPUGraphicsPipeline* pipeline = nullptr;
    SDL_GPUTexture* texture = nullptr;        // full-res
    SDL_GPUTexture* small_texture = nullptr;  // quarter-res
    SDL_GPUTransferBuffer* reup_tbuf = nullptr;
    SDL_GPUTransferBuffer* small_tbuf = nullptr;
    SDL_GPUBuffer* vertex_buffer = nullptr;
    SDL_GPUSampler* sampler = nullptr;
    SDL_GPUTexture* lut_texture = nullptr;       // 1024x5 R32F LUT atlas (row 0=global, 1-4=masks)
    SDL_GPUTransferBuffer* lut_tbuf = nullptr;
    SDL_GPUSampler* lut_sampler = nullptr;       // linear filtering, clamp-to-edge
    SDL_GPUTextureFormat swapchain_format = {};

    // Alpha array texture (viewport-res, 4 layers) for mask alpha maps
    SDL_GPUTexture* alpha_texture = nullptr;     // 2D_ARRAY, R32F, 4 layers
    SDL_GPUTransferBuffer* alpha_tbuf = nullptr; // sized for 1 layer at alpha_w × alpha_h
    SDL_GPUSampler* alpha_sampler = nullptr;     // linear filtering, clamp-to-edge
    int alpha_w = 0, alpha_h = 0;               // current alpha texture dimensions

    // Geometry warp compute pipeline
    SDL_GPUComputePipeline* geometry_warp_pipeline = nullptr;
    SDL_GPUTexture* warped_texture = nullptr;  // R32F, full-res (geometry-corrected scene)

    // Compute pipelines for GPU clarity
    SDL_GPUComputePipeline* tone_pipeline = nullptr;
    SDL_GPUComputePipeline* blur_pipeline = nullptr;
    SDL_GPUTexture* toned_texture = nullptr;     // R32F, full-res (pre-gamma toned)
    SDL_GPUTexture* blur_a = nullptr;            // R32F, full-res (ping-pong A for clarity)
    SDL_GPUTexture* blur_b = nullptr;            // R32F, full-res (ping-pong B for clarity)
    SDL_GPUComputePipeline* usm_base_pipeline = nullptr;
    SDL_GPUTexture* usm_smooth = nullptr;        // R32F, full-res (toned, lightly blurred)
    SDL_GPUTexture* usm_base = nullptr;          // R32F, full-res (what the USMs boost)
    bool usm_base_ready = false;                 // usm_base matches the current image
    SDL_GPUTexture* structure_blur_a = nullptr;  // R32F, full-res (ping-pong A for structure)
    SDL_GPUTexture* structure_blur_b = nullptr;  // R32F, full-res (ping-pong B for structure)

    // GPU wavelet compute pipelines + textures (CbDL)
    SDL_GPUComputePipeline* atrous_b3_pipeline = nullptr;
    SDL_GPUComputePipeline* wavelet_detail_accum_pipeline = nullptr;
    SDL_GPUTexture* wavelet_a = nullptr;    // R32F, full-res (smooth ping)
    SDL_GPUTexture* wavelet_b = nullptr;    // R32F, full-res (smooth pong)
    SDL_GPUTexture* wavelet_tmp = nullptr;  // R32F, full-res (separable blur intermediate)

    // GPU Fourier LLF compute pipelines
    SDL_GPUComputePipeline* pyramid_downsample_pipeline = nullptr;
    SDL_GPUComputePipeline* pyramid_upsample_pipeline = nullptr;
    SDL_GPUComputePipeline* lightness_pipeline = nullptr;
    SDL_GPUComputePipeline* fourier_sincos_pipeline = nullptr;
    SDL_GPUComputePipeline* fourier_init_laplacian_pipeline = nullptr;
    SDL_GPUComputePipeline* fourier_boost_pipeline = nullptr;
    SDL_GPUComputePipeline* fourier_accumulate_pipeline = nullptr;
    SDL_GPUComputePipeline* pyramid_reconstruct_pipeline = nullptr;

    // Ping-pong intermediate textures for multi-pass (>4 masks)
    SDL_GPUTexture* intermediate[2] = {};        // swapchain format, SAMPLER | COLOR_TARGET
    int intermediate_w = 0, intermediate_h = 0;  // current size (recreated on resize)


    // Coating unevenness noise map texture (CPU-generated, uploaded to GPU)
    SDL_GPUTexture* coating_texture = nullptr;      // R32F, full-res noise map
    SDL_GPUTransferBuffer* coating_tbuf = nullptr;  // upload buffer
    uint64_t coating_map_hash = 0;                  // cache key (seed+scale+dims)

    // Display chain compute pipeline + output texture
    SDL_GPUComputePipeline* display_chain_pipeline = nullptr;
    SDL_GPUTexture* final_texture = nullptr;  // R32F, full-res, gamma-encoded mono result

    // Histogram compute pipeline + storage buffer
    SDL_GPUComputePipeline* histogram_pipeline = nullptr;
    SDL_GPUBuffer* histogram_buffer = nullptr;                  // 200 × int32
    SDL_GPUTransferBuffer* histogram_download_tbuf = nullptr;   // 800 bytes for download

    int full_w = 0, full_h = 0;
    size_t tex_bytes = 0;
    size_t small_tex_bytes = 0;

    // Dynamic viewport texture dimensions (for interactive viewport-based preview)
    int viewport_tex_w = 0, viewport_tex_h = 0;
};

// Compute shader uniform structs (std140 layout).
struct ToneComputeParams { float gain; int width, height; float _pad; };
struct BlurComputeParams { int box_radius, direction, width, height; };
struct UsmBaseParams { int width, height; float noise_a, noise_b, noise_sigma; float _pad[3]; };
struct AtrousB3Params { int spacing, direction, width, height; };
struct WaveletAccumParams { int width, height; float gain_minus_one; float knee; };

// Geometry warp uniform (std140 layout).
// mat3 in std140 = 3 × vec4 (12 floats due to column padding).
struct GeometryWarpParams {
    float inv_homography[12];  // mat3: col0[4], col1[4], col2[4]
    int width, height;
    int use_lanczos;
    float _pad;
};

// Display chain compute uniform (std140 layout).
struct DisplayChainCompParams {
    float gain;
    int width, height;
    float clarity_amount;
    float structure_global;
    float structure_enabled;   // >0.5 = active
    int mask_count;
    float _pad0;
    float structure_zones[4];  // shadows, darks, lights, highlights
    float mask_gains[4][4];    // [i][0] = per-mask gain, rest padding (std140 vec4 array)
    // Grain params (particle model, computed per pixel in the shader;
    // values from make_grain_model, see raw_mono/grain.h)
    float grain_n;             // GrainModel::n_particles
    float grain_gamma;         // GrainModel::gamma
    float grain_cell_px;       // GrainModel::cell_px
    float grain_enabled;       // >0.5 = active
    // Coating params (applied post-gamma, before grain)
    float coating_amount;      // pre-scaled: amount * 0.08
    float coating_enabled;     // >0.5 = active
    float grain_clump_sigma;   // GrainModel::clump_sigma
    uint32_t grain_seed;       // GrainModel::seed
};

// Pyramid downsample compute uniform (std140 layout).
struct PyramidDownsampleParams { int src_w, src_h, dst_w, dst_h; };

// Pyramid upsample compute uniform (std140 layout).
struct PyramidUpsampleParams { int src_w, src_h, dst_w, dst_h; };

// Linear light to lightness uniform (std140 layout).
struct LightnessParams { int width, height; float _pad0, _pad1; };

// Fourier sin/cos compute uniform (std140 layout).
struct FourierSinCosParams { float omega; int width, height; float _pad; };

// Fourier init Laplacian uniform (std140 layout).
struct FourierInitLaplacianParams { int width, height; float _pad0, _pad1; };

// Fourier boost compute uniform (std140 layout).
struct FourierBoostParams {
    int width, height;
    float alpha_global;
    float _pad;
    float alpha_zones[4];    // vec4 in shader
};

// Fourier accumulate compute uniform (std140 layout).
struct FourierAccumulateParams { int width, height; float omega, c_k; };

// Pyramid reconstruct compute uniform (std140 layout).
struct PyramidReconstructParams { int width, height; float is_final, _pad; };

// Histogram compute uniform (std140 layout).
struct HistogramParams {
    int width, height;
    int total_pixels;
    int is_clear;  // >0 = clear mode, 0 = accumulate mode
};

// Compute UV transform uniforms from view state.
UVParams compute_uv(const ViewState& v);

// Create a GPU shader, selecting SPIR-V or MSL based on device support.
SDL_GPUShader* create_shader(SDL_GPUDevice* device, SDL_GPUShaderStage stage,
                             const uint8_t* spv, size_t spv_size,
                             const char* msl, size_t msl_size,
                             int num_samplers, int num_uniform_buffers);

// Initialise all GPU resources (device, pipeline, textures, buffers, sampler).
// Claims the window for the GPU device.  Returns false on failure.
bool init_gpu(PreviewGPU& gpu, SDL_Window* window, const MonoImage& scene);

// Phase 1: create device, shaders, pipeline, vertex buffer, samplers, LUT atlas,
// compute pipelines — everything that is independent of image dimensions.
bool init_gpu_device(PreviewGPU& gpu, SDL_Window* window);

// Phase 2: create image-dependent textures (full-res + initial alpha).
// Requires init_gpu_device() to have succeeded first.
bool init_gpu_textures(PreviewGPU& gpu, int width, int height);

// Release only image-dependent textures (full-res, clarity,
// structure, final, alpha, intermediates).  Device/pipeline/samplers survive.
void release_image_textures(PreviewGPU& gpu);

// Upload pixel data to the full-res or quarter-res texture.
void upload_texture(PreviewGPU& gpu, const float* data, bool small);

// Upload rows of the LUT atlas (1024×N R32F, N ≤ 5).
void upload_lut_atlas(PreviewGPU& gpu, const float* data, int rows);

// Upload one alpha layer (full-res R32F) to the alpha array texture.
void upload_alpha_layer(PreviewGPU& gpu, const float* alpha, int layer);

// Ensure alpha array texture matches the given dimensions (viewport-res).
void ensure_alpha_texture(PreviewGPU& gpu, int w, int h);

// Ensure the viewport texture (small_texture/small_tbuf) matches the given
// dimensions. Recreates if needed. Used for interactive viewport-based preview.
void ensure_viewport_texture(PreviewGPU& gpu, int w, int h);

// Compute UV transform for a viewport region (subset of the full image).
// The crop rect is in display-space pixel coordinates.
UVParams compute_uv_for_viewport(const ViewState& v,
                                  float vr_disp_x0, float vr_disp_y0,
                                  float vr_disp_w, float vr_disp_h);

// Ensure clarity compute textures are allocated (lazy — only on first use).
void ensure_clarity_textures(PreviewGPU& gpu);

// Ensure structure compute textures are allocated (lazy — only on first use).
void ensure_structure_textures(PreviewGPU& gpu);

// Ensure geometry warp texture is allocated (lazy — only on first use).
void ensure_warped_texture(PreviewGPU& gpu);

// Dispatch geometry warp compute pass (scene_tex -> warped_texture).
// use_lanczos: true = Lanczos-3 (quality), false = bilinear (fast preview during drag).
void dispatch_geometry_warp(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                            const float inv_homography[3][3],
                            bool use_lanczos);

// Dispatch tone mapping compute pass only (scene + LUT -> toned_texture).
void dispatch_tone_pass(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd, float gain);

// Dispatch blur passes only (using existing toned_texture as source).
// Writes result to dst_b via dst_a/dst_b ping-pong.
void dispatch_blur_passes(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                          float sigma, SDL_GPUTexture* src_tex,
                          SDL_GPUTexture* dst_a, SDL_GPUTexture* dst_b);

// Ensure wavelet CbDL textures are allocated (lazy — only on first use).
void ensure_wavelet_textures(PreviewGPU& gpu);

// Compute usm_base from the scene and toned_texture (see usm_base.comp).
// Uses blur_a as scratch, so run it before the clarity blur.
void dispatch_usm_base(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                       const DetailNoise& noise);

// Dispatch GPU wavelet CbDL: modifies toned_texture in place.
// 5-level à-trous decomposition with per-level detail accumulation.
// cbdl_gains[5] = per-level slider values.
void dispatch_wavelet(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                      const float cbdl_gains[5]);

// Ensure coating noise map texture + transfer buffer are allocated (lazy).
void ensure_coating_texture(PreviewGPU& gpu);

// Upload a coating noise map (w×h floats) to the coating texture.
void upload_coating_map(PreviewGPU& gpu, const float* data);

// Ensure the final display chain output texture is allocated (lazy).
void ensure_final_texture(PreviewGPU& gpu);

// Dispatch display chain compute (structure USM + clarity USM + gamma + mask blending).
void dispatch_display_chain(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                            const DisplayChainCompParams& params);

// Dispatch histogram compute (clear + accumulate passes) on source_tex.
void dispatch_histogram(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                        SDL_GPUTexture* source_tex, int w, int h);

// Dispatch full GPU Fourier LLF: reads from src_tex, writes result to dst_tex.
// Both must be R32F at full_w × full_h and hold linear light, 1 = white; the
// filter itself works on lightness, as on the CPU (display_effects.cpp).
// Allocates its own pyramid textures.
// alpha_a/alpha_b are the two zoned alphas (fine details / local contrast).
// c_k and omega_k are pre-computed Fourier coefficients (K elements each).
struct ZonedAlpha;  // forward from local_laplacian.h
void dispatch_fourier_llf(PreviewGPU& gpu,
                          SDL_GPUTexture* src_tex, SDL_GPUTexture* dst_tex,
                          int w, int h,
                          const ZonedAlpha& alpha_a, int a_begin, int a_end,
                          const ZonedAlpha& alpha_b, int b_begin, int b_end,
                          const float* c_k, const float* omega_k, int K);

// Download histogram results from GPU to CPU. Returns false on failure.
bool download_histogram(PreviewGPU& gpu, int* bins_out);

// Release all GPU resources and destroy the device.
void cleanup_gpu(PreviewGPU& gpu, SDL_Window* window);

} // namespace raw_mono

#endif // HAS_PREVIEW
