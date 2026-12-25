// GPU-accelerated wavelet denoise using edge-aware à-trous + BayesShrink.
//
// Architecture: headless GPU singleton (same pattern as BM3D GPU).
// Shared engine for both chroma (YCbCr) and mono wavelet denoise.
// CPU handles colour-space conversion and sigma estimation (MAD).
// GPU handles the expensive edge-aware wavelet decomposition + thresholding.
//
// Falls back to CPU implementations if GPU init fails.

#include "denoise_wavelet_gpu.h"
#include "wavelet_utils.h"

#if HAS_PREVIEW

#include "preview_shaders.h"
#include "raw_mono/denoise.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

// ── Constants ────────────────────────────────────────────────────────────

static constexpr int MAX_SCALES = 7;

// ── Lazy GPU singleton ───────────────────────────────────────────────────

struct ChromaDnGpuState {
    SDL_GPUDevice* device = nullptr;
    SDL_GPUComputePipeline* eaw_pipeline = nullptr;
    SDL_GPUComputePipeline* detail_pipeline = nullptr;
    SDL_GPUComputePipeline* reduce_sq_pipeline = nullptr;
    SDL_GPUComputePipeline* threshold_accum_pipeline = nullptr;
    SDL_GPUComputePipeline* clear_pipeline = nullptr;
    SDL_GPUComputePipeline* tex_to_buf_pipeline = nullptr;
    SDL_GPUSampler* sampler = nullptr;
    bool init_attempted = false;
    bool init_ok = false;

    // Per-image GPU resources (lazily allocated at image dimensions)
    SDL_GPUTexture* tex_a = nullptr;      // ping
    SDL_GPUTexture* tex_b = nullptr;      // pong
    SDL_GPUTexture* tex_detail = nullptr;
    SDL_GPUTexture* tex_result = nullptr;
    SDL_GPUBuffer* buf_partial = nullptr;
    SDL_GPUBuffer* buf_download = nullptr;        // linear staging for texture readback
    SDL_GPUTransferBuffer* tbuf_upload = nullptr;  // persistent upload transfer buffer
    SDL_GPUTransferBuffer* tbuf_download = nullptr; // persistent download transfer buffer
    int tex_w = 0, tex_h = 0;
    int num_wg_x = 0, num_wg_y = 0, num_wg = 0;
};

static ChromaDnGpuState& gpu_state()
{
    static ChromaDnGpuState s;
    return s;
}

// ── GPU init ─────────────────────────────────────────────────────────────

static SDL_GPUComputePipeline* create_pipeline(
    SDL_GPUDevice* device,
    const uint8_t* spv, size_t spv_len,
    const char* msl, size_t msl_len,
    int num_samplers, int num_rw_textures,
    int num_ro_buffers, int num_rw_buffers,
    int num_uniforms)
{
    SDL_GPUShaderFormat fmts = SDL_GetGPUShaderFormats(device);
    bool use_msl = !(fmts & SDL_GPU_SHADERFORMAT_SPIRV)
                && (fmts & SDL_GPU_SHADERFORMAT_MSL);

    SDL_GPUComputePipelineCreateInfo info = {};
    if (use_msl) {
        info.code = reinterpret_cast<const uint8_t*>(msl);
        info.code_size = msl_len;
        info.entrypoint = "main0";
        info.format = SDL_GPU_SHADERFORMAT_MSL;
    } else {
        info.code = spv;
        info.code_size = spv_len;
        info.entrypoint = "main";
        info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    }
    info.num_samplers = num_samplers;
    info.num_readwrite_storage_textures = num_rw_textures;
    info.num_readonly_storage_buffers = num_ro_buffers;
    info.num_readwrite_storage_buffers = num_rw_buffers;
    info.num_uniform_buffers = num_uniforms;
    info.threadcount_x = 16;
    info.threadcount_y = 16;
    info.threadcount_z = 1;

    SDL_GPUComputePipeline* p = SDL_CreateGPUComputePipeline(device, &info);
    if (!p)
        std::fprintf(stderr, "ChromaDN GPU: pipeline creation failed: %s\n",
                     SDL_GetError());
    return p;
}

static bool ensure_gpu_device()
{
    auto& s = gpu_state();
    if (s.init_attempted) return s.init_ok;
    s.init_attempted = true;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "ChromaDN GPU: SDL_Init(VIDEO) failed: %s\n",
                     SDL_GetError());
        return false;
    }

    s.device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV | SDL_GPU_SHADERFORMAT_MSL,
        false, nullptr);
    if (!s.device) {
        std::fprintf(stderr, "ChromaDN GPU: device creation failed: %s\n",
                     SDL_GetError());
        return false;
    }

    s.init_ok = true;
    return true;
}

static bool ensure_pipelines()
{
    auto& s = gpu_state();
    if (s.eaw_pipeline && s.detail_pipeline && s.reduce_sq_pipeline
        && s.threshold_accum_pipeline && s.clear_pipeline
        && s.tex_to_buf_pipeline && s.sampler)
        return true;

    // EAW: 1 sampler, 1 RW texture, 0 RO buf, 0 RW buf, 1 uniform
    if (!s.eaw_pipeline) {

        s.eaw_pipeline = create_pipeline(s.device,
            atrous_b3_eaw_comp_spv, atrous_b3_eaw_comp_spv_len,
            atrous_b3_eaw_comp_msl, sizeof(atrous_b3_eaw_comp_msl),
            1, 1, 0, 0, 1);
        if (!s.eaw_pipeline) return false;
    }

    // Detail (subtract): 2 samplers, 1 RW texture, 0 RO buf, 0 RW buf, 1 uniform
    if (!s.detail_pipeline) {

        s.detail_pipeline = create_pipeline(s.device,
            chroma_dn_detail_reduce_comp_spv, chroma_dn_detail_reduce_comp_spv_len,
            chroma_dn_detail_reduce_comp_msl, sizeof(chroma_dn_detail_reduce_comp_msl),
            2, 1, 0, 0, 1);
        if (!s.detail_pipeline) return false;
    }

    // Reduce sum-of-squares: 1 sampler, 0 RW texture, 0 RO buf, 1 RW buf, 1 uniform
    if (!s.reduce_sq_pipeline) {

        s.reduce_sq_pipeline = create_pipeline(s.device,
            chroma_dn_reduce_sq_comp_spv, chroma_dn_reduce_sq_comp_spv_len,
            chroma_dn_reduce_sq_comp_msl, sizeof(chroma_dn_reduce_sq_comp_msl),
            1, 0, 0, 1, 1);
        if (!s.reduce_sq_pipeline) return false;
    }

    // Threshold+accum: 2 samplers, 1 RW texture, 0 RO buf, 0 RW buf, 1 uniform
    if (!s.threshold_accum_pipeline) {

        s.threshold_accum_pipeline = create_pipeline(s.device,
            chroma_dn_threshold_accum_comp_spv, chroma_dn_threshold_accum_comp_spv_len,
            chroma_dn_threshold_accum_comp_msl, sizeof(chroma_dn_threshold_accum_comp_msl),
            2, 1, 0, 0, 1);
        if (!s.threshold_accum_pipeline) return false;
    }

    // Clear: 0 samplers, 1 RW texture, 0 RO buf, 0 RW buf, 1 uniform
    if (!s.clear_pipeline) {

        s.clear_pipeline = create_pipeline(s.device,
            chroma_dn_clear_comp_spv, chroma_dn_clear_comp_spv_len,
            chroma_dn_clear_comp_msl, sizeof(chroma_dn_clear_comp_msl),
            0, 1, 0, 0, 1);
        if (!s.clear_pipeline) return false;
    }

    // Tex-to-buf: 1 sampler, 0 RW texture, 0 RO buf, 1 RW buf, 1 uniform
    if (!s.tex_to_buf_pipeline) {
        s.tex_to_buf_pipeline = create_pipeline(s.device,
            chroma_dn_tex_to_buf_comp_spv, chroma_dn_tex_to_buf_comp_spv_len,
            chroma_dn_tex_to_buf_comp_msl, sizeof(chroma_dn_tex_to_buf_comp_msl),
            1, 0, 0, 1, 1);
        if (!s.tex_to_buf_pipeline) return false;
    }

    // Sampler (clamp-to-edge, nearest — we compute exact pixel coords)
    if (!s.sampler) {
        SDL_GPUSamplerCreateInfo si = {};
        si.min_filter = SDL_GPU_FILTER_NEAREST;
        si.mag_filter = SDL_GPU_FILTER_NEAREST;
        si.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
        si.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
        s.sampler = SDL_CreateGPUSampler(s.device, &si);
        if (!s.sampler) return false;
    }

    return true;
}

// ── Texture / buffer management ──────────────────────────────────────────

static SDL_GPUTexture* create_r32f_texture(SDL_GPUDevice* device, int w, int h)
{
    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    info.usage = SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE
               | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ
               | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    info.width = w;
    info.height = h;
    info.layer_count_or_depth = 1;
    info.num_levels = 1;
    return SDL_CreateGPUTexture(device, &info);
}

static void ensure_textures(ChromaDnGpuState& s, int w, int h)
{
    if (s.tex_w == w && s.tex_h == h && s.tex_a) return;

    // Release old
    if (s.tex_a) SDL_ReleaseGPUTexture(s.device, s.tex_a);
    if (s.tex_b) SDL_ReleaseGPUTexture(s.device, s.tex_b);
    if (s.tex_detail) SDL_ReleaseGPUTexture(s.device, s.tex_detail);
    if (s.tex_result) SDL_ReleaseGPUTexture(s.device, s.tex_result);
    if (s.buf_partial) SDL_ReleaseGPUBuffer(s.device, s.buf_partial);
    if (s.buf_download) SDL_ReleaseGPUBuffer(s.device, s.buf_download);
    if (s.tbuf_upload) SDL_ReleaseGPUTransferBuffer(s.device, s.tbuf_upload);
    if (s.tbuf_download) SDL_ReleaseGPUTransferBuffer(s.device, s.tbuf_download);

    s.tex_w = w;
    s.tex_h = h;
    s.num_wg_x = (w + 15) / 16;
    s.num_wg_y = (h + 15) / 16;
    s.num_wg = s.num_wg_x * s.num_wg_y;

    size_t channel_bytes = static_cast<size_t>(w) * h * sizeof(float);

    s.tex_a = create_r32f_texture(s.device, w, h);
    s.tex_b = create_r32f_texture(s.device, w, h);
    s.tex_detail = create_r32f_texture(s.device, w, h);
    s.tex_result = create_r32f_texture(s.device, w, h);

    // Partial sums buffer for variance reduction
    SDL_GPUBufferCreateInfo bci = {};
    bci.usage = SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE;
    bci.size = static_cast<Uint32>(s.num_wg * sizeof(float));
    s.buf_partial = SDL_CreateGPUBuffer(s.device, &bci);

    // Linear GPU buffer for texture readback (avoids slow tiled→linear conversion)
    SDL_GPUBufferCreateInfo dci = {};
    dci.usage = SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE;
    dci.size = static_cast<Uint32>(channel_bytes);
    s.buf_download = SDL_CreateGPUBuffer(s.device, &dci);

    // Persistent transfer buffers (avoid per-call create/destroy)
    SDL_GPUTransferBufferCreateInfo tbci_up = {};
    tbci_up.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbci_up.size = static_cast<Uint32>(channel_bytes);
    s.tbuf_upload = SDL_CreateGPUTransferBuffer(s.device, &tbci_up);

    SDL_GPUTransferBufferCreateInfo tbci_dn = {};
    tbci_dn.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    tbci_dn.size = static_cast<Uint32>(channel_bytes);
    s.tbuf_download = SDL_CreateGPUTransferBuffer(s.device, &tbci_dn);
}

// ── Upload / download helpers ────────────────────────────────────────────

static bool upload_channel(ChromaDnGpuState& s, const float* data)
{
    size_t bytes = static_cast<size_t>(s.tex_w) * s.tex_h * sizeof(float);

    void* mapped = SDL_MapGPUTransferBuffer(s.device, s.tbuf_upload, false);
    if (!mapped) return false;
    std::memcpy(mapped, data, bytes);
    SDL_UnmapGPUTransferBuffer(s.device, s.tbuf_upload);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(s.device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUTextureTransferInfo tsrc = {};
    tsrc.transfer_buffer = s.tbuf_upload;
    tsrc.pixels_per_row = s.tex_w;
    tsrc.rows_per_layer = s.tex_h;

    SDL_GPUTextureRegion tdst = {};
    tdst.texture = s.tex_a;
    tdst.w = s.tex_w;
    tdst.h = s.tex_h;
    tdst.d = 1;

    SDL_UploadToGPUTexture(cp, &tsrc, &tdst, true);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);
    return true;
}

static bool download_channel(ChromaDnGpuState& s, float* data,
                             const Progress& progress)
{
    size_t bytes = static_cast<size_t>(s.tex_w) * s.tex_h * sizeof(float);

    // Single command buffer: compute (tex→buf) + copy (buf→transfer buf).
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(s.device);

    // Compute pass: texture → linear GPU buffer
    {
        SDL_GPUStorageBufferReadWriteBinding rw_buf = {};
        rw_buf.buffer = s.buf_download;
        rw_buf.cycle = true;
        SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, &rw_buf, 1);
        SDL_BindGPUComputePipeline(cp, s.tex_to_buf_pipeline);

        SDL_GPUTextureSamplerBinding samp = {};
        samp.texture = s.tex_result;
        samp.sampler = s.sampler;
        SDL_BindGPUComputeSamplers(cp, 0, &samp, 1);

        struct { int width, height; } params = { s.tex_w, s.tex_h };
        SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));
        SDL_DispatchGPUCompute(cp, s.num_wg_x, s.num_wg_y, 1);
        SDL_EndGPUComputePass(cp);
    }

    // Copy pass: GPU buffer → transfer buffer
    {
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
        SDL_GPUBufferRegion src_region = {};
        src_region.buffer = s.buf_download;
        src_region.size = static_cast<Uint32>(bytes);
        SDL_GPUTransferBufferLocation dst_loc = {};
        dst_loc.transfer_buffer = s.tbuf_download;
        SDL_DownloadFromGPUBuffer(cp, &src_region, &dst_loc);
        SDL_EndGPUCopyPass(cp);
    }

    SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
    if (!fence) return false;
    SDL_WaitForGPUFences(s.device, true, &fence, 1);
    SDL_ReleaseGPUFence(s.device, fence);

    void* mapped = SDL_MapGPUTransferBuffer(s.device, s.tbuf_download, false);
    if (!mapped) return false;
    // Reading this memory is slow: about as long as the denoise itself, on an
    // Intel laptop GPU.  So copy in slices, and report them.
    constexpr size_t kSlices = 32;
    for (size_t i = 0; i < kSlices && !progress.cancelled(); ++i) {
        const size_t from = bytes * i / kSlices, to = bytes * (i + 1) / kSlices;
        std::memcpy(reinterpret_cast<char*>(data) + from,
                    static_cast<const char*>(mapped) + from, to - from);
        progress.set(static_cast<float>(i + 1) / kSlices);
    }
    SDL_UnmapGPUTransferBuffer(s.device, s.tbuf_download);
    progress.check();
    return true;
}

static bool download_partial_sums(ChromaDnGpuState& s, float* data)
{
    size_t bytes = static_cast<size_t>(s.num_wg) * sizeof(float);

    SDL_GPUTransferBufferCreateInfo tbci = {};
    tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    tbci.size = static_cast<Uint32>(bytes);
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(s.device, &tbci);
    if (!tbuf) return false;

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(s.device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUBufferRegion src_region = {};
    src_region.buffer = s.buf_partial;
    src_region.size = static_cast<Uint32>(bytes);

    SDL_GPUTransferBufferLocation dst_loc = {};
    dst_loc.transfer_buffer = tbuf;

    SDL_DownloadFromGPUBuffer(cp, &src_region, &dst_loc);
    SDL_EndGPUCopyPass(cp);

    SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
    if (!fence) {
        SDL_ReleaseGPUTransferBuffer(s.device, tbuf);
        return false;
    }
    SDL_WaitForGPUFences(s.device, true, &fence, 1);
    SDL_ReleaseGPUFence(s.device, fence);

    void* mapped = SDL_MapGPUTransferBuffer(s.device, tbuf, false);
    std::memcpy(data, mapped, bytes);
    SDL_UnmapGPUTransferBuffer(s.device, tbuf);

    SDL_ReleaseGPUTransferBuffer(s.device, tbuf);
    return true;
}

// ── GPU wavelet denoise for one channel ──────────────────────────────────

// Denoise a single channel on GPU using wavelet BayesShrink.
// Input is in s.tex_a, output written to s.tex_result.
// sigma: raw noise estimate (NOT scaled by strength).
// strength: controls BayesShrink threshold aggressiveness (0 = no-op, 1 = full).
// edge_aware: bilateral range weights in the blur; false = plain B3 blur.
// profile: if it has noise_coeffs, the threshold follows the noise model at
// each pixel's level, as in denoise_wavelet(); nullptr = one threshold.
static bool denoise_channel_gpu(ChromaDnGpuState& s, float sigma,
                                float strength, float white_level,
                                bool edge_aware, LayerNoise layer_noise,
                                const WaveletDenoiseParams* profile = nullptr,
                                const Progress& progress = {})
{
    const int w = s.tex_w;
    const int h = s.tex_h;
    const size_t n = static_cast<size_t>(w) * h;

    if (sigma <= 0.0f || strength <= 0.0f) return false;

    // Determine number of scales (same logic as CPU)
    int num_scales = 0;
    {
        int min_dim = std::min(w, h);
        while ((1 << (num_scales + 1)) < min_dim / 4 && num_scales < MAX_SCALES)
            num_scales++;
        num_scales = std::max(num_scales, 3);
    }

    // Clear result texture
    {
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(s.device);
        SDL_GPUStorageTextureReadWriteBinding rw = {};
        rw.texture = s.tex_result;
        rw.cycle = true;
        SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw, 1, nullptr, 0);
        SDL_BindGPUComputePipeline(cp, s.clear_pipeline);
        struct { int width, height; } clear_params = {w, h};
        SDL_PushGPUComputeUniformData(cmd, 0, &clear_params, sizeof(clear_params));
        SDL_DispatchGPUCompute(cp, s.num_wg_x, s.num_wg_y, 1);
        SDL_EndGPUComputePass(cp);
        SDL_SubmitGPUCommandBuffer(cmd);
    }

    // Partial sums buffer for variance readback
    std::vector<float> partial(s.num_wg);

    // Ping-pong: tex_a = current, tex_b = smooth
    SDL_GPUTexture* current_tex = s.tex_a;
    SDL_GPUTexture* smooth_tex = s.tex_b;

    const bool has_profile = profile && profile->noise_coeffs
                          && profile->raw_white_level > 0.0f;

    for (int scale = 0; scale < num_scales; scale++) {
        int spacing = 1 << scale;
        float range_sigma = sigma * detail::wavelet_range_noise(
            layer_noise, scale, has_profile);
        // 0 makes every range weight 1: the plain B3 blur, atrous_blur().
        float inv_rs2 = edge_aware ? 1.0f / (range_sigma * range_sigma) : 0.0f;

        bool is_last = (scale == num_scales - 1);

        // Submit EAW blur + detail/reduce in one command buffer
        {
            SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(s.device);

            // Pass 1: EAW blur (current → smooth)
            {
                SDL_GPUStorageTextureReadWriteBinding rw = {};
                rw.texture = smooth_tex;
                rw.cycle = true;
                SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw, 1, nullptr, 0);
                SDL_BindGPUComputePipeline(cp, s.eaw_pipeline);

                SDL_GPUTextureSamplerBinding samp = {};
                samp.texture = current_tex;
                samp.sampler = s.sampler;
                SDL_BindGPUComputeSamplers(cp, 0, &samp, 1);

                struct { int spacing, width, height; float inv_rs2; } eaw_params = {
                    spacing, w, h, inv_rs2
                };
                SDL_PushGPUComputeUniformData(cmd, 0, &eaw_params, sizeof(eaw_params));
                SDL_DispatchGPUCompute(cp, s.num_wg_x, s.num_wg_y, 1);
                SDL_EndGPUComputePass(cp);
            }

            // Pass 2: Detail subtract (current, smooth → detail)
            {
                SDL_GPUStorageTextureReadWriteBinding rw = {};
                rw.texture = s.tex_detail;
                rw.cycle = true;
                SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw, 1, nullptr, 0);
                SDL_BindGPUComputePipeline(cp, s.detail_pipeline);

                SDL_GPUTextureSamplerBinding samps[2] = {};
                samps[0].texture = current_tex;
                samps[0].sampler = s.sampler;
                samps[1].texture = smooth_tex;
                samps[1].sampler = s.sampler;
                SDL_BindGPUComputeSamplers(cp, 0, samps, 2);

                struct { int width, height; } d_params = { w, h };
                SDL_PushGPUComputeUniformData(cmd, 0, &d_params, sizeof(d_params));
                SDL_DispatchGPUCompute(cp, s.num_wg_x, s.num_wg_y, 1);
                SDL_EndGPUComputePass(cp);
            }

            // Pass 3: Reduce sum-of-squares (detail → partial_sums buffer)
            {
                SDL_GPUStorageBufferReadWriteBinding rw_buf = {};
                rw_buf.buffer = s.buf_partial;
                rw_buf.cycle = true;
                SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, &rw_buf, 1);
                SDL_BindGPUComputePipeline(cp, s.reduce_sq_pipeline);

                SDL_GPUTextureSamplerBinding samp = {};
                samp.texture = s.tex_detail;
                samp.sampler = s.sampler;
                SDL_BindGPUComputeSamplers(cp, 0, &samp, 1);

                struct { int width, height, num_wg_x; } r_params = {
                    w, h, s.num_wg_x
                };
                SDL_PushGPUComputeUniformData(cmd, 0, &r_params, sizeof(r_params));
                SDL_DispatchGPUCompute(cp, s.num_wg_x, s.num_wg_y, 1);
                SDL_EndGPUComputePass(cp);
            }

            // Fence — need to read partial sums on CPU
            SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
            SDL_WaitForGPUFences(s.device, true, &fence, 1);
            SDL_ReleaseGPUFence(s.device, fence);
        }

        // Download partial sums, compute variance + threshold on CPU
        download_partial_sums(s, partial.data());

        double sum_sq = 0;
        for (int i = 0; i < s.num_wg; i++)
            sum_sq += static_cast<double>(partial[i]);
        float sigma_y_sq = static_cast<float>(sum_sq / static_cast<double>(n));

        // BayesShrink threshold (global; the shader computes its own per
        // pixel when there is a noise profile).
        // strength modulates sigma_n so that both the variance subtraction
        // and the threshold respond to the user's denoising intensity.
        const float layer = detail::wavelet_layer_noise(layer_noise, scale, has_profile);
        float sigma_n = sigma * layer * strength;
        float sigma_n_sq = sigma_n * sigma_n;
        float sigma_x_sq = std::max(sigma_y_sq - sigma_n_sq, 0.0f);
        float threshold = 0.0f;
        if (sigma_x_sq > 0.0f) {
            threshold = sigma_n_sq / std::sqrt(sigma_x_sq);
        }
        if (sigma_x_sq <= 0.0f)
            threshold = 1e30f;

        // Dispatch threshold + accumulate
        {
            SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(s.device);
            SDL_GPUStorageTextureReadWriteBinding rw = {};
            rw.texture = s.tex_result;
            rw.cycle = false;  // preserve accumulated data
            SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw, 1, nullptr, 0);
            SDL_BindGPUComputePipeline(cp, s.threshold_accum_pipeline);

            SDL_GPUTextureSamplerBinding samps[2] = {};
            samps[0].texture = s.tex_detail;
            samps[0].sampler = s.sampler;
            samps[1].texture = smooth_tex;  // lowpass (used when is_last)
            samps[1].sampler = s.sampler;
            SDL_BindGPUComputeSamplers(cp, 0, samps, 2);

            // std140: the two vec4s start at offset 32.
            struct {
                int width, height, mode;
                float threshold, white_level;
                int use_profile;
                float sigma_y_sq, raw_white_level;
                float noise_a[4], noise_b[4];
            } ta_params = {
                w, h, is_last ? 1 : 0, threshold, white_level,
                0, sigma_y_sq, 1.0f, {}, {}
            };
            static_assert(sizeof(ta_params) == 64, "matches the shader's block");
            if (has_profile) {
                ta_params.use_profile = 1;
                ta_params.raw_white_level = profile->raw_white_level;
                // CFA channels R, G, B, G2, a quarter of the variance each
                const int ch_map[4] = {0, 1, 2, 1};
                const float scale_n = profile->raw_white_level * layer * strength;
                for (int c = 0; c < 4; ++c) {
                    const float g = profile->eff_gain[c] * scale_n;
                    const auto& nc = *profile->noise_coeffs;
                    ta_params.noise_a[c] = static_cast<float>(0.25 * nc.a[ch_map[c]] * g * g);
                    ta_params.noise_b[c] = static_cast<float>(0.25 * nc.b[ch_map[c]] * g * g);
                }
            }
            SDL_PushGPUComputeUniformData(cmd, 0, &ta_params, sizeof(ta_params));
            SDL_DispatchGPUCompute(cp, s.num_wg_x, s.num_wg_y, 1);
            SDL_EndGPUComputePass(cp);
            SDL_SubmitGPUCommandBuffer(cmd);
        }

        // Ping-pong: smooth becomes current for next scale
        std::swap(current_tex, smooth_tex);
        progress.update(static_cast<float>(scale + 1) / num_scales);
    }

    return true;
}

// ── Public API ───────────────────────────────────────────────────────────

bool wavelet_gpu_available()
{
    return ensure_gpu_device() && ensure_pipelines();
}

void chroma_denoise_rgb_gpu(DemosaicRgbImage& rgb, float strength,
                            const Progress& progress)
{
    if (strength <= 0.0f) return;

    // Try GPU init — fall back to CPU on failure
    if (!ensure_gpu_device() || !ensure_pipelines()) {
        chroma_denoise_rgb(rgb, strength, progress);
        return;
    }

    auto& s = gpu_state();
    const int w = rgb.width;
    const int h = rgb.height;
    const size_t n = static_cast<size_t>(w) * h;
    const float wl = rgb.white_level;
    const float offset = wl / 2.0f;

    // Rec.709 luminance weights
    constexpr float kr = 0.2126f, kg = 0.7152f, kb = 0.0722f;

    // ── Step 1: RGB → Y/Cb/Cr on CPU ────────────────────────────────────
    MonoImage y_img, cb, cr;
    y_img.width = cb.width = cr.width = w;
    y_img.height = cb.height = cr.height = h;
    y_img.white_level = cb.white_level = cr.white_level = wl;
    y_img.data.resize(n);
    cb.data.resize(n);
    cr.data.resize(n);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float r = rgb.data[i * 3 + 0];
        float g = rgb.data[i * 3 + 1];
        float b = rgb.data[i * 3 + 2];
        float y = kr * r + kg * g + kb * b;
        y_img.data[i] = y;
        cb.data[i] = std::clamp((b - y) + offset, 0.0f, wl);
        cr.data[i] = std::clamp((r - y) + offset, 0.0f, wl);
    }

    // ── Step 2: Estimate sigma for each channel on CPU ──────────────────
    auto t0 = std::chrono::steady_clock::now();
    float sigma_y  = estimate_sigma_mad(y_img);
    float sigma_cb = estimate_sigma_mad(cb);
    float sigma_cr = estimate_sigma_mad(cr);
    auto t1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "  [ChromaDN] sigma est: %lld ms\n",
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count()));

    // ── Step 3-4: GPU wavelet denoise per channel ───────────────────────
    ensure_textures(s, w, h);

    MonoImage* channels[3] = {&y_img, &cb, &cr};
    float sigmas[3] = {sigma_y, sigma_cb, sigma_cr};

    for (int ch = 0; ch < 3; ch++) {
        auto tc0 = std::chrono::steady_clock::now();
        // The shares of the time are measured; only the progress uses them.
        const float from = 0.1f + 0.3f * ch;
        progress.update(from);

        // Upload channel to tex_a
        if (!upload_channel(s, channels[ch]->data.data())) {
            chroma_denoise_rgb(rgb, strength, progress);
            return;
        }
        auto tc1 = std::chrono::steady_clock::now();

        // Denoise on GPU (raw sigma + strength)
        if (!denoise_channel_gpu(s, sigmas[ch], strength, wl, /*edge_aware=*/true,
                                 LayerNoise::slow_decay, nullptr,
                                 progress.part(from, from + 0.12f))) {
            chroma_denoise_rgb(rgb, strength, progress);
            return;
        }
        auto tc2 = std::chrono::steady_clock::now();

        // Download result
        if (!download_channel(s, channels[ch]->data.data(),
                              progress.part(from + 0.12f, from + 0.3f))) {
            chroma_denoise_rgb(rgb, strength, progress);
            return;
        }
        auto tc3 = std::chrono::steady_clock::now();

        std::fprintf(stderr, "  [ChromaDN] ch%d: upload=%lld gpu=%lld download=%lld ms\n",
            ch,
            static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tc1 - tc0).count()),
            static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tc2 - tc1).count()),
            static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tc3 - tc2).count()));
    }

    // ── Step 5: Y/Cb/Cr → RGB on CPU ───────────────────────────────────
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float y  = y_img.data[i];
        float cb_val = cb.data[i] - offset;
        float cr_val = cr.data[i] - offset;
        float r = cr_val + y;
        float b = cb_val + y;
        float g = (y - kr * r - kb * b) / kg;
        rgb.data[i * 3 + 0] = std::clamp(r, 0.0f, wl);
        rgb.data[i * 3 + 1] = std::clamp(g, 0.0f, wl);
        rgb.data[i * 3 + 2] = std::clamp(b, 0.0f, wl);
    }
}

MonoImage denoise_wavelet_gpu(const MonoImage& input, float sigma,
                              const WaveletDenoiseParams& params,
                              const Progress& progress)
{
    if (sigma <= 0.0f || params.strength <= 0.0f || input.data.empty())
        return {};

    if (!ensure_gpu_device() || !ensure_pipelines())
        return {};

    auto& s = gpu_state();
    const int w = input.width;
    const int h = input.height;

    ensure_textures(s, w, h);

    if (!upload_channel(s, input.data.data()))
        return {};

    if (!denoise_channel_gpu(s, sigma, params.strength, input.white_level,
                             params.edge_aware, params.layer_noise, &params,
                             progress.part(0.0f, 0.4f)))
        return {};

    MonoImage out;
    out.width = w;
    out.height = h;
    out.white_level = input.white_level;
    out.data.resize(static_cast<size_t>(w) * h);

    if (!download_channel(s, out.data.data(), progress.part(0.4f, 1.0f)))
        return {};

    return out;
}

} // namespace raw_mono

#else // !HAS_PREVIEW — no SDL3, always fall back to CPU

namespace raw_mono {

bool wavelet_gpu_available() { return false; }

void chroma_denoise_rgb_gpu(DemosaicRgbImage& rgb, float strength,
                            const Progress& progress)
{
    chroma_denoise_rgb(rgb, strength, progress);
}

MonoImage denoise_wavelet_gpu(const MonoImage&, float, const WaveletDenoiseParams&,
                              const Progress&)
{
    return {};
}

} // namespace raw_mono

#endif // HAS_PREVIEW
