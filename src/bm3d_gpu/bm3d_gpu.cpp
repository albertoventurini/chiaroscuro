#include "bm3d_gpu/bm3d_gpu.h"

#if HAS_PREVIEW

#include "bm3d_gpu_shaders.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

// ── Constants ────────────────────────────────────────────────────────────

static constexpr int SWIN_RADIUS = 16;
static constexpr float SCALE_FACTOR = 262144.0f;  // 2^18
static constexpr float INV_SCALE = 1.0f / SCALE_FACTOR;

// ── Lazy GPU singleton ───────────────────────────────────────────────────

struct BM3DGpuState {
    SDL_GPUDevice* device = nullptr;
    SDL_GPUComputePipeline* clear_pipeline = nullptr;
    SDL_GPUComputePipeline* normalize_pipeline = nullptr;
    SDL_GPUComputePipeline* block_match_pipeline = nullptr;
    SDL_GPUComputePipeline* filter_s1_pipeline = nullptr;
    SDL_GPUComputePipeline* filter_s2_pipeline = nullptr;
    bool init_attempted = false;
    bool init_ok = false;
};

static BM3DGpuState& gpu_state()
{
    static BM3DGpuState s;
    return s;
}

// No explicit cleanup needed -- the OS reclaims all GPU resources on process
// exit. An atexit handler would race with SDL_Quit (called by the preview
// window on close), causing use-after-free on the GPU device.

static bool ensure_gpu_device()
{
    auto& s = gpu_state();
    if (s.init_attempted) return s.init_ok;
    s.init_attempted = true;

    // SDL3 GPU requires the video subsystem even for headless compute.
    // SDL_Init is idempotent, so safe if preview already initialised it.
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "BM3D GPU: SDL_Init(VIDEO) failed: %s\n", SDL_GetError());
        return false;
    }

    s.device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV | SDL_GPU_SHADERFORMAT_MSL,
        false, nullptr);
    if (!s.device) {
        std::fprintf(stderr, "BM3D GPU: SDL_CreateGPUDevice failed: %s\n",
                     SDL_GetError());
        return false;
    }

    s.init_ok = true;
    return true;
}

// ── Pipeline creation ────────────────────────────────────────────────────

static SDL_GPUComputePipeline* create_compute_pipeline(
    SDL_GPUDevice* device,
    const uint8_t* spv, size_t spv_len,
    const char* msl, size_t msl_len,
    int num_readonly_storage_buffers,
    int num_readwrite_storage_buffers,
    int num_uniform_buffers,
    int tx, int ty, int tz)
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
    info.num_readonly_storage_buffers = num_readonly_storage_buffers;
    info.num_readwrite_storage_buffers = num_readwrite_storage_buffers;
    info.num_uniform_buffers = num_uniform_buffers;
    info.threadcount_x = tx;
    info.threadcount_y = ty;
    info.threadcount_z = tz;

    SDL_GPUComputePipeline* p = SDL_CreateGPUComputePipeline(device, &info);
    if (!p)
        std::fprintf(stderr, "BM3D GPU: pipeline creation failed: %s\n",
                     SDL_GetError());
    return p;
}

static bool ensure_pipelines()
{
    auto& s = gpu_state();
    if (s.clear_pipeline && s.normalize_pipeline && s.block_match_pipeline
        && s.filter_s1_pipeline && s.filter_s2_pipeline)
        return true;

    if (!s.clear_pipeline) {
        // clear: 0 readonly, 1 RW buffer, 1 uniform
        s.clear_pipeline = create_compute_pipeline(
            s.device,
            bm3d_clear_comp_spv, bm3d_clear_comp_spv_len,
            bm3d_clear_comp_msl, sizeof(bm3d_clear_comp_msl),
            0, 1, 1,
            256, 1, 1);
        if (!s.clear_pipeline) return false;
    }

    if (!s.normalize_pipeline) {
        // normalize: 3 readonly, 1 RW buffer, 1 uniform
        s.normalize_pipeline = create_compute_pipeline(
            s.device,
            bm3d_normalize_comp_spv, bm3d_normalize_comp_spv_len,
            bm3d_normalize_comp_msl, sizeof(bm3d_normalize_comp_msl),
            3, 1, 1,
            16, 16, 1);
        if (!s.normalize_pipeline) return false;
    }

    if (!s.block_match_pipeline) {
        // block_match: 1 readonly (image), 1 RW (match table), 1 uniform
        s.block_match_pipeline = create_compute_pipeline(
            s.device,
            bm3d_block_match_comp_spv, bm3d_block_match_comp_spv_len,
            bm3d_block_match_comp_msl, sizeof(bm3d_block_match_comp_msl),
            1, 1, 1,
            256, 1, 1);
        if (!s.block_match_pipeline) return false;
    }

    if (!s.filter_s1_pipeline) {
        // filter_s1: 2 readonly (noisy + matches), 2 RW (numer + denom), 1 uniform
        s.filter_s1_pipeline = create_compute_pipeline(
            s.device,
            bm3d_filter_s1_comp_spv, bm3d_filter_s1_comp_spv_len,
            bm3d_filter_s1_comp_msl, sizeof(bm3d_filter_s1_comp_msl),
            2, 2, 1,
            64, 1, 1);
        if (!s.filter_s1_pipeline) return false;
    }

    if (!s.filter_s2_pipeline) {
        // filter_s2: 3 readonly (noisy+basic+matches), 2 RW (numer+denom), 1 uniform
        s.filter_s2_pipeline = create_compute_pipeline(
            s.device,
            bm3d_filter_s2_comp_spv, bm3d_filter_s2_comp_spv_len,
            bm3d_filter_s2_comp_msl, sizeof(bm3d_filter_s2_comp_msl),
            3, 2, 1,
            64, 1, 1);
        if (!s.filter_s2_pipeline) return false;
    }

    return true;
}

// ── Buffer helpers ───────────────────────────────────────────────────────

static SDL_GPUBuffer* create_buffer(SDL_GPUDevice* device, size_t size,
                                     SDL_GPUBufferUsageFlags usage)
{
    SDL_GPUBufferCreateInfo info = {};
    info.usage = usage;
    info.size = static_cast<Uint32>(size);
    SDL_GPUBuffer* buf = SDL_CreateGPUBuffer(device, &info);
    if (!buf)
        std::fprintf(stderr, "BM3D GPU: buffer creation failed (%zu bytes): %s\n",
                     size, SDL_GetError());
    return buf;
}

static bool upload_buffer(SDL_GPUDevice* device, const void* data,
                           SDL_GPUBuffer* dst, size_t size)
{
    SDL_GPUTransferBufferCreateInfo tbci = {};
    tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbci.size = static_cast<Uint32>(size);
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(device, &tbci);
    if (!tbuf) return false;

    void* mapped = SDL_MapGPUTransferBuffer(device, tbuf, false);
    if (!mapped) {
        SDL_ReleaseGPUTransferBuffer(device, tbuf);
        return false;
    }
    std::memcpy(mapped, data, size);
    SDL_UnmapGPUTransferBuffer(device, tbuf);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTransferBufferLocation src = {};
    src.transfer_buffer = tbuf;
    SDL_GPUBufferRegion dst_region = {};
    dst_region.buffer = dst;
    dst_region.size = static_cast<Uint32>(size);
    SDL_UploadToGPUBuffer(cp, &src, &dst_region, false);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);

    SDL_ReleaseGPUTransferBuffer(device, tbuf);
    return true;
}

static bool download_buffer(SDL_GPUDevice* device, SDL_GPUBuffer* src,
                              void* data, size_t size)
{
    SDL_GPUTransferBufferCreateInfo tbci = {};
    tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    tbci.size = static_cast<Uint32>(size);
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(device, &tbci);
    if (!tbuf) return false;

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUBufferRegion src_region = {};
    src_region.buffer = src;
    src_region.size = static_cast<Uint32>(size);
    SDL_GPUTransferBufferLocation dst_loc = {};
    dst_loc.transfer_buffer = tbuf;
    SDL_DownloadFromGPUBuffer(cp, &src_region, &dst_loc);
    SDL_EndGPUCopyPass(cp);

    SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
    if (!fence) {
        SDL_ReleaseGPUTransferBuffer(device, tbuf);
        return false;
    }
    SDL_WaitForGPUFences(device, true, &fence, 1);
    SDL_ReleaseGPUFence(device, fence);

    void* mapped = SDL_MapGPUTransferBuffer(device, tbuf, false);
    if (!mapped) {
        SDL_ReleaseGPUTransferBuffer(device, tbuf);
        return false;
    }
    std::memcpy(data, mapped, size);
    SDL_UnmapGPUTransferBuffer(device, tbuf);
    SDL_ReleaseGPUTransferBuffer(device, tbuf);
    return true;
}

// ── Compute dispatch helpers ─────────────────────────────────────────────

struct ClearParams { int count; };

static void dispatch_clear(SDL_GPUCommandBuffer* cmd,
                            SDL_GPUComputePipeline* pipeline,
                            SDL_GPUBuffer* buf, int count)
{
    SDL_GPUStorageBufferReadWriteBinding rw = {};
    rw.buffer = buf;
    rw.cycle = false;

    SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, &rw, 1);
    SDL_BindGPUComputePipeline(cp, pipeline);
    ClearParams params = { count };
    SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));
    SDL_DispatchGPUCompute(cp, (count + 255) / 256, 1, 1);
    SDL_EndGPUComputePass(cp);
}

struct NormalizeParams {
    int pw, ph, width, height, pad, output_padded;
    float inv_scale;
};

static void dispatch_normalize(SDL_GPUCommandBuffer* cmd,
                                SDL_GPUComputePipeline* pipeline,
                                SDL_GPUBuffer* numer_buf,
                                SDL_GPUBuffer* denom_buf,
                                SDL_GPUBuffer* fallback_buf,
                                SDL_GPUBuffer* output_buf,
                                int pw, int ph,
                                int width, int height,
                                int pad, bool padded_output)
{
    // RW output buffer
    SDL_GPUStorageBufferReadWriteBinding rw = {};
    rw.buffer = output_buf;
    rw.cycle = false;

    SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, &rw, 1);
    SDL_BindGPUComputePipeline(cp, pipeline);

    // Readonly storage buffers (set 0)
    SDL_GPUBuffer* ro_bufs[3] = { numer_buf, denom_buf, fallback_buf };
    SDL_BindGPUComputeStorageBuffers(cp, 0, ro_bufs, 3);

    // Uniforms
    NormalizeParams params = {};
    params.pw = pw;
    params.ph = ph;
    params.width = width;
    params.height = height;
    params.pad = pad;
    params.output_padded = padded_output ? 1 : 0;
    params.inv_scale = INV_SCALE;
    SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

    int dispatch_w = padded_output ? pw : width;
    int dispatch_h = padded_output ? ph : height;
    SDL_DispatchGPUCompute(cp, (dispatch_w + 15) / 16, (dispatch_h + 15) / 16, 1);
    SDL_EndGPUComputePass(cp);
}

struct BlockMatchParams {
    int pw, ph, num_refs_x, num_refs_y, pad, pstep;
    float max_dist;
};

static void dispatch_block_match(SDL_GPUCommandBuffer* cmd,
                                  SDL_GPUComputePipeline* pipeline,
                                  SDL_GPUBuffer* image_buf,
                                  SDL_GPUBuffer* match_buf,
                                  int pw, int ph,
                                  int num_refs_x, int num_refs_y,
                                  int pad, int pstep, float max_dist)
{
    SDL_GPUStorageBufferReadWriteBinding rw = {};
    rw.buffer = match_buf;
    rw.cycle = false;

    SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, &rw, 1);
    SDL_BindGPUComputePipeline(cp, pipeline);

    // Readonly storage buffer (set 0): image
    SDL_GPUBuffer* ro_bufs[1] = { image_buf };
    SDL_BindGPUComputeStorageBuffers(cp, 0, ro_bufs, 1);

    // Uniforms
    BlockMatchParams params = {};
    params.pw = pw;
    params.ph = ph;
    params.num_refs_x = num_refs_x;
    params.num_refs_y = num_refs_y;
    params.pad = pad;
    params.pstep = pstep;
    params.max_dist = max_dist;
    SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

    SDL_DispatchGPUCompute(cp, num_refs_x, num_refs_y, 1);
    SDL_EndGPUComputePass(cp);
}

struct FilterS1Params {
    int pw, ph, pstep, pad, num_refs_x;
    float base_threshold, scale;
};

static void dispatch_filter_s1(SDL_GPUCommandBuffer* cmd,
                                SDL_GPUComputePipeline* pipeline,
                                SDL_GPUBuffer* noisy_buf,
                                SDL_GPUBuffer* match_buf,
                                SDL_GPUBuffer* numer_buf,
                                SDL_GPUBuffer* denom_buf,
                                int pw, int ph, int pstep, int pad,
                                int num_refs_x, int num_refs_y,
                                float base_threshold, float scale_factor)
{
    // RW buffers: numer + denom
    SDL_GPUStorageBufferReadWriteBinding rw[2] = {};
    rw[0].buffer = numer_buf;
    rw[0].cycle = false;
    rw[1].buffer = denom_buf;
    rw[1].cycle = false;

    SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, rw, 2);
    SDL_BindGPUComputePipeline(cp, pipeline);

    // Readonly storage buffers (set 0): noisy + match table
    SDL_GPUBuffer* ro_bufs[2] = { noisy_buf, match_buf };
    SDL_BindGPUComputeStorageBuffers(cp, 0, ro_bufs, 2);

    // Uniforms
    FilterS1Params params = {};
    params.pw = pw;
    params.ph = ph;
    params.pstep = pstep;
    params.pad = pad;
    params.num_refs_x = num_refs_x;
    params.base_threshold = base_threshold;
    params.scale = scale_factor;
    SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

    SDL_DispatchGPUCompute(cp, num_refs_x, num_refs_y, 1);
    SDL_EndGPUComputePass(cp);
}

struct FilterS2Params {
    int pw, ph, pstep, pad, num_refs_x;
    float sigma_sq, scale;
};

static void dispatch_filter_s2(SDL_GPUCommandBuffer* cmd,
                                SDL_GPUComputePipeline* pipeline,
                                SDL_GPUBuffer* noisy_buf,
                                SDL_GPUBuffer* basic_buf,
                                SDL_GPUBuffer* match_buf,
                                SDL_GPUBuffer* numer_buf,
                                SDL_GPUBuffer* denom_buf,
                                int pw, int ph, int pstep, int pad,
                                int num_refs_x, int num_refs_y,
                                float sigma_sq, float scale_factor)
{
    SDL_GPUStorageBufferReadWriteBinding rw[2] = {};
    rw[0].buffer = numer_buf;
    rw[0].cycle = false;
    rw[1].buffer = denom_buf;
    rw[1].cycle = false;

    SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, rw, 2);
    SDL_BindGPUComputePipeline(cp, pipeline);

    // Readonly: noisy + basic + match table
    SDL_GPUBuffer* ro_bufs[3] = { noisy_buf, basic_buf, match_buf };
    SDL_BindGPUComputeStorageBuffers(cp, 0, ro_bufs, 3);

    FilterS2Params params = {};
    params.pw = pw;
    params.ph = ph;
    params.pstep = pstep;
    params.pad = pad;
    params.num_refs_x = num_refs_x;
    params.sigma_sq = sigma_sq;
    params.scale = scale_factor;
    SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

    SDL_DispatchGPUCompute(cp, num_refs_x, num_refs_y, 1);
    SDL_EndGPUComputePass(cp);
}

// ── Main entry point ─────────────────────────────────────────────────────

MonoImage denoise_bm3d_gpu(const MonoImage& input, float sigma, int pstep)
{
    if (sigma <= 0.0f || input.data.empty())
        return {};

    if (!ensure_gpu_device() || !ensure_pipelines())
        return {};

    auto& s = gpu_state();
    SDL_GPUDevice* dev = s.device;

    const int w = input.width;
    const int h = input.height;
    const int pad = SWIN_RADIUS;
    const int pw = w + 2 * pad;
    const int ph = h + 2 * pad;
    const size_t buf_size = static_cast<size_t>(pw) * ph;
    const float inv_wl = (input.white_level > 0.0f) ? 1.0f / input.white_level : 1.0f;

    // Pad and normalize to [0,1] on CPU
    std::vector<float> padded(buf_size);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < ph; r++) {
        int sr = std::clamp(r - pad, 0, h - 1);
        for (int c = 0; c < pw; c++) {
            int sc = std::clamp(c - pad, 0, w - 1);
            padded[r * pw + c] = input.data[sr * w + sc] * inv_wl;
        }
    }

    // Normalize sigma to [0,1] range too
    float sigma_norm = sigma * inv_wl;

    // Reference patch grid dimensions
    static constexpr int PSIZE = 8;
    int num_refs_x = (w - PSIZE) / pstep + 1;
    int num_refs_y = (h - PSIZE) / pstep + 1;
    int num_refs = num_refs_x * num_refs_y;
    size_t match_table_bytes = static_cast<size_t>(num_refs) * 17 * sizeof(int);

    // Distance thresholds (sigma normalized to [0,1])
    float max_dist_s1 = 4.0f * sigma_norm * sigma_norm * PSIZE * PSIZE;
    float max_dist_s2 = 2.0f * sigma_norm * sigma_norm * PSIZE * PSIZE;

    // Hard threshold base: 2.7 * sigma (scaled by sqrt(count) in shader)
    static constexpr float HARD_THRES_MUL = 2.7f;
    float base_threshold_s1 = HARD_THRES_MUL * sigma_norm;

    // Wiener sigma^2 for Stage 2
    float sigma_sq = sigma_norm * sigma_norm;

    // --- Create GPU buffers ---
    const size_t float_bytes = buf_size * sizeof(float);
    const size_t int_bytes = buf_size * sizeof(int);
    const size_t out_bytes = static_cast<size_t>(w) * h * sizeof(float);

    SDL_GPUBuffer* padded_noisy_buf = create_buffer(dev, float_bytes,
        SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ);
    SDL_GPUBuffer* numer_buf = create_buffer(dev, int_bytes,
        SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ
        | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE);
    SDL_GPUBuffer* denom_buf = create_buffer(dev, int_bytes,
        SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ
        | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE);
    SDL_GPUBuffer* output_buf = create_buffer(dev, out_bytes,
        SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE);
    SDL_GPUBuffer* match_table_buf = create_buffer(dev, match_table_bytes,
        SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ
        | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE);
    SDL_GPUBuffer* padded_basic_buf = create_buffer(dev, float_bytes,
        SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ
        | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE);

    if (!padded_noisy_buf || !numer_buf || !denom_buf || !output_buf
        || !match_table_buf || !padded_basic_buf) {
        if (padded_noisy_buf) SDL_ReleaseGPUBuffer(dev, padded_noisy_buf);
        if (numer_buf) SDL_ReleaseGPUBuffer(dev, numer_buf);
        if (denom_buf) SDL_ReleaseGPUBuffer(dev, denom_buf);
        if (output_buf) SDL_ReleaseGPUBuffer(dev, output_buf);
        if (match_table_buf) SDL_ReleaseGPUBuffer(dev, match_table_buf);
        if (padded_basic_buf) SDL_ReleaseGPUBuffer(dev, padded_basic_buf);
        return {};
    }

    // Upload padded image
    if (!upload_buffer(dev, padded.data(), padded_noisy_buf, float_bytes)) {
        SDL_ReleaseGPUBuffer(dev, padded_noisy_buf);
        SDL_ReleaseGPUBuffer(dev, numer_buf);
        SDL_ReleaseGPUBuffer(dev, denom_buf);
        SDL_ReleaseGPUBuffer(dev, output_buf);
        SDL_ReleaseGPUBuffer(dev, match_table_buf);
        SDL_ReleaseGPUBuffer(dev, padded_basic_buf);
        return {};
    }

    // --- GPU compute pipeline ---
    // Split into separate submissions per stage to avoid GPU timeout.

    // Helper: submit command buffer, wait, return elapsed ms (0 on failure)
    auto submit_and_wait = [&](SDL_GPUCommandBuffer* cmd) -> Uint64 {
        Uint64 t0 = SDL_GetTicksNS();
        SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
        if (!fence) return 0;
        SDL_WaitForGPUFences(dev, true, &fence, 1);
        SDL_ReleaseGPUFence(dev, fence);
        return SDL_GetTicksNS() - t0;
    };

    auto release_all = [&]() {
        SDL_ReleaseGPUBuffer(dev, padded_noisy_buf);
        SDL_ReleaseGPUBuffer(dev, numer_buf);
        SDL_ReleaseGPUBuffer(dev, denom_buf);
        SDL_ReleaseGPUBuffer(dev, output_buf);
        SDL_ReleaseGPUBuffer(dev, match_table_buf);
        SDL_ReleaseGPUBuffer(dev, padded_basic_buf);
    };

#ifdef NDEBUG
    // ── Release build: 2 submissions (one per stage) ──

    // Stage 1
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(dev);
    dispatch_clear(cmd, s.clear_pipeline, numer_buf, static_cast<int>(buf_size));
    dispatch_clear(cmd, s.clear_pipeline, denom_buf, static_cast<int>(buf_size));
    dispatch_block_match(cmd, s.block_match_pipeline,
                         padded_noisy_buf, match_table_buf,
                         pw, ph, num_refs_x, num_refs_y,
                         pad, pstep, max_dist_s1);
    dispatch_filter_s1(cmd, s.filter_s1_pipeline,
                       padded_noisy_buf, match_table_buf,
                       numer_buf, denom_buf,
                       pw, ph, pstep, pad,
                       num_refs_x, num_refs_y,
                       base_threshold_s1, SCALE_FACTOR);
    dispatch_normalize(cmd, s.normalize_pipeline,
                       numer_buf, denom_buf, padded_noisy_buf, padded_basic_buf,
                       pw, ph, w, h, pad, true);
    if (!submit_and_wait(cmd)) { release_all(); return {}; }

    // Stage 2
    cmd = SDL_AcquireGPUCommandBuffer(dev);
    dispatch_clear(cmd, s.clear_pipeline, numer_buf, static_cast<int>(buf_size));
    dispatch_clear(cmd, s.clear_pipeline, denom_buf, static_cast<int>(buf_size));
    dispatch_block_match(cmd, s.block_match_pipeline,
                         padded_basic_buf, match_table_buf,
                         pw, ph, num_refs_x, num_refs_y,
                         pad, pstep, max_dist_s2);
    dispatch_filter_s2(cmd, s.filter_s2_pipeline,
                       padded_noisy_buf, padded_basic_buf, match_table_buf,
                       numer_buf, denom_buf,
                       pw, ph, pstep, pad,
                       num_refs_x, num_refs_y,
                       sigma_sq, SCALE_FACTOR);
    dispatch_normalize(cmd, s.normalize_pipeline,
                       numer_buf, denom_buf, padded_noisy_buf, output_buf,
                       pw, ph, w, h, pad, false);
    if (!submit_and_wait(cmd)) { release_all(); return {}; }

#else
    // ── Debug build: per-pass submissions with timing ──

    Uint64 t_total = SDL_GetTicksNS();

    auto timed_pass = [&](auto dispatch_fn) -> Uint64 {
        SDL_GPUCommandBuffer* cb = SDL_AcquireGPUCommandBuffer(dev);
        dispatch_fn(cb);
        return submit_and_wait(cb);
    };

    // Stage 1
    Uint64 t_s1_clear = timed_pass([&](SDL_GPUCommandBuffer* cb) {
        dispatch_clear(cb, s.clear_pipeline, numer_buf, static_cast<int>(buf_size));
        dispatch_clear(cb, s.clear_pipeline, denom_buf, static_cast<int>(buf_size));
    });
    if (!t_s1_clear) { release_all(); return {}; }

    Uint64 t_s1_match = timed_pass([&](SDL_GPUCommandBuffer* cb) {
        dispatch_block_match(cb, s.block_match_pipeline,
                             padded_noisy_buf, match_table_buf,
                             pw, ph, num_refs_x, num_refs_y,
                             pad, pstep, max_dist_s1);
    });
    if (!t_s1_match) { release_all(); return {}; }

    Uint64 t_s1_filter = timed_pass([&](SDL_GPUCommandBuffer* cb) {
        dispatch_filter_s1(cb, s.filter_s1_pipeline,
                           padded_noisy_buf, match_table_buf,
                           numer_buf, denom_buf,
                           pw, ph, pstep, pad,
                           num_refs_x, num_refs_y,
                           base_threshold_s1, SCALE_FACTOR);
    });
    if (!t_s1_filter) { release_all(); return {}; }

    Uint64 t_s1_norm = timed_pass([&](SDL_GPUCommandBuffer* cb) {
        dispatch_normalize(cb, s.normalize_pipeline,
                           numer_buf, denom_buf, padded_noisy_buf, padded_basic_buf,
                           pw, ph, w, h, pad, true);
    });
    if (!t_s1_norm) { release_all(); return {}; }

    // Stage 2
    Uint64 t_s2_clear = timed_pass([&](SDL_GPUCommandBuffer* cb) {
        dispatch_clear(cb, s.clear_pipeline, numer_buf, static_cast<int>(buf_size));
        dispatch_clear(cb, s.clear_pipeline, denom_buf, static_cast<int>(buf_size));
    });
    if (!t_s2_clear) { release_all(); return {}; }

    Uint64 t_s2_match = timed_pass([&](SDL_GPUCommandBuffer* cb) {
        dispatch_block_match(cb, s.block_match_pipeline,
                             padded_basic_buf, match_table_buf,
                             pw, ph, num_refs_x, num_refs_y,
                             pad, pstep, max_dist_s2);
    });
    if (!t_s2_match) { release_all(); return {}; }

    Uint64 t_s2_filter = timed_pass([&](SDL_GPUCommandBuffer* cb) {
        dispatch_filter_s2(cb, s.filter_s2_pipeline,
                           padded_noisy_buf, padded_basic_buf, match_table_buf,
                           numer_buf, denom_buf,
                           pw, ph, pstep, pad,
                           num_refs_x, num_refs_y,
                           sigma_sq, SCALE_FACTOR);
    });
    if (!t_s2_filter) { release_all(); return {}; }

    Uint64 t_s2_norm = timed_pass([&](SDL_GPUCommandBuffer* cb) {
        dispatch_normalize(cb, s.normalize_pipeline,
                           numer_buf, denom_buf, padded_noisy_buf, output_buf,
                           pw, ph, w, h, pad, false);
    });
    if (!t_s2_norm) { release_all(); return {}; }

    Uint64 t_s1 = t_s1_clear + t_s1_match + t_s1_filter + t_s1_norm;
    Uint64 t_s2 = t_s2_clear + t_s2_match + t_s2_filter + t_s2_norm;
    std::fprintf(stderr,
        "  BM3D GPU timing (%dx%d, %.0f ms total):\n"
        "    Stage 1: match %4.0f ms  filter %4.0f ms  norm %4.0f ms  = %4.0f ms\n"
        "    Stage 2: match %4.0f ms  filter %4.0f ms  norm %4.0f ms  = %4.0f ms\n",
        w, h, (SDL_GetTicksNS() - t_total) / 1e6,
        t_s1_match / 1e6, t_s1_filter / 1e6, t_s1_norm / 1e6, t_s1 / 1e6,
        t_s2_match / 1e6, t_s2_filter / 1e6, t_s2_norm / 1e6, t_s2 / 1e6);
#endif

    // Download result
    std::vector<float> result(static_cast<size_t>(w) * h);
    bool ok = download_buffer(dev, output_buf, result.data(), out_bytes);

    release_all();

    if (!ok) return {};

    // Denormalize and clamp
    MonoImage out;
    out.width = w;
    out.height = h;
    out.white_level = input.white_level;
    out.data.resize(result.size());
    const float wl = input.white_level;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < result.size(); i++)
        out.data[i] = std::clamp(result[i] * wl, 0.0f, wl);
    return out;
}

bool bm3d_gpu_available()
{
    return ensure_gpu_device() && ensure_pipelines();
}

} // namespace raw_mono

#else // !HAS_PREVIEW

namespace raw_mono {

MonoImage denoise_bm3d_gpu(const MonoImage&, float, int)
{
    return {};
}

bool bm3d_gpu_available()
{
    return false;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
