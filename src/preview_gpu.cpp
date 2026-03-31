#include "preview_gpu.h"

#if HAS_PREVIEW

#include "preview_shaders.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace raw_mono {

UVParams compute_uv(const ViewState& v) {
    UVParams p = {};

    // Viewport extent in display-space normalised coords [0,1].
    float vw = static_cast<float>(v.win_w) / (v.zoom * v.display_w());
    float vh = static_cast<float>(v.win_h) / (v.zoom * v.display_h());

    // Pan centre in display-space normalised coords
    float cx = v.pan_x / v.display_w();
    float cy = v.pan_y / v.display_h();

    // Map display-normalised coords to texture UV based on EXIF orientation.
    // mat2 is col-major: col0 = (m00, m10), col1 = (m01, m11)
    switch (v.orientation) {
    default:
    case 1: // Normal: tex = display
        p.col0[0] = vw;   p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = vh;
        p.uv_offset[0] = cx - vw * 0.5f;
        p.uv_offset[1] = cy - vh * 0.5f;
        break;

    case 3: // 180: tex = 1 - display
        p.col0[0] = -vw;  p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = -vh;
        p.uv_offset[0] = 1.0f - cx + vw * 0.5f;
        p.uv_offset[1] = 1.0f - cy + vh * 0.5f;
        break;

    case 6: // 90 CW: tex_u = display_y, tex_v = 1 - display_x
        p.col0[0] = 0.0f;  p.col0[1] = -vw;
        p.col1[0] = vh;    p.col1[1] = 0.0f;
        p.uv_offset[0] = cy - vh * 0.5f;
        p.uv_offset[1] = 1.0f - cx + vw * 0.5f;
        break;

    case 8: // 90 CCW: tex_u = 1 - display_y, tex_v = display_x
        p.col0[0] = 0.0f;  p.col0[1] = vw;
        p.col1[0] = -vh;   p.col1[1] = 0.0f;
        p.uv_offset[0] = 1.0f - cy + vh * 0.5f;
        p.uv_offset[1] = cx - vw * 0.5f;
        break;
    }

    return p;
}

UVParams compute_uv_for_viewport(const ViewState& v,
                                  float vr_disp_x0, float vr_disp_y0,
                                  float vr_disp_w, float vr_disp_h)
{
    UVParams p = {};

    // Viewport extent as fraction of the viewport region
    float vw = static_cast<float>(v.win_w) / (v.zoom * vr_disp_w);
    float vh = static_cast<float>(v.win_h) / (v.zoom * vr_disp_h);

    // Pan centre relative to the viewport region (normalised 0..1)
    float cx = (v.pan_x - vr_disp_x0) / vr_disp_w;
    float cy = (v.pan_y - vr_disp_y0) / vr_disp_h;

    // Same orientation-aware matrix construction as compute_uv()
    switch (v.orientation) {
    default:
    case 1:
        p.col0[0] = vw;   p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = vh;
        p.uv_offset[0] = cx - vw * 0.5f;
        p.uv_offset[1] = cy - vh * 0.5f;
        break;

    case 3:
        p.col0[0] = -vw;  p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = -vh;
        p.uv_offset[0] = 1.0f - cx + vw * 0.5f;
        p.uv_offset[1] = 1.0f - cy + vh * 0.5f;
        break;

    case 6:
        p.col0[0] = 0.0f;  p.col0[1] = -vw;
        p.col1[0] = vh;    p.col1[1] = 0.0f;
        p.uv_offset[0] = cy - vh * 0.5f;
        p.uv_offset[1] = 1.0f - cx + vw * 0.5f;
        break;

    case 8:
        p.col0[0] = 0.0f;  p.col0[1] = vw;
        p.col1[0] = -vh;   p.col1[1] = 0.0f;
        p.uv_offset[0] = 1.0f - cy + vh * 0.5f;
        p.uv_offset[1] = cx - vw * 0.5f;
        break;
    }

    return p;
}

SDL_GPUShader* create_shader(SDL_GPUDevice* device,
                             SDL_GPUShaderStage stage,
                             const uint8_t* spv, size_t spv_size,
                             const char* msl, size_t msl_size,
                             int num_samplers, int num_uniform_buffers)
{
    SDL_GPUShaderCreateInfo info = {};
    info.stage = stage;
    info.num_samplers = num_samplers;
    info.num_uniform_buffers = num_uniform_buffers;

    SDL_GPUShaderFormat fmts = SDL_GetGPUShaderFormats(device);
    if (fmts & SDL_GPU_SHADERFORMAT_SPIRV) {
        info.code = spv;
        info.code_size = spv_size;
        info.entrypoint = "main";
        info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    } else if (fmts & SDL_GPU_SHADERFORMAT_MSL) {
        info.code = reinterpret_cast<const uint8_t*>(msl);
        info.code_size = msl_size;
        info.entrypoint = "main0";
        info.format = SDL_GPU_SHADERFORMAT_MSL;
    } else {
        std::fprintf(stderr, "Preview: no supported shader format (have 0x%x)\n",
                     static_cast<unsigned>(fmts));
        return nullptr;
    }
    return SDL_CreateGPUShader(device, &info);
}

bool init_gpu_device(PreviewGPU& gpu, SDL_Window* window) {
    gpu.device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV | SDL_GPU_SHADERFORMAT_MSL, false, nullptr);
    if (!gpu.device) {
        std::fprintf(stderr, "Preview: SDL_CreateGPUDevice failed: %s\n",
                     SDL_GetError());
        return false;
    }

    if (!SDL_ClaimWindowForGPUDevice(gpu.device, window)) {
        std::fprintf(stderr, "Preview: SDL_ClaimWindowForGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_DestroyGPUDevice(gpu.device);
        gpu.device = nullptr;
        return false;
    }

    SDL_SetGPUSwapchainParameters(gpu.device, window,
        SDL_GPU_SWAPCHAINCOMPOSITION_SDR, SDL_GPU_PRESENTMODE_VSYNC);
    gpu.swapchain_format = SDL_GetGPUSwapchainTextureFormat(gpu.device, window);

    // --- Shaders + pipeline ---
    SDL_GPUShader* vert_shader = create_shader(
        gpu.device, SDL_GPU_SHADERSTAGE_VERTEX,
        preview_vert_spv, preview_vert_spv_len,
        preview_vert_msl, sizeof(preview_vert_msl),
        0, 1);
    SDL_GPUShader* frag_shader = create_shader(
        gpu.device, SDL_GPU_SHADERSTAGE_FRAGMENT,
        preview_frag_spv, preview_frag_spv_len,
        preview_frag_msl, sizeof(preview_frag_msl),
        7, 4);  // 7 samplers (scene + LUT + alpha_array + prev_result + toned + blurred + structure_blurred), 4 UBOs
    if (!vert_shader || !frag_shader) {
        std::fprintf(stderr, "Preview: shader creation failed: %s\n",
                     SDL_GetError());
        if (vert_shader) SDL_ReleaseGPUShader(gpu.device, vert_shader);
        if (frag_shader) SDL_ReleaseGPUShader(gpu.device, frag_shader);
        cleanup_gpu(gpu, window);
        return false;
    }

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
    ct_desc.format = gpu.swapchain_format;
    // Enable blending so ImGui overlay composites correctly
    ct_desc.blend_state.enable_blend = true;
    ct_desc.blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
    ct_desc.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    ct_desc.blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
    ct_desc.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
    ct_desc.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    ct_desc.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;

    SDL_GPUGraphicsPipelineCreateInfo pipe_info = {};
    pipe_info.vertex_shader = vert_shader;
    pipe_info.fragment_shader = frag_shader;
    pipe_info.vertex_input_state.vertex_buffer_descriptions = &vbuf_desc;
    pipe_info.vertex_input_state.num_vertex_buffers = 1;
    pipe_info.vertex_input_state.vertex_attributes = &vattr;
    pipe_info.vertex_input_state.num_vertex_attributes = 1;
    pipe_info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLESTRIP;
    pipe_info.target_info.color_target_descriptions = &ct_desc;
    pipe_info.target_info.num_color_targets = 1;

    gpu.pipeline = SDL_CreateGPUGraphicsPipeline(gpu.device, &pipe_info);
    SDL_ReleaseGPUShader(gpu.device, vert_shader);
    SDL_ReleaseGPUShader(gpu.device, frag_shader);

    if (!gpu.pipeline) {
        std::fprintf(stderr, "Preview: pipeline creation failed: %s\n",
                     SDL_GetError());
        cleanup_gpu(gpu, window);
        return false;
    }

    // --- Vertex buffer ---
    static constexpr float quad_verts[] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f,
    };

    SDL_GPUBufferCreateInfo vbuf_create = {};
    vbuf_create.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    vbuf_create.size = sizeof(quad_verts);
    gpu.vertex_buffer = SDL_CreateGPUBuffer(gpu.device, &vbuf_create);

    SDL_GPUTransferBufferCreateInfo vtbuf_info = {};
    vtbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    vtbuf_info.size = sizeof(quad_verts);
    SDL_GPUTransferBuffer* vtbuf = SDL_CreateGPUTransferBuffer(gpu.device, &vtbuf_info);

    void* vmapped = SDL_MapGPUTransferBuffer(gpu.device, vtbuf, false);
    std::memcpy(vmapped, quad_verts, sizeof(quad_verts));
    SDL_UnmapGPUTransferBuffer(gpu.device, vtbuf);

    SDL_GPUCommandBuffer* upload_cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
    SDL_GPUCopyPass* vcopy = SDL_BeginGPUCopyPass(upload_cmd);
    SDL_GPUTransferBufferLocation vt_src = {};
    vt_src.transfer_buffer = vtbuf;
    SDL_GPUBufferRegion vb_dst = {};
    vb_dst.buffer = gpu.vertex_buffer;
    vb_dst.size = sizeof(quad_verts);
    SDL_UploadToGPUBuffer(vcopy, &vt_src, &vb_dst, false);
    SDL_EndGPUCopyPass(vcopy);
    SDL_SubmitGPUCommandBuffer(upload_cmd);
    SDL_ReleaseGPUTransferBuffer(gpu.device, vtbuf);

    // --- Sampler ---
    SDL_GPUSamplerCreateInfo samp_info = {};
    samp_info.min_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.mag_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samp_info.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    gpu.sampler = SDL_CreateGPUSampler(gpu.device, &samp_info);

    // --- LUT atlas texture (1024×5 R32F) + transfer buffer + sampler ---
    static constexpr int LUT_WIDTH = 1024;
    static constexpr int LUT_ROWS = 5;  // row 0 = global, rows 1–4 = per-mask
    SDL_GPUTextureCreateInfo lut_tex_info = {};
    lut_tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    lut_tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    lut_tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    lut_tex_info.width = LUT_WIDTH;
    lut_tex_info.height = LUT_ROWS;
    lut_tex_info.layer_count_or_depth = 1;
    lut_tex_info.num_levels = 1;
    gpu.lut_texture = SDL_CreateGPUTexture(gpu.device, &lut_tex_info);

    SDL_GPUTransferBufferCreateInfo lut_tbuf_info = {};
    lut_tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    lut_tbuf_info.size = LUT_WIDTH * LUT_ROWS * sizeof(float);
    gpu.lut_tbuf = SDL_CreateGPUTransferBuffer(gpu.device, &lut_tbuf_info);

    // LUT sampler: linear filtering for smooth interpolation
    gpu.lut_sampler = SDL_CreateGPUSampler(gpu.device, &samp_info);

    // Alpha sampler: linear filtering (smooth upscale from viewport-res), clamp-to-edge
    SDL_GPUSamplerCreateInfo alpha_samp_info = {};
    alpha_samp_info.min_filter = SDL_GPU_FILTER_LINEAR;
    alpha_samp_info.mag_filter = SDL_GPU_FILTER_LINEAR;
    alpha_samp_info.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    alpha_samp_info.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    gpu.alpha_sampler = SDL_CreateGPUSampler(gpu.device, &alpha_samp_info);

    // --- Compute pipelines for clarity ---
    {
        SDL_GPUShaderFormat fmts = SDL_GetGPUShaderFormats(gpu.device);
        bool use_msl = !(fmts & SDL_GPU_SHADERFORMAT_SPIRV) && (fmts & SDL_GPU_SHADERFORMAT_MSL);

        SDL_GPUComputePipelineCreateInfo tone_info = {};
        if (use_msl) {
            tone_info.code = reinterpret_cast<const uint8_t*>(tone_comp_msl);
            tone_info.code_size = sizeof(tone_comp_msl);
            tone_info.entrypoint = "main0";
            tone_info.format = SDL_GPU_SHADERFORMAT_MSL;
        } else {
            tone_info.code = tone_comp_spv;
            tone_info.code_size = tone_comp_spv_len;
            tone_info.entrypoint = "main";
            tone_info.format = SDL_GPU_SHADERFORMAT_SPIRV;
        }
        tone_info.num_samplers = 2;
        tone_info.num_readwrite_storage_textures = 1;
        tone_info.num_uniform_buffers = 1;
        tone_info.threadcount_x = 16;
        tone_info.threadcount_y = 16;
        tone_info.threadcount_z = 1;
        gpu.tone_pipeline = SDL_CreateGPUComputePipeline(gpu.device, &tone_info);
        if (!gpu.tone_pipeline) {
            std::fprintf(stderr, "Preview: tone compute pipeline failed: %s\n",
                         SDL_GetError());
        }

        SDL_GPUComputePipelineCreateInfo blur_info = {};
        if (use_msl) {
            blur_info.code = reinterpret_cast<const uint8_t*>(box_blur_comp_msl);
            blur_info.code_size = sizeof(box_blur_comp_msl);
            blur_info.entrypoint = "main0";
            blur_info.format = SDL_GPU_SHADERFORMAT_MSL;
        } else {
            blur_info.code = box_blur_comp_spv;
            blur_info.code_size = box_blur_comp_spv_len;
            blur_info.entrypoint = "main";
            blur_info.format = SDL_GPU_SHADERFORMAT_SPIRV;
        }
        blur_info.num_samplers = 1;
        blur_info.num_readwrite_storage_textures = 1;
        blur_info.num_uniform_buffers = 1;
        blur_info.threadcount_x = 256;
        blur_info.threadcount_y = 1;
        blur_info.threadcount_z = 1;
        gpu.blur_pipeline = SDL_CreateGPUComputePipeline(gpu.device, &blur_info);
        if (!gpu.blur_pipeline) {
            std::fprintf(stderr, "Preview: blur compute pipeline failed: %s\n",
                         SDL_GetError());
        }

        // Geometry warp pipeline
        SDL_GPUComputePipelineCreateInfo warp_info = {};
        if (use_msl) {
            warp_info.code = reinterpret_cast<const uint8_t*>(geometry_warp_comp_msl);
            warp_info.code_size = sizeof(geometry_warp_comp_msl);
            warp_info.entrypoint = "main0";
            warp_info.format = SDL_GPU_SHADERFORMAT_MSL;
        } else {
            warp_info.code = geometry_warp_comp_spv;
            warp_info.code_size = geometry_warp_comp_spv_len;
            warp_info.entrypoint = "main";
            warp_info.format = SDL_GPU_SHADERFORMAT_SPIRV;
        }
        warp_info.num_samplers = 1;
        warp_info.num_readwrite_storage_textures = 1;
        warp_info.num_uniform_buffers = 1;
        warp_info.threadcount_x = 16;
        warp_info.threadcount_y = 16;
        warp_info.threadcount_z = 1;
        gpu.geometry_warp_pipeline = SDL_CreateGPUComputePipeline(gpu.device, &warp_info);
        if (!gpu.geometry_warp_pipeline) {
            std::fprintf(stderr, "Preview: geometry warp compute pipeline failed: %s\n",
                         SDL_GetError());
        }

        // Display chain compute pipeline
        SDL_GPUComputePipelineCreateInfo dc_info = {};
        if (use_msl) {
            dc_info.code = reinterpret_cast<const uint8_t*>(display_chain_comp_msl);
            dc_info.code_size = sizeof(display_chain_comp_msl);
            dc_info.entrypoint = "main0";
            dc_info.format = SDL_GPU_SHADERFORMAT_MSL;
        } else {
            dc_info.code = display_chain_comp_spv;
            dc_info.code_size = display_chain_comp_spv_len;
            dc_info.entrypoint = "main";
            dc_info.format = SDL_GPU_SHADERFORMAT_SPIRV;
        }
        dc_info.num_samplers = 6;
        dc_info.num_readwrite_storage_textures = 1;
        dc_info.num_uniform_buffers = 1;
        dc_info.threadcount_x = 16;
        dc_info.threadcount_y = 16;
        dc_info.threadcount_z = 1;
        gpu.display_chain_pipeline = SDL_CreateGPUComputePipeline(gpu.device, &dc_info);
        if (!gpu.display_chain_pipeline) {
            std::fprintf(stderr, "Preview: display chain compute pipeline failed: %s\n",
                         SDL_GetError());
        }

        // Histogram compute pipeline
        SDL_GPUComputePipelineCreateInfo hist_info = {};
        if (use_msl) {
            hist_info.code = reinterpret_cast<const uint8_t*>(histogram_comp_msl);
            hist_info.code_size = sizeof(histogram_comp_msl);
            hist_info.entrypoint = "main0";
            hist_info.format = SDL_GPU_SHADERFORMAT_MSL;
        } else {
            hist_info.code = histogram_comp_spv;
            hist_info.code_size = histogram_comp_spv_len;
            hist_info.entrypoint = "main";
            hist_info.format = SDL_GPU_SHADERFORMAT_SPIRV;
        }
        hist_info.num_samplers = 1;
        hist_info.num_readwrite_storage_buffers = 1;
        hist_info.num_uniform_buffers = 1;
        hist_info.threadcount_x = 256;
        hist_info.threadcount_y = 1;
        hist_info.threadcount_z = 1;
        gpu.histogram_pipeline = SDL_CreateGPUComputePipeline(gpu.device, &hist_info);
        if (!gpu.histogram_pipeline) {
            std::fprintf(stderr, "Preview: histogram compute pipeline failed: %s\n",
                         SDL_GetError());
        }

        // Histogram storage buffer (200 × int32 = 800 bytes)
        SDL_GPUBufferCreateInfo hist_buf_info = {};
        hist_buf_info.usage = SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ
                            | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE;
        hist_buf_info.size = 200 * sizeof(int);
        gpu.histogram_buffer = SDL_CreateGPUBuffer(gpu.device, &hist_buf_info);

        // Histogram download transfer buffer
        SDL_GPUTransferBufferCreateInfo hist_tbuf_info = {};
        hist_tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
        hist_tbuf_info.size = 200 * sizeof(int);
        gpu.histogram_download_tbuf = SDL_CreateGPUTransferBuffer(gpu.device, &hist_tbuf_info);
    }

    return true;
}

bool init_gpu_textures(PreviewGPU& gpu, int width, int height) {
    // --- Full-res texture + transfer buffer ---
    gpu.full_w = width;
    gpu.full_h = height;
    gpu.tex_bytes = static_cast<size_t>(width) * height * sizeof(float);

    SDL_GPUTextureCreateInfo tex_info = {};
    tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    tex_info.width = width;
    tex_info.height = height;
    tex_info.layer_count_or_depth = 1;
    tex_info.num_levels = 1;

    gpu.texture = SDL_CreateGPUTexture(gpu.device, &tex_info);
    if (!gpu.texture) {
        std::fprintf(stderr, "Preview: texture creation failed: %s\n",
                     SDL_GetError());
        return false;
    }

    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = static_cast<Uint32>(gpu.tex_bytes);
    gpu.reup_tbuf = SDL_CreateGPUTransferBuffer(gpu.device, &tbuf_info);

    // Viewport texture (small_texture) is created on demand by ensure_viewport_texture()

    // --- Alpha array texture (initially image-res, resized to viewport-res on first frame) ---
    ensure_alpha_texture(gpu, width, height);

    return true;
}

void release_image_textures(PreviewGPU& gpu) {
    if (!gpu.device) return;

    // Geometry warp texture
    if (gpu.warped_texture) { SDL_ReleaseGPUTexture(gpu.device, gpu.warped_texture); gpu.warped_texture = nullptr; }

    // Clarity/structure compute textures
    if (gpu.structure_blur_b) { SDL_ReleaseGPUTexture(gpu.device, gpu.structure_blur_b); gpu.structure_blur_b = nullptr; }
    if (gpu.structure_blur_a) { SDL_ReleaseGPUTexture(gpu.device, gpu.structure_blur_a); gpu.structure_blur_a = nullptr; }
    if (gpu.blur_b) { SDL_ReleaseGPUTexture(gpu.device, gpu.blur_b); gpu.blur_b = nullptr; }
    if (gpu.blur_a) { SDL_ReleaseGPUTexture(gpu.device, gpu.blur_a); gpu.blur_a = nullptr; }
    if (gpu.toned_texture) { SDL_ReleaseGPUTexture(gpu.device, gpu.toned_texture); gpu.toned_texture = nullptr; }
    if (gpu.final_texture) { SDL_ReleaseGPUTexture(gpu.device, gpu.final_texture); gpu.final_texture = nullptr; }

    // Ping-pong intermediates
    for (int i = 0; i < 2; ++i) {
        if (gpu.intermediate[i]) { SDL_ReleaseGPUTexture(gpu.device, gpu.intermediate[i]); gpu.intermediate[i] = nullptr; }
    }
    gpu.intermediate_w = 0;
    gpu.intermediate_h = 0;

    // Alpha array texture + transfer buffer
    if (gpu.alpha_tbuf) { SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.alpha_tbuf); gpu.alpha_tbuf = nullptr; }
    if (gpu.alpha_texture) { SDL_ReleaseGPUTexture(gpu.device, gpu.alpha_texture); gpu.alpha_texture = nullptr; }
    gpu.alpha_w = 0;
    gpu.alpha_h = 0;

    // Viewport / quarter-res texture
    if (gpu.small_tbuf) { SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.small_tbuf); gpu.small_tbuf = nullptr; }
    if (gpu.small_texture) { SDL_ReleaseGPUTexture(gpu.device, gpu.small_texture); gpu.small_texture = nullptr; }

    // Full-res
    if (gpu.reup_tbuf) { SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.reup_tbuf); gpu.reup_tbuf = nullptr; }
    if (gpu.texture) { SDL_ReleaseGPUTexture(gpu.device, gpu.texture); gpu.texture = nullptr; }

    gpu.full_w = 0;
    gpu.full_h = 0;
    gpu.viewport_tex_w = 0;
    gpu.viewport_tex_h = 0;
    gpu.tex_bytes = 0;
    gpu.small_tex_bytes = 0;
}

bool init_gpu(PreviewGPU& gpu, SDL_Window* window, const MonoImage& scene) {
    if (!init_gpu_device(gpu, window))
        return false;
    if (!init_gpu_textures(gpu, scene.width, scene.height)) {
        cleanup_gpu(gpu, window);
        return false;
    }
    return true;
}

void upload_texture(PreviewGPU& gpu, const float* data, bool small) {
    SDL_GPUTransferBuffer* tbuf = small ? gpu.small_tbuf : gpu.reup_tbuf;
    SDL_GPUTexture* tex = small ? gpu.small_texture : gpu.texture;
    size_t bytes = small ? gpu.small_tex_bytes : gpu.tex_bytes;
    int w = small ? gpu.viewport_tex_w : gpu.full_w;
    int h = small ? gpu.viewport_tex_h : gpu.full_h;

    void* mapped = SDL_MapGPUTransferBuffer(gpu.device, tbuf, false);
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

void upload_lut_atlas(PreviewGPU& gpu, const float* data, int rows) {
    static constexpr int LUT_WIDTH = 1024;
    size_t bytes = static_cast<size_t>(LUT_WIDTH) * rows * sizeof(float);
    void* mapped = SDL_MapGPUTransferBuffer(gpu.device, gpu.lut_tbuf, false);
    std::memcpy(mapped, data, bytes);
    SDL_UnmapGPUTransferBuffer(gpu.device, gpu.lut_tbuf);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUTextureTransferInfo tsrc = {};
    tsrc.transfer_buffer = gpu.lut_tbuf;
    tsrc.pixels_per_row = LUT_WIDTH;
    tsrc.rows_per_layer = rows;

    SDL_GPUTextureRegion tdst = {};
    tdst.texture = gpu.lut_texture;
    tdst.w = LUT_WIDTH;
    tdst.h = rows;
    tdst.d = 1;

    SDL_UploadToGPUTexture(cp, &tsrc, &tdst, true);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);
}

void upload_alpha_layer(PreviewGPU& gpu, const float* alpha, int layer) {
    size_t bytes = static_cast<size_t>(gpu.alpha_w) * gpu.alpha_h * sizeof(float);
    // cycle=true on the transfer buffer so SDL allocates fresh backing
    // if the previous upload's read is still in flight.
    void* mapped = SDL_MapGPUTransferBuffer(gpu.device, gpu.alpha_tbuf, true);
    std::memcpy(mapped, alpha, bytes);
    SDL_UnmapGPUTransferBuffer(gpu.device, gpu.alpha_tbuf);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUTextureTransferInfo tsrc = {};
    tsrc.transfer_buffer = gpu.alpha_tbuf;
    tsrc.pixels_per_row = gpu.alpha_w;
    tsrc.rows_per_layer = gpu.alpha_h;

    SDL_GPUTextureRegion tdst = {};
    tdst.texture = gpu.alpha_texture;
    tdst.layer = layer;
    tdst.w = gpu.alpha_w;
    tdst.h = gpu.alpha_h;
    tdst.d = 1;

    // cycle=false: preserve data in other layers of the 2D_ARRAY texture.
    // cycle=true would discard all layers and replace the backing memory.
    SDL_UploadToGPUTexture(cp, &tsrc, &tdst, false);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);
}

void ensure_alpha_texture(PreviewGPU& gpu, int w, int h) {
    if (gpu.alpha_w == w && gpu.alpha_h == h && gpu.alpha_texture)
        return;

    if (gpu.alpha_texture)
        SDL_ReleaseGPUTexture(gpu.device, gpu.alpha_texture);
    if (gpu.alpha_tbuf)
        SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.alpha_tbuf);

    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D_ARRAY;
    info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    info.width = w;
    info.height = h;
    info.layer_count_or_depth = 4;
    info.num_levels = 1;
    gpu.alpha_texture = SDL_CreateGPUTexture(gpu.device, &info);

    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = static_cast<Uint32>(static_cast<size_t>(w) * h * sizeof(float));
    gpu.alpha_tbuf = SDL_CreateGPUTransferBuffer(gpu.device, &tbuf_info);

    gpu.alpha_w = w;
    gpu.alpha_h = h;
}

void ensure_viewport_texture(PreviewGPU& gpu, int w, int h) {
    if (gpu.viewport_tex_w == w && gpu.viewport_tex_h == h && gpu.small_texture)
        return;

    if (gpu.small_texture)
        SDL_ReleaseGPUTexture(gpu.device, gpu.small_texture);
    if (gpu.small_tbuf)
        SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.small_tbuf);

    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    info.width = w;
    info.height = h;
    info.layer_count_or_depth = 1;
    info.num_levels = 1;
    gpu.small_texture = SDL_CreateGPUTexture(gpu.device, &info);

    size_t bytes = static_cast<size_t>(w) * h * sizeof(float);
    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = static_cast<Uint32>(bytes);
    gpu.small_tbuf = SDL_CreateGPUTransferBuffer(gpu.device, &tbuf_info);

    gpu.viewport_tex_w = w;
    gpu.viewport_tex_h = h;
    gpu.small_tex_bytes = bytes;
}

void ensure_clarity_textures(PreviewGPU& gpu) {
    if (gpu.toned_texture) return;  // already allocated

    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    info.usage = SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE
               | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ
               | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    info.width = gpu.full_w;
    info.height = gpu.full_h;
    info.layer_count_or_depth = 1;
    info.num_levels = 1;

    gpu.toned_texture = SDL_CreateGPUTexture(gpu.device, &info);
    gpu.blur_a = SDL_CreateGPUTexture(gpu.device, &info);
    gpu.blur_b = SDL_CreateGPUTexture(gpu.device, &info);

    if (!gpu.toned_texture || !gpu.blur_a || !gpu.blur_b) {
        std::fprintf(stderr, "Preview: clarity texture creation failed: %s\n",
                     SDL_GetError());
    }
}

void ensure_structure_textures(PreviewGPU& gpu) {
    if (gpu.structure_blur_a) return;  // already allocated

    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    info.usage = SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE
               | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ
               | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    info.width = gpu.full_w;
    info.height = gpu.full_h;
    info.layer_count_or_depth = 1;
    info.num_levels = 1;

    gpu.structure_blur_a = SDL_CreateGPUTexture(gpu.device, &info);
    gpu.structure_blur_b = SDL_CreateGPUTexture(gpu.device, &info);

    if (!gpu.structure_blur_a || !gpu.structure_blur_b) {
        std::fprintf(stderr, "Preview: structure texture creation failed: %s\n",
                     SDL_GetError());
    }
}

void dispatch_blur_passes(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                          float sigma, SDL_GPUTexture* src_tex,
                          SDL_GPUTexture* dst_a, SDL_GPUTexture* dst_b) {
    if (!gpu.blur_pipeline) return;

    int w = gpu.full_w, h = gpu.full_h;

    // Compute box radii from sigma (same algorithm as gaussian_blur.cpp)
    float sigma2 = sigma * sigma;
    float w_ideal = std::sqrt(12.0f * sigma2 / 3.0f + 1.0f);
    int wl = static_cast<int>(std::floor(w_ideal));
    if (wl % 2 == 0) wl--;
    if (wl < 1) wl = 1;
    int wu = wl + 2;

    float m_ideal = (12.0f * sigma2
                     - 3.0f * static_cast<float>(wl * wl)
                     - 12.0f * static_cast<float>(wl) - 9.0f)
                    / (-4.0f * static_cast<float>(wl) - 4.0f);
    int m = static_cast<int>(std::round(m_ideal));
    if (m < 0) m = 0;
    if (m > 3) m = 3;

    int box_radii[3];
    for (int i = 0; i < 3; ++i) {
        int bs = (i < m) ? wl : wu;
        box_radii[i] = bs / 2;
        if (box_radii[i] > 64) box_radii[i] = 64;
        if (box_radii[i] < 1) box_radii[i] = 1;
    }

    struct BlurPass { int dir; SDL_GPUTexture* src; SDL_GPUTexture* dst; int radius; };
    BlurPass passes[6] = {
        {0, src_tex, dst_a, box_radii[0]},
        {1, dst_a,   dst_b, box_radii[0]},
        {0, dst_b,   dst_a, box_radii[1]},
        {1, dst_a,   dst_b, box_radii[1]},
        {0, dst_b,   dst_a, box_radii[2]},
        {1, dst_a,   dst_b, box_radii[2]},
    };

    for (int i = 0; i < 6; ++i) {
        SDL_GPUStorageTextureReadWriteBinding rw_bind = {};
        rw_bind.texture = passes[i].dst;
        rw_bind.cycle = true;

        SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw_bind, 1, nullptr, 0);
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

void ensure_warped_texture(PreviewGPU& gpu) {
    if (gpu.warped_texture) return;
    if (gpu.full_w <= 0 || gpu.full_h <= 0) return;

    SDL_GPUTextureCreateInfo ci = {};
    ci.type = SDL_GPU_TEXTURETYPE_2D;
    ci.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    ci.width = gpu.full_w;
    ci.height = gpu.full_h;
    ci.layer_count_or_depth = 1;
    ci.num_levels = 1;
    ci.usage = SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE
             | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    gpu.warped_texture = SDL_CreateGPUTexture(gpu.device, &ci);
}

void dispatch_geometry_warp(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                            const float inv_homography[3][3],
                            bool use_lanczos) {
    ensure_warped_texture(gpu);
    if (!gpu.geometry_warp_pipeline || !gpu.warped_texture) return;

    int w = gpu.full_w, h = gpu.full_h;

    SDL_GPUStorageTextureReadWriteBinding rw_bind = {};
    rw_bind.texture = gpu.warped_texture;
    rw_bind.cycle = true;

    SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw_bind, 1, nullptr, 0);
    SDL_BindGPUComputePipeline(cp, gpu.geometry_warp_pipeline);

    SDL_GPUTextureSamplerBinding samp = {};
    samp.texture = gpu.texture;   // source: un-warped scene
    samp.sampler = gpu.sampler;
    SDL_BindGPUComputeSamplers(cp, 0, &samp, 1);

    // Pack mat3 into std140 layout: 3 columns, each padded to vec4
    GeometryWarpParams wp = {};
    for (int col = 0; col < 3; ++col) {
        wp.inv_homography[col * 4 + 0] = inv_homography[0][col];
        wp.inv_homography[col * 4 + 1] = inv_homography[1][col];
        wp.inv_homography[col * 4 + 2] = inv_homography[2][col];
        wp.inv_homography[col * 4 + 3] = 0.0f;  // padding
    }
    wp.width = w;
    wp.height = h;
    wp.use_lanczos = use_lanczos ? 1 : 0;
    SDL_PushGPUComputeUniformData(cmd, 0, &wp, sizeof(wp));

    SDL_DispatchGPUCompute(cp, (w + 15) / 16, (h + 15) / 16, 1);
    SDL_EndGPUComputePass(cp);
}

void dispatch_tone_pass(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd, float gain) {
    ensure_clarity_textures(gpu);
    if (!gpu.tone_pipeline || !gpu.toned_texture) return;

    int w = gpu.full_w, h = gpu.full_h;

    SDL_GPUStorageTextureReadWriteBinding rw_bind = {};
    rw_bind.texture = gpu.toned_texture;
    rw_bind.cycle = true;

    SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw_bind, 1, nullptr, 0);
    SDL_BindGPUComputePipeline(cp, gpu.tone_pipeline);

    // Use warped_texture if geometry warp produced one, otherwise raw scene
    SDL_GPUTexture* scene_src = gpu.warped_texture ? gpu.warped_texture : gpu.texture;

    SDL_GPUTextureSamplerBinding samplers[2] = {};
    samplers[0].texture = scene_src;
    samplers[0].sampler = gpu.sampler;
    samplers[1].texture = gpu.lut_texture;
    samplers[1].sampler = gpu.lut_sampler;
    SDL_BindGPUComputeSamplers(cp, 0, samplers, 2);

    ToneComputeParams tp = {};
    tp.gain = gain;
    tp.width = w;
    tp.height = h;
    SDL_PushGPUComputeUniformData(cmd, 0, &tp, sizeof(tp));

    SDL_DispatchGPUCompute(cp, (w + 15) / 16, (h + 15) / 16, 1);
    SDL_EndGPUComputePass(cp);
}

void ensure_final_texture(PreviewGPU& gpu) {
    if (gpu.final_texture) return;

    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    info.usage = SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE
               | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ
               | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    info.width = gpu.full_w;
    info.height = gpu.full_h;
    info.layer_count_or_depth = 1;
    info.num_levels = 1;

    gpu.final_texture = SDL_CreateGPUTexture(gpu.device, &info);
    if (!gpu.final_texture)
        std::fprintf(stderr, "Preview: final texture creation failed: %s\n",
                     SDL_GetError());
}

void dispatch_display_chain(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                            const DisplayChainCompParams& params) {
    ensure_final_texture(gpu);
    if (!gpu.display_chain_pipeline || !gpu.final_texture) return;

    int w = gpu.full_w, h = gpu.full_h;

    SDL_GPUStorageTextureReadWriteBinding rw = {};
    rw.texture = gpu.final_texture;
    rw.cycle = true;

    SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, &rw, 1, nullptr, 0);
    SDL_BindGPUComputePipeline(cp, gpu.display_chain_pipeline);

    SDL_GPUTexture* scene_src = gpu.warped_texture ? gpu.warped_texture : gpu.texture;

    SDL_GPUTextureSamplerBinding samplers[6] = {};
    samplers[0].texture = scene_src;
    samplers[0].sampler = gpu.sampler;
    samplers[1].texture = gpu.lut_texture;
    samplers[1].sampler = gpu.lut_sampler;
    samplers[2].texture = gpu.toned_texture ? gpu.toned_texture : scene_src;
    samplers[2].sampler = gpu.sampler;
    samplers[3].texture = gpu.blur_b ? gpu.blur_b : scene_src;
    samplers[3].sampler = gpu.sampler;
    samplers[4].texture = gpu.structure_blur_b ? gpu.structure_blur_b : scene_src;
    samplers[4].sampler = gpu.sampler;
    samplers[5].texture = gpu.alpha_texture;
    samplers[5].sampler = gpu.alpha_sampler;
    SDL_BindGPUComputeSamplers(cp, 0, samplers, 6);

    SDL_PushGPUComputeUniformData(cmd, 0, &params, sizeof(params));

    SDL_DispatchGPUCompute(cp, (w + 15) / 16, (h + 15) / 16, 1);
    SDL_EndGPUComputePass(cp);
}

void dispatch_histogram(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                        SDL_GPUTexture* source_tex, int w, int h) {
    if (!gpu.histogram_pipeline || !gpu.histogram_buffer) return;

    int total = w * h;

    // Pass 1: Clear
    {
        SDL_GPUStorageBufferReadWriteBinding rw = {};
        rw.buffer = gpu.histogram_buffer;
        rw.cycle = false;

        SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, &rw, 1);
        SDL_BindGPUComputePipeline(cp, gpu.histogram_pipeline);

        SDL_GPUTextureSamplerBinding samp = {};
        samp.texture = source_tex;
        samp.sampler = gpu.sampler;
        SDL_BindGPUComputeSamplers(cp, 0, &samp, 1);

        HistogramParams hp = {};
        hp.width = w;
        hp.height = h;
        hp.total_pixels = total;
        hp.is_clear = 1;
        SDL_PushGPUComputeUniformData(cmd, 0, &hp, sizeof(hp));

        SDL_DispatchGPUCompute(cp, 1, 1, 1);
        SDL_EndGPUComputePass(cp);
    }

    // Pass 2: Accumulate
    {
        SDL_GPUStorageBufferReadWriteBinding rw = {};
        rw.buffer = gpu.histogram_buffer;
        rw.cycle = false;

        SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, &rw, 1);
        SDL_BindGPUComputePipeline(cp, gpu.histogram_pipeline);

        SDL_GPUTextureSamplerBinding samp = {};
        samp.texture = source_tex;
        samp.sampler = gpu.sampler;
        SDL_BindGPUComputeSamplers(cp, 0, &samp, 1);

        HistogramParams hp = {};
        hp.width = w;
        hp.height = h;
        hp.total_pixels = total;
        hp.is_clear = 0;
        SDL_PushGPUComputeUniformData(cmd, 0, &hp, sizeof(hp));

        SDL_DispatchGPUCompute(cp, (total + 255) / 256, 1, 1);
        SDL_EndGPUComputePass(cp);
    }
}

bool download_histogram(PreviewGPU& gpu, int* bins_out) {
    if (!gpu.histogram_buffer || !gpu.histogram_download_tbuf) return false;

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
    if (!cmd) return false;

    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUBufferRegion src = {};
    src.buffer = gpu.histogram_buffer;
    src.size = 200 * sizeof(int);
    SDL_GPUTransferBufferLocation dst = {};
    dst.transfer_buffer = gpu.histogram_download_tbuf;
    SDL_DownloadFromGPUBuffer(cp, &src, &dst);
    SDL_EndGPUCopyPass(cp);

    SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
    if (!fence) return false;
    SDL_WaitForGPUFences(gpu.device, true, &fence, 1);
    SDL_ReleaseGPUFence(gpu.device, fence);

    void* mapped = SDL_MapGPUTransferBuffer(gpu.device, gpu.histogram_download_tbuf, false);
    if (!mapped) return false;
    std::memcpy(bins_out, mapped, 200 * sizeof(int));
    SDL_UnmapGPUTransferBuffer(gpu.device, gpu.histogram_download_tbuf);
    return true;
}

void cleanup_gpu(PreviewGPU& gpu, SDL_Window* window) {
    if (!gpu.device) return;
    if (gpu.warped_texture) SDL_ReleaseGPUTexture(gpu.device, gpu.warped_texture);
    if (gpu.geometry_warp_pipeline) SDL_ReleaseGPUComputePipeline(gpu.device, gpu.geometry_warp_pipeline);
    if (gpu.structure_blur_b) SDL_ReleaseGPUTexture(gpu.device, gpu.structure_blur_b);
    if (gpu.structure_blur_a) SDL_ReleaseGPUTexture(gpu.device, gpu.structure_blur_a);
    if (gpu.blur_b) SDL_ReleaseGPUTexture(gpu.device, gpu.blur_b);
    if (gpu.blur_a) SDL_ReleaseGPUTexture(gpu.device, gpu.blur_a);
    if (gpu.toned_texture) SDL_ReleaseGPUTexture(gpu.device, gpu.toned_texture);
    if (gpu.final_texture) SDL_ReleaseGPUTexture(gpu.device, gpu.final_texture);
    if (gpu.blur_pipeline) SDL_ReleaseGPUComputePipeline(gpu.device, gpu.blur_pipeline);
    if (gpu.tone_pipeline) SDL_ReleaseGPUComputePipeline(gpu.device, gpu.tone_pipeline);
    if (gpu.display_chain_pipeline) SDL_ReleaseGPUComputePipeline(gpu.device, gpu.display_chain_pipeline);
    if (gpu.histogram_pipeline) SDL_ReleaseGPUComputePipeline(gpu.device, gpu.histogram_pipeline);
    if (gpu.histogram_buffer) SDL_ReleaseGPUBuffer(gpu.device, gpu.histogram_buffer);
    if (gpu.histogram_download_tbuf) SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.histogram_download_tbuf);
    for (int i = 0; i < 2; ++i)
        if (gpu.intermediate[i]) SDL_ReleaseGPUTexture(gpu.device, gpu.intermediate[i]);
    if (gpu.alpha_tbuf) SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.alpha_tbuf);
    if (gpu.alpha_sampler) SDL_ReleaseGPUSampler(gpu.device, gpu.alpha_sampler);
    if (gpu.alpha_texture) SDL_ReleaseGPUTexture(gpu.device, gpu.alpha_texture);
    if (gpu.lut_tbuf) SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.lut_tbuf);
    if (gpu.lut_sampler) SDL_ReleaseGPUSampler(gpu.device, gpu.lut_sampler);
    if (gpu.lut_texture) SDL_ReleaseGPUTexture(gpu.device, gpu.lut_texture);
    if (gpu.small_tbuf) SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.small_tbuf);
    if (gpu.small_texture) SDL_ReleaseGPUTexture(gpu.device, gpu.small_texture);
    if (gpu.reup_tbuf) SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.reup_tbuf);
    if (gpu.sampler) SDL_ReleaseGPUSampler(gpu.device, gpu.sampler);
    if (gpu.vertex_buffer) SDL_ReleaseGPUBuffer(gpu.device, gpu.vertex_buffer);
    if (gpu.texture) SDL_ReleaseGPUTexture(gpu.device, gpu.texture);
    if (gpu.pipeline) SDL_ReleaseGPUGraphicsPipeline(gpu.device, gpu.pipeline);
    if (window) SDL_ReleaseWindowFromGPUDevice(gpu.device, window);
    SDL_DestroyGPUDevice(gpu.device);
    gpu = {};
}

} // namespace raw_mono

#endif // HAS_PREVIEW
