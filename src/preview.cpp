#include "raw_mono/preview.h"
#include "raw_mono/jpeg_pipeline.h"
#include "display_processing.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#if HAS_PREVIEW

#include <SDL3/SDL.h>
#include "preview_shaders.h"
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlgpu3.h"

namespace raw_mono {

// Zoom/pan view state
struct ViewState {
    float zoom;       // image pixels per screen pixel
    float pan_x;      // display-space x coord of viewport centre
    float pan_y;      // display-space y coord of viewport centre
    float fit_zoom;   // zoom that fits entire image in window
    int   win_w;
    int   win_h;
    int   img_w;      // raw texture width (unrotated)
    int   img_h;      // raw texture height (unrotated)
    int   orientation = 1;

    // Display dimensions (after EXIF rotation)
    int display_w() const { return (orientation == 6 || orientation == 8) ? img_h : img_w; }
    int display_h() const { return (orientation == 6 || orientation == 8) ? img_w : img_h; }

    void compute_fit() {
        fit_zoom = std::min(static_cast<float>(win_w) / display_w(),
                            static_cast<float>(win_h) / display_h());
    }

    void reset() {
        compute_fit();
        zoom = fit_zoom;
        pan_x = display_w() * 0.5f;
        pan_y = display_h() * 0.5f;
    }

    void zoom_at(float mx, float my, float factor) {
        float disp_x = pan_x + (mx - win_w * 0.5f) / zoom;
        float disp_y = pan_y + (my - win_h * 0.5f) / zoom;
        zoom *= factor;
        zoom = std::clamp(zoom, fit_zoom, fit_zoom * 8.0f);
        pan_x = disp_x - (mx - win_w * 0.5f) / zoom;
        pan_y = disp_y - (my - win_h * 0.5f) / zoom;
        clamp_pan();
    }

    void pan(float dx, float dy) {
        pan_x -= dx / zoom;
        pan_y -= dy / zoom;
        clamp_pan();
    }

    void clamp_pan() {
        float half_vw = win_w * 0.5f / zoom;
        float half_vh = win_h * 0.5f / zoom;
        float lo_x = half_vw, hi_x = display_w() - half_vw;
        float lo_y = half_vh, hi_y = display_h() - half_vh;
        pan_x = (lo_x <= hi_x) ? std::clamp(pan_x, lo_x, hi_x) : display_w() * 0.5f;
        pan_y = (lo_y <= hi_y) ? std::clamp(pan_y, lo_y, hi_y) : display_h() * 0.5f;
    }
};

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
};
static_assert(sizeof(ZoneHighlightParams) == 16, "ZoneHighlightParams must be 16 bytes");

static UVParams compute_uv(const ViewState& v) {
    UVParams p = {};

    // Viewport extent in display-space normalised coords [0,1].
    // At fit zoom these are both 1.0 (entire image visible).
    float vw = static_cast<float>(v.win_w) / (v.zoom * v.display_w());
    float vh = static_cast<float>(v.win_h) / (v.zoom * v.display_h());

    // Pan centre in display-space normalised coords
    float cx = v.pan_x / v.display_w();
    float cy = v.pan_y / v.display_h();

    // Map display-normalised coords to texture UV based on EXIF orientation.
    // display_uv = (cx, cy) + (base_uv - 0.5) * (vw, vh)
    // Then rotate display_uv → texture_uv per orientation.
    // mat2 is col-major: col0 = (m00, m10), col1 = (m01, m11)
    switch (v.orientation) {
    default:
    case 1: // Normal: tex = display
        p.col0[0] = vw;   p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = vh;
        p.uv_offset[0] = cx - vw * 0.5f;
        p.uv_offset[1] = cy - vh * 0.5f;
        break;

    case 3: // 180°: tex = 1 - display
        p.col0[0] = -vw;  p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = -vh;
        p.uv_offset[0] = 1.0f - cx + vw * 0.5f;
        p.uv_offset[1] = 1.0f - cy + vh * 0.5f;
        break;

    case 6: // 90° CW: tex_u = display_y, tex_v = 1 - display_x
        p.col0[0] = 0.0f;  p.col0[1] = -vw;
        p.col1[0] = vh;    p.col1[1] = 0.0f;
        p.uv_offset[0] = cy - vh * 0.5f;
        p.uv_offset[1] = 1.0f - cx + vw * 0.5f;
        break;

    case 8: // 90° CCW: tex_u = 1 - display_y, tex_v = display_x
        p.col0[0] = 0.0f;  p.col0[1] = vw;
        p.col1[0] = -vh;   p.col1[1] = 0.0f;
        p.uv_offset[0] = 1.0f - cy + vh * 0.5f;
        p.uv_offset[1] = cx - vw * 0.5f;
        break;
    }

    return p;
}

static SDL_GPUShader* create_shader(SDL_GPUDevice* device,
                                    SDL_GPUShaderStage stage,
                                    const uint8_t* code, size_t code_size,
                                    int num_samplers, int num_uniform_buffers)
{
    SDL_GPUShaderCreateInfo info = {};
    info.code = code;
    info.code_size = code_size;
    info.entrypoint = "main";
    info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    info.stage = stage;
    info.num_samplers = num_samplers;
    info.num_uniform_buffers = num_uniform_buffers;
    return SDL_CreateGPUShader(device, &info);
}

bool show_preview(const MonoImage& img, const char* title, int orientation)
{
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "Preview: SDL_Init failed: %s\n", SDL_GetError());
        return false;
    }

    // Create GPU device (prefer Vulkan for SPIRV)
    SDL_GPUDevice* device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV, false, nullptr);
    if (!device) {
        std::fprintf(stderr, "Preview: SDL_CreateGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_Quit();
        return false;
    }

    // Determine initial window size: 80% of display, using display dimensions
    bool rotated = (orientation == 6 || orientation == 8);
    int disp_w = rotated ? img.height : img.width;
    int disp_h = rotated ? img.width  : img.height;

    SDL_DisplayID display = SDL_GetPrimaryDisplay();
    const SDL_DisplayMode* dm = SDL_GetCurrentDisplayMode(display);
    int init_w = disp_w, init_h = disp_h;
    if (dm) {
        int max_w = static_cast<int>(dm->w * 0.8f);
        int max_h = static_cast<int>(dm->h * 0.8f);
        if (init_w > max_w || init_h > max_h) {
            float scale = std::min(static_cast<float>(max_w) / init_w,
                                   static_cast<float>(max_h) / init_h);
            init_w = static_cast<int>(init_w * scale);
            init_h = static_cast<int>(init_h * scale);
        }
    }

    SDL_Window* window = SDL_CreateWindow(
        title ? title : "raw-mono preview",
        init_w, init_h,
        SDL_WINDOW_RESIZABLE);
    if (!window) {
        std::fprintf(stderr, "Preview: SDL_CreateWindow failed: %s\n",
                     SDL_GetError());
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return false;
    }

    if (!SDL_ClaimWindowForGPUDevice(device, window)) {
        std::fprintf(stderr, "Preview: SDL_ClaimWindowForGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return false;
    }

    // Create shaders
    SDL_GPUShader* vert_shader = create_shader(
        device, SDL_GPU_SHADERSTAGE_VERTEX,
        preview_vert_spv, preview_vert_spv_len,
        0, 1);  // 0 samplers, 1 uniform buffer (Params)
    SDL_GPUShader* frag_shader = create_shader(
        device, SDL_GPU_SHADERSTAGE_FRAGMENT,
        preview_frag_spv, preview_frag_spv_len,
        1, 1);  // 1 sampler, 1 uniform buffer (ZoneHighlight)
    if (!vert_shader || !frag_shader) {
        std::fprintf(stderr, "Preview: shader creation failed: %s\n",
                     SDL_GetError());
        if (vert_shader) SDL_ReleaseGPUShader(device, vert_shader);
        if (frag_shader) SDL_ReleaseGPUShader(device, frag_shader);
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return false;
    }

    // Create graphics pipeline
    SDL_GPUVertexBufferDescription vbuf_desc = {};
    vbuf_desc.slot = 0;
    vbuf_desc.pitch = sizeof(float) * 2;  // vec2 per vertex
    vbuf_desc.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

    SDL_GPUVertexAttribute vattr = {};
    vattr.location = 0;
    vattr.buffer_slot = 0;
    vattr.format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2;
    vattr.offset = 0;

    SDL_GPUColorTargetDescription ct_desc = {};
    ct_desc.format = SDL_GetGPUSwapchainTextureFormat(device, window);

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

    SDL_GPUGraphicsPipeline* pipeline =
        SDL_CreateGPUGraphicsPipeline(device, &pipe_info);
    SDL_ReleaseGPUShader(device, vert_shader);
    SDL_ReleaseGPUShader(device, frag_shader);

    if (!pipeline) {
        std::fprintf(stderr, "Preview: pipeline creation failed: %s\n",
                     SDL_GetError());
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return false;
    }

    // Create image texture (R32_FLOAT)
    SDL_GPUTextureCreateInfo tex_info = {};
    tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    tex_info.width = img.width;
    tex_info.height = img.height;
    tex_info.layer_count_or_depth = 1;
    tex_info.num_levels = 1;

    SDL_GPUTexture* texture = SDL_CreateGPUTexture(device, &tex_info);
    if (!texture) {
        std::fprintf(stderr, "Preview: texture creation failed: %s\n",
                     SDL_GetError());
        SDL_ReleaseGPUGraphicsPipeline(device, pipeline);
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return false;
    }

    // Upload image data via transfer buffer
    size_t tex_bytes = static_cast<size_t>(img.width) * img.height * sizeof(float);
    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = static_cast<Uint32>(tex_bytes);
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(device, &tbuf_info);

    void* mapped = SDL_MapGPUTransferBuffer(device, tbuf, false);
    std::memcpy(mapped, img.data.data(), tex_bytes);
    SDL_UnmapGPUTransferBuffer(device, tbuf);

    SDL_GPUCommandBuffer* upload_cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* copy_pass = SDL_BeginGPUCopyPass(upload_cmd);

    SDL_GPUTextureTransferInfo src = {};
    src.transfer_buffer = tbuf;
    src.pixels_per_row = img.width;
    src.rows_per_layer = img.height;

    SDL_GPUTextureRegion dst = {};
    dst.texture = texture;
    dst.w = img.width;
    dst.h = img.height;
    dst.d = 1;

    SDL_UploadToGPUTexture(copy_pass, &src, &dst, false);
    SDL_EndGPUCopyPass(copy_pass);

    // Also upload vertex buffer in same command buffer
    static constexpr float quad_verts[] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f,
    };

    SDL_GPUBufferCreateInfo vbuf_create = {};
    vbuf_create.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    vbuf_create.size = sizeof(quad_verts);
    SDL_GPUBuffer* vertex_buffer = SDL_CreateGPUBuffer(device, &vbuf_create);

    SDL_GPUTransferBufferCreateInfo vtbuf_info = {};
    vtbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    vtbuf_info.size = sizeof(quad_verts);
    SDL_GPUTransferBuffer* vtbuf = SDL_CreateGPUTransferBuffer(device, &vtbuf_info);

    void* vmapped = SDL_MapGPUTransferBuffer(device, vtbuf, false);
    std::memcpy(vmapped, quad_verts, sizeof(quad_verts));
    SDL_UnmapGPUTransferBuffer(device, vtbuf);

    SDL_GPUCopyPass* vcopy = SDL_BeginGPUCopyPass(upload_cmd);
    SDL_GPUTransferBufferLocation vt_src = {};
    vt_src.transfer_buffer = vtbuf;
    SDL_GPUBufferRegion vb_dst = {};
    vb_dst.buffer = vertex_buffer;
    vb_dst.size = sizeof(quad_verts);
    SDL_UploadToGPUBuffer(vcopy, &vt_src, &vb_dst, false);
    SDL_EndGPUCopyPass(vcopy);

    SDL_SubmitGPUCommandBuffer(upload_cmd);
    SDL_ReleaseGPUTransferBuffer(device, tbuf);
    SDL_ReleaseGPUTransferBuffer(device, vtbuf);

    // Create sampler (linear filtering, clamp to border)
    SDL_GPUSamplerCreateInfo samp_info = {};
    samp_info.min_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.mag_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samp_info.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    SDL_GPUSampler* sampler = SDL_CreateGPUSampler(device, &samp_info);

    // Initialise view state
    ViewState view;
    view.img_w = img.width;
    view.img_h = img.height;
    view.orientation = orientation;
    view.win_w = init_w;
    view.win_h = init_h;
    view.reset();

    // Event loop
    bool running = true;
    bool dragging = false;

    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            switch (ev.type) {
            case SDL_EVENT_QUIT:
                running = false;
                break;

            case SDL_EVENT_KEY_DOWN:
                if (ev.key.key == SDLK_ESCAPE || ev.key.key == SDLK_Q)
                    running = false;
                else if (ev.key.key == SDLK_0 || ev.key.key == SDLK_HOME)
                    view.reset();
                break;

            case SDL_EVENT_WINDOW_RESIZED:
                view.win_w = ev.window.data1;
                view.win_h = ev.window.data2;
                view.compute_fit();
                view.zoom = std::max(view.zoom, view.fit_zoom);
                view.clamp_pan();
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                {
                    float mx, my;
                    SDL_GetMouseState(&mx, &my);
                    float factor = (ev.wheel.y > 0) ? 1.15f : (1.0f / 1.15f);
                    view.zoom_at(mx, my, factor);
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (ev.button.button == SDL_BUTTON_LEFT)
                    dragging = true;
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (ev.button.button == SDL_BUTTON_LEFT)
                    dragging = false;
                break;

            case SDL_EVENT_MOUSE_MOTION:
                if (dragging)
                    view.pan(ev.motion.xrel, ev.motion.yrel);
                break;
            }
        }

        // Render frame
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
        if (!cmd) continue;

        SDL_GPUTexture* swapchain = nullptr;
        Uint32 sc_w, sc_h;
        if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window,
                                                    &swapchain, &sc_w, &sc_h)) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        if (!swapchain) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }

        // Push uniforms
        UVParams uv = compute_uv(view);
        SDL_PushGPUVertexUniformData(cmd, 0, &uv, sizeof(uv));

        // Begin render pass
        SDL_GPUColorTargetInfo ct = {};
        ct.texture = swapchain;
        ct.load_op = SDL_GPU_LOADOP_CLEAR;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        ct.clear_color = {0.18f, 0.18f, 0.18f, 1.0f};

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
        SDL_BindGPUGraphicsPipeline(pass, pipeline);

        SDL_GPUBufferBinding vb_bind = {};
        vb_bind.buffer = vertex_buffer;
        SDL_BindGPUVertexBuffers(pass, 0, &vb_bind, 1);

        SDL_GPUTextureSamplerBinding ts_bind = {};
        ts_bind.texture = texture;
        ts_bind.sampler = sampler;
        SDL_BindGPUFragmentSamplers(pass, 0, &ts_bind, 1);

        ZoneHighlightParams zh = {};
        SDL_PushGPUFragmentUniformData(cmd, 0, &zh, sizeof(zh));

        SDL_DrawGPUPrimitives(pass, 4, 1, 0, 0);
        SDL_EndGPURenderPass(pass);
        SDL_SubmitGPUCommandBuffer(cmd);
    }

    // Cleanup
    SDL_ReleaseGPUSampler(device, sampler);
    SDL_ReleaseGPUBuffer(device, vertex_buffer);
    SDL_ReleaseGPUTexture(device, texture);
    SDL_ReleaseGPUGraphicsPipeline(device, pipeline);
    SDL_ReleaseWindowFromGPUDevice(device, window);
    SDL_DestroyWindow(window);
    SDL_DestroyGPUDevice(device);
    SDL_Quit();
    return true;
}

// Build the 65536-entry tone LUT for curve display (matches jpeg_pipeline logic).
static void build_display_lut(float* lut, int size, const ToneCurve& curve,
                               float black_point, float white_point)
{
    // Unpack points
    float xi[ToneCurve::MAX_POINTS], yi[ToneCurve::MAX_POINTS];
    for (int i = 0; i < curve.num_points; ++i) {
        xi[i] = curve.points[i].input;
        yi[i] = curve.points[i].output;
    }
    int n = curve.num_points;

    // Fritsch-Carlson (duplicated from jpeg_pipeline.cpp for preview isolation)
    float delta[ToneCurve::MAX_POINTS];
    for (int k = 0; k < n - 1; ++k) {
        float dx = xi[k + 1] - xi[k];
        delta[k] = (dx > 1e-12f) ? (yi[k + 1] - yi[k]) / dx : 0.0f;
    }

    float m[ToneCurve::MAX_POINTS];
    m[0] = delta[0];
    for (int k = 1; k < n - 1; ++k)
        m[k] = (delta[k - 1] + delta[k]) * 0.5f;
    m[n - 1] = delta[n - 2];

    for (int k = 0; k < n - 1; ++k) {
        if (std::fabs(delta[k]) < 1e-12f) {
            m[k] = 0.0f;
            m[k + 1] = 0.0f;
        } else {
            float alpha = m[k] / delta[k];
            float beta  = m[k + 1] / delta[k];
            float r2 = alpha * alpha + beta * beta;
            if (r2 > 9.0f) {
                float tau = 3.0f / std::sqrt(r2);
                m[k]     = tau * alpha * delta[k];
                m[k + 1] = tau * beta  * delta[k];
            }
        }
    }

    float inv_size = 1.0f / (size - 1);
    int seg = 0;
    for (int i = 0; i < size; ++i) {
        float x = static_cast<float>(i) * inv_size;
        while (seg < n - 2 && x > xi[seg + 1])
            ++seg;
        float h = xi[seg + 1] - xi[seg];
        float t = (h > 1e-12f) ? (x - xi[seg]) / h : 0.0f;
        t = std::clamp(t, 0.0f, 1.0f);
        float t2 = t * t, t3 = t2 * t;
        float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
        float h10 = t3 - 2.0f * t2 + t;
        float h01 = -2.0f * t3 + 3.0f * t2;
        float h11 = t3 - t2;
        float y = h00 * yi[seg] + h10 * h * m[seg]
                + h01 * yi[seg + 1] + h11 * h * m[seg + 1];
        y = black_point + y * (white_point - black_point);
        lut[i] = std::clamp(y, 0.0f, 1.0f);
    }
}

// Log-scaled input axis for curve display.
// Maps linear [0,1] to screen X using log2(x / 0.18).
// Range: [-5, +2.5] stops → Zone V (0.18) at ~67% from left.
static constexpr float LOG_RANGE_LO = -5.0f;
static constexpr float LOG_RANGE_HI =  2.5f;
static constexpr float LOG_RANGE = LOG_RANGE_HI - LOG_RANGE_LO;

static float log_to_screen(float x, float curve_w) {
    if (x <= 0.0f) return 0.0f;
    float stops = std::log2(x / 0.18f);
    float t = (stops - LOG_RANGE_LO) / LOG_RANGE;
    return std::clamp(t, 0.0f, 1.0f) * curve_w;
}

static float screen_to_linear(float sx, float curve_w) {
    if (sx <= 0.0f) return 0.0f;
    float t = sx / curve_w;
    float stops = LOG_RANGE_LO + t * LOG_RANGE;
    return std::clamp(0.18f * std::exp2(stops), 0.0f, 1.0f);
}

// Convert screen mouse position to image pixel coordinates.
// Returns false if outside the image bounds.
static bool screen_to_image_pixel(const ViewState& v, float mx, float my,
                                  int& col, int& row)
{
    // Screen → display-space
    float disp_x = v.pan_x + (mx - v.win_w * 0.5f) / v.zoom;
    float disp_y = v.pan_y + (my - v.win_h * 0.5f) / v.zoom;

    // Display-space → texture-space (reverse of orientation transform)
    // Display coords are in pixels: (0,0) top-left of displayed image.
    // Texture coords: col [0, img_w), row [0, img_h).
    float tex_x, tex_y;

    switch (v.orientation) {
    default:
    case 1: // Normal
        tex_x = disp_x; tex_y = disp_y; break;
    case 3: // 180°
        tex_x = v.img_w - disp_x; tex_y = v.img_h - disp_y; break;
    case 6: // 90° CW: display (x,y) → tex (y, img_h - x)
        tex_x = disp_y; tex_y = v.img_h - disp_x; break;
    case 8: // 90° CCW: display (x,y) → tex (img_w - y, x)
        tex_x = v.img_w - disp_y; tex_y = disp_x; break;
    }

    col = static_cast<int>(tex_x);
    row = static_cast<int>(tex_y);
    return col >= 0 && col < v.img_w && row >= 0 && row < v.img_h;
}

// Map a linear [0,1] tone value to the nearest parametric region index (0–3).
static int value_to_region(float x)
{
    float log_x = std::log2(std::max(x, 1e-6f) / 0.18f);
    int best = 0;
    float best_dist = 1e9f;
    for (int r = 0; r < raw_mono::NUM_REGIONS; ++r) {
        float log_c = std::log2(std::max(raw_mono::region_centres[r], 1e-6f) / 0.18f);
        float d = std::fabs(log_x - log_c);
        if (d < best_dist) { best_dist = d; best = r; }
    }
    return best;
}

float show_preview_interactive(const MonoImage& scene,
                               DisplayParams& dp,
                               const char* title,
                               int orientation)
{
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "Preview: SDL_Init failed: %s\n", SDL_GetError());
        return 0.0f;
    }

    SDL_GPUDevice* device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV, false, nullptr);
    if (!device) {
        std::fprintf(stderr, "Preview: SDL_CreateGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_Quit();
        return 0.0f;
    }

    bool rotated = (orientation == 6 || orientation == 8);
    int disp_w = rotated ? scene.height : scene.width;
    int disp_h = rotated ? scene.width  : scene.height;

    SDL_DisplayID display = SDL_GetPrimaryDisplay();
    const SDL_DisplayMode* dm = SDL_GetCurrentDisplayMode(display);
    int init_w = disp_w, init_h = disp_h;
    if (dm) {
        int max_w = static_cast<int>(dm->w * 0.8f);
        int max_h = static_cast<int>(dm->h * 0.8f);
        if (init_w > max_w || init_h > max_h) {
            float scale = std::min(static_cast<float>(max_w) / init_w,
                                   static_cast<float>(max_h) / init_h);
            init_w = static_cast<int>(init_w * scale);
            init_h = static_cast<int>(init_h * scale);
        }
    }

    SDL_Window* window = SDL_CreateWindow(
        title ? title : "raw-mono preview",
        init_w, init_h,
        SDL_WINDOW_RESIZABLE);
    if (!window) {
        std::fprintf(stderr, "Preview: SDL_CreateWindow failed: %s\n",
                     SDL_GetError());
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    if (!SDL_ClaimWindowForGPUDevice(device, window)) {
        std::fprintf(stderr, "Preview: SDL_ClaimWindowForGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    // --- ImGui init ---
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // no imgui.ini
    ImGui::StyleColorsDark();

    ImGui_ImplSDL3_InitForSDLGPU(window);
    ImGui_ImplSDLGPU3_InitInfo gpu_init = {};
    gpu_init.Device = device;
    gpu_init.ColorTargetFormat = SDL_GetGPUSwapchainTextureFormat(device, window);
    ImGui_ImplSDLGPU3_Init(&gpu_init);

    // --- Create shaders and pipeline (same as show_preview) ---
    SDL_GPUShader* vert_shader = create_shader(
        device, SDL_GPU_SHADERSTAGE_VERTEX,
        preview_vert_spv, preview_vert_spv_len,
        0, 1);
    SDL_GPUShader* frag_shader = create_shader(
        device, SDL_GPU_SHADERSTAGE_FRAGMENT,
        preview_frag_spv, preview_frag_spv_len,
        1, 1);  // 1 sampler, 1 uniform buffer (ZoneHighlight)
    if (!vert_shader || !frag_shader) {
        std::fprintf(stderr, "Preview: shader creation failed: %s\n",
                     SDL_GetError());
        if (vert_shader) SDL_ReleaseGPUShader(device, vert_shader);
        if (frag_shader) SDL_ReleaseGPUShader(device, frag_shader);
        ImGui_ImplSDLGPU3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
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
    ct_desc.format = SDL_GetGPUSwapchainTextureFormat(device, window);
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

    SDL_GPUGraphicsPipeline* pipeline =
        SDL_CreateGPUGraphicsPipeline(device, &pipe_info);
    SDL_ReleaseGPUShader(device, vert_shader);
    SDL_ReleaseGPUShader(device, frag_shader);

    if (!pipeline) {
        std::fprintf(stderr, "Preview: pipeline creation failed: %s\n",
                     SDL_GetError());
        ImGui_ImplSDLGPU3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    // --- Create texture ---
    SDL_GPUTextureCreateInfo tex_info = {};
    tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    tex_info.width = scene.width;
    tex_info.height = scene.height;
    tex_info.layer_count_or_depth = 1;
    tex_info.num_levels = 1;

    SDL_GPUTexture* texture = SDL_CreateGPUTexture(device, &tex_info);
    if (!texture) {
        std::fprintf(stderr, "Preview: texture creation failed: %s\n",
                     SDL_GetError());
        SDL_ReleaseGPUGraphicsPipeline(device, pipeline);
        ImGui_ImplSDLGPU3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    // --- Persistent transfer buffer for re-upload on slider change ---
    size_t tex_bytes = static_cast<size_t>(scene.width) * scene.height * sizeof(float);
    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = static_cast<Uint32>(tex_bytes);
    SDL_GPUTransferBuffer* reup_tbuf = SDL_CreateGPUTransferBuffer(device, &tbuf_info);

    // --- Upload vertex buffer ---
    static constexpr float quad_verts[] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f,
    };

    SDL_GPUBufferCreateInfo vbuf_create = {};
    vbuf_create.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    vbuf_create.size = sizeof(quad_verts);
    SDL_GPUBuffer* vertex_buffer = SDL_CreateGPUBuffer(device, &vbuf_create);

    SDL_GPUTransferBufferCreateInfo vtbuf_info = {};
    vtbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    vtbuf_info.size = sizeof(quad_verts);
    SDL_GPUTransferBuffer* vtbuf = SDL_CreateGPUTransferBuffer(device, &vtbuf_info);

    void* vmapped = SDL_MapGPUTransferBuffer(device, vtbuf, false);
    std::memcpy(vmapped, quad_verts, sizeof(quad_verts));
    SDL_UnmapGPUTransferBuffer(device, vtbuf);

    SDL_GPUCommandBuffer* upload_cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* vcopy = SDL_BeginGPUCopyPass(upload_cmd);
    SDL_GPUTransferBufferLocation vt_src = {};
    vt_src.transfer_buffer = vtbuf;
    SDL_GPUBufferRegion vb_dst = {};
    vb_dst.buffer = vertex_buffer;
    vb_dst.size = sizeof(quad_verts);
    SDL_UploadToGPUBuffer(vcopy, &vt_src, &vb_dst, false);
    SDL_EndGPUCopyPass(vcopy);
    SDL_SubmitGPUCommandBuffer(upload_cmd);
    SDL_ReleaseGPUTransferBuffer(device, vtbuf);

    // --- Sampler ---
    SDL_GPUSamplerCreateInfo samp_info = {};
    samp_info.min_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.mag_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samp_info.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    SDL_GPUSampler* sampler = SDL_CreateGPUSampler(device, &samp_info);

    // --- View state ---
    ViewState view;
    view.img_w = scene.width;
    view.img_h = scene.height;
    view.orientation = orientation;
    view.win_w = init_w;
    view.win_h = init_h;
    view.reset();

    // --- Interactive state ---
    float ev_slider  = 0.0f;
    bool  dirty      = true;
    bool  zone_highlight_enabled = false;
    int   hovered_zone = -1;
    MonoImage working;

    // Save original state for reset
    ToneCurve original_curve = dp.base_curve;
    ParametricAdjust original_parametric = dp.parametric;
    float original_contrast = dp.contrast;

    // Curve display LUTs
    constexpr int CURVE_LUT_SIZE = 256;
    float curve_lut[CURVE_LUT_SIZE];   // effective curve (base + parametric + contrast)
    float base_lut[CURVE_LUT_SIZE];    // base curve only
    bool curve_lut_dirty = true;

    // Histogram state
    constexpr int HIST_BINS = 200;
    float hist[HIST_BINS] = {};
    bool hist_dirty = true;

    // Drag dampening state
    float drag_start_y = 0.0f;
    float drag_start_out = 0.0f;
    float drag_start_x = 0.0f;
    float drag_start_in = 0.0f;

    bool running = true;
    bool panning = false;
    int dragging_point = -1;

    while (running) {
        // 1. Reprocess if dirty
        if (dirty) {
            working = scene;  // reset to scene-referred
            apply_display_chain(working, dp, ev_slider);

            void* mapped = SDL_MapGPUTransferBuffer(device, reup_tbuf, false);
            std::memcpy(mapped, working.data.data(), tex_bytes);
            SDL_UnmapGPUTransferBuffer(device, reup_tbuf);

            SDL_GPUCommandBuffer* copy_cmd = SDL_AcquireGPUCommandBuffer(device);
            SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(copy_cmd);

            SDL_GPUTextureTransferInfo tsrc = {};
            tsrc.transfer_buffer = reup_tbuf;
            tsrc.pixels_per_row = scene.width;
            tsrc.rows_per_layer = scene.height;

            SDL_GPUTextureRegion tdst = {};
            tdst.texture = texture;
            tdst.w = scene.width;
            tdst.h = scene.height;
            tdst.d = 1;

            SDL_UploadToGPUTexture(cp, &tsrc, &tdst, true);
            SDL_EndGPUCopyPass(cp);
            SDL_SubmitGPUCommandBuffer(copy_cmd);

            dirty = false;
        }

        // 1b. Recompute histogram if needed
        if (hist_dirty) {
            std::memset(hist, 0, sizeof(hist));

            float total_gain = dp.base_gain * std::pow(2.0f, ev_slider);
            float inv_wl = total_gain / scene.white_level;

            for (int i = 0; i < scene.width * scene.height; ++i) {
                float val = std::clamp(scene.data[i] * inv_wl, 0.0f, 1.0f);
                float sx = log_to_screen(val, 1.0f);  // normalised [0,1]
                int bin = std::clamp(static_cast<int>(sx * HIST_BINS), 0, HIST_BINS - 1);
                hist[bin] += 1.0f;
            }

            // Log-scale and normalise to [0, 1]
            float max_val = 0.0f;
            for (int i = 0; i < HIST_BINS; ++i) {
                hist[i] = std::log1p(hist[i]);
                max_val = std::max(max_val, hist[i]);
            }
            if (max_val > 0.0f)
                for (int i = 0; i < HIST_BINS; ++i)
                    hist[i] /= max_val;

            hist_dirty = false;
        }

        // 2. Poll events
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            ImGui_ImplSDL3_ProcessEvent(&ev);

            switch (ev.type) {
            case SDL_EVENT_QUIT:
                running = false;
                break;

            case SDL_EVENT_KEY_DOWN:
                if (!io.WantCaptureKeyboard) {
                    if (ev.key.key == SDLK_ESCAPE || ev.key.key == SDLK_Q)
                        running = false;
                    else if (ev.key.key == SDLK_0 || ev.key.key == SDLK_HOME)
                        view.reset();
                }
                break;

            case SDL_EVENT_WINDOW_RESIZED:
                view.win_w = ev.window.data1;
                view.win_h = ev.window.data2;
                view.compute_fit();
                view.zoom = std::max(view.zoom, view.fit_zoom);
                view.clamp_pan();
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                if (!io.WantCaptureMouse) {
                    float mx, my;
                    SDL_GetMouseState(&mx, &my);
                    bool shift = (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
                    if (shift) {
                        // Region adjustment: read pixel under cursor
                        int col, row;
                        if (screen_to_image_pixel(view, mx, my, col, row)) {
                            float scene_val = scene.data[row * scene.width + col];
                            float total_gain = dp.base_gain * std::pow(2.0f, ev_slider);
                            float exposed = scene_val * total_gain / scene.white_level;
                            int region = value_to_region(exposed);
                            dp.parametric[region] += 0.005f * ev.wheel.y;
                            dp.parametric[region] = std::clamp(dp.parametric[region], -0.15f, 0.15f);
                            dirty = true;
                            curve_lut_dirty = true;
                            hist_dirty = true;
                        }
                    } else {
                        float factor = (ev.wheel.y > 0) ? 1.15f : (1.0f / 1.15f);
                        view.zoom_at(mx, my, factor);
                    }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT)
                    panning = true;
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (ev.button.button == SDL_BUTTON_LEFT)
                    panning = false;
                break;

            case SDL_EVENT_MOUSE_MOTION:
                if (panning && !io.WantCaptureMouse)
                    view.pan(ev.motion.xrel, ev.motion.yrel);
                break;
            }
        }

        // 3. Build ImGui frame
        ImGui_ImplSDLGPU3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        // Unified Develop panel
        {
            ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2(340, 520), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSizeConstraints(ImVec2(280, 380), ImVec2(800, 2000));
            ImGui::SetNextWindowBgAlpha(0.85f);

            ImGui::Begin("Develop", nullptr, ImGuiWindowFlags_NoScrollbar);

            // Compute slider width: leave room for the longest label
            float label_w = ImGui::CalcTextSize("Highlights").x
                          + ImGui::GetStyle().ItemInnerSpacing.x;
            float slider_w = ImGui::GetContentRegionAvail().x - label_w;

            // EV slider
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("EV", &ev_slider, -2.5f, 2.5f, "%+.2f")) {
                dirty = true;
                hist_dirty = true;
            }

            // Contrast slider
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("Contrast", &dp.contrast, -1.0f, 1.0f, "%+.2f")) {
                dirty = true;
                curve_lut_dirty = true;
            }

            ImGui::Separator();

            // Parametric region sliders
            ImGui::Text("Parametric");
            for (int r = 0; r < raw_mono::NUM_REGIONS; ++r) {
                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat(raw_mono::region_labels[r],
                        &dp.parametric[r], -0.15f, 0.15f, "%+.3f")) {
                    dirty = true;
                    curve_lut_dirty = true;
                }
            }

            if (ImGui::Button("Reset")) {
                dp.base_curve = original_curve;
                dp.parametric = original_parametric;
                dp.contrast = original_contrast;
                ev_slider = 0.0f;
                dirty = true;
                curve_lut_dirty = true;
                hist_dirty = true;
            }

            ImGui::Separator();
            ImGui::Checkbox("Highlight zones", &zone_highlight_enabled);

            hovered_zone = -1;

            // Rebuild curve LUTs if needed
            if (curve_lut_dirty) {
                // Base curve LUT (bright white line)
                build_display_lut(base_lut, CURVE_LUT_SIZE, dp.base_curve,
                                  dp.black_point, dp.white_point);
                // Effective curve = base + region offsets + contrast
                std::memcpy(curve_lut, base_lut, sizeof(curve_lut));
                apply_region_offsets_to_lut(curve_lut, CURVE_LUT_SIZE, dp.parametric);
                apply_contrast_to_lut(curve_lut, CURVE_LUT_SIZE, dp.contrast);
                curve_lut_dirty = false;
            }

            // Dynamic curve canvas — fills remaining space
            ImVec2 avail = ImGui::GetContentRegionAvail();
            float curve_w = std::max(avail.x, 150.0f);
            float curve_h = std::max(avail.y - 4.0f, 150.0f);

            ImVec2 canvas_pos = ImGui::GetCursorScreenPos();
            ImDrawList* draw_list = ImGui::GetWindowDrawList();

            // Background
            draw_list->AddRectFilled(
                canvas_pos,
                ImVec2(canvas_pos.x + curve_w, canvas_pos.y + curve_h),
                IM_COL32(30, 30, 30, 220));

            // Histogram bars (behind everything)
            {
                float hist_height = curve_h * 0.65f;
                float bin_w = curve_w / HIST_BINS;
                for (int b = 0; b < HIST_BINS; ++b) {
                    if (hist[b] < 0.001f) continue;
                    float x0 = canvas_pos.x + b * bin_w;
                    float x1 = x0 + bin_w;
                    float bar_h = hist[b] * hist_height;
                    float y0 = canvas_pos.y + curve_h - bar_h;
                    float y1 = canvas_pos.y + curve_h;
                    draw_list->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1),
                                             IM_COL32(80, 100, 120, 100));
                }
            }

            // Zone boundary lines + labels (skip VIII, IX — too cramped)
            for (int z = 0; z <= 10; ++z) {
                if (z == 8 || z == 9) continue;
                float zx = canvas_pos.x + log_to_screen(zone_inputs[z], curve_w);
                if (zx < canvas_pos.x || zx > canvas_pos.x + curve_w) continue;

                ImU32 line_col = (z == 5)
                    ? IM_COL32(180, 160, 100, 160)   // Zone V: brighter
                    : IM_COL32(100, 100, 100, 100);
                float thickness = (z == 5) ? 1.5f : 1.0f;

                draw_list->AddLine(ImVec2(zx, canvas_pos.y),
                                   ImVec2(zx, canvas_pos.y + curve_h),
                                   line_col, thickness);

                // Label at bottom
                ImVec2 text_size = ImGui::CalcTextSize(zone_labels[z]);
                draw_list->AddText(ImVec2(zx - text_size.x * 0.5f,
                                          canvas_pos.y + curve_h - text_size.y - 2),
                                   IM_COL32(140, 140, 140, 180),
                                   zone_labels[z]);
            }

            // 4×4 reference grid
            for (int g = 1; g < 4; ++g) {
                float gx = canvas_pos.x + curve_w * g / 4.0f;
                float gy = canvas_pos.y + curve_h * g / 4.0f;
                draw_list->AddLine({gx, canvas_pos.y}, {gx, canvas_pos.y + curve_h},
                                   IM_COL32(60, 60, 60, 100));
                draw_list->AddLine({canvas_pos.x, gy}, {canvas_pos.x + curve_w, gy},
                                   IM_COL32(60, 60, 60, 100));
            }

            // Log-scaled identity reference curve
            for (int i = 1; i <= 64; ++i) {
                float lin0 = static_cast<float>(i - 1) / 64.0f;
                float lin1 = static_cast<float>(i) / 64.0f;
                float sx0 = canvas_pos.x + log_to_screen(lin0, curve_w);
                float sy0 = canvas_pos.y + curve_h - lin0 * curve_h;
                float sx1 = canvas_pos.x + log_to_screen(lin1, curve_w);
                float sy1 = canvas_pos.y + curve_h - lin1 * curve_h;
                draw_list->AddLine(ImVec2(sx0, sy0), ImVec2(sx1, sy1),
                                   IM_COL32(80, 80, 80, 128));
            }

            // Effective curve (faint overlay)
            for (int i = 1; i < CURVE_LUT_SIZE; ++i) {
                float lin0 = static_cast<float>(i - 1) / (CURVE_LUT_SIZE - 1);
                float lin1 = static_cast<float>(i) / (CURVE_LUT_SIZE - 1);
                float x0 = canvas_pos.x + log_to_screen(lin0, curve_w);
                float y0 = canvas_pos.y + curve_h - curve_lut[i - 1] * curve_h;
                float x1 = canvas_pos.x + log_to_screen(lin1, curve_w);
                float y1 = canvas_pos.y + curve_h - curve_lut[i] * curve_h;
                draw_list->AddLine(ImVec2(x0, y0), ImVec2(x1, y1),
                                   IM_COL32(150, 150, 150, 80));
            }

            // Base curve (bright — what the user is editing)
            for (int i = 1; i < CURVE_LUT_SIZE; ++i) {
                float lin0 = static_cast<float>(i - 1) / (CURVE_LUT_SIZE - 1);
                float lin1 = static_cast<float>(i) / (CURVE_LUT_SIZE - 1);
                float x0 = canvas_pos.x + log_to_screen(lin0, curve_w);
                float y0 = canvas_pos.y + curve_h - base_lut[i - 1] * curve_h;
                float x1 = canvas_pos.x + log_to_screen(lin1, curve_w);
                float y1 = canvas_pos.y + curve_h - base_lut[i] * curve_h;
                draw_list->AddLine(ImVec2(x0, y0), ImVec2(x1, y1),
                                   IM_COL32(220, 220, 220, 255), 1.5f);
            }

            // Control points (from base curve)
            for (int i = 0; i < dp.base_curve.num_points; ++i) {
                float px = canvas_pos.x + log_to_screen(dp.base_curve.points[i].input, curve_w);
                float py = canvas_pos.y + curve_h - dp.base_curve.points[i].output * curve_h;
                float radius = (i == dragging_point) ? 5.0f : 3.0f;
                ImU32 pt_color = (i == dragging_point)
                    ? IM_COL32(255, 230, 120, 255) : IM_COL32(255, 200, 80, 220);
                draw_list->AddCircleFilled(ImVec2(px, py), radius, pt_color);

                // Zone highlight on hover
                if (zone_highlight_enabled) {
                    float hmx = io.MousePos.x, hmy = io.MousePos.y;
                    float dx = hmx - px, dy = hmy - py;
                    if (dx * dx + dy * dy < 64.0f) {
                        hovered_zone = i;
                    }
                }
            }

            // Reserve space and capture mouse input
            ImGui::InvisibleButton("##curve", ImVec2(curve_w, curve_h));
            bool curve_hovered = ImGui::IsItemHovered();

            // Interactive curve point editing
            {
                float cmx = io.MousePos.x - canvas_pos.x;
                float cmy = io.MousePos.y - canvas_pos.y;

                // Double-click: add new point (not near existing)
                if (curve_hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    bool near_existing = false;
                    for (int i = 0; i < dp.base_curve.num_points; ++i) {
                        float cpx = log_to_screen(dp.base_curve.points[i].input, curve_w);
                        float cpy = curve_h - dp.base_curve.points[i].output * curve_h;
                        float dx = cmx - cpx, dy = cmy - cpy;
                        if (dx * dx + dy * dy < 64.0f) { near_existing = true; break; }
                    }
                    if (!near_existing && dp.base_curve.num_points < ToneCurve::MAX_POINTS) {
                        float new_input = screen_to_linear(cmx, curve_w);
                        float new_output = 1.0f - std::clamp(cmy / curve_h, 0.0f, 1.0f);
                        int pos = 0;
                        while (pos < dp.base_curve.num_points &&
                               dp.base_curve.points[pos].input < new_input)
                            ++pos;
                        for (int j = dp.base_curve.num_points; j > pos; --j)
                            dp.base_curve.points[j] = dp.base_curve.points[j - 1];
                        dp.base_curve.points[pos] = {new_input, new_output};
                        dp.base_curve.num_points++;
                        dirty = true;
                        curve_lut_dirty = true;
                    }
                }
                // Single click: start drag if near a control point
                else if (curve_hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    float best_dist = 64.0f;
                    int best_idx = -1;
                    for (int i = 0; i < dp.base_curve.num_points; ++i) {
                        float cpx = log_to_screen(dp.base_curve.points[i].input, curve_w);
                        float cpy = curve_h - dp.base_curve.points[i].output * curve_h;
                        float dx = cmx - cpx, dy = cmy - cpy;
                        float d2 = dx * dx + dy * dy;
                        if (d2 < best_dist) { best_dist = d2; best_idx = i; }
                    }
                    if (best_idx >= 0) {
                        dragging_point = best_idx;
                        drag_start_y = cmy;
                        drag_start_out = dp.base_curve.points[best_idx].output;
                        drag_start_x = cmx;
                        drag_start_in = dp.base_curve.points[best_idx].input;
                    }
                }

                // Drag: dampened delta-based update
                constexpr float DAMPEN = 0.4f;
                if (dragging_point >= 0 && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                    float delta_y = -(cmy - drag_start_y) / curve_h * DAMPEN;
                    float new_output = std::clamp(drag_start_out + delta_y, 0.0f, 1.0f);
                    dp.base_curve.points[dragging_point].output = new_output;

                    // Horizontal drag for non-endpoints
                    if (dragging_point > 0 &&
                        dragging_point < dp.base_curve.num_points - 1) {
                        float delta_x = (cmx - drag_start_x);
                        float new_input = screen_to_linear(
                            log_to_screen(drag_start_in, curve_w) + delta_x * DAMPEN,
                            curve_w);
                        float min_in = dp.base_curve.points[dragging_point - 1].input + 0.001f;
                        float max_in = dp.base_curve.points[dragging_point + 1].input - 0.001f;
                        dp.base_curve.points[dragging_point].input =
                            std::clamp(new_input, min_in, max_in);
                    }

                    // Enforce monotonicity with neighbours
                    if (dragging_point > 0)
                        dp.base_curve.points[dragging_point].output = std::max(
                            dp.base_curve.points[dragging_point].output,
                            dp.base_curve.points[dragging_point - 1].output);
                    if (dragging_point < dp.base_curve.num_points - 1)
                        dp.base_curve.points[dragging_point].output = std::min(
                            dp.base_curve.points[dragging_point].output,
                            dp.base_curve.points[dragging_point + 1].output);

                    dirty = true;
                    curve_lut_dirty = true;
                }

                // Mouse up: end drag
                if (dragging_point >= 0 && ImGui::IsMouseReleased(ImGuiMouseButton_Left))
                    dragging_point = -1;

                // Right-click: remove non-endpoint point
                if (curve_hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                    float best_dist = 64.0f;
                    int best_idx = -1;
                    for (int i = 1; i < dp.base_curve.num_points - 1; ++i) {
                        float cpx = log_to_screen(dp.base_curve.points[i].input, curve_w);
                        float cpy = curve_h - dp.base_curve.points[i].output * curve_h;
                        float dx = cmx - cpx, dy = cmy - cpy;
                        float d2 = dx * dx + dy * dy;
                        if (d2 < best_dist) { best_dist = d2; best_idx = i; }
                    }
                    if (best_idx > 0 && best_idx < dp.base_curve.num_points - 1) {
                        for (int j = best_idx; j < dp.base_curve.num_points - 1; ++j)
                            dp.base_curve.points[j] = dp.base_curve.points[j + 1];
                        dp.base_curve.num_points--;
                        dirty = true;
                        curve_lut_dirty = true;
                    }
                }
            }

            ImGui::End();
        }

        // Cursor readout tooltip (when hovering over image, not ImGui)
        if (!io.WantCaptureMouse) {
            float mx = io.MousePos.x, my = io.MousePos.y;
            int col, row;
            if (screen_to_image_pixel(view, mx, my, col, row)) {
                float scene_val = scene.data[row * scene.width + col];
                float total_gain = dp.base_gain * std::pow(2.0f, ev_slider);
                float exposed = std::clamp(scene_val * total_gain / scene.white_level,
                                           0.0f, 1.0f);
                int region = value_to_region(exposed);
                ImGui::SetNextWindowBgAlpha(0.7f);
                ImGui::BeginTooltip();
                ImGui::Text("%.1f%%  %s", exposed * 100.0f,
                            raw_mono::region_labels[region]);
                ImGui::TextDisabled("Shift+scroll to adjust");
                ImGui::EndTooltip();
            }
        }

        ImGui::Render();
        ImDrawData* draw_data = ImGui::GetDrawData();

        // 4. Acquire swapchain
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
        if (!cmd) continue;

        SDL_GPUTexture* swapchain = nullptr;
        Uint32 sc_w, sc_h;
        if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window,
                                                    &swapchain, &sc_w, &sc_h)) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        if (!swapchain) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }

        // 5. PrepareDrawData BEFORE render pass
        ImGui_ImplSDLGPU3_PrepareDrawData(draw_data, cmd);

        // 6. Push uniforms
        UVParams uv = compute_uv(view);
        SDL_PushGPUVertexUniformData(cmd, 0, &uv, sizeof(uv));

        // 7. Render pass
        SDL_GPUColorTargetInfo ct = {};
        ct.texture = swapchain;
        ct.load_op = SDL_GPU_LOADOP_CLEAR;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        ct.clear_color = {0.18f, 0.18f, 0.18f, 1.0f};

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);

        // Draw image quad
        SDL_BindGPUGraphicsPipeline(pass, pipeline);

        SDL_GPUBufferBinding vb_bind = {};
        vb_bind.buffer = vertex_buffer;
        SDL_BindGPUVertexBuffers(pass, 0, &vb_bind, 1);

        SDL_GPUTextureSamplerBinding ts_bind = {};
        ts_bind.texture = texture;
        ts_bind.sampler = sampler;
        SDL_BindGPUFragmentSamplers(pass, 0, &ts_bind, 1);

        ZoneHighlightParams zh = {};
        if (zone_highlight_enabled && hovered_zone >= 0) {
            if (hovered_zone < dp.base_curve.num_points) {
                // Look up effective output from curve_lut at control point input
                float in_lo = dp.base_curve.points[hovered_zone].input;
                int idx_lo = std::clamp(static_cast<int>(in_lo * (CURVE_LUT_SIZE - 1)),
                                        0, CURVE_LUT_SIZE - 1);
                zh.zone_lo = curve_lut[idx_lo];
                if (hovered_zone < dp.base_curve.num_points - 1) {
                    float in_hi = dp.base_curve.points[hovered_zone + 1].input;
                    int idx_hi = std::clamp(static_cast<int>(in_hi * (CURVE_LUT_SIZE - 1)),
                                            0, CURVE_LUT_SIZE - 1);
                    zh.zone_hi = curve_lut[idx_hi];
                } else {
                    zh.zone_hi = 1.001f;
                }
                zh.enabled = 1.0f;
            }
        }
        SDL_PushGPUFragmentUniformData(cmd, 0, &zh, sizeof(zh));

        SDL_DrawGPUPrimitives(pass, 4, 1, 0, 0);

        // Draw ImGui overlay
        ImGui_ImplSDLGPU3_RenderDrawData(draw_data, cmd, pass, nullptr);

        SDL_EndGPURenderPass(pass);
        SDL_SubmitGPUCommandBuffer(cmd);
    }

    // --- Cleanup ---
    ImGui_ImplSDLGPU3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();

    SDL_ReleaseGPUTransferBuffer(device, reup_tbuf);
    SDL_ReleaseGPUSampler(device, sampler);
    SDL_ReleaseGPUBuffer(device, vertex_buffer);
    SDL_ReleaseGPUTexture(device, texture);
    SDL_ReleaseGPUGraphicsPipeline(device, pipeline);
    SDL_ReleaseWindowFromGPUDevice(device, window);
    SDL_DestroyWindow(window);
    SDL_DestroyGPUDevice(device);
    SDL_Quit();
    return ev_slider;
}

} // namespace raw_mono

#else // !HAS_PREVIEW

#include "display_processing.h"

namespace raw_mono {

bool show_preview(const MonoImage&, const char*, int)
{
    std::fprintf(stderr, "Preview: not available (built without SDL3).\n");
    return false;
}

float show_preview_interactive(const MonoImage&, DisplayParams&, const char*, int)
{
    std::fprintf(stderr, "Preview: not available (built without SDL3).\n");
    return 0.0f;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
