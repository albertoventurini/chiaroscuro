# Idea: GUI Architecture for Zone System Tone Mapping

## Requirements

A minimal interactive viewer that:
- Displays the current image using GPU acceleration (including Intel iGPUs)
- Allows the user to click on the image to place zones (III, V, VII, etc.)
- Updates the preview instantly when a zone placement changes
- Supports zoom and pan
- Saves the final JPEG

Future extensions: crop, rotate, masking (dodge/burn), local contrast.

## Toolkit Choice: SDL3 + Dear ImGui + OpenGL 3.3

### What existing RAW editors use

- **darktable:** GTK3 for widgets, Cairo (CPU blitting) for image display, OpenCL
  for GPU-accelerated *processing*. No OpenGL for the image canvas.
- **RawTherapee:** GTK3 + Cairo, pure CPU. No GPU acceleration at all.
- **Lightroom:** Proprietary custom UI (Lua over C++), not Qt or GTK. Uses
  OpenGL/Metal/DirectX for display.
- **FastRawViewer:** OpenGL/DirectX for GPU-accelerated rendering. All
  exposure/contrast adjustments run as GPU operations. 6-8 fps on 36MP RAWs.

### Options evaluated

| Criterion              | SDL3 + ImGui   | Qt6            | GTK4 + GtkGLArea | Tauri          |
|------------------------|----------------|----------------|-------------------|----------------|
| GPU image display      | Direct OpenGL  | QOpenGLWidget  | GtkGLArea         | Webview (slow) |
| Intel iGPU             | OpenGL 3.3     | OpenGL 3.3     | OpenGL 3.2+       | WebGL          |
| Wayland + X11          | Excellent      | Good           | Excellent         | System webview |
| Dependency footprint   | Very small     | Large (50-100MB)| Medium-large     | Medium         |
| C++ integration        | Native         | Native (+ MOC) | C API (verbose)   | Requires Rust  |
| Build complexity       | Add .cpp files | MOC + Qt macros| pkg-config        | Cargo + npm    |

### Why SDL3 + ImGui

Dear ImGui is a pure rendering library — it takes input events and produces
vertex buffers for widgets (buttons, sliders, image display). It does not create
windows or talk to the OS. It needs two things underneath:

1. **Platform backend** — creates an OS window, sets up an OpenGL context, and
   delivers keyboard/mouse events. This is what SDL3 provides.
2. **Renderer backend** — submits ImGui's draw lists to the GPU. ImGui ships
   `imgui_impl_opengl3.cpp` for this.

ImGui ships ready-made backend pairs: `imgui_impl_sdl3.cpp` +
`imgui_impl_opengl3.cpp`.

Why SDL3 specifically (vs GLFW, the other common choice):
- SDL3 defaults to Wayland when available, with X11 fallback. GLFW's Wayland
  support has historically lagged.
- SDL3 includes SDL_GPU, a cross-platform GPU abstraction over Vulkan/Metal/DX12,
  useful if we ever outgrow OpenGL 3.3.
- SDL3 dramatically improved HiDPI support over SDL2.

Summary:
- **Minimal deps:** ImGui is ~6 .cpp files compiled into the binary (~300KB).
  SDL3 is a single shared library. OpenGL 3.3 is available on any GPU with
  drivers from the last 12 years.
- **Direct GPU control:** `glTexImage2D` uploads the float32 scene buffer, a
  fragment shader applies the tone curve, `ImGui::Image()` displays it.
- **C++ native:** No FFI, no MOC, no separate build system.
- **Proven:** tacentview, and many other image tools built on ImGui + OpenGL.

### Why not Tauri

Tauri works (RapidRAW proves it) but is a poor fit for this project:
- **Language mismatch.** raw-mono is C++; Tauri is Rust. Every pipeline stage
  needs FFI bindings.
- **IPC bottleneck.** GPU textures cannot render directly into the webview. Image
  data must be encoded, serialized over IPC, and decoded. ~200ms per update,
  which kills the real-time zone picker interaction.
- **RapidRAW was designed around Tauri from day one** with its entire pipeline in
  Rust + WGSL shaders. Wrapping an existing C++ pipeline is a different problem.

### Dependencies to add

- **SDL3** — `pkg_check_modules(SDL3 sdl3)` or build from source
- **Dear ImGui** — vendored into `src/imgui/` (MIT license)
- **OpenGL 3.3** — system driver, no library to add
- **tinyfiledialogs** or **nativefiledialog** — single .c file for save/open
  dialogs (optional)

## Core Architecture: Non-Destructive Editing with GPU Preview

### The pixel array is never modified

The original scene-referred float32 buffer produced by the upstream pipeline
(RAW -> denoise -> fuse -> sharpen -> MonoImage) is uploaded to the GPU once as
a texture and never touched again.

All edits are stored as a small parameter struct:

```cpp
struct EditState {
    std::vector<ZonePlacement> zones;  // e.g. {III, 1200}, {V, 5000}
    Rect crop;                         // scene pixel coordinates
    float rotation_degrees;
    std::vector<MaskLayer> masks;      // dodge/burn
};
```

This is the same paradigm used by Lightroom (catalog/.xmp), darktable (database/
.xmp), and RawTherapee (.pp3 sidecars). None of them modify pixel data
interactively.

### GPU as real-time function evaluator

The GPU evaluates one function for every pixel, 60 times per second:

```
display_pixel = f(scene_pixel, EditState)
```

The fragment shader implements `f`. The EditState is passed as uniforms and small
textures (1D tone LUT, 2D mask texture). When the user changes anything, the
inputs update and the GPU re-evaluates — typically in under 3ms for a full frame.

### What the GPU handles

**Pixel-independent operations** (each output pixel depends only on the same
input pixel plus parameters). Essentially free:
- Tone mapping / exposure / contrast (1D LUT lookup)
- Zone placements (recompute spline -> update LUT, microseconds)
- Dodge/burn (mask texture lookup)
- Crop (UV coordinate change)
- Rotate (2x2 matrix in vertex shader)
- Film grain (noise texture + blend)
- Vignetting

**Spatially-dependent operations** (each output pixel reads neighbors). Still
GPU-friendly via multi-pass rendering or compute shaders:
- Local contrast / clarity (Gaussian blur pyramid)
- Unsharp mask
- Bilateral filter

**Globally-dependent operations** (need to read the entire image). Require
compute shaders with parallel reduction, or CPU readback:
- Histogram computation
- Auto-exposure statistics

### Preview vs export: one code path, no duplication

Both preview and export use the same GPU shaders:

```
Preview:  GPU renders EditState -> screen
Export:   GPU renders EditState -> offscreen FBO -> glReadPixels -> JPEG
```

No need to reimplement crop/rotate/tone mapping on the CPU. The shader is the
single source of truth for the display-referred transform. A CPU fallback for
headless batch export is a future concern, not a first-version requirement.

### Undo is state history, not inverse operations

There are no "inverse shaders." Undo is reverting the EditState to a previous
snapshot:

```cpp
std::vector<EditState> history;
int current = 0;

void undo() {
    if (current > 0) {
        current--;
        update_gpu_preview(history[current]);
    }
}
```

Each EditState snapshot is ~200 bytes. 10,000 undo steps fit in 2MB.

## Zone Picker Interaction Model

```
User clicks on image
    |
    v
Read scene-referred value at click position (from float32 texture)
    |
    v
User selects zone (III, V, VII, etc.)
    |
    v
Add constraint: (scene_value, zone_display_value) to EditState
    |
    v
Recompute monotonic spline from all zone placements (CPU, microseconds)
    |
    v
Upload new 1D LUT texture to GPU (microseconds)
    |
    v
Next frame renders with updated tone curve (~3ms)
```

Total latency from click to updated display: under 20ms (one frame).

## Pipeline Split

```
SLOW (once per image, CPU):           FAST (interactive, GPU):
  RAW import                            Exposure (uniform multiply)
  Black subtraction                     Tone curve (1D LUT)
  Denoise (BM3D, ~60s)                 Zone placements (LUT update)
  Fusion -> MonoImage                   Dodge/burn (mask texture)
  Sharpening (RL)                       Crop/rotate (UV transform)
                                        Grain (noise texture)
                                        Zoom/pan (viewport)
```

Everything on the left produces a scene-referred float32 buffer. Everything on
the right is a shader parameter or texture update.
