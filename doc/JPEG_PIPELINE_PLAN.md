# JPEG Pipeline — Implementation Plan

Extends the existing raw_monochrome DNG pipeline (stages 1–7) with display-referred
processing and JPEG output. Produces ready-to-view monochrome images with film-inspired
looks, configurable per-image or via presets.

---

## 1. Architecture Overview

### Pipeline Extension

The existing pipeline produces a `MonoImage` (linear, scene-referred, single-channel
float). The JPEG pipeline adds stages 8–19 on top:

```
 Existing pipeline (stages 1-7)
 ──────────────────────────────────
  RAW file
    │
    ▼
  1. RAW Import (LibRaw)                    → RawImage
  2. Linearisation                          → (in-place on RawImage)
  3. Black Level Subtraction                → ProcessingBuffer (float Bayer)
  4. Channel Normalisation                  → (in-place)
  5. Virtual Colour Filter                  → (in-place)
  6. Bayer-to-Mono                          → MonoImage (linear float)

 New JPEG pipeline (stages 7-19)
 ──────────────────────────────────
    │
    ▼
  7. Exposure Compensation                  → (in-place, linear multiply)
  8. Auto Levels (optional)                 → (in-place, histogram stretch)
  9. Highlight / Shadow Recovery            → (in-place, bilateral-masked)
 10. Capture Sharpening (optional)          → (in-place, USM on linear data)
 11. Tone Curve                             → (in-place, scene→display, THE big step)
                                               [data is now display-referred, 0-1]
 12. Local Contrast / Clarity               → (in-place, large-radius USM)
 13. Creative Sharpening                    → (in-place, USM on display data)
 14. Vignette                               → (in-place, radial falloff)
 15. Film Grain                             → (in-place, luminance-dependent noise)
 16. sRGB Gamma Encoding                    → (in-place, linear→perceptual)
 17. Output Sharpening (optional)           → (in-place, post-resize USM)
 18. JPEG Compression                       → file output
    │
    ▼
  output.jpg
```

**Split toning is deferred.** It converts grayscale to RGB, tripling memory and
complicating every downstream stage. The vast majority of compelling monochrome
images are pure grayscale. Toning can be added in a later phase if desired.

### Key Principle: One Buffer, In-Place

After `bayer_to_mono()` returns a `MonoImage`, all JPEG stages operate in-place on
its `data` vector. No intermediate allocations except temporary buffers for blur
kernels. This keeps memory usage at ~1x image size throughout.


## 2. Data Structures

### 2.1 JpegSettings — All Parameters for Stages 7–18

```cpp
// include/raw_mono/jpeg_pipeline.h

namespace raw_mono {

struct ToneCurve {
    // Hable filmic piecewise power curve
    float toe_strength    = 0.50f;   // 0.0–1.0
    float toe_length      = 0.50f;   // 0.0–1.0
    float shoulder_strength = 0.50f; // 0.0–1.0
    float shoulder_length = 0.50f;   // 0.0–1.0
    float shoulder_angle  = 0.0f;    // 0.0–1.0
    float gamma           = 1.0f;    // output gamma (applied within curve)
};

struct GrainSettings {
    float amount          = 0.0f;    // 0.0 (off) – 1.0 (heavy)
    float size            = 1.0f;    // Gaussian sigma in pixels (0.3–3.0)
    float roughness       = 0.5f;    // 0.0 (smooth/tabular) – 1.0 (clumpy/cubic)
    float response_center = 0.40f;   // luminance where grain peaks (0.0–1.0)
    float response_width  = 0.35f;   // bell-curve width
    uint32_t seed         = 0;       // 0 = random, >0 = reproducible
};

struct VignetteSettings {
    float amount          = 0.0f;    // 0.0 (off), negative = darken, positive = lighten
    float midpoint        = 0.70f;   // radial distance where falloff is half (0.0–1.0)
    float feather         = 0.50f;   // transition smoothness (0.0–1.0)
    float roundness       = 1.0f;    // 1.0 = circle, 0.0 = rectangle
};

struct SharpenSettings {
    float amount          = 0.0f;    // 0.0 = off. USM amount (typically 0.3–2.0)
    float radius          = 1.0f;    // Gaussian sigma in pixels (0.3–5.0)
    float threshold       = 0.0f;    // noise floor (0.0–1.0, scaled from 0-255 convention)
};

struct JpegSettings {
    // Stage 7: Exposure
    float exposure_ev        = 0.0f;    // EV compensation (-5.0 to +5.0)

    // Stage 8: Auto levels
    bool  auto_levels        = false;
    float black_clip_pct     = 0.10f;   // percentile to clip as black (0.01–1.0%)
    float white_clip_pct     = 0.10f;   // percentile to clip as white (0.01–1.0%)

    // Stage 9: Highlight / shadow recovery
    float shadow_recovery    = 0.0f;    // 0 (off) – 100
    float highlight_recovery = 0.0f;    // 0 (off) – 100
    float recovery_radius    = 80.0f;   // bilateral filter radius in pixels (20–200)

    // Stage 10: Capture sharpening
    SharpenSettings capture_sharpen;    // defaults: off (amount=0)

    // Stage 11: Tone curve
    ToneCurve tone_curve;
    float black_point        = 0.0f;    // output black (0.0 = true black, >0 = lifted/faded)
    float white_point        = 1.0f;    // output white (1.0 = full, <1 = subdued highlights)
    float contrast           = 0.0f;    // additional S-curve strength (-1.0 to +1.0)

    // Stage 12: Local contrast / clarity
    float clarity            = 0.0f;    // -1.0 to +1.0
    float clarity_radius     = 60.0f;   // Gaussian sigma for clarity blur (20–100px)

    // Stage 13: Creative sharpening
    SharpenSettings creative_sharpen;   // defaults: off

    // Stage 14: Vignette
    VignetteSettings vignette;

    // Stage 15: Film grain
    GrainSettings grain;

    // Stage 17: Output sharpening
    SharpenSettings output_sharpen;     // defaults: off

    // Stage 18: JPEG output
    int   jpeg_quality       = 92;      // 1–100
    int   resize_width       = 0;       // 0 = no resize, >0 = fit within WxH
    int   resize_height      = 0;
};

} // namespace raw_mono
```

### 2.2 FilmPreset — Named Configuration

```cpp
// include/raw_mono/presets.h

namespace raw_mono {

struct FilmPreset {
    const char* name;              // e.g. "tri-x"
    const char* display_name;      // e.g. "Kodak Tri-X 400"
    const char* description;       // one-liner for --list-presets

    // Channel mixing (virtual colour filter weights, R/G/B)
    float mix_r, mix_g, mix_b;

    // JPEG pipeline settings
    JpegSettings settings;
};

// Built-in presets (defined in presets.cpp)
extern const FilmPreset preset_tri_x;
extern const FilmPreset preset_hp5;
extern const FilmPreset preset_acros;
extern const FilmPreset preset_tmax100;
extern const FilmPreset preset_tmax400;
extern const FilmPreset preset_delta400;
extern const FilmPreset preset_fp4;
extern const FilmPreset preset_pan_f;
extern const FilmPreset preset_fomapan400;
extern const FilmPreset preset_l_monochrome_d;
extern const FilmPreset preset_acros_sim;
extern const FilmPreset preset_leica_mono;
extern const FilmPreset preset_high_contrast;

extern const FilmPreset* const all_presets[];
extern const int num_presets;

const FilmPreset* find_preset(std::string_view name);

} // namespace raw_mono
```

### 2.3 JSON Preset Loading (Phase 2)

Not in the MVP. Built-in presets are compiled constants. JSON loading (via a small
JSON parser — either nlohmann/json or a minimal hand-rolled reader) added later to
allow user-created presets.


## 3. Module Specifications

Each module is a free function operating on `MonoImage` in-place (except JPEG write).
All live in a single translation unit `src/jpeg_pipeline.cpp` with header
`include/raw_mono/jpeg_pipeline.h`.

### 3.1 Exposure Compensation (Stage 7)

```cpp
void apply_exposure(MonoImage& img, float ev);
```

- Linear multiply: `pixel *= 2^ev`
- Operates on scene-referred linear data.
- Does NOT clamp. Values >1.0 are valid (scene-referred headroom). Clipping
  happens at the tone curve stage.
- No-op when `ev == 0.0`.

**Implementation:** Single loop, `std::exp2f(ev)` computed once.

### 3.2 Auto Levels (Stage 8)

```cpp
void auto_levels(MonoImage& img, float black_clip_pct, float white_clip_pct);
```

- Build 65536-bin histogram of pixel values (clip to [0, white_level]).
- Find the value at `black_clip_pct` percentile → `bp`.
- Find the value at `100 - white_clip_pct` percentile → `wp`.
- Rescale: `pixel = (pixel - bp) / (wp - bp)`, clamp to [0, ...].
- Update `white_level` accordingly.
- No-op when `black_clip_pct == 0 && white_clip_pct == 0`.

**Implementation:** Two passes — histogram build, then rescale. ~130 lines.

### 3.3 Highlight / Shadow Recovery (Stage 9)

```cpp
void recover_highlights_shadows(MonoImage& img,
                                float shadow_amount,    // 0-100
                                float highlight_amount, // 0-100
                                float radius);          // bilateral filter radius
```

- Create blurred luminance map using box-blur approximation (3-pass box blur
  approximating Gaussian with the given radius). A true bilateral filter is the
  ideal (prevents halos) but is expensive. Phase 1 uses Gaussian approximation;
  Phase 2 upgrades to fast bilateral.
- Shadow recovery: where `local_avg < 0.5`, lift pixels proportionally.
- Highlight recovery: where `local_avg > 0.5`, compress pixels proportionally.
- Use `smoothstep` transitions to avoid hard boundaries.
- No-op when both amounts are 0.

**Algorithm:**
```
local_avg = gaussian_blur(img, radius)
for each pixel:
    shadow_mask = smoothstep(0.4, 0.0, local_avg)    // 1.0 in deep shadows, 0 above
    highlight_mask = smoothstep(0.6, 1.0, local_avg)  // 1.0 in bright highlights, 0 below
    pixel += (shadow_amount/100) * shadow_mask * (local_avg - pixel) * 0.5
    pixel -= (highlight_amount/100) * highlight_mask * (pixel - local_avg) * 0.5
```

**Gaussian blur implementation** (reused by clarity, grain, sharpening):
```cpp
// Separable Gaussian blur via 3-pass box blur (extended box method)
// Box width = round(sqrt(12 * sigma^2 / 3 + 1))
// Three horizontal passes + three vertical passes = 6 passes total
// Quality: visually indistinguishable from true Gaussian for sigma > 3
void gaussian_blur(const float* src, float* dst, int w, int h, float sigma);
```

This is the single most important utility function. It's used by:
- Highlight/shadow recovery (radius 20–200px)
- Clarity (radius 20–100px)
- Sharpening (radius 0.5–5px)
- Grain spatial correlation (radius 0.3–3px)

For small sigma (<3), the box-blur approximation degrades. Use a direct separable
Gaussian convolution with a truncated kernel (radius = ceil(3 * sigma)) for these
cases.

**Implementation strategy:**
```cpp
// Internal: choose between direct convolution (small sigma) and box-blur
// approximation (large sigma). Caller doesn't need to know.
void gaussian_blur(const float* src, float* dst, int w, int h, float sigma);

// Horizontal pass of direct Gaussian convolution
void gaussian_blur_h(const float* src, float* dst, int w, int h,
                     const float* kernel, int radius);

// Vertical pass
void gaussian_blur_v(const float* src, float* dst, int w, int h,
                     const float* kernel, int radius);

// Horizontal pass of box blur (running sum)
void box_blur_h(const float* src, float* dst, int w, int h, int box_r);

// Vertical pass of box blur
void box_blur_v(const float* src, float* dst, int w, int h, int box_r);
```

Allocations: one temporary buffer of `w * h` floats for the intermediate result
between horizontal and vertical passes. Allocated once and reused across all
blur operations in the pipeline.

### 3.4 Capture Sharpening (Stage 10)

```cpp
void sharpen(MonoImage& img, const SharpenSettings& s);
```

- Unsharp mask: `output = pixel + amount * (pixel - blur(pixel, radius))`
- Threshold: only apply where `|pixel - blur| > threshold` (suppresses noise
  sharpening).
- Operates on linear data (before tone curve).
- No-op when `amount == 0`.

Same function is reused for stages 13 (creative) and 17 (output). The
`SharpenSettings` struct provides different parameters for each use.

### 3.5 Tone Curve (Stage 11) — The Core Module

```cpp
void apply_tone_curve(MonoImage& img, const ToneCurve& curve,
                      float black_point, float white_point, float contrast);
```

**This is the single most important module.** It maps scene-referred linear data
to display-referred [0, 1] data. After this, the image looks like a photograph.

**Implementation: Hable Filmic Piecewise Power Curves**

John Hable's algorithm (CC0 licensed, from filmicworlds.com) constructs a curve
from two power segments joined at a tangent point, parameterised by artist-friendly
controls (toe strength, shoulder strength, etc.).

The curve maps `[0, ∞)` → `[0, 1]`:
- **Toe region** (shadows): power function controlled by `toe_strength` and
  `toe_length`. Higher strength = darker shadows, longer length = more shadow
  compression.
- **Shoulder region** (highlights): power function controlled by
  `shoulder_strength` and `shoulder_length`. Higher strength = more highlight
  compression, longer length = wider shoulder.
- **Linear segment** (midtones): connects toe and shoulder with a straight line
  whose slope determines overall contrast.

**Additional contrast control:** After the Hable curve, apply a centred
S-curve using a simple sigmoid:
```
if contrast != 0:
    k = contrast * 5.0    // scale to useful range
    output = 1 / (1 + exp(-k * (output - 0.5)))
    // renormalise to [0, 1]
```

**Black/white point adjustment:**
```
output = black_point + output * (white_point - black_point)
```

`black_point > 0` gives a "faded" or "lifted shadows" look (common in film
simulations). `white_point < 1` gives subdued highlights.

**Performance:** Pre-compute a 65536-entry LUT from the curve. The per-pixel
work is a single table lookup with linear interpolation.

**LUT construction:**
```cpp
// Build LUT mapping [0, white_level] → [0, 1] through the filmic curve
std::vector<float> build_tone_lut(const ToneCurve& curve,
                                   float white_level,
                                   float black_point,
                                   float white_point,
                                   float contrast,
                                   int lut_size = 65536);
```

The input range is `[0, white_level]` (scene-referred). The LUT output is
`[black_point, white_point]` (display-referred). Pixels above `white_level`
are clamped to `white_point`.

After applying the LUT, set `img.white_level = 1.0` — the image is now
display-referred with values in [0, 1].

### 3.6 Local Contrast / Clarity (Stage 12)

```cpp
void apply_clarity(MonoImage& img, float amount, float radius);
```

- Large-radius unsharp mask:
  ```
  detail = pixel - gaussian_blur(pixel, radius)
  output = pixel + amount * detail
  ```
- `amount > 0` increases local contrast ("pop"). `amount < 0` decreases it
  (soft, dreamy).
- Clamp output to [0, 1] (display-referred).
- No-op when `amount == 0`.

**Implementation:** One `gaussian_blur()` call + one blend pass. ~30 lines.

### 3.7 Creative Sharpening (Stage 13)

Same `sharpen()` function as stage 10, with different `SharpenSettings`.
Now operates on display-referred data.

### 3.8 Vignette (Stage 14)

```cpp
void apply_vignette(MonoImage& img, const VignetteSettings& v);
```

- For each pixel, compute normalised distance from image centre:
  ```
  dx = (col - cx) / cx
  dy = (row - cy) / cy
  r = sqrt(dx*dx + dy*dy)   // 0 at centre, ~1.414 at corner
  ```
  (Adjusted by `roundness`: lerp between circular and rectangular distance.)
- Compute falloff:
  ```
  falloff = smoothstep(midpoint - feather/2, midpoint + feather/2, r)
  pixel *= 1.0 - amount * falloff
  ```
- `amount < 0` darkens edges (natural), `amount > 0` lightens them (unusual).
- No-op when `amount == 0`.

### 3.9 Film Grain (Stage 15)

```cpp
void apply_grain(MonoImage& img, const GrainSettings& g);
```

- Generate white Gaussian noise (`w * h` floats) using a fast PRNG (xoshiro256**).
- Blur with `gaussian_blur(noise, sigma = g.size)` for spatial correlation.
  Small sigma = fine grain (Acros, T-Max). Large sigma = coarse grain (Tri-X).
- Normalise noise variance to 1.0.
- For each pixel, modulate by luminance response:
  ```
  response = exp(-0.5 * ((pixel - center) / width)^2)
  pixel += amount * response * noise[i]
  ```
  This produces maximum grain in midtones, fading in deep shadows and highlights,
  matching real film behaviour.
- Clamp output to [0, 1].

**Roughness parameter:** Controls the blur kernel. `roughness = 0` applies full
Gaussian blur (smooth, tabular-grain look). `roughness = 1` applies minimal blur
(clumpy, cubic-grain look). Intermediate values blend:
```
effective_sigma = size * (1.0 - 0.7 * roughness)   // roughness reduces blur
```
At `roughness = 1`, the sigma is 30% of nominal, giving a more "crystalline" pattern.

**PRNG:** xoshiro256** is fast, statistically excellent, and deterministic given
a seed. Implementing it is ~20 lines. This avoids depending on `<random>` (slow
for bulk generation) or system PRNG.

### 3.10 sRGB Gamma Encoding (Stage 16)

```cpp
void apply_srgb_gamma(MonoImage& img);
```

- Apply the piecewise sRGB transfer function:
  ```
  if (x <= 0.0031308)
      y = 12.92 * x
  else
      y = 1.055 * pow(x, 1/2.4) - 0.055
  ```
- Pre-compute as a 65536-entry LUT for performance.
- After this, pixel values are perceptually encoded. The image is ready for
  8-bit quantisation.

### 3.11 Output Sharpening (Stage 17)

Same `sharpen()` function, operating on gamma-encoded data. Parameters are
typically gentler (small radius, moderate amount) to compensate for JPEG
compression softening.

If resizing was requested, resize happens between stages 16 and 17 (sharpen
the resized image, not the full-resolution one).

### 3.12 Resize (Between Stages 16 and 17)

```cpp
MonoImage resize_image(const MonoImage& img, int max_width, int max_height);
```

- Fit within `max_width × max_height` preserving aspect ratio.
- Lanczos-3 downsampling (6-tap sinc, best quality for photographic downscaling).
- Only downsample, never upsample (no-op if image already fits).
- Returns a new `MonoImage` (can't do in-place — dimensions change).

**Implementation:** Separable Lanczos — horizontal pass then vertical pass.
~150 lines. Well-documented algorithm.

### 3.13 JPEG Output (Stage 18)

```cpp
void write_jpeg(const char* path, const MonoImage& img, int quality);
```

- Convert float [0, 1] → uint8 [0, 255] with rounding.
- Write via libjpeg-turbo:
  ```
  cinfo.image_width = w
  cinfo.image_height = h
  cinfo.input_components = 1
  cinfo.in_color_space = JCS_GRAYSCALE
  jpeg_set_defaults()
  jpeg_set_quality(quality)
  cinfo.optimize_coding = TRUE
  ```
- Embed sRGB ICC profile (the standard 3144-byte sRGB profile, stored as a
  `constexpr` byte array).
- Write row by row via `jpeg_write_scanlines()`.

### 3.14 EXIF for JPEG

```cpp
void copy_exif_to_jpeg(const char* src_raw, const char* dst_jpeg);
```

- Reuse the same whitelist/blacklist logic from `copy_exif()` in `metadata.cpp`.
- exiv2 can write EXIF to JPEG files directly.
- Additionally set:
  - `Exif.Image.Software = "raw-mono 0.2.0"`
  - `Exif.Image.ProcessingSoftware = "raw-mono"`
  - `Exif.Photo.ColorSpace = 1` (sRGB)


## 4. The Orchestrator

### 4.1 Top-Level Pipeline Function

```cpp
// include/raw_mono/jpeg_pipeline.h

// Run the full JPEG pipeline on a MonoImage (which has already been through
// stages 1-6 of the existing pipeline).
// Writes the output JPEG file.
// If dng_path is non-null, also writes the DNG (existing behaviour).
void process_jpeg(MonoImage& img,
                  const JpegSettings& settings,
                  const char* output_path);
```

**Implementation (in `src/jpeg_pipeline.cpp`):**
```cpp
void process_jpeg(MonoImage& img, const JpegSettings& s,
                  const char* output_path) {
    // Stage 7: Exposure
    if (s.exposure_ev != 0.0f)
        apply_exposure(img, s.exposure_ev);

    // Stage 8: Auto levels
    if (s.auto_levels)
        auto_levels(img, s.black_clip_pct, s.white_clip_pct);

    // Stage 9: Highlight/shadow recovery
    if (s.shadow_recovery > 0.0f || s.highlight_recovery > 0.0f)
        recover_highlights_shadows(img, s.shadow_recovery,
                                   s.highlight_recovery, s.recovery_radius);

    // Stage 10: Capture sharpening
    if (s.capture_sharpen.amount > 0.0f)
        sharpen(img, s.capture_sharpen);

    // Stage 11: Tone curve (always applied — this is what makes it a photograph)
    apply_tone_curve(img, s.tone_curve, s.black_point, s.white_point, s.contrast);

    // Stage 12: Clarity
    if (s.clarity != 0.0f)
        apply_clarity(img, s.clarity, s.clarity_radius);

    // Stage 13: Creative sharpening
    if (s.creative_sharpen.amount > 0.0f)
        sharpen(img, s.creative_sharpen);

    // Stage 14: Vignette
    if (s.vignette.amount != 0.0f)
        apply_vignette(img, s.vignette);

    // Stage 15: Film grain
    if (s.grain.amount > 0.0f)
        apply_grain(img, s.grain);

    // Stage 16: sRGB gamma
    apply_srgb_gamma(img);

    // Stage 17: Resize + output sharpening
    MonoImage output = img;  // shallow copy (or move if last use)
    if (s.resize_width > 0 || s.resize_height > 0) {
        output = resize_image(img, s.resize_width, s.resize_height);
    }
    if (s.output_sharpen.amount > 0.0f)
        sharpen(output, s.output_sharpen);

    // Stage 18: JPEG write
    write_jpeg(output_path, output, s.jpeg_quality);
}
```

### 4.2 Integration with main.cpp

The existing `main()` runs stages 1–6, writes DNG, copies EXIF. For JPEG output:

```
main()
  ├─ parse_args()            (extended with JPEG options)
  ├─ load_raw()              (unchanged)
  ├─ linearise()             (unchanged)
  ├─ subtract_black()        (unchanged)
  ├─ normalise_channels()    (unchanged)
  ├─ apply_colour_filter()   (unchanged; preset overrides filter if set)
  ├─ bayer_to_mono()         (unchanged)
  │
  ├─ if output_mode == DNG:
  │   ├─ write_dng()
  │   └─ copy_exif()
  │
  ├─ if output_mode == JPEG:
  │   ├─ process_jpeg(mono, settings, jpeg_path)
  │   └─ copy_exif_to_jpeg(raw_path, jpeg_path)
  │
  └─ if output_mode == BOTH:
      ├─ write_dng(mono_copy, ...)     // DNG from unmodified MonoImage
      ├─ copy_exif(raw_path, dng_path)
      ├─ process_jpeg(mono, settings, jpeg_path)
      └─ copy_exif_to_jpeg(raw_path, jpeg_path)
```

**Output mode selection:**
- `--jpeg` or `--output foo.jpg` → JPEG only
- `--dng` (default, current behaviour) → DNG only
- `--jpeg --dng` → both outputs
- Preset implies JPEG: `--preset tri-x` sets output mode to JPEG unless `--dng`
  also specified.

### 4.3 Preset Application

When a `--preset <name>` is given:
1. Look up `FilmPreset` by name via `find_preset()`.
2. Copy `preset.settings` into the active `JpegSettings`.
3. Set virtual colour filter weights from `preset.mix_r/g/b`.
4. Any explicit CLI overrides (e.g. `--grain 0.5`, `--clarity 0.3`) override
   the preset value. This allows `--preset tri-x --grain 0` (Tri-X look, no grain).


## 5. CLI Extensions

### New Options

```
JPEG OUTPUT:
  --jpeg                       Output JPEG (instead of DNG)
  --dng                        Output DNG (default; combine with --jpeg for both)
  --preset <name>              Film simulation preset (implies --jpeg)
  --list-presets               List available presets and exit
  --quality <n>                JPEG quality 1-100 (default: 92)
  --resize <WxH>              Fit within W×H preserving aspect (default: no resize)

EXPOSURE:
  --exposure <EV>              Exposure compensation in EV (-5.0 to +5.0)
  --auto-levels                Enable auto black/white point stretch

TONE:
  --contrast <amount>          Additional S-curve contrast (-1.0 to +1.0)
  --black-point <value>        Output black level (0.0 = true black, default)
  --white-point <value>        Output white level (1.0 = full white, default)
  --toe <strength>             Tone curve toe strength (0.0–1.0)
  --shoulder <strength>        Tone curve shoulder strength (0.0–1.0)

LOCAL CONTRAST:
  --clarity <amount>           Local contrast (-1.0 to +1.0, default: 0)
  --clarity-radius <px>        Clarity blur radius (20–100, default: 60)

SHARPENING:
  --sharpen <amount>           Creative sharpening amount (0.0–2.0)
  --sharpen-radius <px>        Creative sharpening radius (0.5–5.0, default: 1.0)

GRAIN:
  --grain <amount>             Film grain amount (0.0–1.0, default: 0)
  --grain-size <sigma>         Grain size in pixels (0.3–3.0, default: 1.0)
  --grain-roughness <amount>   Grain clumpiness (0.0–1.0, default: 0.5)

VIGNETTE:
  --vignette <amount>          Edge darkening (-1.0 to +1.0, default: 0)

RECOVERY:
  --shadows <amount>           Shadow recovery (0–100, default: 0)
  --highlights <amount>        Highlight recovery (0–100, default: 0)

BATCH:
  --outdir <dir>               Output directory for batch mode
  --parallel <n>               Worker threads (default: CPU core count)
```

### Usage Examples

```bash
# Quick JPEG with default tone curve (no preset)
raw-mono input.ARW --jpeg

# Film preset
raw-mono input.ARW --preset tri-x
raw-mono input.ARW --preset acros --grain 0   # Acros look, no grain

# Tweaked output
raw-mono input.ARW --jpeg --filter red --contrast 0.3 --clarity 0.2 --grain 0.4

# Batch processing with preset
raw-mono *.ARW --preset l-mono-d --outdir ./mono/ --parallel 8

# Both DNG and JPEG
raw-mono input.ARW --dng --preset hp5

# Resize for web
raw-mono input.ARW --preset tri-x --resize 2048x2048 --quality 85
```


## 6. Built-In Presets

### Preset Values

All values below are initial estimates to be tuned against real images.

#### `tri-x` — Kodak Tri-X 400
```
mix: R=0.28, G=0.58, B=0.14
tone: toe=0.50, toe_len=0.50, shoulder=0.60, shoulder_len=0.50, gamma=1.0
contrast: +0.10
grain: amount=0.70, size=1.2, roughness=0.80, center=0.35, width=0.40
clarity: +0.15
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `hp5` — Ilford HP5 Plus 400
```
mix: R=0.30, G=0.59, B=0.11
tone: toe=0.40, toe_len=0.50, shoulder=0.50, shoulder_len=0.60, gamma=1.0
contrast: +0.05
grain: amount=0.55, size=1.0, roughness=0.70, center=0.40, width=0.38
clarity: +0.10
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `acros` — Fujifilm Neopan Acros 100
```
mix: R=0.24, G=0.60, B=0.16
tone: toe=0.30, toe_len=0.60, shoulder=0.40, shoulder_len=0.30, gamma=1.0
contrast: 0
grain: amount=0.15, size=0.5, roughness=0.20, center=0.45, width=0.30
clarity: +0.10
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `tmax100` — Kodak T-Max 100
```
mix: R=0.27, G=0.60, B=0.13
tone: toe=0.35, toe_len=0.30, shoulder=0.15, shoulder_len=0.20, gamma=1.0
contrast: 0
grain: amount=0.20, size=0.6, roughness=0.15, center=0.45, width=0.35
clarity: +0.10
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `tmax400` — Kodak T-Max 400
```
mix: R=0.28, G=0.59, B=0.13
tone: toe=0.40, toe_len=0.35, shoulder=0.20, shoulder_len=0.25, gamma=1.0
contrast: +0.05
grain: amount=0.35, size=0.8, roughness=0.20, center=0.42, width=0.35
clarity: +0.10
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `delta400` — Ilford Delta 400
```
mix: R=0.29, G=0.59, B=0.12
tone: toe=0.40, toe_len=0.40, shoulder=0.35, shoulder_len=0.40, gamma=1.0
contrast: 0
grain: amount=0.30, size=0.7, roughness=0.25, center=0.42, width=0.35
clarity: +0.10
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `fp4` — Ilford FP4 Plus 125
```
mix: R=0.29, G=0.59, B=0.12
tone: toe=0.35, toe_len=0.50, shoulder=0.40, shoulder_len=0.55, gamma=1.0
contrast: 0
grain: amount=0.25, size=0.8, roughness=0.50, center=0.42, width=0.36
clarity: +0.08
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `pan-f` — Ilford Pan F Plus 50
```
mix: R=0.28, G=0.60, B=0.12
tone: toe=0.45, toe_len=0.30, shoulder=0.50, shoulder_len=0.30, gamma=1.0
contrast: +0.10
grain: amount=0.10, size=0.4, roughness=0.30, center=0.45, width=0.30
clarity: +0.12
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `fomapan400` — Fomapan 400 Action
```
mix: R=0.35, G=0.52, B=0.13
tone: toe=0.50, toe_len=0.40, shoulder=0.40, shoulder_len=0.50, gamma=1.0
contrast: +0.05
grain: amount=0.65, size=1.3, roughness=0.85, center=0.38, width=0.40
clarity: +0.05
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `l-mono-d` — Panasonic L.Monochrome D
```
mix: R=0.30, G=0.59, B=0.11
tone: toe=0.65, toe_len=0.40, shoulder=0.50, shoulder_len=0.50, gamma=1.0
contrast: +0.15
grain: amount=0.35, size=0.9, roughness=0.50, center=0.40, width=0.38
clarity: +0.20
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `acros-sim` — Fujifilm ACROS Simulation
```
mix: R=0.24, G=0.60, B=0.16
tone: toe=0.25, toe_len=0.70, shoulder=0.55, shoulder_len=0.30, gamma=1.0
   (asymmetric: soft shadows, hard highlights)
contrast: 0
grain: amount=0.20, size=0.5, roughness=0.20, center=0.45, width=0.30
clarity: +0.10
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `leica-mono` — Leica M Monochrom
```
mix: R=0.33, G=0.34, B=0.33
tone: toe=0.30, toe_len=0.50, shoulder=0.30, shoulder_len=0.50, gamma=1.0
contrast: 0
grain: amount=0.05, size=0.4, roughness=0.10, center=0.45, width=0.35
clarity: +0.25
creative_sharpen: amount=0.6, radius=0.8
vignette: 0
black_point: 0.0
white_point: 1.0
```

#### `high-contrast` — Street / Moriyama-inspired
```
mix: R=0.33, G=0.34, B=0.33
tone: toe=0.90, toe_len=0.30, shoulder=0.90, shoulder_len=0.30, gamma=1.0
contrast: +0.30
grain: amount=0.90, size=1.5, roughness=1.0, center=0.40, width=0.50
clarity: +0.40
vignette: amount=-0.30
black_point: 0.0
white_point: 1.0
```


## 7. File Organisation

```
include/raw_mono/
  ├── raw_image.h          (existing)
  ├── raw_import.h         (existing)
  ├── pipeline.h           (existing)
  ├── bayer_to_mono.h      (existing)
  ├── dng_writer.h         (existing)
  ├── metadata.h           (existing)
  ├── filters.h            (existing)
  ├── jpeg_pipeline.h      (NEW — JpegSettings, ToneCurve, GrainSettings, etc.
  │                               + process_jpeg(), write_jpeg() declarations)
  └── presets.h            (NEW — FilmPreset struct, built-in preset externs,
                                  find_preset())

src/
  ├── main.cpp             (MODIFIED — extended CLI parsing, JPEG/preset options,
  │                                    output mode selection)
  ├── raw_import.cpp       (existing)
  ├── pipeline.cpp         (existing)
  ├── bayer_to_mono.cpp    (existing)
  ├── dng_writer.cpp       (existing)
  ├── metadata.cpp         (MODIFIED — add copy_exif_to_jpeg())
  ├── jpeg_pipeline.cpp    (NEW — all stage 7-18 implementations,
  │                               gaussian_blur, process_jpeg(), write_jpeg())
  └── presets.cpp          (NEW — built-in preset definitions)

test/
  ├── test_raw_import.cpp  (existing)
  ├── test_pipeline.cpp    (existing)
  ├── test_dng_writer.cpp  (existing)
  ├── test_metadata.cpp    (existing)
  └── test_jpeg_pipeline.cpp  (NEW — unit tests for each module + integration)
```

**Translation units:** Two new `.cpp` files. `jpeg_pipeline.cpp` will be the largest
source file (~800–1000 lines). `presets.cpp` is pure data (~200 lines).


## 8. Build Changes

### CMakeLists.txt Additions

```cmake
# New dependency: libjpeg-turbo
pkg_check_modules(LIBJPEG REQUIRED IMPORTED_TARGET libjpeg)

# Add new source files to raw-mono target
target_sources(raw-mono PRIVATE
    src/jpeg_pipeline.cpp
    src/presets.cpp
)

# Link libjpeg
target_link_libraries(raw-mono PRIVATE PkgConfig::LIBJPEG)

# New test executable
add_executable(test_jpeg_pipeline test/test_jpeg_pipeline.cpp
    src/jpeg_pipeline.cpp src/presets.cpp src/bayer_to_mono.cpp src/pipeline.cpp)
target_link_libraries(test_jpeg_pipeline PRIVATE PkgConfig::LIBJPEG ...)
add_test(NAME test_jpeg_pipeline COMMAND test_jpeg_pipeline)
```


## 9. Implementation Phases

### Phase 1: Core Pipeline (MVP — produces JPEGs)

Goal: `raw-mono input.ARW --jpeg` produces a reasonable JPEG. Presets work.

1. **Gaussian blur utility** — the foundation for clarity, grain, sharpening,
   recovery. Separable implementation with small-sigma direct convolution and
   large-sigma box-blur approximation. Unit tests for accuracy.

2. **Tone curve (stage 11)** — implement Hable filmic curve with LUT. This alone
   transforms the linear data into something that looks like a photograph. Test
   with known curves against reference values.

3. **sRGB gamma (stage 16)** — LUT-based. Trivial but required for valid JPEG.

4. **JPEG writer (stage 18)** — libjpeg-turbo integration. Grayscale JPEG with
   quality control.

5. **Exposure compensation (stage 7)** — simple linear multiply.

6. **Auto levels (stage 8)** — histogram-based stretch. Important for hands-off
   batch processing.

7. **Clarity (stage 12)** — large-radius USM. This is what makes images "pop."

8. **Creative sharpening (stage 13)** — USM with threshold.

9. **Film grain (stage 15)** — Gaussian noise + blur + luminance modulation.
   xoshiro256** PRNG.

10. **Vignette (stage 14)** — radial falloff.

11. **Presets** — define the 13 built-in presets. Wire preset lookup into CLI.

12. **CLI integration** — extend `main.cpp` argument parsing, add `--jpeg`,
    `--preset`, and all per-module overrides.

13. **EXIF for JPEG** — extend `metadata.cpp`.

14. **Tests** — unit tests for each module, integration test (RAW → JPEG).

### Phase 2: Quality & Usability

15. **Highlight / shadow recovery (stage 9)** — Gaussian-masked local adjustments.

16. **Capture sharpening (stage 10)** — USM on linear data before tone curve.

17. **Output sharpening (stage 17)** — USM after resize.

18. **Resize** — Lanczos-3 downsampling.

19. **Batch processing** — `--outdir`, `--parallel` with std::thread worker pool.

20. **Upgrade recovery to fast bilateral filter** — eliminates halos at strong edges.

21. **JSON preset loading** — `--preset-file` for user-created presets.

### Phase 3: Refinement

22. **Preset tuning** — compare outputs against real film scans and camera JPEGs.
    Adjust curves, grain parameters, channel mixes until presets are convincing.

23. **Additional presets** — Rollei RPX 25, Delta 100/3200, Kodak Plus-X, etc.

24. **HaldCLUT import** — load existing film simulation LUTs from RawTherapee/
    darktable ecosystem (PNG file → 3D LUT → tone curve replacement).


## 10. Testing Strategy

### Unit Tests (no external files)

Each module gets standalone tests:

- **gaussian_blur:** identity test (sigma=0), impulse response, separability
  check (horizontal blur of vertical blur == 2D blur), energy preservation.
- **tone_curve:** black maps to black_point, white maps to white_point, monotonicity,
  known Hable curve values against reference implementation.
- **sRGB gamma:** known values (0.0→0.0, 1.0→1.0, 0.5→~0.735), round-trip with
  inverse, piecewise breakpoint (0.0031308).
- **clarity:** amount=0 is identity, positive increases local variance, negative
  decreases it.
- **sharpen:** amount=0 is identity, sharpening increases edge contrast.
- **grain:** amount=0 is identity, output variance increases with amount, grain
  response peaks at specified centre luminance.
- **vignette:** amount=0 is identity, centre pixel unchanged, corner pixel darkened.
- **exposure:** 0 EV is identity, +1 EV doubles values.
- **auto_levels:** known histogram produces expected stretch.
- **presets:** all presets loadable by name, all preset values within valid ranges.

### Integration Tests (require RAW file)

- Full pipeline: RAW → JPEG, verify JPEG is valid (libjpeg can read it), correct
  dimensions, non-zero pixel data, EXIF tags present.
- Preset pipeline: RAW → JPEG with each preset, verify files are distinct (different
  histograms/checksums).
- Batch mode: multiple RAW files → multiple JPEGs.

### Visual Validation (manual)

Not automated, but critical for quality:
- Compare presets against reference images (real film scans, camera JPEGs).
- Verify grain looks natural (not like digital noise).
- Verify clarity doesn't produce halos.
- Verify tone curves produce pleasant shadow/highlight transitions.


## 11. Performance Estimates

For a 16 MP image (4640 × 3472 = ~16M pixels, 64 MB as float):

| Stage | Algorithm | Estimated time |
|-------|-----------|---------------|
| Exposure | Linear multiply | <1 ms |
| Auto levels | Histogram + rescale | ~5 ms |
| H/S recovery | Gaussian blur (r=80) + blend | ~30 ms |
| Capture sharpen | Gaussian blur (r=2) + blend | ~10 ms |
| Tone curve | LUT lookup | ~5 ms |
| Clarity | Gaussian blur (r=60) + blend | ~25 ms |
| Creative sharpen | Gaussian blur (r=1) + blend | ~10 ms |
| Vignette | Per-pixel distance + multiply | ~5 ms |
| Grain | PRNG + blur + blend | ~30 ms |
| sRGB gamma | LUT lookup | ~5 ms |
| JPEG write | libjpeg-turbo | ~50 ms |
| **Total JPEG stages** | | **~175 ms** |
| Existing DNG stages | Load + pipeline + write | ~500 ms |
| **Total RAW→JPEG** | | **~675 ms** |

At ~0.7 s per image, batch processing 1000 images takes ~12 minutes on one core,
~1.5 minutes with 8 parallel workers. This is fast enough for practical use.

Bottleneck is the Gaussian blur for clarity and recovery — both use large radii.
The 3-pass box blur approximation keeps these manageable. If performance becomes
an issue, OpenMP `#pragma omp parallel for` on the blur loops is the first
optimisation.


## 12. Dependencies Summary

| Library | Version | Purpose | New? |
|---------|---------|---------|------|
| LibRaw | 0.22+ | RAW reading | Existing |
| libtiff | 4.x | DNG writing | Existing |
| exiv2 | 0.28+ | EXIF metadata | Existing |
| **libjpeg-turbo** | **2.x+** | **JPEG output** | **New** |

libjpeg-turbo is the only new dependency. It's universally available and likely
already installed on most systems. On Arch Linux: `pacman -S libjpeg-turbo`
(pkg-config module: `libjpeg`).

No other new dependencies. The tone curve (Hable), PRNG (xoshiro256**), blur
algorithms, Lanczos resize — all implemented from scratch. This keeps the
dependency count minimal and the build simple.
