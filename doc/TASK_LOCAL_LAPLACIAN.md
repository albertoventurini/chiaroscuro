# Task: Local Laplacian Filters for Halo-Free Detail Enhancement

## Goal

Implement **Local Laplacian Filters** (Paris et al., SIGGRAPH 2011) as a
halo-free alternative (or complement) to deconvolution-based capture
sharpening. Local Laplacian filters manipulate Laplacian pyramid
coefficients via **local, point-wise remapping functions**, producing
detail enhancement that is **halo-free by construction** — no overshoot,
no undershoot, no ringing, ever.

This is fundamentally different from deconvolution (RL, ADMM, IDD-BM3D):
it does not attempt to reverse optical blur. Instead, it increases the
contrast of existing detail at multiple scales, making edges appear sharper
without synthesising new spatial frequencies. For many photographic uses,
this perceptual sharpening is sufficient and safer than deconvolution.

## Motivation

### Why Local Laplacian Filters?

1. **Zero halo artifacts by design.** The algorithm's mathematical
   structure guarantees no overshoot at edges. This is not "reduced halos"
   or "suppressed halos" — it's "impossible to produce halos."

2. **Multi-scale control.** Unlike USM or RL which have a single radius
   parameter, Local Laplacian operates independently at each pyramid level.
   Fine detail, medium texture, and coarse structure can each be enhanced
   by different amounts.

3. **Downstream-safe.** Since there are no artifacts to amplify, the
   enhanced image is safe for aggressive downstream processing (tone
   curves, clarity, creative sharpening) without risk of revealing
   capture-sharpening artifacts.

4. **Complements deconvolution.** For users who also run RL/ADMM/IDD,
   Local Laplacian can be applied as a second step for perceptual
   enhancement without compounding deconvolution artifacts.

5. **Fast.** O(N log N) complexity, no iterative optimisation, no FFT.
   Single-pass over the pyramid.

### Limitations

- Does not recover optical resolution — only enhances what's already
  visible. A blurry image remains blurry, just with more contrast in
  whatever detail exists.
- Not a replacement for deconvolution when true resolution recovery is
  needed (e.g., diffraction-limited optics, known PSF).

### Single-channel context

This algorithm operates on `MonoImage` — a single-channel float32 image
produced by Bayer-to-mono fusion. Local Laplacian Filters are inherently
per-channel; for colour images they would typically be applied to
luminance only (to avoid colour shifts) or independently per channel.
Since our image is already monochrome, no channel decomposition or
luminance extraction is needed — the algorithm applies directly to the
single scalar image. All pyramids are scalar-valued.

## Background

### Standard Laplacian Pyramid

A Laplacian pyramid decomposes an image into frequency bands:

```
L₀ = I - upsample(downsample(I))    // finest detail
L₁ = I₁ - upsample(downsample(I₁))  // medium detail
...
Lₙ = Iₙ                              // coarsest (residual)

where I₀ = I, I₁ = downsample(I), etc.
```

Reconstruction: `I = L₀ + upsample(L₁ + upsample(L₂ + ... + upsample(Lₙ)))`

Naively scaling pyramid coefficients `L_k *= α` enhances detail but
**creates halos** because each coefficient depends on a neighbourhood.
When you amplify a large coefficient at a coarse level, it bleeds across
the edge that created it.

### Local Laplacian Insight

Instead of manipulating pyramid coefficients directly, Local Laplacian
builds a **different pyramid for each intensity level**:

For each pixel `p` with value `g = I(p)`:
1. Remap the entire image through a point-wise function `r(x; g)` that
   modifies values near `g` while leaving distant values unchanged
2. Build a Gaussian/Laplacian pyramid of the remapped image
3. Use the Laplacian coefficient at the appropriate level

The remapping function controls what happens to detail:

```
r(x; g) = g + τ(x - g)
```

where `τ` is a tone-mapping function:
- **Detail enhancement:** `τ(d) = sign(d) * σ_r * (|d|/σ_r)^α`
  with `α < 1` (amplifies small differences = fine detail)
- **Edge preservation:** Values far from `g` (i.e., across an edge) are
  left unchanged → no halos cross edges

The parameter `σ_r` controls the boundary between "detail" and "edge":
- Small `|x - g|` → detail → enhanced by factor `α`
- Large `|x - g|` → edge → preserved unchanged

### Fast Approximation (Aubry et al., 2014)

The naive Local Laplacian is O(N² log N) — for each pixel, rebuild a full
pyramid. This is impractical. The fast approximation:

1. **Quantise** the intensity range into `S` discrete levels
   (typically S = 10-30 for 8-bit, more for float/HDR)
2. For each discrete level `g_s`, build **one** Laplacian pyramid of the
   remapped image `r(I; g_s)`
3. For each pixel, **interpolate** between the two nearest quantised
   levels' pyramid coefficients

Complexity: O(S × N log N) where S ≪ N. In practice, S = 20-40 gives
high quality with fast execution.

For our float32 pipeline with white_level ~ 4000, we need more levels
than 8-bit processing. However, the remapping function is smooth, so
linear interpolation between levels is accurate with S = 40-60.

### References

- Paris, Hasinoff, Kautz (2011). "Local Laplacian Filters: Edge-aware
  Image Processing with a Laplacian Pyramid." ACM Trans. Graphics (SIGGRAPH).
- Aubry, Paris, Hasinoff, Kautz, Durand (2014). "Fast Local Laplacian
  Filters: Theory and Applications." ACM Trans. Graphics.
- Paris (2015). "A Fast Approximation of the Bilateral Filter using a
  Signal Processing Approach." MIT CSAIL Tech Report (related theory).

## Algorithm

### Detailed Pseudocode (Fast Approximation)

```
Input:  I (MonoImage, float32, range [0, white_level])
        alpha (detail enhancement exponent; < 1 = enhance, = 1 = identity,
               > 1 = smooth; smaller alpha = stronger enhancement)
        sigma_r (detail/edge threshold, fraction of white_level, unitless)
        num_levels (pyramid levels, default: auto from image size)
        num_samples (S, intensity quantisation levels, default: 40)

Output: I_enhanced (same size, detail-enhanced, halo-free)

// Step 1: Build Gaussian pyramid of input (num_levels + 1 entries)
G = gaussian_pyramid(I, num_levels)
// G[0] = I, G[1] = downsample(I), ..., G[num_levels] = coarsest

// Step 2: Build output Laplacian pyramid (num_levels + 1 entries, initially zero)
L_out = zero_laplacian_pyramid(num_levels)

// Step 3: For each quantised intensity level
sigma_r_abs = sigma_r * white_level
for s = 0 to num_samples - 1:
    g_s = s * white_level / (num_samples - 1)

    // Remap input image around this intensity level
    R_s = remap(I, g_s, sigma_r_abs, alpha)

    // Build Laplacian pyramid of remapped image
    L_s = laplacian_pyramid(R_s, num_levels)

    // For each pyramid level and pixel, accumulate weighted contribution
    for level = 0 to num_levels - 1:
        for each pixel (x, y) at this level:
            // Gaussian pyramid value at this position determines weight
            g_pixel = G[level](x, y)
            // Linear interpolation weight: how close is g_pixel to g_s?
            w = max(0, 1 - |g_pixel - g_s| / (white_level / (num_samples-1)))
            L_out[level](x, y) += w * L_s[level](x, y)

// Step 4: Reconstruct from output Laplacian pyramid
// Coarsest level is not modified (preserve overall brightness)
L_out[num_levels] = G[num_levels]
I_enhanced = reconstruct_from_laplacian(L_out)
```

### Remapping Function

The remapping function is the heart of the algorithm:

```cpp
// Detail enhancement remapping
float remap(float x, float ref, float sigma_r, float alpha) {
    float delta = x - ref;
    float abs_delta = std::abs(delta);

    if (abs_delta <= sigma_r) {
        // Detail range: enhance
        float frac = abs_delta / sigma_r;
        float enhanced = sigma_r * std::pow(frac, alpha);
        return ref + std::copysign(enhanced, delta);
    } else {
        // Edge range: linear extrapolation beyond sigma_r
        // At sigma_r boundary: pow(1.0, alpha) = 1.0, so edge_val = sigma_r
        // Slope is 1.0 (identity) beyond the boundary → no discontinuity
        return ref + std::copysign(sigma_r + (abs_delta - sigma_r), delta);
    }
}
```

**Parameters:**

- `alpha`: Controls detail enhancement strength. **Smaller alpha = stronger
  enhancement** (counter-intuitive but standard in the literature).
  - `alpha = 0.25`: Strong enhancement
  - `alpha = 0.5`: Moderate enhancement
  - `alpha = 1.0`: No change (identity)
  - `alpha > 1.0`: Detail smoothing (reduces fine texture)
- `sigma_r`: Detail/edge boundary, as a **fraction of white_level** (unitless,
  typical range 0.1-0.4). Multiplied by white_level internally to get
  `sigma_r_abs`.
  - Small σ_r (0.1): only very fine detail is enhanced
  - Large σ_r (0.4): coarser intensity differences are also enhanced

### Gaussian Pyramid

Standard Gaussian pyramid with 5-tap binomial filter [1,4,6,4,1]/16.

**Note:** This is a **different kernel** from the existing `gaussian_blur()`
in `src/gaussian_blur.cpp` (which uses a variable-sigma Gaussian or box-blur
approximation). The pyramid needs a fixed 5-tap binomial with subsample-by-2,
which is simpler and faster. Implement it separately in `src/pyramid.cpp`.

**Boundary handling:** Mirror (reflect) at image edges for all filter
operations. When a filter tap falls outside the image, use the pixel at the
mirrored position: `idx = clamp(idx, 0, dim-1)` (half-sample symmetric
reflection). This avoids edge darkening from zero-padding.

```cpp
// Downsample by 2 with 5-tap binomial smoothing + subsample
// Separable: horizontal pass then vertical pass, each with [1,4,6,4,1]/16
// dst_w = (src_w + 1) / 2, dst_h = (src_h + 1) / 2
// Uses mirror boundary extension
void downsample_2x(const float* src, float* dst,
                   int src_w, int src_h, int dst_w, int dst_h);

// Upsample by 2 with interpolation
// Insert zeros between samples, apply [1,4,6,4,1]/16 filter scaled by 4
// (scale by 4 compensates for the zero-insertion halving energy)
// dst_w, dst_h are the target dimensions (must match the original
// pre-downsampled size for perfect reconstruction)
void upsample_2x(const float* src, float* dst,
                 int src_w, int src_h, int dst_w, int dst_h);
```

### Laplacian Pyramid

**Level indexing convention (0-indexed):** A pyramid with `num_levels` has
`num_levels + 1` entries stored in `levels[]`:
- `levels[0]` through `levels[num_levels-1]`: Laplacian bands (detail)
  - `L[k] = G[k] - upsample(G[k+1])` for k = 0..num_levels-1
- `levels[num_levels]`: coarsest Gaussian residual (lowpass)
  - `L[num_levels] = G[num_levels]`

So `levels.size() == num_levels + 1` always. `levels[0]` is the finest
(full-resolution) band; `levels[num_levels]` is the coarsest (smallest)
residual.

```cpp
struct LaplacianPyramid {
    std::vector<std::vector<float>> levels;  // levels[0..num_levels]
    std::vector<int> widths, heights;         // per-level dimensions
    int num_levels;                           // number of detail bands
    // Invariant: levels.size() == widths.size() == heights.size()
    //            == num_levels + 1
};

LaplacianPyramid build_laplacian(const float* image, int w, int h,
                                  int num_levels);

// Reconstruct: start from coarsest, repeatedly upsample + add
// output = L[0] + up(L[1] + up(L[2] + ... + up(L[num_levels])))
void reconstruct_laplacian(const LaplacianPyramid& pyr,
                            float* output);
```

### Number of Pyramid Levels

```cpp
int auto_levels(int w, int h) {
    int min_dim = std::min(w, h);
    // Ensure coarsest level is at least ~16 pixels wide
    return std::max(1, (int)std::floor(std::log2(min_dim)) - 3);
    // For 4640×3472: log2(3472) - 3 ≈ 8.8 → 8 levels
    // Coarsest level: ~14×10 pixels
    // num_levels=1 is the minimal case: one detail band + one residual
}
```

## Implementation Plan

### New files

- `src/local_laplacian.cpp` — core algorithm
- `include/raw_mono/local_laplacian.h` — public API and parameters
- `src/pyramid.cpp` — Gaussian/Laplacian pyramid utilities (reusable)
- `src/pyramid.h` — pyramid struct and functions (**internal header** in
  `src/`, not `include/` — only local_laplacian.cpp needs it directly; other
  future consumers can include it from `src/` since it's a utility)
- `test/test_local_laplacian.cpp` — unit and integration tests

### Item 1: Pyramid utilities

**File:** `src/pyramid.h`, `src/pyramid.cpp`

Implement:
- `GaussianPyramid build_gaussian_pyramid(image, w, h, levels)`
- `LaplacianPyramid build_laplacian_pyramid(image, w, h, levels)`
- `void reconstruct_from_laplacian(LaplacianPyramid, output)`
- `void downsample_2x(src, dst, ...)` — 5-tap binomial [1,4,6,4,1]/16,
  separable, mirror boundary, subsample by 2
- `void upsample_2x(src, dst, ...)` — insert zeros, 5-tap, scale by 4,
  mirror boundary

All filter operations use mirror (half-sample symmetric) boundary extension:
when a tap index `i` is out of bounds, clamp to `[0, dim-1]`. This is
simple, efficient, and avoids edge artifacts.

The pyramid is stored as a `vector<vector<float>>` with per-level
dimensions. Level indexing is 0-based; a pyramid with `num_levels` detail
bands has `num_levels + 1` entries (see Laplacian Pyramid section above).
This is general infrastructure useful for other modules (wavelet fusion,
multi-scale contrast, etc.).

**Minimal case:** `num_levels = 1` must work correctly — produces one
detail band `L[0] = G[0] - upsample(G[1])` and one residual `L[1] = G[1]`.
The `auto_levels()` function guarantees `num_levels >= 1`.

**OpenMP:** Parallelize the separable filter passes (same pattern as
`gaussian_blur.cpp` — horizontal pass over rows, vertical pass over rows).

### Item 2: Local Laplacian core

**File:** `src/local_laplacian.cpp`

Implement the fast approximation algorithm. Main loop:

```cpp
void local_laplacian_enhance(MonoImage& img,
                              const LocalLaplacianParams& params)
{
    const int w = img.width, h = img.height;
    const float wl = img.white_level;
    const int levels = auto_levels(w, h);
    const int S = params.num_samples;  // intensity quantisation levels

    // Build Gaussian pyramid of input (for interpolation weights)
    auto G = build_gaussian_pyramid(img.data.data(), w, h, levels);

    // Output Laplacian pyramid (accumulated)
    LaplacianPyramid L_out = zero_pyramid(levels, ...);
    // Weight accumulator for normalisation
    LaplacianPyramid W_out = zero_pyramid(levels, ...);

    // For each quantised intensity level
    for (int s = 0; s < S; ++s) {
        float g_s = s * wl / (S - 1);

        // Remap input around g_s
        std::vector<float> remapped(w * h);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < w * h; ++i)
            remapped[i] = remap(img.data[i], g_s,
                                params.sigma_r * wl, params.alpha);

        // Build Laplacian pyramid of remapped image
        auto L_s = build_laplacian_pyramid(remapped.data(), w, h, levels);

        // Accumulate weighted contribution at each level
        for (int lev = 0; lev < levels; ++lev) {
            int lw = L_s.widths[lev], lh = L_s.heights[lev];
            float step = wl / (S - 1);

            #pragma omp parallel for schedule(static)
            for (int i = 0; i < lw * lh; ++i) {
                float g_pixel = G.levels[lev][i];
                float dist = std::abs(g_pixel - g_s);
                float weight = std::max(0.0f, 1.0f - dist / step);
                L_out.levels[lev][i] += weight * L_s.levels[lev][i];
                W_out.levels[lev][i] += weight;
            }
        }
    }

    // Normalise
    for (int lev = 0; lev < levels; ++lev) {
        int sz = L_out.widths[lev] * L_out.heights[lev];
        for (int i = 0; i < sz; ++i) {
            if (W_out.levels[lev][i] > 0.0f)
                L_out.levels[lev][i] /= W_out.levels[lev][i];
        }
    }

    // Coarsest level: use original (preserve global brightness)
    L_out.levels[levels] = G.levels[levels];

    // Reconstruct
    reconstruct_from_laplacian(L_out, img.data.data());

    // Clamp to valid range
    for (auto& v : img.data)
        v = std::clamp(v, 0.0f, wl);
}
```

### Item 3: Public API

```cpp
// include/raw_mono/local_laplacian.h
#ifndef RAW_MONO_LOCAL_LAPLACIAN_H
#define RAW_MONO_LOCAL_LAPLACIAN_H

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

struct LocalLaplacianParams {
    float alpha       = 0.5f;   // detail enhancement exponent
                                // < 1 = enhance (smaller = stronger)
                                // = 1 = identity (no change)
                                // > 1 = smooth
    float sigma_r     = 0.2f;   // detail/edge threshold as fraction of
                                // white_level (unitless, range ~0.05-0.5)
    int   num_samples = 40;     // intensity quantisation levels (S)
    int   num_levels  = 0;      // pyramid levels (0 = auto from image size)
    bool  verbose     = false;
};

// Halo-free detail enhancement via Local Laplacian Filters.
// Modifies img in-place. No-op when alpha == 1.0.
void local_laplacian_enhance(MonoImage& img,
                              const LocalLaplacianParams& params = {});

} // namespace raw_mono
#endif
```

### Item 4: Per-level alpha control (optional enhancement)

Allow different enhancement factors per pyramid level:

```cpp
struct LocalLaplacianParams {
    // ... basic params ...

    // Optional per-level alpha (overrides global alpha)
    // levels[0] = finest detail, levels[n] = coarsest
    // Empty = use global alpha for all levels
    std::vector<float> level_alpha;
};
```

This enables "enhance fine detail strongly but leave medium/coarse
structure unchanged" — useful for capture sharpening where only the
finest scales need correction.

For capture sharpening specifically, a typical configuration:
- Level 0 (finest): alpha = 0.3 (strong enhancement)
- Level 1: alpha = 0.5 (moderate)
- Level 2+: alpha = 1.0 (no change)

### Item 5: Pipeline integration

**Options struct** (add to `src/cli_options.h`):

```cpp
// Local Laplacian detail enhancement
bool  local_laplacian       = false;   // true = enabled
float ll_alpha              = 0.5f;    // enhancement exponent
float ll_sigma_r            = 0.2f;    // detail/edge threshold (fraction of wl)
int   ll_num_samples        = 40;      // intensity quantisation levels
```

**CLI flags** (add to `src/cli_parser.cpp`):

```
--local-laplacian [alpha]       Enable Local Laplacian enhancement
                                (default alpha=0.5, or specify value)
--ll-sigma F                    Detail/edge threshold (default: 0.2)
--ll-samples N                  Intensity quantisation levels (default: 40)
```

**Pipeline placement** — runs on the `MonoImage` after fusion and after
capture sharpening (if any), but before JPEG pipeline stages. This applies
to **both** the main pipeline path and the AMaZE-only code path in
`pipeline_runner.cpp` (both paths produce a `MonoImage` before output):

```cpp
// pipeline_runner.cpp — main pipeline (after capture_sharpen block)
if (opts.local_laplacian) {
    raw_mono::LocalLaplacianParams llp;
    llp.alpha       = opts.ll_alpha;
    llp.sigma_r     = opts.ll_sigma_r;
    llp.num_samples = opts.ll_num_samples;
    llp.verbose     = opts.verbose;
    if (!opts.quiet)
        std::printf("  Local Lap:  alpha=%.2f, sigma_r=%.2f, S=%d\n",
                    llp.alpha, llp.sigma_r, llp.num_samples);
    raw_mono::local_laplacian_enhance(mono, llp);
}

// Also add the same block to the AMaZE-only code path (after its
// capture_sharpen block, before write_jpeg_output / write_dng).
```

Local Laplacian can be used:
- **Instead of** deconvolution (zero-risk mode)
- **After** deconvolution (enhance remaining detail without amplifying
  deconvolution artifacts)

## Performance Estimate

For 4640×3472 image (N = 16.1M pixels), 8 pyramid levels, S=40 samples:

- Per sample: remap (N muls + pows, ~5ms) + build Laplacian pyramid (~20ms)
  + accumulate (~5ms) = ~30ms
- Total: 40 × 30ms = **~1.2 seconds**
- Plus: 1 Gaussian pyramid of input (~20ms) + normalisation (~10ms)
  + reconstruction (~20ms)
- **Total: ~1.3 seconds**

This is fast — comparable to the current RL deconvolution (~2s) and
much faster than BM3D-based methods.

With S=20 (lower quality but still good for 12-bit data): ~0.7 seconds.

### Memory

For 4640×3472 float32 image (61 MB per full-resolution buffer):

| Buffer | Size | Lifetime |
|--------|------|----------|
| Input MonoImage | 61 MB | permanent (modified in-place) |
| Gaussian pyramid G (input) | ~82 MB (1.33× image) | permanent |
| Output Laplacian L_out | ~82 MB | permanent |
| Weight accumulator W_out | ~82 MB | permanent |
| Remapped image buffer | 61 MB | per-sample (reuse across iterations) |
| Working Laplacian L_s | ~82 MB | per-sample (reuse across iterations) |
| Temp Gaussian for L_s build | ~82 MB | transient (freed after each L_s) |

**Peak memory: ~450-530 MB** depending on whether the temporary Gaussian
pyramid for L_s construction overlaps with L_s storage.

Optimization opportunities (not required for initial implementation):
- Build L_s levels on-the-fly during Gaussian construction (avoids storing
  full temp Gaussian) → saves ~82 MB
- Fuse remap + downsample to avoid full-resolution remapped buffer → saves
  ~61 MB

## Testing

**File:** `test/test_local_laplacian.cpp`

**CMakeLists.txt additions:**

```cmake
add_executable(test_local_laplacian
    test/test_local_laplacian.cpp
    src/local_laplacian.cpp
    src/pyramid.cpp)
target_include_directories(test_local_laplacian PRIVATE
    ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test_local_laplacian PRIVATE OpenMP::OpenMP_CXX)
add_test(NAME test_local_laplacian COMMAND test_local_laplacian)
```

### Unit tests (no external files needed)

Use small synthetic images (e.g. 64×64 or 128×128) for fast tests.

1. **Pyramid round-trip:** Build a Laplacian pyramid and reconstruct.
   Verify reconstruction matches input within `max_error < 1e-5 × white_level`.
   This tests the pyramid infrastructure independently.

2. **Identity test:** `alpha = 1.0` → output equals input. Tolerance:
   `max_error < 5e-4 × white_level` (accumulated floating-point error from
   multiple pyramid builds + interpolation).

3. **Enhancement test:** Create a 64×64 image with a vertical step edge
   (left half = 0.2 × wl, right half = 0.8 × wl) plus low-amplitude
   sinusoidal texture (amplitude = 0.02 × wl). Run with alpha = 0.5.
   Verify:
   - Texture contrast increases: local variance in textured region is
     higher than input (measure in a 16×16 ROI away from the edge)
   - No halos: pixel values within 4px of the edge do not exceed the
     original edge values ± `0.01 × white_level`

4. **No-halo guarantee:** Create a 64×64 image with a sharp step edge
   (left = 0, right = white_level). Run with alpha = 0.25 (strong
   enhancement). Verify:
   - No pixel on the dark side (x < 28) exceeds `0.01 × white_level`
   - No pixel on the bright side (x > 35) falls below `0.99 × white_level`
   - This is the key test — it verifies the halo-free guarantee.

5. **Multi-scale test:** Create an image with detail at different scales.
   Run with per-level alpha = [0.3, 1.0, 1.0, ...]. Verify only the
   finest detail is enhanced (coarse-scale variance unchanged within 1%).

### Integration tests (require `TEST_RAW_FILE`)

6. **Full pipeline:** Run on test RAW file with `--local-laplacian 0.5`.
   Verify output is a valid JPEG/DNG and non-empty.

7. **Combined with RL:** Run `--capture-sharpen 0.5 --local-laplacian 0.5`.
   Verify output is a valid JPEG/DNG and visually inspect for artifacts.

## What NOT to Do

- Do NOT use this as a replacement for deconvolution in all cases — it
  cannot recover optical resolution. Present it as an alternative mode
  for zero-risk enhancement, or as a complement to deconvolution.
- Do NOT process the coarsest pyramid level — it should pass through
  unchanged to preserve global brightness/contrast.
- Do NOT use a large number of samples for 8-bit output — S=20-30 is
  sufficient. For our float32 12-bit pipeline, S=40-60 is appropriate.
- Do NOT try to make the pyramid utilities overly generic — they should
  handle float32 images with mirror-boundary handling, that's all.
- Do NOT reuse `gaussian_blur()` from `src/gaussian_blur.cpp` for the
  pyramid — it uses a variable-sigma kernel and doesn't subsample. The
  pyramid needs a fixed 5-tap binomial with integrated 2× subsampling.
- Do NOT confuse `sigma_r` (fraction of white_level, unitless ~0.05-0.5)
  with `sigma_r_abs` (absolute pixel value = `sigma_r * white_level`).
  The public API uses the fraction; internally multiply by white_level.

## Codebase Context

Essential project context for implementing this task in a fresh
conversation without prior knowledge of the codebase.

### Core data type

```cpp
// include/raw_mono/bayer_to_mono.h
namespace raw_mono {
struct MonoImage {
    std::vector<float> data;   // [row * width + col], single channel
    int width  = 0;
    int height = 0;
    float white_level = 0.0f;  // max valid pixel value (e.g. ~4095 for 12-bit)
};
}
```

All detail enhancement operates on `MonoImage` — the output of
Bayer-to-mono fusion (stage 7). Pixel values are float32 in `[0, white_level]`.

### Options struct pattern

New CLI options are added to `src/cli_options.h` as fields on the
`Options` struct:

```cpp
// src/cli_options.h
struct Options {
    // ... existing fields ...
    // Capture sharpening
    bool  sharpen             = false;
    float sharpen_sigma       = 0.0f;
    // Clarity
    float clarity             = 0.0f;
    float clarity_radius      = 60.0f;
    // Add new fields here following the same pattern
};
```

CLI flag parsing is in `src/cli_parser.cpp` using a simple
`if (arg == "--flag-name")` chain with `std::strtof`/`std::strtol` for
values.

### Build and test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DTEST_RAW_FILE=test/samples/olympus_em10.ORF
cmake --build build
ctest --test-dir build
```

### Test framework

Tests use project-local macros (no external framework):

```cpp
#define RUN_TEST(fn) do { ++tests_run; printf("  %-50s ", #fn); \
    try { fn(); ++tests_passed; printf("PASS\n"); } \
    catch (const std::exception& e) { printf("FAIL: %s\n", e.what()); } \
    } while(0)
#define ASSERT(cond) do { if (!(cond)) \
    throw std::runtime_error("assertion failed: " #cond); } while(0)
#define ASSERT_NEAR(a, b, tol) // checks |a - b| <= tol

int main() {
    RUN_TEST(test_foo);
    printf("\n%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
```

See `test/test_denoise.cpp` for a full example.

## Dependencies

None — pure C++ with OpenMP. No external libraries needed.
