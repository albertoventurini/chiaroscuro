# Task: Optimize and Improve Capture Sharpening

## Goal

Two tracks:

1. **Performance (items 1-4):** Optimize `capture_sharpen()` and its
   underlying `gaussian_blur()` for wall-clock performance on full-resolution
   images (4640x3472, 16.1M pixels). Items 1-3 must produce bit-identical
   output; item 4 may differ slightly (convergence-based early exit).

2. **Quality (items 5-6):** Add noise-aware blend masking and auto-radius
   estimation, as used by RawTherapee and darktable. These are quality
   improvements that prevent noise amplification and automatically select
   optimal sharpening parameters.

## Background

### Current implementation

**Capture sharpening** (`src/capture_sharpen.cpp`):
Richardson-Lucy deconvolution. Default parameters: sigma=0.5, 15 iterations.
Each iteration calls `gaussian_blur()` twice (once on the estimate, once on
the ratio image). Total: **30 Gaussian blur passes** per sharpening operation.

```
for each iteration:
    blurred    = gaussian_blur(estimate, sigma)       // pass 1
    ratio      = observed / (blurred + eps)
    correction = gaussian_blur(ratio, sigma)           // pass 2
    estimate   = estimate * correction
```

**Gaussian blur** (`src/gaussian_blur.cpp`):
Separable convolution with two code paths:
- sigma < 3.0: direct Gaussian kernel (our case: sigma=0.5, radius=2, 5 taps)
- sigma >= 3.0: 3-pass iterated box blur (used by clarity, not by sharpening)

Each call allocates a temporary buffer (`std::vector<float>`, 64MB for 16.1M
pixels) for the intermediate horizontal-to-vertical result.

### Where the time goes

With sigma=0.5 and 15 iterations:
- 30 calls to `gaussian_blur()`, each allocating a 64MB temp buffer
- 60 convolution passes (30 horizontal + 30 vertical), each touching 16.1M
  pixels with a 5-tap kernel
- `mirror()` called on every pixel/tap combination, including interior pixels
  that can never be out of bounds

### Other callers of gaussian_blur()

`gaussian_blur()` is also used by `apply_clarity()` in `src/jpeg_pipeline.cpp`
(single call, large sigma). The optimizations must not break this usage. The
function signature should remain the same for the simple single-call API, but
capture sharpening should use a lower-level API that avoids repeated allocation.

### OpenMP availability

OpenMP is already configured in `CMakeLists.txt`:
- `find_package(OpenMP)` at line 16
- `target_link_libraries(raw-mono PRIVATE OpenMP::OpenMP_CXX)` at line 60
- Also linked for `test_denoise` at line 340
- **NOT** linked for `test_pipeline` — must be added (see item 1 below)

### Current CLI and Options struct

Sharpening is controlled by `src/cli_options.h`:

```cpp
// In struct Options:
float sharpen_sigma       = 0.0f;    // 0 = disabled
int   sharpen_iterations  = 15;
float sharpen_damping     = 0.0f;
```

There is no `bool sharpen` field. Sharpening is enabled when
`sharpen_sigma > 0.0f`. The `--capture-sharpen <sigma>` CLI flag sets
`opts.sharpen_sigma`. This must be extended for auto-radius mode
(item 6) — see that item for the required changes.

### Pipeline code paths

There are **two separate code paths** in `pipeline_runner.cpp` that
construct `CaptureSharpParams`:

1. **AMaZE path** (line ~104-154): calls `amaze_desaturate()` directly,
   no `ProcessingBuffer` available. Sharpening guard: `if (opts.sharpen_sigma > 0.0f)`.
2. **Main pipeline** (line ~519-529): runs the full upstream pipeline
   through `ProcessingBuffer` then fusion. Same guard.

Both paths must be updated for items 5 and 6. The AMaZE path has no
`ProcessingBuffer`, so auto-radius estimation (item 6) cannot work
there — see that item for how to handle this.

### Test infrastructure

Existing tests in `test/test_pipeline.cpp` (lines 1415-1560):
- `test_capture_sharpen_noop_when_disabled`
- `test_capture_sharpen_noop_zero_iterations`
- `test_capture_sharpen_increases_edge_contrast`
- `test_capture_sharpen_output_clamped`
- `test_capture_sharpen_damping`
- `test_capture_sharpen_uniform_unchanged`

These use small synthetic images. They must continue to pass unchanged.

## Implementation Plan

### Item 1: OpenMP threading for Gaussian blur

**Files:** `src/gaussian_blur.cpp`, `CMakeLists.txt`

Add `#pragma omp parallel for` to the horizontal and vertical blur passes.
Each row (horizontal) is independent — no data races. The vertical pass
is also parallelised over rows (each thread writes a distinct output row).

For the **direct Gaussian** path (sigma < 3.0):

```cpp
static void gaussian_blur_h(const float* src, float* dst, int w, int h,
                            const float* kernel, int radius)
{
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        // ... existing per-row code unchanged ...
    }
}

static void gaussian_blur_v(const float* src, float* dst, int w, int h,
                            const float* kernel, int radius)
{
    // Parallelize over rows — each thread writes a distinct output row,
    // no false sharing. Reads span radius*2+1 rows at the same columns.
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        float* out = dst + y * w;
        for (int x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += src[mirror(y + k, h) * w + x] * kernel[k + radius];
            out[x] = sum;
        }
    }
}
```

For the **box blur** path (sigma >= 3.0): same treatment for `box_blur_h`
(parallelize over rows). For `box_blur_v`, the current code already has
the outer loop over columns (`for (int x = 0; x < w; ++x)`), with each
column maintaining an independent running sum. Simply add
`#pragma omp parallel for schedule(static)` to that outer `x` loop.

**Per-pixel loops in `capture_sharpen()`:** The ratio computation
(`ratio[i] = observed[i] / (blurred[i] + eps)`) and the multiplicative
update (`img.data[i] = clamp(img.data[i] * blurred[i], ...)`) are also
embarrassingly parallel. Add `#pragma omp parallel for schedule(static)`
to these loops as well.

**CMakeLists.txt**: Add OpenMP to `test_pipeline` target. Find the
`test_pipeline` target section and add:

```cmake
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_pipeline PRIVATE OpenMP::OpenMP_CXX)
endif()
```

### Item 2: Eliminate mirror() from interior pixels

**Files:** `src/gaussian_blur.cpp`

For sigma=0.5, radius=2. Only the first/last `radius` pixels of each row
(horizontal) or column (vertical) need boundary reflection. The interior
can use direct array indexing with no bounds checking.

Split each pass into three regions: left/top border, interior, right/bottom
border.

**Horizontal pass example:**

```cpp
static void gaussian_blur_h(const float* src, float* dst, int w, int h,
                            const float* kernel, int radius)
{
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* row = src + y * w;
        float* out = dst + y * w;

        // Left border: x = 0 .. radius-1
        for (int x = 0; x < radius && x < w; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += row[mirror(x + k, w)] * kernel[k + radius];
            out[x] = sum;
        }

        // Interior: x = radius .. w-radius-1 (no bounds check needed)
        for (int x = radius; x < w - radius; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += row[x + k] * kernel[k + radius];
            out[x] = sum;
        }

        // Right border: x = w-radius .. w-1
        for (int x = std::max(radius, w - radius); x < w; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += row[mirror(x + k, w)] * kernel[k + radius];
            out[x] = sum;
        }
    }
}
```

**Vertical pass:** Same border/interior split on `y` ranges. Border rows
(`y < radius` or `y >= h - radius`) use `mirror()`; interior rows use
direct `src[(y + k) * w + x]` indexing.

This removes the `mirror()` call (branch + clamp) from ~99.9% of pixels
for full-resolution images (border pixels: `2 * radius * (w + h) * 2` out
of `w * h` total).

### Item 3: Buffer reuse across RL iterations

**Files:** `src/capture_sharpen.cpp`, `src/gaussian_blur.cpp`,
`include/raw_mono/gaussian_blur.h`

Currently `gaussian_blur()` allocates a `std::vector<float>(w * h)` temp
buffer on every call. With 30 calls during sharpening, that's 30 x 64MB of
allocation churn.

**Step A:** Add a new overload that accepts a pre-allocated temp buffer:

```cpp
// In include/raw_mono/gaussian_blur.h:
// Low-level overload: caller provides scratch buffer (must be w*h floats).
// Avoids allocation. tmp may NOT alias src or dst.
// tmp is used as the intermediate buffer between the horizontal and
// vertical passes: horizontal writes src -> tmp, vertical writes tmp -> dst.
void gaussian_blur(const float* src, float* dst, int w, int h, float sigma,
                   float* tmp);
```

**Step B:** Refactor `gaussian_blur.cpp`. The existing public function
becomes a thin wrapper. **Both code paths** must use `tmp`:

- sigma < 3.0 (direct Gaussian): `gaussian_blur_h(src, tmp, ...)` then
  `gaussian_blur_v(tmp, dst, ...)`.
- sigma >= 3.0 (box blur): pass 1 does `box_blur_h(src, tmp, ...)`
  then `box_blur_v(tmp, dst, ...)`. Passes 2 and 3 ping-pong between
  `dst` and `tmp`: `box_blur_h(dst, tmp, ...)`, `box_blur_v(tmp, dst, ...)`.
  This is the same pattern the current code uses with its locally-allocated
  `tmp` — just with an externally-provided buffer.

```cpp
void gaussian_blur(const float* src, float* dst, int w, int h, float sigma)
{
    std::vector<float> tmp(w * h);
    gaussian_blur(src, dst, w, h, sigma, tmp.data());
}

void gaussian_blur(const float* src, float* dst, int w, int h, float sigma,
                   float* tmp)
{
    // ... both sigma < 3 and sigma >= 3 paths, using tmp ...
}
```

**Step C:** Update `capture_sharpen()` to allocate one temp buffer and
reuse it:

```cpp
void capture_sharpen(MonoImage& img, const CaptureSharpParams& params)
{
    // ...
    std::vector<float> blur_tmp(n);   // single allocation for all blur calls

    for (int iter = 0; iter < params.iterations; ++iter) {
        gaussian_blur(img.data.data(), blurred.data(),
                      img.width, img.height, params.sigma, blur_tmp.data());
        // ... ratio computation ...
        gaussian_blur(ratio.data(), blurred.data(),
                      img.width, img.height, params.sigma, blur_tmp.data());
        // ... update ...
    }
}
```

`apply_clarity()` in `src/jpeg_pipeline.cpp` continues to use the simple
single-call overload — no change needed there.

**Data race safety:** No risk. The `tmp` buffer is only used within a
single `gaussian_blur()` call as the intermediate between horizontal and
vertical passes. Within that call, the OpenMP threads partition rows with
no overlap. Between RL iterations, execution is sequential.


### Item 4: RL convergence monitoring (early termination)

**Files:** `src/capture_sharpen.cpp`, `include/raw_mono/capture_sharpen.h`

Richardson-Lucy converges at different rates. Flat/smooth regions converge
in 3-5 iterations; fine edges may need 10-15. Over-iterating amplifies
noise in already-converged regions.

**Algorithm:**

After the multiplicative update each iteration, compute the maximum
absolute relative change. Since `estimate_new = estimate_old * correction`,
the relative change is simply `|correction - 1.0|`. The correction
(`blurred[]` after the second `gaussian_blur()`) is already computed —
no extra storage or computation needed.

**Implementation — fuse convergence check with the update loop** to avoid
a redundant pass over the image:

```cpp
// In CaptureSharpParams, add:
float convergence = 1e-3f;  // relative change threshold for early exit
                             // 0 = disable (always run all iterations)
bool  verbose     = false;   // print convergence info

// In the iteration loop:
for (int iter = 0; iter < params.iterations; ++iter) {
    // ... blur, ratio, correction as before ...

    // Apply update, optionally tracking convergence
    if (params.convergence > 0.0f) {
        float max_change = 0.0f;
        #pragma omp parallel for reduction(max:max_change) schedule(static)
        for (int i = 0; i < n; ++i) {
            float correction = blurred[i];
            max_change = std::max(max_change, std::abs(correction - 1.0f));
            img.data[i] = std::clamp(img.data[i] * correction, 0.0f, wl);
        }

        if (max_change < params.convergence) {
            if (params.verbose)
                std::printf("  RL converged at iteration %d/%d"
                            " (max_change=%.2e)\n",
                            iter + 1, params.iterations, max_change);
            break;
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
            img.data[i] = std::clamp(img.data[i] * blurred[i], 0.0f, wl);
    }
}
```

Set `params.verbose` from `opts.verbose` in `src/pipeline_runner.cpp` where
`CaptureSharpParams` is constructed — in **both** the AMaZE path (line ~122)
and the main pipeline path (line ~521).

**Quality note:** This may produce slightly different output compared to
fixed-iteration RL, because some images may stop early (e.g. iteration 12
instead of 15). The result is still a valid RL estimate — arguably better
because it avoids noise amplification from unnecessary iterations. The
default threshold (1e-3 = 0.1% max relative change) is conservative.


### Item 5: Noise-aware blend mask

**Files:** `src/capture_sharpen.cpp`, `include/raw_mono/capture_sharpen.h`

**Problem:** The current RL implementation applies the same deconvolution
to every pixel. In smooth/flat regions (sky, out-of-focus areas), RL
amplifies noise without recovering detail. Both RawTherapee and darktable
solve this with a per-pixel blend mask that gates the RL correction:
textured/edge regions get full sharpening, smooth regions get none.

**Relationship to item 4 (convergence monitoring):** Item 4 is a global
performance optimisation — it stops the entire RL loop when all pixels
have converged. Item 5 is a local quality improvement — it controls *how
much* each pixel is sharpened on every iteration. They are complementary:
without item 5, smooth regions accumulate noise amplification on every
iteration until item 4 finally stops the loop. With item 5, smooth regions
are protected from the start regardless of iteration count. Item 5 is the
higher-impact change for quality; item 4 is a performance bonus on top.

**Algorithm (adapted from darktable's `_modify_blend` in
`src/iop/demosaicing/capture.c`):**

Before the RL loop, compute a blend mask `blend[i]` in [0, 1] for each
pixel of the MonoImage.

1. For each pixel, compute local statistics over a cross-shaped 21-pixel
   neighbourhood (3 rows x 5 cols centre band + 3 cols in rows +-2).
   This is the same neighbourhood shape darktable uses:

   ```cpp
   // Centre band: 3 rows x 5 cols = 15 pixels
   float sum = 0, sum_sq = 0;
   for (int dy = -1; dy <= 1; ++dy)
       for (int dx = -2; dx <= 2; ++dx) {
           float v = img[clamp(y+dy, 0, h-1) * w + clamp(x+dx, 0, w-1)];
           sum += v; sum_sq += v * v;
       }
   // Arms: 3 cols in rows +-2 = 6 pixels
   for (int dx = -1; dx <= 1; ++dx) {
       float v1 = img[clamp(y-2, 0, h-1) * w + clamp(x+dx, 0, w-1)];
       float v2 = img[clamp(y+2, 0, h-1) * w + clamp(x+dx, 0, w-1)];
       sum += v1 + v2; sum_sq += v1*v1 + v2*v2;
   }
   // count = 21
   ```

2. Compute a modified coefficient of variation. Darktable uses
   `sqrt(mean)` in the denominator instead of `mean`, making it more
   sensitive to Poisson noise where `std_dev ~ sqrt(signal)`. Note:
   this uses population variance (dividing by N=21, not N-1=20), matching
   darktable's implementation — do not "fix" to sample variance.

   ```cpp
   float variance = std::max(0.0f, sum_sq - sum * sum / 21.0f);
   float std_dev  = std::sqrt(variance / 21.0f);
   float mean     = std::max(1e-6f, sum / 21.0f);
   float modified_cv = std_dev / std::sqrt(mean);
   float t = std::log(1.0f + modified_cv);
   ```

3. Map through a sigmoid to produce the blend weight:

   ```cpp
   float tscale = 200.0f;
   float offset = -2.5f + tscale * threshold / 2.0f;
   float weight = 1.0f / (1.0f + std::exp(offset - tscale * t));
   blend[i] = std::clamp(weight, 0.0f, 1.0f);
   ```

4. The threshold auto-derives from ISO and sensor bit depth:

   ```cpp
   static float sharpen_threshold(float iso, int bits_per_sample) {
       float threshold = 0.4f;
       if (bits_per_sample > 12) threshold -= 0.07f;  // 14-bit sensor
       // Clamp ISO to [100, 1000]; default to 400 (conservative middle)
       // if ISO is unknown (0 or negative).
       float eff_iso = (iso > 0.0f) ? std::clamp(iso, 100.0f, 1000.0f) : 400.0f;
       float iso_factor = (600.0f - eff_iso) / 100.0f;
       threshold -= 0.012f * iso_factor;
       return threshold;
   }
   ```

   At ISO 100: threshold ~ 0.34 (more sharpening allowed).
   At ISO 400 or unknown: threshold ~ 0.38 (moderate, safe default).
   At ISO 1000: threshold ~ 0.45 (more conservative).

   Note: `bits_per_sample` is used instead of `white_level` for the
   bit-depth check because raw white levels may be below the nominal
   maximum (e.g. the Olympus E-M10 is 12-bit but has `white_level ~= 4028`,
   which is below 4096). Derive `bits_per_sample` from the raw white level:
   `int bits = (int)std::ceil(std::log2(raw_white_level + 1))`.

   **Data scale caveat:** These sigmoid parameters (`tscale=200`,
   `offset=-2.5`) are calibrated for darktable's data range (raw
   demosaiced values). Our fused MonoImage values may be scaled
   differently due to WB gains and colour filter weights. After
   implementing, verify the mask produces a reasonable distribution
   (not all-0 or all-1) on the test image. If needed, normalise the
   MonoImage data to [0, 1] before computing the mask, or adjust `tscale`.

**Applying the mask in the RL loop:**

After computing the RL correction each iteration, blend between the
correction and identity (1.0) using the mask:

```cpp
// Instead of: estimate = estimate * correction
// Do:         estimate = estimate * lerp(1.0, correction, blend)
for (int i = 0; i < n; ++i) {
    float effective = 1.0f + blend[i] * (blurred[i] - 1.0f);
    img.data[i] = std::clamp(img.data[i] * effective, 0.0f, wl);
}
```

Where `blend[i] = 0` (smooth): correction = 1.0, no sharpening.
Where `blend[i] = 1` (textured): full RL correction applied.

**CaptureSharpParams additions:**

```cpp
bool  noise_mask       = true;   // enable noise-aware blend mask
float iso              = 0.0f;   // from EXIF (0 = unknown)
int   bits_per_sample  = 12;     // sensor bit depth (for threshold calc)
```

**Integration in `pipeline_runner.cpp` — both paths:**

Main pipeline path (line ~521):
```cpp
sp.iso             = img.iso;
sp.bits_per_sample = (int)std::ceil(std::log2(img.white_level + 1.0f));
```

AMaZE path (line ~122): same fields must be set. The `RawImage img` is
available in both paths (it's loaded at the top of `run_pipeline()`).
```cpp
sp.iso             = img.iso;
sp.bits_per_sample = (int)std::ceil(std::log2(img.white_level + 1.0f));
```

**CLI:** No new flags needed. The mask is on by default. Add
`--no-sharpen-mask` to disable (for comparison/debugging). Add the flag
to `cli_options.h` as `bool no_sharpen_mask = false;` and wire it to
`sp.noise_mask = !opts.no_sharpen_mask;`.

**Performance note:** The blend mask is computed once before the RL loop
(single pass, parallelisable with OpenMP). The per-pixel blend in the
update loop adds one multiply and one add per pixel per iteration —
negligible cost.


### Item 6: Auto-radius estimation from raw Bayer data

**Files:** new `src/auto_radius.cpp`, new `include/raw_mono/auto_radius.h`,
`src/pipeline_runner.cpp`, `src/cli_options.h`, `src/cli_parser.cpp`,
`CMakeLists.txt`

**Problem:** The optimal RL sigma depends on the camera + lens + aperture.
Users currently must guess a value. Both RawTherapee and darktable estimate
sigma automatically from the raw CFA data.

**Algorithm (darktable's centre-crop variant, from `_calcRadiusBayer` and
`_calc_auto_radius` in `src/iop/demosaicing/capture.c`, originally by Ingo
Weyrich for RawTherapee's `rtengine/capturesharpening.cc`):**

The key insight: on a Bayer sensor, the maximum intensity ratio between
adjacent same-colour (green) pixels is bounded by the optical PSF. A
sharper lens allows higher ratios; a blurrier lens reduces them. For a
Gaussian PSF with diagonal pixel separation d=sqrt(2):

```
maxRatio = exp(d² / 2σ²) = exp(1/σ²)
```

Inverting: **`σ = sqrt(1 / ln(maxRatio))`**

**Analysis region:** Centre 60% of the image only (darktable's approach).
Lenses are sharpest in the centre; including corners would overestimate
blur and cause over-sharpening in the centre. Under-sharpening soft corners
is the better failure mode. A corner boost parameter can be added later.

**Data source:** The `ProcessingBuffer` after channel normalisation but
**before** bayer-to-mono fusion. It still has CFA structure, accessible
via `buf.cfa_color(row, col)` (returns 0=R, 1=G, 2=B, 3=G2). Green
pixels are those where `cfa_color() == 1 || cfa_color() == 3`. In a
standard Bayer pattern (any of RGGB/GRBG/GBRG/BGGR), the diagonal
neighbours of a green pixel (row+1, col+-1) are also green. The code
verifies this with `cfa_color()` so it is safe for any CFA layout.

**Implementation:**

```cpp
// include/raw_mono/auto_radius.h
#ifndef RAW_MONO_AUTO_RADIUS_H
#define RAW_MONO_AUTO_RADIUS_H

namespace raw_mono {
struct ProcessingBuffer;

// Estimate optimal RL deconvolution sigma from raw Bayer CFA data.
// Analyses green-channel pixel ratios in the centre 60% of the image.
// Must be called BEFORE bayer-to-mono fusion (needs CFA structure).
// Returns estimated sigma clamped to [0.3, 1.5]. Returns 0.5 on failure.
float estimate_psf_sigma(const ProcessingBuffer& buf);

} // namespace raw_mono
#endif
```

```cpp
// src/auto_radius.cpp
#include "raw_mono/auto_radius.h"
#include "raw_mono/pipeline.h"
#include <algorithm>
#include <cmath>

namespace raw_mono {

float estimate_psf_sigma(const ProcessingBuffer& buf)
{
    const int w = buf.width, h = buf.height;
    const float* data = buf.data.data();

    // Centre 60%: skip outer 20% on each side (darktable approach)
    const int x0 = std::max(4, w / 5);
    const int x1 = std::min(w - 4, w - w / 5);
    const int y0 = std::max(4, h / 5);
    const int y1 = std::min(h - 4, h - h / 5);

    if (x1 - x0 < 40 || y1 - y0 < 40)
        return 0.5f;  // image too small for reliable estimate

    const float lower_limit = 0.01f * buf.white_level;
    const float upper_limit = 0.90f * buf.white_level;

    float max_ratio = 1.0f;

    // Note: with reduction(max:...), each thread's private max_ratio is
    // initialised to the type's lowest value, not to 1.0f. This means
    // the early-exit optimisation (mx <= max_ratio * mn) won't fire
    // until each thread finds its first valid ratio. This is correct
    // but slightly suboptimal for the first few iterations per thread.
    #pragma omp parallel for reduction(max:max_ratio) schedule(static)
    for (int row = y0; row < y1; ++row) {
        for (int col = x0; col < x1; ++col) {
            // Only green pixels
            int ch = buf.cfa_color(row, col);
            if (ch != 1 && ch != 3) continue;

            float val = data[row * w + col];
            if (val <= lower_limit) continue;

            // Diagonal neighbours: (row+1, col-1) and (row+1, col+1)
            // In any standard Bayer pattern, diagonal neighbours of
            // green are also green. The cfa_color check below verifies.
            for (int dc : {-1, 1}) {
                int nr = row + 1, nc = col + dc;
                if (nc < x0 || nc >= x1 || nr >= y1) continue;

                // Verify neighbour is green
                int nb_ch = buf.cfa_color(nr, nc);
                if (nb_ch != 1 && nb_ch != 3) continue;

                float nb = data[nr * w + nc];
                if (nb <= lower_limit) continue;

                float mx = std::max(val, nb);
                float mn = std::min(val, nb);

                if (mx <= max_ratio * mn) continue;  // not a new max
                if (mx >= upper_limit) continue;      // clipped

                // Check neighbours of the brighter pixel for clipping
                bool clipped = false;
                int br = (mx == val) ? row : nr;
                int bc = (mx == val) ? col : nc;
                for (int dy = -2; dy <= 2 && !clipped; dy += 2) {
                    for (int dx = -2; dx <= 2 && !clipped; dx += 2) {
                        if (dy == 0 && dx == 0) continue;
                        int cy = br + dy, cx = bc + dx;
                        if (cy < 0 || cy >= h || cx < 0 || cx >= w)
                            continue;
                        if (data[cy * w + cx] >= upper_limit)
                            clipped = true;
                    }
                }
                if (clipped) continue;

                max_ratio = mx / mn;
            }
        }
    }

    if (max_ratio <= 1.0f)
        return 0.5f;

    float sigma = std::sqrt(1.0f / std::log(max_ratio));
    return std::clamp(sigma, 0.3f, 1.5f);
}

} // namespace raw_mono
```

**CLI and Options changes:**

Currently, sharpening is enabled only when `sharpen_sigma > 0.0f`. For
auto-radius mode, we need to distinguish "sharpening disabled" from
"sharpening enabled with auto sigma". Required changes to `src/cli_options.h`:

```cpp
// Add new field:
bool  sharpen            = false;   // true = sharpening enabled
// Existing field semantics change:
float sharpen_sigma      = 0.0f;    // 0 = auto, >0 = explicit
```

Required changes to `src/cli_parser.cpp`:

- `--capture-sharpen auto` or `--capture-sharpen` with no numeric value:
  set `opts.sharpen = true`, `opts.sharpen_sigma = 0.0f`.
- `--capture-sharpen <sigma>` (numeric): set `opts.sharpen = true`,
  `opts.sharpen_sigma = <sigma>`.
- Update the help text to document the `auto` keyword.

Update **both** pipeline paths in `pipeline_runner.cpp` to check
`opts.sharpen` instead of `opts.sharpen_sigma > 0.0f`.

**Integration in `pipeline_runner.cpp`:**

The auto-radius must be computed from the `ProcessingBuffer` before
bayer-to-mono fusion (it needs CFA structure). The result is a float
passed later to `CaptureSharpParams`.

Main pipeline path:
```cpp
// After channel normalisation, before fusion:
float auto_sigma = 0.0f;
if (opts.sharpen && opts.sharpen_sigma <= 0.0f) {
    auto_sigma = raw_mono::estimate_psf_sigma(buf);
    if (opts.verbose)
        std::printf("  Auto-radius: sigma=%.3f\n", auto_sigma);
}

// ... later, when constructing CaptureSharpParams:
sp.sigma = (opts.sharpen_sigma > 0.0f) ? opts.sharpen_sigma : auto_sigma;
```

**AMaZE path limitation:** The AMaZE path has no `ProcessingBuffer`
(it calls `amaze_desaturate()` directly). Auto-radius cannot work there.
When `opts.sharpen && opts.sharpen_sigma <= 0.0f` in the AMaZE path,
fall back to the default sigma (0.5):

```cpp
// AMaZE path:
if (opts.sharpen) {
    raw_mono::CaptureSharpParams sp;
    sp.sigma = (opts.sharpen_sigma > 0.0f) ? opts.sharpen_sigma : 0.5f;
    if (opts.sharpen_sigma <= 0.0f && opts.verbose)
        std::printf("  Auto-radius: N/A for AMaZE mode, using default 0.5\n");
    // ... rest of sharpening setup ...
}
```

**CMakeLists.txt:** Add `src/auto_radius.cpp` to the main executable
sources and to any test targets that need it.

**Known limitations:**

- **High ISO noise sensitivity:** Noise spikes create artificially high
  ratios, underestimating sigma. The `lower_limit` threshold helps. For
  extreme ISO (> 6400), consider the 99.9th percentile ratio instead of
  the absolute maximum to exclude noise outliers.
- **No defect correction yet:** Hot pixels can dominate `max_ratio`. The
  clipping check mitigates this. Once Stage 2 is implemented, run it
  before auto-radius (RT's documentation notes auto-radius works "much
  better" after hot pixel filtering).
- **Global estimate:** One sigma for the whole image. A corner boost
  parameter can be added later (like RT's "Corner Radius Boost" slider).
- **Assumes Gaussian PSF:** Reasonable approximation for RL deconvolution;
  real optical blur also includes diffraction and aberrations.
- **AMaZE mode:** Falls back to default sigma (no `ProcessingBuffer`
  available for auto estimation).


## Implementation Order

**Performance track (items 1-4):** Independent of each other. Recommended
order: **3, 2, 1, 4**.
- Item 3 first: simplest refactor, unblocks clean buffer management.
- Item 2: restructure blur inner loops (border/interior split).
- Item 1 (OpenMP): add on top of the restructured loops.
- Item 4 last: purely a performance optimisation, less critical once item 5
  handles noise protection per-pixel.

**Quality track (items 5-6):** Independent of each other and of items 1-4.
Can be implemented in any order. Recommended: **5 before 6** — the blend
mask is the higher-impact quality change (prevents noise amplification at
every sigma value) while auto-radius is a convenience feature.

Item 6 (auto-radius) must run on the raw Bayer data **before** fusion, so
it is computed early in the pipeline but consumed later. The sigma value is
just a float passed through `CaptureSharpParams`. Item 6 also requires CLI
changes (`src/cli_options.h` and `src/cli_parser.cpp`).


## Testing

### Performance items (1-4)

1. All existing `test_capture_sharpen_*` tests must pass unchanged.
2. **Bit-exact verification (items 1-3):** Create a test that runs capture
   sharpening on a small synthetic image (e.g. 64x64 with a step edge),
   saves the output, then compares against a reference computed by the
   pre-optimization code. Use exact float equality for items 1-3.
3. **Buffer reuse overload test (item 3):** Directly test the new
   `gaussian_blur(src, dst, w, h, sigma, tmp)` overload by comparing
   its output to the original single-argument version on several inputs.
   Verify exact float equality.
4. **Convergence test (item 4):** Verify that with convergence enabled, the
   output for a smooth image matches running all 15 iterations (it should
   converge early), and for an edge image the output is within a tight
   tolerance (max pixel difference < 1e-4 x white_level).
5. **Integration test:** Run the full pipeline on the test RAW file with
   `--capture-sharpen 0.5` and verify the output is a valid JPEG/DNG.
6. Link OpenMP to `test_pipeline` in CMakeLists.txt so threaded code paths
   are exercised by tests.

### Quality items (5-6)

7. **Blend mask test:** Create a synthetic MonoImage with a sharp edge on
   the left half and uniform flat region on the right half. Run RL with
   and without the blend mask. Verify:
   - Edge region: sharpened (edge contrast increased, similar to no-mask).
   - Flat region: substantially less noise amplification with mask enabled.
   - Metric: pixel variance in the flat region should be significantly
     lower with mask-on vs mask-off after sharpening.
8. **Blend mask threshold test:** Verify that `sharpen_threshold()` returns
   lower values at low ISO (more sharpening) and higher values at high ISO
   (more conservative). Verify that ISO=0 (unknown) produces a moderate
   threshold (not the most aggressive).
9. **Blend mask data scale test:** Run the mask on the test RAW file and
   verify it produces a reasonable distribution — not all-0 or all-1.
   Print `min/mean/max` of the blend mask and verify mean is in (0.1, 0.9).
10. **Auto-radius basic test:** Create a synthetic Bayer-pattern
    `ProcessingBuffer` with a known step edge blurred by a known Gaussian
    sigma. Run `estimate_psf_sigma()` and verify the returned sigma is
    within 20% of the true value.
11. **Auto-radius clipping test:** Verify that near-saturated pixels are
    excluded (create a buffer where the maximum ratio occurs at a clipped
    pixel, and verify the returned sigma is based on non-clipped pixels).
12. **Auto-radius integration test:** Run on the test RAW file
    (`test/samples/olympus_em10.ORF`) and verify the returned sigma is in
    [0.3, 0.8] (plausible range for the E-M10 kit lens).
13. **Auto-radius AMaZE fallback test:** Verify that `--fusion amaze
    --capture-sharpen auto` uses sigma=0.5 (default fallback) and prints
    a diagnostic when verbose.
