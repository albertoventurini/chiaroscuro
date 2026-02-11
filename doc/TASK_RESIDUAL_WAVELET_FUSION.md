# Task: Wavelet-Scale-Selective Residual Fusion

Two-pass Bayer-to-mono fusion that decouples checkerboard artifact suppression
from detail preservation.  Pass 1 produces a clean, artifact-free base image
via the existing adaptive fusion.  Pass 2 recovers the detail lost during
fusion by computing a residual image, decomposing it into wavelet frequency
scales, and selectively injecting back only the scales that are free of grid
artifact.

## Background

### The Fundamental Tension in Adaptive Fusion

The current adaptive fusion (`bayer_to_mono_adaptive()` in
`src/bayer_to_mono.cpp`) suppresses the Bayer grid artifact by blending each
pixel with its cross-channel neighbours.  At each pixel, the cross-channel
difference `val_c - cross_avg` contains **both**:

1. **Grid artifact** — the Bayer pattern residual (~1-3% of white_level after
   WB normalisation), a chrominance signal modulated at the Bayer Nyquist
   frequency
2. **Real spatial detail** — edges, texture, and fine structure at the same
   spatial location

These two components are **inseparable at the single-pixel spatial scale**.
Any blend strength that suppresses the grid also attenuates real detail, and
vice versa.  This has been confirmed empirically:

- **Sub-Task A (Hamilton-Adams Laplacian)**: pushed cross_avg toward val_c,
  weakening the blend — reduced both grid suppression AND sharpness.
- **Sub-Task B (gradient-modulated blend)**: reduced blend at edges — recovered
  some sharpness but reintroduced the grid at exactly those locations.
- **Sub-Task D (bilateral range weighting)**: improved cross-channel estimate
  quality but cannot fundamentally separate grid from detail.

See `DEVLOG.md` entries for 2026-02-10 and 2026-02-11 for the full findings.

### Why Two Passes Can Break the Tradeoff

The grid artifact has a specific **frequency-domain signature**.  From
Alleysson, Susstrunk, Herault (IEEE TIP 2005):

```
CFA(x,y) = L(x,y) + C1(x,y)·cos(πx) + C2(x,y)·cos(πy) + C3(x,y)·cos(πx)·cos(πy)
```

Where:
- `L(x,y)` = luminance baseband (full resolution, up to sensor Nyquist)
- `C1·cos(πx)` = chrominance at horizontal half-Nyquist `(π, 0)`
- `C2·cos(πy)` = chrominance at vertical half-Nyquist `(0, π)`
- `C3·cos(πx)·cos(πy)` = chrominance at diagonal Nyquist `(π, π)`

The grid artifact IS C1/C2/C3 leaking into the luminance estimate.  These
components occupy **narrow frequency bands** around three specific modulation
points.  Real image detail (luminance L) is **broadband** — spread across all
frequencies.

At a single pixel, L and C are superimposed and inseparable.  But across a
**neighbourhood of pixels**, they separate in the frequency domain because C
is narrowband while L is broadband.

**This is why two passes work:**
- Pass 1 operates at the pixel level (spatial domain, can't separate grid
  from detail) — it produces a clean base by blending.
- Pass 2 operates at the image level (frequency domain, CAN separate them) —
  it recovers the lost detail by filtering the residual to remove only the
  grid frequency bands.

### The Key Insight: Scale Separation

The grid artifact energy is almost entirely confined to the **finest wavelet
scale** (period ~2 pixels, covering the Bayer Nyquist frequency and its
immediate neighbourhood).  Mid-frequency detail (period 4px and above) has
**zero grid artifact energy**.

This means:
- **Wavelet scales 2+** of the residual contain **only real detail** and can
  be injected back losslessly — no filtering, no attenuation, no compromise.
- **Only wavelet scale 1** (the finest) contains the grid artifact mixed with
  the finest real detail.  Only this scale needs careful treatment.

The mid-frequency content deficit (MF% 1.88 vs RawTherapee's 4.15 — see
metrics below) lives in scales 2+.  This approach recovers it perfectly.

### Current Metrics (Olympus E-M10, ISO 200, full frame, JPEG-normalised)

| Metric          | adaptive | direct  | rawtherapee |
|-----------------|----------|---------|-------------|
| cb/hf           | 0.0099   | 0.0210  | 0.0060      |
| p99 sharpness   | 69.9     | 73.4    | 117.9       |
| hf_rms_edges    | 6.98     | 15.06   | 22.71       |
| MF%             | 1.88     | 2.00    | 3.93        |
| hf_rms_flat     | 3.97     | 6.45    | 22.93       |

Note: part of RawTherapee's sharpness advantage comes from capture sharpening
(Richardson-Lucy deconvolution), not just better demosaicing.

### Supersedes

This task supersedes `TASK_ADVANCED_FUSION.md` Sub-Task B (Residual Correction
Fusion).  That sub-task proposed a single notch filter on the full residual.
This task refines the approach by decomposing the residual into wavelet scales,
which allows lossless recovery of mid-frequency detail (scales 2+) and
restricts lossy filtering to only the finest scale.


## Algorithm

### Overview

```
Pass 1:
  direct   = bayer_to_mono_direct(buf)         // Level 1: sharp, has grid
  adaptive = bayer_to_mono_adaptive(buf)       // Level 2: clean, detail-softened
  alpha    = compute_alpha_map(buf)            // Colour-strength map [0,1]

Pass 2:
  residual = direct - adaptive                 // Everything lost during fusion

  Decompose residual into wavelet scales via à trous:
    scale_1  (finest, period ~2px):  grid artifact + finest real detail
    scale_2  (period ~4px):          ONLY real detail
    scale_3  (period ~8px):          ONLY real detail
    ...
    residual_lowpass:                ONLY real detail

  Reconstruct:
    output = adaptive                          // Clean base
           + scale_2 + ... + residual_lowpass  // Mid-freq detail (LOSSLESS)
           + treat_scale_1(scale_1, alpha)     // Finest scale (filtered)
```

### Step-by-Step

#### Step 1: Compute the Three Source Images

Compute all three from the same `ProcessingBuffer`:

```cpp
// Direct readout: just copy all Bayer pixels as-is (strength=0)
MonoImage direct = bayer_to_mono(buf, /*strength=*/0.0f);

// Adaptive fusion: current best algorithm with caller's params
MonoImage adaptive = bayer_to_mono_adaptive(buf, adaptive_params);
```

The caller passes `AdaptiveFusionParams` which may include noise-aware
thresholds.  The adaptive fusion runs with whatever settings produce the
cleanest base image — the detail recovery in pass 2 compensates for any
detail loss.

#### Step 2: Compute Colour-Strength Alpha Map

Reuse the `compute_alpha_map()` function from `src/freq_fusion.cpp` (currently
`static` — will need to be made available; see Implementation section).

```cpp
std::vector<float> alpha(npix);
compute_alpha_map(buf, alpha.data(), lo, hi, eps, noise_aware);
```

This produces a per-pixel value in [0, 1]:
- `alpha ≈ 0`: neutral area (no grid artifact in residual)
- `alpha ≈ 1`: coloured area (grid artifact present in residual)

#### Step 3: Compute Residual

```cpp
std::vector<float> residual(npix);
for (size_t i = 0; i < npix; ++i)
    residual[i] = direct.data[i] - adaptive.data[i];
```

The residual equals `blend * (val_c - cross_avg)` at each pixel — the detail
that adaptive fusion removed.  In neutral areas (blend ≈ 0), the residual is
near zero.  In coloured areas, it contains both lost real detail and the grid
artifact that the adaptive fusion was trying to suppress.

#### Step 4: Wavelet Decomposition of Residual

Use à trous stationary wavelet decomposition (same B3-spline kernel as
`freq_fusion.cpp`).  Decompose the residual into `N` detail scales plus a
lowpass residual:

```
residual = detail_1 + detail_2 + ... + detail_N + lowpass_N
```

Where `detail_j = smooth_{j-1} - smooth_j` and `smooth_0 = residual`.

Use `N = 3` scales by default (configurable).  More scales separate more
frequency bands but add computation.  Since the residual is typically small
in magnitude, 3 scales provide sufficient separation:
- Scale 1: period ~2px (contains the grid artifact)
- Scale 2: period ~4px
- Scale 3: period ~8px
- Lowpass: everything coarser than 8px

The existing `atrous_blur()` function in `src/freq_fusion.cpp` performs the
B3-spline convolution needed for each scale (currently `static` — will need
to be made available; see Implementation section).

#### Step 5: Treat Scale 1 (Finest Detail)

Scale 1 is the only one that contains grid artifact energy.  Apply a notch
filter to remove the chrominance modulation frequencies, then modulate by the
alpha map:

**Notch filter on scale 1:**

Apply a separable 3-tap notch filter `[1/4, 1/2, 1/4]` to the scale 1 detail
coefficients.  This kernel has:
- Unity gain at DC (frequency 0)
- A zero at Nyquist (frequency π)
- Smooth roll-off between them

Applied separably (horizontal then vertical), it creates nulls at all three
chrominance modulation frequencies: (π, 0), (0, π), and (π, π).

Since this filter only operates on the finest wavelet scale (which spans
roughly the top octave of the frequency spectrum), any collateral attenuation
of near-Nyquist detail affects only the very finest image detail — and only
within coloured areas (due to the alpha modulation below).

A sharper 5-tap filter `[-1/16, 4/16, 10/16, 4/16, -1/16]` provides a
narrower null but costs more.  Start with the 3-tap and evaluate whether
quality warrants upgrading.

**Spatially-adaptive injection:**

```cpp
for (size_t i = 0; i < npix; ++i) {
    float s1_filtered = notch_filtered_scale1[i];
    float s1_raw      = scale1[i];
    float a           = alpha[i];

    // Neutral areas: inject raw scale 1 (no grid artifact there)
    // Coloured areas: inject notch-filtered scale 1 (grid removed)
    float s1_out = (1.0f - a) * s1_raw + a * s1_filtered;

    // Optional global strength parameter for fine-tuning
    scale1_contribution[i] = s1_out;
}
```

In neutral areas (`alpha ≈ 0`), the unfiltered scale 1 is injected — maximum
fine detail, no quality loss.  In coloured areas (`alpha ≈ 1`), the notch-
filtered version is used — grid artifact removed, with some near-Nyquist
attenuation as the only quality cost.

#### Step 6: Reconstruct Output

```cpp
for (size_t i = 0; i < npix; ++i) {
    float recovered = scale1_contribution[i];
    for (int j = 2; j <= num_scales; ++j)
        recovered += detail_scales[j][i];   // scales 2+ injected fully
    recovered += lowpass[i];                 // lowpass injected fully

    output[i] = adaptive.data[i] + strength * recovered;
    output[i] = std::clamp(output[i], 0.0f, white_level);
}
```

The `strength` parameter (default 1.0) controls the overall amount of detail
recovery.  At `strength=0`, the output is identical to the adaptive fusion.
At `strength=1.0`, full recovery.

### Memory Layout

Total float buffers needed (each W×H):

| Buffer         | Lifetime         | Purpose                              |
|----------------|------------------|--------------------------------------|
| `direct`       | full             | Direct readout MonoImage             |
| `adaptive`     | full → output    | Adaptive fusion MonoImage → becomes output |
| `alpha`        | full             | Colour-strength map                  |
| `residual`     | reused as smooth | direct - adaptive, then wavelet work |
| `blurred`      | wavelet temp     | à trous blur output                  |
| `tmp`          | wavelet temp     | Separable convolution intermediate   |
| `scale1`       | until step 6     | Finest wavelet detail coefficients   |
| `notch_tmp`    | step 5 only      | Notch filter temp buffer             |

Peak memory: **8 × W×H × 4 bytes**.  For a 4640×3472 image:
`8 × 16,140,800 × 4 = ~490 MB`.

Possible optimisations (implement later if needed):
- Scales 2+ can be accumulated directly into the output during the wavelet
  decomposition loop, avoiding separate storage per scale.
- `direct` can be freed after computing `residual`.
- `notch_tmp` is only needed during the notch filter of scale 1.

Recommended approach: **accumulate scales 2+ into the output in-place** during
the wavelet loop.  This means only scale 1 needs separate storage.  See
pseudocode below.


## Pseudocode (Full Implementation)

```cpp
MonoImage bayer_to_mono_residual(const ProcessingBuffer& buf,
                                  const ResidualFusionParams& params)
{
    const int W = buf.width, H = buf.height;
    const size_t npix = (size_t)W * H;

    // ── Pass 1: Compute direct and adaptive ──

    MonoImage direct = bayer_to_mono(buf, /*strength=*/0.0f);
    MonoImage adaptive = bayer_to_mono_adaptive(buf, params.adaptive);

    // ── Colour-strength alpha map ──

    std::vector<float> alpha(npix);
    compute_alpha_map(buf, alpha.data(),
                      params.adaptive.lo_threshold,
                      params.adaptive.hi_threshold,
                      params.adaptive.epsilon,
                      params.adaptive.noise_aware);

    // ── Pass 2: Residual decomposition and injection ──

    // Compute residual.  Reuse direct.data as the 'smooth' buffer.
    std::vector<float>& smooth = direct.data;
    for (size_t i = 0; i < npix; ++i)
        smooth[i] -= adaptive.data[i];
    // smooth now holds the residual

    std::vector<float> blurred(npix);
    std::vector<float> tmp(npix);
    std::vector<float> scale1;              // saved for later treatment

    // Accumulator for scales 2+ (starts at 0)
    std::vector<float> recovered(npix, 0.0f);

    int num_scales = std::clamp(params.num_scales, 2, 5);
    // (auto-clamp for small images, same logic as freq_fusion.cpp)

    for (int j = 1; j <= num_scales; ++j) {
        int spacing = 1 << (j - 1);

        atrous_blur(smooth.data(), blurred.data(), tmp.data(), W, H, spacing);

        if (j == 1) {
            // Save scale 1 for separate treatment
            scale1.resize(npix);
            for (size_t i = 0; i < npix; ++i)
                scale1[i] = smooth[i] - blurred[i];
        } else {
            // Scales 2+: accumulate directly into recovered (lossless)
            for (size_t i = 0; i < npix; ++i)
                recovered[i] += smooth[i] - blurred[i];
        }

        std::swap(smooth, blurred);
    }

    // Add lowpass residual (always lossless)
    for (size_t i = 0; i < npix; ++i)
        recovered[i] += smooth[i];

    // ── Treat scale 1: notch filter + alpha modulation ──

    // Apply separable 3-tap notch [1/4, 1/2, 1/4] to scale1
    std::vector<float> notched(npix);
    notch_filter_3tap(scale1.data(), notched.data(), tmp.data(), W, H);

    // Spatially-adaptive blend: neutral → raw scale1, coloured → notched
    for (size_t i = 0; i < npix; ++i) {
        float s1 = (1.0f - alpha[i]) * scale1[i] + alpha[i] * notched[i];
        recovered[i] += s1;
    }

    // ── Reconstruct ──

    MonoImage out;
    out.width = W;
    out.height = H;
    out.white_level = adaptive.white_level;
    out.data = std::move(adaptive.data);

    float strength = params.strength;
    for (size_t i = 0; i < npix; ++i) {
        out.data[i] += strength * recovered[i];
        out.data[i] = std::clamp(out.data[i], 0.0f, out.white_level);
    }

    return out;
}
```

### Notch Filter Implementation

The 3-tap separable notch filter `[1/4, 1/2, 1/4]`:

```cpp
// Apply separable 3-tap notch filter: [1/4, 1/2, 1/4]
// Has unity gain at DC, zero at Nyquist (π).
// src → horizontal pass → tmp → vertical pass → dst.
static void notch_filter_3tap(const float* src, float* dst, float* tmp,
                               int width, int height)
{
    // Horizontal pass: src → tmp
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int xl = (x > 0) ? x - 1 : 1;             // mirror at border
            int xr = (x < width - 1) ? x + 1 : width - 2;
            tmp[y * width + x] = 0.25f * src[y * width + xl]
                               + 0.50f * src[y * width + x]
                               + 0.25f * src[y * width + xr];
        }
    }
    // Vertical pass: tmp → dst
    for (int y = 0; y < height; ++y) {
        int ya = (y > 0) ? y - 1 : 1;
        int yb = (y < height - 1) ? y + 1 : height - 2;
        for (int x = 0; x < width; ++x) {
            dst[y * width + x] = 0.25f * tmp[ya * width + x]
                               + 0.50f * tmp[y * width + x]
                               + 0.25f * tmp[yb * width + x];
        }
    }
}
```

The 5-tap alternative `[-1/16, 4/16, 10/16, 4/16, -1/16]` has a narrower
null (sharper notch) but uses negative lobes.  If the 3-tap version
attenuates too much near-Nyquist detail (visible as softness in fine texture
within coloured areas), switch to the 5-tap.  The same separable structure
applies, just with a 5-element kernel and appropriate mirror boundary handling
(same pattern as `atrous_blur()`).


## Parameters

### `ResidualFusionParams` Struct

```cpp
struct ResidualFusionParams {
    AdaptiveFusionParams adaptive;  // Pass 1 adaptive fusion parameters
    int   num_scales  = 3;         // Wavelet scales for residual decomposition (2-5)
    float strength    = 1.0f;      // Overall recovery strength (0 = pure adaptive, 1 = full recovery)
    float epsilon     = 1e-6f;     // Numerical stability
    // lo_threshold, hi_threshold, noise_aware come from adaptive.* for the alpha map
};
```

| Parameter      | Default | Range | Description |
|----------------|---------|-------|-------------|
| `num_scales`   | 3       | 2–5   | Wavelet decomposition depth.  Scale 1 ≈ 2px period, scale N ≈ 2^N px.  More scales = finer frequency separation but more computation.  3 is sufficient: scales 2+ (≥4px period) have no grid artifact. |
| `strength`     | 1.0     | 0–1   | Overall detail recovery strength.  0.0 = identical to adaptive fusion.  1.0 = full recovery.  Values >1.0 would over-sharpen (don't expose). |
| `adaptive.*`   | (defaults) | — | All adaptive fusion parameters flow through to pass 1.  The adaptive fusion's lo/hi thresholds also control the alpha map for the scale 1 spatial modulation. |

### CLI Options

```
--fusion residual              Select this fusion mode
--residual-strength <f>        Recovery strength, default 1.0 (0.0–1.0)
--residual-scales <N>          Wavelet scales, default 3 (2–5)
```

Shared options (already exist, reused for pass 1 and alpha map):
```
--fusion-lo <f>                Colour-strength neutral threshold (default 0.05)
--fusion-hi <f>                Colour-strength coloured threshold (default 0.20)
--base-blend <f>               Pass 1 base blend (default 0.0)
--grid-suppress <f>            Pass 1 grid suppress (default 0.5)
--range-sigma <f>              Pass 1 bilateral range sigma (default 0.01)
--noise-sigma <n>              Noise threshold factor (default 3.0)
--noise-profile <path>         Noise profile for noise-aware thresholds
--no-noise-profile             Disable noise-aware thresholds
```


## Implementation Plan

### Files to Create

1. **`include/raw_mono/residual_fusion.h`** — `ResidualFusionParams` struct
   and `bayer_to_mono_residual()` declaration.

2. **`src/residual_fusion.cpp`** — Full implementation.

3. **`test/test_residual_fusion.cpp`** — Unit tests + integration tests.

### Files to Modify

1. **`src/freq_fusion.cpp`** — Make `atrous_blur()` and `compute_alpha_map()`
   non-static (or move to a shared internal header) so `residual_fusion.cpp`
   can reuse them.  Options:
   - **Option A (preferred):** Create `src/wavelet_utils.h` with the shared
     functions declared, and `src/wavelet_utils.cpp` with implementations
     extracted from `freq_fusion.cpp`.  Both `freq_fusion.cpp` and
     `residual_fusion.cpp` include it.
   - **Option B:** Make them non-static in `freq_fusion.cpp` and declare them
     in `freq_fusion.h` (pollutes the public API but simpler).
   - **Option C:** Duplicate the functions in `residual_fusion.cpp` (simplest
     but violates DRY).

   Go with **Option A** unless there's a strong reason not to.  The shared
   utilities are:
   - `atrous_blur(src, dst, tmp, width, height, spacing)` — à trous B3-spline
   - `compute_alpha_map(buf, alpha, lo, hi, eps, noise_aware)` — colour metric
   - `mirror(pos, size)` — boundary reflection
   - `smoothstep(lo, hi, x)` — interpolation (also duplicated in
     `bayer_to_mono.cpp` — this is a good time to deduplicate)

2. **`src/main.cpp`** — Add `residual` to the `FusionMode` enum, CLI parsing
   for `--fusion residual`, `--residual-strength`, `--residual-scales`, and
   the wiring to call `bayer_to_mono_residual()`.

3. **`CMakeLists.txt`** — Add `src/residual_fusion.cpp` (and
   `src/wavelet_utils.cpp` if using Option A) to the build.  Add
   `test/test_residual_fusion.cpp` as a test target.

### Extraction of Shared Utilities (Option A Detail)

Create `src/wavelet_utils.h`:

```cpp
#ifndef RAW_MONO_WAVELET_UTILS_H
#define RAW_MONO_WAVELET_UTILS_H

#include "raw_mono/bayer_to_mono.h"  // NoiseAwareParams
#include "raw_mono/pipeline.h"       // ProcessingBuffer

namespace raw_mono {
namespace detail {

int mirror(int pos, int size);
float smoothstep(float lo, float hi, float x);

void atrous_blur(const float* src, float* dst, float* tmp,
                 int width, int height, int spacing);

void compute_alpha_map(const ProcessingBuffer& buf,
                       float* alpha_map,
                       float lo, float hi, float eps,
                       const NoiseAwareParams* noise_aware);

} // namespace detail
} // namespace raw_mono

#endif
```

Move the implementations from `src/freq_fusion.cpp` into
`src/wavelet_utils.cpp`.  Update `freq_fusion.cpp` to `#include` it and call
`detail::atrous_blur(...)` etc.  The `residual_fusion.cpp` does the same.

### Test Plan

#### Unit Tests (no external files needed)

1. **Residual is zero on neutral data.**  Create a synthetic Bayer mosaic
   where all channels have the same value (+ small noise).  Direct and
   adaptive should produce nearly identical output, so `residual ≈ 0` and
   `output ≈ adaptive`.

2. **Full recovery on neutral data.**  Same as above.  With `strength=1.0`,
   verify `output ≈ direct` (since the residual is near zero in neutral
   areas anyway, both paths converge).

3. **Strength=0 reproduces adaptive.**  For any input, verify that
   `bayer_to_mono_residual(buf, {.strength=0})` produces output identical
   (within float tolerance) to `bayer_to_mono_adaptive(buf)`.

4. **Wavelet perfect reconstruction.**  Verify that decomposing a signal
   into N wavelet scales and summing them back reproduces the original
   (within float tolerance).  This tests the à trous decomposition loop.

5. **Notch filter kills checkerboard.**  Create a pure checkerboard signal
   `(-1)^(r+c)`.  Apply the 3-tap notch.  Verify output is near zero
   everywhere.

6. **Notch filter preserves low-frequency content.**  Create a smooth
   gradient.  Apply the 3-tap notch.  Verify output ≈ input (the notch only
   attenuates Nyquist, not low frequencies).

7. **Scale 1 alpha modulation.**  Create a Bayer mosaic with a neutral left
   half and a coloured right half.  Verify that scale 1 is injected raw
   (unfiltered) on the left and notch-filtered on the right.

8. **Mid-frequency detail recovery.**  Create a Bayer mosaic with a
   sinusoidal pattern at period ~4px (scale 2 territory).  Run adaptive
   fusion (will attenuate it in coloured areas).  Run residual fusion.
   Verify the sinusoidal amplitude is recovered in the residual output.

9. **Output clamping.**  Verify output values are clamped to
   `[0, white_level]`.

10. **Num_scales auto-clamping.**  For a small image (e.g. 16×16), verify
    that requesting `num_scales=5` doesn't crash — the implementation should
    auto-reduce.

#### Integration Tests (require `TEST_RAW_FILE`)

1. **Full pipeline.**  Run the complete pipeline (import → black sub →
   normalise → filter → residual fusion → DNG write) on the test RAW file.
   Verify output image dimensions, non-zero data, and `white_level > 0`.

2. **Comparison with adaptive.**  Run both adaptive and residual fusion on
   the same RAW file.  Verify that the residual output has:
   - Similar or lower checkerboard metric (cb/hf)
   - Higher or equal sharpness metrics (p99 gradient, hf_rms_edges)
   This uses the `compare_images.py` script approach: compute the metrics
   in-test or compare JPEG outputs externally.

### Verbose Output

When `--verbose` is active, print:

```
  Fusion:     residual (strength=1.00, scales=3, lo=0.05, hi=0.20, noise-aware)
              Pass 1: adaptive (base=0.00, gs=0.50, rs=0.010)
              Pass 2: residual wavelet injection (3 scales)
```


## Evaluation

After implementing, generate comparison images:

```bash
# Current best (adaptive)
./build/raw-mono --jpeg -o out_adaptive.jpg test/samples/olympus_em10.ORF

# New residual fusion
./build/raw-mono --jpeg --fusion residual -o out_residual.jpg test/samples/olympus_em10.ORF

# Direct readout (reference for max detail)
./build/raw-mono --jpeg --fusion direct -o out_direct.jpg test/samples/olympus_em10.ORF
```

Then compare with the comparison script:

```bash
python3 compare_images.py out_adaptive.jpg out_residual.jpg out_direct.jpg
```

**Expected outcomes:**

| Metric        | adaptive | residual (expected) | direct  |
|---------------|----------|---------------------|---------|
| cb/hf         | 0.0099   | ≤ 0.010             | 0.0210  |
| p99 sharpness | 69.9     | 71–73               | 73.4    |
| MF%           | 1.88     | 2.5–3.5             | 2.00    |
| hf_rms_edges  | 6.98     | 9–13                | 15.06   |

The cb/hf should remain at or below the adaptive level (the base image is
artifact-free, and the injected scales 2+ have no grid artifact).  The
sharpness and mid-frequency metrics should improve significantly — potentially
approaching the direct readout numbers for neutral subjects while staying
clean in coloured areas.

If cb/hf increases above 0.01, the scale 1 treatment needs to be more
aggressive (stronger notch, or reduce strength of scale 1 injection in
coloured areas).

Also evaluate visually:
- Fine texture in neutral areas (should be sharper than adaptive, matching
  direct)
- Edges in coloured areas (should be cleaner than direct, comparable to
  adaptive)
- Flat sky / smooth gradients (should remain as clean as adaptive)
- Look for any new artifacts: ringing at scale boundaries, halo effects near
  strong edges, or residual grid at scale 1/2 boundary


## References

- Alleysson, Susstrunk, Herault: "Linear demosaicing inspired by the human
  visual system" (IEEE TIP 2005) — frequency-domain decomposition of CFA
  signal, proves luminance/chrominance separation.
- Dubois: "Frequency-domain methods for demosaicking of Bayer-sampled colour
  images" (IEEE SPL 2005) — optimal notch filter design for CFA luminance.
- Gunturk et al.: "Demosaicking by alternating projections" (IEEE TIP 2002) —
  iterative refinement approach to demosaicing, related concept of residual
  correction.
- Existing codebase: `src/freq_fusion.cpp` (à trous wavelet infrastructure),
  `src/bayer_to_mono.cpp` (adaptive fusion), `doc/TASK_ADVANCED_FUSION.md`
  (related approaches).
