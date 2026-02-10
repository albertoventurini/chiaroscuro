# Task: Adaptive Fusion Tuning (Avenue 1)

Incremental improvements to the existing adaptive Bayer-to-mono fusion algorithm
to recover mid-frequency detail lost during cross-channel blending in coloured
areas, without introducing checkerboard artifacts.

## Background

### The Problem

The adaptive fusion algorithm (`bayer_to_mono_adaptive()` in
`src/bayer_to_mono.cpp`) produces excellent checkerboard artifact suppression
(cb/hf = 0.0099, nyquist = 0.000057%) but loses ~40% of edge detail compared
to direct readout, and has significantly less mid-frequency content than
RawTherapee's demosaic output (MF% 1.88 vs 4.15).

### Current Metrics (Olympus E-M10, ISO 200, full frame, JPEG-normalised)

| Metric          | adaptive_v2 | direct  | rawtherapee | rawtherapee_colour |
|-----------------|------------|---------|-------------|-------------------|
| cb/hf           | **0.0099** | 0.0210  | 0.0060      | 0.0000            |
| p99 sharpness   | 69.9       | 73.4    | **117.9**   | 116.8             |
| hf_rms_edges    | 6.98       | 15.06   | 22.71       | 9.21              |
| MF%             | 1.88       | 2.00    | 3.93        | **4.15**          |
| hf_rms_flat     | 3.97       | 6.45    | 22.93       | 6.07              |

### Root Cause

The current algorithm's "coloured path" (Step 3 in `bayer_to_mono_adaptive()`,
lines ~224-255 of `src/bayer_to_mono.cpp`) computes a cross-channel average from
the 4 nearest cross-channel neighbours at distance 1, weighted by edge direction:

```cpp
float cross_H = 0.5f * (cx_left + cx_right);    // distance-1 horizontal
float cross_V = 0.5f * (cx_above + cx_below);    // distance-1 vertical
float cross_avg = (wH * cross_H + wV * cross_V) / (wH + wV);
out = (1 - blend) * val_c + blend * cross_avg;
```

This is a zeroth-order interpolation estimate that acts as a **lowpass filter**,
attenuating ALL frequencies above ~half-Nyquist — including legitimate texture
and edge detail, not just the grid artifact. The grid artifact exists specifically
at the Bayer Nyquist frequency (checkerboard pattern, period = 2 pixels), but
the cross-channel average also destroys real detail at frequencies below Nyquist.

### Theoretical Context

A Bayer CFA mosaic signal decomposes (Alleysson et al., IEEE TIP 2005) as:

```
CFA(x,y) = L(x,y) + C1·cos(πx) + C2·cos(πy) + C3·cos(πx)·cos(πy)
```

Where L is full-resolution luminance (baseband, up to Nyquist) and C1/C2/C3 are
chrominance modulated at specific high frequencies. The grid artifact IS C1/C2/C3.
For neutral areas, C1=C2=C3=0 and direct readout gives the full luminance L.
For coloured areas, we need to suppress C1/C2/C3 while preserving as much of L's
high-frequency content as possible. Our current approach suppresses C but also
destroys the high-frequency part of L.

### How the Current Algorithm Works

Read `src/bayer_to_mono.cpp` function `bayer_to_mono_adaptive()`:

1. **Colour metric (Step 1-2)**: For each pixel, look up the containing 2x2 RGGB
   Bayer cell. Compute `colour_strength = max(|ch_mean - grand_mean|) / grand_mean`.
   Map through `smoothstep(lo, hi, colour_strength)` → `alpha`. Compute
   `blend = base_blend + (1 - base_blend) * alpha * grid_suppress`.

2. **If blend < 0.001**: Direct readout (neutral area, no filtering needed).

3. **Edge-directed cross-channel blend (Step 3)**: Compute same-channel gradients
   at distance 2 (`gH`, `gV`). Inverse-gradient weights: `wH = 1/(gH+eps)`,
   `wV = 1/(gV+eps)`. Cross-channel neighbours at distance 1 (`cx_left`,
   `cx_right`, `cx_above`, `cx_below`). Directional cross averages:
   `cross_H = (cx_left + cx_right)/2`, `cross_V = (cx_above + cx_below)/2`.
   Final: `cross_avg = (wH * cross_H + wV * cross_V) / (wH + wV)`.

4. **Output (Step 4)**: `output = (1 - blend) * val_c + blend * cross_avg`.

The algorithm also supports noise-aware thresholds (`NoiseAwareParams`) which
replace fixed lo/hi with per-pixel noise-derived values when a darktable noise
profile is available.

### Key Variables Available in Inner Loop

These values are already computed and available (no additional memory access):
- `val_c`: centre pixel value (direct readout)
- `sc_left`, `sc_right`: same-channel neighbours at distance 2 horizontally
- `sc_above`, `sc_below`: same-channel neighbours at distance 2 vertically
- `cx_left`, `cx_right`: cross-channel neighbours at distance 1 horizontally
- `cx_above`, `cx_below`: cross-channel neighbours at distance 1 vertically
- `gH`, `gV`: same-channel gradient magnitudes (horizontal, vertical)
- `wH`, `wV`: inverse-gradient weights
- `blend`: effective blend factor (0 = direct readout, ~0.5 = full suppression)

## Sub-Tasks

Each sub-task is independent and can be implemented separately. After each change,
rebuild and re-run the comparison to measure impact:

```bash
cmake --build build && \
./build/raw-mono --jpeg --noise-profile -o /tmp/test.jpg test/samples/olympus_em10.ORF && \
python3 compare_images.py /tmp/test.jpg /home/alberto/temp/mono-comparison/normalized/olympus_em10_adaptive_v2.jpg
```

The goal is: **lower cb/hf + higher p99 sharpness + higher hf_rms_edges** relative
to the current adaptive_v2 baseline.

---

### Sub-Task A: Hamilton-Adams Laplacian Correction

**Priority: 1 (highest impact, lowest effort)**

Replace the zeroth-order cross-channel average with a second-order estimate that
adds a same-channel Laplacian correction. This is the key insight from
Hamilton-Adams demosaicing (1997) and Malvar-He-Cutler (2009): the spatial
structure (edges, texture curvature) is shared across channels, so the
same-channel second derivative provides a correction that preserves high-frequency
detail while the cross-channel base provides grid suppression.

**Current code** (lines ~245-248 of `src/bayer_to_mono.cpp`):
```cpp
float cross_H = 0.5f * (cx_left + cx_right);
float cross_V = 0.5f * (cx_above + cx_below);
float cross_avg = (wH * cross_H + wV * cross_V) / (wH + wV);
```

**New code:**
```cpp
// Second-order correction from same-channel Laplacian
float lap_H = (sc_left + sc_right - 2.0f * val_c) * 0.25f;
float lap_V = (sc_above + sc_below - 2.0f * val_c) * 0.25f;

// Corrected directional estimates
float cross_H = 0.5f * (cx_left + cx_right) + lap_H;
float cross_V = 0.5f * (cx_above + cx_below) + lap_V;

float cross_avg = (wH * cross_H + wV * cross_V) / (wH + wV);
```

**Why this works**: The Laplacian `(sc_left + sc_right - 2*val_c)` measures the
second derivative of the image at the centre pixel, computed purely from
same-channel data (no colour contamination). Adding it to the cross-channel
average corrects for the local curvature that simple averaging destroys.
In flat areas, the Laplacian is near zero (no change). At edges and texture,
it's non-zero and restores the detail that averaging smoothed away. The 0.25
factor is empirically derived from Malvar-He-Cutler; start there and tune.

**Expected impact**: ~5 dB PSNR improvement in colour demosaicing literature.
For our monochrome case, expect measurable increase in p99 sharpness and MF%,
with no change to checkerboard metrics.

**Testing**: Compare before/after on the Olympus E-M10 test image. Key metrics:
p99 sharpness should increase, MF% should increase, cb/hf should remain < 0.01.
Also visually inspect a detail crop (e.g. `--crop 1500,1000,800,600`) for
improved texture without introducing grid artifacts.

**References**:
- Malvar, He, Cutler: "High-Quality Linear Image Demosaicking" (ICASSP 2004)
- IPOL implementation: https://www.ipol.im/pub/art/2011/g_mhcd/article.pdf

---

### Sub-Task B: Gradient-Modulated Blend Strength

**Priority: 2**

Reduce the blend factor at strong edges where the grid artifact is already masked
by the edge itself. Currently, `blend` depends only on colour strength (the
smoothstep of the 2x2 cell colour metric). Adding gradient magnitude as a
modulator reduces over-smoothing exactly where it hurts most — at real edges —
while preserving full grid suppression in smooth coloured areas (gradients, sky)
where the grid is actually visible.

**Current code** (lines ~219-221):
```cpp
if (blend < 0.001f) {
    out.data[r * width + c] = val_c;
    continue;
}
```

**New code** (insert after computing gH, gV, before computing cross_H/cross_V):
```cpp
// Reduce blend at strong edges where grid is masked by edge
float grad_mag = gH + gV;  // L1 norm, cheaper than sqrt
float edge_factor = 1.0f / (1.0f + grad_mag * grad_scale);
blend *= edge_factor;

if (blend < 0.001f) {
    out.data[r * width + c] = val_c;
    continue;
}
```

Where `grad_scale` is a tunable parameter (add to `AdaptiveFusionParams`,
default ~0.01, expose as `--grad-scale`). Higher values reduce blend more
aggressively at edges.

**Important**: This requires moving the `blend < 0.001` early-out to AFTER the
gradient computation (lines 227-237 currently). Restructure so that:
1. Compute colour metric and initial blend (unchanged)
2. If initial blend < 0.001 → direct readout (unchanged fast path for neutral)
3. Compute same-channel gradients gH, gV
4. Apply gradient modulation to blend
5. If modulated blend < 0.001 → direct readout (new fast path for edges)
6. Compute cross-channel blend (unchanged)

**Expected impact**: Higher hf_rms_edges, higher p99 sharpness at edges. Should
not affect smooth-area metrics significantly.

**Testing**: Same workflow as Sub-Task A. Focus on hf_rms_edges and
cb_at_edges metrics.

---

### Sub-Task C: Diagonal Cross-Channel Interpolation

**Priority: 3**

Add diagonal interpolation directions. The current algorithm only considers
horizontal and vertical cross-channel neighbours. For diagonal edges (45-degree
structures), neither H nor V interpolation is along the edge, causing
both to smooth across it. Adding diagonal directions allows the algorithm to
follow diagonal edges.

**Implementation**: The cross-channel neighbours at distance 1 in diagonal
directions are at (r-1,c-1), (r-1,c+1), (r+1,c-1), (r+1,c+1). These exist
in all Bayer patterns (they are always cross-channel to the centre pixel).

Same-channel diagonal gradients use distance (2,2) neighbours — but these may
not exist within the border radius. Expand border radius from 2 to 3, or use
a gradient estimate from the available diagonal cross-channel data.

```cpp
float cx_nw = buf.data[(r-1) * width + (c-1)];
float cx_ne = buf.data[(r-1) * width + (c+1)];
float cx_sw = buf.data[(r+1) * width + (c-1)];
float cx_se = buf.data[(r+1) * width + (c+1)];

float cross_D1 = 0.5f * (cx_nw + cx_se);  // NW-SE diagonal
float cross_D2 = 0.5f * (cx_ne + cx_sw);  // NE-SW diagonal

// Diagonal gradient from cross-channel data (approximate)
float gD1 = std::fabs(cx_nw - cx_se);
float gD2 = std::fabs(cx_ne - cx_sw);

float wD1 = 1.0f / (gD1 + eps);
float wD2 = 1.0f / (gD2 + eps);

// Add Laplacian correction to diagonals too (if Sub-Task A is implemented)
// ... (same-channel diagonal neighbours at distance (2,2) may be out of range)

float cross_avg = (wH * cross_H + wV * cross_V + wD1 * cross_D1 + wD2 * cross_D2)
                / (wH + wV + wD1 + wD2);
```

**Expected impact**: Moderate improvement for diagonal edge detail specifically.
May not show dramatic improvement on the overall metrics but will reduce
directional bias in the fusion.

---

### Sub-Task D: Bilateral Range Weighting

**Priority: 4**

Add intensity-similarity weighting to the cross-channel neighbours. Currently,
all 4 cross-channel neighbours receive equal weight (within their directional
group). Adding a range weight `exp(-0.5 * (val_neighbour - val_c)^2 / sigma_r^2)`
prevents blending across intensity edges even when the gradient-based direction
estimate is uncertain.

```cpp
float sigma_r = ...; // derive from noise variance or fixed (e.g. 50.0f in buffer domain)
float inv_2sigma_r2 = 1.0f / (2.0f * sigma_r * sigma_r);

auto range_w = [&](float v) {
    float d = v - val_c;
    return std::exp(-d * d * inv_2sigma_r2);
};

float rw_left  = range_w(cx_left);
float rw_right = range_w(cx_right);
float rw_above = range_w(cx_above);
float rw_below = range_w(cx_below);

float cross_H = (rw_left * cx_left + rw_right * cx_right) / (rw_left + rw_right + eps);
float cross_V = (rw_above * cx_above + rw_below * cx_below) / (rw_above + rw_below + eps);
```

**sigma_r selection**: If noise profile is available, use per-pixel noise std
from the Poisson-Gaussian model. Otherwise, use a fixed default scaled by
`white_level` (e.g. `sigma_r = 0.02 * white_level`).

**Caveat**: `exp()` per-pixel is expensive. Consider a fast approximation
(`1.0f / (1.0f + d*d * inv_sigma_r2)` — Cauchy weight — is cheaper and
gives similar edge-preserving behaviour).

---

### Sub-Task E: Capture Sharpening (RL Deconvolution)

**Priority: 1 (independent of fusion, orthogonal improvement)**

Add Richardson-Lucy deconvolution as a post-fusion step on the `MonoImage`,
before DNG/JPEG output. This is a **separate pipeline stage** that reverses
optical blur from the anti-aliasing filter and lens diffraction. Both
RawTherapee and darktable apply this after demosaicing and it is a major
source of their sharpness advantage.

**Algorithm**:
```
for iteration = 1 to N:
    estimate_blurred = convolve(estimate, PSF)
    ratio = observed / (estimate_blurred + eps)
    correction = convolve(ratio, PSF_flipped)
    estimate = estimate * correction
```

Where PSF is a Gaussian with sigma typically 0.5-0.8 pixels, and N is 5-20
iterations. The `MonoImage` serves as both `observed` and initial `estimate`.

**Implementation**:
1. Add `capture_sharpen()` function to `jpeg_pipeline.h/cpp` (or a new
   `sharpening.h/cpp`).
2. Gaussian PSF: reuse the existing `gaussian_blur()` from `jpeg_pipeline.cpp`.
3. Parameters: sigma (default 0.7), iterations (default 10), damping (0.0-1.0).
4. Apply in linear domain (before tone curve for JPEG, or before DNG quantisation).
5. Clamp output to [0, white_level].
6. CLI: `--capture-sharpen <sigma>`, `--sharpen-iterations <n>`.

**Important**: This operates on linear data (`MonoImage`), NOT on display-referred
data. The deconvolution must happen before any tone curve or gamma. For DNG output,
apply between fusion and `write_dng()`. For JPEG output, apply between fusion and
`apply_tone_curve()`.

**Expected impact**: Large increase in p99 sharpness and MF%, potentially closing
much of the gap with RawTherapee. Works on both neutral and coloured areas since
it operates after fusion.

**References**:
- RawTherapee Capture Sharpening: https://rawpedia.rawtherapee.com/Capture_Sharpening
- Richardson-Lucy algorithm: https://en.wikipedia.org/wiki/Richardson%E2%80%93Lucy_deconvolution

---

## Testing & Evaluation

### Quick Comparison Workflow

```bash
# Build
cmake --build build

# Generate test output
./build/raw-mono --jpeg --noise-profile \
    -o /tmp/test_tuned.jpg test/samples/olympus_em10.ORF

# Compare against baseline
python3 compare_images.py \
    /tmp/test_tuned.jpg \
    /home/alberto/temp/mono-comparison/normalized/olympus_em10_adaptive_v2.jpg \
    /home/alberto/temp/mono-comparison/normalized/olympus_em10_direct.jpg

# Crop comparison for detail regions
python3 compare_images.py --crop 1500,1000,800,600 \
    /tmp/test_tuned.jpg \
    /home/alberto/temp/mono-comparison/normalized/olympus_em10_adaptive_v2.jpg
```

### Target Metrics (relative to adaptive_v2 baseline)

| Metric       | Baseline | Target    | Meaning                          |
|------------- |----------|-----------|----------------------------------|
| cb/hf        | 0.0099   | < 0.015   | No visible checkerboard          |
| p99 sharpness| 69.9     | > 80      | Measurable sharpness improvement |
| hf_rms_edges | 6.98     | > 8.5     | More edge detail preserved       |
| MF%          | 1.88     | > 2.5     | More mid-frequency content       |
| nyquist%     | 0.000057 | < 0.001   | No grid energy at Nyquist        |

### Unit Tests

Each sub-task should add unit tests to `test/test_pipeline.cpp`:

1. **Uniform input**: All channels equal → output unchanged (no unnecessary filtering).
2. **Step edge**: Sharp neutral edge → edge preserved (no blurring).
3. **Coloured uniform**: Strong colour, flat → grid suppressed, no ringing.
4. **Coloured edge**: Strong colour at a sharp edge → grid suppressed, edge preserved
   (this is the key test that the current algorithm fails on).

## Files to Modify

- `src/bayer_to_mono.cpp` — inner loop of `bayer_to_mono_adaptive()` (Sub-Tasks A-D)
- `include/raw_mono/bayer_to_mono.h` — `AdaptiveFusionParams` struct (Sub-Tasks B, D)
- `src/main.cpp` — new CLI options (Sub-Tasks B, D, E)
- `src/jpeg_pipeline.cpp` or new `src/sharpening.cpp` — capture sharpening (Sub-Task E)
- `include/raw_mono/jpeg_pipeline.h` — declaration (Sub-Task E)
- `test/test_pipeline.cpp` — unit tests
