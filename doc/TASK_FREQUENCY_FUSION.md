# Task: Frequency-Domain Fusion (Stage 7 Level 3)

## Overview

A frequency-domain Bayer-to-mono conversion that combines **multi-scale
wavelet decomposition** with **spatially-adaptive channel weighting** to
produce results strictly superior to the spatial-domain Level 2 adaptive
fusion.

The algorithm decomposes the normalised Bayer mosaic into spatial frequency
bands via à trous wavelet transform, then applies different channel mixing
strategies at each band — modulated by a per-pixel colour-strength map that
reuses Level 2's proven 2×2 Bayer cell metric:

- **Low frequencies** (large-scale tones): all four CFA channels contribute
  equally → noise reduction (up to ~2× SNR improvement vs single channel
  for neutral subjects).
- **High frequencies in coloured areas**: green channels dominate → Bayer
  grid suppressed, best spatial resolution.
- **High frequencies in neutral areas**: all channels contribute equally →
  maximum detail and SNR preserved (no grid exists to suppress).

Selectable via `--fusion frequency` alongside the existing `direct` and
`adaptive` modes.  When disabled, the existing adaptive fusion is used
unchanged.


## Motivation

Current Level 2 adaptive fusion works in the spatial domain and makes a
per-pixel decision: is this area neutral (direct readout) or coloured
(cross-channel blend)?  This has three limitations:

1. **No multi-scale treatment.**  Level 2 operates at pixel level.  It
   cannot average channels at low frequencies (for noise reduction) while
   preserving fine detail — it must choose one strategy per pixel.

2. **Suboptimal noise in neutral areas.**  Direct readout passes each pixel
   unchanged, missing the opportunity to average 4 independent measurements
   of the same luminance (the 2×2 RGGB cell in a grey patch).

3. **Detail/grid trade-off.**  Cross-channel blending in coloured areas
   suppresses the grid but softens real detail indiscriminately across all
   spatial frequencies.

A purely frequency-domain approach (without spatial adaptivity) would fix
limitations 1–3 but introduce a new one: applying the same channel
weighting everywhere, attenuating R/B fine detail in neutral areas where
there is no grid to suppress.  In a typical photograph, most of the image
is approximately neutral — discarding 75% of R/B fine detail across the
majority of the image to solve a problem that only exists in the coloured
minority is a step backward, not forward.

**The hybrid approach** combines frequency decomposition with spatial
adaptivity to be strictly superior to both Level 2 alone and non-adaptive
frequency fusion alone:

| Region | Low frequencies | High frequencies |
|--------|----------------|-----------------|
| Neutral | All channels averaged (noise reduction) | All channels full weight (max detail) |
| Coloured | All channels averaged (noise reduction) | Green dominant (grid suppressed) |

Compare with each approach in isolation:

| | Level 2 only | Freq-only (global) | **Freq + adaptive** |
|---|---|---|---|
| Neutral, low-freq | No averaging | All-channel avg | **All-channel avg** |
| Neutral, high-freq | Direct readout | R/B attenuated | **All channels** |
| Coloured, low-freq | Cross-channel blend | All-channel avg | **All-channel avg** |
| Coloured, high-freq | Cross-channel blend | Green dominant | **Green dominant** |

The hybrid is better than or equal to either approach alone in every cell.


## Algorithm

### Step 1: Colour-Strength Map

Before the wavelet decomposition, compute a per-pixel colour-strength map
from the normalised Bayer mosaic.  This is the same 2×2 Bayer cell metric
used by Level 2 adaptive fusion (`bayer_to_mono.cpp`), and can reuse its
noise-aware thresholds when a noise profile is available.

```
For each 2×2 RGGB cell at (r0, c0):
    ch_val[cfa(r0, c0)]     = mosaic[r0][c0]
    ch_val[cfa(r0, c0+1)]   = mosaic[r0][c0+1]
    ch_val[cfa(r0+1, c0)]   = mosaic[r0+1][c0]
    ch_val[cfa(r0+1, c0+1)] = mosaic[r0+1][c0+1]

    green = 0.5 * (ch_val[G1] + ch_val[G2])
    cm[3] = { ch_val[R], green, ch_val[B] }
    grand = mean(cm)

    colour_strength = max(|cm[i] - grand|) / (grand + eps)

    // Noise-aware thresholds (same as Level 2):
    //   lo = sigma_factor * noise_sigma / (grand + eps)
    //   hi = lo * (hi_ratio)
    // Falls back to fixed lo/hi when no noise profile is available.

    alpha = smoothstep(lo, hi, colour_strength)

    // All 4 pixels in the cell share the same alpha
    alpha_map[r0:r0+1][c0:c0+1] = alpha
```

The alpha map has values in [0, 1]:
- **alpha ≈ 0** → neutral (no grid to suppress)
- **alpha ≈ 1** → coloured (grid suppression needed)


### Step 2: À Trous Wavelet Decomposition

The à trous ("with holes") stationary wavelet transform operates at full
image resolution — no downsampling.

**Kernel:** B3-spline, separable 1D:

```
h = [1/16, 1/4, 3/8, 1/4, 1/16]
```

At scale `j` (1-indexed), the kernel is dilated: taps are spaced `2^(j-1)`
pixels apart.  For scale 1 the kernel radius is 2; for scale 4 it is 16.

**Decomposition:**

```
smooth[0] = input_mosaic          // normalised Bayer data (after Stages 3-6)

for j = 1 to N:
    smooth[j] = atrous_convolve(smooth[j-1], h, spacing = 2^(j-1))
    detail[j] = smooth[j-1] - smooth[j]

residual = smooth[N]
```

Each `detail[j]` captures scene content at spatial scale `j`.  The Bayer
grid (period ≈ 2 pixels) concentrates in `detail[1]` and partly in
`detail[2]`.

**Cross-channel mixing in the lowpass.**  The B3-spline kernel at scale 1
averages across different CFA channels — e.g., on an even row (R G R G...),
the kernel at an R position reads both R and G values.  This is intentional:
after Stage 5 channel normalisation, the pixel values across channels are
similar for neutral subjects, so the cross-channel lowpass approximates
the Alleysson/Dubois luminance baseband component.  In coloured regions
the lowpass mixes channel values, but these differences appear in the
detail coefficients, which is exactly where the spatially-adaptive channel
weighting handles them.


### Step 3: Spatially-Adaptive Channel-Weighted Reconstruction

For each detail plane, multiply each pixel's coefficient by a weight that
depends on its CFA channel, the wavelet scale, **and** the local
colour-strength alpha:

```
// Per-scale R/B weight schedule (green is always 1.0):
rb_schedule[j] = rb_base + (1.0 - rb_base) * (j - 1) / (N - 1)
    // rb_schedule[1] = rb_base  (finest, most grid suppression)
    // rb_schedule[N] = 1.0      (coarsest, all channels equal)

// For each pixel at (r,c), at each scale j:
ch = cfa(r, c)
alpha = alpha_map[r][c]      // from Step 1

if ch is green (G1 or G2):
    w = 1.0                  // green always full weight
else:
    // Neutral (alpha≈0): equal weight → max detail
    // Coloured (alpha≈1): rb_schedule weight → grid suppressed
    w = 1.0 - alpha * (1.0 - rb_schedule[j])

detail_fused[j](r,c) = w * detail[j](r,c)
```

The residual is always passed through with equal (1.0) weights regardless
of alpha — low-frequency content benefits from all-channel averaging in
all regions.

**Reconstruction:**

```
output = residual
for j = N down to 1:
    output += detail_fused[j]
```

**Verification:** When alpha=0 everywhere (perfectly neutral image) and
`rb_base` is any value, all weights are 1.0 at all scales → output equals
input (perfect reconstruction).  When alpha=1 everywhere and `rb_base=1.0`,
all weights are also 1.0 → output equals input.  This confirms the
algorithm degenerates correctly.


### Per-Scale Weight Summary

With default `rb_base = 0.25` and `N = 4` scales:

**In coloured areas** (alpha ≈ 1):

| Scale j | R weight | G1 weight | B weight | G2 weight | Rationale |
|---------|----------|-----------|----------|-----------|-----------|
| 1 (finest) | 0.25 | 1.00 | 0.25 | 1.00 | Green dominates; R/B grid suppressed |
| 2 | 0.50 | 1.00 | 0.50 | 1.00 | Partial R/B grid energy remains |
| 3 | 0.75 | 1.00 | 0.75 | 1.00 | Mostly equal |
| 4+ | 1.00 | 1.00 | 1.00 | 1.00 | All channels equal |
| Residual | 1.00 | 1.00 | 1.00 | 1.00 | All channels equal, max SNR |

**In neutral areas** (alpha ≈ 0): all weights are 1.0 at every scale.

**Mixed areas** (0 < alpha < 1): smooth interpolation between the two
extremes.


### Noise-Aware Mode

When a noise profile is available, two things change:

1. **Colour-strength thresholds become noise-aware** (same as Level 2):
   the fixed `lo`/`hi` thresholds are replaced with per-pixel thresholds
   derived from the Poisson-Gaussian noise model.  This prevents noise
   fluctuations from being mistaken for colour.

2. **Per-channel weights in coloured areas are noise-variance-derived**
   instead of using the fixed `rb_schedule`:

```
// Per-channel noise variance in the buffer domain:
var_buf[ch] = (a[rgb(ch)] * signal_norm + b[rgb(ch)]) * (white_level * eff_gain[ch])^2

// where signal_norm = pixel_value / (white_level * eff_gain[ch])
// clamped to [0, 1].  Computed per 2×2 cell using the cell's channel values.

// Inverse-variance weight:
w_noise[ch] = 1.0 / (var_buf[ch] + eps)
// Normalise so max(w_noise) = 1.0
w_noise[ch] /= max(w_noise)

// Per-scale blending: noise-weighted at fine scales, equal at coarse:
scale_alpha[j] = (j - 1) / (N - 1)    // 0 at scale 1, 1 at scale N
w_base[j][ch] = (1 - scale_alpha[j]) * w_noise[ch] + scale_alpha[j] * 1.0
w_base[j][ch] /= max(w_base[j])

// Then modulate by spatial alpha as before:
w[j][ch](r,c) = 1.0 - alpha(r,c) * (1.0 - w_base[j][ch])
```

At fine scales in coloured areas, noisier channels (typically R and B
after WB amplification) are automatically down-weighted based on their
actual noise variance rather than a fixed ratio.  In neutral areas
(alpha ≈ 0), all weights remain 1.0 regardless.


### Border Handling

Mirror-reflect at image boundaries (same convention as the existing
`gaussian_blur` in `jpeg_pipeline.cpp`).  At scale `j`, the kernel reaches
`2 * 2^(j-1)` pixels from the centre.  For 4 scales, maximum reach is 16
pixels — well within typical image dimensions.


## Memory Strategy

The algorithm requires two working buffers, the output, and the alpha map:

```
smooth:    W×H float (initially a copy of input, overwritten each scale)
temp:      W×H float (intermediate for separable convolution)
output:    W×H float (accumulated result)
alpha_map: W×H float (computed once from Step 1)
```

Total additional memory: 4 × W × H × 4 bytes.  For 4640×3472 (our test
image): ~245 MB.  The input `ProcessingBuffer` is read-only.

**Implementation** (minimal allocation):

```
// Step 1: compute alpha map
alpha_map = compute_colour_alpha(input, lo, hi, noise_aware)

// Step 2 + 3: decompose and reconstruct in one pass
output = zeros(W, H)
smooth = copy of input.data

for j = 1 to N:
    blurred = atrous_blur(smooth, spacing = 2^(j-1))  // uses temp buffer
    for each pixel (r,c):
        detail = smooth[r,c] - blurred[r,c]
        ch = cfa(r,c)
        alpha = alpha_map[r,c]
        w = compute_weight(j, ch, alpha, rb_schedule, noise_weights)
        output[r,c] += w * detail
    swap(smooth, blurred)

// Add residual
for each pixel (r,c):
    output[r,c] += smooth[r,c]
```


## À Trous Blur Implementation

Separable 2D convolution with the dilated B3-spline kernel.  At scale `j`
(spacing `s = 2^(j-1)`):

```
// Horizontal pass
for each row y:
    for each column x:
        h_out[y][x] = (1/16) * src[y][x - 2s]
                     + (1/4)  * src[y][x - s]
                     + (3/8)  * src[y][x]
                     + (1/4)  * src[y][x + s]
                     + (1/16) * src[y][x + 2s]
        // Out-of-bounds: mirror-reflect

// Vertical pass (on h_out)
for each row y:
    for each column x:
        v_out[y][x] = (1/16) * h_out[y - 2s][x]
                     + (1/4)  * h_out[y - s][x]
                     + (3/8)  * h_out[y][x]
                     + (1/4)  * h_out[y + s][x]
                     + (1/16) * h_out[y + 2s][x]
```

The kernel has exactly 5 taps (fixed), so no dynamic allocation for the
kernel itself.  The `mirror()` function from `jpeg_pipeline.cpp` can be
reused.


## Parameters

| Parameter | CLI flag | Default | Range | Description |
|-----------|----------|---------|-------|-------------|
| `num_scales` | `--freq-scales` | 4 | 2–6 | Number of wavelet decomposition scales |
| `rb_base` | `--freq-detail` | 0.25 | 0.0–1.0 | Max R/B attenuation at finest scale in coloured areas. 0 = green only, 1 = equal |

The `--freq-detail` parameter controls the **maximum** R/B attenuation —
applied only in the most coloured regions (alpha ≈ 1).  In neutral regions,
all channels always contribute fully regardless of this setting.

When `--freq-detail 1.0`, all channels are weighted equally at all scales
in all regions — the algorithm degenerates to a pure wavelet averaging
(still useful for low-frequency noise reduction from the residual).

The `--fusion-lo` and `--fusion-hi` thresholds (or their noise-aware
equivalents) are **shared** with this mode — they control the
colour-strength metric that drives spatial adaptivity.

Noise profile parameters (`--noise-profile`, `--noise-sigma`) are shared
with all fusion modes.


## CLI Interface

Extend the `--fusion` option:

```
--fusion <mode>    Bayer-to-mono method: adaptive (default) | direct | frequency
--freq-scales <N>  Frequency fusion: number of scales (default: 4, range 2-6)
--freq-detail <f>  Frequency fusion: max R/B fine-detail attenuation in coloured
                   areas (default: 0.25, range 0-1)
```

The existing `--fusion-lo` and `--fusion-hi` parameters are **reused** in
frequency mode to control the colour-strength thresholds.  The
`--grid-suppress`, `--base-blend`, and `--anti-grid` parameters are ignored
(grid suppression is handled by the wavelet channel weighting).

Noise profile parameters (`--noise-profile`, `--noise-sigma`) are shared
with all fusion modes and affect both the colour-strength thresholds and
the per-channel noise-variance weighting.


## Code Structure

### New files

- `src/freq_fusion.cpp` — colour-strength map, à trous decomposition,
  adaptive channel weighting, reconstruction
- `include/raw_mono/freq_fusion.h` — public API.  Must `#include
  "raw_mono/bayer_to_mono.h"` for the `NoiseAwareParams` type.

### API

```cpp
#include "raw_mono/bayer_to_mono.h"  // NoiseAwareParams
#include "raw_mono/pipeline.h"       // ProcessingBuffer

namespace raw_mono {

struct FreqFusionParams {
    int   num_scales    = 4;       // wavelet decomposition scales
    float rb_base       = 0.25f;   // max R/B attenuation at finest scale (0–1)
    float lo_threshold  = 0.05f;   // colour_strength below → neutral (all equal)
    float hi_threshold  = 0.20f;   // colour_strength above → full attenuation
    float epsilon       = 1e-6f;   // numerical stability
    const NoiseAwareParams* noise_aware = nullptr;  // optional noise weighting
};

MonoImage bayer_to_mono_frequency(const ProcessingBuffer& buf,
                                  const FreqFusionParams& params = {});

} // namespace raw_mono
```

### Changes to existing files

- `main.cpp`:
  - Add `frequency` to `FusionMode` enum
  - Add `FreqFusionParams` to `Options` struct
  - Parse `--freq-scales` and `--freq-detail` CLI flags
  - Add `frequency` branch in the Stage 7 dispatch
  - Wire `--fusion-lo`, `--fusion-hi` into `FreqFusionParams` (shared)
  - Wire up noise profile to `FreqFusionParams` (same pattern as adaptive)
  - Add verbose output line for frequency fusion parameters

- `bayer_to_mono.h`:
  - No changes.  The frequency fusion has its own header to keep the Level 1/2
    code undisturbed.

- `CMakeLists.txt`:
  - Add `src/freq_fusion.cpp` to the executable source list

- `PLAN.md`:
  - Mark Level 3 frequency-domain fusion as implemented
  - Update §3.7 Level 3 with a compact summary pointing to source files
  - Add `--freq-scales` and `--freq-detail` to §6 CLI options


### Internal helpers

```cpp
// In freq_fusion.cpp (internal/static):

// Mirror-reflect into [0, size-1] — duplicate from jpeg_pipeline.cpp
static inline int mirror(int pos, int size);

// Smoothstep interpolation — duplicate from bayer_to_mono.cpp
static float smoothstep(float lo, float hi, float x);

// Separable à trous convolution with B3-spline kernel at given spacing.
// Writes result to dst (must be pre-allocated, same size as src).
// Uses tmp as intermediate buffer for the horizontal pass.
static void atrous_blur(const float* src, float* dst, float* tmp,
                         int width, int height, int spacing);

// Compute per-pixel colour-strength alpha map from the Bayer mosaic.
// Same 2×2 cell metric as Level 2 adaptive fusion.
// Supports noise-aware thresholds when NoiseAwareParams is provided.
static void compute_alpha_map(const ProcessingBuffer& buf,
                               float* alpha_map,
                               float lo, float hi, float eps,
                               const NoiseAwareParams* noise_aware);
```


## Testing

### Unit tests (no RAW file needed)

Add `test/test_freq_fusion.cpp`:

1. **Identity reconstruction.**  With `rb_base = 1.0` (equal weights at all
   scales), the output should be nearly identical to the input (within
   floating-point tolerance).  Verifies the wavelet decomposition is
   perfectly invertible.

2. **Identity in neutral scenes.**  With any `rb_base`, a uniform-value
   mosaic (all channels same value → alpha=0 everywhere) should produce
   exact input → output.  All detail planes should be zero for a uniform
   signal.

3. **Grid suppression on synthetic coloured pattern.**  Create a synthetic
   mosaic where R=1.0, G=0.5, B=0.25 (strongly coloured → alpha≈1).  With
   `rb_base = 0.0` (maximum green dominance), verify that the output has
   less pixel-to-pixel variance (grid) than the input.  With `rb_base = 1.0`,
   the grid should be preserved.

4. **Neutral areas preserve all-channel detail.**  Create a synthetic
   mosaic with uniform channel values (R=G=B=0.5, alpha≈0) plus
   high-frequency spatial variation (checkerboard luminance pattern).
   Verify the output preserves this detail regardless of `rb_base`.

5. **Mixed scene.**  Create a mosaic with a neutral region and a coloured
   region side by side.  Verify: neutral region preserves full detail,
   coloured region has reduced grid.

6. **Scale count.**  Verify that `num_scales = 2` and `num_scales = 6` both
   produce valid output with correct dimensions.

### Integration tests (with sample RAW)

Use the existing test RAW (`test/samples/olympus_em10.ORF`):

1. Run full pipeline with `--fusion frequency` and verify DNG output is valid.
2. Compare output histograms between `--fusion adaptive` and `--fusion frequency`
   (should be broadly similar in overall brightness, may differ in fine detail).
3. Run with `--fusion frequency --noise-profile -v` and verify noise-aware
   weights are reported.


## Implementation Notes

- The B3-spline kernel coefficients `{1/16, 1/4, 3/8, 1/4, 1/16}` should be
  stored as `constexpr float` — no runtime computation needed.

- The `mirror()` helper already exists in `jpeg_pipeline.cpp` as a `static`
  function.  Rather than exposing it or creating a shared utility header, just
  duplicate the 4-line function in `freq_fusion.cpp`.  It's trivial and
  avoids coupling.

- The colour-strength alpha computation is the same logic as in
  `bayer_to_mono_adaptive()` (Steps 1–2 in `bayer_to_mono.cpp`), including
  the noise-aware threshold variant.  Rather than extracting a shared
  function (which would change the Level 2 code), duplicate the ~40 lines
  of colour metric logic.  It's well-understood, tested, and stable.

- The separable à trous convolution accesses memory with stride `spacing`
  in each direction.  At scale 4 (spacing=8), this means strided reads.
  Cache performance is acceptable for our image sizes but could be optimised
  later with tiling if profiling shows issues.

- When `num_scales` is large relative to image size, the dilated kernel can
  exceed image dimensions.  The mirror boundary handles this correctly, but
  clamp `num_scales` so that `2 * 2^(N-1) < min(width, height) / 2` as a
  sanity check.


## Known Limitations and Future Improvements

### Ringing at sharp edges

The standard B3-spline à trous wavelet produces modest ringing (Gibbs-like
overshoot) around high-contrast edges.  This is well-documented in image
processing literature.  In this application, ringing manifests as faint
bright/dark fringes near sharp edges, potentially with channel-dependent
amplitude due to the asymmetric channel weighting.

**Mitigation (future):** The edge-avoiding à trous variant (Dammertz et al.
2010, used by darktable's profiled denoise) multiplies the B3-spline
spatial weights by a range kernel: `w = w_spatial * exp(-Δvalue² / 2σ_r²)`.
This suppresses cross-channel mixing at edges, reducing both ringing and
the cross-channel contamination issue.  The cost is loss of perfect
reconstruction (the decomposition becomes nonlinear) and one additional
parameter (σ_r).  Worth evaluating after the baseline implementation is
working and tested.

### Cross-channel contamination in the lowpass

The B3-spline kernel at every scale mixes different CFA channels.  After
Stage 5 normalisation, channel values are similar for neutral subjects,
making this mixing benign — the cross-channel lowpass approximates the true
luminance baseband.  In coloured regions, the mixing introduces
channel-dependent structure in the lowpass that propagates to the detail
coefficients.  The spatially-adaptive weighting (suppressing R/B detail in
coloured areas) mitigates this: the contaminated R/B detail coefficients
are attenuated precisely where the contamination is largest.

An alternative approach — separating into R, G1, G2, B sub-planes at
quarter resolution, decomposing each independently, and fusing in the
wavelet domain — would avoid cross-channel contamination entirely but
sacrifices full-resolution output and requires a reconstruction step.
The interleaved approach is preferred for its simplicity and full-res
output, with the understanding that the spatially-adaptive weighting
compensates for the cross-channel issue.


## Relationship to Other Features

- **Noise-variance-weighted fusion** (`doc/TASK_NOISE_WEIGHTED_FUSION.md`):
  The frequency-domain approach subsumes this.  Per-channel noise-variance
  weighting is built into the per-scale channel weights in noise-aware mode.
  If noise-variance-weighted fusion is implemented for Level 2 first, the
  same noise model infrastructure is reused here.

- **Virtual colour filter** (Stage 6) — see detailed analysis below.

- **Level 2 adaptive fusion**: Both coexist as selectable `--fusion` modes.
  They share the colour-strength metric concept and `--fusion-lo`/`--fusion-hi`
  thresholds.  Level 2 remains a simpler, faster alternative for cases where
  multi-scale processing is unnecessary.


## Interaction with Virtual Colour Filters

The colour filter (Stage 6) and frequency fusion (Stage 7) operate on
different axes — per-channel gain vs per-scale spatial weighting — but they
interact in a way that's worth understanding.

### Low frequencies: no conflict

The colour filter's purpose is **tonal rendering**: controlling the overall
brightness of coloured objects ("red jacket bright, blue sky dark").  This
is fundamentally low-frequency information — the broad tonal relationships
between scene objects.  These live in the coarse wavelet scales and the
residual, where all channels contribute with equal weight.  The colour
filter's tonal effect is fully preserved.

### High frequencies: partial tension

Fine detail and texture live in the finest wavelet scales, where green
dominates in coloured areas (default `rb_base = 0.25`).  Consider fine
red brick texture with `--filter red` (R=2.0, G=0.7, B=0.25):

1. Stage 6 amplifies R pixels by 2.0× — the brick pattern has strong
   contrast in the red channel.
2. Frequency fusion at scale 1, in coloured areas, attenuates R detail
   (×0.25) and keeps G detail (×1.0).
3. Green sees the red bricks with less contrast than red does (lower
   spectral response to red wavelengths).

Result: the overall brightness of the bricks is preserved (low
frequencies), but the finest texture detail in coloured areas comes
primarily from green, which has less contrast for this specific subject.

Note: in neutral or near-neutral areas (where alpha ≈ 0), all channels
contribute full fine detail regardless of the colour filter — the spatial
adaptivity prevents unnecessary attenuation.

### Why this is acceptable

Three factors limit the practical impact:

1. **Spectral overlap.**  The green CFA dye has broad sensitivity extending
   well into red and blue.  Green pixels still see significant contrast
   from coloured objects — just less than the dedicated channel.  This is
   exactly the spectral overlap information that our pipeline preserves.

2. **Only the finest 1–2 scales are affected.**  The "brick texture" as a
   recognisable pattern (scale 3+) gets full colour-filter weighting.
   Only pixel-level and 2–4 pixel features are green-biased.

3. **The alternative is the Bayer grid.**  Keeping R/B at full weight at
   fine scales preserves the colour filter's tonal character in detail
   but also preserves the grid artifact.  That is the fundamental
   trade-off this algorithm makes.

### User control via `--freq-detail`

The `--freq-detail` parameter controls the **maximum** R/B attenuation in
the most coloured regions:

| `--freq-detail` | Behaviour | Best for |
|---|---|---|
| 0.0 | Green-only fine detail in coloured areas | Maximum grid suppression, neutral filter |
| 0.25 (default) | Mostly green fine detail in coloured areas | Good general-purpose, mild filters |
| 0.5–0.75 | More R/B detail preserved in coloured areas | Strong colour filters |
| 1.0 | Equal weights everywhere | Pure wavelet averaging, no channel mixing |

In neutral areas, all channels always contribute full fine detail
regardless of this setting.

### Why not auto-adjust weights from the colour filter?

A tempting alternative: automatically weight fine-scale channels
proportionally to their filter weight, so a red filter user gets
red-dominant fine detail.  We choose not to do this because:

1. **It couples Stage 6 and Stage 7.**  The current design keeps them
   independent, which is architecturally cleaner and easier to reason
   about.

2. **High filter weight = amplified noise.**  A channel amplified by the
   colour filter also has amplified noise.  Favouring it at fine scales
   (where noise is most visible) is questionable — it trades grid
   suppression for noise.

3. **The noise-aware path already handles this.**  When a noise profile
   is available, the per-channel weights are derived from actual noise
   variance via `eff_gain[ch] = wb_gain[ch] * filter_weight[ch]`.
   Channels that are noisy (whether from WB gain or filter attenuation)
   are automatically down-weighted.  This is more principled than
   coupling to filter weights directly.

4. **`--freq-detail` gives the user explicit control** over the trade-off,
   which is preferable to opaque automatic behaviour for a creative tool.


## Results (2026-02-10)

### Implementation

Implemented as specified: à trous wavelet on the interleaved Bayer mosaic,
spatially-adaptive channel weighting from the 2×2 colour-strength metric.
CLI: `--fusion frequency`, `--freq-scales`, `--freq-detail`.  All unit and
integration tests pass.

### Bug found and fixed during testing

The original design weighted green detail at 1.0 at all scales and only
attenuated R/B.  This cannot suppress the Bayer grid below 50% because the
grid is a **cross-channel** phenomenon: at G positions the detail is
`0.5*(G-R)`, at R positions it is `0.5*(R-G)`.  Keeping green at full weight
preserves the green side of the grid intact.

**Fix:** apply the same per-scale weight to ALL channels (including green)
in coloured areas.  Grid suppression then works correctly: with `rb_base=0`,
all detail in coloured areas is suppressed → grid eliminated.  Neutral areas
(alpha≈0) still keep all channels at full weight.

### Benchmark (Olympus E-M10, ISO 200, neutral filter, camera WB)

Compared against Level 2 adaptive fusion (current best, `adaptive_v2` with
`base_blend=0`, no noise profile).

| Setting | cb/hf | p99 sharp | nyquist% | hf_rms_edges | hf_rms_flat |
|---------|-------|-----------|----------|--------------|-------------|
| **Level 2 adaptive (v2)** | **0.0097** | **69.81** | **0.000057** | 7.41 | 3.88 |
| freq rb=0.25 (default) | 0.0136 | 47.41 | 0.000839 | 5.69 | **2.86** |
| freq rb=0.50 | 0.0144 | 54.74 | 0.004736 | 9.28 | 4.38 |
| freq rb=0.75 | 0.0113 | 64.54 | 0.011331 | 13.52 | 6.07 |

### Assessment

**The frequency fusion does not improve on Level 2.**  No `rb_base` setting
matches Level 2's combined sharpness + grid suppression balance:

- **rb=0.25:** Good grid suppression (cb/hf 0.014) but **32% less sharp**
  (p99 47.4 vs 69.8).  The only measurable advantage is 27% lower flat-area
  noise (hf_rms_flat 2.86 vs 3.88) from the wavelet low-frequency averaging.
- **rb=0.50:** Moderate on both axes — neither sharp enough nor clean enough.
- **rb=0.75:** Closest to Level 2's sharpness (64.5 vs 69.8) but 200× worse
  Nyquist energy (0.011 vs 0.00006) — it's trading grid artifacts back to
  recover sharpness.

### Root cause: wavelet detail bands mix grid and real detail

The fundamental limitation is that the à trous wavelet detail bands at fine
scales contain **both** the Bayer grid energy and real spatial detail
(edges, texture).  Attenuating the band to suppress the grid also destroys
real detail indiscriminately.

Level 2's spatial approach (edge-directed cross-channel blending) is more
surgical: it specifically replaces each pixel with a weighted average of its
cross-channel neighbours, which cancels the inter-channel grid component
while preserving same-direction spatial detail.  The wavelet approach has no
equivalent mechanism to separate grid from detail within a frequency band.

### What the frequency approach offers

The one clear advantage is **low-frequency noise averaging** from the wavelet
residual.  At low `rb_base`, all channels contribute equally to the coarse
scales, giving up to ~2× SNR improvement in smooth areas.  This could be
valuable at high ISO where flat-area noise dominates.  However, the sharpness
cost makes it unsuitable as a general-purpose replacement for Level 2.

### Conclusion

Level 2 adaptive fusion remains the default and recommended mode.  The
frequency fusion is available via `--fusion frequency` for experimentation
and may have niche value at high ISO, but it is **not** a step forward for
general use.  Future improvements to grid suppression should focus on
enhancing Level 2 (e.g. noise-variance-weighted fusion) rather than
revisiting the wavelet approach.
