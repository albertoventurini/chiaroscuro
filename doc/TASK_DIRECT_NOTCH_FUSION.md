# Task: Direct-Source Wavelet Notch Fusion

Replace the residual fusion's scale 1 treatment.  Instead of computing scale 1
from the residual (direct − adaptive) and trying to clean it, compute scale 1
from the direct readout itself — where the grid artifact has a clean, predictable
structure that the notch filter is mathematically designed to remove.


## Key Types and Utilities

Types used throughout this document (defined in existing headers):

- **`ProcessingBuffer`** (`include/raw_mono/pipeline.h`) — holds the full Bayer
  buffer plus metadata (width, height, white_level, CFA pattern).
- **`MonoImage`** (`include/raw_mono/bayer_to_mono.h`) — output image: width,
  height, white_level, and `std::vector<float> data`.
- **`NoiseAwareParams`** (`include/raw_mono/bayer_to_mono.h`) — noise profile
  parameters for spatially-adaptive thresholds (sigma, profile path).
- **`bayer_to_mono(buf, strength)`** (`include/raw_mono/bayer_to_mono.h`) —
  converts Bayer to mono.  `strength=0` gives the **direct readout**: each pixel
  is exactly the sensor's value for that CFA position, no cross-channel blending.

Shared wavelet utilities (internal header `src/wavelet_utils.h`, impl in
`src/wavelet_utils.cpp`):

- **`detail::atrous_blur(src, dst, tmp, W, H, spacing)`** — separable à trous
  blur with B3-spline kernel `[1/16, 4/16, 6/16, 4/16, 1/16]` at given spacing.
- **`detail::compute_alpha_map(buf, alpha, lo, hi, eps, noise_aware)`** — per-pixel
  colour-strength map from 2×2 Bayer cells.  Output in [0,1]: 0 = neutral (no
  grid artifact), 1 = coloured (grid present).  Uses smoothstep interpolation
  between `lo` and `hi` thresholds.

The **`notch_filter_3tap`** function is currently a `static` function in
`src/residual_fusion.cpp` (lines 15–38).  It needs to be either extracted to
`src/wavelet_utils.h` or duplicated in the new file.  It's a separable [1/4,
1/2, 1/4] filter: horizontal pass then vertical pass, mirror boundary conditions.


## Background: What We Learned from Residual Fusion Tuning

The residual fusion algorithm (see `doc/TASK_RESIDUAL_WAVELET_FUSION.md` and
`src/residual_fusion.cpp`) decomposes the residual (direct − adaptive) into
wavelet scales and injects them back into the adaptive base:

- **Scales 2+** (period ≥ 4px): injected losslessly.  These contain real detail
  and zero grid artifact.  This works perfectly.
- **Scale 1** (period ~2px): contains both the grid artifact and the finest real
  detail.  We tried notch-filtering it, but the cb/hf metric rose from 0.0077
  (adaptive) to 0.0108 — worse, not better.

Dropping scale 1 entirely (`scale1_strength=0`) gave the best results:
cb/hf = 0.0075 (slightly better than adaptive), p99 sharpness 73.4 (up from
73.0), MF% 2.06 (up from 1.99).  But we're leaving finest-detail recovery on
the table.

### Why the notch filter failed on the residual's scale 1

The notch filter `[1/4, 1/2, 1/4]` is designed to zero out a specific pattern:
the every-other-pixel alternation that IS the Bayer grid.  On a signal where the
grid is a clean alternating pattern, this works perfectly.

The direct readout is that signal.  Each pixel is exactly the sensor's reading
for that CFA position.  The grid alternation comes directly from the Bayer
mosaic — it's a pure, regular pattern.

But the residual is `direct − adaptive`, and the adaptive fusion has done a lot
of processing to each pixel: edge-directed cross-channel blending, bilateral
range weighting, threshold-based strength modulation.  These spatial operations
transform the signal in ways that disrupt the grid's clean alternating structure.
The residual's scale 1 is the difference of two differently-processed signals —
it no longer has a neat every-other-pixel pattern that the notch filter can
cleanly target.

This is why the notch worked poorly on the residual but might work well on the
direct readout.


## The Idea

Decompose the **direct readout** into wavelet scales.  Scale 1 of the direct
readout contains the grid artifact in its original, clean form — exactly the
pattern the notch filter is designed to remove.  Notch-filter it, alpha-modulate
to preserve detail in neutral areas, and reassemble.

This gives us the best of both worlds:
- All the detail of the direct readout, including the finest scale
- Grid artifact removed precisely at scale 1 in coloured areas

### Why this should outperform the current residual fusion

The current residual fusion (with `scale1_strength=0`) outputs:

```
output = adaptive + (residual − scale1_of_residual)
       = adaptive + (direct − adaptive) − scale1(direct − adaptive)
       = direct − scale1(direct) + scale1(adaptive)
```

In other words: take the direct readout, remove its finest scale, and replace it
with the adaptive fusion's finest scale.  The adaptive fusion's finest scale has
reduced detail because of the spatial blending.

The new approach outputs:

```
output = notch_filtered_scale1(direct) + scale2(direct) + ... + lowpass(direct)
       = direct, but with only the grid artifact removed from scale 1
```

The difference: instead of replacing scale 1 with the adaptive's (blurry) version,
we keep the direct readout's scale 1 but with just the grid frequency removed.
This preserves more fine detail.


## Algorithm

```
1. direct = bayer_to_mono(buf, strength=0)       // Full-resolution direct readout

2. alpha  = compute_alpha_map(buf)                // Colour-strength map [0,1]

3. Decompose direct into wavelet scales via à trous:
     smooth_0 = direct
     For j = 1 to num_scales:
       smooth_j = atrous_blur(smooth_{j-1}, spacing=2^{j-1})
       detail_j = smooth_{j-1} - smooth_j
     lowpass = smooth_{num_scales}

4. Treat scale 1:
     notched_detail_1 = notch_filter_3tap(detail_1)
     treated_1[i] = (1 - alpha[i]) * detail_1[i]          // neutral: raw (no grid)
                   +      alpha[i]  * notched_detail_1[i]  // coloured: notched

5. Reconstruct:
     output = treated_1 + detail_2 + ... + detail_N + lowpass
```

No second pass.  No adaptive fusion.  No residual computation.

### Why decompose into wavelet scales instead of notch-filtering the full image?

The notch filter `[1/4, 1/2, 1/4]` doesn't only affect the grid frequency.  Its
frequency response is `0.5 + 0.5·cos(ω)`, which rolls off gradually — at half
the grid frequency it already attenuates by 50%.  Applied to the full image, it
would blur mid-frequency detail everywhere.

By decomposing into wavelet scales and only notch-filtering scale 1, we limit
the collateral damage to just the finest frequency octave.  Scales 2+ pass
through untouched.

### Why this should work on the direct readout

The Bayer grid in the direct readout follows the CFA modulation model
(Alleysson et al., IEEE TIP 2005):

```
CFA(x,y) = L(x,y) + C₁(x,y)·cos(πx) + C₂(x,y)·cos(πy) + C₃(x,y)·cos(π(x+y))
```

Where L is luminance (what we want) and C₁, C₂, C₃ are chrominance terms
(the grid).  The chrominance carriers are at exact frequencies: (π,0), (0,π),
(π,π).

The separable notch filter `[1/4, 1/2, 1/4]` has transfer function:

```
H(ωx,ωy) = [0.5 + 0.5·cos(ωx)] · [0.5 + 0.5·cos(ωy)]
```

This is exactly zero at all three carrier frequencies:
- H(π,0) = 0·1 = 0
- H(0,π) = 1·0 = 0
- H(π,π) = 0·0 = 0

So on a signal that matches the CFA model, the notch filter perfectly removes
the chrominance carriers and leaves only the luminance L(x,y), convolved with a
mild smoothing kernel.

The direct readout matches the CFA model exactly.  The residual does not.

### Potential limitation

The chrominance terms C₁, C₂, C₃ vary across the image (they depend on scene
colour).  This spatial variation gives the grid carriers some bandwidth around
the carrier frequencies.  The notch filter has a gentle roll-off, so grid energy
slightly away from exact Nyquist may not be fully removed.

If C₁/C₂/C₃ vary slowly (smooth colour gradients), the bandwidth is narrow and
the notch works well.  If they vary rapidly (a hard edge between a red and blue
surface), the bandwidth is wider and some grid energy may leak through.

The alpha-modulation helps: neutral areas (no colour → no grid) get the raw
direct readout with zero attenuation.  Only coloured areas get the notch, and
only they have a grid to remove.

Whether this is clean enough (cb/hf ≤ 0.01) is an empirical question.


## Parameters

```cpp
struct DirectNotchParams {
    int   num_scales      = 3;      // Wavelet decomposition depth (2-5)
    float lo_threshold    = 0.05f;  // Alpha map: colour_strength below → neutral
    float hi_threshold    = 0.20f;  // Alpha map: colour_strength above → coloured
    float epsilon         = 1e-6f;  // Numerical stability
    const NoiseAwareParams* noise_aware = nullptr;  // Noise-aware alpha map
};
```

No `strength` parameter needed — this is not blending two images.  The output
is the direct readout with the grid surgically removed.

### CLI Options

```
--fusion direct-notch          Select this fusion mode
```

Shared options (already exist, reused for the alpha map):
```
--fusion-lo <f>                Colour-strength neutral threshold (default 0.05)
--fusion-hi <f>                Colour-strength coloured threshold (default 0.20)
--noise-sigma <n>              Noise threshold factor (default 3.0)
--noise-profile <path>         Noise profile for noise-aware thresholds
```


## Implementation Plan

### Files to create

1. **`include/raw_mono/direct_notch_fusion.h`** — `DirectNotchParams` struct and
   `bayer_to_mono_direct_notch()` declaration.

2. **`src/direct_notch_fusion.cpp`** — Implementation.  Uses shared utilities
   from `src/wavelet_utils.h` (`atrous_blur`, `compute_alpha_map`) and the
   `notch_filter_3tap()` from `src/residual_fusion.cpp` (extract to
   `wavelet_utils` or duplicate — it's 15 lines).

3. **`test/test_direct_notch_fusion.cpp`** — Tests.

### Files to modify

1. **`src/main.cpp`** — Add `direct-notch` to the `FusionMode` enum and CLI.
2. **`CMakeLists.txt`** — Add new source files and test target.

### Pseudocode

```cpp
MonoImage bayer_to_mono_direct_notch(const ProcessingBuffer& buf,
                                      const DirectNotchParams& params)
{
    const int W = buf.width, H = buf.height;
    const size_t npix = W * H;

    // Step 1: Direct readout
    MonoImage direct = bayer_to_mono(buf, /*strength=*/0.0f);

    // Step 2: Alpha map
    std::vector<float> alpha(npix);
    detail::compute_alpha_map(buf, alpha.data(),
                              params.lo_threshold, params.hi_threshold,
                              params.epsilon, params.noise_aware);

    // Step 3: Wavelet decomposition of direct
    std::vector<float> smooth(direct.data.begin(), direct.data.end());
    std::vector<float> blurred(npix), tmp(npix);
    std::vector<float> output(npix, 0.0f);

    // clamp_scales: auto-reduce num_scales for small images so the
    // largest wavelet spacing doesn't exceed half the image dimension.
    // Inline or copy from src/residual_fusion.cpp (lines 79-87).
    int num_scales = std::clamp(params.num_scales, 2, 5);
    {
        int max_reach = 2 * (1 << (num_scales - 1));
        int min_dim = std::min(W, H);
        while (num_scales > 2 && max_reach >= min_dim / 2) {
            --num_scales;
            max_reach = 2 * (1 << (num_scales - 1));
        }
    }

    for (int j = 1; j <= num_scales; ++j) {
        int spacing = 1 << (j - 1);
        detail::atrous_blur(smooth.data(), blurred.data(), tmp.data(),
                            W, H, spacing);

        if (j == 1) {
            // Scale 1: notch filter + alpha modulation
            std::vector<float> detail_1(npix);
            for (size_t i = 0; i < npix; ++i)
                detail_1[i] = smooth[i] - blurred[i];

            std::vector<float> notched(npix);
            notch_filter_3tap(detail_1.data(), notched.data(), tmp.data(), W, H);

            for (size_t i = 0; i < npix; ++i) {
                float d1 = (1.0f - alpha[i]) * detail_1[i]
                         +         alpha[i]  * notched[i];
                output[i] += d1;
            }
        } else {
            // Scales 2+: inject directly (no grid, no filtering)
            for (size_t i = 0; i < npix; ++i)
                output[i] += smooth[i] - blurred[i];
        }

        std::swap(smooth, blurred);
    }

    // Lowpass
    for (size_t i = 0; i < npix; ++i)
        output[i] += smooth[i];

    // Clamp
    MonoImage out;
    out.width = W;  out.height = H;
    out.white_level = buf.white_level;
    for (size_t i = 0; i < npix; ++i)
        output[i] = std::clamp(output[i], 0.0f, out.white_level);
    out.data = std::move(output);
    return out;
}
```


## Evaluation

### Metrics

All metrics come from `compare_images.py`.  Run it with 2+ JPEG images and it
prints a comparison table.

- **cb/hf** (checkerboard / high-frequency ratio): measures how much of the
  high-frequency energy looks like a checkerboard pattern vs real detail.  Lower
  is better.  Target: ≤ 0.01.  Adaptive baseline: 0.0077.
- **p99 sharp** (99th-percentile gradient magnitude): measures edge sharpness
  across the image.  Higher is better.
- **MF%** (mid-frequency power percentage): fraction of total spectral power in
  the mid-frequency band.  Higher means more real detail preserved.
- **hf_rms_flat** (high-frequency RMS in flat regions): noise in smooth areas.
  Lower is better.  Should stay near baseline (~4.10).

### Expected outcomes vs current best (residual fusion, scale1=0)

| Metric      | residual s1=0 | direct-notch (expected) | Notes |
|-------------|---------------|-------------------------|-------|
| cb/hf       | 0.0075        | ≤ 0.0080                | Might be slightly higher due to imperfect notch, but much better than residual s1=1.0 (0.0108) |
| p99 sharp   | 73.4          | 73.5–74.0               | Should recover some of the finest detail that s1=0 drops |
| MF%         | 2.06          | 2.06–2.10               | Scales 2+ are the same; scale 1 adds a bit |
| hf_rms_flat | 4.10          | ~4.10                   | Should be similar |

The key question: does the notch filter on the direct readout's scale 1 remove
enough grid to keep cb/hf ≤ 0.01, while recovering measurably more fine detail
than dropping scale 1 entirely?

If cb/hf stays below 0.01, this becomes the new default fusion mode: simpler
than residual fusion (one pass, no adaptive), better detail (finest scale
preserved).

If cb/hf rises above 0.01, the approach can be combined with the existing
residual fusion: use direct-notch for scale 1 instead of adaptive's scale 1,
keeping the residual injection for scales 2+.

### Comparison images

```bash
# Current best: residual fusion with s1=0
./build/raw-mono --jpeg --fusion residual -o out_residual.jpg test/samples/olympus_em10.ORF

# New: direct notch fusion
./build/raw-mono --jpeg --fusion direct-notch -o out_direct_notch.jpg test/samples/olympus_em10.ORF

# Reference: adaptive (baseline)
./build/raw-mono --jpeg --fusion adaptive --range-sigma 0.01 -o out_adaptive.jpg test/samples/olympus_em10.ORF

python3 compare_images.py out_adaptive.jpg out_residual.jpg out_direct_notch.jpg
```


## References

- Alleysson, Susstrunk, Herault: "Linear demosaicing inspired by the human
  visual system" (IEEE TIP 2005) — the CFA frequency-domain model that the
  notch filter is designed around.
- `src/residual_fusion.cpp` — current residual fusion implementation.
- `DEVLOG.md` 2026-02-11 entry — scale 1 tuning data showing why the notch
  failed on the residual but motivating this approach.
- `doc/TASK_ADVANCED_FUSION.md` Sub-Task C — related notch filter approach
  (operates on the full image rather than on wavelet scale 1).
