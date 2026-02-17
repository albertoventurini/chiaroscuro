# Task: Clean-Room AMaZE Demosaicing Implementation

## Motivation

The hybrid wavelet fusion (`--fusion amaze-hybrid-wavelet`, the default mode)
produces the best monochrome results. It combines a direct Bayer readout with
AMaZE-demosaiced RGB to recover genuine detail while suppressing Bayer grid
artefacts.

However, AMaZE demosaicing is embedded inside LibRaw's `dcraw_process()`
pipeline. The function `amaze_demosaic(raw_path)` creates a fresh LibRaw
instance, re-reads the RAW file from disk, and runs AMaZE internally. This
means:

1. **Virtual colour filters cannot be pre-applied.** The Bayer-domain colour
   filter is applied to our `ProcessingBuffer`, but LibRaw's AMaZE never sees
   it. The workaround is a post-fusion gain map, which is less physically
   correct.

2. **Double work.** The RAW file is read and preprocessed twice.

3. **No control over preprocessing.** LibRaw applies its own black subtraction,
   WB, and scaling before AMaZE runs.

### Why clean-room instead of GPL extraction

The existing AMaZE source code (`amaze_demosaic_RT.cc`) is licensed GPL v3+.
Copying it — even with I/O adaptations — makes the binary GPL-encumbered.

An alternative exists: Melichar Konecny's bachelor thesis (Charles University,
2025) provides a complete, independent, published mathematical description of
the AMaZE algorithm in Chapter 3 (pages 30-52):

> Konecny, M. (2025). *Demosaicing algorithms applied to early color
> photography.* Bachelor thesis, Faculty of Mathematics and Physics, Charles
> University, Prague.
> https://dspace.cuni.cz/bitstream/handle/20.500.11956/202634/130436649.pdf

The thesis describes every formula, every threshold, every kernel matrix, and
every decision rule. It was written by independently documenting the algorithm
from the RawTherapee implementation — it is the author's own academic work.

**Algorithms are not copyrightable** — only specific code expressions are.
Writing our implementation from the published mathematical description in this
thesis constitutes clean-room development. The resulting code is our own
original work and can be licensed however we choose.

A local copy of the PDF is at: `~/Downloads/130436649.pdf`

### Thesis gaps vs real implementation

The thesis provides the correct high-level structure but omits several
implementation-critical details that were identified by reviewing the real
AMaZE source code. These are documented in [Appendix A](#appendix-a-thesis-gaps)
and must be addressed during implementation. The integration test
(`test_native_vs_libraw`) is the primary safety net for catching any remaining
gaps.

## Algorithm Reference Summary

AMaZE (Aliasing Minimization and Zipper Elimination) by Emil J. Martinec
(2008-2010). The thesis describes it in three major phases:

### Phase 1: Green channel interpolation (thesis 3.1)

**3.1.1 — Obtaining H/V color differences.** For every pixel:
- Compute gradient-based directional weights W^H, W^V from same-color pixel
  differences (Eq 3.1).
- Compute homogeneity metric S from squared gradients (Eq 3.2).
- For each cardinal direction (up/down/left/right), interpolate the missing
  green channel using two methods:
  - **Color ratio method:** weighted average of nearest same-color neighbours'
    ratios, using swapped gradient weights.
  - **Hamilton-Adams method:** neighbour green + half the second derivative of
    the same-color channel.
- If color ratio deviates from 1 by more than T_cr=0.75, fall back to
  Hamilton-Adams for that direction.
- **[GAP-1] Forced HA fallback near highlights:** After the per-direction CR/HA
  selection, if *any* of `cfa[indx]`, vertical HA value, or horizontal HA value
  exceeds `0.8 * clip_pt`, force Hamilton-Adams for ALL directions. This
  prevents unreliable color ratios near sensor clipping from corrupting the
  interpolation. The thesis does not mention this 0.8 threshold.
- Combine up+down into vertical, left+right into horizontal, using
  gradient-weighted averages.
- **[GAP-2] Sign convention:** Color differences are stored with a sign variable
  `sgn` that depends on pixel type. At R/B sites (`FC&1 == 0`), `sgn = +1` so
  `CD = G_interp - cfa` (i.e. G-R or G-B). At G sites (`FC&1 == 1`),
  `sgn = -1` so `CD = cfa - G_interp` (i.e. R-G or B-G). Both pixel types
  share the same CD arrays. All downstream math (bounding, variance, Nyquist)
  depends on this sign convention.
- **[GAP-4]** Compute squared directional interpolation differences
  ID^V = min(SQR(HA_up - HA_down), SQR(CR_up - CR_down)),
  ID^H = min(SQR(HA_left - HA_right), SQR(CR_left - CR_right)).
  The MIN selects the method with smaller directional disagreement (Eq 3.3).
  The thesis omits the MIN operation.

**3.1.2 — Refining H/V color differences.** For each pixel:
- Estimate variance of each interpolation method (HA vs CR) along H and V
  using 3-pixel neighborhoods (Eq 3.4, 3.5).
- Choose the method with lower variance (Eq 3.6).
- **[GAP-3] Bounding has two separate code paths depending on pixel type.**
  At R/B sites (`sgn=+1`): test `CD < 0` (interpolated G below sampled R/B).
  If `3*CD < -(G_interp + cfa)`, hard-clamp via ULIM. Otherwise blend with
  weight `w = 1 + 3*CD/(eps + G_interp + cfa)`. At G sites (`sgn=-1`):
  test `CD > 0`, with mirrored signs throughout. Additionally, a hard
  `clip_pt` overflow clamp is applied: if the reconstructed value exceeds
  `clip_pt`, force ULIM clamping. The thesis describes only the R/B case and
  omits the clip_pt overflow clamp.
- **[GAP-6] Squared values computed after bounding:** The squared color
  differences `CD_sq_v`, `CD_sq_h`, and `(CD_v - CD_h)^2` must be computed
  AFTER the bounding pass, not before. This ensures the Nyquist detection and
  variance weights use bounded values.

**3.1.3 — Weights for combining H/V.** At R/B pixel positions:
- Compute per-cardinal-direction variance of color differences over a 4-pixel
  neighborhood (7 rows/cols of same-color pixels).
- Combine cardinal variances into H and V using gradient weights.
- Combine cardinal squared differences (from ID^V, ID^H) into H and V.
- Compute two weight signals:
  - w_var = var(CD^H) / (var(CD^H) + var(CD^V)) — variance-based
  - w_diff = d_H / (d_H + d_V) — difference-based
- **[GAP-7]** Final weight W^HV: use w_var when both signals agree on
  direction (product `(0.5-w_var)*(0.5-w_diff) > 0`) AND w_diff is closer
  to 0.5 than w_var (`|0.5-w_diff| < |0.5-w_var|`). Otherwise use w_diff.
  The second condition means w_var is only used when it is the *stronger*
  signal. The thesis omits this second condition.

**3.1.4 — Nyquist area detection.** At R/B positions:
- Compute SD = (CD^V - CD^H)^2 at each pixel.
- Apply 5x5 quincunx Gaussian kernel (sigma~1.2 per code comments; the thesis
  says sigma~1.7 but provides exact coefficient matrices — use those) to
  SD → E_diff.
- Apply full 5x5 Gaussian kernel (sigma~1.2 per code comments) to
  homogeneity S → E_grad.
- Nyquist test: N = 1 if E_diff/E_grad > T_nyquist (0.5), else 0.
- Second pass: majority voting among 8 same-color neighbours within radius 2.
  If >= 5 Nyquist neighbours → force Nyquist; if <= 3 → force non-Nyquist.

**3.1.5 — Nyquist area interpolation.** For Nyquist pixels only:
- Recalculate H/V weights W^HV using a wide 13x13 pixel area (summation
  indices -3..3 stepping by 2), gathering only Nyquist-flagged pixels.
- **[GAP-5]** Five sums accumulated over the Nyquist neighbourhood:
  - `sumh` += `cfa - 0.5*(cfa_left + cfa_right)` (half-difference, not plain CD)
  - `sumv` += `cfa - 0.5*(cfa_up + cfa_down)`
  - `sumsqh` += `0.5*(SQR(cfa-cfa_left) + SQR(cfa-cfa_right))`
  - `sumsqv` += `0.5*(SQR(cfa-cfa_up) + SQR(cfa-cfa_down))`
  - `areawt` = count of Nyquist pixels in neighbourhood
- Variance: `max(0, areawt * sumsqh - sumh^2)` (not `0.5*s*sq - cd^2` as
  the thesis simplifies). The thesis's formula is a simplification that
  doesn't match the actual accumulation.
- Recompute W^HV = var_h / (var_h + var_v).

**3.1.6 — Populating green channel.** For each R/B pixel:
- Confidence check: if average W^HV of 4 diagonal neighbours is closer to 0.5
  than pixel's own W^HV, replace with that average.
- Final green: G = R + CD^V * W^HV + CD^H * (1 - W^HV).

**3.1.7 — Nyquist curvature refinement.** For Nyquist R/B pixels only:
- Compute horizontal/vertical curvature of green channel:
  C^H = (G_hat - 0.5*(G_left + G_right))^2,
  C^V = (G_hat - 0.5*(G_up + G_down))^2.
- Apply 5x5 quincunx Gaussian kernel (sigma~1.5, exact coefficients in
  thesis) to curvatures → h_curv, v_curv.
- Recompute green: CD = (CD^H * v_curv + CD^V * h_curv) / (h_curv + v_curv),
  G = R + CD.

### Phase 2: Diagonal green channel interpolation (thesis 3.2)

**3.2.1 — Diagonal chroma interpolation.** At R/B positions:
- Compute diagonal gradients D^P (positive/NE diagonal) and D^N
  (negative/SE diagonal) from chroma neighbours (Eq 3.7).
- **[GAP-14]** At green positions (ONLY), compute diagonal variance-like values
  V^P, V^N (Eq 3.8). These buffers are zero at R/B positions. The Gaussian
  kernel that later samples these values must hit green-site offsets.
- For each of 4 diagonal directions (NW, NE, SW, SE):
  - Compute color ratio: cr = 2 * B_neighbour / (R_centre + R_diag_neighbour).
  - Compute Hamilton-Adams: B_hat = B_neighbour + (R_centre - R_diag) / 2.
  - Choose: if |1 - cr| < T_cr, use color ratio; else use Hamilton-Adams.
- Combine diagonals into positive and negative using gradient-weighted
  averages from D^P, D^N.
- Apply 5x5 quincunx-complement Gaussian kernel (sigma=1.5, exact
  coefficients in thesis) on V^P, V^N → w_P, w_N.
- Compute diagonal weight: W^NP = w_N / (w_P + w_N) (Eq 3.9).
- Confidence check (same as 3.1.6 but for W^NP).
- Combine: B^D = B^P * W^NP + B^N * (1 - W^NP).
- **[GAP-9]** Store `rbint = 0.5 * (cfa + B_weighted)` = `(R + B_interp) / 2`.
  This is NOT just B_interp — it's the average of the sampled color and the
  interpolated opposite color. This value is used as a denominator in Phase 2c
  color ratios: `cr = 2 * G_neighbour / (rbint + rbint_neighbour)`.
- **[GAP-8]** Bound interpolations: similar 3-case structure to 3.1.2 but with
  DIFFERENT thresholds and signs. Tests `rbp < cfa` (not `CD < 0`), threshold
  is `2*rbp < cfa` (not `3*CD`), blend weight is `2*(cfa-rbp)/(eps+rbp+cfa)`.
  Plus a hard `clip_pt` overflow clamp. NOT the same logic as Phase 1.

**3.2.2 — Combining positive and negative diagonals.** Same confidence
check and weighted combination as described above.

**3.2.3 — Green from diagonal chroma.** If diagonal weights are more
confident than H/V weights (|0.5 - W^NP| > |0.5 - W^HV|):
- Re-interpolate green using color ratios to diagonally-interpolated blue
  channel, with Hamilton-Adams fallback.
- Combine 4 cardinal directions using gradient weights.
- Bound interpolations.
- Combine H/V using W^HV weights.
- Recalculate color difference.

### Phase 3: Chroma interpolation (thesis 3.3)

**3.3.1 — Blue CD at red positions (and red CD at blue positions).**
- **[GAP-11]** Split the unified color difference array into two channels:
  `CD_R[pos]` = CD at R pixel positions (G-R), `CD_B[pos]` = CD at B pixel
  positions (G-B). This is done by iterating the B-coset (determined by
  `ey, ex` CFA offsets), moving `Dgrb[indx][0]` → `Dgrb[indx][1]` and zeroing
  `Dgrb[indx][0]`. After this, `[0]` holds G-R (nonzero at R sites) and `[1]`
  holds G-B (nonzero at B sites). The subsequent interpolation fills the gaps.
- **[GAP-12]** Compute diagonal directional weights: inverse of sum of absolute
  color difference gradients along each diagonal (3 terms each). The four
  directions (NW, NE, SW, SE) use ASYMMETRIC offset patterns — `wtsw`/`wtse`
  are NOT mirrors of `wtnw`/`wtne`. Each samples a different triangle of
  neighbours. The exact offsets must be matched precisely.
- For each diagonal direction, compute sharpened weighted sum of blue color
  differences using coefficients: 1.325 (nearest), -0.175, -0.175, -0.075
  (farther neighbours).
- Combine 4 diagonal sums using directional weights → CD^B at red positions.

**3.3.2 — Chroma at green positions.**
- Weighted average of 4 nearest chroma neighbours' color differences using
  the H/V weights W^HV:
  w_sum = W^HV_(-1,0) + W^HV_(1,0) + (1 - W^HV_(0,-1)) + (1 - W^HV_(0,1)).
- CD^R and CD^B at green position are both computed this way.

**Final output:** R = G - CD^R (or sampled R), G = sampled or interpolated G,
B = G - CD^B (or sampled B).

## API Design

### New files

**`src/amaze_demosaic.h`** — Internal header:
```cpp
#pragma once
#include <vector>

namespace raw_mono {

struct AmazeResult {
    std::vector<float> rgb;  // interleaved [R,G,B,...], range [0, white_level]
    int width, height;
};

// Clean-room AMaZE demosaicing operating on a float CFA buffer.
// Input: ProcessingBuffer-style data (one float per pixel, Bayer mosaic).
// Output: full RGB image as interleaved float triplets.
//
// Parameters:
//   cfa_data      — one float per pixel, range [0, white_level]
//   width, height — image dimensions
//   filters       — LibRaw-style CFA bitmask
//   top_margin, left_margin — CFA phase offsets for FC() alignment
//   clip_pt       — highlight clipping threshold. In the original AMaZE this
//                   is min(wb_multipliers), representing the value above which
//                   at least one channel would clip after WB scaling. For our
//                   pipeline where WB is already applied and data is in
//                   [0, white_level], this should be white_level. AMaZE uses
//                   0.8*clip_pt as the threshold for forcing Hamilton-Adams
//                   fallback in highlights, and clip_pt as the hard overflow
//                   clamp. Setting this too high disables highlight protection;
//                   too low causes unnecessary HA fallback in midtones.
AmazeResult amaze_demosaic_buffer(
    const float* cfa_data,
    int width, int height,
    unsigned filters,
    int top_margin, int left_margin,
    float clip_pt);

} // namespace raw_mono
```

**`src/amaze_demosaic.cpp`** — The clean-room implementation (~800-1200 lines).

**`test/test_amaze_demosaic.cpp`** — Unit + integration tests.

### Adapter function

In `include/raw_mono/amaze_desat.h`, add:
```cpp
// AMaZE demosaic from ProcessingBuffer (no file re-read, no LibRaw).
AmazeRgbImage amaze_demosaic_native(const ProcessingBuffer& buf);
```

Implementation in `src/amaze_desat.cpp`:
```cpp
AmazeRgbImage amaze_demosaic_native(const ProcessingBuffer& buf) {
    auto result = amaze_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level);

    // Convert float RGB → uint16 RGB (AmazeRgbImage format)
    AmazeRgbImage rgb;
    rgb.width = result.width;
    rgb.height = result.height;
    rgb.data.resize(result.rgb.size());
    const float scale = 65535.0f / buf.white_level;
    for (size_t i = 0; i < result.rgb.size(); ++i)
        rgb.data[i] = (uint16_t)std::clamp(
            std::roundf(result.rgb[i] * scale), 0.0f, 65535.0f);
    return rgb;
}
```

This returns the same `AmazeRgbImage` format as the existing `amaze_demosaic()`,
so all downstream code (desaturation, gain map, hybrid modes) works unchanged.

**Note:** This adapter introduces a float32→uint16→float32 round-trip (the
hybrid functions later convert uint16 back to float for luminance computation).
This is acceptable for initial integration. A future optimization should have
the `_from_rgb()` hybrid variants accept `AmazeResult` directly to keep the
entire path in float32.

## Implementation Plan

### Step 1: Core AMaZE — `src/amaze_demosaic.cpp`

Implement from thesis Chapter 3 formulas. Structure the code in clearly
separated phases matching the thesis sections:

```
Phase 1: Green channel (H/V)
  1a. Gradient weights W^H, W^V and homogeneity S          [thesis 3.1, Eq 3.1-3.2]
  1b. Cardinal color differences (CR + HA + selection)      [thesis 3.1.1-3.1.2]
  1c. H/V combination weights W^HV                         [thesis 3.1.3]
  1d. Nyquist detection                                    [thesis 3.1.4]
  1e. Nyquist interpolation (wide-area recalc)             [thesis 3.1.5]
  1f. Populate green + confidence check                    [thesis 3.1.6]
  1g. Nyquist curvature refinement                         [thesis 3.1.7]

Phase 2: Diagonal green refinement
  2a. Diagonal gradients + chroma interpolation             [thesis 3.2.1]
  2b. Combine +/- diagonals                                [thesis 3.2.2]
  2c. Green from diagonal chroma (when diagonal > H/V)     [thesis 3.2.3]

Phase 3: Chroma interpolation
  3a. Blue CD at red positions (red CD at blue)            [thesis 3.3.1]
  3b. Chroma at green positions                            [thesis 3.3.2]
  3c. Populate final RGB                                   [thesis 3.3.2]
```

**Implementation details:**

- **Tile-based processing:** Process in 512x512 tiles with 16-pixel overlap for
  border handling. This keeps working set in L2 cache and enables OpenMP
  parallelism. (The thesis describes a per-pixel algorithm; tiling is our
  engineering choice for performance.)

- **Border handling:** Mirror-reflection at image edges (standard technique).
  Helper: `inline int mirror(int pos, int size)`.

- **Numerical robustness:** Add small epsilon (1e-10f) to all denominators to
  avoid division by zero. Clamp intermediate values where indicated by the
  bounding rules.

- **Memory layout:** Per-tile working buffers allocated as contiguous arrays.
  Key buffers per tile:
  - `float cfa[TS*TS]` — input CFA tile
  - `float rgb[3][TS*TS]` — output RGB channels
  - `float cd_h[TS*TS], cd_v[TS*TS]` — H/V color differences
  - `float w_hv[TS*TS]` — H/V combination weight
  - `float w_np[TS*TS]` — diagonal combination weight
  - `int nyquist[TS*TS]` — Nyquist flags
  - Various temporary buffers for gradients, variances, interpolations

- **Constants from thesis:**
  - T_cr = 0.75 (color ratio threshold)
  - T_nyquist = 0.5 (Nyquist detection threshold)
  - 0.8 * clip_pt (forced HA fallback threshold — not in thesis)
  - Gaussian kernels: use the exact coefficient matrices from the thesis. Note
    that the thesis labels these as sigma~1.7/1.5 but the code comments say
    sigma~1.2. The exact coefficient values (not the sigma labels) are what
    matter. The thesis provides four kernels:
    - Nyquist detection (quincunx, 5x5): 0.037, 0.073, 0.104, 0.147...
    - Nyquist detection (full, 5x5): 0.018, 0.031, 0.037, 0.052, 0.062, 0.074...
    - Curvature refinement (quincunx, 5x5): 0.029, 0.07, 0.109, 0.17...
    - Diagonal weights (quincunx complement, 5x5): 0.056, 0.137...
  - Sharpening coefficients: 1.325, -0.175, -0.175, -0.075 (chroma
    interpolation)

- **Border handling:** After tile processing, a separate `border_interpolate()`
  pass fills the outermost 3-4 pixels using simple bilinear interpolation.
  Without this, edge pixels would be uninitialized.

- **OpenMP:** `#pragma omp parallel for schedule(dynamic)` over tiles.

### Step 2: Adapter + pipeline integration

1. Add `amaze_demosaic_native()` to `src/amaze_desat.cpp` (as shown above).

2. Add `_from_rgb()` variants to hybrid functions. These accept a pre-computed
   `AmazeRgbImage` instead of a raw_path, separating demosaicing from fusion:

   **In `include/raw_mono/amaze_hybrid_wavelet.h`:**
   ```cpp
   MonoImage amaze_hybrid_wavelet_from_rgb(
       const AmazeRgbImage& rgb,
       const ProcessingBuffer& buf,
       const HybridWaveletParams& params = {},
       std::vector<float>* gain_map_out = nullptr);
   ```

   **In `include/raw_mono/amaze_hybrid.h`:**
   ```cpp
   MonoImage amaze_hybrid_from_rgb(
       const AmazeRgbImage& rgb,
       const ProcessingBuffer& buf,
       const AmazeHybridParams& params = {},
       std::vector<float>* gain_map_out = nullptr);
   ```

   Implementation: move the existing function body into the `_from_rgb()`
   variant (replacing the `amaze_demosaic(raw_path)` call with the `rgb`
   parameter). The old function becomes a thin wrapper:
   ```cpp
   MonoImage amaze_hybrid_wavelet(const char* raw_path, ...) {
       auto rgb = amaze_demosaic(raw_path, true);
       return amaze_hybrid_wavelet_from_rgb(rgb, buf, params, gain_map_out);
   }
   ```

3. Expand `FusionMode` enum in `src/cli_options.h`. **Keep existing enum values
   with their existing semantics** (they remain the LibRaw path). Add NEW values
   for native AMaZE:
   ```cpp
   enum class FusionMode {
       direct, adaptive, frequency, residual, direct_notch, native,
       // LibRaw AMaZE (existing behavior, unchanged)
       amaze, amaze_hybrid, amaze_hybrid_wavelet,
       // Native clean-room AMaZE (buffer-based, sees colour filter)
       amaze_native, amaze_native_hybrid, amaze_native_hybrid_wavelet
   };
   ```
   Default changes to `amaze_native_hybrid_wavelet` once the native
   implementation is validated. During development, keep
   `amaze_hybrid_wavelet` (LibRaw) as default.

4. Update `src/cli_parser.cpp`: add `amaze-native`, `amaze-native-hybrid`,
   `amaze-native-hybrid-wavelet` strings. Existing `amaze`, `amaze-hybrid`,
   `amaze-hybrid-wavelet` strings remain unchanged.

5. Update `src/pipeline_runner.cpp`:

   **Colour filter logic (~line 293).** The `is_hybrid` check must distinguish
   LibRaw hybrid modes (which skip the Bayer-domain filter and use a gain map)
   from native hybrid modes (which apply the filter in the Bayer domain):
   ```cpp
   bool is_libraw_hybrid =
       (opts.fusion == Options::FusionMode::amaze_hybrid ||
        opts.fusion == Options::FusionMode::amaze_hybrid_wavelet);
   if (!is_libraw_hybrid)
       raw_mono::apply_colour_filter(buf, filter_weights);
   ```

   **Early-return amaze path (~line 117).** This path (which skips the full
   pipeline) remains for `FusionMode::amaze` only (LibRaw). The native
   `FusionMode::amaze_native` does NOT early-return — it falls through to the
   normal pipeline so stages 2-6 run before demosaicing.

   **Fusion dispatch (~line 392).** Add new cases for native modes:
   ```cpp
   else if (opts.fusion == Options::FusionMode::amaze_native_hybrid_wavelet) {
       auto rgb = raw_mono::amaze_demosaic_native(buf);
       mono = raw_mono::amaze_hybrid_wavelet_from_rgb(rgb, buf, hwp, nullptr);
       // No gain map needed — filter already applied in Bayer domain
   }
   else if (opts.fusion == Options::FusionMode::amaze_native_hybrid) {
       auto rgb = raw_mono::amaze_demosaic_native(buf);
       mono = raw_mono::amaze_hybrid_from_rgb(rgb, buf, hybrid_params, nullptr);
   }
   else if (opts.fusion == Options::FusionMode::amaze_native) {
       auto rgb = raw_mono::amaze_demosaic_native(buf);
       mono = raw_mono::amaze_desaturate_rgb(rgb);
   }
   ```

   **Noise profile whitelist (~line 317).** Add native modes:
   ```cpp
   || opts.fusion == Options::FusionMode::amaze_native_hybrid_wavelet
   || opts.fusion == Options::FusionMode::amaze_native_hybrid
   ```

   **Noise profile eff_gain (~line 333).** Native hybrid modes should use
   `wb_gain * filter_weight` (since filter is in Bayer domain), not WB-only.
   The `is_libraw_hybrid` flag (defined above) controls this.

   **BaselineExposure (~line 628).** Same: use `is_libraw_hybrid` instead of
   `is_hybrid` so native modes correctly include filter weights.

   **Gain map application (~line 545).** Only apply gain map when
   `is_libraw_hybrid` — native modes don't produce one.

6. Update `CMakeLists.txt`: add `src/amaze_demosaic.cpp` to source list.

### Step 3: Tests

**`test/test_amaze_demosaic.cpp`** — unit + integration tests:

**Unit tests (no external files):**

- `test_flat_field`: Uniform CFA (all pixels = 1000.0f). Verify output is
  uniform RGB with all channels equal (within epsilon). Tests that the
  algorithm doesn't introduce artefacts on constant input.

- `test_green_passthrough`: On a synthetic Bayer pattern where only green
  pixels are non-zero, verify green channel output matches input at green
  positions.

- `test_horizontal_edge`: Synthetic image with a sharp horizontal boundary
  (top half bright, bottom half dark). Verify output has a clean edge without
  zipper artefacts.

- `test_vertical_edge`: Same but vertical boundary.

- `test_diagonal_edge`: Diagonal boundary — this exercises the diagonal
  interpolation path.

- `test_output_dimensions`: Verify output has correct width, height, and
  rgb.size() == 3 * width * height.

- `test_output_range`: Verify all output values are in [0, clip_pt].

- `test_small_image`: Minimum viable image size (e.g. 32x32). Verify no
  crashes or out-of-bounds.

- `test_cfa_phase`: Create a synthetic image where R, G, B channels have
  distinctly different constant values (e.g. R=1000, G=2000, B=500). Run
  AMaZE with RGGB filters and again with GBRG filters. Verify that the
  output R/G/B channels match the expected values for each CFA layout. This
  catches the most common and insidious demosaicing bug: CFA phase
  misalignment, which produces colour channel swaps.

**Integration tests (require TEST_RAW_FILE):**

- `test_native_vs_libraw`: Run both `amaze_demosaic_native(buf)` and
  `amaze_demosaic(raw_path)` on the same file. Compare outputs:
  - Compute per-pixel absolute difference for each channel.
  - Verify mean difference < threshold (accounting for preprocessing path
    differences: float32 vs uint16 intermediate precision, different WB/black
    subtraction).
  - Verify max difference < larger threshold.
  - Report PSNR.

- `test_native_hybrid_wavelet`: Run the full native hybrid wavelet pipeline.
  Verify output is valid MonoImage with correct dimensions and reasonable
  value range.

- `test_colour_filter_applied`: Run native hybrid wavelet with a red filter.
  Verify the output differs from neutral (no filter) — this is the core
  benefit of native AMaZE.

## Verification Strategy

### Numerical comparison (primary)

Run both implementations on `test/samples/olympus_em10.ORF`:

```bash
# Native clean-room AMaZE
./build/raw-mono test/samples/olympus_em10.ORF --fusion amaze-native --jpeg \
    -o /tmp/native_amaze.jpg

# LibRaw AMaZE (existing, unchanged)
./build/raw-mono test/samples/olympus_em10.ORF --fusion amaze --jpeg \
    -o /tmp/libraw_amaze.jpg
```

**Expected**: Visually very similar. Not bit-identical because:
- Our pipeline applies its own WB/black subtraction before AMaZE; LibRaw
  applies its own.
- We operate in float32 throughout; LibRaw path has a float→uint16→float
  round-trip.
- Minor differences in border handling.

**Quantitative thresholds** (for the integration test):
- Mean absolute difference per channel: < 0.02 (on [0,1] scale)
- PSNR: > 40 dB
- No gross structural differences (checked visually on first run)

### Colour filter test (core benefit)

```bash
# Native hybrid wavelet with red filter (filter applied in Bayer domain)
./build/raw-mono test/samples/olympus_em10.ORF --fusion amaze-native-hybrid-wavelet \
    --filter red --jpeg -o /tmp/native_hw_red.jpg

# LibRaw hybrid wavelet with red filter (filter via gain map)
./build/raw-mono test/samples/olympus_em10.ORF --fusion amaze-hybrid-wavelet \
    --filter red --jpeg -o /tmp/libraw_hw_red.jpg
```

Both should show red filter effect (dark sky, bright foliage), but the native
version should be more physically correct since the filter is applied before
demosaicing.

### Edge case testing

- Very bright images (near clipping) — exercises HCLIP / clip_pt logic.
- Very dark images — exercises numerical robustness / epsilon guards.
- High-frequency textures — exercises Nyquist detection path.
- Strong colour casts — exercises color ratio fallback to Hamilton-Adams.

## Notes

- **Output precision:** Native AMaZE avoids one lossy round-trip. LibRaw's path
  goes float→uint16→float internally. The `AmazeRgbImage` adapter converts
  back to uint16 for API compatibility; a future optimization could keep the
  entire hybrid path in float32.

- **Performance target:** Comparable to the original AMaZE (~1-3s for 4640x3472
  with OpenMP on a modern CPU). The algorithm is inherently the same
  complexity; our implementation should be within 2x of the original.

- **Future work:** Once native AMaZE is validated, the LibRaw AMaZE path
  (`amaze`/`amaze-hybrid`/`amaze-hybrid-wavelet` modes) can be deprecated and
  eventually removed, eliminating the LibRaw demosaic dependency entirely. At
  that point, the `amaze_native*` enum values can be renamed back to `amaze*`.

- **Green equilibration:** AMaZE itself does NOT include green equilibration
  (correction for differences between the two green sub-arrays). RawTherapee
  calls `green_equilibrate()` as a separate preprocessing step before
  demosaicing. Our pipeline does not currently do this; if green imbalance is
  observed it would need to be added as a separate pipeline stage, not inside
  AMaZE.

---

## Appendix A: Thesis Gaps

Gaps between the thesis description and the real AMaZE implementation,
identified by reviewing the GPL source code. These are annotated as `[GAP-N]`
in the algorithm summary above. This appendix provides additional detail for
each gap to guide the clean-room implementation.

All gaps were identified from the publicly available algorithmic behavior (what
the code computes), not from code structure or expression. The implementation
must be written from the thesis formulas + these behavioral corrections, never
by translating the GPL source.

### GAP-1: Forced Hamilton-Adams fallback at 0.8 * clip_pt

After the per-direction color-ratio vs Hamilton-Adams selection (thesis 3.1.1),
if ANY of the following exceeds `0.8 * clip_pt`:
- The CFA value at the current pixel
- The vertical HA interpolation result
- The horizontal HA interpolation result

Then ALL four cardinal interpolations are forced to use Hamilton-Adams,
and the color differences are recalculated from the HA values. This prevents
unreliable color ratios near sensor saturation from corrupting the result.

### GAP-2: Sign convention for color differences

Color differences for ALL pixel positions are stored in the same arrays
(`cd_v`, `cd_h`), but with opposite sign convention:
- At R/B sites: `CD = G_interp - cfa` (positive when green is brighter)
- At G sites: `CD = cfa - G_interp` (positive when sampled green is brighter
  than the interpolated R/B neighbour's contribution)

This is controlled by a sign variable: `sgn = (FC&1) ? -1 : +1`.

All downstream math (bounding, variance, Nyquist detection, final green
population) depends on this convention. The bounding logic tests opposite
conditions at G vs R/B sites because of this sign flip.

### GAP-3: Two-path bounding logic

The bounding/clamping has entirely different code paths for G sites vs R/B
sites due to the sign convention (GAP-2):

**At R/B sites (sgn=+1):** CD represents G-cfa.
- If `CD < 0` (interpolated G is below sampled R/B):
  - If `3*|CD| > (G_interp + cfa)`: hard clamp via ULIM(G_interp, left, right)
  - Else: soft blend with `w = 1 + 3*CD / (eps + G_interp + cfa)`
- If reconstructed value > clip_pt: force ULIM clamp

**At G sites (sgn=-1):** CD represents cfa-G_interp.
- If `CD > 0` (reconstructed R/B exceeds sampled green):
  - If `3*CD > (reconstructed + cfa)`: hard clamp
  - Else: soft blend with `w = 1 - 3*CD / (eps + reconstructed + cfa)`
- If reconstructed value > clip_pt: force ULIM clamp

`ULIM(x,y,z)` = median-like clamp: `(y<z) ? clamp(x,y,z) : clamp(x,z,y)`.

### GAP-4: MIN operation in squared directional differences

`ID_V = min(SQR(HA_up - HA_down), SQR(CR_up - CR_down))`

Takes the method (HA or CR) that shows less directional disagreement. Used
later in the `w_diff` weight signal. The thesis shows only the squared
difference without the MIN.

### GAP-5: Nyquist area variance formula

The actual accumulation in the 13x13 Nyquist neighbourhood uses:
- `sumh += cfa - 0.5*(cfa_left + cfa_right)` — a half-difference to horizontal
  neighbours (NOT the color difference CD)
- `sumsqh += 0.5*(SQR(cfa-cfa_left) + SQR(cfa-cfa_right))`
- Variance = `max(0, areawt * sumsqh - sumh^2)`

This is a sample-variance estimator on the local CFA half-differences, not on
the color differences as the thesis suggests.

### GAP-6: Squared values computed after bounding

The per-pixel squared values `SQR(cd_v)`, `SQR(cd_h)`, `SQR(cd_v - cd_h)` that
feed into the Nyquist detection and H/V weight computation must be computed in a
separate pass AFTER the bounding in GAP-3. Computing them before bounding would
use unbounded values.

### GAP-7: H/V weight tie-breaking

The final H/V weight selection uses TWO conditions, not one:
```
if (0.5-w_var)*(0.5-w_diff) > 0       // both agree on direction
   AND |0.5-w_diff| < |0.5-w_var|     // w_diff is the weaker signal
then W^HV = w_var
else W^HV = w_diff
```
The second condition means w_var is only preferred when it provides MORE
directional discrimination than w_diff. If w_var is the weaker signal, w_diff
is used even when they agree.

### GAP-8: Diagonal bounding differs from Phase 1

The diagonal bounding (Phase 2) uses different thresholds than Phase 1:
- Tests `rbp < cfa` (interpolated < sampled), not `CD < 0`
- Hard clamp threshold: `2*rbp < cfa` (ratio < 0.5), not `3*|CD| > sum`
- Blend weight: `w = 2*(cfa - rbp) / (eps + rbp + cfa)`
- Plus the same `clip_pt` overflow clamp

### GAP-9: rbint stores (R + B_interp) / 2

After diagonal interpolation, `rbint = 0.5 * (cfa + B_weighted)` stores the
AVERAGE of sampled and interpolated opposite-color, not just the interpolated
value. This is used in Phase 2c as a denominator for color ratios:
`cr = 2 * G_neighbour / (rbint_here + rbint_there)`.

### GAP-11: Dgrb channel split before chroma interpolation

Before Phase 3 chroma interpolation, the unified color difference array is
split into two channels based on CFA position:
1. Iterate B-coset pixels (determined by CFA phase offsets `ey`, `ex`)
2. Move `Dgrb[indx][0]` → `Dgrb[indx][1]` at B sites
3. Zero `Dgrb[indx][0]` at B sites
After: `[0]` = G-R (nonzero at R sites only), `[1]` = G-B (nonzero at B sites
only). The subsequent interpolation fills the missing values at each site.

### GAP-12: Asymmetric chroma directional weight offsets

The four chroma diagonal weights (NW, NE, SW, SE) use different offset patterns
that are NOT simple reflections of each other. Each weight samples a different
triangle of diagonal neighbours. The exact offset pattern for each direction
must be derived from the Bayer geometry (which diagonal neighbours are
same-color at distance 1, 2, 3 in each direction).

### GAP-14: Diagonal variance values only at green sites

`V^P` and `V^N` (Eq 3.8) are computed ONLY at green pixel positions. The
buffers are zero elsewhere. The Gaussian kernel that later processes these
values (to compute diagonal combination weights at R/B sites) samples at
offsets that hit green sites — the quincunx-complement pattern naturally
selects the correct positions.
