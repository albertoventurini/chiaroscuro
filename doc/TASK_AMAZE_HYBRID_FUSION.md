# Task: AMaZE Hybrid Fusion (Artifact-Free Direct Bayer)

Use LibRaw's AMaZE demosaic as a clean reference to eliminate the checkerboard
(CB) artifact from our direct Bayer-to-mono pipeline, while preserving any
genuine fine detail our pipeline captures.


## Motivation

### The problem

A quantitative comparison (2026-02-12, see DEVLOG.md) between our pipeline
(adaptive/residual fusion) and AMaZE demosaic + Rec.709 desaturation revealed:

- In **genuine-texture regions** (high gradient in both images, low CB fraction),
  our pipeline is only ~9% sharper than AMaZE. The difference is visually
  imperceptible.
- In **smooth coloured regions**, our pipeline produces visible checkerboard
  artifacts that AMaZE completely avoids.
- The dramatic "5× HF advantage" reported by `compare_images.py` was almost
  entirely CB artifact masquerading as detail.

### Why AMaZE is hard to beat on luminance

The "2/3 of pixels are interpolated" framing overstates the loss for monochrome:

1. Rec.709 luminance is 71.5% green. Green is sampled at 50% of Bayer pixels
   (2 of 4 in RGGB), so the luminance channel is already densely sampled.
2. Natural images are highly spatially correlated. AMaZE's edge-directed
   interpolation reconstructs missing samples near-perfectly for all spatial
   frequencies below Nyquist.
3. Our extra Bayer samples carry spectral noise: an R pixel viewing a blue
   subject differs from an adjacent G pixel on the same subject. This mismatch
   IS the CB artifact. More samples, but noisier in the information-theoretic
   sense.

### The opportunity

Our pipeline DOES capture a small amount of genuine fine detail that AMaZE
cannot reconstruct (real sensor information at Nyquist frequency). The goal of
this task is to harvest that detail while using AMaZE as a clean reference to
eliminate the CB artifact entirely.


## Key Types and Utilities

Types used throughout (defined in existing headers):

- **`ProcessingBuffer`** (`include/raw_mono/pipeline.h`) — Bayer buffer after
  black subtraction, WB normalisation, and colour filter. Fields: `data`
  (float vector), `width`, `height`, `white_level`, CFA pattern info.
- **`MonoImage`** (`include/raw_mono/bayer_to_mono.h`) — single-channel output:
  `data` (float vector), `width`, `height`, `white_level`.
- **`amaze_desaturate(raw_path)`** (`include/raw_mono/amaze_desat.h`) — runs
  LibRaw AMaZE demosaic + Rec.709 desaturation on a raw file. Returns a
  `MonoImage` with `white_level = 65535.0f`. Note: the AMaZE image uses
  LibRaw's own black subtraction, WB, and scaling — it is NOT pixel-aligned
  with our `ProcessingBuffer` by default (see Alignment below).

Shared wavelet utilities (internal header `src/wavelet_utils.h`):

- **`detail::atrous_blur(src, dst, tmp, W, H, spacing)`** — separable à trous
  blur with B3-spline kernel at given spacing.
- **`detail::compute_alpha_map(buf, alpha, lo, hi, eps, noise_aware)`** —
  per-pixel colour-strength map from 2×2 Bayer cells. 0 = neutral, 1 = coloured.
- **`detail::notch_filter_3tap(src, dst, tmp, W, H, spacing)`** — separable
  [1/4, 1/2, 1/4] filter that zeros out the alternating-pixel CFA grid pattern.

Existing fusion functions that produce `MonoImage` from `ProcessingBuffer`:

- `bayer_to_mono(buf, strength=0)` — direct readout (strength=0 means no
  cross-channel blending; each pixel is exactly the sensor value).
- `bayer_to_mono_adaptive(buf, params)` — adaptive fusion.
- `bayer_to_mono_residual(buf, params)` — residual wavelet fusion.
- `bayer_to_mono_direct_notch(buf, params)` — direct-source notch fusion.


## Alignment Between Our Pipeline and AMaZE

**Critical issue:** our pipeline and AMaZE produce images that may differ in:

1. **Dimensions**: AMaZE with LibRaw's default `user_flip` applies EXIF
   rotation. Our pipeline preserves raw sensor orientation. The current
   `amaze_desaturate()` does NOT set `user_flip = 0`, so dimensions may be
   transposed.
2. **Pixel scaling**: Our pipeline's white_level depends on WB gains and filter
   weights. AMaZE with `no_auto_scale = 0` scales to the full 16-bit range.
3. **Value range**: Our pixels are in `[0, buf.white_level]` (typically
   3000–8000 for the test sample). AMaZE pixels are in `[0, 65535]`.

**Before any pixel-wise operations, the implementation must:**

- Set `user_flip = 0` in the AMaZE LibRaw config so both images have the same
  orientation and dimensions.
- Normalise both images to `[0, 1]` range (divide by respective white_levels)
  before computing differences.

The cleanest approach: modify `amaze_desaturate()` to accept an option for
`user_flip = 0`, or create a new variant function for hybrid use. The existing
CLI `--fusion amaze` mode (standalone comparison) can keep the current behaviour.


## Approach: Difference-Domain CB Filtering

Of the three approaches considered, this is the simplest and most robust.

### Algorithm

```
Input:  raw_path, ProcessingBuffer buf (after stages 3-6)
Output: MonoImage (artifact-free, with genuine detail preserved)

1. Compute our mono image:
     ours = bayer_to_mono(buf, strength=0)     // direct readout, no blending
   Normalise: ours_norm = ours.data / ours.white_level

2. Compute AMaZE reference:
     amaze = amaze_desaturate(raw_path)        // with user_flip=0
   Normalise: amaze_norm = amaze.data / amaze.white_level

3. Compute difference:
     diff = ours_norm - amaze_norm
   This difference contains:
     (a) CB artifact (alternating +/- pattern at pixel scale)
     (b) Genuine detail our pipeline captured that AMaZE missed

4. Separate CB from genuine detail in the difference:
     cb_component = checkerboard_extract(diff)
     genuine_detail = diff - cb_component

   Where checkerboard_extract isolates the alternating-pixel component.
   Methods (in order of preference):
     (a) Notch filter: notch_filter_3tap applied to diff. The notch filter
         passes only the alternating-pixel component; subtracting it from
         diff leaves genuine detail.
         genuine_detail = diff - notch_filter_3tap(diff)
         Wait — this is backwards. The notch filter REMOVES the alternating
         component. So: notch_filter_3tap(diff) gives the LOW-frequency part
         of diff (genuine detail), and diff - notch_filter_3tap(diff) gives
         the CB component. So:
         genuine_detail = notch_filter_3tap(diff)
         Actually, let's be precise about the filter's transfer function.
         The [1/4, 1/2, 1/4] filter has H(π) = 0 (zeros Nyquist) and
         H(0) = 1 (passes DC). So it's a LOW-pass that removes the
         alternating component. Applied to the difference:
           smoothed_diff = notch_filter_3tap(diff)   // CB removed
           cb_component  = diff - smoothed_diff       // CB isolated
         So: genuine_detail = smoothed_diff.

     (b) Fourier-domain: zero out the (π,π) corner of the 2D FFT of diff,
         inverse transform. More precise but slower and harder to localise.

     (c) Checkerboard mask: multiply diff by a (+1,-1,+1,-1...) mask,
         low-pass filter the result, multiply by mask again. This isolates
         the CB-correlated component. Conceptually clean but equivalent to
         the notch filter approach.

5. Reconstruct:
     result = amaze_norm + genuine_detail
   Scale back: result * ours.white_level → output MonoImage

6. Clamp to [0, white_level].
```

### Why this works

- The CB artifact has a known spatial signature: it alternates sign at every
  pixel, matching the Bayer CFA pattern. In frequency domain, this is energy
  concentrated near (π, π) — the Nyquist corner.
- Genuine detail that our pipeline captures beyond AMaZE will have spatial
  structure that follows image edges — it will NOT have the regular alternating
  pattern.
- The notch filter cleanly separates these because their frequency signatures
  are distinct.

### Expected outcome

- CB artifact: **zero** (mathematically eliminated, not just suppressed).
- Genuine detail: preserved wherever it existed in the difference.
- Flat regions: identical to AMaZE (difference ≈ 0, nothing to add).
- Textured regions: AMaZE + a small genuine-detail boost from our pipeline.


## Alternative Approaches (Considered, Not Recommended as Primary)

### Wavelet-domain hybrid

Decompose both images into wavelet scales. Use AMaZE coefficients at scale 1 in
coloured regions, our coefficients elsewhere. This works but is more complex than
difference-domain filtering and harder to tune (needs colour-strength map, blend
parameters). Could be explored as a refinement if the primary approach falls short.

### AMaZE-guided adaptive blending

Use AMaZE as a spatially-adaptive blend target: where ours and AMaZE agree, keep
ours; where they disagree in a CB pattern, use AMaZE. Requires a good local
"artifact vs genuine difference" classifier, which is essentially what the
difference-domain approach achieves more directly.


## Implementation Plan

### New file: `src/amaze_hybrid.cpp` + `include/raw_mono/amaze_hybrid.h`

```cpp
namespace raw_mono {

struct AmazeHybridParams {
    // Spacing for the notch filter applied to the difference.
    // 1 = pixel-level (targets the Bayer-frequency CB pattern).
    int notch_spacing = 1;
};

// Hybrid fusion: AMaZE base + genuine detail from direct Bayer readout.
// Requires raw_path for AMaZE demosaic and buf for our direct readout.
MonoImage amaze_hybrid(const char* raw_path,
                       const ProcessingBuffer& buf,
                       const AmazeHybridParams& params = {});

} // namespace raw_mono
```

### Modify: `src/amaze_desat.cpp`

Add `user_flip = 0` option for hybrid use. Either:
- Add a `bool preserve_orientation = false` parameter, or
- Create a separate internal function used by both `amaze_desaturate()` and
  `amaze_hybrid()`.

### Modify: `src/main.cpp`

1. Add `amaze_hybrid` to `FusionMode` enum.
2. Add `"amaze-hybrid"` to `--fusion` argument parser.
3. Pipeline branch: run stages 3–6 as normal (we need the `ProcessingBuffer`),
   then call `amaze_hybrid(raw_path, buf, params)` instead of the normal
   Stage 7 fusion.
4. `baseline_exp`: use the same auto-baseline computation as the normal path
   (WB/filter gain compensation), since our white_level tracking applies.

### Modify: `CMakeLists.txt`

Add `src/amaze_hybrid.cpp` to sources.

### Verification

1. Build: `cmake -B build && cmake --build build`
2. Run all three side-by-side:
   ```
   ./build/raw-mono input.ORF -o /tmp/out_adaptive.jpg --jpeg --fusion adaptive
   ./build/raw-mono input.ORF -o /tmp/out_amaze.jpg --jpeg --fusion amaze
   ./build/raw-mono input.ORF -o /tmp/out_hybrid.jpg --jpeg --fusion amaze-hybrid
   ```
3. `compare_images.py` metrics: hybrid should show:
   - CB fraction ≈ 0 (same as AMaZE)
   - Sharpness ≥ AMaZE (slightly better from genuine detail injection)
   - HF energy between AMaZE and our pipeline (artifact-free HF only)
4. Visual inspection of the smooth-surface crops from the AMaZE comparison
   session (the sign at x≈1664): hybrid should look clean like AMaZE.
5. Existing tests: `ctest --test-dir build` should still pass.


## Open Questions

- **Is the ~9% genuine detail advantage worth 2× processing time?** The AMaZE
  demosaic is expensive. If the genuine detail is imperceptible, the hybrid
  might not justify the cost. But this task is about proving the concept —
  optimisation can come later.
- **Does the notch filter on the difference catch all CB energy?** The CB
  pattern is exactly at Nyquist on a regular grid, so the separable notch
  should catch it cleanly. But edge effects or irregular CFA patterns (unlikely
  for standard Bayer) could leave residuals. Verify empirically.
- **Should we use direct readout or adaptive as "ours"?** Direct readout
  (`strength=0`) has the purest sensor data and the most CB artifact — ideal
  for this approach since we're removing the CB entirely. Adaptive has less CB
  but also less genuine fine detail (the blending already smoothed it). Direct
  readout is the better choice for maximising the genuine detail recovered.
