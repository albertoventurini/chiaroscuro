# Adaptive Tone Controls: CLAHE and Related Techniques

Research document for implementing three adaptive tonal controls inspired by
Nik Silver Efex Pro: **Soft Contrast**, **Amplify Whites**, and **Amplify
Blacks**. These are spatially-adaptive tonal operations (not frequency/detail
operations like Clarity).

---

## 1. CLAHE Fundamentals

### 1.1 What CLAHE Is

CLAHE (Contrast Limited Adaptive Histogram Equalization) is an extension of
AHE (Adaptive Histogram Equalization). While global histogram equalization
applies a single transfer function to the entire image, CLAHE divides the
image into tiles and computes a local transfer function for each tile. The
"contrast limited" part clips the local histogram before computing the CDF,
preventing noise amplification in homogeneous regions.

**Key insight for our controls:** CLAHE's per-tile transfer function produces
spatially-varying tonal adjustments. Each region of the image is treated
according to its own local tonal distribution. This is exactly the "adaptive,
per-region" behavior described for Amplify Whites/Blacks.

### 1.2 Algorithm Step by Step

#### Step 1: Tile Division

Divide the image into an M x N grid of equally-sized rectangular tiles
(contextual regions). Common default: 8x8 = 64 tiles. Tile dimensions:

    tile_w = image_w / M
    tile_h = image_h / N

If dimensions don't divide evenly, pad the image (e.g., BORDER_REFLECT) or
attach remainders to edge tiles.

#### Step 2: Histogram Computation Per Tile

For each tile, compute a histogram of pixel intensities. For float images,
quantize into B bins (e.g., 256 or 1024):

    bin_index = clamp(int(pixel_value * B), 0, B-1)

for pixel values in [0, 1].

#### Step 3: Histogram Clipping (Contrast Limiting)

For each tile's histogram, clip bins that exceed the clip limit. The clip
limit is typically expressed as a normalized value that gets scaled to actual
pixel counts:

    actual_clip = clip_limit * (tile_pixels / num_bins)

where tile_pixels = tile_w * tile_h.

The clipping/redistribution algorithm:

    1. For each bin, if count > actual_clip:
           excess += (count - actual_clip)
           count = actual_clip
    2. redist_per_bin = excess / num_bins
    3. Add redist_per_bin to every bin
    4. (Optional) Repeat redistribution if bins overflow again

The redistribution preserves the total pixel count in the histogram. Some
implementations iterate the redistribution until overflow is negligible;
others do a single pass. The effective clip limit ends up slightly higher
than the prescribed limit due to redistribution.

**Effect of clip limit:**
- clip_limit = 1.0: identity (no enhancement)
- clip_limit = 2-4: typical photographic values, moderate contrast boost
- clip_limit -> infinity: full AHE (no clipping), maximum local contrast
  but also maximum noise amplification

#### Step 4: CDF / LUT Construction

Convert the clipped histogram to a cumulative distribution function (CDF),
then scale it to produce a lookup table (LUT):

    cdf[0] = histogram[0]
    for i in 1..num_bins:
        cdf[i] = cdf[i-1] + histogram[i]

    lut[i] = cdf[i] * (num_bins - 1) / tile_pixels

This LUT is the transfer function for this tile: input intensity -> output
intensity. The CDF maps uniform input distributions to uniform output
distributions.

#### Step 5: Bilinear Interpolation Between Tiles

This is the key step that eliminates block artifacts. Each pixel's output
is computed by interpolating between the LUTs of adjacent tiles, weighted
by the pixel's distance from each tile center.

**Pixel classification:**

- **Interior pixels** (majority): Surrounded by 4 tile centers. Use full
  bilinear interpolation between 4 LUTs.
- **Border pixels** (image edges): Between 2 tile centers. Use linear
  interpolation between 2 LUTs.
- **Corner pixels** (image corners): Nearest to 1 tile center. Use that
  tile's LUT directly.

**Interpolation math for interior pixel at (x, y):**

    // Find the 4 surrounding tile centers
    tx = (x / tile_w) - 0.5     // fractional tile position
    ty = (y / tile_h) - 0.5

    tx1 = floor(tx),  tx2 = tx1 + 1   // left/right tile indices
    ty1 = floor(ty),  ty2 = ty1 + 1   // top/bottom tile indices

    // Interpolation weights
    wx = tx - tx1       // horizontal weight (0..1)
    wy = ty - ty1       // vertical weight (0..1)

    // Look up pixel value in all 4 LUTs
    v = pixel_value (quantized to bin index)
    TL = lut[ty1][tx1][v]   // top-left tile
    TR = lut[ty1][tx2][v]   // top-right tile
    BL = lut[ty2][tx1][v]   // bottom-left tile
    BR = lut[ty2][tx2][v]   // bottom-right tile

    // Bilinear interpolation
    output = (TL * (1-wx) + TR * wx) * (1-wy)
           + (BL * (1-wx) + BR * wx) * wy

This produces seamlessly smooth transitions between tiles with no visible
boundaries.

### 1.3 Parameters and Their Visual Impact

| Parameter  | Typical Range  | Effect                                           |
|------------|---------------|--------------------------------------------------|
| Tile grid  | 4x4 to 16x16 | Small tiles -> fine local adaptation, can look    |
|            |               | artificial. Large tiles -> broader regions,       |
|            |               | more natural but less locally adaptive.           |
| Clip limit | 1.0 to 10.0  | Low -> gentle contrast. High -> aggressive local  |
|            |               | contrast, risk of noise amplification.            |
| Num bins   | 128 to 1024  | More bins -> finer tonal discrimination.          |
|            |               | 256 sufficient for 8-bit; 512-1024 for float.    |

**Tile size visual effects:**
- 4x4 tiles on a 4000px image: ~1000px per tile. Very broad regions, almost
  global. Good for gentle effects.
- 8x8 tiles: ~500px per tile. Good general-purpose default.
- 16x16 tiles: ~250px per tile. Fine local adaptation, can look "HDR-like"
  if pushed hard.

### 1.4 Distribution Functions (MATLAB adapthisteq)

MATLAB's CLAHE implementation supports different target distributions for the
equalized histogram:

- **Uniform** (default): Maximizes contrast across the full range. Most
  aggressive equalization.
- **Rayleigh**: Enhances lower intensities more than brighter ones.
  Preserves a more natural appearance. Controlled by Alpha parameter.
- **Exponential**: Similar bias toward low intensities, different shape.
  Also controlled by Alpha.

**Relevance:** The Rayleigh/Exponential distributions preferentially boost
shadows over highlights. This is a partial mechanism for asymmetric behavior,
but it's a property of the target distribution shape, not a per-pixel
directional constraint.


---

## 2. Related Adaptive Tone Mapping Techniques

### 2.1 Base-Detail Decomposition (Durand & Dorsey 2002)

Decompose the image into two layers using an edge-preserving filter:

    log_base = EdgePreservingFilter(log(luminance))
    log_detail = log(luminance) - log_base

    // Compress base layer, preserve detail
    log_output = log_base * compression_factor + offset + log_detail
    output = exp(log_output)

The edge-preserving filter can be:
- **Bilateral filter**: Gaussian in both spatial and intensity domains.
  Preserves edges by reducing weight for pixels with large intensity
  differences.
- **Guided filter** (He et al. 2013): Linear combination model, O(N)
  complexity, no gradient reversals, but can produce halos.
- **WLS (Weighted Least Squares)**: Better for progressive coarsening and
  multi-scale extraction (Farbman et al. 2008).

**For shadow/highlight control:** Apply different compression/expansion
factors to different tonal ranges of the base layer:
- Shadows: expand (multiply base by factor > 1 for dark regions)
- Highlights: compress or expand differently
- Midtones: leave alone

### 2.2 Reinhard Photographic Tone Reproduction (2002)

Inspired by Ansel Adams' Zone System and darkroom dodging/burning:

    // Global operator
    L_scaled = (key / L_avg) * L_world
    L_display = L_scaled / (1 + L_scaled)

    // Local operator: find largest homogeneous region around each pixel
    // using multiscale Gaussian filtering, then apply dodge/burn

The local operator uses differences of Gaussians at multiple scales to
identify the appropriate local neighborhood for each pixel, then adjusts
that pixel's tone based on the local average. This is conceptually similar
to CLAHE's per-region adaptation but uses smooth spatial weighting instead
of tile boundaries.

### 2.3 Local Laplacian Filters (Paris et al. 2011)

Process a Laplacian pyramid with spatially-varying remapping functions:

    For each pixel reference value g (from Gaussian pyramid):
        Define a remapping function r(i, g):
            - If |i - g| < sigma_r:  it's a detail (small variation)
            - If |i - g| >= sigma_r: it's an edge (large variation)

Parameters:
- **sigma_r**: Threshold distinguishing details from edges
- **alpha**: Controls detail treatment
  - alpha < 1: amplify details (local contrast boost)
  - alpha > 1: attenuate details (smoothing)
- **beta**: Controls edge treatment (tone mapping)
  - beta < 1: compress edges (reduce global contrast)
  - beta > 1: expand edges (increase global contrast)

**darktable's implementation** exposes this as:
- Detail/Clarity: alpha parameter
- Highlight contrast: beta for bright regions
- Shadow contrast: beta for dark regions
- Midtone range: sigma_r threshold

The Local Laplacian approach is powerful but primarily operates on
frequency/scale decomposition. It's excellent for clarity/detail but
is fundamentally different from the per-region tonal adaptation we need
for Amplify Whites/Blacks.

### 2.4 Darktable Tone Equalizer

Uses a guided filter to create a smooth luminance mask that divides the
image into exposure zones (-8 to 0 EV). Each zone can be independently
brightened or darkened. The guided filter preserves edges between zones
while smoothing within zones.

**Key design points:**
- Mask = guided_filter(luminance)
- The mask is quantized into 9 exposure zones
- Each zone has an independent exposure adjustment slider
- Smooth transitions between zones via the guided filter

This is highly relevant to our controls. The tone equalizer demonstrates
that a smooth edge-aware mask can drive per-region tonal adjustments
without artifacts.

### 2.5 Photoshop Shadows/Highlights

Uses a Gaussian-blurred luminance as local mean reference. For each pixel:

    local_mean = GaussianBlur(luminance, radius)

    // Shadow correction:
    if pixel < shadow_tonal_width:
        shadow_mask = smoothstep(0, shadow_tonal_width, pixel)
        shadow_boost = gamma_correction(pixel, shadow_gamma)
        output = lerp(pixel, shadow_boost, shadow_mask * amount)

    // Highlight correction (similar, inverted):
    if pixel > (1 - highlight_tonal_width):
        ...

Parameters: Amount (strength), Tonal Width (what counts as shadow/highlight),
Radius (blur radius for local mean). The local mean determines "what's a
shadow in this region" vs "what's a highlight in this region."


---

## 3. Mapping to the Three Controls

### 3.1 Soft Contrast

**What it does (from Silver Efex behavior analysis):**
- Positive values: create a "dense, sooty" shadow appearance with a soft
  dark glow spreading into surroundings. Highlights become slightly more
  luminous. Overall contrast increases but with diffuse, gradual transitions.
- Negative values: lighten shadows, darken highlights. Produces a "tone
  compression / HDR" effect. Less effect on extreme blacks and whites.
- Different from regular contrast: regular contrast pivots around midpoint
  and stretches/compresses uniformly. Soft Contrast produces locality-aware
  transitions.

**Two candidate approaches — implement both and compare visually.**

#### Approach A: Global Soft S-Curve (no spatial component)

The DxO documentation describes Soft Contrast as providing "less harsh,
more diffuse transitions" but does NOT use the "adaptive, each area
treated differently" language reserved for Amplify Whites/Blacks. This
suggests it may be a purely global tonal curve with a gentle shape.

**Basic formulation (cubic):**

    output = x + strength * x * (1 - x) * (2*x - 1)

Properties:
- Preserves black (x=0) and white (x=1) exactly — correction term is
  zero at endpoints.
- S-shaped: darkens below midpoint, brightens above.
- Soft shoulders: the x*(1-x) factor naturally fades the effect near
  the extremes. Deep shadows and bright highlights are barely touched.
- Midtone-concentrated: peak darkening around x≈0.21, peak brightening
  around x≈0.79.
- Bidirectional: negative strength inverts the curve (tone compression).

**Softer formulation (quintic):**

    output = x + strength * k * x² * (1-x)² * (2*x - 1)

where k ≈ 16 compensates for the smaller amplitude. The x²*(1-x)² factor
pushes the effect further from the extremes — the curve barely touches the
first and last ~15% of the tonal range, producing even more "diffuse"
transitions between tonal zones.

**Pros:** Trivially cheap (one multiply chain per pixel), no spatial
processing, no artifacts, easy to understand and tune.
**Cons:** Purely global — every pixel at the same luminance gets the same
treatment regardless of its surroundings.

**Parameters:**
- Slider range: -100 to +100
- Map strength to curve amplitude (e.g., strength/100 * max_amplitude)
- Tune max_amplitude and choose cubic vs quintic by visual comparison

#### Approach B: CLAHE blended with original (spatially adaptive)

    clahe_output = CLAHE(input, clip_limit, tile_grid)

    // Positive strength: blend toward CLAHE (local contrast boost)
    // Negative strength: blend toward inverse (local contrast reduction)
    if strength >= 0:
        output = lerp(input, clahe_output, strength)
    else:
        // Invert CLAHE: where CLAHE brightens, we darken and vice versa
        inverse_clahe = 2 * input - clahe_output  // mirror around original
        output = lerp(input, inverse_clahe, -strength)

The tiled approach with bilinear interpolation naturally produces spatially
"diffuse transitions" between regions. The clip limit controls how
aggressive the contrast boost is.

**Pros:** Spatially adaptive — each region treated according to its own
tonal distribution. The "diffuse" quality could refer to the spatial
smoothness of CLAHE's tile interpolation.
**Cons:** More complex, shares CLAHE infrastructure with Amplify controls
(good for code reuse, but couples the implementations).

**Parameters:**
- Slider range: -100 to +100
- Map to clip_limit: |strength| * max_clip / 100 (e.g., max_clip = 4.0)
- Use moderate tile grid: 6x6 or 8x8 for broad, diffuse effect
- Blend with original using |strength|/100 as mix factor

#### Evaluation plan

Implement both approaches, expose a toggle (or two separate sliders during
development), and compare visually on a range of images. Key questions:
1. Does the S-curve version look "soft" enough, or does it feel like just
   a mild standard contrast?
2. Does the CLAHE version add spatial character that's clearly better, or
   is it indistinguishable from the curve at typical settings?
3. Does one match the Silver Efex Soft Contrast behavior more closely?

### 3.2 Amplify Whites

**What it does (from Silver Efex behavior analysis):**
- Adaptive per-region highlight brightening
- "The highlights in each area become brighter, each area treated
  differently based on its characteristics"
- Different from global highlight brightening: it finds the local
  highlights in each region and pushes them toward white
- Unidirectional: only brightens, never darkens

**Proposed implementation: Asymmetric CLAHE (brighten-only)**

Run CLAHE normally, then constrain the output to only brighten:

    clahe_output = CLAHE(input, clip_limit, tile_grid)
    output = max(input, lerp(input, clahe_output, strength))

The `max()` operation ensures pixels can only get brighter. Where CLAHE
would darken a pixel (because it was locally bright relative to its tile's
histogram), the original value is preserved.

**Better approach: Weighted asymmetric blending based on local position**

Instead of hard max(), weight the blend by how far above the local mean
each pixel sits:

    clahe_output = CLAHE(input, clip_limit, tile_grid)
    local_mean = GaussianBlur(input, large_radius)  // or tile means

    // Highlight weight: pixels above local mean blend more
    delta = clahe_output - input
    highlight_mask = smoothstep(local_mean - margin, local_mean + margin, input)

    // Only apply brightening component
    positive_delta = max(0, delta)
    output = input + positive_delta * highlight_mask * strength

This approach:
1. Uses CLAHE to determine spatially-adaptive target values
2. Only applies the brightening component (positive delta)
3. Weights the effect toward local highlights (pixels above local mean)
4. Smooth transitions via the highlight mask

**Alternative: Modified CDF construction.** During the CLAHE LUT
construction, instead of mapping to a full uniform CDF, only stretch the
upper portion of the histogram. Bins above the tile's median get mapped to
a wider range; bins below the median stay approximately identity-mapped.

    // Per-tile modified LUT construction
    median_bin = find_median(histogram)
    for bin in 0..median_bin:
        lut[bin] = bin  // identity (no change for darks)
    for bin in median_bin..num_bins:
        lut[bin] = remap(bin, median_bin, num_bins, median_bin, num_bins * stretch)

**Parameters:**
- Slider range: 0 to +100
- Map to both clip_limit and strength multiplier
- Larger tile grid (4x4 or 6x6) for object-level adaptation
- The "characteristics of each area" = each tile's histogram statistics

### 3.3 Amplify Blacks

**What it does:**
- Mirror of Amplify Whites
- Adaptive per-region shadow deepening
- Finds the local shadows in each region and pushes them toward black
- Unidirectional: only darkens, never brightens

**Proposed implementation: Asymmetric CLAHE (darken-only)**

    clahe_output = CLAHE(input, clip_limit, tile_grid)
    output = min(input, lerp(input, clahe_output, strength))

Or with weighted blending:

    delta = clahe_output - input
    shadow_mask = 1.0 - smoothstep(local_mean - margin, local_mean + margin, input)

    // Only apply darkening component
    negative_delta = min(0, delta)
    output = input + negative_delta * shadow_mask * strength

**Alternative: Modified CDF for shadows only.** During LUT construction,
only stretch the lower portion of the histogram. Bins below the tile's
median get mapped wider (pushing shadows darker); bins above stay
identity-mapped.

**Parameters:**
- Slider range: 0 to +100
- Same tile grid as Amplify Whites for consistency
- Mirror of the Amplify Whites algorithm


---

## 4. Recommended Implementation Strategy

### 4.1 Core CLAHE Engine

Build a reusable CLAHE engine that can be parameterized for all three
controls. The engine should:

1. Accept float [0,1] monochrome images
2. Support configurable tile grid (M x N)
3. Support configurable number of histogram bins
4. Support configurable clip limit
5. Return the CLAHE-processed result
6. Expose per-tile statistics (local means, medians) as side output

**For float images:** Quantize to B bins for histogram computation but
interpolate the LUT output linearly between bins for smooth output:

    bin = pixel_value * (B - 1)
    bin_lo = floor(bin)
    bin_hi = bin_lo + 1
    frac = bin - bin_lo
    output = lut[bin_lo] * (1 - frac) + lut[bin_hi] * frac

This avoids posterization that would occur with direct bin quantization.

### 4.2 Three Controls Built on CLAHE Engine

**Soft Contrast (bidirectional, gentle):**
```
params: clip_limit = moderate (2-4), tile_grid = 8x8
result = clahe_engine(input, params)
if strength > 0:
    output = lerp(input, result, strength * 0.5)  // attenuated
else:
    anti_result = 2*input - result
    output = lerp(input, anti_result, |strength| * 0.5)
```

**Amplify Whites (unidirectional brighten):**
```
params: clip_limit = higher (3-6), tile_grid = 6x6
result = clahe_engine(input, params)
delta = result - input
positive_delta = max(0, delta)
output = input + positive_delta * strength
```

**Amplify Blacks (unidirectional darken):**
```
params: clip_limit = higher (3-6), tile_grid = 6x6
result = clahe_engine(input, params)
delta = result - input
negative_delta = min(0, delta)
output = input + negative_delta * strength  // negative_delta is negative
```

### 4.3 Tile Grid Choices

For a typical 4000-6000px image:

| Grid  | Tile size (5000px) | Character                           |
|-------|--------------------|-------------------------------------|
| 4x4   | ~1250px            | Object-level. Broad, natural.       |
| 6x6   | ~833px             | Good for Amplify controls.          |
| 8x8   | ~625px             | Standard. Good for Soft Contrast.   |
| 12x12 | ~417px             | Fine-grained. Can look HDR-ish.     |
| 16x16 | ~312px             | Very local. Risk of artifacts.      |

**Recommendation:** 8x8 default for Soft Contrast, 6x6 for Amplify
controls. Possibly expose tile size as an advanced parameter.

### 4.4 Implementation for Float Images

Since our pipeline uses 32-bit float [0,1]:

1. **Quantization strategy:** Use 1024 bins for float precision.
   bin_index = clamp(int(value * 1024), 0, 1023).

2. **LUT interpolation:** For output, linearly interpolate between
   adjacent bin values (see 4.1) to avoid banding.

3. **Clip limit scaling:** Express clip limit as a factor relative to
   the "uniform" histogram level:

       uniform_level = tile_pixels / num_bins
       actual_clip = clip_limit * uniform_level

   clip_limit = 1.0 means each bin can hold at most the uniform level
   (effectively no equalization). clip_limit = 4.0 means each bin can
   hold 4x the uniform level.

### 4.5 OpenMP Parallelization Strategy

CLAHE parallelizes naturally at two levels:

**Level 1: Tile histogram + LUT computation (embarrassingly parallel)**
```cpp
#pragma omp parallel for collapse(2) schedule(static)
for (int ty = 0; ty < grid_h; ++ty) {
    for (int tx = 0; tx < grid_w; ++tx) {
        compute_histogram(image, tx, ty, tile_w, tile_h, &histograms[ty][tx]);
        clip_histogram(&histograms[ty][tx], clip_limit);
        build_lut(&histograms[ty][tx], &luts[ty][tx]);
    }
}
```

**Level 2: Pixel interpolation (embarrassingly parallel)**
```cpp
#pragma omp parallel for schedule(static)
for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
        output[y * width + x] = interpolate_lut(
            luts, grid_w, grid_h, tile_w, tile_h, x, y,
            input[y * width + x]);
    }
}
```

Both levels are independent with no shared mutable state. The LUTs are
computed in phase 1 and only read in phase 2.

**Performance characteristics:**
- Phase 1: O(tile_pixels * num_tiles) — histogram scans
- Phase 2: O(image_pixels) — single pass with 4 LUT lookups + interp
- Memory: O(num_tiles * num_bins) for LUTs — e.g., 64 * 1024 * 4 bytes = 256 KB
- Very cache-friendly in phase 2 if rows are processed sequentially

### 4.6 Computational Cost

CLAHE is significantly cheaper than bilateral filtering or guided filtering:

| Technique              | Complexity          | Typical time (5000x3000) |
|------------------------|--------------------|-----------------------------|
| CLAHE (8x8, 1024 bins)| O(N) single pass   | ~5-15 ms                    |
| Bilateral filter       | O(N * r^2)         | ~100-500 ms                 |
| Guided filter          | O(N)               | ~20-50 ms                   |
| Local Laplacian        | O(N log N)         | ~50-200 ms                  |
| Global hist. equalize  | O(N)               | ~2-5 ms                     |

CLAHE is fast because:
1. Histogram computation is a single pass over each tile
2. LUT construction is O(num_bins) per tile
3. Pixel mapping is a single pass with constant-time interpolation
4. No iterative optimization, no large kernel convolutions

### 4.7 Avoiding Artifacts

**Block boundaries:** Fully solved by bilinear interpolation between tiles.
The interpolation weights change continuously across the image, so there
are no visible tile boundaries.

**Banding/posterization:** Use enough histogram bins (512-1024 for float)
and interpolate between bins during LUT lookup. This produces smooth
output even for subtle tonal variations.

**Noise amplification:** Controlled by the clip limit. Lower clip limits
produce less noise amplification. For photographic use, clip_limit 2-4
is sufficient.

**Over-enhancement:** Blend with original image using the strength
parameter. Even at strength=1.0, the clip limit provides a ceiling.


---

## 5. Academic References

### Primary CLAHE Papers

1. **Pizer, S.M., Amburn, E.P., Austin, J.D., et al.** (1987). "Adaptive
   histogram equalization and its variations." *Computer Vision, Graphics,
   and Image Processing*, 39(3):355-368.
   — The foundational paper. Introduces AHE, interpolated AHE (fast
   version), and clipped AHE (CLAHE). Originally developed for medical
   imaging.

2. **Zuiderveld, K.** (1994). "Contrast Limited Adaptive Histogram
   Equalization." In *Graphics Gems IV*, pp. 474-485. Academic Press.
   — The canonical implementation reference. Includes complete C source
   code. Defines the tile-based approach with bilinear interpolation and
   clip-redistribute algorithm used by all modern implementations.

### Tone Mapping and Edge-Preserving Decomposition

3. **Durand, F. and Dorsey, J.** (2002). "Fast Bilateral Filtering for
   the Display of High-Dynamic-Range Images." *ACM SIGGRAPH 2002*.
   — Base-detail decomposition using bilateral filter. Log-domain
   processing: compress base layer, preserve detail layer.

4. **Reinhard, E., Stark, M., Shirley, P., Ferwerda, J.** (2002).
   "Photographic Tone Reproduction for Digital Images." *ACM SIGGRAPH 2002*.
   — Zone-system inspired tone mapping. Local operator uses multi-scale
   Gaussians to find homogeneous regions for dodging/burning.

5. **Farbman, Z., Fattal, R., Lischinski, D., Szeliski, R.** (2008).
   "Edge-Preserving Decompositions for Multi-Scale Tone and Detail
   Manipulation." *ACM SIGGRAPH 2008*.
   — WLS-based decomposition, better than bilateral for multi-scale.

6. **Paris, S., Hasinoff, S.W., Kautz, J.** (2011). "Local Laplacian
   Filters: Edge-aware Image Processing with a Laplacian Pyramid."
   *ACM SIGGRAPH 2011*.
   — Remapping function applied per-pixel in Laplacian pyramid. Alpha
   controls detail, beta controls edge compression. O(N log N).

7. **Aubry, M., Paris, S., Hasinoff, S.W., Kautz, J., Durand, F.**
   (2014). "Fast Local Laplacian Filters: Theory and Applications."
   *ACM TOG 33(5)*.
   — 20x speedup of local Laplacian via sampling and interpolation.

8. **He, K., Sun, J., Tang, X.** (2013). "Guided Image Filtering."
   *IEEE TPAMI 35(6)*.
   — O(N) edge-preserving filter. Used by darktable's tone equalizer.

### CLAHE Variants

9. **SLAAHE** (Selective Apex Adaptive Histogram Equalization).
   — Adaptively estimates clip limit per sub-image, selectively applies
   CLAHE only to sub-images that need it.

10. Adaptive CLAHE with DWT weighting (Lidong et al. 2015).
    — Uses weighting function based on intensity: bright regions get
    less enhancement, dark regions get more. Implements asymmetric
    tonal bias through post-CLAHE weighting.

### Reference Implementations

11. **OpenCV CLAHE**: `modules/imgproc/src/clahe.cpp` in the OpenCV
    repository. Supports 8-bit and 16-bit. Parallel via `parallel_for_`.
    Default: clipLimit=40, tileGridSize=8x8. The 40 is pre-scaled;
    actual clip = 40 * tile_area / hist_size.

12. **Zuiderveld's original C**: `GraphicsGems/gemsiv/clahe.c` on GitHub.
    Supports 8-bit and 12-bit. Clean, well-commented reference code.
    Max 16x16 grid, min 2x2. Handles corner/border/interior
    interpolation regions explicitly.


---

## 6. Design Decision Summary

### Why CLAHE-based rather than alternatives

| Approach              | Pros                              | Cons for our use case             |
|-----------------------|-----------------------------------|-----------------------------------|
| CLAHE                 | Fast, naturally adaptive per-     | Less smooth than filter-based;    |
|                       | region, easy to make asymmetric,  | tile artifacts if grid too fine   |
|                       | low memory, parallelizes well     |                                   |
| Bilateral decomp.     | Smooth, well-understood           | Slow, halos, not naturally        |
|                       |                                   | histogram-based                   |
| Local Laplacian       | Excellent edge-aware, no halos    | Complex, frequency-domain         |
|                       |                                   | (overlaps with Clarity)           |
| Guided filter + zones | Smooth, darktable-proven          | Complex parameter mapping,        |
|                       |                                   | requires guided filter infra      |
| Global curve + blur   | Simple to implement               | Not truly adaptive per-region     |

**CLAHE wins because:**
1. The per-tile histogram is inherently a per-region characterization of
   "what's a highlight/shadow in this area" — exactly what Amplify
   Whites/Blacks needs.
2. The asymmetric variants (brighten-only, darken-only) are trivially
   derived from standard CLAHE output.
3. The bilinear interpolation naturally produces the "diffuse transitions"
   described for Soft Contrast.
4. Performance is excellent — easily fast enough for real-time preview.
5. Memory overhead is minimal.
6. Implementation is self-contained with no new dependencies.

### Why not pure CLAHE

Standard CLAHE targets a uniform distribution, which is too aggressive
for photographic use. Our implementation should:

1. Use a mild clip limit (2-4 typical) rather than high values
2. Blend with original image proportional to slider strength
3. Apply the asymmetric constraints (max/min) for directional controls
4. Use moderate tile grids (6x6 to 8x8) for natural-looking results
5. Use enough histogram bins (1024) and LUT interpolation for float
   precision

The result is a CLAHE-inspired adaptive tone engine, not raw CLAHE
applied directly.


---

## 7. Codebase Integration Guide

This section provides the concrete integration points an implementer needs.
All file paths are relative to the project root.

### 7.1 Data Types

**MonoImage** (`include/raw_mono/bayer_to_mono.h`, lines 13-18):
```cpp
struct MonoImage {
    std::vector<float> data;   // row-major [row * width + col], values in [0, 1]
    int width  = 0;
    int height = 0;
    float white_level = 0.0f;  // 1.0 for display-referred images
};
```

All adaptive tone controls operate on MonoImage **after tone curve, before
sRGB gamma** — i.e., on display-referred [0, 1] float data.

### 7.2 UserParams — Adding New Parameters

**File:** `src/display_processing.h` (lines 19-44)

Add new fields to `UserParams`. Follow the existing pattern (clarity as
template):

```cpp
struct UserParams {
    // ... existing fields ...
    float clarity         = 0.0f;
    bool  clarity_enabled = false;
    float clarity_radius  = 60.0f;

    // New adaptive tone controls:
    float soft_contrast       = 0.0f;   // -1.0 to +1.0
    bool  soft_contrast_clahe = false;  // false = S-curve, true = CLAHE approach
    float amplify_whites      = 0.0f;   // 0.0 to 1.0
    float amplify_blacks      = 0.0f;   // 0.0 to 1.0
    // ... rest of fields ...
};
```

`DisplayParams` wraps `UserParams` — no changes needed there.

### 7.3 Display Processing Pipeline — Where to Insert

**File:** `src/display_processing.cpp`, function `apply_display_chain()`
(lines 104-122)

Current order:
```
1. apply_exposure()
2. apply_tone_curve()       ← base curve + parametric + contrast
3. apply_structure()        ← mid-frequency micro-contrast
4. apply_clarity()          ← large-radius local contrast
5. apply_srgb_gamma()
6. apply_grain()
```

**Insert adaptive tone controls at step 4.5** — after clarity, before gamma.
Rationale: these are tonal refinements that should operate on the fully
contrast-adjusted image but before perceptual encoding.

```cpp
// In apply_display_chain():
apply_structure(img, dp);
apply_clarity(img, dp);
// NEW: adaptive tone controls
apply_soft_contrast(img, dp.user.soft_contrast, dp.user.soft_contrast_clahe);
apply_amplify_whites(img, dp.user.amplify_whites);
apply_amplify_blacks(img, dp.user.amplify_blacks);
apply_srgb_gamma(img);
apply_grain(img, dp);
```

### 7.4 Implementation File

**Existing pattern:** `apply_clarity()` lives in `src/jpeg_pipeline.cpp`
(lines 256-269):

```cpp
void apply_clarity(MonoImage& img, float amount, float radius)
{
    if (amount == 0.0f) return;
    int n = img.width * img.height;
    std::vector<float> blurred(n);
    gaussian_blur(img.data.data(), blurred.data(), img.width, img.height, radius);
    for (int i = 0; i < n; ++i) {
        float detail = img.data[i] - blurred[i];
        img.data[i] = std::clamp(img.data[i] + amount * detail, 0.0f, 1.0f);
    }
}
```

**For the new controls:** Create `src/adaptive_tone.cpp` and
`src/adaptive_tone.h` with:

```cpp
// src/adaptive_tone.h
#pragma once
#include "raw_mono/bayer_to_mono.h"  // MonoImage

namespace raw_mono {

// Soft Contrast — Approach A: global soft S-curve
void apply_soft_contrast_curve(MonoImage& img, float strength);

// Soft Contrast — Approach B: CLAHE-blended
void apply_soft_contrast_clahe(MonoImage& img, float strength);

// Amplify Whites — asymmetric CLAHE (brighten-only)
void apply_amplify_whites(MonoImage& img, float strength);

// Amplify Blacks — asymmetric CLAHE (darken-only)
void apply_amplify_blacks(MonoImage& img, float strength);

// Core CLAHE engine (shared by controls that need it)
struct ClaheParams {
    int grid_w     = 8;
    int grid_h     = 8;
    int num_bins   = 1024;
    float clip_limit = 3.0f;
};

// Returns CLAHE-processed copy. Input must be [0,1] float.
std::vector<float> clahe(const float* input, int width, int height,
                         const ClaheParams& params);

} // namespace raw_mono
```

Add `src/adaptive_tone.cpp` to `CMakeLists.txt` in the source list.

### 7.5 UI Sliders

**File:** `src/preview_widgets.cpp`

**Pattern** (from clarity at lines 596-607):
```cpp
if (ImGui::Checkbox("Clarity", &s.dp.user.clarity_enabled)) {
    s.dirty = true;
    s.history.push(capture_snapshot(s), "Clarity");
    s.sidecar_save_pending = true;
}
if (s.dp.user.clarity_enabled) {
    if (StyledSlider("Amount##clarity", &s.dp.user.clarity, -1.0f, 1.0f, 0.0f, "%+.2f"))
        s.dirty = true;
    if (ImGui::IsItemActive()) s.last_active_control = "Clarity";
    any_active |= ImGui::IsItemActive();
}
```

**New sliders** — add in the Effects section (or a new "Tone" subsection),
after clarity:

```cpp
// Soft Contrast — no enable checkbox, always available (like contrast)
if (StyledSlider("Soft Contrast", &s.dp.user.soft_contrast, -1.0f, 1.0f, 0.0f, "%+.2f"))
    s.dirty = true;
if (ImGui::IsItemActive()) s.last_active_control = "Soft Contrast";
any_active |= ImGui::IsItemActive();

// Amplify Whites
if (StyledSlider("Amplify Whites", &s.dp.user.amplify_whites, 0.0f, 1.0f, 0.0f, "%.2f"))
    s.dirty = true;
if (ImGui::IsItemActive()) s.last_active_control = "Amplify Whites";
any_active |= ImGui::IsItemActive();

// Amplify Blacks
if (StyledSlider("Amplify Blacks", &s.dp.user.amplify_blacks, 0.0f, 1.0f, 0.0f, "%.2f"))
    s.dirty = true;
if (ImGui::IsItemActive()) s.last_active_control = "Amplify Blacks";
any_active |= ImGui::IsItemActive();
```

`StyledSlider(label, &value, min, max, default_value, format)` —
defined in `src/preview_custom_widgets.h`.

### 7.6 Sidecar Serialization (JSON)

**File:** `src/sidecar.cpp`

**Saving** — in `user_params_to_json()` (line ~236):
```cpp
{"soft_contrast",       up.soft_contrast},
{"amplify_whites",      up.amplify_whites},
{"amplify_blacks",      up.amplify_blacks},
```

**Loading** — in `user_params_from_json()` (uses `.contains()` for
backward compatibility):
```cpp
if (j.contains("soft_contrast"))  up.soft_contrast  = j["soft_contrast"].get<float>();
if (j.contains("amplify_whites")) up.amplify_whites = j["amplify_whites"].get<float>();
if (j.contains("amplify_blacks")) up.amplify_blacks = j["amplify_blacks"].get<float>();
```

### 7.7 CLI Arguments

**Files:** `src/cli_options.h`, `src/cli_parser.cpp`, `src/display_processing.cpp`

**Options struct** (`cli_options.h`):
```cpp
float soft_contrast  = 0.0f;
bool  has_manual_soft_contrast = false;
float amplify_whites = 0.0f;
bool  has_manual_amplify_whites = false;
float amplify_blacks = 0.0f;
bool  has_manual_amplify_blacks = false;
```

**CLI parsing** (`cli_parser.cpp`, follow --clarity pattern at lines 698-707):
```cpp
if (arg == "--soft-contrast") {
    const char* val = next_arg(argc, argv, i, "--soft-contrast");
    opts.soft_contrast = std::strtof(val, &end);
    // validate -1.0 to +1.0
    opts.has_manual_soft_contrast = true;
    opts.cli_set.insert("soft_contrast");
}
```

**Override in compute_display_params()** (`display_processing.cpp`):
```cpp
if (opts.has_manual_soft_contrast)
    dp.user.soft_contrast = opts.soft_contrast;
if (opts.has_manual_amplify_whites)
    dp.user.amplify_whites = opts.amplify_whites;
if (opts.has_manual_amplify_blacks)
    dp.user.amplify_blacks = opts.amplify_blacks;
```

### 7.8 Testing

**File:** Create `test/test_adaptive_tone.cpp`

**Unit tests (no external files needed):**
- CLAHE engine: synthetic gradient image → verify output differs from input,
  verify output stays in [0, 1], verify identity when clip_limit = 1.0
- Soft S-curve: verify endpoints preserved (f(0)=0, f(1)=1), verify
  symmetry around midpoint, verify positive strength increases contrast
- Amplify Whites: verify no pixel gets darker than input
- Amplify Blacks: verify no pixel gets brighter than input
- Round-trip: verify zero-strength produces identity for all three controls

**Integration tests (with TEST_RAW_FILE):**
- Full pipeline with adaptive tone controls enabled → verify output
  differs from baseline

### 7.9 Implementation Order

Recommended sequence (each step independently testable):

1. **CLAHE engine** (`src/adaptive_tone.cpp`) — core algorithm, unit tests
2. **Amplify Whites/Blacks** — asymmetric wrappers around CLAHE, unit tests
3. **Soft Contrast Approach A** — S-curve (trivial, no CLAHE dependency)
4. **Soft Contrast Approach B** — CLAHE-based variant
5. **Wire into pipeline** — `apply_display_chain()` calls
6. **UI sliders** — `preview_widgets.cpp`
7. **Sidecar + CLI** — persistence and command-line access
8. **Visual comparison** — evaluate Approach A vs B for Soft Contrast
