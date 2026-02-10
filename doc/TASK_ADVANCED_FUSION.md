# Task: Advanced Fusion Approaches (Avenue 2)

New algorithmic approaches to Bayer-to-mono fusion that go beyond tuning the
existing adaptive algorithm. These aim for a higher quality ceiling by using
fundamentally different strategies for separating luminance from chrominance
in the Bayer mosaic.

## Background

### The Fundamental Insight

A Bayer CFA mosaic signal decomposes (Alleysson, Susstrunk, Herault, IEEE TIP
2005) as:

```
CFA(x,y) = L(x,y) + C1(x,y)·cos(πx) + C2(x,y)·cos(πy) + C3(x,y)·cos(πx)·cos(πy)
```

Where:
- **L(x,y)** = luminance baseband (full resolution, up to sensor Nyquist)
- **C1(x,y)·cos(πx)** = chrominance modulated at horizontal half-Nyquist
- **C2(x,y)·cos(πy)** = chrominance modulated at vertical half-Nyquist
- **C3(x,y)·cos(πx)·cos(πy)** = chrominance modulated at diagonal Nyquist

The grid artifact IS C1/C2/C3 leaking into the luminance estimate. For neutral
subjects, C1=C2=C3=0 and every Bayer pixel is a direct luminance sample at full
sensor resolution (same as a native monochrome sensor). For coloured subjects,
the chrominance components corrupt the high-frequency band.

The **theoretical ceiling** for our tool is the same resolution as a native
monochrome sensor — we just need to separate L from C1/C2/C3 without destroying
L's high frequencies. Our current adaptive fusion suppresses C but also destroys
the high-frequency part of L. A more surgical approach can do better.

### Current State

The existing adaptive fusion (`bayer_to_mono_adaptive()` in
`src/bayer_to_mono.cpp`) uses spatially-adaptive cross-channel averaging:
- Neutral areas: direct readout (full sharpness, zero artifacts)
- Coloured areas: blend centre pixel with cross-channel neighbours at distance 1,
  weighted by edge direction from same-channel gradients at distance 2
- Transition: smoothstep on 2x2 Bayer cell colour metric

This achieves excellent artifact suppression (cb/hf = 0.0099) but loses ~40% of
edge detail in coloured areas because the cross-channel average is a crude
lowpass that attenuates ALL high frequencies, not just the chrominance peaks.

### Current Metrics (Olympus E-M10, ISO 200, full frame, JPEG-normalised)

| Metric          | adaptive_v2 | direct  | rawtherapee | rawtherapee_colour |
|-----------------|------------|---------|-------------|-------------------|
| cb/hf           | **0.0099** | 0.0210  | 0.0060      | 0.0000            |
| p99 sharpness   | 69.9       | 73.4    | **117.9**   | 116.8             |
| hf_rms_edges    | 6.98       | 15.06   | 22.71       | 9.21              |
| MF%             | 1.88       | 2.00    | 3.93        | **4.15**          |
| hf_rms_flat     | 3.97       | 6.45    | 22.93       | 6.07              |

Note: Part of RawTherapee's sharpness advantage comes from capture sharpening
(Richardson-Lucy deconvolution), not just better demosaicing. RL deconvolution
is addressed separately in `doc/TASK_ADAPTIVE_FUSION_TUNING.md` Sub-Task E.

### How the Current Pipeline Works

Read these files before implementing:
1. `include/raw_mono/pipeline.h` — `ProcessingBuffer` struct (Bayer mosaic with
   CFA info, float data, `cfa_color(row, col)` method)
2. `include/raw_mono/bayer_to_mono.h` — `MonoImage` struct (output),
   `AdaptiveFusionParams`, `bayer_to_mono_adaptive()` declaration
3. `src/bayer_to_mono.cpp` — current implementation (Level 1 direct + Level 2
   adaptive)
4. `src/freq_fusion.cpp` — existing frequency-domain attempt (Level 3, a-trous
   wavelets; inferior to adaptive, kept for reference)
5. `src/main.cpp` — CLI wiring, pipeline stages in `main()`

The pipeline stages before fusion:
1. `linearise(img)` — apply LUT (usually no-op)
2. `subtract_black(img) → buf` — per-channel black subtraction, → 32-bit float
3. `normalise_channels(buf, wb, method)` — per-channel WB gain
4. `equalise_channel_noise(buf, neq)` — optional noise EQ
5. `apply_colour_filter(buf, weights)` — per-channel filter weights

After these stages, `buf` is a `ProcessingBuffer` where all channels are
roughly equalised for neutral subjects but differ for coloured subjects. The
fusion step converts this to a single-channel `MonoImage`.

### Key Data Structures

```cpp
struct ProcessingBuffer {
    std::vector<float> data;     // [row * width + col], Bayer mosaic
    int width, height;
    float white_level;
    uint32_t filters;            // Bayer pattern bitmask (LibRaw convention)
    int top_margin, left_margin; // CFA alignment offsets

    int cfa_color(int row, int col) const;  // returns 0=R, 1=G, 2=B, 3=G2
};

struct MonoImage {
    std::vector<float> data;   // [row * width + col], single channel
    int width, height;
    float white_level;
};
```

## Sub-Tasks

These are alternative approaches, not necessarily cumulative. Each is a complete
fusion algorithm that could replace or complement the existing adaptive fusion.
Implement as new functions alongside the existing ones (don't delete working code).
Add a `--fusion <name>` CLI mode for each.

---

### Sub-Task A: Guided Filter Fusion

**Concept**: Use the He-Sun-Tang guided image filter to transfer edge structure
from the direct readout (sharp but has grid artifact) to the adaptive fusion
output (artifact-free but over-smoothed). This is analogous to pan-sharpening
in satellite remote sensing: combining a high-resolution panchromatic image
with a lower-resolution multispectral image.

**Algorithm**:

Given:
- `I` = direct readout (treat normalised Bayer mosaic as grayscale — just copy
  all pixel values regardless of CFA channel)
- `p` = adaptive fusion output (current `bayer_to_mono_adaptive()` result)

The guided filter computes, for each pixel:
```
output(i) = a(k) * I(i) + b(k)
```
where `a(k)` and `b(k)` are linear coefficients computed from local statistics
in a window `w_k` centred at pixel `k`:

```
mean_I  = mean(I, window)       // box filter mean of guide
mean_p  = mean(p, window)       // box filter mean of input
mean_Ip = mean(I*p, window)     // box filter mean of product
mean_II = mean(I*I, window)     // box filter mean of guide squared

cov_Ip = mean_Ip - mean_I * mean_p
var_I  = mean_II - mean_I * mean_I

a = cov_Ip / (var_I + epsilon)
b = mean_p - a * mean_I

// Average overlapping windows:
a_bar = mean(a, window)
b_bar = mean(b, window)

output = a_bar * I + b_bar
```

**The epsilon parameter is key**:
- Small epsilon → output follows the guide closely (more detail transfer, but
  also more grid artifact leakage)
- Large epsilon → output is closer to the input (smoother, fewer artifacts)
- **Spatially-varying epsilon**: Use the colour metric from adaptive fusion
  (`colour_strength`) to set epsilon per-pixel. Neutral areas get small epsilon
  (maximum detail from guide), coloured areas get large epsilon (preserve
  artifact-free smoothness). This combines the best of both worlds.

**Implementation**:

1. Add `guided_filter()` utility function. The entire filter is 5 box filter
   passes (mean_I, mean_p, mean_Ip, mean_II, and the final a_bar/b_bar
   averaging). Use the existing `gaussian_blur()` from `jpeg_pipeline.cpp` or
   implement a faster box filter (O(1) per pixel using running sums).

2. Add `bayer_to_mono_guided()` function:
   ```cpp
   MonoImage bayer_to_mono_guided(const ProcessingBuffer& buf,
                                   const AdaptiveFusionParams& params);
   ```
   Steps:
   a. Compute direct readout (copy all Bayer pixels as-is)
   b. Compute adaptive fusion (existing function)
   c. Compute per-pixel epsilon from colour_strength map
   d. Apply guided filter: guide=direct, input=adaptive, epsilon=spatially-varying
   e. Return result

3. CLI: `--fusion guided`, reuses existing adaptive params for the colour metric.

**Window radius**: Start with radius=2 (5x5 window). This is small enough to
preserve fine detail but large enough to average out pixel-level noise.

**Expected impact**: Should recover significant edge detail from the direct readout
while maintaining the artifact suppression of the adaptive fusion. The spatially-
varying epsilon is the key innovation — it makes the filter fully adaptive.

**References**:
- He, Sun, Tang: "Guided Image Filtering" (ECCV 2010, TPAMI 2013)
  https://people.csail.mit.edu/kaiming/publications/eccv10guidedfilter.pdf
- Fast Guided Filter: https://arxiv.org/abs/1505.00996

---

### Sub-Task B: Residual Correction Fusion

**Concept**: Use the existing adaptive fusion as a base estimate, compute what
was lost (the residual), filter the residual to remove only the grid artifact
frequency, and add the cleaned residual back. This is a "coarse then refine"
approach from the residual interpolation literature.

**Algorithm**:

```
direct  = bayer_to_mono_direct(buf)          // Level 1, strength=0
adaptive = bayer_to_mono_adaptive(buf)       // Level 2, current best
residual = direct - adaptive                 // what was lost during fusion
residual_clean = notch_filter(residual)      // remove grid frequency only
output = adaptive + strength * residual_clean
```

The residual contains both:
1. Real high-frequency detail (edges, texture) — we want to keep this
2. The grid artifact at Bayer Nyquist frequency — we want to remove this

**Notch filter design**: The grid artifact is a checkerboard pattern with period
2 (alternates every pixel). In a 1D signal, this is exactly the Nyquist frequency
`cos(πn)` = `(-1)^n`. A spatial kernel that nulls this frequency while passing
all others:

The simplest notch filter at Nyquist is a 3-tap FIR: `[1/4, 1/2, 1/4]`. This
has a zero at frequency π (Nyquist) and unity gain at DC. Applied separably
(horizontal then vertical), it creates a 2D notch at the three chrominance
modulation frequencies.

**However**, this also attenuates frequencies near Nyquist. A sharper notch uses
a 5-tap kernel: `[-1/16, 4/16, 10/16, 4/16, -1/16]` which has a narrower null.

**Spatially-adaptive strength**: Modulate `strength` by the colour metric. In
neutral areas, the residual contains no grid artifact, so inject it fully
(strength=1.0). In coloured areas, the residual has grid artifact, so use a
lower strength or rely more on the notch filter.

```
alpha = smoothstep(lo, hi, colour_strength)
output = adaptive + (1.0 - alpha * suppress) * notch_filter(residual)
```

**Implementation**:

1. Compute both direct and adaptive MonoImages (two passes over the data).
2. Compute residual image: `residual[i] = direct.data[i] - adaptive.data[i]`.
3. Apply 2D separable notch filter to residual.
4. Compute colour_strength alpha map (can reuse from adaptive fusion, or
   recompute — it's cheap).
5. Blend: `output[i] = adaptive.data[i] + (1 - alpha[i] * k) * residual_clean[i]`.
6. Clamp to [0, white_level].

This requires 2 full-image passes (direct + adaptive) plus the notch filter pass,
so it's ~2-3x the cost of adaptive alone. Memory: 3 extra float buffers
(direct, residual, alpha map).

**CLI**: `--fusion residual`, with `--residual-strength <f>` (default 0.8).

**Expected impact**: Should recover most of the lost mid-frequency detail while
maintaining artifact suppression from the adaptive base. The notch filter targets
only the grid frequency, preserving everything else. This approach is conservative
(builds on proven adaptive base) and easy to reason about.

---

### Sub-Task C: Frequency-Domain Notch Filter Fusion

**Concept**: Work directly in the frequency domain. Compute a 2D FFT of the
normalised Bayer mosaic (treated as grayscale), apply adaptive notch filters
at the three chrominance modulation frequencies, inverse FFT to get the
luminance image. This is theoretically optimal — it preserves ALL luminance
frequencies while removing ONLY the chrominance peaks.

**Algorithm**:

The chrominance components are modulated at:
- (π, 0) — horizontal half-Nyquist (array indices: row=0, col=W/2)
- (0, π) — vertical half-Nyquist (array indices: row=H/2, col=0)
- (π, π) — diagonal Nyquist (array indices: row=H/2, col=W/2)

A notch filter attenuates energy in a neighbourhood around each of these points.

**Windowed (STFT) approach**: A full-image FFT loses spatial locality — the notch
width must accommodate the worst-case chrominance content anywhere in the image.
Instead, use overlapping tiles:

1. Divide the image into tiles (e.g. 64x64 with 50% overlap, Hann window).
2. For each tile:
   a. Apply 2D Hann window
   b. 2D FFT
   c. Compute local chrominance energy at the three modulation points
   d. Set notch width proportional to local chrominance energy
   e. Apply notch filter (multiply spectrum by attenuation mask)
   f. Inverse FFT
3. Overlap-add to reconstruct the output image.

**Notch shape**: Gaussian attenuation centred on each chrominance point:
```
attenuation(fx, fy) = 1.0 - alpha * exp(-((fx - fx0)^2 + (fy - fy0)^2) / (2 * sigma^2))
```
Where `alpha` is the attenuation depth (0-1, from local colour metric) and
`sigma` controls the notch width.

For neutral tiles: alpha ≈ 0 (no filtering). For strongly coloured tiles:
alpha ≈ 1, sigma scaled by chrominance energy.

**Implementation considerations**:

1. **FFT library**: Use FFTW3 (fastest, GPL) or kissfft (simple, BSD, single-file).
   kissfft is simpler to vendor but slower. For a 4640x3472 image with 64x64
   tiles, there are ~10,000 tiles, each needing a 64x64 FFT. FFTW3 can do this
   in <1 second; kissfft might take 5-10 seconds.

2. **Tile size**: 64x64 is a good balance. Larger tiles (128x128) give better
   frequency resolution (narrower notch possible) but worse spatial locality.
   Smaller tiles (32x32) give better spatial adaptivity but the notch is wider.

3. **Window function**: Hann or Blackman-Harris. The window must go to zero at
   the edges to avoid discontinuity artifacts at tile boundaries. Overlap-add
   with 50% overlap and Hann window gives perfect reconstruction.

4. **New dependency**: FFTW3 or kissfft. kissfft can be vendored as a single
   header (MIT license). FFTW3 needs pkg-config (`fftw3f` for single-precision).

**CLI**: `--fusion notch`, `--notch-tile-size <n>`, `--notch-sigma <f>`.

**Expected impact**: Theoretically the best possible approach — preserves the
full luminance spectrum while surgically removing chrominance. In practice,
the tile boundaries and finite FFT resolution may introduce some artifacts.
The spatially-adaptive notch width is critical for quality.

**Complexity**: Higher implementation effort than Sub-Tasks A and B. Requires
an FFT library and careful handling of tile overlap/windowing.

**References**:
- Alleysson et al.: "Linear demosaicing inspired by the human visual system"
  (IEEE TIP 2005). Proves the frequency-domain decomposition.
- Dubois: "Frequency-domain methods for demosaicking of Bayer-sampled colour
  images" (IEEE SPL 2005). Optimal filter design for CFA luminance extraction.
- Leung, Jeon, Dubois: "Least-Squares Luma-Chroma Demultiplexing Algorithm for
  Bayer Demosaicking" (IEEE TIP 2011).

---

### Sub-Task D: LMMSE Luminance Estimation

**Concept**: Use the Linear Minimum Mean Square Error framework to compute the
optimal linear estimate of luminance at each pixel. Instead of ad-hoc
cross-channel averaging, derive the optimal filter weights from local signal
and noise statistics. This is the principled statistical approach — it
automatically balances detail preservation against artifact suppression based
on the data itself.

**Algorithm overview** (adapted from Zhang-Wu directional LMMSE demosaicing):

For each pixel position, compute H and V luminance estimates using optimal
linear filters:

1. **Horizontal estimate**: At a pixel of CFA colour `ch`, consider a horizontal
   strip of 2*K+1 pixels centred on the current position. Some are same-channel
   (at distance 2, 4, ...) and some are cross-channel (at distance 1, 3, ...).
   The optimal linear estimate of the luminance is:
   ```
   L_H = sum(w_i * pixel_i)  for i in horizontal strip
   ```
   where the weights `w_i` are computed from:
   ```
   w = R_ss^{-1} * r_sp
   ```
   `R_ss` = covariance matrix of the observed samples in the strip
   `r_sp` = cross-covariance between the observed samples and the target luminance

2. **Vertical estimate**: Same as horizontal but along the column.

3. **Fusion**: Combine H and V estimates using LMMSE-optimal weights:
   ```
   var_H = E[(L_H - L_true)^2]  // estimated from local statistics
   var_V = E[(L_V - L_true)^2]
   L_final = (var_V * L_H + var_H * L_V) / (var_H + var_V)
   ```
   The direction with lower estimation error gets higher weight.

**Simplified practical version**:

The full LMMSE requires matrix inversion per pixel, which is expensive. A
simplified version (following Zhang-Wu) uses precomputed filter coefficients
for each CFA position and adapts only the H/V fusion weights:

1. Precompute 4 sets of directional filter coefficients (one per CFA position:
   R, G1, B, G2) using the average covariance structure of Bayer data.
2. At each pixel, apply both H and V filters to get `L_H` and `L_V`.
3. Estimate local directional variance: compute variance of the H and V filter
   outputs in a small neighbourhood (e.g. 5x5).
4. Fuse with LMMSE weights: `w_H = var_V / (var_H + var_V)`.

The directional filters are typically 5-9 taps long and incorporate both
same-channel and cross-channel data with appropriate weights. For our
monochrome case, the target is luminance = equal-weight average of all
channels (after normalisation), which simplifies the filter design.

**Even simpler approach** — adapt the existing adaptive fusion:

Replace the inverse-gradient fusion weights with LMMSE-derived weights:

```cpp
// Current: inverse gradient weighting
float wH = 1.0f / (gH + eps);
float wV = 1.0f / (gV + eps);

// LMMSE: error-variance weighting
// Estimate directional error variance from local cross-channel variance
float var_H_local = local_variance(cross_H_residuals, 5x5_neighbourhood);
float var_V_local = local_variance(cross_V_residuals, 5x5_neighbourhood);
float wH = var_V_local / (var_H_local + var_V_local + eps);
float wV = var_H_local / (var_H_local + var_V_local + eps);
```

This is a drop-in replacement for the direction fusion step and doesn't require
a full LMMSE implementation.

**Implementation**:

1. Start with the "even simpler" approach: replace direction weights in the
   existing adaptive fusion inner loop.
2. If that shows improvement, graduate to precomputed directional filter
   coefficients for each CFA position.
3. Full LMMSE with local covariance estimation is the final step if needed.

**CLI**: `--fusion lmmse` (or modify existing adaptive with `--lmmse-weights`).

**Expected impact**: More principled direction fusion should improve edge
tracking, especially at uncertain (diagonal, multi-directional) edge structures.
The LMMSE framework is inherently noise-optimal, which helps at higher ISOs.

**References**:
- Zhang-Wu: "Color Demosaicking via Directional Linear Minimum Mean Square-Error
  Estimation" (IEEE TIP 2005). IPOL implementation:
  https://www.ipol.im/pub/art/2011/g_zwld/article.pdf
- Hirakawa-Parks: "Joint Demosaicing and Denoising" (IEEE ICIP 2005, TIP 2006).

---

### Sub-Task E: Green-Channel Detail Injection

**Concept**: Exploit the fact that green is sampled at 2x the density of red and
blue (50% of Bayer pixels are green vs 25% each for R/B). Interpolate the green
channel to a full-resolution image, extract its high-frequency detail, and inject
it into the adaptive fusion output.

**Why green is special**: After channel normalisation, all channels produce similar
values on neutral subjects. But green has 2x the spatial sampling density, so it
captures more high-frequency detail (its Nyquist is sqrt(2) times higher than R
or B in diagonal directions). For texture and detail at the highest frequencies,
green is the most reliable source.

**Algorithm**:

1. **Interpolate green to full resolution**: Extract all G1 and G2 pixels from
   the Bayer buffer. These form a quincunx (diamond) sampling pattern with one
   green pixel at every other position. Interpolate to fill the gaps using
   directional interpolation (Hamilton-Adams style — this is exactly the first
   step of most demosaicing algorithms):

   At a non-green (R or B) position:
   ```
   G_est_H = (G_left + G_right) / 2 + (2*val_c - same_ch_left2 - same_ch_right2) / 4
   G_est_V = (G_above + G_below) / 2 + (2*val_c - same_ch_above2 - same_ch_below2) / 4
   G_est = (wH * G_est_H + wV * G_est_V) / (wH + wV)
   ```
   At a green position: `G_est = val_c` (known).

   This gives a full-resolution green image.

2. **Extract detail layers**: Using a small Gaussian blur (sigma=1.0-2.0):
   ```
   green_detail = green_full - gaussian_blur(green_full, sigma)
   fusion_detail = adaptive_output - gaussian_blur(adaptive_output, sigma)
   ```

3. **Inject detail**:
   ```
   // Only inject where green has MORE detail than fusion (i.e. fusion lost detail)
   detail_diff = green_detail - fusion_detail;
   // Modulate by (1 - colour_strength) so neutral areas get full injection,
   // coloured areas get less (green detail may not represent true luminance there)
   output = adaptive_output + strength * (1 - alpha) * detail_diff;
   ```

   Alternatively, simpler: just inject green detail everywhere:
   ```
   output = adaptive_output + strength * green_detail;
   ```
   And rely on the fact that green detail is mostly luminance detail even in
   coloured areas (green is the largest contributor to luminance for most subjects).

**Implementation**:

1. Add `interpolate_green()` utility function that takes a `ProcessingBuffer`
   and returns a full-resolution float image of estimated green values.
   Use Hamilton-Adams directional interpolation (same gradients and weights
   as the existing adaptive fusion inner loop).

2. Add `bayer_to_mono_green_detail()` function:
   a. Compute adaptive fusion output
   b. Interpolate green channel
   c. Extract detail layers from both
   d. Inject green detail into fusion output
   e. Clamp to [0, white_level]

3. CLI: `--fusion green-detail`, `--green-strength <f>` (default 0.5).

**Memory**: One extra full-resolution float buffer for the interpolated green.

**Expected impact**: Moderate to high. Green detail injection is particularly
effective for fine texture (grass, fabric, hair) where the 2x sampling advantage
matters most. Less effective for broad tonal gradients where all channels
contribute equally.

**Caveats**:
- In strongly coloured areas, green detail may not represent true luminance
  detail (e.g. a red subject has very different red and green channels). The
  colour-modulated injection strength handles this.
- The green interpolation step must be high quality to avoid introducing its
  own artifacts. Hamilton-Adams with gradient weighting is sufficient.
- Ensure green interpolation uses the ProcessingBuffer AFTER normalisation
  (all channels equalised for neutral), not before.

---

## Evaluation & Comparison

### Test Workflow

```bash
# Build
cmake --build build

# Generate outputs for each fusion mode
for mode in adaptive guided residual; do
    ./build/raw-mono --jpeg --noise-profile --fusion $mode \
        -o /tmp/test_${mode}.jpg test/samples/olympus_em10.ORF
done

# Compare all against baseline
python3 compare_images.py \
    /tmp/test_guided.jpg \
    /tmp/test_residual.jpg \
    /home/alberto/temp/mono-comparison/normalized/olympus_em10_adaptive_v2.jpg \
    /home/alberto/temp/mono-comparison/normalized/olympus_em10_direct.jpg

# Detail crop comparison
python3 compare_images.py --crop 1500,1000,800,600 \
    /tmp/test_guided.jpg \
    /tmp/test_residual.jpg \
    /home/alberto/temp/mono-comparison/normalized/olympus_em10_adaptive_v2.jpg
```

### Target Metrics

| Metric          | Current (adaptive_v2) | Target        | Notes                     |
|-----------------|----------------------|---------------|---------------------------|
| cb/hf           | 0.0099               | < 0.012       | Must not regress          |
| p99 sharpness   | 69.9                 | > 85          | Major improvement target  |
| hf_rms_edges    | 6.98                 | > 9.0         | Recover edge detail       |
| MF%             | 1.88                 | > 3.0         | Recover mid-frequency     |
| nyquist%        | 0.000057             | < 0.0005      | No grid energy            |
| hf_rms_flat     | 3.97                 | < 5.0         | Don't amplify flat noise  |

### Visual Inspection

In addition to metrics, visually inspect:
1. The full JPEG output for overall tonality and contrast
2. A crop of a coloured area (e.g. the red "SALE" sign in the test image) for
   grid artifact suppression
3. A crop of a textured neutral area (e.g. building facade) for detail preservation
4. A crop of a diagonal edge for direction-dependent artifacts

Use the images in `/home/alberto/temp/mono-comparison/normalized/` as references.
The `_v2` and `_mono` files are the current best; `_direct` shows maximum
sharpness with grid artifacts; `_rawtherapee` shows the target sharpness level.

## Files to Create/Modify

**New files** (one per sub-task):
- `src/guided_fusion.cpp` + `include/raw_mono/guided_fusion.h` (Sub-Task A)
- `src/residual_fusion.cpp` + `include/raw_mono/residual_fusion.h` (Sub-Task B)
- `src/notch_fusion.cpp` + `include/raw_mono/notch_fusion.h` (Sub-Task C)
- Or extend existing `src/bayer_to_mono.cpp` if the implementation is small enough

**Modified files**:
- `src/main.cpp` — add new `--fusion` modes, new CLI options
- `CMakeLists.txt` — add new source files, optional FFTW3 dependency (Sub-Task C)
- `test/test_pipeline.cpp` — unit tests for new fusion modes

**Keep existing code working**: All new fusion modes are **additions**, not
replacements. The existing `--fusion adaptive` must continue to work unchanged.
Each new mode should be selectable via `--fusion <name>`.

## Implementation Order Recommendation

1. **Sub-Task B (Residual Correction)**: Lowest risk, builds directly on existing
   adaptive output, easy to reason about, no new dependencies.
2. **Sub-Task A (Guided Filter)**: Well-understood algorithm, O(N) complexity,
   clean implementation. Slightly more complex than B but potentially higher
   quality.
3. **Sub-Task E (Green Detail Injection)**: Simple concept, moderate implementation.
   Good complement to A or B.
4. **Sub-Task D (LMMSE)**: Start with the "simple" weight replacement, graduate
   to full LMMSE if worthwhile.
5. **Sub-Task C (Notch Filter)**: Highest theoretical ceiling but also highest
   complexity and requires an FFT library.
