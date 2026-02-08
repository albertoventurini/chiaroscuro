# Raw Monochrome — Project Plan

A specialised monochrome RAW processor that converts Bayer sensor data directly to
a luminance-optimised monochrome Linear DNG, bypassing colour demosaicing entirely.

## 1. Problem Statement

When photographers convert colour RAW files to black-and-white using conventional
tools (darktable, Lightroom, RawTherapee), the pipeline is:

```
Bayer mosaic → colour demosaic → RGB image → desaturate to grayscale
```

This is suboptimal for monochrome because:

1. **Demosaicing is optimised for colour fidelity, not luminance fidelity.**
   Standard algorithms (AMaZE, RCD, etc.) minimise *colour* artifacts (false colour,
   zipper patterns). They don't optimise for *luminance* detail.

2. **Interpolation dilutes real data.** Each Bayer pixel measured one channel; the
   other two are interpolated guesses. Desaturating afterwards averages real sensor
   data with interpolated data — reducing effective resolution.

3. **Spectral overlap is discarded.** The R, G, B colour filters have significantly
   overlapping spectral responses. Colour processors *subtract* this overlap to get
   clean colour separation. But that overlap is pure luminance information — a
   monochrome processor can *keep* it, yielding better shadow detail and dynamic
   range.

**Our approach:** treat every Bayer pixel as a direct luminance sample (after
per-channel gain normalisation), producing a single-channel monochrome image at
full sensor resolution with no colour interpolation artifacts.


## 2. Architecture Overview

The tool is a focused **monochrome pre-processor**. It does the minimum processing
that must happen before channel mixing (the destructive step), then outputs a
Linear DNG that can be developed further in darktable or any DNG-compatible tool.

```
  Camera RAW (.CR3, .NEF, .ARW, .RAF, .DNG, ...)
                │
                ▼
  ┌─────────────────────────────────────┐
  │  raw-mono (this tool)               │
  │                                     │
  │  1. RAW import        (LibRaw)      │
  │  2. Defect correction               │
  │  3. Black level subtraction         │
  │  4. Linearisation                   │
  │  5. Channel normalisation           │
  │  6. Virtual colour filter           │
  │  7. Bayer → Mono conversion         │
  │                                     │
  │  Output: Linear Monochrome DNG      │
  └─────────────────────────────────────┘
                │
                ▼
  ┌─────────────────────────────────────┐
  │  darktable / RawTherapee / etc.     │
  │                                     │
  │  Recognises monochrome DNG →        │
  │  disables demosaic, WB modules      │
  │                                     │
  │  User applies:                      │
  │  • Exposure adjustment              │
  │  • Tone mapping (filmic/sigmoid)    │
  │  • Local contrast / clarity         │
  │  • Noise reduction                  │
  │  • Sharpening                       │
  │  • Film grain (optional)            │
  │  • Export                           │
  └─────────────────────────────────────┘
                │
                ▼
          Final TIFF / JPEG
```


## 3. Processing Pipeline — Detailed Design

### Stage 1: RAW Import (LibRaw)

**Purpose:** Read the raw sensor data and camera metadata from any supported camera.

**Implementation:**
- Use LibRaw C++ API: `open_file()` → `unpack()`.
- Do NOT call `dcraw_process()` — we take the raw data and run our own pipeline.
- Access raw Bayer data via `imgdata.rawdata.raw_image` (single array, one value
  per pixel, in Bayer mosaic pattern).

**Metadata to extract:**

| Field | LibRaw path | Purpose |
|-------|-------------|---------|
| Image dimensions | `imgdata.sizes.raw_width`, `raw_height` | Array size |
| Active area | `imgdata.sizes.top_margin`, `left_margin`, `width`, `height` | Usable sensor area (excludes masked/dark pixels) |
| CFA pattern | `imgdata.idata.cdesc`, `COLOR(row,col)` | Identifies R/G/B/G2 at each position |
| Black levels | `imgdata.color.black` + `imgdata.color.cblack[]` | Per-channel dark current baseline |
| White level | `imgdata.color.maximum` | Sensor saturation point |
| WB multipliers | `imgdata.color.cam_mul[]` or `pre_mul[]` | Per-channel gain for neutral response |
| Linearisation table | `imgdata.color.curve[]` | ADC non-linearity correction (if present) |
| Camera model | `imgdata.idata.make`, `model` | EXIF preservation, noise profiling |
| ISO | `imgdata.other.iso_speed` | EXIF preservation |
| Exposure time | `imgdata.other.shutter` | EXIF preservation |
| Aperture | `imgdata.other.aperture` | EXIF preservation |
| Focal length | `imgdata.other.focal_len` | EXIF preservation |
| Timestamp | `imgdata.other.timestamp` | EXIF preservation |

**Notes:**
- `cam_mul[]` is "as shot" white balance (from camera metering).
- `pre_mul[]` is daylight white balance (a sensible default).
- For monochrome purposes, either works — we're normalising channel gains, not
  correcting colour cast.
- Use `cam_mul[]` with `use_camera_wb=1` as the default (respects the photographer's
  intent), with `pre_mul[]` as fallback.


### Stage 2: Defect Correction

**Purpose:** Fix hot pixels, dead pixels, and sensor banding before any channel
mixing (defects are per-pixel properties that must be corrected in the Bayer domain).

**Algorithm — hot/dead pixel detection:**
1. For each pixel at position `(row, col)`:
2. Find its same-channel neighbours (nearest 4-8 pixels with the same CFA colour,
   typically in a 5×5 window — every other pixel in each direction).
3. Compute the median of these neighbours.
4. If `|pixel - median| > threshold * median`, flag as defective.
5. Replace defective pixel value with the median.

**Algorithm — row/column banding (optional, phase 2):**
1. For each row, compute the median offset relative to adjacent rows (same channel).
2. Subtract the systematic offset.
3. Repeat for columns.

**Threshold:** Configurable, default ~3-5x the local noise estimate. Can also
accept an external defect map (some cameras provide one).

**MVP simplification:** Skip this stage initially. Most modern cameras have
in-camera defect correction. Add in phase 2.


### Stage 3: Black Level Subtraction

**Purpose:** Remove the sensor's dark current baseline so that 0 = no light.

**Algorithm:**
```
For each pixel i:
    channel = CFA_color_at(row, col)    // 0=R, 1=G, 2=B, 3=G2
    black = imgdata.color.black + imgdata.color.cblack[channel]
    pixel[i] = raw[i] - black
    pixel[i] = max(pixel[i], 0.0)       // clamp negatives
```

**Output:** Convert to 32-bit float at this point. All subsequent processing is
in floating-point.

**Notes:**
- `cblack[]` is a per-channel correction on top of the base `black` value.
- Some cameras have a more complex `cblack` array (per-row or pattern-based).
  For the MVP, use the simple per-channel form. LibRaw's `subtract_black()`
  can be used as reference, but we want to do it ourselves for full control.
- Black levels can be overridden via `--black-level` (global) or
  `--black-level-ch` (per-channel) for cameras with inaccurate metadata,
  or for creative shadow manipulation.


### Stage 4: Linearisation

**Purpose:** Correct non-linear ADC response curves so pixel values are linearly
proportional to photon count.

**Algorithm:**
```
If linearisation_table exists:
    For each pixel i:
        pixel[i] = linearisation_table[pixel[i]]
    For each channel ch:
        black_level[ch] = linearisation_table[black_level[ch]]
    white_level = linearisation_table[white_level]
```

**Notes:**
- Many cameras are already linear — this is a no-op for them.
- LibRaw provides `imgdata.color.curve[]` if a table exists.
- After this stage, pixel values are in linear light: doubling photons = doubling
  the value.

**Processing order — linearise BEFORE black subtraction:**

The DNG specification (Chapter 5, "Mapping Raw Values to Linear Reference
Values") defines the order as: apply LinearizationTable first, then subtract
BlackLevel.  This is also the physically correct order: the sensor's dark
current passes through the same (possibly non-linear) ADC as the photon
signal, so both the pixel values and the black level must be linearised
before subtraction makes sense.  For a non-linear LUT `L`:

```
L[raw - black] ≠ L[raw] - L[black]
```

Therefore `linearise()` must transform pixel data, black levels, AND white
level through the LUT — keeping everything in the same domain.

Although the PLAN numbers this as "stage 4" (after stage 3 black subtraction),
the implementation calls `linearise()` first.  The stage numbers reflect
conceptual ordering in the pipeline description, not execution order.

**Note on LibRaw's `color.curve[]`:**

LibRaw documents `color.curve[]` as "Camera tone curve. May be read from file
as is, or calculated, depending on file format."  For DNG inputs this is the
LinearizationTable tag; for proprietary RAW formats it may be an ADC
correction curve, an output tone curve, or identity.  LibRaw's own recommended
pipeline (`subtract_black()` → `scale_colors()` → demosaic) does not include
applying `curve[]` at all — their `dcraw_process()` uses it as an output
curve late in the pipeline.  In practice, `raw_image` from `unpack()` is
already linearised for virtually all cameras (LibRaw handles ADC correction
internally during unpacking), so our `linearise()` is almost always a no-op.
We keep it as a safety net for the rare case where a non-identity curve is
present after `unpack()`.


### Stage 5: Channel Normalisation

**Purpose:** Equalise the gain across R, G, B, G2 channels so that a neutral
grey scene produces equal values in all channels. This is the prerequisite for
treating all Bayer pixels as comparable luminance estimates.

**Algorithm:**
```
// Normalise WB multipliers so minimum = 1.0
scale = min(cam_mul[0], cam_mul[1], cam_mul[2], cam_mul[3])
norm_mul[c] = cam_mul[c] / scale    for c in {R, G, B, G2}

For each pixel i:
    channel = CFA_color_at(row, col)
    pixel[i] = pixel[i] * norm_mul[channel]
```

**Notes:**
- After normalisation, a neutral 18% grey card would produce equal values at
  every pixel regardless of CFA colour.
- Coloured subjects will still produce different values under different filters.
  This is expected and is what gives the virtual colour filter its effect.
- We normalise so that `min(multiplier) = 1.0` to avoid unnecessarily scaling
  up noise. The minimum-gain channel stays as-is; others are boosted to match.
- Alternative normalisation method: `green` — scale so green channel = 1.0
  (conventional in colour processing). Selectable via `--normalise-method`.

**Configurable WB modes:**
- `camera` (default): use `cam_mul[]` — respects photographer's intent.
- `daylight`: use `pre_mul[]` — a fixed reference illuminant.
- `none`: skip channel normalisation entirely. Raw channel gains are preserved.
  Useful for debugging or seeing the sensor's native spectral response.
- Custom: `--wb-multipliers R,G,B,G2` overrides all of the above with
  user-specified gain values.

**Bayer-pattern noise concern:** Channel normalisation amplifies noise
differently per channel. If the red multiplier is 2.0× and green is 1.0×, then
red pixels carry 2× the noise amplitude after normalisation. In the final
monochrome image this creates a subtle checkerboard/grid noise texture at pixel
level — a Bayer-pattern noise artifact distinct from normal image noise.
Downstream tools (darktable, etc.) cannot fix this because they don't know
the CFA layout of the original sensor — they only see a flat monochrome image.

**Mitigation (Phase 2):** Per-channel noise variance equalisation. Since we know
the CFA position and gain factor of every pixel, we can estimate the expected
noise variance per channel (from sensor read noise + shot noise model, scaled by
the gain²) and apply a targeted per-channel attenuation so that the output noise
floor is spatially uniform. This is NOT full denoising — it's a lightweight
correction that ensures downstream denoisers see a clean, homogeneous noise
profile to work with. General denoising is best left to darktable's profiled
denoise module, which has camera+ISO specific noise models and interactive
non-destructive controls.


### Stage 6: Virtual Colour Filter

**Purpose:** Apply user-specified per-channel weights to control how scene colours
map to grey tones. This is the digital equivalent of shooting B&W film with a
coloured glass filter (red filter darkens skies, orange filter enhances skin
tones, etc.).

**Algorithm:**
```
For each pixel i:
    channel = CFA_color_at(row, col)
    pixel[i] = pixel[i] * filter_weight[channel]
```

**Preset filters:**

| Filter      | R    | G    | B    | Photographic effect |
|-------------|------|------|------|---------------------|
| Neutral     | 1.00 | 1.00 | 1.00 | Equal weighting, no filter |
| Yellow #8   | 1.20 | 1.10 | 0.60 | Subtle sky darkening, natural tones |
| Orange #21  | 1.50 | 1.00 | 0.40 | Classic landscape, moderate contrast |
| Red #25     | 2.00 | 0.70 | 0.25 | Dramatic dark skies, bright skin |
| Green #11   | 0.50 | 1.60 | 0.60 | Bright foliage, dark skin |
| Blue #47    | 0.30 | 0.60 | 2.00 | Bright skies, dark foliage, ethereal |
| IR (approx) | 2.50 | 0.50 | 0.10 | Simulates infrared: white foliage, black sky |

**Notes:**
- Weights are applied BEFORE the Bayer-to-mono conversion, so they affect which
  pixels contribute more to the final luminance.
- The neutral filter (1.0, 1.0, 1.0) means "equal contribution from all channels"
  — this already gives a luminance response that differs from standard L* conversion
  because it equally weights all Bayer positions (50% green, 25% red, 25% blue
  by pixel count).
- Users can also specify arbitrary weights via CLI flags.
- These preset values are starting points — they'll need tuning against real
  images to match the visual character of real glass filters on B&W film.


### Stage 7: Bayer-to-Mono Conversion (Core Innovation)

**Purpose:** Fuse the gain-normalised, filter-weighted Bayer pixels into a single
monochrome channel at full sensor resolution. This is the stage that differentiates
this tool from "develop colour then desaturate."

Three levels of sophistication, implemented progressively:

#### Level 1 — Direct Readout (MVP)

Simply take each pixel value at its native position. After channel normalisation
and filter weighting, every pixel is already a luminance estimate. Output the
full-resolution single-channel image directly.

```
mono[row][col] = pixel[row][col]    // already normalised and weighted
```

**Pros:** Maximum resolution. Zero interpolation. Extremely simple. Fast.
**Cons:** On strongly coloured subjects, adjacent pixels with different CFA
colours will have different values even after normalisation, creating a subtle
Bayer-pattern grid texture. For weakly-coloured or neutral subjects (which is
much of the tonal range in most photographs), this is negligible.

**Mitigation:** A very light low-pass filter at the Nyquist frequency of the
Bayer pattern (essentially a 3×3 or 5×5 weighted average that blends adjacent
different-channel pixels) can suppress the grid without meaningful resolution loss.

```
// Optional: light anti-grid filter
// Gaussian-weighted 3×3 or 5×5 centred on each pixel
// Weights: centre=0.5, same-channel neighbours=0.15, cross-channel=0.05
// Kernel size selectable via --anti-grid-kernel (3 or 5)
// Weights configurable via --anti-grid-weights <centre,same,cross>
```

The kernel weights are the most interesting knob here. The ratio between
`same` and `cross` controls how much cross-channel blending happens — high
`cross` weight reduces grid artifacts but softens colour transitions; low
`cross` preserves the spectral character of each pixel.

This is sufficient for the MVP. With the neutral filter on typical photographs
(landscapes, portraits, street), the results should already be noticeably sharper
than colour-demosaic-then-desaturate.

#### Level 2 — Adaptive Local Fusion (Phase 2)

Adapt the pixel-combining strategy based on local image content. Neutral areas
get noise reduction (average all 4 Bayer samples per 2×2 block ≈ 2× SNR
improvement). Coloured edges get edge-directed interpolation to suppress grid
artifacts while preserving detail.

Theoretical basis: Alleysson et al. (2005) proved that a Bayer CFA image
decomposes into a full-resolution baseband luminance L = 0.25R + 0.5G + 0.25B
plus chrominance components modulated at Nyquist. In neutral areas the
chrominance vanishes and all pixels are pure luminance samples. In coloured
areas the chrominance corrupts the luminance estimate — adaptive fusion handles
both cases optimally. See `doc/BAYER_TO_MONO_RESEARCH.md` for full references.

**Input:** `ProcessingBuffer` (after stages 3–6: black sub, linearisation,
channel normalisation, virtual colour filter). Each pixel is a 32-bit float
luminance estimate. CFA position known via `buf.cfa_color(row, col)`.

**Output:** `MonoImage` at full sensor resolution (one output pixel per input
pixel).

##### Step 1: Compute Gaussian-weighted per-channel means in a local window

For each pixel (r, c), consider a window of radius `window_radius` centred on
(r, c). Each sample is weighted by its Gaussian distance from the centre.
This ensures the colour_ratio decision is dominated by what's happening near
the centre pixel, even with a large window — peripheral pixels contribute to
statistical stability without diluting fine local features.

```
// sigma_stats controls the effective "decision radius":
//   - Small sigma_stats (≈ 1.0): tight spatial precision, fewer effective
//     samples.  Good for clean images with fine coloured detail.
//   - Larger sigma_stats (≈ 1.5–2.0): broader context, more stable
//     statistics.  Better for noisy images (high ISO).
//
// window_radius should cover the Gaussian tail:
//   window_radius >= ceil(2.5 * sigma_stats)
// Default: sigma_stats = 1.2, window_radius = 3 (7×7 window).

For each pixel (r', c') in the window:
    dr = r' - r
    dc = c' - c
    g  = exp(-(dr*dr + dc*dc) / (2 * sigma_stats * sigma_stats))
    ch = cfa_color(r', c')
    // accumulate into per-channel Gaussian-weighted sums

For ch in {R, G, B, G2}:
    mean_ch = gw_sum_ch / gw_total_ch

    // In a 7×7 window on a RGGB Bayer pattern:
    //   G/G2 channels: ~12 raw samples each (varies by centre position)
    //   R/B channels:  ~6 raw samples each
    // Effective sample count is lower due to Gaussian weighting, but the
    // statistics are spatially precise.
    // Some channels may have 0 samples at certain positions — skip them.
```

Note: G and G2 are treated as separate channels for variance computation
(they occupy different spatial positions in the CFA), but they share the same
spectral response. This distinction matters for `var_within` (spatial noise
should be measured among spatially-separated samples of the same filter) but
not for `var_between` (G and G2 should be grouped when measuring colour content).

##### Step 2: Compute Gaussian-weighted variance metrics

```
// var_within: Gaussian-weighted spatial variance within each channel.
// Measures noise + spatial texture at the scale of same-channel spacing (2px).
// Each sample's squared deviation is weighted by the same Gaussian weight
// used in Step 1.
For ch in {R, G, B, G2}:
    var_ch = sum(g_i * (x_i - mean_ch)^2) / gw_total_ch    // for samples in ch
var_within = weighted_mean(var_ch for each ch, weighted by gw_total_ch)

// var_between: variance of the Gaussian-weighted channel means.
// Measures colour content — how much the different CFA filters disagree.
// Group G and G2 into a single green mean for this computation (they have
// the same spectral response; keeping them separate would dilute the metric).
green_mean = (mean_G * gw_total_G + mean_G2 * gw_total_G2)
           / (gw_total_G + gw_total_G2)
channel_means = { mean_R, green_mean, mean_B }   // 3 values
var_between = variance(channel_means)
```

##### Step 3: Colour ratio and blend weight

```
epsilon = 1e-6   // or scale-relative: e.g. 1e-4 * white_level^2
colour_ratio = var_between / (var_within + epsilon)

// Map colour_ratio to a blend weight alpha in [0, 1].
// alpha = 0 → full averaging (neutral path)
// alpha = 1 → full edge-directed (coloured path)
//
// Smooth sigmoid transition avoids hard switching artifacts:
//   alpha = smoothstep(lo, hi, colour_ratio)
//
// Threshold parameters (tunable, good starting point):
//   lo = 2.0    — below this, region is confidently neutral
//   hi = 8.0    — above this, region has significant colour content
//
// smoothstep(lo, hi, x):
//   t = clamp((x - lo) / (hi - lo), 0, 1)
//   return t * t * (3 - 2 * t)
```

The lo/hi thresholds should be exposed as tuning parameters during development,
then locked to good defaults. They may need adjustment based on the virtual
colour filter strength (stronger filter → larger var_between even on moderate
colours).

##### Step 4a: Neutral path (alpha ≈ 0) — neighbourhood average

Average all pixels in a small neighbourhood, weighted by distance. This
exploits the fact that in neutral areas all CFA channels measure the same
luminance, giving up to 4× the sample density of a native mono sensor.

```
// Gaussian-weighted average of ALL pixels in the window (all channels).
// Reuses the same Gaussian weights already computed in Step 1.
neutral_value = sum(g_i * x_i for all pixels in window) / sum(g_i)
```

This is essentially the existing anti-grid filter (Level 1) applied at full
strength. The key difference from Level 1 is that this is now *gated* — it
only applies where the colour ratio confirms the region is neutral.

##### Step 4b: Coloured path (alpha ≈ 1) — edge-directed interpolation

When colour content is high, naive averaging would blur colour boundaries
(which encode the virtual filter response) and create grid artifacts at
edges. Instead, interpolate directionally along edges.

**Gradient-based direction detection:**

```
// Compute horizontal and vertical gradients from same-channel neighbours.
// Same-channel pixels are spaced 2 apart in each direction on a Bayer grid.
//
// For pixel at (r, c) with channel ch:
//   H neighbours: same-channel pixels at (r, c-2) and (r, c+2)
//   V neighbours: same-channel pixels at (r-2, c) and (r+2, c)
//
// Gradient magnitude (absolute difference of same-channel neighbours):
dH = |buf[r][c-2] - buf[r][c+2]|     // if both exist; else use one-sided
dV = |buf[r-2][c] - buf[r+2][c]|     // if both exist; else use one-sided
```

**Directional weighting:**

```
// If dH >> dV: vertical edge detected → interpolate vertically (along edge)
// If dV >> dH: horizontal edge detected → interpolate horizontally
// If dH ≈ dV: diagonal or no clear edge → use isotropic same-channel average

// Weight for horizontal vs vertical interpolation:
wH = 1.0 / (dH + epsilon)    // large when dH is small (smooth horizontally)
wV = 1.0 / (dV + epsilon)    // large when dV is small (smooth vertically)

// Directional interpolants (same-channel only, to preserve spectral character):
val_H = weighted average of same-channel pixels along horizontal axis
val_V = weighted average of same-channel pixels along vertical axis

edge_value = (wH * val_H + wV * val_V) / (wH + wV)
```

**Same-channel emphasis:** In the coloured path, same-channel neighbours are
strongly preferred because they share spectral response. Cross-channel
neighbours are included only with low weight (attenuated by `1 - alpha`
from the blend). This preserves the virtual colour filter response at colour
boundaries.

**Practical note:** The coloured path primarily refines the centre pixel's
own measurement using its same-channel neighbours. Since same-channel pixels
are 2 apart on the Bayer grid, the effective kernel reaches ±2 pixels —
hence the 5×5 window.

##### Step 5: Blend and output

```
output[r][c] = (1 - alpha) * neutral_value + alpha * edge_value
```

This produces a smooth, per-pixel transition between full neighbourhood
averaging (best noise reduction) and directional same-channel interpolation
(best artifact suppression).

##### Border handling

Pixels within `window_radius` rows/columns of the image edge: fall back to
Level 1 behaviour (direct readout with optional anti-grid filter). The border
is a negligible fraction of the image and not worth complicating the kernel
logic.

##### Summary of tunable parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `window_radius` | 3 (7×7) | Radius of the analysis/averaging window |
| `sigma_stats` | 1.2 | Gaussian sigma for statistics and neutral-path averaging |
| `lo_threshold` | 2.0 | colour_ratio below this → fully neutral |
| `hi_threshold` | 8.0 | colour_ratio above this → fully edge-directed |
| `epsilon` | 1e-6 | Numerical stability term |

CLI option: `--fusion direct|adaptive` (default: `adaptive` once implemented).

##### Key differences from colour demosaicing

This is NOT a demosaic algorithm. Critical distinctions:
- We are not reconstructing missing channels — every pixel already has a real
  luminance measurement. We are *refining* it using neighbours.
- Same-channel neighbours are weighted more aggressively (they share noise
  characteristics and spectral response).
- Cross-channel blending is gated on local colour variance: blend freely in
  neutral regions (noise reduction benefit), preserve differences in coloured
  regions (those encode the virtual filter response).
- The output is a single improved luminance estimate, not an RGB triplet.
- Edge direction is detected from same-channel gradients (2-pixel spacing),
  not from cross-channel colour differences as in standard demosaicing.

#### Level 3 — Frequency-Domain Fusion (Phase 3)

Decompose the Bayer mosaic into spatial frequency bands (wavelet or Laplacian
pyramid):

- **Low frequencies** (large-scale tonal structure): average all channels. This
  gives maximum noise reduction and smooth tonality.
- **High frequencies** (fine detail and texture): use primarily the green channel
  (50% of pixels = highest spatial sampling rate) with edge-aware interpolation.

This gives the best of both worlds: clean low-frequency tonality and sharp
high-frequency detail. It's similar in spirit to how the best colour demosaicing
algorithms work, but optimised for a luminance-only output.


## 4. Output: Linear Monochrome DNG

### DNG File Structure

DNG is an extension of TIFF 6.0. A valid monochrome DNG has a two-IFD structure:

```
┌────────────────────────────────────────┐
│ IFD 0 — Thumbnail / Preview           │
│                                        │
│   NewSubFileType = 1                   │
│   ImageWidth / ImageLength = (small)   │
│   BitsPerSample = 8                    │
│   SamplesPerPixel = 1                  │
│   PhotometricInterpretation = 1        │  ← BlackIsZero (grayscale)
│   Compression = 1 (none) or 7 (JPEG)  │
│                                        │
│   DNGVersion = 1.4.0.0                │
│   DNGBackwardVersion = 1.4.0.0        │
│   UniqueCameraModel = "..."           │
│   SubIFDs = [offset to IFD 1]         │
│                                        │
│   EXIF SubIFD (ISO, exposure, etc.)   │
│                                        │
│   [thumbnail pixel data]               │
├────────────────────────────────────────┤
│ IFD 1 (SubIFD) — Main Image           │
│                                        │
│   NewSubFileType = 0                   │
│   ImageWidth / ImageLength = (full)    │
│   BitsPerSample = 16                   │  ← 16-bit unsigned integer
│   SamplesPerPixel = 1                  │
│   PhotometricInterpretation = 1        │  ← BlackIsZero (grayscale)
│   Compression = 1 (none) or 8 (deflate)│
│                                        │
│   [full resolution monochrome data]    │
└────────────────────────────────────────┘
```

### Key DNG Tags

| Tag | ID | Value | Notes |
|-----|----|-------|-------|
| DNGVersion | 0xC612 | 1.4.0.0 | Minimum for good compatibility |
| DNGBackwardVersion | 0xC613 | 1.4.0.0 | Readers must support at least this |
| UniqueCameraModel | 0xC614 | Original camera model | From LibRaw metadata |
| NewSubFileType | 0x00FE | 0 (main) or 1 (thumbnail) | Identifies IFD purpose |
| PhotometricInterpretation | 0x0106 | 1 (BlackIsZero) | Grayscale image |
| SamplesPerPixel | 0x0115 | 1 | Single channel |
| BitsPerSample | 0x0102 | 16 | 16-bit unsigned |
| Compression | 0x0103 | 1 (none) or 8 (deflate) | Uncompressed for simplicity |
| Orientation | 0x0112 | From original EXIF | Preserve rotation |

**Output parameters:**
- `--clip clamp` (default): pixels exceeding white level after normalisation
  are hard-clipped to the maximum value.
- `--clip scale`: the entire image is scaled so that the brightest pixel
  maps to the maximum output value. Preserves highlight detail but reduces
  overall output level.
- `--output-bits 16` (default): 16-bit unsigned integer (0–65535). Standard
  for linear DNG.
- `--output-bits 8`: 8-bit output. Useful for quick previews, not for
  production work.

**What we do NOT need** (because it's monochrome, not raw mosaic):
- No `CFAPattern` or `CFARepeatPatternDim`
- No `ColorMatrix1/2` (no colour space conversion needed)
- No `AsShotNeutral` or `AsShotWhiteXY`
- No `BayerGreenSplit`

### EXIF Preservation

Copy key EXIF tags from the original RAW to the output DNG using **exiv2**:
- Camera make/model
- ISO, shutter speed, aperture, focal length
- Date/time of capture
- Lens model
- GPS data (if present)

This ensures darktable can still use camera-specific noise profiles and lens
correction data.

### How Darktable Handles This

When darktable opens a monochrome DNG (`SamplesPerPixel=1`,
`PhotometricInterpretation=1`):
- It auto-detects it as monochrome
- Demosaic module is disabled (nothing to demosaic)
- White balance module is disabled (single channel)
- Colour calibration is disabled
- Flags the image with `darktable|mode|monochrome` tag
- All luminance-based modules work normally: exposure, filmic/sigmoid, tone
  equaliser, local contrast, noise reduction (using camera's ISO profile),
  sharpening, etc.


## 5. Dependencies

| Library | Purpose | License | Notes |
|---------|---------|---------|-------|
| **LibRaw** | RAW file reading | LGPL 2.1 / CDDL | Supports 1000+ cameras. C++ API. |
| **libtiff** | DNG/TIFF writing | MIT-like | Supports DNG tags natively. Mature, universal. |
| **exiv2** | EXIF metadata copy | GPL 2+ | Read EXIF from source RAW, write to output DNG. |

**Build requirements:**
- C++17 compiler (GCC 10+, Clang 12+)
- CMake 3.16+
- pkg-config (for library discovery)

**Optional future dependencies:**
- Vulkan SDK (for GPU compute shaders in later phases)
- OpenMP (for CPU parallelism as an intermediate step)


## 6. CLI Interface

### Basic Usage

```bash
# Default: neutral filter, 16-bit, camera white balance
raw-mono input.ARW -o output.dng

# Short form (output name auto-generated)
raw-mono input.ARW
# → produces input_mono.dng

# With a virtual colour filter preset
raw-mono input.ARW -o output.dng --filter red
raw-mono input.ARW -o output.dng --filter orange
raw-mono input.ARW -o output.dng --filter yellow
raw-mono input.ARW -o output.dng --filter green
raw-mono input.ARW -o output.dng --filter blue

# Custom channel weights (R,G,B)
raw-mono input.ARW -o output.dng --weights 1.5,1.0,0.4

# Use daylight white balance instead of camera WB
raw-mono input.ARW -o output.dng --wb daylight

# Batch processing
raw-mono *.ARW --outdir ./mono/

# Info: show RAW metadata without converting
raw-mono --info input.ARW

# List available filter presets
raw-mono --list-filters
```

### Full CLI Options

```
raw-mono [OPTIONS] <input-file(s)>

INPUT:
  <input-file(s)>            One or more RAW files (any format LibRaw supports)

OUTPUT:
  -o, --output <path>        Output DNG path (single file mode)
  --outdir <dir>             Output directory (batch mode)
  --suffix <str>             Suffix for auto-named files (default: "_mono")

BLACK LEVEL:
  --black-level <value>      Override global black level (default: auto from camera)
  --black-level-ch <R,G,B,G2> Override per-channel black levels

WHITE BALANCE / NORMALISATION:
  --wb <mode>                White balance source: camera (default) | daylight | none
  --wb-multipliers <R,G,B,G2> Custom WB multipliers (overrides --wb)
  --normalise-method <method> Channel normalisation: min (default) | green

CONVERSION:
  --filter <name>            Virtual colour filter preset
                             (neutral|yellow|orange|red|green|blue|ir)
  --weights <R,G,B>          Custom channel weights (comma-separated floats)
  --no-defect-correction     Skip hot/dead pixel correction
  --anti-grid <strength>     Bayer grid suppression: 0.0 (off) to 1.0 (full)
                             Default: 0.3
  --anti-grid-kernel <size>  Anti-grid filter kernel: 3 (default) | 5
  --anti-grid-weights <c,s,x> Anti-grid kernel weights: centre, same-channel,
                             cross-channel (default: 0.50,0.15,0.05)
  --clip <mode>              Highlight clipping: clamp (default) | scale

OUTPUT:
  --output-bits <n>          Output bit depth: 16 (default) | 8

METADATA:
  --info                     Print RAW metadata and exit (no conversion)
  --list-filters             List available filter presets and exit

GENERAL:
  -v, --verbose              Verbose output
  -q, --quiet                Suppress all output except errors
  -h, --help                 Show help
  --version                  Show version
```


## 7. Project Structure

```
raw_monochrome/
├── PLAN.md                  # This document
├── CMakeLists.txt           # Build configuration
├── src/
│   ├── main.cpp             # CLI entry point, argument parsing
│   ├── raw_import.h/.cpp    # Stage 1: LibRaw wrapper
│   ├── defect.h/.cpp        # Stage 2: Hot/dead pixel correction
│   ├── pipeline.h/.cpp      # Stages 3-7: The processing pipeline
│   ├── bayer_to_mono.h/.cpp # Stage 7: The core conversion algorithm
│   ├── dng_writer.h/.cpp    # DNG output via libtiff
│   └── metadata.h/.cpp      # EXIF copying via exiv2
├── include/
│   └── raw_mono/
│       └── filters.h        # Virtual colour filter presets
├── test/
│   ├── test_pipeline.cpp    # Unit tests for pipeline stages
│   └── samples/             # Sample RAW files for testing
└── doc/
    └── filters.md           # Documentation of filter presets
```


## 8. Implementation Roadmap

### Principles

- **All tasks are independent.** Any task below can be implemented in any order
  unless it explicitly depends on another. Two tracks exist: "upstream" (stages
  1–7, RAW → MonoImage) and "JPEG pipeline" (scene-referred and display-referred
  processing → JPEG). They can be mixed and matched freely.
- **Priority groups signal impact, not ordering.** Priority 1 items deliver
  the biggest quality improvements — they exploit sensor information that
  conventional tools discard. But any task from any group can be picked up
  at any time.
- **Detailed JPEG pipeline design** is in `doc/JPEG_PIPELINE_PLAN.md`.
- **JPEG pipeline research** (film stocks, camera approaches, algorithms) is in
  `doc/JPEG_PIPELINE_RESEARCH.md`.

### Completed

- [x] Project setup (CMake, dependencies)
- [x] Stage 1: RAW import via LibRaw (unpack + metadata extraction)
- [x] Stage 3: Black level subtraction
- [x] Stage 4: Linearisation
- [x] Stage 5: Channel normalisation (camera WB)
- [x] Stage 6: Virtual colour filter (neutral + 6 presets)
- [x] Stage 7: Bayer-to-mono Level 1 (direct readout + light anti-grid filter)
- [x] DNG writer: write valid monochrome Linear DNG via libtiff
- [x] EXIF: copy basic metadata via exiv2
- [x] CLI: basic argument parsing, single-file conversion
- [x] JPEG pipeline: tone curve + sRGB gamma + JPEG writer (libjpeg-turbo)
- [x] JPEG pipeline: local contrast / clarity (large-radius USM)

### Priority 1 — Core Quality (Information Extraction)

These are the features that make this tool genuinely superior. Each one exploits
information that conventional colour-then-desaturate pipelines discard.

- [x] **Stage 7 Level 2: Adaptive local fusion** — the single biggest quality
  jump. Neutral areas: average all 4 Bayer samples per 2×2 block for ~2×
  noise reduction (better than a native mono sensor). Coloured edges:
  edge-directed interpolation to suppress grid artifacts while preserving
  detail. See §3.7 Level 2 for algorithm. CLI: `--fusion direct|adaptive`.
- [ ] **Highlight recovery** — cross-channel Bayer reconstruction for clipped
  pixels. When one channel saturates, unclipped channels at adjacent positions
  still have valid luminance measurements. Unique advantage: neither native
  mono sensors nor colour-desaturate pipelines can do this.
- [ ] **Per-channel noise variance equalisation** — after WB normalisation,
  amplified channels carry proportionally more noise, creating a Bayer-pattern
  noise texture invisible in colour but visible in monochrome. Lightweight
  per-channel attenuation (not full denoising) to equalise noise floor.
  Only we can fix this — downstream tools don't know the CFA layout.
- [ ] **Stage 2: Hot/dead pixel correction** — defect correction in the Bayer
  domain (comparing against same-channel neighbours) is strictly more correct
  than post-conversion correction.

### Priority 2 — Upstream Refinements

Further upstream improvements. Lower urgency but still benefit core quality.

- [ ] Row/column banding correction
- [ ] Stage 7 Level 3: Frequency-domain fusion
- [ ] Virtual colour filter preset tuning (against real images)
- [ ] Pre-output noise reduction (wavelet-based, single channel)
- [ ] Support for X-Trans sensors (Fujifilm)
- [ ] Support for CFA-removed (monochrome-converted) cameras
- [ ] Camera-specific tuning profiles

### Priority 3 — JPEG Pipeline & Convenience

Delivery mechanism. Useful but doesn't improve core information extraction.

JPEG artistic controls (each adds one visual knob, any order):

- [ ] Exposure compensation (linear multiply, pre-tone-curve)
- [ ] Auto levels (histogram-based black/white point stretch)
- [ ] Creative sharpening (USM with threshold) — needs Gaussian blur utility
- [ ] Film grain (noise + blur + luminance modulation) — needs Gaussian blur utility
- [ ] Vignette (radial falloff)
- [ ] Highlight / shadow recovery (Gaussian-masked local adjustment)
- [ ] Capture sharpening (USM on linear data, before tone curve)
- [ ] Tone curve controls (contrast, black/white point, toe/shoulder parameters)
- [ ] EXIF copying to JPEG

JPEG presets & batch:

- [ ] Film simulation presets (built-in definitions + `--preset` CLI)
- [ ] Resize (Lanczos-3 downsampling, `--resize WxH`)
- [ ] Output sharpening (USM after resize)
- [ ] Batch processing (`--outdir`, `--parallel`)
- [ ] JSON preset loading (`--preset-file`)
- [ ] Preset tuning against real film scans and camera JPEGs

### Priority 4 — Infrastructure

- [ ] Comprehensive EXIF copying (GPS, XMP, IPTC, lens data)
- [ ] Embedded thumbnail in DNG
- [ ] GPU compute shaders (Vulkan)
- [ ] GUI (optional)


## 9. Key Design Decisions

### Why Linear DNG and not TIFF?

- DNG carries camera metadata in a standardised way that darktable understands
- darktable auto-detects monochrome DNG and adjusts its module stack
- A plain TIFF would lose the camera identity, breaking noise profiling and lens
  correction
- DNG is an open format (Adobe, but no licensing restrictions)

### Why not output a mosaic DNG with monochrome metadata hints?

- darktable's "passthrough (monochrome)" demosaic is designed for CFA-removed
  cameras. It just sets R=G=B at each pixel — no gain normalisation, no virtual
  filter.
- Our value is in the intelligent channel normalisation and fusion. That must
  happen in our tool, and the result is a demosaiced (linear) image.
- A linear DNG is the correct container for "partially processed but still
  scene-referred linear data."

### Why 32-bit float internal, 16-bit integer output?

- 32-bit float throughout the pipeline avoids quantisation errors during
  multi-step processing (especially the multiply-heavy normalisation/weighting).
- 16-bit unsigned integer output (0-65535) is the standard for linear DNG and
  is universally supported. The quantisation at output is negligible for 14-bit
  sensor data.
- EXR (32-bit float) output can be added later for maximum fidelity.

### Why exiv2 for metadata instead of just libtiff?

- libtiff can write basic TIFF/DNG tags, but camera-specific EXIF (MakerNote,
  lens info, GPS, etc.) is complex.
- exiv2 can read the full EXIF/XMP/IPTC block from the source RAW and write it
  to the output DNG in one operation, preserving everything.

### Virtual colour filter: why apply before Bayer-to-mono, not after?

- After mono conversion, all channel information is lost — you can't recover
  "what was the red channel's contribution."
- Applying the filter in the Bayer domain means each pixel is weighted according
  to both its channel identity and the user's filter preference. This is physically
  analogous to how a real glass filter works: it attenuates light *before* it
  hits the (monochrome) film.


## 10. References

### Software References

- [AccuRaw Monochrome](https://www.mcguffogco.com/accurawmonochromemac) — the
  closest existing product to what we're building; monochrome-optimised demosaic
- [Monochrome2DNG (FastRawViewer)](https://www.fastrawviewer.com/Monochrome2DNG) —
  converts CFA-removed camera RAWs to true monochrome DNG
- [darktable](https://docs.darktable.org/usermanual/development/en/guides-tutorials/monochrome/) —
  monochrome workflow documentation
- [darktable demosaic module](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/demosaic/) —
  passthrough monochrome mode
- [darktable sigmoid module](https://docs.darktable.org/usermanual/4.6/en/module-reference/processing-modules/sigmoid/) —
  scene-referred tone mapping
- [RawTherapee toolchain pipeline](https://rawpedia.rawtherapee.com/Toolchain_Pipeline) —
  reference processing order
- [makeDNG](https://github.com/ifb/makeDNG) — reference for writing DNG files
  with libtiff

### Library Documentation

- [LibRaw C++ API](https://www.libraw.org/docs/API-CXX.html)
- [LibRaw data structures](https://www.libraw.org/docs/API-datastruct-eng.html)
- [LibRaw: order of operations](https://www.libraw.org/node/2514)
- [libtiff documentation](https://libtiff.gitlab.io/libtiff/libtiff.html)
- [exiv2](https://exiv2.org/)

### Technical References

- [LibRaw: decoding RAW without Bayer interpolation](https://www.libraw.org/node/1993) —
  discussion of approaches for greyscale from Bayer data
- [darktable: bypassing demosaicing without Bayer filter](https://discuss.pixls.us/t/by-passing-demosaicing-when-no-bayer-filter/25736) —
  technical discussion of monochrome sensor handling
- [Monochrome processing (MaxMax)](https://maxmax.com/faq/camera-tech/monochrome-processing) —
  technical details on monochrome-specific RAW processing
- [DNG Specification 1.6.0.0](https://paulbourke.net/dataformats/dng/dng_spec_1_6_0_0.pdf)
- [Megapixels 2.0: DNG exporting](https://blog.brixit.nl/megapixels-2-0-dng-exporting/) —
  practical guide to writing DNG with libtiff
- [DNG minimum required tags (Adobe forum)](https://community.adobe.com/t5/camera-raw-discussions/what-are-the-minimum-required-tags-for-a-dng-file/m-p/8962268)

### Academic / Algorithm References

- [Stanford CS448A: Post-processing pipeline](https://graphics.stanford.edu/courses/cs448a-10/post-processing-21jan10-opt.pdf) —
  ISP pipeline lecture notes
- [Tone mapping survey (Cambridge)](https://www.cl.cam.ac.uk/~rkm38/pdfs/eilertsen2017tmo_star.pdf) —
  comparative review of tone mapping operators
- [Realistic Film Grain Rendering (IPOL)](https://www.ipol.im/pub/art/2017/192/article_lr.pdf) —
  physically-based grain synthesis
- [Stochastic grain synthesis from crystallographic simulation](https://eng.aurelienpierre.com/2023/07/stochastic-photographic-grain-synthesis-from-crystallographic-structure-simulation/) —
  Aurélien Pierre's approach (darktable developer)
- [Bayer filter and resolution (DPReview)](https://www.dpreview.com/articles/3560214217/resolution-aliasing-and-light-loss-why-we-love-bryce-bayers-baby-anyway) —
  technical analysis of Bayer sampling
- [Zone System (Wikipedia)](https://en.wikipedia.org/wiki/Zone_System) —
  Ansel Adams' tonal control framework
