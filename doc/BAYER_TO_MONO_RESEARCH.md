# Bayer-to-Monochrome Conversion: Prior Art & Research

Research into existing literature, implementations, and theory supporting
the adaptive Bayer-to-monochrome fusion approach used in raw-mono (PLAN.md
§3.7, Stages 7 Level 1–3).

## Table of Contents

1. [Theoretical Foundations](#1-theoretical-foundations)
2. [Existing Implementations](#2-existing-implementations)
3. [Edge-Directed & Adaptive Demosaicing](#3-edge-directed--adaptive-demosaicing)
4. [Noise Advantage Analysis](#4-noise-advantage-analysis)
5. [Related Work: RGBW Sensors & Pansharpening](#5-related-work-rgbw-sensors--pansharpening)
6. [Patents](#6-patents)
7. [Novelty Assessment](#7-novelty-assessment)
8. [References](#8-references)

---

## 1. Theoretical Foundations

### Alleysson, Susstrunk & Herault (2002, 2005)

**The key framework.** A Bayer CFA mosaic image can be mathematically decomposed
into a full-resolution baseband luminance component plus two subsampled
chrominance components modulated at Nyquist frequencies:

```
I_CFA(x,y) = L(x,y) + C1(x,y)*cos(pi*x) + C2(x,y)*cos(pi*y) + ...
```

Where:
- **L = 0.25R + 0.5G + 0.25B** — full spatial resolution, baseband
- **C1, C2** — colour-difference signals, subsampled, modulated to Nyquist

Demosaicing becomes a frequency-domain separation problem. The luminance
component exists at full sensor resolution without any interpolation.

**Implication for raw-mono:** In neutral/achromatic regions, C1 and C2 vanish
completely and the CFA data *is* the luminance image at full resolution. The
chrominance components only corrupt the luminance estimate at edges of strongly
coloured objects — which is precisely where adaptive fusion (Level 2) switches
strategy.

Papers:
- "Color Demosaicing by Estimating Luminance and Opponent Chromatic Signals
  in the Fourier Domain" (CIC 2002)
- "Linear Demosaicing Inspired by the Human Visual System" (IEEE TIP,
  Vol. 14, No. 4, April 2005, pp. 439–449)

### Dubois (2005)

Independent Fourier-domain derivation confirming Alleysson's result. The Bayer
CFA spectrum contains four components at distinct frequency locations:

- **(0, 0):** `(F(R) + 2F(G) + F(B)) / 4` — the luminance
- **(0.5, 0), (0, 0.5), (0.5, 0.5):** modulated chrominance components

Proposes adaptive filters whose bandwidth depends on local spectral overlap
between luminance and chrominance — wider filter (more averaging) in neutral
areas, narrower in coloured areas.

Paper: "Frequency-Domain Methods for Demosaicking of Bayer-Sampled Color
Images" (IEEE Signal Processing Letters, Vol. 12, No. 12, Nov 2005, pp. 847–850)

### "Strolls with my Dog" Blog — CFA Luminance MTF Analysis

Technical photography blog with detailed MTF analysis showing that the
baseband luminance from a Bayer sensor has Nyquist frequency equal to that
of a monochrome sensor of the same pixel pitch — i.e., **no resolution loss**
for luminance content.

The combined system MTF is:

```
System_MTF = 0.25 * MTF_R + 0.50 * MTF_G + 0.25 * MTF_B
```

These are exactly the coefficients from the Alleysson/Dubois luminance formula.

Key observation: for a neutral subject (R = G = B after white balance), both
chrominance components vanish, yielding "the least corrupted luminance
information" — equivalent to a native monochrome sensor.

Articles:
- "Bayer CFA Effect on Sharpness"
- "Combining Bayer CFA MTF Curves — I & II"
- "System MTF from Bayer Sensors"

Site: strollswithmydog.com

---

## 2. Existing Implementations

### darktable PR #4816 (2020) — The Most Directly Relevant Prior Art

**Author:** Jens Hanno Schwalm. **Never merged.**

Attempted Bayer-to-monochrome conversion using weighted 2×2 block averaging
with multiple filter modes (luminance weights, yellow filter, red filter,
equal weights). Essentially the same approach as raw-mono Level 1.

**Why it failed:** Reviewer Aurelien Pierre identified staircasing/zipper
artifacts on diagonal edges, caused by the simple local average not accounting
for spatial shifts between R, G, B photosites:

> "That's typical aliasing due to the fact that your simple local average
> doesn't take spatial photosites sparsity into account. So you have a
> spatial shift of 1px on your R and B signal, and 0.5px on your G signal."

GrahamByrnes noted that proper demosaicing should "use the sampling frequency
defined by the full grid to reconstruct luminance."

**Critical observation** from the PR author: *"Unfortunately I still could not
find any paper about the quality of 'reconstruction' for the available algos
if only being interested in lightness and not colour."*

**Implication:** Confirms Level 1 limitations and motivates Level 2 adaptive
fusion. The artifacts described are exactly what adaptive fusion addresses.

Source: github.com/darktable-org/darktable/pull/4816

### RawTherapee "Mono" Demosaic

**A trivial passthrough, not an algorithm.** The entire implementation:

```cpp
// nodemosaic(bw=true) in rtengine/demosaic_algos.cc
for (int i = 0; i < H; i++)
    for (int j = 0; j < W; j++)
        red[i][j] = green[i][j] = blue[i][j] = rawData[i][j];
```

Every pixel's raw value is copied identically into R, G, and B. No
interpolation, no neighbour averaging, no fusion.

Upstream, `scaleColors()` applies per-channel black subtraction and scaling
but **skips white balance multipliers** in mono mode. Each channel is scaled
to 0–65535 based only on its own black/white levels.

Designed exclusively for CFA-removed cameras or native monochrome sensors
(Leica Monochrom, Phase One IQ260 Achromatic). The RawPedia docs state:
*"Only useful for users of monochrome cameras, or cameras with the color
filter array removed."*

On a normal Bayer sensor, produces a visible grid/maze pattern because R and B
pixels have different spectral sensitivity from G and without WB gain
correction they end up at systematically different brightness levels. Users on
pixls.us forums have reported this.

**Implication:** RawTherapee doesn't attempt the Bayer-to-monochrome problem
at all. The "Mono" mode is a "do nothing" pass for sensors that don't need
demosaicing.

Sources:
- github.com/Beep6581/RawTherapee — `rtengine/demosaic_algos.cc`,
  `rtengine/rawimagesource.cc`
- rawpedia.rawtherapee.com/Demosaicing
- discuss.pixls.us — multiple threads on mono demosaic artifacts

### FastRawViewer Monochrome2DNG

Converts RAW files from CFA-removed cameras to monochrome DNG. Includes
"automatic mosaic pattern suppression" for residual CFA patterns. Algorithm
details not publicly documented. Likely a similar passthrough with optional
notch filtering.

### Jim Kasson Blog — "Color Photography Without Demosaicing" (~2019)

Takes each 2×2 Bayer block, averages two greens, keeps R and B → one output
pixel per 2×2 block. Resolution drops to 1/4 (e.g. 50MP → 12.5MP).

Noise findings:
- Averaging two greens: ~0.7× photon luminance noise (the √2 factor)
- But conventional demosaic + downsampling to same 1/4 resolution gives
  half the noise — because interpolation uses more neighbouring data

Noted in passing that the approach "might be more interesting for a monochrome
image." This is a half-resolution approach, unlike raw-mono which targets full
resolution output.

Site: blog.kasson.com — "Color Photography Without Demosaicing" series

### LibRaw Forum Discussion

Developer (lexa): "demosaic (i.e. recovering of missing color values), then
RGB→grayscale conversion looks like the only way to go."

Contributor (mact) disagreed for B&W subjects: "within your specific setup,
you can actually skip the color interpolation/demosaicing step" and get "more
fine detail than any RGB interpolation."

Source: libraw.org/node/1993

---

## 3. Edge-Directed & Adaptive Demosaicing

These are colour demosaicing algorithms whose techniques are directly
applicable to the edge-directed interpolation step in Level 2.

### Hirakawa & Parks (2005) — Adaptive Homogeneity-Directed

Uses a homogeneity metric to choose interpolation direction. Interpolates
horizontally and vertically, then selects the direction with fewer colour
artifacts via a homogeneity map.

The homogeneity metric is conceptually similar to the `var_between / var_within`
ratio — it measures local consistency to decide interpolation direction.

Paper: "Adaptive Homogeneity-Directed Demosaicing Algorithm" (IEEE TIP,
Vol. 14, No. 3, 2005)

### Edge Adaptive Color Demosaicking (2010)

Classifies regions into edge, edge pattern, and flat regions. Estimates edge
direction using spatial correlation on the Bayer colour difference plane
within a 7×7 window.

The region classification (flat / edge / edge pattern) maps directly to the
colour_ratio metric: flat = low ratio = average all; edge = high ratio =
edge-directed interpolation.

Paper: "Edge Adaptive Color Demosaicking Based on the Spatial Correlation of
the Bayer Color Difference" (EURASIP Journal on Image and Video Processing,
2010)

### AMaZE and RCD

The two algorithms explicitly referenced in PLAN.md Level 2 as sources for
edge-directed techniques. Both solve the problem of "interpolate along edges,
never across them" — the same principle needed for artifact-free luminance
fusion in coloured regions.

---

## 4. Noise Advantage Analysis

### Theoretical Basis

When N pixels are averaged:
- Signal increases by factor N
- Noise increases by factor √N (quadrature addition)
- **SNR improvement = √N**

For 2×2 Bayer block averaging: √4 = **2× SNR improvement** per output pixel.

### Caveats for Bayer-to-Mono

- Different CFA filters have different spectral sensitivities → they don't
  measure identical signals
- After WB gain normalisation, amplified channels (typically R, B) carry more
  noise than G
- In strongly coloured regions, averaging R/G/B blurs real spectral differences

### Neutral vs. Coloured Areas

In neutral/achromatic areas, all 4 Bayer samples measure approximately the
same luminance signal (after WB normalisation), so the √4 = 2× noise advantage
is real. This is **better than a native monochrome sensor** which has only 1
sample per pixel (though the mono sensor collects ~1–2 stops more light per
pixel due to no CFA absorption).

In strongly coloured areas, the advantage diminishes because channels carry
genuinely different signals.

### Monochrome Sensor Comparison

| Property | Native mono sensor | Bayer-to-mono (adaptive) |
|----------|-------------------|-------------------------|
| Light per pixel | 1–2 stops more (no filter) | Less (CFA absorption) |
| Spatial resolution | Full | Full (with proper fusion) |
| Noise per pixel | 1 sample | Up to 4 samples (neutral areas) |
| Colour artifacts | None | Require adaptive handling |
| Spectral control | None (broadband only) | Virtual colour filter possible |

Net: for a given output pixel in neutral areas, the Bayer sensor can approach
or match a mono sensor's noise performance through intelligent fusion, and
offers spectral control the mono sensor cannot provide.

---

## 5. Related Work: RGBW Sensors & Pansharpening

### RGBW CFA Demosaicing via Pansharpening

RGBW sensors have broadband "White" (panchromatic) pixels alongside R, G, B.
The demosaicing problem is solved by treating the W channel as a high-resolution
luminance guide (analogous to satellite pansharpening).

This is the inverse of the raw-mono problem but the maths is closely related.
The pansharpening algorithms (IHS substitution, Brovey transform, wavelet-based
fusion) are directly applicable to Level 3 frequency-domain fusion.

Paper: "Sensitivity and Resolution Improvement in RGBW Color Filter Array
Sensor" (Sensors, Vol. 18, No. 5, 2018)

### Multiresolution Channel Fusion

Wu & Toet (2014): decompose RGB into Laplacian pyramids, weight at each scale
using visual quality metrics, fuse into grayscale. While this operates on
demosaiced images, the multiresolution approach maps to PLAN.md Level 3: at
coarse scales average all channels (noise reduction), at fine scales use
edge-directed weights (detail preservation).

Paper: "Color-to-grayscale conversion through weighted multiresolution channel
fusion" (J. Electronic Imaging, Vol. 23, No. 4, 2014)

---

## 6. Patents

### US20150146037A1 — Imaging Systems with Broadband Image Pixels

Describes the conventional Bayer-to-grayscale pipeline as "three separate
demosaicking operations on red, green, and blue image signals and a subsequent
weighted sum." Proposes replacing some Bayer pixels with broadband pixels to
generate monochrome "without demosaicking narrowband image signals."

Acknowledges the inefficiency of demosaic-then-desaturate — the same problem
raw-mono solves with software rather than hardware.

### EP2550808A2 — Robust CFA Information Extraction

Uses a generalized inverse of the colour transformation in spatial and Fourier
domains. Includes an adaptive colour space method that "dynamically selects
optimal colour spaces for different image neighbourhoods." Focused on
full-colour reconstruction.

---

## 7. Novelty Assessment

### What exists in the literature

- **Full-resolution luminance exists in CFA data** — proven by Alleysson (2005)
  and Dubois (2005)
- **Simple 2×2 averaging produces artifacts** — confirmed by darktable PR #4816
- **Edge-directed adaptive demosaicing** — extensive literature (Hirakawa-Parks,
  AMaZE, RCD, etc.) but all focused on colour reconstruction
- **Variance-based local adaptation** — common technique in image processing
  (Otsu's method, Fisher's discriminant, ANOVA F-ratio)

### What appears to be novel in raw-mono

The specific combination:
1. CFA luminance extraction (not full-colour reconstruction)
2. Adaptive variance-based colour metric (`var_between / var_within`) to
   classify local content
3. Edge-directed fusion specifically optimised for monochrome output
4. Per-pixel blending between noise-reducing averaging (neutral areas) and
   artifact-suppressing edge-directed interpolation (coloured areas)

No published paper was found that combines all of these for a monochrome-only
output. The darktable PR author explicitly noted the absence of such work.

The `var_between / var_within` ratio is mathematically equivalent to an ANOVA
F-ratio / Fisher's Linear Discriminant, and parallels exist in adaptive
demosaicing, but none applied to the monochrome-specific case.

---

## 8. References

### Papers

1. Alleysson, D., Susstrunk, S., Herault, J. "Linear Demosaicing Inspired by
   the Human Visual System." IEEE TIP, Vol. 14, No. 4, 2005, pp. 439–449.
2. Dubois, E. "Frequency-Domain Methods for Demosaicking of Bayer-Sampled
   Color Images." IEEE SPL, Vol. 12, No. 12, 2005, pp. 847–850.
3. Hirakawa, K., Parks, T. "Adaptive Homogeneity-Directed Demosaicing
   Algorithm." IEEE TIP, Vol. 14, No. 3, 2005.
4. "Edge Adaptive Color Demosaicking Based on the Spatial Correlation of the
   Bayer Color Difference." EURASIP J. Image Video Processing, 2010.
5. Wu, L., Toet, A. "Color-to-grayscale conversion through weighted
   multiresolution channel fusion." J. Electronic Imaging, Vol. 23, No. 4,
   2014.
6. "Sensitivity and Resolution Improvement in RGBW Color Filter Array Sensor."
   Sensors, Vol. 18, No. 5, 2018.

### Web Sources

7. "Strolls with my Dog" — Bayer CFA MTF analysis.
   strollswithmydog.com
8. darktable PR #4816 — Bayer-to-monochrome demosaic attempt.
   github.com/darktable-org/darktable/pull/4816
9. RawTherapee mono demosaic source.
   github.com/Beep6581/RawTherapee — rtengine/demosaic_algos.cc
10. Kasson, J. "Color Photography Without Demosaicing."
    blog.kasson.com
11. LibRaw forum discussion on monochrome extraction.
    libraw.org/node/1993
12. pixls.us — multiple threads on mono demosaic in RT and darktable.

### Patents

13. US20150146037A1 — Imaging Systems with Broadband Image Pixels.
14. EP2550808A2 — Robust and Flexible Extraction of Image Information Using CFAs.
