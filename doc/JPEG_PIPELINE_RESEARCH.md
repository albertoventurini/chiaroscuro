# Monochrome JPEG Pipeline: Research & Design

## Table of Contents

1. [What Makes Great Monochrome Images](#1-what-makes-great-monochrome-images)
2. [The Masters and Their Techniques](#2-the-masters-and-their-techniques)
3. [Film Stocks: Technical Profiles](#3-film-stocks-technical-profiles)
4. [Camera Manufacturer Approaches](#4-camera-manufacturer-approaches)
5. [Pipeline Modules](#5-pipeline-modules)
6. [Film Simulation Presets](#6-film-simulation-presets)
7. [Proposed Pipeline Architecture](#7-proposed-pipeline-architecture)
8. [Implementation Notes](#8-implementation-notes)
9. [References](#9-references)

---

## 1. What Makes Great Monochrome Images

### The Zone System (Ansel Adams & Fred Archer, ~1940)

The Zone System divides the tonal range into 11 zones (0–X), each one stop apart:

| Zone | Description | ~8-bit value |
|------|-------------|-------------|
| 0 | Pure black, no detail | 0 |
| I | Near-black, slight tonality | ~13 |
| II | Textured black, first hint of detail | ~26 |
| III | Dark tones with full texture (shadow detail zone) | ~38 |
| IV | Dark middle grey, open shadow | ~64 |
| V | Middle grey (18% reflectance, meter calibration) | ~128 |
| VI | Light middle grey, average Caucasian skin | ~160 |
| VII | Light grey with full texture | ~192 |
| VIII | Lightest tone with texture | ~224 |
| IX | Near-white, slight tonality | ~242 |
| X | Pure white, specular highlights | 255 |

The **textural range** (Zones II–VIII) is where meaningful detail lives. A "full-range"
print that pops has data spanning Zones I–IX with the majority of subject matter in III–VII.

**Key principle — expose for shadows, develop for highlights (film):**
- Exposure controls shadow densities on the negative.
- Development time controls highlight densities (steeper curve = more contrast = N+).
- N- contraction compresses a high-contrast scene; N+ expansion stretches a flat one.

**Digital inversion:** For digital sensors, expose for highlights (ETTR), develop
(process) for shadows.

### The Six Pillars of a Great B&W Image

1. **Full tonal range.** True blacks (~7-12 on 0-255), true whites (~243-250), and a
   rich distribution of greys. Not necessarily a flat histogram — the distribution
   should serve the mood.

2. **Deep blacks (Dmax).** The deepest black the medium can produce. In the darkroom,
   fibre-based baryta paper + selenium toning maximises Dmax. Digitally, ensure the
   black point is set properly and the output medium can reproduce it.

3. **Clean whites.** Luminous without being dead. Zone IX — "slight tonality but no
   real texture." Highlights should feel like light, not like clipping.

4. **Local contrast / micro-contrast.** This is the "secret sauce" that makes images
   pop. Global contrast is the overall range; local contrast is the contrast between
   adjacent tonal areas at a medium spatial scale (20-200 pixels). It gives textures
   and forms a three-dimensional quality. The digital equivalent of film acutance and
   adjacency effects from developers like Rodinal.

5. **Dodging and burning.** Guiding the viewer's eye through selective luminosity
   control. Bright areas attract attention; dark areas recede. Every master printer
   considers this integral to the creative process.

6. **Grain as texture.** Film grain is not noise — it's a spatially structured,
   luminance-dependent texture. Denser in midtones, less visible in deep shadows and
   highlights. When simulated well, it adds physicality and emotional warmth.

### Darkroom-to-Digital Translation

| Darkroom concept | Digital equivalent |
|---|---|
| Paper grade (0-5) | Global contrast curve steepness (S-curve strength) |
| Split-contrast printing (two grades) | Zone-based contrast / parametric curves |
| Dodging / burning | Luminosity masks, radial/gradient filters |
| Developer choice (acutance, grain, contrast) | Sharpening + NR + curve shape combined |
| Selenium toning | Split toning: cool shadows ~280-320°, low sat |
| Sepia toning | Uniform hue 25-40°, moderate saturation |
| N+/N- development | Highlights/shadows sliders, tone curve shape |
| Enlarger type (condenser vs diffusion) | Sharpening approach (aggressive vs smooth) |
| Film choice | Channel mixing + tone curve + grain preset |

---

## 2. The Masters and Their Techniques

### Ansel Adams (1902–1984) — Full-Range Luminosity
- **Technique:** Zone System, pre-visualization, meticulous dodging/burning.
- **Darkroom:** Diffusion enlarger (custom 8x10), electronic metronome for timing,
  variable-contrast paper with split-contrast printing, selenium toning.
- **Signature:** Full tonal range from Zone 0 to Zone X with exquisite detail in
  Zones II–VIII. Deep, luminous prints. Every grey has purpose.
- **Digital translation:** Full-range S-curve, moderate local contrast, careful
  highlight/shadow control. Selenium-like split tone (cool shadows, warm highlights).
- **Moonrise (1941):** Sky burned in for >2 minutes per print; cemetery dodged;
  moon held back — extreme darkroom work to realise the pre-visualised image.

### Sebastião Salgado (b.1944) — Luminous Depth
- **Technique:** Rich, deeply tonal. Worked with master printer Pablo Inirio.
- **Digital workflow:** Captures digitally, converts via DxO FilmPack (Tri-X 400 or
  T-Max 3200 simulations), prints to 4x5 film internegative, then silver gelatin
  print on baryta paper.
- **Signature:** Velvety blacks that are never empty, brilliant highlights with
  texture, extraordinary midtone separation. Painterly luminosity.
- **Digital translation:** Strong S-curve with preserved shadow detail, significant
  local contrast, moderate film grain, deep blacks.

### Fan Ho (1931–2016) — Light and Shadow Drama
- **Technique:** Extreme chiaroscuro. Shot in early morning/late evening Hong Kong.
- **Signature:** Large areas of pure black framing dramatic shafts of light.
  Comfortable with lost shadow detail — the drama comes from selective light.
- **Digital translation:** Aggressive S-curve, crushed shadows, high contrast,
  strong vignetting, careful highlight preservation.

### Daido Moriyama (b.1938) — Are, Bure, Boke
- **Technique:** "Rough, blurred, out of focus." Deliberate rejection of technical
  perfection. High grain, harsh contrast, blurred motion.
- **Signature:** "Soot and chalk" — midtones compressed or eliminated. Images feel
  urgent, gritty, visceral. Grain IS the texture.
- **Digital translation:** Extreme S-curve eliminating midtones, heavy grain (ISO
  1600-3200 equivalent), strong clarity, no shadow recovery.

### Ralph Gibson (b.1939) — Stark Abstraction
- **Technique:** Overexposed + overdeveloped Tri-X, printed on Agfa Brovira grade 4-5.
- **Signature:** Mostly pure black and pure white with sharp transitions. Middle grey
  barely exists. Surreal, fragmentary compositions.
- **Digital translation:** Near-vertical S-curve in midtones. Maximum contrast.

### Josef Koudelka (b.1938) — Raw Graphic Power
- **Technique:** High contrast, extensive darkroom work (possibly using lith/line
  films and internegatives). Shot the 1968 Prague invasion on cinema film ends.
- **Signature:** Economy, raw graininess, powerful compositions. Deep blacks,
  dramatic textures.

### Henri Cartier-Bresson (1908–2004) — The Decisive Moment
- **Technique:** Restrained, documentary tonal rendering. Tri-X / HP5 on Leica.
- **Signature:** Full midrange tonality with moderate contrast. Neither crushed
  blacks nor blown whites. The geometry of the moment matters more than tonal drama.

---

## 3. Film Stocks: Technical Profiles

### Kodak Tri-X 400

The iconic photojournalism film.

| Parameter | Value |
|-----------|-------|
| **Grain type** | Cubic (traditional) |
| **RMS Granularity** | 17 (at D=1.0) |
| **Resolving power** | 50 lp/mm (1000:1), 100 lp/mm (1.6:1) |
| **Curve character** | Classic S-shape with definite shoulder. Toe rolls gently into a moderate straight line; shoulder compresses highlights gracefully |
| **Spectral sensitivity** | Full panchromatic, moderate blue/red balance |
| **Key developers** | D-76 (benchmark), HC-110 (punchy), Rodinal 1:50 (gritty acutance), XTOL (smooth push) |
| **Aesthetic** | Gritty, characterful grain that "looks like photography." Medium contrast that works everywhere — soft light gets punch, hard light retains detail. The default film for street, documentary, and photojournalism |

**Simulation parameters:**
- Channel mix: balanced, perhaps slight blue boost (R:0.28, G:0.58, B:0.14)
- Tone curve: moderate S with definite shoulder rolloff
- Grain: coarse, clumpy cubic structure, RMS ~17
- Push to 1600: steeper curve, increased grain, compressed highlights

### Ilford HP5 Plus 400

| Parameter | Value |
|-----------|-------|
| **Grain type** | Cubic (traditional) |
| **RMS Granularity** | Not published, estimated ~15-16 |
| **Curve character** | Slightly lower contrast than Tri-X. Longer toe, gentler straight-line slope. More exposure latitude |
| **Spectral sensitivity** | Full panchromatic |
| **Key developers** | ID-11/D-76 (smooth), Microphen (push specialist), Rodinal (acutance), Pyrocat-HD (tonal range) |
| **Aesthetic** | Softer, creamier than Tri-X. More forgiving, wider dynamic range. Better shadow detail. Classic British film character. Warmer midtone rendering |

**Simulation parameters:**
- Channel mix: close to standard luminance (R:0.30, G:0.59, B:0.11)
- Tone curve: gentler S than Tri-X, more open shadows, softer shoulder
- Grain: slightly finer and less clumpy than Tri-X

### Fujifilm Neopan Acros 100

| Parameter | Value |
|-----------|-------|
| **Grain type** | "Super Fine-Sigma" crystal technology |
| **RMS Granularity** | 7 |
| **Curve character** | Smooth, long straight line. Excellent reciprocity failure characteristics |
| **Spectral sensitivity** | Panchromatic, tends toward orthopanchromatic (higher blue, lower red). Enhances blue sky luminance relative to red subjects |
| **Key developers** | D-76 (smooth), Rodinal 1:100 stand (beautiful tonality), XTOL (finest grain) |
| **Aesthetic** | Ultra-smooth, creamy tonality. Virtually invisible grain. Luminous, clean highlights. Often described as "three-dimensional" due to micro-contrast |

**Simulation parameters:**
- Channel mix: slight blue emphasis (R:0.24, G:0.60, B:0.16)
- Tone curve: smooth, moderate contrast, long tonal range
- Grain: very fine, uniform, barely visible. RMS ~7

### Kodak T-Max 100 & T-Max 400

| Parameter | T-Max 100 | T-Max 400 |
|-----------|-----------|-----------|
| **Grain type** | Tabular (T-Grain) | Tabular (T-Grain) |
| **RMS Granularity** | 8 | 10 |
| **Resolving power** | 200 lp/mm (1000:1) | 200 lp/mm (1000:1) |
| **Curve character** | Short toe, long straight line, essentially no shoulder (T-Max) | Short toe, long straight line, no shoulder |
| **Aesthetic** | Technical, clean, precise. Wide tonal range. Less "character" than Tri-X but more detail. Sharper | More detail than Tri-X at same speed, noticeably sharper. Retains more shadow and highlight detail |

**Key difference from Tri-X:** T-Max has essentially no shoulder — the curve keeps
climbing, retaining highlight separation where Tri-X would roll off. But Tri-X's
shoulder gives it a "forgiving" quality that photographers love.

**Simulation parameters:**
- Tone curve: steeper straight line, minimal shoulder, more linear response
- Grain: finer, smoother, more uniform (tabular vs cubic)

### Ilford Delta 100 / 400 / 3200

Ilford's tabular-grain line ("Core-Shell Crystal" technology).

| Parameter | Delta 100 | Delta 400 | Delta 3200 |
|-----------|-----------|-----------|------------|
| **Grain** | Very fine, smooth | Fine for speed | Moderate, smooth |
| **Curve** | Long straight line, higher contrast than FP4 | Balanced, good latitude | Very long latitude, pushable to 12500 |
| **Aesthetic** | Modern, precise, excellent detail | Clean, versatile, modern feel | High-speed specialist, good for low light |

### Ilford FP4 Plus 125

| Parameter | Value |
|-----------|-------|
| **Grain type** | Cubic, dual-layer emulsion |
| **Curve character** | Long, moderately steep straight line. Well-defined toe, gradual shoulder. ~8 stops useful range. Remarkable exposure latitude (usable from -2 to +6 EV) |
| **Key developers** | Rodinal 1:50 (considered the best pairing), ID-11, Pyrocat-HD |
| **Aesthetic** | The "reliable workhorse." Long tonality with smooth transitions. Classic grain character without grittiness. Consistently excellent |

### Ilford Pan F Plus 50

| Parameter | Value |
|-----------|-------|
| **Grain** | Ultra-fine, cubic. ~150 lp/mm resolving power |
| **Curve** | Short toe, high native contrast (steep straight line). NOT a low-contrast fine-grain film — it's a fine-grain HIGH-contrast film |
| **Key developers** | Perceptol 1:2-1:3 (tames contrast), Rodinal 1:50 (grain still fine, excellent sharpness) |
| **Aesthetic** | When fine detail and absence of grain are paramount. Mural-quality enlargements. Demands good exposure technique |

### Fomapan 400 Action (Czech Republic)

| Parameter | Value |
|-----------|-------|
| **Grain** | Coarse but characterful, cubic. RMS ~14 estimated |
| **Spectral sensitivity** | **Unique:** Low blue sensitivity, progressively increasing toward red, peaking at ~660nm, near-IR sensitivity to 700nm. Can produce IR-like images with R72 filter |
| **Curve** | Quick contrast build, benefits from pulled development |
| **Aesthetic** | Distinctive "glow" in highlights from halation + unusual spectral response. Skin tones glow luminously. Vintage, artisanal character. Highlights wash out softly |

### Rollei RPX 25 (Agfa Aviphot 80 base)

| Parameter | Value |
|-----------|-------|
| **RMS Granularity** | 8 |
| **Resolving power** | 260 lp/mm (1000:1) — among the highest of any film |
| **Spectral sensitivity** | Extended red (aerial photography heritage) |
| **Aesthetic** | "Surprising absence of grain, surprising detail, rich silvery and creamy images." Super fine grain, dramatic contrast |

### Film Grain Technical Summary

| Film | ISO | RMS | Grain Type | Resolving Power |
|------|-----|-----|------------|----------------|
| Fuji Acros 100 | 100 | 7 | Super Fine-Sigma | — |
| Rollei RPX 100 | 100 | 7 | Cubic | 160 lp/mm |
| Kodak T-Max 100 | 100 | 8 | Tabular | 200 lp/mm |
| Rollei RPX 25 | 25 | 8 | Cubic (Aviphot) | 260 lp/mm |
| Kodak T-Max 400 | 400 | 10 | Tabular | 200 lp/mm |
| Fomapan 100 | 100 | 13.5 | Cubic | 110 lp/mm |
| Rollei RPX 400 | 400 | 14 | Cubic | 110 lp/mm |
| Kodak Tri-X 400 | 400 | 17 | Cubic | 50/100 lp/mm |

### Developer Effects (relevant for simulation presets)

| Developer | Grain Effect | Acutance | Contrast | Character |
|-----------|-------------|----------|----------|-----------|
| D-76 stock | Fine (solvent) | Moderate | Normal | Neutral benchmark |
| D-76 1:1 | Moderate | Good | Normal | Sharper, more bite |
| Rodinal 1:25 | Coarse | Very high | High | Maximum sharpness, gritty |
| Rodinal 1:100 stand | Moderate | Extreme | Compensating | Glow, Mackie lines, huge DR |
| HC-110 dil.B | Moderately fine | Moderate | Normal | Reliable workhorse |
| XTOL stock | Very fine | Good | Compensating | Smoothest grain, speed gain |
| XTOL 1:1 | Fine | Very good | Compensating | Best grain/acutance balance |
| Pyrocat-HD | Fine (stain fills grain) | Very high | Semi-compensating | Legendary tonal separation |

---

## 4. Camera Manufacturer Approaches

### Panasonic L.Monochrome D

The most film-inspired in-camera B&W preset from any manufacturer.

**Tone curve:** Pronounced S-curve. Deep black point (toe clips to true black early),
steeper midtone gradient, boosted highlights with retained detail. Shoulder extends
before rolloff. Emphasises "dimensionality."

**Development:** Panasonic explicitly researched silver halide B&W films and studied
famous B&W photographers' photo collections. The grain algorithm was reverse-engineered
from actual scanned film images.

**Grain simulation:** Three levels mapping to real film speeds:
- Low grain → ~100 ASA film
- Medium grain → ~400 ISO film
- High grain → high-speed film

The grain has randomised crystal structure — "analog-like, natural graininess" with
random grain sizes, not simple Gaussian noise.

**Channel mixing:** Provides Yellow, Orange, Red, Green filter presets.

### Fujifilm ACROS Simulation

The most technically sophisticated in-camera B&W processing.

**Tone curve:** Asymmetric — soft/gentle shadows (preserving detail), "rather hard"
mid-to-highlight gradient. Result: luminous, detailed highlights; smooth, open shadows.
This is the **opposite** of many B&W presets that crush shadows for drama.

**Grain algorithm (key innovation):** Fundamentally different NR algorithm from all
other Fujifilm simulations:
- **Luminance-dependent:** Highlights get extra noise reduction (smooth, like dense
  silver deposits); shadows get less NR (grain visible, like sparse silver).
- **ISO-dependent:** Higher ISO = stronger, more visible grain character, not just
  more noise.
- **Edge-aware:** Additional NR along edges to prevent grain from degrading sharpness.
- Developed "from the core of the image file" — operates early in the ISP pipeline.

**Filter variants:**
- ACROS (no filter) — balanced channel mixing
- ACROS+Ye — subtle sky darkening, improved skin tones
- ACROS+R — dramatic landscape contrast
- ACROS+G — smooth skin, lighter foliage

### Leica M Monochrom (Dedicated Monochrome Sensor)

The "ideal endpoint" that our pipeline tries to approximate computationally.

**Physical advantages of no CFA:**
- Every pixel records full visible spectrum as single luminance value → no interpolation
- ~1 stop better sensitivity (no CFA light loss)
- Finer, more uniform noise pattern (no Bayer-pattern noise)
- ~15 stops dynamic range (60MP BSI CMOS)

**Processing implications:**
- DNG output is natively single-channel (no demosaicing tag needed)
- Files are flat/linear; need significant contrast + clarity + sharpening to "come alive"
- No white balance or colour correction needed

**Relevance:** The M Monochrom proves the concept: native monochrome with no
demosaicing produces superior B&W. Our tool (stages 5-7) computationally approximates
what the M Monochrom achieves physically.

### Ricoh GR III

Four distinct B&W modes with the most granular parameter control:

| Mode | Character | Curve |
|------|-----------|-------|
| Monotone | Neutral, clean | Moderate S |
| Soft Monotone | Dreamy, low-contrast | Lifted shadows, restrained highlights |
| Hard Monotone | IR-like, contrasty | Steep midtones, channel mixing emphasising red |
| Hi-Contrast B&W | Moriyama-like | Extreme S, deep blacks, blown highlights |

**Notable parameters:** Independent Highlight/Shadow contrast, Clarity (large-radius
USM), Shading (vignette), Filter Effect, Grain (4 levels), Toning.

### Nikon Deep Tone Monochrome

Has a **built-in, always-on red filter effect** — channel mixing is R-heavy by default.
Cannot be fully disabled; selecting a different filter replaces rather than stacks.
Produces deep, rich tonal gradation with strong luminance contrast.

### Summary: What Each Manufacturer Prioritises

| Manufacturer | Tone Curve | Grain | Local Contrast | Channel Mixing |
|---|---|---|---|---|
| Fujifilm ACROS | Asymmetric (soft shadow, hard highlight) | Luminance+ISO dependent (best) | Via curve shape | Y/R/G filters |
| Panasonic L.Mono D | Strong S, deep blacks | Scanned-film derived (good) | Via S-curve "dimensionality" | Y/O/R/G filters |
| Leica M Monochrom | Flat RAW (user decides) | Native sensor noise | User's choice | N/A (no CFA) |
| Ricoh GR III | 4 presets (neutral→extreme) | 4 levels | Explicit Clarity slider | Y/O/R/G filters |
| Nikon Deep Tone | Rich S + built-in red filter | None | None | Built-in R filter |
| Sony BW | Moderate, parametric | None | Explicit Clarity | None |
| Canon Mono | Moderate, neutral | None | None | Y/O/R/G filters |
| Olympus MONO1-4 | 4 presets incl. IR sim | 3 levels | None | Y/O/R/G filters |

---

## 5. Pipeline Modules

### Module 1: Exposure Compensation

Linear multiply in scene-referred (linear) space. Should happen early, before
nonlinear operations.

```
pixel = pixel * 2^EV_compensation
```

**Auto-exposure via histogram analysis:**
- Build histogram, find the percentile-based black point (clip darkest 0.1%) and
  white point (clip brightest 0.1%).
- Scale: `output = (input - black_point) / (white_point - black_point)`
- Alternatively, target the median brightness to 50% (more robust for extreme scenes).

**Parameters:** `exposure_ev` (-5.0 to +5.0 EV), `auto_levels` (bool),
`black_clip_percent` (0.01-1.0), `white_clip_percent` (0.01-1.0).

### Module 2: Highlight / Shadow Recovery

Large-radius unsharp mask applied to a luminance mask:

1. Create blurred luminance map (bilateral filter, radius 50-200px).
2. Where blurred luminance is low (shadow regions): lift pixel values.
3. Where blurred luminance is high (highlight regions): compress pixel values.

```
shadow_mask = smoothstep(0, shadow_threshold, 1 - local_avg)
highlight_mask = smoothstep(highlight_threshold, 1, local_avg)
pixel += shadow_amount * shadow_mask * (1 - pixel)   // lift toward white
pixel *= (1 - highlight_amount * highlight_mask)       // compress toward black
```

Use bilateral filter (not Gaussian) for the blur to prevent halos at strong edges.

**Parameters:** `shadow_amount` (0-100), `highlight_amount` (0-100), `radius` (20-200px).

### Module 3: Tone Curve (Scene-to-Display Mapping)

This is the single most important module for the "look." Multiple approaches:

**A. Spline curve through control points (most flexible):**
- User defines N control points on [0,1]→[0,1] grid.
- Monotone cubic Hermite interpolation (Fritsch-Carlson algorithm) prevents overshoot.
- Pre-compute 4096-entry LUT for performance.

**B. Filmic tone mapping (John Hable's piecewise power curves):**
Artist-friendly parameters: `toeStrength`, `toeLength`, `shoulderStrength`,
`shoulderLength`, `shoulderAngle`, `gamma`. Maps naturally to film characteristic
curves. Available CC0 at github.com/johnhable/fw-public.

**C. Sigmoid contrast:**
```
f(x) = 1 / (1 + exp(-k * (x - midpoint)))
// Normalize to [0,1] -> [0,1]
```
Parameter `k` controls contrast (0=linear, 5=moderate, 10=strong).

**D. Parametric 4-zone curve:**
Independent sliders for Shadows, Darks, Lights, Highlights — each shifts the curve
up/down in its zone with smooth transitions.

**For film presets:** Use approach B (Hable curves) to model the characteristic curves
of each film stock. The toe maps to film's shadow response; the shoulder maps to
highlight rolloff.

**Parameters:** Curve type, control points or parametric sliders, contrast amount,
black point, white point.

### Module 4: Local Contrast / Clarity

The "pop" factor. Three approaches, from simple to sophisticated:

**A. Large-radius unsharp mask (Clarity):**
```
detail = pixel - gaussian_blur(pixel, radius=50-100px)
output = pixel + amount * detail     // amount = 0.10-0.30
```
Simple, effective, the standard approach. This is what most "Clarity" sliders do.

**B. CLAHE (Contrast Limited Adaptive Histogram Equalization):**
- Tile image into NxN grid (typically 8x8).
- For each tile: compute histogram, clip at limit, redistribute excess, compute CDF.
- Bilinearly interpolate between tiles for smooth transitions.
- Parameters: `tile_size` (4-16), `clip_limit` (1.0-4.0).

**C. Multi-scale (Laplacian pyramid):**
- Decompose into frequency bands via Laplacian pyramid.
- Amplify mid-frequency bands (the "structure" bands) independently.
- Reconstruct.
- This is what Silver Efex's "Structure" slider likely does.
- Levels 0-2: fine detail. Levels 3-5: local contrast. Level N: global tonality.

**D. Local Laplacian Filter (Paris et al., 2011):**
Edge-aware detail enhancement without halos. Applies nonlinear remapping at each
pyramid level.

**Parameters:** `clarity_amount` (-100 to +100), `clarity_radius` (20-100px),
`structure_amount` (0-100, for multi-scale), `structure_scale` (fine/medium/coarse).

### Module 5: Sharpening

Three phases, each with different purpose:

**Capture sharpening (early, on linear data):**
- Compensates for optical blur (lens, AA filter, sensor pitch).
- Richardson-Lucy deconvolution: iteratively reverses PSF blur.
  ```
  estimate *= convolve(observed / convolve(estimate, PSF), mirror(PSF))
  ```
  5-30 iterations, PSF sigma matching optical blur.
- OR simple USM with small radius (0.5-1.5px), moderate amount.

**Creative sharpening (after tone curve):**
- USM: `output = pixel + amount * (pixel - blur(pixel, sigma))`
- Parameters: `sigma` (0.5-3.0px), `amount` (0.3-2.0), `threshold` (0-20 on 0-255).

**Output sharpening (after resize, on gamma-encoded data):**
- Compensates for output medium.
- USM with parameters tuned for screen (radius ~0.3-0.5px) or print (radius ~1-2px).

**Parameters:** Per-phase `amount`, `radius`, `threshold`. Enable/disable per phase.

### Module 6: Film Grain Simulation

The physics of film grain and how to simulate it digitally:

**Grain is luminance-dependent (bell curve):**
- Maximum visibility in midtones (~30-70% luminance).
- Minimal in deep shadows (few developed crystals) and bright highlights
  (crystals too dense and overlapping to distinguish individually).

```cpp
float grain_response(float luminance) {
    float center = 0.40f;  // peak in lower midtones
    float width  = 0.35f;
    float d = (luminance - center) / width;
    return exp(-0.5f * d * d);
}
```

**Generation pipeline:**
1. Generate white Gaussian noise.
2. Blur for spatial correlation (sigma controls grain "size" — 0.5-2.0px).
3. Normalise variance.
4. Modulate by luminance-dependent response curve.
5. Blend: additive (`pixel += amount * response * noise`) or multiplicative
   (`pixel *= 1 + amount * response * noise`). Multiplicative is more physically
   accurate.

**Film-specific grain characteristics:**

| Film | Grain Size (sigma) | Grain Amount | Type | Response Curve |
|------|-------------------|-------------|------|---------------|
| Acros 100 | 0.5px | Very low | Smooth, uniform | Narrow bell, peak at 0.45 |
| T-Max 100 | 0.6px | Low | Smooth, tabular | Narrow bell |
| FP4 125 | 0.8px | Low | Smooth, classic | Moderate bell |
| HP5 400 | 1.0px | Moderate | Classic, clumpy | Wide bell, peak at 0.40 |
| Tri-X 400 | 1.2px | High | Coarse, clumpy | Wide bell, peak at 0.35 |
| T-Max 3200 | 1.0px | High | Smooth, tabular | Very wide bell |
| Fomapan 400 | 1.3px | High | Coarse, vintage | Wide bell + halation glow |

**Advanced: per-luminance-band grain plates (Silver Efex approach):**
Generate separate grain patterns for shadows, midtones, and highlights. Composite
by luminance band so the grain "breathes" with the image.

**Parameters:** `grain_amount` (0-100), `grain_size` (0.3-3.0 sigma), `grain_roughness`
(smoothness of individual grain edges), `grain_type` (cubic/tabular), seed for
reproducibility.

### Module 7: Vignette

Artistic darkening of edges to draw attention to the center.

**Gaussian model:**
```
falloff = 1 - amount * smoothstep(midpoint - feather, midpoint + feather, r)
pixel *= max(falloff, 0)
```

Where `r` is normalised radial distance from center (0 = center, 1 = corner).

**Parameters:** `amount` (-1.0 to +1.0), `midpoint` (0.0-1.0), `feather` (0.0-1.0),
`roundness` (0.0-1.0: rectangle to circle), `center_x/y` offsets.

### Module 8: Split Toning

Adds subtle colour to shadows and highlights independently. Even in "monochrome"
output, slight toning adds depth:

- **Selenium:** Shadow hue ~290°, very low saturation (~5-10%).
  Deepens blacks, slight cool-purple cast in shadows.
- **Sepia:** Uniform hue ~30°, moderate saturation (~15-30%).
- **Cool shadows + warm highlights:** Shadow hue ~260°, highlight hue ~40°.
  Creates spatial depth (cool recedes, warm advances).

**Parameters:** `shadow_hue` (0-360°), `shadow_saturation` (0-100%),
`highlight_hue` (0-360°), `highlight_saturation` (0-100%), `balance` (-100 to +100).

### Module 9: Output Encoding

**sRGB transfer function (piecewise, not simple gamma):**
```
if (C_linear <= 0.0031308)
    C_srgb = 12.92 * C_linear
else
    C_srgb = 1.055 * C_linear^(1/2.4) - 0.055
```

Pre-compute as a 65536-entry LUT for performance.

**JPEG output:** libjpeg-turbo with `JCS_GRAYSCALE` colour space (or `JCS_RGB` with
R=G=B if split toning is applied). Quality 85-92. Embed sRGB ICC profile.
`optimize_coding = TRUE` for smaller files.

---

## 6. Film Simulation Presets

### How Existing Software Does It

**Nik Silver Efex Pro:** Three components per film preset:
1. Custom tone curve matching the film's characteristic curve
2. Per-channel colour sensitivity weights
3. Density-dependent grain engine — "reconstructs the image from grain" rather than
   overlaying noise. Grain patterns generated per-pixel based on luminance.

**DxO FilmPack (gold standard):** Scientifically calibrated from real film:
1. Films are exposed under controlled lab conditions
2. Developed at professional labs
3. Scanned at museum-grade resolution
4. Two profiles extracted: response curves + grain matrices
5. Allows mixing rendering from one film with grain from another

**RawTherapee / darktable:** HaldCLUT (Hald Color Look-Up Table):
- 3D colour LUT encoded as 2D PNG image
- Level-12 HaldCLUT = 1728x1728 pixels encoding complete colour remapping
- Handles luminance conversion + tone curve in one operation
- Cannot encode grain (applied separately)

**VSCO Film:** Multi-layer Lightroom presets:
- Custom DCP camera profiles (the hidden magic — changes RAW interpretation)
- Per-channel tone curves (RGB + individual R, G, B)
- HSL adjustments
- Split toning
- Grain (Lightroom's built-in engine)
- Fade effects (black point lift)

### Proposed Preset Parameters

Each film simulation preset should define:

```
struct FilmPreset {
    const char* name;        // "Kodak Tri-X 400"
    const char* description; // "Classic photojournalism film. Gritty, punchy."

    // Channel mixing (how colours → grey)
    float mix_r, mix_g, mix_b;     // normalised weights summing to 1.0

    // Tone curve (Hable piecewise power curve parameters)
    float toe_strength;      // 0.0-1.0
    float toe_length;        // 0.0-1.0
    float shoulder_strength; // 0.0-1.0
    float shoulder_length;   // 0.0-1.0
    float shoulder_angle;    // 0.0-1.0
    float gamma;             // typically ~1.0

    // Grain
    float grain_amount;      // 0.0-1.0
    float grain_size;        // sigma in pixels
    float grain_roughness;   // 0.0 (smooth tabular) to 1.0 (clumpy cubic)
    // grain_response_center and grain_response_width for luminance bell curve

    // Local contrast / clarity boost
    float clarity;           // -1.0 to +1.0

    // Split toning
    float shadow_hue, shadow_sat;
    float highlight_hue, highlight_sat;

    // Vignette
    float vignette_amount;   // 0 = none, -0.3 = subtle darkening

    // Black/white point
    float black_point;       // 0.0-0.05 (lift for faded look)
    float white_point;       // 0.95-1.0
};
```

### Initial Preset Definitions

#### Kodak Tri-X 400
```
mix: R=0.28, G=0.58, B=0.14
curve: toe_str=0.5, toe_len=0.5, shoulder_str=0.6, shoulder_len=0.5
grain: amount=0.7, size=1.2, roughness=0.8
clarity: +0.15
toning: none (or selenium: shadow_hue=290, shadow_sat=5)
```

#### Fujifilm Acros 100
```
mix: R=0.24, G=0.60, B=0.16
curve: toe_str=0.3, toe_len=0.6, shoulder_str=0.4, shoulder_len=0.3
grain: amount=0.15, size=0.5, roughness=0.2
clarity: +0.10
toning: none
```

#### Ilford HP5 Plus 400
```
mix: R=0.30, G=0.59, B=0.11
curve: toe_str=0.4, toe_len=0.5, shoulder_str=0.5, shoulder_len=0.6
grain: amount=0.55, size=1.0, roughness=0.7
clarity: +0.10
toning: none (or warm: highlight_hue=35, highlight_sat=3)
```

#### Panasonic L.Monochrome D simulation
```
mix: R=0.30, G=0.59, B=0.11
curve: toe_str=0.65, toe_len=0.4, shoulder_str=0.5, shoulder_len=0.5
grain: amount=0.35, size=0.9, roughness=0.5
clarity: +0.20
toning: none
black_point: 0.0 (true black)
```

#### Fujifilm ACROS simulation
```
mix: R=0.24, G=0.60, B=0.16
curve: asymmetric — soft toe (str=0.25, len=0.7), hard shoulder (str=0.55, len=0.3)
grain: amount=0.20, size=0.5, roughness=0.2
        (luminance-dependent: extra NR in highlights, visible in shadows)
clarity: +0.10
toning: none
```

#### Leica M Monochrom simulation
```
mix: R=0.33, G=0.34, B=0.33  (equal weight — no CFA bias)
curve: gentle — toe_str=0.3, shoulder_str=0.3 (flat, wide DR)
grain: amount=0.05, size=0.4, roughness=0.1 (sensor noise, not film grain)
clarity: +0.25  (needs clarity to "come alive")
sharpening: aggressive (no OLPF simulation)
```

#### High Contrast Street (Moriyama-inspired)
```
mix: R=0.33, G=0.34, B=0.33
curve: extreme S — toe_str=0.9, shoulder_str=0.9
grain: amount=0.9, size=1.5, roughness=1.0
clarity: +0.40
vignette: -0.3
black_point: 0.0
```

#### Kodak T-Max 100
```
mix: R=0.27, G=0.60, B=0.13
curve: toe_str=0.35, toe_len=0.3, shoulder_str=0.15, shoulder_len=0.2
grain: amount=0.2, size=0.6, roughness=0.15
clarity: +0.10
```

#### Fomapan 400 Action
```
mix: R=0.35, G=0.52, B=0.13  (enhanced red sensitivity)
curve: toe_str=0.5, toe_len=0.4, shoulder_str=0.4, shoulder_len=0.5
grain: amount=0.65, size=1.3, roughness=0.85
clarity: +0.05
halation: +0.3 (soft glow on highlights — Gaussian blur blended into highlights)
```

---

## 7. Proposed Pipeline Architecture

### Processing Order

The order matters because operations interact nonlinearly:

```
 RAW file
   │
   ▼
 1. RAW Import (LibRaw unpack)           ──── linear sensor data
   │
   ▼
 2. Black Level Subtraction + Linearisation
   │
   ▼
 3. Channel Normalisation (WB)           ──── equalise channels
   │
   ▼
 4. Virtual Colour Filter                ──── per-channel weights (from preset)
   │
   ▼
 5. Bayer-to-Mono Conversion             ──── single-channel output
   │
   ▼
 6. Exposure Compensation                ──── linear multiply (must be in linear space)
   │
   ▼
 7. Auto Levels (optional)               ──── histogram stretch
   │
   ▼
 8. Highlight/Shadow Recovery            ──── bilateral-filter-masked local adjustment
   │
   ▼
 9. Capture Sharpening (optional)        ──── RL deconvolution on linear data
   │
   ▼
10. Noise Reduction (optional)           ──── before tone curve amplifies shadow noise
   │
   ▼
11. Tone Curve / Filmic Mapping          ──── THE big nonlinear step (scene → display)
   │
   ▼
12. Local Contrast / Clarity             ──── large-radius USM on display-referred data
   │
   ▼
13. Creative Sharpening                  ──── USM on display-referred data
   │
   ▼
14. Vignette                             ──── artistic, near end
   │
   ▼
15. Film Grain                           ──── display-space artifact (must be after curve)
   │
   ▼
16. Split Toning                         ──── converts grayscale to RGB if toning active
   │
   ▼
17. sRGB Gamma Encoding                  ──── linear → perceptual
   │
   ▼
18. Output Sharpening (optional)         ──── after resize, on gamma-encoded data
   │
   ▼
19. JPEG Compression                     ──── absolute last step
   │
   ▼
 output.jpg
```

### Key Ordering Rationale

- **Capture sharpening before tone curve (9 before 11):** The S-curve changes
  signal/noise relationships. Sharpening in linear space operates on "true" signal.
- **Noise reduction before tone curve (10 before 11):** The curve lifts shadows into
  visible range, making shadow noise that was invisible become prominent.
- **Tone curve before local contrast (11 before 12):** Clarity tools are more intuitive
  and predictable on display-referred data that looks approximately like the final result.
- **Grain after everything (15):** Grain is a display-space artifact. It must interact
  with the final tonal distribution. Adding grain in linear space would produce wrong
  luminance-dependent behaviour after the tone curve.
- **sRGB encoding second-to-last (17):** All pixel operations should happen in linear
  or a known working space. sRGB gamma is perceptual encoding for storage.

### Batch Processing Architecture

```
raw-mono-jpeg [OPTIONS] <directory-or-files>

  --preset <name>         Film simulation preset (tri-x, acros, hp5, etc.)
  --preset-file <path>    Custom preset JSON file
  --outdir <dir>          Output directory (default: same as input)
  --suffix <str>          Output suffix (default: "_mono")
  --quality <n>           JPEG quality (default: 92)
  --resize <WxH>          Resize to fit within WxH (preserving aspect)
  --parallel <n>          Number of parallel workers (default: CPU cores)

  # Override any preset parameter:
  --exposure <EV>
  --contrast <amount>
  --clarity <amount>
  --grain <amount>
  --filter <name>         Virtual colour filter (yellow/orange/red/green/blue)
  --curve-file <path>     Custom tone curve (JSON control points)
  --vignette <amount>
  --toning <preset>       Split toning (selenium/sepia/cool-warm/none)

  --list-presets          List available presets
  --info                  Print metadata only
  -v, --verbose           Verbose output
  -q, --quiet             Suppress output except errors
```

---

## 8. Implementation Notes

### New Dependencies

| Library | Purpose | License |
|---------|---------|---------|
| **libjpeg-turbo** | JPEG output | BSD-style |
| LibRaw | RAW reading (existing) | LGPL 2.1 |
| libtiff | DNG writing (existing, also keep for TIFF output) | MIT-like |
| exiv2 | EXIF metadata (existing) | GPL 2+ |

libjpeg-turbo is the only new required dependency. On Arch Linux: `pacman -S libjpeg-turbo`
(usually already installed). pkg-config module: `libjpeg`.

### Performance Considerations

- **LUT pre-computation:** Tone curve and sRGB gamma → 65536-entry LUT.
  Table lookup with linear interpolation is ~10x faster than per-pixel math.
- **Gaussian blur (for clarity, grain, highlight/shadow):** Use separable
  implementation (horizontal + vertical passes). For large radii, use the
  box-blur-3-pass approximation or FFT convolution.
- **Bilateral filter:** Naive O(N^2 * r^2) is too slow for large radii. Use
  fast bilateral filter (Durand & Dorsey, 2002): downsample into 3D grid,
  3D Gaussian blur, trilinear interpolation back.
- **Parallelism:** Each file is independent → trivial batch parallelism with
  std::thread or OpenMP. Within a file, each row can be processed independently
  for most modules.

### Preset File Format

JSON presets for easy creation and sharing:

```json
{
    "name": "Kodak Tri-X 400",
    "description": "Classic photojournalism film. Gritty, punchy, full of character.",
    "version": 1,

    "channel_mix": { "r": 0.28, "g": 0.58, "b": 0.14 },

    "tone_curve": {
        "type": "hable",
        "toe_strength": 0.5,
        "toe_length": 0.5,
        "shoulder_strength": 0.6,
        "shoulder_length": 0.5,
        "gamma": 1.0
    },

    "grain": {
        "amount": 0.7,
        "size": 1.2,
        "roughness": 0.8,
        "response_center": 0.35,
        "response_width": 0.40
    },

    "clarity": 0.15,

    "sharpening": {
        "capture": { "enabled": false },
        "creative": { "amount": 0.5, "radius": 1.0, "threshold": 2 },
        "output": { "amount": 0.3, "radius": 0.5 }
    },

    "vignette": { "amount": 0.0 },

    "toning": {
        "shadow_hue": 290, "shadow_saturation": 5,
        "highlight_hue": 40, "highlight_saturation": 2
    },

    "black_point": 0.0,
    "white_point": 1.0
}
```

### Relationship to Existing DNG Pipeline

The JPEG pipeline extends the existing raw_monochrome DNG pipeline (stages 1-7).
The DNG output remains the "purist" path for darktable users. The JPEG pipeline adds
stages 8-19 on top, producing ready-to-view images with a film-inspired look.

Both paths share stages 1-5 (RAW import, black level, linearisation, normalisation,
virtual colour filter) and stage 7 (Bayer-to-mono). The JPEG path simply continues
with tone mapping, local contrast, grain, and encoding.

---

## 9. References

### Photography & Technique
- [Zone System (Wikipedia)](https://en.wikipedia.org/wiki/Zone_System)
- [In the Darkroom with Ansel Adams — Alan Ross](https://www.alanrossphotography.com/ansel-adams/in-the-darkroom-with-ansel-adams/)
- [Split Grade Printing — Ilford Photo](https://www.ilfordphoto.com/split-grade-printing/)
- [Local Contrast Enhancement — Cambridge in Colour](https://www.cambridgeincolour.com/tutorials/local-contrast-enhancement.htm)
- [Dodge, Burn and Other Heresies — 35mmc](https://www.35mmc.com/04/05/2020/dodge-burn-and-other-heresies-darkroom-technique-part-5-by-sroyon-mukherjee/)
- [Characteristic Curves for Film and Paper — 35mmc](https://www.35mmc.com/07/02/2022/contrast-and-tonality-part-3-characteristic-curves-for-film-and-paper-by-sroyon/)

### Film Stocks
- [Kodak Tri-X Technical Data (F-4017)](https://business.kodakmoments.com/sites/default/files/files/resources/f4017_TriX.pdf)
- [Kodak T-Max Technical Data](https://business.kodakmoments.com/sites/default/files/files/resources/f4016_TMax_100.pdf)
- [Ilford HP5 Plus Technical Information](https://www.ilfordphoto.com/amfile/file/download/file/1903/product/691/)
- [Ilford Delta Technical Information](https://tomzych.com/files/pdf/foto/ilford_tech_info_full.pdf)
- [Fujifilm Neopan Acros II Data Sheet](https://asset.fujifilm.com/www/ca/files/2020-07/fb477bd9803b3c27ab592edcf9f3567c/AF3-0258E_PIB-NEOPAN-100-ACROSII-135-3_data-sheet.pdf)
- [Rollei RPX Data Sheets](https://www.rolleianalog.com/wp-content/uploads/2021/02/RPX25_Datenblatt_EN_R012101.pdf)
- [Spectral Sensitivity of B&W Film — 35mmc](https://www.35mmc.com/02/05/2023/spectral-sensitivity-of-bw-film-a-deep-dive-into-orthochromatic-panchromatic-and-all-the-rest/)
- [Fomapan Extended Red Sensitivity — Photrio](https://www.photrio.com/forum/threads/far-red-and-possibly-infrared-sensitivity-of-fomapan-films.157206/)

### Camera Manufacturers
- [Panasonic LUMIX Picture-making Philosophy](https://www.panasonic.com/global/consumer/lumix/lumix-blog/picture_making_3.html)
- [Panasonic Photo Style: Monochrome](https://www.panasonic.com/global/consumer/lumix/lumix-color/photo-style-monochrome.html)
- [Fujifilm ACROS Film Simulation](https://www.fujifilm-x.com/global/stories/the-newest-film-simulation-acros/)
- [Leica M11 Monochrom Review — Red Dot Forum](https://www.reddotforum.com/content/2023/05/leica-m11-monochrom-review-pure-bw-performance/)
- [Leica Monochrom — DPReview](https://www.dpreview.com/articles/2062427975/why-leica-s-m10-monochrom-is-more-than-just-a-gimmick)
- [Ricoh GR III B&W Modes](https://www.grblog.jp/en/article/1976/)
- [Nikon Picture Controls](https://onlinemanual.nikonimglib.com/zf/en/picture_controls_37.html)
- [Canon Monochrome Picture Style](https://global.canon/en/imaging/picturestyle/style/monochrome.html)

### Algorithms & Implementation
- [Filmic Tonemapping with Piecewise Power Curves — John Hable (CC0)](http://filmicworlds.com/blog/filmic-tonemapping-with-piecewise-power-curves/)
- [Monotone Cubic Interpolation — Wikipedia](https://en.wikipedia.org/wiki/Monotone_cubic_interpolation)
- [Richardson-Lucy Deconvolution — Wikipedia](https://en.wikipedia.org/wiki/Richardson%E2%80%93Lucy_deconvolution)
- [Adaptive Histogram Equalization (CLAHE) — Wikipedia](https://en.wikipedia.org/wiki/Adaptive_histogram_equalization)
- [Bilateral Filter — Wikipedia](https://en.wikipedia.org/wiki/Bilateral_filter)
- [Local Laplacian Filters — Paris et al. 2011](https://people.csail.mit.edu/sparis/publi/2011/siggraph/Paris_11_Local_Laplacian_Filters_lowres.pdf)
- [Realistic Film Grain Rendering — IPOL](https://www.ipol.im/pub/art/2017/192/article_lr.pdf)
- [Stochastic Grain Synthesis — Aurélien Pierre](https://eng.aurelienpierre.com/2023/07/stochastic-photographic-grain-synthesis-from-crystallographic-structure-simulation/)
- [Film Grain Deep Dive — vmoldo](https://vmoldo.com/grain-deepdive/)
- [Dehancer Film Grain Model](https://www.dehancer.com/learn/article/grain)
- [sRGB Transfer Function — Wikipedia](https://en.wikipedia.org/wiki/SRGB)
- [darktable Sigmoid Module](https://docs.darktable.org/usermanual/4.6/en/module-reference/processing-modules/sigmoid/)
- [darktable Filmic RGB Module](https://docs.darktable.org/usermanual/4.6/en/module-reference/processing-modules/filmic-rgb/)
- [RawTherapee Toolchain Pipeline](https://rawpedia.rawtherapee.com/Toolchain_Pipeline)
- [RawTherapee Film Simulation (HaldCLUT)](https://rawpedia.rawtherapee.com/Film_Simulation)

### Film Simulation Software
- [Nik Silver Efex User Guide](https://userguides.dxo.com/nikcollection/en/silver-efex/)
- [DxO FilmPack Science of Film](https://www.dxo.com/dxo-filmpack/science-of-film/)
- [VSCO Film Manual](https://vsco.s3.amazonaws.com/manuals/VSCOFilmManual.pdf)
- [Film Simulations from Scratch Using Python](https://kevinmartinjose.com/2021/04/27/film-simulations-from-scratch-using-python/)

### Developer Reference
- [Developer Comparison: HC-110 vs XTOL vs Rodinal — Seawood Photo](https://www.seawood.shop/blogs/seawood-blog/developer-comparison-hc-110-vs-xtol-vs-rodinal/)
- [Kodak D-76 Developer Guide — Tim Layton](https://timlaytonfineart.com/kodak-d-76-developer-guide/)
- [Rodinal Developer Guide — Tim Layton](https://timlaytonfineart.com/rodinal-developer-guide/)
- [Pyrocat-HD — Unblinking Eye](https://unblinkingeye.com/Articles/Pyrocat/pyrocat.html)
