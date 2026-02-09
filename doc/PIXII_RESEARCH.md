# Pixii Monochrome: Deep Research & Algorithm Analysis

Research into the Pixii camera's monochrome mode, its theoretical basis, community
analysis, and implications for alternative Bayer-to-monochrome conversion algorithms.

## Table of Contents

1. [What Pixii Claims](#1-what-pixii-claims)
2. [Community Analysis & Skepticism](#2-community-analysis--skepticism)
3. [Reverse-Engineering the Algorithm](#3-reverse-engineering-the-algorithm)
4. [The Mathematical Inverse Problem](#4-the-mathematical-inverse-problem)
5. [Comparison: Pixii vs raw-mono vs True Monochrome](#5-comparison-pixii-vs-raw-mono-vs-true-monochrome)
6. [Alternative Algorithm: Spectral Inverse Compensation](#6-alternative-algorithm-spectral-inverse-compensation)
7. [Evaluation: Should We Adopt This Approach?](#7-evaluation-should-we-adopt-this-approach)
8. [Sources](#8-sources)

---

## 1. What Pixii Claims

### Official Description

From pixii.fr/monochrome, Pixii describes a four-step process:

1. **"Sensors are born monochrome."** At the silicon level, sensor pixels count
   photon intensity -- they are inherently monochrome.

2. **"Colour comes from the Bayer filter."** A mosaic of R/G/B filters over the
   sensor selects different light frequencies per pixel. Software (demosaicing)
   then reconstructs colour.

3. **"The inverse calculation."** "Since the influence of the Bayer filter is
   well defined, we can infer the quantity of light that hit a defined pixel.
   This allows us to recreate the response of the underlying monochrome sensor."

4. **"True monochrome output."** A single-plane DNG with up to 16 bits per pixel,
   65,000+ intensity levels, up to 96 dB dynamic range.

### Key Claims

- **Patent-pending** algorithm (not yet published or granted; no application
  number found in public patent databases)
- Pixii's founder David Barth "developed an algorithm that reconstructs the
  luminance map of the light falling on the sensor before passing through the
  Bayer filter, as if that filter and the debayering algorithm had never existed"
  (DearSusan, 2022)
- Estimated **~15% cumulative degradation** compared to a true monochrome sensor
  using the same silicon (DearSusan interview with David Barth)
- **1-1.5 stops** of light sensitivity loss due to the physical CFA filter
  (photons blocked by the dyes)
- Available via software update on all Pixii camera models -- the same sensor
  produces both colour and monochrome DNG files

### Output Format

- Standard DNG container
- Single monochrome plane (SamplesPerPixel=1)
- 12, 14, or 16 bits per pixel
- Embedded film-like tone curve (does not alter raw values)
- Flat storage, packed or lossless compression

### What Pixii Does NOT Say

- No details about whether the algorithm uses only per-pixel information or
  also considers neighbouring pixels
- No details about whether it's a simple per-channel gain or a more
  sophisticated spatially-adaptive process
- No details about how it handles coloured subjects (where the "inverse
  calculation" is scene-dependent)
- No published patent text to examine

---

## 2. Community Analysis & Skepticism

### DPReview Forum (2023)

**Thread:** "A different monochrome method" -- DPReview Forums, thread #4717801

The original poster (michaeladawson) described the Pixii approach naively:
> "If the red filter blocks 66.6% of non-red wavelengths then you can multiply
> the captured value of the red CFA pixels by 3 to get the non-filtered value."

Key community responses:

- **Jeff Biscuits** (accurate critique): "It's more complicated than that. If
  it's only red light falling on that photosite then you'd be mistaken to
  compensate for green and blue, since there is none of either. Obviously, there
  are adjacent green and blue photosites to infer information from, but
  fundamentally you're back to interpolation."

- **Banderras** (strong skepticism): "Color filter absorption values are not
  known constants, they are % attenuation of the signal. I think what you
  describe as a new method is exactly what is currently happening with the
  RGB->BW conversion. First you use bayer interpolation to restore the original
  'full spectrum' pixel value, then you convert it to grayscale."

- **michaeladawson** (OP, reconsidering): "Going back and looking at the Pixii
  site it is (purposefully) unclear with respect to how they are doing
  monochrome. One HUGE part of what I didn't really appreciate the first time
  is that their claims for a much improved B&W image is that they compare what
  they do to a 'typical camera' that captures 8-bit JPEG monochrome photos."

### Jim Chung Blog (2023)

**Article:** "Pixii Camera -- true monochrome performance with a Bayer layer?"

Comparative test: Pixii vs Olympus OM-1 vs Phase One IQ260 Achromatic.

Findings:
- Pixii images showed **no demosaicing artifacts** at colour boundaries (unlike
  the OM-1, which showed edge artifacts on coloured clothing)
- At 500% magnification, Bayer cameras (Pixii, OM-1) were **noisier** than the
  Phase One true monochrome sensor
- Phase One captured finer detail (canvas texture visible) that Pixii could not
  resolve
- Conclusion: Pixii doesn't match true monochrome's advantages: higher SNR,
  higher resolution, 2 extra stops of sensitivity, IR capability

### Rangefinder Forum

Mixed discussion. One key technical post:
> "Pixii doesn't provide a real monochrome DNG file but a DNG file with a
> monochrome embedded color profile, somehow a reminder that the picture was
> shot to be b&w."

This was later contradicted by Pixii's own documentation which states they
produce a true single-plane monochrome DNG. The discrepancy likely reflects
different firmware versions or confusion with the earlier colour DNG output.

### Reddit r/Leica Thread (2025)

Discussion about why Leica doesn't offer a software monochrome mode on the M11.
Key points raised:
- Leica would cannibalise M11 Monochrom sales (~$9,500)
- A true mono sensor collects 1-1.5 stops more light per pixel (no CFA absorption)
- No interpolation or per-pixel gain needed -- every pixel measures true broadband
  luminance
- The consensus: software approaches can get close but can never fully replicate
  removing the CFA

---

## 3. Reverse-Engineering the Algorithm

### What Can We Infer?

Given the available evidence, the Pixii algorithm most likely operates as follows:

#### The Physical Model

Each pixel behind a Bayer CFA filter captures:

```
V_k(r,c) = integral[ S(lambda) * T_k(lambda) * QE(lambda) ] d_lambda
```

Where:
- `V_k` = raw value at position (r,c)
- `k` = filter type (R, G, or B) at that position
- `S(lambda)` = scene spectral irradiance at that pixel
- `T_k(lambda)` = spectral transmission of filter k
- `QE(lambda)` = sensor quantum efficiency (same for all pixels)

An unfiltered (monochrome) sensor would measure:

```
V_mono(r,c) = integral[ S(lambda) * QE(lambda) ] d_lambda
```

The goal is to estimate `V_mono` from `V_k` for every pixel.

#### The Fundamental Challenge

The correction factor `V_mono / V_k` depends on the scene spectrum `S(lambda)`,
which is unknown and varies per pixel. This means a single, fixed per-channel
gain is only correct for one specific illuminant/surface combination.

#### Possible Approaches (Ordered by Sophistication)

**Approach A: Fixed Per-Channel Gain (Simplest)**

Assume a reference spectrum (e.g., D65 illuminant, neutral grey surface). Then:

```
k_R = V_mono_ref / V_R_ref  (constant, pre-computed)
k_G = V_mono_ref / V_G_ref  (constant, pre-computed)
k_B = V_mono_ref / V_B_ref  (constant, pre-computed)
```

For each pixel: `V_mono(r,c) = V_k(r,c) * k_k`

This is mathematically equivalent to white balance normalisation followed by
identity mixing -- i.e., exactly what raw-mono's Stage 5 (channel normalisation)
already does with `cam_mul[]` as the gains.

Limitations: produces systematic errors at coloured subjects. A red flower
under the red filter would be over-compensated; the same flower under the blue
filter would be under-compensated.

**Approach B: Locally-Adaptive Gain (Moderate)**

Use the 2x2 Bayer block to estimate the local colour temperature, then adjust
the per-channel gains accordingly.

From a 2x2 block, you get R, G1, G2, B values. The ratios R/G and B/G
characterise the local spectral content:
- R/G high, B/G low -> warm light (boost B correction, reduce R correction)
- R/G low, B/G high -> cool light (boost R correction, reduce B correction)

This could be modelled as a lookup table or parametric function mapping
(R/G, B/G) ratios to per-channel correction factors, calibrated against
known spectra.

**Approach C: Full Spectral Reconstruction (Most Sophisticated)**

Use a basis function model for scene spectra. With 3 channels (R, G, B) you
can fit a 3-parameter spectral model (e.g., Planckian illuminant x 3 reflectance
basis functions from Parkkinen/Jaaskelainen). Then integrate the reconstructed
spectrum against QE(lambda) without the filter.

This would require:
- Accurate CFA spectral curves (Pixii knows their exact sensor)
- A spectral basis (published for natural surfaces)
- Per-pixel or per-block spectral reconstruction
- Integration of the reconstructed spectrum

### Most Likely: Approach B with Proprietary Calibration

Based on the evidence:
1. Pixii claims to know "the exact characteristics of the filter array"
2. They claim ~15% degradation (too good for Approach A, too much for Approach C)
3. The algorithm was developed by a software engineer (not an imaging scientist),
   suggesting practical calibration rather than spectral reconstruction
4. Jim Chung's comparison showed no demosaicing artifacts, suggesting per-pixel
   output (not 2x2 block averaging to half resolution)
5. They produce a full-resolution single-plane DNG

**Best guess:** Pixii applies a per-pixel gain correction where the gain depends
on which CFA filter covers that pixel, adjusted by the local colour content
estimated from the immediate neighbourhood. The gains are calibrated against
their specific sensor's measured CFA spectral transmission curves.

This would be equivalent to:
```
For each pixel (r,c):
  k = CFA_colour(r,c)           // R, G, or B
  ratio = local_colour_estimate(r,c, neighbours)  // from 2x2 or larger window
  gain = lookup_table[k][ratio]  // pre-calibrated
  V_mono(r,c) = V_raw(r,c) * gain
```

---

## 4. The Mathematical Inverse Problem

### Why "Undoing" the Filter Is Ill-Posed

The Bayer filter is a many-to-one mapping: different scene spectra can produce
the same raw value through a given filter. Formally, the integral:

```
V_k = integral[ S(lambda) * T_k(lambda) * QE(lambda) ] d_lambda
```

has infinitely many solutions for `S(lambda)` given a single measurement `V_k`.
The problem is **underdetermined** -- you cannot uniquely reconstruct the scene
spectrum from a single filtered measurement.

However, with all three channels from a local neighbourhood, you have 3
equations (R, G, B) constraining the spectral shape. Under a low-dimensional
spectral model (3 basis functions), this is exactly determined. Under real-world
conditions (surfaces are well-approximated by 3-6 basis functions), it's
approximately solvable.

### Connection to the Alleysson-Dubois Framework

The Alleysson-Dubois decomposition provides an alternative perspective. The
Bayer CFA image decomposes in the frequency domain as:

```
I_CFA(x,y) = L(x,y) + C1(x,y)*m1(x,y) + C2(x,y)*m2(x,y)
```

Where:
- L = 0.25R + 0.5G + 0.25B (baseband luminance, full resolution)
- C1, C2 = chrominance components (modulated to Nyquist)
- m1, m2 = modulation carriers (checkerboard patterns)

**Key insight:** The luminance component L is already present at full spatial
resolution in the raw CFA data. It doesn't need to be "reconstructed" -- it
needs to be **extracted** by separating it from the aliased chrominance.

This is fundamentally different from the Pixii framing of "inverting the filter."
Instead of trying to undo what each individual filter did, you recognise that
the composite CFA signal already contains full-resolution luminance as a
natural consequence of the Bayer sampling pattern.

### Which Framing Is More Useful?

| Aspect | Pixii "inverse filter" | Alleysson-Dubois "extraction" |
|--------|----------------------|------------------------------|
| Per-pixel gain | Variable, scene-dependent | Fixed: 0.25, 0.5, 0.25 |
| Neighbourhood | Needed for colour estimate | Needed for frequency filtering |
| Neutral subjects | Correct (any gain works) | Perfect (C1=C2=0) |
| Coloured subjects | Gain error if colour unknown | Alias contamination |
| Resolution | Full (one output per input) | Full (baseband = full sensor) |
| Noise | Amplifies noise in weaker channels | Averages 4 samples (noise reduction) |

For monochrome conversion specifically, the Alleysson-Dubois extraction is
theoretically superior because:

1. It doesn't amplify noise in the weaker channels (R, B)
2. It naturally averages 4 Bayer samples, giving ~2x SNR improvement in neutral
   areas
3. It's exact for achromatic subjects (no scene-dependent errors)
4. It only needs chrominance estimation at coloured edges (which is where
   adaptive fusion kicks in)

---

## 5. Comparison: Pixii vs raw-mono vs True Monochrome

### True Monochrome Sensor (Leica M Monochrom, Phase One IQ260 Achromatic)

- No CFA -> every pixel receives broadband light -> 1-1.5 stops more photons
- No demosaicing needed -> no interpolation artifacts
- Full spatial resolution at every pixel (no aliasing between luma/chroma)
- No spectral control (can't simulate colour filters in software)
- Cannot shoot colour (dedicated body required)

### Pixii Monochrome Mode

- Per-pixel "inverse filter" compensation
- Full resolution output (1 output pixel per sensor pixel)
- ~15% degradation vs true mono (per David Barth)
- 1-1.5 stops less light due to physical CFA
- Can shoot both colour and monochrome
- Proprietary, patent-pending
- Quality assessment: no demosaicing artifacts visible (Jim Chung), but noisier
  than true mono and less fine detail

### raw-mono Adaptive Fusion

- Alleysson-Dubois baseband luminance extraction (L = 0.25R + 0.5G + 0.25B)
- Adaptive: neutral regions use direct averaging (noise reduction), coloured
  regions use edge-directed interpolation (artifact suppression)
- Full resolution output
- Per-channel gain normalisation via camera WB multipliers
- Virtual colour filter for spectral control
- Open source, no proprietary dependencies

### Comparison Matrix

| Property | True mono | Pixii | raw-mono |
|----------|-----------|-------|----------|
| Light collection | Best (+1.5 EV) | -1.5 EV | -1.5 EV |
| Spatial resolution | Best | Full | Full |
| Noise (neutral) | Good (1 sample, more light) | Unknown | Best (4 samples averaged) |
| Noise (coloured) | Best (no channel mixing) | Unknown | Good (adaptive) |
| Colour artifacts | None | None (claimed) | Adaptive suppression |
| Spectral control | None | Unknown | Virtual colour filter |
| Colour photography | No | Yes | N/A (post-processor) |
| Cost | $9,500+ (Leica) | ~$3,000 (Pixii) | Free |

---

## 6. Alternative Algorithm: Spectral Inverse Compensation

The Pixii research suggests an alternative approach to our current pipeline
that could be implemented as a variant or option. Here is the analysis.

### Algorithm Description

Instead of the Alleysson-Dubois luminance extraction (averaging with fixed
weights 0.25/0.5/0.25), apply a per-pixel gain that "undoes" the CFA filter
attenuation:

```
For each pixel (r,c):
  raw_value = raw_image[r][c] - black_level[k]       // black subtraction
  linear_value = linearise(raw_value)                  // if needed
  k = CFA_colour(r, c)                                // R=0, G=1, B=2
  mono_value = linear_value * compensation_gain[k]     // "undo" the filter
```

Where `compensation_gain[k]` is derived from the CFA spectral transmission:

```
compensation_gain[k] = integral[QE(lambda) d_lambda] / integral[T_k(lambda) * QE(lambda) d_lambda]
```

For a typical sensor:
- Green filter: transmits ~50% of broadband light -> gain ~2.0
- Red filter: transmits ~25% of broadband light -> gain ~4.0
- Blue filter: transmits ~20% of broadband light -> gain ~5.0

(Actual values depend on the specific sensor's CFA dyes and QE curve.)

### Critical Analysis

**Advantages over Alleysson-Dubois averaging:**
- Conceptually simple: each pixel independently compensated
- No spatial filtering needed
- No neighbourhood dependency in the basic form
- Output directly represents estimated unfiltered sensor response

**Disadvantages (and they are significant):**

1. **Noise amplification:** The red and blue channels are heavily amplified
   (4-5x). Since noise scales with gain, red and blue pixels will be 2-2.5x
   noisier than green pixels. The resulting image will have a visible noise
   pattern following the Bayer grid, with every other pixel noticeably noisier.
   By contrast, Alleysson-Dubois averaging reduces noise by a factor of ~2
   in neutral areas.

2. **Scene-dependent errors:** The compensation gains are only correct for the
   reference illuminant used to compute them. Under coloured light, the gains
   produce systematic errors:
   - Red light on a blue-filtered pixel: raw value is very low (blue filter
     blocks red light). Multiplying by the blue compensation gain (5x) gives
     a wildly incorrect estimate of the unfiltered value.
   - This is the fundamental ill-posedness of the inverse problem.

3. **No noise advantage over true monochrome:** A true monochrome sensor
   collects 1.5 stops more light per pixel, and every pixel is independent.
   The Pixii approach also gives 1 independent sample per pixel, but with
   1.5 stops less light AND amplified noise from the gain. It is strictly
   worse in terms of per-pixel noise.

4. **Fixed Bayer-pattern noise texture:** Even if the gains are perfectly
   calibrated, the noise variance follows the CFA pattern (green pixels
   quieter, R/B pixels louder). This creates a visible grid-like noise
   pattern that differs from natural noise.

### Why Alleysson-Dubois Extraction Is Superior for Monochrome

The Alleysson-Dubois formula L = 0.25R + 0.5G + 0.25B doesn't try to "undo"
the filter at all. Instead, it recognises that the CFA naturally encodes a
full-resolution luminance signal as the baseband component of the mosaic.
Extracting this signal:

- Averages 4 pixels per output position -> noise reduction by factor 2
- Uses fixed weights -> no scene-dependent gain errors for neutral content
- Produces uniform noise statistics -> no Bayer-grid noise pattern
- Only breaks down at coloured edges -> handled by adaptive fusion

The Pixii approach tries to reconstruct what a monochrome sensor would have
seen. The Alleysson-Dubois approach extracts the luminance that the Bayer
sensor actually encoded. For monochrome output, the latter is both more
principled and more practical.

### When Would Spectral Inverse Compensation Be Useful?

There is one scenario where the Pixii-style approach has merit:

**Combining with physical colour filters on the lens.** If the photographer
uses a physical red, orange, yellow, or green filter (as in traditional B&W
photography), the spectral inverse compensation correctly accounts for the
CFA's interaction with the external filter. The compensation gain would be
recomputed for the combined transmission T_k(lambda) * T_external(lambda),
giving the correct unfiltered-sensor response behind the external filter.

In this scenario, the virtual colour filter (Stage 6) already handles the
use case more flexibly and without the noise penalty, so the Pixii approach
still doesn't offer a practical advantage for raw-mono.

---

## 7. Evaluation: Should We Adopt This Approach?

### Summary of Findings

1. **Pixii's algorithm is most likely a calibrated per-channel gain correction**
   with possible local adaptation based on neighbour colour ratios. The "patent-
   pending" algorithm may include a proprietary calibration dataset (measured CFA
   spectral curves for their specific sensor) and a locally-adaptive gain map.

2. **The approach has a fundamental theoretical limitation:** it amplifies noise
   in the weaker channels (R, B) by 4-5x to compensate for filter attenuation.
   This is worse than the Alleysson-Dubois averaging that raw-mono already uses,
   which instead reduces noise by averaging 4 samples.

3. **The ~15% degradation claimed by Pixii** is consistent with the noise penalty
   from gain amplification plus residual scene-dependent errors -- exactly the
   limitations predicted by the mathematical analysis.

4. **Our current adaptive fusion approach is theoretically superior** because:
   - It extracts the naturally-encoded luminance (no gain amplification)
   - It adaptively handles coloured regions (no scene-dependent gain errors)
   - It offers ~2x SNR improvement in neutral areas
   - It provides virtual colour filter capability

### Recommendation

**Do not adopt the Pixii-style spectral inverse approach as the primary
algorithm.** Our current Alleysson-Dubois-based adaptive fusion is better
grounded in theory and produces superior results for monochrome output.

**However, the research yields one useful insight for a potential future
enhancement:**

The Pixii approach of using measured CFA spectral transmission data (rather
than just white balance multipliers) for channel normalisation could improve
the accuracy of our Stage 5 gains. Currently we use `cam_mul[]` from LibRaw,
which are white balance multipliers for a specific illuminant. If we had the
actual CFA spectral curves, we could compute illuminant-independent normalisation
gains. This would be a refinement to Stage 5, not a replacement of Stage 7.

In practice, the camera white balance multipliers are already a good proxy for
the spectral compensation needed (they are derived from the same filter
transmission characteristics), so the improvement would be marginal. The main
benefit would be if we wanted to support a "daylight" or "tungsten" normalisation
that better matches the actual physics.

### What We Learned

The most valuable insight from this research is confirmatory: **our approach
is on the right track.** The Pixii monochrome mode, while marketed as
revolutionary, is solving the same problem we solve -- but with a less
sophisticated algorithm (per-pixel gain vs adaptive fusion) and a worse
noise profile (amplification vs averaging). The fact that Pixii users report
"no visible artifacts" in normal usage confirms that the Bayer-to-monochrome
problem is tractable, and that the main challenge is handling coloured edges
(which our adaptive fusion addresses).

The Alleysson-Dubois framework remains the strongest theoretical foundation
for our work. The key formula `L = 0.25R + 0.5G + 0.25B` is not just a
convenient approximation -- it is the mathematically optimal extraction of
the luminance signal that the Bayer CFA naturally encodes at full spatial
resolution.

---

## 8. Sources

### Primary Sources (Fetched and Analysed)

1. Pixii official monochrome page -- pixii.fr/monochrome
2. DearSusan: "#1218. Pixii Monochrome" (2022) --
   dearsusan.net/2022/07/28/pixii-monochrome/
3. Jim Chung: "Pixii Camera -- true monochrome performance with a Bayer layer?"
   (2023) -- jimchungblog.com/2023/03/08/pixii-camera-true-monochrome-performance-with-a-bayer-layer/
4. DPReview Forums: "A different monochrome method" (2023) --
   dpreview.com/forums/threads/a-different-monochrome-method.4717801/
5. Rangefinder Forum: "Pixii Monochrome / Color" --
   rangefinderforum.com/threads/pixii-monochrome-color.175738/
6. Exibart Street: "Pixii Introduces a New Raw Monochrome Mode" --
   exibartstreet.com/news/pixii-raw-monochrome-mode/
7. 35mmc: "2023 Pixii Camera with World's First 64-Bit Processor and True
   Monochrome" -- 35mmc.com/14/12/2022/news-2023-pixii-camera/
8. Lensrentals: "Comparing the Leica M11 & Leica M11 Monochrom" (2024) --
   lensrentals.com/blog/2024/07/comparing-the-leica-m11-leica-m11-monochrom/

### Technical & Academic Sources

9. Alleysson, Susstrunk, Herault: "Linear Demosaicing Inspired by the Human
   Visual System." IEEE TIP, Vol. 14, No. 4, 2005.
10. Dubois: "Frequency-Domain Methods for Demosaicking of Bayer-Sampled Color
    Images." IEEE SPL, Vol. 12, No. 12, 2005.
11. "Strolls with my Dog" blog: "Bayer CFA Effect on Sharpness" --
    strollswithmydog.com/bayer-cfa-effect-on-sharpness/
12. "Strolls with my Dog" blog: "Nikon CFA Spectral Power Distribution" --
    strollswithmydog.com/bayer-cfa-spectral-power-distribution/
13. Astro Virus blog: "Sensitivity battle: color vs. mono sensors" (2019) --
    astrovirusblog.wordpress.com/2019/01/19/sensitivity-battle-color-vs-mono-sensors/
14. Jim Kasson blog: "Optimal CFA spectral response" --
    blog.kasson.com/the-last-word/optimal-cfa-spectral-response/
15. darktable PR #4816: "Adding a bayer->monochrome demosaic algorithm" --
    github.com/darktable-org/darktable/pull/4816
16. LibRaw forum: "Decoding RAW without Bayer interpolation to single
    greyscale" -- libraw.org/node/1993
17. pixls.us: "By-passing demosaicing when no Bayer filter" --
    discuss.pixls.us/t/by-passing-demosaicing-when-no-bayer-filter/25736
18. arxiv.org: "Abandoning the Bayer-Filter to See in the Dark" (2022) --
    arxiv.org/abs/2203.04042

### Quantitative Data Points

- **CFA filter transmission (typical):** Green ~50%, Red ~25%, Blue ~20% of
  broadband light (Strolls with my Dog, measured on Nikon D610)
- **CFA light loss:** ~1-1.5 stops total (Bayer filter Wikipedia, multiple sources)
- **Peak QE of CFA filters:** 80-85% at peak wavelength; 50-80% across
  visible range without CFA (AR0130CS data, Astro Virus)
- **Nikon D610 CFA peaks:** Blue 485nm, Green 536nm, Red 596nm (Strolls with my Dog)
- **Pixii sensor:** 51 Ke- full well, 0.83e- read noise, #1 APS-C DxOMark
  (pixii.fr/monochrome)
