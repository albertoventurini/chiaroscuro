# Task: automatic lateral CA correction (agreed 2026-12-21)

## Why

Lateral chromatic aberration displaces R and B relative to G. On the
sample (E-M10, Lumix 14-140 at 14 mm) a crop at about 70 % of the way to
the corner measures R +0.40 px and B +0.35 px against G, and still R
+0.29 px with the lensfun profile's TCA. On dark-on-bright edges this
makes colour fringes a few pixels wide (Oklab C/L 0.1–0.3), which:

- the hue mixer turns into light and dark outlines (`doc/TASK_HUE_MIXER.md`);
- a strong colour filter turns into outlines too;
- soften the grey image itself, because R and B are 28 % of Rec.709
  luminance and more under a red or blue filter;
- make the demosaic interpolate with misaligned colour differences, which
  creates false colour of its own.

The highest-quality fix realigns R and B on the Bayer data, before
demosaic. Colour cleanup in the gain-map source (median + guided filter)
stays, for what realignment cannot fix: axial CA and demosaic false
colour.

## Decisions

| # | Decision | Choice |
|---|---|---|
| 1 | Algorithm | Port RawTherapee 5.11 `CA_correct_RT` (Emil Martinec, Ingo Weyrich; GPL-3.0-or-later): auto estimation from the image, iterations, "avoid colour shift" |
| 2 | Upstream check | Test the port as bit-identical against the vendored upstream file, as for RCD |
| 3 | Relation to lensfun TCA | Decided by measurement (below); never both blindly |
| 4 | Default | On, with a UI toggle and a CLI option to turn it off |

## Port

- **`src/ca_correct.cpp`** (header `include/raw_mono/ca_correct.h`).
  - Input and output: the Bayer `ProcessingBuffer`, white-balanced, scaled
    to the 0–65535 range the algorithm expects, and scaled back.
  - Only the scalar code path is ported (no SSE2), and the upstream
    reference in the test is compiled with SSE2 disabled. The port is
    therefore identical to upstream's scalar path; upstream's SSE2 path
    differs from it only in rounding.
  - RawTherapee's `gaussianBlur` (used by "avoid colour shift"),
    `median()` and `array2D` are replaced by local equivalents that
    produce the same values.
- **Pipeline position**: after channel normalisation and noise
  equalisation, before demosaic and the PSF estimate. It applies to every
  Bayer demosaic path; the LibRaw demosaic path and TIFF input are
  unaffected.
- **Parameters**: on/off and the iteration count (upstream default 2).
  Avoid colour shift is always on. Manual red/blue amounts are not
  exposed.
- **Vendored for the test only**, under `third_party/rawtherapee`:

  | file | sha256 |
  |---|---|
  | `CA_correct_RT.cc` | `7127700caa34f19304ba66d385b8b4fc5393df9cba21e12ec8464d14ab00185b` |
  | `gauss.cc` | `1b1e0d40fdf411e6a5768fa5b0fc6b989eb4bc9c86b3c26c160dbc9c0820b689` |
  | `gauss.h` | `21c795d771c8efa18619f6de0e44b9fa4cb35cfd2fceeab1ab5f502d1cd60c80` |
  | `median.h` | `d25a22370e04913cbe99b4aee265780408ae7b476d2e7903546b987f727cbd63` |
  | `boxblur.h` | `7e8b3a0cc1d2b2669438bf913e4147e32e461ddc5b93a8f35c3abcc0cdeb9566` |
  | `opthelper.h` | `4dcbe8df5759ae0dfc5464383571de4c17345ffde9c0b9272cdc18825b1b08a7` |

  `array2D.h` and `noncopyable.h` were downloaded but are not kept: the
  test shim `rawimagesource.h` provides `array2D`.

## Decision (2026-12-22)

U (the port, unchanged) is **on by default**; the lensfun TCA profile
stays a separate option and is never stacked on it. The variants (radial
fit, exact and ratio resampling) were removed from `src/ca_correct.cpp`
after the measurement below; the harness keeps none, P, U and U+P. The GUI
toggle is still to do (it needs a re-decode of the RAW).

## Port status (2026-12-21)

Done: `src/ca_correct.cpp` is generated from upstream by
`scripts/ca_port/make_port.py` (template `scripts/ca_port/ca_correct.cpp.in`),
so the arithmetic is copied, not retyped. CLI `--ca-correction` /
`--no-ca-correction`, sidecar pipeline key `ca_correction`, golden case
`raw_dng_ca`. **Default off** until the measurement below sets it. The GUI
toggle waits for the UI step: the RAW stage is decoded once on open, so
the toggle needs a re-decode.

`test_ca_correct` (7 tests, all pass):
- bit-identical to upstream's scalar path with 1 thread: synthetic
  mosaic, 1 and 2 iterations, and a 1024² crop of the sample;
- identical results for 1 and many threads;
- G samples untouched;
- no CA in: R/B change 81 (of 65535) RMS, against 1738 for the CA case;
- known radial CA on a 2048×1536 frame: residual displacement against
  the true scene, mean 0.47 → 0.09 px, worst 0.95 → 0.25 px.

Cost: 171 ms on the 16 MP sample.

**Finding: upstream does not reach the planned 0.05 px.** Two causes,
both in upstream and so in the bit-identical port:
- The correction keeps a new R/B value only where it *reduces* |G − R/B|,
  and where the corrected colour difference changes sign it averages old
  and new. It is a fringe suppressor rather than an exact resampler.
  With one iteration this alone leaves 0.40 px of a 0.70 px shift; with
  the two guards removed, 0.25 px.
- The 4th-order polynomial fit is weakest in the outermost blocks (it
  swings by up to 0.3 px there), and the second iteration then measures
  almost no residual, so iterating does not remove it.
The first-iteration estimate itself is accurate in the interior (within
about 0.1 px of the truth).

## Variant: radial fit and exact resampling (decided 2026-12-22)

The user asked for a variant aimed at exact registration, measured
against upstream on the terms below. Two independent changes, each a
switch, so their effects can be measured separately (an ablation):

- **Fit**: `poly` (upstream: 4th-order polynomial in block coordinates
  over 3×3-median block shifts, border blocks copied) or `radial`: per
  colour, shift = t + p·(a0 + a2·ρ²), p the pixel position from the frame
  centre, ρ = |p| / half-diagonal, t a translation (off-centre optics);
  4 parameters per colour, fitted by weighted least squares (upstream's
  block weights) on the real blocks' raw shifts with robust
  re-weighting. It covers the lensfun `poly3` TCA model with c = b = 0,
  which is what the profile for the sample's lens uses. Being cubic in
  position, it is also exactly a polyord-4 polynomial, so it can drive
  upstream's correction pass unchanged.
- **Apply**: `upstream` (per 112 px tile a constant shift; a new R/B value
  kept only where it reduces |G − R/B|; average where the colour
  difference changes sign) or `exact`: per pixel shift from the fit, the
  same colour-difference resampling, R(p) = G(p) − d(p − s), with
  d(q) = G(q + s) − R(q) interpolated bilinearly on the R (or B)
  lattice, no guards.

Defaults stay `poly` + `upstream`, which remains bit-identical to
RawTherapee and is what the tests check. The four combinations are
called U (poly, upstream), R (radial, upstream), X (poly, exact) and
RX (radial, exact).

### Pre-registered thresholds (written before any measurement)

Configurations: none; profile TCA; U; R; X; RX; U then profile TCA;
RX then profile TCA.

Synthetic, as in the plan below, plus a no-CA control, ISO 200, 1600
and 6400, and two harm scenes (clipped highlights, axial colour blur).

A variant **beats U** only if all of these hold:
1. **Registration** (cases (a) and (b), every ISO): mean residual
   displacement at least 30 % lower than U's, and worst tile no higher
   than U's. Target at ISO 200: mean ≤ 0.05 px, worst ≤ 0.10 px.
2. **Mono**: red-filter mono PSNR against the clean scene no more than
   0.05 dB below U's in any case, and SSIM no lower than U's − 0.001.
3. **Harm**, each against U:
   - no-CA control: R/B change RMS at most 1.5 × U's, and mono PSNR no
     more than 0.05 dB below U's;
   - noise (ISO 1600, 6400): R/B standard deviation in flat areas
     within ±5 % of the uncorrected image;
   - clipped highlights: Oklab a/b error in an 8 px band around the
     clipped areas no more than 10 % above U's;
   - axial colour blur: edge a/b error no more than 5 % above the
     uncorrected image and above U's.
4. **Real sample**: lower remaining displacement than U, measured with
   an estimator independent of both fits (per-tile cross-correlation of
   R and B against G interpolated at their sites), and crops no worse
   by the user's judgement.

A tie keeps U. If only R passes, R is preferred over RX (it keeps
upstream's correction step).

## Results (2026-12-22)

Harness: `scripts/ca_measure/ca_measure.cpp` (`synth`, `real`, `validate`).
Noise from darktable's profiles for the E-M10 (ISO 200 / 1600 / 6400).
Lens: Lumix G Vario 14-140 at 14 mm; profile TCA vr 1.0000764,
vb 1.0004380 (corner shift R 0.22 px, B 1.27 px).

**Synthetic truth.** Full-res G of the sample times smooth colour ratios
(4×-downsampled, blurred σ 16 px), so R, G, B share G's geometry and the
sample's own CA does not leak in (the first version, without the blur,
left 0.14 px of baked-in offset; the estimator check caught it).
Limitation: constant colour ratios across edges favour ratio-based
interpolation (as in RCD) over the colour-difference resampling of the
CA corrections.

**Estimator check** (`validate`): the real-sample estimator reads 0.000
on the truth and ranks configurations like the true residuals, reading
about 30 % low.

**Synthetic, residual displacement mean / worst (px), ISO 200**

| config | (a) profile model | (b) 1.2×, off-centre | no CA |
|---|---|---|---|
| none | 0.286 / 0.85 | 0.348 / 1.00 | 0.001 / 0.10 |
| P (profile TCA) | 0.078 / 0.40 | 0.026 / 0.35 | 0.360 / 0.95 |
| U | 0.050 / 0.40 | 0.060 / 0.40 | 0.010 / 0.10 |
| R | 0.040 / 0.30 | 0.049 / 0.30 | 0.043 / 0.10 |
| X | 0.078 / 0.20 | 0.081 / 0.20 | 0.022 / 0.25 |
| RX | 0.053 / 0.20 | 0.052 / 0.15 | 0.030 / 0.10 |
| U+P | 0.320 / 0.85 | 0.312 / 0.75 | 0.366 / 1.00 |
| RX+P | 0.333 / 1.10 | 0.338 / 1.05 | 0.366 / 1.00 |

Red-filter mono PSNR (dB, ISO 200, (a)): none 49.5, P 49.5, U 46.5,
R 46.6, X 43.9, RX 45.0. Neutral mono PSNR: none 46.6, P 50.9, U 50.8,
RX 52.2. Hue-mixer edge error (log2 gain RMS): none 0.24, P 0.09,
U 0.14, RX 0.09.

**Real sample** (independent estimator, mean / worst px): none
0.281 / 0.70, P 0.249 / 0.60, U 0.048 / 0.25, R 0.048 / 0.25,
X 0.042 / 0.25, RX 0.034 / 0.25, U+P 0.290 / 0.90, RX+P 0.318 / 0.90.
Crops (`build-camea/ca_real_crops.png`): none has strong purple-blue
fringes, P removes part of them, U and RX are clean in colour; in the
red-filter mono RX draws dark outlines along branches and leaves, U is
clean.

**Against the pre-registered thresholds: no variant beats U.**
- R: registration 18–30 % better than U (needs 30 %); the radial fit
  finds a spurious 0.04–0.09 px shift on CA-free images (noCA R/B
  change 101 vs U's 54).
- X, RX: worst tile better (0.15–0.20 vs 0.40), but red-filter mono
  1.3–2.6 dB below U at ISO 200, and visible dark outlines on the real
  sample: without upstream's guards the colour-difference resampling
  overshoots at strong colour edges (sky against dark branches).
  Iterating makes it worse: after an exact pass, the next pass misreads
  the resampled data as about 0.08 px of shift. A ratio-based exact
  pass (Xr, RXr, tried as a diagnosis) recovers only 0.5–1.5 dB.
- The ±5 % flat-noise rule fails for every auto correction, U included:
  they all lower R/B noise in flat areas to about 0.77× (smoothing).

**Other findings.**
- Auto then profile (U+P, RX+P) is always worse than either alone:
  the profile re-adds the CA the auto step removed. Never stack them.
- On the real sample the profile barely helps (0.28 → 0.25 px): this
  copy of the lens, or this focal length, does not match the profile.
  The auto correction does (0.05 px).
- Open: P leaves 0.078 px on scene (a), which is exactly its own model;
  unexplained, possibly lensfun's resampling or an interaction with
  demosaicing misaligned channels. It does not change the outcome.
- Open: U costs about 3 dB of red-filter mono PSNR against no
  correction on the synthetic scenes at ISO 200 (none at 1600/6400),
  not visible in the real crops. The synthetic truth's constant-ratio
  model may exaggerate it.

**Outcome by the plan's rule:** auto only (U) wins on the real sample.

## More lenses (2026-12-22)

Real photos from `~/Pictures`, same estimator (R/B shift against G,
mean / worst px; it reads about 30 % low). Crops:
`build-camea/ca_crops_<name>.png`.

| photo | none | P (profile) | U | R | X | RX |
|---|---|---|---|---|---|---|
| 14-140 @ 14 mm f/8 (sample) | 0.28 / 0.70 | 0.25 / 0.60 | 0.05 / 0.25 | 0.05 / 0.25 | 0.04 / 0.25 | 0.03 / 0.25 |
| 12-32 @ 12 mm f/9 | 0.15 / 0.40 | 0.08 / 0.20 | 0.02 / 0.15 | 0.02 / 0.10 | 0.05 / 0.10 | 0.04 / 0.10 |
| 12-32 @ 13 mm f/3.5 | 0.10 / 0.35 | 0.07 / 0.25 | 0.02 / 0.30 | 0.01 / 0.10 | 0.04 / 0.30 | 0.03 / 0.10 |
| 12-32 @ 23 mm f/5 | 0.12 / 0.45 | 0.10 / 0.25 | 0.02 / 0.10 | 0.02 / 0.10 | 0.04 / 0.10 | 0.04 / 0.10 |
| 12-32 @ 32 mm f/9 | 0.14 / 0.20 | 0.11 / 0.15 | 0.01 / 0.05 | 0.03 / 0.10 | 0.02 / 0.05 | 0.03 / 0.05 |
| 12-32 @ 32 mm f/8 | 0.10 / 0.15 | 0.10 / 0.10 | 0.01 / 0.05 | 0.01 / 0.05 | 0.05 / 0.05 | 0.04 / 0.05 |
| G16 @ 6.1 mm f/5 | 0.25 / 1.25 | 0.31 / 1.10 | 0.06 / 0.90 | 0.07 / 1.10 | 0.11 / 1.50 | 0.06 / 0.90 |
| G16 @ 8.9 mm f/6.3 | 0.21 / 0.80 | 0.20 / 1.05 | 0.04 / 0.15 | 0.04 / 0.20 | 0.02 / 0.05 | 0.01 / 0.05 |
| XF10 @ 18.5 mm f/9 (a) | 0.28 / 0.80 | 0.09 / 0.70 | 0.04 / 0.10 | 0.04 / 0.10 | 0.04 / 0.10 | 0.03 / 0.05 |
| XF10 @ 18.5 mm f/9 (b) | 0.50 / 0.90 | 0.19 / 1.25 | 0.08 / 0.20 | 0.06 / 0.15 | 0.07 / 0.15 | 0.05 / 0.15 |
| manual lens (no EXIF) | 0.05 / 0.15 | 0.56 / 1.20 (Bug 8) | 0.01 / 0.10 | 0.01 / 0.10 | 0.02 / 0.10 | 0.02 / 0.10 |

(G16 @ 30.5 mm: no tile with enough detail to measure.)

- U removes 75–95 % of the shift on every photo. The profile helps a
  little to a lot (12-32, XF10), does nothing or harms (14-140, G16
  wide), and on an unknown lens applies a wrong profile (Bug 8).
- RX has the lowest mean on most photos, by 0.01–0.02 px, but its
  red-filter outlines (seen on the 14-140 sky) are a risk U does not
  have; on these crops red-filter mono looks alike for U and RX.
- The G16's extreme wide corner keeps 0.9 px in its worst tile with
  every auto variant: the polynomial / radial fit does not reach that far.

## Measurement: auto CA vs profile TCA

Four configurations:

1. none;
2. profile TCA only (lensfun, as today);
3. auto CA only;
4. auto CA, then profile TCA.

**Synthetic, with known truth.**
- Clean scene: the sample, demosaiced and downsampled.
- Lateral CA added optically, by scaling R and B radially before the
  mosaic: (a) exactly the lensfun profile's model; (b) that model 20 % too
  strong and slightly off-centre.
- Then the Bayer mosaic, noise at ISO 200 and 1600, the configuration,
  and RCD.
- Measured against the clean scene:
  - remaining R/B displacement (tile cross-correlation; centre, mid-frame
    and corners);
  - RMS Oklab a/b error at edges;
  - PSNR/SSIM of the neutral mono and of the red-filter mono;
  - hue mixer gain error at edges.

**Real sample.** Remaining R/B displacement across the frame for each
configuration, plus 100 % crops of the tree, in colour and through the
hue mixer.

**Rule.** The configuration with the lowest remaining displacement and
fringe colour on the real sample wins; a tie goes to auto only. The
synthetic test must show no failure mode (for example misestimating on
noisy data). The results go back to the user before the default is set.

## Tests and docs

- `test_ca_correct`: bit-identical to upstream on the sample's Bayer
  data and on a synthetic mosaic; zero CA in gives no shift out; a known
  shift is corrected (see "Port status": upstream reaches 0.09 px mean,
  0.25 px worst, not the 0.05 px first planned).
- Golden hashes change for all RAW exports. This is intended: it is
  explained, then re-recorded.
- `PLAN.md` pipeline and design decisions, a `DEVLOG.md` entry, and
  `third_party/rawtherapee/README.md`.
