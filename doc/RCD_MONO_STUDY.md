# RCD for monochrome: analysis and mono-targeted refinements

2026-12-21. Prototype study only: nothing here is in the pipeline yet.
Prototype code: `/var/tmp/chiaroscuro-rcd-mono/code/` (`mh.py` harness,
`exp1`–`exp3`, `mtf.py`, `rcdraw.cpp` probe). Results JSON in
`/var/tmp/chiaroscuro-rcd-mono/`.

## Question

RCD is a colour demosaicer. Chiaroscuro uses only luminance. Is there an
RCD change that reconstructs detail better *in mono*, because we don't care
about colour fidelity?

## 1. What the mono output actually depends on

**HF detail target is always Rec.709.** The base mono is
`desaturate_float` (Rec.709) of RCD's RGB. Colour filters are a *smooth*
gain map from chroma-denoised RGB (`colour_filter.cpp`), so fine detail in
every rendering is Rec.709 luminance times a low-frequency gain. The
validation harness's `red_strong` (w·RGB taken directly) does not model the
app at high frequencies. The demosaic objective for detail is therefore
Rec.709 Y alone.

**Error decomposition.** With normalised weights, Y = G + wR·C1 + wB·C2,
with C1 = R − G and C2 = B − G. RCD keeps measured samples exact, so:

| site | Y error |
|---|---|
| G | wR·eC1 + wB·eC2 (0.21, 0.07) |
| R | eG = −eC1 there, weight ≈ 1, plus wB·eC2 |
| B | eG = −eC2 there, weight ≈ 1, plus wR·eC1 |

Measured (5 images, clean): per-pixel Y MSE at R/B sites is **20–40× the
G-site MSE**. Mono error is almost entirely **RCD's green estimate at R/B
sites**. R/B accuracy elsewhere matters only at 0.21 / 0.07 weight.

## 2. RCD stage by stage, read for luminance

- **Step 1, V/H direction.** Uses the CFA high-pass taps [1, −3, −1, 6, −1, −3, 1].
  They sum to zero at DC and at π along the axis, so this is a pure
  *luminance* activity measure with no chroma carrier leakage. Fine for mono.
- **Step 2, LPF.** 3×3 binomial on the CFA, which is the Alleysson baseband
  luminance (¼, ½, ¼) with zero response at all three chroma carriers.
  Chroma-clean, but heavily blurred.
- **Step 3, G at R/B (the step that matters).** Ratio estimate
  `G_N · 2·lpf_i / (lpf_i + lpf_N2)`. Linearised in a grey region it is
  `avg(G_N, G_S) + Δlpf / 8`: a Hamilton–Adams Laplacian correction at
  **half strength, applied to a binomial-blurred signal**, cardinal
  directions only. The centre sample, which in a near-neutral region *is* a
  full-resolution luminance sample, contributes only through that blurred
  term. RCD therefore attributes most CFA detail at R/B sites to chroma.
  That is a safe choice for colour (no false colour or maze), but it costs
  luminance.
- **Step 4, R/B.** Colour-difference interpolation. For mono it matters only
  through the small weights, and through G at R/B sites, which it reuses.

**Achromatic MTF** (grey sinusoids in, Y709 out, `mtf.py`). For a neutral
subject the CFA already is the luminance image, so the ideal response is
1.0 with no artefacts up to Nyquist.

| direction, f (c/px per axis) | RCD amplitude / artefact energy | blend α = 0.5 |
|---|---|---|
| horizontal, 0.05–0.45 | 1.000 / 0 (exact) | 1.000 / 0 |
| diagonal 0.20 | 0.91 / 0.013 | 0.95 / 0.006 |
| diagonal 0.30 | 0.51 / 0.159 | 0.68 / 0.053 |
| diagonal 0.35 | 0.31 / 0.176 | 0.47 / 0.072 |
| diagonal 0.40 | 0.10 / 0.182 | 0.19 / 0.117 |

RCD is exact for cardinal detail and loses diagonal detail toward (π, π),
the frequency where luminance and the R/B chroma carrier collide. There, a
colour demosaicer has to guess, and RCD guesses "chroma".

## 3. Experiments

Ground-truth harness from the RCD validation: 19 real RAWs (10 tuning, 9
held-out) and 2 charts, 4×-binned references, gain-fitted PSNR of Y709,
10 px border, near-clip pixels excluded.

All variants post-process RCD's RGB. They move G at R/B sites toward the
measured sample minus a smoothed colour difference:

```
D  = C_rcd − smooth(C_rcd)     at R sites (C1) and B sites (C2); 0 at G
G' = G_rcd + α·D               i.e. (1−α)·G_rcd + α·(X_meas − C_smooth)
R/B at unmeasured sites keep RCD's colour difference: R' = G' + C1_rcd
```

smooth = Gaussian σ 0.7. α = 1 is full Alleysson-style re-anchoring ("CFA
sample minus remodulated chroma").

### Clean, ΔPSNR Y709 vs RCD (mean, worst image in brackets)

| variant | tuning | held-out | charts | held-out edge |
|---|---|---|---|---|
| α = 1, σ 0.7 (full re-anchor) | +0.68 (−1.87) | +0.79 (−0.63) | −0.51 (−2.30) | — |
| α = 1, median 3×3 ×3 (dcraw-style) | −0.26 (−3.16) | −0.18 (−2.49) | −2.53 | — |
| **α = 0.25** | +0.43 (−0.16) | **+0.51 (+0.11)** | +0.46 (+0.06) | +0.31 (−0.09) |
| α = 0.5 | +0.70 (−0.57) | +0.84 (+0.08) | +0.53 (−0.39) | +0.35 (−0.54) |
| **adaptive "cl"**: α = 0.75·EY/(EY + EC) | +0.78 (−0.22) | **+0.85 (+0.11)** | +0.40 (+0.29) | +0.35 (−0.80) |
| neutrality gate (α→1 where chroma ≈ 0) | ≤ +0.55 | ≤ +0.63 | ≈ 0 | — |

EY is the local luma gradient energy and EC the local chroma gradient
energy (both Gaussian σ 1.5). α = 0.25 beats RCD on 9/10 tuning, 9/9
held-out and 2/2 charts. Per channel (α = 0.5), G gains +1.0 dB while R
and B move only +0.09 / +0.04: the gain is in the channel that dominates
luminance.

Full re-anchoring (α = 1) shows the trade-off. Images where luma HF
outweighs chroma HF gain up to +3.5 dB. Images with strong colour detail
(IMG_0277: chroma HF energy 2× luma) lose 2–3 dB. Partial or adaptive
blending keeps most of the gain and drops the losses.

### Under noise (NL-means on Y709 after, noise transfer K re-calibrated per variant)

| noise | variant | tuning | held-out | charts | held-out edge |
|---|---|---|---|---|---|
| moderate | α = 0.25 | +0.32 (+0.01) | +0.30 (+0.10) | +0.45 | +0.18 (−0.01) |
| moderate | α = 0.5 | +0.54 (−0.04) | +0.49 (+0.05) | +0.51 (−0.38) | +0.20 (−0.12) |
| moderate | cl | +0.52 (−0.05) | +0.46 (−0.13) | +0.39 | +0.17 (−0.24) |
| high | α = 0.25 | +0.14 (+0.04) | +0.16 (+0.02) | +0.43 | +0.08 (+0.01) |
| high | α = 0.5 | +0.20 (+0.00) | +0.22 (−0.01) | +0.52 (−0.33) | +0.06 (−0.13) |
| high | cl | +0.16 (−0.00) | +0.18 (−0.16) | +0.33 | +0.00 (−0.26) |

The feared cost, passing WB-amplified R/B noise into luminance, is small.
The noise-transfer diagonal rises by at most ~0.03. **α = 0.25 has no
losing image in any whole-image cell, clean or noisy.**

## 4. Caveats

- References are 4×-binned, so they carry more near-Nyquist energy than a
  lens-limited full-resolution capture. Expect smaller gains on real files,
  and possibly more visible artefacts where the change is wrong (colour
  fabric, moiré). PSNR does not measure how maze or zipper looks at 100 %.
- α = 0.25 / 0.5 and the cl rule were picked while looking at all sets, so
  held-out isn't strictly held-out here. The global-α family has one
  parameter and is monotone in behaviour, so the risk is low but not zero.
- The harness has no pre-demosaic noise equalisation and no real sensor
  crosstalk.

## 5. Recommendations

1. *(Superseded by §6: not visible on real files, adds artefacts.)* **Candidate: fixed α = 0.25 post-step after RCD** (Gaussian-
   smoothed colour difference, G moved at R/B sites only). It is about
   15 lines, O(N), consistently positive (+0.5 dB clean, +0.3 / +0.15 dB
   moderate / high noise, never negative per image), and keeps RCD itself
   bit-identical to upstream. Before it becomes the default:
   - a visual review at 100 % on real full-res files: colourful fabric,
     foliage, moiré-prone patterns, red/blue text on dark backgrounds;
   - zone plate and dead leaves inspected for maze;
   - a `UserParams`-independent pipeline option, golden hashes re-recorded.
2. **Higher ceiling, more risk: adaptive α** (cl rule, or better). It is
   +0.85 dB clean, but edge worst cases reach −0.8 dB (P1310272,
   B13A0734). Worth a better attribution test, e.g. whether D correlates
   with the green HF pattern rather than comparing energies, before going
   past α = 0.25.
3. **Not worth pursuing:** full re-anchoring (α = 1), dcraw-style median
   colour-difference passes, a neutrality gate.
4. **Untested directions suggested by the analysis:**
   - Diagonal-aware green at R/B sites. RCD's Step 3 is cardinal-only, and
     the MTF loss is entirely diagonal.
   - Doing the blend inside RCD between Steps 3 and 4, so that Step 4's
     colour differences use the refined green. This breaks bit-identity
     with upstream.

## 6. Real full-resolution check (visibility)

Five real RAWs at full resolution: E-M10 sample, PANA2373, DSC01542,
_DSC0009, B13A0734. Code: `full.py`, `full_noclip.py`, `cfadump.cpp`.
Crops in `/var/tmp/chiaroscuro-rcd-mono/full/`. There is no ground truth
here, so this only shows how large the change is and what it looks like.

| image | α = 0.25: RMS ΔY / image noise σ | share of pixels with ΔY > σ |
|---|---|---|
| em10 | 0.89 | 4.9 % |
| PANA2373 | 0.23 | 0.6 % |
| DSC01542 | 2.70 | 5.0 % |
| _DSC0009 | 1.10 | 7.0 % |
| B13A0734 | 0.31 | 1.5 % |

- **Not visible at normal viewing.** Even at the places where the change is
  largest (branches against sky, foliage), RCD and α = 0.25 / 0.5 can't be
  told apart at 4× magnification. At 8×, diagonal edges are perhaps
  marginally crisper.
- **New artefact 1: CFA-grid texture in smooth bright areas** (8× zoom,
  em10 sky). The measured R/B samples carry WB-amplified noise into Y at
  their own sites, which gives the noise a 2×2 pattern. PSNR after
  NL-means did not reveal this.
- **New artefact 2: dots in partly clipped highlights.** Where green is
  clipped and R/B are not (DSC01542, 33 % of G sites clipped in the
  crop), the smoothed colour difference is wrong, and the step adds
  isolated dark and bright pixels. The benchmark excludes near-clip pixels,
  so it never scored this.

**Revised verdict:** the +0.5 dB on 4×-binned references does not become a
visible gain on real files, and the step adds two artefact types. **Not
worth adopting as is.** A future version would need a clip mask and a
noise-aware α, at least. For a sharper mono result, capture sharpening
(already in the pipeline) does more for the cost.
