# Task: filter-aware cross-channel denoise (single frame)

Status: **evaluated, 2026-12-07.** Small real gain, and only for strong
colour-filter mixes at high noise. Prototype only: nothing in the C++ pipeline yet.

Prototype: `scripts/filter_aware_denoise.py`. Full tables:
`doc/FILTER_AWARE_DENOISE_RESULTS.md`.

## Question

The single-frame demosaic investigation found no mono-specific demosaic
advantage. In the burst-merge step 1b work, the one clearly mono-specific win
was rebuilding R/B from merged G with a guided-filter fit (+3 dB on
`red_strong` at high noise, but −1 dB on Rec.709 when clean). That points at
a different lever: **noise in the channels that the chosen filter weights
heavily**. A deep-red mix (0.70, 0.20, 0.10) leans on R. R has a quarter of
the sites and a ×2 WB gain, so its CFA variance is 2× G's (shot noise) to 4×
G's (read noise), and that noise becomes luminance noise in the print.

Hypothesis: denoising the mono mix with structure borrowed from green, using
the mix's own noise model, beats a generic denoiser applied either to the mono
result or to each RGB channel.

## Setup

- **Ground truth:** the `demosaic_ground_truth.py` simulation (4×-binned
  real RAWs, WB divided out, Poisson–Gaussian `NOISE_LEVELS`, RGGB, 14-bit).
  Demosaic: RawTherapee 5.11 RCD via `burst_sim.rt_demosaic`.
- **Tuning set (12):** the 10 Bayer RAWs in `~/Syncthing/raw-mono/` (the two
  X-Trans RAFs are not Bayer) and the dead-leaves and zone-plate charts, as
  512² centre crops.
- **Held-out set (9):** `~/Devel/chiaroscuro-heldout-raws/`, full frame,
  never used for tuning.
- **Noise model, the same for every method:** per-channel CFA variance
  D_c = g_c·a·v + g_c²·(b + q). Demosaiced covariance Σ = √D·K·√D, where K
  (3×3) is measured once on the tuning set from RCD(noisy) − RCD(clean). The
  variance of any mix w is wᵀΣw. The signal v is a σ = 1.5 blur of the noisy
  RCD output. Check: measured mono noise variance ÷ model = 1.04 (Rec.709)
  and 1.01 (`red_strong`) on a tuning crop. K at high noise has diagonal
  ≈ 0.7 and R–G correlation 0.36: RCD's colour-difference interpolation
  correlates R noise with G noise.
- **Denoiser:** NL-means written for this task, with noise-normalised patch
  distances: d = mean over the patch of (x_p − x_q)²/(σ²_p + σ²_q), weight
  exp(−max(d − 1, 0)/h²), 7×7 patches, 17×17 search window.
- **Tuning:** coordinate descent on a grid for each (noise, weighting,
  method). The objective is mean PSNR on the tuning set.
- **Scoring:** PSNR of the mono w·RGB against the true w·RGB, after one
  fitted gain, with near-clip pixels and a 12 px border excluded. I report
  paired per-image differences with a 95 % t-interval. A method counts as
  better or worse only when the whole interval clears ±0.2 dB.

## Methods

| id | method |
|---|---|
| rcd | RCD, no denoise |
| nlm-mono | (a) NL-means on m = w·RGB, with m's noise model |
| nlm-rgb | (b) the same NL-means on R, G and B separately (shared h), then the mix |
| joint | (c1) NL-means on m whose patch distance also includes G: (d_m + λ·d_G)/(1 + λ). λ = 0 is exactly (a). |
| gfit | (c2) G denoised by NL-means (h_g). A local guided-filter fit m ≈ a·G_dn + b (Gaussian σ_gf, ε). The residual e = m − fit carries m's own detail and almost all of its noise, and is denoised by joint NL-means (h_e, λ). Output = fit + NLM(e). |

`gfit` is `merge_guided_rb` from the burst work, made single-frame and applied
to the mix as a whole (so it is filter-aware). It also keeps the residual that
the burst version threw away, which is what cost that version ~1 dB on
Rec.709 when clean.

## Results (held-out, 9 RAWs)

Δ PSNR in dB, mean [95 % CI], wins out of 9. Mean PSNR of nlm-mono is given
for scale.

| noise | mix | nlm-mono | gfit − nlm-mono | gfit − nlm-rgb | joint − nlm-mono |
|---|---|---|---|---|---|
| moderate | rec709 | 42.89 | +0.11 [+0.00, +0.21] tie 8/9 | +0.07 [+0.00, +0.14] tie | −0.02 tie |
| moderate | red_strong | 41.52 | +0.21 [+0.05, +0.36] tie 9/9 | +0.16 [+0.03, +0.29] tie 9/9 | +0.08 tie 9/9 |
| moderate | cfa | 43.22 | +0.15 [+0.03, +0.26] tie 8/9 | +0.07 [−0.00, +0.15] tie | +0.01 tie |
| high | rec709 | 39.61 | +0.13 [−0.03, +0.28] tie 8/9 | +0.11 [+0.02, +0.19] tie 8/9 | 0 (λ→0) |
| **high** | **red_strong** | 38.34 | **+0.45 [+0.28, +0.62] better 9/9** | **+0.40 [+0.21, +0.59] better 9/9** | +0.22 [+0.08, +0.37] tie 8/9 |
| high | cfa | 39.85 | +0.16 [−0.01, +0.32] tie 9/9 | +0.14 [+0.04, +0.24] tie 7/9 | +0.02 tie |
| none | all | 45.0 / 43.4 / 45.4 | 0.00 | 0.00 | 0.00 |

Other observations:

- Denoising itself is worth +1.6 dB (moderate) and +4.2 dB (high) over plain
  RCD for every mix, so the baselines are doing real work.
- (a) and (b) tie everywhere (b leads by 0.02 to 0.07 dB). Denoising each
  channel separately buys nothing over denoising the mono result.
- The tuning set agrees on the ranking. Tuning-set gain of gfit over nlm-mono:
  +0.12 / +0.15 / +0.13 (moderate rec709 / red_strong / cfa) and +0.14 /
  +0.33 / +0.17 at high noise.
- The cross-channel gain grows with how much weight the mix puts on R, and
  with noise. For `joint`, the tuned λ is 2 for `red_strong` and 0 to 0.5 for
  G-heavy mixes, where G adds nothing m does not already carry.
- At zero noise every method returns the RCD image unchanged (the residual
  path restores everything). gfit therefore has none of the burst version's
  clean-image cost.
- Per-image: the largest gfit gains are on EOS_6D_RAW,
  lossless_compressed_14_bit, PANA2373 and B13A0734 (+0.6 to +0.7 dB at high
  `red_strong`). Images with little colour detail (ADG, _DSC0009) gain
  ≈ 0.1 dB.
- Cost: gfit runs two NL-means passes plus a guided filter, about 2× nlm-mono.

## Verdict

**The hypothesis holds, but the effect is small.** A filter-aware,
green-guided denoise is the best method in every noisy cell, and it never
loses (worst per-image Δ −0.02 dB). Only one cell clears the ±0.2 dB bar:
**strong red at high noise, +0.45 dB over denoising the mono image and
+0.40 dB over per-channel denoising, 9/9 images.** At moderate noise or with
G-heavy mixes (Rec.709, CFA-native) the gain is 0.1 to 0.2 dB, a tie under
the rule. That is the expected pattern: a mix that already leans on G gains
little from borrowing G.

The +3 dB seen in the burst work does not carry over. There the baseline was
an un-denoised merge. Against a competent noise-matched denoiser, the
cross-channel structure is worth tenths of a dB.

Caveats:

- The baseline is NL-means, not BM3D or an ML denoiser. A stronger generic
  denoiser could narrow the margin. The cross-channel idea could equally be
  layered on top of a stronger denoiser: gfit only changes *what* is
  denoised.
- PSNR only. No perceptual or visual check of grain structure was done.
- h_g settled at the top of its grid (1.3) in several cells. A wider grid
  could only help gfit, so the verdict's direction is safe.
- The baseline (b) shares one h across the three channels. A per-channel h
  was not tried.
- Simulated noise (white Poisson–Gaussian, no pattern noise or
  noise-reduction-baked RAWs) and 4× binned scenes.

## If taken further

Not worth a C++ port on its own merits. Worth reconsidering if Chiaroscuro's
denoiser is restructured: the decomposition (green-guided fit of the target
mix + denoised residual) is cheap to add in front of whatever denoiser is
used, and its benefit is concentrated exactly in the deep-red / high-ISO
case that a B&W photographer reaches for. Next steps, if any: repeat with a
BM3D-class residual denoiser, add the `red` (0.45, 0.40, 0.15) mix, and do a
visual check at 100 %.

## Reproduce

```
python3 scripts/filter_aware_denoise.py --tune-dir ~/Syncthing/raw-mono \
    --heldout-dir ~/Devel/chiaroscuro-heldout-raws \
    --work /var/tmp/chiaroscuro-fad --out /var/tmp/chiaroscuro-fad/results --jobs 7
```

This took 3.7 h on 7 workers: prep ~2 min, tuning ~3.3 h (one cell, the
gfit high/red_strong search, alone took 2 h), scoring ~25 min. Tuned
parameters are written to `params.json` and reused on a re-run.
