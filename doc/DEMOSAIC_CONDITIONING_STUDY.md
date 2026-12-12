# Demosaic-time channel conditioning for RCD: study

2026-12-12. Follow-up to `doc/RCD_VALIDATION_RESULTS.md`. Prototype only;
nothing here is in the pipeline yet.

## Question

RCD is not invariant to per-channel scaling of the CFA. Chiaroscuro scales
by the as-shot WB before demosaicing. RawTherapee 5.11 by default
(`[RAW Preprocess WB] Mode=1`, auto) scales by a dcraw-style grey-world
estimate instead, then applies the user WB afterwards. With RT set to
camera WB the two programs are equivalent (0 of 45 cells fail). With RT's
default, individual images swing by ±1–2 dB, in both directions.

Can a demosaic-time gain choice of our own beat as-shot WB consistently?
*Conditioning* means: multiply the CFA by per-channel gains g, demosaic,
divide g back out. The output colour balance is unchanged; only what RCD
sees changes.

## Method

- Ground-truth harness as in the validation: 4×-binned references, 19 real
  RAWs (10 tuning, 9 held-out) plus 2 synthetic charts, gain-fitted mono
  PSNR, weightings rec709 and red_strong (plus cfa where noted).
- RCD run through a standalone probe built from the port's core
  (`rcdraw W H in.f32 out.f32`, RGGB, same flags as the validation).
- Oracle: an 8×8 grid of (gR, gB) ∈ {0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.45,
  1.7} relative to as-shot, per image, clean.
- Estimators, all computed from the as-shot-balanced CFA:
  - *gw*: RT's grey world, 8×8 blocks excluding any block with a pixel near
    raw clip. Matches RT's logged `pre_mul` to within 0.022 on every image.
  - *max(1, gw)*: the same, but a gain never goes below 1.
  - *max(1, textured gw)*: grey world over the 20 % of blocks with the most
    green gradient energy, floored at 1.
- Noise: moderate and high, same noise model and NL-means (with the
  harness's noise-transfer K) as the validation, so the comparison includes
  how conditioning interacts with the denoiser.

Prototype code (not in the repo): `/var/tmp/chiaroscuro-rcd-val/conditioning/`
(`cond.py`, `grid.py`, `noisy.py`, `rcdraw.cpp`, plus `grid.json`,
`noisy.json`).

## Results

### Oracle headroom (clean)

The best grid point beats as-shot WB by about 0.1 dB on a typical image.
Two images have real headroom under red_strong: DSC01542 +3.13 dB and
_DSC0009 +1.39 dB. The optimum almost never cuts R or B below as-shot.

### Why only boosting helps

Mean change from as-shot, 19 real images, clean:

| change | cfa | rec709 | red_strong |
|---|---|---|---|
| gR 0.75 | −0.24 (0/19 better) | −0.16 (0/19) | −0.66 (1/19) |
| gR 1.25 | +0.02 (11/19) | +0.01 (11/19) | −0.05 (6/19) |
| gB 0.75 | −0.27 (0/19) | −0.10 (0/19) | −0.08 (0/19) |
| gB 1.25 | +0.04 (11/19) | +0.04 (18/19) | +0.02 (17/19) |

Cutting a channel always hurts, and it hurts most in the weighting that
leans on that channel (R cut → red_strong, B cut → cfa). This fits error
amplification. RCD fills R and B largely from colour differences against
green. When a channel is scaled by g < 1 before demosaicing and by 1/g
after, the part of its interpolation error that comes from green structure
is multiplied by 1/g. Boosting divides it instead. That is why RT's auto
mode loses on images where it cuts R/B (lossless_compressed −2.28 dB
red_strong) and wins where it boosts them (DSC01542 +1.32 dB). It is a
consistent explanation, not a proven one. A direct check would decompose
the R error into green-derived and same-channel parts.

### Estimators (clean)

| estimator | held-out rec709 | held-out red_strong | tuning rec709 / red_strong |
|---|---|---|---|
| gw (RT auto) | mixed, ±1–2 dB per image | mixed | mixed |
| max(1, gw) | — | +0.23 | — |
| max(1, textured gw) | +0.07 | +0.40 (worst 0.00) | +0.03 / +0.04 |

Mean ΔPSNR vs as-shot, dB.

### Under noise: max(1, textured gw) vs as-shot

| set | noise | rec709 mean (worst) | red_strong mean (worst) |
|---|---|---|---|
| held-out | moderate | +0.066 (+0.000) | +0.360 (+0.000) |
| held-out | high | +0.060 (−0.009) | +0.283 (−0.012) |
| tuning | moderate | +0.017 (−0.007) | +0.010 (−0.012) |
| tuning | high | +0.014 (+0.000) | +0.018 (+0.000) |
| charts | moderate | +0.142 (+0.091) | −0.228 (−0.683) |
| charts | high | +0.173 (+0.111) | −0.179 (−0.620) |

The gain survives denoising: DSC01542 +2.50 / +1.80 dB red_strong
(moderate / high), _DSC0009 +0.65 / +0.63. No real image loses more than
0.012 dB. Most images get gains of 1.0–1.15 and move by hundredths of a dB.

### The failure case: zone plate

On the synthetic zone plate the estimator picks gains of 1.67 (R) and 1.81
(B), and red_strong drops by 0.6–0.7 dB, clean and noisy (rec709 rises
+0.2). The chart has strong energy near the R/B Nyquist frequency, where
boosting R/B relative to G changes RCD's direction decisions and adds
aliasing. Real images with fine repetitive colour detail (fabric, moiré-
prone patterns) could behave the same way. DSC01542 also gets large gains
(1.59, 1.21) and benefits, so a plain gain cap would not separate the two.

## Caveats

- The textured-grey-world rule was chosen after seeing held-out results.
  The held-out numbers above are therefore optimistic, and the rule needs
  confirmation on RAWs not used so far.
- Most of the average gain comes from two images (DSC01542, _DSC0009).
- PSNR on 4×-binned references measures interpolation accuracy, not how
  aliasing artefacts look at 100 %.

## Recommendation

Not ready to adopt. The upside is real but concentrated: large on a few
images with strong colour casts after as-shot WB, near zero elsewhere. The
known failure mode (high-frequency colour detail) is exactly where a
demosaic regression is most visible. Keep as-shot WB as the default until
the steps below are done.

## Next steps

1. **Fresh validation set.** Run the rule unchanged on 10–20 RAWs not used
   so far, preferably including strongly tinted light (stage, sodium,
   underwater, foliage) and fabric/moiré scenes. Needs RAWs from the user.
2. **Aliasing guard.** Detect energy near the R/B Nyquist frequency in the
   CFA (e.g. the chroma carrier at (π, π) / (π, 0)) and fall back towards
   g = 1 in proportion. Measure on the zone plate and on a moiré test
   image.
3. **Confirm the mechanism.** Split R/B error into green-derived and
   same-channel terms for a cut / boost pair, to check the 1/g
   amplification explanation.
4. **Local rather than global gains.** If (2) works, try tile-wise gains
   (RCD already runs in tiles). This may capture mixed lighting, but tile
   seams need checking.
5. **Visual review at 100 %** on DSC01542, _DSC0009 and the zone plate
   before any default change.
6. If adopted: add a `UserParams`-independent pipeline option, default
   off until (1)–(5) pass, and re-run `scripts/rcd_validation.py` with RT
   in camera mode to confirm the port itself is unaffected.
