# Task: Handheld burst merging (multi-frame Bayer → mono)

Status: **step 1b done; its success bar was not met** (2026-12-06). The
adaptive kernel works, but the chart-only tuning reduced it to almost
isotropic. Next: re-tune on real tuning images (see "Step 1b results").

**Target burst length: 4–8 frames.** Longer bursts are impractical for how
the photographer shoots, so every design choice and success bar below is set
at 4 and 8 frames. 16 frames is kept only as an occasional reference point.

## Motivation

The single-frame demosaic investigation (DEVLOG, "Monochrome demosaic
investigation: conclusions") found that single-frame demosaicing is near
its ceiling. Native lost to RCD on every tuning and held-out image, RCD tied
RawTherapee's AMaZE, and after strong denoising all serious methods were
within ~0.2 dB of each other. No mono-specific advantage was found.

Multi-frame capture is the only route likely to give a clear win, because it
records new information instead of estimating it better. Pixel-shift isn't
available: the OM-5 is gone, and OM High Res Shot merges in-camera anyway.
**Handheld bursts work with any camera.**

## The idea

Shoot 4–8 RAW frames by hand. Hand shake shifts each frame by a fraction of
a pixel, so after alignment each scene point has been sampled by R, G and B
photosites at slightly different positions.

- **Little or no colour interpolation:** demosaicing becomes merging measured
  samples.
- **Noise:** averaging N frames improves SNR by √N (8 frames ≈ 9 dB), far
  more than the few tenths of a dB separating current demosaicers.
- **Resolution:** each frame aliases differently, so aliased detail becomes
  partly recoverable.

References: Hasinoff et al. 2016 (HDR+, burst denoising); Wronski et al. 2019
(Handheld Multi-Frame Super-Resolution). There is possibly an IPOL
reimplementation (Lafenetre et al. 2023), which is unverified.

### Merge algorithm (outline)

1. Pick a base frame (the sharpest).
2. Align the other frames to it tile by tile, coarse to fine, on a
   half-resolution grey image, then refine to sub-pixel accuracy.
3. Splat every raw sample from every frame onto the output grid as a
   weighted kernel. Start isotropic; later make the kernels edge-aware
   (stretched along edges, as in Wronski).
4. Robustness: down-weight samples where alignment fails (motion), to avoid
   ghosting.
5. Normalise: summed samples / summed weights.

Keep **separate R, G, B accumulators** so any mono weighting or colour filter
can still be applied after the merge.

### Why it suits Chiaroscuro

- Misalignment produces luminance error only, never colour fringes.
- Motion and robustness checks can work on a grey image.
- With enough frames every output pixel has measured R, G and B, so the mono
  image is measured rather than estimated.

### Limitations

- Static or slow scenes only (landscape, architecture, still life).
- Every frame must be sharp, so the shutter must be fast enough to freeze
  hand shake.
- Needs shake: a tripod gives no shifts. In-body/lens IS reduces shifts; it
  needs testing whether the leftover jitter is enough.
- Alignment and motion rejection are most of the engineering.

## Available cameras

| Camera | Sensor | Burst | Stabilisation |
|---|---|---|---|
| Olympus E-M10 | 16 MP Four Thirds, 12-bit ORF | ~8 fps | sensor-shift IBIS |
| Canon G16 | 12 MP 1/1.7", CR2 | somewhat higher | lens-shift IS |
| Olympus Pen E-P1 | 12 MP Four Thirds, ORF | slow | sensor-shift IBIS |

**Burst speed is not critical for static scenes.** The merge needs sharp
frames, random sub-pixel shifts and a scene that doesn't change. Slower
bursts give larger shifts and slight rotation, which tile alignment handles.
Speed matters only for moving elements. Start with the **E-M10**: its RAWs
already go through the pipeline, and `test/samples/olympus_em10.ORF` exists.

## Plan

### Step 1: synthetic test with a known answer (no camera)

- Start from a clean reference image (e.g. a 4×-binned real raw, as in
  `scripts/demosaic_ground_truth.py`).
- Simulate N Bayer frames with random sub-pixel shifts, small rotations and
  noise.
- Merge, then score the mono output (PSNR/SSIM, several mono weightings)
  against the truth, alongside single-frame RCD/AMaZE on one frame.
- Sweep frame count: 2, 4, 8, 16. Sweep noise level.
- Purpose: validate alignment and merge correctness before real-world
  problems get in the way.

### Step 1 results (2026-12-06)

Code: `scripts/burst_merge.py` (alignment + merge), `scripts/burst_sim.py`
(simulation and scoring). Full tables: `doc/BURST_SIM_RESULTS.md`.

Setup: 9 held-out real scenes (2×-binned RAWs, centre crop) and 2 synthetic
charts, sensor 960×704, scene 2× finer than the sensor, motion ±3 px plus
rotation σ 0.1°, noise none/moderate/high per frame. Truth: frame 0 as a
perfect full-colour sensor would record it. The merge kernel width per frame
count was chosen on the charts only.

Mean Rec.709 mono PSNR on the 9 real scenes (dB):

| noise | single-frame RCD | tripod 16 + RCD | demosaic-then-stack 16 | merge 4 | merge 8 | merge 16 |
|---|---|---|---|---|---|---|
| none | 44.9 | 44.9 | 45.9 | 46.1 | 47.7 | **50.1** |
| moderate | 41.1 | 44.3 | 45.3 | 43.8 | 45.0 | **47.2** |
| high | 35.4 | **42.0** | **42.9** | 39.0 | 39.6 | 41.7 |

Findings:
1. **Alignment is solved for global motion.** Estimated transforms are within
   0.01–0.02 px RMS of the truth (worst frame 0.05 px at high noise), and the
   merge with estimated motion is within 0.03 dB of the merge with the true
   motion.
2. **The resolution gain is real and large on detailed content.** With 16
   frames the merge beats single-frame RCD on 9/9 scenes at every noise level
   (+5.2 dB clean, +6.2 moderate, +6.3 high). On the zone plate it is about
   +10 dB, and on the most detailed real scenes +7–10 dB. That gain comes from
   new sample positions: with no noise, the tripod control gains nothing over
   one frame.
3. **The merge's noise handling is poor.** At high noise the merge trails the
   tripod and demosaic-then-stack controls at the same frame count (e.g. 16
   frames: 41.7 vs 42.0 and 42.9 dB). The kernel chosen on the charts is very
   narrow (σ 0.2 px at 8–16 frames). Each output pixel then draws on only
   about one sample per channel, so most of the burst's extra light is wasted.
   On smooth scenes (little fine detail) demosaic-then-stack wins clearly at
   high noise.
4. **Few frames on smooth scenes:** with 2 frames the merge is often below
   single-frame RCD on clean, smooth scenes. Irregular sample coverage hurts
   more than RCD's interpolation there. The strong-red weighting suffers most,
   because red has a quarter of the samples.
5. Single-frame differences (AMaZE vs RCD, ~1 dB) are small next to the
   burst effects (5–10 dB).

Against the step 1 success criterion: met at 16 frames at every noise level,
and at 8 frames with moderate or high noise. Quality rises with frame count.
But at high noise the merge does not yet beat simple stacking.

At the target burst lengths the fixed kernel is weakest. With 4 frames:
+1.1 dB clean (4/9 scenes, not consistent), +2.7 moderate, +3.6 high. With 8
frames: +2.7 clean (6/9), +3.9 moderate, +4.2 high. Both trail tripod and
demosaic-then-stack at high noise.

### Step 1b: adaptive kernel for 4–8 frames

Sample coverage per output pixel, on average, with N random shifts:

| Frames | Green samples | Red or blue samples |
|---|---|---|
| 4 | 2 | 1 |
| 8 | 4 | 2 |

Light gain: √N, about 6 dB at 4 frames and 9 dB at 8 frames.

Work:
1. **Anisotropic, adaptive kernel (Wronski et al. 2019).** Kernel shape from
   the local structure tensor of the base frame: narrow across edges, long
   along them, wide in flat areas. Size also grows with noise level and
   local sample sparsity.
2. **Green-guided red/blue (mono-specific variant).** Rec.709 mono is about
   72 % green, and green is well covered even at 4 frames. Reconstruct green
   or luminance at full detail, then fill the sparse R/B using it as a guide
   (guided-filter style) instead of from their own samples alone. Compare
   against (1) alone; strong-red weightings will rely on R more, so check
   them separately.
3. **Faster splat.** It's the runtime bottleneck (~2–3 s per 0.7 MP frame in
   numpy, about an hour per full run). Vectorise or compile it.
4. **Sweep at N = 2, 4, 8** (drop 16 from the regular run). Choose kernel
   parameters on the synthetic charts only, as before.

Success bar for step 1b on the 9 held-out real scenes (Rec.709 and strong
red, paired, 95 % CI, same ±0.2 dB rule):
- at **4 frames**, better than single-frame RCD at every noise level;
- at **8 frames**, better than single-frame RCD and **not worse than tripod
  or demosaic-then-stack** at any noise level, and better than both when
  clean.

### Step 1b results (2026-12-06)

Code: `scripts/burst_merge.py` (`merge_adaptive`, `merge_guided_rb`),
`scripts/burst_splat.c` (compiled splat), `scripts/burst_sim.py`. Full tables
(including per-scene results and the bar check): `doc/BURST_SIM_RESULTS.md`,
"Step 1b".

What was built:
- **Compiled splat.** A small C kernel (`burst_splat.c`), compiled with `cc`
  on first use and loaded with ctypes; the numpy version stays as the
  fallback and reference. The isotropic merge is identical to the step 1
  numpy version to 1e-15 and about 6× faster (4 frames of 0.7 MP: 6.2 s →
  1.1 s). The adaptive merge takes 1–3 s for 4–8 frames. The whole step 1b
  run took about 25 min: 17 min of chart tuning (about 60 settings per
  cell), 7 min for 9 scenes × 3 noise levels (step 1: about an hour).
- **Adaptive kernel** (`merge_adaptive`). A per-pixel Gaussian whose shape
  comes from the structure tensor of a guide grey image. Flatness is decided
  by a noise-normalised gradient SNR, using a noise model propagated from
  the sample noise. The kernel is narrow across edges, optionally stretched
  along them, and wide where the image is flat. Each channel's kernel is
  also widened where its local sample density is low. Three guides: base
  frame half-res grey (Wronski), aligned mean of all half-res greys, or a
  full-res preliminary isotropic merge (sees detail above the half-res
  Nyquist limit; chosen by the tuning in 8 of 9 cells).
- **Green-guided R/B** (`merge_guided_rb`). R and B are rebuilt as a·G + b,
  with a and b from a guided-filter fit of each channel's own samples
  against the merged G.
- **Harness.** N = 2, 4, 8 only. Every parameter is chosen per (N, noise)
  on the two charts only (coordinate descent over 8 parameters, objective =
  mean of Rec.709 and strong-red PSNR), then applied unchanged to the 9
  held-out scenes. The merges get the simulated noise model (a calibrated
  noise profile, in a real camera).

Mean mono PSNR on the 9 real scenes, 8 frames (dB):

| noise | weighting | RCD (1 frame) | tripod | stack | merge-iso | merge-aniso | merge-guided |
|---|---|---|---|---|---|---|---|
| none | Rec.709 | 44.9 | 44.9 | 46.0 | 47.9 | **48.2** | 47.2 |
| moderate | Rec.709 | 41.1 | 43.9 | 44.8 | **45.5** | 45.4 | 44.8 |
| high | Rec.709 | 35.4 | 40.7 | **41.6** | 40.5 | 40.1 | 39.8 |
| none | strong red | 43.4 | 43.4 | 45.2 | 45.0 | **45.3** | 44.5 |
| moderate | strong red | 39.8 | 42.5 | **44.0** | 42.6 | 43.0 | 43.6 |
| high | strong red | 34.1 | 39.5 | **40.7** | 36.9 | 37.4 | 40.5 |

**Against the step 1b bar: not met, by any of the three merges.**
- 4 frames, clean: no merge is reliably better than RCD (merge-aniso
  +1.3 dB Rec.709, CI [−2.1, +4.7], 5/9 scenes; strong red −1.0, 2/9).
  4 frames, moderate noise, strong red: only merge-guided passes.
- 8 frames, clean: merge-aniso is +3.3 dB over RCD and tripod and +2.3 dB
  over stack (Rec.709), but the CIs include 0. It wins 6–7 of 9 scenes; the
  three smooth scenes (B13A0734, EOS_6D_RAW, PANA2373) lose by 1–2.5 dB.
- 8 frames, high noise: merge-iso and merge-aniso are clearly worse than
  stack on strong red (−3.3 to −3.8 dB). On Rec.709 they are about 1–1.5 dB
  behind stack, losing on the 6 smooth scenes by 2.5–5 dB. Only
  merge-guided meets the 8-frame high-noise checks, and only because the CI
  is wide (Rec.709 −1.8 dB vs stack).
- Moderate noise passes the 8-frame checks for all three merges.

Findings:
1. **The chart-only tuning switched the adaptive kernel off.** With noise
   at 4 and 8 frames, the charts chose no stretch along edges (k_stretch 1),
   the smallest flat-area kernel in the grid (0.4 px) and a flatness
   threshold so low that almost nothing counts as flat; several values sit
   at the edge of the grid. On the zone plate any widening or stretching
   costs several dB, so the charts reward an isotropic, narrow kernel. On
   the charts the adaptive merge was only 0.0–0.3 dB above isotropic.
   On real scenes merge-aniso − merge-iso is +1.2 dB at 2 frames, +0.2–0.4
   dB clean at 4–8 frames, and 0 to −0.4 dB at moderate/high noise with 8
   frames. So the mechanism hasn't really been tested at the settings it
   was built for.
   Diagnostic only (one held-out scene seen during development, so not a
   result): with untuned defaults (flat kernel 1.0 px, stretch 3, base-frame
   guide), B13A0734 at high noise and 8 frames gave 44.6 dB against stack's
   43.1. With the chart-tuned parameters it lost to stack by 4.2 dB.
2. **The charts are the wrong tuning set for the noise trade-off.** Both
   charts are dense, high-contrast detail. Natural scenes have large smooth
   areas where denoising pays. This repeats step 1's finding 3, now for the
   adaptive kernel.
3. **Green-guided R/B is the mono-specific win for strong red at high
   noise:** +3.1 dB over merge-aniso at 4 and 8 frames (8/9 scenes), and
   it brings 8-frame strong red level with stack (−0.2 dB). But it costs
   Rec.709 0.7–1.2 dB when clean or moderate (0/9 scenes better at 4–8
   frames). The linear G→R/B model loses real R/B detail that the dense
   samples already resolve. It should be used only where R/B are noise
   limited, or blended with the direct R/B by local R/B sample SNR.
4. **The clean-case losses on smooth scenes are a reconstruction-order
   problem, not noise.** With no noise and 8 frames, a Gaussian-weighted
   mean of irregular samples (zeroth-order kernel regression) is
   systematically biased on gradients. RCD interpolates smooth content
   almost exactly. A first-order (local linear) kernel regression would
   remove that bias.
5. Alignment is unchanged: 0.01–0.02 px RMS; adaptive merge with estimated
   motion is within 0.02 dB of true motion.

Recommended next step (1c): keep the charts for checks, but choose
parameters on the 11 real tuning images used by the demosaic harness (never
the 9 held-out ones), add first-order kernel regression, and blend
guided/direct R/B by local SNR. Then re-score against the same bar.

Robustness to local motion (Wronski's robustness model) comes after this,
before real scenes with moving elements (step 3).

Caveats: the simulation has a global rigid motion, no lens blur beyond the
pixel aperture, no motion inside the scene, and an idealised noise model. The
real-scene "truth" is 2×-binned real data, so it keeps more near-Nyquist
detail than a lens-limited capture would. That favours methods that recover
aliased detail.

### Step 2: controlled real bursts

Target: print and tape to a wall:
- a **slanted edge**, for MTF50 (no reference image needed);
- a **Siemens star**, for aliasing and false detail;
- small text, and a flat grey patch for noise.

For each camera, shoot three bursts of 8 RAW frames (the merge is also
scored on the first 4):
1. Handheld, IS **on**.
2. Handheld, IS **off**.
3. **Tripod** (control): no shifts, so the merge gives noise reduction only.

Handheld minus tripod isolates the real demosaic/resolution gain from the
noise gain.

Use a shutter at about 1/(2 × 35mm-equivalent focal length) or faster. Shoot
at low ISO first, then repeat at high ISO.

### Step 3: real scenes

Foliage, brickwork, architecture, shot handheld. Compare visually with
single-frame RCD/AMaZE. This tests motion rejection (moving leaves).

Store all burst RAWs **outside the repository**, e.g.
`~/Devel/chiaroscuro-bursts/<camera>/<scene>/`.

## Implementation

- Python prototype first. Port to C++ only if it wins.
- Bayer input via **rawpy** (LibRaw); alignment via **OpenCV** or custom
  numpy/scipy pyramids. rawpy and OpenCV are not installed yet, so use a
  project virtualenv.
- Start with plain isotropic weighted splatting. Then add edge-aware
  kernels, then motion rejection.

## Success criteria

- **Step 1:** the merge clearly beats single-frame RCD/AMaZE in mono PSNR at
  8+ frames, and quality improves with frame count. (Met at 16 frames; see
  step 1 results.)
- **Step 1b:** see the bar under step 1b (4 and 8 frames). Not met
  (2026-12-06); see step 1b results.
- **Step 2:** the handheld merge shows higher MTF50 and visibly less Siemens
  star aliasing than **both** the tripod merge and single-frame RCD/AMaZE.
  If handheld doesn't clearly beat tripod on resolution, the "real colour
  samples" gain isn't materialising in practice. In that case the method is
  only a denoiser.
- **Step 3:** no visible ghosting on scenes with mild motion.

## Expectations

With 4–8 frames: a solid noise gain (6–9 dB of light), less aliasing on the
Siemens star, and some MTF gain over RCD/AMaZE, mostly carried by the
well-covered green channel. The resolution gain should be clearest at low
ISO. At 4 frames the red and blue channels are sparse, so strong-red mono
looks will gain less than Rec.709.

## Open questions

- Is leftover IS jitter on the E-M10 and G16 enough for good sub-pixel
  coverage?
- Shifts are random: how often does a 4-frame burst land badly (clustered
  shifts, poor R/B coverage)? Shooting 8 and keeping the best-spread 4–6 may
  help.
- Reference images for full-reference scoring of real bursts: a long merged
  burst (e.g. 30 frames, downscaled 2×) is possible but partly circular.
