# Task: Handheld burst merging (multi-frame Bayer → mono)

Status: **step 1 done (synthetic test); next is step 1b, an adaptive
Wronski-style kernel for 4–8 frame bursts** (2026-12-06).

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

### Step 1b: adaptive kernel for 4–8 frames (next)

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
- **Step 1b:** see the bar under step 1b (4 and 8 frames).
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
