# Task: Handheld burst merging (multi-frame Bayer → mono)

Status: **planned, not started** (2026-12-06).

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

Shoot 8–20 RAW frames by hand. Hand shake shifts each frame by a fraction of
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

### Step 2: controlled real bursts

Target: print and tape to a wall:
- a **slanted edge**, for MTF50 (no reference image needed);
- a **Siemens star**, for aliasing and false detail;
- small text, and a flat grey patch for noise.

For each camera, shoot three bursts of 15–20 RAW frames:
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
  8+ frames, and quality improves with frame count.
- **Step 2:** the handheld merge shows higher MTF50 and visibly less Siemens
  star aliasing than **both** the tripod merge and single-frame RCD/AMaZE.
  If handheld doesn't clearly beat tripod on resolution, the "real colour
  samples" gain isn't materialising in practice. In that case the method is
  only a denoiser.
- **Step 3:** no visible ghosting on scenes with mild motion.

## Expectations

With 8+ frames: a large noise gain (√N), much less aliasing on the Siemens
star, and some MTF gain over RCD/AMaZE. The resolution gain should be clearest
at low ISO.

## Open questions

- Is leftover IS jitter on the E-M10 and G16 enough for good sub-pixel
  coverage?
- What is the E-M10's RAW burst buffer depth at 8 fps?
- Reference images for full-reference scoring of real bursts: a long merged
  burst (e.g. 30 frames, downscaled 2×) is possible but partly circular.
