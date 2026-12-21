# Next steps — candidate work (2026-12-21)

A review of where Chiaroscuro could go next, combining the user's ideas with
gaps found in `PLAN.md` and the code. Nothing here is decided yet; items
that are accepted move into the `PLAN.md` roadmap.

## Suggested order

1. Pipeline-order fixes (lens distortion placement, lens vignetting) and
   highlight recovery — upstream image quality first.
2. Hue-band tone mixer, then brush masks.
3. Glow / halation.
4. ONNX infrastructure with AI masks, then depth-of-field enhancement on
   top of a depth model.
5. Tune existing presets against film scans, then add new ones.

## Image quality (upstream)

### Review the pipeline order

Question every ordering decision; several date from early 2026. Known
candidates:

- **Lens distortion resamples before denoise and capture sharpen.**
  `apply_lens_correction()` (`src/lens_correction.cpp`) runs a Lanczos-3
  warp for distortion and TCA on the demosaiced RGB, before adaptive
  denoise. Options and analysis in "Lens distortion placement" below.
- **Dehaze before adaptive denoise.** Dehaze changes local gain. Does
  the adaptive denoise, which uses one noise σ for the whole frame from
  flat blocks, see the hazy regions' amplified noise correctly?
- **Capture sharpen after the colour filter gain map.** Richardson–Lucy
  assumes the image is the scene convolved with the PSF. A smooth
  multiplicative gain map nearly preserves that, but gain edges (halos)
  do not. Try sharpening before the gain map is applied.
- **Pixel sharpen before the geometry warp.** Since 2026-12-20 the warp
  follows pixel sharpen, which needed an anti-ringing clamp. Pixel sharpen
  acts like output sharpening (finest scale, overshoot-limited), and
  output sharpening conventionally follows resampling. Try
  geometry → pixel sharpen.
- **Grain after sRGB gamma.** Physically, grain lives in film density;
  check whether gamma-encoded is the best approximation.

Each experiment: PSNR/SSIM against a reference where there is one
(`scripts/compare_images.py`), noise σ maps across the frame, and a visual
check at 100 % on the sample ORF.

### Capture sharpen on by default

Capture sharpen now uses pixel sharpen's detail mask (DEVLOG 2026-12-21).
Checked on ten ISO 200 E-M10 frames: auto radius with pixel sharpen 0.15
gives 1.15–1.7× at 0.4–0.5 cyc/px, no visible halos, smooth areas
unchanged. Candidate default: capture sharpen on, auto radius, pixel
sharpen 0.15. Open before adopting: a high-ISO check. Cost: 0.87 s
per 16 MP export in a Release build (bilateral adjoint sped up
2026-12-21); the preview pays it on every release of an upstream
control. The detail mask (~0.3 s) is now the largest part, and pixel
sharpen computes a second one.

### Highlight recovery (roadmap)

Rebuild clipped pixels from unclipped neighbouring channels. For mono
this is the biggest IQ gap: a clipped channel becomes a flat grey plateau,
and the colour filter amplifying a clipped channel posterises highlights.

### Lens vignetting correction

lensfun supports `LF_MODIFY_VIGNETTING`; only distortion and TCA are
enabled today. Cheap, physically grounded (it is a per-pixel gain on
linear data, so it belongs early, before the noise model sees the image),
and gives the planned creative vignette a flat starting point. The noise
model must then allow for the gain: corners get noisier after correction.

## Creative controls

### Hue-band tone mixer

The colour filter is one global RGB gain. A mixer with ~8 hue bands
(computed from the chroma-denoised RGB, like the gain map, to avoid
halos) lets the photographer say "brighten reds, darken blues"
directly. A per-mask variant ("lift only the red jacket") covers much of
what AI masks offer at a fraction of the cost.

### Brush masks (dodge and burn)

Masks today are linear, radial and luminance. Painting light and dark is
the core darkroom gesture; AI masks complement it but do not replace it.
New `ShapeParams` variant holding strokes; edge-aware refinement with the
existing guided filter.

### Glow / halation (roadmap)

Salvaged from the rejected Spektrafilm ADR. B&W film has an anti-halation
backing, so the more authentic mono effect is glow / diffusion (diffusion
filter, enlarger flare). Apply on linear data after exposure and before
the tone curve, keyed on highlights, with radius and threshold controls.

### Zone overlay

Optional display mode that posterises the preview into Zones 0–X so the
photographer sees where every tone falls. Builds on zone-based auto
exposure; very cheap.

### Vignette, auto levels (roadmap)

Unchanged from `PLAN.md`.

## ML features

### AI masks

Spec exists: `doc/TASK_ML_SEGMENTATION_MASKS.md` (ONNX Runtime, optional
dependency; U2-Net-P for subject, DeepLabV3-MobileNetV3 for sky,
vegetation, people, water…). Run inference on the RGB image, so colour
helps segmentation, then use the result as a mask in the mono display
chain.

### Depth-of-field enhancement

Detect slightly out-of-focus regions and blur them further, smoothly, to
accentuate bokeh. Two signals:

- **Defocus estimation** from the image (re-blur gradient ratio, Zhuo &
  Sim 2011). Local and precise at edges, but ambiguous in textureless
  areas (flat sky reads as "blurred") and needs edge-aware propagation.
- **Monocular depth** (e.g. Depth Anything V2-small via ONNX). Smooth and
  coherent, but relative depth only, and unaware of where the focal plane
  actually is.

Combine them: the focal plane from the sharpest regions' depth, the blur
radius growing with depth distance from it, defocus estimates as a check.
Blur with a disc-shaped kernel (not Gaussian), on linear data so
highlights bloom into proper bokeh discs, with occlusion handling at
depth edges to avoid sharp foreground halos. Depends on the ONNX work for
AI masks; the depth map also gives near/far masks and an "atmospheric
perspective" control.

## Presets

Tune the existing colour filter and film presets against real images and
film scans (roadmap) before adding new ones; see `doc/PRESETS.md`.

## Output and workflow

- Resize (Lanczos-3) and output sharpening after it (roadmap).
- 16-bit TIFF output, for print.
- Batch export; fuller metadata (roadmap).

## Lens distortion placement — analysis

Today: demosaic → lens correction (distortion + TCA, one Lanczos-3 warp
of R, G, B) → dehaze → adaptive denoise → mono → denoise → colour filter
→ capture sharpen → pixel sharpen → geometry (second Lanczos-3 warp).

### What resampling does to noise

Interpolating at a fractional offset is a small low-pass filter whose
strength depends on the offset. For Lanczos-3, the noise σ scales by
√(Σw²): 1.0 at offset 0, about 0.89 at offset 0.5 in one axis, about 0.79
at 0.5 in both. Distortion displacement varies across the frame (plus the
auto-scale magnification), so the fractional offset cycles in rings, and
noise σ and its spectrum vary spatially by up to ~20 % at the finest
scale. Where the correction magnifies (corners, with barrel distortion),
noise grains also get larger.

Every noise-adaptive step downstream estimates **one global σ** from the
finest wavelet band in flat blocks (`noise::band_sigma`,
`find_flat_blocks`): adaptive denoise, wavelet denoise, the pixel
sharpen mask. The finest band is exactly where resampling attenuates
noise most, so σ is biased and wrong locally: over-smoothing where the
offset was near-integer, residual noise where it was half-pixel.

Caveat: demosaiced noise is already correlated (RCD interpolates 2/3 of
the samples), so the "per sensor pixel" wording in `PLAN.md` overstates
things. What a warp adds is not correlation as such but
**non-stationarity**: noise statistics that vary with position, which a
global σ cannot track.

### What resampling does to the PSF

Capture sharpen deconvolves with one Gaussian σ, estimated on the Bayer
data in the centre 60 %. A warp adds a position-dependent blur
(interpolation kernel, varying with offset) and stretches the PSF where
it magnifies. Both are small (a few percent of σ) next to the lens's own
centre-to-corner PSF variation, which the single σ already ignores. A
weak argument on its own.

### One warp instead of two

With any rotation or perspective, the image is resampled twice today.
Each Lanczos pass softens (the 2026-12-20 entry measured ~1–1.5 % edge
contrast) and adds ringing. Folding distortion into the final warp,
source = distort(H⁻¹(p)), makes it one pass. This holds regardless of the
denoise argument.

### Why TCA should stay early

The colour filter, adaptive denoise and chroma denoise all mix channels,
so R, G and B must be aligned before them. But TCA is a shift of R and B
relative to G: the early warp could resample only R and B and leave G
(~72 % of Rec.709 luminance) untouched. With a strong red or blue filter
the resampled channels dominate, so the benefit shrinks there.

### Costs and risks

- The GPU geometry shader needs the distortion mapping: a precomputed
  displacement texture from lensfun composes with the homography cheaply.
- Auto-inscribed crop and the geometry UI overlays must include distortion.
- Dehaze and AI masks would then run in distorted space (fine for dehaze,
  which is local; masks are in the display chain after geometry anyway).
- Pixel sharpen before a warp exposed ringing (2026-12-20); moving more
  resampling late increases the case for geometry → pixel sharpen.

### Experiment before deciding

On the sample ORF (the E-M10 kit zoom relies on software distortion
correction):

1. σ map: finest-band noise σ per block across the frame, before and
   after the current early warp, to measure the non-stationarity.
2. Synthetic: clean high-quality image, mosaic + known noise, run both
   orders, PSNR/SSIM against the clean warped reference.
3. Real: early vs late distortion, visual check at 100 % in corners and
   flat sky; edge contrast as in the 2026-12-20 entry.
