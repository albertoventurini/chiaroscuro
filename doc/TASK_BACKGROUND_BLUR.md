# Task: Background blur (exaggerate the lens's own blur)

Status: spec, 2026-12-25. Nothing built or measured. Do this after
`TASK_OBJECT_MASKS.md`, in its own session.

**Goal:** make what is already out of focus more out of focus, as if the photo
had been taken with a wider aperture.

How to read this: **Decided** was settled with the user. **Proposed** is a
recommendation the user has seen, or a detail added here; check it against
the prototype, and ask before departing from it. **Open** needs an answer.

## Decided

1. It exaggerates the blur the photo already has. It never moves the focal
   point, and there is no focus picker.
2. One slider.

Set aside: choosing a new focus point, a bokeh shape selector, masks by
depth, atmospheric perspective.

## Principle

For a thin lens, the diameter of the blur disc is proportional to the
aperture and to the difference in *inverse* depth from the focal plane:

    c = K · |d − d_f|      d = 1/depth,  K ∝ 1/f-number

Opening the aperture by n stops multiplies every c by the same factor,
2^(n/2). What was in focus stays in focus, and the transition is as gradual
as the lens made it. No threshold is needed.

The photo already contains blur c₀. The variances of successive blurs add, so
the extra disc is

    c_extra = c₀ · √(2ⁿ − 1)

At +1 stop the extra disc is as wide as the existing blur. Two discs in a row
match the wanted disc in width, not in shape: the rim of a light gets softer.
That is a known limit of blurring a photo that is already blurred.

## Proposed design

### Slider

In stops, 0 (off) to about +3. A `UserParams` field, saved in the sidecar,
with a command-line option. A photo that is sharp throughout should come out
essentially unchanged.

### Step 1: measure the existing blur

Blur can be measured only at edges and texture, for example by the ratio of
gradients before and after a known extra blur (Zhuo & Sim 2011). Points to
settle:

- Measure on luminance after denoise and shake removal, and before the colour
  filter and sharpening, which change edges.
- Noise looks like fine detail. Use the noise level the pipeline already has.
- Remove the blur every sharp edge has (lens and demosaic) in quadrature, or
  the subject counts as slightly blurred. `auto_sharpen_sigma` is a measure
  of it.
- A soft edge in the scene (a shadow, a cheek) looks like blur. These are the
  outliers step 2 must survive.

### Step 2: a blur amount for every pixel

Two candidates. The prototype compares them; neither is chosen yet.

**A. With a depth model.** Depth Anything V2 Small gives relative *inverse*
depth: d up to an unknown scale and offset. That is the quantity in the
formula, and both unknowns are absorbed by a fit:

    c₀ = |a·d + b|      robust fit of a and b over the measured edges

So the edges say how blur relates to depth in this photo, and the depth map
fills in the rest. This changes the first idea of blending the two maps pixel
by pixel, which would let flat sky pass as "blurred". Small is Apache-2.0
(Base and Large are non-commercial);
[ONNX files](https://huggingface.co/onnx-community/depth-anything-v2-small)
are 99 MB fp32, 50 MB fp16. It uses the input image and the runtime from
the object masks task.

**B. Without a model.** Spread the edge measurements into flat areas with an
edge-aware filter guided by the photo. No download or extra dependency, but
more likely to be wrong in large flat areas and around the subject.

A is expected to win on flat areas and around the subject. If B looks equally
good, use B: one model fewer.

### Step 3: add the blur

- **Shape: a plain disc.** Lights out of focus take the shape of the aperture,
  and an aperture gets rounder as it opens, so a disc fits the "wider
  aperture" idea. Added to an octagon it gives a larger, rounder, softer
  octagon. A Gaussian has no rim, and turns lights into fog.
- **On linear mono, after colour filter and hue mixer.** A filter on the lens
  acts before the light is spread, so blurring the filtered image is the right
  order.
- **After sharpening, before geometry**, where a disc is still a disc in
  sensor pixels. This makes it a step of `update_upstream()`, shared by
  preview and export, and puts it in the DNG too. **The DNG part has not been
  discussed with the user: ask.**
- **Edges between sharp and blurred** are the main quality problem. The sharp
  subject must not leak into the background as a halo, and the background just
  outside the subject has no data behind it. Blurred foreground should spread
  over what is behind it. Compare a gather that weights samples by their own
  blur and depth order with back-to-front layers.
- **Clipped lights** were brighter than recorded, so spreading them makes them
  too dim, by an amount nobody can know. `ProcessedImage::clip_level` tells
  which pixels are clipped. If it shows, a "highlight boost" control is
  justified by the project rules; ask before adding it.
- **Noise:** blur removes noise from the background only. `measure_noise`,
  used by Structure and Clarity, assumes noise depends on brightness alone;
  check what this does to them. Grain is added later, and evenly.

### Preview and safety

- An overlay shows where blur will be added, and how much. With no manual
  override it is the only way to see why a result looks wrong.
- When the measurements do not agree (few edges, or a poor fit), add nothing
  and say so in the panel. How poor is too poor must come from the uncertainty
  of the fit, not from the sample photos.
- Fast version while dragging, best on release, through `BackgroundJob` with
  its own `WorkStep`. The blur map does not depend on the slider: compute it
  once and keep it.

## Prototype (before any C++)

A Python script in `scripts/background_blur/`. Needs, **from the user, not yet
given**: their OK to download the depth model (and ONNX Runtime, if the masks
task has not installed it), and RAWs: several with shallow focus, a portrait,
one with **lights in the background, ideally octagons**, and one sharp
throughout.

It must answer:

1. A or B? Compare the maps on flat sky, plain walls, skin and subject edges.
2. Is the measured blur right? Check on images blurred by a known amount, and
   on the same scene shot at two apertures, if the user can take such a pair.
   That pair is real ground truth: f/5.6 plus 2 stops against f/2.8.
3. Which rendering avoids halos?
4. Disc, octagon and Gaussian side by side on the lights.
5. Do clipped lights look too dim?
6. Does the sharp photo come out unchanged?
7. Time and memory on the user's laptop.

Show the user the results, then agree on the design before building.

## Open

- Depth model or not (question 1).
- Should the blur be in the linear DNG, or only in the JPEG?
- Is a highlight boost needed?
- Upper end of the slider: +3 is a guess.
- Lens blur grows into cat's-eye shapes near the corners. A plain disc ignores
  this; judge whether it shows.

## Tests

- Synthetic scene with known depth and aperture: the added blur matches the
  formula, and the in-focus plane is untouched.
- Slider at 0: bit-identical output, golden hashes unchanged.
- No halo: a bright subject on a dark background, and the reverse.
- A flat field stays flat, with its brightness unchanged.
- Preview equals export in `test_upstream`; sidecar round trip.
- A photo without usable edges is left alone.
