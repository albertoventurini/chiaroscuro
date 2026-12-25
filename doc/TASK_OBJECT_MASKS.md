# Task: Object masks (click to select)

Status: spec, 2026-12-25. Nothing built, no model downloaded or measured.
Replaces `TASK_ML_SEGMENTATION_MASKS.md` (in git history), which was about
automatic Sky / Subject masks. Do this task before
`TASK_BACKGROUND_BLUR.md`.

**Goal:** click a thing in the photo and get a mask of it, to use like any
other mask shape.

How to read this: **Decided** was settled with the user. **Proposed** is a
recommendation the user has seen, or a detail added here; check it against
the prototype, and ask before departing from it. **Open** needs an answer.

## Decided

1. Selection is by clicking only. No menu of "Sky", "Subject" or other
   classes, and no automatic masks.
2. Masks come before background blur.

Set aside: saliency and class models (U2-Net, BiRefNet, SkyWater-Seg,
DeepLab), text prompts, masks by depth.

## Proposed design

### Model

SAM 2.1, as in darktable 5.6 (which also offers SegNext). An encoder analyses
the photo once; a small decoder turns clicks into a mask.

| ONNX files (onnx-community) | encoder fp32 / fp16 | decoder fp32 / fp16 |
|---|---|---|
| [tiny](https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX), 39 M parameters | 134 / 67 MB | 21 / 10.5 MB |
| [small](https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX) | 162 / 81 MB | 21 / 10.5 MB |

- Licence: [Meta's README](https://github.com/facebookresearch/sam2) puts the
  checkpoints under Apache 2.0.
- Each model is an `.onnx` file plus an `.onnx_data` file; both are needed.
- The conversions have no documentation. Read tensor names, input size and
  normalisation from the files and check them against Meta's code.
- In [Meta's predictor](https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_image_predictor.py):
  point label 1 = include, 0 = exclude. One click is ambiguous (button, shirt
  or person?), so it returns three masks with quality scores; with several
  clicks a single mask is advised. The previous 256×256 logits can be fed
  back in to refine a mask.

### Input image

Models expect an ordinary-looking photo, so build one:

1. Start from `ProcessedImage::pre_dehaze_rgb` (after lens correction, before
   the colour filter), so tone and filter edits never change a mask.
2. Convert to linear sRGB with `rgb_to_srgb`.
3. Set a fixed exposure from the image itself, not from the user's EV.
4. Apply the sRGB curve.
5. Turn it upright. The pipeline works in sensor orientation and rotates only
   on output, and models do worse on sideways photos.
6. Downscale with proper averaging to the model's input size.

Grayscale TIFF has no colour: repeat the grey in three channels.

### Interaction

- New shape "Object" in the mask panel, beside Brush and Luminance.
- Click = select, further clicks = add, modifier-click = exclude. Brush uses
  Ctrl for erase, so use Ctrl here too. Space+drag and middle-drag pan, as
  with Brush.
- Show include and exclude points on the photo; let them be deleted.
- Each click is one undo step.
- Turn the overlay on when the mask has no adjustments yet, as Brush does.
- The encoder runs through `BackgroundJob`, with its own `WorkStep` name and
  real progress if ONNX Runtime allows it. Start it when an Object shape is
  added, not when a photo is opened. Never block the main loop.

### Data model

- `ObjectParams` joins the `ShapeParams` variant: a list of points
  (x, y, include) and the id of the model used.
- Invert, Add / Subtract / Intersect, Blur, Feathering, undo and named
  snapshots then work as for other shapes. "This object, but only where I
  brushed" needs nothing new.
- **Store the points in source coordinates** (before rotation and
  perspective), mapping clicks through the inverse homography as the hue
  picker in `src/preview.cpp` does. Other shapes are stored in output
  coordinates, but an object should stay selected when the horizon is
  straightened, and the encoder need not run again.
- The mask is computed in source coordinates, then warped by the geometry.
- Changing lens correction moves the source, so the encoding is redone.
- The sidecar holds points and model id, not pixels. The mask is recomputed on
  load and on headless export. Keep the encoding for the session.
- If the model is missing or different, say so. Never export silently without
  the mask or with another one: an export must fail with a clear message.

### Edges

The decoder's logits are 256×256, about 18 px per sample on a 4640 px wide
photo. The mask must be refined against the photo, always and not only when
the user sets Feathering:

- Upsample the logits, not a thresholded mask.
- Refine with a guided filter whose guide is the **colour** image: a red
  filter can make a sky and a wall the same grey. `guided_filter()` takes a
  single-channel guide today, so this needs the colour version (He et al.
  2013).
- The radius follows from the size of one logit sample in photo pixels. It is
  not a tuning number.
- Refine at a resolution that gives the same edge in preview and export
  (Bug 19 was a mismatch of this kind).

If hair and branches are still poor, the next step is running the model again
on a crop around the object. Ask before adding it.

### Runtime and model files

- ONNX Runtime as an optional CMake dependency, with a `HAS_ONNX` gate like
  `HAS_LENSFUN`. Without it the app builds, and "Object" is greyed out with
  the reason.
- Debian 13 has `libonnxruntime-dev` 1.21. Check that it runs these models.
- Models are not in git. Look in `~/.local/share/chiaroscuro/models/`.
- Keep the runtime wrapper and the input-image code apart from the mask code:
  background blur may use both.

## First: a mask bug that would hit this feature

With rotation or perspective, the GPU preview builds luminance masks and
Feathering from `es.upstream.scene`, which is the photo *before* geometry,
and then applies them to the warped photo (`src/preview.cpp:839` and
`:2293`). Export uses the warped photo for both. Found by reading the code;
**reproduce it before fixing it**, then record it in `BUGS.md`.

The other mismatch found at the same time, blur and feathering differing
between preview and export, has since been fixed (Bug 19).

## Prototype (before any C++)

A Python script in `scripts/object_masks/`, run on the user's own RAWs.
Needs, **from the user, not yet given**: their OK to download the models and
the ONNX Runtime package from PyPI, and a folder of RAWs (branches against
sky, a portrait with hair, a portrait-orientation frame, a landscape).

It must answer:

1. Tiny or small, fp32 or fp16: is there a visible difference?
2. Encoder time, time per click and peak memory on the user's laptop
   (14 threads, 15 GB, no discrete GPU).
3. Do one to three clicks select what the user meant? With one click, is the
   mask with the best score the right one?
4. Are edges good enough after refinement at 100 %?
5. Does the input recipe matter: exposure, upright or sideways?

Show the user overlays and masked exports, then agree on the design before
building.

## Open

- How models get installed: a script, a button in the app, or by hand. A
  download from inside the app needs the user's agreement and a checksum.
- Whether to offer the three candidate masks of the first click ("smaller /
  larger"), or only the best one.
- Whether distributed Linux and macOS packages include ONNX Runtime.

## Tests

- Sidecar round trip of `ObjectParams` in `test_sidecar`; undo and history.
- Input image: colour matrix, orientation (all EXIF values), size.
- Clicks and masks under rotation and perspective land on the same object.
- Refinement gives the same edge at preview and export size.
- Mask logic runs on stored logits, so fast tests need no model. One `slow`
  test runs the real model and is skipped when the file is missing.
- A build without ONNX Runtime compiles and passes.
- Exports without an Object shape keep their golden hashes.
