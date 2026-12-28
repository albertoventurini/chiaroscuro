# Chiaroscuro — Plan

What the pipeline is today, the decisions behind it, and what's left to do.
History lives in `DEVLOG.md` and git; this file describes only the current
state.

## Premise

The best monochrome comes from the best RGB. The 2026-12 ground-truth study
(DEVLOG 2026-12-06) found that a mono-specific single-frame demosaic does
not beat a good colour demosaicer: separating luminance from the chroma
carriers is the hard part either way. So the pipeline is built in two
halves:

1. **Upstream:** make the cleanest possible full-resolution linear RGB.
2. **Mono and display:** give the photographer precise control over how
   colour maps to grey, and over tone, local contrast and texture.

## Pipeline

```
RAW (LibRaw) or TIFF
  │
  │  Bayer domain (float); LibRaw has already applied any tone curve in the file
  ├─ subtract black       per channel
  ├─ normalise channels   white balance: camera | daylight | none | custom; min(mul) = 1
  ├─ equalise noise       attenuate WB-amplified channel noise (darktable profiles)
  ├─ lateral CA           realign R/B to G, measured from the image; port of
  │                       RawTherapee 5.11 CA_correct_RT, bit-identical (on by default)
  │
  │  Demosaic → linear RGB
  ├─ RCD (default)        port of RawTherapee 5.11, bit-identical to upstream
  │    alternatives: amaze-native, bilinear, libraw, jddcnn, native (legacy)
  │
  │  RGB domain
  ├─ lens correction      lensfun, optional
  ├─ adaptive denoise     noise-relative, pixel-tight detail mask; luma and chroma both edge-avoiding
  ├─ denoise              on Rec.709 luminance, put back into R, G, B by adding the difference;
  │                       wavelet (default) | NLM | BM3D (CPU or GPU)
  ├─ shake removal        on the same luminance, optional; camera path measured from the photo
  ├─ dehaze
  │
  │  RGB → mono
  ├─ desaturate           Rec.709 luminance
  ├─ colour filter        per-pixel gain map from chroma-denoised RGB, strength exponent
  ├─ hue mixer            per-band EV by hue × colour strength, in linear light; ceiling on filter × mixer
  ├─ capture sharpen      Richardson–Lucy, joint-bilateral adjoint, detail mask (shared with pixel sharpen)
  ├─ pixel sharpen        noise-adaptive, overshoot-limited
  ├─ geometry             rotation + perspective, one homography, Lanczos-3
  │
  ├─→ linear mono DNG (16-bit)
  │
  │  Display chain (CPU and GPU twins, cached per module)
  ├─ exposure             auto (zone-based, from the neutral mono) or manual EV
  ├─ tone curve           preset curve + contrast controls, the four tone sliders, then Zones
  ├─ fine details / local contrast   local Laplacian on lightness (L*), per-zone
  ├─ wavelet CbDL
  ├─ structure, clarity   USM (structure zone-weighted); pixel-scale noise left out by the detail mask
  ├─ sRGB gamma
  ├─ coating unevenness   alternative-process presets
  ├─ grain                particle model
  ├─ masks                linear, radial, luminance, path, brush; local copies of the above, split toning
  │
  └─→ JPEG (8-bit), with EXIF
```

Edits are `UserParams`, saved as JSON sidecars and replayed on headless
export (`--no-gui`). Command-line edit options are setters on `UserParams`,
applied over the sidecar (or the preset) by `resolve_user_params()`;
`Options` holds only load-time and output settings. Loading stops after lens correction (it also applies
adaptive denoise and dehaze, only to set the auto exposure); everything from
adaptive denoise to the DNG is `render_mono()` (`src/pipeline_runner.cpp`),
which reads only `UserParams` and is the one path every export takes.

Adaptive denoise through pixel sharpen is `update_upstream()` (`src/upstream.cpp`),
shared by export and the preview. It is incremental: each step reruns
only when its inputs change, and while a slider is dragged the slow steps
wait for release. Export runs it once from an empty state on the CPU; the
preview keeps one state per image and passes GPU twins for wavelet and
chroma denoise. `test_upstream` checks that the preview's incremental
result after any edit is bit-identical to a fresh export render.

In the editor, the slow steps and exports run on a background thread
(`src/background_job.cpp`), one job at a time; the window keeps showing the
last finished photo and tone edits stay live. The toolbar shows the running
step with a progress bar. A changed setting cancels a step whose result is no
longer wanted; every step checks for this as it reports progress. Exports
work on a copy of the settings, queue up, and are finished before the window
closes. The main loop must never wait without a limit: GNOME reports a window
that does not answer for 5 s as stuck.

## Design decisions

- **Linear DNG as the archival output.** It keeps camera identity and
  metadata in a standard form; darktable recognises monochrome DNG and turns
  off demosaic, white balance and colour modules. A mosaic DNG with mono hints
  would just make darktable set R=G=B and lose our normalisation and filter.
- **Colour filter as a post-demosaic gain map**, not as Bayer-domain
  weights. Demosaicing and denoising see the unweighted sensor data; the
  filter then decides grey tones from clean RGB. The strength exponent and
  the chroma-denoised gain source trade noise against halos (DEVLOG
  2026-03-13).
- **Hue mixer next to the filter, proportional to colour strength.** Eight
  hue bands, each ±3 EV, multiplied with the filter gain before the ceiling.
  Hue and strength are read in linear light, the effect rises steadily from
  grey, and the bands are wide and overlap. So an edge pixel (a blend of two
  colours) lands close to the same blend of the two outputs, as under an
  optical filter, without any edge treatment. The costs: a pale sky moves
  less than a deep one for the same slider, and neighbouring bands (red and
  orange, blue and purple) are not independent (`doc/TASK_HUE_MIXER.md`).
- **Brush masks are stored as strokes, not pixels.** A stroke is a line of
  points (0..1 of the image) with a radius (part of the diagonal), softness,
  strength and paint/erase, and is drawn afresh on every grid, so preview and
  export agree. Within a stroke, coverage depends only on the distance to the
  line, not on mouse speed. Between strokes it builds up: painting covers a
  fraction of what is still uncovered, erasing removes a fraction of what is
  covered. Strokes never change once made; undo steps share them, and the
  sidecar writes each once (`strokes`) and refers to it by index.
- **Each mask shape has its own mode.** Shapes apply from top to bottom: add
  (maximum), subtract or intersect (minimum), each optionally inverted first.
  The mask's own Invert flips the final result. Feathering and blur come last.
- **Masks are placed on the photo after rotation and perspective**, and stay
  fixed to the frame when these change. Luminance masks and feathering are made
  from the corrected photo; the preview reads only the pixels it needs of it
  (`WarpSampler`).
- **One definition of the zones** (`include/raw_mono/zones.h`, with a twin for
  the shaders). Zone n is L* 10n of the finished photo; Shadows 0–II, Darks
  III–IV, Lights VI–VII, Highlights VIII–X, V the crossover. Neighbours cross
  over smoothly at 2.5, 5 and 7.5, and the weights add up to 1.
  - *Tone sliders* come after every other tone control but Zones, so they pick
    and move finished tones; 0.1 is one zone. They fade out at the ends: black and white
    stay put. Opposite moves never merge tones.
  - *Structure, Fine Details, Local Contrast* read the zone from the tone they
    work on: only gamma, which the display undoes, comes after. They reach black
    and white in full.
  - *Color Tint* uses the grey tone, before the tint darkens it.
  - *Tone tooltip and Shift+scroll:* the tooltip shows the finished zone and the
    slider that moves it. *Zone lines in the curve editor* mark the input that
    prints as each zone, so they move with the curve.
  - Effects, grain and masks change tones locally after the curve; the tooltip
    leaves them out. Auto exposure keeps its own exposure zones (stops).
- **Zones tool: groups first, single zones after** (`include/raw_mono/zone_moves.h`).
  Mock-up: https://claude.ai/artifact/7zi2bTonwF1qhM5JW6KyQs
  - A zone's move = its share of the four group moves + its own fine-tuning,
    stored separately (4 + 11 values), so moving or resetting a group keeps the
    fine-tuning. The unit is zones, not EV: one EV is less than a zone in deep
    shadows and more than two near white. Range ±1 for the total.
  - Shares are `zone_group_move_weights()`, chosen so that groups alone never
    reverse tones. Zones 0 and X move only with their own sliders, 0 only up and
    X only down.
  - Neighbouring zones stay 0.1 apart (`MIN_TONE_SPACING`, shared with the tone
    sliders). Zones that collide get the closest ordered placement (isotonic
    regression), and their achieved value shows in amber.
  - Between zones the curve is smooth, and keeps at least a tenth of every
    distance too. A single zone acts up to its neighbours; moved by more than
    0.6 it presses against one, and tones just beyond move by up to 0.12.
  - It is the last step of the tone curve, after the tone sliders: the tool
    promises to move the zones seen in the photo, and the sliders keep acting
    as they do without it.
  - In a mask it comes on top of the photo's own setting, with its full range.
  - Pointing at a zone or group tints its tones in the preview, inside the mask
    when editing one. A film preset resets the tool, like the tone sliders.
- **One header for every tool with an on/off setting** (`ToolHeader()` in
  `src/preview_custom_widgets.cpp`): arrow, switch, name, short status. Dehaze
  and Clarity (in Effects), Film Grain, Coating Unevenness, Lens & Shake (lens
  correction, shake removal), Noise (adaptive denoise, denoise), Sharpening
  (capture, pixel).
  - A switch, not a checkbox: options inside a tool, such as Edge-aware, are
    checkboxes, and on/off should look different.
  - The status makes a closed tool readable: `off`, its main setting, progress
    while it runs, or why it can do nothing (`no profile`, `no shake`, `needs
    colour`).
  - Switching on opens the tool, switching off closes it. Off keeps the
    settings, in the sidecar too; an open tool that is off shows them greyed out.
- **Fine Details and Local Contrast work on lightness**, not on linear light: the
  filter treats equal differences alike, so they must be equal steps to the
  eye. The same setting then has the same strength at every tone.
  - The setting is the boost: +1 doubles the contrast of small detail, -1
    removes it. It fades out as differences grow past two zones, so edges stay.
    Small differences are never boosted more than that, or noise and faint
    gradients would show.
  - The fast, naive and Fourier variants and the GPU compute the same filter.
- **32-bit float everywhere inside, 16-bit DNG and 8-bit JPEG out.**
- **exiv2 for metadata**, so MakerNote, lens and GPS data carry over in one
  step.
- **Display modules have GPU twins** for real-time sliders; export runs
  the CPU versions, so the two must stay visually equivalent. Upstream,
  the preview and export share one step sequence and parameter mapping
  (`update_upstream()`), and only the GPU denoise twins differ
  (the `upstream_gpu` test requires PSNR above 45 dB).
- **Geometry after the sensor-space steps.** Denoise and capture sharpen
  run before the rotation/perspective warp, where the noise model, the
  noise estimate and the PSF are defined per sensor pixel; resampling first
  would correlate the noise and widen the PSF.
- **Automatic lateral CA correction before demosaic, not the lensfun TCA
  profile.** Measured on 11 photos from four lenses, it removes 75–95 % of
  the R/B misalignment on every one; the profiles range from a large help to
  harmful, depending on how well the lens copy matches. Never both: the
  profile re-adds what the auto step removed. RawTherapee's version is kept
  as is (its corrections only move colour towards G); exact resampling
  aligned 0.01–0.02 px better but drew dark outlines in red-filter mono
  (doc/TASK_AUTO_CA.md).
- **GPL-3.0-or-later**, because the RCD and CA ports are RawTherapee code.
- **Bundled noise profiles.** `--noise-profile` reads darktable's
  `noiseprofiles.json`, vendored unmodified in `third_party/darktable/`
  (pinned to darktable 5.8.0) and installed to `share/chiaroscuro/`.
  Lookup: `$DARKTABLE_NOISEPROFILES`, then the installed copy, then the
  source tree copy. A system darktable is not consulted, so results don't
  depend on which darktable (if any) is installed.
- **Both denoisers before dehaze.** Dehaze amplifies noise by a different
  amount at every pixel. After it, noise no longer depends on brightness
  alone, which the noise profile, the measured noise and adaptive denoise's own
  noise model all assume. Denoise works on luminance, so its change is added
  to R, G and B; the filter and the hue mixer read that RGB, with or without
  dehaze. The order is fixed, with no option (DEVLOG 2026-12-23).
- **Lens correction stays before denoise.** Its resampling makes the noise
  slightly uneven, but denoising first gained only 0.3 dB for wavelet with a
  profile and nothing for BM3D.
- **Shake removal is geometry and statistics, not a trained model**
  (`src/shake.cpp`, `src/shake_solver.cpp`). During a short exposure the camera
  turns smoothly, so six numbers (yaw, pitch and roll, each linear and
  quadratic in time) and the focal length give the blur at every point of the
  frame. Nothing is invented: detail comes back only where the photo holds it.
  - *Is there shake?* The photo is changed only if a straight path predicts
    tiles it was not fitted to better than round softness does (signed-rank
    test, p < 0.001), and is longer than twice the path's uncertainty.
  - *Path:* measured on the source, before any denoise, and kept until the
    source changes. It is typically good to 0.1-0.4 px, but on a real photo it
    depended on the choice of tiles (0.3 to 0.7 px, DEVLOG 2026-12-24).
  - *Restoration:* every pixel is weighed by its noise plus the error that a
    path 0.3 px off would cause. Clipped pixels only say "at least this
    bright". A pixel gets darker only by more than two uncertainties explain:
    that error, and the unknown amount of light that clipped areas spill. This
    keeps black bands away from lights. It brightens edges a little (at most
    0.02 EV over 250 px in the sample) and leaves some blur right beside
    clipped lights.
  - *Place:* after denoise, whose noise model describes the photo as shot, and
    before dehaze, which makes noise uneven.
  - *Controls:* strength, and how much of the removed noise to put back (taste).
    The result is kept, so both follow at once. The smoothing strength (0.3 of
    the noise) and the tile sizes are judgement calls.
  - *Limits:* moving subjects, missed focus and photos too small for 10 tiles of
    512 px are not handled.
- **Denoise takes its noise level from the profile when there is one.** The
  level then follows brightness, which a single number cannot. In flat
  areas of real photos the profile formula gives about 0.7–0.95× the measured
  mono noise. That is an empirical match: the profile alone is well below the
  raw noise, and the formula overstates what demosaic passes on (DEVLOG
  2026-12-23). It is not used after `libraw` or `jddcnn`, or when adaptive
  denoise is on, since that removes most of the noise first.
- **Otherwise denoise measures the noise in flat blocks**
  (`noise::measure_flat_noise()`), which includes every photo opened without
  `--noise-profile`, and TIFF input. At each brightness it takes the blocks
  with the least coarse detail, reads their fine detail as noise, and fits
  variance = a·Y + b. Texture shows at several scales, noise is mostly fine,
  so this keeps texture out. Blocks where red or green is clipped at white
  or black are skipped: they have lost their noise (blue hardly counts in
  luminance). A photo with no flat area
  still reads too high. A sigma set by hand goes first. Chroma denoise still
  uses the single MAD number, which counts texture as noise; for colour at full
  size that is nearly right.
- **Adaptive denoise uses the same measurement** for luminance and colour. The
  noise model gives the strength of the finest layer's noise; how coarse the
  noise is, measured in the same blocks, gives the other layers. Neither is
  measured in blocks picked for having little fine detail: those are texture in
  a photo with few calm parts. A small calm area is enough (DEVLOG 2026-12-23).

## Roadmap

Tasks are independent unless a dependency is stated.

Image quality:
- [ ] Highlight recovery: rebuild clipped pixels from the unclipped channels
  next to them.
- [ ] Hot/dead pixel correction in the Bayer domain, against same-channel
  neighbours.
- [ ] Row/column banding correction.
- [ ] Finish the RCD checks the spec left open: highlights, full-resolution
  visual review, colour filter gain map, timing (`doc/TASK_RCD_DEFAULT.md`).
- [ ] X-Trans sensors (Fujifilm).
- [ ] CFA-removed (monochrome-converted) cameras.
- [ ] Handheld burst merge, from the research in `scripts/burst_*`
  (DEVLOG 2026-12-06).

Controls and layout (agreed 2026-12-26):
- [ ] Histogram as a readout: finished tones on the zone scale, clipping
  warnings, a marker for the tone under the pointer, live while dragging. The
  curve editor moves to Tone, in a collapsed part.
- [ ] Colour filter and hue mixer in one section.
- [ ] Red filter: darken blue much more. Today a typical blue sky gets only
  about 0.4 EV darker, and pure blue slightly brighter. Check noise and edges.
- [ ] Channel Weights: no jump when leaving neutral. Equal weights now mean
  "no filter" (Rec.709), so the first small change switches to a plain average
  of R, G and B. Neutral should be the Rec.709 weights themselves.
- [ ] Effects: each tool in its own expandable part, with the shared tool
  header, Amount visible, zone sliders folded; hide LLF Mode (debug).
- [ ] On/off switch, in the shared tool header, for the ten tools that have
  none: Structure, Fine Details, Local Contrast, Wavelet Detail Levels, Color
  Tint, Basic, Color Filters, Hue Mixer, Tone, Zones. Off keeps the settings.
  To decide: what off means in a mask.

Creative controls:
- [ ] Halation / glow (salvaged from the rejected Spektrafilm ADR).
- [ ] Vignette.
- [ ] Auto levels.
- [ ] Tune colour filter presets and film presets against real images and
  film scans.

Output and workflow:
- [ ] Resize (Lanczos-3) and output sharpening after it.
- [ ] Batch export (`--outdir`, several inputs).
- [ ] Fuller metadata: XMP, IPTC, lens data; embedded DNG thumbnail.

## References

- [AccuRaw Monochrome](https://www.mcguffogco.com/accurawmonochromemac) —
  closest existing product
- [darktable monochrome guide](https://docs.darktable.org/usermanual/development/en/guides-tutorials/monochrome/)
- [RawTherapee toolchain pipeline](https://rawpedia.rawtherapee.com/Toolchain_Pipeline)
- [LibRaw C++ API](https://www.libraw.org/docs/API-CXX.html)
- [DNG Specification 1.6](https://paulbourke.net/dataformats/dng/dng_spec_1_6_0_0.pdf)
- [Realistic Film Grain Rendering (IPOL)](https://www.ipol.im/pub/art/2017/192/article_lr.pdf)
- [Stochastic grain synthesis (Aurélien Pierre)](https://eng.aurelienpierre.com/2023/07/stochastic-photographic-grain-synthesis-from-crystallographic-structure-simulation/)
- [Zone System](https://en.wikipedia.org/wiki/Zone_System)
