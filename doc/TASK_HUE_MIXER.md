# Task: Hue mixer

Status: plan confirmed 2026-12-21. The core and its unit tests are done.
The hue-field constants wait for automatic CA correction
(`doc/TASK_AUTO_CA.md`), because they must be tuned on what CA
correction leaves behind.

## Goal

Let the photographer say "brighten reds, darken blues" directly: eight hue
bands, each with an EV slider, which change the grey a colour turns into.
The control is global; a per-mask version is a later, separate task.

## Decisions (from the interview)

| # | Decision | Choice |
|---|---|---|
| 1 | Relation to the colour filter | Independent control. The filter (weights, Channel Brightness, Strength) stays as it is. |
| 2 | Hue space | Oklab, reached from camera RGB through the camera matrix |
| 3 | Per-mask variant | Later, separate task |
| 4 | Bands | 8 named: red, orange, yellow, green, aqua, blue, purple, magenta |
| 5 | Highlight Ceiling | One soft cap on the combined filter × mixer gain |
| 6 | Noise and edges | Built-in edge-aware smoothing of the hue field, plus a chroma ramp that leaves neutral pixels alone |
| 7 | UI | Band sliders, targeted adjust tool, affected-area overlay |
| 8 | Range | ±2 EV per band |
| 9 | Placement | Own section "Hue Mixer", directly below Filter; Highlight Ceiling moves there |
| 10 | Presets | Film and filter presets neither set nor reset the mixer |
| 11 | Targeted tool | Spreads the drag over bands by the clicked pixel's band weights |
| 12 | CLI | `--hue-mix red=+0.5,blue=-1` (omitted bands are 0) |
| 13 | Weighting (confirmed after real-image tests) | Full slider for clearly coloured pixels (C/L above about 0.08, e.g. the sample's light-blue sky); only near-grey pixels fade out. Making the effect proportional to chroma was rejected: it hid artifacts by weakening the effect. |
| 14 | Colour fringes | Fix at the source: automatic lateral CA correction on the Bayer data (`doc/TASK_AUTO_CA.md`). Then a **shared colour-cleanup step** (median + guided filter on the colour only) that both the colour filter and the mixer read, for what is left (axial CA, demosaic false colour). |

## Model

For each pixel:

```
mixer_gain = 2^( s · Σ_b w_b(h) · ev_b )
total_gain = ceiling( filter_gain^strength · mixer_gain )
mono_out   = clamp(denoised_neutral · total_gain, 0, white)
```

- **Independence.** Both gains are per-pixel changes to luminance, so they
  multiply and the order doesn't matter. `h` and `s` are measured on
  `pi.base_rgb`, after dehaze and adaptive denoise but **before** Filter
  Denoise. So neither the filter choice nor the Filter Denoise slider
  changes which pixels a band touches. The filter's Strength exponent does
  not apply to the mixer.
- **Hue `h`.** WB-balanced camera RGB → linear Rec.709/sRGB
  (row-normalised `rgb_cam` derived from `cam_xyz`; this logic already
  exists in `src/ahd_demosaic.cpp`, factor it out into a shared helper)
  → Oklab. `h = atan2(b, a)`. TIFF input: assume linear Rec.709
  primaries. Greyscale sources: the mixer is disabled.
- **Band windows `w_b(h)`.** Raised cosines over hue. Each band reaches
  from its neighbour's centre on one side to its neighbour's centre on the
  other, so the windows sum to exactly 1 everywhere. Centres are uneven:
  the Oklab hues of reference red, orange, yellow, green, aqua, blue,
  purple and magenta (about 29°, 55°, 110°, 142°, 195°, 264°, 300° and
  328°; exact values fixed in code and listed in the DEVLOG).
- **Chroma ramp `s`.** 0 for neutral pixels, rising smoothly to 1 for
  clearly coloured ones. Greys never move, so auto exposure (which
  measures the neutral mono) is unaffected. The ramp is based on relative
  chroma (C/L) so that dark saturated objects still respond. Whether the
  threshold should scale with the local noise level is settled by
  experiment E1.
- **Smoothing.** A median, then a guided filter, on Oklab a/b (guided by
  L), run before `h` and `s` are taken. This becomes the shared colour
  source of decision 14. It suppresses chroma noise in shadows and colour
  fringes at edges (CA, demosaic) without letting the gain bleed across
  luminance edges. Radius and ε are fixed by experiment, not exposed in
  the UI.
- **Ceiling.** The existing soft Reinhard cap on gains above 1, now
  applied to the product. Darkening is never capped.

## Pipeline integration (`src/upstream.cpp`)

- **New cached step "Hue field"**, keyed on `rgb_gen`. It holds `h` and
  `s` per pixel, smoothed. It runs only when the mixer is non-zero and the
  source has RGB. While a slider is dragged, the first computation waits
  for release, like chroma denoise does today.
- **Mixer gain** comes from a 1D lookup table over hue (Σ w_b·ev_b) and
  `2^(s·lut)`, so a slider drag costs one lookup and one exp2 per pixel.
  It is keyed on the hue-field generation and the 8 EVs.
- **`filter_active()` becomes "gain active"**: filter non-neutral OR mixer
  non-zero. `apply_gain_map` takes the optional mixer map. Combining with
  the filter gain and the ceiling happens per pixel in one pass, keyed on
  both generations, strength and ceiling.
- **The DNG includes the mixer**, which sits before it, as the filter does.
- **CPU only.** The step is upstream, so preview and export share it and
  `test_upstream` (incremental vs fresh render bit-identical) covers it.

## Data and plumbing

- `UserParams::hue_mix` — `float ev[8]`, plus `is_zero()`.
- Sidecar key `hue_mix` (array of 8, absent means all zero);
  `test_sidecar.cpp` round trip; `edit_history.cpp` equality.
- CLI `--hue-mix` setter in `cli_parser.cpp`, with unknown band names
  rejected; a `golden_exports` entry.

## UI

- **"Hue Mixer" section**, collapsible, below Filter.
  - Eight ±2 EV sliders, each labelled with a small swatch of its band
    colour.
  - A reset button.
  - Highlight Ceiling at the bottom of the section, its tooltip saying it
    caps filter and mixer together. It is removed from the Filter
    section.
- **Targeted adjust tool**: a toggle button in the section.
  - While it is on, clicking a preview pixel maps it back to sensor
    coordinates (inverse geometry, as luminance-mask sampling does) and
    reads that pixel's smoothed hue and `s`.
  - Dragging vertically adds Δ·w_b to every band, so the clicked spot
    moves by exactly Δ EV (scaled by `s`).
  - A marker shows the sampled point, and the bands it moves are
    highlighted in the slider list.
  - One undo entry per drag.
- **Affected-area overlay**: while a band slider is hovered or dragged,
  the preview is tinted by `w_b·s`.
  - This needs the band-weight map in display space, which means warping
    it through geometry and the viewport like the mono scene. It is
    computed at preview resolution (bilinear is enough for an overlay) and
    only while the overlay shows.
  - This is the costliest UI piece. If it turns out disproportionate, I
    will come back to you before building it another way.

## Experiments (before fixing constants)

On the sample ORF plus at least one high-ISO raw with saturated colours:

- **E1 Smoothing and ramp.** Measure the σ of the mixer gain in flat
  coloured patches (blotchiness), and gain profiles across colour edges
  (halos), for guided-filter radii of about 2–16 px and the chroma-ramp
  variants (fixed C/L vs noise-scaled). Then a visual check at 100 % with
  ±2 EV on a band.
- **E2 Cost.** Hue-field time and per-drag time on a 16 MP Release build.
  Target: per-drag well under 50 ms.
- **E3 Band check.** A synthetic hue sweep: verify that the windows sum
  to 1, that the band centres hit their named colours, and that neutral
  pixels get exactly ×1.

Results go in DEVLOG.

## Tests

- **`test_hue_mixer.cpp`**:
  - all-zero EVs give gain exactly 1;
  - neutral pixels give 1 for any EVs;
  - a pixel at a band centre with s = 1 gets exactly 2^ev;
  - windows sum to 1;
  - the gain is continuous across hue 0/360°;
  - the ceiling applies to the combined gain.
- **`test_upstream`**: add mixer edits to the incremental-vs-fresh cases.
- **`test_sidecar`** and **golden**: as above. The existing golden hashes
  must not change; only the new entry is recorded.

## Docs

- `PLAN.md`: add a pipeline line after the colour filter, and a design
  decision on independence and hue space.
- `DEVLOG.md`: an entry with the measurements.
- `NEXT_STEPS.md`: mark the item done and keep the per-mask variant as a
  follow-up.

## Order of work

1. Factor out `rgb_cam`; build the hue field and mixer core with unit
   tests (E3).
2. Experiments E1 and E2; fix the smoothing and ramp constants.
3. Upstream integration, `UserParams`, sidecar, history, CLI, golden.
4. UI: section, sliders, moved ceiling.
5. Targeted adjust tool.
6. Affected-area overlay.
7. Docs.

## Findings so far (2026-12-21)

- **The camera matrix must balance columns, not rows.**
  `camera_to_srgb_matrix()` in `src/colour_matrix.h` follows LibRaw
  (sRGB → camera, normalise the rows, invert). AHD's copy is wrong
  (BUGS.md Bug 7).
- **E2 cost**: the hue field (r 4) takes 0.7 s at 16 MP, once per source;
  the per-drag gain takes 20 ms.
- **E1 on the synthetic sample** (4× downsampled, mosaic + noise + RCD):
  guided smoothing reduces flat-area gain error at ISO 1600 and above.
  Most of the remaining error is demosaic false colour, which a 4×
  downsampled scene exaggerates.
- **Real sample**: the light-blue sky is stable in hue in open areas
  (245–261°, ±6° pixel noise). The outlines come from lateral CA fringes
  next to branches (hue 184–277°). A 7×7 median + guided r8 removes most
  of them; lens correction alone does not.
- Harness: `scripts/hue_mixer/huexp.cpp`.
