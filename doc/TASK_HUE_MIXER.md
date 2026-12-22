# Task: Hue mixer

Status: done; rebuilt 2026-12-22 (next section). Everything after that
section is the record of the first version. Where they differ, "Current
design" holds.

## Current design (2026-12-22)

```
mixer_gain = 2^( s · Σ_b w_b(h) · ev_b )
s = (max − min) / (R + G + B) / 0.5
```

h (hexagonal hue) and s are read in linear sRGB after a 0.8 px Gaussian
blur. Each w_b is a triangle between the neighbouring band centres, widened
by a Gaussian (σ 20°) and scaled to peak at 1. No chroma threshold, no
guided filter, no blend fit.

**Why.** Under an optical filter, a blend of two colours comes out as the
same blend of the two filtered colours. Only a linear RGB mix does that
exactly; a hue mixer has to stay close to it:

- *No levelling off.* The first version's ramp reached full effect at C/L
  0.08, below an ordinary blue sky (0.10–0.25), so a blend kept or lost the
  whole effect at once. No edge treatment repairs that where most pixels are
  blends (bare twigs). A gentler ramp that still levelled off drew webs
  around twigs.
- *Linear light.* In Oklab the path between two blended colours bends.
- *Wide bands.* Blue sky blends into red berries through purple. Oklab puts
  purple only 30° from blue, so the blue band let go there and drew rings.

Decision 13 had rejected proportionality because it "hid artifacts by
weakening the effect"; at equal sky darkness that is not so. Decision 2
(Oklab) is replaced, and the windows no longer sum to 1.

**darktable.** Its color equalizer (per hue, guided filter) does warn about
halos, but its color calibration, the usual way to make B&W, does not have
the problem: gain 1 + 3·Σ k_c·c/(R+G+B), per pixel, no neighbourhood step.

**Alternatives, at equal sky darkness** (−1.55 EV; `scripts/hue_mixer/`,
seven photos). Sky noise in %; rims are the worst excess over the optical
result on synthetic blends of each photo's sky with a twig and a red berry:

| | 674 | 0643 | 3365 | 3266 | 671 | em10 | 680 | twig | berry |
|---|---|---|---|---|---|---|---|---|---|
| first version, no fit | 15.7 | 5.6 | 12.2 | 7.3 | 4.8 | 15.0 | 25.5 | 8–45 | 72–130 |
| Oklab, levelling off, blur 1.2 | 11.5 | 5.5 | 10.1 | 3.5 | 4.9 | 9.3 | 18.0 | 2–18 | 72–130 |
| shipped, no blur | 17.2 | 10.0 | 11.3 | 5.3 | 7.6 | 16.2 | 18.1 | 3–16 | 37–95 |
| **shipped (blur 0.8)** | 15.2 | 7.6 | 10.2 | 4.2 | 6.5 | 14.6 | 14.9 | 3–16 | 37–95 |
| linear RGB mix | 24.8 | 18.3 | 15.3 | 14.8 | 14.3 | 23.8 | 25.9 | 0 | 0 |

The noise figure includes some texture, as the flattest patches are not
perfectly flat. The rims leave out the blur; on a 1 px wide edge it adds up
to 24 % beside a white object (`test_no_rim_or_halo_at_edges`). The linear
mix clipped to black on three of the seven. The second row was built first
and dropped after its exports showed the rings and webs at 100 %.

**Scale.** Blue EV needed for −1.55 EV of sky: 1.2–1.9 for deep blue,
2.5–4.1 for pale, so the palest skies cannot get there within ±3 EV
(decision 8 was ±2).

**Known limits.** A light rim around red objects on darkened blue sky at
100 % and above; a soft one beside dark leaves on very pale sky at blue −3
(E-M10 sample). Red/orange and blue/purple overlap strongly.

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

## Findings after CA correction (2026-12-22)

Sample tree crop, sky mix (blue −2, aqua −1, green +1, orange +0.5),
`build-huexp/hue_mixer_sky_after_ca.png` and `hue_mixer_blend_model.png`.

- **CA correction removed the coloured fringe outlines** along the twigs;
  without smoothing (r0) only thin edge lines remain, and a 5×5 median
  before the guided filter (m2r4) removes most of those.
- **Bright rims beside dark leaves remain in every colour-smoothing
  variant.** They are not CA. A pixel on a blurred sky/leaf edge is a blend
  of the two colours; its colour is greyish, so it gets almost no gain and
  ends up brighter than the darkened sky next to it. An optical filter
  instead blends the two *filtered* colours: the filtered luminance of a
  two-colour mix is affine in the unfiltered luminance.
- **Prototype of that model:** a guided filter on the output luminance
  F = g·L with L as the guide (r 8), i.e. a local fit F ≈ a·L + b. With
  ε 1e-4 it removes the rims and the leftover edge lines, even without
  any colour smoothing; ε 1e-3 starts to soften the twigs. Not yet
  measured: cost per slider drag (it depends on the gain, so it would run
  on every drag) and whether it should apply to the colour filter's gain
  too (same blend problem).

## Blend fit (adopted 2026-12-22)

Edge treatment for the mixer gain, replacing "smooth the colours first"
as the fix for rims (`blend_fit_guide` / `blend_fit_gain` in
`src/hue_mixer.cpp`). Model: within a window holding two colours, the
optically filtered luminance is a straight line in the unfiltered one,
F = a·L + b. Fitted per 17×17 window from the mixer's own outputs g·L;
a and b are averaged over overlapping windows.

- **Slope pulled towards the window's mean gain**, not towards 0 as in a
  plain guided filter, so an area of one gain keeps exactly that gain with
  its texture (`test_blend_fit_keeps_texture`). ε is relative to the
  window's mean luminance², so exposure does not change the result.
- **Clamped to the window's gain range**: a blend's gain is a weighted
  mean of its components' gains. Without it, windows holding three or more
  colours (dense twigs, Lumix 12-32) overshot into black outlines.
- **Coarse grid** (He & Sun 2015): a and b fitted on a 4× coarser grid
  and interpolated; the final step uses each pixel's own L. Same accuracy
  as the exact fit (within 0.2 points below).
- Weighting the fit by colour confidence was tried and gave nothing.

Measurements (harness modes `fitnoise`, `fittime`, `fitreal`):

- Realistic edge (blue sky / green leaf blended in RGB, real mixer):
  worst brightness error against the optical result 61 % → 6 % at 8 px
  blur, 58 % → 13 % at 20 px (`test_blend_fit_removes_rims`).
- Noise (sample 4× downsampled, mosaic + noise + RCD; RMS output change
  caused by the gain, % of local brightness; reference = clean image,
  fitted):

  | | no noise | ISO 200 | ISO 1600 | ISO 6400 |
  |---|---|---|---|---|
  | mixer alone | 23 | 24 | 27 | 33 |
  | planned smoothing (guided r4) | 16 | 16 | 17 | 22 |
  | fit, no colour smoothing | 7.1 | 7.5 | 8.9 | 11.9 |
  | fit + colour guided r2 | 6.7 | 6.8 | 7.7 | 10.9 |

  With r2 the edge error is 1–2 points higher (12.6 vs 10.8 at ISO 200);
  ε (1e-3 vs 1e-2) makes no difference.
- Cost at 16 MP: luminance part 50 ms once per source; per slider drag
  the fit takes 34 ms, plus 40–55 ms for the mixer gain itself.
- Visual, six photos, crop placed where the fit changes most
  (`build-huexp/blendfit_*.png`): rims gone on all; colourless texture
  (G16 stony ground) unchanged.

Open: colour smoothing with the fit (none or r2; the median and r4 go
either way); whether the fit applies to the colour filter's gain as well
(combined gain, same blend problem); per-drag total ~80 ms vs the 50 ms
target.

### Robust refits (2026-12-22)

The single-pass fit left a soft light halo: the blended edge pixels lift
each window's line, so pure sky within ~16 px of a branch got up to 10–25 %
too bright while the mixer's own gain there was right. Now the line is
refitted with each pixel weighted by its agreement with the previous fit,
w = 1 / (1 + (r/τ)²), τ = 0.1 × fitted luminance, three times
(`BlendFitParams::robust_iterations`). Sky brightening near edges,
mean-brightness measure, at 2–3 / 4–6 / 8–12 px:

| photo | single pass | robust ×3 |
|---|---|---|
| 14-140, branches on sky | +24 / +21 / +11 % | +1 / +1 / +2 % |
| XF10 b, branches on sky | +11 / +9 / +4 % | −5 / +6 / +3 % |
| Lumix 23 mm | +20 / +13 / +6 % | +4 / +4 / 0 % |
| XF10 a, dense twig mass on pale sky | +25 / +18 / +12 % | +33 / +15 / +8 % |

(τ 0.05 or five iterations: no better. The Lumix 12 mm crop has no clean
sky to measure.) Montages: `build-huexp/robustfit_*.png`.

- Works where pure pixels are the majority of each window (isolated
  branches). Fails inside dense twig masses, where the sky pockets are the
  minority: the fit follows the twigs and the pockets stay light, a broad
  glow around the tree. Colourless texture (G16) unchanged.
- Noise test: slightly better than single pass at every level.
- Cost: 290 ms per drag at 16 MP (single pass 30 ms, one refit 110 ms).

### Local colour unmixing, first prototype (2026-12-22)

Idea (local form of soft colour segmentation / matting): in chromaticity
a blend of two colours lies on the segment between them; take pure colours
from locally uniform pixels (k-means per 16 px tile), explain each other
pixel as a two-colour mix, give it the blend of the two filtered colours.
Harness: `unmix_gain()`, modes `unmixedge`, `selfnoise`, montages
`build-huexp/unmix_*.png`.

- Synthetic sky/leaf edge: worst error 0 % at 4 and 8 px blur (robust fit
  1 %, 3 %); 8 % at 20 px (robust fit 9 %).
- Real photos: fails. Most rim pixels are classed pure, because on a
  defocused edge chromaticity changes slowly enough to look uniform over
  5×5 px; they keep the mixer's own wrong gain, so the rims stay.
  No sky halo by construction (pure sky keeps its gain).
- Noise, method against itself (flat / edge, % of local brightness):
  ISO 200 10.5 / 34, ISO 6400 29 / 55; robust fit 3.2 / 1.0 and
  10 / 5.1. Hard decisions (pure or mix, which pair) flip with noise.

Speed (decided 2026-12-22): per-drag cost is not a constraint on the
release-time method. While a slider drags, a cheap version refreshes the
preview (e.g. the mixer gain alone, or the single-pass fit at 30 ms); on
release the best method runs and may take seconds, as capture sharpen does
(`interacting` / `pending` in `src/upstream.cpp`). The 50 ms target applies
to the drag-time version only.

A second version would decide pure vs mixed geometrically for every pixel
(on a segment between two dominant colours, not near an endpoint) instead
of by local uniformity, prune cluster centres that are themselves blends
of others, and use soft weights instead of hard choices.

### Local colour unmixing, version 2 (2026-12-22)

Changes from v1: pure colours are density peaks of each tile's chromaticity
histogram (64 px region), a peak lying between two others is dropped as a
blend; every pixel is explained softly (peak, or segment between two
peaks) with weights from the measured chromaticity noise; results of the
four nearest tiles are blended; unexplained pixels fall back to the robust
fit. Harness `unmix2_gain()`, modes `unmixedge`, `selfnoise`, `v2diag`;
montages `build-huexp/unmix2_*.png`. 1.5–4.3 s per photo.

- Synthetic sky/leaf edge, worst error at 4 / 8 / 20 px blur: 0 / 2 / 3 %
  (robust fit 1 / 3 / 9 %), after fixing the noise estimate (must not rise
  with brightness) and the blend-peak pruning.
- Noise against itself, flat / edge %: ISO 200 7.2 / 6.0, ISO 6400
  14.1 / 16.3 (robust fit 3.2 / 1.0 and 10.0 / 5.1). Most of the noise was
  in unexplained pixels while they fell back to their own gain
  (`v2diag`); the robust fit as fallback halved it.
- Real photos: worse than the robust fit. 34–41 % of pixels go unexplained;
  with a colour-variation allowance (σ_model 0.006) fewer do, but rims come
  back. Cause: the second colour of a blend (thin, dark, noisy twigs) is
  rarely seen as a clean colour, so the blend's own colour becomes a peak
  and keeps the wrong gain. Tile-border blocks visible in the label maps.
  XF10 a (dense twigs) unchanged: +33 % at 2–3 px.

Conclusion: a local peak model cannot recover a colour that is never seen
clean. What could is a matting-style global solve that propagates each
object's colour from where it is seen clean to where it is only blended
(Levin et al. 2008); that is a research project in itself.

### Decision (2026-12-22)

**The robust blend fit is the mixer's edge treatment** (three residual-
weighted refits, gain clamped to the window's range): it removes rims and
halos around isolated edges and leaves a glow inside dense twig masses,
which no method tried here fixes (unmixing v1/v2 above; a matting-style
global solve is the only candidate left, a study of its own). darktable has
the same problem: its color equalizer uses a guided filter on the
adjustment and its manual warns of halos and edge bleeding.
The median before the colour smoothing is removed.

Integration choices (decided 2026-12-22):

- **No colour smoothing before the fit** (`HueFieldParams::radius` 0):
  sharpest colour edges; radius 2 measured about 1 point less noise error
  but 1–2 points more at edges, and looked the same.
- **Mixer only**: the fit runs on the mixer gain before it is combined
  with the colour filter's gain; the colour filter's output is unchanged.
- **Drag preview**: single-pass fit while a mixer slider is dragged
  (`BlendFitParams::robust = false`, about 30 ms at 16 MP); the robust fit
  runs on release (`interacting` / `pending` in `src/upstream.cpp`).

### Pipeline integration done (2026-12-22)

Step 3 of the plan: `UserParams::hue_mix`, sidecar `hue_mix` (array of 8),
edit history, CLI `--hue-mix`, upstream steps "Hue field" (keyed on
`rgb_gen`, first computation on release) and "Hue mixer gain" (keyed on the
field and the EVs; single-pass fit while interacting, robust on release,
`UpstreamState::mix_robust`). Goldens `raw_dng_hue_mix`,
`raw_dng_sc_hue_mix`; existing hashes unchanged. Next: the UI.

### UI, first part (2026-12-22)

"Hue Mixer" section below Color Filters: "Adjust in Image" toggle, Reset,
eight ±2 EV sliders with colour swatches, Highlight Ceiling (moved from the
filter section; caps filter × mixer). Targeted tool: left-drag on the
photo, 150 px per EV, spread by the sampled point's band weights; the
point is mapped back through the geometry to the hue field; a marker shows
it and its bands get an outline; one undo entry per drag. While the tool
is on, the hue field is kept even with the mixer at zero
(`UpstreamHooks::need_hue_field`).

Affected-area overlay: while a band slider is hovered or dragged, the photo
is tinted in the band's colour with opacity 0.7·w_b·s. The weight map is
averaged down to ≤1024 px, warped with the bilinear geometry, uploaded as
an RGBA texture and drawn as a quad through `image_norm_to_screen`, so it
follows orientation, zoom and pan. Cached per band, hue field and
geometry; hidden in crop mode. Hovering computes the hue field if it is
missing. Not yet checked in the running app.
