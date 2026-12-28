# Development Log

## 2026-12-28 — Processing split into Lens & Shake, Noise and Sharpening

The Processing section mixed unrelated tools, each laid out in its own way, and
Adaptive Denoise sat elsewhere. Now there are three sections: Lens & Shake (lens
correction, shake removal), Noise (adaptive denoise, denoise) and Sharpening
(capture, pixel). Dehaze is in Effects.

- **One header** for these tools, Clarity, Film Grain and Coating Unevenness:
  arrow, on/off switch, name, and a short status (`off`, the main setting,
  progress, or why the tool can do nothing). Rules in `PLAN.md`.
- **Dehaze has a switch**, saved as `dehaze_enabled`. Off keeps the amount. Older
  edits load as on if their amount is above 0. First switched on, it starts at
  0.50, as `--dehaze` does.
- **Settings of switched-off tools are saved.** Adaptive Denoise, Film Grain and
  Coating Unevenness lost theirs when the photo was closed while they were off.
- **Coating Unevenness** starts at 0.35 when switched on with amount 0; before,
  the switch did nothing until the slider was moved.
- **Debug View removed**, with the masks kept only for it. It showed nothing
  unless Fine Details or Local Contrast was in use, because the GPU preview
  skipped it.
- **Tests:** `test_tools_ui` clicks through every tool with a simulated mouse and
  reads the panel's text. `test_sidecar` and `test_upstream` cover the new
  setting.

## 2026-12-28 — Zones: no false "Held back" while dragging

Dragging any Zones slider showed "Held back to keep the tones in order", though
no zones collided. The panel worked out where zones end up before the sliders
were drawn, and then compared that old result with the new setting. The result
is now worked out again as soon as a slider changes. Only the note and the amber
numbers were wrong; the photo was not affected.

- **Test:** `test_zones_ui` drags each group slider with a simulated mouse, for
  the photo and for a mask, and reads the panel's text. It fails on the old code.
- **Buttons removed:** "All Zones" / "Hide Zones" and "Reset". Groups open and
  close on their own arrow or on the strip; a right-click puts a slider back.

## 2026-12-27 — Zones tool

A tool that makes zones of the finished photo lighter or darker: four group
sliders for a quick start, each opening to its zones. Next to the existing tone
controls, which are unchanged. Design in `PLAN.md`.

- **Curve** (`zone_moves.h`): wanted moves at the 11 zones, the closest ordered
  placement (pool adjacent violators on `position - 0.1 n`), then a cubic with
  the slopes of Fritsch-Butland on the moves, limited as in Fritsch-Carlson. The
  mock-up's straight lines would show as kinks. An average of the neighbouring
  slopes, as in the curve editor, would make tones next to a raised zone darker.
- **One spacing rule:** the constant 0.1 is now shared with the tone sliders.
- **Interface:** strip of patches before and after, tick at the groups' part,
  amber where held, right-click to go back, "All Zones" and "Reset". Each slider
  is its own history step. The tint is drawn by the preview shader only.
- **Everywhere else:** sidecar (`zones`), masks, `--zones shadows=-0.2,VII=0.5`.
  Film presets reset it.
- **Tests:** `test_zone_moves` (neutral is bit-identical, order and spacing for
  random settings, closest placement, groups never reverse tones, fine-tuning
  survives), CPU against GPU, sidecar, history, five new golden exports. The 92
  existing hashes did not change.
- **Bug found on screen, older than the tool:** the preview could turn white
  areas black after any tone change. Only the used rows of the tone table were
  uploaded into a new texture, and filtering the first row could touch the
  undefined second. Seen with the software renderer; exports were not affected.
  All rows are now uploaded.

## 2026-12-27 — Fine Details and Local Contrast without contours (Bug 25)

At high settings smooth areas got contour lines and specks. The curve that
changes detail was a power below 1: the smaller a difference, the more it was
multiplied, without end. Noise of 0.02 zones grew 15 times at +1.

- **Curve:** a difference d is now multiplied by
  `1 + setting * exp(-d^2 / (2 * 0.2^2))` in lightness. +1 doubles small detail,
  -1 removes it, and edges are left alone. No constant to tune, and well inside
  the limit (2.24) above which tones would swap their order.
- **Samples:** the curve is smooth, so the fast filter's 30 tones follow it to
  0.1 L*. More are not needed.
- **Fourier variant and GPU:** the series covered differences up to 2.3 times
  the possible range, so small detail got 2/3 of the boost. It now covers just
  the range, and six terms are exact to 0.01 L*. All variants now agree.
- **Strength on the E-M10 sample** at Amount +1 stays: Fine Details multiplies
  texture in the mids by 1.42 (1.41 before). Pixels below L* 2 where the
  surroundings are below L* 10: 3 % (19 % before). Settings below 0 smooth more:
  0.63 at -1 in the mids (0.75 before).
- **Local Contrast at +1** turns bright areas white more often: at L* 99 and above, 7.7 % of the
  photo (5.7 % before, 2.0 % without the effect).
- **Golden exports:** of 92, five change, all of which use these effects:
  `raw_jpg_fine_details`, `raw_jpg_local_contrast`, `raw_jpg_sc_display`,
  `raw_jpg_sc_cli_override` and `tif_jpg_sc_display`. Look approved, hashes
  re-recorded.
- **Tests:** `test_local_effects` also checks the limit of the boost, a plain
  gradient, and that the variants agree; all three fail on the old code.

## 2026-12-26 — Fine Details and Local Contrast work on lightness (Bug 24)

At high settings both turned dark areas black, Fine Details with outlines and
patches. The local Laplacian ran on linear light: it compares differences with
one threshold, but the same linear step is up to 23 times more visible near
black than near white.

- **Fix:** the filter runs on L* scaled to 0..1, and the zone weights come from
  the same value. One conversion around all three variants
  (`filter_lightness()`); on the GPU a new first pass (`lightness.comp`), and
  the last pass converts back.
- **Threshold unchanged at 0.2**, now two zones at every tone. In linear light
  0.2 was 2.4 zones at middle grey, but 8 in the darks (L* 20) and 0.8 near
  white. So mids keep about their strength (0.9 times at +1), darks get less and
  lights more.
- **Strength by tone**, boost of a texture of half a zone at +1, zones 2 to 8:
  Fine Details 1.9-4.0 before, 2.2-2.3 now; Local Contrast 1.8-3.9 before,
  2.3 now.
- **On the E-M10 sample at Amount +1**, pixels below L* 2 where the
  surroundings are L* 10-25 / 25-40: Fine Details 29 / 19 % before, 8 / 0.5 %
  now; Local Contrast 92 / 51 % before, 38 / 1.6 % now. Fine Details, Darks +1:
  13.5 / 12.5 % before, none now.
- **Local Contrast's black darks** had the same cause. Its patches on smooth
  areas do not: they are recorded as Bug 25.
- **GPU filter (debug option "Fourier"):** it divided finished tones, already
  0..1, by the sensor's white level, so for RAW files the threshold was far off
  and every tone counted as Shadows. Gone with the change; it now matches the
  CPU within 0.0001 zones.
- **Golden exports:** of 92, this changes `raw_jpg_fine_details`,
  `raw_jpg_local_contrast`, `raw_jpg_sc_display`, `raw_jpg_sc_cli_override` and
  `tif_jpg_sc_display`, all of which use these effects. Look approved,
  hashes re-recorded.
- **Tests:** `test_local_effects` (strength by tone, no black outline; fails on
  the old code), `test_local_effects_gpu` (CPU against GPU).

## 2026-12-26 — One definition of zones, Shadows, Darks, Lights and Highlights

The same four names meant different tones in each tool. Structure's "Shadows"
was centred on L* 38, Color Tint's on L* 9, and the tone sliders' depended on
the preset, as they picked tones by curve input.

- **Definition** (`zones.h`): zone n is L* 10n of the finished photo. The groups
  cross over at zones 2.5, 5 and 7.5, and their weights add up to 1.
- **Tone sliders** now come last in the tone curve, and move in zones instead of
  square-root units (0.1 = one zone). Darks moves zone IV by one zone with every
  preset; before, by 0.46 (flat) to 1.06 (high-contrast).
  - Black and white stay put. Highlights -0.1 used to turn white into zone 9.2.
  - Shadows -0.1 alone used to press 1.3 zones into one tone (standard preset).
    Now tones keep at least a tenth of their distance, whatever the moves.
- **Structure, Fine Details, Local Contrast:** the old Shadows acted mostly on
  zones II-IV, about where Darks acts now. The old weights added up to 1.3
  between some groups and 0.35 at white; four equal sliders now equal Amount.
- **Color Tint** moves least: the centres were already near zones 1, 3, 6 and 9.
- **Tone tooltip, Shift+scroll, curve editor's zone lines** follow the same
  definition.
- **Redscale:** its comment said the curve put each tone on the tint zone of the
  same name. It ignored the display gamma. The curve is unchanged.
- **Measured** on the E-M10 sample, new against old, one slider at a time:

  | Tool | PSNR (dB) | Mean change (zones) |
  |---|---|---|
  | Tone sliders at 0.1 | 26-33 | 0.08-0.41 |
  | Structure at 1 | 25-41 | 0.03-0.28 |
  | Fine Details at 1 | 24-44 | 0.02-0.38 |
  | Local Contrast at 1 | 19-39 | 0.05-0.82 |
  | Color Tint 0.6 (RGB) | 36-43 | |
  | Cyanotype, Platinum-Palladium, Redscale (RGB) | 41-46 | |

- **Local Contrast at full strength** turns dark areas black, with blotchy
  edges. The old Amount and Shadows did so too; Darks now does, as it now acts
  on dark tones.
- **Unchanged:** photos without zone sliders or zone tints. Of 92 golden exports
  five change: `raw_jpg_sc_display`, `raw_jpg_sc_cli_override` and
  `tif_jpg_sc_display` (tone sliders and per-zone effects), and
  `raw_jpg_preset_cyanotype` and `raw_jpg_preset_platinum_palladium` (tint).
  Look approved, hashes re-recorded.
- **Tests:** `test_zones`; tone sliders against finished tones for every preset;
  the tooltip's slider; per-group Structure on the GPU against the CPU.

## 2026-12-26 — Preview masks are right on rotated photos

With rotation or perspective, the preview built luminance masks and feathering
from the photo before the correction, so they differed from the export; two
related bugs showed while dragging sliders (Bugs 20-22).

- **One reader for warped pixels:** `WarpSampler` gives single pixels of the
  photo after geometry. `apply_geometry()` uses it for every pixel, preview
  masks only at their grid points, so both see the same values without warping
  the whole photo (1 s at 16 MP). Alt+click, the tone tooltip and Shift+scroll
  use it too.
- **Masks are remade** when the scene or the geometry changes: bilinear while
  dragging, Lanczos-3 on release.
- **CPU preview:** drags show the visible part of the rotated photo.
- **Dragging rotation or perspective in the CPU preview** turns the finished
  picture on the GPU, by the difference between the old and the new correction
  (`build_relative_inverse_homography()`); the old shortcut turned it by the
  whole new angle. Release gives the exact result. Until then masks turn with
  the photo, parts that were outside the frame are black, and the picture is
  resampled twice. Used only if nothing but geometry changed since that picture.
- **Histogram:** the CPU preview counted all pixels of the last finished picture
  again on every frame of a drag, though it changes only on release. No more.
- **Speed**, CPU preview, 16 MP, 1600x1000 view, per frame: rotation 8-9 ms;
  exposure 28-32 ms with one mask (230 before) and 75 ms with fine details
  (300 before).
- **Shapes stay fixed to the frame.** Making them follow the photo was
  considered and dropped: the user rotates first, then edits.
- **Exports are unchanged** (`golden_exports`).
- **Tests:** `test_preview` drives the window's own code without a visible
  window (needs a GPU); one new test each in `test_mask` and `test_geometry`.

## 2026-12-25 — Capture sharpen starts on the measured radius

Turning capture sharpen on used a manual 1.00 px radius, whatever had been
measured from the raw data (0.63 px on the photo that showed it). With "Auto
radius" ticked, the slider was greyed out and still showed the unused 1.00 px.

- **Auto is the default.** It is a measurement of the photo's own blur; the
  fixed 1.00 px had no such reason behind it.
- **One slider, no checkbox.** Under auto the slider shows the measured radius,
  marked "(auto)", and stays usable: moving it sets a manual radius, and
  right-click, the reset of every slider, goes back to auto.
- **Old sidecars:** where capture sharpen was off with the old 1.00 px default,
  the radius becomes auto. Where it was on, or the radius had been changed, it
  is kept.
- **No measurement (TIFF):** auto is 0.50 px, as before.

## 2026-12-25 — Brush masks, and a mode for each mask shape

The sky of a darktable edit of IMG_2722 was made with about 26 brush strokes.
Soft radials came close, but are slow to place and cannot follow clouds.

- **Brush:** a new mask shape. Drag paints, Ctrl+drag erases, `[` `]` change the
  size and Shift+`[` `]` the softness. While a brush is selected, Space+drag
  pans; middle-drag pans at any time. How strokes are stored and combined is in
  PLAN.md. Adding a brush to a mask without adjustments turns on its overlay,
  as strokes would otherwise not show.
- **Add / Subtract / Intersect per shape** replaces one mode for the whole mask,
  so "strokes, but only inside the sky" is possible. Shapes can be inverted one
  by one; the mask's Invert now flips the result. Old sidecars are converted on
  load to give the same mask.
- **Undo:** Ctrl+Z and Ctrl+Shift+Z, for all edits. Each stroke is a step.
  Adding, removing or inverting a shape is now one too; before, it was merged
  with the previous step of the same mask. Undo keeps the shape selected.
- **Fixed on the way:** in the CPU preview (masks with clarity, structure, fine
  details or local contrast), the mask could stay where it was before panning,
  because its cache looked only at the grid size.
- **Speed:** while painting only the last stroke is drawn, 3-5 ms at 1500x1000
  even after 200 strokes. At 6000x4000, all strokes take 0.9 s for 26 and 5 s
  for 200 (measured with other work running).
- **Preview against export** on the Olympus sample with four strokes at -2.5 EV:
  0.6 of 255 levels apart on average, after smoothing away the difference in
  downscaling.
- **Limit:** the preview makes masks at about window size, so a small hard brush
  looks softer at 100 % than in the file.
- **Tests:** seven new ones in `test_mask`, two in `test_sidecar`, one in
  `test_crop`, and the golden case `raw_jpg_sc_brush`.

## 2026-12-25 — Masks: export now matches the preview

Two ways a mask looked different in the exported file (Bugs 18 and 19), found
while matching a darktable edit of IMG_2722.

- **Tonal Shift** of a mask was left out on export. The code that adds a mask's
  settings to the global ones existed twice, and both copies missed it. There
  is now one copy, `with_mask_deltas()`, for the mono and the split-toned path.
- **Blur and Feathering** were in pixels of whatever grid the mask was made on.
  The preview makes masks at about window size, so the same setting gave softer
  edges there than in the file: about 3x wider for a 5200 px photo in a 1560 px
  view. They are now pixels of the full image everywhere.
- **Slider ranges** went up to keep the reach the preview had: Blur 30 → 100 px,
  Feathering 100 → 300 px.
- **Effect:** exports with blur or feathering are unchanged (same hash on
  IMG_2722); the preview is what changes. Masks set by eye need higher values.
- **Tests:** `test_mask_tonal_shift_matches_global` and
  `test_soft_edges_do_not_depend_on_grid_size` fail with the old code.

## 2026-12-25 — Shake removal: no more black bands beside blown-out lights

DSCF3371 had black bands left of its lanterns and LED strip (Bug 16). The 24
December entry blamed the camera path; clipping turned out to matter as much.
On a made-up lamp 1.5x over the clipping level, the wall beside it came out at
64 % of its true brightness even with the exact path, against 98 % when the
lamp was not clipped.

- **Cause:** a clipped light is only known to be "at least this bright", so the
  light it spilt on its surroundings is uncertain by about its own amount. The
  limit on darkening allowed for the path's error only.
- **Fix:** the limit now adds that spill to the uncertainty. It is computed in
  pixels, not with the Fourier transform, whose ripples reached across the tile.
- **Made-up lamp:** darkest part of the wall 64 → 96 % with the exact path,
  48 → 92 % with one 0.3 px too long.
- **DSCF3371,** share of the pixels beside lights that end up less than half as
  bright as in the photo: 11 → 0.06 % at the LED strip, 0.57 → 0.21 % at the
  lanterns, 0.37 → 0.08 % at the fairy lights.
- **Cost:** some blur stays right beside clipped lights (about the length of
  the shake). In the lantern tile 2 % of the pixels changed.
- **Highlight recovery instead?** Tried roughly, by rebuilding clipped channels
  from the others. It helped the made-up lamp but made the lanterns worse:
  errors in the rebuilt pixels are amplified. A third of the clipped pixels
  there have no channel left to rebuild from.
- **Tests:** `test_no_band_beside_clipped_lamp` in `test_shake` fails with the
  old limit. All golden exports have the same hashes.

## 2026-12-24 — Shake removal

Undoes the blur of a camera that moved during the exposure. Off by default:
"Shake Removal" in the editor, `--shake-removal [strength]` and `--shake-grain`
on the command line. How it works and why is in PLAN.md.

- **No trained model**, so there are no weights to ship and no new library. It
  brings its own small FFT (`src/fft2d.cpp`).
- **Measured** on photos blurred by a known path (path error; PSNR before →
  after, with half of the noise put back):

  | Case | Path error | PSNR |
  |------|-----------|------|
  | E-M10 short | 0.34 px | 38.4 → 41.0 dB |
  | E-M10 7 px | 0.10 px | 33.1 → 37.5 dB |
  | E-M10 curved | 0.30 px | 31.8 → 38.1 dB |
  | E-M10 with roll | 0.27 px | 35.1 → 37.0 dB |
  | E-M10 long | 0.31 px | 29.7 → 35.0 dB |
  | PC160670 short | 0.27 px | 34.6 → 35.8 dB |
  | PC160670 7 px | 0.42 px | 28.8 → 31.3 dB |
  | three without shake | - | left as they are |

  That is seven shakes on two scenes from one camera: evidence that it works,
  not that it works on every photo.

- **Real photo** (DSCF3371, 24 MP, about 7 px of shake): the path agrees with
  the trails of point lights in the frame to 0.27 px. Takes about 45 s, 10 of
  them to measure the path; after that the sliders and the on/off switch
  answer at once.
- **Against the Python prototype:** the solver gives the same pixels. Whether
  there is shake is now judged on up to 30 tiles that hardly overlap; the
  prototype's 15 could count the same edges twice.
- **Black lines beside lights:** the prototype drew a black band next to an LED
  strip in DSCF3371. Pixels now get darker only by more than the path's
  uncertainty explains. That leaves a thin dark line (Bug 16) and costs at most
  0.06 dB on the known paths; unclipped areas get 0.18 % brighter.
- **Tried and dropped**, for no consistent gain on the known paths: a separate
  softness for each tile, weighting tiles by how well they fit, and leaving out
  tiles that move on their own. Fitting the path on 30 tiles instead of the 15
  richest was worse on DSCF3371 (0.72 px).
- **Tests:** `test_shake`, every shake setting in `test_upstream` (the preview
  matches the export bit for bit), and five golden exports on a new shaken
  input. The 86 earlier golden exports keep their hashes.
- **Edits lost from history (Bug 17), found on the way:** changing only Dehaze
  or a denoise detail setting was not recorded for undo or the sidecar. Fixed;
  `test_sidecar` now checks every saved setting.

## 2026-12-24 — Every slow step has its own name and a real percentage

The toolbar called both sharpeners "Sharpen", and only some denoisers reported
how far they were; the other steps showed a bar that just moved. The default
denoise, wavelet on the GPU, was one of them: its progress was never passed on.

- **Names:** "Capture sharpen" and "Pixel sharpen". Exports also show
  "Geometry", "Tones and effects" and "Writing file".
- **Percentages:** all steps now report, so the moving bar is gone. Most
  report after each pass over the photo, so the bar moves in jumps; geometry,
  lens correction and the JPEG report by the row. Where the passes differ in
  cost, their shares are measured on the E-M10 sample.
- **Cancelling:** these steps now stop partway when a setting changes, instead
  of at the next step.
- **Dehaze** is no longer named when it is off.
- **Checked** by comparing the reported fraction with the elapsed time in real
  edit and export jobs. The longest the bar stood still in an edit was about
  1 s, in the noise estimate before chroma denoise. In an export, wavelet and
  chroma denoise run on the CPU and pause for up to 2.5 s.
- **Found on the way:** copying a 16 MP result back from the GPU takes 0.5 to
  1 s, up to twice as long as the wavelet denoise itself. Not changed here.
- **Unchanged:** all golden exports have the same hashes.

## 2026-12-24 — Color Tint: smooth transitions between zones

With blue Darks and yellow Lights, the tint flipped at a contour line with a
green fringe.

- **Cause:** zone hues were averaged as angles, and the length of the average,
  which says how far they agree, was dropped. Between near-opposite hues the
  hue swung about 170 degrees within some 3 of 255 tone levels, at full
  saturation.
- **Colour mix:** the zones' tinted RGB colours are now mixed by weight, so
  opposite hues cancel to a neutral. The largest OKLab step between two tone
  levels in the reported edit falls from 0.26 to 0.008.
- **Zone weights:** neighbours now crossfade and add up to 1 at every tone.
  They added up to 1.31 between Shadows and Darks, 0.69 between Darks and
  Lights and 0.35 at white, so equal zones gave an uneven tint. Shadows now
  hold to black and Highlights to white.
- **Existing edits** with zone tints look different; Highlights most, as they
  now colour white fully. Global alone is unchanged.
- **Presets:** Cyanotype and Platinum-Palladium Highlights are halved, which
  keeps their paper white about as it was. Redscale no longer needs its yellow
  Global tint; its zone hues are now the ones the old mix produced.
- **Not chosen:** tinting at constant luminance. It cannot colour white, so
  paper tones and Redscale's yellow would be lost.
- **Tests:** `test_split_tone` (no jumps for opposite hues, equal zones match
  Global), and a GPU/CPU tint comparison in `test_display_pipeline`. Golden
  hashes re-recorded for the two presets and for `raw_jpg_sc_masks`, whose
  Global-only mask tint changed by float rounding.

## 2026-12-24 — Denoising and exports run in the background, with progress

GNOME offered to kill the app during denoising, because the slow work ran on
the thread that has to answer the desktop.

- **Background job:** adaptive denoise, denoise, dehaze, sharpening and JPEG
  export run on their own thread, with one core left free. The photo stays
  visible and exposure and tone can be edited meanwhile. Changing a setting
  that the running step depends on cancels it and starts again.
- **Progress:** step name, bar and percentage in the toolbar, after 0.25 s.
  Steps that cannot tell how far they are show a moving bar. Exports read
  "Exporting: Denoise 58%".
- **Closing the window** during an export waits for the file, with the
  progress still showing.
- **GPU BM3D** is sent in bands of rows of about 40 ms, so that it can report
  progress and be cancelled. The sums are integers, so the band size does not
  change the result.
- **Window images:** the thread alone was not enough. With vsync, getting the
  next window image could block for 5.8 s, and GNOME still called the app
  stuck. The window now uses mailbox presentation where available (no
  tearing), does not wait for an image, and draws nothing while hidden.
- **Checked** in a headless GNOME 48 session on the E-M10 sample: with GPU
  BM3D, adaptive denoise, an export and closing during an export, GNOME saw
  the window as responsive throughout. An app frozen on purpose was reported
  as stuck, so the check can fail.
- **Unchanged:** all golden exports have the same hashes. They do not cover
  GPU BM3D, which `test_bm3d_gpu` checks.

## 2026-12-23 — `--info` works without `--no-gui` (Bug 15)

`chiaroscuro --info photo.ORF` opened the editor, because `main()` only took
the headless path for `--no-gui`. It now prints the details and exits.

- **No input file:** `--info` alone is an error with exit code 1, as for
  `--no-gui`. Before, it opened an empty window.
- **Help:** the text now says that TIFF works too.
- **Test:** `info_cli` runs the real binary on a RAW, a TIFF and a missing
  file, and checks that nothing is written next to the photo.
- **Unchanged:** exports; all golden hashes are the same.

## 2026-12-23 — `--noise-sigma` removed (closes Bug 13)

The option set a threshold factor that only the old LibRaw hybrid wavelet
fusion read. That fusion left the app on 2026-04-05 (2f607ac) and its source
was no longer compiled, so the option did nothing.

- **Gone:** the option, its sidecar field, `libraw_hybrid_wavelet()`, the
  colour-strength map only it used, and `test_libraw_hybrid.cpp` (also not
  compiled). That file's five other tests, of the LibRaw demosaic,
  desaturation and the filter gain map, passed when built by hand; the golden
  exports and `test_filter_ui` cover that code.
- **Unchanged:** `--denoise-sigma`, `--noise-profile` and `--noise-eq`. All
  golden exports have the same hashes.
- **Old settings:** `--noise-sigma` now gives the unknown-option error. A
  sidecar with `noise_sigma` loads as before; the field is ignored and dropped
  at the next save.

## 2026-12-23 — `ahd-native` demosaic removed (closes Bug 7)

The mode was an early experiment. Its colour matrix was wrong (Bug 7), and
fixing it was not worth it for a mode nobody uses.

- **Gone:** the demosaic, its `--fusion` value, its test and its golden case.
- **Unchanged:** every other mode. All remaining golden exports have the same
  hashes. `libraw` still uses AAHD, which is LibRaw's own code.
- **Old settings:** `--fusion ahd-native` now gives the unknown-mode error. A
  sidecar that says `"ahd-native"` loads without a message as RCD, the default,
  like any unknown mode name; its other settings are kept.

## 2026-12-23 — Redscale preset

New `redscale` preset (Alternative Processes): colour film shot through its
back. Dark red shadows, orange midtones, yellow highlights. It uses the existing
Color Tint zones and tone curve; no engine change.

- **Filter:** orange, because the light crosses the film's orange base first.
- **Tint:** the yellow Global tint keeps white fully coloured (the Highlights
  zone alone tints it by about a third). It pulls every zone towards yellow, so
  the other hues are set redder than the result.
- **Curve:** puts each tonal region on the tint zone of the same name, so only
  highlights turn yellow. A first version matched the standard preset's
  luminance instead; that turned skies and sunlit ground yellow, because orange
  cannot be that bright.
- **Trade-off:** photos look darker than with a neutral preset. The colours
  follow brightness only, so exposure decides where yellow starts.
- **Checked** on six photos from three cameras' formats (CR2, ORF, RAF); the
  exports of the five presets in the golden table are unchanged.

## 2026-12-23 — Demosaic tests compare with a known picture (Bug 11)

Two slow tests failed on the E-M10 sample. Both tests were wrong; no demosaic
code changed and golden exports are the same.

- **Native against the raw mosaic:** the test wanted 40 % of the mosaic's
  horizontal gradient. Neighbouring mosaic samples have different colours, so
  that gradient is mostly the colour pattern: mean step 71.0 for the mosaic,
  29.4 for RCD, 30.3 for AMaZE, 23.5 for native. It failed from the day the
  mosaic replaced adaptive fusion as the reference (41279db, 2026-03-14).
- **AHD against AMaZE:** the test compared Laplacian energy, which grows with
  the square of the scale. AMaZE's RGB moved to the sensor's range (b0be45b,
  2026-03-17) and AHD's stayed at 0–65535, 80× in energy. On one scale the
  ratio is 0.96. The pipeline reads `white_level`, so photos were not affected.
- **Now** both tests score the error against a known picture: the sample binned
  4× per channel, then sampled as a mosaic (`test/demosaic_truth.h`, the method
  of `scripts/demosaic_ground_truth.py`). Neither has a tuned limit:
  - native must beat the raw mosaic: 39.6 against 37.5 dB;
  - AHD must beat bilinear, which ignores edges: 43.0 against 39.8 dB.
- **What they catch:** both fail when the output is blurred with a 3×3 kernel.
  The AHD test does not catch a reversed choice of direction, which still scores
  0.3 dB above bilinear on this photo. Native's bar is low because native only
  ties with bilinear here, as the 2026-12 ground-truth runs found.
- **Bug 7 is not the cause:** with the correct matrix (scratch copy) the energy
  ratio is 0.95.

## 2026-12-23 — Adaptive denoise finds the noise in a small calm area

On photos with little calm area, adaptive denoise smoothed fine texture as if it
were noise.

- **Cause, measured** on 10 photos with known noise added. It was not the noise
  model (`fit_noise_model`): the exact noise lost as much, because after the
  variance-stabilising transform every layer's noise was measured again, and an
  error in the model's level cancels there. That second measurement used the
  calmest fifth of the 64 px blocks, ranked by fine detail, the quantity it then
  measured. With less calm area than that it measured texture: 3.6× the true
  noise in the finest layer and 8–10× in the next two on a Sony photo shrunk 4×
  at ISO 200.
- **Now** the noise level comes from `noise::measure_flat_noise()`, the
  measurement standard denoise uses. How coarse the noise is (finest layer over
  neighbour difference) is measured in the same blocks and gives the other
  layers. Fixed layer ratios scored slightly higher after RCD, but noise is
  coarser after lens correction: they left 61 % of it after a half-pixel shift,
  against 35 %.
- **Colour** takes its smoothing range from the same model instead of the MAD
  number, which read 1.05–3.4× too high at full size: +0.1 dB on average, worst
  photo −0.2 → +0.2 dB (prototype). The 0.8535 decay per layer stays; the
  measured decay cost 0.8 dB at full size.
- **Two faults in `measure_flat_noise()`**, which also affected standard denoise:
  - Blown areas are flat but for float rounding, and passed as almost noiseless
    samples that took over the fit. On the Pentax sample `--denoise` changed
    almost nothing. Blocks where red or green is clipped, at white or black, are
    now skipped. Blue is ignored: it carries 0.5 % of the luminance noise.
  - When the best line had negative noise at black, only that constant was set
    to 0, which left the line too steep and too high (3.6× on the Pentax photo
    at ISO 200, now 1.8×). The slope is now fitted again with the constant at 0.
- **Effect**, mean change in PSNR over no denoise, worst photo in brackets
  (default strength, 10 photos, full size = central 12 MP):

  | | before | now |
  |---|---|---|
  | full size, ISO 1600 | +3.2 (−4.6) | +3.4 (0.0) |
  | full size, ISO 6400 | +5.4 (−0.8) | +5.0 (+0.5) |
  | shrunk 4×, ISO 1600 | +0.7 (−11.7) | +2.2 (−0.7) |
  | shrunk 4×, ISO 200 | −2.9 (−15.7) | +1.0 (−1.1) |

  At full size it cleans some photos a little less, at worst by 1.2 dB (Pentax);
  on clean samples the level reads up to 5 % low. Standard denoise: +2.5 dB at
  full size before and after, but `--denoise` now works on the Pentax sample.
- **Limit:** a photo with no calm area still reads too high (1.3× at full size
  and ISO 1600 on an all-texture Sony photo).
- **After `jddcnn`** adaptive denoise now does almost nothing. Before, it left
  93 % of the little noise there anyway.
- **Unchanged:** `fit_noise_model()`, pixel sharpen and capture sharpen.
- **Tests:** a small calm strip beside texture (`test_adaptive_denoise`); clipped
  areas and the line at the dark end (`test_upstream`).
- **Golden:** the nine cases that run denoise with a measured noise level changed, as
  intended: `raw_dng_denoise`, `_no_edge`, `tif_dng_denoise`, `_light`, `_nlm`,
  `_bm3d` and the three `sc_upstream` ones (which also run adaptive denoise).
  Cases with a profile or a sigma set by hand did not.

## 2026-12-23 — Denoise measures noise in flat blocks, not over the whole photo

Without a noise profile, which is the default, denoise took one noise number
from the finest wavelet layer of the whole photo (MAD). It removed fine
texture along with the noise.

- **Cause, measured** with known noise added to 10 photos (9 cameras): texture
  counts as noise. At full size the estimate was 1.0–3.1× the true noise at ISO
  1600 and up to 5× at base ISO. Constant noise gives similar ratios,
  so brightness-dependent noise and clipping are not the main cause; but one
  number is also 1.4–5.3× too high in the darkest areas at ISO 1600 and about
  half in the brightest.
- **Now** `noise::measure_flat_noise()` takes 16 px blocks, groups them by
  brightness, picks in each group the 0.5 % (at least 8) with the least detail in
  wavelet layers 2–3, and reads the noise from their finest layer. A line,
  variance = a·Y + b, is fitted to the groups; those well above it are
  dropped as textured. Denoise uses it like a noise profile, in every mode and on
  the GPU too.
- **Reason:** texture shows at several scales, noise is mostly fine, so
  choosing on the coarse layers and measuring on the finest separates them
  (after Colom & Buades, IPOL 2013). The fit that adaptive denoise and pixel
  sharpen use (`fit_noise_model`, faintest 10 % of pixels) was the alternative;
  it picks by the quantity it measures, and read 0.7–2.7× against 0.97–1.23×.
- **Judgement calls:** 16 px, 0.5 % and 12 groups. Blocks of 8 or 32 px, 0.25 or
  2 % and 24 groups gave similar results, except on photos textured almost
  everywhere. On pure noise it reads about 5 % low.
- **Effect** of wavelet denoise at strength 1, mean change in PSNR over no
  denoise, 10 photos (prototype of the same method):

  | | MAD | flat blocks | exact noise |
  |---|---|---|---|
  | full size, ISO 1600 | +0.4 | +1.4 | +1.5 |
  | shrunk 4×, ISO 1600 | −0.9 | +1.1 | +1.5 |
  | shrunk 4×, ISO 200 | −5.6 | −1.5 | 0.0 |

  Better than MAD in 27 of 30, worst −0.3 dB. NLM (4 photos): better in 12 of
  12. BM3D: from +4.3 to −0.7 dB. Shrunk photos, used in the entries below,
  overstate the problem: their texture is sharper than in real files.
- **After adaptive denoise** little noise is left in flat areas, so denoise now
  does almost nothing. With MAD it made the result worse in all 12 cases. After
  `jddcnn` it does almost nothing either.
- **Gamma-encoded TIFF:** noise there does not follow the line, but the result
  was equal or better in 14 of 15 cases (worst −0.8 dB).
- **Limits:** a photo with no flat area still reads too high (Sony A7 III, all
  texture: 1.2× at full size, 2.8× shrunk at ISO 200).
- **Unchanged:** chroma denoise and adaptive denoise. Time 0.5 s against 0.4 s
  at 24 MP.
- **Tests:** `test_upstream` checks the measurement against known noise with and
  without texture, and that denoise does as well as with the exact noise.
- **Golden:** the ten cases that run denoise with neither a profile nor a sigma set by
  hand changed, as intended: `*_denoise`, `_no_edge`, `_light`, `_bm3d`, `_nlm` and
  the three `sc_upstream` ones.

## 2026-12-23 — Wavelet denoise: edge-aware range follows the measured noise

The edge-aware blur ignores neighbours that differ from the centre by clearly
more than the noise. Its range shrank by 0.8535 per layer, a number with no
known reason. In flat areas the blurs leave 39 %, 18 %, 9 %, 4 % … of the noise,
so at coarse layers the range was many times the noise and real edges were
blurred across.

- **Now** the range is the noise left in the image each layer starts from
  (`wavelet_range_noise()`), measured like the per-layer thresholds: white noise
  through RCD, desaturated. A MAD estimate measures only the finest layer, so
  it is converted to the noise of the image first, which widens the first
  layer's range by 1/0.79. CPU and GPU share the table.
- **Reason, not score:** strength 1, no haze removal, 5 photos at ISO 200/1600,
  mean change in PSNR against the noiseless scene: −0.1 dB with a noise profile
  (−0.3 to +0.1), −0.2 dB with MAD (−0.8 to +0.6). MAD loses most on the Sony
  photo; a likely cause is that MAD counts fine texture as noise, which a
  correct range no longer hides. Leaving out the MAD conversion scored +0.7 dB,
  but it has no justification: it would offset one error with another.
- Chroma denoise and adaptive denoise still use 0.8535.
- New `test_wavelet_noise_matches_measurement` checks both noise tables against
  noise sent through the real demosaic and blurs.
- **Golden:** the seven edge-aware wavelet cases changed, as intended.

## 2026-12-23 — Both denoisers run before haze removal

The order was haze removal → adaptive denoise → denoise. It is now adaptive
denoise → denoise → haze removal, the same in preview and export.

- **Why:** haze removal divides by the local haze transmission, so it amplifies
  noise by a different amount at every pixel. After it, noise no longer depends
  on brightness alone, which the noise profile, the MAD estimate and adaptive
  denoise's noise model all assume. Adaptive denoise comes first because it
  fits its model to noise that no other step has touched.
- **How:** denoise works on luminance and haze removal needs RGB, so the change
  denoise makes is added equally to R, G and B. The filter and the hue mixer
  read this RGB with haze removal off too, so moving that slider off zero does
  not change what they see.
- **Interactive cost:** the haze sliders no longer rerun denoise; a denoise
  change now reruns haze removal. Both wait for slider release.
- **Effect of today's three changes together** (haze removal 0.6, 5 photos at
  ISO 200/1600, change in mean PSNR against the noiseless scene): wavelet +1.4 dB
  with a noise profile (9 of 10 better), +3.1 dB without (10 of 10); BM3D +1.4 dB
  (10 of 10) and +0.9 dB (8 of 10; the Sony photo loses up to 2.7 dB).
- **Order of the two denoisers:** adaptive first scored better in 15 of 20 cases
  (+1.7 dB on average), but worse in all 4 on the Sony photo, where it
  overestimates the noise and removes fine texture.
- **Tests:** four new ones in `test_upstream`, all failing on the old order.
- **Golden:** the three `sc_upstream` cases changed, as intended: the only ones
  that combine denoise with haze removal or a filter.

## 2026-12-23 — Haze removal: haze map smoothing works on flat areas

`dehaze_rgb()` smooths its haze map with a guided filter: the photo's
brightness decides where edges are. Its regularisation, 0.025, was compared
with the variance of a guide in raw units (thousands), so it was effectively
zero: the faintest brightness variation counted as an edge. Where brightness
is nearly flat but colour noise remains, the map blew up into visible blocks.
Cleaner input makes this worse, so it had to be fixed before moving denoise
ahead of haze removal.

- **Now** the guide is relative to the brightness of the atmospheric light, so
  the result no longer depends on raw units or exposure, and the regularisation
  is 0.01² = 1e-4. It is the variance above which the filter treats variation
  as an edge. The eye sees brightness differences down to about 1 %; smaller
  ones should not shape the haze map. This is an order of magnitude, not an
  exact limit: darker tones have a finer one, and haze removal increases
  contrast.
- **Checked on photos** (haze removal 0.6, wavelet denoise first, 5 photos at ISO
  200/1600, change in dB against the noiseless scene): Canon 6D +2.5 / +0.1,
  Panasonic +1.3 / +0.3, Olympus and Sony 0.0 to −0.1, Nikon −0.6 / −0.3.
  1e-5 gave nearly the same, so the exact value matters little.
- New `test_dehaze`: on a flat wall with colour noise, the largest step between
  neighbours was 1.2 % of white, now 0.013 %.
- **Golden:** all cases with haze removal changed, as intended: the three
  `*_dehaze*` cases and the three `sc_upstream` ones.

## 2026-12-23 — Wavelet denoise keeps broad detail

Wavelet denoise removes from each layer of detail what is below the noise
expected there. It assumed noise falls by 15 % per layer; it falls much
faster, so the coarse layers lost real detail. Often the result was further
from the clean image than no denoise at all.

- **Measured** (flat grey with white noise → demosaic → desaturate), sigma of
  each layer over the pixel sigma:

  | | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |---|---|---|---|---|---|---|---|
  | RCD | 0.78 | 0.28 | 0.12 | 0.06 | 0.03 | 0.014 | 0.007 |
  | AMaZE | 0.81 | 0.26 | 0.11 | 0.06 | 0.03 | 0.014 | 0.007 |
  | bilinear | 0.73 | 0.31 | 0.15 | 0.08 | 0.04 | 0.019 | 0.009 |
  | assumed before | 1 | 0.85 | 0.73 | 0.62 | 0.53 | 0.45 | 0.39 |

- **Now** `detail::wavelet_layer_noise()` holds the measured values, for the CPU
  and the GPU twin. A noise profile gives the pixel noise, so all layers scale by
  the table; a MAD (or hand-set) sigma is that of the finest layer, so the
  first layer is unchanged and the others are relative to it. The edge-aware
  blur's range still falls by 0.8535 per layer.
- **Effect at strength 1**, 5 photos at ISO 200 and 1600 against the noiseless
  scene (setup of the entry below): with the profile +2.7 dB on average, without
  +4.7 dB, better in all 10 tests of each. With the profile, denoise now beats
  no denoise in 8 of 10 (before: 1). Without it, MAD still reads texture as
  noise and over-smooths finely textured photos.
- **Chroma denoise is unchanged** (`LayerNoise::slow_decay`), on purpose: colour
  noise falls more slowly (0.54, 0.38, 0.24, 0.13, …), and its look was not up
  for change here. A table for it scored as well or better at strength 1.5
  (10 tests).
- `test_wavelet_signal_dependent_smoothing` compared absolute errors on flat
  halves, which only rewards smoothing more; it now checks that the profile
  removes relatively more where the noise is stronger.
- **Golden:** the eleven cases that run wavelet denoise changed, as intended: `*_denoise`,
  `_denoise_light`, `_no_edge`, `_sigma`, `_noise_profile` (RCD and native) and
  the three `sc_upstream` sidecars. Chroma denoise, NLM and BM3D cases did not.

## 2026-12-23 — Denoise uses the noise profile with every demosaic

`--noise-profile` reached denoise only with `--fusion native`; with the
default RCD, denoise used the MAD estimate even when a profile was found
(Bug 12).

- **Now:** the profile is used after RCD, AMaZE, AHD, bilinear and native.
  Not after `libraw` (its own scaling) or `jddcnn` (already denoised), not
  when adaptive denoise is on (MAD then measures what is left), and not when
  a sigma is given.
- **Is the profile valid after demosaic?** Mono noise in the flattest blocks
  of 17 photos (12 cameras, ISO 80–400), against each estimate: the
  profile formula is mostly 0.7–0.95× the measured noise at every brightness.
  MAD is one number: up to 2–4× too high in shadows, about half in
  highlights. Two errors partly cancel in the formula: raw noise is about
  2–3.6× what the profile says, and the formula overstates what RCD and the
  luminance weights pass on by about 2.2×. Noise equalisation at 0.5 changes
  mono noise by only 2–4 %.
- **Against a clean reference** (photo averaged 4×4, re-mosaicked, noise added
  at the measured level; strength 1; PSNR in dB on square-root values):

  | photo, noise as at | wavelet MAD → profile | BM3D MAD → profile |
  |---|---|---|
  | E-M10 sample, ISO 200 | 34.7 → 47.1 | 46.2 → 50.5 |
  | ISO 1600 | 33.1 → 38.6 | 42.3 → 42.6 |
  | ISO 6400 | 30.6 → 32.7 | 37.4 → 36.8 |
  | Nikon Z 6, ISO 200 | 48.3 → 53.2 | 56.1 → 55.7 |
  | ISO 6400 | 39.0 → 39.9 | 42.7 → 42.7 |
  | Canon G16, ISO 200 | 43.3 → 44.4 | 46.4 → 47.1 |
  | ISO 6400 | 34.0 → 33.2 | 31.2 → 33.7 |

  Scaling the profile by 1.25 helps NLM and mostly BM3D but costs wavelet
  0.5–1.6 dB, so it is used as it is.
- **GPU wavelet denoise** takes the profile: the threshold shader computes it
  per pixel from the scale's lowpass, like the CPU. Before, a profile sent the
  preview to the CPU. Preview against export on the test image: 129.6 dB.
  On the E-M10 sample 144.4 dB, in 1.4 s instead of 9.3 s on the CPU.
- **NLM strength** did nothing with a profile; it now scales the per-pixel
  noise. Strength 1 is unchanged.
- **Known limit:** dehaze runs before denoise and amplifies noise, which the
  profile does not know, so denoise gets too gentle with strong dehaze.
  Denoising first was up to 5.5 dB better in tests; to be done separately.
- Golden: one new case, `raw_dng_denoise_noise_profile`; no existing hash
  changed.

## 2026-12-22 — Preview honours "Edge-aware" off for wavelet denoise

The GPU wavelet denoise ignored the checkbox (and `denoise_edge_aware`), so
with it off the preview showed the edge-aware result and export the plain
one. The flag now reaches the GPU blur, where off means a range term of 0,
i.e. the plain B3 kernel. Preview against export on the test image with it
off: 25.8 → 132.1 dB, now part of `test_upstream_gpu`. No shader change;
exports are unchanged (Bug 14).

## 2026-12-22 — GPU denoise matches the CPU at the image border

`test_upstream_gpu --gpu` failed: with denoise off, the preview's scene was
31.0 dB from the export's (45 required); with denoise on, 51.0 dB.

- **Cause:** the CPU wavelet blur (`atrous_blur_eaw`) mirrors at the border;
  its shader `atrous_b3_eaw.comp` repeated the edge pixel. After chroma
  denoise the interior agreed to 77 dB, the outer 16 px only to 48 dB.
- **Why only denoise off failed:** the filter gain map was equally wrong in
  both cases. Capture and pixel sharpen build their detail mask from a noise
  model fitted to the scene. With denoise off, the border error flipped that
  fit on the 128 × 96 test image from sloped (a = 6.5) to flat (a = 0), which
  changed sharpening everywhere. With denoise on, both sides fit alike.
- **Fix:** the shader mirrors too. The CPU was right: mirroring keeps
  gradients symmetric at the edge and export uses it, so exports are
  unchanged. This also corrects the preview's GPU mono wavelet denoise, which
  shares the shader.
- **Measured**, preview scene against export, red-type filter:

  | image | denoise | before | after |
  |---|---|---|---|
  | test image | off | 31.0 dB | 131.7 dB |
  | | on | 51.0 dB | 137.4 dB |
  | E-M10 sample | off | 93.2 dB (max 0.5 % of white) | 126.9 dB (0.02 %) |
  | | on | 79.8 dB (max 1.0 %) | 126.0 dB (0.01 %) |

- `test_colour_filter_real_file_red` (slow, so not in CI) still expected the
  red filter's old largest weight, 0.85. It now takes it from `filter_red`.

## 2026-12-22 — Structure and Clarity no longer boost noise

Both are unsharp masks and amplified whatever was there: at 0.5, noise in
skies and walls rose by 43–48 %, more than the detail did (+24–38 %).

- **Fix:** they now take their boost from a copy of the image whose pixel
  scale (σ 2 px) is removed where `detail_mask()`, the mask pixel sharpen and
  capture sharpen use, finds only noise. Larger scales are boosted as before.
  Negative amounts are unchanged: smoothing should smooth noise too.
- **Measured**, JPEG export at 0.5, fine-scale contrast against no effect:

  | photo | | smooth areas | detail |
  |---|---|---|---|
  | E-M10 sample | Structure | 1.47 → 1.04 | 1.35 → 1.35 |
  | | Clarity | 1.45 → 1.04 | 1.35 → 1.35 |
  | PC160674 | Structure | 1.48 → 1.07 | 1.33 → 1.33 |
  | | Clarity | 1.47 → 1.07 | 1.32 → 1.32 |
  | IMGP4424 (Pentax K-r) | Structure | 1.47 → 1.09 | 1.38 → 1.37 |
  | | Clarity | 1.48 → 1.14 | 1.37 → 1.36 |

- **Cost:** real texture too faint to tell from noise at pixel scale (soft
  grass, for example) gets less of the boost. Nothing above ISO 400 tested.
- **How:** the mask needs linear data, so it is built from the scene at the
  start of the display chain from three numbers (`DetailNoise`), measured
  before geometry. GPU twin: `usm_base.comp`, within 2 levels of the CPU.
  The preview skips the mask while dragging on a downsampled CPU viewport.
- **Tried and dropped:** a guided filter instead of the Gaussian cuts edge
  halos by about 60 %, but also a quarter to two thirds of the boost on real
  detail; Local Contrast is already the halo-free tool. A second, coarser
  mask scale helped few areas.
- **Time:** a sample JPEG export with Structure takes about 0.2 s longer (~3.5 s).
- `cfa_color()` is now inline, so display code links without LibRaw.
- Golden changes, intended: the seven JPEG cases that boost Structure or
  Clarity (`raw_jpg_clarity*`, `raw_jpg_structure*`, `raw_jpg_sc_display`,
  `raw_jpg_sc_cli_override`, `tif_jpg_sc_display`). Record with the default
  thread count: `tif_dng_denoise_bm3d` depends on it.

## 2026-12-22 — Hue mixer: no colour overlay while dragging a band

Hovering a band slider tints the area it acts on. The tint also stayed on
during a drag and hid the result being judged. It is now off while the left
mouse button is held and returns on release if the pointer is still on the
slider.

## 2026-12-22 — Adaptive denoise: colour no longer bleeds across edges

With adaptive denoise on, a colour filter or the hue mixer drew a bright band
up to ~35 px wide in the sky beside trunks and hills. The chroma part of the
denoiser was a plain 7-scale wavelet (`edge_aware = false`) that also
overestimated coarse-scale noise, so it smoothed real colour differences
away. The detail mask did not help: it is meant to hug outlines, so its
weight is high right beside them. Invisible without a colour-dependent step.

- **Fix:** chroma goes through the same edge-avoiding blur as luminance
  (`smooth_chroma`, cascade of `eaw_blur_fast`), range set by the noise.
- **Measured** on PC160674 (blue −0.78): sky 9 px from the trunk was 43 %
  brighter than far sky, now 6 % (6 % without denoise); at 25 px 12 → 6 %.
  Sky noise unchanged (1.44 %). In PC160671 at blue −2, sunlit trunks that
  the bleed had turned black are back.
- **Time:** chroma 1.2 → 0.8 s at 16 MP. Setting `edge_aware = true` on the
  generic wavelet gave nearly the same image but took 13 s.
- New test `test_colour_stays_inside_edges`; the older tests had only grey
  scenes. Edits that combine adaptive denoise with a filter or the mixer
  render differently.
- Golden change, intended: the three `*_sc_upstream` cases, the only ones with
  adaptive denoise on.

## 2026-12-22 — Hue mixer rebuilt: effect proportional to colour strength

The first version gave any clearly coloured pixel the full slider value.
That is a switch: blended sky/twig pixels fell off it and drew bright
outlines, and the "robust blend fit" meant to hide them spread them into
halos. On a bare tree against blue sky (blue −1.55 EV) the fit lightened
22 % of the correctly darkened sky pixels in the canopy by more than
¼ EV. darktable's color calibration (gray tab) has no such problem because
its gain follows the pixel's channel shares smoothly.

- **Gain:** 2^(s·Σ w_b·ev_b), with s = (max − min)/(R+G+B)/0.5 in linear
  sRGB. No threshold, no levelling off, no edge fit; one table lookup per
  pixel, also while dragging.
- **Hue** is the hexagonal hue of linear sRGB, not Oklab: light blends in a
  straight line there. **Bands** are widened (σ 20°) and overlap. With the
  narrow Oklab bands, red berries against blue sky got bright rings, because
  their edges blend through purple, where the blue band let go.
- **Colour source:** 0.8 px Gaussian of the linear colour, about 30 % less
  noise. 1.2 px let bright objects lighten the sky beside them.
- **Range ±3 EV** (was ±2), because pale colours now move less.
- **Orange and purple** moved to 20° and 260° (swatches (1, 0.61, 0) and
  (0.61, 0, 1)), further from red and blue.
- **Measured** on seven photos at equal sky darkness (−1.55 EV): worst rim
  on a synthetic sky/twig blend 3–16 % (first version 8–45 %), sky/red berry
  37–95 % (72–130 %). Sky noise 4–15 %, against 14–26 % for a linear RGB mix
  and 5–26 % for the first version without its fit.
- **Limits:** a light rim remains around red objects on darkened blue sky at
  100 %+, and a soft one beside dark leaves on very pale sky at blue −3.
  Mixer sidecars from earlier today render differently.
- Removed: blend fit, `box_mean`, the `huexp` harness (in git history).
  New harness: `scripts/hue_mixer/` (`dump.cpp`, `compare.py`).
- "Adjust in Image" now moves the sampled point by the dragged EV; before,
  a colour between two bands moved by as little as half of it.
- Golden change, intended: `raw_dng_hue_mix`, `raw_dng_sc_hue_mix`.

## 2026-12-22 — Hue mixer UI: sliders and targeted tool

- "Hue Mixer" section below Color Filters: eight band sliders with
  swatches, Reset, and the Highlight Ceiling, moved here because it caps
  filter and mixer together. "Adjust in Image": drag up/down on the photo
  to move the bands of the colour under the pointer (one undo step per
  drag). Hovering a band slider tints the photo where that band acts.

## 2026-12-22 — Hue mixer in the pipeline (no UI yet)

- **Hue mixer:** eight hue bands (red … magenta, Oklab hue), each ±2 EV,
  set with `--hue-mix blue=-2,green=1` or the sidecar key `hue_mix`. Runs
  upstream after the colour filter, so the preview, JPEG and DNG share it;
  the ceiling caps the filter × mixer product.
- **Edges:** the robust blend fit (commit 806a06a) is applied to the mixer
  gain only; the colour filter's gain is unchanged. Sky/leaf edge worst
  error 61 % → 2 %. Two local colour-unmixing prototypes were tried and
  dropped: accurate on synthetic edges, worse on real photos (a thin dark
  twig's colour is never seen clean).
- **Speed (16 MP):** hue field 277 ms once per image (on release); mixer
  gain 274 ms on release, single-pass fit (~30 ms) while dragging.
- **Tests:** `test_upstream` covers mixer edits (preview equals export) and
  the drag/release split; `test_sidecar` round-trips `hue_mix`; two golden
  cases added. The 80 existing golden hashes are unchanged.

## 2026-12-22 — Automatic lateral CA correction (port), lens-match fix

- **Auto CA correction:** RawTherapee 5.11 `CA_correct_RT` ported to
  `src/ca_correct.cpp`, generated from upstream by
  `scripts/ca_port/make_port.py`, bit-identical to upstream's scalar path
  (`test_ca_correct`). It runs on white-balanced Bayer data before demosaic,
  in 171 ms on 16 MP. **On by default**; `--no-ca-correction` / sidecar
  `ca_correction` turn it off. Measured on 11 real photos from four lenses, it
  removes 75–95 % of the R/B misalignment (14-140: 0.28 → 0.05 px), where
  the lensfun TCA profiles range from a large help to harmful. Two variants
  (radial fit, exact resampling) were measured against pre-registered
  thresholds and did not beat it (exact resampling draws dark outlines in
  red-filter mono); they were removed. Every RAW export's golden hash
  changes; `raw_dng_no_ca` keeps the old default's output. Details:
  `doc/TASK_AUTO_CA.md`.
- **Lens matching (Bug 8):** a RAW with no lens name used to get the first
  lens lensfun listed for the mount; a manual-lens E-M10 photo got a Meike
  25 mm's profile, and its R/B misalignment rose from 0.05 to 0.56 px. Now a
  match without a lens name needs a single candidate (compacts), and focal
  length 0 gets no profile.
- `apply_lens_correction` gained `tca_only` (for the CA measurement).
## 2026-12-22 — Sony ARW: tone curve no longer applied twice

Sony ARW2 files showed bright hard-edged patches with dotted outlines
(BUGS.md, Bug 9). `load_raw()` copied LibRaw's `color.curve` into a
linearisation table and `linearise()` applied it, but LibRaw had already
applied it in `unpack()`. The second pass sent 4000 to 15700 and left 8000
alone, so tones jumped at level 4096.

Checked in the LibRaw 0.21.4 source (the version installed), for every
format that reaches `load_raw()` as Bayer data:

| Format | Curve | Applied in `unpack()` |
|---|---|---|
| Sony ARW2 (compressed) | tag 0x7010 | yes, `sony_arw2_load_raw` |
| Sony uncompressed, lossless | tag 0x7010, if present | no, and must not be: the data is linear already |
| Nikon compressed NEF | maker note | yes, `nikon_load_raw` |
| DNG, uncompressed or lossless JPEG | LinearizationTable | yes, `adobe_copy_pixel` |
| 8-bit Kodak and others | built in or from the file | yes, in each decoder |

LibRaw's own processing never applies the curve after `unpack()`, and the
black and white levels it reports are for the decoded values. So
`linearisation_table`, `linearise()` and the "Linearisation table" line of
`--info` are removed.

Measured: every pixel of the two Sony samples already lies on an output value
of the curve. Levels are as before, black 512 and white 16383. (Clipped
pixels in `_DSC0009.ARW` reach 16628, slightly above LibRaw's white.) JPEG
exports with default settings: `_DSC0009.ARW` and `DSC01542.ARW` have no
patches, and 56 % and 99 % of pixels change by 4 levels or more (mean level
147 to 139 and 109 to 148). The other seven held-out files (Leica, Canon, Nikon, Pentax,
Panasonic) and the Olympus sample are byte-identical. Golden hashes unchanged.

Tests: `test/synthetic_raw.h` writes a minimal ARW2 or DNG. `test_raw_import`
checks that ARW2 and LinearizationTable values are decoded once and that DNG
black and white levels are kept; `test_upstream` checks that an ARW2 ramp stays
monotonic from file to RGB. Applying the curve twice makes all three fail.

## 2026-12-22 — Bundled darktable noise profile database

`--noise-profile` (channel noise equalisation, noise-aware denoise) now
reads darktable's `noiseprofiles.json` from a copy shipped with Chiaroscuro:
`third_party/darktable/noiseprofiles.json`, unmodified from tag
`release-5.8.0` (GPL-3.0-or-later, provenance and sha256 in the README
there), installed to `<prefix>/share/chiaroscuro/`.

Before, the lookup tried `$DARKTABLE_NOISEPROFILES`, `/usr/share/darktable`,
`/usr/local/share/darktable` and `~/.config/darktable`. On a machine with
darktable only as a flatpak none of these exist, and the noise-aware
steps were silently skipped (only `--verbose` said so). Now the order is
`$DARKTABLE_NOISEPROFILES`, the installed copy, the source tree copy; system
darktable paths are no longer consulted, so the coefficients are pinned to
one darktable release instead of whatever is installed.

`find_noiseprofiles_path()` is public, `NoiseProfileResult` reports the file
it read, and `--verbose` prints it. `test_noise_profile`: the Olympus E-M10
integration cases no longer skip when no database is found; new cases check
that discovery lands on the bundled copy and that the env override wins.

The GUI writes new sidecars with `noise_profile` on, so GUI edits were
affected too. Effect on the sample, JPEG, `--noise-profile` (noise EQ 0.5)
with the database found vs not found as before: 43.7 dB, 4.6 % of
pixels change by 4 levels or more (max 39), mean level 105.0 vs 104.8;
attenuation R 0.46, B 0.29. Export time unchanged (~1.8 s).

`golden_exports` gains noise-profile cases now that the database is pinned
(the runner clears `$DARKTABLE_NOISEPROFILES`): `raw_dng_noise_profile`,
`raw_dng_noise_eq_full`, `raw_dng_native_denoise` and
`raw_dng_native_denoise_noise_profile`. Only new hashes; existing ones are
unchanged. Found while adding them: the profile reaches denoise only in
legacy `--fusion native` (the lookup feeding `DenoiseParams` is gated on
that mode), and `--noise-sigma` has no effect anywhere, since its only
reader, `libraw_hybrid_wavelet`, is never called.

## 2026-12-21 — Anti-ringing clamp on the lens correction warp

The lens warp's Lanczos-3 now limits each result to the range of the four
nearest source pixels, as the geometry warp has since 2026-12-20. Capture
and pixel sharpen run after this warp and amplified its ringing. On a grid
of one-pixel bright lines (source 10–1000) the warp gave values down to
−305; now it stays in range (new case in `test_lens_correction`). In the
lens-order experiments the clamp alone gave +0.2 dB against a clean
reference at every noise level.

Sample export with `--lens-correction`, JPEG, before vs after: 48.9 dB,
0.9 % of pixels change by 4 levels or more (max 33, beside highlights),
edge contrast −0.7 %. `sinc`, `lanczos3` and `clamp_to_footprint` moved to
`src/lanczos.h`, shared by both warps; the geometry golden cases are
unchanged. Golden change, intended: `raw_dng_lens`.

## 2026-12-21 — RCD for mono: luminance analysis and green refinement (study)

Prototype only; write-up in `doc/RCD_MONO_STUDY.md`.

- Mono detail is Rec.709 Y (colour filters are a smooth gain map on top).
  Its error sits almost entirely in RCD's green at R/B sites: 20–40× the
  G-site error per pixel.
- RCD's Step 3 is a half-strength, blurred Laplacian correction, cardinal
  only. On grey sinusoids it is exact for H/V detail. Diagonal detail
  drops to 0.51 amplitude at 0.30 c/px per axis and 0.10 at 0.40, though
  the CFA carries it in full for a neutral subject.
- Post-step G' = G + α·(C − smooth(C)) at R/B sites, α = 0.25: Y709
  +0.43 / +0.51 dB clean (tuning / held-out), +0.3 dB moderate noise,
  +0.15 dB high, no image negative. α = 0.5 or an adaptive α gives up to
  +0.85 dB but has edge worst cases down to −0.8 dB. Full re-anchoring
  (α = 1) swings ±3 dB per image.
- Full-resolution check on 5 real RAWs: not visible at normal viewing, and
  it adds a faint CFA-grid noise pattern in smooth bright areas plus dots
  in partly clipped highlights. The benchmark hid both: it scores PSNR
  after NL-means and excludes clipped pixels. Not adopted.

## 2026-12-21 — Lens correction applied once, per pixel, with its auto scale

Fixes BUGS.md 5 and 6, found by the lens-order experiments below.
`apply_lens_correction()` initialised one lensfun modifier twice (first to
read the auto scale), and lensfun 0.3 appends callbacks on each
`Initialize()`, so distortion and TCA were applied twice: on the E-M10
sample the top-left pixel sampled (226, 169) instead of (127, 95), and the
B−G shift was 1.81 px instead of 0.95. Now:
- the auto scale comes from a separate modifier; the mapping modifier is
  initialised once;
- `LF_MODIFY_SCALE` is passed, so the auto scale (1.002 here) takes
  effect; before, the middle of the top edge sampled y = −0.21;
- one lensfun call per pixel: whole-row calls step x in float and drifted
  up to 0.35 px along a row (mirror asymmetry 0.31 px before, < 0.05 now).

Cost unchanged within noise (~1–1.8 s per 16 MP on this machine,
throttling). New `test_lens_correction` reads the source position of every
output pixel from a corrected ramp image and checks it against one
lensfun pass; each of its three tests fails on the old code. Golden
change, intended: `raw_dng_lens` only.

## 2026-12-21 — Lens distortion placement: experiments; lens correction applied twice

Measured whether distortion correction should move from the early RGB
warp into the final geometry warp (`doc/NEXT_STEPS.md`, "Lens distortion
placement"). Harness: `scripts/lens_order/`, which runs the real steps
(RCD, `update_upstream()`) with lensfun maps on the E-M10 sample (Lumix
14-140 at 14 mm; corners move up to 152 px, B TCA up to 0.97 px).

Found on the way (BUGS.md 5 and 6):
- `apply_lens_correction()` calls `Initialize()` twice on one modifier and
  lensfun appends the callbacks, so distortion and TCA are applied twice:
  positions off by up to 129 px on the sample. A twice-initialised map
  reproduces production to 0.003 DN.
- lensfun's row calls drift up to 0.35 px along a row; the auto scale has
  no effect without `LF_MODIFY_SCALE`.
The experiments use a correct per-pixel single-pass map for both orders.

Results (details and tables in `doc/NEXT_STEPS.md`):
- The early warp makes finest-scale noise non-stationary: 0.62–1.09 of
  the unwarped σ per block after RCD (centre 0.93, corners 0.78), while
  the global σ estimate barely moves. A TCA-only warp: 0.89–1.0.
- Synthetic (clean scene + mosaic + noise, against the clean warped
  reference), with denoise + capture + pixel 0.15: late distortion gains
  +0.6–0.8 dB and +0.006–0.009 SSIM in the centre, loses 0.1–0.3 dB in the
  corners (SSIM equal), +0.15 dB overall; residual flat-area noise 13–16 %
  lower. No measurable difference without denoise.
- The anti-ringing clamp on the early warp alone: +0.2 dB everywhere.
- Real sample: flat-area σ −13 % centre, −16 % corners with late
  distortion; overall edge contrast −0.5 %; visually close at 200 %.

No change to the pipeline order yet.

## 2026-12-21 — Bilateral blur: range-weight table, negligible taps skipped

Capture sharpen's bilateral adjoint called `exp()` for every tap of its
window (5×5 at σ ≈ 0.5) at every pixel, 5 times per run: 1.05 s of the
1.62 s capture sharpen took on the 16 MP sample (Release). Now:
- the range weight exp(−t) comes from a 1024-entry table on [0, 16),
  linearly interpolated (error ≤ 3e-5; 0 beyond, where exp(−t) < 1.2e-7);
- spatial taps under 1e-3 of the centre weight are skipped. At σ ≈ 0.5
  that leaves the 3×3 core: the 16 outer taps weigh 3e-4 to 1e-7 of the
  centre, together under 0.1 % of the kernel.

Capture sharpen: 1.62 s → 0.87 s (sample ORF, auto σ 0.52, two runs);
what remains is mostly the detail mask (~0.3 s). Against the old filter
the DNG differs by at most 2 levels in 65535 (2.5 % of pixels by 1 level,
PSNR 112 dB). A new test checks the filter against an exact
full-window reference (max difference < 1e-3 for σ_d 0.45–1.5, σ_r
0.01–0.1). Golden changes, intended: the same six capture-sharpen cases
as above. Defaults unchanged (capture sharpen off).

## 2026-12-21 — Release build by default; per-step timings

`cmake -B build` left `CMAKE_BUILD_TYPE` empty, and CMake then passes no
`-O` flag: local builds of the app, preview and exports were unoptimised
(CI passes Release). `CMakeLists.txt` now defaults to Release when no
build type is given. Test targets keep asserts on (`-UNDEBUG`, as before).
Outputs are bit-identical between the two builds: all 79 golden cases
pass on the Release build against hashes recorded with -O0 (slowest case,
`raw_dng_sc_upstream`, 246 s → 72 s). The golden suite now deletes each
output once hashed; on a tmpfs `/tmp` the outputs held ~2 GB of RAM
until the end of the run.

Export wall time on the sample ORF (16 MP, 14 cores, one export at a
time, two runs each):

| | -O0 | Release |
|---|---|---|
| default | 2.5–3.1 s | 1.6–1.7 s |
| `--capture-sharpen auto` | 6.1–9.1 s | 3.7–4.2 s |

`-v` now prints the time of every step after loading
(`update_upstream()`'s steps, geometry, and the output write), not only
denoise; the preview prints the same. Release build, sample ORF:
load 0.9 s (RAW 0.4, demosaic 0.2), capture sharpen 1.63 s, pixel
sharpen 0.32 s, DNG write 0.08 s. Inside capture sharpen (temporary
instrumentation, removed): bilateral adjoint 1.05 s over 5 iterations
(64 %), detail mask 0.26–0.31 s, Gaussian blurs 0.08 s, ratio and update
loops ~0.1 s, the rest buffer copies. The bilateral blur evaluates
`exp()` for all 25 taps of its 5×5 window per pixel; pixel sharpen then
computes a second detail mask on the sharpened image.

## 2026-12-21 — Capture sharpen uses pixel sharpen's detail mask

Capture sharpen's Richardson–Lucy update is now scaled per pixel by
`detail_mask()` (now public in `pixel_sharpen.h`), computed once on its
input: 0 where pixel-scale energy in the variance-stabilised image is no
more than the image's own noise, 1 at 3× it. It replaces the darktable
mask (21-pixel coefficient of variation, sigmoid with an ISO and bit-depth
threshold), which let almost nothing through and was off by default, so
capture sharpen either did little or sharpened noise (see the entry
below). The mask is always on: removed `UserParams::sharpen_mask`, its
sidecar key (old sidecars' key is ignored), `--no-sharpen-mask`, the UI
checkbox, and the unused `capture_sharpen_rgb()`. The unit tests for the
old mask's ISO threshold are replaced by one that checks noise in a flat
area is left alone while blurred bars keep most of their sharpening.

Golden changes, all intended: the six cases with capture sharpen
(`raw_dng_capture_sharpen`, `raw_dng_capture_sharpen_auto`,
`tif_dng_capture_sharpen`: no mask before, detail mask now;
`raw_dng_sc_upstream`, `tif_dng_sc_upstream`, `tif_jpg_sc_upstream`: old
mask before). No other case changed.

Default check on nine more E-M10 frames (PC160670–682, all ISO 200,
12–32 mm, scenes: branches, grass, gravel, snow, buildings), same metrics
as below, capture sharpen auto + detail mask with pixel sharpen 0.15
against the current default:

| frame | auto σ | mask mean | amp 0.3–0.4 / 0.4–0.5 | flat-block noise | edge overshoot >10 % |
|---|---|---|---|---|---|
| 670 | 0.50 | 0.65 | 1.25 / 1.40 | +0.2 % | 0.9 % |
| 671 | 0.53 | 0.43 | 1.34 / 1.50 | +6.5 % | 0.9 % |
| 672 | 0.55 | 0.60 | 1.45 / 1.71 | +14 % | 1.5 % |
| 673 | 0.54 | 0.37 | 1.37 / 1.54 | +4.6 % | 0.4 % |
| 674 | 0.67 | 0.50 | 1.51 / 1.41 | +4.9 % | 3.3 % |
| 675 | 0.55 | 0.49 | 1.40 / 1.59 | +17 % | 0.8 % |
| 676 | 0.56 | 0.50 | 1.46 / 1.68 | +6.1 % | 1.0 % |
| 680 | 0.74 | 0.28 | 1.56 / 1.37 | +4.9 % | 3.6 % |
| 682 | 0.63 | 0.24 | 1.15 / 1.15 | +4.0 % | 4.3 % |

With pixel sharpen 0.3 on top the numbers roughly double the overshoot
(1.5–6.5 %) and add 3–4 points of gain. The "flat-block" metric is not
clean here: in busy frames the flattest 10 % of blocks are gravel, snow
or foliage. For each frame, the 200 px tile with the largest high-pass
increase in low-gradient areas, and the one with the most overshoot,
were inspected at 2×: the increases are texture made crisper (gravel,
snow crust, twigs), smooth areas (sky) are unchanged, and no tile shows
halos. Frames with a larger auto σ (674, 680, 682) gain most at
0.2–0.4 cyc/px and show the most overshoot; in 680 the dark foliage turns
slightly gritty. With pixel sharpen 0.3 grass looks crunchy; at 0.15 it
does not.

Not covered: high ISO (all frames are ISO 200), other cameras and
lenses. Cost: see the profiling entry above (those runs overlapped
other jobs, which inflated the times measured then).

## 2026-12-21 — Capture sharpen: full UI; evaluated as a default

UI: the "Sharpen" checkbox in Processing is now "Capture Sharpen" with
every setting the CLI has: Auto radius (showing the measured σ), Radius
(0.2–1.5 px, disabled under auto), Iterations, Damping, Edge range (the
bilateral halo control) and Noise mask, with tooltips. The auto radius
is now measured on every load (it was measured only when auto was on at
load, so switching to auto in the preview silently used 0.5 px). Undo
history now compares `sharpen_auto`, `sharpen_damping` and
`sharpen_range_sigma`. Exports are unchanged.

Should it be on by default? Sample ORF, linear DNG, brightness-matched,
against the current default (capture sharpen off, pixel sharpen 0.3).
Amplitude by frequency band (0.1–0.2 / 0.2–0.3 / 0.3–0.4 / 0.4–0.5
cyc/px) in the centre third; flat noise = 3×3 high-pass σ in the flattest
10 % of 32 px blocks; ringing = share of strong-edge pixels more than 10 %
of the local range beyond the default's 5×5 min/max. Auto σ = 0.518.

| variant | centre amplitude | flat noise | ringing |
|---|---|---|---|
| default (pixel sharpen 0.3) | 1 / 1 / 1 / 1 | 2.36 % | — |
| capture, mask off, ps 0.3 | 1.10 / 1.30 / 1.58 / 1.77 | 3.70 % | 0.46 % |
| capture, mask on, ps 0.3 | 1.01 / 1.03 / 1.03 / 1.04 | 2.36 % | 0.32 % |
| capture, mask off, ps 0 | 0.99 / 1.02 / 1.10 / 1.16 | 3.65 % | 0.01 % |
| capture + detail mask, ps 0.3 † | 1.11 / 1.30 / 1.58 / 1.77 | 2.42 % | 0.46 % |
| capture + detail mask, ps 0.15 † | 1.04 / 1.14 / 1.30 / 1.43 | 2.39 % | 0.09 % |

† experiment, not committed: the RL update gated by pixel sharpen's
noise-adaptive detail mask instead of capture sharpen's own.

- As implemented, capture sharpen should not be on by default. Without its
  mask it raises flat-area noise by 57 % (visibly grainy road); with it,
  it does almost nothing (darktable's sigmoid mask, mean 0.04 at ISO 200).
- Pixel sharpen's detail mask (VST + flat-block σ, DEVLOG 2026-12-20)
  fixes this: the same detail gain as the unmasked version with +2.5 %
  flat noise. Visually (2× crops of the sign, branches, grille, road):
  twigs and lettering clearly crisper, no visible halos, road as clean as
  the default; with pixel sharpen 0.3 on top, shadows turn slightly
  gritty, at 0.15 they do not.
- Candidate default: capture sharpen on, auto radius, detail mask,
  pixel sharpen 0.15. Not adopted yet.

## 2026-12-21 — Pixel sharpen: maximum 0.4 → 0.5

Tested amounts above the old cap (sample ORF / PC160674). "Limited" is the
share of sharpened pixels pushed more than 15 % past their 3×3 extreme.

| amount | gain at 0.50 cyc/px | flat noise | limited |
|---|---|---|---|
| 0.4 | 1.89× / 1.68× | +0.7 % / +2.6 % | 3 % / 0.7 % |
| 0.5 | 2.24× / 1.99× | +0.8 % / +4 % | 8 % / 3 % |
| 0.6 | 2.64× / 2.42× | +1 % / +6.5 % | 16 % / 7 % |
| 0.8 | 3.50× / 3.95× | +4.5 % / +22 % | 42 % / 30 % |

At 0.5 twigs are crisper and flat areas stay clean. At 0.6 grass turns
gritty; at 0.8 the limiter dominates and fine texture becomes near-binary
specks, with light rims and noise beside letter edges. Two limits: the mask
judges areas, not pixels, so noise inside texture is boosted with the
detail; and at these gains the finest scale holds little real signal
beyond noise, aliasing and demosaic artefacts. Maximum set to 0.5,
default stays 0.3.

## 2026-12-20 — Preview and export share the upstream steps; geometry last

Step 3 of one pipeline for CLI, sidecar and preview. Dehaze, adaptive
denoise, desaturate, denoise, chroma denoise, filter gain, capture sharpen
and pixel sharpen are now one function, `update_upstream()`
(`src/upstream.cpp`), used by both. It is incremental: each step keeps the
inputs it last ran with and reruns only when they change, and while a
slider is dragged the slow steps wait for release. `render_mono()` runs it
from an empty state on the CPU and then applies geometry; the preview keeps
one state per image and passes GPU twins for wavelet and chroma denoise.
This replaces ~370 lines of hand-written caching in the preview (and the
steps in `render_mono()`) with ~390 shared ones. The preview copy
had drifted from export:
- denoise ignored `denoise_sigma`, the NLM radii and the noise profile;
- capture sharpen ignored `sharpen_auto`, damping, bilateral range and the
  ISO for the noise mask;
- the preview crashed on opening a grayscale TIFF (it copied a null
  neutral image on the first frame), at least at the previous commit;
- before a chroma-denoise run, the gain map was computed from the
  pre-dehaze RGB, not the dehazed one.

Geometry moved after the sensor-space steps in export, to match the
preview (which always warped last, on the GPU or CPU): denoise, the noise
estimate and capture sharpen's PSF are defined per sensor pixel, and
resampling first correlates the noise and widens the PSF.

Warping after pixel sharpen exposed Lanczos-3 ringing: beside unclipped
highlights the kernel's negative lobes pulled single pixels to black. The
warp (CPU mono and RGB, and the GPU shader) now limits each result to the
range of the four nearest source pixels. Measured on the E-M10 sample with
`--rotate 3`: the clamp alone changes 50.9 dB PSNR (JPEG, edge contrast
−1%); old vs new order 47.2 dB, edge contrast −1.5% (pixel sharpen now
runs before the warp's slight softening instead of after it); the black
dots are gone. Without pixel sharpen the two orders match to 84.8 dB
before the clamp.

Before/after preview check: both binaries, built with a temporary hook
that saves the settled preview (upstream scene and final displayed image)
and quits, opened the E-M10 sample and the test TIFFs in 16 cases.
Bit-identical: default, filter, filter + adaptive denoise, filter + chroma
denoise, capture sharpen (mask off), wavelet denoise, NLM (TIFF), TIFF
default and filter. Different, each traced to its cause:
- filter + dehaze, capture sharpen with mask, and the upstream sidecar: the
  old preview disagreed with its own export (39–44 dB); the new one
  matches export to 98–99 dB (the 16-bit DNG's limit), or 62.7 dB where
  the GPU denoise twins run. The exports themselves are unchanged.
- rotation, and the display sidecar (2° rotation): scene identical; with
  the anti-ringing clamp removed, the final image is identical too.
- grayscale TIFF: the old binary crashed; the new one opens and denoises it.

Golden changes, all intended: the 7 cases with geometry (`raw_dng_rotate`,
`raw_dng_perspective`, `tif_dng_rotate`, and the 4 using the `SC_DISPLAY`
sidecar, which rotates 2°). No case without geometry changed.

Tests: `test_upstream` checks that after every edit (each step's every
input, singly and as a sequence with undo, with drag frames in between)
the preview's incremental scene is bit-identical to a fresh export render,
and that each edit changes the output; dropping one input from a step's
key makes it fail. The adaptive-denoise cases run as `upstream_adaptive`
(slow: ~0.3 s fixed cost per run). `upstream_gpu` compares the GPU twins
with the CPU path: 50 dB with denoise, 48.5 dB chroma only (threshold
45 dB). `test_geometry` gains a ringing case.

## 2026-12-20 — Command-line edits write straight into `UserParams`

Step 2 of one pipeline for CLI, sidecar and preview. Edit options no
longer live in `Options`: the parser turns each into a small setter on
`UserParams` (`Options::edits`), and `resolve_user_params()` applies them
over the sidecar's current edit, or over the preset when there is no
sidecar. That one function replaces the two hand-written copies
(`compute_display_params()` copying every option in, and
`apply_sidecar_to_display()` putting the set ones back over a sidecar).
`Options` keeps only load-time and output settings, and the sidecar's
"pipeline" section no longer stores edit settings, which were a third copy.
Numeric edit flags are a table in `cli_parser.cpp`; adding one is one row.

`UserParams` gains the settings that only the CLI could express:
`denoise_sigma`, `nlm_patch`, `nlm_search`, `sharpen_auto`,
`sharpen_damping` and `sharpen_range_sigma`. `render_mono()` now passes the
full denoise and sharpen settings, including the noise profile and the
auto sharpen radius that load measures on the Bayer data. Load applies
dehaze and adaptive denoise from the resolved edit and no longer bakes
CLI geometry into the RGB; `render_mono()` applies it, as for a sidecar.

Golden changes, all intended (8 of 79, verified against the step-1 binary):
- `--capture-sharpen` (3 cases), `--denoise-mode nlm|bm3d` and
  `--denoise-sigma` now take effect; before, export ignored them. The
  KNOWN_NO_EFFECT list in the golden test is empty.
- `raw_dng_sc_upstream`: the sharpen noise mask now gets the camera ISO
  (before, export passed none and the threshold assumed ISO 400). With the
  mask off, old and new are byte-identical. GUI edits with NLM/BM3D denoise
  also export with that mode now, not wavelet.
- `raw_jpg_preset_cyanotype`: the preset's own filter is now applied.
  The old code always replaced it with `--filter`'s default (neutral);
  the output is byte-identical to the old binary with `--filter cyanotype`.

Smaller behaviour changes with no golden case: `--clarity` and
`--structure` no longer reset the preset's radius to the CLI default;
`--clarity-radius`, `--structure-radius` and the grain sub-options work
on their own; over a sidecar, `--grain` changes only the amount.

## 2026-12-20 — One render path: `render_mono()`

Step 1 of making CLI, sidecar and preview share one pipeline. The rebuild
that `export_image()` did from `UserParams` (geometry → dehaze → adaptive
denoise → desaturate → denoise → filter → capture sharpen → pixel sharpen)
is now `render_mono()`, and `load_and_process()` / `load_and_process_tiff()`
stop after adaptive denoise, handing over the neutral mono. Load used to
denoise, sharpen and apply the filter from the CLI options as well, but
export threw that work away and rebuilt from `UserParams`, so it was pure
cost: `--denoise --capture-sharpen auto` export goes from 44.3 s to 21.6 s
with byte-identical output. The preview already redid all three steps on
its first frame, from a mono load had already processed once; it now
starts from the neutral mono.

Grayscale TIFFs now go through the same denoise and sharpen steps from
`UserParams`; before, export skipped them and kept load's CLI processing.

One intended golden change, `raw_jpg_filter_red`: auto-exposure is now
measured on the neutral mono instead of load's filtered one (+1.46 EV
instead of +1.49 EV). With the exposure pinned, old and new outputs are
byte-identical. The other 78 cases are unchanged. Measuring before the
filter keeps the filter's overall brightening or darkening instead of
compensating it, which is what the photographer chose the filter for.

The three CLI options export ignores (`--capture-sharpen`,
`--denoise-mode`, `--denoise-sigma`) are still ignored: that is step 2,
CLI options written straight into `UserParams`.

## 2026-12-20 — Keep asserts on in test builds

CI builds with `CMAKE_BUILD_TYPE=Release`, which defines `NDEBUG`, and every
test checks with `assert()`, so in CI the tests ran but could not fail. All
`test_*` targets now compile with `-UNDEBUG`; the app itself is unchanged.
A Release build passes the fast suite (25/25), and every test binary whose
source uses `assert()` now links `__assert_fail`.

## 2026-12-20 — Golden export tests and sidecar round-trip test

Safety net for restructuring how CLI options, sidecars and the export
pipeline fit together. Until now nothing checked that an option reached
the output, and two had silently stopped doing so.

- **`test/golden/golden_exports.py`** (CTest `golden_exports`, label `slow`):
  79 headless exports through the real binary. They cover each CLI image
  option, DNG and JPEG, every demosaicer, a small generated TIFF (where
  NLM/BM3D are affordable), and sidecars with display, upstream and mask
  edits plus CLI overrides. SHA-256 of each output is pinned in
  `test/golden/exports.json`. Each case is also compared against its
  baseline, so an option with no effect fails. Outputs were bit-identical
  across runs.
- **`test/test_sidecar.cpp`**: every `UserParams` field and mask shape is set
  non-default and must survive save → load → save byte for byte, as must
  the pipeline section. A second check fails if the saver writes a field
  the test leaves at its default. Confirmed it catches a dropped field by
  breaking the `chroma_denoise` loader line on purpose.

Known bugs pinned as expected no-ops (`KNOWN_NO_EFFECT`), to be fixed by the
restructure: headless export ignores CLI `--capture-sharpen`,
`--denoise-mode` and `--denoise-sigma`, because `export_image()` rebuilds
from `UserParams` and those are never copied in.

Found while writing the cases:
- `--denoise 1.0` and `--denoise 2.0` give identical output on the sample:
  global BayesShrink already zeroes every detail band at strength 1, so the
  upper half of the slider does nothing there.
- `--normalise-method green` equals `min` whenever green has the smallest
  WB multiplier (true for this camera).
- A sidecar without `denoise_enabled` / `sharpen_enabled` keys turns both
  on (backward compatibility for old sidecars).
- Default grain seeds from a hash of the input *path*, so the same file
  exported from another folder gets different grain.

## 2026-12-20 — Pixel sharpen: noise-adaptive with overshoot limit; default 0.14 → 0.3

Pixel sharpen boosted every pixel the same, so a stronger setting mostly
added grain: at 0.14 flat-area noise rose 9 % (sample ORF) to 14 % (PC160674),
and at 0.25 by 22–28 %. Two changes (`src/pixel_sharpen.cpp`):

- **Detail mask.** The same 3×3 high-pass (x − mean8) is measured in the
  VST image (unit noise), divided by its own noise σ (flat-block RMS, as in
  adaptive denoise), capped at 16, and averaged over 5×5. That ratio goes
  through a smoothstep from 1.4 to 3.0: 0 where the area holds only noise,
  1 on clear detail. Sky, road and smooth walls get ~0; twigs, grass, lettering
  and brickwork get 1. PC160674 sky: mean mask 0.023.
- **Overshoot limit.** Results beyond the 3×3 min/max are compressed in log
  space (L·tanh(e/L), L = ln 1.25), so they stay within 25 % of the local
  extreme. A dark twig against bright sky used to clamp to 0 at high amounts;
  it now darkens by at most 1.25×. Fine-detail peaks keep most of their boost.
- The noise model, VST and flat-block σ moved from `adaptive_denoise_rgb.cpp`
  to the shared `src/noise_estimate.{h,cpp}`. Its fit and flat-block search are
  now parallel (deterministic chunking); adaptive denoise output is unchanged.
  Pixel sharpen costs ~0.5 s per 16 MP.

Amplitude vs no sharpening at 0.40/0.45/0.50 cyc/px, and flat-area noise
(the unsharpened baseline is 0.912 % on the sample, 2.185 % on PC160674):

| variant | sample | noise | PC160674 | noise |
|---|---|---|---|---|
| old uniform 0.14 | 1.20/1.23/1.24 | 0.997 % | 1.19/1.21/1.22 | 2.487 % |
| uniform 0.25 (with limit) | 1.41/1.46/1.47 | 1.111 % | 1.39/1.42/1.45 | 2.805 % |
| adaptive 0.25 | 1.41/1.45/1.47 | 0.917 % | 1.31/1.33/1.34 | 2.210 % |
| **adaptive 0.30** | 1.52/1.58/1.60 | 0.918 % | 1.40/1.43/1.44 | 2.224 % |
| adaptive 0.40 | 1.78/1.86/1.89 | 0.918 % | 1.62/1.66/1.68 | 2.242 % |

Default is now 0.3. Crops show no halos at 0.3–0.4, and sign faces stay clean
where the old 0.14 grained them. At 0.4, grass starts to look gritty: texture
noise inside detail is still boosted, since the mask can't separate it there.
New debug view "Sharpen Mask". Sidecars already store an amount, so photos
edited before this keep their stored 0.14.

## 2026-12-20 — Adaptive denoise: noise calibration for real (non-Gaussian) noise; strong-filter noise study

Trigger: red filter at strength 3 on PC160674 (dense tree crown against an
underexposed sky) showed clean islands in a noisy crown.

- **Bug: open sky only ~0.67 denoised on underexposed images.** Band σ was a
  pooled 25th-percentile (Gaussian-quantile) estimate, but the mask compares
  *mean* energies against it. Demosaiced Bayer noise has a variance that changes
  from pixel to pixel (R/B sites carry white-balance gain): kurtosis 4.3 in the
  finest band of that sky, RMS 1.17× the quantile σ. Fix: σ = median over flat
  64-px blocks of each block's RMS. Open sky 0.67 → 0.99; sample ORF mean weight
  0.59 → 0.66, still tight on branches. New `test_heavy_tailed_noise_flat`
  (2×2 site noise amplitudes 2.0/0.6); the old code fails it (0.83). Pure
  Laplacian or sparse-outlier noise does *not* reproduce it: the high-pass
  averages those back toward Gaussian.
- **Boundary refinement (partial weights at the edge, "sub-pixel" mask): not
  done.** In that crown 79 % of pixels are protected texture and only 0.9 % lie
  within 2 px of a denoised region, so it could change ~1 % of the crown. The
  visible noise is inside the twig mesh, which the mask is right to protect
  (faint twigs at 1.5–3× noise energy everywhere).
- **Why strong filters are noisy there:** out = Y·G^s with G = filtered/neutral
  luma, a colour ratio. At s = 3 the output is Lf³/Y² and the chroma noise of
  protected pixels is amplified several-fold; dark-under-red sky makes it worse.
- **Smoothing the gain map, tried again (in the harness), both rejected:**
  - G from a fully denoised copy (protect = 0): noise gone, but sunlit twigs
    lose their filter brightness and a trunk turns dark (twig colour smoothed
    into sky colour).
  - Log-gain joint bilateral guided by VST luma (radius 4, range 2σ): calmer, but
    bright twigs come out fragmented and dimmer. At 1–2 px width and this SNR,
    twig colour cannot be separated from noise; any gain smoothing costs exactly
    the detail a red filter is chosen for. Conclusion: very high filter
    strength on noisy images is a capture limit, not a pipeline bug.

## 2026-12-20 — Adaptive denoise: pixel-tight mask (no noise halo)

The 12-19 version left a ring of original noise, several px wide, around
branches and trunks in cleaned sky, with a hard edge. Two causes: structure
was a box average of detail energy (radius ≈ 3 px plus the wavelet support),
so energy from an edge leaked into the sky next to it; and the band σ's were
measured over the whole frame, so texture inflated them on real images
(guide σ 5× too high).

Changes (`src/adaptive_denoise_rgb.cpp`):
- Texture test on a 3×3 high-pass (reaches ±1 px). Its energy (in noise
  units, capped at 16 so one strong edge can't dominate) is averaged with a
  *cross-bilateral* filter steered by the level-2 edge-avoiding wavelet
  image. The average doesn't cross the branch/sky boundary, so sky right
  next to a branch reads as flat. A second plain 3×3 term (3–6× threshold)
  catches isolated high-contrast pixels.
- 3×3 median on the weight: drops lone mask specks (0.3 % of flat area),
  keeps outlines and lines ≥ 2 px.
- Per-band energy for the shrink and per-band protection use the same
  cross-bilateral average, so coarse bands don't carry edge energy into sky.
- Noise per scale is *predicted*, not measured: band-0 and pixel-difference
  σ are taken in automatically found flat 64-px blocks. A correlation
  coefficient c (kernel [c, 1−2c, c]) is fitted to their ratio, and the
  wavelet σ's of a synthetic correlated-noise patch are scaled to match.
  Sample ORF: c = 0.038; σ 0.88, 0.23, 0.10, 0.05, 0.02, 0.01 (VST units).
- Shrink at 2σ inside the mask: the mask has already ruled out texture.
- Edge-avoiding wavelet step: separable, with a rational fall-off instead
  of exp(); cross-bilateral vertical pass walks rows.
- Sample ORF: the mask follows branches to ~1–2 px; gaps between twigs
  are cleaned. Synthetic: flat RMS 46 → 2.7, texture still bit-identical.
  New `test_mask_hugs_texture` (denoising reaches 3–6 px from the texture
  edge); the 12-19 version fails it.
- Cost on 16 MP: ~7–10 s luma (was 4.4 s) + ~4.5 s chroma.
  `CHIAROSCURO_AD_TIMING=1` prints per-stage times.

## 2026-12-19 — Adaptive denoise: noise-relative mask (clean skies, untouched detail)

Adaptive Denoise did nothing useful: its structure map was
`var / (var + sensitivity)` with sensitivity 0.001–0.1, but RGB is in raw
units (white level ~7300), so noise alone gave structure ≈ 1 everywhere and
the whole frame was "protected". It also used one global noise σ, although
shot noise grows with brightness.

Rewritten (`src/adaptive_denoise_rgb.cpp`):
- Fits a noise model var(Y) = a·Y + b from the image (finest wavelet band,
  binned by local mean, 10th-percentile σ per bin, iterative fit that drops
  bins inflated by texture). Sample ORF: var = 0.104·Y + 0.08.
- Generalised Anscombe VST, so noise is ~unit-variance at all levels.
- Per-band noise σ measured directly (demosaiced noise is correlated).
- Structure = smoothstep of local detail energy / noise energy − 1
  (finest 3 bands), plus the same test per band, so coarse coefficients
  carrying a nearby edge are not shrunk (that caused halos in sky next to
  branches).
- Locally adaptive BayesShrink, blended in by the weight; the image is
  updated by deltas, so weight 0 ⇒ bit-identical RGB. Chroma denoise uses
  the same weight (it changes mono through the mixer/filters).
- Params: `detail_sensitivity` → `detail_threshold` (unitless, default 1.0;
  old sidecar key ignored). Defaults: Smooth Areas 0.8, Detail Protect 1.0.
- Preview debug view "Denoise Mask" shows the weight.
- Sample ORF: 40 % mean weight; sky, road and flat signs denoised; branches,
  foliage and lettering untouched, with a few-px band of original grain kept
  along edges. Synthetic test: flat-area RMS 46 → 1, textured region
  bit-identical (`test/test_adaptive_denoise.cpp`).
- Cost on 16 MP: ~4.4 s luma + ~3.5 s chroma.
- Headless `--no-gui` export ignored most of the saved edit: it copied only
  EV, contrast, clarity, curves, crop and geometry. It now takes the whole
  snapshot and re-applies only settings given explicitly on the command
  line (`has_manual_*` / `cli_set`). CLI dehaze/denoise/adaptive-denoise
  now land in `UserParams` via `compute_display_params()`.
- `export_image()` now rebuilds from `pre_dehaze_rgb`. Before, the preview's
  `base_rgb` already carried dehaze + adaptive denoise and export applied
  both a second time.
- CLI `--filter` and `--weights` were ignored on export (only the preview
  copied them into `UserParams`). `compute_display_params()` now sets them,
  and they override a saved edit's filter on headless export.

## 2026-12-19 — Pixel sharpen (why native looked sharper than RCD)

Native looked crisper than RCD in the preview. Cause: native's "spectral
crosstalk correction" (strength 1.97, at the top of its Optuna search range)
subtracts ~0.3 × the neighbour mean from each CFA pixel before demosaicing.
That is a 3×3 unsharp mask. It also darkens the image by ~26 % (≈0.4 EV).

- Sample ORF, brightness-matched, amplitude vs RCD by frequency
  (0.20 / 0.30 / 0.40 / 0.45 / 0.50 cyc/px):
  - native: 1.02 / 1.08 / 1.03 / 1.21 / 1.48. Flat noise 1.20 % (RCD 0.91 %).
  - native without crosstalk: 0.98 / 0.95 / 0.81 / 0.90 / 1.08. So native's
    demosaic alone is softer than RCD.
  - RCD + pixel sharpen 0.14: 1.06 / 1.14 / 1.20 / 1.23 / 1.24. Flat noise
    1.00 %. As much or more detail than native below 0.45 cyc/px, with
    ~17 % less noise.
- Added `pixel_sharpen()` (`src/pixel_sharpen.cpp`):
  `(x − k·mean8) / (1 − k)` on linear mono, after capture sharpen. It is on
  by default at k = 0.14, in `UserParams` (sidecar, history), the preview
  (checkbox and Amount slider under Sharpen), export, and the CLI
  (`--pixel-sharpen`, 0 = off).
- It also applies when `--fusion native` is selected, which double-sharpens
  native. Turn it off for native.
- Found, not fixed: CLI `--capture-sharpen` has no effect on output, because
  `export_image()` re-derives mono from RGB and only reads `UserParams`. For
  the same reason, native's luminance weights are not used on export.

## 2026-12-12 — Particle-model film grain

Replaces the Gaussian-noise grain, following the grain ADR
(https://claude.ai/artifact/DZBMG5yoP2YeqJEagv5U8T, accepted today). Ported
from Spektrafilm `model/grain.py` (GPL-3.0), one channel.

- **Model.** Per pixel, post-gamma: D = −log₁₀(linear), p = D / 2.2;
  Poisson-then-binomial count, which is exactly Poisson(n·p / (1 − 0.98·p)),
  so variance ∝ p(1 − 0.98p)/n and skew ∝ 1/√μ. Three particle sizes (area
  scales 2, 1, 0.5: n/s particles, blobs √s × cell) averaged; lognormal
  clumping multiplies the density; back to display values.
- **Spatial structure (decided with the user).** Instead of grain cells plus
  a final blur, each pixel's draw comes from a smooth Gaussian field mapped
  through the Poisson quantile (Gaussian copula). Crisper grain, exact
  per-pixel statistics, no blur pass. The field is sparse lattice noise
  (4×4 taps, σ = ½ cell, integer hash of seed and position), so it needs no
  texture and the crop can change for free.
- **Sampler.** Exact inverse CDF for μ < 30, made continuous (linear within
  steps, flat k = 0 step, closed-form variance rescale back to μ);
  Cornish–Fisher skewed normal above. kmax caps the float-saturated tail.
- **Controls.** Amount sets n = 24 / amount² (decided with the user: heavier
  grain is coarser and more speckled, not just stronger). Size is ‰ of the
  output (cropped) width. Tonal bias remaps p → p^exp(−bias), with n
  rescaled so the peak display strength stays the same. Clumpiness 1 =
  lognormal σ 0.12. Defaults: amount 0.35, size 0.6 ‰, clumpiness 0, bias 0.
- **Pipeline.** Still last in the display chain. The masked CPU path now
  applies grain once after mask blending, as the GPU does. The preview
  re-renders grain when the crop width changes.
- **GPU.** `display_chain.comp` computes the same grain per pixel; the old
  CPU-generated grain texture and its sampler are gone (7 samplers). Cost
  on the Intel Arrow Lake iGPU at 16 MP: about 30 ms per display-chain
  dispatch, 38 ms with clumping.
- **Test harness fix.** `test_display_pipeline`'s readback was vertically
  flipped (an extra "cancel Y-flip" UV transform). Earlier tests used only
  x-ramps and flat images, so they could not tell. Grain made it visible.
- **Sidecars.** New key `film_grain`; old `grain` blocks are ignored, so old
  edits open with grain off. CLI: `--grain-size` now takes ‰ (0.2–3.0);
  `--grain-roughness` is replaced by `--grain-clumpiness`; new
  `--grain-tonal-bias`.
- Tests: `test_grain` rewritten (15 tests: field statistics, quantile
  mean/variance/skew/continuity, determinism, mean preserved, extremes stay
  clean, variance peaks mid-density, highlight skew, amount scaling, size
  scaling with output width, tonal bias, clumpiness). Four GPU equivalence
  tests (approximate and exact branches, crop + clumping + bias, after a
  mask) and three sidecar/crop tests. Fast suite passes.

## 2026-12-12 — Demosaic-time channel conditioning for RCD (study)

Whether scaling the CFA by something other than the as-shot WB before RCD
(then undoing it) improves the result. Prototype only; write-up in
`doc/DEMOSAIC_CONDITIONING_STUDY.md`.

- Oracle headroom over as-shot WB is ~0.1 dB on a typical image. DSC01542
  (+3.1 dB red_strong) and _DSC0009 (+1.4 dB) are the exceptions.
- Cutting a channel's gain always hurts and boosting mildly helps.
  Consistent with 1/g amplification of green-derived interpolation error.
  This explains why RT's auto preprocess WB wins on some images and loses
  on others.
- Best rule: grey world over the 20 % most textured blocks, floored at 1.
  Held-out red_strong +0.40 dB clean, +0.36 / +0.28 dB moderate / high
  noise. No real image loses more than 0.012 dB. Most of the gain comes
  from two images.
- The zone plate loses 0.6–0.7 dB red_strong (aliasing near R/B Nyquist).
- Not adopted: the rule was chosen after seeing held-out data, and needs an
  aliasing guard plus a fresh RAW set before it could become a default.

## 2026-12-12 — RCD is the default demosaicer

- `--fusion rcd` is now the default (`Options::fusion`). Accepted although
  the equivalence bar was not met (see the validation entry below): the
  misses come from RawTherapee's demosaic-time channel scaling, not from
  the port.
- **Tonal change (D2):** with the default, a neutral conversion now uses
  Rec.709 luminance weights (0.2126 / 0.7152 / 0.0722) instead of native's
  green-heavy 0.1095 / 0.8595 / 0.031. Default neutral output is therefore
  slightly brighter in reds and blues and darker in greens than before.
  This is a look change, not a quality one.
- **Sidecars (D3):** a stored `"fusion"` value is honoured, so old edits
  render as before. A missing key or unknown value gives `rcd`. Covered by
  `test_default_fusion_is_rcd` / `test_sidecar_fusion_compat`
  (`test_filter_ui`).
- **`native` (D4)** stays selectable as legacy. `--help` groups its tuning
  flags as native-only. `--noise-profile`'s noise-aware demosaic thresholds
  only exist in native, so by default the profile now drives noise EQ only.
- **Licence (D1):** GPL-3.0-or-later (2026-12-11).
- Timing, 16 MP ORF demosaic: RCD 0.73 s, native 5.75 s.
- Tests: full suite incl. integration (`TEST_RAW_FILE` = sample ORF). Five
  assertions fail: three in `pipeline` (colour-filter white level / preset
  weights), `native_vs_direct_gradient` and an AHD-vs-AMaZE energy check.
  All five fail identically on the pre-switch commit, so none is new.
- Still open from the spec: highlight (clipped-channel) check, full-res
  visual review, colour-filter gain-map check.

## 2026-12-12 — RCD validation against RawTherapee 5.11

Full run of `scripts/rcd_validation.py` (21 images × 3 noise levels × 5
weightings); results in `doc/RCD_VALIDATION_RESULTS.md`.

- **Port is exact.** End-to-end vs `rawtherapee-cli` reaches 110.8–119.5 dB
  on all 21 images (bar 80 dB), at the limit of RT's 16-bit output.
  - The first end-to-end attempt gave 51–67 dB. Cause: RT 5.11 scales the
    CFA by an image-dependent "raw reference white balance" (`pre_mul`,
    printed with `Verbose=true`) before demosaicing, while Chiaroscuro uses
    the as-shot WB.
  - Ruled out along the way:
    - RT's other processing steps: our output round-tripped through RT as a
      LinearRaw DNG returns at 107–109 dB.
    - Compiler flags: Debian builds RCD with `-O3 -ffp-contract=off`, and
      our build with those flags is bit-identical.
    - Debian patches: none.
    - Tile grid, CFA phase, input rounding, uninitialised heap memory.
  - The check now runs on a DNG whose as-shot WB equals RT's `pre_mul`.
- **Ranking reproduces:** rcd beats native in every held-out cell
  (+1.3 to +6.4 dB, 9/9 images); rcd vs rt-amaze is a tie.
- **Equivalence bar not met: 16 of 45 cells fail** (12 held-out, 4 tuning).
  - The cause is the same channel scaling, not RCD. Our RCD given RT's
    `pre_mul` reproduces rt-rcd's score to ≤ 0.1 dB, in both directions.
  - Per image the sign follows `pre_mul`: DSC01542 −1.32 dB (red_strong),
    lossless_compressed +2.28 dB.
  - The mean favours ours in all clean and moderate held-out cells.
  - Neither scaling wins on every image. The bar assumed identical inputs,
    so as written it tests pipeline conditioning.
- Harness fixes: charts were failing on a `nan` texture column (the charts
  have no texture region) and on an n = 2 t-interval. Charts are now judged
  on their worst image (≥ −0.04 dB).
- **Equivalence bar met with matched preprocess WB.** Re-run with RT's
  `[RAW Preprocess WB] Mode=0` (camera; new `--rt-preprocess-wb`, default
  camera): 0 of 45 cells fail. Worst image −0.028 dB held-out, −0.058 dB
  charts (bar −0.25); lowest CI bound −0.011 dB (bar −0.10).
  - RT's AMaZE also shifts with the preprocess WB: rcd − rt-amaze, held-out
    clean rec709, is −0.88 dB under camera vs −0.72 dB under auto. Still a
    tie.
- Open: whether demosaic-time channel scaling (RT's auto mode, or our own
  estimator) is worth adopting. Under study.

## 2026-12-11 — RCD port (default not switched yet)

Spec: `doc/TASK_RCD_DEFAULT.md`. Licence decided: Chiaroscuro is now
GPL-3.0-or-later (`LICENSE`), so RCD is ported from RawTherapee rather than
re-derived clean-room.

- `src/rcd_demosaic.cpp`: port of RawTherapee 5.11 `rcd_demosaic.cc` and
  `border_interpolate()`. New mode `--fusion rcd` (CLI, sidecar, pipeline,
  `demosaic_eval`, ground-truth script). `native` is still the default.
- `test/test_rcd_demosaic.cpp` compiles the unmodified upstream files
  (`third_party/rawtherapee/`, test-only) next to the port. **Output is
  bit-identical** on random, chart, clipped and odd-sized inputs in all four
  Bayer phases, with one deliberate exception:
- **Upstream bug found:** RT's RCD reads `VH_Dir` one row/column outside the
  area it computes for each tile, from a per-thread buffer that is never
  cleared. The first and last output row/column of every tile (a 1-px grid
  every 176 px) therefore depend on which tile that thread ran before.
  RawTherapee's own output changes with OpenMP scheduling there. The port
  replicates the nearest computed value instead. Output is deterministic,
  and on those lines it scores the same as upstream against ground truth
  (within 0.001 dB).
- Upstream property kept as-is: R/B are not shift-equivariant (Step 4.0
  evaluates the diagonal high-pass at odd tile columns only, half
  resolution). Quality is the same across phases (0.02 dB spread).
- Stage 7 on the 16 MP E-M10: rcd 0.9 s, amaze-native 1.7 s, native 6.5 s.
- Next: the quality validation in the spec (ground-truth harness vs
  `rawtherapee-cli` RCD/AMaZE, tuning + held-out + charts, ≥ 80 dB
  end-to-end), then switch the default.

## 2026-12-07 — Filter-aware cross-channel denoise (single frame)

Write-up: `doc/TASK_FILTER_AWARE_DENOISE.md`; tables in
`doc/FILTER_AWARE_DENOISE_RESULTS.md`; prototype
`scripts/filter_aware_denoise.py`.

- Question: is the mono-specific lever noise in the heavily weighted
  channels (R for a deep-red filter), not demosaicing? Tested on single
  frames: RawTherapee RCD, then a noise-matched NL-means (a) on the mono
  mix or (b) per RGB channel, vs (c) cross-channel methods. Same calibrated
  noise model (CFA Poisson–Gaussian × measured RCD transfer K) for all.
  Tuned on 12 tuning images, scored on the 9 held-out RAWs.
- Best method `gfit`: green denoised, mix fitted locally as a·G + b
  (guided filter), residual NL-means denoised and added back.
- **Only strong red at high noise clears the bar: +0.45 dB [+0.28, +0.62]
  over (a), +0.40 dB over (b), 9/9.** Elsewhere +0.1–0.2 dB (tie);
  identical at zero noise. Joint NL-means with a G term: +0.22 at
  high/strong red, nothing for G-heavy mixes.
- Per-channel denoise (b) ties mono denoise (a) everywhere.
- The burst +3 dB does not carry over: against a competent denoiser the
  green structure is worth tenths of a dB. Not worth a port on its own;
  revisit if the denoiser is restructured (gfit can sit in front of any
  denoiser).

## 2026-12-06 — Handheld burst merge: adaptive kernel (step 1b)

Plan and full write-up: `doc/TASK_BURST_MERGE.md` ("Step 1b results");
tables in `doc/BURST_SIM_RESULTS.md`.

- Splat moved to a small C kernel (`scripts/burst_splat.c`, built with `cc`
  on first use, loaded via ctypes, numpy fallback kept). Isotropic merge is
  identical to before to 1e-15 and ~6× faster; a full run is now ~25 min
  instead of ~1 h.
- `merge_adaptive`: Wronski-style anisotropic kernel from a structure
  tensor, flatness from a noise-normalised gradient SNR, per-channel
  widening where samples are sparse. Guides: base half-res grey, aligned
  mean grey, or a full-res preliminary merge. `merge_guided_rb`: R/B rebuilt
  from merged G with a guided-filter fit.
- Harness now runs N = 2, 4, 8 and tunes every merge on the two charts only.
- **Step 1b bar not met by any merge.** 4 frames clean is not reliably
  better than RCD; 8 frames clean is +3.3 dB over RCD (Rec.709) but the CI
  spans 0 because 3 smooth scenes lose; 8 frames high noise still trails
  demosaic-then-stack by ~1.5 dB (Rec.709) and ~3.3 dB (strong red).
- The chart tuning picked a near-isotropic, barely smoothing kernel (the
  zone plate punishes any widening), so the adaptive mechanism was mostly
  switched off. Green-guided R/B gave +3 dB on strong red at high noise but
  costs ~1 dB Rec.709 when clean.
- Next (1c): tune on the 11 real tuning images, add first-order kernel
  regression, blend guided/direct R/B by local SNR.

## 2026-12-06 — Handheld burst merge: synthetic test (step 1)

Plan: `doc/TASK_BURST_MERGE.md`. Prototype `scripts/burst_merge.py`:
- alignment: phase correlation, then tile Lucas–Kanade, robust affine fit
  and Gauss–Newton refinement on a half-res grey proxy;
- merge: Gaussian splat of every raw sample into separate R/G/B sums.

Test harness `scripts/burst_sim.py`: simulated handheld bursts of up to 16
frames from 9 held-out real scenes plus 2 charts, scored on mono output
against a known truth. Baselines are RawTherapee AMaZE/RCD (single frame), a
tripod control (same frames, no motion) and demosaic-then-stack. Tables are
in `doc/BURST_SIM_RESULTS.md`.

- Alignment error 0.01–0.02 px RMS; the merge with estimated motion is
  within 0.03 dB of the merge with the true motion.
- 16-frame merge vs single-frame RCD: +5.2 / +6.2 / +6.3 dB (clean /
  moderate / high noise), 9/9 scenes. About +10 dB on the zone plate. The gain
  comes from new sample positions (the tripod control gains nothing when
  clean).
- Weakness: the kernel picked on the charts (σ 0.2 px) is too narrow to
  average noise. At high noise the merge trails tripod+RCD and
  demosaic-then-stack (41.7 vs 42.0 / 42.9 dB at 16 frames). With 2 frames on
  smooth scenes it is below single-frame RCD.
- Target burst length is now 4–8 frames (16 is impractical in the field).
  There the fixed kernel is weakest: +1.1 dB clean at 4 frames, not
  consistent across scenes.
- Next (step 1b): an adaptive Wronski-style kernel, a green-guided R/B
  variant and a faster splat, judged at 4 and 8 frames. Then real bursts
  (step 2).


## 2026-12-06 — Monochrome demosaic investigation: conclusions

Summary of the work that followed the ground-truth harness (entry below).
The code for these experiments was **never merged into main and has been
discarded**: native fixes, eval-only RCD and reference baselines, the
tuning/held-out split with paired statistics, and the full held-out results
tables. This entry is the only record of what they found. The 9 held-out
raws are kept outside the repository in `~/Devel/chiaroscuro-heldout-raws/`.

**Experiments run**
- Native post-step fixes: crosstalk correction off (it costs about 2–3 dB);
  zipper correction applied only to interpolated channels, never to the
  measured CFA sample, at strength 0.5. Native gained about +2.75 dB clean.
- Baselines added: an eval-only RCD written for the harness (matches
  RawTherapee's RCD within 0.2 dB), RawTherapee 5.11's own AMaZE and RCD run
  out of process as references, and an identical noise-matched denoiser
  applied after every mode before scoring noisy images.
- Overfitting guard: every image listed as tuning (11 real images used while
  choosing parameters, plus 2 synthetic charts) or held-out (9 CC0 raws from
  raw.pixls.us, one each from Sony ILCE-7M3, Sony ILCE-6000, Nikon D750,
  Nikon Z 6, Canon EOS 5D Mark IV, Canon EOS 6D, Panasonic DC-G9, Leica M
  Typ 240, Pentax K-r; sha256-verified). Results are paired per image with a
  95% bootstrap CI; "better/worse" only if the whole CI clears ±0.2 dB.

**Results (ΔPSNR, dB, paired per image)**

| comparison | set | clean, Rec.709 | moderate noise + denoise | high noise + denoise |
|---|---|---|---|---|
| native (fixed) vs RawTherapee AMaZE | tuning (11) | −1.63 [−2.29, −0.85] worse | −0.78 worse | −0.17 tie |
| native (fixed) vs RawTherapee AMaZE | held-out (9) | −1.85 [−2.54, −1.14] worse, 0/9 | −0.54 worse | −0.14 tie |
| native (fixed) vs RCD | tuning (11) | −0.89 worse, 0/11 wins | −0.37 worse, 0/11 | −0.13 tie |
| native (fixed) vs RCD | held-out (9) | −1.14 [−1.47, −0.84] worse, 0/9 | −0.34 worse, 0/9 | −0.11 tie |
| RCD vs RawTherapee AMaZE | held-out (9) | −0.71 [−1.30, −0.06] tie | −0.20 tie | −0.03 tie |

**Conclusions**
1. A mono-specific single-frame demosaic does not beat standard colour
   demosaicers. Native, even after the fixes, loses to RCD on every image of
   both sets, clean and after moderate denoise. Its gap is slightly larger on
   held-out images, consistent with its defaults being tuned on the tuning
   set.
2. Theory agrees: the hard part of demosaicing is separating high-frequency
   luminance from the chroma carriers, which a mono demosaic must solve too.
   No mono weighting (CFA-native, Rec.709, strong red) gave native a relative
   edge.
3. RCD is statistically tied with reference AMaZE and is the best of the
   methods tested. The project's clean-room AMaZE, native AHD and LibRaw's AHD
   variant trail reference AMaZE by about 0.7–1 dB clean.
4. After denoising at high noise every serious method lands within about
   0.2 dB: the demosaic choice barely matters there. jddcnn (vkdt weights) is
   last throughout (about −8 dB clean, about −1 dB after high-noise denoise).
5. Earlier no-reference metrics (gradient, cb/hf, MF%) had rewarded
   artefacts; full-reference scoring reversed the earlier "native matches
   AMaZE" impression.
6. Limits: references are 4×-binned real images passed through a simulated
   sensor, so real sensor noise, crosstalk and full-resolution aliasing are
   not tested. More images of this kind would not change the decisions; a
   different kind of reference (full-resolution pixel-shift) would.

**Licensing note on RCD.** RCD (Luis Sanz Rodríguez) has no standalone
paper; its reference description is GPL-licensed code (as used by darktable
and RawTherapee). The harness's RCD was described as written from the
published description, but it closely resembles that code (for example a
helper named `intp`), so it should not be treated as an independent
clean-room implementation. Shipping RCD is straightforward if Chiaroscuro
is GPL-3-compatible; otherwise it needs a genuine clean-room implementation
or a permissively licensed alternative. The repository has no licence file
yet.

**Open directions** (none started)
- Decide the default demosaicer (RCD vs native) once the licence is decided.
- One last single-frame test: a small learned demosaic trained with a loss on
  the mono output (w·RGB), judged on the held-out set with a success bar set
  in advance (CI lower bound above +0.2 dB vs reference AMaZE).
- Multi-frame: handheld burst merging (any camera) or pixel-shift (the OM-5
  has High Res Shot) is the only route likely to clearly beat AMaZE and RCD.

## 2026-12-06 — Ground-truth demosaic evaluation harness: first results

Every earlier native-vs-AMaZE comparison used no-reference metrics (p90
gradient, cb/hf, MF%), which reward artefacts as readily as detail. Added a
full-reference harness so the Bayer-to-mono modes can be scored against a
known-correct mono image. This is measurement only: no algorithm or default
changed.

**Pieces:**
- `tools/demosaic_eval.cpp` (CMake target `demosaic_eval`, not installed).
  `bin` averages each 4×4 block of a real Bayer RAW per CFA channel, giving
  genuine full-RGB at ¼ resolution with no interpolation. `run <mode>`
  reproduces pipeline_runner stages 3–7 for one mode and dumps float RGB.
- `scripts/demosaic_ground_truth.py`: builds references (binned RAWs plus a
  colour dead-leaves chart and a colour zone plate), simulates a sensor
  (daylight WB gains R 2.0/B 1.6, optional Poisson–Gaussian noise, 14-bit,
  black 512), writes RGGB CFA DNGs with an identity camera→sRGB matrix, runs
  every mode and scores `w·RGB_out` against `w·RGB_ref`.
- Full-reference metrics added to `scripts/image_metrics.py`: `fit_gain`,
  `psnr`, `ssim`, `classify_regions` (flat / edge / texture from the
  structure tensor).
- Scoring: one fitted gain per image and mode, a 10 px border excluded, and
  pixels near the WB'd clip point excluded. Without that exclusion, LibRaw's
  highlight clipping showed up as a 3–7 dB demosaic deficit.
  `psnr_cfit` additionally fits a 3×3 colour matrix per image, so spatial
  error can be read apart from global tonal shifts.
- Weightings (normalised): cfa (¼,½,¼), rec709, native_opt
  (0.1095/0.8595/0.031), red preset (0.45/0.40/0.15), red_strong
  (0.70/0.20/0.10).
- Extra native variants: `native-noxt` (no crosstalk correction),
  `native-raw` (no crosstalk and no zipper correction, so measured CFA samples
  pass through untouched), and `native-w` (lum weights matched to the target).

Full tables: `doc/DEMOSAIC_GROUND_TRUTH_RESULTS.md`. Real set = 11 binned
RAWs (Canon G16 ×5, Olympus ×6) from the earlier diagnostic set.

**Real set, ΔPSNR vs amaze-native (dB, mean of 11 images):**

| noise | weighting | AMaZE | native | native-noxt | native-raw | ahd-native | libraw (AAHD) | jddcnn | bilinear |
|---|---|---|---|---|---|---|---|---|---|
| none | cfa | 45.31 | −2.53 | −1.81 | −0.50 | +0.08 | +0.06 | −5.75 | −2.98 |
| none | rec709 | 45.22 | −3.55 | −2.09 | −0.84 | −0.01 | −0.14 | −5.92 | −2.79 |
| none | native_opt | 45.09 | −4.06 | −2.15 | −0.98 | +0.00 | −0.21 | −5.83 | −2.62 |
| none | red | 44.22 | −3.30 | −1.63 | −0.50 | −0.01 | +0.11 | −5.35 | −3.17 |
| none | red_strong | 42.13 | −3.87 | −1.12 | −0.38 | −0.04 | +0.18 | −4.28 | −3.16 |
| moderate | rec709 | 41.14 | −2.31 | −0.90 | −0.33 | +0.06 | −0.35 | −2.33 | −0.66 |
| moderate | red_strong | 39.25 | −2.85 | −0.69 | −0.41 | −0.18 | −0.16 | −1.87 | −1.68 |
| high | rec709 | 34.29 | −0.28 | +1.39 | +0.51 | +0.33 | −0.31 | +3.26 | +1.97 |
| high | red_strong | 33.13 | −1.31 | +0.67 | −0.17 | −0.16 | −0.29 | +2.98 | +0.59 |

After the 3×3 colour fit (spatial error only), native at no noise is −1.7 to
−2.5 dB and native-raw is −0.5 to −0.7 dB. On the synthetic charts native
is −1.4 to −2.3 dB; AHD and AAHD beat AMaZE by +1.2 to +2.9 dB, mostly on the
zone plate.

**Reading:**
1. **Shipped native is clearly below AMaZE, not on par**, for every weighting
   at none and moderate noise: −2.5 to −4.1 dB clean, −1.8 to −2.9 dB
   moderate. It's worst on its own `native_opt` weighting (−4.1 dB), where the
   green-heavy target is most sensitive to the crosstalk correction rewriting
   G. Earlier no-reference metrics said native matched or beat AMaZE. Those
   metrics were rewarding artefacts.
2. **The loss comes from the post-steps, not the interpolation core.**
   Crosstalk correction costs about 0.7–2.8 dB. It is a spatially adaptive
   colour rewrite, so a global colour fit only recovers part of it. Zipper
   correction costs about another 1.2–1.3 dB, because it low-passes the
   *measured* samples as well as the interpolated ones (green PSNR at green
   sites drops from exact to about 35 dB). With both off, native sits 0.4–1 dB
   below AMaZE clean and 0.1–0.45 dB below at moderate noise. That's close,
   but it never wins on real images.
3. **Weighting matters less than predicted.** AMaZE's absolute PSNR is
   highest for the CFA-native (¼,½,¼) target, but only about 0.1 dB above
   Rec.709. A strong red filter costs about 3 dB for *every* mode, because it
   puts more weight on interpolated R. The native−AMaZE gap is roughly
   constant across weightings, so nothing here shows a mono-specific
   advantage for any weighting.
4. **High noise favours smooth interpolators** (bilinear +2 dB, jddcnn
   +3 dB, native-noxt +1.4 dB). This is unfiltered noise being scored, not
   better demosaicing. The app denoises afterwards, so a fair noisy
   comparison needs one fixed denoiser after every mode (follow-up).
5. **jddcnn (vkdt weights) is 4–6 dB below AMaZE on clean data** and only
   wins once noise is high enough for its built-in denoising to dominate.
6. **Direct readout is −13 dB**: the chroma carriers are a large error,
   which confirms that "use every photosite as luminance" needs
   demodulation.
7. **Clean-room AMaZE is ≈ AHD and AAHD on real images, but 1–3 dB worse on
   the stress charts.** Worth checking against a reference AMaZE
   implementation.

**Caveats:** 4× box-binned references hold more near-Nyquist energy than a
lens-limited capture, so these images are harder than typical photos. The
simulated sensor's spectral channels are the source camera's WB'd RGB. The
noise model is simple. The harness scores idealised `w·RGB`, while the app
renders colour filters via a gain map from chroma-denoised RGB.

**Pixel-shift ground truth (investigated, not built):** LibRaw 0.21.4 (our
version) supports Sony ARQ (4-shot pixel shift, full RGB per site), Sony
per-shot pixel-shift ARWs (`PixelShiftGroupID`, `numInPixelShiftGroup`),
and multi-frame Pentax/DNG via `shot_select`. It has nothing for
Olympus/OM-System High Res Shot. As far as I know, those ORFs are merged
in-camera into one 2× Bayer mosaic and the sub-frames aren't stored, so they
give no per-site RGB. There is no Hi-Res ORF on disk to confirm this:
`--info` on one would show a ~10368×7776 Bayer raw if so. Practical path:
borrow a Sony ARQ or Pentax pixel-shift file. Not built.

**Usage:**
```
cmake --build build --target demosaic_eval
python3 scripts/demosaic_ground_truth.py --raw-dir <raws> --work <cache> --out <dir>
```

## 2026-03-29 — Geometry tools: rotation + perspective correction

Added rotation and perspective correction via composited 3×3 homography.

Architecture:
- Single homography matrix composes rotation + vertical/horizontal keystone.
  Applied in normalised UV [0,1] space (centred on 0.5, 0.5).
- CPU path (export/CLI): Lanczos-3 (6×6 kernel), OpenMP parallel over rows.
  ~200–500ms on desktop for 16MP image.
- GPU path (preview): `geometry_warp.comp` compute shader dispatches at
  full resolution. Two modes via `use_lanczos` uniform: bilinear during
  slider drag (~1–2ms any GPU), Lanczos-3 on release (~5–80ms depending on GPU).
- `tone.comp` and `preview.frag` read from `warped_texture` instead of
  `scene_tex` when geometry is active (texture binding swap, no shader changes).
- Geometry is applied to scene-referred (linear) data, before tone curve.
  Interpolation in linear light avoids tone-curve interaction artifacts.

UI: rotation slider in crop panel (Lightroom-style crop+rotate coupling),
perspective V/H sliders in new "Geometry" section. Lens correction relocated
from "Processing" to "Geometry" section.

## 2026-03-28 — Edge-aware (bilateral) à trous wavelet decomposition

Added bilateral range weights to the à trous wavelet blur used in the
decomposition step of wavelet denoising (darktable's "EAW" technique).
Each kernel tap is now weighted by a range penalty based on intensity
distance between centre and neighbour, preventing the lowpass from
smoothing across edges.

Key decisions:
- Non-separable 2D implementation (5×5 B3-spline product kernel × range weight).
  Bilateral weights couple x and y, making true separability impossible. A
  separable approximation creates directional artifacts on diagonals.
- Range sigma = noise sigma at the current decomposition scale (sigma × cascade),
  computed from the same VARF cascade factor used for BayesShrink.
- Flat-top Gaussian weight: full weight within 3σ of noise, exponential
  falloff beyond (matches darktable's `dn_weight()` design).
- Default on everywhere (CLI + GUI). `--no-denoise-edge-aware` to disable.
- No user-facing edge sensitivity knob — 3σ cutoff is hardcoded.

Synthetic test results (128×128 step edge + Gaussian noise σ=0.05):
- Edge gradient: 0.41 (EAW) vs 0.017 (standard) — 24× sharper edges
- Flat region MSE: 3e-6 (EAW) vs 1.7e-4 (standard) — 58× better
- PSNR: 53.9 dB (EAW) vs 25.6 dB (standard)

Both denoise paths benefit automatically: main mono denoise and
chroma_denoise_rgb (Y/Cb/Cr for gain map stability).

Performance: ~2.5× slower decomposition (25 taps + expf vs 10 separable taps).
Acceptable since wavelet is the "fast" mode; BM3D is 10-100× slower.

Files: `src/wavelet_utils.cpp` (`atrous_blur_eaw()`), `src/denoise_wavelet.cpp`,
parameter structs, CLI/GUI/sidecar plumbing.

## 2026-03-27 — GPU BM3D Phase 1: scaffold + buffer pipeline

Added `--denoise-mode bm3d_gpu` (SDL3 GPU compute). Phase 1 is scaffold only:
headless GPU device, buffer upload/download, clear + normalize compute shaders.
Currently produces an identity transform (passthrough); actual BM3D algorithm
in future phases.

Key decisions:
- `SDL_Init(SDL_INIT_VIDEO)` required even for headless compute (Vulkan backend needs it).
- Storage buffers (SSBOs) with `std430` layout, not storage textures — needed for
  `atomicAdd` in future aggregation shaders.
- Fixed-point int32 aggregation planned (scale 2^18), since GLSL 450 has no float atomics.
- SDL3 SPIR-V binding convention: set 0 = readonly (samplers + storage textures + storage buffers),
  set 1 = read-write, set 2 = uniforms. Verified against `/usr/include/SDL3/SDL_gpu.h`.
- Graceful fallback: returns empty MonoImage on any GPU failure, denoise.cpp catches
  and falls back to CPU BM3D with a warning.

Files: `src/bm3d_gpu/bm3d_gpu.{h,cpp}`, `src/shaders/bm3d_{clear,normalize}.comp`,
`src/shaders/compile_bm3d_shaders.sh`, `src/bm3d_gpu_shaders.h` (generated).

## 2026-03-18 — Denoise & capture sharpen UI controls

Ported interactive UI controls for denoise strength (0–2) and capture sharpen
(sigma 0–3, iterations 1–20, noise mask toggle) to the rgb-pipeline branch.

Architecture: 3-step upstream chain in `reprocess_if_dirty()`:
1. Denoise on `neutral_mono` → `denoised_cache` (skipped during interaction)
2. Filter gain applied to denoised (or neutral) mono → `filtered_scene`
3. Capture sharpen on `filtered_scene` (skipped during interaction)

Cache invalidation: denoise change invalidates sharpen; filter change invalidates
sharpen. All 4 params serialised to sidecar and applied in headless export.

## 2026-03-16 — Move denoise & capture sharpen to RGB domain

Pipeline reordered: demosaic → chroma_denoise → denoise_rgb → capture_sharpen_rgb
→ desaturate → filter. `DemosaicRgbImage` converted from uint16_t to float
(eliminates quantization loss in float-native demosaic modes like AMaZE/native).

Key design decisions:
- `denoise_rgb()` uses uniform strength across Y/Cb/Cr channels (not split
  Y/chroma) to avoid color halos at edges — same rationale as `chroma_denoise_rgb`.
- `capture_sharpen_rgb()` sharpens R/G/B independently but uses a shared
  luminance-derived blend mask — prevents color shifts in noisy areas while
  allowing per-channel RL deconvolution (PSF is optical, same for all wavelengths).
- Hybrid-wavelet path calls `hybrid_wavelet_from_rgb()` on the effective
  (denoised+sharpened) RGB rather than the original, preserving the quality benefit.
- `base_rgb` cached in ProcessedImage for future UI re-processing without
  re-running the full pipeline.

## 2026-03-15 — Extract shared `export_image()`, fix UI export resolution bug

Three export sites (UI export, exit export, headless export) duplicated
gain-map re-application + write logic. The UI export path used `filtered_scene`
(the display-pipeline working copy) instead of recomputing at full resolution
from `filter_neutral` + RGB gain map.

Extracted `export_image()` in `pipeline_runner.cpp` that all three paths now
call. Also extracted `masks_from_snapshot()` and `apply_sidecar_to_display()`
helpers to eliminate duplication. Removed dead `write_jpeg_from_sidecar()`.
Integration test in `test/test_export.cpp` covers JPEG, DNG, and filter
re-application.

## 2026-03-15 — Wire Open/Export toolbar buttons to SDL3 file dialogs

New module `src/file_dialogs.h/.cpp` wraps SDL3 async file dialogs using two
registered custom event types. Toolbar flags (`open_file_requested`,
`export_requested`) now trigger native open/save dialogs. Dialog results arrive
as SDL user events, consumed in the main loop to set `pending_open`/`pending_export`.
- Open: saves current sidecar, releases GPU textures, loads new RAW, re-inits
  all per-image state via extracted `init_image_state` lambda (avoids duplicating
  the 80-line init block).
- Export: calls `write_jpeg_with_masks()` with a default path derived from input.
- Cancel: no-op (callback doesn't push event when filelist is null).

## 2026-03-15 — Empty-state UI: launch with no file

Restructured `show_ui()` to own the full SDL/ImGui main loop (previously
delegated to `show_preview_interactive()`). The window now opens with an empty
state when no file is given. Key changes:
- `SharedState` gains `has_image` flag; `draw_layout()` takes `int scene_w, scene_h`
  instead of `const MonoImage&`.
- All image-dependent UI (toolbar zoom/crop/mask buttons, left history panel,
  right controls panel) is guarded by `has_image`.
- Empty state shows a centered panel with app name, subtitle, disabled Open File
  button, and drag-and-drop hint.
- GPU init split: `init_gpu_device()` runs unconditionally, `init_gpu_textures()`
  only when an image is loaded.
- `show_preview_interactive()` still exists but is no longer called from `show_ui()`.

## 2026-03-14 — Unified all fusion modes to return DemosaicResult

Refactored all 10 fusion functions to return `DemosaicResult{mono, rgb}`.
Previously used 3 different return types (`MonoImage`, `DemosaicResult`,
`DemosaicRgbImage`), forcing `pipeline_runner.cpp` to maintain a separate
early-return code path for libraw and per-mode flag variables.

Key changes:
- Moved `DemosaicRgbImage` and `DemosaicResult` from `demosaic_common.h` to
  `bayer_to_mono.h` (where `MonoImage` lives). Added `has_rgb()` helper.
- `amaze_demosaic_native()` and `ahd_demosaic_native()` now call
  `desaturate_rgb()` internally and return `DemosaicResult`.
- `libraw_hybrid_wavelet()` returns `DemosaicResult` instead of `MonoImage`
  with output-pointer params; filter_weights param removed (caller applies
  gain map in the shared post-fusion path).
- `pipeline_runner.cpp`: eliminated the libraw early-return block (~140 lines)
  and per-mode flags. One shared post-fusion path handles denoise, gain map,
  sharpen, baseline, and output for all modes.
- `mode_has_rgb()` helper on `Options` replaces hard-coded mode lists.

**Behavior change:** amaze/ahd gain-map ordering changed from before-denoise
to after-denoise (matching native/libraw-hybrid-wavelet). More correct — denoise
sees the unmodified signal. Also added `chroma_denoise_rgb()` for amaze/ahd RGB
(was missing before), producing cleaner gain maps.

## 2026-03-14 — libraw-blend fusion mode: abandoned

Attempted a simple fusion mode: alpha-blend raw direct readout with LibRaw
demosaiced luminance, using the existing alpha map (colour strength) to gate
between the two.  The idea was to get the direct-readout benefit (raw sensor
fidelity in neutral areas) with LibRaw's mature demosaic as the reference.

**Problem:** the diff between our buffer pipeline and LibRaw's output carries
noise and processing-path mismatch, not just interpolation error.  Unlike the
native demosaic (where direct readout and demosaic ref come from the same
buffer), here they come from two independent processing paths with different
WB application, black subtraction, etc.

Attempts to clean up the diff:
1. **Notch filter on diff** — only targets (π,π) checkerboard frequency, noise
   at other frequencies persists.  Shadow noise still visible.
2. **À-trous blur (remove scale 1)** — removes highest-freq noise but scale 2+
   noise still visible in shadows.
3. **Soft-thresholding (BayesShrink on diff)** — clean results but too
   aggressive: threshold eats genuine detail along with noise.  Output is
   nearly identical to plain libraw (no detail advantage).
4. **Texture gate (local variance of ref)** — correctly injects diff in textured
   areas, suppresses in flat areas.  But edges are "textured" too, and the diff
   at high-contrast edges carries zipper artifacts.
5. **Two-scale texture/edge discrimination** (fine-to-coarse energy ratio) —
   combined with texture gate to distinguish fine texture (inject) from edges
   (suppress).  Metrics improve but visual quality still not satisfactory.

**Conclusion:** the alpha-blend approach needs the same multi-scale, edge-aware
processing that the native demosaic already provides.  Each artifact fix reveals
the next one.  The "simple blend" concept doesn't work because the simplicity IS
the limitation — you can't get clean results from two misaligned processing paths
without the kind of sophisticated filtering the native pipeline already does.

## 2026-03-13 — Colour filter gain map: noise vs halo trade-off

The direct gain map (gain = filtered_lum / neutral_lum from demosaiced RGB)
amplifies per-pixel noise, visible with strong filters in smooth areas (sky).

Attempted fixes and outcomes:
- **Chroma-only denoise (Cb/Cr)**: doesn't help — luminance noise in the ratio
  `filtered/neutral` doesn't cancel even with clean chroma.
- **Full YCbCr denoise, split strength (Y=1, Cb/Cr=3)**: WORST halos. Smooth Cr
  + sharp Y means `R = Y_sharp + Cr_halo`, exaggerating edge artifacts in the
  gain ratio more than uniform smoothing.
- **Full YCbCr denoise, uniform strength=3**: noise-free but visible halos at
  high-contrast colour edges (tree trunks vs sky).
- **Full YCbCr denoise, uniform strength=1.5**: acceptable compromise.

Key insight: uniform smoothing of all YCbCr channels partially cancels halos
in the gain ratio because both numerator and denominator are smoothed at the
same scale. Asymmetric smoothing (chroma aggressive, luma gentle) breaks this
cancellation and creates worse halos than either extreme.

Pipeline reorder: `filter_neutral_mono` is now saved AFTER mono denoise (not
before), so interactive filter switching in the preview uses the denoised mono
as base. This was a prerequisite — without it, the preview always showed
undenoised output when switching filters.

## 2026-03-11 — Structure control (mid-frequency micro-contrast)

Implemented Silver Efex-style "Structure" slider with per-zone application.
Algorithm: USM at small radius (~10px) with zone-weighted strength in display
space. Processing order: Exposure → Tone curve → Structure → Clarity → sRGB gamma.

Key design choices:
- Zone weights use raised cosine in display space (post-tone-curve [0,1]),
  not scene-linear, because structure is a display-space operation.
- Zone centres: Shadows=0.10, Darks=0.30, Lights=0.60, Highlights=0.85,
  half-width=0.25.
- GPU path: separate structure blur textures (ping-pong pair), reuses existing
  tone compute pass. Structure applied in fragment shader before clarity.
- Per-mask structure forces CPU fallback (same pattern as per-mask clarity).
- 8 unit tests covering identity, enhancement, softening, clamping,
  zone selectivity, and flat image invariance.

## 2026-03-09 — GPU mask support for instant mask slider response

Extended GPU display chain to handle masks on the GPU. When masks are active
(up to 4), slider changes to mask EV/parametric/contrast are now instant —
only a LUT atlas (~20KB) and uniform update, no CPU reprocessing or full-res
texture upload.

Key changes:
- Fragment shader extended with `sampler2DArray alpha_array`, `sampler2D prev_result`,
  and `MaskChain` UBO. Uses `apply_chain()` helper to look up per-mask LUT row.
- LUT texture expanded from 1024×1 to 1024×5 (atlas: row 0 = global, rows 1–4 = masks).
- Alpha array texture: 2D_ARRAY R32F, 4 layers at full image resolution.
  Uploaded only when mask shape changes (alpha_dirty), not on slider moves.
- Per-mask LUT built with combined global+mask parametric/contrast adjustments.
- GPU mask overlay replaces ImGui rectangle grid — pixel-perfect red tint.
- CPU fallback only when global or any mask clarity != 0.
- Multi-pass (>4 masks) architecture prepared but not yet implemented (TODO).
- Shader resources: 4 fragment samplers, 3 UBOs (was 2+2).

## 2026-03-09 — GPU display chain for instant slider response

Moved the display processing chain (exposure, tone curve, parametric, contrast,
sRGB gamma) from CPU to GPU fragment shader. Scene-referred image is uploaded
once; slider changes only update a 1024-entry tone LUT (~4KB) and gain uniform.
CPU fallback when masks are active or clarity is non-zero.

Key details:
- Fragment shader: exposure gain → 1D LUT lookup → sRGB gamma, all per-pixel
- LUT: 1024x1 R32F texture with linear filtering for smooth interpolation
- Zone highlight boundaries converted through sRGB transfer when GPU path active
- Tracks `gpu_chain_active` to detect transitions requiring texture re-upload
- JPEG/DNG export path completely unchanged (CPU only)

## 2026-02-24 — Expose 4 new native demosaic tunables

Added parameters for hardcoded constants in the native fusion algorithm:

- `cd_sharpness` (0–2, default 1.0): Controls colour-difference interpolation
  between bilinear (0) and cubic (1). Cubic overshoots at sharp colour
  boundaries; backing off trades marginal sharpness for fewer ringing artifacts.
  Effect is attenuated by the low R/B luminance weights (~14% of output).
- `edge_gamma` (0.1–3.0, default 1.0): Exponent on inverse-gradient directional
  weights in Phase 3. Higher = more aggressive direction selection at edges.
- `nyquist_thresh` (0–2, default 0.5): Detection threshold for Nyquist-frequency
  texture in Phase 5. Lower = more pixels flagged for reduction.
- `lpf_spread` (0–3, default 1.0): Scales the cardinal/diagonal weights of the
  low-pass filter used in Phase 2 ratio estimation. 0 = centre-only (no spatial
  context), 1 = original kernel.

All four are wired through CLI (`--cd-sharpness`, `--edge-gamma`,
`--nyquist-thresh`, `--lpf-spread`) and added to the Optuna script as new
search dimensions.  Default values produce bit-identical output to previous code.

## 2026-02-24 — Optuna results: new native demosaic defaults

### Optimisation run
102 trials (TPE Bayesian, ~5 min/trial) across multiple test RAW files.
Best trial surpassed libraw baseline: score 27.57 vs 25.26 (+2.31).

### New defaults (from Optuna best trial #102)

| Parameter | Old | New | Rationale |
|-----------|-----|-----|-----------|
| lum_weight_r | 0.2126 | 0.1095 | Heavier green (w_G=0.86 vs 0.72): green has 2x sampling density, real measurements at green sites |
| lum_weight_b | 0.0722 | 0.0310 | R/B contribute only 14% — reduces interpolation noise in luminance |
| xtalk_correct | false | true | Safe with low R/B weight; cleans up R/B estimates for better dGR/dGB |
| xtalk_strength | 1.0 | 1.9717 | Aggressive correction, attenuated by low R/B luminance weight |
| xtalk_edge_thresh | 0.3 | 0.4640 | More relaxed edge rejection |
| refine_iters | 1 | 2 | Second pass measurably improves green estimate |
| lo_threshold | 0.05 | 0.0206 | Wider, gentler alpha transition band |
| hi_threshold | 0.20 | 0.4358 | (same — more pixels in partial blend) |
| arthresh | 0.75 | 0.8185 | Slightly more trust in RCD ratio method |
| homo_eps | 0.10 | 0.1344 | Slightly more lenient homogeneity test |
| notch_strength | 1.0 | 1.0 | Unchanged — optimizer confirmed full notch is optimal |

### Comparison (P1310272.ORF, Olympus E-M10)

| Metric | native (old) | native (optimised) | libraw |
|--------|-------------|-------------------|--------|
| p90_gradient | 18.68 | 20.62 (+10%) | 18.87 |
| hf_rms_edges | 5.19 | 6.44 (+24%) | 5.45 |
| MF% | 0.81 | 0.92 (+14%) | 0.85 |
| cb/hf | 0.0010 | 0.0054 | 0.0003 |

CB increase is acceptable — in monochrome, CB looks like film grain, not
false colour.  Visually: optimised native + capture sharpen approaches
libraw-hybrid-wavelet sharpness without the zipper artifacts.

### Score function caveat
Initial Optuna score over-penalised CB artifacts (-50x cb_fraction, -100x
nyquist_pct), pushing the optimizer toward soft images.  The best parameters
still won because sharpness gains outweighed penalties, but score weights
should be revisited if re-running.  Added `hf_rms_edges` (+2.0) to the
composite score as a noise-robust sharpness measure.

### Infrastructure fix
`--fusion-lo` / `--fusion-hi` now set `native_params` directly in cli_parser.
Previously, pipeline_runner unconditionally overwrote native lo/hi from
adaptive_params defaults, ignoring the native-specific defaults.

## 2026-02-23 — Native demosaic Phase B: tunable params + Optuna

### New CLI flags (all `--fusion native` only)
- `--notch-strength <f>` — blend raw/filtered diff (0=no filter, 1=full). Most
  impactful for sharpness vs artifact trade-off.
- `--lum-weights <R,B>` — override Rec.709 luminance weights.
- `--refine-iters <N>` — green refinement iterations (0=skip, 1=default, max 3).
- `--arthresh <f>` — HA fallback ratio threshold (already existed in struct,
  now exposed as CLI flag).
- `--homo-eps <f>` — homogeneity threshold (same).

### Optuna optimisation
- `scripts/optimize_native.py` — Bayesian optimisation over 11 parameters.
  Generates libraw baselines once, then trials. Composite score: sharpness,
  checkerboard fraction, edge CB, noise, Nyquist energy.
- Study stored in SQLite (`scripts/optuna_study.db`) for resume.

### Implementation notes
- Notch filter bypass: when `notch_strength=0`, skip filter entirely (no alloc).
  When 0<s<1, blend: `s*filtered + (1-s)*raw`.
- Phase 2b refinement loop: entire 3-step block (refine G, recompute diffs,
  re-interpolate) wrapped in `for (refine_iter...)`. PQ_Dir freed after loop.

## 2026-02-23 — Native demosaic quality diagnostic (Phase A)

### Infrastructure
- Created `scripts/compare_fusion_modes.sh` — runs native vs libraw on all RAW files,
  then compares via `compare_images.py`.
- Added `--json` flag to `compare_images.py` for machine-readable output.
- Moved `invert3x3` from `ahd_demosaic.cpp` to shared `src/math_utils.h`.

### Spectral crosstalk correction (disabled by default)
Implemented Phase 0 in native demosaic: derive spectral crosstalk coefficients from
`cam_xyz`, subtract estimated contamination from neighbouring channels per CFA pixel.
CLI flags: `--xtalk-correct`, `--no-xtalk-correct`, `--xtalk-edge-thresh`.

**Finding: counterproductive for monochrome.** Crosstalk (filter spectral overlap) makes
channels *more* similar, which *reduces* CFA grid artifacts. Correcting it pushes channels
apart, amplifying the grid. cb/hf went from 0.0009 → 0.0061 (6.8x worse) on test image.
Additionally, the `inverse(cam_xyz)` approach gives nonsensical coefficients (negative
values, too-large magnitudes) — it's a colour-science transform, not a spectral mixing
matrix. Disabled by default.

### Diagnostic results (10 images, Canon G16 + OM-5)
- **Sharpness**: native lags libraw by 5–24% (p90 gradient). Biggest gap on low-detail
  scenes (IMG_0934 -21%, IMG_0936 -24%). High-detail scenes closer (-1% to -7%).
- **Checkerboard artifacts**: mixed globally (native better on ~4/10 images), but native
  has significantly worse cb_at_edges on coloured scenes (P3150359: 0.116 vs -0.002).
- **Noise**: comparable (both near-zero in flat regions after tone mapping).
- **Orientation bug**: some images show swapped dimensions (native applies EXIF rotation,
  libraw doesn't?). Worth investigating.

### Next steps (Phase B)
- Notch filter strength parameter (main lever for sharpness)
- Luminance weight tuning
- Optuna parameter optimisation

## 2026-02-22 — Tone curve system redesign

Replaced fixed 11-zone `ZoneCurve` with flexible `ToneCurve` (arbitrary control
points, up to 32). Added `ParametricAdjust` for shadow lift, highlight compression,
and midtone contrast. All 8 existing presets migrated mechanically — same 11 zone
input/output pairs, now as `ToneCurve::Point` structs.

- `apply_parametric()` computes effective curve from base curve + parametric offsets.
  Shadow/highlight use quadratic weight functions; midtone contrast uses sin(pi*x).
- Preview window: zone sliders replaced with 3 parametric sliders + curve display
  (Fritsch-Carlson LUT drawn as line, control points as draggable dots, zone marks
  as tick labels on input axis).
- `zone_inputs[]` and `zone_labels[]` kept as UI reference marks, no longer part
  of the data model.
- `build_tone_lut()` arrays changed from fixed [10]/[11] to [MAX_POINTS] to handle
  variable point counts.

## 2026-02-21 — GPU preview window (--preview)

Added opt-in `--preview` flag using SDL3 + SDL_GPU.  Opens a window showing the
display-referred (tone-mapped sRGB) image before writing output files.

- SDL3 is optional: detected via pkg-config, guarded by `HAS_PREVIEW` define.
  Without SDL3, `--preview` prints an error and proceeds normally.
- Rendering: SPIRV shaders (vertex + fragment) compiled with glslc, embedded as
  `constexpr uint8_t[]` in `src/preview_shaders.h`.  R32_FLOAT texture for the
  monochrome data.  Fullscreen quad with UV transform uniforms for zoom/pan.
- Zoom: scroll wheel at cursor position, clamped to [fit, 8x fit].
  Pan: left-click drag, clamped to image bounds.
- Pipeline integration: extracted `apply_display_processing()` from
  `write_jpeg_output()`.  For JPEG, display-processes then previews then writes.
  For DNG, previews a display-processed copy while preserving original for DNG.
- ESC or Q closes the window and proceeds to write output.

## 2026-02-21 — Native demosaic parameter sweep: homo_eps, direction selection, alpha thresholds

Systematic investigation of native demosaic Phase 2 (direction selection) and
Phase 4 (alpha blend) parameters.  Tested on 6 images across 3 cameras
(Olympus E-M10, Canon, Fuji X-T2).

**homo_eps sweep (0.02–10.0):** Controls the homogeneity consistency threshold
for H/V direction selection.  Lower values make homogeneity counting more
discriminating; higher values create more ties (resolved by VH_Dir gradient
analysis).  At eps=10 (effectively VH_Dir-only), 5/6 images improved: less
checkerboard, more sharpness, higher MF%.  One image (P5250641, dense isotropic
foliage) showed 6.5× checkerboard increase — but visually imperceptible at
100% zoom.  The absolute CB level (0.020) is still below where we started
before removing the median pre-filter.

**Adaptive direction selection (two attempts, both reverted):**
1. Confidence thresholding: use VH_Dir when confident (|VH_Dir-0.5| > 0.15),
   fall back to homogeneity when ambiguous.  Result: identical to VH_Dir-only
   because VH_Dir is confident even when wrong — its magnitude doesn't
   correlate with correctness.
2. Weighted voting: sum VH_Dir vote (scaled by confidence) and homogeneity
   vote (scaled by margin).  Same result — VH_Dir's vote magnitude always
   dominates.  The fundamental problem is VH_Dir doesn't produce ambiguous
   values (near 0.5) in isotropic texture; it picks a direction confidently,
   just incorrectly more often.

**Conclusion:** Kept homo_eps=0.10 (current default).  VH_Dir-only is better
on average but regresses one image type.  The regression is visually
imperceptible but measurable.

**Alpha threshold sweep (lo=0.02–0.15, hi=0.10–0.50):** Controls the
smoothstep blend between raw CFA (alpha=0) and L_demosaic (alpha=1) based on
local colour strength.  Across 9 parameter combinations: checkerboard varied
12%, sharpness 1.6%, MF% 3%.  The thresholds have minimal impact on this
(mostly neutral) test image.  Current defaults (lo=0.05, hi=0.20) are in the
sweet spot.

**Camera-specific panchromatic weights (investigated, not implemented):**
Derived Y-row weights from inv(cam_xyz) for Olympus E-M10: [0.238, 0.762, 0.000].
Blue gets zero weight (negative raw Y-row value clamped).  Difference from
Rec.709 [0.213, 0.715, 0.072] is small — would shift R/G weights by 2-5
percentage points.  Not worth the added complexity of passing cam_xyz to native
demosaic for negligible gain.

## 2026-02-21 — Wavelet detail injection for native demosaic: made things worse (reverted)

Attempted to port the libraw hybrid-wavelet detail injection approach to the
native demosaic. Replaced Phase 4b/4c (notch + alpha blend) with à trous wavelet
decomposition of the diff signal: scale 1 gets alpha-modulated notch treatment,
scales 2+ and lowpass injected unconditionally. Result: checkerboard DOUBLED
(0.0062→0.0127), MF% dropped (2.32→2.17).

Root cause: the native diff = cfa - L_demosaic has ~100 DN peak-to-peak CFA
amplitude (raw colour values minus mono luminance estimate). The libraw path's
diff = direct_mono - ref_mono is tiny (mono vs mono). With large CFA amplitude,
nonlinear mixing at edges creates sidebands that leak into scales 2+, which are
injected unconditionally. The approach is fundamentally unsuitable for the
native demosaic's signal structure.

## 2026-02-21 — Edge-directed LPF for RCD ratio estimation: marginal (reverted)

Tested using VH_Dir from Phase 1 to make the 3×3 LPF in Phase 2a anisotropic
(horizontal-only or vertical-only averaging based on local edge direction).
Result: +2% edge sharpness vs +30% checkerboard. The isotropic blur gives the
ratio method a smoother brightness field, producing more consistent colour
differences. Reverted; added comment documenting the tradeoff.

## 2026-02-21 — Remove median pre-filter and noise-aware weights (native demosaic)

Removed two operations from native demosaic that were destroying information:

**Median pre-filter (Phase 3a½):** Replaced known colour differences at R/B
sites with median-of-3 along interpolation direction. Was introducing
CFA-frequency discontinuities that the cubic interpolation (1.125/-0.125
coefficients) amplified into artifacts — visible as white pixel spikes under
sharpening. Measured impact: checkerboard dropped 4× (0.0255→0.0062),
nyquist energy dropped 12×, flat-region HF dropped 30%. The apparent
"sharpness loss" (mean gradient 9.29→8.46) was artifact energy removal, not
genuine detail loss.

**Noise-aware luminance weights (Phase 4a):** Inverse-variance weights heavily
favored green (~85%+), discarding the actual R/B measurement at R/B pixels in
favor of interpolated G. Noise suppression belongs in the denoise stage.
Luminance weights now always Rec.709. Noise-aware alpha thresholds in
compute_alpha_map are unaffected.

## 2026-02-20 — 5×5 (π,π)-only notch filter: no measurable improvement (reverted)

Removed inverse-variance (BLUE) weight computation from Phase 4a luminance
assembly. The noise-aware weights heavily favored green (~85%+), discarding
the actual R/B measurement at R/B pixel positions in favor of interpolated G.
This reduced noise but also reduced sharpness — interpolated values can't
capture high-frequency content that the real sample does.

Luminance weights are now always Rec.709 (w_R=0.2126, w_G=0.7152, w_B=0.0722).
These reflect spectral response, not noise. Noise suppression belongs in the
dedicated denoise stage (BM3D/wavelet), which uses proper spatial methods that
distinguish noise from detail.

Noise-aware alpha thresholds (in compute_alpha_map) are unaffected — they still
use the noise model to distinguish noise from colour in the alpha map.

## 2026-02-20 — 5×5 (π,π)-only notch filter: no measurable improvement (reverted)

Designed and implemented a 5×5 non-separable notch filter with
H(ωx,ωy) = 1 - (1/16)(1-cos ωx)²(1-cos ωy)² to replace the separable 3-tap
[1/4, 1/2, 1/4] in native demosaic. The 3-tap zeros three Nyquist points
((π,π), (π,0), (0,π)); the 5×5 zeros only (π,π) checkerboard, preserving 5×
more detail at (3π/4, 3π/4). Mathematically correct, all tests passed.

**Result: no measurable difference.** Checkerboard metrics, sharpness, and flat
noise were essentially identical. Root cause: the notch filter operates on
`diff = cfa - L_demosaic`, a small correction term blended with `(1 - alpha)`.
In neutral areas (alpha≈0), the full diff reconstructs the original CFA
regardless of filter. In coloured areas (alpha≈1), the diff is suppressed by
alpha regardless of filter. Only the narrow transition band (0.05–0.20 colour
strength) is affected — too small to matter.

Same reasoning applies to adaptive notch strength (modulating filter by local
(π,π) energy): it optimises a negligible signal path. Not worth pursuing.

## 2026-02-20 — Guided filter for gain map colour filters

Replaced the raw (noisy) gain map with a guided-filter-smoothed version.
The guided filter (He et al. 2013) smooths the gain map while preserving
edges present in the fused mono image — solving the halo problem from the
Gaussian blur attempt (2026-02-19).

- `src/guided_filter.cpp`: O(N) guided filter via box filter decomposition.
  6 box passes + 5 element-wise passes. Parameters: radius=8, epsilon=0.01.
- `src/demosaic_common.cpp`: `apply_direct_gain_map()` shared helper applies
  the per-pixel gain map directly (no spatial smoothing).
- Gain map now applied to all demosaic-to-RGB modes: libraw-hybrid-wavelet
  (was raw gain map), libraw (was no filter support), amaze-native and
  ahd-native (were Bayer-domain filter, now post-fusion gain map).
- Stage 6 Bayer-domain filter skipped for all gain-map modes (not just
  libraw-hybrid-wavelet).

## 2026-02-20 — Multi-backend denoiser (wavelet + NLM)

Added a-trous wavelet BayesShrink and Non-Local Means denoisers alongside
existing BM3D. Wavelet is the new default (`--denoise` now uses wavelet mode).

- Wavelet: 5-7 scale a-trous decomposition, BayesShrink soft thresholding per
  scale, noise variance propagation via empirical cascade factor (VARF ≈ 0.8535).
- NLM: integral-image accelerated patch distance computation, O(N * S^2)
  complexity independent of patch size. h = sigma gives good baseline.
- Sigma estimation extracted into shared `estimate_sigma()` function used by
  all three backends (priority: explicit > noise profile > MAD).
- NLM h parameter: using h = sigma directly (not h = k*sigma*strength) since
  the dispatcher already scales sigma by strength before calling backends.
  Initial k=0.5*strength caused double-strength application and near-zero
  weights for similar patches.
- Signal-dependent noise: both wavelet and NLM now accept optional NoiseCoeffs.
  When provided, wavelet uses per-pixel BayesShrink thresholds from the noise
  model evaluated at the lowpass signal estimate at each scale. NLM precomputes
  a per-pixel inv_h_sq map from the noise model. Key benefit: avoids
  over-smoothing dark regions where noise is lower than the global sigma
  estimate. h(x) floored at 10% of global sigma to avoid instability in
  near-black areas.

## 2026-02-20 — Removed unused hybrid fusion modes

Removed 5 fusion modes that were unused: `libraw-hybrid`, `ahd-native-hybrid`,
`ahd-native-hybrid-wavelet`, `amaze-native-hybrid`, `amaze-native-hybrid-wavelet`.

These modes combined native or LibRaw demosaicing with hybrid detail injection
(notch-filter or wavelet-domain). In practice, only `libraw-hybrid-wavelet`
(the default) was used. The simpler `*-hybrid` (notch) variants and the
native-demosaic hybrid variants added complexity without clear benefit.

Deleted: `src/libraw_hybrid.cpp`, `include/raw_mono/libraw_hybrid.h`.
Made `hybrid_wavelet_from_rgb()` internal to `libraw_hybrid_wavelet.cpp`.
Kept: `ahd-native`, `amaze-native` (plain demosaic + Rec.709 desaturation).

## 2026-02-19 — Gaussian blur on gain map: creates halos (DO NOT RETRY)

**Problem:** The colour gain map (for virtual filters in hybrid fusion modes) is
noisy because it's computed per-pixel from demosaiced RGB with chroma noise.
With extreme weights like `1.5, 0.6, -0.3`, the noise is visually obvious.

**Attempted fix:** Gaussian blur the gain map (sigma=8) before applying it.

**Result:** White halos around high-contrast edges (e.g. dark trees against
bright sky). The blur smears gain values across luminance/colour boundaries,
which is exactly what you'd expect — a dark tree pixel gets gain blended with
adjacent bright sky pixels.

**Why it's unfixable with spatial blur:** The gain map noise and edge detail
are both per-pixel variation. Any isotropic spatial filter that removes one
also destroys the other. This is fundamental, not a tuning problem.

**Status:** Reverted. The gain map remains unsmoothed. Any future approach to
gain map noise must be edge-aware (bilateral, guided filter, median, or
joint bilateral upsampling from coarser resolution).

## 2026-02-19 — Native demosaic checkerboard: post-filtering approaches exhausted

**Problem:** Native demosaicer has ~6× more checkerboard than AMaZE hybrid-wavelet
(global_cb 0.045 vs 0.007). The existing `notch_filter_3tap` on `diff` only
handles the CFA's own grid pattern; it cannot remove checkerboard baked into
`L_demosaic = G_est - w_R*dGR - w_B*dGB` from interpolation errors.

**Root cause analysis:** The checkerboard in L_demosaic leaks through in both
coloured regions (alpha≈1, L=L_demosaic directly) and neutral regions (the
`(L_demosaic - notch(L_demosaic))` residual term). No amount of post-filtering
on `diff` can fix this — the base signal itself is contaminated.

**Approaches tried (all reverted):**

1. **Wavelet decompose diff, notch scale 1 only** — Identical metrics to the
   existing global notch. The B3-spline à-trous at spacing=1 isolates such a
   narrow band near Nyquist that it captures essentially the same content.

2. **Notch L_demosaic with separable [1/4,1/2,1/4]** — Checkerboard eliminated
   (0.0001) but sharpness halved (13.65→6.45). The separable notch zeros THREE
   Nyquist points: (π,π), (π,0), (0,π). The last two are horizontal/vertical
   Nyquist — genuine edge detail, not artifacts.

3. **Targeted (π,π)-only notch on L_demosaic** — Derived a non-separable 3×3
   kernel [-1/16,1/8,-1/16; 1/8,3/4,1/8; -1/16,1/8,-1/16] that zeros only
   (π,π) while preserving cardinal Nyquist perfectly. Checkerboard reduced to
   0.0001, sharpness improved to 8.60 (from 6.45 with broad notch) but still
   37% below baseline 13.65. The double-notch cascade (L_demosaic + diff)
   over-attenuates near (π,π). Removing the diff notch recovers sharpness but
   fails `test_notch_reduces_checkerboard` (CFA grid leaks in transition
   regions where 0 < alpha < 1).

4. **Hybrid-wavelet architecture** (restructure Phase 4 to match AMaZE HW path)
   — Not attempted in full. Analysis showed this can't help alone because the
   native demosaicer's L_demosaic IS the base signal (unlike AMaZE HW where
   the base is checkerboard-free desaturated RGB). Adding wavelet-recovered
   detail at scales 2+ would also reintroduce colour contamination since diff
   carries colour-dependent residuals.

**Key insight:** `notch_filter_3tap` is a separable lowpass, not a targeted
notch. Its 2D response `H(ωx,ωy) = (0.5+0.5cos(ωx))(0.5+0.5cos(ωy))` zeros
(π,0) and (0,π) in addition to (π,π). The targeted kernel we derived is the
correct (π,π)-only notch, but even that can't overcome the fundamental issue:
the native demosaicer's interpolation creates checkerboard errors that are
entangled with genuine high-frequency detail. Post-filtering cannot separate
them without collateral damage.

**Conclusion:** Further checkerboard improvement in the native demosaicer
requires fixing the interpolation itself (better G_est / colour-difference
estimates at edges) rather than post-filtering. The current notch-on-diff
approach is the best achievable without changing the interpolation algorithm.

## 2026-02-17 — Native AHD demosaicing

Implemented native AHD (Hirakawa & Parks 2005) operating on ProcessingBuffer,
eliminating the LibRaw round-trip for AHD-based fusion modes.

**Implementation:** `src/ahd_demosaic.{h,cpp}`, ~400 lines. Four phases:
1. Green interpolation (H and V) with gradient-corrected bilinear + median clamp
2. R/B colour-difference interpolation at all sites (both directions)
3. CIELab conversion + adaptive homogeneity mapping (4-neighbour)
4. Direction selection via 3x3 windowed homogeneity sum (H vs V, ties averaged)

Tile-based (256x256, 5px overlap). Full CIELab homogeneity when `cam_xyz` is
provided; falls back to Rec.709 luminance-only otherwise.

**Test results (olympus_em10.ORF):**
- Native AHD vs LibRaw AHD: PSNR 21.3 dB, mean_diff 2777 (expected — different
  preprocessing paths: WB, black subtraction, auto-scaling, colour space)
- Laplacian energy ratio AHD/AMaZE = 1.11 (AHD is comparable smoothness to AMaZE,
  confirming the "smooth base" property that makes hybrid-wavelet work well)

**New fusion modes:** `ahd-native`, `ahd-native-hybrid`, `ahd-native-hybrid-wavelet`.
These replace the LibRaw-based AHD modes for cases where Bayer-domain colour
filters need to be visible to the demosaicer.

## 2026-02-17 — LibRaw "AMaZE" is actually AHD; hybrid-wavelet sharpness gap explained

**Key finding:** LibRaw 0.21.4 does not include AMaZE. Setting `user_qual=10`
falls through to AHD (Adaptive Homogeneity-Directed) with a
`LIBRAW_WARN_FALLBACK_TO_AHD` warning we never checked. All "amaze-hybrid-*"
fusion modes using LibRaw have been using AHD demosaicing, not AMaZE.

This explains the 44% sharpness gap between `amaze-hybrid-wavelet` (LibRaw/AHD)
and `amaze-native-hybrid-wavelet` (true AMaZE). The hybrid-wavelet architecture
computes `diff = direct_readout - demosaic_base` and injects wavelet scales 2+.
AHD is inherently smoother than AMaZE, so:
- Smoother base → larger diff signal → more detail injected from direct readout
- Native AMaZE is too sharp as a base — it captures fine detail that overlaps
  with the direct readout, shrinking the diff and reducing detail injection

**Architectural insight:** hybrid-wavelet fusion works best when the demosaiced
base is smooth/structural, leaving fine detail to the direct readout (true
per-pixel measurement). A sharper demosaicer *hurts* the hybrid result.

**Action items:**
- Renamed LibRaw fusion modes: `amaze-*` → `ahd-*` (accurate naming)
- Plan: implement native AHD for hybrid-wavelet fusion (TASK_NATIVE_AHD.md)
- AHD licensing: algorithm not patented (Hirakawa & Parks, 2005 IEEE paper);
  dcraw code is non-RESTRICTED ("free for all uses"); LibRaw code dual-licensed
  LGPL 2.1 / CDDL 1.0. Can implement from paper or adapt from dcraw.

## 2026-02-17 — Camera→sRGB colour matrix for native AMaZE

Native AMaZE outputs camera RGB, but Rec.709 desaturation expects sRGB. Added
`apply_camera_to_srgb()`: inverts the 3×3 XYZ→Camera matrix (from `cam_xyz`),
multiplies by sRGB-from-XYZ, row-normalises to preserve neutral white, applies
per-pixel. DNG sharpness gap dropped from 44% to <0.2%. Fixed misleading
`cam_xyz` comment in `raw_image.h` (it's XYZ→Camera, not Camera→XYZ).

## 2026-02-17 — Clean-room AMaZE demosaicing

Implemented clean-room AMaZE from Konecny's thesis (2025, Chapter 3). All three
phases: green channel H/V interpolation (CR/HA selection, variance-based
refinement, Nyquist detection/curvature), diagonal green refinement, chroma
interpolation. Tile-based processing (TS=512, 16px overlap) with OpenMP.

Gap corrections applied: GAP-1 (forced HA near clip_pt), GAP-2 (sign convention),
GAP-3 (two-path bounding), GAP-4 (MIN in ID), GAP-5 (Nyquist variance formula),
GAP-6 (post-bound squared values), GAP-7 (w_var second condition), GAP-8
(diagonal bounding thresholds), GAP-9 (rbint average), GAP-11 (channel split),
GAP-12 (asymmetric diagonal weights), GAP-14 (V^P/V^N at green only).

Native vs LibRaw comparison on Olympus E-M10: mean_diff=2781 (on 0-65535 scale),
PSNR=21.3 dB. Differences are expected due to different preprocessing paths
(WB, black subtraction, auto-scaling, color space). Both produce structurally
correct images.

Three new fusion modes: `amaze-native`, `amaze-native-hybrid`,
`amaze-native-hybrid-wavelet`. The key benefit: virtual colour filters are
applied in the Bayer domain before demosaicing, rather than via a post-fusion
gain map. This is more physically correct.

Refactored hybrid functions: extracted `_from_rgb()` variants that accept
pre-computed `AmazeRgbImage`. Existing `amaze_hybrid()` / `amaze_hybrid_wavelet()`
became thin wrappers. All 7 existing amaze_hybrid tests pass identically.

## 2026-02-17 — Fix checkerboard artifacts in native AMaZE

Initial native AMaZE had cb/hf = 0.046 vs LibRaw's 0.002 (25x worse). Four bugs
identified and fixed:

1. **CR formula** (Phase 1b): Used `G*R/(R_far)` instead of `G*2*R/(R+R_far)`.
   The correct formula uses the average of center and far same-color as denominator.
   28% CB reduction.

2. **Gradient weight direction** (Phase 1b, Phase 2c): Used swapped weighting
   (up weight × down estimate) instead of direct (up weight × up estimate).
   Changed in 3 locations: HA combination, cardinal combine, green-site CD.
   37% CB reduction.

3. **Green-site w_hv** (Phase 1e): Green sites were skipped, leaving w_hv=0.5.
   The Phase 1h confidence check reads these values from diagonal neighbors,
   so they must be computed. Added id_v/id_h and CD computation at green sites.
   Negligible CB change but correct behavior.

4. **rbint undefined at green sites** (Phase 2a/2c): rbint was only set at R/B
   sites. Phase 2c reads rbint at cardinal neighbors (all green sites), getting 0.
   This broke the CR formula in Phase 2c, forcing HA-only re-interpolation.
   Fix: set rbint = cfa_value at green sites. **78% CB reduction** (biggest fix).

Approaches tried and reverted:
- Squared gradient weights (1/gradient² instead of 1/gradient): made CB worse.
- CFA pre-blur + squared gradients: cross-contamination made CB even worse.
- Disabling Nyquist: no significant CB change (Nyquist is not the root cause).

Final result: cb/hf = 0.008 (was 0.046), only 2.5x from LibRaw (was 25x).
In hybrid wavelet mode: cb/hf = 0.007 vs LibRaw HW 0.005 (1.4x gap).
Remaining gap is primarily from color space differences (camera vs sRGB).
All 16 tests pass.

## 2026-02-17 — Native demosaic: CFA notch filter experiments (paused)

Investigated replacing Phase 4 (Luminance Assembly with alpha blend) with a
frequency-domain CFA notch filter. The idea: target the three CFA frequency
peaks — (π,π) checkerboard, (π,0) H-stripes, (0,π) V-stripes — via
modulation-demodulation (multiply by pattern, Gaussian lowpass, multiply back,
subtract). Much narrower than à trous wavelet scale-1 removal (~25% of spectrum
at σ=5 vs ~67% for à trous).

**Results in linear domain** looked promising: native mean gradient 41.74 vs
AMaZE HW 41.17 at σ=5, CB fraction 0.009 (good). However, **JPEG domain
metrics** told a different story: gradient 13.15 vs AMaZE HW 18.41 (29% behind),
MF% 2.13 vs 5.23 (2.5× less mid-frequency energy), CB 0.055 vs 0.018. The CFA
residual inflates linear gradient without contributing to perceived sharpness —
after tone mapping it becomes visible noise overlaying real edges.

**Key visual problem**: staircase artifacts at edges (tree branches, rooflines).
Root cause: channel-dependent edge displacement — adjacent Bayer rows have
different channel types (R-G vs G-B), so each channel sees an edge at a slightly
different spatial position, creating 1px zigzag steps. This IS at CFA frequencies
but is localized to edges, so a large-σ Gaussian (which averages over ~30px)
under-estimates the artifact there.

**Attempted fixes**:
- *Dual-sigma notch*: σ=5 in smooth regions, σ=2 at edges (detected from
  gradient of lowpass-filtered CFA). Reduced staircase somewhat but JPEG metrics
  remained poor.
- *L_dem at edges, CFA-cleaned elsewhere*: spatial blend using
  max(alpha, edge_strength) to select between Phase 1-3 demosaic luminance
  (smooth edges, CFA-free) and CFA-notched direct signal (sharp). Conceptually
  sound but introduced new artifacts in test.
- *L_dem + CFA_notch(direct − L_dem)*: mathematically simplifies to
  `cfa − CFA_freq(cfa) + CFA_freq(L_dem)` — L_dem cancels out, its CFA
  contamination (CB 0.018) leaks back. Dead end.

**Key insight for future work**: The staircase is a spatial-domain,
edge-localized artifact. Frequency-domain tools (notch filters, wavelets) are
inherently non-local and struggle to track it without collateral damage to nearby
texture. A future approach should work in the spatial domain at edges —
potentially improving Phase 2 direction selection quality or using an edge-aware
post-filter.

Branch left at committed state: Phase 4 = Luminance Assembly with Rec.709
weights and alpha blend. The Phase 2 improvements (homogeneity-directed
selection, median pre-filter, iterative green refinement) are committed and
working.

## 2026-02-16 — Removed native hybrid wavelet; homogeneity-directed green

**Removed `--fusion native-hybrid-wavelet`.** Diagnostic analysis showed this
mechanism is architecturally mismatched with native demosaic. Native already
incorporates raw CFA values via alpha blending, so `(direct − native)` is near
zero at 92% of pixels (mean |diff| = 0.39% of white level; green sites ≈ 0.1%).
The wavelet decomposes noise-floor signal and the blur in the à trous transform
spreads sparse coloured-area corrections across edges, making the result
marginally *softer* than plain native (gradient −0.3% on test image). By
contrast, AMaZE hybrid works because `(direct − amaze)` has meaningful structure
at every pixel (~5–10% of white level).

**Improved native demosaic with three changes:**
1. *Homogeneity-directed green selection* — replaced variance-based H/V blending
   with neighbourhood homogeneity counting (8 same-colour neighbors, adaptive
   threshold). Hard selection instead of soft blend; VH_Dir breaks ties.
2. *Median pre-filter* — 3-point directional median on colour differences at
   source sites before interpolation, using direction map from step 1.
3. *Iterative green refinement* — one round of G_est update using interpolated
   colour differences, then re-interpolate.

Comparison on P5250643 (JPEG domain): native mean gradient 9.18 vs plain AMaZE
9.28 — only 1.1% behind. Edge-region HF 8.97 vs 7.86 (native wins at edges).
CB/HF ratio 0.016 vs 0.002 (native still has some residual CFA grid).

## 2026-02-16 — Native monochrome demosaic: implementation and sharpness tuning

### Implementation

New `--fusion native` mode: CFA-aware edge-directed demosaicing that operates
directly on the Bayer mosaic to produce monochrome luminance. No LibRaw demosaic
dependency. Inspired by RCD (ratio-corrected interpolation) and AMaZE (variance-
based direction selection, adaptive fallback).

**5-phase algorithm:**
1. Directional analysis — 4-direction oscillation energy (H, V, P, Q) with
   neighbourhood refinement.
2. Green channel interpolation — RCD ratio correction with HA fallback,
   gradient-weighted directional estimates, variance-based direction selection
   (two-pass to avoid forward dependencies).
3. Colour-difference interpolation — 6 geometric cases with curvature correction
   (1.125/-0.125 coefficients) and PQ_Dir-weighted diagonal cases.
4. Luminance assembly — `L = G_est - w_R·dGR - w_B·dGB`, alpha-blended with
   direct readout based on colour strength.
5. Optional Nyquist refinement — reduces correction at R/B sites where H/V
   estimates disagree strongly.

Files: `include/raw_mono/native_demosaic.h`, `src/native_demosaic.cpp`,
`test/test_native_demosaic.cpp`. CLI: `--fusion native`.

### Sharpness analysis vs pure AMaZE

Native output was ~10% softer than `--fusion amaze` (LibRaw AMaZE + Rec.709
desaturation). Investigated three categories of improvements:

**1. Channel weights (significant CB improvement, minor sharpness)**

Default luminance weights were equal 1/3 for R, G, B. Changed to Rec.709
(0.2126, 0.7152, 0.0722) to match what AMaZE+desaturation does. Green has 2x
sampling density on Bayer; at green sites G_est is a real raw value (no
interpolation). With Rec.709, 71.5% of output at green sites comes from real
data vs 33% with equal weights. CB artifacts dropped 37%; sharpness improved ~1%.

Also fixed: native mode was missing from the noise profile loading condition in
`pipeline_runner.cpp`, so noise-aware inverse-variance weights never activated.

**2. Phase 2/3 refinements (marginal impact)**

- **Direction sharpening** (kept): Power-function `hvwt²/(hvwt²+(1-hvwt)²)` to
  commit more decisively to H or V when preference is clear. Maps 0.6→0.69,
  0.7→0.84, 0.8→0.94. Small sharpness improvement.
- **VH_Dir modulation in Phase 3** (reverted): Used oscillation-energy direction
  map to bias colour-difference interpolation weights toward the preferred
  direction. Increased CB artifacts slightly without meaningful sharpness gain —
  VH_Dir computed from raw CFA can be unreliable at some pixels.

**3. Alpha threshold experiment (diagnostic)**

Raising thresholds (lo=0.15, hi=0.50) so more pixels use direct readout jumped
mean gradient from 8.45 to 8.94 (only 3.7% behind AMaZE) — but CB artifacts
exploded 40x. This proves the detail EXISTS in the raw data but is trapped
behind CFA grid contamination.

### Conclusion

| Metric | Original | Refined | AMaZE |
|--------|----------|---------|-------|
| Mean gradient | 8.33 | 8.45 (+1.4%) | 9.28 |
| MF% | 2.15 | 2.30 (+7%) | 2.70 |
| CB artifacts | 0.0064 | 0.0040 (-37%) | 0.0030 |

Phase 2/3 refinements can't close the remaining ~9% gap — it's architectural,
inherent to any from-scratch demosaic simpler than AMaZE. The hybrid wavelet
approach (decompose `direct−native` into wavelet scales, notch-filter scale 1 in
coloured areas, inject clean detail back) is the proper solution. Next step:
implement `--fusion native-hybrid-wavelet`.

## 2026-02-16 — Move gain map application before BM3D denoise

### Problem

Virtual colour filters with hybrid fusion modes (amaze-hybrid, amaze-hybrid-wavelet)
produce oversharpened, noisy output. Multiple approaches were tried and failed:

1. **Bayer-domain filter only** (v2): `apply_colour_filter(buf)` but AMaZE sees
   camera-WB-only data. The direct readout has per-channel CFA modulation from
   the filter; AMaZE doesn't. The hybrid diff captures this as a CFA-frequency
   artifact → oversharpened.

2. **CFA-adjusted weighted desaturation** (v3): Adjusted AMaZE's desaturation
   weights to match Bayer RGGB frequency (G×2). Only fixes DC mismatch, not
   high-frequency modulation → still oversharpened.

3. **Weighted desaturation only** (v4): No Bayer filter, weighted desaturation for
   AMaZE. Hybrid diff injection pushes toward neutral, diluting filter effect →
   filter effect gone.

4. **WB multiplier baking** (v5): Baked filter weights into LibRaw's `user_mul`
   so both paths see filtered data. Both are linear, but the fundamental problem
   remains: direct readout preserves per-pixel CFA modulation while AMaZE + Rec.709
   desaturation averages it. On a uniform neutral scene with red filter {2,0.7,0.25},
   R pixels in the direct readout normalize to 0.5 while AMaZE normalizes to a
   constant 0.47 everywhere. The diff alternates by CFA channel → oversharpened.

### Root cause

The hybrid architecture assumes direct readout and AMaZE produce similar values,
differing only in detail and CB artifacts. With a colour filter, they differ
**systematically at every pixel** due to different channel weighting, creating a
CFA-frequency artifact in the diff. This is inherent — no matter how the filter
is delivered to both paths.

### Solution

The hybrid diff must be computed on **neutral** (camera-WB only) data, where both
paths produce similar values and the diff is small and clean. The colour filter
effect is applied separately via a per-pixel gain map from AMaZE RGB.

Key change from the original gain map implementation (8db3ac3): the gain map is
now applied **before** BM3D denoising instead of after. Previously, the gain map
was applied in the display-referred JPEG pipeline (after tone curve), which
reintroduced per-pixel noise from the AMaZE RGB data into the already-denoised
image. By applying it before BM3D, the denoiser cleans up gain map noise together
with sensor noise.

Pipeline order for hybrid modes:
1. WB normalize (no colour filter on buf)
2. Hybrid fusion on neutral buf → clean mono
3. Compute gain map from AMaZE RGB (`weighted_lum / neutral_lum`)
4. Apply gain map → mono with filter tonal rendering
5. BM3D denoise → cleans everything
6. RL sharpen → etc.

### Verification

Comparison of 4 images (P5250643.ORF, amaze-hybrid-wavelet + denoise + sharpen):

| Image | Description |
|-------|-------------|
| mono_v6 | Neutral filter, gain map before denoise |
| mono | Neutral filter, previous code (8db3ac3) |
| mono_red_v6 | Red filter, gain map before denoise |
| P5250643_02 | External reference (RawTherapee or similar) |

```
Sharpness (gradient magnitude):
  mono_v6:     mean=13.98, p90=37.01, p99=109.00
  mono:        mean=13.98, p90=37.01, p99=109.00  (identical — no-op confirmed)
  mono_red_v6: mean=16.19, p90=39.81, p99=111.02  (+16% from tonal redistribution)
  02:          mean= 7.24, p90=19.42, p99= 66.60  (conventional tool, ~2x softer)

Noise (flat regions):
  mono_v6:     std=0.496
  mono:        std=0.496
  mono_red_v6: std=0.311  (lower — gain map attenuates noisy blue-channel regions)
  02:          std=0.000  (heavily denoised)

Checkerboard:
  mono_v6:     cb/hf=0.0030
  mono:        cb/hf=0.0030
  mono_red_v6: cb/hf=0.0019  (lower — no CFA-frequency artifact from filter)
  02:          cb/hf=0.0021

Spectrum (HF%):
  mono_v6:     1.02%
  mono:        1.02%
  mono_red_v6: 1.46%  (genuine tonal contrast, not artifacts)
  02:          0.10%  (10x less HF energy)
```

The red filter v6 shows healthy metrics: modest sharpness increase from genuine
tonal redistribution, lower noise and CB than neutral, no signs of oversharpening.

### Side note: why "direct" fusion is softer than hybrid wavelet

Direct readout (`bayer_to_mono(buf, 0)`) copies every Bayer pixel as-is. In
coloured scenes, adjacent R/G/B pixels differ due to spectral sensitivity,
creating a CFA-frequency checkerboard that the eye perceives as grain → appears
softer. AMaZE-hybrid-wavelet keeps AMaZE's clean interpolation as a base and
selectively injects genuine detail from the direct readout at scales 2+, while
notch-filtering CFA artifacts in coloured areas. Result: sharper and cleaner
despite using interpolated data as base.

### Side note: LibRaw AMaZE licensing

We use AMaZE via LibRaw (`user_qual=10`). In modern LibRaw (0.20+), AMaZE is
integrated into the main library under LGPL-2.1/CDDL. The old separate GPL-3.0
"demosaic pack" is deprecated.

## 2026-02-15 — Fix black level for Fujifilm (cblack pattern)

Fujifilm XF10 images had severely washed-out contrast with all Bayer-domain
fusion methods, while AMaZE looked correct. Root cause: LibRaw stores black
levels in three additive components — `color.black` (global), `cblack[0..3]`
(per-channel), and `cblack[6+]` (per-position repeating pattern). We only
read the first two. Fujifilm encodes its entire 1024 DN pedestal in the
pattern (`cblack[4..5]` = 2×2 dimensions, `cblack[6..9]` = 1024 each).

Without subtracting this pedestal, shadow contrast was compressed ~3×. AMaZE
was unaffected because `dcraw_process()` handles all three components internally.
Olympus was unaffected because it uses `color.black` (254), not the pattern.

Fix: fold `cblack[6+]` pattern into per-channel black levels in `load_raw()`,
mapping each pattern position to its CFA channel. Safe for cameras without a
pattern (`cblack[4]=0` → entire block skipped).

Diagnostic clue: `--info` showed `Black levels: R=0 G=0 B=0 G2=0` but
`Pixel range: 1050 .. 6142` — minimum well above reported black.

## 2026-02-15 — Joint bilateral filter for RL capture sharpening

Added joint bilateral filter as the adjoint step in RL deconvolution. The second
Gaussian blur (which spreads correction ratios) is replaced with a bilateral that
uses the current RL estimate as a guide image. This prevents corrections from
crossing high-contrast edges, suppressing halos while preserving sharpening in
textured regions.

Key design choices:
- Non-separable 2D convolution (bilateral is not separable). Radius = ceil(3*sigma_d).
- Precomputed spatial kernel; range weights computed per-pixel from guide.
- Border/interior split for performance (mirror only on borders).
- Falls back to regular Gaussian blur when sigma_r <= 0 (backward compatible).
- Default range_sigma = 0.02 (fraction of white_level). Empirically good balance
  between edge protection and smooth convergence.
- Guide = current estimate (img.data), which updates each RL iteration.

Files: `src/bilateral_blur.cpp`, `include/raw_mono/bilateral_blur.h`.
CLI: `--sharpen-bilateral <f>` (0-1), `--no-sharpen-bilateral`.

## 2026-02-14 — TV-Regularized RL: attempted and abandoned

Implemented TV regularization (isotropic 4-connected gradient step after each
RL multiplicative update). Two approaches tried:

1. **Pure L1 TV** (eps_tv = 1e-8): Passed synthetic tests but produced severe
   staircasing/posterization on real images. The subgradient `sign(diff)` treats
   all pixel differences equally — a 1-level smooth gradient gets the same force
   as a 1000-level edge, destroying tonal gradients in sky, walls, etc.

2. **Huber-smoothed TV** (eps = 0.01 * white_level, `diff/sqrt(diff²+eps²)`):
   Eliminated staircasing but still caused visible detail loss on real images
   compared to plain RL. The fundamental problem: TV penalises *all* gradients,
   including legitimate fine texture. The force on fine texture (diff ~10-30)
   is still 0.2-0.6 per neighbor, enough to visibly soften detail over 5 RL
   iterations. Increasing eps further would weaken anti-ringing effectiveness.

**Conclusion:** The simple explicit TV gradient descent approach is too blunt
for capture sharpening on real photographic images. The method works on synthetic
step-edge tests but fails on real content with continuous tonal gradients and
fine texture. Better approaches would need spatially-adaptive lambda (only
regularise near detected ringing) or the full Chambolle projection which solves
the TV proximal operator properly rather than taking a single gradient step.
Reverted all code. Task spec retained at `doc/TASK_TV_REGULARIZED_RL.md`.

## 2026-02-14 — Local Laplacian Filters: implemented, then removed from upstream

Implemented Local Laplacian Filters (Paris et al. 2011, fast approximation
Aubry et al. 2014) for halo-free detail enhancement on MonoImage.

**Infrastructure (kept):**
- Gaussian/Laplacian pyramid in `src/pyramid.{h,cpp}` — reusable by other modules.
  Uses 5-tap binomial [1,4,6,4,1]/16, separable, mirror boundary.
- Upsample scaling: 2× per separable pass (4× total for 2D).
- Core algorithm in `src/local_laplacian.cpp`, header `include/raw_mono/local_laplacian.h`.
- Unit tests in `test/test_local_laplacian.cpp` (7 tests, all pass).

**Wrong placement — removed from upstream pipeline:**
The algorithm was initially placed in the upstream pipeline (after capture
sharpening, on the linear MonoImage). This produced severely distorted images:

1. **Coarse-scale contrast distortion.** With auto_levels=8, the algorithm
   enhanced ALL pyramid levels including very coarse ones, dramatically
   altering the image's tonal structure. Even a smooth gradient got shifted
   by ~10% at alpha=0.5. Fixed by limiting to finest 3 levels (`detail_levels`),
   but the fundamental problem remained:

2. **Linear-space incompatibility.** The Local Laplacian algorithm (Paris et al.)
   is designed for perceptually-uniform (gamma-encoded) images. In linear
   scene-referred data, shadow detail has tiny absolute values. The power-law
   remapping (`pow(frac, alpha)` where alpha<1) massively over-amplifies these
   small differences. After the JPEG tone curve, this produces an unnatural
   "overcooked HDR" look with extreme micro-contrast everywhere.

**Conclusion:** Local Laplacian is a **perceptual/creative** tool, not a
capture sharpening tool. It belongs in the JPEG pipeline's display-referred
stage (after tone curve + sRGB gamma), alongside clarity and creative
sharpening — not in the upstream linear pipeline. The code is kept for
future use in creative sharpening; CLI flags and pipeline integration removed.

## 2026-02-14 — IDD-BM3D: attempted and abandoned

Attempted implementing IDD-BM3D (Danielyan, Katkovnik, Egiazarian 2012) for
joint deblurring+denoising as an alternative to the RL deconvolution pipeline.

**What was built (then reverted):**
- Phase 1: BM3D internal refactoring — extracted block matching into reusable
  `MatchTable`/`CompactMatch` + generic `stream_process()` callbacks. This
  worked correctly and preserved denoise equivalence.
- Phase 2: IDD-BM3D core — FFTW3-based Fourier-domain x-update alternating
  with BM3D frame shrinkage. 30-iteration outer loop.
- Phase 3: CLI integration (`--sharpen-method idd`, `--idd-mu`, `--idd-iterations`).

**Why it failed:**
- The auto-mu formula (`mu = 0.5/snr²`) was fundamentally wrong — it gave
  mu ≈ 213,000 when the correct range is ≈ 1–50. The formula was inverted
  (more noise → less regularisation, backwards).
- After fixing the formula direction, no single mu value produced good results
  across the image. Tested mu = 0.008, 0.5, 5, 50:
  - mu < 1: massive noise amplification, ringing at edges
  - mu ≈ 5: modest sharpening but visible detail loss in textures
  - mu > 50: converges to BM3D-only output, no deblurring
- All IDD outputs showed **worse detail preservation** than plain BM3D denoise
  (no sharpening). The iterative BM3D shrinkage progressively erodes fine
  texture that the Fourier update cannot restore.
- The algorithm didn't converge within 30 iterations for any mu value (the
  convergence threshold of 5e-4 was never reached).

**Root cause:** The paper's single-stage hard-threshold IDD-BM3D uses a fixed
noise sigma for all iterations, but the effective noise in the estimate changes
as deblurring progresses. This causes the threshold to be miscalibrated — too
aggressive in later iterations, removing recovered detail. The paper's results
were on synthetic blur+noise; real camera PSFs and the interaction with the
Bayer fusion pipeline produce different characteristics.

**Conclusion:** RL deconvolution with the existing noise-aware blend mask remains
the better capture sharpening approach for this pipeline. All IDD code was
reverted; the task spec (`doc/TASK_IDD_BM3D.md`) is retained for reference.

## 2026-02-14 — Capture sharpening optimisation & improvements

Implemented all 6 items from `doc/TASK_CAPTURE_SHARPEN_OPTIMIZE.md`.

**Performance (items 1-4):**
- OpenMP `#pragma omp parallel for` on all blur passes (horizontal, vertical, box)
  and RL per-pixel loops (ratio computation, update, damping).
- Interior/border split in direct Gaussian blur: removes `mirror()` from ~99.9% of
  pixels. Border pixels still use mirror reflection.
- Buffer reuse: new `gaussian_blur(src, dst, w, h, sigma, tmp)` overload. Capture
  sharpening allocates one tmp buffer for the entire RL loop instead of allocating
  64MB per call (30 calls with default iter=5, 2 blur calls per iteration).
- Convergence early-exit: tracks `max(|correction - 1|)` per iteration with
  `omp reduction(max:)`. Default threshold 1e-3. Uniform images converge in 1-2
  iterations.

**Quality (items 5-6):**
- Noise-aware blend mask: darktable-style 21-pixel cross-shaped neighbourhood,
  modified coefficient of variation, sigmoid mapping. Data normalised to [0,1]
  using `white_level` (darktable's sigmoid params are calibrated for that range).
  ISO-adaptive threshold: ISO 100 → 0.34 (more sharpening), ISO 1000 → 0.45
  (more conservative). On Olympus E-M10 ISO 200 test image: mean blend = 0.039
  (only ~4% of pixels get significant sharpening).
- Auto-radius estimation: `estimate_psf_sigma()` analyses green-channel diagonal
  neighbour ratios in centre 60% of ProcessingBuffer. `sigma = sqrt(1/ln(maxRatio)) * 0.8`.
  E-M10 kit lens: estimates sigma ~ 0.52. Falls back to 0.5 for AMaZE mode
  (no ProcessingBuffer available).

**CLI changes:** `--capture-sharpen auto`, `--no-sharpen-mask`.

### Default tuning: iterations and auto-sigma scale factor

Initial implementation used iter=15 (from RawTherapee) and raw max-ratio sigma
(no scale factor). Visual evaluation on the E-M10 test image showed pronounced
ringing/halo artifacts at high-contrast edges (license plate text).

Tested multiple combinations:

| Variant                  | sigma | iter | p99 sharp | hf_rms_edges | hf_rms_flat |
|--------------------------|-------|------|-----------|--------------|-------------|
| auto iter=15 (original)  | 0.65  | 15   | 149.4     | 23.4         | 4.18        |
| auto iter=8              | 0.65  | 8    | 141.4     | 20.6         | 4.08        |
| auto iter=5              | 0.65  | 5    | 135.6     | 18.8         | 4.03        |
| auto damp=0.3            | 0.65  | 15   | 132.2     | 19.2         | 4.05        |
| auto iter=8 damp=0.2     | 0.65  | 8    | 132.4     | 18.6         | 4.03        |
| **auto ×0.8 iter=5**     | 0.52  | 5    | 126.5     | 19.1         | 4.02        |
| no sharpen               | —     | —    | 108.2     | 14.7         | 3.94        |
| RawTherapee              | —     | —    | 101.4     | 7.6          | 4.34        |

**Findings:**
- Damping blends back toward the original *after* ringing has formed, so it
  softens halos but doesn't eliminate them. iter=8+damp=0.2 still showed
  visible halos on visual inspection.
- iter=5 looked most natural but still had a slight halo tinge with sigma=0.65.
- Tried percentile-based auto-sigma (99.5th instead of max), but this goes the
  wrong direction: `sigma = sqrt(1/ln(ratio))` is a decreasing function of
  ratio, so a lower percentile ratio gives a *larger* sigma (more aggressive).
  The max ratio actually gives the *smallest* (most conservative) sigma.
- Final approach: keep max-ratio estimator but scale by 0.8. This gives
  sigma=0.52 on the E-M10, which with iter=5 produces +17% p99 sharpness over
  no-sharpen with minimal halo artifacts and the lowest flat-region HF noise of
  any sharpened variant (4.02, nearly equal to no-sharpen at 3.94).

**Defaults changed:** `iterations` 15 → 5, auto-sigma scaled by 0.8.

## 2026-02-13 — BM3D denoise: visual evaluation on real images

### Test setup

Compared `--denoise` output against the previous batch (_6 images) for neutral,
red, and blue filters.  All images from the same Olympus E-M10 ORF, processed
with `--noise-profile --denoise` using auto sigma estimation.

### Results (corrected — initial comparison had orientation mismatch)

All three filters show the same excellent pattern:

**Neutral filter** — CB artifacts reduced 27% (0.024→0.017), p99 sharpness
preserved (108.07→108.00, -0.06%), flat-region HF reduced 10%.

**Red filter** — CB reduced 27% (0.024→0.018), flat-region noise eliminated
(0.329→0.000), p99 sharpness preserved (107.69→107.54, -0.14%).

**Blue filter** — CB reduced 24% (0.026→0.020), p99 sharpness preserved
(106.25→106.22, -0.03%), flat-region HF reduced 9%.

Edge-region HF is slightly *increased* across all filters (~+1%), consistent
with BM3D removing noise from edges and making true gradients stand out.

### vs AMaZE (darktable demosaicker)

All three denoised outputs are ~22% sharper (p99) than AMaZE, with 1.8× more
edge detail (HF RMS) and ~2× more MF+HF energy, while flat-region noise is
at zero.  The fusion pipeline + BM3D retains substantially more real detail.

### Note on earlier "blue over-denoising" finding

The initial comparison incorrectly showed blue p99 sharpness dropping 35%.
This was caused by an image orientation mismatch: denoised images were output
as 4640×3472 (landscape) while the _6 reference images were 3472×4640
(portrait).  After rotating all images to the same orientation, blue behaves
identically to neutral and red — no over-denoising.

## 2026-02-13 — BM3D post-fusion denoising

### Implementation

Vendored and adapted ZoengMingWong/BM3D_cpp (MIT license) as a post-fusion
denoiser.  Two-stage BM3D: Stage 1 (hard thresholding, DCT-II), Stage 2
(Wiener filtering, Bior1.5).  All float32, no OpenMP (single-threaded).

Key adaptations from the uint8 reference:
- All types float32 (no integer/uint8 paths)
- Thread-safe: removed `static float buf[4]` in Bior1.5 transforms
- Added DCT-II 8x8 (orthonormal, separable) for Stage 1 per IPOL reference
- Early-exit in patch distance computation (skip remaining rows when
  accumulated distance exceeds threshold — major speedup)
- Distance threshold scaled by sigma²: `max_dist = 4 * sigma² * N_patch`

### Sigma estimation (priority order)
1. Explicit `--denoise-sigma` value
2. From noise profile: per-channel Poisson-Gaussian model at median signal
   level, averaged with Bayer weights
3. Donoho MAD: `sigma = MAD(finest_wavelet_detail) / 0.6745`

### Performance
- 4640×3472 image: ~60 seconds (single-threaded, -O2, step=3)
- 64×64 synthetic: <1 second
- Memory: ~5× image size (padded buffers + numerator/denominator × 2 stages)

### Quality (synthetic test, 64×64 gradient + sigma=0.05)
- PSNR improvement: +12.8 dB (input 25.9 → denoised 38.8)
- MAD estimator: variance reduced by 96%

### CLI
- `--denoise [strength]` — enable BM3D (optional strength 0-2, default 1.0)
- `--denoise-sigma <value>` — explicit sigma (implies --denoise)

### Files
- `src/bm3d/bm3d_transform.h/.cpp` — Bior1.5 + DCT-II 8×8 transforms
- `src/bm3d/bm3d_patch.h/.cpp` — Patch2D struct
- `src/bm3d/bm3d_group.h/.cpp` — Group3D, Hadamard, thresholding, Wiener
- `src/bm3d/bm3d_stage1.h/.cpp` — Stage 1 engine (hard thresholding)
- `src/bm3d/bm3d_stage2.h/.cpp` — Stage 2 engine (Wiener filtering)
- `include/raw_mono/denoise.h` — Public API
- `src/denoise.cpp` — Sigma estimation + orchestration
- `test/test_denoise.cpp` — 10 tests (transforms, API, quality, integration)

## 2026-02-12 — Deferred gain map for JPEG: apply after tone curve

### Problem

Filtered JPEG images (red, blue) were noticeably noisier than neutral.  Root
cause: the gain map darkens regions where the attenuated colour dominates
(e.g. blue sky under red filter → gain ≈ 0.3).  When applied in linear domain
*before* the tone curve, these dark values get lifted by the filmic curve,
amplifying the noise floor.

### Solution

For JPEG output, defer the gain map to display-referred domain — apply it
*after* the tone curve instead of in linear domain.  The tone curve now
operates on well-exposed neutral data for all pixels, avoiding noise
amplification.  DNG output retains linear-domain application (unchanged).

**JPEG pipeline order:** tone curve → gain map → clarity → sRGB gamma → JPEG

- `amaze_hybrid_wavelet.h/.cpp`, `amaze_hybrid.h/.cpp`: Added optional
  `std::vector<float>* gain_map_out` parameter.  When non-null, the gain map
  is returned instead of applied.  When null, linear-domain application (DNG).
- `main.cpp`: For hybrid + JPEG, passes `&gain_map` to fusion, applies after
  tone curve but before clarity.  Gain map goes before clarity so local
  contrast enhancement sees the filtered tonal distribution.

## 2026-02-12 — Post-fusion colour gain map for hybrid modes

### Problem solved

Non-neutral colour filters (`--filter red`, `--filter blue`, etc.) caused
staircase artifacts on diagonal edges when used with hybrid fusion modes
(`amaze-hybrid`, `amaze-hybrid-wavelet`).  The root cause: `apply_colour_filter()`
creates a 2x2 spatially-repeating modulation pattern in the Bayer domain that
aliases into wavelet scales 2+ as a staircase.  Three previous approaches
(documented below) were tried and reverted.

### Solution: decouple colour filter from spatial fusion

A physical glass colour filter is spectrally selective, not spatially selective.
The correct approach is to apply the colour filter as a smooth, spatially-varying
brightness adjustment derived from the AMaZE RGB data, after fusion.

**Algorithm:**
1. Skip `apply_colour_filter()` for hybrid modes — buf stays neutral (WB-only)
2. Factor `amaze_desaturate()` into `amaze_demosaic()` (returns RGB) +
   `amaze_desaturate_rgb()` (RGB -> mono) to expose the RGB intermediate
3. Compute gain map from AMaZE RGB: `gain = L_filtered / (L_neutral + eps)`
   where L_filtered uses normalised filter weights and L_neutral = (R+G+B)/3
4. Run hybrid fusion with neutral data on both paths (no staircase)
5. Apply gain map post-fusion: `result[i] *= gain[i]`, clamp to [0, white_level]

**Key properties:**
- No Bayer-domain spatial modulation -> no staircase
- Both paths neutral -> no tonal mismatch
- Gain map is smooth (derived from AMaZE's properly-demosaiced RGB)
- For neutral filter {1,1,1}: gain = 1.0 everywhere (byte-identical to no-gain-map)
- white_level NOT inflated by filter weights (gain map is multiplicative, not additive)

### Changes

- `amaze_desat.h/.cpp`: Added `AmazeRgbImage`, `amaze_demosaic()`,
  `amaze_desaturate_rgb()`, `compute_colour_gain_map()`.  `amaze_desaturate()`
  reimplemented as wrapper.
- `amaze_hybrid_wavelet.h/.cpp`: Added `channel_weights` to params.  When
  non-null: demosaic to RGB, compute gain map, desaturate with Rec.709, run
  fusion, apply gain map post-fusion.
- `amaze_hybrid.h/.cpp`: Same gain map logic.
- `main.cpp`: Skip `apply_colour_filter()` for hybrid modes, pass filter_weights
  as channel_weights, noise_aware uses WB-only gains (no filter), auto_baseline
  skips filter weights.
- 7 integration tests: factored API identity, weight normalisation, gain map
  unity (neutral), gain map range (red), neutral identity regression, red filter
  validity, neutral-space diff smaller than filtered-space diff.

### Test results (Olympus E-M10, ISO 200)

- Gain map for red filter: mean=1.075, min=0.254, max=2.010
- Neutral identity: max_err=0.000000 (byte-identical)
- Neutral-space diff mean=0.042, filtered-space diff mean=0.066 (35% smaller)

## 2026-02-12 — Colour filter + hybrid fusion: three failed approaches (REVERTED)

**Goal**: Fix two issues when non-neutral colour filters (`--filter red`,
`--filter blue`) are used with hybrid fusion modes:
1. **JPEG darkness**: `apply_colour_filter()` inflates `buf.white_level` by
   max filter weight. JPEG tone curve normalises by `white_level`, crushing
   output into shadows.
2. **Over-sharpness / staircase artifacts on edges**: Visible as stepped
   diagonal edges, absent with neutral filter.

### Approach 1: Neutral-space diff + filtered AMaZE base (Rec.709)

Factored `amaze_desaturate()` into `amaze_demosaic()` +
`amaze_desaturate_rgb()`. Demosaic once, desaturate twice: Rec.709 for the diff
reference, filtered weights for the reconstruction base. Skipped
`apply_colour_filter()` for hybrid modes so buf stays neutral.

**Result**: Fixed brightness. Made over-sharpening **worse**.

**Root cause**: Computing diff in Rec.709 tonal space and reconstructing onto a
differently-weighted filtered base caused the tonal residual
`(amaze_filtered - amaze_neutral)` to leak through as false detail at colour
boundaries. The diff captured tonal differences between the two AMaZE
desaturations, not just structural differences between direct readout and
demosaic.

### Approach 2: Single AMaZE with matching filter weights (colour filter applied to buf)

Reverted to single `amaze_desaturate()` with filter weights matching the
Bayer-domain `apply_colour_filter()`. Both paths (direct readout + AMaZE) see
the same tonal weighting. Kept the JPEG brightness fix and factored API.

**Result**: Significantly better overall. But introduced a visible "staircase"
pattern on diagonal edges (e.g. text, license plates) with non-neutral filters.
Neutral filter had clean edges.

**Root cause**: `apply_colour_filter()` multiplies each CFA pixel by its
channel weight (e.g. R\*2.0, G\*0.7, B\*0.25 for red filter), creating a 2x2
spatially-repeating modulation pattern in the Bayer domain. This modulation is
at the Nyquist frequency of the sensor grid. When the (direct - AMaZE) diff is
decomposed into wavelet scales, this sub-Nyquist modulation aliases into
scales 2+ as a staircase pattern on diagonal edges. The scale-1 notch filter
handles the Nyquist component but cannot clean scales 2+.

### Approach 3: Neutral buf + equal-weight AMaZE diff + filtered AMaZE base

Skipped `apply_colour_filter()` again. Used equal weights {1,1,1} for the
AMaZE neutral reference (matching the direct path's equal-channel treatment
after WB normalisation). Filtered AMaZE used for reconstruction base only.

**Result**: Images significantly **noisier**. Staircase pattern **still
present**.

**Root cause**: Without Bayer-domain filter, direct readout is purely
WB-normalised — the diff against equal-weight AMaZE is larger (captures more
noise). The staircase persists because the fundamental issue is not about
filter weights but about inherent differences between Bayer sampling (direct)
and demosaic interpolation (AMaZE) at edges. The colour filter merely amplifies
this difference; removing it doesn't eliminate it.

### Key findings

1. The **JPEG brightness fix** (`mono.white_level /= 2^auto_baseline` before
   tone curve) works correctly and is orthogonal to the fusion issue. It was
   reverted along with everything else but should be re-applied independently.

2. The **staircase artifact** is fundamentally about Bayer-domain colour filter
   modulation aliasing into wavelet detail scales. It cannot be solved by
   changing tonal spaces alone — the spatial modulation pattern needs to be
   addressed in the fusion algorithm itself (e.g. per-scale notch filtering
   at scales 2+, or not applying the colour filter in Bayer domain at all for
   hybrid modes while finding a different way to achieve the tonal character).

3. Computing the diff in a **mismatched tonal space** (neutral diff + filtered
   base) creates worse artifacts than matched-space approaches.

4. The **factored AMaZE API** (`amaze_demosaic()` + `amaze_desaturate_rgb()`)
   is a sound refactoring that enables demosaic-once-desaturate-twice, but
   doesn't help when the underlying fusion creates artifacts.

**Decision**: Reverted all changes. The colour filter + hybrid fusion
interaction needs a fundamentally different approach — likely per-scale
notch filtering at all wavelet scales (not just scale 1), or moving the
colour filter application entirely to the AMaZE domain.

## 2026-02-12 — AMaZE hybrid wavelet fusion

### What was built

- `include/raw_mono/amaze_hybrid_wavelet.h` + `src/amaze_hybrid_wavelet.cpp` —
  spatially-selective wavelet-domain variant of amaze-hybrid.
- Decomposes (direct − AMaZE) difference into à trous wavelet scales, then
  treats scale 1 differently based on local colour content:
  - Neutral areas (alpha≈0): scale 1 passes through raw — no CB here anyway.
  - Coloured areas (alpha≈1): scale 1 is notch-filtered — CB removed.
  - Scales 2+: always pass through — genuine detail at lower frequencies.
- CLI: `--fusion amaze-hybrid-wavelet`, `--hybrid-strength` (0–2, default 1.0),
  `--hybrid-s1` (0–1, default 0.0). Shares `--fusion-lo`, `--fusion-hi`,
  `--noise-profile`.
- Follows `residual_fusion.cpp` structure: same wavelet loop, alpha map, notch
  filter. Key difference: base is AMaZE (not adaptive).

### Parameter sweep results (Olympus E-M10, ISO 200)

Initial default s1=1.0 had poor CB suppression — the alpha map was too lenient,
letting unfiltered scale-1 CB through in mildly coloured areas.

**s1 sweep** (curtain crop 2300,1400,500,500 — coloured area):

| s1 | cb/hf | p99 sharp | hf_rms_edges |
|----|-------|-----------|--------------|
| hybrid (ref) | 0.0002 | 61.00 | 8.78 |
| 0.0 | 0.0010 | 67.90 | 9.66 |
| 0.3 | 0.0035 | 63.25 | 8.83 |
| 0.5 | 0.0050 | 60.21 | 8.36 |
| 1.0 | 0.0401 | 53.60 | 7.67 |

**Full-frame** (s1=0.0 vs hybrid):

| Config | cb/hf | p99 sharp | hf_rms_edges |
|--------|-------|-----------|--------------|
| hybrid | 0.0042 | 92.76 | 12.31 |
| s1=0.0 | 0.0039 | 108.07 | 14.49 |

**Threshold sweep** had minimal effect — s1 is the dominant parameter.
Tight thresholds (lo=0.005/hi=0.03) with s1=0 are pixel-identical to default
thresholds because the alpha block is skipped when s1=0.

### Default changed to s1=0.0

Rationale: scale 1 of (direct − AMaZE) is dominated by CB artifacts. AMaZE
already captures genuine Nyquist-frequency detail well. The real detail
advantage of our direct readout lives in scales 2+ (mid-frequency textures
that AMaZE's interpolation smooths). Dropping scale 1 eliminates CB while
preserving this advantage, yielding +16.5% p99 sharpness and +17.7% edge
detail over the global notch hybrid, with comparable CB (0.0039 vs 0.0042
full-frame).

### 5-way fusion comparison (Olympus E-M10, ISO 200)

amaze-hybrid-wavelet (s1=0.0) is now the default fusion mode.

**Full-frame (4640×3472):**

| Mode | cb/hf | p99 sharp | mean sharp | hf_rms_edges | hf_rms_flat | MF% | HF% | nyquist% |
|------|-------|-----------|------------|--------------|-------------|-----|-----|----------|
| adaptive | 0.0077 | 73.01 | 10.13 | 10.64 | 4.10 | 1.99 | 0.63 | 0.000113 |
| residual | 0.0075 | 73.43 | 10.28 | 10.55 | 4.11 | 2.06 | 0.62 | 0.000118 |
| amaze | 0.0023 | 88.26 | 13.08 | 8.25 | 2.94 | 2.91 | 0.13 | 0.000005 |
| amaze-hybrid | 0.0042 | 92.76 | 12.91 | 12.07 | 3.93 | 3.63 | 0.39 | 0.000038 |
| **amaze-hybrid-wavelet** | **0.0039** | **108.07** | **14.60** | **14.31** | 4.43 | **5.07** | **0.48** | 0.000048 |

**Curtain crop (2300,1400,500,500 — coloured curtain, worst-case CB area):**

| Mode | cb/hf | p99 sharp | mean sharp | hf_rms_edges | hf_rms_flat | MF% | HF% | nyquist% |
|------|-------|-----------|------------|--------------|-------------|-----|-----|----------|
| adaptive | 0.0429 | 48.51 | 9.45 | 6.25 | 4.02 | 1.49 | 0.75 | 0.000790 |
| residual | 0.0437 | 49.01 | 9.54 | 6.24 | 4.02 | 1.53 | 0.75 | 0.000801 |
| amaze | 0.0008 | 56.08 | 11.84 | 5.55 | 3.46 | 1.58 | 0.33 | 0.000005 |
| amaze-hybrid | **0.0002** | 61.00 | 12.38 | 8.50 | 5.78 | 2.48 | 1.40 | 0.000034 |
| **amaze-hybrid-wavelet** | 0.0010 | **67.90** | **13.54** | **9.44** | 6.05 | **3.21** | **1.48** | 0.000031 |

**Key observations:**

1. **amaze-hybrid-wavelet wins on sharpness across the board.** p99 sharpness
   108.07 full-frame (+16.5% over amaze-hybrid, +22.4% over amaze, +48.0%
   over adaptive). Edge detail (hf_rms_edges) is highest at 14.31 full-frame.

2. **CB is well-controlled.** Full-frame cb/hf 0.0039 — slightly better than
   amaze-hybrid (0.0042), 1.9× better than adaptive (0.0077). In the coloured
   curtain crop, cb/hf 0.0010 is 5× worse than amaze-hybrid (0.0002) but still
   43× better than adaptive (0.0429).

3. **MF content is highest.** MF% 5.07 full-frame, 3.21 curtain — this is
   the mid-frequency texture detail from scales 2+ that AMaZE smooths away.
   This is the core information advantage: detail that conventional demosaic
   discards.

4. **adaptive and residual are nearly identical.** residual's scale1_strength=0
   default means it's just adaptive + lossless scales 2+ injection from the
   (direct − adaptive) residual. The marginal improvement is tiny because
   adaptive's own blending already captures most of what scales 2+ offer.

5. **amaze has lowest CB (0.0023) but also lowest edge detail.** AMaZE is a
   clean demosaicker but its interpolation smooths genuine texture. All our
   hybrid modes beat it on sharpness by adding direct-readout detail back.

6. **amaze-hybrid-wavelet is the best default** — it dominates on sharpness
   and mid-frequency detail while keeping CB comparable to amaze-hybrid.
   The tradeoff: slightly higher CB than amaze-hybrid in strongly coloured
   areas (0.0010 vs 0.0002 curtain crop), but this is barely visible and
   the sharpness gain is substantial.

## 2026-02-12 — AMaZE hybrid fusion

### What was built

- `include/raw_mono/amaze_hybrid.h` + `src/amaze_hybrid.cpp` — new fusion mode
  that uses AMaZE demosaic+desaturation as a clean CB-free reference, then adds
  back genuine detail from our direct Bayer readout via notch-filtered residual.
- Added `preserve_orientation` parameter to `amaze_desaturate()` — sets
  `user_flip=0` to prevent EXIF rotation, so AMaZE output matches raw sensor
  dimensions for pixel-aligned fusion.
- CLI: `--fusion amaze-hybrid`.

### Algorithm

1. `direct = bayer_to_mono(buf, strength=0)` — raw direct readout (stages 3–6 applied)
2. `amaze = amaze_desaturate(raw_path, preserve_orientation=true)` — AMaZE, no rotation
3. Normalise both to [0,1], compute `diff = direct_norm - amaze_norm`
4. Notch-filter diff with separable [1/4, 1/2, 1/4] — H(0)=1, H(π)=0
5. `result = (amaze_norm + smoothed_diff) * direct.white_level`, clamped

The notch filter passes genuine detail (smooth spatial variation) but zeros the
alternating-pixel CB component that sits exactly at Nyquist. This is the same
`notch_filter_3tap` used by residual fusion, from `wavelet_utils.h`.

### Quantitative results (Olympus E-M10, ISO 200)

**Important:** `--fusion amaze` applies EXIF rotation by default (via LibRaw's
`dcraw_process()`), producing different dimensions than our pipeline.  For fair
3-way comparison, the AMaZE JPEG must be rotated back to raw sensor orientation
(90° CW for this E-M10 portrait shot) before running `compare_images.py`.

**Full frame (4640×3472):**

| Metric | Adaptive | AMaZE | Hybrid |
|--------|----------|-------|--------|
| cb/hf | 0.0077 | **0.0023** | 0.0042 |
| p99 sharpness | 73.01 | 88.26 | **92.76** |
| hf_rms_edges | 10.64 | 8.25 | **12.07** |
| hf_rms_flat | 4.10 | 2.94 | 3.93 |
| MF% | 1.99 | 2.91 | **3.63** |
| HF% | 0.63 | **0.13** | 0.39 |
| nyquist% | 0.000113 | **0.000005** | 0.000038 |

**Curtain crop (2300,1400, 500×500) — high-frequency striped pattern:**

| Metric | Adaptive | AMaZE | Hybrid |
|--------|----------|-------|--------|
| cb/hf | 0.0429 | 0.0008 | **0.0002** |
| p99 sharpness | 48.51 | 56.08 | **61.00** |
| HF% | 0.75 | 0.33 | **1.40** |
| hf_rms_edges | 6.25 | 5.55 | **8.50** |
| hf_rms_flat | 4.02 | **3.46** | 5.78 |

### Analysis

**Overall ranking:**
- **AMaZE** is cleanest: lowest CB everywhere, lowest noise, but least sharp
  at edges (hf_rms_edges 8.25 vs hybrid's 12.07).
- **Hybrid** is sharpest: p99 +5% over AMaZE, +27% over adaptive.  Most edge
  detail.  CB about 1.8× AMaZE full-frame but still very low (0.0042).
- **Adaptive** is now worst on both axes: more CB than hybrid AND less sharp.

**Curtain area finding:** Initially suspected CB artifacts on striped curtains
in the hybrid output.  Crop analysis showed the hybrid actually has the *lowest*
CB in that region (cb/hf 0.0002 vs AMaZE 0.0008).  The visible texture is
genuine high-frequency detail from the curtain pattern (HF% 1.40 vs AMaZE 0.33)
— the direct readout captures real curtain stripe detail that AMaZE's demosaic
smoothed away.  The extra `hf_rms_flat` (5.78 vs 3.46) confirms the hybrid
injects more HF everywhere, not just at edges.

**Conclusion:** The hybrid successfully separates CB from genuine detail via the
notch filter.  It produces the sharpest output with low CB.  AMaZE remains
cleaner but sacrifices real detail.  A future `--hybrid-strength` parameter
(scaling the injected residual) would allow smooth interpolation between the
two extremes.

### Design note: why stages 3–6 still run

The hybrid needs `buf` (ProcessingBuffer after black sub, WB, filter) to
compute the direct readout.  The AMaZE path uses its own LibRaw instance with
camera WB.  Both are normalised to [0,1] before differencing, so different
white_level scales are handled correctly.

### Design note: AMaZE orientation

`--fusion amaze` (standalone comparison mode) lets LibRaw apply EXIF rotation.
`--fusion amaze-hybrid` calls `amaze_desaturate(path, preserve_orientation=true)`
which sets `user_flip=0`, so the AMaZE output matches raw sensor dimensions for
pixel-aligned differencing.  This means the hybrid pipeline always produces
output in raw sensor orientation, consistent with all other fusion modes.

## 2026-02-12 — Future idea: learned Bayer-to-mono model (separate project)

A neural network trained to produce optimal monochrome directly from Bayer data
could bypass the CB artifact problem entirely. It would learn the optimal spatial
weighting per pixel rather than relying on hand-crafted notch/wavelet filters.
Interesting but misaligned with this project's goals (lightweight, transparent
signal processing, no heavy dependencies). Training data is also hard — ground
truth would require monochrome sensors or synthetic data. Worth exploring as a
standalone research project. Could use our pipeline + AMaZE hybrid as training
signal (the hybrid output as "ground truth" for a fast single-pass model).

## 2026-02-12 — AMaZE + desaturation comparison mode

Added `--fusion amaze` as a conventional baseline for comparison. Uses a fresh
LibRaw instance with `user_qual = 10` (AMaZE), camera WB, linear output, 16-bit.
Desaturates with Rec.709 weights (0.2126R + 0.7152G + 0.0722B). Completely
separate code path — skips our stages 3–7.

Note: LibRaw's `dcraw_process()` applies EXIF rotation, so the AMaZE output may
have swapped dimensions compared to our pipeline (which preserves raw sensor
orientation). This is expected — the comparison is about pixel-level quality,
not geometric transformation.

Files: `src/amaze_desat.cpp`, `include/raw_mono/amaze_desat.h`.

### Quantitative comparison: AMaZE vs adaptive/residual fusion

Ran `compare_images.py` on histogram-matched JPEG outputs (olympus_em10.ORF test
sample) across adaptive, residual, and AMaZE fusion modes.

**Initial results were misleading.** Raw metrics showed our pipeline with 5× more
HF spectral energy and 60% more edge detail than AMaZE. However, closer
investigation of the regions driving those numbers revealed the "extra detail"
was overwhelmingly **checkerboard artifact, not genuine texture**.

**Controlled comparison (genuine-texture regions only):** Filtered for 256×256
patches where both images have high gradient AND low checkerboard fraction
(<5%). Results across 190 such patches:

- Mean gradient ratio (residual / AMaZE): **1.087** — only 8.7% advantage.
- Individual patch ratios ranged from 0.99 to 1.03.
- Visually indistinguishable in textured regions.

**Why "2/3 interpolated" overstates the loss for monochrome:**

1. Rec.709 luminance is 71.5% green. Green is sampled at 50% (2 of 4 RGGB
   pixels), so effective luminance sampling is much better than "1/3 real."
2. Natural images are highly spatially correlated. AMaZE's edge-directed
   interpolation reconstructs missing samples near-perfectly for everything
   below Nyquist frequency.
3. Our extra Bayer samples carry spectral noise — an R pixel viewing a blue
   subject gives a different value than an adjacent G pixel viewing the same
   subject. This mismatch IS the checkerboard artifact. More samples but
   noisier in the information-theoretic sense.
4. Our genuine advantage exists only at the Nyquist limit — a thin sliver of
   spatial frequency right where the checkerboard artifact also lives.

**Conclusion:** The direct Bayer-to-mono approach has a small (~9%) genuine
detail advantage in textured regions, but pays for it with visible checkerboard
artifacts on smooth coloured surfaces. AMaZE + desaturation is a surprisingly
strong baseline. The path forward for this project is better artifact
suppression (making the CB cost negligible) rather than expecting a large
inherent detail advantage from direct readout.

## 2026-02-11 — Direct-source wavelet notch fusion

### What was built

- Single-pass fusion: decompose direct readout into wavelet scales,
  notch-filter only scale 1 in coloured areas, reassemble.
- No adaptive fusion needed — operates directly on the raw sensor values
  where the CFA grid has a clean alternating pattern.
- Extracted `notch_filter_3tap` from static in `residual_fusion.cpp` to
  shared `wavelet_utils.h/.cpp` (used by both residual and direct-notch).
- CLI: `--fusion direct-notch`. Reuses `--fusion-lo`, `--fusion-hi`,
  `--noise-profile` for the alpha map.
- 8 unit tests + 3 integration tests in `test/test_direct_notch_fusion.cpp`.

### Observation: gradient loss from notch filter roll-off

The notch filter `[1/4, 1/2, 1/4]` has transfer function `0.5 + 0.5·cos(ω)`,
which rolls off gradually from DC to Nyquist. Applied to scale 1 in coloured
areas, it attenuates not just the grid carriers but also nearby real detail.

Measured on olympus_em10 test image:
- gradient ratio notch/adaptive = 0.63 (37% reduction)
- gradient ratio notch/direct = 0.41

This is the "potential limitation" described in the task spec. The approach
works as designed but trades significant fine-detail sharpness for grid
removal. Evaluate with `compare_images.py` to assess cb/hf vs sharpness
tradeoff for specific images.


## 2026-02-11 — Wavelet-scale-selective residual fusion

### What was built

- Two-pass Bayer-to-mono fusion: Pass 1 = adaptive (clean base), Pass 2 =
  wavelet decomposition of (direct - adaptive) residual with selective injection.
- Scales 2+ injected losslessly (no grid artifact at those frequencies).
- Scale 1 treated with separable 3-tap notch filter [1/4, 1/2, 1/4] (zero at
  Nyquist) then alpha-modulated: raw in neutral areas, notched in coloured.
- Extracted shared wavelet utilities from `freq_fusion.cpp` into
  `src/wavelet_utils.h/.cpp` (mirror, smoothstep, atrous_blur, compute_alpha_map)
  under `raw_mono::detail` namespace.
- CLI: `--fusion residual`, `--residual-strength`, `--residual-scales`.
- 10 unit tests + 3 integration tests in `test/test_residual_fusion.cpp`.

### Scale 1 tuning

Tested six configurations to find the optimal scale 1 treatment:

| Config | cb/hf | p99 | MF% |
|--------|-------|-----|-----|
| adaptive rs=0.01 (baseline) | 0.0077 | 73.01 | 1.99 |
| residual s1=0.0 (drop) | **0.0075** | 73.43 | 2.06 |
| residual s1=0.25, 3-tap | 0.0083 | 73.60 | 2.08 |
| residual s1=0.5, 3-tap | 0.0091 | 73.82 | 2.10 |
| residual s1=1.0, 3-tap | 0.0108 | 74.25 | 2.13 |
| residual s1=0.5, 5-tap | 0.0093 | 74.00 | 2.11 |
| residual s1=1.0, 5-tap | 0.0110 | 74.63 | 2.16 |

Key findings:
- **Dropping scale 1 (s1=0.0) is optimal**: cb/hf 0.0075 (beats adaptive!),
  +0.4 p99, +0.07 MF%.  The detail lives in scales 2+.
- 5-tap notch performed worse than 3-tap on cb/hf and introduced flat-region
  noise (0.185 std at s1=1.0 vs 0.000 for 3-tap).  Negative lobes hurt.
- Scale 1 grid artifact is inseparable even with notch filtering — the notch
  only zeros exact Nyquist; near-Nyquist grid energy leaks through.

Default set to `scale1_strength=0.0`.  Parameter `--residual-s1` exposed for
experimentation.  5-tap notch removed from codebase (no benefit).

### Key design decisions

- Used Option A from task spec: shared internal header (`src/wavelet_utils.h`)
  rather than polluting the public API or duplicating code.
- Left `smoothstep` in `bayer_to_mono.cpp` as a local static to avoid adding a
  dependency on wavelet_utils for that file.
- Memory-efficient: scales 2+ accumulated in-place during wavelet loop, only
  scale 1 stored separately for notch treatment.
- `num_scales` auto-clamped for small images (same logic as freq_fusion).

## 2026-02-11 — Adaptive fusion tuning: Sub-Task D (bilateral range weighting)

### What was built

- Added `range_sigma` field to `AdaptiveFusionParams` (default 0.01).
- Modified `bayer_to_mono_adaptive()` inner loop: cross-channel directional
  estimates (`cross_H`, `cross_V`) now use Cauchy range weights
  `w = 1 / (1 + d²/σ²)` where `d = neighbor - center` and
  `σ = range_sigma * white_level`.  Neighbors similar to the center pixel
  contribute more; cross-edge outliers contribute less.
- `range_sigma=0` bypasses range weighting entirely (branch is loop-invariant).
- Pre-computed `inv_sigma_r2 = 1/σ²` once before the row loop.
- Added `--range-sigma <f>` CLI option (0.0–1.0).
- Added verbose output: `rs=%.3f` in adaptive fusion log line.
- 5 new unit tests in `test/test_pipeline.cpp`.

### Design rationale

Sub-Tasks A and B failed because they modulated blend *strength* — which
can't separate grid from detail (both live in the same pixel differences).
Sub-Task D instead improves the *quality* of the cross-channel estimate.
The Cauchy kernel is heavy-tailed: grid artifacts (1–3% residual relative
to white_level) pass through the range filter freely (`d/σ ≈ 0.03/0.03 = 1`,
weight ≈ 0.5), while real edges (20%+ contrast, `d/σ ≈ 0.20/0.03 ≈ 6.7`,
weight ≈ 0.02) are rejected.  This preserves grid suppression while
reducing edge blur.

### Why Cauchy and not Gaussian?

Cauchy denominator `1 + d²/σ²` is always > 0, so no epsilon needed and no
risk of division by zero.  Heavier tails than Gaussian mean the transition
from "accept" to "reject" is more gradual, which is appropriate here: we
want soft rejection, not a hard cutoff that could create ringing artifacts.

### Test geometry note

The edge-preservation test uses a **corner** geometry (top-left quadrant
bright, rest dark) rather than a straight vertical edge.  At a straight
axis-aligned edge, the edge-direction mechanism already handles things well
(gH >> gV or vice versa sends all weight to the safe direction).  The range
weighting only makes a measurable difference when both H and V gradients are
similar — i.e., at corners, diagonal edges, and fine texture.

## 2026-02-10 — Adaptive fusion tuning: Sub-Tasks A + B (discarded)

Implemented and tested, then reverted — neither approach improved real output.

- **Sub-Task A: Hamilton-Adams Laplacian correction** — same-channel second
  derivative added to cross-channel directional estimates. Result: *reduces*
  sharpness (p99 69.9→64.6 at alpha=0.25) and MF% (1.89→1.51). Root cause:
  the Laplacian pushes cross_avg closer to val_c, which weakens the overall
  blend magnitude. The correction reduces the *contrast* between direct and
  cross-channel paths, so both grid suppression and tonal contrast decrease.

- **Sub-Task B: Gradient-modulated blend strength** — reduces blend at strong
  edges via `blend *= 1/(1 + grad_mag * grad_scale)`. Result: increases p99
  sharpness (69.9→75.0) but reintroduces grid at edges (cb/hf 0.011→0.031,
  cb_at_edges goes from +0.001 to -1.86). Root cause: at edge locations, the
  Bayer grid artifact and real edge detail occupy the same spatial position and
  similar frequencies. Reducing blend at edges lets both through — there's no
  way to separate them at the blend site.

**Key insight:** the grid/detail trade-off in adaptive fusion cannot be broken
by modulating the blend strength (either globally or locally). The blend
operates on the raw cross-channel difference, which contains both grid artifact
and real spatial detail inseparably. Approaches that work at a different stage
(frequency domain, post-fusion sharpening) are more promising.

## 2026-02-10 — Stage 7 Level 3: Frequency-domain fusion

### What was built

- `include/raw_mono/freq_fusion.h` — `FreqFusionParams` struct and
  `bayer_to_mono_frequency()` declaration.
- `src/freq_fusion.cpp` — full implementation:
  - **Step 1:** Per-pixel colour-strength alpha map using 2×2 Bayer cell
    metric (same as Level 2), with noise-aware thresholds when available.
  - **Step 2:** À trous stationary wavelet decomposition using separable
    B3-spline kernel `[1/16, 1/4, 3/8, 1/4, 1/16]` with mirror boundary.
  - **Step 3:** Spatially-adaptive channel-weighted reconstruction. Per-scale
    R/B weight schedule interpolated from `rb_base` (finest) to 1.0 (coarsest),
    modulated by local alpha: `w = 1.0 - alpha * (1.0 - rb_schedule[j])`.
    Noise-aware mode derives per-channel weights from inverse noise variance.
  - Memory: 4 × W×H float buffers (smooth, blurred, tmp, alpha_map) + output.
- `test/test_freq_fusion.cpp` — 11 unit tests + 2 integration tests.
- CLI: `--fusion frequency`, `--freq-scales <N>`, `--freq-detail <f>`.
  Shares `--fusion-lo`, `--fusion-hi`, `--noise-profile` with adaptive mode.

### Design notes

1. **Spatially-adaptive channel weighting** is the key design decision. A purely
   frequency-domain approach would attenuate R/B detail everywhere, losing
   information in neutral areas (the majority of typical photographs). The hybrid
   uses Level 2's colour-strength metric to apply attenuation only where needed.

2. **Auto-clamping of num_scales.** The dilated kernel at scale N reaches
   `2 * 2^(N-1)` pixels. For small images, num_scales is automatically reduced
   so the kernel stays within half the image dimension.

3. **Cross-channel mixing in the lowpass is intentional.** After Stage 5
   normalisation, channels are similar for neutral subjects. The B3-spline
   kernel on the interleaved mosaic approximates the luminance baseband.
   In coloured regions, the contaminated detail coefficients are attenuated
   by the spatially-adaptive weighting.

## 2026-02-10 — Luminance weights: cam_xyz is the wrong tool

Attempted to derive per-channel luminance weights from LibRaw's `cam_xyz`
matrix. Key findings:

1. **cam_xyz is XYZ→Camera** (not Camera→XYZ). The 4×3 dimensions confirm it:
   maps 3-vector (XYZ) to 4-vector (camera RGBG2). Same as DNG ColorMatrix.
2. **Y-column has negative entries for all tested cameras** (Olympus E-M10:
   R=-0.263). These are spectral cross-talk corrections, not luminance weights.
   Using them directly produces negative pixel gains — corrupts the image.
3. **Per-pixel luminance weights can't come from a 3×3 matrix.** Would need
   spectral sensitivity curves (not published by manufacturers).
4. **1:1:1 weighting (min_gain) already maximises information extraction.**
   Non-equal weighting is a tonal rendering choice, not an information gain.

Redesigned: luminance weighting moved from Stage 5 (normalisation) to Stage 6
(colour filter preset) using sRGB Y coefficients {0.30, 1.00, 0.10, 1.00}.
See `doc/TASK_LUMINANCE_WEIGHTS.md` for full analysis.

## 2026-02-07 — Task 1: Project skeleton and dependency smoke test

### Setup

- Platform: Arch Linux, kernel 6.18.7
- Compiler: GCC 15.2.1, C++17
- CMake: 4.2.3
- Dependencies: libraw 0.22.0, libtiff 4.7.1, exiv2 0.28.7

### Gotchas

1. **libtiff pkg-config name is `libtiff-4`, not `libtiff`.** Running
   `pkg-config --libs libtiff` fails with "package not found". The correct
   module name is `libtiff-4`. This is a long-standing Arch/upstream naming
   convention.

2. **exiv2 version API.** exiv2 0.28.x provides both `Exiv2::version()`
   (returns `const char*`) and `Exiv2::versionString()` (returns
   `std::string`). The simple `Exiv2::version()` suffices for our smoke test.
   The umbrella header is `<exiv2/exiv2.hpp>`.

3. **LibRaw links with OpenMP and lcms2.** pkg-config for libraw pulls in
   `-fopenmp -llcms2` automatically. No extra CMake work needed since we use
   `IMPORTED_TARGET` with pkg-config.

### What was built

- `CMakeLists.txt` — C++17, finds all three deps via pkg-config
- `src/main.cpp` — smoke test: opens a RAW file, prints metadata, prints
  libtiff and exiv2 versions
- Directory structure: `src/`, `include/raw_mono/`, `test/`

## 2026-02-07 — PLAN.md: added experimentation parameters

Extended the CLI spec and algorithm descriptions with configurable parameters
for every pipeline stage, so we can experiment with different settings during
development.

New parameters added:
- **Black level:** `--black-level`, `--black-level-ch` (override camera metadata)
- **WB/normalisation:** `--wb none`, `--wb-multipliers`, `--normalise-method min|green`
- **Anti-grid filter:** `--anti-grid-kernel 3|5`, `--anti-grid-weights <c,s,x>`
- **Output:** `--clip clamp|scale`, `--output-bits 16|8`

Design rationale: the tool should be a playground for comparing algorithms.
Every knob that affects the output image should be exposed on the CLI with
a sane default. Qt GUI can surface these later.

## 2026-02-07 — Stage 1: RAW import module

### What was built

- `include/raw_mono/raw_image.h` — `RawImage` struct: holds active-area Bayer
  pixel data (uint16), CFA pattern, black/white levels, WB multipliers,
  linearisation table, camera info, EXIF parameters.
- `include/raw_mono/raw_import.h` + `src/raw_import.cpp` — `load_raw()` function:
  wraps LibRaw `open_file()` + `unpack()`, crops to active area, extracts all
  metadata, returns populated `RawImage`.
- `test/test_raw_import.cpp` — 4 unit tests (CFA patterns) + 6 integration
  tests (real ORF file). Uses `assert()`, no framework.
- `src/main.cpp` — now uses `load_raw()`, prints full metadata report.

### Gotchas

1. **LibRaw `filters` bitmask encodes G2 as 3, not 1.** The `FC()` formula
   `(filters >> (((row<<1 & 14) | (col&1)) << 1)) & 3` returns 4 distinct
   values: 0=R, 1=G, 2=B, 3=G2. The correct RGGB bitmask is `0xB4B4B4B4`
   (not `0x94949494`, which collapses both greens to 1). Verified against
   real Olympus E-M10 output.

2. **`cam_mul[3]` is 0 for standard 3-colour Bayer cameras.** LibRaw only
   populates `cam_mul[0..2]` when `idata.colors == 3`. Fixed in `load_raw()`
   by copying `cam_mul[1]` to `cam_mul[3]` when the latter is zero.
   Same fix for `pre_mul[3]`.

3. **Active area vs raw sensor array.** `raw_image` contains the full sensor
   including masked border pixels. Active imaging area starts at
   `(top_margin, left_margin)` and has dimensions `(width, height)`. We crop
   during import so downstream code only sees useful pixels, but store the
   margins for correct CFA alignment.

### Olympus E-M10 reference values

```
Black levels: R=254  G=254  B=254  G2=254
White level:  4095
CFA pattern:  [R G / G2 B]  (0xB4B4B4B4)
WB (camera):  R=1.9062  G=1.0000  B=1.8672  G2=1.0000
WB (daylight):R=2.1556  G=0.9347  B=1.4810  G2=0.9347
Linearisation: none (linear sensor)
Pixel range:  253 .. 4094
```

---

### Verified with

```
$ ./build/raw-mono test/samples/olympus_em10.ORF
libtiff:  LIBTIFF, Version 4.7.1 ...
exiv2:    0.28.7
Camera:     Olympus E-M10
Raw size:   4640 x 3472
Image size: 4640 x 3472
ISO:        200
Shutter:    1/160 s
Aperture:   f/8.0
Focal len:  14 mm
All dependencies OK.
```

## 2026-02-07 — Stages 3-4: Black level subtraction + linearisation

### What was built

- `include/raw_mono/pipeline.h` — `ProcessingBuffer` struct (float Bayer mosaic
  with CFA info) + declarations for `linearise()` and `subtract_black()`.
- `src/pipeline.cpp` — implementations of both stages.
- `test/test_pipeline.cpp` — 9 unit tests + 3 integration tests (real ORF file).

### Design decisions

1. **Processing order: linearise BEFORE subtract_black.** The PLAN numbers
   black subtraction as stage 3 and linearisation as stage 4, but the correct
   implementation order is the reverse: linearise raw ADC integers first (the
   LUT is indexed by raw integer values), then subtract black and convert to
   float. The DNG spec (Chapter 5) explicitly defines this order. It's also
   physically correct: the dark current passes through the same ADC as the
   photon signal, so `L[raw - black] ≠ L[raw] - L[black]` for non-linear L.

2. **`linearise()` transforms pixels, black levels, AND white level.** All
   three must pass through the LUT to stay in the same domain. The initial
   implementation only transformed pixels and white level — this was a bug
   that would produce wrong results for cameras with non-linear ADCs
   (subtracting raw-domain black from linearised pixels). Fixed by also
   linearising `black_level[0..3]`. Added a regression test with a non-linear
   LUT (x*2) that verifies the full chain produces correct values.

3. **Effective white level.** `ProcessingBuffer::white_level` is set to
   `raw.white_level - min(black_level[0..3])`. Using the minimum black ensures
   we don't underestimate the dynamic range for any channel.

### Gotcha: LibRaw `color.curve[]` is NOT necessarily an ADC linearisation table

LibRaw documents `color.curve[]` as "Camera tone curve. May be read from file
as is, or calculated, depending on file format." For DNG inputs it's the
LinearizationTable; for proprietary RAW formats it could be anything. LibRaw's
own recommended pipeline doesn't include applying `curve[]` — their
`dcraw_process()` uses it as an output tone curve. In practice, `raw_image`
from `unpack()` is already linearised for virtually all cameras. Our
`linearise()` is almost always a no-op, but we keep it for correctness in
case a non-identity curve is present.

### Olympus E-M10 results

```
Pixel range:  253 .. 4094  (raw)
Pixel range:  0.0 .. 3840.0  (after black sub)
White level:  3841.0  (effective)
```

Uniform black=254 for all channels, no linearisation table (linear sensor).
Min raw pixel 253 correctly clamped to 0.0 after subtraction.

## 2026-02-08 — Bug audit + orientation fix

### Bug audit

Audited the codebase against the DNG specification and LibRaw documentation.
Documented 4 issues in `BUGS.md`:

1. **Orientation encoding mismatch** (fixed) — `sizes.flip` stored directly as
   EXIF orientation, but the two use different encodings (flip 5 = 90° CCW
   maps to EXIF 8, not 5).
2. **cblack pattern-based black levels ignored** — only reads `cblack[0..3]`,
   ignoring the `cblack[4..5+N]` spatial pattern. Non-issue for Bayer-only
   scope (pattern is only used by X-Trans, which we reject at import).
3. **Fractional black level truncation in linearise()** — currently harmless.
4. **No validation of zero WB multipliers** — defensive check missing.

### Fix: orientation encoding

Converted `sizes.flip` → EXIF orientation at import time via explicit mapping:
`0→1, 3→3, 5→8, 6→6`. Updated `orientation_str()` in main.cpp to use EXIF
values. Verified with Olympus E-M10 sample (portrait shot): now correctly
reports orientation 8 (90° CCW) instead of 5.

## 2026-02-08 — Stage 5: Channel normalisation

### What was built

- `normalise_channels()` in `pipeline.h/.cpp` — applies per-channel WB gains
  to a `ProcessingBuffer`, normalising so all channels produce equal values on
  neutral subjects.
- `NormMethod` enum: `min_gain` (default, min multiplier = 1.0) and `green`
  (green channel = 1.0).
- Returns `false` if all WB multipliers are zero/negative (Bug 4 mitigation).
- Updates `white_level` by max gain to track the new dynamic range ceiling.
- 6 unit tests + 2 integration tests (camera WB and daylight WB on real ORF).
- Concept explanation written to `doc/CONCEPTS.md`.

### Design notes

1. **Bug 4 (zero WB) addressed at the normalisation stage.** Rather than fixing
   it at import time, `normalise_channels()` validates its input and returns
   false if unusable. The caller can then decide on fallback behaviour (e.g.
   try `pre_mul`, or skip normalisation).

2. **White level tracking.** After normalisation, different channels have
   different saturation ceilings. We set `white_level = old * max(gain)` to
   represent the worst-case (maximum possible pixel value). This is conservative
   but safe for downstream clipping decisions.

## 2026-02-08 — Stage 6: Virtual colour filter

### What was built

- `include/raw_mono/filters.h` — `ColourFilter` struct and 7 presets: neutral,
  yellow (#8), orange (#21), red (#25), green (#11), blue (#47), IR (approx).
  Includes `find_filter()` lookup by name and `all_filters[]` array for iteration.
- `apply_colour_filter()` in `pipeline.h/.cpp` — applies per-channel weights
  {R, G, B, G2} to every Bayer pixel, updates white level by max weight.
- 7 unit tests + 1 integration test (red filter on real ORF).

### Design notes

1. **G2 weight equals G weight in all presets.** Both green sub-pixels have
   identical spectral response — they differ only in spatial position. Treating
   them differently would introduce a spatial artifact at the Bayer grid frequency.

2. **Presets are `inline constexpr`.** Zero runtime cost, no static initialisation
   order issues, usable in both `constexpr` and runtime contexts.

3. **White level tracking continues.** Same pattern as channel normalisation:
   `white_level *= max(weight)` to track the worst-case ceiling. The
   cumulative effect of normalise + filter is multiplicative.

## 2026-02-08 — Stage 7: Bayer-to-mono conversion

### What was built

- `include/raw_mono/bayer_to_mono.h` — `MonoImage` struct (single-channel
  output: float data + dimensions + white level) and `bayer_to_mono()`
  function declaration.
- `src/bayer_to_mono.cpp` — Level 1 MVP implementation: direct readout
  (strength=0) and CFA-aware anti-grid filter with configurable strength,
  kernel size, and per-category weights.
- 6 unit tests + 1 integration test added to `test/test_pipeline.cpp`.

### Design decisions

1. **Anti-grid filter is a CFA-aware weighted average.** For each pixel,
   neighbours are categorised as same-channel or cross-channel based on
   CFA position. Same-channel neighbours get `same_w`, cross-channel get
   `cross_w`, centre gets `centre_w`. Weights are normalised by actual
   sum (handles borders naturally).

2. **No same-channel neighbours in 3×3.** In a standard Bayer pattern,
   same-channel pixels are at minimum distance 2 in each direction. A 3×3
   kernel (radius 1) has no same-channel neighbours — all 8 neighbours are
   cross-channel. The `same_w` parameter only takes effect with 5×5 kernel.

3. **Strength as linear blend.** `output = (1-s)*direct + s*filtered`.
   This is simple, intuitive, and lets users dial in the exact amount of
   grid suppression. The function reads from the input buffer and writes to
   the output (no aliasing issue).

4. **White level preserved unchanged.** The anti-grid filter is a convex
   combination of input values (all weights positive, normalised to 1),
   so output ≤ max(input) ≤ white_level. No adjustment needed.

## 2026-02-08 — DNG writer

### What was built

- `include/raw_mono/dng_writer.h` — `write_dng()` function declaration,
  `ClipMode` enum (clamp/scale).
- `src/dng_writer.cpp` — Full DNG writer using libtiff:
  - Two-IFD structure: IFD0 = 256px thumbnail (8-bit, gamma 2.2 for display),
    SubIFD = full-resolution main image (16-bit or 8-bit, linear).
  - DNG identification: DNGVersion 1.4.0.0, DNGBackwardVersion 1.4.0.0,
    UniqueCameraModel.
  - Basic TIFF metadata: Make, Model, Software, DateTime, Orientation.
  - Float→int conversion with clamp (default) or scale mode.
- `test/test_dng_writer.cpp` — 9 unit tests + 1 integration test (full
  pipeline on real ORF → DNG → libtiff read-back verification).
- `src/main.cpp` — now writes `<basename>_mono.dng` output after pipeline.

### Gotchas

1. **libtiff `TIFFSetField` calling convention depends on tag field info.**
   `TIFFTAG_DNGVERSION` is a fixed-count (4) BYTE tag with `TIFF_SETGET_C0_UINT8`
   field info. For such tags, `TIFFSetField` expects only the data pointer —
   NOT a count+pointer pair:
   ```c
   // WRONG — passes count (4) as pointer, segfaults:
   TIFFSetField(tif, TIFFTAG_DNGVERSION, 4, dng_ver);
   // CORRECT — fixed count, no count parameter:
   TIFFSetField(tif, TIFFTAG_DNGVERSION, dng_ver);
   ```
   Same for `TIFFGetField`: no count output parameter for fixed-count tags.
   Variable-count tags like `TIFFTAG_SUBIFD` (`TIFF_SETGET_C16_IFD8`) DO
   take count+pointer. There's no compile-time check — libtiff uses varargs.

2. **Thumbnail needs gamma for display.** The main image is linear (required
   for Linear DNG), but a linear 8-bit thumbnail would appear extremely dark
   on screen. Applied gamma 2.2 to the thumbnail only.

3. **SubIFD writing pattern in libtiff.** Set `TIFFTAG_SUBIFD` with placeholder
   offset (0) in IFD0, call `TIFFWriteDirectory()`, then the next directory
   written becomes the SubIFD. libtiff patches the offset automatically.

### Verified with

```
$ tiffinfo test/samples/olympus_em10_mono.dng
=== TIFF directory 0 ===
  Subfile Type: reduced-resolution image (1)
  Image Width: 256  Image Length: 191
  Bits/Sample: 8
  Photometric: min-is-black
  DNGVersion: 1,4,0,0
  UniqueCameraModel: Olympus E-M10
--- SubIFD 0 at offset 32269374:
  Image Width: 4640  Image Length: 3472
  Bits/Sample: 16
  Photometric: min-is-black
  Samples/Pixel: 1
```

## 2026-02-08 — EXIF metadata copying via exiv2

### What was built

- `include/raw_mono/metadata.h` + `src/metadata.cpp` — `copy_exif()` function:
  reads EXIF from source RAW, writes selected tags to output DNG.
- `test/test_metadata.cpp` — 3 integration tests (EXIF copy, structure
  preservation, MakerNote exclusion).
- Integrated into `main.cpp`: `copy_exif()` called after `write_dng()`.

### Design decisions

1. **Whitelist approach for tag groups.** Only copies tags from `Exif.Photo.*`
   and `Exif.Image.*` groups. All manufacturer-specific groups (`Exif.Olympus.*`,
   `Exif.Nikon.*`, `Exif.Canon.*`, etc.) are excluded. This prevents exiv2 from
   reconstructing MakerNote blobs from expanded manufacturer tags — MakerNote
   contains internal offsets that break when the file structure changes.

2. **Blacklist for structural/DNG tags within the allowed groups.** Tags that
   describe image structure (dimensions, bit depth, compression, strip offsets)
   or DNG identity (DNGVersion, UniqueCameraModel) are skipped to avoid
   corrupting the DNG we wrote with libtiff. CFA and colour matrix tags are
   also skipped (not applicable to monochrome).

3. **Tags already set by DNG writer are skipped.** Make, Model, Software,
   DateTime, Orientation — these are written by libtiff with our values
   (e.g. Software = "raw-mono 0.1.0") and must not be overwritten by the
   source RAW's values.

### What gets copied

Key tags verified present in output DNG:
- `Exif.Photo.ExposureTime`, `FNumber`, `ISOSpeedRatings`
- `Exif.Photo.DateTimeOriginal`, `DateTimeDigitized`
- `Exif.Photo.FocalLength`, `FocalLengthIn35mmFilm`
- `Exif.Photo.LensModel`, `LensSpecification`
- `Exif.Photo.ExposureProgram`, `MeteringMode`, `Flash`
- `Exif.Photo.ExposureBiasValue`, `MaxApertureValue`
- `Exif.Image.ImageDescription`, `Artist`, `XResolution`, `YResolution`

### What is NOT copied (MVP)

- MakerNote (internal offsets break; Phase 2 can add selective handling)
- Manufacturer-specific expanded tags (Exif.Olympus.*, etc.)
- XMP and IPTC metadata (Phase 2)
- GPS data is in `Exif.GPSInfo.*` group — not in the whitelist yet (Phase 2)

## 2026-02-08 — CLI argument parsing (Phase 1 complete)

### What was built

- Rewrote `src/main.cpp` with full CLI argument parsing. Manual parsing
  (no external dependency), using `string_view` for option matching.
- All MVP options from the PLAN spec are implemented:
  - `-o`/`--output`, `--suffix` — output path control
  - `--wb camera|daylight|none`, `--wb-multipliers` — WB selection
  - `--normalise-method min|green` — normalisation method
  - `--filter <preset>`, `--weights R,G,B` — virtual colour filter
  - `--anti-grid`, `--anti-grid-kernel`, `--anti-grid-weights` — grid suppression
  - `--clip clamp|scale`, `--output-bits 16|8` — output format
  - `--info` — metadata-only mode (no conversion)
  - `--list-filters` — list presets with descriptions
  - `-v`/`--verbose`, `-q`/`--quiet` — verbosity control
  - `-h`/`--help`, `--version`
- Comprehensive error messages for all invalid arguments.
- Default mode prints one-line input/output summary. Verbose mode prints
  each pipeline stage's parameters. Quiet mode prints nothing on success.

### Design notes

1. **No external arg-parsing library.** The option set is small and stable
   enough that manual parsing is simpler and has zero dependencies. Each
   option is a straightforward if/else chain with early-return on error.

2. **`--weights R,G,B` auto-sets G2=G.** The user specifies 3 values; G2
   is always equal to G (same spectral response). This matches the preset
   filter convention.

3. **`--list-filters` doesn't require an input file.** It's a pure
   information command. All other modes require an input file.

4. **Phase 1 is now complete.** All checklist items in the MVP section of
   PLAN.md are checked off. The tool can read any LibRaw-supported RAW
   file and produce a monochrome Linear DNG with configurable WB, colour
   filter, anti-grid strength, clip mode, and bit depth.

## 2026-02-08 — DNG BaselineExposure tag (dark image fix)

### Problem

Output DNG appeared ~2.5-3 EV too dark in darktable, requiring manual
exposure compensation. RawTherapee displayed it correctly (auto-exposes
by default).

### Root cause

Two factors:
1. **Missing BaselineExposure metadata.** darktable uses camera-specific
   exposure offsets from its internal database for native RAW files. Our
   DNG has a custom UniqueCameraModel, so darktable defaults to 0 EV.
2. **WB gain inflation of white_level.** `normalise_channels()` with
   `min_gain` multiplies `white_level` by `max(gain)`, but the average
   Bayer pixel is scaled by `avg(gain)`. For E-M10 cam_mul [1.91, 1.0,
   1.87, 1.0], this darkens the output by ~0.4 EV since green pixels
   (50% of Bayer) are at gain 1.0 but the output is scaled for gain 1.91.

### Fix

- Write `BaselineExposure` (tag 50730, SRATIONAL) in IFD0.
- Auto-compute WB compensation: `log2(max_gain / avg_gain)` from the
  combined WB + filter per-channel gains (~0.4 EV for E-M10 camera WB).
- Added `-E`/`--baseline-exposure <EV>` CLI option for additional offset
  (additive on top of auto value). Typical cameras need +1.5 to +2.5.
- Also write `WhiteLevel` (65535) and `BlackLevel` (0) tags in SubIFD
  for completeness.

## 2026-02-08 — JPEG Pipeline: First Image

### What was built

- `include/raw_mono/jpeg_pipeline.h` — `ToneCurve` struct and declarations
  for `apply_tone_curve()`, `apply_srgb_gamma()`, `write_jpeg()`.
- `src/jpeg_pipeline.cpp` — implementations:
  - **Tone curve:** Hable Uncharted 2 filmic operator with 65536-entry LUT.
    `ToneCurve` struct parameters map to Hable's A-F coefficients. Default
    parameters produce a general-purpose filmic response (lifted midtones,
    compressed highlights, natural shadow toe). Supports `black_point`,
    `white_point`, and additional `contrast` (centred sigmoid S-curve).
  - **sRGB gamma:** Piecewise sRGB transfer function with 4096-entry LUT.
    Linear interpolation between entries for sub-LSB accuracy.
  - **JPEG writer:** libjpeg-turbo grayscale output. Float [0,1] → uint8
    with rounding. Configurable quality. Optimize Huffman coding enabled.
- `test/test_jpeg_pipeline.cpp` — 14 unit tests: tone curve (7 tests:
  black/white mapping, monotonicity, midtone lift, output range, black point
  lift, contrast effect), sRGB gamma (5 tests: black, white, known value
  0.5→0.735, monotonicity, linear segment), JPEG writer (2 tests: file
  creation, quality affecting file size).
- `CMakeLists.txt` — added libjpeg-turbo dependency (`pkg_check_modules
  libjpeg`), added `jpeg_pipeline.cpp` to raw-mono target, added
  `test_jpeg_pipeline` test target.
- `src/main.cpp` — added `--jpeg` flag and `--quality` option. When
  `--jpeg` is specified, runs tone curve → sRGB gamma → write JPEG
  instead of DNG output. Auto-generates `.jpg` extension.

### Design decisions

1. **Hable Uncharted 2 operator for tone mapping.** Well-tested, CC0
   licensed, maps [0,∞) → [0,1) with natural filmic response. The
   `ToneCurve` struct parameters map to Hable's 6 coefficients (A-F)
   through a reasonable scaling. This provides artist-friendly controls
   while using a proven algorithm.

2. **LUT-based tone curve and sRGB gamma.** The tone curve uses a 65536-
   entry LUT with linear interpolation for sub-entry accuracy. sRGB gamma
   uses a 4096-entry LUT (sufficient since input is already display-
   referred [0,1]). Both avoid per-pixel transcendental function calls.

3. **No exposure compensation or other stages in the first image.** The
   bare minimum for a viewable JPEG is: tone curve (makes it look like
   a photograph) + sRGB gamma (correct encoding for display) + JPEG
   writer. Additional stages (exposure, clarity, grain, etc.) are
   independent tasks to be added later.

## 2026-02-08 — Gaussian blur utility + clarity (local contrast)

### What was built

- **Gaussian blur utility** in `jpeg_pipeline.h/.cpp` — `gaussian_blur()`:
  separable blur with automatic algorithm selection. Small sigma (<3) uses
  direct Gaussian convolution with truncated kernel (radius = ceil(3*sigma)).
  Large sigma (>=3) uses 3-pass iterated box blur approximating Gaussian
  (extended box method from W3C Filter Effects spec). Mirror boundary
  conditions at all edges.

- **`apply_clarity()`** — large-radius unsharp mask for local contrast:
  `detail = pixel - blur(pixel, radius); output = pixel + amount * detail`.
  Amount range [-1, +1], radius (sigma) typically 20-100px. Positive amount
  increases local contrast ("pop"), negative reduces it (soft/dreamy).
  Operates on display-referred [0,1] data. Output clamped to [0,1].

- **CLI:** `--clarity <amount>` and `--clarity-radius <px>` options.
  Wired into JPEG pipeline between tone curve and sRGB gamma (stage 12).

- **Tests:** 9 new unit tests in `test_jpeg_pipeline.cpp`:
  - Blur: tiny sigma identity, flat image preservation, impulse response
    shape, energy preservation (small+large sigma), large sigma smoothing.
  - Clarity: zero amount identity, positive increases local contrast,
    negative decreases it, output clamped to [0,1].

### Gotcha: mirror boundary for size=1

The naive mirror formula `2*(size-1) - pos` produces negative indices when
`size == 1` (e.g. vertical blur on a 1-pixel-high image). Fixed with a
dedicated `mirror()` helper that handles `size <= 1` and adds a safety
`std::clamp` for very large offsets relative to image size.

## 2026-02-08 — Stage 7 Level 2: Adaptive local fusion

### What was built

- `AdaptiveFusionParams` struct and `bayer_to_mono_adaptive()` function added
  to `bayer_to_mono.h/.cpp`.
- 5-step per-pixel algorithm:
  1. Single-pass Gaussian-weighted per-channel statistics (sum + sum-of-squares
     for E[x²]-E[x]² variance).
  2. `var_within` (spatial noise within each channel, weighted mean) and
     `var_between` (variance of {R, green, B} channel means, G/G2 merged).
  3. `colour_ratio = var_between / (var_within + eps)` → `alpha` via smoothstep.
  4a. Neutral path (alpha≈0): Gaussian-weighted average of all pixels.
  4b. Coloured path (alpha≈1): edge-directed same-channel interpolation using
      gradient-based direction detection and 1-2-1 directional kernels.
  5. Blend: `(1-alpha) * neutral + alpha * edge`.
- CLI: `--fusion direct|adaptive` (default: adaptive), `--fusion-sigma`,
  `--fusion-lo`, `--fusion-hi` tuning parameters.
- 7 unit tests + 2 integration tests (neutral + red filter on real ORF).

### Design decisions

1. **Single-pass statistics** using E[x²]-E[x]² instead of two-pass (compute
   mean, then compute variance). Slightly less numerically stable but halves
   the per-pixel work (only one scan of the 7×7 window). For our use case
   (comparing relative magnitudes, not absolute precision) this is fine.
   Added `v < 0` clamp for the rare case of floating-point cancellation.

2. **Precomputed Gaussian weight table.** The 7×7 (or W×W) Gaussian weights
   depend only on (dr, dc), not on pixel position. Computed once, indexed by
   `(dr+R)*W+(dc+R)` for O(1) lookup per window sample.

3. **1-2-1 directional kernels for edge path.** Same-channel neighbours at
   distance 2 (Bayer spacing) weighted 0.25, centre pixel weighted 0.5.
   This is the same kernel used in Hamilton-Adams demosaicing. Conservative
   smoothing that preserves the centre pixel's own measurement.

4. **Border fallback to direct readout.** Pixels within `window_radius` of
   the image edge use Level 1 direct readout (no filtering). The border is
   a negligible fraction of the image (6 pixels on each side for radius=3
   on a 4640×3472 image = 0.4% of pixels).

5. **window_radius derived from sigma** when `--fusion-sigma` is specified:
   `radius = ceil(2.5 * sigma)`. This ensures the Gaussian tail is captured.
   Manual radius override not exposed on CLI (unlikely to need tuning
   independently of sigma).

6. **Default mode is adaptive.** The plan specifies `--fusion adaptive` as
   the default once implemented. The `--anti-grid*` options still work but
   only apply in `--fusion direct` mode.

### Gotcha: zero-noise data produces colour_ratio = ∞

With spatially uniform per-channel data (no noise), `var_within = 0` and
`colour_ratio → ∞`, so the algorithm always selects the coloured path.
This is correct behaviour — the algorithm cannot distinguish "different
channels, no noise" from "genuinely coloured region." Real sensor data
always has shot noise + read noise, giving `var_within > 0`. Discovered
when a unit test with uniform per-channel data expected neutral-path
averaging. Fixed by adding deterministic noise to the test data.

## 2026-02-09 — Adaptive fusion rewrite: three bugs + edge contamination fix

### Problem

Real-world testing revealed the adaptive fusion algorithm **blurred the image**
rather than preserving detail. Comparison with direct readout showed adaptive
fusion lost sharpness everywhere — the opposite of its design goal.

### Root causes (3 bugs in original implementation)

1. **F-ratio colour metric (var_between/var_within) conflates spatial texture
   with neutrality.** On textured neutral areas (tree bark, fabric), high
   spatial variance → high `var_within` → low ratio → neutral path selected.
   The neutral path was a Gaussian blur → textured areas get blurred.

2. **Neutral path was a 7×7 Gaussian average.** Even where the classification
   was correct (truly neutral, flat areas), the neutral path applied a
   non-trivial blur kernel. This is unnecessary — if the area is neutral,
   there's no grid artifact to suppress.

3. **Coloured path used same-channel-only neighbours (distance 2).** The grid
   artifact is the alternating pattern of *different* CFA channels at Nyquist
   frequency. Averaging same-channel pixels cannot cancel the inter-channel
   difference — it just smooths the spatial pattern without addressing the
   cross-channel grid.

### Fix (first revision)

- **New colour metric:** `max(|channel_mean - grand_mean|) / grand_mean` —
  measures colour content independently of spatial texture. Uses Gaussian-
  weighted per-channel means over a 7×7 window.
- **Neutral path → direct readout.** No blur, no filtering.
- **Coloured path → edge-directed cross-channel blend.** Same-channel gradients
  (distance 2) detect edge direction; cross-channel neighbours (distance 1)
  provide the grid suppression.

### Problem with first revision: edge contamination

Testing revealed the Gaussian-weighted colour metric misclassifies neutral
edges as coloured. Near a sharp edge, different CFA channels sit at different
spatial positions within the 7×7 window, sampling different proportions of the
bright/dark sides. This creates a false colour signal → unnecessary blending →
edge softening. Severity depends on window size and edge sharpness.

### Fix (second revision — current implementation)

Replaced the 7×7 Gaussian window with a **local 2×2 Bayer cell** for colour
estimation. All 4 pixels in the RGGB cell are within 1 pixel of each other,
so a sharp spatial edge creates minimal false colour (at most 1 pixel of edge
contamination, handled naturally by the edge-directed blend).

**Changes:**
- Removed `window_radius` and `sigma_stats` parameters (no longer needed).
- Colour metric: extract R, G, B from the 2×2 RGGB block containing the pixel.
  `colour_strength = max(|ch - grand|) / grand`. Purely local, not susceptible
  to edge contamination.
- Border reduced from `window_radius` (3) to 2 pixels (for ±2 same-channel
  gradient access).
- Removed `--fusion-sigma` CLI option.
- Performance improved: eliminated the O(W²) inner loop per pixel. The 2×2
  cell lookup is O(1). Pipeline test time dropped from 21s to 9s.
- Updated PLAN.md §3.7 Level 2 to reflect the new algorithm.

### Key insight

The colour metric must be as spatially local as possible to avoid confusing
spatial edges with colour content. The 2×2 Bayer cell is the most local
colour estimate available — it cannot be contaminated by edges outside the
cell. Trade-off: fewer samples (4 vs 49 in a 7×7 window) makes the metric
noisier, but since it's only used for classification (not output values) and
the smoothstep provides gradual transitions, this is acceptable.

### Third revision: base blend for always-on grid suppression

Real-world testing showed the 2×2 cell algorithm preserved sharpness perfectly
but produced output indistinguishable from direct readout on typical scenes.
The problem: the Bayer grid artifact comes from small inter-channel residuals
(1-3%) present even after WB normalisation. These fall below the colour
detection threshold (lo=0.05), so the colour-adaptive component never fires
on most pixels.

**Fix:** Added `base_blend` parameter (default 0.15) — always-on edge-directed
cross-channel blending that suppresses the base grid everywhere. The effective
blend is now:
```
blend = base_blend + (1 - base_blend) * alpha * grid_suppress
```
- Neutral areas: blend = 0.15 (light base grid suppression)
- Coloured areas: blend up to ~0.57 (base + colour suppression)
- Edges: blending follows edge direction at all levels

The base blend at 0.15 attenuates the Bayer-frequency checkerboard by ~30%
while preserving ~100% of all lower-frequency detail (real image content).
This targets exactly the frequency band where the grid artifact lives.

Added `--base-blend` CLI option. Set to 0 for pure direct readout behavior.

### Fourth revision: revert base_blend default to 0

Quantitative comparison of all algorithm variants using `compare_images.py`
revealed that `base_blend=0.15` (v3) was strictly worse than `base_blend=0`
(v2) on every metric except flat-area smoothness:

| Metric         | v2 (base=0) | v3 (base=0.15) |
|----------------|-------------|----------------|
| cb/hf          | 0.0098      | 0.0266         |
| nyquist%       | 0.000057    | 0.000438       |
| p99 sharpness  | 69.72       | 69.03          |
| hf_rms_edges   | 7.400       | 7.044          |

Both are effectively checkerboard-free (darktable with visible artifacts scores
0.80 cb/hf vs our 0.01). The base blend was costing edge fidelity without
meaningful benefit. Reverted default to `base_blend=0`. The `--base-blend`
option remains available for experimentation.

## Comparison script: compare_images.py

Added `compare_images.py` in the project root for quantitative image comparison.
Used to evaluate algorithm variants and tune CLI parameters.

### What it measures

- **Checkerboard artifacts:** global CB correlation, CB-to-HF ratio, Nyquist
  corner energy in the 2D FFT. Higher values mean more checkerboard.
- **Noise:** standard deviation in the 20 flattest 8×8 blocks (avoids edges
  and texture biasing the measurement).
- **Sharpness:** gradient magnitude percentiles (mean, p90, p99). Mean captures
  overall HF energy (dominated by noise in flat areas). P90/p99 capture real
  edge acutance.
- **Frequency spectrum:** LF/MF/HF power distribution from 2D FFT.
- **Edge-region analysis:** HF RMS and CB component measured separately at
  strong edges (top 10% gradient) and flat areas, using the first image as
  the edge reference.

### Usage

```bash
# Compare all images in a directory
python3 compare_images.py /path/to/images/

# Compare specific files
python3 compare_images.py image_a.jpg image_b.jpg image_c.png

# Focus on a crop region (x,y,w,h)
python3 compare_images.py --crop 1200,800,400,400 img1.jpg img2.jpg
```

### Typical workflow for algorithm tuning

1. Generate outputs with different parameters:
   ```bash
   ./build/raw-mono --jpeg -o out_a.jpg test/samples/olympus_em10.ORF
   ./build/raw-mono --jpeg --base-blend 0.2 -o out_b.jpg test/samples/olympus_em10.ORF
   ```
2. Run the comparison:
   ```bash
   python3 compare_images.py out_a.jpg out_b.jpg
   ```
3. Key metrics to watch:
   - **cb/hf < 0.01** → no visible checkerboard
   - **p99 sharpness** → higher is sharper (compare relative to direct readout)
   - **hf_rms_edges** → higher means more edge detail preserved
   - **hf_rms_flat** → lower means smoother flat areas (noise suppressed)
4. Use `--crop` to zoom into regions of interest (e.g. high-contrast edges,
   coloured subjects, flat sky).

### Reference benchmark (Olympus E-M10, ISO 200, full frame, JPEG-normalised)

These are the current best-in-class results, from default settings
(`base_blend=0`, `range_sigma=0.01`, no `--noise-profile`).
Use these as a baseline when evaluating algorithm changes.

| Metric | Value | Notes |
|------------------|----------|-------------------------------|
| global_cb | 0.0203 | Very low checkerboard |
| cb_ratio | 0.000509 | |
| hf_rms | 5.1367 | |
| cb_component | 0.0396 | |
| cb/hf | 0.0077 | Target: < 0.01 |
| flat_noise_std | 0.000 | Flattest blocks noise-free |
| mean_gradient | 10.13 | |
| p90_gradient | 25.32 | |
| p99_gradient | 73.01 | Edge acutance reference |
| LF% | 97.38 | |
| MF% | 1.99 | |
| HF% | 0.63 | |
| nyquist% | 0.000113 | Target: as low as possible |
| hf_rms_edges | 10.545 | Edge detail preserved |
| hf_rms_flat | 4.123 | |
| cb_at_edges | 0.0900 | |

### Algorithm variant ranking (Olympus E-M10, ISO 200, full frame)

All variants from `temp/mono-comparison/normalized/`. Ranked by overall
quality balance (low CB + high sharpness + clean edges).

| Rank | Variant | cb/hf | p99 sharp | hf_rms_edges | Notes |
|------|---------|-------|-----------|--------------|-------|
| 1 | `_v2` / `_mono` / `_no_noise_profile*` | 0.0099 | 69.9 | 6.98 | Current best — identical output |
| 2 | `_denoise_0` / `_no_noise` | 0.0186 | 69.6 | 6.87 | No noise EQ, no noise-aware thresholds |
| 3 | `_adaptive_v3` | 0.0267 | 69.2 | 6.78 | base_blend=0.15 — costs sharpness for no real CB gain |
| 4 | `_denoise_0_5` / `_noise_profile_new` | 0.0172 | 64.5 | 6.45 | Noise EQ with noise-aware thresholds — smooths more |
| 5 | `_denoise` | 0.0142 | 60.2 | 6.24 | Strongest denoising — lowest sharpness |
| 6 | `_adaptive` (original) | 0.0164 | 52.5 | 3.58 | Pre-rewrite — blurry (the 3 bugs) |
| 7 | `_direct` | 0.0210 | 73.4 | 15.1 | Sharpest but has real CB artifacts + noise |

**Note:** `_v2` and `_mono` are metrically identical (all metrics match to 4th
decimal place). The file size difference (5.6 MB vs 3.6 MB) is due to different
JPEG quality settings: `_v2` was encoded at ~q98-99 (quant table sum=151),
`_mono` at the current default q92 (quant table sum=592).

**`--noise-profile` status:** At ISO 200, noise-aware fusion (ranks 4–5) trades
sharpness for marginal CB improvement — net negative.  The feature has **not
been validated at high ISO** where noise is the dominant problem.  It may prove
useful there, but until empirically tested, `--noise-profile` should not be
recommended as a default.  Post-fusion BM3D (`--denoise`) is the proven
approach: <0.15% sharpness loss, ~25% CB reduction across all filters.

## 2026-02-09 — Noise profile support (3 parts)

### Problem

After WB normalisation, amplified channels (typically R, B) carry more noise than
green, creating a Bayer-pattern noise texture visible in the monochrome output.
The adaptive fusion's `lo_threshold` is a fixed constant that doesn't account for
actual sensor noise — misjudges noise as colour in dark areas and misses real
colour in bright areas.

### What was built

**Part 1: Noise profile parser**
- `include/raw_mono/noise_profile.h` + `src/noise_profile.cpp` — parses
  darktable's `noiseprofiles.json`, matches camera make+model (case-insensitive
  prefix match for maker, exact match for model), linearly interpolates
  Poisson-Gaussian coefficients `(a, b)` between bracketing ISO profiles.
- Handles `"skip": true` entries in the JSON (darktable marks deprecated profiles).
- Vendored `nlohmann/json.hpp` v3.11.3 as single-header dependency.
- Path discovery: `$DARKTABLE_NOISEPROFILES`, system paths, user config dir.
- 18 tests (16 unit + 2 integration with real noiseprofiles.json).

**Part 2: Noise-aware adaptive fusion thresholds**
- Added `NoiseAwareParams` struct to `bayer_to_mono.h`.
- When `params.noise_aware != nullptr`, the inner loop of `bayer_to_mono_adaptive`
  replaces fixed `lo_threshold`/`hi_threshold` with per-pixel noise-derived values.
- Algorithm: convert cell channel means back to [0,1] domain, compute per-channel
  variance in buffer domain from Poisson-Gaussian model, derive variance of
  `(cm[i] - grand)`, threshold = `sigma_factor * sqrt(max_var_diff) / (grand + eps)`.
- CLI: `--noise-profile <path>`, `--no-noise-profile`, `--noise-sigma <n>`.
- 2 new unit tests.

**Part 3: Per-channel noise equalisation (Stage 5.5)**
- Added `NoiseEqParams` struct and `equalise_channel_noise()` to `pipeline.h/.cpp`.
- At mid-tone (x=0.18), compute per-channel noise sigma, find minimum (typically
  green), attenuate amplified channels toward same-channel local mean.
- `atten[ch] = min(target_sigma / sigma[ch], 1.0)` — never amplifies.
- Uses 4 same-channel neighbours at distance 2 for local mean.
- Pipeline position: after `normalise_channels()`, before `apply_colour_filter()`.
- Uses WB gains only, not filter weights (filter is creative, WB is technical).
- CLI: `--noise-eq <strength>`, `--no-noise-eq`.
- 4 new unit tests.

### Design decisions

1. **Poisson-Gaussian model.** `var(x) = a*x + b` on [0,1]-normalised data.
   `a` = shot noise (signal-dependent), `b` = read noise (constant). darktable
   provides per-channel (R,G,B) coefficients, profiled at specific ISO values.

2. **Domain conversion for noise-aware thresholds.** The noise model coefficients
   are on [0,1]-normalised raw data (before any gains). In the fusion inner loop,
   pixel values are in buffer domain (after WB + filter gains). Converting back:
   `x_norm = cm[ch] / (raw_white_level * eff_gain[ch])`. The variance scales
   as `(wl * g)²`.

3. **Noise equalisation uses WB gains only.** Filter weights are a creative
   choice (the user intentionally changes per-channel contribution). WB gains
   are a technical correction that introduces unwanted noise disparity. Only
   the WB-induced noise imbalance should be corrected.

4. **Per-channel constant attenuation at mid-tone.** A signal-dependent
   attenuation would be more accurate but adds complexity (per-pixel sqrt). The
   constant attenuation at 0.18 normalised is a good practical approximation
   that handles the most visible noise disparity (mid-tones are where the eye
   is most sensitive to noise patterns).

5. **Noise profile lookup happens twice** (once for noise_eq, once for
   noise-aware fusion) but uses the same cached JSON parse. The file is only
   read once in practice (the parser caches the result implicitly via the
   std::ifstream pattern). Could be refactored to a single lookup if needed.

### Olympus E-M10 results (ISO 200)

```
Noise EQ:   strength=1.0, atten R=0.460 G=1.000 B=0.285 G2=1.000
Noise:      Olympus E-M10, ISO 200 (bracket 100–200)
            a=[5.28e-06, 4.03e-06, 1.43e-05] b=[6.19e-09, 1.09e-08, 3.56e-08]
            sigma_factor=3.0 eff_gain=[1.91, 1.00, 1.87, 1.00]
```

R channel attenuated to 46% (was 1.91× gain), B to 28.5% (was 1.87× gain with
much higher native noise). Green channels unchanged (reference). The strong B
attenuation reflects that blue has both high gain AND high native noise (3× the
shot noise coefficient of green).

## 2026-03-09 — Preset selector GUI

Added combo box to Develop panel for switching film presets interactively.
Uses `BeginCombo`/`EndCombo` (not one-liner `Combo()`) with `render_dirty = true`
inside the open block — required because the preview loop only renders on events,
and an open dropdown needs continuous frames. Preset selection stored in
`SharedState::current_preset` (mutable copy, since `Options` is const in preview).
Passed to `save_sidecar()` via new `preset_override` parameter.
