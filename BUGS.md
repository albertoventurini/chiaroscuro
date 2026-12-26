# Known Bugs & Issues

## Bug 1: `orientation` stores LibRaw `flip`, not EXIF Orientation

**Status:** Fixed (2026-02-08)
**Severity:** Medium (latent — will cause wrong rotation when DNG writer is implemented)
**Location:** `include/raw_mono/raw_image.h:50`, `src/raw_import.cpp:136`

The `RawImage::orientation` field is documented as "EXIF orientation tag (1 = normal)"
with a default of `1`, but actually stores LibRaw's `sizes.flip` value where normal = `0`.
These are different encodings:

| LibRaw `flip` | Meaning | EXIF Orientation |
|---------------|---------|------------------|
| 0             | Normal  | 1                |
| 3             | 180°    | 3                |
| 5             | 90° CCW | 8                |
| 6             | 90° CW  | 6                |

When the DNG writer puts this value into the EXIF Orientation tag, 90° CCW images
will get orientation 5 (which means "90° CW + horizontal flip") instead of 8.

**Fix:** Convert `sizes.flip` to EXIF orientation at import time.


## Bug 2: `cblack[]` pattern-based black levels ignored

**Status:** Open (documented limitation, not urgent)
**Severity:** Low for Bayer-only scope; High if X-Trans support is added
**Location:** `src/raw_import.cpp:90-93`

The code reads only `cblack[0..3]` (per-channel correction). LibRaw's `cblack[]` array
also contains pattern-based black levels in `cblack[4..5+N]`:

- `cblack[4]`: pattern rows
- `cblack[5]`: pattern columns
- `cblack[6+]`: spatially-varying pattern data

Full per-pixel formula:
```
total = black + cblack[ch] + cblack[6 + (row % cblack[4]) * cblack[5] + (col % cblack[5])]
```

**Impact:** For standard 2x2 Bayer sensors, `cblack[0..3]` is sufficient — the pattern
data is only used by X-Trans (6x6 CFA) and unusual DNG configurations. Since we already
reject X-Trans at import, this is a non-issue for the current Bayer-only scope.

**Action:** Revisit when adding X-Trans support (Phase 3).


## Bug 3: `linearise()` truncates fractional black levels

**Status:** Closed (2026-12-22): `linearise()` was removed, see Bug 9
**Severity:** Low
**Location:** `src/pipeline.cpp:38-40`

`static_cast<size_t>(raw.black_level[ch])` truncates any fractional part when indexing
the LUT. Currently harmless because LibRaw black levels are always integers, but would
silently round down if a user-specified `--black-level` has a fractional value.

**Fix:** Interpolate between `lut[floor(bl)]` and `lut[ceil(bl)]`, or round instead
of truncating.


## Bug 4: No validation of zero WB multipliers

**Status:** Mitigated (2026-02-08)
**Severity:** Low
**Location:** `src/pipeline.cpp` — `normalise_channels()`

`cam_mul[]` and `pre_mul[]` are copied at import without checking for all-zero
values. Some cameras may not record as-shot WB.

**Mitigation:** `normalise_channels()` validates its input and returns `false`
if all multipliers are zero or negative, leaving the buffer unchanged. The caller
can then fall back to `pre_mul[]` or skip normalisation.


## Bug 5: Lens correction applied twice

**Status:** Fixed (2026-12-21)
**Severity:** High (every lens-corrected image)
**Location:** `src/lens_correction.cpp` — `apply_lens_correction()`

The function initialises one `lfModifier` with scale 0 to get the auto
scale, then calls `Initialize()` again on the same object with that scale.
lensfun 0.3 appends the correction callbacks on each `Initialize()`, so
distortion and TCA run twice. Whenever the auto scale is not exactly 1,
which is almost always, the image is corrected twice. On the E-M10 sample
(Lumix 14-140 at 14 mm) the top-left output pixel samples from (226, 169)
instead of (123, 92), and the B−G TCA shift is 1.81 px instead of 0.95.
Positions are wrong by up to 129 px. A warp built from a map initialised
twice reproduces production to 0.003 DN.

**Fix:** the auto scale comes from a separate modifier, and the one that
maps pixels is initialised once. `test_lens_correction` checks the
mapping.


## Bug 6: lensfun coordinates drift along a row; auto scale ignored

**Status:** Fixed (2026-12-21)
**Severity:** Low
**Location:** `src/lens_correction.cpp`

- `Apply*Distortion(0, y, W, 1, …)` advances x in float inside lensfun
  0.3.4, so coordinates drift along the row: up to 0.35 px over 4640 px on
  the sample, including on G. One call per pixel is exact.
- `Initialize()` applies the scale only when `LF_MODIFY_SCALE` is in the
  flags. Without it the 1.002 auto scale does nothing, and the middle of
  the top edge samples y = −0.21 (border clamp).

**Fix:** one lensfun call per pixel, and `LF_MODIFY_SCALE` whenever the
scale is not 1. A late distortion warp may evaluate the calibration models
itself instead (see `doc/NEXT_STEPS.md`).


## Bug 7: AHD's camera → sRGB matrix balances rows, not columns

**Status:** Closed (2026-12-23): the `ahd-native` mode was removed
**Severity:** Low (only ahd-native, and only its homogeneity map)
**Location:** `src/ahd_demosaic.cpp`, `build_lab_state()` (removed)

`build_lab_state()` inverts the ColorMatrix, multiplies by XYZ → sRGB, then
normalises each *row* of the result to sum 1, and says this matches
LibRaw's `cam_xyz_coeff()`. It does not. LibRaw builds sRGB → camera
(`cam_xyz · xyz_rgb`), normalises *its* rows (that is the white balance,
a scale per camera channel), then inverts. Row-normalising the inverse
instead is not a white balance. For the E-M10 it gives a G row of about
(−2.16, 5.83, −2.67) where the correct matrix has (−0.29, 1.82, −0.53), so
small differences between channels turn into large Lab chroma.

AHD only uses Lab to choose between the horizontal and vertical
interpolations, so the effect is limited to which direction it picks.
The correct derivation is `camera_to_srgb_matrix()` in
`src/colour_matrix.h` (used by the hue mixer).

**Resolution:** not fixed. The mode was an early experiment and is gone;
nothing else used this matrix.


## Bug 8: Lens correction applies a random profile when the lens is unknown

**Status:** Fixed 2026-12-22 (found the same day, while measuring CA correction on more photos)
**Severity:** High when it triggers (`--lens-correction` / the GUI toggle on
a photo taken with a manual or adapted lens)
**Location:** `src/lens_correction.cpp`, `LensMatch::find()`

When the RAW carries no lens name, `find()` calls
`lfDatabase::FindLenses(camera, nullptr, nullptr)`, which returns every lens
that fits the camera's mount, and takes the first. A manual-lens E-M10 photo
(`~/Pictures/P5250641.ORF`, focal length 0) then gets some Micro Four Thirds
lens's distortion and TCA: its R/B misalignment went from 0.05 px to 0.56 px.
Compact cameras such as the Canon G16 also have no lens name but are
legitimate: lensfun lists their fixed lens under the camera's own mount, so
the fix must tell the cases apart.

**Fix:** with no lens name, a match is accepted only when lensfun returns a
single lens (the G16 and XF10 each return one; the E-M10 returns 142, and
the first was a Meike 25 mm). A focal length of 0 never gets a profile.
`test_lens_correction` (`test_unknown_lens_has_no_profile`) covers the
E-M10 without a lens or focal length, the 14-140 by name, and both compacts.


## Bug 9: Sony ARW tones scrambled: linearisation table applied twice

**Status:** Fixed (2026-12-22)
**Severity:** High for Sony ARW files that carry a tone curve; other files
have no table and are unaffected
**Location:** `src/raw_import.cpp` (linearisation table), `linearise()` in
`src/pipeline.cpp`

LibRaw applies `color.curve` while unpacking. `load_raw()` copied the same
curve into `linearisation_table` and `linearise()` applied it again. The
curve only covers the 12-bit codes, and LibRaw's array is the identity after
them, so on `_DSC0009.ARW` and `DSC01542.ARW` a level of 4000 became 15700
while 8000 stayed 8000. Smooth tones that cross 4096 broke into hard-edged
bright patches, with bilinear demosaic and every correction off too.

**Fix:** the table and `linearise()` are gone. In LibRaw 0.21.4 no Bayer
format that `load_raw()` accepts needs a curve applied after `unpack()`
(DEVLOG 2026-12-22). `test_upstream` (`test_sony_ramp_stays_monotonic`) runs
a synthetic ARW2 ramp from file to RGB; `test_raw_import` checks the decoded
values of ARW2 and of a DNG with a LinearizationTable.


## Bug 10: GPU chroma denoise does not match the CPU; `upstream_gpu` fails

**Status:** Fixed (2026-12-22)
**Severity:** Low in practice (preview up to 1 % of white off near the frame
edge; exports were never affected)
**Location:** `src/shaders/atrous_b3_eaw.comp`

The CPU wavelet blur mirrors at the image border; its GPU twin repeated the
edge pixel. Both GPU denoisers (chroma and mono) use that shader, so their
results differed near the border. `test_upstream_gpu --gpu` failed only with
denoise off (31.0 dB) because the sharpening noise estimate then amplified
the difference over the whole of the small test image (DEVLOG 2026-12-22).

**Fix:** the shader mirrors like the CPU. The test now measures 131.7 dB.


## Bug 11: Two slow tests fail on the sample RAW

**Status:** Fixed (2026-12-23)
**Severity:** Low (the tests were wrong; the demosaic code had not regressed)
**Location:** `test/test_native_demosaic.cpp`, `test/test_ahd_demosaic.cpp`;
CI skips slow tests

- `test_native_vs_direct_gradient` wanted native to have 40 % of the raw
  mosaic's horizontal gradient, but that gradient is mostly the colour
  pattern. It never passed in that form (since 41279db, 2026-03-14).
- `test_ahd_smoother_than_amaze` compared AHD on a 0–65535 scale with AMaZE
  on the sensor's scale, since b0be45b (2026-03-17). On one scale the ratio is
  0.96, against a limit of 1.5. Bug 7 is not the cause.

**Fix:** both tests replaced by a comparison with a picture whose true RGB is
known (`test/demosaic_truth.h`): native must be closer to it than the raw
mosaic, AHD closer than bilinear. The AHD test was removed with its mode
(Bug 7).


## Bug 12: Noise-aware denoise only in legacy native fusion

**Status:** Fixed (2026-12-23)
**Severity:** Medium (the noise profile is half-used in the default pipeline)
**Location:** `src/pipeline_runner.cpp` ("Noise profile lookup", gated on
`FusionMode::native`), `src/upstream.cpp` (`denoise_params`)

`--noise-profile` drives channel noise equalisation in every mode, but the
lookup that fills `noise_aware`, which `denoise_params()` passes to the
denoisers as their noise estimate, only runs for `--fusion native`. With the
default RCD, denoise falls back to a MAD estimate even when a profile is found.
Golden cases `raw_dng_native_denoise*` cover the native path.

**Fix:** the profile reaches denoise after every demosaic except `libraw`
(its own scaling) and `jddcnn` (already denoised). MAD is still used when
adaptive denoise is on, and a sigma set by hand goes before both. The GPU
wavelet denoise takes the profile too, and NLM's strength now acts with a
profile. Tests: `test_upstream`, `test_upstream_gpu`, `test_denoise`, and the
golden case `raw_dng_denoise_noise_profile`.


## Bug 13: `--noise-sigma` has no effect

**Status:** Closed (2026-12-23): the option was removed
**Severity:** Low
**Location:** `src/cli_parser.cpp`, `src/wavelet_utils.cpp`

`--noise-sigma` set `NoiseAwareParams::sigma_factor`, whose only reader was
the wavelet path of `libraw_hybrid_wavelet()`, and nothing in the app called
that.

**Fix:** the option, its sidecar field and the hybrid code are gone. To set
the noise level by hand, use `--denoise-sigma`.


## Bug 14: GPU wavelet denoise ignores "Edge-aware" off

**Status:** Fixed (2026-12-22, found the same day while fixing Bug 10)
**Severity:** Medium (preview differed from export across the whole image
with Edge-aware unticked; exports were never affected)
**Location:** `src/denoise_wavelet_gpu.cpp`

`denoise_wavelet_gpu()` dropped `WaveletDenoiseParams::edge_aware`, so the
preview always used the edge-aware blur while export used the plain one.

**Fix:** the flag is passed through; off sets the blur's range term to 0,
which is the plain B3 kernel. `test_upstream_gpu` covers it.


## Bug 15: `--info` opens the editor unless `--no-gui` is given

**Status:** Fixed (2026-12-23)
**Severity:** Low
**Location:** `src/main.cpp`

Only `run_headless_export()` reads `info_only`, and `main()` called it only
for `--no-gui`. `--info` alone went to the window and printed nothing.

**Fix:** `main()` takes the headless path for `--info` too, and `--info`
without an input file is an error. Test: `test/test_info_cli.py`.


## Bug 16: Shake removal draws black bands beside bright lights

**Status:** Fixed (2026-12-25)
**Severity:** Medium
**Location:** `src/shake_solver.cpp`

Beside a blown-out light the solver subtracted more spilt light than the photo
had, because neither the light's real brightness nor the camera path is known
exactly. Seen in DSCF3371, left of the lanterns and the LED strip.

**Fix:** a pixel is darkened only by more than both uncertainties explain
(DEVLOG 2026-12-25). What remains in DSCF3371 is a faint double edge beside the
LED strip and a few dark specks at the fairy lights.


## Bug 17: Some edits missing from undo and the sidecar

**Status:** Fixed (2026-12-24)
**Severity:** Medium
**Location:** `src/edit_history.cpp`

The history skips an entry when nothing changed, and compares the settings one
by one. Dehaze (strength and distance), the denoise algorithm, sigma,
edge-aware and NLM settings, and the wavelet detail levels were not in the
comparison. Changing only one of them was taken for no change: undo did not see
it and the sidecar did not save it, unless another edit followed.

**Fix:** they are compared. `test_sidecar` changes every saved setting on its
own and checks that the history records it.


## Bug 18: A mask's Tonal Shift is missing from the export

**Status:** Fixed (2026-12-25)
**Severity:** Medium
**Location:** `src/mask_composite.cpp`

The GPU preview applied it, but both CPU compositors, which exports use, left it
out when adding a mask's settings to the global ones.

**Fix:** both use one function, `with_mask_deltas()`, which includes it.


## Bug 19: Mask blur and feathering differ between preview and export

**Status:** Fixed (2026-12-25)
**Severity:** Medium
**Location:** `src/mask.cpp`

Both were applied in pixels of the mask's own grid, which is about window size
in the preview and full size on export. Edges were much harder in the file.

**Fix:** they are in full-image pixels and scaled to the grid in use.


## Bug 20: Luminance masks and feathering ignore rotation in the preview

**Status:** Fixed (2026-12-26)
**Severity:** High (the preview shows another mask than the export)
**Location:** `src/preview.cpp`, `src/mask.cpp`

The preview made them on the photo before rotation and perspective, the export
on the photo after. Alt+click, the tone tooltip and Shift+scroll read the tone
of the wrong spot in the same way, and Alt+click saves it. On the Olympus sample, 16 clicks per angle: preview and export masks overlapped by
51 % on average at 1 degree and 25 % at 3 degrees.

**Fix:** they read the photo through `WarpSampler`, which gives the same pixels
as `apply_geometry()`. Tests: `test_mask`, `test_geometry`, `test_preview`.
A luminance mask picked on a rotated photo before this fix keeps its saved
tone: click again if it selects the wrong area.


## Bug 21: Preview keeps an old luminance mask or feathering

**Status:** Fixed (2026-12-26)
**Severity:** Medium
**Location:** `src/preview.cpp`

Changing the colour filter, rotation or perspective did not remake the masks
that depend on the photo's pixels.

**Fix:** `remake_photo_masks()`, on every new scene or geometry.


## Bug 22: Photo shown unrotated, or rotated twice, while dragging a slider

**Status:** Fixed (2026-12-26)
**Severity:** Medium
**Location:** `src/preview.cpp`, `src/viewport_region.cpp`

Only in the CPU preview: fine details or local contrast, or a mask with
clarity, structure, fine details or local contrast. Dragging any slider showed
the photo before rotation. Dragging rotation itself turned the already rotated
picture again: from 10 to 12 degrees showed 22.

**Fix:** the visible part is taken from the rotated photo, and a rotation drag
turns the finished picture only by the difference in angle.


## Bug 23: Luminance mask vanishes while dragging when its spot is off screen

**Status:** Open
**Severity:** Low (right again on release; the export is not affected)
**Location:** `src/mask.cpp`, `generate_luminance_selection()`

In the CPU preview (see Bug 22), a drag makes the mask only for the visible
part. When zoomed in with the clicked spot outside it, the search starts from
the nearest visible pixel instead. On the Olympus sample at 100 %, a mask that
covered 35 % of the view was empty while dragging.


## Bug 24: Fine Details crushes dark tones to black

**Status:** Fixed (2026-12-26)
**Severity:** Medium (artefacts at high settings; preview and export)
**Location:** `src/display_effects.cpp`, `src/ll_common.h`,
`dispatch_fourier_llf()` in `src/preview_gpu.cpp`

At +1, dark areas got black outlines and patches; Local Contrast turned them
black almost completely. The local Laplacian ran on linear light, where a small
difference is a large visible step in the darks, so it pushed them too far.

**Fix:** both effects run on lightness, L* scaled to 0..1, and take the zone
weights from it, in all three filter variants and on the GPU. Tests:
`test_local_effects`, `test_local_effects_gpu`. What is left at high settings
is Bug 25.


## Bug 25: Fine Details and Local Contrast draw contours on smooth areas

**Status:** Open
**Severity:** Medium (artefacts at high settings; preview and export)
**Location:** `src/fast_local_laplacian.cpp`, `remap()` in `src/ll_common.h`

At +1, smooth areas get steps like contour lines, or specks: on the Olympus
sample the road, the white sign and the darkest leaves. Older than Bug 24's fix,
which makes it weaker in the darks and mids but a little stronger in the lights.
Two causes, told apart by running the variants on the same crop:

- **Too few tones.** The fast filter works at 30 tones and blends between them.
  Steps appear where the photo crosses one. With 120 tones they are gone.
- **No limit on the boost.** The curve is a power below 1, so the smaller a
  difference, the more it is multiplied, without end: noise and faint gradients
  most of all. With 120 tones, or the naive filter, this remains as mottling.
  The Fourier variant's boost is limited (1.6 times at most) and it is clean.

**Fix to try:** limit the boost of small differences (Paris et al. 2011 fade it
out below a noise level), then use enough tones for the limited curve.
