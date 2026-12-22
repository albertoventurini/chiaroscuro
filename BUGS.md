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


## Bug 7: Noise-aware denoise only in legacy native fusion

**Status:** Open
**Severity:** Medium (the noise profile is half-used in the default pipeline)
**Location:** `src/pipeline_runner.cpp` ("Noise profile lookup", gated on
`FusionMode::native`), `src/upstream.cpp` (`denoise_params`)

`--noise-profile` drives channel noise equalisation in every mode, but the
lookup that fills `noise_aware`, which `denoise_params()` passes to the
denoisers as their noise estimate, only runs for `--fusion native`. With the
default RCD, denoise falls back to a MAD estimate even when a profile is found.
Golden cases `raw_dng_native_denoise*` cover the native path.


## Bug 8: `--noise-sigma` has no effect

**Status:** Open
**Severity:** Low
**Location:** `src/cli_parser.cpp`, `src/wavelet_utils.cpp`

`--noise-sigma` sets `NoiseAwareParams::sigma_factor`, whose only reader is
the wavelet path of `libraw_hybrid_wavelet()`, and nothing calls that. The
option, its sidecar field and the hybrid code are dead; remove them, or wire
the factor into denoise if it is still wanted.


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
