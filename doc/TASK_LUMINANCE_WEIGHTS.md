# Task: Luminance-Optimal Channel Weights from ColorMatrix

## Goal

Add a new normalisation method (`luminance`) that uses the camera's colour
matrix to derive per-channel luminance weights. Instead of treating all Bayer
channels equally (1:1:1) after WB normalisation, weight each channel by its
actual luminance contribution for the specific sensor. This gives physically
correct greyscale rendering and implicitly down-weights noisier channels.

## Background

LibRaw provides `imgdata.color.cam_xyz[4][3]` — a 4×3 matrix mapping camera
RGB(G2) to CIE XYZ. Row 1 (Y) of this matrix encodes each channel's
contribution to luminance. For example, a typical sensor might have Y-row
coefficients like `[0.22, 0.67, 0.11, 0.67]` (R, G, B, G2), meaning green
contributes 3× the luminance of red and 6× the luminance of blue.

Currently, `normalise_channels()` applies WB multipliers and normalises them
so that a neutral scene produces equal values across channels. The `luminance`
method would additionally weight each channel by its Y-row coefficient, so the
final fused monochrome image reflects actual luminance proportions rather than
equal channel weighting.

This is conceptually the same as what a proper CIE Y conversion does: weight
channels by their spectral luminous efficiency. The difference is that we do it
per-pixel in the Bayer domain rather than after demosaicing.

## Design Decision

Implement as a new `NormMethod::luminance` option. Do NOT change the default
behaviour — `min_gain` remains the default. The new method:

1. Normalises WB gains (same as `min_gain`) so channels are white-balanced.
2. Then multiplies each channel by its Y-row coefficient from `cam_xyz`.
3. The combined gain is: `gain[ch] = (wb[ch] / divisor) * y_weight[ch]`.

The Y-row weights should be normalised so that `max(y_weight) = 1.0` (same
philosophy as `min_gain`: avoid unnecessarily amplifying noise).

If `cam_xyz` is not available (all zeros — some rare cameras), fall back to
`min_gain` with a warning.

## Files to Modify

### 1. `include/raw_mono/raw_image.h` — Add cam_xyz field

Add to the `RawImage` struct, after `pre_mul`:

```cpp
// Camera → XYZ colour matrix (from DNG ColorMatrix or LibRaw internal).
// cam_xyz[ch][xyz]: ch=0..3 (R,G,B,G2), xyz=0..2 (X,Y,Z).
// Row 1 (Y) gives per-channel luminance weights.
// All zeros if not available.
float cam_xyz[4][3] = {};
```

### 2. `src/raw_import.cpp` — Extract cam_xyz from LibRaw

In `load_raw()`, after the WB multiplier extraction (around line 106), add:

```cpp
// --- Camera → XYZ colour matrix ---
for (int ch = 0; ch < 4; ++ch)
    for (int xyz = 0; xyz < 3; ++xyz)
        img.cam_xyz[ch][xyz] = color.cam_xyz[ch][xyz];
```

Note: LibRaw's `color.cam_xyz` is `float[4][3]`. Channel 3 is G2. For
3-colour sensors (most), row 3 may be all zeros — if so, copy row 1 (G) to
row 3 (G2), same as we do for `cam_mul`/`pre_mul`.

### 3. `include/raw_mono/pipeline.h` — Add enum value

```cpp
enum class NormMethod {
    min_gain,   // Scale so minimum multiplier = 1.0 (default)
    green,      // Scale so green channel = 1.0
    luminance   // Scale by WB + Y-row of cam_xyz (luminance-optimal)
};
```

### 4. `src/pipeline.cpp` — Implement luminance normalisation

In `normalise_channels()`, add a new case to the switch:

```cpp
case NormMethod::luminance: {
    // The cam_xyz Y-row (row 1) gives per-channel luminance coefficients.
    // These must be passed in — see function signature change below.
    // Fallback: if Y-row is all zeros, behave like min_gain.
    // ...
}
```

**Function signature change:** `normalise_channels()` currently takes
`(ProcessingBuffer& buf, const float wb_mul[4], NormMethod method)`.
It needs access to `cam_xyz` for the luminance path. Options:

- **(Preferred) Pass cam_xyz as an additional parameter:**
  `normalise_channels(ProcessingBuffer& buf, const float wb_mul[4],
  NormMethod method, const float cam_xyz[4][3] = nullptr)`
  Use a `const float (*cam_xyz)[3] = nullptr` pointer — null means not
  available. If luminance method is requested and cam_xyz is null/zero,
  fall back to min_gain with a warning on stderr.

The luminance normalisation algorithm:

```
1. Extract Y-row: y_weight[ch] = cam_xyz[ch][1]   for ch in 0..3
2. If y_weight[3] == 0, set y_weight[3] = y_weight[1]  (G2 = G)
3. If all y_weight == 0, fallback to min_gain
4. Normalise: y_max = max(y_weight[0..3]); y_weight[ch] /= y_max
5. Combined gain: gain[ch] = (wb_mul[ch] / min_wb) * y_weight[ch]
   where min_wb = min(wb_mul[0..3]) (same as min_gain normalisation)
6. Apply to pixels and scale white_level by max(gain)
```

### 5. `src/main.cpp` — CLI parsing and plumbing

a) Add `"luminance"` option to `--normalise-method` parsing (around line 323):
```cpp
else if (std::strcmp(val, "luminance") == 0)
    opts.norm_method = raw_mono::NormMethod::luminance;
```

b) Update help text (around line 158):
```
"  --normalise-method <method>  Normalisation: min (default) | green | luminance\n"
```

c) Pass `img.cam_xyz` to `normalise_channels()` call (around line 716):
```cpp
wb_applied = raw_mono::normalise_channels(buf, wb, opts.norm_method, img.cam_xyz);
```

d) If verbose, print the Y-row weights being used.

### 6. `test/test_pipeline.cpp` — Unit tests

Add tests:

- **test_normalise_luminance_basic**: Build a 4×4 synthetic image with known
  cam_xyz (e.g. Y-row = `[0.3, 0.6, 0.1, 0.6]`). Run normalise with
  `NormMethod::luminance`. Verify that channel values are scaled by both WB
  gain and Y-row weight. Specifically: a uniform-intensity scene should NOT
  produce equal values across channels — green should be highest, blue lowest.

- **test_normalise_luminance_fallback**: Set cam_xyz to all zeros. Verify it
  produces the same result as `min_gain`.

- **test_normalise_luminance_wb_interaction**: Use non-trivial WB multipliers
  AND cam_xyz. Verify the combined gain is `(wb/min_wb) * (y/max_y)`.

## Acceptance Criteria

1. `--normalise-method luminance` produces visually different output from
   `--normalise-method min` on coloured subjects (blue sky should be darker,
   matching a proper luminance response).
2. On neutral subjects, the difference is minimal (WB already equalises
   channels; Y-weights just change relative contribution).
3. If cam_xyz is unavailable, graceful fallback to `min_gain` with a stderr
   warning.
4. All existing tests pass unchanged.
5. New unit tests pass.
6. Build: `cmake -B build && cmake --build build && ctest --test-dir build`.

## What NOT to Do

- Do NOT change the default normalisation method. `min_gain` remains default.
- Do NOT modify the adaptive fusion algorithm (Stage 7) in this task.
- Do NOT modify the virtual colour filter logic.
- Do NOT add cam_xyz to `ProcessingBuffer` — it's a per-image property, not a
  per-pixel property. It stays on `RawImage` and is passed explicitly.

## References

- LibRaw `color.cam_xyz[4][3]`: camera→XYZ matrix, documented in
  [LibRaw data structures](https://www.libraw.org/docs/API-datastruct-eng.html)
  under `libraw_colordata_t`.
- CIE luminance (Y): the second row of any XYZ transform matrix.
