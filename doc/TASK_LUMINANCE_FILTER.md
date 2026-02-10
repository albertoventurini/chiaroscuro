# Task: Luminance Filter Preset

## Goal

Add a `luminance` colour filter preset to Stage 6 (virtual colour filter) that
weights channels by the standard sRGB luminance coefficients. This produces
monochrome output matching human-perceived brightness: green foliage appears
bright, blue sky appears dark, matching the tonal character of panchromatic B&W
film.

## Background

### Why sRGB Y coefficients

The sRGB luminance coefficients derive from the CIE 1931 colour matching
functions, which model human luminous efficiency:

- R = 0.2126, G = 0.7152, B = 0.0722

These are universally used in colour-to-greyscale conversion (Rec. 709, sRGB,
HDTV). They are:

- **Always non-negative** — every channel contributes positively
- **Camera-independent** — work for any sensor
- **Well-understood** — photographers expect this tonal rendering from "luminance"

### What it is NOT

This is a **tonal rendering** choice, not an information extraction optimisation.
After WB normalisation, every Bayer pixel's value is its best estimate of scene
radiance. Weighting 1:1:1 (the neutral filter) uses every photon equally and
maximises information extraction. The luminance filter deliberately de-emphasises
red and blue to match human brightness perception — the same kind of creative
choice as using a yellow or red filter.

### Why not camera-specific weights from cam_xyz

The original plan was to derive per-channel luminance weights from LibRaw's
`cam_xyz` colour matrix. This was abandoned because:

1. `cam_xyz` is XYZ→Camera (not Camera→XYZ) — wrong direction for our purpose
2. The Y-column universally contains negative entries (spectral cross-talk
   correction) that produce negative pixel gains
3. True per-channel luminance integrals require spectral sensitivity curves that
   aren't available from a 3×3 matrix

See `doc/TASK_LUMINANCE_WEIGHTS.md` for the full analysis.

## Implementation

### 1. `include/raw_mono/filters.h` — Add preset

After the existing presets (line 28), add:

```cpp
inline constexpr ColourFilter filter_luminance = {"luminance", {0.30f, 1.00f, 0.10f, 1.00f}};
```

Weights are sRGB Y normalised so max (green) = 1.0:
- R: 0.2126 / 0.7152 = 0.2973 ≈ 0.30
- G: 0.7152 / 0.7152 = 1.0
- B: 0.0722 / 0.7152 = 0.1010 ≈ 0.10
- G2: same as G = 1.0

Rounded to 2 decimal places for consistency with the other presets.

Add to the `all_filters[]` array (between `neutral` and `yellow`).

### 2. `src/main.cpp` — Add description to filter list

In `print_filter_list()`, add to the `descs` array:

```cpp
{"luminance", "CIE Y luminance, classic B&W film tones"},
```

### 3. `src/main.cpp` — Update help text

In the `--filter` help line, add `luminance` to the list:

```
"  --filter <name>              Virtual colour filter preset\n"
"                               (neutral|luminance|yellow|orange|red|green|blue|ir)\n"
```

### 4. No other changes needed

The filter is accessed via `--filter luminance` using the existing filter
infrastructure. No new CLI flags, no pipeline changes, no new function
signatures.

## Usage

```bash
# Luminance-weighted monochrome (CIE Y perception)
raw-mono photo.ORF --filter luminance -o photo_lum.dng

# Compare with neutral (equal channel weighting)
raw-mono photo.ORF --filter neutral -o photo_neutral.dng

# Luminance rendering with JPEG output
raw-mono photo.ORF --filter luminance --jpeg -o photo_lum.jpg
```

## Expected visual differences vs neutral filter

- **Blue sky**: significantly darker (B weight = 0.10 vs 1.00)
- **Green foliage**: unchanged (G weight = 1.00)
- **Red subjects**: moderately darker (R weight = 0.30 vs 1.00)
- **Neutral scenes**: minimal difference (WB already balanced channels)
- **Skin tones**: slightly darker (skin reflects red, which is attenuated)

The effect is similar to a mild yellow-green filter, but based on human vision
science rather than glass filter emulation.

## Tests

No new tests needed — the existing `test_colour_filter_applies_weights` and
`test_find_filter_lookup` patterns already verify that named presets work. The
new preset uses the same `apply_colour_filter()` code path.

Optionally, add to `test_find_filter_lookup`:

```cpp
auto* lum = raw_mono::find_filter("luminance");
ASSERT(lum != nullptr);
ASSERT(std::fabs(lum->weights[0] - 0.30f) < 0.01f);
ASSERT(std::fabs(lum->weights[1] - 1.00f) < 0.01f);
ASSERT(std::fabs(lum->weights[2] - 0.10f) < 0.01f);
```

## Verification

```bash
cmake -B build && cmake --build build && ctest --test-dir build
```

Visual test:
```bash
./build/raw-mono test/samples/olympus_em10.ORF --filter luminance -o /tmp/test_lum.dng -v
./build/raw-mono test/samples/olympus_em10.ORF --filter neutral -o /tmp/test_neutral.dng -v
```

Compare in darktable: blue sky should be noticeably darker in the luminance
version.

## Acceptance Criteria

1. `--filter luminance` is listed in `--list-filters` output
2. Produces visually different output from `--filter neutral` on coloured scenes
3. All existing tests pass unchanged
4. Build succeeds with no warnings
