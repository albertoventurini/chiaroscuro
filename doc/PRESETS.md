# Film Preset Design Guide

How to add new tone curve presets to `include/raw_mono/presets.h`.

## How the tone curve works

The tone curve maps **linear scene-referred input** [0, 1] (normalised to white level) directly to **display-referred output** [0, 1]. There is no separate gamma stage — the curve IS the entire transfer function from linear sensor data to display. This means the curve must include the equivalent of gamma encoding plus any film character on top.

For reference, pure sRGB gamma maps 0.180 (18% gray) to ~0.461. Most presets map Zone V (0.180) to somewhere in the 0.30–0.48 range depending on character.

### Curve points

- Up to 32 control points (15 is typical for detailed presets, 11 for simpler ones).
- First point must be input 0.0, last must be input 1.0.
- Points sorted by input. Output must be monotonically non-decreasing.
- The LUT builder uses Fritsch-Carlson monotonic cubic interpolation between points.

### Exposure zones

The input values correspond to the exposure zones of the Ansel Adams zone system (stop-spaced from Zone V = 18%). They describe the scene, before the curve. The zones in the interface are those of the finished photo (`include/raw_mono/zones.h`), a different scale:

| Exposure zone | Linear input | Description |
|------|-------------|-------------|
| 0    | 0.000       | Pure black |
| I    | 0.011       | Near-black, first hint of tone |
| II   | 0.023       | Deep shadows |
| III  | 0.045       | Shadow detail |
| IV   | 0.090       | Dark midtones |
| V    | 0.180       | Middle gray (18%) |
| VI   | 0.360       | Light midtones |
| VII  | 0.720       | Bright tones |
| VIII | 0.850       | Highlights |
| IX   | 0.950       | Near-white |
| X    | 1.000       | White |

### FilmPreset fields

```cpp
struct FilmPreset {
    std::string_view name;          // CLI/UI identifier (lowercase, hyphenated)
    std::string_view description;   // Short description for UI
    ToneCurve curve;                // The tone curve control points
    ParametricAdjust parametric;    // Region-based offsets (shadows/darks/lights/highlights)
    float contrast;                 // -1.0 to +1.0 (pivot at Zone V)
    float clarity;                  // -1.0 to +1.0 (local contrast / micro-contrast)
    float clarity_radius;           // Blur radius in pixels (typically 60.0)
    float black_point;              // Output floor (0 = true black, >0 = faded/lifted)
    float white_point;              // Output ceiling (1.0 = full white)
};
```

## Extracting curves from HaldCLUT files

For real film stock simulations, extract the tone curve from a HaldCLUT PNG file. This gives a data-driven starting point faithful to the stock's character.

### 1. Find HaldCLUT files

The `cedeber/hald-clut` GitHub repo has B&W film HaldCLUTs:

```
https://github.com/cedeber/hald-clut/tree/master/HaldCLUT/Film%20Simulation/Black%20and%20White/
```

Fujifilm simulations (Acros, etc.) are under:

```
https://github.com/cedeber/hald-clut/tree/master/HaldCLUT/Fujifilm%20XTrans%20III/
```

Download the PNG directly via raw.githubusercontent.com URL.

### 2. Run the extraction script

```bash
python3 scripts/extract_haldclut_curve.py /path/to/haldclut.png
```

The script:
- Extracts the neutral diagonal (R=G=B) from the 3D LUT
- Composes **linear → sRGB gamma → HaldCLUT** to produce values in our linear-input space
- Outputs a 15-point curve ready for `presets.h`
- Shows slope analysis to understand the curve character

Run multiple files for comparison:

```bash
python3 scripts/extract_haldclut_curve.py film_a.png film_b.png film_c.png
```

### 3. Interpret the HaldCLUT data

The raw HaldCLUT diagonal (sRGB→sRGB) reveals the **film character** independent of gamma:

- **Local slope < 1.0** = compression (darkening relative to input)
- **Local slope > 1.0** = expansion (brightening relative to input)
- Where the slope peaks tells you where the film concentrates its contrast

Example interpretation from the Acros HaldCLUT:
- sRGB 0.05–0.10: slope 0.36–0.51 (shadow compression — "soft shadows")
- sRGB 0.30–0.40: slope 1.58–1.75 (midtone expansion — "hard midtones")
- sRGB 0.80–0.90: slope 0.90–0.31 (highlight compression — shoulder)

### 4. Use HaldCLUT data as a starting point, not final values

The HaldCLUT-derived curve captures the film's character but may need adjustment because:

- HaldCLUTs are artistic approximations, not sensitometric data
- They were designed for already-processed sRGB images (the composition with gamma handles this, but subtle differences remain)
- Our pipeline is monochrome-only — colour film HaldCLUTs include desaturation which may affect the neutral diagonal slightly

Use the extracted data to understand the **shape** (where contrast concentrates, how shadows/highlights behave), then hand-tune the final values to produce a pleasing result in our pipeline.

## Designing artist-inspired presets

For presets based on a photographer's aesthetic (not a specific film stock), the process is:

1. **Research** the artist's printing technique, tonal preferences, and distinctive look
2. **Identify the key tonal traits** — shadow rendering, midtone contrast, highlight behavior
3. **Map traits to curve shape** — see the design vocabulary below
4. **Compare against existing presets** to ensure the new one is visually distinct

### Curve design vocabulary

| Desired trait | Curve technique |
|---|---|
| Deep/crushed blacks | Low output at Zone I–II (0.001–0.005) |
| Open/soft shadows | Higher output at Zone I–II (0.010–0.035) |
| Punchy midtones | Steep slope through Zone IV–VI |
| Even/smooth contrast | Moderate, consistent slope across zones |
| Highlight shoulder (rolloff) | Output at Zone X < 1.0 (e.g. 0.990) |
| Open highlights (no shoulder) | Output at Zone X = 1.0, gentle slope maintained |
| Luminous/soft highlights | Long gentle slope from Zone VII–X, output capped below 1.0 |
| Narrow midtone band | Steep shadow compression + steep highlight push, compressed middle |
| High-key bias | Inflection point shifted above Zone V |

### Preset personality levers beyond the curve

| Field | Effect |
|---|---|
| `clarity` | Micro-contrast / local contrast. 0.08–0.12 adds "dimensionality" and perceived sharpness. 0.0 for clean/smooth looks. |
| `contrast` | Global contrast around Zone V pivot. Usually 0.0 (let the curve provide contrast). |
| `black_point` | >0 lifts blacks for a faded/vintage look. 0.0 for true blacks. |
| `white_point` | <1.0 caps maximum brightness. Can simulate shoulder or luminous highlights. |

## Checklist for adding a new preset

1. Define `inline constexpr FilmPreset preset_name = { ... };` in `presets.h`
2. Add it to the `all_presets[]` array
3. Update the preset count assertion in `test/test_presets.cpp` (`num_presets == N`)
4. Build and run tests: `cmake --build build && ctest --test-dir build -LE slow`
5. Test visually in the preview GUI with `--preset name`

## Current presets (as of March 2025)

| Preset | Character | Zone I | Zone V | Zone X | Clarity |
|--------|-----------|--------|--------|--------|---------|
| flat | Maximum latitude | 0.020 | 0.400 | 1.000 | 0.0 |
| standard | Moderate contrast | 0.010 | 0.420 | 1.000 | 0.0 |
| l-mono-d | Deep blacks, dimensional | 0.003 | 0.390 | 1.000 | 0.10 |
| tri-x | S-curve, punchy mids, shoulder | 0.005 | 0.480 | 0.990 | 0.0 |
| acros | Soft shadows, hard midtones | 0.015 | 0.445 | 1.000 | 0.08 |
| hp5 | Soft, creamy, wide DR | 0.020 | 0.430 | 1.000 | 0.0 |
| tmax400 | Even contrast, open highlights | 0.010 | 0.400 | 1.000 | 0.0 |
| kenna | Ethereal, luminous, committed blacks | 0.002 | 0.330 | 0.978 | 0.0 |
| fan-ho | Cinematic noir, narrow midtone band | 0.001 | 0.305 | 1.000 | 0.05 |
| high-contrast | Moriyama-style extreme | 0.000 | 0.450 | 1.000 | 0.0 |
| redscale | Red to yellow tint, orange filter | 0.051 | 0.43 | 0.920 | 0.0 |

Shadow darkness: Moriyama > Fan Ho > Kenna > L-Mono-D > Tri-X > T-Max/Standard > Acros > HP5/Flat

Highlight behavior: Kenna (0.978 cap) < Tri-X (0.990 shoulder) < all others (1.000)
