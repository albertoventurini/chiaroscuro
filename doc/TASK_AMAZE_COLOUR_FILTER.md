# Task: Post-Fusion Colour Gain Map for Hybrid Modes

## Problem

The AMaZE-based hybrid fusion modes (`amaze-hybrid`, `amaze-hybrid-wavelet`)
compute `diff = direct_norm - amaze_norm` and inject genuine detail from the
diff back onto the AMaZE base.  This works correctly with `--filter neutral`
(the default), but **breaks with non-neutral virtual colour filters**.

### Root cause

`apply_colour_filter()` multiplies each Bayer pixel by a channel weight
(e.g. R×2.0, G×0.7, B×0.25 for red filter), creating a **2×2 spatially-
repeating modulation pattern** in the Bayer domain.  This modulation is at
the Nyquist frequency of the sensor grid.  When the `(direct - AMaZE)` diff
is decomposed into wavelet scales, this modulation **aliases into scales 2+**
as a staircase pattern on diagonal edges.  The scale-1 notch filter handles
the Nyquist component but cannot clean scales 2+.

### Failed approaches (see DEVLOG.md)

Three approaches were attempted and reverted:

1. **Neutral-space diff + filtered AMaZE base**: Tonal mismatch between diff
   and base leaked as false detail at colour boundaries.
2. **Matched filter weights on both paths**: Staircase artifact from
   Bayer-domain spatial modulation aliasing into wavelet scales 2+.
3. **Neutral everywhere + filtered base**: Noisier (no channel attenuation)
   and staircase persisted from neutral-diff/filtered-base mismatch.

### Key insight

A physical glass colour filter is **spectrally selective, not spatially
selective**.  It affects all spatial frequencies equally — the tonal effect
(sky darkening, etc.) has no frequency-dependent component.  Applying the
filter in the Bayer domain accidentally turns this tonal operation into a
spatial one via the CFA mosaic.  The correct approach is to **decouple the
colour filter from the spatial fusion entirely**.


## Solution: Post-Fusion Colour Gain Map

Instead of applying the colour filter in the Bayer domain before fusion,
apply it **after fusion** as a smooth, spatially-varying brightness
adjustment derived from the AMaZE RGB data.

### Algorithm

1. **Skip `apply_colour_filter()`** on `buf` for hybrid fusion modes.
   Both the direct readout and AMaZE path operate on neutral (WB-only) data.

2. **Factor `amaze_desaturate()`** into `amaze_demosaic()` (returns RGB) +
   `amaze_desaturate_rgb()` (RGB → mono).  This exposes the RGB intermediate.

3. **Compute a colour gain map** from the AMaZE RGB using filter weights:
   ```
   w_norm = {wr, wg, wb} / (wr + wg + wb)   // normalise to sum=1
   For each pixel (x,y):
     L_filtered = w_norm.r * R + w_norm.g * G + w_norm.b * B
     L_neutral  = (R + G + B) / 3
     gain(x,y)  = L_filtered / (L_neutral + epsilon)
   ```

4. **Run hybrid fusion** with neutral data on both paths.  This is the same
   regime as `--filter neutral`, which produces clean edges with no staircase.

5. **Apply the gain map** to the fusion result:
   ```
   result[i] *= gain[i]
   clamp to [0, white_level]
   ```

### Why this works

- **No Bayer-domain spatial modulation**: the colour filter never touches the
  Bayer data, so no 2×2 pattern, no staircase.
- **No tonal mismatch**: both paths are neutral, the diff is purely structural.
- **Physically correct**: a glass filter affects all spatial frequencies
  uniformly; a smooth multiplicative gain does exactly that.
- **The gain map is smooth**: derived from AMaZE's properly-demosaiced RGB,
  no CFA artifacts.

### Why previous approaches failed but this one doesn't

| Approach | Failure mode | Why gain map avoids it |
|----------|-------------|----------------------|
| Neutral diff + filtered base | Tonal mismatch at colour boundaries | Both paths neutral; gain applied uniformly after |
| Matched filter weights | Bayer-domain spatial modulation → staircase | No Bayer-domain filter at all |
| Neutral everywhere + filtered base | Neutral detail on filtered base → mismatch | Base is also neutral; filter applied multiplicatively to whole result |


## Detailed Design

### 1. Factor `amaze_desaturate()` into two steps

```cpp
// New struct for AMaZE RGB intermediate
struct AmazeRgbImage {
    std::vector<uint16_t> data;  // RGB interleaved: [i*3+0]=R, [i*3+1]=G, [i*3+2]=B
    int width = 0;
    int height = 0;
};

// Step 1: Demosaic only — returns full RGB image
AmazeRgbImage amaze_demosaic(const char* raw_path,
                              bool preserve_orientation = false);

// Step 2: Desaturate RGB to mono
// channel_weights: {R, G, B}, normalised internally. nullptr = Rec.709.
MonoImage amaze_desaturate_rgb(const AmazeRgbImage& rgb,
                                const float* channel_weights = nullptr);
```

`amaze_desaturate()` is reimplemented as:
```cpp
MonoImage amaze_desaturate(const char* raw_path, bool preserve_orientation) {
    auto rgb = amaze_demosaic(raw_path, preserve_orientation);
    return amaze_desaturate_rgb(rgb);
}
```

### 2. Gain map computation

Implemented as a free function in `amaze_desat.h/.cpp`:
```cpp
// Compute per-pixel colour gain from AMaZE RGB + filter weights.
// filter_weights: {R, G, B} (3 elements) — normalised internally so sum=1.
// Returns gain vector: 1.0 for neutral filter, varies for non-neutral.
std::vector<float> compute_colour_gain_map(
    const AmazeRgbImage& rgb,
    const float filter_weights[3],
    float epsilon = 1e-6f);
```

For neutral filter {1,1,1}: gain = 1.0 everywhere (no-op).
For red filter {2,0.7,0.25}: normalised to {0.678, 0.237, 0.085}.
- Pure red region: gain = 3 × 0.678 ≈ 2.03 (brighter)
- Pure blue region: gain = 3 × 0.085 ≈ 0.26 (darker)
- Neutral grey: gain = 1.0 (unchanged)

### 3. Modify hybrid fusion functions

Add `const float* channel_weights = nullptr` to both params structs.
`channel_weights` points to the 4-element `ColourFilter::weights` array
`{R, G, B, G2}`.  The gain map computation uses elements `[0]`, `[1]`, `[2]`
(R, G, B) and ignores G2.

When non-null:

1. Call `amaze_demosaic()` instead of `amaze_desaturate()`
2. Compute gain map from RGB + channel_weights[0..2]
3. Free the RGB intermediate immediately (≈97 MB for 4640×3472)
4. Call `amaze_desaturate_rgb()` with Rec.709 (nullptr) — preserving existing
   AMaZE base, identical to current neutral-filter behaviour
5. Run fusion as before (neutral direct + Rec.709 AMaZE)
6. Apply gain map post-fusion, clamp to [0, white_level]
7. The gain map (W×H floats) is freed after application

When null: existing `amaze_desaturate()` behaviour, no gain map.

**Critical invariant:** when `--filter neutral` is used with hybrid modes,
the gain map is all 1.0 and the AMaZE base is still Rec.709 — the output
must be **byte-identical** to the current (no channel_weights) code path.
This is the primary regression test.

### 4. Wire in `main.cpp`

```cpp
bool is_hybrid = (opts.fusion == Options::FusionMode::amaze_hybrid_wavelet
               || opts.fusion == Options::FusionMode::amaze_hybrid);

// Stage 6: only apply Bayer-domain filter for non-hybrid modes
if (!is_hybrid) {
    raw_mono::apply_colour_filter(buf, filter_weights);
}

// Pass filter weights to hybrid params
if (is_hybrid) {
    // ... set params.channel_weights = filter_weights;
}
```

Specific adjustments for hybrid modes:

- **`noise_aware.eff_gain[]`** (around line 1018 of current main.cpp):
  use `wb_gain[c]` only, NOT `wb_gain[c] * filter_weights[c]`.  The buf
  is neutral (no filter applied), so the noise model should reflect WB-only
  gains.

- **`auto_baseline`** (around line 1200 of current main.cpp): skip the
  `eff[c] *= filter_weights[c]` line.  The gain map doesn't inflate
  white_level, so there's no filter-induced exposure compensation needed.

- **Verbose output**: still print the filter name/weights for user info,
  but note that it's applied as a gain map (not Bayer-domain).


## White Level Handling

The gain map preserves brightness for neutral grey (gain=1.0) and only
adjusts coloured regions.  Unlike the Bayer-domain filter which inflates
white_level by max(filter_weight), the gain map does NOT inflate white_level.

- Output white_level stays at the neutral value (WB-only)
- Pixels brightened by the gain map (saturated dominant colour) clamp at
  white_level — equivalent to sensor saturation with a physical filter
- auto_baseline excludes filter weights for hybrid modes
- No JPEG darkness problem (the "average pixel" brightness is unchanged)


## Edge Cases

1. **Neutral filter {1,1,1}:** gain = 1.0 everywhere.  Result identical to
   current default (no behavioural change for the common case).

2. **Extreme weights (IR: {2.5, 0.5, 0.1}):** gain varies from 0.1 (pure
   blue) to 2.4 (pure red).  Bright saturated red regions may clip.

3. **Near-zero denominator:** L_neutral = (R+G+B)/3 can be near zero in
   very dark regions.  Epsilon guard (1e-6) prevents division by zero.
   In dark regions, absolute brightness is negligible anyway.

4. **Gain map memory:** Inside the hybrid function, the RGB intermediate
   (W×H×3 uint16_t ≈ 97 MB for 4640×3472) is allocated at the start,
   used to compute the gain map, then freed immediately (before wavelet
   decomposition).  The gain map itself (W×H floats ≈ 64 MB) persists
   until applied after fusion, then is freed.


## Existing Untracked Files

**`test/test_amaze_hybrid.cpp`** exists as an untracked file from a previous
(reverted) implementation attempt.  It references APIs that don't exist in the
current codebase (`params.channel_weights` on the old structs, the old factored
`amaze_demosaic()` / `amaze_desaturate_rgb()` signatures).  **Replace it
entirely** with tests for the new gain map approach.


## Testing

### Integration tests (test/test_amaze_hybrid.cpp, require TEST_RAW_FILE)

1. **`amaze_demosaic` + `amaze_desaturate_rgb` matches `amaze_desaturate`:**
   Factored API produces identical output to monolithic function.

2. **`amaze_desaturate_rgb` weight normalisation:**
   Proportional weights {2,1,0.5} and {4,2,1} produce identical output.

3. **Gain map for neutral filter is unity:**
   All gain values = 1.0 (within float tolerance).

4. **Gain map for red filter has expected range:**
   Mean gain ≈ 1.0, min < 0.5, max > 1.5.

5. **Hybrid wavelet with neutral filter: no behavioural change:**
   Output with channel_weights = neutral is identical to output without
   channel_weights (both use Rec.709 AMaZE, no gain map for neutral).

6. **Hybrid wavelet with red filter: valid output:**
   All pixels in [0, white_level], white_level is not inflated by filter.

7. **Neutral-space diff is smaller than filtered-space diff:**
   Confirms Bayer-domain filter modulation inflates the diff signal.

8. **Manual: no staircase with red filter:**
   Run full pipeline with `--filter red`, compare visually against neutral.


## Files Modified

| File | Change |
|------|--------|
| `include/raw_mono/amaze_desat.h` | Add `AmazeRgbImage`, `amaze_demosaic()`, `amaze_desaturate_rgb()`, `compute_colour_gain_map()` |
| `src/amaze_desat.cpp` | Implement factored functions, gain map computation |
| `include/raw_mono/amaze_hybrid_wavelet.h` | Add `channel_weights` to params |
| `src/amaze_hybrid_wavelet.cpp` | Gain map logic when channel_weights provided |
| `include/raw_mono/amaze_hybrid.h` | Add `channel_weights` to params |
| `src/amaze_hybrid.cpp` | Gain map logic when channel_weights provided |
| `src/main.cpp` | Skip Bayer filter for hybrid modes, wire channel_weights, adjust noise_aware and auto_baseline |
| `test/test_amaze_hybrid.cpp` | Integration tests 1-8 |
| `CMakeLists.txt` | Add `test_amaze_hybrid` target |
