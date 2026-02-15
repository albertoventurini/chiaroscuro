# Task: Auto-Exposure for JPEG Output

## Problem

The JPEG pipeline applies the Hable filmic tone curve assuming the image data
fills `[0, white_level]`, where `white_level` is the sensor's theoretical
maximum (e.g. 16383 for 14-bit Fujifilm, 4095 for 12-bit Olympus). In practice,
no scene fills this range — especially low-DR scenes like hazy landscapes. The
result is flat, low-contrast output with everything compressed into a narrow
band of mid-grays.

**Example:** DSCF3268 (Fujifilm, 14-bit, hazy mountain landscape). Scene data
peaks around 5000 out of 16383 — only the lower third of the tone curve's input
range is used. Highlights never reach white; shadows are lifted to mid-gray.

This is an exposure problem, not a tone curve problem. The scene data needs to
be scaled to fill the tone curve's expected input range before the curve is
applied.

## Goal

Add automatic exposure compensation before tone mapping that:

1. Analyses the image histogram in log2 space (zones) to determine where the
   data actually lives
2. Assigns zones to the scene data and computes the gain needed to align them
   with the display range
3. Adapts contrast to the scene's dynamic range (low-DR scenes get N+ contrast
   push, high-DR scenes get N- pull)
4. Limits the correction: never darkens, caps at +4 EV
5. Works well as a default for diverse scenes without user intervention
6. Can be overridden with `--exposure <EV>` for manual control

## Background: Zone-Based Framing

The Zone System divides the tonal range into 11 zones (0-X), each one stop
apart in log2 space. Zone V = middle gray (18% reflectance). Every pixel in the
scene has a natural zone based on its brightness relative to some reference
point:

```
zone(pixel) = log2(pixel / reference) + 5
```

Where `reference` is the luminance that should become Zone V (middle gray).

Auto-exposure is: **find the right reference point** so that the scene's zones
align with the display's zones. The tone curve then renders each zone to an
appropriate display brightness (Zone 0 → black, Zone V → 18% gray, Zone X →
white, with S-curve compression at the extremes).

## Algorithm

Operates on the MonoImage (scene-referred, linear float, `[0, white_level]`,
defined in `include/raw_mono/bayer_to_mono.h`) before tone mapping.

### Step 1: Build log2 histogram

Convert image data to log2 space and build a histogram. Pixels at or below
zero are excluded (set a floor at `epsilon = 1.0f` to avoid `log2(0)`).

```
log_value = log2(max(pixel, 1.0f))
```

Use 65536 bins spanning `[0, log2(white_level)]`. This gives uniform
resolution per stop — each bin covers the same fractional brightness change,
which is perceptually correct.

### Step 2: Measure the scene in zones

From the log2 histogram, compute:

- **Percentiles in log2 space**: Walk inward from each end to find:
  - `p_low` = 0.5th percentile (robust black point, ignoring sensor noise/stuck pixels)
  - `p_high` = 99.5th percentile (robust white point, ignoring specular highlights)
- **Scene dynamic range**: `scene_dr = p_high - p_low` (in stops)
- **Geometric mean**: `geo_mean = exp2(mean_of_log2_values)` — the central
  tendency in log space. This is the scene's natural Zone V candidate.

The geometric mean is more robust than the arithmetic mean for photographic
data because it is the median in log space, less sensitive to extreme pixels.

### Step 3: Assign zones and compute gain

**Zone V placement:** Map the geometric mean to 18% of `white_level`:

```
target_zone_v = 0.18f * white_level
gain_for_zone_v = target_zone_v / geo_mean
exposure_ev = log2(gain_for_zone_v)
```

**Highlight protection:** Don't push the 99.5th percentile above `white_level`:

```
p_high_linear = exp2(p_high)   // convert back from log2
highlight_gain = white_level / p_high_linear
highlight_ev = log2(highlight_gain)
```

**Final gain** — take the most conservative of three limits:

```
exposure_ev = min(exposure_ev, highlight_ev)     // don't clip highlights
exposure_ev = clamp(exposure_ev, 0.0f, 4.0f)     // never darken, cap at +4 EV
gain = exp2(exposure_ev)
```

The never-darken floor (`0.0 EV`, gain >= 1.0) means:
- Well-exposed images (geo_mean already above 18%) → no change
- Over-exposed images → no change (the tone curve's shoulder handles them)
- Under-exposed images → boosted to fill the curve's input range

The +4 EV cap (16x gain) prevents extreme corrections on very dark scenes
(night photography). The highlight protection limit prevents clipping the
brightest meaningful content after the gain.

**Compute zone placements** (for verbose output and future zone UI):

After computing the final gain, record where each zone falls in the scene:
```
zone_v   = target_zone_v / gain    // scene value that becomes Zone V
zone_iii = zone_v / 4.0f           // 2 stops below Zone V
zone_vii = zone_v * 4.0f           // 2 stops above Zone V
// etc. for other zones
```

These are the scene-referred pixel values that will land on each zone after
gain + tone curve. For now they are diagnostic; in the future they become the
default control points for the zone picker UI (see
`doc/IDEA_ZONE_SYSTEM_TONE_MAPPING.md`).

### Step 4: Contrast adaptation (N+/N- development)

The scene's dynamic range determines how much contrast to add. In the Zone
System, a photographer uses N+ push development for low-DR scenes and N- pull
for high-DR scenes. We do the same via the `contrast` parameter of
`apply_tone_curve()`, which applies a sigmoid S-curve.

```
target_dr = 7.0f                   // "normal" scene: ~7 stops
contrast = clamp((target_dr - scene_dr) * scale, -0.5f, 0.5f)
```

- `scene_dr < target_dr` → positive contrast (N+ push): steeper midtones
- `scene_dr > target_dr` → negative contrast (N- pull): flatter midtones
- `scene_dr ≈ target_dr` → near-zero contrast: no change

**Guard:** If `scene_dr < 1.0` (near-constant image, e.g. synthetic test data),
skip contrast adaptation (set `contrast = 0`). There is no tonal variation to
enhance.

**Tuning `target_dr` and `scale`:** These are the two constants that control
contrast adaptation. Start with `target_dr = 7.0` (a typical outdoor scene
spans ~7 stops of useful range) and `scale = 0.1` (so a 2-stop DR deficit
gives +0.2 contrast). These will need visual tuning against a variety of
images. The implementer should reference RawTherapee's `getAutoExp()` in
`rtengine/improcfun.cc` (search for `ospread` and the octile computation near
line 5421) for a more sophisticated approach using weighted octile spreads
rather than raw percentile DR. Adapt as needed for our monochrome single-
channel case.

### Step 5: Compute black point

The `black_point` parameter of `apply_tone_curve()` controls the output floor
in display-referred `[0, 1]` space. With auto-exposure, we want near-black
scene pixels to map to display black, not lifted gray.

```
// Scene value at the 0.5th percentile, after gain
black_scene = exp2(p_low) * gain

// What the tone curve would map this to (approximate: linear fraction of range)
// The exact value depends on the Hable curve shape, but for the default curve,
// values below ~1% of white_level map to the toe region near 0.
// A simple approach: set black_point = 0 (true black). The tone curve's toe
// already maps very dark pixels to near-black.
black_point = 0.0f
```

For the initial implementation, `black_point = 0.0f` is correct — the gain
ensures the scene's shadows reach the tone curve's toe, which maps them to
near-black naturally. A nonzero `black_point` is for creative "faded/lifted
blacks" effects, not auto-exposure.

### Step 6: Apply exposure gain

```cpp
void apply_exposure(MonoImage& img, float gain) {
    if (gain == 1.0f) return;  // no-op fast path
    const float wl = img.white_level;
    for (float& px : img.data)
        px = std::min(px * gain, wl);
}
```

After this, the data fills more of `[0, white_level]` and the tone curve
operates in its intended range.

## Interaction with Existing Pipeline

The auto-exposure step inserts in `write_jpeg_output()` in
`src/pipeline_runner.cpp` (line 42), before the tone curve:

```
Current:
    ToneCurve tc;
    apply_tone_curve(mono, tc);

Proposed:
    AutoExposure ae = compute_auto_exposure(mono);
    apply_exposure(mono, ae.gain);
    ToneCurve tc;
    apply_tone_curve(mono, tc, ae.black_point, 1.0f, ae.contrast);
```

The `ToneCurve` struct and `apply_tone_curve()` are defined in
`include/raw_mono/jpeg_pipeline.h`. The signature already accepts
`black_point`, `white_point`, and `contrast` as optional parameters (currently
called with defaults).

Auto-exposure affects JPEG output only. DNG output is unmodified (the DNG
`BaselineExposure` metadata already exists for this purpose).

Note: there are two code paths that call `write_jpeg_output()` in
`pipeline_runner.cpp` — one for AMaZE-only mode and one for all other fusion
modes. Both call the same function, so the modification is in one place.

**This changes default `--jpeg` behavior.** Existing JPEG output will look
different (better) after this change. Use `--no-auto-exposure` for the old
behavior.

## API Design

### New header: `include/raw_mono/auto_exposure.h`

```cpp
#include "raw_mono/bayer_to_mono.h"  // MonoImage

namespace raw_mono {

struct AutoExposure {
    float exposure_ev = 0.0f;   // Exposure compensation in EV (>=0)
    float gain        = 1.0f;   // Linear gain (2^exposure_ev, >=1.0)
    float black_point = 0.0f;   // Display black for tone curve [0,1]
    float contrast    = 0.0f;   // Scene-adapted contrast [-0.5, +0.5]
    float scene_dr    = 0.0f;   // Measured scene dynamic range (stops)

    // Zone placements: scene-referred pixel values that land on each zone
    // after gain + tone curve. Diagnostic for now; future zone UI controls.
    float zone_ii     = 0.0f;
    float zone_iii    = 0.0f;
    float zone_v      = 0.0f;   // = geometric mean (before gain)
    float zone_vii    = 0.0f;
    float zone_viii   = 0.0f;
};

// Analyse image histogram and compute auto-exposure parameters.
AutoExposure compute_auto_exposure(const MonoImage& img);

// Apply exposure gain to scene-referred image data.
// Multiplies all pixels by gain, clamps to [0, white_level].
// No-op when gain == 1.0.
void apply_exposure(MonoImage& img, float gain);

} // namespace raw_mono
```

### CLI options (add to `src/cli_options.h` and parse in `src/cli_parser.cpp`)

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--exposure <EV>` | float | auto | Manual exposure in EV. Disables auto. |
| `--no-auto-exposure` | bool | false | Disable auto-exposure entirely |

When `--exposure` is given, skip histogram analysis and use
`gain = max(exp2(exposure_ev), 1.0f)` (still respect the never-darken floor
unless a negative value is explicitly provided — in which case honour it, as
the user is being deliberate).

When `--no-auto-exposure` is given, the tone curve receives unmodified data
(current behaviour, for A-B testing and backwards compatibility).

## Integration into `write_jpeg_output()`

```cpp
static void write_jpeg_output(raw_mono::MonoImage& mono,
                              const std::vector<float>& gain_map,
                              const Options& opts,
                              const char* out_path,
                              const char* src_path)
{
    // ── Auto-exposure (JPEG only — DNG uses BaselineExposure metadata) ──
    float contrast = 0.0f;
    float black_point = 0.0f;
    if (opts.has_manual_exposure) {
        raw_mono::apply_exposure(mono, std::pow(2.0f, opts.exposure_ev));
    } else if (!opts.no_auto_exposure) {
        auto ae = raw_mono::compute_auto_exposure(mono);
        raw_mono::apply_exposure(mono, ae.gain);
        contrast = ae.contrast;
        black_point = ae.black_point;
        if (opts.verbose)
            std::printf("Auto-exposure: %+.2f EV (gain %.2f), "
                        "scene DR %.1f stops, contrast %+.2f\n"
                        "  Zone V at %.0f, Zone III at %.0f, "
                        "Zone VII at %.0f\n",
                        ae.exposure_ev, ae.gain, ae.scene_dr,
                        ae.contrast, ae.zone_v, ae.zone_iii,
                        ae.zone_vii);
    }

    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(mono, tc, black_point, 1.0f, contrast);

    // ... gain map, clarity, sRGB gamma, JPEG write as before ...
}
```

## Testing

Tests use the project's lightweight framework: `RUN_TEST(fn)` + `ASSERT(cond)`
macros, no external dependency. See `test/test_jpeg_pipeline.cpp` for the
pattern (make_flat/make_ramp helpers, RUN_TEST macro, assert + counter).

### Unit tests (`test/test_auto_exposure.cpp`)

1. **Image at 18% of white_level (flat):** All pixels at `0.18 * white_level`.
   Geometric mean = 0.18 * WL. Gain should be ~1.0 (already at Zone V).

2. **Under-exposed image:** All pixels at 5% of white_level. Gain should be
   `0.18 / 0.05 = 3.6` (+1.85 EV). Check that gain > 1 and exposure_ev > 0.

3. **Well-exposed full-range image:** Ramp from 0 to white_level. Geometric
   mean ≈ 0.37 * WL (which is above 18%). Gain should be 1.0 (never-darken
   floor). No over-darkening.

4. **Over-exposed image:** All pixels at 80% of white_level. Mean-based gain
   would be 0.225 (darken). But never-darken floor → gain = 1.0.

5. **Low-DR image:** Data in [40%, 60%] of white_level. `scene_dr < 1 stop`.
   Should get positive contrast (N+ push), but guarded: since DR < 1.0 stop,
   contrast should be 0 (guard kicks in).

6. **Moderate low-DR image:** Data in [10%, 50%] of white_level.
   `scene_dr ≈ 2.3 stops`. Should get positive contrast.

7. **High-DR image:** Data spanning [1%, 99%] of white_level.
   `scene_dr ≈ 6.6 stops`. Contrast should be near zero or slightly positive.

8. **Night scene (highlight protection):** Most pixels at 1-2% of WL, 99.5th
   percentile at 12% of WL. Mean-based gain would be ~12x (+3.6 EV).
   Highlight protection limits to `1.0/0.12 ≈ 8.3x` (+3.1 EV). Verify
   highlight protection is the active limit.

9. **Extreme dark scene (gain cap):** All pixels below 1% of WL.
   Computed gain would exceed +4 EV. Verify clamped to +4 EV (16x).

10. **Manual override:** `--exposure +1.0` should produce gain = 2.0 regardless
    of histogram content.

### Integration test

Process `test/samples/olympus_em10.ORF` with `--jpeg` output. Verify:
- Auto-exposure reports reasonable values (0 to +2 EV typically)
- Output JPEG has wider histogram spread than `--no-auto-exposure`
- Visual comparison shows improved contrast

### Regression test

Process with `--no-auto-exposure` and verify output matches current JPEG output
exactly (bit-identical).

## Implementation Checklist

- [ ] Create `include/raw_mono/auto_exposure.h` with `AutoExposure` struct and
      function declarations
- [ ] Implement `compute_auto_exposure()` and `apply_exposure()` in
      `src/auto_exposure.cpp`
- [ ] Add `--exposure` and `--no-auto-exposure` CLI options to
      `src/cli_options.h` and `src/cli_parser.cpp`
- [ ] Integrate into `write_jpeg_output()` in `src/pipeline_runner.cpp`
- [ ] Add verbose output showing zone placements and scene DR
- [ ] Write unit tests in `test/test_auto_exposure.cpp`
- [ ] Add to CMakeLists.txt (source file, test executable)
- [ ] Integration test with sample RAW files
- [ ] Update PLAN.md

## References

- RawTherapee `getAutoExp()`: `rtengine/improcfun.cc` (search for `getAutoExp`,
  around line 5421). Key sections: octile computation, `ospread` weighted
  average, dual-estimate exposure blending, highlight compression. Adapt the
  octile weight array and target spread for our monochrome single-channel case.
- Reinhard et al. (2002). "Photographic Tone Reproduction for Digital Images."
  Geometric mean as log-average luminance, key-value mapping to middle gray.
- `doc/IDEA_ZONE_SYSTEM_TONE_MAPPING.md` — future zone-based UI direction.
