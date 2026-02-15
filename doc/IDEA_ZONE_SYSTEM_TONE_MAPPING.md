# Idea: Zone System Tone Mapping for Monochrome

## Summary

Replace raw-mono's current fixed-parameter tone mapper with a zone-system-based
approach. The auto-exposure algorithm computes initial zone placements from the
image histogram. A future GUI lets the user override placements by clicking on
image regions — "this rock should be Zone III," "this cloud should be Zone VII" —
producing a tone curve that speaks the photographer's language instead of
abstract slider parameters.

This is a natural fit for a monochrome-only pipeline. No mainstream RAW developer
exposes a zone-based interface; they all use sliders and curves. A zone picker
would differentiate raw-mono from everything else and directly match how B&W
photographers have thought about tonality since Ansel Adams.

## Concepts

### Scene-Referred vs Display-Referred

**Scene-referred** data represents actual light intensities from the real world.
After RAW import and black subtraction, pixel values are linear floats where 2x
the value means 2x the physical light. A sunlit cloud might register 15,000 and
a dark shadow 200. The numbers refer to the scene.

**Display-referred** data represents what the screen should emit. A JPEG encodes
0-255, mapping to the monitor's black-to-peak-white range (~9 stops on a typical
display). The numbers refer to what the display should do.

The fundamental problem: real scenes span 12-20+ stops; displays have 8-10. The
**tone mapper** is the nonlinear function that compresses scene luminance into
display luminance, preserving the perceptual impression of the scene.

### The Zone System

Ansel Adams' Zone System divides the tonal range into 11 zones (0-X), each one
stop apart:

| Zone | Print quality              | Photographic meaning              |
|------|----------------------------|-----------------------------------|
| 0    | Pure black                 | Maximum black of the paper        |
| I    | Near black                 | Slight tonality, no texture       |
| II   | Darkest texture            | First hint of detail in shadows   |
| III  | Dark with detail           | Dark foliage, shadowed stone      |
| IV   | Average dark               | Dark foliage, landscape shadow    |
| V    | **Middle gray (18%)**      | **The meter target, the anchor**  |
| VI   | Average light              | Light skin, light stone           |
| VII  | Light with detail          | Very light skin, bright surfaces  |
| VIII | Lightest texture           | Snow with texture, bright clouds  |
| IX   | Near white                 | Slight tonality, no texture       |
| X    | Pure white                 | Paper white                       |

The Zone System separates two decisions:

1. **Exposure (placement):** The photographer meters a specific subject and
   decides what zone it should fall on. "I want this shadow wall on Zone III."
   This determines the overall exposure — every other luminance shifts
   accordingly (one stop brighter = one zone higher).

2. **Development (contrast):** The photographer adjusts film development time to
   control how many stops of scene range fit between Zone 0 and Zone X.
   - **N** = normal development (~7 stops of scene range maps well)
   - **N+1** = push: develop longer, increasing contrast. Highlights get denser
     on the negative; shadows barely change (they're on the flat toe of the
     film's characteristic curve). Use for low-DR scenes (fog, overcast).
   - **N+2** = push 2 stops: even more contrast expansion.
   - **N-1** = pull: develop less, decreasing contrast. Compresses a wide-DR
     scene to fit the paper. Use for high-contrast scenes (sun + deep shadow).

   The mantra: **"Expose for the shadows, develop for the highlights."** Exposure
   places the shadows where you want texture; development controls how far the
   highlights separate from them.

### Tone Mappers and the Zone System

A tone mapper corresponds to the **development + paper grade** half of the Zone
System. It defines the S-shaped curve that compresses scene dynamic range into
display range — where contrast is concentrated, how shadows roll off, how
highlights compress. Hable filmic, darktable's filmic, AgX, sigmoid — these are
all different "development" strategies.

But a tone mapper does NOT decide where the scene data lands on its input axis.
That is a separate, prior decision: **exposure**. If the scene data only occupies
25% of the tone mapper's expected input range (because no auto-exposure was
applied), the output will be flat regardless of how good the curve shape is. The
curve is sitting there waiting, but the data never reaches the parts where the
contrast lives.

| Step | Zone System          | Digital equivalent                           |
|------|----------------------|----------------------------------------------|
| 1    | Exposure (placement) | Auto-exposure: scale data to hit the pivot    |
| 2    | Development (N+/N-)  | Tone curve shape: contrast adaptation         |

### The Current Problem

raw-mono's current JPEG pipeline applies the Hable filmic tone curve with fixed
default parameters and no auto-exposure. The curve maps `[0, white_level]` to
`[0, 1]`, where `white_level` is the sensor's theoretical maximum (e.g. 16383
for 14-bit). But most scenes don't fill that range.

For a hazy mountain landscape (DSCF3268, Fujifilm 14-bit): the actual data might
peak around 5000 out of 16383. The tone curve's midtone contrast is centred
around 8000, its highlight rolloff above 12000. The data never gets there —
everything lands in the gentle toe region, producing uniformly mid-gray output.

This is a step 1 (exposure) problem, not a step 2 (curve shape) problem. Any
tone mapper — Hable, AgX, filmic — would produce flat output with this input.

### Auto-Exposure Approaches

How existing tools solve step 1:

**darktable filmic:** Uses actual min/max pixel values to set black/white
exposure points in EV relative to middle gray (18.45%). Noise-sensitive on the
black end.

**RawTherapee Auto Levels:** The most sophisticated heuristic approach. Builds a
histogram, computes octiles (8 quantiles in log space), then blends two exposure
estimates: (1) mean-to-midgray and (2) top-of-histogram-to-clip. Also derives
contrast from octile spread and highlight compression from headroom. This is
closest to the Zone System's "expose for shadows, develop for highlights."

**Lightroom Auto Tone (post-2017):** ML-based — a CNN predicts 8 slider values
from image features. Requires training data; not practical for us.

**Game engines / Reinhard:** Trim outlier percentiles, compute geometric mean of
the rest, set `exposure = 0.18 / geometric_mean`. Simple, robust.

### AgX and Monochrome

darktable 5.4 introduced AgX (from Troy Sobotka's work for Blender) as the
default tone mapper. Its core innovation is the **primaries rotation** — a matrix
transform applied before and after the per-channel sigmoid curve that controls
highlight hue shifts (the "Notorious 6" problem). Community reception has been
very positive.

For monochrome, AgX's innovation is irrelevant: we have one channel, no hues to
shift, no primaries to rotate. What remains after stripping the colour handling
is a parametric sigmoid with adjustable toe/shoulder power and a pivot point —
a nice curve, but not fundamentally different from other well-parameterised
S-curves.

## The Vision: Zone-Based Tone Mapping

### Core Idea

Instead of (or in addition to) exposing abstract S-curve parameters, let the
user define the tone mapping by placing zones on the image. Each zone placement
is a constraint: "this scene luminance should map to this display brightness."
The tone curve is derived from the zone placements via monotonic spline
interpolation.

### Zone Placements as Curve Control Points

Each zone placement is an (input, output) pair:
- **Input:** the scene-referred pixel value at the clicked location
- **Output:** the display brightness defined by the zone (Zone V = 18% linear,
  each zone is one stop apart)

With N zone placements, fit a **monotonic spline** (e.g. Fritsch-Carlson) that
interpolates all points. The monotonicity constraint ensures brighter scene
values always produce brighter display values. This spline IS the tone curve — it
replaces the Hable formula entirely.

### Controllable Zones

The zones a B&W photographer typically needs to control:

| Zone  | Meaning            | Role in curve                        |
|-------|--------------------|--------------------------------------|
| 0     | Pure black         | Fixed at display black               |
| II    | Darkest texture    | Shadow limit — controls toe depth    |
| III   | Dark with detail   | Shadow character                     |
| V     | Middle gray        | The anchor — exposure                |
| VII   | Light with detail  | Highlight character                  |
| VIII  | Lightest texture   | Highlight limit — controls shoulder  |
| X     | Pure white         | Fixed at display white               |

That's 5 user-controllable points plus 2 fixed endpoints — enough to fully shape
the curve. Each point has concrete photographic meaning. More zones could be
exposed for advanced users, but these 5 cover the key tonal decisions.

### Workflow

1. **Auto-exposure** analyses the histogram and computes initial zone
   placements (RawTherapee-style heuristics). This is the default — the image
   looks good with no user interaction.
2. The user opens the **zone picker** and sees the image with zone placements
   overlaid.
3. **Click on a dark rock, assign Zone III** — the spline adjusts, shadows
   deepen.
4. **Click on a cloud, assign Zone VII** — the spline adjusts, highlights
   brighten.
5. **Click on a wall, assign Zone V** — the midpoint shifts, overall exposure
   changes.
6. The tone curve (monotonic spline) recomputes in real time after each click.
7. Additional zone placements refine the curve further. Removing a placement
   relaxes the constraint.

### Relationship to S-Curves

The zone system and S-curve parameters are not competing approaches — they are
two interfaces to the same underlying math:

- **S-curve interface:** "Set toe_strength to 0.7 and shoulder_length to 0.3."
  Abstract, hard to relate to the image.
- **Zone interface:** "Make this shadow Zone III and that highlight Zone VII."
  Grounded in image content, speaks the photographer's language.

Both produce a tone mapping function. The zone interface is more intuitive for
photographers; the S-curve gives direct parametric control for those who prefer
it. Both could coexist: zone placements produce a spline, which could also be
displayed as a traditional curves editor for fine-tuning.

### Why This Matters for Monochrome

In colour photography, colour contrast can partially compensate for flat
tonality. In monochrome, the tone curve IS the image — there is nothing else.
The distribution of grays from black to white is the entire visual language.

This makes monochrome photography uniquely suited to zone-based thinking:
- Every tonal decision is a luminance decision (no hue/saturation distractions)
- The Zone System was designed for B&W; the concepts map perfectly
- Monochrome photographers already think in zones, even if their tools don't
  support it

A monochrome RAW developer with a zone picker would be the first tool to fully
close the gap between Ansel Adams' darkroom workflow and digital processing.

## Implementation Path

1. **Phase 1 (now): Auto-exposure with contrast adaptation.**
   Histogram analysis → zone placements → tone curve parameters.
   See `doc/TASK_AUTO_EXPOSURE.md`.

2. **Phase 2 (future): Zone-based spline tone mapper.**
   Replace the Hable formula with a monotonic spline. The auto-exposure
   algorithm produces the default control points. CLI flags allow manual zone
   specification (e.g. `--zone III=1200 --zone VII=12000`).

3. **Phase 3 (future): GUI zone picker.**
   Interactive preview with click-to-place-zone workflow. Real-time spline
   recomputation. Traditional curves editor as secondary view. Zone overlay
   visualisation (false-colour zone map).

## References

- Adams, A. (1981). *The Negative.* New York Graphic Society.
- Adams, A. (1983). *The Print.* New York Graphic Society.
- Reinhard, E. et al. (2002). "Photographic Tone Reproduction for Digital
  Images." ACM SIGGRAPH.
- Sobotka, T. AgX display rendering transform. github.com/sobotka/AgX
- Fritsch, F. N. & Carlson, R. E. (1980). "Monotone Piecewise Cubic
  Interpolation." SIAM J. Numer. Anal.
- RawTherapee `getAutoExp()` in `rtengine/improcfun.cc`.
- darktable filmic RGB and AgX modules.
