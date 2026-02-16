# Task: Increase colour filter strength for hybrid fusion modes

## Context

With the gain-map-before-denoise approach (2026-02-16), the red filter's tonal
effect is noticeably weaker than the previous Bayer-domain filter approach (v2).
Metrics confirm: v6 has 16% higher mean gradient vs neutral, while v2 had ~2×.
The v2 effect was partly from CFA artifacts (oversharpening), but the stronger
tonal contrast was desirable.

The gain map formula is:

```
l_filtered = (w_R*R + w_G*G + w_B*B) / (w_R + w_G + w_B)
l_neutral  = (R + G + B) / 3
gain       = l_filtered / (l_neutral + epsilon)
```

This produces gains close to 1.0 for most natural-scene pixels (mean ~1.07 for
red filter on test image). Two options to increase the effect:

## Option A: Power curve (strength knob)

Raise the gain to a configurable power:

```
gain = (l_filtered / (l_neutral + epsilon)) ^ power
```

- power=1.0: current behaviour
- power=1.5: moderate boost (gain 1.2 → 1.31, gain 0.8 → 0.72)
- power=2.0: strong boost (gain 1.2 → 1.44, gain 0.8 → 0.64)

**Pros**: Simple, predictable, tuneable with a single parameter.
**Cons**: Amplifies the gain map uniformly — doesn't change which colours are
affected, just by how much. May amplify noise in the gain map at high powers.

CLI: `--filter-strength 1.5` (default 1.0).

## Option B: Rec.709 neutral reference

Change the denominator from equal-weight to Rec.709 luminance:

```
l_neutral = 0.2126*R + 0.7152*G + 0.0722*B
```

This shifts the baseline: Rec.709 weights green at 0.72, so green-dominated
regions get a much lower gain (stronger attenuation) while red gets a bigger
boost. Concrete example with red filter {2.0, 0.7, 0.25}:

| Pixel colour | Equal-weight gain | Rec.709 gain |
|-------------|-------------------|--------------|
| Pure red    | 2.03              | 3.19         |
| Pure green  | 0.71              | 0.33         |
| Pure blue   | 0.26              | 1.18         |
| Neutral     | 1.00              | 1.00         |

**Pros**: Changes the tonal *character* of the filter, not just strength. More
physically meaningful — Rec.709 better represents perceived luminance.
**Cons**: Less predictable, harder to control. Blue channel behaviour inverts
(gain > 1 instead of < 1). May produce unexpected results with non-red filters.

## Option C: Combine both

Use Rec.709 as the neutral reference AND a power curve for fine-tuning. This
gives both a different filter personality and a strength knob.

## Recommendation

Start with Option A (power curve). It's the simplest to implement and gives
users a single knob to control filter strength. The equal-weight neutral
reference is more stable and predictable. Option B can be explored later if
the tonal character needs to change.

## Implementation

1. Add `float filter_strength = 1.0f` to the gain map computation
2. After computing `gain[i]`, apply `gain[i] = std::pow(gain[i], strength)`
3. Add `--filter-strength` CLI option
4. Pass through pipeline_runner to `compute_colour_gain_map()`
