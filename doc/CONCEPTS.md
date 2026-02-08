# Concepts

Technical explanations of the key ideas behind raw-mono's processing pipeline.


## White Balance Multipliers

White balance (WB) multipliers are numbers the camera records that describe how
much each colour filter transmits relative to the others under the current
lighting. They're called "white balance" because their original purpose in
colour photography is to make white objects render as neutral white (equal
R=G=B).

For example, the Olympus E-M10 under its shooting conditions recorded:

```
cam_mul:  R=1.9062  G=1.0000  B=1.8672  G2=1.0000
```

This means: "the red filter passed about half as much light as green, and blue
was similar to red. To equalise them, multiply R by 1.91 and B by 1.87."

**Why we reuse them for monochrome:** We don't care about colour -- but we do
care that the R, G, B filters have different transmittance. That transmittance
mismatch is exactly what the WB multipliers encode. They are, in effect,
per-channel gain correction factors that make all four Bayer channels respond
equally to neutral light. That's precisely what channel normalisation needs.

So "WB multipliers" is a bit of a misnomer in our context. We're not balancing
white -- we're **equalising channel sensitivity**. We just happen to use the
same numbers because they encode the same physical property (relative filter
transmittance under a given illuminant).

The camera provides two sets:

- **`cam_mul`** -- measured at the scene's actual lighting (as-shot WB).
- **`pre_mul`** -- precomputed for daylight (a fixed reference).

Either works for our purposes. They produce slightly different tonal rendering
because the relative filter transmittance changes with the spectrum of the
illuminant (tungsten light has more red than daylight, so the correction factors
differ).


## Channel Normalisation

### The problem

A Bayer sensor has colour filters over each pixel: R, G, G, B in a 2x2 pattern.
These filters have different transmittance -- the green filter lets through more
light than red, and red more than blue (or vice versa, depending on illuminant).
So even under perfectly uniform neutral light, the four channels produce
**different raw values**:

```
Scene: uniform 18% grey card, daylight

  R=1200   G=2300   R=1200   G=2300
  G2=2300  B=1400   G2=2300  B=1400
  R=1200   G=2300   R=1200   G=2300
  G2=2300  B=1400   G2=2300  B=1400
```

If we naively read these out as a monochrome image (which is what the
Bayer-to-mono stage does), a flat grey wall would show a **visible checkerboard
pattern** -- green pixels bright, red and blue pixels dark. That's not
monochrome, that's a Bayer grid artifact.

### What normalisation does

Channel normalisation applies a per-channel gain so that neutral scenes produce
**equal values across all channels**. The camera already knows these gains --
they're the white balance multipliers (`cam_mul[]`). For example, with the
Olympus E-M10:

```
cam_mul:  R=1.9062  G=1.0000  B=1.8672  G2=1.0000
```

This means: "to make a neutral grey equal across channels, multiply R by 1.9062
and B by 1.8672 relative to G." After applying these:

```
  R*1.91   G*1.00   R*1.91   G*1.00       2292  2300  2292  2300
  G2*1.00  B*1.87   G2*1.00  B*1.87  ->   2300  2618  2300  2618
```

Now neutral areas are nearly flat -- the checkerboard is gone. The remaining
differences (R~2292 vs G=2300 vs B~2618) are small and reflect the spectral
content of the actual light, not the filter transmittance mismatch.

### Why "normalise so minimum = 1.0"?

The raw multipliers `{1.91, 1.00, 1.87, 1.00}` already have a minimum of 1.0
(green). We divide all by the minimum so the lowest-gain channel stays at its
original value (no amplification = no extra noise), and the others are boosted
up to match:

```
norm_mul = cam_mul / min(cam_mul)
         = {1.91, 1.00, 1.87, 1.00} / 1.00
         = {1.91, 1.00, 1.87, 1.00}    (already normalised in this case)
```

If instead `cam_mul` were `{3.82, 2.00, 3.74, 2.00}`, dividing by 2.0 gives
`{1.91, 1.00, 1.87, 1.00}` -- same ratios, no unnecessary scaling.

The alternative `green` method always divides by the green multiplier
specifically, which is conventional in colour pipelines but can amplify noise if
green isn't the minimum channel.

### What about coloured subjects?

After normalisation, a **neutral** scene is flat. But a **red** subject will
still produce higher values under the R filter than under G or B -- that's real
spectral information about the scene. This is exactly what makes the virtual
colour filter stage work: by weighting channels differently, you control how
colours map to grey tones, just like a glass filter on B&W film.

### The noise trade-off

The downside: boosting a channel by 1.91x also boosts its noise by 1.91x. After
mono conversion, red pixels carry ~2x the noise of green pixels, creating a
subtle Bayer-pattern noise texture. This is noted in the plan as a known
limitation, with per-channel noise equalisation planned for Phase 2.
