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
subtle Bayer-pattern noise texture. This is addressed by profiled noise
equalisation (see below).


## Profiled Denoise

### The problem

After channel normalisation, the amplified channels (typically R and B, boosted
~1.9x on the E-M10) carry proportionally more noise than green. When these
pixels are merged into the monochrome output, the result has a Bayer-pattern
noise texture: red and blue pixel sites are noisier than green sites, creating a
faint grid visible in smooth areas at high ISO.

A fixed threshold can't solve this properly because noise is signal-dependent:
dark areas are noisier (relative to signal) than bright areas. A threshold that
works for midtones will misjudge noise as colour in shadows and miss real colour
in highlights.

### Noise model

Real sensor noise follows a Poisson-Gaussian model. For each colour channel, the
variance of the noise at a given signal level x (normalised to [0, 1]) is:

```
variance(x) = a * x + b
```

- **a** (shot noise coefficient): proportional to signal — brighter pixels have
  more absolute noise. This is photon counting statistics (Poisson process).
- **b** (read noise coefficient): constant — the electronic noise floor present
  even with no light.

The standard deviation (what you'd perceive as "how noisy") is `sqrt(a*x + b)`.
Each channel (R, G, B) has its own pair of (a, b) coefficients because the
colour filters and underlying photodiodes have different characteristics.

### Where the profiles come from

darktable ships a file called `noiseprofiles.json` (~1.7 MB) containing measured
noise coefficients for 420+ camera models across multiple ISO values. Each entry
was measured by the darktable team using controlled flat-field exposures. The
file is organised by maker → model → ISO profiles, with each profile containing
the six coefficients (a and b for R, G, B).

raw-mono reads this file automatically, matches the camera make and model from
the RAW file's EXIF data, and interpolates the (a, b) coefficients for the
exact ISO used. No user input needed — the camera identifies itself.

### How it's used: noise-aware fusion thresholds

The adaptive fusion algorithm (Stage 7) classifies each 2×2 Bayer cell as
"neutral" or "coloured" based on how much the channel values differ. This
classification uses a threshold — below it, the cell is treated as neutral
(direct readout, no interpolation needed); above it, as coloured (cross-channel
interpolation to suppress grid artifacts).

Without a noise profile, this threshold is a fixed constant. With a noise
profile, it becomes **per-pixel**: at each 2×2 cell, the algorithm computes the
expected noise standard deviation given the actual signal level and channel
gains, then sets the threshold at a multiple of that noise level (default 3σ).

This means:
- **Dark areas** get a higher relative threshold (noise is large relative to
  signal), so normal noise fluctuations aren't mistaken for colour.
- **Bright areas** get a lower relative threshold, so real colour differences
  aren't masked by an overly conservative threshold.

The cost is one `sqrt` and a few multiplies per 2×2 cell — negligible.

### How it's used: channel noise equalisation (Stage 5.5)

Even with noise-aware thresholds, the adaptive fusion still blends channels that
carry different noise levels. The monochrome output inherits this disparity as a
Bayer-pattern noise texture.

Noise equalisation, inserted between channel normalisation (Stage 5) and the
virtual colour filter (Stage 6), attenuates the excess noise on amplified
channels so all four Bayer channels have approximately the same noise floor
*before* they're merged.

The algorithm:
1. Compute per-channel noise σ at a representative mid-tone level (18% grey).
2. Find the quietest channel (typically green, since it has the lowest gain).
3. For each noisier channel, compute an attenuation factor: `target_σ / actual_σ`.
4. Apply the attenuation by blending each pixel toward its same-channel local
   mean: `output = local_mean + atten * (pixel - local_mean)`.

This is **not** full spatial denoising. It doesn't try to remove all noise — it
only equalises the noise floor across channels so that the final monochrome
image has spatially uniform noise rather than a Bayer-pattern texture. The local
mean uses same-channel neighbours at distance 2 (the nearest pixels behind the
same colour filter), so it operates purely within the Bayer grid.

Importantly, equalisation uses only the WB gains (technical correction), not the
virtual colour filter weights (creative choice). If the user intentionally boosts
red via the colour filter, that's an artistic decision — equalisation doesn't
undo it.

### Why not just denoise afterwards?

You could denoise the final monochrome image in darktable or any other tool. But
that operates on the *merged* output where the Bayer-pattern noise texture is
already baked in. A general denoiser doesn't know that the pattern comes from
channel gain mismatch — it treats it as regular noise and may need aggressive
settings that also destroy real detail.

By equalising *before* the mono merge, we remove the structural cause (unequal
channel noise) rather than treating the symptom (pattern in the output). The
merged image then has clean, uniform noise that downstream denoisers can handle
efficiently with gentler settings.

### When to use it

Noise profile processing (`--noise-profile`) is off by default because at low
ISO it costs more than it gains. Testing with the Olympus E-M10 at ISO 200
showed:

- Sharpness drops ~5–10% depending on equalisation strength
- Mid-frequency detail (real texture) decreases measurably
- JPEG file size drops ~40% (5.3 MB → 3.3 MB), confirming the compressor sees
  less information — not just less noise
- Flat-area noise improvement is negligible (<1%)

At low ISO the channel noise disparity is small enough that the same-channel
blur in the equalisation step destroys more real detail than noise it removes.
The current quality baseline for low-ISO files is default parameters with no
`--noise-profile` flag.

The feature is intended for high-ISO files (800+) where channel noise disparity
is pronounced and the Bayer-pattern noise texture becomes objectionable. In that
regime the trade-off shifts: there's more noise to remove and the detail loss is
less visible relative to the noise floor.


## Gaussian Blur

### Why a blur function is fundamental

Gaussian blur is the single most reused building block in the pipeline. It isn't
a feature in itself — it's an ingredient that makes many other features possible.
Anywhere the pipeline needs to reason about "what's happening locally" versus
"what's happening at this exact pixel," it needs a way to separate large-scale
structure from fine detail. Gaussian blur does that: it produces a smoothed
version of the image where fine detail has been removed, leaving only broad tonal
structure.

The key insight: **subtracting the blurred image from the original isolates the
detail.** This simple operation — `detail = pixel - blur(pixel)` — is the basis
of unsharp masking, clarity, sharpening, and more.

### Where it's used

**Local contrast / clarity (large-radius blur, sigma ~20–100px):**
Blur with a large radius extracts the broad tonal structure of the scene (sky
gradient, light falloff, overall exposure). Subtracting this from the original
isolates *local* contrast — the tonal variation within a small region. Adding
this detail back (scaled by an amount) is what makes an image "pop":

```
blurred = gaussian_blur(image, sigma=60)
detail  = image - blurred              // local contrast information
output  = image + amount * detail      // enhance or reduce it
```

Positive amount increases local contrast (clarity/punch). Negative amount
decreases it (soft, dreamy look). This is exactly what darktable's "local
contrast" module and Lightroom's "Clarity" slider do.

**Creative sharpening (small-radius blur, sigma ~0.5–3px):**
Same principle, smaller radius. A small-radius blur removes only the finest
detail (pixel-level edges). Subtracting it isolates edges and fine texture.
Adding it back emphasises them — this is classic unsharp mask (USM) sharpening:

```
blurred = gaussian_blur(image, sigma=1.0)
edges   = image - blurred
output  = image + amount * edges
```

A threshold parameter can gate the sharpening so it only applies where
`|edges| > threshold`, preventing noise from being amplified.

**Film grain (blur the noise, sigma ~0.3–3px):**
Raw white noise (random per-pixel values) doesn't look like film grain — real
grain has spatial correlation (nearby grains clump together). Blurring the noise
with a small Gaussian creates that correlation: small sigma produces fine,
tabular-grain texture (T-Max, Acros), large sigma produces coarser, clumpier
grain (Tri-X, HP5).

**Highlight / shadow recovery (large-radius blur, sigma ~20–200px):**
A large-radius blur produces a local average luminance map. This tells you "is
this region a shadow or a highlight?" without being confused by individual bright
or dark pixels. The pipeline uses this map to selectively lift shadows or
compress highlights — pushing pixels toward the local average in dark or bright
regions respectively.

**Capture / output sharpening:**
Same as creative sharpening but applied at different points in the pipeline
(linear data before tone curve, or after resize) with different parameters
tuned for each purpose.

### Why Gaussian specifically

The Gaussian kernel has unique properties that make it the right choice:

1. **Separable.** A 2D Gaussian blur can be decomposed into a horizontal pass
   followed by a vertical pass. This reduces the cost from O(n * r^2) to
   O(n * r) where r is the kernel radius — critical for large radii.

2. **No ringing.** Unlike box filters or sinc filters, the Gaussian has no
   negative lobes. It doesn't create halos or overshoot artifacts at edges.

3. **Isotropic.** Equal in all directions — it doesn't introduce directional
   bias.

4. **Scale-space property.** Blurring with sigma=a then sigma=b is equivalent
   to blurring once with sigma=sqrt(a^2 + b^2). This makes iterated box blur
   a valid approximation: three box blur passes converge to a Gaussian (central
   limit theorem).

### Implementation

The pipeline uses two algorithms selected automatically by sigma:

- **Small sigma (<3):** Direct separable Gaussian convolution with a truncated
  kernel (radius = ceil(3 * sigma)). Exact, and fast for small kernels.

- **Large sigma (>=3):** Three-pass iterated box blur approximating a Gaussian
  (extended box method from the W3C Filter Effects specification). The box
  widths are computed to best match the target sigma. Visually
  indistinguishable from true Gaussian for sigma >= 3, and much faster than
  direct convolution (O(n) regardless of sigma, since box blur uses a running
  sum).

Both use mirror-boundary conditions at image edges to avoid dark border
artifacts.
