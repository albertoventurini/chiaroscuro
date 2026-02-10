# Research: Luminance Weights from cam_xyz — Why It Doesn't Work

**Status: Superseded.** The original plan to derive per-channel luminance weights
from LibRaw's `cam_xyz` matrix was abandoned after investigation revealed
fundamental problems. The replacement approach is a `luminance` colour filter
preset using sRGB Y coefficients — see `doc/TASK_LUMINANCE_FILTER.md`.

This document preserves the analysis for future reference.

## Original Goal

Weight each CFA channel (R, G, B, G2) by its true luminance contribution using
the camera's colour matrix, so the monochrome output reflects physically correct
luminance proportions rather than equal 1:1:1 weighting after WB normalisation.

## What Went Wrong

### 1. cam_xyz is XYZ-to-Camera, not Camera-to-XYZ

Despite the misleading field name, LibRaw's `cam_xyz[4][3]` is a 4x3 matrix
that maps **XYZ to camera RGB** — the same as the DNG ColorMatrix tag. This is
confirmed by:

- **Matrix dimensions**: 4x3 maps a 3-vector (XYZ) to a 4-vector (camera
  RGBG2). A Camera-to-XYZ matrix would be 3x4.
- **LibRaw developer statements**: Alex Tutubalin (LibRaw forum) explicitly
  states it "converts from XYZ to camera space."
- **DNG specification**: ColorMatrix "defines a transformation matrix that
  converts XYZ values to reference camera native colour space values."

Therefore `cam_xyz[c][1]` answers: "how much does a pure CIE Y stimulus
contribute to camera channel c?" — NOT "how much luminance does camera channel c
capture." These are different questions.

### 2. Negative entries are the norm, not the exception

Camera sensors violate the Luther-Ives condition: their spectral sensitivities
are not linear combinations of the CIE colour matching functions. The 3x3 matrix
compensates for spectral cross-talk between channels, requiring negative
correction terms.

Real-world Y-column values (cam_xyz[c][1]):

| Camera | R | G | B |
|--------|-------|-------|-------|
| Olympus E-M10 | -0.263 | 1.073 | 0.143 |
| Canon 6D | -0.220 | 1.136 | 0.240 |
| Sony A7R3 | -0.185 | 1.301 | 0.167 |

**Negative R is universal across consumer cameras.** Using these directly as
per-pixel weights produces negative gains that corrupt the image (red pixels are
inverted, clamped to zero, killing 25% of sensor data).

### 3. Per-pixel luminance weights cannot come from a 3x3 matrix

The correct per-channel luminance weight for independent per-pixel weighting in
the Bayer domain would be:

```
w_ch = integral( S_ch(lambda) * V(lambda) * E(lambda) d_lambda )
       / integral( S_ch(lambda) * E(lambda) d_lambda )
```

where `S_ch` is the channel's spectral sensitivity, `V` is the CIE luminous
efficiency function, and `E` is the illuminant spectrum. This integral is
**always non-negative** (product of non-negative functions).

This quantity cannot be extracted from a 3x3 colour matrix. The matrix is a
finite-dimensional approximation that conflates spectral sensitivity with
cross-talk correction. Computing the true per-channel luminance integral
requires full spectral sensitivity curves, which camera manufacturers do not
publish.

### 4. The wrong problem was being solved

The fundamental insight: after WB normalisation with `min_gain`, every Bayer
pixel's post-WB value is already its best estimate of scene radiance through
that filter. Weighting them 1:1:1 uses every photon equally — **that IS maximum
information extraction.**

Any non-equal weighting (whether from cam_xyz, sRGB Y, or anything else)
deliberately de-emphasises some channels, discarding information. Luminance
weighting is a **tonal rendering** choice (making the monochrome image match
human-perceived brightness), not an information extraction optimisation.

This is analogous to virtual colour filters: a red filter doesn't "extract more
information" — it shapes tonal rendering by emphasising red and suppressing blue.
Luminance weighting does the same, shaped by the CIE luminous efficiency function.

## Approaches Evaluated

| Approach | Description | Sign issue | Camera-specific |
|----------|------------|------------|----------------|
| cam_xyz Y-column | XYZ→Camera response to pure Y | Negative (broken) | Yes |
| inv(cam_xyz) Y-row | Camera→XYZ luminance decomposition | Negative | Yes |
| sRGB Y coefficients | Standard human luminance perception | Always positive | No |
| cam_xyz row sums | Total broadband sensitivity | Always positive | Yes |
| Spectral integrals | True per-channel luminance fraction | Always positive | Yes (needs curves) |

## Recommendation (adopted)

Use **sRGB Y coefficients** `{0.2126, 0.7152, 0.0722}` (normalised to max=1:
`{0.297, 1.0, 0.101, 1.0}`) as a colour filter preset in Stage 6, alongside
the existing colour filters. This:

- Is always non-negative, camera-independent, well-established
- Matches photographer expectations for B&W tonal rendering
- Correctly lives in Stage 6 (creative tonal shaping) rather than Stage 5
  (technical WB normalisation)
- Does not require cam_xyz at all

See `doc/TASK_LUMINANCE_FILTER.md` for the implementation specification.

## What was kept from the original implementation

- `cam_xyz[4][3]` field on `RawImage` and extraction in `raw_import.cpp` — cheap
  to keep and useful for `--info` diagnostics.
- `NormMethod::luminance` was removed (it conflated normalisation with tonal
  rendering).

## References

- LibRaw data structures: https://www.libraw.org/docs/API-datastruct-eng.html
- LibRaw forum (matrix direction): https://www.libraw.org/node/2194
- LibRaw forum (cam_xyz = ColorMatrix): https://www.libraw.org/node/2563
- DNG Specification 1.6 (ColorMatrix definition)
- darktable Bayer-to-monochrome PR #4816 (uses sRGB-like Y coefficients)
- Rowlands (2020), "Color conversion matrices in digital cameras: a tutorial",
  Optical Engineering 59(11)
