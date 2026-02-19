# Camera RAW Panchromatic Conversion — Technical Context

This document summarises a detailed technical conversation about Bayer CFA sensors, spectral
sensitivity, and how to derive a panchromatic (grayscale luminance) value from a RAW file
using dcraw's camera matrices. It is intended as context for Claude Code when working on
related image processing code.

---

## 1. Bayer CFA Basics

- A **Bayer CFA** places a color filter in front of each photodiode. The standard RGGB pattern
  is 25% red, 50% green, 25% blue per 2×2 block.
- The filter restricts which wavelengths reach the photodiode. The raw pixel value is therefore:

  ```
  Signal = ∫ E(λ) · T_i(λ) · QE(λ) dλ
  ```

  where E(λ) is spectral irradiance, T_i(λ) is the filter transmittance for channel i, and
  QE(λ) is silicon quantum efficiency.

- Green is dominant because its passband aligns with the peak of the human luminosity function
  V(λ) (~555nm) and silicon QE is reasonable there. Blue is weakest — its short wavelengths
  are where silicon is least efficient.
- The RGGB pattern uses **two green pixels** per 2×2 block because luminance detail is
  reconstructed from green, requiring higher spatial sampling.

---

## 2. Why Raw Numbers Are Not Directly Comparable Across Channels

- A green pixel and a blue pixel receiving **identical illuminance** will produce **different
  raw counts**, because their filter+QE responses differ. This is expected physics, not error.
- To make channels comparable you need:
  1. **Channel sensitivity ratios** (from factory calibration or dcraw matrices)
  2. **An illuminant assumption** (white balance)
- White balance gains W_r, W_g, W_b are chosen so that a neutral surface produces equal
  corrected values across all channels:

  ```
  Wg · Sg = Wb · Sb = Wr · Sr
  ```

---

## 3. Standard Demosaicing Pipeline

```
raw counts
  → black level subtraction
  → white balance gains applied per channel
  → demosaic (interpolate missing channels spatially)
  → color correction matrix (CCM)
  → gamma / tone curve
  → output image
```

After demosaicing, **every pixel has estimated R, G, B values** — but only **one** of the
three is the actual photoelectric measurement; the other two are spatial interpolates from
neighbouring pixels of the appropriate colour.

---

## 4. The Spectral Overlap Problem

- Real color filters have **broad, overlapping passbands**. The red and green filters both
  respond in the 570–620nm (yellow-orange) band.
- This overlap is **information** — the difference between what red and green saw in that
  band constrains the local spectrum.
- Standard demosaicing treats channels as independent and performs purely **spatial**
  interpolation, never exploiting the spectral comparison. The overlap information is discarded.

### How Standard CCMs Discard It

The color correction matrix that converts camera RGB → sRGB (or XYZ → sRGB) contains
**negative off-axis coefficients**, e.g.:

```
R_out = 1.8·R_sensor - 0.4·G_sensor - 0.2·B_sensor
```

The negative terms subtract the spectral "contamination" from adjacent channels to produce
clean, non-overlapping primaries. For color output this is correct. For panchromatic
(grayscale) output it **discards real photon signal** — real luminance information from the
overlap region is subtracted away.

This is the core of what AccuRaw Monochrome claims to fix: by targeting monochrome output
directly, it avoids the negative coefficients and retains all signal.

---

## 5. The Panchromatic Goal

The target is the value a **bare silicon pixel (no filter)** would have measured:

```
p = ∫ E(λ) · QE(λ) dλ
```

This is a single luminance number per pixel, with no color separation. To compute it from
demosaiced R, G, B you need a weighted sum with **all-positive weights**:

```
p = w_r·R + w_g·G + w_b·B     (all w ≥ 0)
```

---

## 6. Deriving Panchromatic Weights From dcraw Matrices

### Important naming note

In dcraw source code, the matrix variable is called `cam_xyz` but it maps **XYZ → camera
native RGB** (the name is misleading — it is the inverse of what the name implies).

### Procedure

1. Extract the 3×3 portion of `cam_xyz` (it may be 4×3 for cameras with a second green
   channel; use only the first 3 rows).

2. **Invert** it to get the camera → XYZ transform:

   ```python
   xyz_from_cam = np.linalg.inv(cam_xyz[:3, :3])
   ```

3. Extract **row index 1** (the Y row). In CIE XYZ, Y is luminance by definition — it was
   explicitly designed to equal the human luminosity function V(λ). The Y row of the
   camera → XYZ matrix therefore gives the linear combination of camera channels that
   produces luminance:

   ```python
   w = xyz_from_cam[1, :]   # [w_r, w_g, w_b]
   ```

4. Clamp any negative values (can arise from matrix inversion noise) and normalise:

   ```python
   w = np.maximum(w, 0)
   w = w / w.sum()
   ```

5. These are your panchromatic weights. Apply them after white balance correction.

### Why the Y row specifically

CIE XYZ was designed in 1931 so that Y equals perceived luminance. X and Z carry chromatic
(opponent) information only. The second row of any camera → XYZ matrix therefore maps camera
channels to luminance, with no chromatic content. The standard sRGB luminance formula
`L = 0.2126·R + 0.7152·G + 0.0722·B` is exactly the Y row of the sRGB → XYZ matrix.

---

## 7. What NOT To Do For Panchromatic Output

Do **not** use the full `sRGB-from-XYZ` matrix pipeline:

```
camera RGB → XYZ → sRGB → then convert sRGB to grayscale
```

The `sRGB-from-XYZ` matrix contains large negative coefficients (e.g. 3.24, -1.54, -0.50
in the first row). These can cause clipping artefacts in saturated colours before you even
reach the grayscale step. They are needed for color output; they are harmful for panchromatic
output.

Going directly via the Y row of `xyz_from_cam` is both more correct and cheaper (one dot
product per pixel vs. three).

---

## 8. Full Recommended Pipeline in C++

```cpp
void compute_panchromatic(AmazeRgbImage& rgb, const float cam_xyz[4][3])
{
    // cam_xyz is XYZ→camera (despite the name). Invert to get camera→XYZ.
    float xyz_from_cam[3][3];
    {
        float cam3[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                cam3[i][j] = cam_xyz[i][j];
        if (!invert3x3(cam3, xyz_from_cam))
            return;
    }

    // Y row (index 1) = luminance weights for camera native RGB
    float w[3] = {
        xyz_from_cam[1][0],
        xyz_from_cam[1][1],
        xyz_from_cam[1][2]
    };

    // Clamp negatives (inversion noise) then normalise
    for (int i = 0; i < 3; ++i) w[i] = std::max(w[i], 0.0f);
    float s = w[0] + w[1] + w[2];
    if (s > 1e-6f) { w[0] /= s; w[1] /= s; w[2] /= s; }

    // Apply per pixel — white balance must have been applied before demosaicing
    const size_t n = static_cast<size_t>(rgb.width) * rgb.height;
    auto* px = rgb.data.data();
    for (size_t i = 0; i < n; ++i) {
        float r = static_cast<float>(px[i * 3 + 0]);
        float g = static_cast<float>(px[i * 3 + 1]);
        float b = static_cast<float>(px[i * 3 + 2]);
        float luma = w[0]*r + w[1]*g + w[2]*b;
        uint16_t v = static_cast<uint16_t>(
            std::clamp(std::roundf(luma), 0.0f, 65535.0f));
        px[i * 3 + 0] = v;
        px[i * 3 + 1] = v;
        px[i * 3 + 2] = v;
    }
}
```

---

## 9. Alternative: Empirical Weight Derivation

If you want weights calibrated to your specific sensor rather than derived from dcraw's
matrices, you can fit them empirically:

1. Photograph a spectral target (e.g. Macbeth ColorChecker) under a known illuminant
2. For each patch, compute the true panchromatic value from the known spectrum and a
   published silicon QE curve
3. Read the raw R, G, B values for each patch (post white balance, pre demosaic if possible)
4. Fit a non-negative least squares regression:

   ```
   minimise  ||Aw - p||²   subject to  w ≥ 0
   ```

   where A is the matrix of [R, G, B] rows and p is the vector of true panchromatic values.
   In Python: `scipy.optimize.nnls(A, p)`.

---

## 10. Key Takeaways for Code

- **Always white balance before combining channels** — without it, the channel ratios are
  wrong for the actual scene illuminant.
- **Use only the Y row of xyz_from_cam** for panchromatic output, not the full matrix.
- **All weights must be non-negative** — any negative weight discards real photon signal.
- **Demosaicing and panchromatic conversion are separate concerns** — any standard demosaicing
  algorithm (AHD, AMaZE, etc.) can be used; the panchromatic weights are applied afterwards.
- The demosaicing step produces one real measurement + two interpolated estimates per pixel.
  The panchromatic dot product treats them all equally — this is correct and unavoidable with
  a single-sensor Bayer design.
