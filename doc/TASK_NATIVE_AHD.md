# Task: Native AHD Demosaicing

## Motivation

LibRaw 0.21 does not include AMaZE. Setting `user_qual=10` falls back to AHD
(Adaptive Homogeneity-Directed) with a warning we never checked. All LibRaw-
backed fusion modes (`ahd-hybrid-wavelet`, `ahd-hybrid`, `ahd`) have been
using AHD, not AMaZE.

This accident turns out to be beneficial for hybrid-wavelet fusion:

- **AHD is inherently smoother** than AMaZE, producing a softer base image.
- Hybrid-wavelet computes `diff = direct_readout − demosaic_base` and injects
  wavelet scales 2+. A smoother base → larger diff → more sensor detail injected.
- Native AMaZE is too sharp as a base: it captures fine detail that overlaps
  with the direct readout, shrinking the diff and reducing detail injection.

**Goal:** Implement a native AHD demosaicer that operates on ProcessingBuffer
(like native AMaZE), so hybrid-wavelet fusion can use it without a LibRaw
round-trip. This gives us:
1. Correct interaction with virtual colour filters (applied in Bayer domain)
2. No re-reading the raw file through LibRaw
3. The "smooth base" property that makes hybrid-wavelet work well

## Algorithm

Reference: Hirakawa & Parks, "Adaptive Homogeneity-Directed Demosaicing
Algorithm," IEEE Trans. Image Processing, Vol. 14, No. 3, March 2005.

AHD is tile-based (256×256 tiles, 6px overlap) with four phases:

### Phase 1: Green interpolation (H and V)

For each non-green pixel, estimate green in two directions using gradient-
corrected bilinear interpolation:

```
G_H = (G_left + center_color + G_right) / 2 − (far_left_same + far_right_same) / 4
G_V = (G_above + center_color + G_below) / 2 − (far_above_same + far_below_same) / 4
```

Each estimate is clamped to the range of its two nearest green neighbours
(median-like bound: `ULIM(val, G_near1, G_near2)`).

### Phase 2: R/B interpolation + CIELab conversion

For each direction (H, V), interpolate the missing R and B channels using
colour-difference interpolation:

- **At green sites:** interpolate the two missing colours. One colour's
  neighbours are horizontal/vertical; the other's are diagonal. Use
  `(colour − green)` differences from neighbours, add to the interpolated green.
- **At R/B sites:** interpolate the complementary colour (B at R sites and vice
  versa) using diagonal neighbours' colour differences.

Then convert each direction's full RGB tile to CIELab using the camera→XYZ
matrix. The Lab conversion uses: `L = 116 * f(Y) − 16`, `a = 500 * (f(X) − f(Y))`,
`b = 200 * (f(Y) − f(Z))` where `f(t) = t^(1/3)` for `t > 0.008856`,
else `f(t) = 7.787t + 16/116`.

### Phase 3: Homogeneity map

For each pixel in each direction, count the 4 cardinal neighbours where:
- L difference ≤ `leps` (adaptive luminance threshold)
- (a² + b²) difference ≤ `abeps` (adaptive chrominance threshold)

Thresholds are computed as:
```
leps  = min(max(ldiff_H[0], ldiff_H[1]), max(ldiff_V[2], ldiff_V[3]))
abeps = min(max(abdiff_H[0], abdiff_H[1]), max(abdiff_V[2], abdiff_V[3]))
```

### Phase 4: Direction selection

Sum homogeneity scores in a 3×3 window around each pixel. Pick the direction
with the higher sum. If tied, average the two directions.

### Border

Bilinear interpolation for the outermost 5 pixels (the tile overlap region
cannot be processed).

## Licensing

- The algorithm is not patented (published 2005, no patent filed).
- dcraw's AHD code is explicitly non-RESTRICTED ("free for all uses").
- LibRaw's AHD is dual-licensed LGPL 2.1 / CDDL 1.0.
- The dcraw code can be used as a reference. Our implementation should be
  clean, adapted to our float32 ProcessingBuffer pipeline, but there is no
  legal barrier to consulting the dcraw/LibRaw code.

## Implementation Plan

### Files

| File | Purpose |
|------|---------|
| `src/ahd_demosaic.h` | Internal header (like `amaze_demosaic.h`) |
| `src/ahd_demosaic.cpp` | AHD implementation (~300 lines) |
| `include/raw_mono/amaze_desat.h` | Add `ahd_demosaic_native()` declaration |
| `src/amaze_desat.cpp` | Add `ahd_demosaic_native()` wrapper |
| `src/pipeline_runner.cpp` | Wire `ahd-native-*` fusion modes |
| `src/cli_options.h` | Add enum values |
| `src/cli_parser.cpp` | Add CLI strings |
| `test/test_ahd_demosaic.cpp` | Unit + integration tests |

### Key design decisions

1. **Float32 throughout.** Unlike LibRaw (uint16 + integer arithmetic), our
   implementation uses float32 for all intermediate values. This avoids
   quantisation artifacts and matches our ProcessingBuffer convention.

2. **CIELab with cam_xyz.** The homogeneity comparison needs CIELab. LibRaw
   uses `cam_xyz` (XYZ-to-Camera matrix) inverted to get Camera-to-XYZ, then
   applies `xyz_rgb` constants. We need to pass `cam_xyz` to the native AHD
   function, or use a simplified perceptual metric.

   **Alternative:** Use Y-channel (luminance) differences only, skip full Lab.
   This is simpler and may work well enough since we only need the *relative*
   homogeneity between H and V — the absolute Lab values don't matter. If the
   direction selection is similar, the demosaiced output will be equivalent.
   Test both approaches.

3. **Tile size.** LibRaw uses 256×256 tiles with 6px overlap. We can use the
   same geometry, or process the entire image at once (simpler, uses more
   memory but trivial for modern systems). For a 4640×3472 image, two full
   RGB copies = ~370 MB. Acceptable.

4. **No camera→sRGB matrix.** Unlike the LibRaw path, native AHD output stays
   in camera RGB. The caller applies `apply_camera_to_srgb()` before
   desaturation, same as native AMaZE.

### Function signature

```cpp
// In src/ahd_demosaic.h
namespace raw_mono {

struct AhdResult {
    std::vector<float> rgb;  // interleaved [R,G,B,...], range [0, white_level]
    int width, height;
};

AhdResult ahd_demosaic_buffer(
    const float* cfa_data,
    int width, int height,
    unsigned filters,
    int top_margin, int left_margin,
    float clip_pt,
    const float cam_xyz[4][3]);  // needed for Lab conversion

} // namespace raw_mono
```

### New fusion modes

| CLI name | Enum | Description |
|----------|------|-------------|
| `ahd-native` | `ahd_native` | Native AHD + Rec.709 desaturate |
| `ahd-native-hybrid` | `ahd_native_hybrid` | Native AHD + hybrid fusion |
| `ahd-native-hybrid-wavelet` | `ahd_native_hybrid_wavelet` | Native AHD + hybrid-wavelet (the target mode) |

### Pipeline integration

Same pattern as native AMaZE:
```cpp
auto rgb = raw_mono::ahd_demosaic_native(buf, img.cam_xyz);
raw_mono::apply_camera_to_srgb(rgb, img.cam_xyz);
mono = raw_mono::amaze_hybrid_wavelet_from_rgb(rgb, buf, hwp, nullptr);
```

## Testing

1. **Unit test** (no external file): Create a small synthetic Bayer pattern
   (e.g. 32×32), run AHD, verify output dimensions and no NaN/Inf.

2. **Integration test** (with test RAW file):
   - Run native AHD on olympus_em10.ORF
   - Compare to LibRaw AHD output (`amaze_demosaic()` which actually produces AHD)
   - Expect PSNR > 25 dB (closer match than AMaZE since it's the same algorithm)
   - Verify the native AHD hybrid-wavelet output matches LibRaw AHD hybrid-wavelet

3. **Sharpness comparison**: Generate JPEG from `ahd-native-hybrid-wavelet` and
   compare to `ahd-hybrid-wavelet`. The gap should be much smaller than the
   current AMaZE-native vs AHD-LibRaw gap.

## Estimated complexity

~300 lines of new code (ahd_demosaic.cpp). The algorithm is straightforward
compared to AMaZE (no Nyquist detection, no diagonal refinement, no variance-
based weighting). Main complexity is the CIELab conversion and tile management.
