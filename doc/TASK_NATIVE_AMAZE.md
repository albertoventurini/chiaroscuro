# Task: Extract AMaZE Demosaicing from LibRaw into Native Buffer-Based Implementation

## Motivation

The hybrid wavelet fusion (`--fusion amaze-hybrid-wavelet`, the default mode) produces
the best monochrome results. It combines a direct Bayer readout with AMaZE-demosaiced
RGB to recover genuine detail while suppressing Bayer grid artefacts.

However, AMaZE demosaicing is embedded inside LibRaw's `dcraw_process()` pipeline.
The function `amaze_demosaic(raw_path)` in `src/amaze_desat.cpp` creates a fresh
`LibRaw` instance, re-reads the RAW file from disk, applies its own black subtraction
and WB, and runs AMaZE internally. This means:

1. **Virtual colour filters cannot be pre-applied.** The Bayer-domain colour filter
   (`apply_colour_filter()`, pipeline stage 6) is applied to our `ProcessingBuffer`,
   but LibRaw's AMaZE never sees it — it reads from the file independently. The
   workaround is a post-fusion gain map, which is less physically correct.

2. **Double work.** The RAW file is read and preprocessed twice: once by our pipeline
   (`load_raw()` → `ProcessingBuffer`) and once by LibRaw's AMaZE path.

3. **No control over preprocessing.** LibRaw applies its own black subtraction, WB,
   and scaling. We can't use our pipeline's linearisation, noise equalisation, or
   other preprocessing stages before demosaicing.

**The fix:** Extract the AMaZE source code from LibRaw into this project as a
standalone function that operates on a float buffer (our `ProcessingBuffer`). This
allows the full pipeline (stages 2–6) to run before demosaicing, and the colour filter
to be applied in the Bayer domain — a more physically correct approach that matches
how real glass colour filters work.

## Source Code Location

AMaZE is **not** in LibRaw's core repository. It's in a separate repo:

- **Repository:** https://github.com/LibRaw/LibRaw-demosaic-pack-GPL3
- **File:** `amaze_demosaic_RT.cc` (~1300 lines, 42 KB)
- **Author:** Emil Martinec (2008–2010), with LibRaw adaptation by Christos Stamatopoulos
- **License:** GPL v3+

The LibRaw core is dual-licensed LGPL 2.1 / CDDL, but the demosaic packs are separate
and GPL-licensed. Including AMaZE source means the file (and any binary linking it) must
comply with GPL v3. This should be noted clearly in the file header.

The full source is also accessible at:
https://raw.githubusercontent.com/LibRaw/LibRaw-demosaic-pack-GPL3/refs/heads/master/amaze_demosaic_RT.cc

## AMaZE Algorithm: What It Accesses

The original code is a method `void CLASS amaze_demosaic_RT()` where `CLASS` = `LibRaw::`.
It accesses LibRaw internals through macros and member variables:

### Input Data
- `image[row * width + col][FC(row,col)]` — the CFA pixel array. Type: `ushort (*)[4]`,
  meaning each pixel has 4 ushort slots but only one is populated (the one matching its
  CFA position). AMaZE reads the populated slot and divides by 65535.0f to get [0,1] float.

### Output Data
- Writes back to `image[row * width + col][c]` for c = 0,1,2 (R,G,B). Each channel is
  `CLIP((int)(65535.0f * value + 0.5f))` — clamped to [0, 65535] ushort.

### Variables Accessed
| Variable | Type | Purpose |
|----------|------|---------|
| `image` | `ushort (*)[4]` | Pixel array (read CFA, write RGB) |
| `width` | `int` | Image width (active area) |
| `height` | `int` | Image height (active area) |
| `FC(row, col)` | macro → int | CFA colour at position (0=R, 1=G, 2=B, 3=G2) |
| `pre_mul[0..2]` | `float[3]` | WB multipliers (only used for `clip_pt = min(pre_mul[])`) |

### Helper Macros Used
| Macro | Definition |
|-------|-----------|
| `SQR(x)` | `((x) * (x))` |
| `MIN(a,b)` | `((a) < (b) ? (a) : (b))` |
| `MAX(a,b)` | `((a) > (b) ? (a) : (b))` |
| `LIM(x,min,max)` | `MAX(min, MIN(x, max))` |
| `ULIM(x,y,z)` | `((y) < (z) ? LIM(x,y,z) : LIM(x,z,y))` |
| `CLIP(x)` | `LIM((int)(x), 0, 65535)` |
| `HCLIP(x)` | `MIN(clip_pt, x)` — defined inside AMaZE itself |
| `TS` | `512` — tile size, defined inside AMaZE itself |

### FC() Macro
LibRaw's FC macro extracts the CFA colour from a bitmask:
```cpp
#define FC(row, col) \
    ((int)(filters >> ((((row) << 1 & 14) | ((col) & 1)) << 1)) & 3)
```
In LibRaw, `row` and `col` are in sensor coordinates (include margin offsets). Our
`ProcessingBuffer` stores data in active-area coordinates, and carries `top_margin` and
`left_margin` for CFA alignment. The adapted FC macro must add these offsets:
```cpp
#define FC(row, col) \
    ((int)(filters >> (((((row) + top_margin) << 1 & 14) \
    | (((col) + left_margin) & 1)) << 1)) & 3)
```
This matches the existing `cfa_color()` method in `ProcessingBuffer` (see `src/pipeline.cpp`).

### Algorithm Structure
- Processes in 512×512 tiles with 16-pixel overlap for border handling
- OpenMP-parallelized (`#pragma omp parallel for schedule(dynamic)`)
- ~67 MB per thread (34 float arrays + 1 int array per tile)
- 9 phases: gradient computation → directional weights → H/V colour-difference
  interpolation → variance analysis → Nyquist texture detection → area interpolation →
  diagonal R/B refinement → green refinement → chroma interpolation → output assembly
- Border pixels handled via mirror-reflection within tiles (no separate `border_interpolate()`)

## Current Codebase Architecture

### Data Structures (all in `include/raw_mono/`)

```cpp
// ProcessingBuffer (pipeline.h) — float Bayer data between pipeline stages
struct ProcessingBuffer {
    std::vector<float> data;    // one float per pixel, Bayer mosaic
    int width, height;
    unsigned filters;           // CFA bitmask (same encoding as LibRaw)
    int top_margin, left_margin;
    float white_level;          // max valid value after WB/filter
    int cfa_color(int row, int col) const;
};

// AmazeRgbImage (amaze_desat.h) — intermediate RGB from AMaZE
struct AmazeRgbImage {
    std::vector<uint16_t> data;  // RGB interleaved: [i*3+0]=R, [i*3+1]=G, [i*3+2]=B
    int width, height;
};

// MonoImage (bayer_to_mono.h) — single-channel luminance output
struct MonoImage {
    std::vector<float> data;
    int width, height;
    float white_level;
};
```

### Current AMaZE Integration

**File: `src/amaze_desat.cpp`** — 3 functions:
- `amaze_demosaic(raw_path, preserve_orientation)` → `AmazeRgbImage`
  Opens file via LibRaw, configures `user_qual=10`, runs `dcraw_process()`, returns RGB.
- `amaze_desaturate_rgb(rgb, channel_weights)` → `MonoImage`
  Rec.709 weighted desaturation (or custom weights).
- `compute_colour_gain_map(rgb, filter_weights)` → `vector<float>`
  Per-pixel gain ratio from AMaZE RGB for post-fusion filter application.

**File: `src/amaze_hybrid_wavelet.cpp`** (~125 lines) — the default fusion:
```cpp
MonoImage amaze_hybrid_wavelet(const char* raw_path,
                               const ProcessingBuffer& buf,
                               const HybridWaveletParams& params,
                               std::vector<float>* gain_map_out)
{
    auto direct = bayer_to_mono(buf, 0.0f);                    // direct readout
    auto rgb = amaze_demosaic(raw_path, true);                 // AMaZE via LibRaw
    if (params.channel_weights && gain_map_out)
        *gain_map_out = compute_colour_gain_map(rgb, params.channel_weights);
    auto amaze = amaze_desaturate_rgb(rgb);
    // ... normalize, compute diff, wavelet decompose, alpha map,
    //     spatially-adaptive scale-1 treatment, reconstruct ...
}
```

**File: `src/amaze_hybrid.cpp`** (~68 lines) — simpler hybrid (no wavelet):
Same pattern but with notch filter instead of wavelet decomposition.

### Pipeline Flow (`src/pipeline_runner.cpp`)

```
1. load_raw(path)                    → RawImage
2. linearise(raw)                    → Apply ADC LUT
3. subtract_black(raw)               → ProcessingBuffer (float32)
4. normalise_channels(buf, wb_mul)   → Equalise R/G/B/G2 gains
5. equalise_channel_noise(buf)       → Optional noise adjustment
6. apply_colour_filter(buf, weights) → Virtual B&W filter
7. [Fusion mode switch]              → MonoImage
   - amaze_hybrid_wavelet: calls amaze_hybrid_wavelet(raw_path, buf, ...)
   - amaze_hybrid: calls amaze_hybrid(raw_path, buf, ...)
   - amaze: early-return path, calls amaze_desaturate(raw_path)
   - (other modes: direct, adaptive, frequency, residual, native, direct-notch)
8. apply gain map (hybrid modes only)
9. denoise, sharpen, output
```

**Critical detail:** For hybrid modes (`amaze_hybrid`, `amaze_hybrid_wavelet`), step 6
is SKIPPED — the colour filter is not applied to `buf`. Instead, the filter effect is
applied post-fusion via a gain map computed from AMaZE's RGB output. This is because
LibRaw's AMaZE can't see the filter. See `pipeline_runner.cpp` lines 293–297:
```cpp
bool is_hybrid = (opts.fusion == Options::FusionMode::amaze_hybrid ||
                  opts.fusion == Options::FusionMode::amaze_hybrid_wavelet);
if (!is_hybrid)
    raw_mono::apply_colour_filter(buf, filter_weights);
```

### CLI Options (`src/cli_options.h`)

```cpp
enum class FusionMode {
    direct, adaptive, frequency, residual, direct_notch,
    amaze, amaze_hybrid, amaze_hybrid_wavelet, native
};
FusionMode fusion = FusionMode::amaze_hybrid_wavelet;  // default
```

Parsed in `src/cli_parser.cpp` from `--fusion <mode>` strings: `amaze`, `amaze-hybrid`,
`amaze-hybrid-wavelet`, `native`, `adaptive`, `direct`, `frequency`, `residual`,
`direct-notch`.

## Implementation Plan

### Step 1: Download and Adapt AMaZE Source

**Create `src/amaze_demosaic.h`** — Internal header:
```cpp
#pragma once
#include <vector>

namespace raw_mono {

struct AmazeResult {
    std::vector<float> rgb;  // interleaved [R,G,B,...], range [0,1]
    int width, height;
};

// Standalone AMaZE demosaicing on a normalized float CFA buffer.
// cfa_data: one float per pixel, range [0,1]
// filters: LibRaw-style CFA bitmask
// top_margin, left_margin: CFA phase offsets for FC() alignment
// clip_pt: highlight threshold in [0,1] space (1.0 for WB-normalized data)
AmazeResult amaze_demosaic_buffer(
    const float* cfa_data,
    int width, int height,
    unsigned filters,
    int top_margin, int left_margin,
    float clip_pt = 1.0f);

} // namespace raw_mono
```

**Create `src/amaze_demosaic.cpp`** — Adapted AMaZE (~1400 lines):

Download `amaze_demosaic_RT.cc` from the GPL3 pack repo. Adapt the I/O layer only:

| Original (LibRaw) | Adapted (standalone) |
|--------------------|----------------------|
| `void CLASS amaze_demosaic_RT()` | `AmazeResult amaze_demosaic_buffer(const float* cfa_data, int width, int height, unsigned filters, int top_margin, int left_margin, float clip_pt)` |
| `image[indx][FC(rr,cc)]` read | `cfa_data[indx]` (already [0,1] float) |
| `image[indx][c] = CLIP(65535*val)` write | `rgb_out[indx*3+c] = val` (keep as [0,1] float) |
| `FC(row,col)` via LibRaw member | Local macro using `filters`/`top_margin`/`left_margin` params |
| `clip_pt = min(pre_mul[])` | `clip_pt` from parameter (1.0 for normalized data) |
| All algorithm internals | **Unchanged** — same math, same constants, same tile structure |

**`clip_pt` rationale:** In LibRaw, `clip_pt = min(pre_mul[])` because the CFA data
hasn't been WB-normalized yet. `pre_mul` indicates future amplification per channel;
the channel with the smallest multiplier is closest to clipping. AMaZE uses `HCLIP(x) =
MIN(clip_pt, x)` for conservative interpolation near highlights. In our pipeline, WB
normalization has already been applied (stage 4), so all channels are in a uniform [0,1]
domain. Setting `clip_pt = 1.0` means highlight protection triggers only for genuinely
clipped pixels. This is correct.

Define all helper macros locally inside the file:
```cpp
#define TS 512
#define SQR(x) ((x)*(x))
#define MIN(a,b) ((a) < (b) ? (a) : (b))
#define MAX(a,b) ((a) > (b) ? (a) : (b))
#define LIM(x,min,max) MAX(min,MIN(x,max))
#define ULIM(x,y,z) ((y) < (z) ? LIM(x,y,z) : LIM(x,z,y))
#define HCLIP(x) MIN(clip_pt,x)
#define FC(row,col) \
    ((int)(filters >> (((((row)+top_margin) << 1 & 14) \
    | (((col)+left_margin) & 1)) << 1)) & 3)
```

Keep OpenMP pragmas. Keep per-tile malloc/free pattern. Keep mirror-reflection borders.

### Step 2: Add `amaze_demosaic_native()` Adapter

**In `include/raw_mono/amaze_desat.h`**, add:
```cpp
// AMaZE demosaic from ProcessingBuffer (no file re-read).
AmazeRgbImage amaze_demosaic_native(const ProcessingBuffer& buf);
```

**In `src/amaze_desat.cpp`**, add implementation:
```cpp
#include "amaze_demosaic.h"  // internal header

AmazeRgbImage amaze_demosaic_native(const ProcessingBuffer& buf)
{
    const int W = buf.width, H = buf.height;
    const size_t N = (size_t)W * H;

    // 1. Normalize [0, white_level] → [0, 1]
    std::vector<float> cfa_norm(N);
    float inv_wl = 1.0f / buf.white_level;
    for (size_t i = 0; i < N; ++i)
        cfa_norm[i] = std::clamp(buf.data[i] * inv_wl, 0.0f, 1.0f);

    // 2. Run AMaZE (clip_pt=1.0 for WB-normalized data)
    auto result = amaze_demosaic_buffer(
        cfa_norm.data(), W, H,
        buf.filters, buf.top_margin, buf.left_margin, 1.0f);

    // 3. Convert float RGB [0,1] → uint16 RGB [0,65535] (AmazeRgbImage format)
    AmazeRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.data.resize(N * 3);
    for (size_t i = 0; i < N * 3; ++i)
        rgb.data[i] = (uint16_t)std::clamp(result.rgb[i] * 65535.0f + 0.5f, 0.0f, 65535.0f);

    return rgb;
}
```

This returns the same `AmazeRgbImage` format as the existing `amaze_demosaic()`, so all
downstream code (desaturation, gain map, hybrid modes) works unchanged.

### Step 3: Refactor Hybrid Functions

Extract the core logic from `amaze_hybrid_wavelet()` and `amaze_hybrid()` into
`_from_rgb()` variants that accept a pre-computed `AmazeRgbImage`. The existing
functions become thin wrappers.

**In `include/raw_mono/amaze_hybrid_wavelet.h`**, add:
```cpp
// Core hybrid wavelet logic operating on pre-demosaiced RGB.
MonoImage amaze_hybrid_wavelet_from_rgb(const AmazeRgbImage& rgb,
                                        const ProcessingBuffer& buf,
                                        const HybridWaveletParams& params,
                                        std::vector<float>* gain_map_out = nullptr);
```

**In `src/amaze_hybrid_wavelet.cpp`**, refactor:
```cpp
// Core logic (all existing code moves here)
MonoImage amaze_hybrid_wavelet_from_rgb(const AmazeRgbImage& rgb,
                                        const ProcessingBuffer& buf,
                                        const HybridWaveletParams& params,
                                        std::vector<float>* gain_map_out)
{
    auto direct = bayer_to_mono(buf, 0.0f);
    if (params.channel_weights && gain_map_out)
        *gain_map_out = compute_colour_gain_map(rgb, params.channel_weights);
    auto amaze = amaze_desaturate_rgb(rgb);
    // ... (all existing wavelet decomposition, alpha map, reconstruction code) ...
    return result;
}

// LibRaw wrapper (old signature, for backward compat)
MonoImage amaze_hybrid_wavelet(const char* raw_path,
                               const ProcessingBuffer& buf,
                               const HybridWaveletParams& params,
                               std::vector<float>* gain_map_out)
{
    auto rgb = amaze_demosaic(raw_path, true);
    return amaze_hybrid_wavelet_from_rgb(rgb, buf, params, gain_map_out);
}
```

Same pattern for `amaze_hybrid.cpp` → `amaze_hybrid_from_rgb()`.

### Step 4: Add New FusionMode Enum Values

**In `src/cli_options.h`**, expand the enum:
```cpp
enum class FusionMode {
    direct, adaptive, frequency, residual, direct_notch, native,
    // Native AMaZE (buffer-based, sees colour filter in Bayer domain)
    amaze, amaze_hybrid, amaze_hybrid_wavelet,
    // LibRaw AMaZE (file-based, filter via gain map)
    amaze_libraw, amaze_libraw_hybrid, amaze_libraw_hybrid_wavelet
};
```

Default remains `FusionMode::amaze_hybrid_wavelet`, which now means the **native** variant.

### Step 5: Update CLI Parser

**In `src/cli_parser.cpp`:**

Add parsing for new strings in the `--fusion` handler:
```cpp
else if (std::strcmp(val, "amaze-libraw") == 0)
    opts.fusion = Options::FusionMode::amaze_libraw;
else if (std::strcmp(val, "amaze-libraw-hybrid") == 0)
    opts.fusion = Options::FusionMode::amaze_libraw_hybrid;
else if (std::strcmp(val, "amaze-libraw-hybrid-wavelet") == 0)
    opts.fusion = Options::FusionMode::amaze_libraw_hybrid_wavelet;
```

Update `print_help()` text to list all 6 AMaZE variants. Update the error message
listing valid modes.

### Step 6: Update Pipeline Runner

**In `src/pipeline_runner.cpp`** — this is the most complex change:

#### 6a. Colour filter logic (around line 293)

Change from:
```cpp
bool is_hybrid = (opts.fusion == Options::FusionMode::amaze_hybrid ||
                  opts.fusion == Options::FusionMode::amaze_hybrid_wavelet);
if (!is_hybrid)
    raw_mono::apply_colour_filter(buf, filter_weights);
```

To:
```cpp
// Only LibRaw hybrid modes skip the Bayer-domain filter (they use gain map instead).
// Native AMaZE modes get the filter applied directly — that's the whole point.
bool is_libraw_hybrid =
    (opts.fusion == Options::FusionMode::amaze_libraw_hybrid ||
     opts.fusion == Options::FusionMode::amaze_libraw_hybrid_wavelet);
if (!is_libraw_hybrid)
    raw_mono::apply_colour_filter(buf, filter_weights);
```

#### 6b. Pure AMaZE mode (early-return at line 117)

The existing early-return path (`FusionMode::amaze` at line 117) must be changed to
handle `FusionMode::amaze_libraw` only. The native `FusionMode::amaze` should NOT
early-return — it falls through to the normal pipeline so stages 2–6 are applied.

Change the condition at line 117 from:
```cpp
if (opts.fusion == Options::FusionMode::amaze) {
```
To:
```cpp
if (opts.fusion == Options::FusionMode::amaze_libraw) {
```

#### 6c. Stage 7 fusion dispatch (around line 392)

Add new cases for native AMaZE modes. These call `amaze_demosaic_native(buf)` then
the `_from_rgb()` variant:

```cpp
if (opts.fusion == Options::FusionMode::amaze_hybrid_wavelet) {
    auto rgb = raw_mono::amaze_demosaic_native(buf);
    mono = raw_mono::amaze_hybrid_wavelet_from_rgb(rgb, buf, hwp, nullptr);
    // No gain map — filter already applied in Bayer domain
} else if (opts.fusion == Options::FusionMode::amaze_libraw_hybrid_wavelet) {
    // Existing code (renamed from amaze_hybrid_wavelet case)
    mono = raw_mono::amaze_hybrid_wavelet(opts.input_path, buf, hwp, &gain_map);
} else if (opts.fusion == Options::FusionMode::amaze_hybrid) {
    auto rgb = raw_mono::amaze_demosaic_native(buf);
    mono = raw_mono::amaze_hybrid_from_rgb(rgb, buf, hybrid_params, nullptr);
} else if (opts.fusion == Options::FusionMode::amaze_libraw_hybrid) {
    mono = raw_mono::amaze_hybrid(opts.input_path, buf, hybrid_params, &gain_map);
} else if (opts.fusion == Options::FusionMode::amaze) {
    auto rgb = raw_mono::amaze_demosaic_native(buf);
    mono = raw_mono::amaze_desaturate_rgb(rgb);
}
```

#### 6d. Noise profile (around line 317)

Add native AMaZE modes to the list that use noise profiles:
```cpp
if (opts.noise_profile && (... || opts.fusion == Options::FusionMode::amaze_hybrid_wavelet
                              || opts.fusion == Options::FusionMode::amaze_hybrid
                              || opts.fusion == Options::FusionMode::amaze_libraw_hybrid_wavelet
                              ...))
```

#### 6e. BaselineExposure (around line 630)

Change `is_hybrid` → `is_libraw_hybrid` so native modes correctly include filter weights.

### Step 7: Update CMakeLists.txt

Add `src/amaze_demosaic.cpp` to the source list for the `raw-mono` executable.

## Verification

```bash
# Build
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DTEST_RAW_FILE=test/samples/olympus_em10.ORF
cmake --build build

# Compare native vs LibRaw AMaZE (neutral filter — should be very similar)
./build/raw-mono test/samples/olympus_em10.ORF --fusion amaze --jpeg \
    -o /tmp/native_amaze.jpg
./build/raw-mono test/samples/olympus_em10.ORF --fusion amaze-libraw --jpeg \
    -o /tmp/libraw_amaze.jpg

# Compare hybrid wavelet (neutral — should be very similar)
./build/raw-mono test/samples/olympus_em10.ORF --fusion amaze-hybrid-wavelet --jpeg \
    -o /tmp/native_hw.jpg
./build/raw-mono test/samples/olympus_em10.ORF --fusion amaze-libraw-hybrid-wavelet --jpeg \
    -o /tmp/libraw_hw.jpg

# KEY TEST: native hybrid with colour filter (the whole point of this task)
./build/raw-mono test/samples/olympus_em10.ORF --fusion amaze-hybrid-wavelet \
    --filter red --jpeg -o /tmp/native_hw_red.jpg

# Compare: LibRaw hybrid with same filter (gain map approach)
./build/raw-mono test/samples/olympus_em10.ORF --fusion amaze-libraw-hybrid-wavelet \
    --filter red --jpeg -o /tmp/libraw_hw_red.jpg

# Verify default mode still works (should use native AMaZE now)
./build/raw-mono test/samples/olympus_em10.ORF --jpeg -o /tmp/default.jpg -v
```

**Expected results:**
- Native vs LibRaw with neutral filter: visually very similar (not bit-identical due to
  float32 vs uint16 intermediate precision and slightly different preprocessing paths)
- Native hybrid with red filter: should show correct red filter effect (dark sky, bright
  foliage)
- Default mode should print "Fusion: amaze-hybrid-wavelet" and work correctly

## Notes

- **Output precision:** Native AMaZE avoids one lossy round-trip. LibRaw's path goes
  float→uint16→float (AMaZE normalizes ushort to float internally). Our path stays in
  float throughout. The final `AmazeRgbImage` output is uint16 for compatibility with
  existing `amaze_desaturate_rgb()` and `compute_colour_gain_map()`. A future optimisation
  could keep the entire path in float32.

- **DHT/RCD:** These can be added later following the exact same pattern. DHT is in
  LibRaw core (LGPL/CDDL, `src/demosaic/dht_demosaic.cpp`, ~850 lines). RCD is only in
  RawTherapee (GPL3, `rtengine/rcd_demosaic.cc`, ~420 lines) — it's not in LibRaw.

- **OpenMP:** The adapted AMaZE retains OpenMP parallelization. The project's CMakeLists.txt
  already discovers OpenMP (`find_package(OpenMP)`). Memory usage is ~67 MB per thread due
  to tile-local buffer allocations.
