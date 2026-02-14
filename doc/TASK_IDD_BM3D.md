# Task: IDD-BM3D — Iterative Decoupled Denoising and Deblurring

## Goal

Implement **IDD-BM3D** (Danielyan, Katkovnik, Egiazarian 2012), the BM3D
authors' own image deblurring algorithm. IDD-BM3D uses BM3D's internal
grouping and transform-domain representations ("BM3D frames") as analysis
and synthesis operators in a decoupled optimisation, achieving high-quality
joint deblurring + denoising.

**Switchable design:** The BM3D internal refactoring required for IDD-BM3D
must preserve the existing pure-denoise API unchanged. When IDD mode is
off, `denoise_bm3d()` works exactly as before. When IDD mode is on, the
same internal infrastructure is reused for joint deblurring + denoising.

### Single-channel context

This algorithm operates on `MonoImage` — a single-channel float32 image
produced by Bayer-to-mono fusion. The original IDD-BM3D paper (Danielyan
et al. 2012) describes the algorithm for grayscale images, so no
multi-channel adaptation is needed.

Key simplifications vs. a hypothetical colour pipeline:
- **BM3D:** We use standard grayscale BM3D, not CBM3D. Block matching,
  3D transforms, and aggregation all operate on a single channel. No
  cross-channel grouping or colour-space transforms.
- **FFT deblurring step:** One real-to-complex FFT pair (not three for
  RGB). Memory for frequency-domain buffers is `W × (H/2+1) × 8` bytes,
  not tripled.
- **BM3D frame:** The overcomplete representation Φ is a single-channel
  frame. The sparsity prior acts on luminance structure only.

## Motivation

### Why IDD-BM3D over PnP-ADMM?

PnP-ADMM treats BM3D as a black box — it calls `denoise_bm3d()` ~10 times.
This works but is suboptimal because:

1. **Redundant block matching.** Each BM3D call re-discovers similar
   patches from scratch. IDD-BM3D caches the grouping structure and reuses
   it across iterations.

2. **Suboptimal regularisation.** PnP-ADMM's BM3D denoiser doesn't "know"
   about the deblurring step — it treats each intermediate estimate as an
   independent noisy image. IDD-BM3D formulates a Nash equilibrium where
   the denoiser and deblurrer co-optimise.

3. **BM3D-frame representation.** IDD-BM3D exploits the fact that BM3D's
   grouping + 3D transform defines an overcomplete representation (a
   "frame") of the image. This frame has better sparsity properties than
   any fixed basis, which produces better regularisation.

The tradeoff: IDD-BM3D requires refactoring BM3D internals, while
PnP-ADMM does not.

### When to use each

| | IDD-BM3D | PnP-ADMM |
|---|---|---|
| Quality | Best classical (per the paper's benchmarks, 2012 SOTA) | Very good |
| Speed | ~30 outer iters × streaming frame pass | ~10 outer iters × full BM3D |
| Implementation effort | High (BM3D refactoring) | Low (BM3D as black box) |
| BM3D code changes | Yes — refactor internals | None |

**Recommendation:** Implement PnP-ADMM first as a quick win. Implement
IDD-BM3D later if PnP-ADMM quality is insufficient.

**Quality caveat:** The paper's benchmarks are from 2012. More recent
methods (IRCNN, deep-learning approaches) may outperform IDD-BM3D. The
claim is "best among classical (non-learned) methods using BM3D priors,"
not "best overall."

## Background

### IDD-BM3D Algorithm Overview

The image deblurring problem:

```
minimise_x  (1/2)||Ax - b||²  subject to  x ∈ "natural images"
```

IDD-BM3D solves this by alternating between two decoupled objectives:

**Objective 1 (Deblurring):** Find `x` that matches the blurred observation

```
x^{k+1} = argmin_x  (1/2)||Ax - b||²  +  (μ/2)||x - Φ^T θ^k||²
```

where `Φ` is the BM3D frame analysis operator, `Φ^T` is the synthesis
(adjoint) operator, and `θ^k` are the transform-domain coefficients from
the previous denoising step.

**Important approximation:** The closed-form Fourier-domain solution (see
pseudocode below) assumes `Φ^T Φ ≈ I`, i.e. the BM3D frame is
approximately tight. In practice, Kaiser-windowed overlap-add aggregation
makes this only approximately true. This is a standard approximation in the
literature and is acceptable, but it means convergence may be slower than
the theoretical rate. The doc states this explicitly so implementers
understand the x-update is an approximation, not exact.

**Objective 2 (Denoising):** Find coefficients `θ` that are sparse

```
θ^{k+1} = S_λ(Φ x^{k+1})
```

where `S_λ` is a shrinkage operator (hard thresholding or Wiener filtering)
applied in the BM3D transform domain.

This alternation converges to a Nash equilibrium: `x` is the best
deblurred image given `θ`, and `θ` is the best sparse representation
given `x`.

### Reference

Danielyan, Katkovnik, Egiazarian (2012). "BM3D Frames and Variational
Image Deblurring." IEEE Transactions on Image Processing, 21(4).
[arXiv:1106.6180](https://arxiv.org/abs/1106.6180)

## Current BM3D Implementation — Critical Details

Understanding the exact current code is essential for a correct
refactoring. Every detail here is verified against the actual source.

### Coordinate system: RELATIVE offsets

Block matching stores **relative offsets** `(dx, dy)` from the reference
position `(rx, ry)`. The `Group3D::insert()` method receives
`(dx = sx - rx, dy = sy - ry)`:

```cpp
// bm3d_stage1.cpp line 100-104
int dx = sx - rx;
int dy = sy - ry;
if (dx == 0 && dy == 0) continue;
float d = patch_distance(padded.data(), rx, ry, sx, sy, pw, max_dist);
group.insert(dx, dy, d, max_dist);
```

`Group3D::fill_values()` receives an **already-offset** image pointer
`padded.data() + ry * pw + rx` and calls `Patch2D::load(image, dx, dy,
stride)`. This means patch pixel access is: `image[(dy + r) * stride +
dx + c]`, which with the pre-offset pointer resolves to
`padded[(ry + dy + r) * pw + (rx + dx + c)]` = the absolute position.

**Any refactoring must preserve this relative-offset convention.**

### Group3D processing (one group at a time)

The current code uses a **streaming, one-group-at-a-time architecture**.
A thread-local `Group3D` object (~1 KB stack allocation) is reused for
every reference position. This is critical for memory efficiency.

**Stage 1 flow** (per reference position):
```
1. Block match → group.insert(dx, dy, dist, max_dist)
2. group.fill_values(padded + ry*pw + rx, pw)  // truncates to power-of-2
3. For each patch: transform_2d_dct()           // in-place
4. If num > 1: group.hadamard_1d()              // in-place
5. threshold = 2.7 * sigma * sqrt(group.num)    // PER-GROUP, depends on num
6. group.hard_threshold(threshold)              // sets group.nonzeros
7. Inverse Hadamard + scale by 1/num
8. For each patch: inv_transform_2d_dct()
9. weight = 1.0 / max(1, group.nonzeros)        // PER-GROUP agg weight
10. Accumulate: numer/denom += Kaiser * weight * patch_values
```

Note: `threshold` (step 5) and `weight` (step 9) both depend on
**per-group** `num` and `nonzeros`. They vary across groups.

**Stage 2 flow** (per reference position):
```
1. Block match on BASIC image → group_basic.insert(...)
2. Copy positions to group_noisy (same dx, dy for both)
3. group_basic.fill_values(pad_basic + ry*pw + rx, pw)
4. Sync group_noisy.num/log_num from group_basic (after power-of-2 truncation)
5. group_noisy.fill_values(pad_noisy + ry*pw + rx, pw)
6. Both: transform_2d_bior(), then hadamard_1d()
7. sigma_sq_num = sigma² * group_basic.num       // PER-GROUP
8. wie_wgt_sum = group_noisy.wiener_filter(group_basic, sigma_sq_num)
9. Inverse Hadamard + scale, inv_transform_2d_bior() on group_noisy
10. weight = 1.0 / max(eps, wie_wgt_sum)          // PER-GROUP agg weight
11. Accumulate group_noisy patches into numer/denom
```

Key Stage 2 differences from Stage 1:
- Block matching on basic (cleaner) image, distance threshold = `2σ²N`
  (half of Stage 1's `4σ²N`)
- TWO groups at same positions: noisy (for filtering) + basic (for guide)
- Bior-1.5 transform instead of DCT
- Wiener filtering instead of hard thresholding
- Aggregation weight from Wiener weight sum, not nonzeros count

### Padding

Both stages pad the image internally by `SWIN_RADIUS = 16` pixels on all
sides via edge replication. All positions `(rx, ry)` and offsets `(dx, dy)`
are in **padded coordinates**. The reference position loop runs from
`(pad, pad)` to `(pad + height - PSIZE, pad + width - PSIZE)`.

### OpenMP strategy

```cpp
#pragma omp parallel
{
    Group3D group;                      // thread-local, stack-allocated
    std::vector<float> local_numer(pw * ph, 0.0f);  // thread-local
    std::vector<float> local_denom(pw * ph, 0.0f);  // thread-local

    #pragma omp for schedule(dynamic, 16)
    for (int ry = ...; ry <= ...; ry += pstep) {
        for (int rx = ...; rx <= ...; rx += pstep) {
            // ... process one group, accumulate into local_numer/denom ...
        }
    }

    #pragma omp critical
    {
        for (i) { numer[i] += local_numer[i]; denom[i] += local_denom[i]; }
    }
}
```

Each thread: ~1 KB for Group3D + 2 × (pw × ph × 4 bytes) for accumulators.
For 4640×3472 + padding: ~2 × 77 MB = ~154 MB per thread. With 8 threads:
~1.2 GB. This is the dominant memory cost.

### DCT coefficient initialisation (latent issue)

`bm3d_transform.cpp` uses a non-thread-safe lazy init pattern:

```cpp
static float dct_coeff[8][8];
static bool dct_initialised = false;
static void init_dct_coefficients() {
    if (dct_initialised) return;  // NO synchronisation
    // ... compute coefficients ...
    dct_initialised = true;
}
```

This is technically a data race under C++17 rules (file-scope static with
manual guard, not function-local static). In practice benign (all threads
write identical values) but should be fixed during refactoring. Fix:
convert to a function-local static or use `std::call_once`.

## Implementation Plan

### Architectural Decision: Streaming Design (Not Store-All)

**The previous version of this doc proposed storing all block-matching
groups and transform coefficients simultaneously. This is infeasible —
~1.8M groups × ~4 KB per GroupCoeffs = ~7 GB. The design below preserves
the current streaming, one-group-at-a-time architecture.**

The refactoring factors the per-group processing steps into callable
functions while keeping the outer loop that iterates over reference
positions. For IDD-BM3D, we decouple block matching from processing:

1. **Block matching pass**: iterate over reference positions, store only
   the compact match results (positions + counts). ~129 MB for a full image.
2. **Processing pass(es)**: iterate over stored match results, load patches
   from the current image, transform/shrink/inverse-transform/accumulate —
   one group at a time, same streaming pattern as today.

IDD-BM3D runs one matching pass, then many processing passes (one per
outer iteration) against different images (the evolving estimate `x^k`).

### Phase 1: BM3D Internal Refactoring

#### Item 0: Extract shared constants and utilities

**New file:** `src/bm3d/bm3d_common.h`

Currently, `PSIZE`, `MAX_SIMILAR`, `SWIN_RADIUS`, `HARD_THRES_MUL`, the
`Kaiser[64]` window array, and `patch_distance()` are all duplicated as
file-local statics in both `bm3d_stage1.cpp` and `bm3d_stage2.cpp`. The
new `bm3d_match.cpp` and `bm3d_process.cpp` files need access to these.

```cpp
#ifndef RAW_MONO_BM3D_COMMON_H
#define RAW_MONO_BM3D_COMMON_H

#include <cmath>

namespace raw_mono {
namespace bm3d_impl {

static constexpr int PSIZE = 8;          // patch size
static constexpr int MAX_SIMILAR = 16;   // max similar patches
static constexpr int SWIN_RADIUS = 16;   // search window radius
static constexpr float HARD_THRES_MUL = 2.7f;

// 8x8 Kaiser window (beta=2.0, from IPOL reference).
// Defined inline to avoid ODR issues across translation units.
inline const float Kaiser[64] = {
    0.1924f, 0.2989f, 0.3846f, 0.4325f, 0.4325f, 0.3845f, 0.2989f, 0.1924f,
    0.2989f, 0.4642f, 0.5974f, 0.6717f, 0.6717f, 0.5974f, 0.4642f, 0.2989f,
    0.3846f, 0.5974f, 0.7688f, 0.8644f, 0.8644f, 0.7689f, 0.5974f, 0.3846f,
    0.4325f, 0.6717f, 0.8644f, 0.9718f, 0.9718f, 0.8644f, 0.6717f, 0.4325f,
    0.4325f, 0.6717f, 0.8644f, 0.9718f, 0.9718f, 0.8644f, 0.6717f, 0.4325f,
    0.3846f, 0.5974f, 0.7688f, 0.8644f, 0.8644f, 0.7689f, 0.5974f, 0.3846f,
    0.2989f, 0.4642f, 0.5974f, 0.6717f, 0.6717f, 0.5974f, 0.4642f, 0.2989f,
    0.1924f, 0.2989f, 0.3846f, 0.4325f, 0.4325f, 0.3845f, 0.2989f, 0.1924f,
};

// Compute L2 distance between two 8x8 patches with early exit.
// Shared by block matching in both stages and in bm3d_match.cpp.
inline float patch_distance(const float* img, int x1, int y1,
                             int x2, int y2, int stride, float max_dist)
{
    float dist = 0;
    for (int r = 0; r < PSIZE; r++) {
        const float* row1 = img + (y1 + r) * stride + x1;
        const float* row2 = img + (y2 + r) * stride + x2;
        for (int c = 0; c < PSIZE; c++) {
            float d = row1[c] - row2[c];
            dist += d * d;
        }
        if (dist > max_dist) return dist;  // early exit
    }
    return dist;
}

} // namespace bm3d_impl
} // namespace raw_mono

#endif
```

After creating `bm3d_common.h`, update `bm3d_stage1.cpp` and
`bm3d_stage2.cpp` to `#include "bm3d_common.h"` and remove their
file-local definitions of `PSIZE`, `MAX_SIMILAR`, `SWIN_RADIUS`,
`HARD_THRES_MUL`, `Kaiser[]`, and `patch_distance()`. The new files
(`bm3d_match.cpp`, `bm3d_process.cpp`) include `bm3d_common.h` directly.

This is a prerequisite for all subsequent items.

#### Item 1: Compact block-matching result storage

**New file:** `src/bm3d/bm3d_match.h`

Store only what's needed to reconstruct a group: reference position,
number of matches, and relative offsets. Distances are only needed during
matching and are discarded.

```cpp
#ifndef RAW_MONO_BM3D_MATCH_H
#define RAW_MONO_BM3D_MATCH_H

#include <cstdint>
#include <vector>

namespace raw_mono {
namespace bm3d_impl {

static constexpr int BM3D_MAX_SIMILAR = 16;

// Compact per-group match result. Stores relative offsets only.
// Layout: 4 + 4 + 1 + 1 + (2 padding) + 16*2 + 16*2 = 76 bytes per group
// (compiler pads to align int16_t arrays to 2-byte boundary after uint8_t fields,
// and pads struct to a multiple of 4 due to leading int members).
struct CompactMatch {
    int ref_x, ref_y;                     // reference position (padded coords)
    uint8_t raw_count;                    // matched count before power-of-2
    uint8_t num;                          // after power-of-2 truncation
    int16_t dx[BM3D_MAX_SIMILAR];         // relative x offsets
    int16_t dy[BM3D_MAX_SIMILAR];         // relative y offsets
    // Note: offsets are in [-SWIN_RADIUS, +SWIN_RADIUS] = [-16, +16],
    // which fits in int16_t.
    // CONVENTION: dx[0]=0, dy[0]=0 is always the reference patch. This is
    // enforced by block_match_all() and relied upon by stream_process().
};

// All block-matching results for an image.
struct MatchTable {
    std::vector<CompactMatch> groups;
    int padded_width  = 0;                // dimensions of the padded image
    int padded_height = 0;
    int pad           = 0;                // padding size (SWIN_RADIUS)
    int pstep         = 0;                // reference patch step
    int orig_width    = 0;                // unpadded dimensions
    int orig_height   = 0;
};

// Perform block matching on a (pre-padded) image.
// match_image: the image to compute distances on (padded, pw × ph).
// max_dist_mult: 4.0 for Stage 1 (or IDD), 2.0 for Stage 2.
//
// Returns a MatchTable with one CompactMatch per reference position.
// Reference positions: (pad..pad+height-PSIZE) × (pad..pad+width-PSIZE)
// stepped by pstep. Total groups: ceil((h-PSIZE)/pstep) × ceil((w-PSIZE)/pstep).
//
// Thread-safe: uses thread-local Group3D for matching.
MatchTable block_match_all(const float* match_image,
                           int orig_width, int orig_height,
                           int pad, int pstep,
                           float sigma, float max_dist_mult);

} // namespace bm3d_impl
} // namespace raw_mono

#endif
```

**Memory estimate:** For 4640×3472 with pstep=3:
- Reference positions: ~((4640-8)/3 + 1) × ((3472-8)/3 + 1) ≈ 1544 × 1155
  = ~1.78M groups
- At 76 bytes per CompactMatch (including alignment padding): **~129 MB**
- With pstep=4: ~1.0M groups → ~73 MB

This is comparable to BM3D's per-thread accumulator buffers (~77 MB each)
and is acceptable.

**Implementation of `block_match_all()`:**

```cpp
// src/bm3d/bm3d_match.cpp

MatchTable block_match_all(const float* match_image,
                           int orig_width, int orig_height,
                           int pad, int pstep,
                           float sigma, float max_dist_mult)
{
    const int pw = orig_width + 2 * pad;
    const int ph = orig_height + 2 * pad;
    const float max_dist = max_dist_mult * sigma * sigma * PSIZE * PSIZE;

    const int ry_begin = pad;
    const int ry_end   = pad + orig_height - PSIZE;
    const int rx_begin = pad;
    const int rx_end   = pad + orig_width - PSIZE;

    // Pre-calculate number of groups for pre-allocation
    int ny = 0;
    for (int ry = ry_begin; ry <= ry_end; ry += pstep) ny++;
    int nx = 0;
    for (int rx = rx_begin; rx <= rx_end; rx += pstep) nx++;

    MatchTable mt;
    mt.groups.resize(static_cast<size_t>(ny) * nx);
    mt.padded_width  = pw;
    mt.padded_height = ph;
    mt.pad           = pad;
    mt.pstep         = pstep;
    mt.orig_width    = orig_width;
    mt.orig_height   = orig_height;

    #pragma omp parallel
    {
        Group3D group;  // thread-local, for insert/sort

        #pragma omp for schedule(dynamic, 16)
        for (int gy = 0; gy < ny; gy++) {
            int ry = ry_begin + gy * pstep;
            for (int gx = 0; gx < nx; gx++) {
                int rx = rx_begin + gx * pstep;

                group.reset();
                for (int sy = ry - SWIN_RADIUS; sy <= ry + SWIN_RADIUS; sy++) {
                    if (sy < 0 || sy + PSIZE > ph) continue;
                    for (int sx = rx - SWIN_RADIUS; sx <= rx + SWIN_RADIUS; sx++) {
                        if (sx < 0 || sx + PSIZE > pw) continue;
                        int dx = sx - rx, dy = sy - ry;
                        if (dx == 0 && dy == 0) continue;
                        float d = patch_distance(match_image,
                                                 rx, ry, sx, sy, pw, max_dist);
                        group.insert(dx, dy, d, max_dist);
                    }
                }

                // Power-of-2 truncation — deliberately decoupled from
                // fill_values(). In the current code, fill_values() both
                // truncates num to a power-of-2 AND loads pixel values.
                // Here we truncate during matching (to store the final num
                // in CompactMatch) and let fill_values() re-truncate
                // harmlessly during processing (since cm.num is already a
                // power-of-2, the re-truncation is a no-op).
                // DO NOT remove this — stream_process() relies on cm.num
                // being a power-of-2 when it reconstructs Group3D.
                int log_n = 0, n = group.num;
                while (n > 1) { n >>= 1; log_n++; }
                int num_po2 = 1 << log_n;

                // Store compactly
                size_t gi = static_cast<size_t>(gy) * nx + gx;
                CompactMatch& cm = mt.groups[gi];
                cm.ref_x     = rx;
                cm.ref_y     = ry;
                cm.raw_count = static_cast<uint8_t>(group.num);
                cm.num       = static_cast<uint8_t>(num_po2);
                // Patch 0 is always the reference (0,0)
                cm.dx[0] = 0;
                cm.dy[0] = 0;
                for (int p = 1; p < num_po2; p++) {
                    cm.dx[p] = static_cast<int16_t>(group.patches[p].x);
                    cm.dy[p] = static_cast<int16_t>(group.patches[p].y);
                }
            }
        }
    }

    return mt;
}
```

#### Item 2: Generic streaming processing function

Instead of separate analyse/synthesise APIs that store all coefficients,
provide a **streaming processing function** that iterates over a
`MatchTable` and applies a caller-supplied per-group operation. This
preserves the one-group-at-a-time memory pattern.

**New file:** `src/bm3d/bm3d_process.h`

```cpp
#ifndef RAW_MONO_BM3D_PROCESS_H
#define RAW_MONO_BM3D_PROCESS_H

#include "bm3d_match.h"
#include "bm3d_group.h"

namespace raw_mono {
namespace bm3d_impl {

// Per-group processing result returned by callbacks.
struct GroupResult {
    float agg_weight;   // aggregation weight (1/nonzeros or 1/wie_wgt_sum)
};

// Callback signatures use raw function pointers + void* ctx rather than
// std::function to avoid heap allocation in the hot loop (~1.78M calls).
// This prevents capturing lambdas but the ctx pointer provides state access.

// Callback signature for Stage 1-style processing.
// Receives a Group3D with patches already loaded from `image`.
// Must: apply forward transform, shrinkage, inverse transform (in-place).
// Returns: GroupResult with aggregation weight.
using ProcessGroupFn = GroupResult (*)(Group3D& group, float sigma, void* ctx);

// Callback signature for Stage 2-style processing (two images).
// Receives two groups: `group` loaded from primary image, `guide` loaded
// from the guide image, at the same matched positions.
// Must: transform both, filter group using guide, inverse transform group.
// Returns: GroupResult with aggregation weight.
using ProcessDualGroupFn = GroupResult (*)(Group3D& group, Group3D& guide,
                                          float sigma, void* ctx);

// Stream-process all groups from a MatchTable against a single image.
// For each group: load patches from `padded_image`, call `process_fn`,
// accumulate results into numer/denom with Kaiser window.
// Then extract output: output[r*w+c] = numer/denom (with fallback).
//
// padded_image: pre-padded image (mt.padded_width × mt.padded_height).
// fallback_image: used when denom==0 (usually the noisy input, unpadded).
// output: unpadded output buffer (mt.orig_width × mt.orig_height).
void stream_process(const MatchTable& mt,
                    const float* padded_image,
                    const float* fallback_image,
                    float* output,
                    ProcessGroupFn process_fn,
                    float sigma,
                    void* ctx);

// Stream-process with two images (for Stage 2 / Wiener).
// primary_padded: image to filter (padded, typically noisy).
// guide_padded: guide image (padded, typically basic estimate).
// Both must have dimensions mt.padded_width × mt.padded_height.
void stream_process_dual(const MatchTable& mt,
                         const float* primary_padded,
                         const float* guide_padded,
                         const float* fallback_image,
                         float* output,
                         ProcessDualGroupFn process_fn,
                         float sigma,
                         void* ctx);

} // namespace bm3d_impl
} // namespace raw_mono

#endif
```

**Implementation of `stream_process()`:**

```cpp
void stream_process(const MatchTable& mt,
                    const float* padded_image,
                    const float* fallback_image,
                    float* output,
                    ProcessGroupFn process_fn,
                    float sigma,
                    void* ctx)
{
    const int pw = mt.padded_width;
    const int ph = mt.padded_height;
    const size_t buf_size = static_cast<size_t>(pw) * ph;
    const int pad = mt.pad;
    const int num_groups = static_cast<int>(mt.groups.size());

    std::vector<float> numer(buf_size, 0.0f);
    std::vector<float> denom(buf_size, 0.0f);

    #pragma omp parallel
    {
        Group3D group;
        std::vector<float> local_numer(buf_size, 0.0f);
        std::vector<float> local_denom(buf_size, 0.0f);

        #pragma omp for schedule(dynamic, 64)
        for (int gi = 0; gi < num_groups; gi++) {
            const CompactMatch& cm = mt.groups[gi];
            if (cm.num == 0) continue;

            // Reconstruct Group3D from CompactMatch.
            // We set num and patch positions, then call fill_values() which
            // handles power-of-2 truncation (harmless no-op since cm.num is
            // already a power-of-2) and sets log_num internally.
            group.num = cm.num;
            for (int p = 0; p < cm.num; p++) {
                group.patches[p].x = cm.dx[p];
                group.patches[p].y = cm.dy[p];
            }

            // Load patch values using the SAME convention as current code:
            // image pointer pre-offset to reference position, relative offsets.
            const float* ref_ptr = padded_image + cm.ref_y * pw + cm.ref_x;
            group.fill_values(ref_ptr, pw);
            // After fill_values: group.num == cm.num (unchanged, already po2)
            // and group.log_num is set correctly.

            // Caller-defined processing (transform, shrink, inverse)
            GroupResult result = process_fn(group, sigma, ctx);

            // Aggregation with Kaiser window (identical to current code)
            float weight = result.agg_weight;
            for (int p = 0; p < group.num; p++) {
                int px = cm.ref_x + group.patches[p].x;
                int py = cm.ref_y + group.patches[p].y;
                for (int r = 0; r < PSIZE; r++) {
                    for (int c = 0; c < PSIZE; c++) {
                        int idx = (py + r) * pw + px + c;
                        float k = Kaiser[r * 8 + c];
                        local_numer[idx] += k * weight
                            * group.patches[p].values[r * 8 + c];
                        local_denom[idx] += k * weight;
                    }
                }
            }
        }

        #pragma omp critical
        {
            for (size_t i = 0; i < buf_size; i++) {
                numer[i] += local_numer[i];
                denom[i] += local_denom[i];
            }
        }
    } // omp parallel

    // Extract result (with fallback for uncovered pixels)
    const int w = mt.orig_width, h = mt.orig_height;
    for (int r = 0; r < h; r++) {
        for (int c = 0; c < w; c++) {
            int idx = (r + pad) * pw + c + pad;
            float d = denom[idx];
            output[r * w + c] = (d > 0.0f)
                ? numer[idx] / d
                : fallback_image[r * w + c];
        }
    }
}
```

**Implementation of `stream_process_dual()`:**

```cpp
void stream_process_dual(const MatchTable& mt,
                          const float* primary_padded,
                          const float* guide_padded,
                          const float* fallback_image,
                          float* output,
                          ProcessDualGroupFn process_fn,
                          float sigma,
                          void* ctx)
{
    const int pw = mt.padded_width;
    const int ph = mt.padded_height;
    const size_t buf_size = static_cast<size_t>(pw) * ph;
    const int pad = mt.pad;
    const int num_groups = static_cast<int>(mt.groups.size());

    std::vector<float> numer(buf_size, 0.0f);
    std::vector<float> denom(buf_size, 0.0f);

    #pragma omp parallel
    {
        Group3D group;       // primary (to be filtered)
        Group3D guide;       // guide (for Wiener weights)
        std::vector<float> local_numer(buf_size, 0.0f);
        std::vector<float> local_denom(buf_size, 0.0f);

        #pragma omp for schedule(dynamic, 64)
        for (int gi = 0; gi < num_groups; gi++) {
            const CompactMatch& cm = mt.groups[gi];
            if (cm.num == 0) continue;

            // Set positions for BOTH groups (same matched positions).
            // This mirrors bm3d_stage2.cpp lines 109-113 where
            // group_noisy gets positions copied from group_basic.
            group.num = cm.num;
            guide.num = cm.num;
            for (int p = 0; p < cm.num; p++) {
                group.patches[p].x = cm.dx[p];
                group.patches[p].y = cm.dy[p];
                guide.patches[p].x = cm.dx[p];
                guide.patches[p].y = cm.dy[p];
            }

            // Load values from different images at the same positions.
            const float* ref_primary = primary_padded + cm.ref_y * pw + cm.ref_x;
            const float* ref_guide   = guide_padded   + cm.ref_y * pw + cm.ref_x;
            guide.fill_values(ref_guide, pw);
            // CRITICAL: sync num/log_num from guide to primary AFTER
            // fill_values() truncates. This matches bm3d_stage2.cpp
            // lines 118-120 where group_noisy syncs from group_basic
            // after fill_values() has truncated group_basic.
            group.num = guide.num;
            group.log_num = guide.log_num;
            group.fill_values(ref_primary, pw);

            // Caller-defined dual processing (transform, Wiener, inverse)
            GroupResult result = process_fn(group, guide, sigma, ctx);

            // Aggregation: accumulate PRIMARY group (not guide)
            float weight = result.agg_weight;
            for (int p = 0; p < group.num; p++) {
                int px = cm.ref_x + group.patches[p].x;
                int py = cm.ref_y + group.patches[p].y;
                for (int r = 0; r < PSIZE; r++) {
                    for (int c = 0; c < PSIZE; c++) {
                        int idx = (py + r) * pw + px + c;
                        float k = Kaiser[r * 8 + c];
                        local_numer[idx] += k * weight
                            * group.patches[p].values[r * 8 + c];
                        local_denom[idx] += k * weight;
                    }
                }
            }
        }

        #pragma omp critical
        {
            for (size_t i = 0; i < buf_size; i++) {
                numer[i] += local_numer[i];
                denom[i] += local_denom[i];
            }
        }
    } // omp parallel

    // Extract result (identical to stream_process)
    const int w = mt.orig_width, h = mt.orig_height;
    for (int r = 0; r < h; r++) {
        for (int c = 0; c < w; c++) {
            int idx = (r + pad) * pw + c + pad;
            float d = denom[idx];
            output[r * w + c] = (d > 0.0f)
                ? numer[idx] / d
                : fallback_image[r * w + c];
        }
    }
}
```

Key difference from `stream_process()`: two `Group3D` objects per
iteration, `fill_values()` called on both with the same positions but
different image data, and the critical `num`/`log_num` sync from guide
to primary after `fill_values()` truncates the guide group.

#### Item 3: Refactor bm3d_stage1 using the new infrastructure

**Goal:** `bm3d_stage1()` produces functionally equivalent output
(max pixel difference < 1e-5 on synthetic 64×64 images, < 1e-4 on full
RAW) using `block_match_all()` + `stream_process()`.

```cpp
// Stage 1 callback
static GroupResult stage1_process(Group3D& group, float sigma, void* /*ctx*/)
{
    // Forward 3D transform: 2D DCT + Hadamard
    for (int p = 0; p < group.num; p++)
        group.patches[p].transform_2d_dct();
    if (group.num > 1)
        group.hadamard_1d();

    // Hard threshold (PER-GROUP: threshold depends on group.num)
    float threshold = 2.7f * sigma * std::sqrt((float)group.num);
    group.hard_threshold(threshold);

    // Inverse 3D transform
    if (group.num > 1) {
        group.hadamard_1d();
        float inv_num = 1.0f / group.num;
        for (int p = 0; p < group.num; p++)
            for (int i = 0; i < 64; i++)
                group.patches[p].values[i] *= inv_num;
    }
    for (int p = 0; p < group.num; p++)
        group.patches[p].inv_transform_2d_dct();

    // Aggregation weight (PER-GROUP: depends on nonzeros)
    GroupResult res;
    res.agg_weight = (group.nonzeros > 0) ? 1.0f / group.nonzeros : 1.0f;
    return res;
}

void bm3d_stage1(const float* noisy, float* basic,
                  int width, int height, float sigma, int pstep)
{
    // Pad image (same as current code)
    const int pad = SWIN_RADIUS;
    // ... padding code ...

    // Block matching
    MatchTable mt = block_match_all(padded.data(), width, height,
                                    pad, pstep, sigma, 4.0f);

    // Stream-process with Stage 1 callback
    stream_process(mt, padded.data(), noisy, basic,
                   stage1_process, sigma, nullptr);
}
```

#### Item 4: Refactor bm3d_stage2 using the new infrastructure

Stage 2 requires loading patches from two images at the same positions.
The dual callback handles this:

```cpp
// Stage 2 callback
static GroupResult stage2_process(Group3D& group_noisy, Group3D& group_basic,
                                   float sigma, void* /*ctx*/)
{
    // Forward 3D transform: 2D Bior + Hadamard (both groups)
    for (int p = 0; p < group_basic.num; p++) {
        group_basic.patches[p].transform_2d_bior();
        group_noisy.patches[p].transform_2d_bior();
    }
    if (group_basic.num > 1) {
        group_basic.hadamard_1d();
        group_noisy.hadamard_1d();
    }

    // Wiener filtering (PER-GROUP: sigma_sq_num depends on group.num)
    float sigma_sq_num = sigma * sigma * group_basic.num;
    float wie_wgt_sum = group_noisy.wiener_filter(group_basic, sigma_sq_num);

    // Inverse 3D transform (noisy group only)
    if (group_noisy.num > 1) {
        group_noisy.hadamard_1d();
        float inv_num = 1.0f / group_noisy.num;
        for (int p = 0; p < group_noisy.num; p++)
            for (int i = 0; i < 64; i++)
                group_noisy.patches[p].values[i] *= inv_num;
    }
    for (int p = 0; p < group_noisy.num; p++)
        group_noisy.patches[p].inv_transform_2d_bior();

    // Aggregation weight
    GroupResult res;
    res.agg_weight = (wie_wgt_sum > 0.0f) ? 1.0f / wie_wgt_sum : 1.0f;
    return res;
}

void bm3d_stage2(const float* noisy, const float* basic, float* output,
                  int width, int height, float sigma, int pstep)
{
    const int pad = SWIN_RADIUS;
    // ... pad both images ...

    // Block matching on BASIC image with tighter threshold (2.0 vs 4.0)
    MatchTable mt = block_match_all(pad_basic.data(), width, height,
                                    pad, pstep, sigma, 2.0f);

    // Stream-process with dual callback
    stream_process_dual(mt, pad_noisy.data(), pad_basic.data(),
                        noisy, output, stage2_process, sigma, nullptr);
}
```

The full `stream_process_dual()` implementation is shown in Item 2 above.
It handles the critical `num`/`log_num` sync between guide and primary
groups, matching `bm3d_stage2.cpp` lines 118-120.

#### Item 5: Fix DCT initialisation race

While refactoring, fix the latent data race in `bm3d_transform.cpp`:

```cpp
// Replace:
static float dct_coeff[8][8];
static bool dct_initialised = false;
static void init_dct_coefficients() { if (dct_initialised) return; ... }

// With a function-local static, which is thread-safe in C++11+
// (the compiler generates the necessary synchronisation):
struct DctTable {
    float c[8][8];
};

static const DctTable& get_dct_table() {
    static const DctTable table = []() {
        DctTable t{};
        const float pi = 3.14159265358979323846f;
        const float alpha0 = std::sqrt(1.0f / 8.0f);
        const float alphak = std::sqrt(2.0f / 8.0f);
        for (int k = 0; k < 8; k++) {
            float alpha = (k == 0) ? alpha0 : alphak;
            for (int n = 0; n < 8; n++)
                t.c[k][n] = alpha * std::cos(pi * (n + 0.5f) * k / 8.0f);
        }
        return t;
    }();
    return table;
}

// Usage in forward_dct2_8x8 / inverse_dct2_8x8:
const auto& dct = get_dct_table();
// ... dct.c[k][n] ...
```

#### Item 6: Verify existing denoise is unchanged

**Acceptance criteria (functionally equivalent, not bit-exact):**

The refactored stages may produce slightly different floating-point results
because:
- The OpenMP iteration order over groups may differ (pre-computed MatchTable
  uses a flat index vs nested ry/rx loops with `schedule(dynamic, 16)`)
- Thread-local accumulation buffer reduction order may change

This is acceptable. The criteria are:

1. All existing `test_denoise_*` and `test_pipeline_*` tests pass.
2. On a 64×64 synthetic image (uniform + step edge): max pixel difference
   < 1e-5 × white_level between old and new code.
3. On the full test RAW file (`test/samples/olympus_em10.ORF`): max pixel
   difference < 1e-4 × white_level.
4. PSNR between old and new output > 80 dB (effectively identical for any
   visual purpose).

**Do NOT aim for bit-exact results.** The floating-point accumulation order
will change and that's fine.

### Phase 2: IDD-BM3D Implementation

#### Item 7: IDD-BM3D core loop

**New files:** `src/idd_bm3d.cpp`, `include/raw_mono/idd_bm3d.h`

```cpp
// include/raw_mono/idd_bm3d.h
#ifndef RAW_MONO_IDD_BM3D_H
#define RAW_MONO_IDD_BM3D_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/denoise.h"

namespace raw_mono {

struct IddBm3dParams {
    // PSF parameters (note: default 0.5 means calling idd_bm3d_sharpen()
    // with default params WILL perform sharpening — the caller must set
    // psf_sigma <= 0 or outer_iters <= 0 to disable)
    float psf_sigma     = 0.5f;    // Gaussian PSF sigma (pixels)

    // IDD-BM3D parameters
    int   outer_iters   = 30;      // outer iterations (paper: 50, practical: 20-30)
    float mu            = 0.0f;    // regularisation weight (0 = auto)

    // BM3D parameters
    int   pstep         = 3;       // patch step for block matching

    // Noise estimation — provide sigma_noise directly, OR provide
    // noise_coeffs + raw_white_level + eff_gain for automatic estimation.
    // If sigma_noise > 0, it is used directly.
    // If sigma_noise == 0 and noise_coeffs != nullptr, sigma is estimated
    // from the noise profile at the image's median signal level.
    // If both are zero/null, sigma is estimated via MAD.
    float sigma_noise   = 0.0f;    // noise stdev in pixel units (0 = auto)
    const NoiseCoeffs* noise_coeffs = nullptr;
    float raw_white_level = 0.0f;
    float eff_gain[4]   = {1.0f, 1.0f, 1.0f, 1.0f};

    // Block matching refresh interval (0 = match once, never refresh)
    int   rematch_interval = 0;

    // Convergence
    float convergence   = 5e-4f;   // ||x^{k+1} - x^k||_∞ / white_level
    bool  verbose       = false;
};

// Joint deblurring + denoising via IDD-BM3D.
// Modifies img in-place. No-op when psf_sigma <= 0 or outer_iters <= 0.
// Requires FFTW3 (single precision). Returns without action if FFTW
// is not available at compile time.
void idd_bm3d_sharpen(MonoImage& img, const IddBm3dParams& params = {});

} // namespace raw_mono
#endif
```

**Algorithm (complete pseudocode, addressing all reviewer issues):**

```
Input:  b (observed image, MonoImage, kept as const copy)
        h (PSF kernel, Gaussian with psf_sigma)
        σ (noise standard deviation)
        μ (regularisation weight)

// ── Precompute (once) ──
Pad b → b_padded (edge replication, pad = SWIN_RADIUS = 16)
H = FFT2(h_zeropadded_to_image_size)  // PSF in frequency domain
H_conj = conj(H)
H_sq = |H|²
B = FFT2(b)

// ── Initial estimate ──
x = copy of b                          // start from observation
x_padded = pad(x)                      // working padded buffer

// ── Block matching (once on initial estimate) ──
mt = block_match_all(x_padded, w, h, pad, pstep, σ, 4.0)

// ── IDD-BM3D outer loop ──
For k = 1 to outer_iters:
    x_prev = copy of x

    // ── Denoising step: BM3D frame analysis + shrinkage + synthesis ──
    // This is a streaming pass: one group at a time, using idd_process_fn
    // which does DCT + Hadamard + hard_threshold + inverse.
    Re-pad x → x_padded
    phi_t_theta = stream_process(mt, x_padded, x, idd_process_fn, σ, ...)
    // phi_t_theta = Φ^T S_λ(Φ x)  (the denoised-via-frame estimate)

    // Handle uncovered pixels (denom==0): use x (current estimate)
    // This is already handled by stream_process's fallback.

    // ── Deblurring step (Fourier domain) ──
    // Solve: x^{k+1} = argmin (1/2)||Ax - b||² + (μ/2)||x - phi_t_theta||²
    //
    // APPROXIMATION: This assumes Φ^T Φ ≈ I, so the μ-penalty term
    // simplifies to (μ/2)||x - phi_t_theta||². The exact formulation
    // would require (μ/2)||Φx - θ||² = (μ/2) x^T Φ^T Φ x - ...,
    // giving (A^H A + μ Φ^T Φ) x = A^H b + μ Φ^T θ, which is not
    // diagonalisable in Fourier domain when Φ^T Φ ≠ I.
    //
    // With the approximation:
    // X = (H_conj .* B + μ * FFT2(phi_t_theta)) / (H_sq + μ)
    PHI = FFT2(phi_t_theta)
    X = (H_conj .* B + μ * PHI) ./ (H_sq + μ)
    x = clamp(real(IFFT2(X)) / (w*h), 0, white_level)   // FFTW normalisation

    // ── Optional: refresh block matching ──
    if rematch_interval > 0 && k % rematch_interval == 0:
        Re-pad x → x_padded
        mt = block_match_all(x_padded, w, h, pad, pstep, σ, 4.0)

    // ── Convergence check ──
    max_change = max_i |x[i] - x_prev[i]| / white_level
    if verbose: print iteration, max_change
    if max_change < convergence: break

Output: x (write back to img.data)
```

**The IDD processing callback:**

```cpp
static GroupResult idd_hard_threshold_process(Group3D& group,
                                               float sigma, void* /*ctx*/)
{
    // Identical to stage1_process — same transform, same threshold formula.
    // The only difference from standard BM3D Stage 1 is that this callback
    // is called on different images across IDD iterations.
    for (int p = 0; p < group.num; p++)
        group.patches[p].transform_2d_dct();
    if (group.num > 1)
        group.hadamard_1d();

    float threshold = 2.7f * sigma * std::sqrt((float)group.num);
    group.hard_threshold(threshold);

    if (group.num > 1) {
        group.hadamard_1d();
        float inv_num = 1.0f / group.num;
        for (int p = 0; p < group.num; p++)
            for (int i = 0; i < 64; i++)
                group.patches[p].values[i] *= inv_num;
    }
    for (int p = 0; p < group.num; p++)
        group.patches[p].inv_transform_2d_dct();

    GroupResult res;
    res.agg_weight = (group.nonzeros > 0) ? 1.0f / group.nonzeros : 1.0f;
    return res;
}
```

#### Item 8: Internal copy of observed image

The algorithm needs the original blurry observation `b` throughout all
iterations (for the `B = FFT2(b)` term in the x-update). Since
`idd_bm3d_sharpen()` takes `MonoImage&` (in-place), the implementation
must make an internal copy of `img.data` before modifying it:

```cpp
void idd_bm3d_sharpen(MonoImage& img, const IddBm3dParams& params) {
    // Keep original observation (needed in every iteration)
    const std::vector<float> observed(img.data);  // ~61 MB copy
    // ... B = FFT2(observed) precomputed once ...
    // ... img.data is modified as x^k evolves ...
}
```

#### Item 9: PSF construction for FFT

The existing `capture_sharpen.cpp` uses spatial-domain Gaussian blur via
`gaussian_blur()`. IDD-BM3D uses FFT-domain multiplication. To ensure
consistency:

```cpp
// Build a Gaussian PSF kernel, zero-padded to image size, with the
// kernel centred at (0,0) using wrap-around for FFT compatibility.
static std::vector<float> build_psf_fft(float sigma, int w, int h) {
    int radius = std::max(1, (int)std::ceil(3.0f * sigma));
    std::vector<float> psf(w * h, 0.0f);
    float sum = 0;
    for (int y = -radius; y <= radius; ++y)
        for (int x = -radius; x <= radius; ++x) {
            float v = std::exp(-0.5f * (x*x + y*y) / (sigma * sigma));
            int py = (y + h) % h;  // wrap-around for FFT
            int px = (x + w) % w;
            psf[py * w + px] = v;
            sum += v;
        }
    for (auto& v : psf) v /= sum;
    return psf;
}
```

Note: this PSF is constructed at the **unpadded** image dimensions for the
FFT x-update. The BM3D frame operations work on padded images. These are
different coordinate spaces — the x-update operates on the unpadded image
`x`, and `phi_t_theta` (output of `stream_process`) is also unpadded.

The existing `auto_radius.cpp`'s `estimate_psf_sigma()` output is directly
usable as `psf_sigma` here — both produce a Gaussian sigma in pixel units.
Verify at implementation time that the scale is consistent by checking
`estimate_psf_sigma()` returns values in the expected range (typically
0.3–1.5 pixels for capture sharpening).

#### Item 9b: FFTW usage details

**Plan type:** Use `fftwf_plan_dft_r2c_2d` (real-to-complex) and
`fftwf_plan_dft_c2r_2d` (complex-to-real) for efficiency. These
operate on a **half-complex** output of size `w × (h/2 + 1)` complex
values (stored as `fftwf_complex`, i.e. `float[2]`). All frequency-
domain element-wise operations (H_conj .* B, H_sq + μ, etc.) must
operate on this half-complex layout, not a full `w × h` complex array.

```cpp
#include <fftw3.h>

// Allocate frequency-domain buffers (half-complex layout)
const int fft_n = w * (h / 2 + 1);
fftwf_complex* H_fft     = fftwf_alloc_complex(fft_n);
fftwf_complex* B_fft     = fftwf_alloc_complex(fft_n);
fftwf_complex* freq_buf  = fftwf_alloc_complex(fft_n);  // reusable scratch

// Create plans ONCE, before the iteration loop.
// FFTW_MEASURE takes ~1s to optimise but amortises over 30+ iterations.
// Use FFTW_ESTIMATE only if startup latency is critical.
fftwf_plan fwd_plan = fftwf_plan_dft_r2c_2d(w, h, spatial_buf, freq_buf,
                                              FFTW_MEASURE);
fftwf_plan inv_plan = fftwf_plan_dft_c2r_2d(w, h, freq_buf, spatial_buf,
                                              FFTW_MEASURE);

// x-update in frequency domain (half-complex element-wise ops):
for (int i = 0; i < fft_n; i++) {
    float hr = H_fft[i][0], hi = H_fft[i][1];  // H
    float br = B_fft[i][0], bi = B_fft[i][1];  // B = FFT(observed)
    float pr = freq_buf[i][0], pi_v = freq_buf[i][1];  // PHI = FFT(phi_t_theta)
    float h_sq = hr * hr + hi * hi;              // |H|²
    float denom = h_sq + mu;
    // H_conj .* B = (hr - j*hi)(br + j*bi) = (hr*br + hi*bi) + j(hr*bi - hi*br)
    freq_buf[i][0] = (hr * br + hi * bi + mu * pr) / denom;
    freq_buf[i][1] = (hr * bi - hi * br + mu * pi_v) / denom;
}

// Inverse FFT + FFTW normalisation
fftwf_execute(inv_plan);
float inv_n = 1.0f / (float)(w * h);
for (int i = 0; i < w * h; i++)
    spatial_buf[i] = std::clamp(spatial_buf[i] * inv_n, 0.0f, white_level);

// Cleanup (after all iterations):
fftwf_destroy_plan(fwd_plan);
fftwf_destroy_plan(inv_plan);
fftwf_free(H_fft); fftwf_free(B_fft); fftwf_free(freq_buf);
```

**FFTW thread safety:** FFTW plan creation (`fftwf_plan_*`) is **not
thread-safe**. All plans must be created from the main thread before
the OpenMP parallel regions begin. Plan *execution* (`fftwf_execute`)
is thread-safe and can be called concurrently with different buffers.
Since IDD-BM3D's FFT x-update runs sequentially (not inside OpenMP),
this is straightforward — create plans once at the start, destroy at
the end.

**FFTW wisdom:** For repeated runs on the same image size, consider
saving/loading FFTW wisdom (`fftwf_export_wisdom_to_filename` /
`fftwf_import_wisdom_from_filename`). This is optional — `FFTW_MEASURE`
takes ~1s which is negligible compared to the 4-8 minute total runtime.

#### Item 10: Two-stage IDD-BM3D (optional enhancement)

The paper's full algorithm uses two stages:

**IDD-Stage 1:** DCT + hard thresholding (as in Item 7)
**IDD-Stage 2:** Bior-1.5 + Wiener filtering (guided by Stage 1 output)

For Stage 2, the Wiener guide is computed by running the frame analysis
on the Stage 1 output. This requires the `stream_process_dual()` function
with the same `stage2_process` callback used in the refactored
`bm3d_stage2()`.

```
x_basic = idd_stage1(b, H, σ, 30 iters)       // DCT + hard threshold

// Re-match on the improved estimate
mt2 = block_match_all(pad(x_basic), w, h, pad, pstep, σ, 2.0)

// Stage 2: Wiener guided by x_basic
For k = 1 to 20:
    // Dual streaming pass: patches from x^k (primary) and x_basic (guide)
    phi_t_theta = stream_process_dual(mt2, pad(x), pad(x_basic),
                                      x, stage2_process, σ, ...)
    // x-update (same FFT step)
    X = (H_conj .* B + μ * FFT2(phi_t_theta)) / (H_sq + μ)
    x = clamp(IFFT2(X) / N, 0, wl)
```

Start with single-stage (Item 7) and add two-stage later.

#### Item 11: Parameter auto-tuning

**μ (regularisation weight):**

```cpp
float mu = params.mu;
if (mu <= 0.0f) {
    // Heuristic: μ = c / (σ_noise / white_level)²
    // Higher noise → higher μ → more regularisation
    // c chosen empirically; 0.5 is a reasonable starting point.
    float snr = sigma_noise / img.white_level;
    mu = 0.5f / (snr * snr);
}
```

For 12-bit images (white_level ≈ 4095):
- Low noise (σ ≈ 10): snr ≈ 0.0024, μ ≈ 84,000
- Moderate noise (σ ≈ 50): snr ≈ 0.012, μ ≈ 3,400
- High noise (σ ≈ 100): snr ≈ 0.024, μ ≈ 840

Practical range: μ ∈ [500, 100000]. The constant `c = 0.5` is a
starting point — expect to tune it empirically. If results are
over-smoothed, reduce c; if ringing persists, increase c.

**σ_noise units:** Must be in the same pixel-value units as the image
data (0 to white_level). This matches the existing BM3D convention in
`denoise.cpp` where sigma is estimated in image units.

**Convergence threshold:** Default 5e-4, which is **stricter** (smaller)
than RL's 1e-3. IDD-BM3D converges more slowly than RL, so a stricter
threshold allows more iterations to run before early-exit fires, giving
the algorithm more time to reach its equilibrium. The appropriate
threshold may need tuning — this is different from RL's convergence
landscape.

### Phase 3: Pipeline Integration

#### Item 12: CLI and `--sharpen-method` infrastructure

The `--sharpen-method` CLI option does not exist yet. This task or the
PnP-ADMM task (whichever is implemented first) must add it:

```cpp
// cli_options.h
enum class SharpenMethod { rl, pnp_admm, idd_bm3d, none };
SharpenMethod sharpen_method = SharpenMethod::rl;  // default

// cli_parser.cpp
// --sharpen-method rl|admm|idd    Sharpening algorithm (default: rl)
// --idd-iterations N              IDD-BM3D outer iterations (default: 30)
// --idd-mu F                      IDD-BM3D regularisation weight (0 = auto)
```

If PnP-ADMM is implemented first and adds the `--sharpen-method` enum,
this task only adds the `idd_bm3d` variant. If this task is first, add
the full enum with all three options (rl and idd_bm3d active, pnp_admm
as a stub).

#### Item 13: Joint denoise+sharpen mode

When `--sharpen-method idd` is active, the standalone BM3D denoise step
is redundant. The pipeline should skip it and let IDD-BM3D handle both:

```cpp
if (opts.sharpen_method == SharpenMethod::idd_bm3d) {
    // IDD-BM3D performs joint denoise+sharpen
    if (opts.denoise && opts.verbose)
        std::printf("  IDD-BM3D performs joint denoising; "
                    "standalone denoise step skipped.\n");
    // ... call idd_bm3d_sharpen() ...
} else {
    if (opts.denoise)
        mono = denoise_bm3d(mono, dp);
    if (opts.sharpen)
        capture_sharpen(mono, sp);
}
```

## Switchable Design — How Pure Denoise Stays Unchanged

```
                                denoise_bm3d()
                                    │
                    ┌───────────────┼───────────────┐
                    │               │               │
               pad image       bm3d_stage1()   bm3d_stage2()
                    │               │               │
                    │    ┌──────────┴──┐   ┌───────┴────────┐
                    │    │ block_match │   │ block_match    │
                    │    │ _all()      │   │ _all(basic,    │
                    │    │ (noisy,4.0) │   │  2.0)          │
                    │    │             │   │                │
                    │    │ stream_     │   │ stream_        │
                    │    │ process()   │   │ process_dual() │
                    │    │ (stage1_cb) │   │ (stage2_cb)    │
                    │    └─────────────┘   └────────────────┘
                    │
        ┌───────────┴─────────────┐
        │    idd_bm3d_sharpen()   │
        │                         │
        │  block_match_all(x⁰)   │  ← match once
        │                         │
        │  for k = 1..K:          │
        │    stream_process(mt,   │  ← reuse match, new image each iter
        │      pad(x^k), ...)     │
        │    FFT x-update         │
        │                         │
        └─────────────────────────┘
```

To "switch off" IDD: don't call `idd_bm3d_sharpen()`. The refactored
`bm3d_stage1/2` use the same `block_match_all()` + `stream_process()` as
IDD but are self-contained — they match and process in one call, exactly
as before. `denoise_bm3d()` output is unchanged.

The IDD code (`src/idd_bm3d.cpp`) can be excluded from the build if FFTW
is not available:

```cmake
if(FFTW3F_FOUND)
    target_sources(raw-mono PRIVATE src/idd_bm3d.cpp)
    target_compile_definitions(raw-mono PRIVATE HAS_FFTW3=1)
    target_link_libraries(raw-mono PRIVATE PkgConfig::FFTW3F)
endif()
```

## Performance Estimate

### Phase 1 overhead (refactored denoise)

The refactoring splits the single streaming loop into:
1. `block_match_all()` — one pass over all reference positions (matching)
2. `stream_process()` — one pass over all groups (processing)

This adds:
- ~129 MB for the `MatchTable` (vs 0 in the current code)
- One extra iteration over the MatchTable to reconstruct groups
- Near-zero additional compute (same operations, different loop structure)

**Expected: denoise runtime unchanged within 5%.** The MatchTable
allocation is a one-time cost amortised over the full processing pass.

### IDD-BM3D runtime

Per outer iteration:
- Re-pad x: ~10ms (memcpy with edge replication)
- `stream_process()`: ~8-15s with OpenMP (same cost as one BM3D stage,
  minus block matching). This is the dominant cost.
- FFT x-update: ~50ms (2 FFTs + element-wise ops, FFTW multi-threaded)
- **Total per iteration: ~8-15s**

For 30 iterations: **~4-8 minutes** on 4640×3472 with OpenMP.

Block matching (if refreshed every 10 iterations): adds ~5s per refresh
= ~15s total for 3 refreshes across 30 iterations. Negligible vs the
frame processing cost.

**Comparison:**
- Current RL deconvolution: ~2s (5 iterations)
- Current BM3D denoise: ~10-60s (depends on threading)
- PnP-ADMM: ~2-7 min (10 iters × full BM3D)
- IDD-BM3D: ~4-8 min (30 iters × frame pass, no block matching per iter)

### Memory

| Component | Size (4640×3472) |
|---|---|
| MatchTable | ~129 MB |
| Padded images (x_padded, observed copy) | ~130 MB |
| FFTW buffers (H, B, freq_buf) | ~100 MB |
| Per-thread accumulators (8 threads × 2 × 77 MB) | ~1.2 GB |
| **Total** | **~1.6 GB** |

This is comparable to the current BM3D memory usage (dominated by per-
thread accumulators). The MatchTable adds ~129 MB but doesn't change the
overall order of magnitude.

## Testing

### Phase 1 tests (BM3D refactoring)

1. **Functional equivalence test:** Run `denoise_bm3d()` on a 64×64
   synthetic image (uniform region + step edge + gradient) before and
   after refactoring. Max pixel difference < 1e-5 × white_level.

2. **Full-image equivalence test:** Run on test RAW file. Max pixel
   difference < 1e-4 × white_level. PSNR between old and new > 80 dB.

3. **All existing test_denoise_* tests pass.**

4. **All existing test_pipeline_* tests pass.**

5. **Block matching consistency test:** Run `block_match_all()` and verify
   the stored CompactMatch entries reconstruct groups that produce the same
   patch values when loaded (compared to inline block matching).

6. **Stream process round-trip test:** Run `stream_process()` with an
   identity callback (no transform, no shrinkage, weight=1). The output
   should approximate the input (not exact due to Kaiser window overlap;
   verify max difference < 0.01 × white_level).

### Phase 2 tests (IDD-BM3D)

7. **No-op test:** `psf_sigma = 0` or `outer_iters = 0` → output equals
   input (no copy made, early return).

8. **Known blur recovery:** Create a sharp 128×128 synthetic image (step
   edge), convolve with known Gaussian PSF (sigma=1.0), add small noise
   (sigma=5). Run IDD-BM3D with correct PSF sigma. Verify edge contrast
   is recovered (edge gradient magnitude > 1.5× the blurred value).

9. **Convergence test:** Verify that `max_change` decreases over
   iterations (need not be monotonic, but should trend downward) and that
   early termination fires when convergence threshold is met.

10. **Noise reduction test:** Create uniform image + Gaussian noise.
    Run IDD-BM3D with very small PSF sigma (near-identity blur). Output
    variance should be lower than input (denoising works even without
    significant blur).

11. **Halo comparison:** On the same blurred step edge, compare overshoot
    magnitude (max pixel value exceeding original) for:
    - Plain RL (5 iterations)
    - IDD-BM3D (30 iterations)
    IDD-BM3D should produce less overshoot.

### Integration tests (require TEST_RAW_FILE)

12. **Full pipeline test:** Run `--sharpen-method idd` on test RAW file.
    When `--sharpen-method idd` is active, it replaces both the standalone
    denoise step and `--capture-sharpen`; the PSF sigma is taken from
    `--idd-psf-sigma` (or auto-estimated). Verify output is a valid
    JPEG/DNG.

13. **Joint mode test:** Run with `--denoise --sharpen-method idd`.
    Verify standalone denoise is skipped (check verbose output).

## Codebase Context

This section provides the exact types, APIs, and build patterns needed
to implement IDD-BM3D in a fresh conversation without reading external
files.

### MonoImage (defined in `include/raw_mono/bayer_to_mono.h`)

```cpp
namespace raw_mono {
struct MonoImage {
    std::vector<float> data;   // [row * width + col], row-major
    int width  = 0;
    int height = 0;
    float white_level = 0.0f;  // e.g. 4095.0 for 12-bit
};
} // namespace raw_mono
```

### DenoiseParams and denoise_bm3d() (defined in `include/raw_mono/denoise.h`)

```cpp
namespace raw_mono {
struct DenoiseParams {
    float sigma = 0.0f;           // 0 = auto-estimate
    float strength = 1.0f;        // scales sigma (0 = no-op, 1 = full)
    const NoiseCoeffs* noise_coeffs = nullptr;  // from noise profile
    float raw_white_level = 0.0f;
    float eff_gain[4] = {1, 1, 1, 1};
    int pstep = 3;                // patch step (3 = quality, 4 = faster)
};

MonoImage denoise_bm3d(const MonoImage& input, const DenoiseParams& params = {});
} // namespace raw_mono
```

### Existing BM3D source files (`src/bm3d/`)

```
src/bm3d/
├── bm3d_group.h / .cpp    # Group3D (MAX_SIMILAR=16 patches, insert/sort/fill)
├── bm3d_patch.h / .cpp    # Patch2D (8×8 values, load from image)
├── bm3d_stage1.h / .cpp   # Stage 1: DCT + hard thresholding
├── bm3d_stage2.h / .cpp   # Stage 2: Bior-1.5 + Wiener filtering
└── bm3d_transform.h / .cpp # DCT-II, Bior-1.5, Hadamard transforms
```

Phase 1 of this task adds:
```
src/bm3d/
├── bm3d_common.h           # Shared constants (PSIZE, Kaiser[], patch_distance())
├── bm3d_match.h / .cpp     # CompactMatch, MatchTable, block_match_all()
└── bm3d_process.h / .cpp   # stream_process(), stream_process_dual()
```

### Noise estimation functions to extract

The following functions are currently `static` in `src/denoise.cpp` and
must be extracted to `src/noise_estimate.h/.cpp` (shared with PnP-ADMM):

```cpp
// Estimate sigma from darktable noise profile at the image's median signal level.
// Uses per-channel (a,b) Poisson-Gaussian coefficients, weighted-averaged
// across Bayer channels using eff_gain[].
float estimate_sigma_from_profile(const MonoImage& img,
                                  const NoiseCoeffs& coeffs,
                                  float raw_white_level,
                                  const float eff_gain[4]);

// Estimate sigma via Donoho MAD on finest-scale wavelet detail coefficients.
// Fallback when no noise profile is available.
float estimate_sigma_mad(const MonoImage& img);
```

### Options struct pattern

```cpp
// src/cli_options.h
enum class SharpenMethod { rl, pnp_admm, idd_bm3d, none };

struct Options {
    // ... existing fields ...
    // Capture sharpening
    bool  sharpen             = false;
    float sharpen_sigma       = 0.0f;
    int   sharpen_iterations  = 5;
    float sharpen_damping     = 0.0f;
    bool  no_sharpen_mask     = false;
    // Add new fields here:
    // SharpenMethod sharpen_method = SharpenMethod::rl;
    // int   idd_iterations = 30;
    // float idd_mu         = 0.0f;  // 0 = auto
};
```

### Pipeline integration points

`src/pipeline_runner.cpp` has **two** code paths that apply capture
sharpening — both must be updated:
1. **AMaZE-only path** (~line 122): constructs `CaptureSharpParams`,
   calls `capture_sharpen(mono, sp)`.
2. **Main pipeline path** (~line 536): same pattern with auto-sigma.

When adding IDD-BM3D, wrap both in a `sharpen_method` switch. When
`--sharpen-method idd` is active, skip the standalone `denoise_bm3d()`
call and let `idd_bm3d_sharpen()` handle joint denoise+sharpen.

### FFTW3 CMake integration

```cmake
# Add to CMakeLists.txt:
pkg_check_modules(FFTW3F REQUIRED IMPORTED_TARGET fftw3f)

# For the main executable:
target_link_libraries(raw-mono PRIVATE PkgConfig::FFTW3F)

# For test executables that need FFTW:
target_link_libraries(test_idd_bm3d PRIVATE PkgConfig::FFTW3F)
```

### Build and test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DTEST_RAW_FILE=test/samples/olympus_em10.ORF
cmake --build build
ctest --test-dir build
```

### Test framework

Tests use project-local macros (no external framework):

```cpp
#define RUN_TEST(fn) do { ++tests_run; printf("  %-50s ", #fn); \
    try { fn(); ++tests_passed; printf("PASS\n"); } \
    catch (const std::exception& e) { printf("FAIL: %s\n", e.what()); } \
    } while(0)
#define ASSERT(cond) do { if (!(cond)) \
    throw std::runtime_error("assertion failed: " #cond); } while(0)
#define ASSERT_NEAR(a, b, tol) // checks |a - b| <= tol

int main() {
    RUN_TEST(test_foo);
    printf("\n%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
```

See `test/test_denoise.cpp` for a full example.

## Dependencies

- **Phase 1 (refactoring): no new dependencies.** Pure internal
  restructuring.
- **Phase 2 (IDD-BM3D): FFTW3** (single precision).
  - pkg-config module: `fftw3f`
  - Arch Linux: `pacman -S fftw`
  - Debian/Ubuntu: `apt install libfftw3-dev`
  - Same dependency as PnP-ADMM; whichever is built first adds it.

## What NOT to Do

- Do NOT change the `denoise_bm3d()` public API or its output behaviour.
- Do NOT store all transform coefficients simultaneously — use the
  streaming one-group-at-a-time pattern for processing.
- Do NOT use absolute coordinates in CompactMatch — keep relative offsets
  `(dx, dy)` matching the existing `Group3D::insert()` / `fill_values()`
  convention.
- Do NOT use a single global threshold for `hard_threshold_coeffs` —
  the threshold is `2.7 * σ * sqrt(group.num)` and varies per group.
  Same for Wiener: `σ² * group.num` varies per group.
- Do NOT aim for bit-exact results after refactoring. Floating-point
  accumulation order will differ; functional equivalence (< 1e-4) is
  the target.
- Do NOT divide `numer/denom` without a zero guard — pixels not covered
  by any group have `denom = 0` and must fall back to the input value.
- Do NOT make Phase 1 conditional on FFTW — the refactored internals
  are useful independently (cleaner code, enables future extensions).
- Do NOT expose `Patch2D` or `Group3D` in public headers (`include/
  raw_mono/`). All BM3D internal types (`Group3D`, `Patch2D`,
  `MatchTable`, `CompactMatch`, `ProcessGroupFn`, `ProcessDualGroupFn`,
  `stream_process*`) live in `src/bm3d/` headers and are in the
  `bm3d_impl` namespace. They are internal infrastructure, not part of
  the public API. The only public header is `include/raw_mono/idd_bm3d.h`
  which exposes `IddBm3dParams` and `idd_bm3d_sharpen()`.

## Implementation Order

1. **Phase 1 first** (Items 0-6): Extract shared constants (Item 0),
   refactor BM3D, verify denoise unchanged. This is valuable independently
   — cleaner internal structure, enables IDD-BM3D and future enhancements.
2. **Phase 2** (Items 7-11, including 9b): Implement IDD-BM3D core using
   the refactored streaming infrastructure + FFTW.
3. **Phase 3** (Items 12-13): Pipeline integration and CLI.

Phase 1 can be done without FFTW. Phase 2 requires FFTW (same dependency
as PnP-ADMM — implement whichever is first, the dependency is shared).
