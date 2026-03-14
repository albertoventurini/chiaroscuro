# Task: ML Scene Segmentation Masks

## Goal

Add ML-powered automatic masks (subject, sky, horizon, vegetation, etc.) similar
to RapidRaw's AI masking. One-click scene element selection for local
adjustments, replacing tedious manual gradient/radial placement.

**Verdict: Medium difficulty, high payoff.** The existing mask architecture is
designed for exactly this extension — adding a new shape type to
`std::variant<ShapeParams>` is the intended pattern. Main work is ONNX Runtime
integration and tensor pre/post-processing (~700-800 LOC total).

## ML Framework: ONNX Runtime (optional dependency)

- Native C++ API, PIMPL to hide headers from compile times
- CPU-only inference (~200ms per detection), no GPU required
- ~25-30 MB shared library; available on Arch as `onnxruntime` package
- Follows the SDL3 optional dependency pattern: `HAS_SEGMENTATION=1` compile gate

## Models (two complementary, ~18 MB total)

| Model | Task | Size | Input | Speed | Output |
|-------|------|------|-------|-------|--------|
| **U2-Net-P** | Subject/foreground saliency | 4.7 MB | 320x320 RGB | ~150-300ms | Per-pixel alpha [0,1] |
| **DeepLabV3 + MobileNetV3** | Semantic segmentation (sky, person, vegetation, building, water, ground) | ~13 MB | 512x512 RGB | ~100-200ms | Per-pixel class logits (21 or 150 classes) |

Horizon line = bottom edge of the sky segmentation mask (no separate model
needed).

Models NOT bundled in git — loaded at runtime from
`~/.local/share/raw-mono/models/`. A download script provides them.

## Monochrome Input Handling

Segmentation models expect 3-channel RGB. Two strategies:

1. **Preferred:** Use the `DemosaicRgbImage` already available via
   `SharedState::rgb_ref`. Color info gives much better sky/vegetation detection.
2. **Fallback:** Replicate mono luminance to 3 channels. Works reasonably for
   U2-Net subject detection (relies on edges/structure). Semantic segmentation
   degrades without color but remains usable.

**Modes WITH `DemosaicRgbImage`** (5/10 — includes the default):
`native` (default), `amaze_native`, `ahd_native`, `libraw`,
`libraw_hybrid_wavelet`

**Modes WITHOUT `DemosaicRgbImage`** (5/10 — older/simpler algorithms):
`direct`, `adaptive`, `frequency`, `residual`, `direct_notch`

Since `native` is the default, the vast majority of users will have RGB
available. The mono-only fallback only applies to legacy fusion modes.

## Resolution Strategy

Run inference at model's native low-res (320x320 or 512x512), then upsample to
working resolution. The existing guided-filter feathering step
(`mask.feathering`) already snaps coarse mask edges to scene edges using
luminance as guide — this is exactly the upsampling refinement needed, for free.

## Architecture

### New shape type in the variant

```
src/mask.h:
  ShapeParams = std::variant<..., SegmentationMaskParams>

  SegmentationMaskParams:
    - seg_type enum: subject, sky, person, vegetation, building, water, ground
    - confidence_threshold: float (default 0.5)
    - cached inference result (not serialized, re-run on load)
```

### New module: `src/segmentation.h/.cpp`

```
SegmentationEngine (PIMPL):
  - Lazy-loads ONNX sessions on first use
  - detect_subject(rgb_or_mono, w, h, channels) -> alpha map
  - segment_scene(rgb_or_mono, w, h, channels) -> class logits
  - class_alpha(logits, class_index, threshold) -> alpha map
  - Model search: ~/.local/share/raw-mono/models/ -> ./models/
```

### Integration points (existing files to modify)

| File | Change |
|------|--------|
| `src/mask.h` | Add `SegmentationMaskParams` to variant; add `DemosaicRgbImage*` to `SceneRef` |
| `src/mask.cpp` | Add `generate_segmentation_alpha()` in `generate_shape()` dispatch |
| `src/sidecar.cpp` | Add "segmentation" type to shape JSON round-trip |
| `src/preview_masks.cpp` | Add menu items (Subject, Sky, Person, etc.) + threshold slider + re-detect button |
| `src/preview.cpp` | Pass `rgb_ref` into `SceneRef` at mask generation sites |
| `CMakeLists.txt` | ONNX Runtime pkg-config discovery + conditional compile |

### Data flow

```
User clicks "Add Shape > Sky"
  -> SegmentationMaskParams{sky, threshold=0.5} created
  -> generate_mask_alpha() called
    -> First time: prepare 512x512 RGB tensor from rgb_ref (or replicated mono)
    -> Run ONNX DeepLabV3 inference (~200ms, one-shot)
    -> Cache logits in shape params
    -> Extract sky class alpha, apply threshold
    -> Bilinear upsample to target resolution
    -> Write to alpha buffer
  -> Existing feathering (guided filter) refines edges
  -> Existing blur optionally softens
  -> Alpha used for local adjustments as normal
```

## Estimated Effort

- **New code:** ~450-550 LOC (segmentation engine + test)
- **Modifications:** ~240-280 LOC across 6 existing files
- **Total:** ~700-830 LOC

## Implementation Phases

### Phase 1: Foundation
ONNX Runtime in CMake, `SegmentationEngine` with U2-Net subject detection,
variant extension, alpha generation dispatch.

### Phase 2: Persistence
Sidecar serialization, edit history compatibility, `SceneRef` RGB extension.

### Phase 3: UI
ImGui menu items, threshold slider, re-detect button, overlay support.

### Phase 4: Semantic Classes
DeepLabV3 session, class extraction (sky, person, vegetation, etc.).

### Phase 5: Polish
Model download script, docs, performance profiling.

## Risks

| Risk | Severity | Mitigation |
|------|----------|------------|
| ONNX Runtime not on all distros | Low | Optional dep; clear install docs |
| Poor accuracy on mono-only input | Medium | Prefer rgb_ref path; document best modes |
| 200ms blocks UI thread | Low | One-shot operation, not per-frame; async later if needed |
| Model file management friction | Medium | Download script; clear first-use messaging |
| Variant size with cached logits | Low | Use `shared_ptr` or external cache map |

## Verification

1. Build with `-DCMAKE_PREFIX_PATH` pointing to onnxruntime install
2. Place model files in `~/.local/share/raw-mono/models/`
3. Open a RAW in preview, create mask, add Subject shape -> verify overlay shows foreground
4. Add Sky shape -> verify overlay shows sky region
5. Adjust threshold slider -> verify mask updates
6. Save/reload sidecar -> verify segmentation shapes persist and re-detect on load
7. Build without onnxruntime -> verify clean compile, greyed-out menu items
8. `ctest --test-dir build` passes (new + existing tests)
