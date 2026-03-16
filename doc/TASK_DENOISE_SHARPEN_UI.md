# Task: Add Denoise & Capture Sharpen UI Controls

## Context

Denoise (wavelet) and capture sharpen (RL deconvolution) are fully implemented as CLI-only pipeline stages (`--denoise`, `--capture-sharpen`). They operate on linear MonoImage data upstream of display processing. This task adds interactive UI controls for both in the preview window, following the existing patterns for filter/structure/clarity controls.

Key constraint: these are **upstream linear operations** — they must modify `filtered_scene` before any display processing, similar to how filter weight changes work today.

## Pipeline Order

In `pipeline_runner.cpp` the order is: **denoise → filter gain → sharpen**. The preview replicates this using the existing `neutral_mono` (`filter_neutral`) as the starting point — it's already post-CLI-denoise, pre-filter. No extra copy needed.

```
neutral_mono (already available in preview via DrawState::neutral_mono)
  → [UI wavelet denoise] → denoised_cache
  → [filter gain map] → gain_applied
  → [capture sharpen] → filtered_scene
  → [display chain: exposure, tone, structure, clarity, gamma]
```

## Changes by File

### 1. `src/display_processing.h` — Add fields to `UserParams`

```cpp
// After crop_aspect (line 32):
float denoise_strength    = 0.0f;   // 0 = off, range 0.0–2.0
float sharpen_sigma       = 0.0f;   // 0 = off, range 0.0–3.0
int   sharpen_iterations  = 5;      // range 1–20
bool  sharpen_mask        = true;   // noise-aware blend mask
```

Global-only (not per-mask) — these are upstream linear operations.

### 2. `src/sidecar.cpp` — Serialize/deserialize

In `user_params_to_json()` (~line 175) add the 4 fields. In `user_params_from_json()` (~line 202) add `.contains()` guarded reads (backward-compat with old sidecars).

### 3. `src/edit_history.cpp` — Update `UserParams` equality

Add the 4 new field comparisons to `operator==` (lines 61–77).

### 4. `src/preview_state.h` — Declare new section function

Add after the existing section declarations (line 322):

```cpp
void draw_detail_section(DrawState& s, float slider_w, bool& any_active);
```

### 5. `src/preview_widgets.cpp` — New `draw_detail_section()`

**Denoise** subsection:
- `SliderFloat("Strength##denoise", &s.dp.user.denoise_strength, 0.0, 2.0)` — sets `s.dirty = true`

**Capture Sharpen** subsection:
- `SliderFloat("Sigma##sharpen", &s.dp.user.sharpen_sigma, 0.0, 3.0)` — sets `s.dirty = true`
- `SliderInt("Iterations##sharpen", &s.dp.user.sharpen_iterations, 1, 20)` — greyed out when sigma == 0
- `Checkbox("Noise mask##sharpen", &s.dp.user.sharpen_mask)` — greyed out when sigma == 0

All follow existing patterns: `IsItemActive()` → `s.last_active_control`, `any_active` tracking.

### 6. `src/preview_layout.cpp` — Wire up section

In global mode (lines 249–267), add after "Effects" / before `draw_reset_button()` (after line 265):

```cpp
if (StyledSection("Detail", false)) {
    draw_detail_section(s, slider_w, any_active);
}
```

Also add the forward declaration at the top (after line 27):
```cpp
void draw_detail_section(DrawState& s, float slider_w, bool& any_active);
```

Only shown in global mode (not mask mode).

### 7. `src/engine_state.h` — Add cache fields to `EngineState`

After the existing filter cache block (line 39), add:

```cpp
// Denoise cache
MonoImage denoised_cache;
float applied_denoise_strength = -1.0f;  // tracks what's baked in

// Sharpen tracking
float applied_sharpen_sigma = -1.0f;
int   applied_sharpen_iters = -1;
bool  applied_sharpen_mask = true;
```

### 8. `src/pipeline_runner.h` / `pipeline_runner.cpp` — Store ISO + bits for sharpen noise mask

`CaptureSharpParams` needs ISO and bits_per_sample for the noise-aware blend mask. These come from `RawImage` during `load_and_process()` but aren't currently stored in `ProcessedImage`.

**Option A (recommended):** Extend `RawImageMetadata` to include `iso` and `white_level`:

```cpp
// In include/raw_mono/raw_image.h, RawImageMetadata:
float  iso         = 0.0f;
float  white_level = 0.0f;

// Update from():
static RawImageMetadata from(const RawImage& img) {
    return {img.make, img.model, img.timestamp, img.orientation,
            img.iso, img.white_level};
}
```

These are already available in the preview via `es.image->metadata`.

### 9. `src/pipeline_runner.cpp` — Re-apply on export

**In `export_image()` (line 120–141):** Extend the existing filter re-application block. Currently it re-applies filter gain from `filter_neutral`. Wrap this in the full upstream chain:

```cpp
// Re-apply upstream chain at full resolution
if (pi.has_rgb) {
    MonoImage base = pi.filter_neutral;

    // 1. Denoise
    if (pi.display_params.user.denoise_strength > 0.0f) {
        DenoiseParams dp;
        dp.strength = pi.display_params.user.denoise_strength;
        base = denoise(base, dp);
    }

    // 2. Filter gain
    const float* uw = pi.display_params.user.filter_weights;
    bool is_neutral = (uw[0] == uw[1] && uw[1] == uw[2]);
    if (!is_neutral || pi.display_params.user.filter_strength != 1.0f) {
        pi.mono = base;
        if (!is_neutral)
            apply_direct_gain_map(pi.mono, pi.rgb, uw,
                                  pi.display_params.user.filter_strength);
    } else {
        pi.mono = std::move(base);
    }

    // 3. Capture sharpen
    if (pi.display_params.user.sharpen_sigma > 0.0f) {
        CaptureSharpParams sp;
        sp.sigma      = pi.display_params.user.sharpen_sigma;
        sp.iterations = pi.display_params.user.sharpen_iterations;
        sp.noise_mask = pi.display_params.user.sharpen_mask;
        sp.iso        = pi.metadata.iso;
        sp.bits_per_sample = static_cast<int>(
            std::ceil(std::log2(pi.metadata.white_level + 1.0f)));
        capture_sharpen(pi.mono, sp);
    }
}
```

### 10. `src/preview.cpp` — Core loop integration (most complex change)

The preview loop has been refactored. Key functions:
- `setup_image_state()` (~line 100) — initializes EngineState for a loaded image
- `reprocess_if_dirty()` (~line 280) — filter change detection + display chain

**Upstream change detection** — new block inside `reprocess_if_dirty()`, **before** the existing filter change detection block (before line 287):

When `es.ds->neutral_mono` is available and denoise/sharpen params differ from applied values:

1. **Skip during drag:** When `es.ds->interacting` is true, skip denoise/sharpen recomputation (too expensive). The existing "release" logic in `preview_layout.cpp` (`was_interacting && !s.interacting` → `dirty = true`, lines 277–282) will trigger recomputation on slider release. During drag, the previous result stays visible.

2. **Denoise changed:** show wait cursor → run `denoise(*es.ds->neutral_mono, params)` → cache in `es.denoised_cache` → update `es.applied_denoise_strength` → force downstream recompute (filter + sharpen)

3. **Integration with filter gain block:** The existing filter change detection (line 287–342) uses `*es.ds->neutral_mono` as the base for `apply_cached_gain()` (line 313). When denoise is active, replace this with `denoised_cache`:
   ```cpp
   const MonoImage* effective_neutral = (es.applied_denoise_strength > 0.0f)
       ? &es.denoised_cache : es.ds->neutral_mono;
   ```
   Replace both references to `*es.ds->neutral_mono` in the filter block (lines 313 and 317) with `*effective_neutral`.

4. **Sharpen after filter:** After the filter gain block applies (or if sharpen params changed independently), apply `capture_sharpen()` on `es.filtered_scene`. Update applied tracking state.

5. **Rebuild preview pyramid:** Reuse the existing downsample pattern (lines 320–327) — downsample `filtered_scene` → half → `preview_scene`. Set `dirty + hist_dirty`, clear `gpu_chain_active`.

**Initialization in `setup_image_state()`:** After `es.filtered_scene = pi.mono` (line 151), initialize applied tracking to match CLI pipeline state (denoise/sharpen already applied by CLI, so applied values should reflect that the CLI-processed result is current). Set `applied_denoise_strength = 0.0f` (UI starts at 0 = no extra denoise) and `applied_sharpen_sigma = 0.0f`.

## Memory Impact

1 additional full-res float image: `denoised_cache` (in `EngineState`). `filtered_scene` and `neutral_mono` already exist. For 16 Mpx at 4 bytes/pixel, the extra cache is ~64 MB.

## Verification

1. **Build:** `cmake -B build && cmake --build build`
2. **Fast tests:** `ctest --test-dir build -LE slow`
3. **Manual testing:**
   - Launch preview: `./build/raw_monochrome test/samples/olympus_em10.ORF`
   - Verify "Upstream" section appears in global mode panel with Denoise + Capture Sharpen controls
   - Drag denoise strength slider → image updates on release with wait cursor
   - Drag sharpen sigma slider → image updates on release
   - Toggle noise mask checkbox → immediate reprocess
   - Change filter weights after denoise → filter applies on top of denoised result
   - Undo/redo includes denoise/sharpen state
   - Save sidecar → reload → denoise/sharpen settings restored
   - Output DNG/JPEG uses final denoise/sharpen settings
