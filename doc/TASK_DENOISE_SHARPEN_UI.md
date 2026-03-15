# Task: Add Denoise & Capture Sharpen UI Controls

## Context

Denoise (wavelet) and capture sharpen (RL deconvolution) are fully implemented as CLI-only pipeline stages (`--denoise`, `--capture-sharpen`). They operate on linear MonoImage data upstream of display processing. This task adds interactive UI controls for both in the preview window, following the existing patterns for filter/structure/clarity controls.

Key constraint: these are **upstream linear operations** — they must modify `filtered_scene` before any display processing, similar to how filter weight changes work today.

## Pipeline Order

In `pipeline_runner.cpp` the order is: **denoise → filter gain → sharpen**. The preview replicates this using the existing `neutral_mono` (`filter_neutral_mono`) as the starting point — it's already post-CLI-denoise, pre-filter. No extra copy needed.

```
neutral_mono (already available in preview)
  → [UI wavelet denoise] → denoised_cache
  → [filter gain map] → gain_applied
  → [capture sharpen] → filtered_scene
  → [display chain: exposure, tone, structure, clarity, gamma]
```

## Changes by File

### 1. `src/display_processing.h` — Add fields to `UserParams`

```cpp
// After crop_aspect:
float denoise_strength    = 0.0f;   // 0 = off, range 0.0–2.0
float sharpen_sigma       = 0.0f;   // 0 = off, range 0.0–3.0
int   sharpen_iterations  = 5;      // range 1–20
bool  sharpen_mask        = true;   // noise-aware blend mask
```

Global-only (not per-mask) — these are upstream linear operations.

### 2. `src/sidecar.cpp` — Serialize/deserialize

In `user_params_to_json()` add the 4 fields. In `user_params_from_json()` add `.contains()` guarded reads (backward-compat with old sidecars).

### 3. `src/edit_history.cpp` — Update `UserParams` equality

Add the 4 new field comparisons to `operator==`.

### 4. `src/preview_state.h` — Declare new section function

```cpp
void draw_upstream_section(SharedState& s, float slider_w, bool& any_active);
```

### 5. `src/preview_widgets.cpp` — New `draw_upstream_section()`

**Denoise** subsection:
- `SliderFloat("Strength##denoise", &denoise_strength, 0.0, 2.0)` — sets `s.dirty = true`

**Capture Sharpen** subsection:
- `SliderFloat("Sigma##sharpen", &sharpen_sigma, 0.0, 3.0)` — sets `s.dirty = true`
- `SliderInt("Iterations##sharpen", &sharpen_iterations, 1, 20)` — greyed out when sigma == 0
- `Checkbox("Noise mask##sharpen", &sharpen_mask)` — greyed out when sigma == 0

All follow existing patterns: `IsItemActive()` → `last_active_control`, `any_active` tracking.

### 6. `src/preview_layout.cpp` — Wire up section

In global mode (line 227–244), add before "Color Filters":

```cpp
if (StyledSection("Upstream", false)) {
    draw_upstream_section(s, slider_w, any_active);
}
```

Only shown in global mode (not mask mode).

### 7. `src/pipeline_runner.cpp` — Re-apply on preview exit

**Post-preview re-application (~line 615):** Extend the existing filter re-application block to also apply denoise (before filter) and sharpen (after filter) using the user's final `disp_params.user` settings:

```
neutral_mono → [denoise if strength>0] → mono
mono → [filter gain if non-neutral] → mono
mono → [sharpen if sigma>0] → mono
```

No changes to `show_preview_interactive` signature — the existing `neutral_mono` parameter is sufficient.

### 8. `src/preview.cpp` — Core loop integration (most complex change)

**New local state** (after `filtered_scene` init, ~line 229):
- `MonoImage denoised_cache` — cached result of denoise on `neutral_mono`
- `float applied_denoise_strength = -1.0f` — tracks what's baked in
- `float applied_sharpen_sigma = -1.0f`, `int applied_sharpen_iters = -1`, `bool applied_sharpen_mask` — tracks sharpen state

**Upstream change detection** (new block before filter change detection, ~line 278):

When `neutral_mono` is available and denoise/sharpen params differ from applied values:

1. **Denoise changed:** show wait cursor → run `denoise(*neutral_mono, params)` → cache in `denoised_cache` → update `applied_denoise_strength` → force downstream recompute (filter + sharpen)
2. **After denoise or filter change:** reapply filter gain from `denoised_cache` (replacing `state.neutral_mono` usage with `denoised_cache` as the effective neutral)
3. **After filter gain:** if sharpen params changed or upstream changed, apply `capture_sharpen()` on `filtered_scene`
4. Rebuild quarter-res `preview_scene`, set `dirty + hist_dirty`, clear `gpu_chain_active`

**Deferred processing during drag:** When `state.interacting` is true, skip denoise/sharpen recomputation (too expensive). The existing "release" logic (`was_interacting && !s.interacting` → `dirty = true`) will trigger the recomputation on slider release. During drag, the previous result stays visible.

**Integration with filter gain block:** The existing filter change detection uses `*state.neutral_mono` as the base. When denoise is active, replace this with `denoised_cache`:
```cpp
const MonoImage* effective_neutral = (applied_denoise_strength > 0.0f)
    ? &denoised_cache : state.neutral_mono;
```

## Memory Impact

2 additional full-res float images: `denoised_cache` + `filtered_scene` (already exists). `neutral_mono` is already held. For 16 Mpx at 4 bytes/pixel, the extra cache is ~64 MB.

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
