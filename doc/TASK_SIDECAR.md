# Sidecar File Support — Full Edit History Persistence

**Status: IN PROGRESS**

## Context

All processing parameters are CLI-only and editing state (curves, masks, parametric adjustments, undo timeline, named snapshots) is lost when the preview window closes. This adds darktable/RawTherapee-style sidecar persistence: a `.json` file next to each image stores the full editing history, auto-saved during interactive preview and auto-loaded on subsequent runs.

The sidecar persists the **full `EditHistory`** so that reopening an image restores the complete undo timeline and named snapshots — not just the final state.

## Design

**Sidecar path**: `<input_path>.json` (e.g. `photo.ORF.json`)

**What gets saved**:
- Pipeline settings (fusion mode + params, WB, filter, denoise, sharpen, etc.)
- Full edit history timeline (`EditHistory::entries` + `EditHistory::current`)
- Named snapshots (each with its own history timeline + position)

**What does NOT get saved**: paths, action flags (`--info`, `--preview`), verbosity, runtime caches (mask alpha), UI-only state (selected mask/shape, show_overlay), contextual values (base_gain, black_point, white_point — recomputed from auto-exposure + preset)

**Override priority**: CLI flags > sidecar > defaults

**Auto-save triggers**: on slider release (interacting edge false), on discrete changes (mask add/delete, curve point add/delete, snapshot save/delete/restore), on preview window close

## Schema (v1)

```json
{
  "version": 1,
  "pipeline": {
    "wb_mode": "camera",
    "norm_method": "min_gain",
    "filter": "yellow",
    "fusion": "libraw-hybrid-wavelet",
    "denoise": true,
    "denoise_mode": "wavelet",
    "denoise_strength": 1.0,
    "denoise_sigma": 0.0,
    "sharpen": true,
    "sharpen_sigma": 0.0,
    "sharpen_iterations": 5,
    "sharpen_damping": 0.0,
    "sharpen_range_sigma": 0.02,
    "no_sharpen_mask": false,
    "noise_profile": true,
    "noise_sigma": 3.0,
    "noise_eq": 0.5,
    "clip": "clamp",
    "output_bits": 16,
    "baseline_exposure": 0.0,
    "output_jpeg": false,
    "jpeg_quality": 92,
    "preset": "standard"
  },
  "history": {
    "current": 2,
    "entries": [
      {
        "control": "Initial",
        "params": {
          "ev": 0.0,
          "curve": [[0.0, 0.0], [0.5, 0.55], [1.0, 1.0]],
          "parametric": [0.0, 0.0, 0.0, 0.0],
          "contrast": 0.1,
          "clarity": 0.0,
          "clarity_radius": 60.0
        },
        "masks": []
      },
      {
        "control": "EV",
        "params": {
          "ev": 0.5,
          "curve": [[0.0, 0.0], [0.5, 0.55], [1.0, 1.0]],
          "parametric": [0.0, 0.0, 0.0, 0.0],
          "contrast": 0.1,
          "clarity": 0.0,
          "clarity_radius": 60.0
        },
        "masks": []
      },
      {
        "control": "Add Mask",
        "params": {
          "ev": 0.5,
          "curve": [[0.0, 0.0], [0.5, 0.55], [1.0, 1.0]],
          "parametric": [0.0, 0.0, 0.0, 0.0],
          "contrast": 0.1,
          "clarity": 0.0,
          "clarity_radius": 60.0
        },
        "masks": [
          {
            "name": "Sky darken",
            "enabled": true,
            "inverted": false,
            "combine": "union",
            "shapes": [
              {
                "type": "linear",
                "x0": 0.5, "y0": 0.0,
                "x1": 0.5, "y1": 0.3,
                "feather": 0.5
              }
            ],
            "adjustments": {
              "ev_offset": -0.5,
              "parametric": [0.0, 0.0, 0.0, 0.0],
              "contrast": 0.0,
              "clarity": 0.0,
              "clarity_radius": 60.0
            }
          }
        ]
      }
    ]
  },
  "snapshots": [
    {
      "name": "Before sky work",
      "current": 1,
      "entries": [
        {
          "control": "Initial",
          "params": { "ev": 0.0, "curve": [[0.0, 0.0], [1.0, 1.0]], "parametric": [0.0,0.0,0.0,0.0], "contrast": 0.1, "clarity": 0.0, "clarity_radius": 60.0 },
          "masks": []
        },
        {
          "control": "EV",
          "params": { "ev": 0.5, "curve": [[0.0, 0.0], [1.0, 1.0]], "parametric": [0.0,0.0,0.0,0.0], "contrast": 0.1, "clarity": 0.0, "clarity_radius": 60.0 },
          "masks": []
        }
      ]
    }
  ]
}
```

### Schema notes

- `history.entries[]` maps 1:1 to `EditHistory::entries` (vector of `HistoryEntry`)
- Each entry's `params` maps to `EditSnapshot::params` (`UserParams`)
- Each entry's `masks[]` maps to `EditSnapshot::masks` (vector of `MaskSnapshot`)
- `history.current` maps to `EditHistory::current`
- `snapshots[]` maps to `EditHistory::snapshots` (vector of `NamedSnapshot`)
- Each named snapshot contains its own `entries` + `current` (the full timeline at save time)
- Shape `type` values: `"linear"`, `"radial"`
- Combine mode values: `"union"`, `"subtract"`, `"intersect"`

## CLI Override Tracking

Add `std::set<std::string> cli_set` to `Options`. The CLI parser inserts the canonical option name (e.g. `"fusion"`, `"denoise"`) whenever a flag is encountered. When loading the sidecar pipeline section, each field is applied only if its name is NOT in `cli_set`.

The history section bypasses this entirely — sidecar history values are loaded unconditionally. If the user passes `--contrast 0.3` on the CLI, `has_manual_contrast` is true and `compute_display_params()` already handles that override, which takes effect as a post-restore adjustment.

## Implementation Steps

### Step 1: New files — `src/sidecar.h` + `src/sidecar.cpp`

```cpp
#include "edit_history.h"
#include "cli_options.h"

std::string sidecar_path(const char* input_path);

struct SidecarData {
    bool loaded = false;
    EditHistory history;              // full edit timeline + named snapshots
    std::string preset_name_storage;  // owns string for Options::preset_name
};

// Load sidecar. Pipeline fields applied to opts (respecting cli_set).
// History returned in SidecarData for caller to apply.
SidecarData load_sidecar(const char* input_path, Options& opts);

// Save full state to sidecar. Atomic write (tmp + rename).
void save_sidecar(const char* input_path,
                  const Options& opts,
                  const EditHistory& history);
```

Key implementation details:
- Serialize/deserialize `EditHistory` ↔ JSON using the schema above
- Enum string helpers for FusionMode, WbMode, DenoiseMode, ClipMode, NormMethod, ShapeType, CombineMode
- ToneCurve serialized as array of `[input, output]` pairs
- ParametricAdjust serialized as 4-element array `[shadows, darks, lights, highlights]`
- Atomic write: write to `path.tmp`, then `std::rename()`
- Graceful errors: log to stderr, return `loaded=false`

### Step 2: Update `src/cli_options.h`

- Add `std::set<std::string> cli_set`
- Add `bool no_sidecar = false`

### Step 3: Update `src/cli_parser.cpp`

- Insert `opts.cli_set.insert("field_name")` after each option parse
- Add `--no-sidecar` flag
- Update help text

### Step 4: Integrate loading in `src/pipeline_runner.cpp`

In `run_pipeline()` (change signature to by-value `Options`):

```cpp
SidecarData sidecar;
if (!opts.no_sidecar)
    sidecar = load_sidecar(opts.input_path, opts);
```

**Preview path:** pass sidecar history to `show_preview_interactive()`. If `sidecar.loaded`, the preview initializes its `EditHistory` from the sidecar instead of creating a fresh "Initial" entry. Then `restore_snapshot()` applies the current entry's state.

**CLI export path (--jpeg without --preview):** extract the current snapshot from `sidecar.history` and apply its `UserParams` + masks to the output pipeline.

### Step 5: Update `src/preview_state.h`

Add to `SharedState`:
```cpp
std::string sidecar_path;
const Options* opts = nullptr;
bool sidecar_save_pending = false;
```

### Step 6: Update `src/preview.cpp`

- Add sidecar parameters to `show_preview_interactive()`: `const char* sidecar_path, EditHistory* initial_history, const Options* opts`
- If `initial_history` is provided and non-empty, use it instead of the default "Initial" push
- Apply the current snapshot via `restore_snapshot()`
- In main loop: check `sidecar_save_pending`, call `save_sidecar()`
- On window close: final `save_sidecar()`

### Step 7: Update `src/preview_widgets.cpp`

Set `sidecar_save_pending = true` at interaction-end edge and on discrete changes (mask add/delete, curve point add/delete, snapshot save/delete/restore).

### Step 8: Update `CMakeLists.txt`

Add `src/sidecar.cpp` to source list.

### Step 9: Update `src/pipeline_runner.h`

Change `int run_pipeline(const Options&)` → `int run_pipeline(Options)`.

### Step 10: Update `include/raw_mono/preview.h`

Update `show_preview_interactive()` signature.

## Files to Modify

| File | Change |
|------|--------|
| `src/sidecar.h` | **NEW** — declarations |
| `src/sidecar.cpp` | **NEW** — JSON serialization of EditHistory ↔ sidecar |
| `src/cli_options.h` | Add `cli_set`, `no_sidecar` |
| `src/cli_parser.cpp` | Instrument `cli_set.insert()`, add `--no-sidecar` |
| `src/pipeline_runner.h` | Signature to by-value |
| `src/pipeline_runner.cpp` | Load sidecar, pass history to preview, apply for CLI export |
| `src/preview_state.h` | Add sidecar_path, opts pointer, save_pending |
| `include/raw_mono/preview.h` | Update signature |
| `src/preview.cpp` | Initialize history from sidecar, auto-save logic |
| `src/preview_widgets.cpp` | Set save_pending on interaction end + discrete changes |
| `src/preview_masks.cpp` | Set save_pending on mask structural changes |
| `CMakeLists.txt` | Add sidecar.cpp |

## Existing code to reuse

- `nlohmann/json` at `include/nlohmann/json.hpp`
- `find_filter()` in `include/raw_mono/filters.h`
- `find_preset()` in `include/raw_mono/presets.h`
- `capture_snapshot()` / `restore_snapshot()` in `src/edit_history.h`
- `EditHistory`, `EditSnapshot`, `HistoryEntry`, `NamedSnapshot` in `src/edit_history.h`
- `has_manual_exposure/contrast/clarity` in `Options`

## Verification

1. Build: `cmake -B build && cmake --build build`
2. Fresh run: `./build/rawmono test.ORF --preview` — no sidecar exists, normal behavior
3. Make edits + named snapshots, close → verify `test.ORF.json` created
4. Reopen: `./build/rawmono test.ORF --preview` → full history restored (undo/redo works, named snapshots present)
5. CLI override: `./build/rawmono test.ORF --preview --contrast 0.5` → contrast from CLI, history edits for other params
6. Skip sidecar: `./build/rawmono test.ORF --preview --no-sidecar` → defaults
7. CLI export: `./build/rawmono test.ORF --jpeg` → current snapshot applied
8. Corrupt JSON → warning printed, pipeline continues with defaults
