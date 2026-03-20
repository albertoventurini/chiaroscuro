# Project Instructions

## Naming

The project's user-facing name is **Chiaroscuro** (uppercase C in GUI, lowercase
in CLI). The internal C++ namespace, include paths, and build targets remain
`raw_mono` / `raw-mono`. Any user-visible string (window titles, CLI banners,
`--version` output, documentation shown to end users) MUST use the Chiaroscuro
name, never the internal name.

## Mission

Chiaroscuro is a dedicated black-and-white photo editor built from the ground up for
monochrome photography. It combines a high-quality RAW processing pipeline with
a purpose-built UI/UX designed for full artistic expression through the B&W
medium.

**Two pillars:**

1. **Superior image quality.** The pipeline is built on a strong RGB foundation:
   best-in-class demosaicing and denoising (algorithmic and ML-based) produce a
   clean, full-resolution linear RGB image from Bayer sensor data. This RGB
   intermediate feeds a monochrome-optimised channel mixer, virtual colour
   filters, and tonal controls — giving the photographer precise control over
   how colour information maps to grey tones, without the compromises of
   general-purpose tools that treat B&W as an afterthought.

2. **Superior editing experience.** General-purpose RAW editors (darktable,
   Lightroom, RawTherapee) bury B&W conversion in a desaturation checkbox.
   raw-mono puts monochrome front and centre: every control, every preset,
   every visual feedback element is designed for a photographer thinking in
   tones, contrast, and luminance — not colour.

**Guiding principles:**
- Image quality decisions are evaluated against: *does this produce a better
  monochrome image?* Upstream quality (RAW → RGB → mono) takes priority over
  downstream convenience.
- UI/UX decisions are evaluated against: *does this help the photographer
  express their artistic intent in B&W?*
- Prefer solid solutions based on fundamentals rather than band-aids.

## Plan File
- **Always read `PLAN.md` before starting any implementation task.** It contains the full pipeline design, algorithms, API details, and references.
- **Update `PLAN.md` after completing each task.** Mark the corresponding checklist item as `[x]` and note any design changes that emerged during implementation.
- **Compact completed stages.** Once a stage is implemented, collapse its detailed algorithm/pseudocode to a 3–6 line summary: purpose in one sentence, pointer to source file, and only critical notes that affect future work (gotchas, parameter tables referenced elsewhere). The code is the source of truth for completed work.
- If a task reveals that the plan needs revision (new gotcha, changed approach, additional step), update the relevant section of `PLAN.md` — not just the checklist.

## Dev Log
- Record non-obvious implementation decisions, dependency quirks, and gotchas in `DEVLOG.md`.
- Keep entries short and factual. Date each entry.

## Architecture Principle: Independent Tasks
- All implementation tasks in the roadmap (PLAN.md §8) are independent unless an explicit dependency is noted.
- Two tracks exist: "upstream" (stages 1–7, RAW → linear RGB → mono) and "display pipeline" (tone mapping, creative controls, output). They can be mixed and matched freely.
- Never assume a task must wait for another. If a module needs a utility (e.g. clarity needs Gaussian blur), that dependency is noted in the task — but no other ordering is imposed.

## Documentation (`doc/`)
- `doc/` contains reference material and task specifications for specific features.
- **Do NOT read files in `doc/` during general codebase exploration.** They are
  large research/design documents (1,000+ lines each) and reading them wastes
  context. Only read a specific `doc/` file when the current task explicitly
  references it (e.g. a PLAN.md roadmap item links to a task spec).
- Key docs (read only when needed for the relevant task):
  - `doc/PRESETS.md` — how to add/design film preset tone curves (HaldCLUT extraction, curve design vocabulary, checklist)
  - `doc/JPEG_PIPELINE_PLAN.md` — detailed JPEG pipeline design
  - `doc/JPEG_PIPELINE_RESEARCH.md` — research (film stocks, algorithms, references)
  - `doc/TASK_*.md` — self-contained task specifications for individual features

## Code Style
- C++17. Prefer clarity over cleverness.
- Public headers in `include/raw_mono/`. Internal-only headers in `src/`.
- 32-bit float for all internal pixel processing. 16-bit unsigned integer for DNG output. 8-bit unsigned integer for JPEG output.

## Code Conventions
- Namespace: `raw_mono`.
- Free functions preferred over classes where state isn't needed (e.g. `load_raw()`).
- Key data types:
  - `RawImage` — output of stage 1 (RAW import), holds raw Bayer data + camera metadata.
  - `ProcessingBuffer` — working copy used by pipeline stages 3–5 (Bayer domain). Holds float pixel data, dimensions, CFA pattern, and white level.
  - `DemosaicRgbImage` — demosaiced linear RGB at full resolution. Primary intermediate produced by all demosaic modes (native, AMaZE, AHD, CNN, LibRaw). Feeds the channel mixer and colour filter.
  - `MonoImage` — single-channel monochrome image produced by channel mixing the RGB intermediate.
  - `UserParams` — user-editable processing parameters (filter, exposure, tone, etc.). Serialised to sidecar files for edit persistence.
  - `DisplayParams` — full display pipeline state (includes `UserParams` plus non-serialised display options).
- Preview window (`src/preview*.cpp`, `src/display_processing.cpp`): SDL3 + ImGui real-time preview with GPU-accelerated rendering, parameter controls, mask editing, and edit history.
- Edit history (`src/edit_history.cpp`) + sidecar files (`src/sidecar.cpp`): named snapshots of `UserParams`, persisted as JSON files alongside the source RAW.
- Masks (`src/mask.cpp`, `src/mask_composite.cpp`): gradient, radial, and luminance selection mask shapes for local adjustments. Shape data uses `std::variant<LinearGradientParams, RadialGradientParams, LuminanceSelectionParams>`.
- CLI parsing split into `src/cli_parser.cpp`, `src/cli_options.h`; pipeline orchestration in `src/pipeline_runner.cpp`.

## Build
- CMake with pkg-config for dependency discovery.
- Build directory: `build/`.
- `cmake -B build && cmake --build build` to build.
- Tests: `ctest --test-dir build`. Integration tests need `-DTEST_RAW_FILE=<path>` at configure time.

## Testing
- Tests in `test/`, one file per module (e.g. `test/test_raw_import.cpp`).
- Lightweight: `assert()` + custom `RUN_TEST` macro, no framework.
- Unit tests run without external files; integration tests guarded by `#ifdef TEST_RAW_FILE`.
- Sample RAW: `test/samples/olympus_em10.ORF` (Olympus E-M10, 4640x3472, 12-bit).
- **Fast vs slow tests:** 10 slow tests (>5s each) are labelled `slow` in CTest. Use `ctest --test-dir build -LE slow` to run only fast tests (~5s). Use `ctest --test-dir build` for the full suite.

## Scripts
- `scripts/compare_images.py` — pixel-level comparison of two images (PSNR, SSIM, grid metrics).
- `scripts/compare_fusion_modes.sh` — batch-run all fusion modes on a test image.
- `scripts/optimize_native.py` — Optuna Bayesian parameter search for native demosaic.
- `scripts/image_metrics.py` — shared image quality metric functions.

## Dependencies
- LibRaw (RAW reading), libtiff (DNG writing), exiv2 (EXIF metadata), libjpeg-turbo (JPEG output).
- nlohmann/json (bundled in `include/nlohmann/json.hpp` — noise profiles, sidecar files, presets).
- OpenMP (CPU parallelism — used in sharpening, blur, RL loops).
- SDL3 + Dear ImGui (real-time preview window, optional — build auto-detects SDL3). ImGui is bundled in `third_party/imgui`.
- On Arch Linux: `libtiff` pkg-config module is `libtiff-4`, not `libtiff`.
- On Arch Linux: `libjpeg-turbo` pkg-config module is `libjpeg`.
