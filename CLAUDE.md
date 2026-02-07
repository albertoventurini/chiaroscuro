# Project Instructions

## Plan File
- **Always read `PLAN.md` before starting any implementation task.** It contains the full pipeline design, algorithms, API details, and references.
- **Update `PLAN.md` after completing each task.** Mark the corresponding checklist item as `[x]` and note any design changes that emerged during implementation.
- If a task reveals that the plan needs revision (new gotcha, changed approach, additional step), update the relevant section of `PLAN.md` — not just the checklist.

## Dev Log
- Record non-obvious implementation decisions, dependency quirks, and gotchas in `DEVLOG.md`.
- Keep entries short and factual. Date each entry.

## Code Style
- C++17. Prefer clarity over cleverness.
- Headers in `include/raw_mono/`, sources in `src/`.
- 32-bit float for all internal pixel processing. 16-bit unsigned integer for DNG output.

## Build
- CMake with pkg-config for dependency discovery.
- Build directory: `build/`.
- `cmake -B build && cmake --build build` to build.

## Dependencies
- LibRaw (RAW reading), libtiff (DNG writing), exiv2 (EXIF metadata).
- On Arch Linux: `libtiff` pkg-config module is `libtiff-4`, not `libtiff`.
