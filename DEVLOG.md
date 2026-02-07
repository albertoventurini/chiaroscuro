# Development Log

## 2026-02-07 — Task 1: Project skeleton and dependency smoke test

### Setup

- Platform: Arch Linux, kernel 6.18.7
- Compiler: GCC 15.2.1, C++17
- CMake: 4.2.3
- Dependencies: libraw 0.22.0, libtiff 4.7.1, exiv2 0.28.7

### Gotchas

1. **libtiff pkg-config name is `libtiff-4`, not `libtiff`.** Running
   `pkg-config --libs libtiff` fails with "package not found". The correct
   module name is `libtiff-4`. This is a long-standing Arch/upstream naming
   convention.

2. **exiv2 version API.** exiv2 0.28.x provides both `Exiv2::version()`
   (returns `const char*`) and `Exiv2::versionString()` (returns
   `std::string`). The simple `Exiv2::version()` suffices for our smoke test.
   The umbrella header is `<exiv2/exiv2.hpp>`.

3. **LibRaw links with OpenMP and lcms2.** pkg-config for libraw pulls in
   `-fopenmp -llcms2` automatically. No extra CMake work needed since we use
   `IMPORTED_TARGET` with pkg-config.

### What was built

- `CMakeLists.txt` — C++17, finds all three deps via pkg-config
- `src/main.cpp` — smoke test: opens a RAW file, prints metadata, prints
  libtiff and exiv2 versions
- Directory structure: `src/`, `include/raw_mono/`, `test/`

## 2026-02-07 — PLAN.md: added experimentation parameters

Extended the CLI spec and algorithm descriptions with configurable parameters
for every pipeline stage, so we can experiment with different settings during
development.

New parameters added:
- **Black level:** `--black-level`, `--black-level-ch` (override camera metadata)
- **WB/normalisation:** `--wb none`, `--wb-multipliers`, `--normalise-method min|green`
- **Anti-grid filter:** `--anti-grid-kernel 3|5`, `--anti-grid-weights <c,s,x>`
- **Output:** `--clip clamp|scale`, `--output-bits 16|8`

Design rationale: the tool should be a playground for comparing algorithms.
Every knob that affects the output image should be exposed on the CLI with
a sane default. Qt GUI can surface these later.

---

### Verified with

```
$ ./build/raw-mono /home/alberto/P3120001.ORF
libtiff:  LIBTIFF, Version 4.7.1 ...
exiv2:    0.28.7
Camera:     Olympus E-M10
Raw size:   4640 x 3472
Image size: 4640 x 3472
ISO:        200
Shutter:    1/160 s
Aperture:   f/8.0
Focal len:  14 mm
All dependencies OK.
```
