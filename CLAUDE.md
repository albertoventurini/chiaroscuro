# Project Instructions

## Mission

Chiaroscuro is a black-and-white photo editor built from the ground up for
monochrome photography: a high-quality RAW → linear RGB → mono pipeline, and a
UI where every control is designed for thinking in tones rather than colour.

- Image quality: judge changes by *does this produce a better monochrome
  image?* Upstream quality (RAW → RGB → mono) beats downstream convenience.
- UI/UX: judge changes by *does this help the photographer express their
  intent in B&W?*
- Prefer solid solutions based on fundamentals over band-aids.
- Principles first, photos second. Every decision, fix and constant needs a
  sound reason (physics, optics, statistics, perception, a published method);
  photos then check it. Never choose something only because it scores best on
  the sample photos: that fits those photos and may fail on others.
- When a choice has no solid reason but visibly affects the photo, consider
  making it a user-facing control. If it has no visible effect, keep it fixed
  and say in the code that it is a judgement call.

## Naming

The user-facing name is **Chiaroscuro** (capitalised in the GUI, lowercase in
the CLI). The C++ namespace, include paths and CMake target stay `raw_mono` /
`raw-mono`; the built binary is `chiaroscuro`. Every user-visible string uses
Chiaroscuro, never the internal name.

## Docs

- `PLAN.md` — current pipeline, design decisions and roadmap. Keep it
  describing the present; history goes in `DEVLOG.md`.
- `DEVLOG.md` — add a dated entry at the top for each notable change: what
  changed, why, and the measured effect.
- `BUGS.md` — known issues.
- `doc/` — large research notes and task specs. Don't read them while
  exploring; open a specific one only when the task points to it (e.g.
  `doc/PRESETS.md` when adding or changing a film preset).

## Code

- C++17, namespace `raw_mono`. Public headers in `include/raw_mono/`,
  internal headers in `src/`. Free functions where no state is needed.
- 32-bit float for all internal pixel processing; 16-bit DNG and 8-bit JPEG
  output.
- `UserParams` is the serialised edit state (JSON sidecars next to the RAW);
  `DisplayParams` wraps it with non-persisted display options.

## Build & test

```
cmake -B build && cmake --build build -j4   # Release unless -DCMAKE_BUILD_TYPE is given
ctest --test-dir build -LE 'slow|gpu'   # fast tests, what CI runs
ctest --test-dir build                  # full suite
```

- Tests live in `test/`, one file per module, using `assert()` and a
  `RUN_TEST` macro (no framework). Label tests that take more than ~5 s
  `slow`, and tests that need a GPU `gpu`.
- Integration tests need `-DTEST_RAW_FILE=<path>` at configure time; the
  sample is `test/samples/olympus_em10.ORF` (Olympus E-M10, 12-bit).
- `test/golden/golden_exports.py` (CTest `golden_exports`, slow, ~6 min) runs
  the real binary over a table of CLI options and sidecars and compares
  output hashes with `test/golden/exports.json`. It also fails when an option
  has no effect. Any change to its hashes must be intended: explain it, then
  re-record with `--update`. Hashes are specific to this machine's build.
- `test/test_sidecar.cpp` checks that every sidecar field survives
  save → load → save; new `UserParams` fields must be added to it.
- `scripts/compare_images.py` gives PSNR/SSIM between two outputs.
