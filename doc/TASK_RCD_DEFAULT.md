# Task: RCD as the default demosaicer

## Motivation

The ground-truth investigation (DEVLOG 2026-12-06, "Monochrome demosaic
investigation: conclusions") found:

- `native` (the current default, `--fusion native`) loses to RCD on every
  image of both sets: −1.14 dB [−1.47, −0.84] clean on the 9 held-out RAWs,
  −0.34 dB after moderate noise + denoise, a tie at high noise.
- RCD is statistically tied with RawTherapee's AMaZE (−0.71 dB [−1.30, −0.06],
  tie) and is the best method tested. Our clean-room AMaZE, native AHD and
  LibRaw AAHD trail reference AMaZE by 0.7–1 dB.

So the default should become RCD. The eval-only RCD used for that study was
discarded and never merged, and it is not licence-clean (see below). This task
ships a production RCD, proves it matches the reference RCD, and only then
switches the default.

## Goal and success bar (fixed before any code is written)

"Loses no signal compared to the reference standard" means:

1. **Equivalence to reference RCD** (RawTherapee 5.11 `rcd`, run out of
   process, same input DNG):
   - Per (noise level × weighting) cell, on the 9 held-out RAWs: paired
     ΔPSNR (ours − RT RCD) 95% CI lower bound ≥ −0.10 dB.
   - No single image below −0.25 dB in any cell.
   - Same bar on the 11 tuning images and on the 2 synthetic charts
     (dead-leaves, zone plate), reported separately.
   - Same bar on edge and texture regions (`classify_regions`), not only the
     whole image — a mean can hide a loss on edges.
   - **Bit-identical to upstream** (differential unit test, Step 3): on the
     same float CFA buffer, our port and RawTherapee 5.11's unmodified
     `rcd_demosaic` produce identical output, i.e. PSNR = ∞. Any region
     exempted (e.g. a deliberately different border fill) is listed in this
     spec with its reason; the tolerance everywhere else is zero.
     **Exempt: tile seam lines** (first and last output row and column of
     every 194-px tile, a 1-px grid with a 176-px period). Upstream reads
     `VH_Dir` one row/column outside the area it computes, from a
     per-thread buffer that is never cleared, so its output there depends on
     OpenMP scheduling (RawTherapee itself is not deterministic on those
     lines). The port fills that ring by edge replication. On the seam lines
     the port must score no worse than upstream against ground truth
     (measured: identical to within 0.001 dB on dead-leaves and zone plate).
   - **End-to-end vs `rawtherapee-cli`** on clean inputs: PSNR(ours,
     RT RCD) ≥ 80 dB on the interior (10 px border excluded, near-clip
     excluded). This can't be ∞ even for a perfect port, because RT's own
     pipeline (WB scaling, colour matrix, sRGB encode, 16-bit quantisation)
     sits between the algorithm and its output file; 16-bit quantisation
     alone caps it at roughly 90–100 dB. If it lands below 80 dB, first
     establish whether RT's pipeline or the port is responsible before
     accepting or fixing anything.

     *Established 2026-12-12:* on identical DNGs the first attempt gave only
     51–67 dB. The cause is RT's pipeline, not the port. RawTherapee 5.11
     scales the CFA by an image-dependent "raw reference white balance"
     (`pre_mul` in its verbose log, e.g. R 0.783 / B 0.785 on IMGP4424)
     before demosaicing and applies the user WB afterwards. Chiaroscuro
     scales by the as-shot WB. RCD is not invariant to per-channel scaling,
     so the two demosaic different inputs. Ruled out along the way: RT's
     other processing steps (our RCD output fed back through RT as a
     LinearRaw DNG returns at 107–109 dB), compiler flags (Debian builds
     `rcd_demosaic.cc` with `-O3 -ffp-contract=off`, no fast-math, and our
     build with those flags is bit-identical), Debian patches (none; the
     source sha256 matches the tag), the tile grid, CFA phase, input
     rounding and uninitialised heap memory. The check therefore runs on
     a *matched* DNG with `AsShotNeutral = 1 / pre_mul`, verified by RT
     reporting the same `pre_mul` on it. Smoke result: 110.9–112.8 dB, at
     the 16-bit output floor. Consequence for the equivalence study: there
     `rt-rcd` runs RT's own conditioning and `rcd` runs ours, so it compares
     the two pipelines as each would really process the raw.
2. **Reproduces the investigation's ranking** (sanity check that the harness
   is rebuilt correctly): ours vs `native` is "better" (CI above +0.2 dB)
   clean on held-out; ours vs RT AMaZE is "tie".
3. **No new failure modes outside the harness's coverage**: highlights,
   CFA phases, full-resolution real files (section "Checks the harness does
   not cover").

If (1) fails, the default does not switch until it passes.

## Decisions needed before starting

### D1. Licence — decided 2026-12-07: option A (GPL-3.0-or-later, port)

Chiaroscuro adopts GPL-3.0-or-later. RCD is ported from RawTherapee.

Consequences for the implementation:
- Port source: `rtengine/rcd_demosaic.cc` from the RawTherapee **5.11** tag,
  the same version as the `rawtherapee-cli` used as the reference. This
  keeps the port and the reference identical, so any output difference is a
  porting bug. (No copy exists locally, so it has to be fetched from the
  RawTherapee repository.) darktable's `rcd.c` is a secondary
  cross-check only.
- Keep the upstream copyright and author notices (Luis Sanz Rodríguez,
  RawTherapee contributors) in `src/rcd_demosaic.cpp`, and record the
  source file and tag it came from.
- Add `LICENSE` (GPL-3.0 text) at the repo root and an SPDX
  `GPL-3.0-or-later` line in the new files. Add a licence note to PLAN.md
  §5, and drop the "avoid GPL" constraint from future task specs. (Licence
  headers on existing files are a separate cleanup task, not part of this
  one.)
- Because the port is a faithful translation, it must be bit-identical to
  the upstream function (see the success bar). To make that achievable:
  keep RT's input normalisation, tile size and tile order; build both the
  port and the upstream copy used in the test with the same floating-point
  flags (no `-ffast-math`, `-ffp-contract=off` so FMA contraction cannot
  differ); port RT's border handling too, or exempt the border explicitly.

Original analysis, kept for the record:

RCD (Luis Sanz Rodríguez, 2017) has no paper; its reference description is
GPL-3 code in RawTherapee (`rtengine/rcd_demosaic.cc`) and darktable
(`src/iop/demosaic/rcd.c`). The project's earlier policy (see
`TASK_CLEANROOM_AMAZE.md`) was to avoid GPL-encumbering the binary.

However, the binary already links **exiv2 (GPL-2+)** and optionally **FFTW3
(GPL-2+)** (PLAN.md §5), so a distributed Chiaroscuro binary is already
GPL-bound in practice. The repository has no licence file.

Options:
- **A. Adopt GPL-3.0-or-later and port RCD from RawTherapee/darktable**
  (recommended). Smallest risk of signal loss: the port can be checked
  line-for-line against the reference and should match it to near-identical
  output. Add `LICENSE`, keep RCD's copyright header and attribution.
- **B. Keep the licence open and write a clean-room RCD** from a written
  description produced by someone who has not read the GPL code (as was done
  for AMaZE via the Konecny thesis). Slower, and the AMaZE precedent shows
  clean-room ports can land 0.7–1 dB short of the reference — exactly the
  loss this task must avoid.
- **C. Ship our clean-room AMaZE as default instead.** Rejected: it trails
  reference AMaZE and RCD by 0.7–1 dB.

### D2. Default mono weights for the neutral filter

`native` derives mono with its own luminance weights (R 0.1095, G 0.8595,
B 0.031; `NativeDemosaicParams::lum_weight_*`, see `pipeline_runner.cpp`
"Compute desaturation weights"). Every other RGB mode uses Rec.709. Switching
the default demosaicer therefore also changes the default *look* of a neutral
conversion, independent of demosaic quality.

- Recommended: Rec.709 for RCD, same as every other mode. The native weights
  were tuned with native's internal crosstalk correction, which the study
  showed to be harmful; the harness found weighting barely changes demosaic
  error (~0.1 dB).
- Alternative: keep the green-heavy weights as the neutral default so
  existing users see no tonal change.

Either way this is a tonal decision, not a quality one; it should be
explicit and noted in the DEVLOG.

### D3. Existing sidecars

Sidecars store `"fusion": "native"` explicitly. Recommended: honour stored
values (old edits render exactly as before); only new edits and sidecars
without the key get RCD. `parse_fusion_mode()`'s unknown-string fallback
moves from `native` to `rcd`.

### D4. Fate of `native`

Recommended: keep `native` selectable for now, mark it legacy in `--help`,
and decide removal separately once RCD has been the default for a while.
`--noise-profile` currently only affects `native` (noise-aware thresholds
inside the demosaic); with RCD as default this path is inactive by default.
Noise EQ (stage 5.5) is unaffected.

## Implementation

### Step 1 — RCD module (done 2026-12-11)

- `src/rcd_demosaic.{h,cpp}`: `rcd_demosaic_core()` is the port of
  RawTherapee 5.11 `rcd_demosaic.cc` + `border_interpolate()`, with the same
  data conventions (planar float, [0, 65535] range, 194-px tiles, 9-px
  borders). Built with `-ffp-contract=off -fno-fast-math`.
- `rcd_demosaic_native(const ProcessingBuffer&, const std::atomic<bool>*
  cancel)` (declared in `demosaic_common.h`) maps [0, white_level] onto
  RT's range, interleaves, and desaturates with Rec.709. White level
  already includes the largest WB gain, so no sample hits RT's clamp at
  65536.
- Cancellation: checked per tile. The pipeline passes the existing
  `native_params.cancel_flag` (set by the preview's refinement pass), so no
  new `Options` field was needed.
- Unmodified upstream files for the test are vendored in
  `third_party/rawtherapee/` with shims and sha256s (test-only).
- Timing, Olympus E-M10 16 MP, stage 7: rcd 0.9 s, amaze-native 1.7 s,
  native 6.5 s.

### Step 2 — Wiring (done 2026-12-11; default unchanged)

- `Options::FusionMode::rcd`; `mode_has_rgb()`; CLI `--fusion rcd` and the
  error/help text; sidecar `fusion_mode_str` / `parse_fusion_mode` (`"rcd"`);
  dispatch + verbose line in `pipeline_runner.cpp`.
- `tools/demosaic_eval.cpp`: `run rcd`.
- `scripts/demosaic_ground_truth.py`: `"rcd"` in `RGB_MODES` and `MODE_ORDER`.

### Step 3 — Unit tests (done 2026-12-11, `test/test_rcd_demosaic.cpp`, 14/14)

Fast, no external files:
- **Differential test against upstream**: RawTherapee 5.11's
  `rcd_demosaic` compiled unmodified in the test, behind a minimal shim for
  the RT internals it uses (`array2D`, CFA lookup, progress callback,
  `border_interpolate`). Same float CFA buffer into both; bit-identical
  output required everywhere except the exempt seam lines. Inputs: random
  CFA, dead-leaves and zone-plate charts, all four Bayer phases, clipped /
  zero / negative / >65536 values, sizes that are not multiples of the tile
  size.
- Seam lines: port PSNR vs ground truth ≥ upstream's − 0.05 dB.
- Flat field reproduced to 1e-4 relative (RCD's eps terms make it
  very slightly inexact, as upstream).
- Measured CFA samples pass through untouched at their sites.
- Phase shift: green is exactly shift-equivariant; R/B quality equal across
  the four phases (within 0.5 dB; measured 0.02 dB). R/B are *not*
  bit-equivariant upstream: Step 4.0 evaluates the diagonal high-pass filter
  only at odd tile columns and reuses it at half resolution, so for some
  phases the diagonal direction is estimated one column off. Kept as
  upstream (bit-identity).
- Smooth ramp > 80 dB (bilinear is exact on linear ramps, so it is not the
  comparison there); zone plate and dead leaves above bilinear.
  The comparison against `native` is left to the ground-truth harness.
- Determinism: identical output with 1 and N OpenMP threads.
- Cancellation returns an empty result.
- Integration (`#ifdef TEST_RAW_FILE`): sample ORF end to end, finite output.

## Quality validation (rebuild the reference comparison)

The eval-only RCD, RT baselines, held-out split and paired statistics from
the investigation were discarded; the pieces to rebuild them already exist in
committed scripts:

- RT reference: `scripts/burst_sim.py::rt_demosaic()` (rawtherapee-cli 5.11 +
  `RT_PP3`), already used for `rt-rcd` / `rt-amaze` baselines.
- Paired CI + verdict: `scripts/filter_aware_denoise.py::paired()`.
- Noise-matched denoiser applied after every mode:
  `filter_aware_denoise.py` NL-means with the calibrated transfer `K`.
- Held-out RAWs: `~/Devel/chiaroscuro-heldout-raws/` (verify with
  `filelist.sha256` first).

Work:
1. Add `rt-rcd` and `rt-amaze` modes to `demosaic_ground_truth.py` via
   `rt_demosaic()`; add `--heldout-dir` with the tuning/held-out split; add
   the post-denoise scoring at moderate/high noise; report Δ vs `rt-rcd`
   (primary) and vs `rt-amaze`, with `paired()` CIs and per-region columns.
2. Add the end-to-end PSNR check (ours vs `rt-rcd` on DNGs matched to
   RT's demosaic-time `pre_mul`, see above; bar ≥ 80 dB).
3. Run: noise none/moderate/high × weightings cfa/rec709/native_opt/red/
   red_strong × sets tuning(11)/held-out(9)/charts(2); modes `rcd`, `rt-rcd`,
   `rt-amaze`, `native`, `amaze-native`.
4. Write tables to `doc/RCD_VALIDATION_RESULTS.md`, check against the success
   bar above, record the outcome in DEVLOG.

No parameters are tuned in this task, so the held-out set is used purely for
scoring. If the port misses the bar, fix the port (it's a correctness bug
against the reference), never tune on held-out images.

## Checks the harness does not cover

The harness uses 4×-binned references, an identity colour matrix and excludes
near-clip pixels. Separately check:

- **Highlights**: synthetic CFA with one and two clipped channels; no
  coloured fringes or overshoot past `clip_pt` (RCD's ratio step divides by
  local values — check for NaN/Inf at zero and at clip).
- **Full-resolution real files**: sample ORF + the 9 held-out RAWs through
  the full CLI with `--fusion rcd` vs `--fusion native`, 100% crops of
  fine detail, diagonals and high-chroma edges reviewed by eye for maze,
  zipper and false-detail artefacts. Use `compare_images.py` only for
  pixel-level diffs, not as a quality score (no-reference metrics misled the
  earlier work).
- **Colour-filter path**: RGB modes apply filters via the post-demosaic gain
  map, not in the CFA. Run red / red_strong presets through the real gain-map
  path on the held-out set: `rcd` vs `native`, mono output scored against the
  reference `w·RGB`, to confirm the w·RGB idealisation holds in the app.
- **Performance**: time stage 7 on the full-resolution held-out files and
  the 16 MP ORF, `rcd` vs `native` vs `amaze-native`. Not a gate, but the preview
  refinement latency must stay acceptable; record numbers.

## Switch the default (only after validation passes)

*Done 2026-12-12.* The validation did **not** meet the equivalence bar as
written: 16 of 45 cells fail (`doc/RCD_VALIDATION_RESULTS.md`). The user
accepted the result and approved the switch, because the cause is outside
the port. RawTherapee scales the CFA by its own reference WB before
demosaicing, and our RCD given that scaling reproduces RT's score on every
image tried. On matched input the port matches `rawtherapee-cli` at
110.8–119.5 dB.

*Bar met, 2026-12-12 (later the same day).* Re-run with RawTherapee's
`[RAW Preprocess WB] Mode=0` (camera), so both programs demosaic the same
as-shot-balanced CFA (`--rt-preprocess-wb camera`, now the script default).
Result: 0 of 45 equivalence cells fail. Worst image −0.028 dB held-out,
−0.007 dB tuning, −0.058 dB charts; lowest CI bound −0.011 dB. RT's default
auto preprocess WB is a separate pipeline-conditioning choice. It is being
studied as a possible improvement, not as part of port equivalence.

Decisions taken as recommended:
- D2: Rec.709 mono weights.
- D3: stored sidecar modes are honoured; a missing key or unknown value
  gives `rcd`; covered by `test_sidecar_fusion_compat`.
- D4: `native` stays selectable as legacy, and `--help` groups its tuning
  flags as native-only.

Not yet done: the checks in "Checks the harness does not cover" (only
timing was spot-checked: 0.73 s RCD vs 5.75 s native on the 16 MP ORF).

- `Options::fusion` default → `FusionMode::rcd` (`cli_options.h`).
- `parse_fusion_mode()` fallback → `rcd` (per D3).
- Desaturation weights per D2.
- Update `--help` default text, PLAN.md §6 CLI and Stage 7 sections, the
  CLAUDE.md `DemosaicRgbImage` mode list, and any test that asserts the
  default mode (`test_pipeline`, `test_export`, `test_display_pipeline`;
  run the full suite, not just `-LE slow`).
- DEVLOG entry with validation numbers, the D2 tonal change and the D1
  licence outcome.

## Done when

- `--fusion rcd` exists, is the default, and passes its unit tests and the
  full CTest suite.
- `doc/RCD_VALIDATION_RESULTS.md` shows the success bar met on held-out,
  tuning and charts at every noise level and weighting, with the
  end-to-end check ≥ 80 dB vs `rawtherapee-cli`.
- The differential test shows bit-identical output against the unmodified
  upstream `rcd_demosaic`.
- Highlight, full-res, colour-filter and timing checks recorded in DEVLOG.
- Licence decision recorded (and `LICENSE` added if option A).
