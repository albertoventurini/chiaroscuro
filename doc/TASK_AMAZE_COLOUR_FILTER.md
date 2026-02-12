# Task: Apply Virtual Colour Filter to AMaZE Path in Hybrid Fusion

## Problem

The AMaZE-based hybrid fusion modes (`amaze-hybrid`, `amaze-hybrid-wavelet`)
compute `diff = direct_norm - amaze_norm` and inject genuine detail from the
diff back onto the AMaZE base.  This works correctly with `--filter neutral`
(the default), but **breaks with non-neutral virtual colour filters**.

### Root cause

The two paths apply different tonal mappings:

1. **Direct readout** (`bayer_to_mono(buf, 0)`): operates on `buf` which has
   passed through Stage 6 (`apply_colour_filter`).  With `--filter red`, R
   pixels are scaled by 2.0, G by 0.7, B by 0.25.

2. **AMaZE path** (`amaze_desaturate(raw_path)`): creates a fresh LibRaw
   instance with camera WB only, then desaturates with fixed Rec.709 weights
   (0.2126R + 0.7152G + 0.0722B).  **Our virtual colour filter is never
   applied.**

After normalisation to [0,1], the diff contains:
- CB artifacts (what we want to remove)
- Genuine detail differences (what we want to keep)
- **The entire tonal remapping from the colour filter** (unintended)

### Visible artifact

The wavelet decomposition of this contaminated diff distributes the colour
filter's tonal effect across wavelet scales.  With default `s1=0.0`, scale 1
is dropped but scales 2+ are injected losslessly.  The result is
**frequency-dependent tonal rendering**: the colour filter effect is applied
at medium spatial frequencies (scales 2+) but not at the finest scale (1)
or at DC (which comes from the AMaZE base).  This creates:

- Halos around colour transitions (e.g. bright/dark boundary where the filter
  changes the relative brightness of two differently-coloured regions)
- Inconsistent darkening/brightening at different detail levels
- The AMaZE base retains Rec.709 tonal balance while injected detail carries
  the colour filter's tonal mapping — a visual mismatch

With `--filter neutral` (weights 1:1:1) the effect is negligible because
both paths produce similar tonal renderings.  The severity scales with how
far the filter weights deviate from 1:1:1 — worst with `--filter red` and
`--filter ir`.


## Solution

Modify `amaze_desaturate()` to accept optional per-channel weights for the
RGB-to-mono desaturation step, replacing the fixed Rec.709 coefficients.
When the caller (hybrid fusion) provides colour filter weights, the AMaZE
path produces the same tonal mapping as the direct path — so the diff
contains only structural differences (CB + detail), not tonal ones.


## Detailed Design

### 1. Change `amaze_desaturate()` signature

```cpp
// Current:
MonoImage amaze_desaturate(const char* raw_path,
                           bool preserve_orientation = false);

// New:
MonoImage amaze_desaturate(const char* raw_path,
                           bool preserve_orientation = false,
                           const float* channel_weights = nullptr);
```

When `channel_weights` is non-null, it points to 3 floats `{R, G, B}`.
When null (default), use Rec.709 weights for backward compatibility
(standalone `--fusion amaze` mode).

### 2. Modify desaturation loop in `amaze_desat.cpp`

```cpp
// Current (line 66-71):
for (int i = 0, n = w * h; i < n; ++i) {
    float r = static_cast<float>(pixels[i * 3 + 0]);
    float g = static_cast<float>(pixels[i * 3 + 1]);
    float b = static_cast<float>(pixels[i * 3 + 2]);
    mono.data[i] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

// New:
float wr, wg, wb;
if (channel_weights) {
    // Normalise so weights sum to 1 (energy-preserving)
    float sum = channel_weights[0] + channel_weights[1] + channel_weights[2];
    wr = channel_weights[0] / sum;
    wg = channel_weights[1] / sum;
    wb = channel_weights[2] / sum;
} else {
    wr = 0.2126f;
    wg = 0.7152f;
    wb = 0.0722f;
}

for (int i = 0, n = w * h; i < n; ++i) {
    float r = static_cast<float>(pixels[i * 3 + 0]);
    float g = static_cast<float>(pixels[i * 3 + 1]);
    float b = static_cast<float>(pixels[i * 3 + 2]);
    mono.data[i] = wr * r + wg * g + wb * b;
}
```

**Why normalise to sum=1?**  The virtual colour filter weights in Stage 6
are not normalised (e.g. red filter sums to 2.0+0.7+0.25 = 2.95).  On the
direct path, this is compensated by white_level tracking.  On the AMaZE path,
we're applying weights to an already-processed RGB image.  Normalising to
sum=1 preserves the overall brightness level (the AMaZE path already has its
own white_level=65535), while matching the *relative* channel mix.  The [0,1]
normalisation step in the hybrid fusion (dividing by respective white_levels)
then brings both paths into the same domain.

### 3. Pass filter weights through hybrid callers

#### `amaze_hybrid_wavelet.h` / `.cpp`

Add `const float* channel_weights = nullptr` to `AmazeHybridWaveletParams`:

```cpp
struct AmazeHybridWaveletParams {
    // ... existing fields ...
    const float* channel_weights = nullptr;  // {R, G, B} for AMaZE desaturation
};
```

In `amaze_hybrid_wavelet()`, pass to `amaze_desaturate()`:

```cpp
auto amaze = amaze_desaturate(raw_path, /*preserve_orientation=*/true,
                               params.channel_weights);
```

#### `amaze_hybrid.h` / `.cpp`

Add `const float* channel_weights = nullptr` to `AmazeHybridParams`:

```cpp
struct AmazeHybridParams {
    const float* channel_weights = nullptr;
};
```

In `amaze_hybrid()`, pass through:

```cpp
auto amaze = amaze_desaturate(raw_path, /*preserve_orientation=*/true,
                               params.channel_weights);
```

#### `main.cpp`

At the call sites (around lines 1046 and 1070), wire the filter weights:

```cpp
// amaze-hybrid-wavelet (line ~1046):
opts.hybrid_wavelet_params.channel_weights = filter_weights;

// amaze-hybrid (line ~1070):
AmazeHybridParams hp;
hp.channel_weights = filter_weights;
mono = raw_mono::amaze_hybrid(opts.input_path, buf, hp);
```

The `filter_weights` pointer (line 964) is already resolved to either
`opts.custom_weights` or `opts.filter->weights` — the same pointer used
by `apply_colour_filter()`.

### 4. `--fusion amaze` standalone mode: unchanged

The standalone `--fusion amaze` mode (conventional baseline comparison) should
continue using Rec.709 desaturation.  It bypasses our pipeline entirely and
serves as a reference for what conventional tools produce.  No colour filter
interaction needed.


## Interaction with WB Normalisation

The AMaZE path applies camera WB via LibRaw (`use_camera_wb = 1`), which
is equivalent to our Stage 5 normalisation with `--wb camera`.  The colour
filter weights are the only missing piece.

When the user specifies non-default WB (`--wb daylight` or `--wb-multipliers`),
the direct path uses those multipliers in Stage 5, but AMaZE still uses
camera WB.  This is an existing discrepancy but is much smaller in
magnitude than the colour filter discrepancy (WB multipliers are typically
within 2x of each other; colour filter weights can be 10x apart).  The [0,1]
normalisation absorbs most of the global brightness difference.  Addressing
the WB discrepancy is out of scope for this task.


## Edge Cases

1. **Neutral filter (weights 1:1:1):** normalised weights = 1/3 each.
   Different from Rec.709 (0.21, 0.72, 0.07).  **This is a deliberate
   behavioural change** — even with the default `--filter neutral`, the
   AMaZE desaturation changes from green-dominant Rec.709 to equal-weight.
   This is correct: the direct path with neutral filter treats all channels
   equally, so the AMaZE path should too for the diff to be structural
   only.  The hybrid fusion result will be slightly different from before
   (different AMaZE base) but should be equivalent or better since the
   tonal mappings now match.  Verify with integration test #5.

2. **Extreme weights (e.g. IR: 2.5, 0.5, 0.1):** normalised to
   (0.806, 0.161, 0.032).  The AMaZE image will look very different from
   Rec.709 (red channel dominates), but it will match the direct path's
   tonal rendering, which is the goal.

3. **Zero weight (e.g. custom `--weights 1,0,0`):** normalised to (1,0,0).
   Only the red channel contributes.  Works correctly — AMaZE's green and
   blue are zeroed out, matching the direct path where G and B Bayer pixels
   contribute nothing.

4. **All-zero weights:** impossible — the CLI rejects zero/negative values.


## Testing

### Test conventions

Tests use the project's lightweight framework: `assert()` + `RUN_TEST` macro
(no external framework).  Each test is a `static void test_foo()` function.
Use `ASSERT(cond)` (throws on failure) rather than bare `assert()`.

All tests for `amaze_desaturate()` are **integration tests** because the
function takes a raw file path and opens it via LibRaw — there is no way to
call it with synthetic data.  Guard all tests with `#ifdef TEST_RAW_FILE`.
The test RAW file path is `test/samples/olympus_em10.ORF` (Olympus E-M10,
4640x3472, 12-bit), provided at configure time via
`cmake -B build -DTEST_RAW_FILE=test/samples/olympus_em10.ORF`.

If creating a new test file (recommended: `test/test_amaze_hybrid.cpp`),
add the corresponding `add_executable`, source list, `target_compile_definitions`
for `TEST_RAW_FILE`, and `add_test` to `CMakeLists.txt`.  Follow the pattern
of existing test targets (e.g. `test_residual_fusion`).

### Build and run

```bash
cmake -B build -DTEST_RAW_FILE=test/samples/olympus_em10.ORF
cmake --build build
ctest --test-dir build
```

### Integration tests (all require test RAW file)

1. **`amaze_desaturate` with Rec.709 weights (backward compat):**
   - Call with `channel_weights = nullptr` → verify output matches
     calling with explicit Rec.709 weights `{0.2126, 0.7152, 0.0722}`.

2. **`amaze_desaturate` with equal weights:**
   - Call with `{1, 1, 1}` → compare against a second call with
     `{3, 3, 3}` (normalisation should produce identical output).

3. **`amaze_desaturate` with red-dominant weights:**
   - Call with `{1, 0.01, 0.01}` → verify mean pixel value is
     significantly different from Rec.709 output (red-heavy scene areas
     should be brighter, blue areas darker).

4. **Weight normalisation:**
   - Call with `{2, 1, 0.5}` and `{4, 2, 1}` (same ratios, different
     scale) → verify outputs are identical (pixel-exact or within
     float rounding tolerance).

5. **Hybrid wavelet with neutral filter:**
   - Run `amaze_hybrid_wavelet` with `channel_weights = filter_neutral.weights`
     → output should be close to but not identical with previous default
     (1/3-equal vs Rec.709 AMaZE base).  Verify dimensions and white_level
     match, and that pixel values are within reasonable tolerance (e.g.
     max absolute diff < 5% of white_level).

6. **Hybrid wavelet with red filter: diff is structural only:**
   - Generate direct readout with red filter weights applied to buf.
   - Generate AMaZE with red channel weights.
   - Normalise both to [0,1] and compute diff.
   - Verify mean of |diff| is small (< 0.01) — no large tonal component.

7. **Hybrid wavelet with red filter: no halos:**
   - Run full `amaze_hybrid_wavelet` with red filter.
   - Compare `compare_images.py` output against neutral filter results.
   - Verify cb/hf is comparable, and no anomalous MF% increase (which
     would indicate tonal mapping leaking into wavelet scales).
   - This test is manual (run from CLI), not an automated unit test.


## Files Modified

| File | Change |
|------|--------|
| `include/raw_mono/amaze_desat.h` | Add `channel_weights` parameter |
| `src/amaze_desat.cpp` | Normalise weights, use in desaturation loop |
| `include/raw_mono/amaze_hybrid_wavelet.h` | Add `channel_weights` to params |
| `src/amaze_hybrid_wavelet.cpp` | Pass weights to `amaze_desaturate()` |
| `include/raw_mono/amaze_hybrid.h` | Add `channel_weights` to params |
| `src/amaze_hybrid.cpp` | Pass weights to `amaze_desaturate()` |
| `src/main.cpp` | Wire `filter_weights` to hybrid params |
| `test/test_amaze_hybrid.cpp` | New test file: integration tests 1–6 |
| `CMakeLists.txt` | Add `test_amaze_hybrid` target |


## Metric Impact (Expected)

**With `--filter neutral`:** the AMaZE base changes from Rec.709 desaturation
(green-dominant: 0.21R + 0.72G + 0.07B) to equal-weight (1/3 each).  This is
a deliberate behavioural change — the previous Rec.709 desaturation was a
tonal mismatch with the direct path.  Expect small metric shifts: the AMaZE
base will be slightly brighter in red/blue-heavy regions and slightly darker
in green-heavy regions.  The hybrid fusion result should be metrically similar
overall.  Run `compare_images.py` before and after to quantify.

**With non-neutral filters:** significant improvement.  The diff will no longer
contain tonal mapping artifacts, so:
- **cb/hf** should remain low (no new CB introduced)
- **hf_rms_edges** should remain high (detail still injected)
- **MF%** should decrease slightly (no longer injecting tonal mapping as
  spurious mid-frequency energy)
- Visual halos around colour transitions should disappear

Verify with `compare_images.py` on the test image with `--filter red`.
