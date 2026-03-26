#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "pipeline_runner.h"
#include "mask.h"

// libjpeg for JPEG read-back
#include <jpeglib.h>
// libtiff for DNG read-back
#include <tiffio.h>

// =========================================================================
// Helpers
// =========================================================================

static int tests_run    = 0;
static int tests_passed = 0;

#define RUN_TEST(fn)                                                          \
    do {                                                                      \
        ++tests_run;                                                          \
        std::printf("  %-50s ", #fn);                                         \
        try {                                                                 \
            fn();                                                             \
            ++tests_passed;                                                   \
            std::printf("PASS\n");                                            \
        } catch (const std::exception& e) {                                   \
            std::printf("FAIL: %s\n", e.what());                              \
        } catch (...) {                                                       \
            std::printf("FAIL: unknown exception\n");                         \
        }                                                                     \
    } while (0)

#define ASSERT(cond)                                                          \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error("assertion failed: " #cond);             \
    } while (0)

#ifdef TEST_RAW_FILE

static Options make_opts()
{
    Options opts;
    opts.input_path = TEST_RAW_FILE;
    opts.quiet = true;
    return opts;
}

// Read JPEG dimensions via libjpeg.
static bool read_jpeg_dims(const char* path, int& w, int& h)
{
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, f);
    jpeg_read_header(&cinfo, TRUE);
    w = static_cast<int>(cinfo.image_width);
    h = static_cast<int>(cinfo.image_height);
    jpeg_destroy_decompress(&cinfo);
    std::fclose(f);
    return true;
}

// Read TIFF/DNG dimensions via libtiff.
static bool read_tiff_dims(const char* path, int& w, int& h)
{
    TIFF* tif = TIFFOpen(path, "r");
    if (!tif) return false;
    // Navigate to SubIFD (main image) if present
    uint16_t count = 0;
    uint64_t* offsets = nullptr;
    if (TIFFGetField(tif, TIFFTAG_SUBIFD, &count, &offsets) && count > 0)
        TIFFSetSubDirectory(tif, offsets[0]);
    uint32_t tw = 0, th = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &tw);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &th);
    w = static_cast<int>(tw);
    h = static_cast<int>(th);
    TIFFClose(tif);
    return true;
}

// ── Test: JPEG export produces valid file with correct dimensions ──
static void test_jpeg_export()
{
    Options opts = make_opts();
    ProcessedImage pi = load_and_process(TEST_RAW_FILE, opts);

    // Capture expected output dimensions before export (which mutates pi.mono)
    int ori = pi.orientation();
    bool swaps = (ori >= 5 && ori <= 8);
    int expect_w = swaps ? pi.mono.height : pi.mono.width;
    int expect_h = swaps ? pi.mono.width  : pi.mono.height;

    std::string out = "/tmp/test_export_jpeg.jpg";
    raw_mono::MaskList masks;

    export_image(pi, masks, out.c_str(), TEST_RAW_FILE,
                 true, 92, 1.0f, raw_mono::ClipMode::clamp, 16);

    int jw = 0, jh = 0;
    ASSERT(read_jpeg_dims(out.c_str(), jw, jh));
    ASSERT(jw == expect_w);
    ASSERT(jh == expect_h);

    std::remove(out.c_str());
}

// ── Test: DNG export produces valid file with correct dimensions ──
static void test_dng_export()
{
    Options opts = make_opts();
    ProcessedImage pi = load_and_process(TEST_RAW_FILE, opts);

    std::string out = "/tmp/test_export_dng.dng";
    raw_mono::MaskList masks;

    export_image(pi, masks, out.c_str(), TEST_RAW_FILE,
                 false, 92, 1.0f, raw_mono::ClipMode::clamp, 16);

    int tw = 0, th = 0;
    ASSERT(read_tiff_dims(out.c_str(), tw, th));
    ASSERT(tw > 0 && th > 0);

    std::remove(out.c_str());
}

// ── Test: filter re-application updates mono data ──
static void test_filter_reapplication()
{
    Options opts = make_opts();
    ProcessedImage pi = load_and_process(TEST_RAW_FILE, opts);

    if (!pi.has_rgb) {
        std::printf("(skip: no RGB) ");
        return;
    }

    // Snapshot original mono data
    std::vector<float> original(pi.mono.data.begin(), pi.mono.data.end());

    // Set a non-neutral filter (heavy red)
    pi.display_params.user.filter_weights[0] = 2.0f;
    pi.display_params.user.filter_weights[1] = 0.5f;
    pi.display_params.user.filter_weights[2] = 0.2f;

    std::string out = "/tmp/test_export_filter.jpg";
    raw_mono::MaskList masks;

    export_image(pi, masks, out.c_str(), TEST_RAW_FILE,
                 true, 92, 1.0f, raw_mono::ClipMode::clamp, 16);

    // After export, pi.mono should have been updated by the gain map
    bool changed = false;
    for (size_t i = 0; i < original.size() && i < pi.mono.data.size(); ++i) {
        if (original[i] != pi.mono.data[i]) {
            changed = true;
            break;
        }
    }
    ASSERT(changed);

    std::remove(out.c_str());
}

#endif // TEST_RAW_FILE

int main()
{
    std::printf("test_export:\n");

#ifdef TEST_RAW_FILE
    RUN_TEST(test_jpeg_export);
    RUN_TEST(test_dng_export);
    RUN_TEST(test_filter_reapplication);
#else
    std::printf("  (integration tests skipped — no TEST_RAW_FILE)\n");
#endif

    std::printf("\n  %d/%d passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
