#include "raw_mono/dng_writer.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/raw_image.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <tiffio.h>

#ifdef TEST_RAW_FILE
#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/filters.h"
#endif

// ── Test helpers ─────────────────────────────────────────────────────

static int tests_run = 0;
static int tests_passed = 0;

#define RUN_TEST(fn)                                                     \
    do {                                                                 \
        ++tests_run;                                                     \
        std::printf("  %-50s ", #fn);                                    \
        fn();                                                            \
        ++tests_passed;                                                  \
        std::printf("OK\n");                                             \
    } while (0)

static const char* tmp_path = "/tmp/raw_mono_test.dng";

static void cleanup_tmp()
{
    std::remove(tmp_path);
}

// Build a small synthetic MonoImage and RawImage for unit tests.
static raw_mono::MonoImage make_test_mono(int w, int h, float white_level)
{
    raw_mono::MonoImage m;
    m.width       = w;
    m.height      = h;
    m.white_level = white_level;
    m.data.resize(static_cast<size_t>(w) * h);
    // Gradient: top-left = 0, bottom-right = white_level
    for (int r = 0; r < h; ++r)
        for (int c = 0; c < w; ++c)
            m.data[r * w + c] = white_level
                * (static_cast<float>(r) / (h - 1) + static_cast<float>(c) / (w - 1))
                / 2.0f;
    return m;
}

static raw_mono::RawImage make_test_raw()
{
    raw_mono::RawImage raw;
    raw.make        = "Test";
    raw.model       = "Camera";
    raw.orientation = 1;
    raw.timestamp   = 1738972800;   // 2025-02-08 00:00:00 UTC
    return raw;
}

// ── Unit tests ───────────────────────────────────────────────────────

static void test_write_creates_file()
{
    cleanup_tmp();
    auto mono = make_test_mono(64, 48, 4000.0f);
    auto raw  = make_test_raw();
    raw_mono::write_dng(tmp_path, mono, raw);

    FILE* f = std::fopen(tmp_path, "rb");
    assert(f && "DNG file was not created");
    std::fclose(f);
    cleanup_tmp();
}

static void test_ifd0_is_thumbnail()
{
    auto mono = make_test_mono(64, 48, 4000.0f);
    auto raw  = make_test_raw();
    raw_mono::write_dng(tmp_path, mono, raw);

    TIFF* tif = TIFFOpen(tmp_path, "r");
    assert(tif);

    // IFD0 should be the reduced-resolution thumbnail
    uint32_t subtype = 0;
    TIFFGetField(tif, TIFFTAG_SUBFILETYPE, &subtype);
    assert(subtype == FILETYPE_REDUCEDIMAGE);

    uint32_t w = 0, h = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    assert(w <= 256 && h <= 256);
    assert(w > 0 && h > 0);

    uint16_t bps = 0, spp = 0;
    TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    assert(bps == 8);
    assert(spp == 1);

    TIFFClose(tif);
    cleanup_tmp();
}

static void test_dng_identification_tags()
{
    auto mono = make_test_mono(64, 48, 4000.0f);
    auto raw  = make_test_raw();
    raw_mono::write_dng(tmp_path, mono, raw);

    TIFF* tif = TIFFOpen(tmp_path, "r");
    assert(tif);

    // DNGVersion (fixed-count BYTE tag — no count parameter)
    uint8_t* ver = nullptr;
    int ok = TIFFGetField(tif, TIFFTAG_DNGVERSION, &ver);
    assert(ok == 1);
    assert(ver[0] == 1 && ver[1] == 4 && ver[2] == 0 && ver[3] == 0);

    // UniqueCameraModel
    char* model = nullptr;
    ok = TIFFGetField(tif, TIFFTAG_UNIQUECAMERAMODEL, &model);
    assert(ok == 1);
    assert(std::strcmp(model, "Test Camera") == 0);

    TIFFClose(tif);
    cleanup_tmp();
}

static void test_subifd_main_image_16bit()
{
    auto mono = make_test_mono(64, 48, 4000.0f);
    auto raw  = make_test_raw();
    raw_mono::write_dng(tmp_path, mono, raw);

    TIFF* tif = TIFFOpen(tmp_path, "r");
    assert(tif);

    // Navigate to SubIFD
    uint16_t nsub = 0;
    uint64_t* offsets = nullptr;
    int ok = TIFFGetField(tif, TIFFTAG_SUBIFD, &nsub, &offsets);
    assert(ok == 1 && nsub == 1);
    TIFFSetSubDirectory(tif, offsets[0]);

    // Verify main image properties
    uint32_t subtype = 99;
    TIFFGetField(tif, TIFFTAG_SUBFILETYPE, &subtype);
    assert(subtype == 0);

    uint32_t w = 0, h = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    assert(w == 64 && h == 48);

    uint16_t bps = 0, spp = 0, photo = 99;
    TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetField(tif, TIFFTAG_PHOTOMETRIC, &photo);
    assert(bps == 16);
    assert(spp == 1);
    assert(photo == PHOTOMETRIC_MINISBLACK);

    TIFFClose(tif);
    cleanup_tmp();
}

static void test_pixel_values_clamp()
{
    // Create an image with some values above white_level.
    raw_mono::MonoImage mono;
    mono.width       = 4;
    mono.height      = 1;
    mono.white_level = 1000.0f;
    mono.data = {0.0f, 500.0f, 1000.0f, 1500.0f};

    auto raw = make_test_raw();
    raw_mono::write_dng(tmp_path, mono, raw, raw_mono::ClipMode::clamp, 16);

    TIFF* tif = TIFFOpen(tmp_path, "r");
    assert(tif);

    // Navigate to SubIFD (main image)
    uint16_t nsub = 0;
    uint64_t* offsets = nullptr;
    TIFFGetField(tif, TIFFTAG_SUBIFD, &nsub, &offsets);
    TIFFSetSubDirectory(tif, offsets[0]);

    uint16_t row_buf[4];
    TIFFReadScanline(tif, row_buf, 0);

    // pixel 0: 0.0 / 1000 * 65535 = 0
    assert(row_buf[0] == 0);
    // pixel 1: 500 / 1000 * 65535 = 32768 (approx)
    assert(row_buf[1] >= 32766 && row_buf[1] <= 32769);
    // pixel 2: 1000 / 1000 * 65535 = 65535
    assert(row_buf[2] == 65535);
    // pixel 3: 1500 / 1000 -> clipped to 65535
    assert(row_buf[3] == 65535);

    TIFFClose(tif);
    cleanup_tmp();
}

static void test_pixel_values_scale()
{
    // Same image, but with scale mode: max pixel (1500) -> 65535.
    raw_mono::MonoImage mono;
    mono.width       = 4;
    mono.height      = 1;
    mono.white_level = 1000.0f;
    mono.data = {0.0f, 500.0f, 1000.0f, 1500.0f};

    auto raw = make_test_raw();
    raw_mono::write_dng(tmp_path, mono, raw, raw_mono::ClipMode::scale, 16);

    TIFF* tif = TIFFOpen(tmp_path, "r");
    assert(tif);

    uint16_t nsub = 0;
    uint64_t* offsets = nullptr;
    TIFFGetField(tif, TIFFTAG_SUBIFD, &nsub, &offsets);
    TIFFSetSubDirectory(tif, offsets[0]);

    uint16_t row_buf[4];
    TIFFReadScanline(tif, row_buf, 0);

    // Scale: max = 1500, so factor = 65535 / 1500 = 43.69
    // pixel 0: 0
    assert(row_buf[0] == 0);
    // pixel 1: 500/1500 * 65535 = 21845
    assert(row_buf[1] >= 21844 && row_buf[1] <= 21846);
    // pixel 2: 1000/1500 * 65535 = 43690
    assert(row_buf[2] >= 43689 && row_buf[2] <= 43691);
    // pixel 3: 1500/1500 * 65535 = 65535
    assert(row_buf[3] == 65535);

    TIFFClose(tif);
    cleanup_tmp();
}

static void test_8bit_output()
{
    raw_mono::MonoImage mono;
    mono.width       = 2;
    mono.height      = 1;
    mono.white_level = 255.0f;
    mono.data = {0.0f, 255.0f};

    auto raw = make_test_raw();
    raw_mono::write_dng(tmp_path, mono, raw, raw_mono::ClipMode::clamp, 8);

    TIFF* tif = TIFFOpen(tmp_path, "r");
    assert(tif);

    uint16_t nsub = 0;
    uint64_t* offsets = nullptr;
    TIFFGetField(tif, TIFFTAG_SUBIFD, &nsub, &offsets);
    TIFFSetSubDirectory(tif, offsets[0]);

    uint16_t bps = 0;
    TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    assert(bps == 8);

    uint8_t row_buf[2];
    TIFFReadScanline(tif, row_buf, 0);
    assert(row_buf[0] == 0);
    assert(row_buf[1] == 255);

    TIFFClose(tif);
    cleanup_tmp();
}

static void test_metadata_tags()
{
    auto mono = make_test_mono(32, 32, 1000.0f);
    auto raw  = make_test_raw();
    raw_mono::write_dng(tmp_path, mono, raw);

    TIFF* tif = TIFFOpen(tmp_path, "r");
    assert(tif);

    char* make = nullptr;
    TIFFGetField(tif, TIFFTAG_MAKE, &make);
    assert(make && std::strcmp(make, "Test") == 0);

    char* model = nullptr;
    TIFFGetField(tif, TIFFTAG_MODEL, &model);
    assert(model && std::strcmp(model, "Camera") == 0);

    uint16_t orient = 0;
    TIFFGetField(tif, TIFFTAG_ORIENTATION, &orient);
    assert(orient == 1);

    char* sw = nullptr;
    TIFFGetField(tif, TIFFTAG_SOFTWARE, &sw);
    assert(sw && std::strstr(sw, "raw-mono") != nullptr);

    char* dt = nullptr;
    TIFFGetField(tif, TIFFTAG_DATETIME, &dt);
    assert(dt != nullptr);  // We set a timestamp, so datetime should exist

    TIFFClose(tif);
    cleanup_tmp();
}

static void test_empty_image_throws()
{
    raw_mono::MonoImage mono;  // empty
    auto raw = make_test_raw();
    bool threw = false;
    try {
        raw_mono::write_dng(tmp_path, mono, raw);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    cleanup_tmp();
}

// ── Integration tests ────────────────────────────────────────────────

#ifdef TEST_RAW_FILE

static void test_full_pipeline_to_dng()
{
    // Run the entire pipeline on a real RAW file and write DNG.
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);
    auto mono = raw_mono::bayer_to_mono(buf, 0.3f).mono;

    raw_mono::write_dng(tmp_path, mono, img);

    // Verify the output DNG is valid.
    TIFF* tif = TIFFOpen(tmp_path, "r");
    assert(tif);

    // IFD0 = thumbnail
    uint32_t subtype = 0;
    TIFFGetField(tif, TIFFTAG_SUBFILETYPE, &subtype);
    assert(subtype == FILETYPE_REDUCEDIMAGE);

    // DNG tags present (DNGVersion is a fixed-count BYTE tag — no count parameter)
    uint8_t* ver = nullptr;
    int ok = TIFFGetField(tif, TIFFTAG_DNGVERSION, &ver);
    assert(ok == 1);

    // Navigate to SubIFD
    uint16_t nsub = 0;
    uint64_t* offsets = nullptr;
    ok = TIFFGetField(tif, TIFFTAG_SUBIFD, &nsub, &offsets);
    assert(ok == 1 && nsub == 1);
    TIFFSetSubDirectory(tif, offsets[0]);

    // Main image matches source dimensions
    uint32_t w = 0, h = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    assert(w == static_cast<uint32_t>(img.width));
    assert(h == static_cast<uint32_t>(img.height));

    uint16_t bps = 0, spp = 0, photo = 99;
    TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetField(tif, TIFFTAG_PHOTOMETRIC, &photo);
    assert(bps == 16);
    assert(spp == 1);
    assert(photo == PHOTOMETRIC_MINISBLACK);

    // Read a scanline to verify data is non-zero
    std::vector<uint16_t> row(w);
    TIFFReadScanline(tif, row.data(), h / 2);
    uint16_t rmax = 0;
    for (uint16_t v : row)
        if (v > rmax) rmax = v;
    assert(rmax > 0 && "Main image scanline is all zeros");

    TIFFClose(tif);

    std::printf("\n    [integration] Wrote %s: %u x %u, 16-bit mono DNG\n    ",
                tmp_path, w, h);

    cleanup_tmp();
}

#endif // TEST_RAW_FILE

// ── Main ─────────────────────────────────────────────────────────────

int main()
{
    std::printf("test_dng_writer\n");

    std::printf("\n  Unit tests:\n");
    RUN_TEST(test_write_creates_file);
    RUN_TEST(test_ifd0_is_thumbnail);
    RUN_TEST(test_dng_identification_tags);
    RUN_TEST(test_subifd_main_image_16bit);
    RUN_TEST(test_pixel_values_clamp);
    RUN_TEST(test_pixel_values_scale);
    RUN_TEST(test_8bit_output);
    RUN_TEST(test_metadata_tags);
    RUN_TEST(test_empty_image_throws);

#ifdef TEST_RAW_FILE
    std::printf("\n  Integration tests (file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_full_pipeline_to_dng);
#else
    std::printf("\n  (integration tests skipped — no TEST_RAW_FILE)\n");
#endif

    std::printf("\n  %d/%d tests passed.\n\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
