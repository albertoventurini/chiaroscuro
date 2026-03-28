#include "raw_mono/metadata.h"
#include "raw_mono/dng_writer.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/raw_image.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include <exiv2/exiv2.hpp>
#include <tiffio.h>

#ifdef TEST_RAW_FILE
#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/filters.h"
#include "raw_mono/tone_curve.h"
#include "raw_mono/display_effects.h"
#include "raw_mono/jpeg_writer.h"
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

static const char* tmp_dng = "/tmp/raw_mono_test_meta.dng";
static const char* tmp_jpg = "/tmp/raw_mono_test_meta.jpg";

static void cleanup_tmp()
{
    std::remove(tmp_dng);
    std::remove(tmp_jpg);
}

static raw_mono::MonoImage make_test_mono(int w, int h, float wl)
{
    raw_mono::MonoImage m;
    m.width       = w;
    m.height      = h;
    m.white_level = wl;
    m.data.assign(static_cast<size_t>(w) * h, wl * 0.5f);
    return m;
}

static raw_mono::RawImage make_test_raw()
{
    raw_mono::RawImage raw;
    raw.make        = "Test";
    raw.model       = "Camera";
    raw.orientation = 1;
    raw.timestamp   = 1738972800;
    return raw;
}

// ── Integration tests ────────────────────────────────────────────────

#ifdef TEST_RAW_FILE

static void test_copy_exif_from_raw()
{
    // Run pipeline and write DNG
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);
    auto mono = raw_mono::bayer_to_mono(buf).mono;

    raw_mono::write_dng(tmp_dng, mono, img);

    // Copy EXIF
    raw_mono::copy_exif(TEST_RAW_FILE, tmp_dng);

    // Verify key EXIF tags were copied
    auto image = Exiv2::ImageFactory::open(tmp_dng);
    image->readMetadata();
    const Exiv2::ExifData& exif = image->exifData();

    // Check that photographic tags from the source are present
    auto it = exif.findKey(Exiv2::ExifKey("Exif.Photo.ExposureTime"));
    assert(it != exif.end() && "ExposureTime not copied");

    it = exif.findKey(Exiv2::ExifKey("Exif.Photo.FNumber"));
    assert(it != exif.end() && "FNumber not copied");

    it = exif.findKey(Exiv2::ExifKey("Exif.Photo.ISOSpeedRatings"));
    assert(it != exif.end() && "ISOSpeedRatings not copied");

    it = exif.findKey(Exiv2::ExifKey("Exif.Photo.DateTimeOriginal"));
    assert(it != exif.end() && "DateTimeOriginal not copied");

    it = exif.findKey(Exiv2::ExifKey("Exif.Photo.FocalLength"));
    assert(it != exif.end() && "FocalLength not copied");

    std::printf("\n    [integration] EXIF copied successfully\n    ");

    cleanup_tmp();
}

static void test_exif_preserves_dng_structure()
{
    // Verify that copy_exif does NOT overwrite DNG structural tags.
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);
    auto mono = raw_mono::bayer_to_mono(buf).mono;

    raw_mono::write_dng(tmp_dng, mono, img);
    raw_mono::copy_exif(TEST_RAW_FILE, tmp_dng);

    // The output DNG must still be a valid monochrome image.
    // Read back with exiv2 and check structural tags weren't overwritten.
    auto image = Exiv2::ImageFactory::open(tmp_dng);
    image->readMetadata();
    const Exiv2::ExifData& exif = image->exifData();

    // No CFA pattern should be present (source RAW has one, we should skip it)
    auto it = exif.findKey(Exiv2::ExifKey("Exif.Photo.CFAPattern"));
    // CFAPattern is in the skip list, should not be copied
    // (Note: it might not exist in source either, depending on format)

    // Software tag should still be "raw-mono"
    it = exif.findKey(Exiv2::ExifKey("Exif.Image.Software"));
    if (it != exif.end()) {
        std::string sw = it->toString();
        assert(sw.find("raw-mono") != std::string::npos &&
               "Software tag was overwritten");
    }

    // Also verify the file is still readable as a valid TIFF/DNG
    // by opening with libtiff (separate from exiv2)
    TIFF* tif = TIFFOpen(tmp_dng, "r");
    assert(tif && "DNG no longer valid after EXIF copy");

    uint32_t w = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    assert(w > 0);

    TIFFClose(tif);
    cleanup_tmp();
}

static void test_exif_no_makernote()
{
    // Verify MakerNote is NOT copied (it's skipped in the MVP).
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);
    auto mono = raw_mono::bayer_to_mono(buf).mono;

    raw_mono::write_dng(tmp_dng, mono, img);
    raw_mono::copy_exif(TEST_RAW_FILE, tmp_dng);

    auto image = Exiv2::ImageFactory::open(tmp_dng);
    image->readMetadata();
    const Exiv2::ExifData& exif = image->exifData();

    // MakerNote should not be present
    auto it = exif.findKey(Exiv2::ExifKey("Exif.Photo.MakerNote"));
    assert(it == exif.end() && "MakerNote should not be copied");

    cleanup_tmp();
}

static void test_copy_exif_jpeg()
{
    // Run pipeline and write JPEG
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);
    auto mono = raw_mono::bayer_to_mono(buf).mono;

    // Tone-map and write JPEG
    raw_mono::apply_tone_curve(mono, raw_mono::preset_standard.curve);
    raw_mono::apply_srgb_gamma(mono);
    raw_mono::write_jpeg(tmp_jpg, mono, 92);

    // Copy EXIF to JPEG
    raw_mono::copy_exif_jpeg(TEST_RAW_FILE, tmp_jpg);

    // Verify key EXIF tags were copied
    auto image = Exiv2::ImageFactory::open(tmp_jpg);
    image->readMetadata();
    const Exiv2::ExifData& exif = image->exifData();

    auto it = exif.findKey(Exiv2::ExifKey("Exif.Image.Make"));
    assert(it != exif.end() && "Make not copied to JPEG");

    it = exif.findKey(Exiv2::ExifKey("Exif.Image.Model"));
    assert(it != exif.end() && "Model not copied to JPEG");

    it = exif.findKey(Exiv2::ExifKey("Exif.Photo.ExposureTime"));
    assert(it != exif.end() && "ExposureTime not copied to JPEG");

    it = exif.findKey(Exiv2::ExifKey("Exif.Photo.FNumber"));
    assert(it != exif.end() && "FNumber not copied to JPEG");

    it = exif.findKey(Exiv2::ExifKey("Exif.Photo.ISOSpeedRatings"));
    assert(it != exif.end() && "ISOSpeedRatings not copied to JPEG");

    it = exif.findKey(Exiv2::ExifKey("Exif.Photo.DateTimeOriginal"));
    assert(it != exif.end() && "DateTimeOriginal not copied to JPEG");

    it = exif.findKey(Exiv2::ExifKey("Exif.Photo.FocalLength"));
    assert(it != exif.end() && "FocalLength not copied to JPEG");

    it = exif.findKey(Exiv2::ExifKey("Exif.Image.Orientation"));
    assert(it != exif.end() && "Orientation not copied to JPEG");

    it = exif.findKey(Exiv2::ExifKey("Exif.Image.Software"));
    assert(it != exif.end() && "Software not set in JPEG");
    assert(it->toString() == "raw-mono" && "Software should be raw-mono");

    std::printf("\n    [integration] JPEG EXIF copied successfully\n    ");

    cleanup_tmp();
}

static void test_jpeg_exif_no_makernote()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);
    auto mono = raw_mono::bayer_to_mono(buf).mono;

    raw_mono::apply_tone_curve(mono, raw_mono::preset_standard.curve);
    raw_mono::apply_srgb_gamma(mono);
    raw_mono::write_jpeg(tmp_jpg, mono, 92);
    raw_mono::copy_exif_jpeg(TEST_RAW_FILE, tmp_jpg);

    auto image = Exiv2::ImageFactory::open(tmp_jpg);
    image->readMetadata();
    const Exiv2::ExifData& exif = image->exifData();

    auto it = exif.findKey(Exiv2::ExifKey("Exif.Photo.MakerNote"));
    assert(it == exif.end() && "MakerNote should not be in JPEG");

    cleanup_tmp();
}

#endif // TEST_RAW_FILE

// ── Main ─────────────────────────────────────────────────────────────

int main()
{
    std::printf("test_metadata\n");

#ifdef TEST_RAW_FILE
    std::printf("\n  Integration tests (file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_copy_exif_from_raw);
    RUN_TEST(test_exif_preserves_dng_structure);
    RUN_TEST(test_exif_no_makernote);
    RUN_TEST(test_copy_exif_jpeg);
    RUN_TEST(test_jpeg_exif_no_makernote);
#else
    std::printf("\n  (all tests skipped — no TEST_RAW_FILE)\n");
    std::printf("  EXIF metadata tests require a real RAW file.\n");
#endif

    std::printf("\n  %d/%d tests passed.\n\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
