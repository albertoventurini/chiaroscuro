#include <cstdio>
#include <stdexcept>

#include "raw_mono/tiff_import.h"

// =========================================================================
// Helpers
// =========================================================================

static int tests_run    = 0;
static int tests_passed = 0;

#define RUN_TEST(fn)                                                          \
    do {                                                                      \
        ++tests_run;                                                          \
        std::printf("  %-55s ", #fn);                                         \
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

// =========================================================================
// detect_input_type() unit tests
// =========================================================================

static void test_detect_tiff_lowercase()
{
    ASSERT(raw_mono::detect_input_type("photo.tif") == raw_mono::InputFileType::tiff);
    ASSERT(raw_mono::detect_input_type("photo.tiff") == raw_mono::InputFileType::tiff);
}

static void test_detect_tiff_uppercase()
{
    ASSERT(raw_mono::detect_input_type("photo.TIF") == raw_mono::InputFileType::tiff);
    ASSERT(raw_mono::detect_input_type("photo.TIFF") == raw_mono::InputFileType::tiff);
}

static void test_detect_tiff_mixed_case()
{
    ASSERT(raw_mono::detect_input_type("photo.Tif") == raw_mono::InputFileType::tiff);
    ASSERT(raw_mono::detect_input_type("photo.Tiff") == raw_mono::InputFileType::tiff);
}

static void test_detect_raw_extensions()
{
    ASSERT(raw_mono::detect_input_type("image.orf") == raw_mono::InputFileType::raw);
    ASSERT(raw_mono::detect_input_type("image.cr3") == raw_mono::InputFileType::raw);
    ASSERT(raw_mono::detect_input_type("image.CR2") == raw_mono::InputFileType::raw);
    ASSERT(raw_mono::detect_input_type("image.NEF") == raw_mono::InputFileType::raw);
    ASSERT(raw_mono::detect_input_type("image.arw") == raw_mono::InputFileType::raw);
    ASSERT(raw_mono::detect_input_type("image.DNG") == raw_mono::InputFileType::raw);
    ASSERT(raw_mono::detect_input_type("image.raf") == raw_mono::InputFileType::raw);
    ASSERT(raw_mono::detect_input_type("image.pef") == raw_mono::InputFileType::raw);
}

static void test_detect_unknown()
{
    ASSERT(raw_mono::detect_input_type("readme.txt") == raw_mono::InputFileType::unknown);
    ASSERT(raw_mono::detect_input_type("photo.jpg") == raw_mono::InputFileType::unknown);
    ASSERT(raw_mono::detect_input_type("photo.png") == raw_mono::InputFileType::unknown);
    ASSERT(raw_mono::detect_input_type("noext") == raw_mono::InputFileType::unknown);
}

static void test_detect_null()
{
    ASSERT(raw_mono::detect_input_type(nullptr) == raw_mono::InputFileType::unknown);
}

static void test_detect_path_with_dirs()
{
    ASSERT(raw_mono::detect_input_type("/home/user/photos/test.tif") == raw_mono::InputFileType::tiff);
    ASSERT(raw_mono::detect_input_type("/home/user/photos/test.CR3") == raw_mono::InputFileType::raw);
}

static void test_detect_dotfile()
{
    ASSERT(raw_mono::detect_input_type(".hidden") == raw_mono::InputFileType::unknown);
}

// =========================================================================
// Integration tests (guarded by TEST_TIFF_FILE)
// =========================================================================

#ifdef TEST_TIFF_FILE

static void test_load_tiff_file()
{
    auto result = raw_mono::load_tiff(TEST_TIFF_FILE);
    ASSERT(result.demosaic.mono.width > 0);
    ASSERT(result.demosaic.mono.height > 0);
    ASSERT(!result.demosaic.mono.data.empty());
    ASSERT(result.demosaic.mono.white_level > 0.0f);
}

static void test_load_tiff_rgb_has_rgb()
{
    auto result = raw_mono::load_tiff(TEST_TIFF_FILE);
    // This test assumes the test file is RGB; skip assertion if grayscale
    if (result.demosaic.has_rgb()) {
        ASSERT(result.demosaic.rgb.width == result.demosaic.mono.width);
        ASSERT(result.demosaic.rgb.height == result.demosaic.mono.height);
        ASSERT(result.demosaic.rgb.data.size() ==
               static_cast<size_t>(result.demosaic.rgb.width) * result.demosaic.rgb.height * 3);
    }
}

#endif // TEST_TIFF_FILE

// =========================================================================

int main()
{
    std::printf("test_tiff_import\n");

    // Unit tests (no files needed)
    RUN_TEST(test_detect_tiff_lowercase);
    RUN_TEST(test_detect_tiff_uppercase);
    RUN_TEST(test_detect_tiff_mixed_case);
    RUN_TEST(test_detect_raw_extensions);
    RUN_TEST(test_detect_unknown);
    RUN_TEST(test_detect_null);
    RUN_TEST(test_detect_path_with_dirs);
    RUN_TEST(test_detect_dotfile);

#ifdef TEST_TIFF_FILE
    std::printf("\n  Integration tests (file: %s)\n", TEST_TIFF_FILE);
    RUN_TEST(test_load_tiff_file);
    RUN_TEST(test_load_tiff_rgb_has_rgb);
#else
    std::printf("\n  (Integration tests skipped — no TEST_TIFF_FILE)\n");
#endif

    std::printf("\n%d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
