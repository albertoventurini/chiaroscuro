#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

#include "raw_mono/noise_profile.h"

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

// Write a minimal noiseprofiles.json for unit tests.
static std::string write_test_json()
{
    std::string path = "/tmp/test_noiseprofiles.json";
    std::ofstream f(path);
    f << R"({
  "version": 0,
  "noiseprofiles": [
    {
      "maker": "TestMaker",
      "models": [
        {
          "model": "TestCam",
          "profiles": [
            {"name": "TestCam iso 100", "iso": 100,
             "a": [1e-5, 2e-5, 3e-5], "b": [1e-7, 2e-7, 3e-7]},
            {"name": "TestCam iso 400", "iso": 400,
             "a": [4e-5, 8e-5, 12e-5], "b": [4e-7, 8e-7, 12e-7]},
            {"name": "TestCam iso 1600", "iso": 1600,
             "a": [16e-5, 32e-5, 48e-5], "b": [16e-7, 32e-7, 48e-7]}
          ]
        },
        {
          "model": "OtherCam",
          "profiles": [
            {"name": "OtherCam iso 200", "iso": 200,
             "a": [5e-5, 5e-5, 5e-5], "b": [5e-7, 5e-7, 5e-7]}
          ]
        }
      ]
    },
    {
      "maker": "Olympus",
      "models": [
        {
          "model": "E-M10",
          "profiles": [
            {"name": "E-M10 iso 200", "iso": 200,
             "a": [5.28e-6, 4.03e-6, 1.43e-5], "b": [6.19e-9, 1.09e-8, 3.56e-8]}
          ]
        }
      ]
    }
  ]
})";
    f.close();
    return path;
}

// =========================================================================
// Unit tests — exact ISO match
// =========================================================================

static void test_exact_iso_match()
{
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("TestMaker", "TestCam", 100.0f, path.c_str());

    ASSERT(r.found);
    ASSERT(std::fabs(r.coeffs.a[0] - 1e-5) < 1e-10);
    ASSERT(std::fabs(r.coeffs.a[1] - 2e-5) < 1e-10);
    ASSERT(std::fabs(r.coeffs.a[2] - 3e-5) < 1e-10);
    ASSERT(std::fabs(r.coeffs.b[0] - 1e-7) < 1e-12);
    ASSERT(std::fabs(r.coeffs.b[1] - 2e-7) < 1e-12);
    ASSERT(std::fabs(r.coeffs.b[2] - 3e-7) < 1e-12);
}

static void test_exact_iso_match_high()
{
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("TestMaker", "TestCam", 1600.0f, path.c_str());

    ASSERT(r.found);
    ASSERT(std::fabs(r.coeffs.a[0] - 16e-5) < 1e-10);
    ASSERT(std::fabs(r.coeffs.b[2] - 48e-7) < 1e-12);
}

// =========================================================================
// Unit tests — ISO interpolation
// =========================================================================

static void test_iso_interpolation_midpoint()
{
    auto path = write_test_json();
    // ISO 250 = midpoint between 100 and 400, t = (250-100)/(400-100) = 0.5
    auto r = raw_mono::match_noise_profile("TestMaker", "TestCam", 250.0f, path.c_str());

    ASSERT(r.found);
    ASSERT(std::fabs(r.iso_lo - 100.0f) < 0.1f);
    ASSERT(std::fabs(r.iso_hi - 400.0f) < 0.1f);

    // a[0]: lerp(1e-5, 4e-5, 0.5) = 2.5e-5
    ASSERT(std::fabs(r.coeffs.a[0] - 2.5e-5) < 1e-10);
    // b[1]: lerp(2e-7, 8e-7, 0.5) = 5e-7
    ASSERT(std::fabs(r.coeffs.b[1] - 5e-7) < 1e-12);
}

static void test_iso_interpolation_quarter()
{
    auto path = write_test_json();
    // ISO 175 = (175-100)/(400-100) = 0.25
    auto r = raw_mono::match_noise_profile("TestMaker", "TestCam", 175.0f, path.c_str());

    ASSERT(r.found);
    // a[0]: lerp(1e-5, 4e-5, 0.25) = 1.75e-5
    ASSERT(std::fabs(r.coeffs.a[0] - 1.75e-5) < 1e-10);
}

// =========================================================================
// Unit tests — ISO clamping at boundaries
// =========================================================================

static void test_iso_below_range()
{
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("TestMaker", "TestCam", 50.0f, path.c_str());

    ASSERT(r.found);
    // Should clamp to lowest profile (ISO 100)
    ASSERT(std::fabs(r.coeffs.a[0] - 1e-5) < 1e-10);
    ASSERT(std::fabs(r.iso_lo - 100.0f) < 0.1f);
    ASSERT(std::fabs(r.iso_hi - 100.0f) < 0.1f);
}

static void test_iso_above_range()
{
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("TestMaker", "TestCam", 6400.0f, path.c_str());

    ASSERT(r.found);
    // Should clamp to highest profile (ISO 1600)
    ASSERT(std::fabs(r.coeffs.a[0] - 16e-5) < 1e-10);
    ASSERT(std::fabs(r.iso_lo - 1600.0f) < 0.1f);
    ASSERT(std::fabs(r.iso_hi - 1600.0f) < 0.1f);
}

// =========================================================================
// Unit tests — maker/model matching
// =========================================================================

static void test_case_insensitive_maker()
{
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("testmaker", "TestCam", 100.0f, path.c_str());
    ASSERT(r.found);
}

static void test_case_insensitive_model()
{
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("TestMaker", "testcam", 100.0f, path.c_str());
    ASSERT(r.found);
}

static void test_maker_prefix_query_shorter()
{
    // Query "Olympus" should match db "Olympus" exactly
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("Olympus", "E-M10", 200.0f, path.c_str());
    ASSERT(r.found);
    ASSERT(r.model == "E-M10");
}

static void test_maker_prefix_query_longer()
{
    // Query "TestMaker Corporation" should match db "TestMaker" (db is prefix of query)
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("TestMaker Corporation", "TestCam", 100.0f, path.c_str());
    ASSERT(r.found);
}

static void test_wrong_maker_not_found()
{
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("Nikon", "TestCam", 100.0f, path.c_str());
    ASSERT(!r.found);
}

static void test_wrong_model_not_found()
{
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("TestMaker", "NonExistent", 100.0f, path.c_str());
    ASSERT(!r.found);
}

static void test_other_model_in_same_maker()
{
    auto path = write_test_json();
    auto r = raw_mono::match_noise_profile("TestMaker", "OtherCam", 200.0f, path.c_str());
    ASSERT(r.found);
    ASSERT(std::fabs(r.coeffs.a[0] - 5e-5) < 1e-10);
}

// =========================================================================
// Unit tests — error handling
// =========================================================================

static void test_nonexistent_file()
{
    auto r = raw_mono::match_noise_profile("Olympus", "E-M10", 200.0f,
                                           "/tmp/nonexistent_noiseprofiles.json");
    ASSERT(!r.found);
}

static void test_invalid_json()
{
    std::string path = "/tmp/test_invalid_noiseprofiles.json";
    {
        std::ofstream f(path);
        f << "not valid json {{{";
    }
    auto r = raw_mono::match_noise_profile("Olympus", "E-M10", 200.0f, path.c_str());
    ASSERT(!r.found);
}

static void test_empty_json()
{
    std::string path = "/tmp/test_empty_noiseprofiles.json";
    {
        std::ofstream f(path);
        f << "{}";
    }
    auto r = raw_mono::match_noise_profile("Olympus", "E-M10", 200.0f, path.c_str());
    ASSERT(!r.found);
}

// =========================================================================
// Integration test — bundled noiseprofiles.json
// =========================================================================

static void test_bundled_database_found()
{
    // With no override, discovery must land on the bundled copy, installed
    // or in the source tree, never on a system darktable.
    unsetenv("DARKTABLE_NOISEPROFILES");
    std::string path = raw_mono::find_noiseprofiles_path();
    ASSERT(path == CHIAROSCURO_NOISEPROFILES_INSTALLED ||
           path == CHIAROSCURO_NOISEPROFILES_SOURCE);

    // It parses, and the lookup reports the file it read.
    auto r = raw_mono::match_noise_profile("OLYMPUS CORPORATION", "E-M10", 200.0f);
    ASSERT(r.found);
    ASSERT(r.path == path);
}

static void test_env_override_wins()
{
    std::string tmp = "/tmp/test_noise_profile_env.json";
    {
        std::ofstream f(tmp);
        f << R"({"version":0,"noiseprofiles":[{"maker":"Testmaker","models":[
              {"model":"T1","profiles":[{"iso":100,"a":[1e-6,1e-6,1e-6],
               "b":[1e-7,1e-7,1e-7]}]}]}]})";
    }
    setenv("DARKTABLE_NOISEPROFILES", tmp.c_str(), 1);
    std::string path = raw_mono::find_noiseprofiles_path();
    auto r = raw_mono::match_noise_profile("Testmaker", "T1", 100.0f);
    unsetenv("DARKTABLE_NOISEPROFILES");
    std::remove(tmp.c_str());
    ASSERT(path == tmp);
    ASSERT(r.found);
}

static void test_real_olympus_em10()
{
    // Bundled database, found by default
    auto r = raw_mono::match_noise_profile("Olympus", "E-M10", 200.0f);

    ASSERT(r.found);

    ASSERT(r.model == "E-M10");
    // Known values from the real file for ISO 200:
    // a = [5.278e-6, 4.031e-6, 1.428e-5]
    ASSERT(r.coeffs.a[0] > 4e-6 && r.coeffs.a[0] < 7e-6);
    ASSERT(r.coeffs.a[1] > 3e-6 && r.coeffs.a[1] < 6e-6);
    ASSERT(r.coeffs.a[2] > 1e-5 && r.coeffs.a[2] < 2e-5);
}

static void test_real_olympus_em10_interpolated()
{
    // ISO 300: between 200 and 250 in the real data
    auto r = raw_mono::match_noise_profile("Olympus", "E-M10", 300.0f);

    ASSERT(r.found);

    ASSERT(r.found);
    // Coefficients should be between ISO 250 (a[0]=6.57e-6) and ISO 320 (a[0]=8.23e-6)
    ASSERT(r.coeffs.a[0] > 6e-6 && r.coeffs.a[0] < 9e-6);
}

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("Unit tests — noise profile parser:\n");
    RUN_TEST(test_exact_iso_match);
    RUN_TEST(test_exact_iso_match_high);
    RUN_TEST(test_iso_interpolation_midpoint);
    RUN_TEST(test_iso_interpolation_quarter);
    RUN_TEST(test_iso_below_range);
    RUN_TEST(test_iso_above_range);
    RUN_TEST(test_case_insensitive_maker);
    RUN_TEST(test_case_insensitive_model);
    RUN_TEST(test_maker_prefix_query_shorter);
    RUN_TEST(test_maker_prefix_query_longer);
    RUN_TEST(test_wrong_maker_not_found);
    RUN_TEST(test_wrong_model_not_found);
    RUN_TEST(test_other_model_in_same_maker);
    RUN_TEST(test_nonexistent_file);
    RUN_TEST(test_invalid_json);
    RUN_TEST(test_empty_json);

    std::printf("\nIntegration tests — bundled noiseprofiles.json:\n");
    RUN_TEST(test_bundled_database_found);
    RUN_TEST(test_env_override_wins);
    RUN_TEST(test_real_olympus_em10);
    RUN_TEST(test_real_olympus_em10_interpolated);

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
