cmake_minimum_required(VERSION 3.16)
project(raw-mono VERSION 0.1.0 LANGUAGES CXX)

# Optimise by default. Without a build type CMake passes no -O flag, so a
# plain `cmake -B build` gave an unoptimised app (CI passes Release).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- Dependencies via pkg-config ---
find_package(PkgConfig REQUIRED)

pkg_check_modules(LIBRAW REQUIRED IMPORTED_TARGET libraw)
pkg_check_modules(LIBTIFF REQUIRED IMPORTED_TARGET libtiff-4)
pkg_check_modules(EXIV2 REQUIRED IMPORTED_TARGET exiv2)
pkg_check_modules(LIBJPEG REQUIRED IMPORTED_TARGET libjpeg)

find_package(OpenMP)

pkg_check_modules(LENSFUN IMPORTED_TARGET lensfun)
pkg_check_modules(SDL3 IMPORTED_TARGET sdl3)

# --- Bundled data ---
# darktable's noise profile database (third_party/darktable/README.md).
# noise_profile.cpp looks for the installed copy, then the source tree copy,
# so development builds work without installing.  Source file properties
# apply to every target in this directory that compiles the file.
set(NOISEPROFILES_INSTALL_DIR share/chiaroscuro)
set_source_files_properties(src/noise_profile.cpp test/test_noise_profile.cpp
    PROPERTIES COMPILE_DEFINITIONS
    "CHIAROSCURO_NOISEPROFILES_INSTALLED=\"${CMAKE_INSTALL_PREFIX}/${NOISEPROFILES_INSTALL_DIR}/noiseprofiles.json\";CHIAROSCURO_NOISEPROFILES_SOURCE=\"${CMAKE_SOURCE_DIR}/third_party/darktable/noiseprofiles.json\""
)

# --- Executable ---
add_executable(raw-mono
    src/main.cpp
    src/cli_parser.cpp
    src/pipeline_runner.cpp
    src/upstream.cpp
    src/shake.cpp
    src/shake_solver.cpp
    src/fft2d.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/dng_writer.cpp
    src/metadata.cpp
    src/gaussian_blur.cpp
    src/guided_filter.cpp
    src/dehaze.cpp
    src/bilateral_blur.cpp
    src/capture_sharpen.cpp
    src/pixel_sharpen.cpp
    src/auto_radius.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/auto_exposure.cpp
    src/noise_profile.cpp
    src/wavelet_utils.cpp
    src/native_demosaic.cpp
    src/bilinear_demosaic.cpp
    src/cnn_conv.cpp
    src/direction_cnn.cpp
    src/cfa_denoise_cnn.cpp
    src/jddcnn.cpp
    src/jddcnn_weights.cpp
    src/demosaic_common.cpp
    src/denoise_wavelet_gpu.cpp
    src/colour_filter.cpp
    src/hue_mixer.cpp
    src/ca_correct.cpp
    src/libraw_desat.cpp
    src/amaze_demosaic.cpp
    src/rcd_demosaic.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
    src/edit_history.cpp
    src/sidecar.cpp
    src/mask.cpp
    src/mask_composite.cpp
    src/preview.cpp
    src/preview_gpu.cpp
    src/preview_widgets.cpp
    src/preview_masks.cpp
    src/preview_theme.cpp
    src/preview_custom_widgets.cpp
    src/preview_layout.cpp
    src/background_job.cpp
    src/preview_crop.cpp
    src/viewport_region.cpp
    src/display_processing.cpp
    src/file_dialogs.cpp
    src/tiff_import.cpp
    src/grain.cpp
    src/coating.cpp
    src/adaptive_denoise_rgb.cpp
    src/noise_estimate.cpp
    src/geometry.cpp
)
set_target_properties(raw-mono PROPERTIES OUTPUT_NAME chiaroscuro)

target_include_directories(raw-mono PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(raw-mono PRIVATE
    PkgConfig::LIBRAW
    PkgConfig::LIBTIFF
    PkgConfig::EXIV2
    PkgConfig::LIBJPEG
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(raw-mono PRIVATE OpenMP::OpenMP_CXX)
endif()

if(LENSFUN_FOUND)
    target_compile_definitions(raw-mono PRIVATE HAS_LENSFUN=1)
    target_link_libraries(raw-mono PRIVATE PkgConfig::LENSFUN)
    target_sources(raw-mono PRIVATE src/lens_correction.cpp)
else()
    target_sources(raw-mono PRIVATE src/lens_correction.cpp)
endif()

if(SDL3_FOUND)
    target_compile_definitions(raw-mono PRIVATE HAS_PREVIEW=1)
    target_link_libraries(raw-mono PRIVATE PkgConfig::SDL3)

    target_sources(raw-mono PRIVATE
        third_party/imgui/imgui.cpp
        third_party/imgui/imgui_draw.cpp
        third_party/imgui/imgui_tables.cpp
        third_party/imgui/imgui_widgets.cpp
        third_party/imgui/backends/imgui_impl_sdl3.cpp
        third_party/imgui/backends/imgui_impl_sdlgpu3.cpp
    )
    target_include_directories(raw-mono PRIVATE
        ${CMAKE_SOURCE_DIR}/third_party/imgui
        ${CMAKE_SOURCE_DIR}/third_party/imgui/backends
        ${CMAKE_SOURCE_DIR}/third_party/fonts
    )
endif()

# --- Tests ---
enable_testing()

# Sample RAW file for integration tests (set to empty to skip)
set(TEST_RAW_FILE "" CACHE FILEPATH "Path to a RAW file for integration tests")

add_executable(test_raw_import
    test/test_raw_import.cpp
    src/raw_import.cpp
    src/pipeline.cpp
)

target_include_directories(test_raw_import PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(test_raw_import PRIVATE
    PkgConfig::LIBRAW
)

if(TEST_RAW_FILE)
    target_compile_definitions(test_raw_import PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME raw_import COMMAND test_raw_import)

add_executable(test_pipeline
    test/test_pipeline.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/noise_profile.cpp
    src/gaussian_blur.cpp
    src/bilateral_blur.cpp
    src/capture_sharpen.cpp
    src/pixel_sharpen.cpp
    src/noise_estimate.cpp
    src/wavelet_utils.cpp
    src/auto_radius.cpp
)

target_include_directories(test_pipeline PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(test_pipeline PRIVATE
    PkgConfig::LIBRAW
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_pipeline PRIVATE OpenMP::OpenMP_CXX)
endif()

if(TEST_RAW_FILE)
    target_compile_definitions(test_pipeline PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME pipeline COMMAND test_pipeline)
set_tests_properties(pipeline PROPERTIES LABELS "slow")

add_executable(test_dng_writer
    test/test_dng_writer.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/dng_writer.cpp
)

target_include_directories(test_dng_writer PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(test_dng_writer PRIVATE
    PkgConfig::LIBRAW
    PkgConfig::LIBTIFF
)

if(TEST_RAW_FILE)
    target_compile_definitions(test_dng_writer PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME dng_writer COMMAND test_dng_writer)

add_executable(test_metadata
    test/test_metadata.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/dng_writer.cpp
    src/metadata.cpp
    src/gaussian_blur.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
)

target_include_directories(test_metadata PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_metadata PRIVATE
    PkgConfig::LIBRAW
    PkgConfig::LIBTIFF
    PkgConfig::EXIV2
    PkgConfig::LIBJPEG
)

if(TEST_RAW_FILE)
    target_compile_definitions(test_metadata PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME metadata COMMAND test_metadata)
set_tests_properties(metadata PROPERTIES LABELS "slow")

add_executable(test_tone_curve
    test/test_tone_curve.cpp
    src/gaussian_blur.cpp
    src/pixel_sharpen.cpp
    src/noise_estimate.cpp
    src/wavelet_utils.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
)

target_include_directories(test_tone_curve PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_tone_curve PRIVATE
    PkgConfig::LIBJPEG
)

if(TEST_RAW_FILE)
    target_compile_definitions(test_tone_curve PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME tone_curve COMMAND test_tone_curve)

add_executable(test_presets
    test/test_presets.cpp
    src/gaussian_blur.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
)

target_include_directories(test_presets PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_presets PRIVATE
    PkgConfig::LIBJPEG
)

add_test(NAME presets COMMAND test_presets)

add_executable(test_split_tone
    test/test_split_tone.cpp
    src/gaussian_blur.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
)

target_include_directories(test_split_tone PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

add_test(NAME split_tone COMMAND test_split_tone)

add_executable(test_zones test/test_zones.cpp)

target_include_directories(test_zones PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

add_test(NAME zones COMMAND test_zones)

add_executable(test_zone_moves test/test_zone_moves.cpp src/tone_curve.cpp)

target_include_directories(test_zone_moves PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

add_test(NAME zone_moves COMMAND test_zone_moves)

add_executable(test_local_effects
    test/test_local_effects.cpp
    src/display_effects.cpp
    src/gaussian_blur.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
)

target_include_directories(test_local_effects PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_local_effects PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME local_effects COMMAND test_local_effects)

add_executable(test_noise_profile
    test/test_noise_profile.cpp
    src/noise_profile.cpp
)

target_include_directories(test_noise_profile PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

add_test(NAME noise_profile COMMAND test_noise_profile)


add_executable(test_denoise
    test/test_denoise.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
    src/wavelet_utils.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/noise_profile.cpp
)

target_include_directories(test_denoise PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_denoise PRIVATE
    PkgConfig::LIBRAW
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_denoise PRIVATE OpenMP::OpenMP_CXX)
endif()

if(TEST_RAW_FILE)
    target_compile_definitions(test_denoise PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME denoise COMMAND test_denoise)
set_tests_properties(denoise PROPERTIES LABELS "slow")

add_executable(test_adaptive_denoise
    test/test_adaptive_denoise.cpp
    src/adaptive_denoise_rgb.cpp
    src/noise_estimate.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
    src/gaussian_blur.cpp
    src/wavelet_utils.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/noise_profile.cpp
)
target_include_directories(test_adaptive_denoise PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(test_adaptive_denoise PRIVATE PkgConfig::LIBRAW)
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_adaptive_denoise PRIVATE OpenMP::OpenMP_CXX)
endif()
add_test(NAME adaptive_denoise COMMAND test_adaptive_denoise)

add_executable(test_local_laplacian
    test/test_local_laplacian.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
    src/pyramid.cpp
)

target_include_directories(test_local_laplacian PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_local_laplacian PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME local_laplacian COMMAND test_local_laplacian)

add_executable(test_fast_local_laplacian
    test/test_fast_local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
    src/local_laplacian.cpp
    src/pyramid.cpp
)

target_include_directories(test_fast_local_laplacian PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_fast_local_laplacian PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME fast_local_laplacian COMMAND test_fast_local_laplacian)

add_executable(test_guided_filter
    test/test_guided_filter.cpp
    src/guided_filter.cpp
)

target_include_directories(test_guided_filter PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_guided_filter PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME guided_filter COMMAND test_guided_filter)

add_executable(test_shake
    test/test_shake.cpp
    src/shake.cpp
    src/shake_solver.cpp
    src/fft2d.cpp
)
target_include_directories(test_shake PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_shake PRIVATE OpenMP::OpenMP_CXX)
endif()
add_test(NAME shake COMMAND test_shake)
add_test(NAME shake_find COMMAND test_shake --find)
set_tests_properties(shake_find PROPERTIES LABELS "slow")

add_executable(test_dehaze
    test/test_dehaze.cpp
    src/dehaze.cpp
    src/guided_filter.cpp
)
target_include_directories(test_dehaze PRIVATE ${CMAKE_SOURCE_DIR}/include)
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_dehaze PRIVATE OpenMP::OpenMP_CXX)
endif()
add_test(NAME dehaze COMMAND test_dehaze)

add_executable(test_hue_mixer
    test/test_hue_mixer.cpp
    src/hue_mixer.cpp
    src/colour_filter.cpp
    src/gaussian_blur.cpp
)

target_include_directories(test_hue_mixer PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_hue_mixer PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME hue_mixer COMMAND test_hue_mixer)

add_executable(test_bilateral_blur
    test/test_bilateral_blur.cpp
    src/bilateral_blur.cpp
    src/gaussian_blur.cpp
)

target_include_directories(test_bilateral_blur PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_bilateral_blur PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME bilateral_blur COMMAND test_bilateral_blur)

add_executable(test_auto_exposure
    test/test_auto_exposure.cpp
    src/auto_exposure.cpp
)

target_include_directories(test_auto_exposure PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

add_test(NAME auto_exposure COMMAND test_auto_exposure)

add_executable(test_native_demosaic
    test/test_native_demosaic.cpp
    src/native_demosaic.cpp
    src/cnn_conv.cpp
    src/direction_cnn.cpp
    src/cfa_denoise_cnn.cpp
    src/wavelet_utils.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/noise_profile.cpp
)

target_include_directories(test_native_demosaic PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_native_demosaic PRIVATE
    PkgConfig::LIBRAW
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_native_demosaic PRIVATE OpenMP::OpenMP_CXX)
endif()

if(TEST_RAW_FILE)
    target_compile_definitions(test_native_demosaic PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME native_demosaic COMMAND test_native_demosaic)
set_tests_properties(native_demosaic PROPERTIES LABELS "slow")

add_executable(test_amaze_demosaic
    test/test_amaze_demosaic.cpp
    src/amaze_demosaic.cpp
    src/demosaic_common.cpp
    src/colour_filter.cpp
    src/hue_mixer.cpp
    src/gaussian_blur.cpp
    src/ca_correct.cpp
    src/guided_filter.cpp
    src/libraw_desat.cpp
    src/wavelet_utils.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/noise_profile.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
)

target_include_directories(test_amaze_demosaic PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_amaze_demosaic PRIVATE
    PkgConfig::LIBRAW
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_amaze_demosaic PRIVATE OpenMP::OpenMP_CXX)
endif()

if(TEST_RAW_FILE)
    target_compile_definitions(test_amaze_demosaic PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME amaze_demosaic COMMAND test_amaze_demosaic)
set_tests_properties(amaze_demosaic PROPERTIES LABELS "slow")

# RCD port: bit-identity with upstream RawTherapee requires no FMA contraction
# and no fast-math, for both the port and the upstream reference copy.
set_source_files_properties(
    src/rcd_demosaic.cpp
    third_party/rawtherapee/rtengine/rcd_demosaic.cc
    third_party/rawtherapee/rtengine/border_interpolate.cc
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")

add_executable(test_rcd_demosaic
    test/test_rcd_demosaic.cpp
    src/rcd_demosaic.cpp
    third_party/rawtherapee/rtengine/rcd_demosaic.cc
    third_party/rawtherapee/rtengine/border_interpolate.cc
    src/amaze_demosaic.cpp
    src/demosaic_common.cpp
    src/colour_filter.cpp
    src/hue_mixer.cpp
    src/gaussian_blur.cpp
    src/ca_correct.cpp
    src/guided_filter.cpp
    src/libraw_desat.cpp
    src/wavelet_utils.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/noise_profile.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
)

target_include_directories(test_rcd_demosaic PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/third_party/rawtherapee/rtengine
)

target_link_libraries(test_rcd_demosaic PRIVATE
    PkgConfig::LIBRAW
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_rcd_demosaic PRIVATE OpenMP::OpenMP_CXX)
endif()

if(TEST_RAW_FILE)
    target_compile_definitions(test_rcd_demosaic PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME rcd_demosaic COMMAND test_rcd_demosaic)

add_executable(test_ca_correct
    test/test_ca_correct.cpp
    src/ca_correct.cpp
    third_party/rawtherapee/rtengine/ca_reference.cc
    src/raw_import.cpp
    src/pipeline.cpp
)

target_include_directories(test_ca_correct PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/third_party/rawtherapee/rtengine
)

target_link_libraries(test_ca_correct PRIVATE PkgConfig::LIBRAW)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_ca_correct PRIVATE OpenMP::OpenMP_CXX)
endif()

# The reference must take RawTherapee's scalar path, which is what the
# port reproduces bit for bit.  Compilers for other processors (Apple's ARM)
# reject the x86 options, and have no SSE path to turn off.
set(CA_REFERENCE_OPTIONS -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
    list(APPEND CA_REFERENCE_OPTIONS -mno-sse3 -mno-ssse3 -mno-sse4.1
         -mno-sse4.2 -mno-avx -mno-avx2 -mno-fma)
endif()
set_source_files_properties(third_party/rawtherapee/rtengine/ca_reference.cc
    PROPERTIES COMPILE_OPTIONS "${CA_REFERENCE_OPTIONS}")
set_source_files_properties(src/ca_correct.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

if(TEST_RAW_FILE)
    target_compile_definitions(test_ca_correct PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME ca_correct COMMAND test_ca_correct)

add_executable(test_mask
    test/test_mask.cpp
    src/mask.cpp
    src/geometry.cpp
    src/gaussian_blur.cpp
    src/guided_filter.cpp
)

target_include_directories(test_mask PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_mask PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME mask COMMAND test_mask)

add_executable(test_mask_composite
    test/test_mask_composite.cpp
    src/mask.cpp
    src/geometry.cpp
    src/mask_composite.cpp
    src/display_processing.cpp
    src/pixel_sharpen.cpp
    src/noise_estimate.cpp
    src/wavelet_utils.cpp
    src/grain.cpp
    src/coating.cpp

    src/gaussian_blur.cpp
    src/guided_filter.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/auto_exposure.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
)

target_include_directories(test_mask_composite PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_mask_composite PRIVATE
    PkgConfig::LIBJPEG
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_mask_composite PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME mask_composite COMMAND test_mask_composite)

add_executable(test_filter_ui
    test/test_filter_ui.cpp
    src/edit_history.cpp
    src/sidecar.cpp
    src/mask.cpp
    src/geometry.cpp
    src/demosaic_common.cpp
    src/colour_filter.cpp
    src/hue_mixer.cpp
    src/ca_correct.cpp
    src/amaze_demosaic.cpp
    src/pipeline.cpp
    src/raw_import.cpp
    src/guided_filter.cpp
    src/gaussian_blur.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/auto_exposure.cpp
    src/display_processing.cpp
    src/pixel_sharpen.cpp
    src/noise_estimate.cpp
    src/grain.cpp
    src/coating.cpp

    src/wavelet_utils.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
)

target_include_directories(test_filter_ui PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_filter_ui PRIVATE
    PkgConfig::LIBJPEG
    PkgConfig::LIBRAW
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_filter_ui PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME filter_ui COMMAND test_filter_ui)

add_executable(test_crop
    test/test_crop.cpp
    src/edit_history.cpp
    src/sidecar.cpp
    src/mask.cpp
    src/geometry.cpp
    src/display_processing.cpp
    src/pixel_sharpen.cpp
    src/noise_estimate.cpp
    src/grain.cpp
    src/coating.cpp

    src/gaussian_blur.cpp
    src/guided_filter.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/auto_exposure.cpp
    src/demosaic_common.cpp
    src/colour_filter.cpp
    src/hue_mixer.cpp
    src/ca_correct.cpp
    src/amaze_demosaic.cpp
    src/pipeline.cpp
    src/raw_import.cpp
    src/wavelet_utils.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
)

target_include_directories(test_crop PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_crop PRIVATE
    PkgConfig::LIBJPEG
    PkgConfig::LIBRAW
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_crop PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME crop COMMAND test_crop)

add_executable(test_sidecar
    test/test_sidecar.cpp
    src/edit_history.cpp
    src/sidecar.cpp
    src/mask.cpp
    src/geometry.cpp
    src/display_processing.cpp
    src/pixel_sharpen.cpp
    src/noise_estimate.cpp
    src/grain.cpp
    src/coating.cpp

    src/gaussian_blur.cpp
    src/guided_filter.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/auto_exposure.cpp
    src/demosaic_common.cpp
    src/colour_filter.cpp
    src/hue_mixer.cpp
    src/ca_correct.cpp
    src/amaze_demosaic.cpp
    src/pipeline.cpp
    src/raw_import.cpp
    src/wavelet_utils.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
)

target_include_directories(test_sidecar PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_sidecar PRIVATE
    PkgConfig::LIBJPEG
    PkgConfig::LIBRAW
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_sidecar PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME sidecar COMMAND test_sidecar)

# Golden-output tests: run the real binary on fixed inputs and compare output
# hashes with test/golden/exports.json. Re-record with --update (see script).
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    add_test(NAME golden_exports
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/golden/golden_exports.py
                --binary $<TARGET_FILE:raw-mono>
                --raw ${CMAKE_SOURCE_DIR}/test/samples/olympus_em10.ORF)
    set_tests_properties(golden_exports PROPERTIES LABELS "slow" TIMEOUT 1800)

    add_test(NAME info_cli
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/test_info_cli.py
                --binary $<TARGET_FILE:raw-mono>
                --raw ${CMAKE_SOURCE_DIR}/test/samples/olympus_em10.ORF)
endif()

if(SDL3_FOUND)
    add_executable(test_gpu_alpha_upload
        test/test_gpu_alpha_upload.cpp
    )
    target_include_directories(test_gpu_alpha_upload PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
    )
    target_link_libraries(test_gpu_alpha_upload PRIVATE PkgConfig::SDL3)
    add_test(NAME gpu_alpha_upload COMMAND test_gpu_alpha_upload)
    set_tests_properties(gpu_alpha_upload PROPERTIES LABELS "gpu")

    add_executable(test_display_pipeline
        test/test_display_pipeline.cpp
        src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
        src/gaussian_blur.cpp
        src/auto_exposure.cpp
        src/display_processing.cpp
        src/pixel_sharpen.cpp
        src/noise_estimate.cpp
        src/wavelet_utils.cpp
        src/grain.cpp
    src/coating.cpp
    
        src/mask.cpp
    src/geometry.cpp
        src/mask_composite.cpp
        src/guided_filter.cpp
        src/pyramid.cpp
        src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
    )
    target_include_directories(test_display_pipeline PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
    )
    target_compile_definitions(test_display_pipeline PRIVATE HAS_PREVIEW=1)
    target_link_libraries(test_display_pipeline PRIVATE
        PkgConfig::SDL3
        PkgConfig::LIBJPEG
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(test_display_pipeline PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME display_pipeline COMMAND test_display_pipeline)
    set_tests_properties(display_pipeline PROPERTIES LABELS "gpu")

    # The window's own code: the app without main(), driven by the test
    get_target_property(PREVIEW_TEST_SOURCES raw-mono SOURCES)
    list(REMOVE_ITEM PREVIEW_TEST_SOURCES src/main.cpp src/preview.cpp)
    add_executable(test_preview test/test_preview.cpp ${PREVIEW_TEST_SOURCES})
    target_include_directories(test_preview PRIVATE
        $<TARGET_PROPERTY:raw-mono,INCLUDE_DIRECTORIES>)
    target_compile_definitions(test_preview PRIVATE
        $<TARGET_PROPERTY:raw-mono,COMPILE_DEFINITIONS>
        TEST_RAW_FILE="${TEST_RAW_FILE}")
    target_link_libraries(test_preview PRIVATE
        $<TARGET_PROPERTY:raw-mono,LINK_LIBRARIES>)
    add_test(NAME preview COMMAND test_preview)
    set_tests_properties(preview PROPERTIES LABELS "gpu;slow"
        ENVIRONMENT "SDL_VIDEODRIVER=offscreen")

    # Like test_preview, but without a photo.
    add_executable(test_local_effects_gpu
        test/test_local_effects_gpu.cpp ${PREVIEW_TEST_SOURCES})
    target_include_directories(test_local_effects_gpu PRIVATE
        $<TARGET_PROPERTY:raw-mono,INCLUDE_DIRECTORIES>)
    target_compile_definitions(test_local_effects_gpu PRIVATE
        $<TARGET_PROPERTY:raw-mono,COMPILE_DEFINITIONS>)
    target_link_libraries(test_local_effects_gpu PRIVATE
        $<TARGET_PROPERTY:raw-mono,LINK_LIBRARIES>)
    add_test(NAME local_effects_gpu COMMAND test_local_effects_gpu)
    set_tests_properties(local_effects_gpu PROPERTIES LABELS "gpu"
        ENVIRONMENT "SDL_VIDEODRIVER=offscreen")

    # The panel alone: no window, no GPU.
    add_executable(test_zones_ui
        test/test_zones_ui.cpp
        src/preview_widgets.cpp
        src/preview_custom_widgets.cpp
        src/edit_history.cpp
        src/tone_curve.cpp
        src/hue_mixer.cpp
        src/gaussian_blur.cpp
        third_party/imgui/imgui.cpp
        third_party/imgui/imgui_draw.cpp
        third_party/imgui/imgui_tables.cpp
        third_party/imgui/imgui_widgets.cpp
    )
    target_include_directories(test_zones_ui PRIVATE
        $<TARGET_PROPERTY:raw-mono,INCLUDE_DIRECTORIES>)
    target_compile_definitions(test_zones_ui PRIVATE
        $<TARGET_PROPERTY:raw-mono,COMPILE_DEFINITIONS>)
    target_link_libraries(test_zones_ui PRIVATE
        $<TARGET_PROPERTY:raw-mono,LINK_LIBRARIES>)
    add_test(NAME zones_ui COMMAND test_zones_ui)

    add_executable(test_tools_ui
        test/test_tools_ui.cpp
        src/preview_widgets.cpp
        src/preview_custom_widgets.cpp
        src/edit_history.cpp
        src/tone_curve.cpp
        src/hue_mixer.cpp
        src/gaussian_blur.cpp
        third_party/imgui/imgui.cpp
        third_party/imgui/imgui_draw.cpp
        third_party/imgui/imgui_tables.cpp
        third_party/imgui/imgui_widgets.cpp
    )
    target_include_directories(test_tools_ui PRIVATE
        $<TARGET_PROPERTY:raw-mono,INCLUDE_DIRECTORIES>)
    target_compile_definitions(test_tools_ui PRIVATE
        $<TARGET_PROPERTY:raw-mono,COMPILE_DEFINITIONS>)
    target_link_libraries(test_tools_ui PRIVATE
        $<TARGET_PROPERTY:raw-mono,LINK_LIBRARIES>)
    add_test(NAME tools_ui COMMAND test_tools_ui)

    add_executable(test_compute_dispatch test/test_compute_dispatch.cpp)
    target_include_directories(test_compute_dispatch PRIVATE
        ${CMAKE_SOURCE_DIR}/src
    )
    add_test(NAME compute_dispatch COMMAND test_compute_dispatch)

    add_executable(test_crop_viewport
        test/test_crop_viewport.cpp
        src/preview_gpu.cpp
        src/display_processing.cpp
        src/pixel_sharpen.cpp
        src/noise_estimate.cpp
        src/wavelet_utils.cpp
        src/grain.cpp
    src/coating.cpp
    
        src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
        src/gaussian_blur.cpp
        src/guided_filter.cpp
        src/auto_exposure.cpp
        src/pyramid.cpp
        src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
    )
    target_include_directories(test_crop_viewport PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
    )
    target_compile_definitions(test_crop_viewport PRIVATE HAS_PREVIEW=1)
    target_link_libraries(test_crop_viewport PRIVATE
        PkgConfig::SDL3
        PkgConfig::LIBJPEG
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(test_crop_viewport PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME crop_viewport COMMAND test_crop_viewport)

    add_executable(test_file_dialogs
        test/test_file_dialogs.cpp
        src/file_dialogs.cpp
    )
    target_include_directories(test_file_dialogs PRIVATE
        ${CMAKE_SOURCE_DIR}/src
    )
    target_link_libraries(test_file_dialogs PRIVATE PkgConfig::SDL3)
    add_test(NAME file_dialogs COMMAND test_file_dialogs)

    add_executable(test_bm3d_gpu
        test/test_bm3d_gpu.cpp
        src/bm3d/bm3d_transform.cpp
        src/bm3d/bm3d_patch.cpp
        src/bm3d/bm3d_group.cpp
        src/bm3d/bm3d_stage1.cpp
        src/bm3d/bm3d_stage2.cpp
        src/bm3d_gpu/bm3d_gpu.cpp
    )
    target_include_directories(test_bm3d_gpu PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
    )
    target_compile_definitions(test_bm3d_gpu PRIVATE HAS_PREVIEW=1)
    target_link_libraries(test_bm3d_gpu PRIVATE PkgConfig::SDL3)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(test_bm3d_gpu PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME bm3d_gpu COMMAND test_bm3d_gpu)
    set_tests_properties(bm3d_gpu PROPERTIES LABELS "slow")
endif()

add_executable(test_tiff_import
    test/test_tiff_import.cpp
    src/tiff_import.cpp
    src/demosaic_common.cpp
    src/colour_filter.cpp
    src/hue_mixer.cpp
    src/gaussian_blur.cpp
    src/ca_correct.cpp
    src/amaze_demosaic.cpp
    src/guided_filter.cpp
    src/wavelet_utils.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/raw_import.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
)

target_include_directories(test_tiff_import PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_tiff_import PRIVATE
    PkgConfig::LIBRAW
    PkgConfig::LIBTIFF
    PkgConfig::EXIV2
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_tiff_import PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME tiff_import COMMAND test_tiff_import)

add_executable(test_export
    test/test_export.cpp
    src/pipeline_runner.cpp
    src/upstream.cpp
    src/shake.cpp
    src/shake_solver.cpp
    src/fft2d.cpp
    src/cli_parser.cpp
    src/tiff_import.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/dng_writer.cpp
    src/metadata.cpp
    src/gaussian_blur.cpp
    src/guided_filter.cpp
    src/dehaze.cpp
    src/bilateral_blur.cpp
    src/capture_sharpen.cpp
    src/pixel_sharpen.cpp
    src/auto_radius.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/auto_exposure.cpp
    src/noise_profile.cpp
    src/wavelet_utils.cpp
    src/native_demosaic.cpp
    src/bilinear_demosaic.cpp
    src/cnn_conv.cpp
    src/direction_cnn.cpp
    src/cfa_denoise_cnn.cpp
    src/jddcnn.cpp
    src/jddcnn_weights.cpp
    src/demosaic_common.cpp
    src/denoise_wavelet_gpu.cpp
    src/colour_filter.cpp
    src/hue_mixer.cpp
    src/ca_correct.cpp
    src/libraw_desat.cpp
    src/amaze_demosaic.cpp
    src/rcd_demosaic.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
    src/edit_history.cpp
    src/sidecar.cpp
    src/mask.cpp
    src/mask_composite.cpp
    src/display_processing.cpp
    src/grain.cpp
    src/coating.cpp

    src/adaptive_denoise_rgb.cpp
    src/noise_estimate.cpp
    src/lens_correction.cpp
    src/geometry.cpp
)

target_include_directories(test_export PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_export PRIVATE
    PkgConfig::LIBRAW
    PkgConfig::LIBTIFF
    PkgConfig::EXIV2
    PkgConfig::LIBJPEG
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_export PRIVATE OpenMP::OpenMP_CXX)
endif()

if(LENSFUN_FOUND)
    target_compile_definitions(test_export PRIVATE HAS_LENSFUN=1)
    target_link_libraries(test_export PRIVATE PkgConfig::LENSFUN)
endif()

if(TEST_RAW_FILE)
    target_compile_definitions(test_export PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME export COMMAND test_export)
set_tests_properties(export PROPERTIES LABELS "slow")

add_executable(test_upstream
    test/test_upstream.cpp
    src/background_job.cpp
    src/pipeline_runner.cpp
    src/upstream.cpp
    src/shake.cpp
    src/shake_solver.cpp
    src/fft2d.cpp
    src/cli_parser.cpp
    src/tiff_import.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/dng_writer.cpp
    src/metadata.cpp
    src/gaussian_blur.cpp
    src/guided_filter.cpp
    src/dehaze.cpp
    src/bilateral_blur.cpp
    src/capture_sharpen.cpp
    src/pixel_sharpen.cpp
    src/auto_radius.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/auto_exposure.cpp
    src/noise_profile.cpp
    src/wavelet_utils.cpp
    src/native_demosaic.cpp
    src/bilinear_demosaic.cpp
    src/cnn_conv.cpp
    src/direction_cnn.cpp
    src/cfa_denoise_cnn.cpp
    src/jddcnn.cpp
    src/jddcnn_weights.cpp
    src/demosaic_common.cpp
    src/denoise_wavelet_gpu.cpp
    src/colour_filter.cpp
    src/hue_mixer.cpp
    src/ca_correct.cpp
    src/libraw_desat.cpp
    src/amaze_demosaic.cpp
    src/rcd_demosaic.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
    src/edit_history.cpp
    src/sidecar.cpp
    src/mask.cpp
    src/mask_composite.cpp
    src/display_processing.cpp
    src/grain.cpp
    src/coating.cpp

    src/adaptive_denoise_rgb.cpp
    src/noise_estimate.cpp
    src/lens_correction.cpp
    src/geometry.cpp
)

target_include_directories(test_upstream PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_upstream PRIVATE
    PkgConfig::LIBRAW
    PkgConfig::LIBTIFF
    PkgConfig::EXIV2
    PkgConfig::LIBJPEG
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_upstream PRIVATE OpenMP::OpenMP_CXX)
endif()

if(LENSFUN_FOUND)
    target_compile_definitions(test_upstream PRIVATE HAS_LENSFUN=1)
    target_link_libraries(test_upstream PRIVATE PkgConfig::LENSFUN)
endif()

if(TEST_RAW_FILE)
    target_compile_definitions(test_upstream PRIVATE
        TEST_RAW_FILE="${TEST_RAW_FILE}"
    )
endif()

add_test(NAME upstream COMMAND test_upstream)
add_test(NAME upstream_adaptive COMMAND test_upstream --adaptive)
set_tests_properties(upstream_adaptive PROPERTIES LABELS "slow")
add_test(NAME upstream_cancel COMMAND test_upstream --cancel)
set_tests_properties(upstream_cancel PROPERTIES LABELS "slow")

# The same test built with the GPU twins, comparing them with the CPU path.
if(SDL3_FOUND)
    get_target_property(UPSTREAM_TEST_SOURCES test_upstream SOURCES)
    add_executable(test_upstream_gpu ${UPSTREAM_TEST_SOURCES})
    target_include_directories(test_upstream_gpu PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
    )
    target_compile_definitions(test_upstream_gpu PRIVATE HAS_PREVIEW=1)
    target_link_libraries(test_upstream_gpu PRIVATE
        PkgConfig::LIBRAW
        PkgConfig::LIBTIFF
        PkgConfig::EXIV2
        PkgConfig::LIBJPEG
        PkgConfig::SDL3
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(test_upstream_gpu PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(LENSFUN_FOUND)
        target_compile_definitions(test_upstream_gpu PRIVATE HAS_LENSFUN=1)
        target_link_libraries(test_upstream_gpu PRIVATE PkgConfig::LENSFUN)
    endif()
    add_test(NAME upstream_gpu COMMAND test_upstream_gpu --gpu)
    set_tests_properties(upstream_gpu PROPERTIES LABELS "gpu")
endif()

add_executable(test_grain
    test/test_grain.cpp
    src/grain.cpp
    src/coating.cpp
    src/gaussian_blur.cpp
)

target_include_directories(test_grain PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_grain PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME grain COMMAND test_grain)

add_executable(test_coating
    test/test_coating.cpp
    src/coating.cpp
    src/gaussian_blur.cpp
)

target_include_directories(test_coating PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_coating PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME coating COMMAND test_coating)

add_executable(test_geometry
    test/test_geometry.cpp
    src/geometry.cpp
    src/display_processing.cpp
    src/pixel_sharpen.cpp
    src/noise_estimate.cpp
    src/wavelet_utils.cpp
    src/grain.cpp
    src/coating.cpp

    src/gaussian_blur.cpp
    src/guided_filter.cpp
    src/tone_curve.cpp
    src/display_effects.cpp
    src/jpeg_writer.cpp
    src/auto_exposure.cpp
    src/pyramid.cpp
    src/local_laplacian.cpp
    src/fast_local_laplacian.cpp
    src/fourier_local_laplacian.cpp
)

target_include_directories(test_geometry PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(test_geometry PRIVATE
    PkgConfig::LIBJPEG
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_geometry PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME geometry COMMAND test_geometry)

add_executable(test_lens_correction
    test/test_lens_correction.cpp
    src/lens_correction.cpp
)
target_include_directories(test_lens_correction PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_lens_correction PRIVATE OpenMP::OpenMP_CXX)
endif()
if(LENSFUN_FOUND)
    target_compile_definitions(test_lens_correction PRIVATE HAS_LENSFUN=1)
    target_link_libraries(test_lens_correction PRIVATE PkgConfig::LENSFUN)
endif()
add_test(NAME lens_correction COMMAND test_lens_correction)

# --- Measurement tool: ground-truth demosaic evaluation ---
# Used by scripts/demosaic_ground_truth.py.  Not installed.
add_executable(demosaic_eval
    tools/demosaic_eval.cpp
    src/native_demosaic.cpp
    src/cnn_conv.cpp
    src/direction_cnn.cpp
    src/cfa_denoise_cnn.cpp
    src/bilinear_demosaic.cpp
    src/jddcnn.cpp
    src/jddcnn_weights.cpp
    src/amaze_demosaic.cpp
    src/rcd_demosaic.cpp
    src/demosaic_common.cpp
    src/colour_filter.cpp
    src/hue_mixer.cpp
    src/gaussian_blur.cpp
    src/ca_correct.cpp
    src/guided_filter.cpp
    src/libraw_desat.cpp
    src/wavelet_utils.cpp
    src/raw_import.cpp
    src/pipeline.cpp
    src/bayer_to_mono.cpp
    src/noise_profile.cpp
    src/denoise.cpp
    src/denoise_wavelet.cpp
    src/denoise_nlm.cpp
    src/bm3d/bm3d_transform.cpp
    src/bm3d/bm3d_patch.cpp
    src/bm3d/bm3d_group.cpp
    src/bm3d/bm3d_stage1.cpp
    src/bm3d/bm3d_stage2.cpp
    src/bm3d_gpu/bm3d_gpu.cpp
)

target_include_directories(demosaic_eval PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(demosaic_eval PRIVATE
    PkgConfig::LIBRAW
    PkgConfig::LIBTIFF
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(demosaic_eval PRIVATE OpenMP::OpenMP_CXX)
endif()

# --- Installation ---
install(TARGETS raw-mono DESTINATION bin)
install(FILES packaging/linux/chiaroscuro.desktop DESTINATION share/applications)
install(FILES branding/icon_16x16.png DESTINATION share/icons/hicolor/16x16/apps RENAME chiaroscuro.png)
install(FILES branding/icon_32x32.png DESTINATION share/icons/hicolor/32x32/apps RENAME chiaroscuro.png)
install(FILES branding/icon_48x48.png DESTINATION share/icons/hicolor/48x48/apps RENAME chiaroscuro.png)
install(FILES branding/icon_64x64.png DESTINATION share/icons/hicolor/64x64/apps RENAME chiaroscuro.png)
install(FILES branding/icon_128x128.png DESTINATION share/icons/hicolor/128x128/apps RENAME chiaroscuro.png)
install(FILES branding/icon_256x256.png DESTINATION share/icons/hicolor/256x256/apps RENAME chiaroscuro.png)
install(FILES branding/icon_512x512.png DESTINATION share/icons/hicolor/512x512/apps RENAME chiaroscuro.png)
install(FILES third_party/imgui/misc/fonts/Roboto-Medium.ttf DESTINATION share/chiaroscuro/fonts)
install(FILES third_party/fonts/fa-solid-900.ttf DESTINATION share/chiaroscuro/fonts)
install(FILES third_party/darktable/noiseprofiles.json DESTINATION ${NOISEPROFILES_INSTALL_DIR})


add_executable(test_pixel_sharpen
    test/test_pixel_sharpen.cpp
    src/pixel_sharpen.cpp
    src/noise_estimate.cpp
    src/wavelet_utils.cpp
    src/pipeline.cpp
    src/raw_import.cpp
    src/bayer_to_mono.cpp
)
target_include_directories(test_pixel_sharpen PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(test_pixel_sharpen PRIVATE PkgConfig::LIBRAW)
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_pixel_sharpen PRIVATE OpenMP::OpenMP_CXX)
endif()
add_test(NAME pixel_sharpen COMMAND test_pixel_sharpen)

# Tests check with assert(). Release builds (CI) define NDEBUG, which would
# turn every check into a no-op, so keep asserts on in all test targets.
get_property(_all_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(_t IN LISTS _all_targets)
    if(_t MATCHES "^test_")
        target_compile_options(${_t} PRIVATE -UNDEBUG)
    endif()
endforeach()
