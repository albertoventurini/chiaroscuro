cmake_minimum_required(VERSION 3.16)
project(raw-mono VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- Dependencies via pkg-config ---
find_package(PkgConfig REQUIRED)

pkg_check_modules(LIBRAW REQUIRED IMPORTED_TARGET libraw)
pkg_check_modules(LIBTIFF REQUIRED IMPORTED_TARGET libtiff-4)
pkg_check_modules(EXIV2 REQUIRED IMPORTED_TARGET exiv2)

# --- Executable ---
add_executable(raw-mono src/main.cpp)

target_include_directories(raw-mono PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(raw-mono PRIVATE
    PkgConfig::LIBRAW
    PkgConfig::LIBTIFF
    PkgConfig::EXIV2
)
