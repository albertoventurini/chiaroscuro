// raw-mono: smoke test — verify LibRaw, libtiff, and exiv2 link correctly.

#include <cstdio>
#include <cstdlib>

#include <libraw/libraw.h>
#include <tiffio.h>
#include <exiv2/exiv2.hpp>

int main(int argc, char* argv[])
{
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <raw-file>\n", argv[0]);
        return 1;
    }

    const char* input_path = argv[1];

    // --- libtiff version ---
    std::printf("libtiff:  %s\n", TIFFGetVersion());

    // --- exiv2 version ---
    std::printf("exiv2:    %s\n", Exiv2::version());

    // --- LibRaw: open and read basic metadata ---
    LibRaw raw;
    int ret = raw.open_file(input_path);
    if (ret != LIBRAW_SUCCESS) {
        std::fprintf(stderr, "LibRaw open_file failed: %s\n",
                     libraw_strerror(ret));
        return 1;
    }

    ret = raw.unpack();
    if (ret != LIBRAW_SUCCESS) {
        std::fprintf(stderr, "LibRaw unpack failed: %s\n",
                     libraw_strerror(ret));
        return 1;
    }

    const auto& idata  = raw.imgdata.idata;
    const auto& sizes  = raw.imgdata.sizes;
    const auto& other  = raw.imgdata.other;

    std::printf("\n--- RAW metadata ---\n");
    std::printf("Camera:     %s %s\n", idata.make, idata.model);
    std::printf("Raw size:   %d x %d\n", sizes.raw_width, sizes.raw_height);
    std::printf("Image size: %d x %d\n", sizes.width, sizes.height);
    std::printf("ISO:        %.0f\n", other.iso_speed);
    std::printf("Shutter:    1/%.0f s\n", 1.0 / other.shutter);
    std::printf("Aperture:   f/%.1f\n", other.aperture);
    std::printf("Focal len:  %.0f mm\n", other.focal_len);

    raw.recycle();

    std::printf("\nAll dependencies OK.\n");
    return 0;
}
