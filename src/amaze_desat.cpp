#include "raw_mono/amaze_desat.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#include <libraw/libraw.h>

namespace raw_mono {

MonoImage amaze_desaturate(const char* raw_path, bool preserve_orientation)
{
    LibRaw raw;

    int err = raw.open_file(raw_path);
    if (err != LIBRAW_SUCCESS)
        throw std::runtime_error(std::string("AMaZE: cannot open '") +
                                 raw_path + "': " + libraw_strerror(err));

    // Configure for AMaZE demosaic, linear output, camera WB
    auto& p = raw.imgdata.params;
    if (preserve_orientation)
        p.user_flip = 0;              // no EXIF rotation — match raw sensor dims
    p.user_qual      = 10;        // AMaZE
    p.output_color   = 1;         // sRGB colour space
    p.use_camera_wb  = 1;         // camera white balance
    p.no_auto_bright = 1;         // no auto-brightness
    p.gamm[0]        = 1.0;       // linear gamma (power)
    p.gamm[1]        = 1.0;       // linear gamma (toe slope)
    p.output_bps     = 16;        // 16-bit for precision
    p.no_auto_scale  = 0;         // auto-scale to full 16-bit range (matches conventional tools)
    p.fbdd_noiserd   = 0;         // no noise reduction (fair comparison)

    err = raw.unpack();
    if (err != LIBRAW_SUCCESS)
        throw std::runtime_error(std::string("AMaZE: unpack failed: ") +
                                 libraw_strerror(err));

    err = raw.dcraw_process();
    if (err != LIBRAW_SUCCESS)
        throw std::runtime_error(std::string("AMaZE: dcraw_process failed: ") +
                                 libraw_strerror(err));

    // Get the processed RGB image
    libraw_processed_image_t* img = raw.dcraw_make_mem_image(&err);
    if (!img || err != LIBRAW_SUCCESS)
        throw std::runtime_error(std::string("AMaZE: make_mem_image failed: ") +
                                 libraw_strerror(err));

    if (img->type != LIBRAW_IMAGE_BITMAP || img->colors != 3 || img->bits != 16) {
        LibRaw::dcraw_clear_mem(img);
        throw std::runtime_error("AMaZE: unexpected image format from LibRaw");
    }

    // Desaturate: Rec.709 luminance weights
    const int w = img->width;
    const int h = img->height;
    const auto* pixels = reinterpret_cast<const uint16_t*>(img->data);

    MonoImage mono;
    mono.width  = w;
    mono.height = h;
    mono.white_level = 65535.0f;
    mono.data.resize(static_cast<size_t>(w) * h);

    for (int i = 0, n = w * h; i < n; ++i) {
        float r = static_cast<float>(pixels[i * 3 + 0]);
        float g = static_cast<float>(pixels[i * 3 + 1]);
        float b = static_cast<float>(pixels[i * 3 + 2]);
        mono.data[i] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    }

    LibRaw::dcraw_clear_mem(img);
    raw.recycle();

    return mono;
}

} // namespace raw_mono
