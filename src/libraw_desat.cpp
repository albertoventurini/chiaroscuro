#include "raw_mono/libraw_desat.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <libraw/libraw.h>

namespace raw_mono {

DemosaicRgbImage libraw_demosaic(const char* raw_path, bool preserve_orientation)
{
    LibRaw raw;

    int err = raw.open_file(raw_path);
    if (err != LIBRAW_SUCCESS)
        throw std::runtime_error(std::string("LibRaw demosaic: cannot open '") +
                                 raw_path + "': " + libraw_strerror(err));

    // Configure for demosaic, linear output, camera WB
    auto& p = raw.imgdata.params;
    if (preserve_orientation)
        p.user_flip = 0;              // no EXIF rotation — match raw sensor dims
    p.user_qual      = 10;        // highest quality
    p.output_color   = 1;         // sRGB colour space
    p.use_camera_wb  = 1;         // camera white balance
    p.no_auto_bright = 1;         // no auto-brightness
    p.gamm[0]        = 1.0;       // linear gamma (power)
    p.gamm[1]        = 1.0;       // linear gamma (toe slope)
    p.output_bps     = 16;        // 16-bit for precision
    p.no_auto_scale  = 0;         // auto-scale to full 16-bit range
    p.fbdd_noiserd   = 0;         // no noise reduction

    err = raw.unpack();
    if (err != LIBRAW_SUCCESS)
        throw std::runtime_error(std::string("LibRaw demosaic: unpack failed: ") +
                                 libraw_strerror(err));

    err = raw.dcraw_process();
    if (err != LIBRAW_SUCCESS)
        throw std::runtime_error(std::string("LibRaw demosaic: dcraw_process failed: ") +
                                 libraw_strerror(err));

    // Get the processed RGB image
    libraw_processed_image_t* img = raw.dcraw_make_mem_image(&err);
    if (!img || err != LIBRAW_SUCCESS)
        throw std::runtime_error(std::string("LibRaw demosaic: make_mem_image failed: ") +
                                 libraw_strerror(err));

    if (img->type != LIBRAW_IMAGE_BITMAP || img->colors != 3 || img->bits != 16) {
        LibRaw::dcraw_clear_mem(img);
        throw std::runtime_error("LibRaw demosaic: unexpected image format from LibRaw");
    }

    DemosaicRgbImage result;
    result.width  = img->width;
    result.height = img->height;
    const size_t n = static_cast<size_t>(result.width) * result.height * 3;
    result.data.resize(n);
    std::memcpy(result.data.data(), img->data, n * sizeof(uint16_t));

    LibRaw::dcraw_clear_mem(img);
    raw.recycle();

    return result;
}

MonoImage libraw_desaturate(const char* raw_path, bool preserve_orientation)
{
    auto rgb = libraw_demosaic(raw_path, preserve_orientation);
    return desaturate_rgb(rgb);
}

} // namespace raw_mono
