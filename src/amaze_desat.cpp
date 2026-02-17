#include "raw_mono/amaze_desat.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <libraw/libraw.h>

#include "amaze_demosaic.h"

namespace raw_mono {

AmazeRgbImage amaze_demosaic(const char* raw_path, bool preserve_orientation)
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
    p.no_auto_scale  = 0;         // auto-scale to full 16-bit range
    p.fbdd_noiserd   = 0;         // no noise reduction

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

    AmazeRgbImage result;
    result.width  = img->width;
    result.height = img->height;
    const size_t n = static_cast<size_t>(result.width) * result.height * 3;
    result.data.resize(n);
    std::memcpy(result.data.data(), img->data, n * sizeof(uint16_t));

    LibRaw::dcraw_clear_mem(img);
    raw.recycle();

    return result;
}

AmazeRgbImage amaze_demosaic_native(const ProcessingBuffer& buf)
{
    auto result = amaze_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level);

    // Convert float RGB → uint16 RGB (AmazeRgbImage format)
    AmazeRgbImage rgb;
    rgb.width = result.width;
    rgb.height = result.height;
    rgb.data.resize(result.rgb.size());
    const float scale = 65535.0f / buf.white_level;
    for (size_t i = 0; i < result.rgb.size(); ++i)
        rgb.data[i] = static_cast<uint16_t>(
            std::clamp(std::roundf(result.rgb[i] * scale), 0.0f, 65535.0f));
    return rgb;
}

MonoImage amaze_desaturate_rgb(const AmazeRgbImage& rgb,
                                const float* channel_weights)
{
    // Default: Rec.709 luminance weights
    float wr = 0.2126f, wg = 0.7152f, wb = 0.0722f;

    if (channel_weights) {
        float sum = channel_weights[0] + channel_weights[1] + channel_weights[2];
        if (sum > 0.0f) {
            wr = channel_weights[0] / sum;
            wg = channel_weights[1] / sum;
            wb = channel_weights[2] / sum;
        }
    }

    const int w = rgb.width;
    const int h = rgb.height;
    const size_t n = static_cast<size_t>(w) * h;
    const auto* pixels = rgb.data.data();

    MonoImage mono;
    mono.width  = w;
    mono.height = h;
    mono.white_level = 65535.0f;
    mono.data.resize(n);

    for (size_t i = 0; i < n; ++i) {
        float r = static_cast<float>(pixels[i * 3 + 0]);
        float g = static_cast<float>(pixels[i * 3 + 1]);
        float b = static_cast<float>(pixels[i * 3 + 2]);
        mono.data[i] = wr * r + wg * g + wb * b;
    }

    return mono;
}

std::vector<float> compute_colour_gain_map(
    const AmazeRgbImage& rgb,
    const float filter_weights[3],
    float epsilon)
{
    const size_t n = static_cast<size_t>(rgb.width) * rgb.height;

    // If all three weights are equal, the filter is neutral: gain = 1.0 everywhere.
    // Return early to guarantee exact byte-identity with the no-gain-map path.
    if (filter_weights[0] == filter_weights[1] &&
        filter_weights[1] == filter_weights[2]) {
        return std::vector<float>(n, 1.0f);
    }

    // Normalise weights so sum = 1
    float sum = filter_weights[0] + filter_weights[1] + filter_weights[2];
    float wr = filter_weights[0] / sum;
    float wg = filter_weights[1] / sum;
    float wb = filter_weights[2] / sum;

    std::vector<float> gain(n);
    const auto* pixels = rgb.data.data();

    for (size_t i = 0; i < n; ++i) {
        float r = static_cast<float>(pixels[i * 3 + 0]);
        float g = static_cast<float>(pixels[i * 3 + 1]);
        float b = static_cast<float>(pixels[i * 3 + 2]);

        float l_filtered = wr * r + wg * g + wb * b;
        float l_neutral  = (r + g + b) / 3.0f;
        gain[i] = l_filtered / (l_neutral + epsilon);
    }

    return gain;
}

MonoImage amaze_desaturate(const char* raw_path, bool preserve_orientation)
{
    auto rgb = amaze_demosaic(raw_path, preserve_orientation);
    return amaze_desaturate_rgb(rgb);
}

} // namespace raw_mono
