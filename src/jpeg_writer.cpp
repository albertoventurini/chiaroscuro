#include "raw_mono/jpeg_writer.h"
#include "raw_mono/display_effects.h"
#include "mask_composite.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <jpeglib.h>

namespace raw_mono {

namespace {

// libjpeg's own progress: it makes a second pass over the image, inside
// jpeg_finish_compress().  It only reports: an exception must not cross C.
struct JpegProgress {
    jpeg_progress_mgr mgr = {};   // first, so that &mgr is also this object
    Progress progress;

    explicit JpegProgress(const Progress& p) : progress(p)
    {
        mgr.progress_monitor = [](j_common_ptr c) {
            const auto* self = reinterpret_cast<const JpegProgress*>(c->progress);
            const auto& m = self->mgr;
            const float pass = m.pass_limit > 0
                ? static_cast<float>(m.pass_counter) / m.pass_limit : 0.0f;
            self->progress.set((m.completed_passes + pass)
                               / std::max(m.total_passes, 1));
        };
    }
};

} // namespace

void write_jpeg(const char* path, const MonoImage& img, int quality,
                const SplitToneParams* split_tone, const Progress& progress)
{
    bool rgb_mode = split_tone && split_tone->is_active();

    FILE* fp = std::fopen(path, "wb");
    if (!fp)
        throw std::runtime_error(
            std::string("cannot open JPEG output file: ") + path);

    struct jpeg_compress_struct cinfo;
    struct jpeg_error_mgr jerr;

    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, fp);

    cinfo.image_width  = img.width;
    cinfo.image_height = img.height;

    if (rgb_mode) {
        cinfo.input_components = 3;
        cinfo.in_color_space = JCS_RGB;
    } else {
        cinfo.input_components = 1;
        cinfo.in_color_space = JCS_GRAYSCALE;
    }

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);
    cinfo.optimize_coding = TRUE;

    JpegProgress monitor(progress);
    cinfo.progress = &monitor.mgr;
    jpeg_start_compress(&cinfo, TRUE);

    if (rgb_mode) {
        std::vector<uint8_t> row(img.width * 3);
        for (int y = 0; y < img.height; ++y) {
            const float* src = img.data.data() + y * img.width;
            for (int x = 0; x < img.width; ++x) {
                float v = std::clamp(src[x], 0.0f, 1.0f);
                float r, g, b;
                apply_split_tone_rgb(v, *split_tone, r, g, b);
                row[x * 3 + 0] = static_cast<uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f + 0.5f);
                row[x * 3 + 1] = static_cast<uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f + 0.5f);
                row[x * 3 + 2] = static_cast<uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f + 0.5f);
            }
            JSAMPROW row_ptr = row.data();
            jpeg_write_scanlines(&cinfo, &row_ptr, 1);
        }
    } else {
        std::vector<uint8_t> row(img.width);
        for (int y = 0; y < img.height; ++y) {
            const float* src = img.data.data() + y * img.width;
            for (int x = 0; x < img.width; ++x) {
                float v = std::clamp(src[x], 0.0f, 1.0f) * 255.0f + 0.5f;
                row[x] = static_cast<uint8_t>(v);
            }
            JSAMPROW row_ptr = row.data();
            jpeg_write_scanlines(&cinfo, &row_ptr, 1);
        }
    }

    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    std::fclose(fp);
}

void write_jpeg_rgb(const char* path, const RgbImage& img, int quality,
                    const Progress& progress)
{
    FILE* fp = std::fopen(path, "wb");
    if (!fp)
        throw std::runtime_error(
            std::string("cannot open JPEG output file: ") + path);

    struct jpeg_compress_struct cinfo;
    struct jpeg_error_mgr jerr;

    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, fp);

    cinfo.image_width  = img.width;
    cinfo.image_height = img.height;
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_RGB;

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);
    cinfo.optimize_coding = TRUE;

    JpegProgress monitor(progress);
    cinfo.progress = &monitor.mgr;
    jpeg_start_compress(&cinfo, TRUE);

    std::vector<uint8_t> row(img.width * 3);
    for (int y = 0; y < img.height; ++y) {
        const float* src = img.data.data() + static_cast<size_t>(y) * img.width * 3;
        for (int x = 0; x < img.width; ++x) {
            row[x * 3 + 0] = static_cast<uint8_t>(std::clamp(src[x * 3 + 0], 0.0f, 1.0f) * 255.0f + 0.5f);
            row[x * 3 + 1] = static_cast<uint8_t>(std::clamp(src[x * 3 + 1], 0.0f, 1.0f) * 255.0f + 0.5f);
            row[x * 3 + 2] = static_cast<uint8_t>(std::clamp(src[x * 3 + 2], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
        JSAMPROW row_ptr = row.data();
        jpeg_write_scanlines(&cinfo, &row_ptr, 1);
    }

    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    std::fclose(fp);
}

} // namespace raw_mono
