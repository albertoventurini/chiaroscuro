#include <cstdio>
#include <cstdlib>
#include <ctime>

#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/filters.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/dng_writer.h"
#include "raw_mono/metadata.h"

static const char* orientation_str(int exif_orient)
{
    switch (exif_orient) {
    case 1: return "Normal";
    case 2: return "Mirrored";
    case 3: return "180°";
    case 4: return "Mirrored 180°";
    case 5: return "Mirrored 90° CW";
    case 6: return "90° CW";
    case 7: return "Mirrored 90° CCW";
    case 8: return "90° CCW";
    default: return "Unknown";
    }
}

int main(int argc, char* argv[])
{
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <raw-file>\n", argv[0]);
        return 1;
    }

    const char* input_path = argv[1];

    raw_mono::RawImage img;
    try {
        img = raw_mono::load_raw(input_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    // --- Camera ---
    std::printf("Camera:       %s %s\n", img.make.c_str(), img.model.c_str());
    std::printf("Image size:   %d x %d\n", img.width, img.height);
    std::printf("Orientation:  %s (%d)\n", orientation_str(img.orientation),
                img.orientation);

    // --- Sensor levels ---
    std::printf("\nBlack levels: R=%.0f  G=%.0f  B=%.0f  G2=%.0f\n",
                img.black_level[0], img.black_level[1],
                img.black_level[2], img.black_level[3]);
    std::printf("White level:  %.0f\n", img.white_level);
    std::printf("Linearisation table: %s\n",
                img.linearisation_table.empty() ? "none (linear sensor)"
                                                : "present");

    // --- White balance ---
    std::printf("\nWB (camera):  R=%.4f  G=%.4f  B=%.4f  G2=%.4f\n",
                img.cam_mul[0], img.cam_mul[1],
                img.cam_mul[2], img.cam_mul[3]);
    std::printf("WB (daylight):R=%.4f  G=%.4f  B=%.4f  G2=%.4f\n",
                img.pre_mul[0], img.pre_mul[1],
                img.pre_mul[2], img.pre_mul[3]);

    // --- CFA pattern (show 2x2 top-left of active area) ---
    const char* ch_name[] = {"R", "G", "B", "G2"};
    std::printf("\nCFA pattern:  [%s %s / %s %s]\n",
                ch_name[img.cfa_color(0, 0)], ch_name[img.cfa_color(0, 1)],
                ch_name[img.cfa_color(1, 0)], ch_name[img.cfa_color(1, 1)]);
    std::printf("Filter bits:  0x%08X\n", img.filters);

    // --- EXIF ---
    std::printf("\nISO:          %.0f\n", img.iso);
    if (img.shutter >= 1.0f)
        std::printf("Shutter:      %.1f s\n", img.shutter);
    else if (img.shutter > 0.0f)
        std::printf("Shutter:      1/%.0f s\n", 1.0f / img.shutter);
    std::printf("Aperture:     f/%.1f\n", img.aperture);
    std::printf("Focal length: %.0f mm\n", img.focal_length);

    if (img.timestamp != 0) {
        char timebuf[64];
        std::strftime(timebuf, sizeof(timebuf), "%Y-%m-%d %H:%M:%S",
                      std::localtime(&img.timestamp));
        std::printf("Date/time:    %s\n", timebuf);
    }

    // --- Pixel data summary (raw) ---
    uint16_t pmin = img.data[0], pmax = img.data[0];
    for (uint16_t v : img.data) {
        if (v < pmin) pmin = v;
        if (v > pmax) pmax = v;
    }
    std::printf("\nPixel count:  %zu\n", img.data.size());
    std::printf("Pixel range:  %u .. %u  (raw)\n",
                static_cast<unsigned>(pmin), static_cast<unsigned>(pmax));

    // --- Pipeline ---
    raw_mono::linearise(img);                                      // Stage 4
    auto buf = raw_mono::subtract_black(img);                      // Stage 3

    float fmin = buf.data[0], fmax = buf.data[0];
    for (float v : buf.data) {
        if (v < fmin) fmin = v;
        if (v > fmax) fmax = v;
    }
    std::printf("\nAfter black subtraction:\n");
    std::printf("  Pixel range: %.1f .. %.1f\n", fmin, fmax);
    std::printf("  White level: %.1f\n", buf.white_level);

    raw_mono::normalise_channels(buf, img.cam_mul);                // Stage 5
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights); // Stage 6

    auto mono = raw_mono::bayer_to_mono(buf, 0.3f);               // Stage 7

    fmin = mono.data[0]; fmax = mono.data[0];
    for (float v : mono.data) {
        if (v < fmin) fmin = v;
        if (v > fmax) fmax = v;
    }
    std::printf("\nAfter mono conversion (anti-grid=0.3):\n");
    std::printf("  Image size:  %d x %d\n", mono.width, mono.height);
    std::printf("  Pixel range: %.1f .. %.1f\n", fmin, fmax);
    std::printf("  White level: %.1f\n", mono.white_level);

    // --- DNG output ---
    // Build output path: replace extension with _mono.dng
    std::string out_path(input_path);
    auto dot = out_path.rfind('.');
    if (dot != std::string::npos)
        out_path = out_path.substr(0, dot);
    out_path += "_mono.dng";

    try {
        raw_mono::write_dng(out_path.c_str(), mono, img);
        raw_mono::copy_exif(input_path, out_path.c_str());
        std::printf("\nDNG written: %s\n", out_path.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\nError writing DNG: %s\n", e.what());
        return 1;
    }

    return 0;
}
