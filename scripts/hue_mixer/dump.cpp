// huedump: writes the RGB the hue mixer reads, for compare.py.
//
//   cmake -S scripts/hue_mixer -B build-huexp && cmake --build build-huexp -j4
//   build-huexp/huedump <outdir> <raw>...
//
// Per photo: <name>.u16 (white-balanced RGB, white = 60000) and <name>.txt
// (width, height, RGB → linear sRGB matrix).  About 100 MB per photo.

#include "pipeline_runner.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    for (int k = 2; k < argc; ++k) {
        Options o;
        o.quiet = true;
        o.no_sidecar = true;
        const ProcessedImage pi = load_and_process(argv[k], o);
        std::string name = argv[k];
        name = name.substr(name.rfind('/') + 1);
        name = std::string(argv[1]) + "/" + name.substr(0, name.find('.'));
        const auto& rgb = pi.base_rgb;
        std::vector<uint16_t> q(rgb.data.size());
        for (size_t i = 0; i < q.size(); ++i)
            q[i] = static_cast<uint16_t>(std::clamp(
                rgb.data[i] / rgb.white_level * 60000.0f + 0.5f, 0.0f, 65535.0f));
        FILE* f = std::fopen((name + ".u16").c_str(), "wb");
        if (!f) { std::perror(name.c_str()); return 1; }
        std::fwrite(q.data(), 2, q.size(), f);
        std::fclose(f);
        f = std::fopen((name + ".txt").c_str(), "w");
        if (!f) { std::perror(name.c_str()); return 1; }
        std::fprintf(f, "%d %d", rgb.width, rgb.height);
        for (int i = 0; i < 9; ++i) std::fprintf(f, " %f", pi.rgb_to_srgb[i / 3][i % 3]);
        std::fclose(f);
    }
    return 0;
}
