#include "jddcnn_weights.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace raw_mono {

namespace {

// Convert IEEE 754 float16 to float32.
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x03FFu;

    if (exp == 0) {
        if (mant == 0) {
            // +/- zero
            uint32_t bits = sign;
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        }
        // Denormalized: convert to normalized float32.
        exp = 1;
        while (!(mant & 0x0400u)) {
            mant <<= 1;
            exp--;
        }
        mant &= 0x03FFu;
        exp += 127 - 15;
    } else if (exp == 31) {
        // Inf / NaN
        exp = 255;
    } else {
        exp += 127 - 15;
    }

    uint32_t bits = sign | (exp << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Compute total number of float16 values for a given funit.
// Network: 21 conv layers, each with [out][in][3][3] weight + [out] bias.
size_t expected_count(int funit) {
    int f = funit;
    // Layer definitions: (in_ch, out_ch) in network order.
    struct Layer { int in, out; };
    Layer layers[] = {
        {4,     f},       // con0a
        {f,     2*f},     // enc0
        {2*f,   2*f},     // con1a
        {2*f,   4*f},     // enc1
        {4*f,   4*f},     // con2a
        {4*f,   8*f},     // enc2
        {8*f,   8*f},     // con3a
        {8*f,   16*f},    // enc3
        {16*f,  16*f},    // con4a (bottleneck)
        {16*f,  8*f},     // con0
        {16*f,  8*f},     // dec0
        {8*f,   8*f},     // con0b
        {8*f,   4*f},     // con1
        {8*f,   4*f},     // dec1
        {4*f,   4*f},     // con1b
        {4*f,   2*f},     // con2
        {4*f,   2*f},     // dec2
        {2*f,   2*f},     // con2b
        {2*f,   f},       // con3
        {f + 4, f},       // dec3
        {f,     12},      // con3b
    };
    size_t total = 0;
    for (auto& l : layers)
        total += static_cast<size_t>(l.out) * l.in * 9 + l.out;
    return total;
}

bool file_readable(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

} // anonymous namespace

JddcnnWeights load_jddcnn_weights(const std::string& path) {
    JddcnnWeights w;

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open())
        return w;

    auto file_size = file.tellg();
    file.seekg(0);

    size_t n_fp16 = static_cast<size_t>(file_size) / sizeof(uint16_t);

    // Determine model variant from file size.
    size_t light_count = expected_count(16);
    size_t heavy_count = expected_count(32);

    int funit = 0;
    if (n_fp16 == light_count)
        funit = 16;
    else if (n_fp16 == heavy_count)
        funit = 32;
    else
        return w;  // unrecognised file size

    std::vector<uint16_t> raw(n_fp16);
    file.read(reinterpret_cast<char*>(raw.data()),
              static_cast<std::streamsize>(n_fp16 * sizeof(uint16_t)));
    if (!file)
        return w;

    w.data.resize(n_fp16);
    for (size_t i = 0; i < n_fp16; ++i)
        w.data[i] = fp16_to_fp32(raw[i]);

    w.funit = funit;
    return w;
}

std::string find_jddcnn_weights(const char* explicit_path) {
    if (explicit_path && explicit_path[0] != '\0') {
        if (file_readable(explicit_path))
            return explicit_path;
        return {};
    }

    // Try CWD.
    if (file_readable("jddcnn-weights-light.dat"))
        return "jddcnn-weights-light.dat";

    // Try ~/.config/chiaroscuro/
    const char* home = std::getenv("HOME");
    if (home) {
        std::string p = std::string(home) + "/.config/chiaroscuro/jddcnn-weights-light.dat";
        if (file_readable(p))
            return p;
    }

    return {};
}

} // namespace raw_mono
