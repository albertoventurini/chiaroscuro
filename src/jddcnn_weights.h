#pragma once

#include <string>
#include <vector>

namespace raw_mono {

struct JddcnnWeights {
    std::vector<float> data;  // all weights as float32 (converted from fp16)
    int funit = 0;            // 16 (light) or 32 (heavy), 0 if not loaded
};

// Load jddcnn weights from a flat float16 binary file.
// Returns .funit == 0 on failure.
JddcnnWeights load_jddcnn_weights(const std::string& path);

// Resolve weight file path.  Search order:
//  1. explicit_path (if non-null and non-empty)
//  2. ./jddcnn-weights-light.dat
//  3. ~/.config/chiaroscuro/jddcnn-weights-light.dat
// Returns empty string if nothing found.
std::string find_jddcnn_weights(const char* explicit_path);

// Helper to advance through the flat weight buffer.
struct WeightCursor {
    const float* base;
    size_t pos = 0;

    const float* weight(int out_ch, int in_ch) {
        const float* p = base + pos;
        pos += static_cast<size_t>(out_ch) * in_ch * 9;
        return p;
    }
    const float* bias(int out_ch) {
        const float* p = base + pos;
        pos += out_ch;
        return p;
    }
};

} // namespace raw_mono
