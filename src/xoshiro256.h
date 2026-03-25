#pragma once

#include <cstdint>
#include <cmath>

namespace raw_mono {

// xoshiro256** — fast, high-quality PRNG for bulk noise generation.
// Seeded from a single uint64_t via SplitMix64.
struct Xoshiro256 {
    uint64_t s[4];

    explicit Xoshiro256(uint64_t seed)
    {
        // SplitMix64 to fill state from a single seed
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }

    uint64_t next()
    {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    // Uniform float in [0, 1)
    float next_float()
    {
        return static_cast<float>(next() >> 40) * 0x1.0p-24f;
    }

    // Gaussian(0, 1) via Box-Muller transform.
    // Generates two values, caches one.
    float next_gaussian()
    {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }

        float u, v, s_val;
        do {
            u = 2.0f * next_float() - 1.0f;
            v = 2.0f * next_float() - 1.0f;
            s_val = u * u + v * v;
        } while (s_val >= 1.0f || s_val == 0.0f);

        float factor = std::sqrt(-2.0f * std::log(s_val) / s_val);
        spare_ = v * factor;
        has_spare_ = true;
        return u * factor;
    }

private:
    bool  has_spare_ = false;
    float spare_     = 0.0f;

    static uint64_t rotl(uint64_t x, int k)
    {
        return (x << k) | (x >> (64 - k));
    }
};

} // namespace raw_mono
