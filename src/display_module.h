#pragma once

#include "display_processing.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace raw_mono {

// ── Hash helpers ────────────────────────────────────────────────────────

inline uint64_t hash_float(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint64_t>(bits);
}

inline uint64_t hash_combine(uint64_t seed, uint64_t v)
{
    seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 12) + (seed >> 4);
    return seed;
}

// ── Module descriptor ───────────────────────────────────────────────────

struct Module {
    std::string_view name;
    bool needs_cpu;
    bool cache_after;
    bool (*is_active)(const DisplayParams& dp);
    uint64_t (*param_hash)(const DisplayParams& dp);
    // detail: the scene's detail mask, or null (see DisplayParams::detail_noise)
    void (*apply)(MonoImage& working, const DisplayParams& dp,
                  const std::vector<float>* detail);
};

// Deduced from the array definition in display_processing.cpp; do not bake
// a numeric size into headers, lest a stale .o pin a stale value and the
// resulting ODR mismatch corrupt PipelineCache layout.
extern const Module display_chain_modules[];
extern const size_t num_display_modules;

// ── Pipeline cache ──────────────────────────────────────────────────────

struct CacheSlot {
    MonoImage snapshot;
    uint64_t cumulative_hash = 0;
    bool valid = false;
};

struct PipelineCache {
    std::vector<CacheSlot> slots = std::vector<CacheSlot>(num_display_modules);
    int cached_width = 0;
    int cached_height = 0;

    void invalidate()
    {
        for (auto& slot : slots)
            slot.valid = false;
    }
};

// ── Helpers ─────────────────────────────────────────────────────────────

inline bool needs_cpu_fallback(const DisplayParams& dp)
{
    for (size_t i = 0; i < num_display_modules; ++i)
        if (display_chain_modules[i].needs_cpu
            && display_chain_modules[i].is_active(dp))
            return true;
    return false;
}

} // namespace raw_mono
