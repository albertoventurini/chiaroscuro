#pragma once

#include "display_processing.h"

#include <cstdint>
#include <cstring>
#include <string_view>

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
    void (*apply)(MonoImage& working, const DisplayParams& dp);
};

inline constexpr int NUM_DISPLAY_MODULES = 10;
extern const Module display_chain_modules[NUM_DISPLAY_MODULES];

// ── Pipeline cache ──────────────────────────────────────────────────────

struct CacheSlot {
    MonoImage snapshot;
    uint64_t cumulative_hash = 0;
    bool valid = false;
};

struct PipelineCache {
    CacheSlot slots[NUM_DISPLAY_MODULES];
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
    for (int i = 0; i < NUM_DISPLAY_MODULES; ++i)
        if (display_chain_modules[i].needs_cpu
            && display_chain_modules[i].is_active(dp))
            return true;
    return false;
}

} // namespace raw_mono
