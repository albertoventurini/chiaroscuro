#include "raw_mono/noise_profile.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "nlohmann/json.hpp"

namespace raw_mono {

// ── Helpers ──────────────────────────────────────────────────────────────

static std::string to_lower(const std::string& s)
{
    std::string out = s;
    for (char& c : out)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

// Case-insensitive prefix match (either direction).
// "Olympus" matches "OLYMPUS CORPORATION" and vice versa.
static bool maker_matches(const std::string& db_maker,
                          const std::string& query_maker)
{
    std::string db = to_lower(db_maker);
    std::string q  = to_lower(query_maker);

    if (db.size() <= q.size())
        return q.compare(0, db.size(), db) == 0;
    else
        return db.compare(0, q.size(), q) == 0;
}

// Case-insensitive exact match.
static bool model_matches(const std::string& db_model,
                          const std::string& query_model)
{
    return to_lower(db_model) == to_lower(query_model);
}

// ── Path discovery ───────────────────────────────────────────────────────

static std::string find_noiseprofiles_path()
{
    // 1. Environment variable
    const char* env = std::getenv("DARKTABLE_NOISEPROFILES");
    if (env && env[0] != '\0') {
        std::ifstream f(env);
        if (f.good()) return env;
    }

    // 2-3. System paths
    static const char* sys_paths[] = {
        "/usr/share/darktable/noiseprofiles.json",
        "/usr/local/share/darktable/noiseprofiles.json",
    };
    for (const char* p : sys_paths) {
        std::ifstream f(p);
        if (f.good()) return p;
    }

    // 4. User config
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        std::string p = std::string(home) + "/.config/darktable/noiseprofiles.json";
        std::ifstream f(p);
        if (f.good()) return p;
    }

    return {};
}

// ── Profile entry from JSON ──────────────────────────────────────────────

struct IsoProfile {
    float iso;
    NoiseCoeffs coeffs;
};

// ── Main implementation ──────────────────────────────────────────────────

NoiseProfileResult match_noise_profile(
    const std::string& maker, const std::string& model,
    float target_iso, const char* json_path)
{
    NoiseProfileResult result;

    // Determine path
    std::string path;
    if (json_path) {
        path = json_path;
    } else {
        path = find_noiseprofiles_path();
    }
    if (path.empty())
        return result;

    // Parse JSON
    nlohmann::json root;
    {
        std::ifstream f(path);
        if (!f.good())
            return result;
        try {
            f >> root;
        } catch (...) {
            return result;
        }
    }

    if (!root.contains("noiseprofiles") || !root["noiseprofiles"].is_array())
        return result;

    // Search for matching maker + model
    std::vector<IsoProfile> profiles;
    std::string matched_maker, matched_model;

    for (const auto& maker_entry : root["noiseprofiles"]) {
        if (!maker_entry.contains("maker") || !maker_entry["maker"].is_string())
            continue;

        std::string db_maker = maker_entry["maker"].get<std::string>();
        if (!maker_matches(db_maker, maker))
            continue;

        if (!maker_entry.contains("models") || !maker_entry["models"].is_array())
            continue;

        for (const auto& model_entry : maker_entry["models"]) {
            if (!model_entry.contains("model") || !model_entry["model"].is_string())
                continue;

            std::string db_model = model_entry["model"].get<std::string>();
            if (!model_matches(db_model, model))
                continue;

            // Found the camera — extract all ISO profiles
            matched_maker = db_maker;
            matched_model = db_model;

            if (!model_entry.contains("profiles") || !model_entry["profiles"].is_array())
                break;

            for (const auto& prof : model_entry["profiles"]) {
                // darktable marks some profiles with "skip": true
                if (prof.contains("skip") && prof["skip"].is_boolean()
                    && prof["skip"].get<bool>())
                    continue;
                if (!prof.contains("iso") || !prof.contains("a") || !prof.contains("b"))
                    continue;
                if (!prof["a"].is_array() || prof["a"].size() < 3)
                    continue;
                if (!prof["b"].is_array() || prof["b"].size() < 3)
                    continue;

                IsoProfile ip;
                ip.iso = prof["iso"].get<float>();
                for (int ch = 0; ch < 3; ++ch) {
                    ip.coeffs.a[ch] = prof["a"][ch].get<double>();
                    ip.coeffs.b[ch] = prof["b"][ch].get<double>();
                }
                profiles.push_back(ip);
            }
            break;  // found the model, stop searching
        }

        if (!profiles.empty())
            break;  // found the maker+model, stop searching
    }

    if (profiles.empty())
        return result;

    // Sort by ISO
    std::sort(profiles.begin(), profiles.end(),
              [](const IsoProfile& a, const IsoProfile& b) {
                  return a.iso < b.iso;
              });

    // Interpolate for target ISO
    result.found  = true;
    result.maker  = matched_maker;
    result.model  = matched_model;

    if (target_iso <= profiles.front().iso) {
        // Clamp to lowest
        result.coeffs = profiles.front().coeffs;
        result.iso_lo = profiles.front().iso;
        result.iso_hi = profiles.front().iso;
    } else if (target_iso >= profiles.back().iso) {
        // Clamp to highest
        result.coeffs = profiles.back().coeffs;
        result.iso_lo = profiles.back().iso;
        result.iso_hi = profiles.back().iso;
    } else {
        // Find bracketing pair
        size_t hi_idx = 0;
        for (size_t i = 1; i < profiles.size(); ++i) {
            if (profiles[i].iso >= target_iso) {
                hi_idx = i;
                break;
            }
        }
        size_t lo_idx = hi_idx - 1;

        float iso_lo = profiles[lo_idx].iso;
        float iso_hi = profiles[hi_idx].iso;
        float t = (target_iso - iso_lo) / (iso_hi - iso_lo);

        result.iso_lo = iso_lo;
        result.iso_hi = iso_hi;

        for (int ch = 0; ch < 3; ++ch) {
            result.coeffs.a[ch] = profiles[lo_idx].coeffs.a[ch] * (1.0 - t)
                                + profiles[hi_idx].coeffs.a[ch] * t;
            result.coeffs.b[ch] = profiles[lo_idx].coeffs.b[ch] * (1.0 - t)
                                + profiles[hi_idx].coeffs.b[ch] * t;
        }
    }

    return result;
}

} // namespace raw_mono
