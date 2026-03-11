#pragma once

#include "edit_history.h"
#include "cli_options.h"

#include <string>

std::string sidecar_path(const char* input_path);

struct SidecarData {
    bool loaded = false;
    raw_mono::EditHistory history;         // full edit timeline + named snapshots
    std::string preset_name_storage;       // owns string for Options::preset_name
};

// Load sidecar. Pipeline fields applied to opts (respecting cli_set).
// History returned in SidecarData for caller to apply.
SidecarData load_sidecar(const char* input_path, Options& opts);

// Save full state to sidecar. Atomic write (tmp + rename).
// If preset_override is non-null, it replaces opts.preset_name in the output.
void save_sidecar(const char* input_path,
                  const Options& opts,
                  const raw_mono::EditHistory& history,
                  const char* preset_override = nullptr,
                  const char* filter_override = nullptr);
