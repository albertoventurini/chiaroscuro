#pragma once

#include "mask.h"
#include "display_processing.h"

#include <string>
#include <vector>

namespace raw_mono {

struct DrawState;  // forward

// Snapshot of mask state (excludes UI-only fields: alpha, alpha_dirty,
// show_overlay, selected_shape).
struct MaskSnapshot {
    std::string name;
    bool enabled;
    bool inverted;
    std::vector<Shape> shapes;
    MaskAdjustments adjustments;
    float blur = 0.0f;
    float feathering = 0.0f;
};

// Snapshot of all user-editable state.
struct EditSnapshot {
    UserParams params;
    std::vector<MaskSnapshot> masks;
    std::string preset_name;

    bool operator==(const EditSnapshot& o) const;
    bool operator!=(const EditSnapshot& o) const { return !(*this == o); }
};

// One row in the visual history.
struct HistoryEntry {
    EditSnapshot snapshot;
    std::string control_name;
};

// Named snapshot (user-saved) — captures full history timeline.
struct NamedSnapshot {
    std::vector<HistoryEntry> history_entries;
    int history_current;
    std::string name;
};

struct EditHistory {
    std::vector<HistoryEntry> entries;
    int current = -1;

    std::vector<NamedSnapshot> snapshots;

    static constexpr int MAX_ENTRIES = 200;

    // Push a new edit. If control_name matches entries[current], overwrites it.
    // Otherwise appends a new entry and truncates forward history.
    // Skips if snapshot == current snapshot (no-op).
    void push(EditSnapshot snap, std::string control_name);

    // Same, but always a step of its own, whatever the name: for actions
    // that must be undone one at a time (brush strokes, deletions).
    void push_step(EditSnapshot snap, std::string control_name);

    // Jump to a specific entry (click in panel).
    const EditSnapshot& jump_to(int index);

    // Snapshots
    void save_snapshot(std::string name);
    void delete_snapshot(int index);
};

// Capture live state into a snapshot.
EditSnapshot capture_snapshot(const DrawState& s);

// Restore a snapshot into live state (sets all dirty flags).
void restore_snapshot(DrawState& s, const EditSnapshot& snap);

// Undo / redo one history entry. Returns false if there is none.
bool undo(DrawState& s);
bool redo(DrawState& s);

} // namespace raw_mono
