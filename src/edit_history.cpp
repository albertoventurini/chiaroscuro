#include "edit_history.h"
#include "preview_state.h"

#include <algorithm>

namespace raw_mono {

// --- EditSnapshot comparison ---

static bool operator==(const LinearGradientGeo& a, const LinearGradientGeo& b) {
    return a.x0 == b.x0 && a.y0 == b.y0
        && a.x1 == b.x1 && a.y1 == b.y1
        && a.feather == b.feather;
}

static bool operator==(const RadialGradientGeo& a, const RadialGradientGeo& b) {
    return a.cx == b.cx && a.cy == b.cy
        && a.radius == b.radius && a.feather == b.feather;
}

static bool operator==(const Shape& a, const Shape& b) {
    return a.type == b.type
        && a.linear_geo == b.linear_geo
        && a.radial_geo == b.radial_geo;
}

static bool operator==(const MaskAdjustments& a, const MaskAdjustments& b) {
    return a.ev_offset == b.ev_offset
        && a.parametric[0] == b.parametric[0]
        && a.parametric[1] == b.parametric[1]
        && a.parametric[2] == b.parametric[2]
        && a.parametric[3] == b.parametric[3]
        && a.contrast == b.contrast
        && a.clarity == b.clarity
        && a.clarity_radius == b.clarity_radius;
}

static bool operator==(const MaskSnapshot& a, const MaskSnapshot& b) {
    return a.name == b.name
        && a.enabled == b.enabled
        && a.inverted == b.inverted
        && a.combine == b.combine
        && a.shapes == b.shapes
        && a.adjustments == b.adjustments;
}

static bool operator==(const ToneCurve& a, const ToneCurve& b) {
    if (a.num_points != b.num_points) return false;
    for (int i = 0; i < a.num_points; ++i) {
        if (a.points[i].input != b.points[i].input
         || a.points[i].output != b.points[i].output)
            return false;
    }
    return true;
}

static bool operator==(const ParametricAdjust& a, const ParametricAdjust& b) {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3];
}

bool EditSnapshot::operator==(const EditSnapshot& o) const {
    return ev_slider == o.ev_slider
        && base_curve == o.base_curve
        && parametric == o.parametric
        && contrast == o.contrast
        && clarity == o.clarity
        && clarity_radius == o.clarity_radius
        && masks == o.masks;
}

// --- EditHistory ---

void EditHistory::push(EditSnapshot snap, std::string control_name) {
    // Skip if identical to current
    if (current >= 0 && current < static_cast<int>(entries.size())
        && snap == entries[current].snapshot)
        return;

    // Coalesce: same control name as current entry → overwrite
    if (current >= 0 && current < static_cast<int>(entries.size())
        && control_name == entries[current].control_name) {
        entries[current].snapshot = std::move(snap);
        return;
    }

    // Truncate forward history
    if (current + 1 < static_cast<int>(entries.size()))
        entries.erase(entries.begin() + current + 1, entries.end());

    entries.push_back({std::move(snap), std::move(control_name)});
    current = static_cast<int>(entries.size()) - 1;

    // Cap at MAX_ENTRIES
    if (static_cast<int>(entries.size()) > MAX_ENTRIES) {
        entries.erase(entries.begin());
        current--;
    }
}

const EditSnapshot& EditHistory::jump_to(int index) {
    current = std::clamp(index, 0, static_cast<int>(entries.size()) - 1);
    return entries[current].snapshot;
}

void EditHistory::save_snapshot(std::string name) {
    NamedSnapshot ns;
    ns.history_entries = entries;
    ns.history_current = current;
    ns.name = std::move(name);
    snapshots.push_back(std::move(ns));
}

void EditHistory::delete_snapshot(int index) {
    if (index >= 0 && index < static_cast<int>(snapshots.size()))
        snapshots.erase(snapshots.begin() + index);
}

// --- Capture / Restore ---

EditSnapshot capture_snapshot(const SharedState& s) {
    EditSnapshot snap;
    snap.ev_slider = s.ev_slider;
    snap.base_curve = s.dp.base_curve;
    snap.parametric = s.dp.parametric;
    snap.contrast = s.dp.contrast;
    snap.clarity = s.dp.clarity;
    snap.clarity_radius = s.dp.clarity_radius;

    for (auto& m : s.masks.masks) {
        MaskSnapshot ms;
        ms.name = m.name;
        ms.enabled = m.enabled;
        ms.inverted = m.inverted;
        ms.combine = m.combine;
        ms.shapes = m.shapes;
        ms.adjustments = m.adjustments;
        snap.masks.push_back(std::move(ms));
    }
    return snap;
}

void restore_snapshot(SharedState& s, const EditSnapshot& snap) {
    s.ev_slider = snap.ev_slider;
    s.dp.base_curve = snap.base_curve;
    s.dp.parametric = snap.parametric;
    s.dp.contrast = snap.contrast;
    s.dp.clarity = snap.clarity;
    s.dp.clarity_radius = snap.clarity_radius;

    // Rebuild mask list from snapshot
    // Preserve selected/selected_shape where possible
    int old_selected = s.masks.selected;
    s.masks.masks.clear();
    for (auto& ms : snap.masks) {
        Mask m;
        m.name = ms.name;
        m.enabled = ms.enabled;
        m.inverted = ms.inverted;
        m.combine = ms.combine;
        m.shapes = ms.shapes;
        m.adjustments = ms.adjustments;
        m.alpha_dirty = true;
        s.masks.masks.push_back(std::move(m));
    }
    if (old_selected >= static_cast<int>(s.masks.masks.size()))
        s.masks.selected = -1;

    s.dirty = true;
    s.curve_lut_dirty = true;
    s.hist_dirty = true;
}

} // namespace raw_mono
