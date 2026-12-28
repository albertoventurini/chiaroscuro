#include "edit_history.h"
#include "preview_state.h"

#include <algorithm>

namespace raw_mono {

// --- EditSnapshot comparison ---
// LinearGradientParams, RadialGradientParams, LuminanceSelectionParams, Shape
// have operator== defined in mask.h (friend functions).

static bool operator==(const StructureParams& a, const StructureParams& b) {
    return a.global == b.global
        && a.shadows == b.shadows && a.darks == b.darks
        && a.lights == b.lights && a.highlights == b.highlights
        && a.radius == b.radius;
}

static bool operator==(const FineDetailsParams& a, const FineDetailsParams& b) {
    return a.global == b.global
        && a.shadows == b.shadows && a.darks == b.darks
        && a.lights == b.lights && a.highlights == b.highlights;
}

static bool operator==(const LocalContrastParams& a, const LocalContrastParams& b) {
    return a.global == b.global
        && a.shadows == b.shadows && a.darks == b.darks
        && a.lights == b.lights && a.highlights == b.highlights;
}

static bool operator==(const AdaptiveDenoiseParams& a, const AdaptiveDenoiseParams& b) {
    return a.enabled == b.enabled
        && a.smooth_denoise == b.smooth_denoise
        && a.shadow_denoise == b.shadow_denoise
        && a.shadow_threshold == b.shadow_threshold
        && a.detail_protect == b.detail_protect
        && a.structure_radius == b.structure_radius
        && a.detail_threshold == b.detail_threshold;
}

static bool operator==(const GrainParams& a, const GrainParams& b) {
    return a.enabled == b.enabled
        && a.amount == b.amount && a.size == b.size
        && a.clumpiness == b.clumpiness
        && a.tonal_bias == b.tonal_bias
        && a.seed == b.seed;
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

static bool operator==(const SplitToneParams& a, const SplitToneParams& b) {
    for (int i = 0; i < 5; ++i) {
        if (a.zone(i).hue != b.zone(i).hue
         || a.zone(i).saturation != b.zone(i).saturation)
            return false;
    }
    return true;
}

static bool operator==(const MaskAdjustments& a, const MaskAdjustments& b) {
    return a.ev_offset == b.ev_offset
        && a.parametric[0] == b.parametric[0]
        && a.parametric[1] == b.parametric[1]
        && a.parametric[2] == b.parametric[2]
        && a.parametric[3] == b.parametric[3]
        && a.contrast == b.contrast
        && a.soft_contrast == b.soft_contrast
        && a.tonal_shift == b.tonal_shift
        && a.lift_whites == b.lift_whites
        && a.deepen_blacks == b.deepen_blacks
        && a.zones == b.zones
        && a.clarity == b.clarity
        && a.clarity_radius == b.clarity_radius
        && a.structure == b.structure
        && a.fine_details == b.fine_details
        && a.local_contrast == b.local_contrast
        && a.split_tone == b.split_tone;
}

static bool operator==(const MaskSnapshot& a, const MaskSnapshot& b) {
    return a.name == b.name
        && a.enabled == b.enabled
        && a.inverted == b.inverted
        && a.shapes == b.shapes
        && a.adjustments == b.adjustments
        && a.blur == b.blur
        && a.feathering == b.feathering;
}

static bool operator==(const CoatingParams& a, const CoatingParams& b) {
    return a.enabled == b.enabled
        && a.amount == b.amount
        && a.scale == b.scale
        && a.seed == b.seed;
}

static bool operator==(const CropRect& a, const CropRect& b) {
    return a.left == b.left && a.top == b.top
        && a.right == b.right && a.bottom == b.bottom;
}

static bool operator==(const UserParams& a, const UserParams& b) {
    return a.ev == b.ev
        && a.base_curve == b.base_curve
        && a.parametric == b.parametric
        && a.contrast == b.contrast
        && a.soft_contrast == b.soft_contrast
        && a.tonal_shift == b.tonal_shift
        && a.lift_whites == b.lift_whites
        && a.deepen_blacks == b.deepen_blacks
        && a.zones == b.zones
        && a.clarity == b.clarity
        && a.clarity_enabled == b.clarity_enabled
        && a.clarity_radius == b.clarity_radius
        && a.structure == b.structure
        && a.fine_details == b.fine_details
        && a.local_contrast == b.local_contrast
        && std::equal(std::begin(a.wavelet_cbdl.levels), std::end(a.wavelet_cbdl.levels),
                      std::begin(b.wavelet_cbdl.levels))
        && a.split_tone == b.split_tone
        && a.filter_name == b.filter_name
        && a.filter_strength == b.filter_strength
        && a.filter_weights[0] == b.filter_weights[0]
        && a.filter_weights[1] == b.filter_weights[1]
        && a.filter_weights[2] == b.filter_weights[2]
        && a.channel_brightness[0] == b.channel_brightness[0]
        && a.channel_brightness[1] == b.channel_brightness[1]
        && a.channel_brightness[2] == b.channel_brightness[2]
        && a.gain_ceiling == b.gain_ceiling
        && a.hue_mix == b.hue_mix
        && a.denoise_enabled == b.denoise_enabled
        && a.denoise_strength == b.denoise_strength
        && a.denoise_mode == b.denoise_mode
        && a.denoise_edge_aware == b.denoise_edge_aware
        && a.denoise_sigma == b.denoise_sigma
        && a.nlm_patch == b.nlm_patch
        && a.nlm_search == b.nlm_search
        && a.sharpen_enabled == b.sharpen_enabled
        && a.sharpen_sigma == b.sharpen_sigma
        && a.sharpen_iterations == b.sharpen_iterations
        && a.sharpen_auto == b.sharpen_auto
        && a.sharpen_damping == b.sharpen_damping
        && a.sharpen_range_sigma == b.sharpen_range_sigma
        && a.pixel_sharpen_enabled == b.pixel_sharpen_enabled
        && a.pixel_sharpen_amount == b.pixel_sharpen_amount
        && a.chroma_denoise == b.chroma_denoise
        && a.shake_enabled == b.shake_enabled
        && a.shake_strength == b.shake_strength
        && a.shake_grain == b.shake_grain
        && a.dehaze_enabled == b.dehaze_enabled
        && a.dehaze_strength == b.dehaze_strength
        && a.dehaze_distance == b.dehaze_distance
        && a.lens_correction == b.lens_correction
        && a.geometry == b.geometry
        && a.adaptive_denoise == b.adaptive_denoise
        && a.grain == b.grain
        && a.coating == b.coating
        && a.crop == b.crop
        && a.crop_aspect == b.crop_aspect;
}

bool EditSnapshot::operator==(const EditSnapshot& o) const {
    return params == o.params
        && masks == o.masks
        && preset_name == o.preset_name;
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

    push_step(std::move(snap), std::move(control_name));
}

void EditHistory::push_step(EditSnapshot snap, std::string control_name) {
    if (current >= 0 && current < static_cast<int>(entries.size())
        && snap == entries[current].snapshot)
        return;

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

EditSnapshot capture_snapshot(const DrawState& s) {
    EditSnapshot snap;
    snap.params = s.dp.user;
    snap.preset_name = s.current_preset;

    for (auto& m : s.masks.masks) {
        MaskSnapshot ms;
        ms.name = m.name;
        ms.enabled = m.enabled;
        ms.inverted = m.inverted;
        ms.shapes = m.shapes;
        ms.adjustments = m.adjustments;
        ms.blur = m.blur;
        ms.feathering = m.feathering;
        snap.masks.push_back(std::move(ms));
    }
    return snap;
}

void restore_snapshot(DrawState& s, const EditSnapshot& snap) {
    s.dp.user = snap.params;
    s.current_filter = snap.params.filter_name;
    s.current_preset = snap.preset_name;

    // Rebuild mask list from snapshot
    // Preserve selected/selected_shape where possible
    int old_selected = s.masks.selected;
    const std::vector<Mask> old_masks = std::move(s.masks.masks);
    s.masks.masks.clear();
    s.polygon_drawing = false;
    s.polygon_draw_shape = -1;
    for (auto& ms : snap.masks) {
        Mask m;
        m.name = ms.name;
        m.enabled = ms.enabled;
        m.inverted = ms.inverted;
        m.shapes = ms.shapes;
        m.adjustments = ms.adjustments;
        m.blur = ms.blur;
        m.feathering = ms.feathering;
        m.alpha_dirty = true;
        const size_t idx = s.masks.masks.size();
        if (idx < old_masks.size() && old_masks[idx].name == m.name) {
            m.show_overlay = old_masks[idx].show_overlay;
            if (old_masks[idx].selected_shape < static_cast<int>(m.shapes.size()))
                m.selected_shape = old_masks[idx].selected_shape;
        }
        s.masks.masks.push_back(std::move(m));
    }
    if (old_selected >= static_cast<int>(s.masks.masks.size()))
        s.masks.selected = -1;

    s.dirty = true;
    s.curve_lut_dirty = true;
    s.hist_dirty = true;
}

static bool step_history(DrawState& s, int delta) {
    const int target = s.history.current + delta;
    if (target < 0 || target >= static_cast<int>(s.history.entries.size()))
        return false;
    restore_snapshot(s, s.history.jump_to(target));
    s.sidecar_save_pending = true;
    return true;
}

bool undo(DrawState& s) { return step_history(s, -1); }
bool redo(DrawState& s) { return step_history(s, +1); }

} // namespace raw_mono
