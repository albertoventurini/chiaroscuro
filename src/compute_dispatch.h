#pragma once

namespace raw_mono {

enum class ComputeAction {
    None,       // No compute changes needed
    ToneOnly,   // Re-run tone pass only (defer blur to release)
    Full,       // Full recompute: tone + blur passes
};

struct ComputeState {
    bool first_gpu_frame;
    bool interacting;
    bool deferred_compute;
    bool lut_dirty;

    bool need_structure;
    bool need_clarity;
    bool prev_need_structure;
    bool prev_need_clarity;

    float gain;
    float prev_gain;
    float clarity_radius;
    float prev_clarity_radius;
    float structure_radius;
    float prev_structure_radius;
};

// Pure function: decide what compute work to dispatch.
// Sets deferred_out to track whether blur recompute is still pending.
inline ComputeAction decide_compute_dispatch(const ComputeState& cs,
                                              bool& deferred_out)
{
    if (!cs.need_structure && !cs.need_clarity) {
        // Tone pass must still re-run when LUT or gain changes
        // (display_chain.comp always reads from toned_texture).
        bool tone_changed = cs.first_gpu_frame || cs.lut_dirty
                         || cs.gain != cs.prev_gain;
        if (tone_changed) {
            deferred_out = cs.deferred_compute;
            return ComputeAction::ToneOnly;
        }
        deferred_out = cs.deferred_compute;
        return ComputeAction::None;
    }

    bool hard_changed = cs.first_gpu_frame
        || (cs.need_clarity && (!cs.prev_need_clarity
            || cs.clarity_radius != cs.prev_clarity_radius))
        || (cs.need_structure && (!cs.prev_need_structure
            || cs.structure_radius != cs.prev_structure_radius));

    bool soft_changed = cs.lut_dirty || cs.gain != cs.prev_gain;
    bool compute_changed = hard_changed || soft_changed || cs.deferred_compute;

    if (!compute_changed) {
        deferred_out = cs.deferred_compute;
        return ComputeAction::None;
    }

    if (!hard_changed && cs.interacting) {
        deferred_out = true;
        return ComputeAction::ToneOnly;
    }

    deferred_out = false;
    return ComputeAction::Full;
}

} // namespace raw_mono
