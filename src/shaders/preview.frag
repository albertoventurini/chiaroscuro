#version 450
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 frag_color;

#include "zones.glsl"

layout(set = 2, binding = 0) uniform sampler2D scene_tex;
layout(set = 2, binding = 1) uniform sampler2D lut_atlas;
layout(set = 2, binding = 2) uniform sampler2DArray alpha_array;
layout(set = 2, binding = 3) uniform sampler2D prev_result;
layout(set = 2, binding = 4) uniform sampler2D final_tex;
layout(set = 2, binding = 5) uniform sampler2D blurred_tex;
layout(set = 2, binding = 6) uniform sampler2D structure_blurred_tex;

layout(set = 3, binding = 0) uniform ZoneHighlight {
    float zone_lo, zone_hi, enabled, _pad0;
    // Zones tool: tint finished tones from tint_lo to tint_hi (zones).
    float tint_lo, tint_hi, tint_enabled;
    float tint_layer;   // only inside this alpha layer; < 0 = everywhere
};

layout(set = 3, binding = 1) uniform DisplayChain {
    float gain, bypass, viewport_w, viewport_h;
    float clarity_amount;
    float structure_global;
    float structure_enabled;
    float _dc_pad;
    vec4 structure_zones;  // shadows, darks, lights, highlights
};

layout(set = 3, binding = 2) uniform MaskChain {
    int mask_count;
    int use_prev;
    int overlay_idx;
    float any_mask_st;   // >0.5 = at least one mask uses per-mask split tone
    vec4 mask_gains[4];  // .x = gain, .y = has_split_tone (>0.5)
};

layout(set = 3, binding = 3) uniform SplitTone {
    vec4 st_zones[25];  // [0-4]=global(global+4 per-zone), [5-9]=mask0, [10-14]=mask1, ...
};

vec3 hsv_to_rgb(float h, float s, float v) {
    float hh = h * 6.0;
    if (hh >= 6.0) hh = 0.0;
    int i = int(hh);
    float f = hh - float(i);
    float p = v * (1.0 - s);
    float q = v * (1.0 - s * f);
    float t = v * (1.0 - s * (1.0 - f));
    if (i == 0) return vec3(v, t, p);
    if (i == 1) return vec3(q, v, p);
    if (i == 2) return vec3(p, v, t);
    if (i == 3) return vec3(p, q, v);
    if (i == 4) return vec3(t, p, v);
    return vec3(v, p, q);
}

// Same as apply_split_tone_rgb() in display_effects.cpp.
vec3 apply_split_tone_at(float v, int base) {
    vec4 g = zone_group_weights(zone_from_srgb(v));
    float weight[5] = float[5](1.0, g.x, g.y, g.z, g.w);

    vec3 taken = vec3(0.0);  // light each tint takes away from a white pixel
    float sum = 0.0;
    for (int z = 0; z < 5; z++) {
        float w = weight[z] * st_zones[base + z].y;
        if (w <= 0.0) continue;
        taken += w * (1.0 - hsv_to_rgb(st_zones[base + z].x, 1.0, 1.0));
        sum += w;
    }
    return v * (1.0 - taken / max(sum, 1.0));
}

vec3 apply_split_tone(float v) {
    return apply_split_tone_at(v, 0);
}

float srgb_gamma(float x) {
    return x <= 0.0031308
        ? 12.92 * x
        : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

float apply_chain(float v, float g, float lut_row) {
    v = min(v * g, 1.0);
    float u = v * (1023.0 / 1024.0) + 0.5 / 1024.0;
    float t = (lut_row + 0.5) / 5.0;
    v = texture(lut_atlas, vec2(u, t)).r;
    return clamp(srgb_gamma(v), 0.0, 1.0);
}

void main() {
    if (texcoord.x < 0.0 || texcoord.x > 1.0 ||
        texcoord.y < 0.0 || texcoord.y > 1.0)
        discard;

    float scene_v = texture(scene_tex, texcoord).r;

    float v;
    vec3 rgb_result = vec3(0.0);
    bool rgb_path = false;

    if (bypass < 0.5) {
        // Read pre-computed result from display chain compute shader
        v = texture(final_tex, texcoord).r;

        // Per-mask split tone blending (rare path — only when any mask uses split tone)
        if (any_mask_st > 0.5) {
            rgb_path = true;
            vec3 global_rgb = apply_split_tone(v);
            rgb_result = global_rgb;

            for (int i = 0; i < mask_count; i++) {
                float a = texture(alpha_array, vec3(texcoord, float(i))).r;
                float mv = apply_chain(scene_v, mask_gains[i].x, float(i + 1));
                int st_base = (mask_gains[i].y > 0.5) ? (5 + i * 5) : 0;
                vec3 mask_rgb = apply_split_tone_at(mv, st_base);
                rgb_result += a * (mask_rgb - global_rgb);
            }
            rgb_result = clamp(rgb_result, 0.0, 1.0);
        }
    } else {
        v = scene_v;
    }

    // Determine final colour before overlays
    vec3 final_color;
    if (rgb_path) {
        final_color = rgb_result;
    } else {
        final_color = apply_split_tone(v);
    }

    // Tones of the zone under the pointer.  Preview only: exports do not run
    // this shader.  The edges fade over a tenth of a zone, against jaggies.
    if (tint_enabled > 0.5) {
        float zone = zone_from_srgb(v);
        float a = smoothstep(tint_lo - 0.05, tint_lo + 0.05, zone)
                * (1.0 - smoothstep(tint_hi - 0.05, tint_hi + 0.05, zone));
        if (tint_layer >= 0.0)
            a *= texture(alpha_array, vec3(texcoord, tint_layer)).r;
        final_color = mix(final_color, vec3(0.29, 0.6, 1.0), 0.6 * a);
    }

    // Mask overlay (red tint for selected mask)
    if (overlay_idx >= 0) {
        float a = texture(alpha_array, vec3(texcoord, float(overlay_idx))).r;
        if (a > 0.01) {
            vec3 tint = vec3(1.0, 0.2, 0.2);
            float tint_alpha = a * 0.31;
            vec3 base = final_color;
            frag_color = vec4(mix(base, tint, tint_alpha), 1.0);

            // Still apply zone highlight on top if needed
            if (enabled > 0.5) {
                float lum = frag_color.r * 0.3 + frag_color.g * 0.3 + frag_color.b * 0.4;
                if (lum >= zone_lo && lum < zone_hi) {
                    float zt = (lum - zone_lo) / max(zone_hi - zone_lo, 0.001);
                    float bright = mix(0.3, 1.0, zt);
                    frag_color = vec4(bright, bright * 0.3, 0.0, 1.0);
                } else {
                    frag_color = vec4(frag_color.rgb * 0.2, 1.0);
                }
            }
            return;
        }
    }

    // Zone highlight
    if (enabled > 0.5) {
        float lum = final_color.r * 0.3 + final_color.g * 0.3 + final_color.b * 0.4;
        if (lum >= zone_lo && lum < zone_hi) {
            float t = (lum - zone_lo) / max(zone_hi - zone_lo, 0.001);
            float bright = mix(0.3, 1.0, t);
            frag_color = vec4(bright, bright * 0.3, 0.0, 1.0);
        } else {
            frag_color = vec4(final_color * 0.2, 1.0);
        }
    } else {
        frag_color = vec4(final_color, 1.0);
    }
}
