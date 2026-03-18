#version 450
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 frag_color;

layout(set = 2, binding = 0) uniform sampler2D scene_tex;
layout(set = 2, binding = 1) uniform sampler2D lut_atlas;
layout(set = 2, binding = 2) uniform sampler2DArray alpha_array;
layout(set = 2, binding = 3) uniform sampler2D prev_result;
layout(set = 2, binding = 4) uniform sampler2D toned_tex;
layout(set = 2, binding = 5) uniform sampler2D blurred_tex;
layout(set = 2, binding = 6) uniform sampler2D structure_blurred_tex;

layout(set = 3, binding = 0) uniform ZoneHighlight {
    float zone_lo, zone_hi, enabled, _pad0;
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

vec3 apply_split_tone_at(float v, int base) {
    float sx = 0.0, sy = 0.0, sw = 0.0;
    vec4 centres = vec4(0.10, 0.30, 0.60, 0.85);
    float hw = 0.25;

    for (int z = 0; z < 5; z++) {
        float sat = st_zones[base + z].y;
        if (sat <= 0.0) continue;
        float weight;
        if (z == 0) {
            weight = sat;  // global: flat weight
        } else {
            float dist = abs(v - centres[z - 1]) / hw;
            if (dist >= 1.0) continue;
            weight = 0.5 * (1.0 + cos(3.14159265 * dist)) * sat;
        }
        float hue_rad = st_zones[base + z].x * 6.28318530;
        sx += weight * cos(hue_rad);
        sy += weight * sin(hue_rad);
        sw += weight;
    }

    if (sw > 0.0) {
        float avg_hue = atan(sy, sx) / 6.28318530;
        if (avg_hue < 0.0) avg_hue += 1.0;
        float blend = min(sw, 1.0);
        vec3 tint = hsv_to_rgb(avg_hue, 1.0, v);
        return mix(vec3(v), tint, blend);
    }
    return vec3(v);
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
        // Base: either compute global chain or read previous pass result
        if (use_prev > 0) {
            vec2 screen_uv = gl_FragCoord.xy / vec2(viewport_w, viewport_h);
            v = texture(prev_result, screen_uv).r;
        } else if (structure_enabled > 0.5 || clarity_amount != 0.0) {
            // Structure and/or clarity active — use toned texture
            float toned = texture(toned_tex, texcoord).r;

            // Apply structure (per-zone USM at small radius)
            if (structure_enabled > 0.5) {
                float sblur = texture(structure_blurred_tex, texcoord).r;
                float detail = toned - sblur;
                float strength = structure_global;
                vec4 centres = vec4(0.10, 0.30, 0.60, 0.85);
                float hw = 0.25;
                for (int z = 0; z < 4; z++) {
                    float dist = abs(toned - centres[z]) / hw;
                    if (dist < 1.0)
                        strength += structure_zones[z] * 0.5 * (1.0 + cos(3.14159265 * dist));
                }
                strength = clamp(strength, -1.0, 1.0);
                toned = clamp(toned + strength * detail, 0.0, 1.0);
            }

            // Apply clarity (USM at large radius)
            if (clarity_amount != 0.0) {
                float cblur = texture(blurred_tex, texcoord).r;
                toned = clamp(toned + clarity_amount * (toned - cblur), 0.0, 1.0);
            }

            v = clamp(srgb_gamma(toned), 0.0, 1.0);
        } else {
            v = apply_chain(scene_v, gain, 0.0);
        }

        // Mask blending
        if (any_mask_st > 0.5) {
            // RGB-space mask blending: per-mask split tone active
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
        } else {
            // Mono-space mask blending (existing fast path)
            float global_v = v;
            for (int i = 0; i < mask_count; i++) {
                float a = texture(alpha_array, vec3(texcoord, float(i))).r;
                float mv = apply_chain(scene_v, mask_gains[i].x, float(i + 1));
                v += a * (mv - global_v);
            }
            v = clamp(v, 0.0, 1.0);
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
