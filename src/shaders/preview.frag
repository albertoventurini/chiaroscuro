#version 450
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 frag_color;
layout(set = 2, binding = 0) uniform sampler2D tex;

layout(set = 3, binding = 0) uniform ZoneHighlight {
    float zone_lo;
    float zone_hi;
    float enabled;
    float _pad;
};

void main() {
    if (texcoord.x < 0.0 || texcoord.x > 1.0 ||
        texcoord.y < 0.0 || texcoord.y > 1.0)
        discard;
    float v = texture(tex, texcoord).r;

    if (enabled > 0.5) {
        if (v >= zone_lo && v < zone_hi) {
            // Zone pixel: tint red/amber with brightness preserving tonal variation
            float t = (v - zone_lo) / max(zone_hi - zone_lo, 0.001);
            float bright = mix(0.3, 1.0, t);
            frag_color = vec4(bright, bright * 0.3, 0.0, 1.0);
        } else {
            // Non-zone pixel: dim to ~20%
            frag_color = vec4(v * 0.2, v * 0.2, v * 0.2, 1.0);
        }
    } else {
        frag_color = vec4(v, v, v, 1.0);
    }
}
