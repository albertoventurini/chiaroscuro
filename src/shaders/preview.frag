#version 450
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 frag_color;

layout(set = 2, binding = 0) uniform sampler2D scene_tex;
layout(set = 2, binding = 1) uniform sampler2D tone_lut;

layout(set = 3, binding = 0) uniform ZoneHighlight {
    float zone_lo, zone_hi, enabled, _pad0;
};

layout(set = 3, binding = 1) uniform DisplayChain {
    float gain, bypass, _pad1, _pad2;
};

float srgb_gamma(float x) {
    return x <= 0.0031308
        ? 12.92 * x
        : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

void main() {
    if (texcoord.x < 0.0 || texcoord.x > 1.0 ||
        texcoord.y < 0.0 || texcoord.y > 1.0)
        discard;

    float v = texture(scene_tex, texcoord).r;

    if (bypass < 0.5) {
        v = min(v * gain, 1.0);                          // exposure
        v = texture(tone_lut, vec2(v, 0.5)).r;           // tone curve LUT
        v = clamp(srgb_gamma(v), 0.0, 1.0);              // sRGB gamma
    }

    if (enabled > 0.5) {
        if (v >= zone_lo && v < zone_hi) {
            float t = (v - zone_lo) / max(zone_hi - zone_lo, 0.001);
            float bright = mix(0.3, 1.0, t);
            frag_color = vec4(bright, bright * 0.3, 0.0, 1.0);
        } else {
            frag_color = vec4(v * 0.2, v * 0.2, v * 0.2, 1.0);
        }
    } else {
        frag_color = vec4(v, v, v, 1.0);
    }
}
