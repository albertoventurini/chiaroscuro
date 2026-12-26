// Zones and tonal groups: the twin of include/raw_mono/zones.h, which
// explains them.  Keep the two in step (test_display_pipeline and
// test_local_effects_gpu compare CPU and
// GPU output).

const vec4 ZONE_GROUP_CENTRES = vec4(1.0, 4.0, 6.0, 9.0);

float zone_from_linear(float y) {
    y = clamp(y, 0.0, 1.0);
    return y <= 216.0 / 24389.0 ? y * (2438.9 / 27.0)
                                : 11.6 * pow(y, 1.0 / 3.0) - 1.6;
}

float linear_from_zone(float zone) {
    zone = clamp(zone, 0.0, 10.0);
    float f = (zone + 1.6) / 11.6;
    return zone <= 0.8 ? zone * (27.0 / 2438.9) : f * f * f;
}

float zone_from_srgb(float v) {
    v = clamp(v, 0.0, 1.0);
    return zone_from_linear(v <= 0.04045 ? v / 12.92
                                         : pow((v + 0.055) / 1.055, 2.4));
}

// .x shadows, .y darks, .z lights, .w highlights; they add up to 1.
vec4 zone_group_weights(float zone) {
    const vec4 c = ZONE_GROUP_CENTRES;
    vec3 t = clamp((zone - c.xyz) / (c.yzw - c.xyz), 0.0, 1.0);
    vec3 f = 0.5 - 0.5 * cos(3.14159265 * t);
    return vec4(1.0 - f.x, f.x - f.y, f.y - f.z, f.z);
}
