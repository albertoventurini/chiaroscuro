#version 450
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 frag_color;
layout(set = 2, binding = 0) uniform sampler2D tex;

void main() {
    if (texcoord.x < 0.0 || texcoord.x > 1.0 ||
        texcoord.y < 0.0 || texcoord.y > 1.0)
        discard;
    float v = texture(tex, texcoord).r;
    frag_color = vec4(v, v, v, 1.0);
}
