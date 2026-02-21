#version 450
layout(location = 0) in vec2 pos;
layout(location = 0) out vec2 texcoord;

layout(set = 1, binding = 0) uniform Params {
    vec2 uv_offset;
    mat2 uv_transform;
};

void main() {
    gl_Position = vec4(pos, 0.0, 1.0);
    vec2 base_uv = pos * 0.5 + 0.5;
    base_uv.y = 1.0 - base_uv.y;
    texcoord = uv_offset + uv_transform * base_uv;
}
