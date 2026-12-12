#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 1) in vec4 fragColor;

layout(set = 0, binding = 0) uniform texture2D _usagi_tex0;
layout(set = 0, binding = 1) uniform sampler _usagi_smp0;

layout(location = 0) out vec4 finalColor;

void main() {
    vec4 texel = texture(sampler2D(_usagi_tex0, _usagi_smp0), fragTexCoord);
    finalColor = texel * fragColor;
}
