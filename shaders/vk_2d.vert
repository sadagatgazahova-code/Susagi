#version 450

layout(location = 0) in vec2 inPos;
layout(location = 1) in vec2 inTexCoord;
layout(location = 2) in vec4 inColor;

layout(push_constant) uniform PushConstants {
    vec2 invViewport;
} pc;

layout(location = 0) out vec2 fragTexCoord;
layout(location = 1) out vec4 fragColor;

void main() {
    // Convert pixel coordinates (0..width, 0..height, top-down) directly to Vulkan NDC (-1..1, top-down)
    vec2 ndc = inPos * pc.invViewport * 2.0 - vec2(1.0, 1.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
    fragTexCoord = inTexCoord;
    fragColor = inColor;
}
