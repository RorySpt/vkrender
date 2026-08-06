#version 450

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec2 outVelocity; // zero: the sky has no motion

layout(set = 0, binding = 5) uniform samplerCube uEnv;

layout(push_constant) uniform PushConstants {
    mat4 invViewProj;
    vec4 camera_pos;  // xyz = eye position
    vec4 screenSize; // xy = render target width, height
} pc;

void main() {
    vec2 ndc = vec2(2.0 * gl_FragCoord.x / pc.screenSize.x - 1.0,
                    2.0 * gl_FragCoord.y / pc.screenSize.y - 1.0);
    vec4 world = pc.invViewProj * vec4(ndc, 1.0, 1.0);
    vec3 dir = normalize(world.xyz / world.w - pc.camera_pos.xyz);

    // Keep the visible backdrop continuous even when cubemap face filtering
    // differs across drivers. This is the same procedural sky used to build
    // the environment cubemap consumed by the PBR shader.
    float h = clamp(dir.y, 0.0, 1.0);
    vec3 sky = mix(vec3(0.50, 0.46, 0.40), vec3(0.09, 0.21, 0.55),
                   pow(h, 0.65));
    sky += vec3(0.92, 0.62, 0.30) * pow(1.0 - h, 4.0) * 0.24;
    vec3 sunDir = normalize(vec3(0.5, 1.0, 0.3));
    float sunDot = dot(dir, sunDir);
    sky += vec3(1.0, 0.95, 0.85) * (pow(max(sunDot, 0.0), 2000.0) * 24.0 +
                                   pow(max(sunDot, 0.0), 128.0) * 0.45 +
                                   pow(max(sunDot, 0.0), 12.0) * 0.08);
    if (dir.y < 0.0) sky = vec3(0.055, 0.045, 0.035);
    outColor = vec4(sky, 1.0);
    outVelocity = vec2(0.0);
}
