#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec2 outVelocity;

layout(set = 0, binding = 5) uniform samplerCube uEnv;

layout(push_constant) uniform PushConstants {
    mat4 invViewProj;
    mat4 prevViewProj;
} pc;

void main() {
    vec2 ndc = inUv * 2.0 - 1.0;
    vec4 worldNear = pc.invViewProj * vec4(ndc, 0.0, 1.0);
    vec4 worldFar = pc.invViewProj * vec4(ndc, 1.0, 1.0);
    vec3 nearPoint = worldNear.xyz / worldNear.w;
    vec3 farPoint = worldFar.xyz / worldFar.w;
    vec3 dir = normalize(farPoint - nearPoint);

    // A sky direction has homogeneous w=0, which removes camera translation
    // while retaining previous-frame rotation and projection jitter.
    vec4 prevClip = pc.prevViewProj * vec4(dir, 0.0);
    vec2 prevUv = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
    outVelocity = inUv - prevUv;

    // Keep the visible backdrop continuous even when cubemap face filtering
    // differs across drivers. This is the same procedural sky used to build
    // the environment cubemap consumed by the PBR shader.
    float h = clamp(dir.y, 0.0, 1.0);
    vec3 sky = mix(vec3(0.38, 0.27, 0.18), vec3(0.035, 0.11, 0.32),
                   pow(h, 0.58));
    sky += vec3(0.92, 0.62, 0.30) * pow(1.0 - h, 4.0) * 0.24;
    vec3 sunDir = normalize(vec3(0.5, 1.0, 0.3));
    float sunDot = dot(dir, sunDir);
    sky += vec3(1.0, 0.95, 0.85) * (pow(max(sunDot, 0.0), 2000.0) * 24.0 +
                                   pow(max(sunDot, 0.0), 128.0) * 0.45 +
                                   pow(max(sunDot, 0.0), 12.0) * 0.08);
    if (dir.y < 0.0) {
        float groundFade = smoothstep(0.0, 0.48, -dir.y);
        sky = mix(vec3(0.24, 0.14, 0.085), vec3(0.025, 0.032, 0.045), groundFade);
    }
    outColor = vec4(sky, 1.0);
}
