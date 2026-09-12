#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out float outAo;

layout(set = 0, binding = 0) uniform sampler2D uDepth;

layout(push_constant) uniform PushConstants {
    vec4 jitter; // xy = current projection jitter in NDC units
    vec4 proj;   // x = tan(fov/2) vertical, y = aspect*tan(fov/2), z = near, w = far
    vec4 params; // x = radius, y = intensity, z = bias, w = unused
} pc;

// Positive distance in front of the camera from window depth (perspectiveRH_ZO).
float depthToDistance(float d) {
    // z_pos = near*far / (far - d*(far-near)); inflates near->far as d goes 0->1.
    return (pc.proj.z * pc.proj.w) / (pc.proj.w - d * (pc.proj.w - pc.proj.z));
}

// Reconstruct the (negative) view-space position. tanFovY = proj.x.
vec3 viewPos(float depthNDC, vec2 uv) {
    float dist = depthToDistance(depthNDC); // positive, in front
    // The projection adds jitter to its Z column. Since RH clip W=-Z, the
    // rendered NDC is the unjittered NDC minus jitter; add it back before
    // reconstructing the view-space ray.
    vec2 ndc = uv * 2.0 - 1.0 + pc.jitter.xy;
    ndc.y *= -1.0; // Vulkan UV y-down -> clip y-up
    vec3 p;
    p.x = ndc.x * dist * pc.proj.y; // tan(fov/2 horizontal) * dist
    p.y = ndc.y * dist * pc.proj.x; // tan(fov/2 vertical) * dist
    p.z = -dist; // negative view z, in front of the camera
    return p;
}

vec3 random3(vec2 p) {
    return fract(sin(vec3(dot(p, vec2(127.1, 311.7)),
                          dot(p, vec2(269.5, 183.3)),
                          dot(p, vec2(113.5, 271.9)))) * 43758.5453);
}

void main() {
    float depth = texture(uDepth, inUv).r;
    if (depth >= 1.0) { outAo = 1.0; return; } // background -> no occlusion

    vec3 fragPos = viewPos(depth, inUv);

    vec3 normal = normalize(cross(dFdx(fragPos), dFdy(fragPos)));
    if (dot(normal, fragPos) > 0.0) normal = -normal; // ensure it faces the camera

    // Deterministic per-pixel tangent rotation to break up banding.
    // Anchor the tangent rotation in unjittered screen space so the SSAO kernel
    // does not select a different orientation merely because the camera sample moved.
    vec3 random = random3(inUv + pc.jitter.xy * 0.5) * 2.0 - 1.0;
    vec3 t = normalize(random - normal * dot(random, normal));
    vec3 bt = cross(normal, t); bt = normalize(bt);

    const int kSamples = 24;
    float ao = 0.0;
    for (int i = 0; i < kSamples; ++i) {
        // Golden-angle spiral hemisphere directions (into the surface).
        float phi = 6.2831853 * float(i) * 0.6180339;
        float r = (float(i) + 0.5) / float(kSamples);
        vec3 dir_t = vec3(cos(phi) * r, sin(phi) * r, sqrt(1.0 - r * r));
        vec3 sampleDir = normalize(t * dir_t.x + bt * dir_t.y + normal * dir_t.z);
        // Offset the sample point along the surface normal by the bias. Without it
        // a coplanar sample can land behind its own surface and self-occlude, which
        // shows as dark halos on grazing-angle geometry. params.z carries the bias;
        // C++ has always forwarded it, but the shader used to ignore it.
        vec3 samplePos = fragPos + sampleDir * pc.params.x + normal * pc.params.z;

        // Project the sample into screen UV.
        vec2 sampleUv;
        // Reapply the same projection jitter used to produce the depth buffer.
        sampleUv.x = (samplePos.x / (-samplePos.z * pc.proj.y) - pc.jitter.x) * 0.5 + 0.5;
        sampleUv.y = (-samplePos.y / (-samplePos.z * pc.proj.x) - pc.jitter.y) * 0.5 + 0.5;
        if (sampleUv.x < 0.0 || sampleUv.x > 1.0 || sampleUv.y < 0.0 || sampleUv.y > 1.0) {
            ao += 1.0; // off-screen sample counts as unoccluded
            continue;
        }
        float sampleDist = depthToDistance(texture(uDepth, sampleUv).r);
        float sampleZ = -sampleDist;
        // A sample is occluded when the actual surface is closer to the camera
        // (larger z, less negative) than the hemisphere sample point. Equal depth
        // means it's the same surface -> not occluding.
        float rangeCheck = smoothstep(0.0, 1.0, pc.params.x / max(abs(samplePos.z - sampleZ), 1e-4));
        // The accumulator counts *unoccluded* samples, because that is what outAo means
        // everywhere else: the background early-out and the diagnostic bypass both write
        // 1.0 for it, and TAA mixes toward it (mix(1.0, ao, strength)). So an occluded
        // sample contributes 1 - rangeCheck: nothing when the occluder is inside the
        // radius, a full count when it is too far away to matter. Counting *occlusion*
        // into the same accumulator inverted the whole pass -- a flat open floor came out
        // at 1 - strength (0.60 at the default 0.40, uniformly, in four probes) while
        // every crevice, contact and corner stayed at 1.00, i.e. ambient occlusion
        // darkened exactly the surfaces that nothing occludes.
        float occluded = (sampleZ > samplePos.z) ? 1.0 : 0.0;
        ao += 1.0 - occluded * rangeCheck;
    }
    ao /= float(kSamples);
    ao = pow(ao, pc.params.y);
    outAo = clamp(ao, 0.0, 1.0);
}
