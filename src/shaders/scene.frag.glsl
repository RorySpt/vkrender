#version 450
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec2 inUv;
layout(location = 1) in vec3 inWorldPos;
layout(location = 2) in vec3 inWorldNormal;
layout(location = 3) in vec4 inColor;
layout(location = 4) in flat uint inTexIndex;
layout(location = 5) in vec3 inMaterial; // metallic, roughness, emissive
layout(location = 6) in vec2 inVelocity; // screen-space motion (UV units)
layout(location = 7) in flat float inNormalStrength;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec2 outVelocity;

// Bindless texture array (set 0) + cascade shadow array + IBL resources.
layout(set = 0, binding = 0) uniform sampler2D uTextures[kBindlessTextureCount];
layout(set = 0, binding = 1) uniform sampler2DArrayShadow uShadowMap;
layout(set = 0, binding = 2) uniform samplerCube uIrradiance;
layout(set = 0, binding = 3) uniform samplerCube uPrefilter;
layout(set = 0, binding = 4) uniform sampler2D uBrdfLut;

layout(set = 1, binding = 0) uniform SceneUBO {
    mat4 view_proj;
    mat4 prev_view_proj;
    vec4 jitter;       // xy = current NDC jitter (TAA)
    vec4 prev_jitter;   // xy = previous frame's NDC jitter
    mat4 light_vp;
    vec4 camera_pos;
    vec4 light_dir;   // normalized direction toward the directional light
    vec4 light_color;
    vec4 ambient;
    mat4 light_vp1;
    mat4 light_vp2;
    vec4 cascade_splits; // xyz = cascade far-plane depths, w = 1/shadowMapSize
    vec4 misc;       // x = object count, y = light count, z = tile size px, w = tiles_x
    vec4 texture_slots; // x = the normal map's bindless slot (kProceduralTextureSlots)
} ubo;

struct PointLight {
    vec4 pos;   // xyz = world position, w = radius
    vec4 color; // rgb = color, w = intensity
};

// Tiled light cluster (set 3): lights, per-tile light list, per-tile grid header.
layout(set = 3, binding = 0) readonly buffer LightsBuffer {
    PointLight lights[kMaxPointLights];
} lightsBuf;
layout(set = 3, binding = 1) readonly buffer TileLightList {
    uint lightIndices[];
};
layout(set = 3, binding = 2) readonly buffer TileGridBuffer {
    uint grid[]; // per tile: [count, start]; empty tile -> count == 0
};

const float PI = 3.14159265359;

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float distributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k);
}

float geometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return geometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
           geometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

// One cascade's shadow lookup: 4-tap PCF over the depth-array layer, faded out at the edge
// of the cascade's shadow volume.
//
// That volume is the light-space box the cascade was fitted to, and it is fitted to a slice
// of the *camera's* frustum -- so its edge is a property of where the camera stands, not of
// the scene. Outside it there is no depth to compare against, and returning "fully lit" there
// is right in value; what was wrong is the shape: the ground plane is far larger than any
// cascade, so a shadow that reaches the box edge stops along a hard line across the floor
// that belongs to the frustum. Turning the camera makes that line sweep across the scene,
// which is how it was identified (see the README). Fading the lookup out over the last few
// texels of the box turns the line into a gradient; the fade is measured in the shadow map's
// own texels, so it is the same amount of penumbra whatever the cascade covers.
float sampleCascade(vec3 worldPos, mat4 lvp, int layer) {
    vec4 lightPos = lvp * vec4(worldPos, 1.0);
    vec3 ndc = lightPos.xyz / lightPos.w;
    vec3 uvz = vec3(ndc.xy * 0.5 + 0.5, ndc.z);
    float texel = ubo.cascade_splits.w; // 1 / shadow map size
    // How far inside the box this sample is, on whichever axis is nearest its edge, in UV
    // units (negative when outside). One value for all three axes: the x/y faces are what the
    // ground plane crosses, the z faces are what a light's near/far planes cut.
    vec3 to_edge = min(uvz, 1.0 - uvz);
    float edge = min(min(to_edge.x, to_edge.y), to_edge.z);
    if (edge <= 0.0) {
        return 1.0; // outside the cascade shadow volume -> fully lit
    }
    const vec2 kOffsets[4] = vec2[4](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));
    float sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        sum += texture(uShadowMap, vec4(uvz.xy + kOffsets[i] * texel * 0.5, float(layer), uvz.z));
    }
    // 32 texels of the shadow map: at 2048 over a cascade that spans tens of metres this is
    // under a metre on the ground, and it is paid only in the outermost band of the box.
    const float kFadeTexels = 32.0;
    float fade = smoothstep(0.0, kFadeTexels * texel, edge);
    return mix(1.0, sum * 0.25, fade);
}

// Cascade shadow sampling: pick the cascade from the view-space depth (from the
// camera), then sample that cascade's layer of the depth array with the matching
// light view-projection. The last ~15% of each cascade blends into the next so
// the split seams are invisible.
float computeShadow(vec3 worldPos) {
    // Cascade selection uses the camera-space depth (forward distance). Under a
    // perspective projection clip.w == -viewZ, which matches the cascade split
    // distances (near..far). Do NOT use Euclidean length(): it diverges toward
    // the screen edges and mis-selects the cascade at the split seams.
    float viewDepth = (ubo.view_proj * vec4(worldPos, 1.0)).w;
    if (viewDepth < ubo.cascade_splits.x) {
        float blend = smoothstep(ubo.cascade_splits.x * 0.85, ubo.cascade_splits.x, viewDepth);
        return mix(sampleCascade(worldPos, ubo.light_vp, 0), sampleCascade(worldPos, ubo.light_vp1, 1), blend);
    }
    if (viewDepth < ubo.cascade_splits.y) {
        float blend = smoothstep(ubo.cascade_splits.y * 0.85, ubo.cascade_splits.y, viewDepth);
        return mix(sampleCascade(worldPos, ubo.light_vp1, 1), sampleCascade(worldPos, ubo.light_vp2, 2), blend);
    }
    return sampleCascade(worldPos, ubo.light_vp2, 2);
}

void main() {
    vec3 N = normalize(inWorldNormal);
    // Normal mapping: build a TBN from screen-space derivatives of the world
    // position + UV, then perturb N with the tangential normal map.
    // Lightweight (no tangent buffer); works for the flat test geometry.
    //
    // The slot comes from ubo.texture_slots.x and not from a literal: the bindless
    // slot order is written down once, in kProceduralTextureSlots, and a literal here
    // is a second copy of that table, which went stale once already.
    if (inNormalStrength > 0.0) {
        vec3 dp1 = dFdx(inWorldPos);
        vec3 dp2 = dFdy(inWorldPos);
        vec2 duv1 = dFdx(inUv);
        vec2 duv2 = dFdy(inUv);
        vec3 T = normalize(dp1 * duv2.y - dp2 * duv1.y);
        vec3 B = normalize(cross(N, T));
        vec3 tn = texture(uTextures[int(ubo.texture_slots.x)], inUv).xyz * 2.0 - 1.0;
        tn.xy *= inNormalStrength;
        tn = normalize(tn);
        N = normalize(T * tn.x + B * tn.y + N * tn.z);
    }
    vec3 V = normalize(ubo.camera_pos.xyz - inWorldPos);
    vec3 L = normalize(ubo.light_dir.xyz);
    vec3 H = normalize(V + L);

    vec3 baseColor = texture(uTextures[nonuniformEXT(inTexIndex)], inUv).rgb * inColor.rgb;
    float metallic = clamp(inMaterial.x, 0.0, 1.0);
    float roughness = clamp(inMaterial.y, 0.04, 1.0);

    // Emissive materials carry an HDR radiance multiplier. Light markers derive
    // it from their corresponding point-light intensity; translucent accent
    // volumes use 1.0 to remain unlit without producing a strong glow.
    if (inMaterial.z > 0.0) {
        outColor = vec4(inColor.rgb * inMaterial.z, inColor.a);
        outVelocity = inVelocity;
        return;
    }

    vec3 F0 = mix(vec3(0.04), baseColor, metallic);
    float NdotL = max(dot(N, L), 0.0);
    float shadow = computeShadow(inWorldPos);

    // Cook-Torrance direct lighting. shadow is 1.0 where lit, 0.0 where occluded.
    vec3 radiance = ubo.light_color.rgb * NdotL * shadow;
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
    float NDF = distributionGGX(N, H, roughness);
    float G = geometrySmith(N, V, L, roughness);
    vec3 specular = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 0.001);
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    vec3 Lo = (kD * baseColor + specular) * radiance;

    // Point lights via tiled cluster: look up this fragment's tile in the grid,
    // then loop only over the lights that project onto it.
    int tilePx = int(ubo.misc.z);
    int tilesX = int(ubo.misc.w);
    ivec2 fragPos = ivec2(gl_FragCoord.xy);
    int tx = fragPos.x / tilePx;
    int ty = fragPos.y / tilePx;
    int tileId = ty * tilesX + tx;
    int tileCount = int(grid[tileId * 2]);
    int tileStart = int(grid[tileId * 2 + 1]);
    for (int k = 0; k < tileCount; ++k) {
        int i = int(lightIndices[tileStart + k]);
        PointLight pl = lightsBuf.lights[i];
        vec3 Lp = pl.pos.xyz - inWorldPos;
        float dist = length(Lp);
        float radius = max(pl.pos.w, 1e-4);
        float normalizedDist = dist / radius;
        if (normalizedDist >= 1.0) continue;
        Lp = Lp / max(dist, 1e-4);
        float ndl = max(dot(N, Lp), 0.0);
        if (ndl <= 0.0) continue;
        // The cluster uses radius as a finite influence boundary. Fade to zero
        // before that boundary so entering/leaving a screen tile can never
        // expose the rectangular light-list footprint.
        float rangeFade = 1.0 - smoothstep(0.75, 1.0, normalizedDist);
        float atten = rangeFade / (1.0 + normalizedDist * normalizedDist);
        vec3 Hp = normalize(V + Lp);
        vec3 Fp = fresnelSchlick(max(dot(Hp, V), 0.0), F0);
        float NDFp = distributionGGX(N, Hp, roughness);
        float Gp = geometrySmith(N, V, Lp, roughness);
        vec3 specp = (NDFp * Gp * Fp) / max(4.0 * max(dot(N, V), 0.0) * ndl, 0.001);
        Lo += (kD * baseColor + specp) * (pl.color.rgb * pl.color.w * atten * ndl);
    }

    // Image-based lighting: irradiance (diffuse) + prefiltered specular + BRDF LUT.
    const float MAX_REFLECTION_LOD = 7.0;
    vec3 irradiance = max(texture(uIrradiance, vec3(N.x, -N.y, N.z)).rgb, vec3(0.0));
    vec3 diffuseIBL = irradiance * baseColor;

    vec3 R = reflect(-V, N);
    vec3 prefiltered = max(textureLod(uPrefilter, vec3(R.x, -R.y, R.z),
                                      roughness * MAX_REFLECTION_LOD).rgb,
                            vec3(0.0));
    vec2 brdf = max(texture(uBrdfLut, vec2(max(dot(N, V), 0.0), roughness)).rg,
                    vec2(0.0));
    vec3 specularIBL = prefiltered * (F * brdf.x + brdf.y);
    vec3 ambient = max((kD * diffuseIBL + specularIBL) * ubo.ambient.rgb, vec3(0.0));
    outColor = vec4(max(ambient + Lo, vec3(0.0)), inColor.a);
    outVelocity = inVelocity; // passthrough to the resolved motion-vector target
}
