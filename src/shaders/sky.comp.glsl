#version 450

layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) uniform image2D outSky;

const float PI = 3.14159265359;

vec3 directionFromEquirect(vec2 uv) {
    float theta = uv.y * PI;                    // 0 = +Y, 1 = -Y
    float phi = (uv.x - 0.5) * 2.0 * PI;        // 0.5 = +Z
    return vec3(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi));
}

void main() {
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    ivec2 dim = imageSize(outSky);
    vec2 uv = (vec2(id) + 0.5) / vec2(dim);
    vec3 dir = normalize(directionFromEquirect(uv));

    // Low-energy blue sky: enough HDR range for IBL without washing out the
    // direct-lit scene after filmic tonemapping.
    float h = clamp(dir.y, 0.0, 1.0);
    vec3 sky = mix(vec3(0.22, 0.29, 0.46), vec3(0.06, 0.18, 0.62),
                   pow(h, 0.65));
    sky += vec3(0.95, 0.55, 0.26) * pow(1.0 - h, 4.0) * 0.18;

    // Sun disc + glow, aligned with the scene directional light.
    vec3 sunDir = normalize(vec3(0.5, 1.0, 0.3));
    float sunDot = dot(dir, sunDir);
    sky += vec3(1.0, 0.95, 0.85) * (pow(max(sunDot, 0.0), 2000.0) * 24.0 +
                                     pow(max(sunDot, 0.0), 128.0) * 0.45 +
                                     pow(max(sunDot, 0.0), 12.0) * 0.08);

    if (dir.y < 0.0) {
        sky = vec3(0.055, 0.045, 0.035); // dim ground bounce
    }
    imageStore(outSky, id, vec4(sky, 1.0));
}
