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

    // Gradient sky (warm horizon, deep zenith) + dark ground.
    vec3 sky = mix(vec3(0.35, 0.45, 0.75), vec3(0.08, 0.12, 0.25),
                   smoothstep(0.0, 0.5, 1.0 - dir.y));
    sky += vec3(0.6, 0.55, 0.45) * pow(smoothstep(0.0, 0.7, dir.y), 2.0);

    // Sun disc + glow.
    vec3 sunDir = normalize(vec3(0.4, 0.55, 0.3));
    float sunDot = dot(dir, sunDir);
    sky += vec3(1.0, 0.9, 0.7) * (pow(max(sunDot, 0.0), 3000.0) * 50.0 +
                                  pow(max(sunDot, 0.0), 64.0) * 0.6);

    if (dir.y < 0.0) {
        sky = vec3(0.10, 0.08, 0.06); // ground
    }
    imageStore(outSky, id, vec4(sky, 1.0));
}
