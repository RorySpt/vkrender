#pragma once

// Programmatic scene builders: the in-code data source that produces the IR.
//
// A builder is one of several possible sources (a scene file is another); all of
// them must produce the same SceneData, so nothing here talks to the renderer.
// What a builder does need is a description of the content the engine can supply
// -- how many procedural textures exist, where the loaded model's textures and
// meshes land -- because material references have to point at something real. That
// is injected as SceneContentInfo rather than queried from the backend, which is
// also what makes these builders testable without a device.

#include "scene/scene_data.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vkengine
{

// The procedural texture ids the backend generates.
//
// These are the ids the gallery's materials were authored against, and they are not
// sequential in meaning: slot 0 is the checkerboard and slot 6 the neutral albedo,
// while the demo scene's "neutral" material actually reaches for slot 0 and its metal
// crown for slot 6. The names below follow the backend, not the gallery's variable
// names, so that the mismatch is visible in one place instead of hidden in six.
namespace SceneTextureSlot
{
enum Id : uint32_t
{
    Checker = 0,   // warm cream / slate checkerboard
    Stripes = 1,   // sage / light gray vertical stripes
    Rings = 2,     // terracotta / sand concentric rings
    Noise = 3,     // neutral grayscale value noise
    Ground = 4,    // low-contrast warm gray tiles with a faint grid
    NormalMap = 5, // tangent-space brick bump (linear, never colour-decoded)
    Neutral = 6,   // clean neutral albedo for smooth material studies
    Last = Neutral,
    // The texture table puts the loaded model's textures after the procedural ones.
    // The gallery's hero and one swatch reach for the model's base-colour map; slot 7
    // is also where an unreferenced backend texture lands, because the table index of
    // a procedural texture is its first-reference order, not its slot id.
    ModelBaseColor = 7,
};
} // namespace SceneTextureSlot

struct SceneContentInfo
{
    // Number of procedural textures the backend generates. They occupy the low
    // end of every texture reference space.
    uint32_t procedural_textures = 0;

    // The loaded model's textures, in the order the backend exposes them.
    struct ModelTexture
    {
        enum class Role
        {
            Color,  // decoded as sRGB
            Linear, // vector data (normals), never colour-decoded
        };
        Role role = Role::Color;
    };
    std::vector<ModelTexture> model_textures;
    // Index into model_textures of the material's base-colour map, or -1 when the
    // model has none.
    int32_t model_base_color_texture = -1;

    // Number of primitives in the loaded model.
    uint32_t model_meshes = 0;
};

// The curated material-and-lighting showcase, ported from the handwritten scene.
SceneData build_demo_scene_data(const SceneContentInfo& content);

// Synthetic benchmark scene of `object_count` instances. Geometry is reused, so
// the load lands on instancing, culling, lighting and the transparent sort rather
// than on vertex data. The composition is fixed (documented in the implementation)
// and deterministic for a given count; `light_count` 0 keeps the demo's count.
SceneData build_stress_scene_data(const SceneContentInfo& content, uint32_t object_count, uint32_t light_count);

// ---------------------------------------------------------------------------
// Equivalence checking
// ---------------------------------------------------------------------------

// The runtime representation the hand-written scene builders produced before the
// IR existed. It exists only so the ported builders can be proved equivalent to
// them field by field; it is not a second content format.
struct LegacyObject
{
    glm::vec3 pos{0.0f};
    glm::vec3 rot{0.0f};
    glm::vec3 scale{1.0f};
    glm::vec4 color{1.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    float normal_strength = 0.0f;
    float emissive = 0.0f;
    int32_t tex_index = 0;
    uint32_t mesh_id = 0;
    uint8_t group = 2;
};

struct LegacyLight
{
    glm::vec4 pos;
    glm::vec4 color;
};

struct SceneEquivalenceReport
{
    bool equivalent = false;
    size_t comparisons = 0;
    // Worst relative deviation seen across all transform comparisons. Transform
    // equality is not bit-exact by construction: the IR composes translate *
    // mat4_cast(quaternion) * scale while the legacy path composes
    // translate * rotate(euler) * scale. The two agree to float precision, and the
    // number is reported rather than hidden behind a pass/fail.
    float max_deviation = 0.0f;
    std::vector<std::string> differences;
};

// Compares an IR scene against the legacy runtime arrays, field by field. Every
// field of every object is checked (not sampled) plus the lights, the counts, and
// what each material's texture reference resolves to.
//
// `content` is needed to resolve IR texture references back to the legacy bindless
// slot, which is the one value that is *supposed* to differ in representation.
SceneEquivalenceReport compare_scene_to_legacy(const SceneData& scene, const SceneContentInfo& content,
                                               const std::vector<LegacyObject>& objects,
                                               const std::vector<LegacyLight>& lights);

} // namespace vkengine
