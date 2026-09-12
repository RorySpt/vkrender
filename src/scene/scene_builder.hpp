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

struct SceneContentInfo
{
    // Number of procedural textures the backend generates. They occupy the low
    // end of every texture reference space.
    uint32_t procedural_textures = 0;

    // The textures one glTF supplies, in the order the backend exposes them.
    struct ModelTexture
    {
        enum class Role
        {
            Color, // decoded as sRGB
            Linear, // vector data (normals), never colour-decoded
        };
        Role role = Role::Color;
    };

    // One entry per glTF the scene references.
    //
    // The path is what ties a MeshDesc or a TextureRef to its contents: empty means the renderer's
    // built-in model, and a scene that names no path means that one. An index into this list
    // instead would be a second numbering system next to the file's own name, and the two would
    // have to be kept in step by hand.
    struct Model
    {
        std::string path;
        std::vector<ModelTexture> textures;
        // Index into textures of the material's base-colour map, or -1 when it has none.
        int32_t base_color_texture = -1;
        // Primitives this model contributes, in the order a builder emits them.
        uint32_t meshes = 0;
    };
    std::vector<Model> models;

    const Model* find_model(const std::string& path) const
    {
        for (const Model& model : models)
        {
            if (model.path == path)
            {
                return &model;
            }
        }
        return nullptr;
    }

    // The model a reference with no path names. It is the first entry, so a scene written before
    // models were addressable keeps meaning what it always did.
    const Model* builtin_model() const { return models.empty() ? nullptr : &models.front(); }

    // Primitives the built-in model contributes: what a builder that names no model means.
    uint32_t model_meshes() const
    {
        const Model* model = builtin_model();
        return model == nullptr ? 0 : model->meshes;
    }

    // What every model contributes together, which is what the bindless budget is spent on.
    uint32_t model_texture_count() const
    {
        uint32_t total = 0;
        for (const Model& model : models)
        {
            total += static_cast<uint32_t>(model.textures.size());
        }
        return total;
    }
};

// Texture references by kind, so a scene body names the surface it wants rather
// than an index whose meaning depends on table order.
TextureRef procedural_ref(uint32_t kind);
// A texture from a model's own set. An empty path names the built-in model.
TextureRef model_texture_ref(const std::string& model_path, uint32_t slot);
TextureRef model_texture_ref(uint32_t slot);

// The curated material-and-lighting showcase, ported from the handwritten scene.
SceneData build_demo_scene_data(const SceneContentInfo& content);

// The scene that exercises the hybrid path's own decisions rather than its throughput: one
// instance per feature that a wrong implementation would still render plausibly -- a masked
// material, a blended one, an emitter, a non-uniformly scaled instance carrying a normal map,
// and overlapping point lights. Deterministic, and small enough to compare two runs by eye.
SceneData build_hybrid_scene_data(const SceneContentInfo& content);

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
