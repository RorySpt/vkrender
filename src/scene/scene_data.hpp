#pragma once

// Engine-independent scene description (the IR).
//
// This header is deliberately free of Vulkan, VMA and the renderer's own types:
// scene content must be describable without a device. Three rules keep it that
// way, and each one has a consumer that breaks if it is relaxed:
//
//  1. No storage policy. There are no buffer offsets, no BVH, no chunk or page
//     information -- those are the manager's decisions. Baking them in would turn
//     "change how instances are stored" into "change the content format".
//  2. Transforms are TRS, not matrices. A matrix in a content format invites code
//     that decomposes it back into TRS (and loses precision doing so). The runtime
//     composes the matrix; see InstanceDesc::transform().
//  3. No camera, no environment/IBL, no render-quality settings. Those belong to
//     the renderer's configuration. Mixing them in makes "load a different scene"
//     silently reset the image quality.

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace vkengine
{

// ---------------------------------------------------------------------------
// Geometry and textures
// ---------------------------------------------------------------------------

// The procedural textures the backend knows how to generate, by id.
//
// These ids are the contract between "what a scene asks for" and "what the backend
// makes": a TextureRef of source Procedural with index N means the N-th pattern in
// this list, and the backend generates exactly one texture per id in this order.
// The ids are semantic rather than sequential -- slot 0 is the checkerboard and
// slot 6 the neutral albedo -- which is why a SceneContentInfo carries the count
// and the backend asserts the order.
namespace ProceduralTexture
{
    enum Id : uint32_t
    {
        Checker = 0, // warm cream / slate checkerboard
        Stripes = 1, // sage / light gray vertical stripes
        Rings = 2, // terracotta / sand concentric rings
        Noise = 3, // neutral grayscale value noise
        Ground = 4, // low-contrast warm gray tiles with a faint grid
        NormalMap = 5, // tangent-space brick bump (linear, never colour-decoded)
        Neutral = 6, // clean neutral albedo for smooth material studies
        // A hard-edged disc in the alpha channel, opaque inside and transparent outside.
        //
        // It exists because every other procedural pattern is fully opaque, and an alpha test
        // against a fully opaque texture passes whichever way it is wired: a material that
        // discards everything and one that discards nothing look the same as one that is correct.
        AlphaMask = 7,
        Count = 8,
    };
} // namespace ProceduralTexture

struct MeshDesc
{
    // Where the geometry comes from. Builtin meshes are the engine's own cube and
    // ground plane (their vertex and index data live in the backend); File meshes
    // are glTF primitives loaded at runtime.
    enum class Source
    {
        BuiltinCube,
        BuiltinGroundPlane,
        Model,
    };

    Source source = Source::BuiltinCube;
    // Which glTF this mesh comes from, relative to the asset directory, for Source::Model.
    //
    // Empty means the renderer's built-in model, which is what a scene written before models were
    // addressable meant. It is a path rather than an index into a table because the table would be
    // a second numbering system next to the file's own name, and anything that has to reconcile
    // the two gets it wrong in a way nothing reports -- the same argument the material's texture
    // reference already makes.
    std::string model_path;
    // Model primitive index within that glTF, for Source::Model.
    uint32_t model_mesh = 0;
    // Local-space bounding sphere. It travels with the content because culling
    // needs it before any geometry is resident; the runtime does not recompute it.
    glm::vec3 bounds_center{0.0f};
    float bounds_radius = 0.0f;
};

// Identifies a texture by where it comes from, not by the index it will occupy in
// the renderer's descriptor array. That index is a binding strategy: with a single
// bindless array, model textures happen to land at a fixed offset today, and
// nothing in the content should depend on that staying true.
struct TextureRef
{
    enum class Source
    {
        Procedural, // generated from a pattern id by the backend
        Model, // supplied by the loaded glTF
        File, // decoded from disk
    };

    Source source = Source::Procedural;
    uint32_t index = 0; // procedural pattern id, or slot in that model's own textures
    // File: where the texture is. Model: which glTF it comes from, empty for the built-in one.
    std::string path;
};

// ---------------------------------------------------------------------------
// Materials and instances
// ---------------------------------------------------------------------------

// How a material's alpha is interpreted.
//
// Three modes rather than the single has_alpha bool they replace, because each one is a
// different pipeline rather than a different value: Opaque never samples alpha at all,
// Mask discards whole fragments before anything is written (so it belongs in the
// G-Buffer and shadow passes, where a discarded fragment must leave no depth behind),
// and Blend is not in either of those passes -- it is drawn last, against their depth.
enum class AlphaMode : uint32_t
{
    Opaque = 0,
    Mask = 1,
    Blend = 2,
};

inline const char* alpha_mode_name(AlphaMode mode)
{
    switch (mode)
    {
        case AlphaMode::Mask:
            return "mask";
        case AlphaMode::Blend:
            return "blend";
        case AlphaMode::Opaque:
        default:
            return "opaque";
    }
}

inline bool parse_alpha_mode(const std::string& text, AlphaMode& out)
{
    if (text == "opaque")
    {
        out = AlphaMode::Opaque;
        return true;
    }
    if (text == "mask")
    {
        out = AlphaMode::Mask;
        return true;
    }
    if (text == "blend")
    {
        out = AlphaMode::Blend;
        return true;
    }
    return false;
}

struct MaterialDesc
{
    glm::vec4 base_color{1.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    // Strength of the procedural tangent-space normal map. Zero means the surface
    // normal is used unmodified, which is what most of the gallery wants.
    float normal_strength = 0.0f;
    // HDR radiance multiplier. A positive value renders the material unlit at this
    // radiance, which is how light fixtures and translucent accents are authored.
    float emissive = 0.0f;
    // How alpha is interpreted; see AlphaMode. This is the field the renderer routes on.
    AlphaMode alpha_mode = AlphaMode::Opaque;
    // The threshold AlphaMode::Mask discards below. Unused by the other two modes.
    float alpha_cutoff = 0.5f;
    // Superseded by alpha_mode, and kept because scene files written before it carry this
    // instead. A file that names no mode and sets this means "blend"; see
    // effective_alpha_mode, which is what turns either form into the one answer.
    bool has_alpha = false;
    // Which texture this material's albedo comes from. Inline rather than an index
    // into a table: a table index is a second numbering system next to the texture's
    // own identity, and anything that has to reconcile the two (a loader, a diff, a
    // per-instance material) gets it wrong in a way nothing reports. What the content
    // names is the texture it wants; which descriptor slot that becomes is entirely
    // the renderer's business.
    TextureRef base_color_texture{};
};

// The alpha mode a material is actually rendered with.
//
// Two legacy forms have to keep meaning what they meant, and both are decided here rather
// than at each use site so the CPU sort and the GPU pipelines cannot disagree:
//
//   * has_alpha set, no mode named   -> Blend. That is what the flag has always meant.
//   * base colour with alpha < 1, and no flag either -> Blend. This is what the renderer
//     actually did before alpha_mode existed (it sorted on base_color.a), so treating it
//     as opaque now would change the image of every scene already written that way.
//
// A named mode wins unless it is Opaque: Opaque combined with a translucent base colour is
// a contradiction, and the transparent reading is the one that keeps the image.
inline AlphaMode effective_alpha_mode(const MaterialDesc& material)
{
    if (material.alpha_mode != AlphaMode::Opaque)
    {
        return material.alpha_mode;
    }
    if (material.has_alpha || material.base_color.a < 1.0f)
    {
        return AlphaMode::Blend;
    }
    return AlphaMode::Opaque;
}

struct InstanceDesc
{
    // Index into SceneData::meshes / SceneData::materials.
    uint32_t mesh = 0;
    uint32_t material = 0;

    glm::vec3 position{0.0f};
    // Orientation as a quaternion rather than euler angles: composition and
    // interpolation are well behaved, and there is no gimbal ordering to agree on
    // between the content and the runtime. Constructed explicitly because
    // `glm::quat{1.0f}` would select the single-scalar constructor (which also
    // produces the identity, but by a different route than a reader expects).
    glm::quat rotation{glm::quat(1.0f, 0.0f, 0.0f, 0.0f)};
    glm::vec3 scale{1.0f};

    // Index of the parent instance, or kNoParent for a flat scene. Unused today:
    // it is reserved because adding hierarchy later would otherwise change both this
    // struct and every consumer at once.
    static constexpr uint32_t kNoParent = UINT32_MAX;
    uint32_t parent = kNoParent;

    // The single input to the storage decision: static instances are uploaded once
    // and never rewritten, dynamic ones update every frame. Which instances are
    // dynamic is derived from SceneData::motions at build time, never set by hand.
    bool is_static = true;

    glm::mat4 transform() const
    {
        return glm::translate(glm::mat4(1.0f), position) * glm::mat4_cast(rotation) *
            glm::scale(glm::mat4(1.0f), scale);
    }
};

// ---------------------------------------------------------------------------
// Lights
// ---------------------------------------------------------------------------

struct LightDesc
{
    enum class Type
    {
        Directional,
        Point,
        Spot,
        Area,
    };

    Type type = Type::Point;
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, -1.0f, 0.0f};
    // Influence radius. Zero means unbounded, which only makes sense for a
    // directional light.
    float radius = 1.0f;
    glm::vec4 color{1.0f};
    float intensity = 1.0f;
};

// ---------------------------------------------------------------------------
// Motion
// ---------------------------------------------------------------------------

// A scene-level animation driver: rotate instance `instance` around `axis` through
// `origin` at `radians_per_second`.
//
// Motion lives beside the instances instead of inside them, because "which objects
// a demo animates" is not part of describing a scene. Keeping it separate is also
// what makes `is_static` meaningful: a moved instance is dynamic by construction,
// so the two can never disagree.
struct MotionDesc
{
    uint32_t instance = 0;
    glm::vec3 axis{0.0f, 1.0f, 0.0f};
    glm::vec3 origin{0.0f};
    float radians_per_second = 0.0f;
};

// The rate at which an instance orbits the scene centre. It sits with the format
// rather than with a builder, because the builders and the runtime both need to
// agree on it: motion is content, and a runtime using its own value would animate
// the same scene differently from the one that authored it.
inline constexpr float kOrbitRadiansPerSecond = 0.16f;

// ---------------------------------------------------------------------------
// The scene
// ---------------------------------------------------------------------------

struct SceneData
{
    std::vector<MeshDesc> meshes;
    std::vector<MaterialDesc> materials;
    // Instances are ordered, and the order is part of the content: MotionDesc and
    // the transparent sort both address instances by index, so a builder must not
    // reorder them between runs.
    std::vector<InstanceDesc> instances;
    std::vector<LightDesc> lights;
    std::vector<MotionDesc> motions;
};

struct SceneValidationResult
{
    std::vector<std::string> errors;

    bool ok() const { return errors.empty(); }
};

// Checks every field a consumer would dereference: mesh, material, texture and
// parent indices, the quaternion, the scale, and the motion list. A scene that
// fails this is malformed content, not a renderer bug.
//
// The renderer's own capability limits (how many point lights the shader can take,
// whether a light type has an implementation yet) are deliberately *not* checked
// here -- they depend on the renderer, and this header does not know about one.
SceneValidationResult validate_scene_data(const SceneData& scene);

} // namespace vkengine
