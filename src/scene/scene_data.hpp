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
        Count = 7,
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
    // Model primitive index within the loaded glTF, for Source::Model.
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
    uint32_t index = 0; // procedural pattern id, or slot in the model's textures
    std::string path; // File only
};

// ---------------------------------------------------------------------------
// Materials and instances
// ---------------------------------------------------------------------------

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
    // Whether the material needs alpha blending. Explicit rather than inferred from
    // base_color.a: a transparent material is a pipeline and sort decision, and
    // encoding it in a colour channel makes "temporarily opaque" a colour edit.
    bool has_alpha = false;
    // Which texture this material's albedo comes from. Inline rather than an index
    // into a table: a table index is a second numbering system next to the texture's
    // own identity, and anything that has to reconcile the two (a loader, a diff, a
    // per-instance material) gets it wrong in a way nothing reports. What the content
    // names is the texture it wants; which descriptor slot that becomes is entirely
    // the renderer's business.
    TextureRef base_color_texture{};
};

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
