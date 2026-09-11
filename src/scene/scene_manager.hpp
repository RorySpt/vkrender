#pragma once

// The runtime representation of a scene, and the single place a SceneData becomes
// something the renderer can draw.
//
// `SceneData` is the content: what meshes, materials, instances and lights exist.
// `SceneManager` is the runtime: the same information in the layout the renderer
// consumes, plus the per-frame transform updates for driven instances and the
// texture slots each instance's material resolved to.
//
// Two properties are load-bearing:
//
//  * Instance order is preserved exactly. Motion vectors, the transparent sort and
//    the per-object SSBO all address instances by index, so a manager that reorders
//    them changes the image.
//  * Nothing here touches Vulkan. The device-side mapping from a TextureRef to a
//    descriptor slot is supplied by the caller as a lookup, which keeps this file
//    testable without a device and keeps binding policy in the renderer.

#include "scene/scene_data.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vkengine
{

// The renderer's point-light record: pos.w = influence radius, color.w = intensity.
// Kept identical to the layout the lighting pass and the cluster build consume.
struct RuntimePointLight
{
    glm::vec4 pos;
    glm::vec4 color;
};

class SceneManager
{
public:
    // Resolves a texture reference to a bindless descriptor slot, or -1 when the
    // reference cannot be satisfied. Supplied by the renderer: it owns the descriptor
    // array, and which slot a texture lands in is a binding decision.
    using TextureResolver = std::function<int32_t(const TextureRef&)>;

    // Replaces the runtime scene. Returns false and fills `errors` when the data is
    // malformed (validate_scene_data) or uses a feature this build does not render
    // yet. Instances keep the order they have in `data`.
    bool apply(const SceneData& data, const TextureResolver& resolve, std::vector<std::string>& errors);

    // Appends geometry and one instance that arrived at runtime (async streaming).
    // The mesh descriptor and the material are appended too, so indices stay
    // meaningful for anything that inspects the scene afterwards. Returns the index
    // of the new instance.
    uint32_t add_streamed_instance(const MeshDesc& mesh, const MaterialDesc& material, const InstanceDesc& instance,
                                   const TextureResolver& resolve);

    // Advances the driven instances to `time` seconds and rewrites their transforms.
    void update(float time);

    uint32_t instance_count() const { return static_cast<uint32_t>(instances_.size()); }
    uint32_t light_count() const { return static_cast<uint32_t>(lights_.size()); }
    uint32_t mesh_count() const { return static_cast<uint32_t>(meshes_.size()); }
    // How the instance list divides on the storage decision: static instances are
    // uploaded once and never rewritten, dynamic ones are refreshed every frame. The
    // totals are what the upload accounting is measured against.
    uint32_t static_count() const { return static_count_; }
    uint32_t dynamic_count() const { return static_cast<uint32_t>(instances_.size()) - static_count_; }
    // The storage slot of each instance: instances [0, static_count) occupy slots
    // [0, static_count) and the rest follow. Slot 0.. only differs from the instance
    // index once the list is partitioned, which is why the mapping is explicit rather
    // than assumed.
    const std::vector<uint32_t>& instance_slots() const { return slots_; }

    // Per-instance runtime data, index-parallel with the scene's instances.
    struct RuntimeInstance
    {
        glm::mat4 transform{1.0f}; // instance transform at the current time
        uint32_t material = 0;
        uint32_t mesh = 0;
        // Index into the renderer's mesh record array. Built-in meshes are 0 (cube)
        // and 1 (ground plane); everything else follows in declaration order.
        uint32_t mesh_id = 0;
        int32_t texture_slot = -1; // resolved bindless slot, or -1
        glm::vec4 color{1.0f};
        glm::vec4 params{0.0f};          // x = texture slot, y = metallic, z = roughness, w = emissive
        glm::vec4 material_params{0.0f}; // x = normal-map strength
        glm::vec3 position{0.0f};        // the transparent sort compares this against the eye
        float radius_scale = 1.0f;       // largest axis scale, for the LOD angular-size test
        bool is_static = true;
    };

    const std::vector<RuntimeInstance>& instances() const { return instances_; }
    const std::vector<RuntimePointLight>& lights() const { return lights_; }
    const std::vector<MeshDesc>& meshes() const { return meshes_; }
    const std::vector<MaterialDesc>& materials() const { return materials_; }

private:
    RuntimeInstance make_runtime(const MeshDesc& mesh, const MaterialDesc& material, const InstanceDesc& instance,
                                 int32_t texture_slot) const;

    std::vector<MeshDesc> meshes_;
    std::vector<MaterialDesc> materials_;
    // Instances in storage order: the static ones first, then the dynamic ones. The
    // renderer's per-object buffers are written in this order, so an instance's slot
    // is not its index -- slots_ is the mapping in the other direction.
    std::vector<RuntimeInstance> instances_;
    // slots_[instance_index] = storage slot. Built once by apply(), extended as
    // streamed instances arrive.
    std::vector<uint32_t> slots_;
    uint32_t static_count_ = 0;

    // Motion drivers, in the units the content uses: radians per second around an
    // axis through a point. `base` is the instance's untouched transform, so the
    // driven transform is recomputed from the content rather than accumulated
    // (accumulation would drift and would make a paused frame change the result).
    struct Driver
    {
        uint32_t instance = 0;
        glm::mat4 base{1.0f};
        glm::vec3 axis{0.0f, 1.0f, 0.0f};
        glm::vec3 origin{0.0f};
        float radians_per_second = 0.0f;
    };
    std::vector<Driver> drivers_;

    std::vector<RuntimePointLight> lights_;
};

} // namespace vkengine
