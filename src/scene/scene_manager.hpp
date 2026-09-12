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
#include <map>
#include <string>
#include <utility>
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
    //
    // `renderer_mesh_id` is the index the *renderer's* mesh table has for this mesh. It is
    // passed in rather than derived here because the two tables are not the same length:
    // this one has an entry per scene mesh, the renderer's has one per drawable mesh (and
    // per LOD). Deriving the instance's id from this table's ordinal -- which is what
    // happened before -- gave the four instances of one loaded mesh the ids 4, 5, 6 and 7
    // while the renderer had exactly one entry at 4: three of them then indexed past the end
    // of that table. In Release that is a silent read of whatever follows it (wrong bounds,
    // so wrong culling); in Debug it is an out-of-range assertion.
    //
    // Repeated calls with the same id reuse the mesh and material record, so a mesh shared by
    // several instances is described once.
    uint32_t add_streamed_instance(uint32_t renderer_mesh_id, const MeshDesc& mesh, const MaterialDesc& material,
                                   const InstanceDesc& instance, const TextureResolver& resolve);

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
        glm::vec4 params{0.0f}; // x = texture slot, y = metallic, z = roughness, w = emissive
        // x = normal-map strength, y = alpha cutoff, z = alpha mode (see AlphaMode). The
        // resolved mode travels rather than the raw MaterialDesc fields so the draw-list
        // split on the CPU and the pipeline the GPU runs cannot disagree about it.
        glm::vec4 material_params{0.0f};
        // The mode transparent/blend routing reads; the same value as material_params.z.
        AlphaMode alpha_mode = AlphaMode::Opaque;
        glm::vec3 position{0.0f}; // the transparent sort compares this against the eye
        float radius_scale = 1.0f; // largest axis scale, for the LOD angular-size test
        bool is_static = true;
    };

    const std::vector<RuntimeInstance>& instances() const { return instances_; }
    const std::vector<RuntimePointLight>& lights() const { return lights_; }
    const std::vector<MeshDesc>& meshes() const { return meshes_; }
    const std::vector<MaterialDesc>& materials() const { return materials_; }

    // Sets the local-space bounding sphere of each mesh, indexed the same way as the
    // renderer's mesh records. The scene description carries bounds for meshes it
    // *defines*, but a mesh loaded from a file is measured by the loader, which is
    // where the real numbers are -- a builder cannot know them, and a placeholder
    // radius silently produces a spatial grid where every cell holds a copy of the
    // same oversized box. Rebuilds the spatial grid, since the grid is derived from
    // these bounds.
    void set_mesh_bounds(const std::vector<glm::vec4>& bounds);

    // ---------------------------------------------------------------------
    // Spatial chunks
    // ---------------------------------------------------------------------
    //
    // The scene is divided into a regular grid of world-space cells, and every
    // instance is registered in each cell its bounding volume overlaps. This exists
    // for two reasons, and streaming is neither of them:
    //
    //  * A coarse culling level. Testing one box per cell rejects a whole region at
    //    once, which is a granularity the per-object test cannot provide.
    //  * An incremental-update unit: a cell whose contents did not change is a unit
    //    that can be left alone.
    //
    // Registration is conservative -- an instance large enough to span cells appears in
    // all of them -- because a coarse level that culls something it should not puts a
    // hole in the image, while a redundant test costs a few cycles.
    struct Chunk
    {
        // World-space bounds of everything registered here. A chunk with no instances
        // is not recorded at all.
        glm::vec3 bounds_min{0.0f};
        glm::vec3 bounds_max{0.0f};
        // Storage slots into instances(), split the way the storage is: static first.
        // The split is per chunk because the dynamic instances are not spatially
        // uniform, and slots rather than content indices because a chunk describes the
        // runtime list, which is in storage order.
        std::vector<uint32_t> static_instances;
        std::vector<uint32_t> dynamic_instances;
        int32_t cell_x = 0;
        int32_t cell_y = 0;
        int32_t cell_z = 0;

        uint32_t instance_count() const
        {
            return static_cast<uint32_t>(static_instances.size() + dynamic_instances.size());
        }
    };

    // Instances too large to belong to a cell: a ground plane spans the whole scene, so
    // registering it in every cell makes each cell's bounds the scene's bounds and the
    // coarse test useless. They are excluded from the grid and tested individually.
    // This is the standard split -- "spatially indexed" versus "always individually
    // considered" -- and the count is reported so a scene where everything is oversized
    // is visible rather than looking like a working grid. Storage slots, like the chunk
    // member lists.
    // (Declared above, next to instance_chunk().)

    const std::vector<Chunk>& chunks() const { return chunks_; }
    // Storage slot -> chunk index, or UINT32_MAX for an instance that is not in the
    // grid (an oversized one). This is what the GPU-side coarse test reads: one lookup
    // per instance instead of a search through the chunk lists.
    const std::vector<uint32_t>& instance_chunk() const { return instance_chunk_; }
    // Instance slots excluded from the grid; see oversized_instances().
    const std::vector<uint32_t>& oversized_instances() const { return oversized_instances_; }
    // Edge length of a chunk cell in world units.
    float chunk_size() const { return chunk_size_; }
    // The grid extent including empty cells, so a report can tell "empty cell" from
    // "no cell".
    glm::ivec3 chunk_grid() const { return chunk_grid_; }
    // Cell count, size distribution and occupancy. A spatial split is only useful if it
    // is not degenerate: one cell holding everything is no split at all, and reporting
    // the distribution is how that gets noticed instead of assumed.
    std::string chunk_histogram() const;

private:
    RuntimeInstance make_runtime(const MeshDesc& mesh, const MaterialDesc& material, const InstanceDesc& instance,
                                 int32_t texture_slot) const;
    // Rebuilds the spatial grid from the current instance list. Called after every
    // change to that list (apply, streamed arrival).
    void rebuild_chunks();

    std::vector<MeshDesc> meshes_;
    std::vector<MaterialDesc> materials_;
    // Renderer mesh id -> (this table's mesh index, this table's material index), for the
    // meshes that arrived at runtime. Keyed by the renderer's id because that is the one an
    // instance has to carry, and it is what identifies "the same mesh" across several
    // streamed instances.
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> streamed_mesh_records_;
    // Local-space bounding spheres, indexed by mesh record id. Supplied by the renderer
    // rather than read from MeshDesc: for a mesh that came from a file only the loader
    // knows the real extent.
    std::vector<glm::vec4> mesh_bounds_;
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

    // Spatial grid. `chunk_size_` is a property of the scene rather than a constant
    // because the useful cell size depends on how large the objects are relative to
    // the world: a cell much smaller than an object makes every object span many cells,
    // and one much larger makes the coarse test useless.
    std::vector<Chunk> chunks_;
    // Instances excluded from the grid because they are larger than a useful fraction
    // of the scene; see oversized_instances().
    std::vector<uint32_t> oversized_instances_;
    // Storage slot -> chunk, or UINT32_MAX when the instance is oversized.
    std::vector<uint32_t> instance_chunk_;
    float chunk_size_ = 16.0f;
    glm::ivec3 chunk_grid_{0};
};

} // namespace vkengine
