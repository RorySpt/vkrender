#include "scene/scene_manager.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>

namespace vkengine
{

namespace
{

    glm::mat4 compose(const InstanceDesc& instance)
    {
        return glm::translate(glm::mat4(1.0f), instance.position) * glm::mat4_cast(instance.rotation) *
            glm::scale(glm::mat4(1.0f), instance.scale);
    }

    // The largest axis scale: the bounding-sphere radius scales by it, and so does the
    // LOD angular-size test.
    float max_scale(const glm::vec3& scale) { return std::max({scale.x, scale.y, scale.z}); }

    // The renderer's mesh record index for a mesh. This is the mesh's index in
    // SceneData::meshes, because the renderer builds its mesh table in that order: the
    // built-ins occupy whatever positions the content gave them (both shipped scenes put
    // the cube at 0 and the ground plane at 1) and the model's primitives follow.
    //
    // Hardcoding "the model's meshes start at 2" here was wrong: the ordinal already is
    // the index, so adding the built-in count read one past the end of the renderer's
    // mesh table for every model instance.
    uint32_t mesh_record_id(const MeshDesc& mesh, uint32_t ordinal)
    {
        switch (mesh.source)
        {
            case MeshDesc::Source::BuiltinCube:
            case MeshDesc::Source::BuiltinGroundPlane:
            case MeshDesc::Source::Model:
                break;
        }
        return ordinal;
    }

} // namespace

SceneManager::RuntimeInstance SceneManager::make_runtime(const MeshDesc& mesh, const MaterialDesc& material,
                                                         const InstanceDesc& instance, int32_t texture_slot) const
{
    RuntimeInstance runtime{};
    runtime.material = instance.material;
    runtime.mesh = instance.mesh;
    runtime.mesh_id = mesh_record_id(mesh, static_cast<uint32_t>(instance.mesh));
    runtime.texture_slot = texture_slot;
    runtime.color = material.base_color;
    runtime.params =
        glm::vec4(static_cast<float>(texture_slot), material.metallic, material.roughness, material.emissive);
    runtime.alpha_mode = effective_alpha_mode(material);
    runtime.material_params =
        glm::vec4(material.normal_strength, material.alpha_cutoff, static_cast<float>(runtime.alpha_mode), 0.0f);
    runtime.position = instance.position;
    runtime.radius_scale = max_scale(instance.scale);
    runtime.is_static = instance.is_static;
    runtime.transform = compose(instance);
    return runtime;
}

bool SceneManager::apply(const SceneData& data, const TextureResolver& resolve, std::vector<std::string>& errors)
{
    errors.clear();

    const SceneValidationResult validation = validate_scene_data(data);
    if (!validation.ok())
    {
        errors = validation.errors;
        return false;
    }

    // Lights are converted here so an unimplemented type is refused by the code that
    // would have to render it, rather than silently dropped downstream. The format
    // carries four light types; this build renders one.
    std::vector<RuntimePointLight> lights;
    lights.reserve(data.lights.size());
    for (size_t i = 0; i < data.lights.size(); ++i)
    {
        const LightDesc& light = data.lights[i];
        if (light.type != LightDesc::Type::Point)
        {
            errors.push_back("lights[" + std::to_string(i) + "]: light type " +
                             std::to_string(static_cast<int>(light.type)) +
                             " is described by the format but not implemented by the renderer (only Point is)");
            continue;
        }
        lights.push_back({glm::vec4(light.position, light.radius), glm::vec4(glm::vec3(light.color), light.intensity)});
    }
    if (!errors.empty())
    {
        return false;
    }

    // One resolve per material rather than per instance: the stress scene has one
    // material per instance and resolving per instance would repeat 50000 lookups.
    std::vector<int32_t> material_slots(data.materials.size(), -1);
    for (size_t i = 0; i < data.materials.size(); ++i)
    {
        material_slots[i] = resolve ? resolve(data.materials[i].base_color_texture) : -1;
        if (material_slots[i] < 0)
        {
            errors.push_back("materials[" + std::to_string(i) +
                             "]: base-color texture reference could not be resolved to a descriptor slot");
        }
    }
    if (!errors.empty())
    {
        return false;
    }

    meshes_ = data.meshes;
    materials_ = data.materials;
    lights_ = std::move(lights);
    instances_.clear();
    drivers_.clear();
    slots_.clear();
    slots_.resize(data.instances.size());
    static_count_ = 0;

    // Storage order is static-then-dynamic: the renderer's per-object buffers are
    // written in this order, so the static prefix can be uploaded once and the rest
    // refreshed each frame. Two passes are needed because a static instance's slot
    // depends on how many static instances precede it, which is only known once they
    // have all been counted.
    std::vector<uint32_t> static_indices;
    std::vector<uint32_t> dynamic_indices;
    static_indices.reserve(data.instances.size());
    dynamic_indices.reserve(data.instances.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(data.instances.size()); ++i)
    {
        (data.instances[i].is_static ? static_indices : dynamic_indices).push_back(i);
    }
    static_count_ = static_cast<uint32_t>(static_indices.size());
    for (uint32_t i = 0; i < static_count_; ++i)
    {
        slots_[static_indices[i]] = i;
    }
    for (uint32_t i = 0; i < static_cast<uint32_t>(dynamic_indices.size()); ++i)
    {
        slots_[dynamic_indices[i]] = static_count_ + i;
    }

    instances_.resize(data.instances.size());
    for (uint32_t slot = 0; slot < static_cast<uint32_t>(data.instances.size()); ++slot)
    {
        const uint32_t content_index =
            slot < static_count_ ? static_indices[slot] : dynamic_indices[slot - static_count_];
        const InstanceDesc& instance = data.instances[content_index];
        instances_[slot] = make_runtime(meshes_[instance.mesh], materials_[instance.material], instance,
                                        material_slots[instance.material]);
    }

    drivers_.reserve(data.motions.size());
    for (const MotionDesc& motion : data.motions)
    {
        Driver driver{};
        // Content drivers address instances by index; the runtime works in slot space.
        driver.instance = slots_[motion.instance];
        driver.base = compose(data.instances[motion.instance]);
        driver.axis = motion.axis;
        driver.origin = motion.origin;
        driver.radians_per_second = motion.radians_per_second;
        drivers_.push_back(driver);
    }

    // Driven instances start from their base transform, so a scene queried before the
    // first update() is still correct.
    update(0.0f);
    // The spatial grid is derived from the instance list, so it is rebuilt here rather
    // than kept in sync by hand.
    rebuild_chunks();
    return true;
}

uint32_t SceneManager::add_streamed_instance(uint32_t renderer_mesh_id, const MeshDesc& mesh,
                                             const MaterialDesc& material, const InstanceDesc& instance,
                                             const TextureResolver& resolve)
{
    // One record per renderer mesh id: the instances of an asynchronously loaded mesh share
    // it, and they must all carry the same id -- see the declaration for what deriving the id
    // from this table's ordinal did instead.
    uint32_t mesh_index = 0;
    uint32_t material_index = 0;
    const auto existing = streamed_mesh_records_.find(renderer_mesh_id);
    if (existing == streamed_mesh_records_.end())
    {
        meshes_.push_back(mesh);
        materials_.push_back(material);
        mesh_index = static_cast<uint32_t>(meshes_.size()) - 1;
        material_index = static_cast<uint32_t>(materials_.size()) - 1;
        streamed_mesh_records_.emplace(renderer_mesh_id, std::make_pair(mesh_index, material_index));
    }
    else
    {
        mesh_index = existing->second.first;
        material_index = existing->second.second;
    }

    // The instance's own indices have to be rewritten onto those entries, since the caller
    // describes the mesh and material by value rather than by index.
    InstanceDesc local = instance;
    local.mesh = mesh_index;
    local.material = material_index;

    const int32_t texture_slot = resolve ? resolve(material.base_color_texture) : -1;
    // A streamed instance orbits the scene centre, which is what the handwritten
    // renderer did when it injected asynchronously loaded geometry. It is therefore
    // dynamic, and lands after the existing dynamic instances: the static prefix must
    // not move, or "upload the static prefix once" would silently upload stale data.
    Driver driver{};
    driver.instance = static_cast<uint32_t>(instances_.size());
    RuntimeInstance runtime = make_runtime(meshes_[mesh_index], materials_[material_index], local, texture_slot);
    // make_runtime derives the id from the ordinal it was handed, which in this table is the
    // *scene* mesh index; the renderer indexes its own table with it, so the caller's id is
    // what goes in.
    runtime.mesh_id = renderer_mesh_id;
    instances_.push_back(runtime);
    driver.base = instances_.back().transform;
    driver.axis = glm::vec3(0.0f, 1.0f, 0.0f);
    driver.origin = glm::vec3(0.0f);
    driver.radians_per_second = kOrbitRadiansPerSecond;
    drivers_.push_back(driver);
    slots_.push_back(static_cast<uint32_t>(instances_.size()) - 1);
    // The new instance is one more cell member; the grid is cheap enough to rebuild
    // wholesale rather than patched.
    rebuild_chunks();

    // The instance index is the content index, which for an append is now slot_count-1
    // only because every appended instance is dynamic. Returning the slot instead would
    // be wrong the moment append_instance learned to add static instances.
    return static_cast<uint32_t>(instances_.size()) - 1;
}

void SceneManager::update(float time)
{
    for (const Driver& driver : drivers_)
    {
        if (driver.instance >= instances_.size())
        {
            continue;
        }
        const glm::mat4 rotation = glm::translate(glm::mat4(1.0f), driver.origin) *
            glm::rotate(glm::mat4(1.0f), time * driver.radians_per_second, driver.axis) *
            glm::translate(glm::mat4(1.0f), -driver.origin);
        instances_[driver.instance].transform = rotation * driver.base;
    }
}

void SceneManager::set_mesh_bounds(const std::vector<glm::vec4>& bounds)
{
    mesh_bounds_ = bounds;
    rebuild_chunks();
}

void SceneManager::rebuild_chunks()
{
    chunks_.clear();
    oversized_instances_.clear();
    chunk_grid_ = glm::ivec3(0);
    if (instances_.empty())
    {
        return;
    }

    // World-space bounds of every instance, from its transform and the mesh's local
    // bounding sphere. A box rather than the sphere because the grid test is
    // axis-aligned, and a sphere would either over- or under-register.
    struct Bounds
    {
        glm::vec3 min{0.0f};
        glm::vec3 max{0.0f};
        glm::vec3 extent{0.0f};
    };
    std::vector<Bounds> bounds(instances_.size());
    for (size_t i = 0; i < instances_.size(); ++i)
    {
        const RuntimeInstance& instance = instances_[i];
        // The real bounding sphere comes from the mesh record when the renderer has
        // supplied one -- it always has by the time a frame is drawn -- and from the
        // scene description otherwise, so a scene that has only been validated on the
        // CPU still gets a usable grid.
        glm::vec4 local{0.0f, 0.0f, 0.0f, 1.0f};
        if (instance.mesh_id < mesh_bounds_.size())
        {
            local = mesh_bounds_[instance.mesh_id];
        }
        else if (instance.mesh < meshes_.size())
        {
            local = glm::vec4(meshes_[instance.mesh].bounds_center, meshes_[instance.mesh].bounds_radius);
        }
        // radius_scale is the largest axis scale, so this encloses the transformed
        // sphere rather than inscribing it.
        const float radius = local.w * instance.radius_scale;
        const glm::vec3 center = glm::vec3(instance.transform * glm::vec4(glm::vec3(local), 1.0f));
        bounds[i].min = center - glm::vec3(radius);
        bounds[i].max = center + glm::vec3(radius);
        bounds[i].extent = bounds[i].max - bounds[i].min;
    }

    // Size the cells from the content, and separate the instances that no cell can
    // usefully hold. A ground plane spans the whole scene: registering it in every cell
    // would make every cell's bounds the scene's bounds, which is a grid in name only.
    // Those instances are excluded and tested individually instead -- the standard
    // "spatially indexed" versus "always individually considered" split.
    //
    // The threshold is a fraction of the *content* extent rather than a fixed size, so
    // it means the same thing for a 30-unit scene and a 3000-unit one.
    glm::vec3 world_min(std::numeric_limits<float>::max());
    glm::vec3 world_max(std::numeric_limits<float>::lowest());
    std::vector<float> extents;
    extents.reserve(instances_.size());
    for (const Bounds& bound : bounds)
    {
        world_min = glm::min(world_min, bound.min);
        world_max = glm::max(world_max, bound.max);
        extents.push_back(std::max(bound.extent.x, std::max(bound.extent.y, bound.extent.z)));
    }
    const glm::vec3 scene_extent = world_max - world_min;
    const float scene_span = std::max(scene_extent.x, std::max(scene_extent.y, scene_extent.z));
    const float oversized_threshold = scene_span * 0.25f;

    std::vector<uint32_t> indexed;
    indexed.reserve(instances_.size());
    for (size_t i = 0; i < instances_.size(); ++i)
    {
        if (extents[i] > oversized_threshold)
        {
            oversized_instances_.push_back(static_cast<uint32_t>(i));
        }
        else
        {
            indexed.push_back(static_cast<uint32_t>(i));
        }
    }
    if (indexed.empty())
    {
        return;
    }

    // Extent of the indexed instances only: the oversized ones are not in the grid, so
    // they must not stretch it.
    glm::vec3 indexed_min(std::numeric_limits<float>::max());
    glm::vec3 indexed_max(std::numeric_limits<float>::lowest());
    for (uint32_t i : indexed)
    {
        indexed_min = glm::min(indexed_min, bounds[i].min);
        indexed_max = glm::max(indexed_max, bounds[i].max);
    }

    // Cell size: two constraints that pull in opposite directions, and the useful size
    // is the larger of them.
    //
    //  * Too small and every instance spans several cells: the grid fills with
    //    duplicates of the same objects and the coarse test rejects nothing.
    //  * Too large and a cell holds so much that rejecting one barely helps.
    //
    // The first is a property of the objects (a cell should be several times the typical
    // instance) and the second of the content (a cell should hold on the order of
    // kTargetPerChunk instances). Deriving both from the content keeps one rule valid
    // for a 30-unit scene and a 3000-unit one.
    constexpr float kTargetPerChunk = 512.0f;
    std::vector<float> indexed_extents;
    indexed_extents.reserve(indexed.size());
    for (uint32_t i : indexed)
    {
        indexed_extents.push_back(extents[i]);
    }
    std::sort(indexed_extents.begin(), indexed_extents.end());
    // The 75th percentile rather than the median: sizing by the median lets the larger
    // half of the instances span cells.
    const float typical_extent = indexed_extents[(indexed_extents.size() * 3) / 4];
    const glm::vec3 indexed_extent = indexed_max - indexed_min;
    const float indexed_span = std::max(indexed_extent.x, std::max(indexed_extent.y, indexed_extent.z));
    const float cells_target = std::max(1.0f, static_cast<float>(indexed.size()) / kTargetPerChunk);
    chunk_size_ = std::max(typical_extent * 3.0f, indexed_span / std::cbrt(cells_target));

    const auto cell_of = [](float value, float size) { return static_cast<int32_t>(std::floor(value / size)); };
    const glm::ivec3 min_cell(cell_of(indexed_min.x, chunk_size_), cell_of(indexed_min.y, chunk_size_),
                              cell_of(indexed_min.z, chunk_size_));
    const glm::ivec3 max_cell(cell_of(indexed_max.x, chunk_size_), cell_of(indexed_max.y, chunk_size_),
                              cell_of(indexed_max.z, chunk_size_));
    chunk_grid_ = max_cell - min_cell + glm::ivec3(1);

    // A dense grid would allocate cells^3; the scene occupies a slab of it, so only the
    // cells that received something are materialized.
    //
    // The key packs the three cell coordinates into one integer. It must be a *bijection*
    // over the coordinate range: the obvious `(x * span + y) * span + z` is not, because
    // cell coordinates are signed (a scene centred on the origin starts at -1) and a
    // negative digit carries into the next one -- `(-1,0,-1)` and `(-1,-1,span-1)` produce
    // the same key, silently merging two cells into one whose bounds do not match either.
    // 21 bits per axis is a documented bound, not an arbitrary one.
    constexpr int32_t kCellBits = 21;
    constexpr int32_t kCellBias = 1 << (kCellBits - 1);
    constexpr int32_t kCellLimit = kCellBias - 1;
    const auto cell_key = [kCellLimit](int32_t x, int32_t y, int32_t z)
    {
        const int64_t cx = static_cast<int64_t>(std::clamp(x, -kCellBias, kCellLimit)) + kCellBias;
        const int64_t cy = static_cast<int64_t>(std::clamp(y, -kCellBias, kCellLimit)) + kCellBias;
        const int64_t cz = static_cast<int64_t>(std::clamp(z, -kCellBias, kCellLimit)) + kCellBias;
        return (cx << (2 * kCellBits)) | (cy << kCellBits) | cz;
    };
    std::unordered_map<int64_t, uint32_t> cell_to_chunk;

    for (uint32_t i : indexed)
    {
        const RuntimeInstance& instance = instances_[i];
        // An instance registers in exactly one cell: the one holding its centre. The
        // conservative alternative -- registering in every cell the instance overlaps --
        // is what stage 3 did, and it is the right thing for a *culling* structure
        // (never miss something visible), but it breaks the correspondence "instance ->
        // one chunk" that the GPU-side coarse test needs to skip an instance with a
        // single lookup.
        //
        // Registering by centre is safe here because a cell's bounds are the union of
        // its members' bounds, so an instance's own box always lies inside the bounds of
        // the cell holding its centre. The coarse test therefore never rejects an
        // instance whose centre cell is visible.
        const glm::vec3 center = 0.5f * (bounds[i].min + bounds[i].max);
        const glm::ivec3 cell(cell_of(center.x, chunk_size_), cell_of(center.y, chunk_size_),
                              cell_of(center.z, chunk_size_));
        const int64_t key = cell_key(cell.x, cell.y, cell.z);
        auto found = cell_to_chunk.find(key);
        if (found == cell_to_chunk.end())
        {
            Chunk chunk{};
            chunk.bounds_min = glm::vec3(std::numeric_limits<float>::max());
            chunk.bounds_max = glm::vec3(std::numeric_limits<float>::lowest());
            chunk.cell_x = cell.x;
            chunk.cell_y = cell.y;
            chunk.cell_z = cell.z;
            chunks_.push_back(chunk);
            found = cell_to_chunk.emplace(key, static_cast<uint32_t>(chunks_.size()) - 1).first;
        }
        Chunk& chunk = chunks_[found->second];
        chunk.bounds_min = glm::min(chunk.bounds_min, bounds[i].min);
        chunk.bounds_max = glm::max(chunk.bounds_max, bounds[i].max);
        // Storage slots, not content indices: a chunk is a statement about where things
        // are in the runtime list, and that list is in storage order. Storing content
        // indices here meant every reader had to apply the mapping, and the reader that
        // forgot read a different instance.
        (instance.is_static ? chunk.static_instances : chunk.dynamic_instances).push_back(i);
    }

    // Instance slot -> chunk, so a cull invocation can find the cell it belongs to in
    // one lookup rather than by searching the chunk lists.
    instance_chunk_.assign(instances_.size(), UINT32_MAX);
    for (uint32_t chunk_index = 0; chunk_index < static_cast<uint32_t>(chunks_.size()); ++chunk_index)
    {
        const Chunk& chunk = chunks_[chunk_index];
        for (uint32_t slot : chunk.static_instances)
        {
            instance_chunk_[slot] = chunk_index;
        }
        for (uint32_t slot : chunk.dynamic_instances)
        {
            instance_chunk_[slot] = chunk_index;
        }
    }
}

std::string SceneManager::chunk_histogram() const
{
    if (chunks_.empty())
    {
        return "no chunks";
    }

    size_t total = 0;
    size_t largest = 0;
    size_t smallest = std::numeric_limits<size_t>::max();
    size_t dynamic_total = 0;
    for (const Chunk& chunk : chunks_)
    {
        const size_t count = chunk.instance_count();
        total += count;
        largest = std::max(largest, count);
        smallest = std::min(smallest, count);
        dynamic_total += chunk.dynamic_instances.size();
    }
    const float mean = static_cast<float>(total) / static_cast<float>(chunks_.size());

    // Occupancy against the grid the scene's extent implies. A split where everything
    // lands in one cell is no split at all, which is what this catches.
    const size_t grid_cells =
        static_cast<size_t>(chunk_grid_.x) * static_cast<size_t>(chunk_grid_.y) * static_cast<size_t>(chunk_grid_.z);
    const float occupancy = grid_cells > 0 ? static_cast<float>(chunks_.size()) / static_cast<float>(grid_cells) : 0.0f;

    // Eight buckets from smallest to largest, so the shape of the distribution is
    // visible rather than only its extremes.
    constexpr size_t kBuckets = 8;
    std::array<size_t, kBuckets> buckets{};
    const size_t span = std::max<size_t>(1, largest - smallest + 1);
    for (const Chunk& chunk : chunks_)
    {
        const size_t index = std::min<size_t>(kBuckets - 1, ((chunk.instance_count() - smallest) * kBuckets) / span);
        ++buckets[index];
    }
    std::string histogram;
    for (size_t i = 0; i < kBuckets; ++i)
    {
        histogram += std::to_string(buckets[i]);
        if (i + 1 < kBuckets)
        {
            histogram += ",";
        }
    }

    char buffer[320];
    std::snprintf(buffer, sizeof(buffer),
                  "chunks=%zu grid=%dx%dx%d occupancy=%.2f per_chunk min=%zu mean=%.1f max=%zu dynamic=%zu "
                  "histogram=[%s]",
                  chunks_.size(), chunk_grid_.x, chunk_grid_.y, chunk_grid_.z, static_cast<double>(occupancy), smallest,
                  static_cast<double>(mean), largest, dynamic_total, histogram.c_str());
    return buffer;
}

} // namespace vkengine
