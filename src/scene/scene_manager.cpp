#include "scene/scene_manager.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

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

// The renderer's mesh record index for a mesh, matching the order its mesh table is
// built in: the built-in cube, the built-in ground plane, then every other mesh in
// declaration order.
uint32_t mesh_record_id(const MeshDesc& mesh, uint32_t ordinal)
{
    switch (mesh.source)
    {
    case MeshDesc::Source::BuiltinCube:
        return 0;
    case MeshDesc::Source::BuiltinGroundPlane:
        return 1;
    case MeshDesc::Source::Model:
        // The model's primitives follow the two built-ins.
        return 2 + ordinal;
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
    runtime.material_params = glm::vec4(material.normal_strength, 0.0f, 0.0f, 0.0f);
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
    instances_.reserve(data.instances.size());
    drivers_.reserve(data.motions.size());

    for (const InstanceDesc& instance : data.instances)
    {
        instances_.push_back(
            make_runtime(meshes_[instance.mesh], materials_[instance.material], instance,
                         material_slots[instance.material]));
    }

    for (const MotionDesc& motion : data.motions)
    {
        Driver driver{};
        driver.instance = motion.instance;
        driver.base = compose(data.instances[motion.instance]);
        driver.axis = motion.axis;
        driver.origin = motion.origin;
        driver.radians_per_second = motion.radians_per_second;
        drivers_.push_back(driver);
    }

    // Driven instances start from their base transform, so a scene queried before the
    // first update() is still correct.
    update(0.0f);
    return true;
}

uint32_t SceneManager::add_streamed_instance(const MeshDesc& mesh, const MaterialDesc& material,
                                            const InstanceDesc& instance, const TextureResolver& resolve)
{
    meshes_.push_back(mesh);
    materials_.push_back(material);

    // The instance's own indices have to be rewritten onto the entries just appended,
    // since the caller describes the mesh and material by value rather than by index.
    InstanceDesc local = instance;
    local.mesh = static_cast<uint32_t>(meshes_.size()) - 1;
    local.material = static_cast<uint32_t>(materials_.size()) - 1;

    const int32_t slot = resolve ? resolve(material.base_color_texture) : -1;
    // A streamed instance orbits the scene centre, which is what the handwritten
    // renderer did when it injected asynchronously loaded geometry.
    instances_.push_back(make_runtime(meshes_.back(), materials_.back(), local, slot));
    drivers_.push_back({static_cast<uint32_t>(instances_.size()) - 1, instances_.back().transform,
                        glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(0.0f), kOrbitRadiansPerSecond});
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

} // namespace vkengine
