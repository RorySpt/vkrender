#include "scene/scene_data.hpp"

#include <cmath>
#include <cstdio>

namespace vkengine
{

namespace
{

    // A malformed scene can have an error on every one of 50000 instances. Reporting
    // all of them costs more than the validation saves, so the list is capped and the
    // tail is summarized.
    constexpr size_t kMaxReportedErrors = 24;

    bool is_finite(const glm::vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

    bool is_finite(const glm::quat& q)
    {
        return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
    }

    std::string at(const char* what, size_t index)
    {
        char buffer[128];
        std::snprintf(buffer, sizeof(buffer), "%s[%zu]", what, index);
        return buffer;
    }

    class ErrorSink
    {
    public:
        void add(std::string message)
        {
            ++total_;
            if (errors_.size() < kMaxReportedErrors)
            {
                errors_.push_back(std::move(message));
            }
        }

        SceneValidationResult finish()
        {
            SceneValidationResult result;
            result.errors = std::move(errors_);
            if (total_ > result.errors.size())
            {
                char buffer[96];
                std::snprintf(buffer, sizeof(buffer), "... and %zu more error(s)", total_ - result.errors.size());
                result.errors.emplace_back(buffer);
            }
            return result;
        }

    private:
        std::vector<std::string> errors_;
        size_t total_ = 0;
    };

} // namespace

SceneValidationResult validate_scene_data(const SceneData& scene)
{
    ErrorSink sink;

    if (scene.meshes.empty())
    {
        sink.add("scene has no meshes");
    }
    if (scene.materials.empty())
    {
        sink.add("scene has no materials");
    }

    for (size_t i = 0; i < scene.meshes.size(); ++i)
    {
        const MeshDesc& mesh = scene.meshes[i];
        if (!is_finite(mesh.bounds_center))
        {
            sink.add(at("meshes", i) + ": bounds_center is not finite");
        }
        if (!std::isfinite(mesh.bounds_radius) || mesh.bounds_radius <= 0.0f)
        {
            sink.add(at("meshes", i) + ": bounds_radius must be finite and positive, got " +
                     std::to_string(mesh.bounds_radius));
        }
        // A model path names the glTF a primitive comes from, and only a Model mesh has one. Empty
        // is legal and means the built-in model.
        if (mesh.source != MeshDesc::Source::Model && !mesh.model_path.empty())
        {
            sink.add(at("meshes", i) + ": a model path is only meaningful for a model mesh");
        }
    }

    for (size_t i = 0; i < scene.materials.size(); ++i)
    {
        const MaterialDesc& material = scene.materials[i];
        if (!is_finite(glm::vec3(material.base_color)))
        {
            sink.add(at("materials", i) + ": base_color is not finite");
        }
        if (!std::isfinite(material.metallic) || material.metallic < 0.0f || material.metallic > 1.0f)
        {
            sink.add(at("materials", i) + ": metallic must be in [0, 1], got " + std::to_string(material.metallic));
        }
        if (!std::isfinite(material.roughness) || material.roughness < 0.0f || material.roughness > 1.0f)
        {
            sink.add(at("materials", i) + ": roughness must be in [0, 1], got " + std::to_string(material.roughness));
        }
        if (!std::isfinite(material.emissive) || material.emissive < 0.0f)
        {
            sink.add(at("materials", i) + ": emissive must be finite and non-negative");
        }
        switch (material.alpha_mode)
        {
            case AlphaMode::Opaque:
            case AlphaMode::Mask:
            case AlphaMode::Blend:
                break;
            default:
                sink.add(at("materials", i) + ": alpha_mode is not a known mode");
                break;
        }
        if (!std::isfinite(material.alpha_cutoff) || material.alpha_cutoff < 0.0f || material.alpha_cutoff > 1.0f)
        {
            sink.add(at("materials", i) + ": alpha_cutoff must be in [0, 1], got " +
                     std::to_string(material.alpha_cutoff));
        }
        const TextureRef& ref = material.base_color_texture;
        const std::string name = at("materials", i) + ".base_color_texture";
        if (ref.source == TextureRef::Source::File && ref.path.empty())
        {
            sink.add(name + ": File source requires a path");
        }
        // The path is meaningful for two sources: where a File texture lives, and which glTF a
        // Model texture comes from. A Procedural one has neither.
        if (ref.source == TextureRef::Source::Procedural && !ref.path.empty())
        {
            sink.add(name + ": a procedural texture is named by its pattern, not by a path");
        }
    }

    for (size_t i = 0; i < scene.instances.size(); ++i)
    {
        const InstanceDesc& instance = scene.instances[i];
        const std::string name = at("instances", i);

        if (instance.mesh >= scene.meshes.size())
        {
            sink.add(name + ": mesh index " + std::to_string(instance.mesh) + " is out of range (" +
                     std::to_string(scene.meshes.size()) + " meshes)");
        }
        if (instance.material >= scene.materials.size())
        {
            sink.add(name + ": material index " + std::to_string(instance.material) + " is out of range (" +
                     std::to_string(scene.materials.size()) + " materials)");
        }
        if (instance.parent != InstanceDesc::kNoParent && instance.parent >= scene.instances.size())
        {
            sink.add(name + ": parent index " + std::to_string(instance.parent) + " is out of range");
        }
        if (instance.parent == i)
        {
            sink.add(name + ": parent refers to itself");
        }
        if (!is_finite(instance.position))
        {
            sink.add(name + ": position is not finite");
        }
        if (!is_finite(instance.rotation))
        {
            sink.add(name + ": rotation is not finite");
        }
        else
        {
            // A denormalized quaternion silently scales the instance, which then
            // shows up as a culling mismatch rather than as a transform bug.
            const float length = glm::length(instance.rotation);
            if (std::abs(length - 1.0f) > 0.01f)
            {
                sink.add(name + ": rotation is not normalized (length " + std::to_string(length) + ")");
            }
        }
        if (!is_finite(instance.scale))
        {
            sink.add(name + ": scale is not finite");
        }
        else if (instance.scale.x == 0.0f || instance.scale.y == 0.0f || instance.scale.z == 0.0f)
        {
            // A zero axis collapses the instance to a plane; its bounding sphere
            // would then be inconsistent with the geometry it encloses.
            sink.add(name + ": scale has a zero component");
        }
    }

    for (size_t i = 0; i < scene.motions.size(); ++i)
    {
        const MotionDesc& motion = scene.motions[i];
        const std::string name = at("motions", i);

        if (motion.instance >= scene.instances.size())
        {
            sink.add(name + ": instance index " + std::to_string(motion.instance) + " is out of range (" +
                     std::to_string(scene.instances.size()) + " instances)");
            continue;
        }
        if (!is_finite(motion.axis) || glm::length(motion.axis) <= 0.0f)
        {
            sink.add(name + ": axis must be finite and non-zero");
        }
        if (!is_finite(motion.origin))
        {
            sink.add(name + ": origin is not finite");
        }
        if (!std::isfinite(motion.radians_per_second))
        {
            sink.add(name + ": radians_per_second is not finite");
        }
        // A driven instance cannot be baked into a static buffer, so the two fields
        // must agree. This is the invariant that lets the storage decision trust
        // `is_static` alone.
        if (scene.instances[motion.instance].is_static)
        {
            sink.add(name + ": drives instances[" + std::to_string(motion.instance) + "], which is marked static");
        }
    }

    // The converse of the check above: an instance marked dynamic that nothing
    // drives would be re-uploaded every frame for no reason. It costs nothing to
    // catch here and it is exactly the kind of tag that drifts once a scene is
    // hand-edited.
    std::vector<bool> driven(scene.instances.size(), false);
    for (const MotionDesc& motion : scene.motions)
    {
        if (motion.instance < driven.size())
        {
            driven[motion.instance] = true;
        }
    }
    for (size_t i = 0; i < scene.instances.size(); ++i)
    {
        if (!scene.instances[i].is_static && !driven[i])
        {
            sink.add(at("instances", i) + ": marked dynamic, but no motion drives it");
        }
    }

    return sink.finish();
}

} // namespace vkengine
