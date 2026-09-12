#include "scene/scene_builder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <utility>

namespace vkengine
{

namespace
{

    // ---------------------------------------------------------------------------
    // Deterministic pseudo-randomness. A hash of the index, not a stateful PRNG, so
    // the layout for a given object count is reproducible and unaffected by the order
    // in which the instances are generated.
    // ---------------------------------------------------------------------------

    float hash01(uint32_t i, uint32_t salt)
    {
        uint32_t x = i * 2654435761u + salt * 40503u;
        x ^= x >> 15;
        x *= 2246822519u;
        x ^= x >> 13;
        return static_cast<float>(x & 0xFFFFFFu) / 16777216.0f;
    }

    constexpr float kPi = 3.14159265f;

    // Built-in mesh records every builder needs: both scenes address the cube as mesh 0
    // and the ground plane as mesh 1.
    void add_builtin_meshes(SceneData& scene, const SceneContentInfo& content)
    {
        MeshDesc cube{};
        cube.source = MeshDesc::Source::BuiltinCube;
        cube.bounds_radius = 0.866f; // half-diagonal of the unit cube
        scene.meshes.push_back(cube);

        MeshDesc plane{};
        plane.source = MeshDesc::Source::BuiltinGroundPlane;
        plane.bounds_radius = 22.0f; // half-diagonal of the 30x30 plane
        scene.meshes.push_back(plane);

        // One record per primitive per model, in the order the renderer builds its own table --
        // this list's order *is* the mesh id, so a model that is listed second must come second
        // here too.
        for (const SceneContentInfo::Model& model : content.models)
        {
            for (uint32_t i = 0; i < model.meshes; ++i)
            {
                MeshDesc mesh{};
                mesh.source = MeshDesc::Source::Model;
                mesh.model_path = model.path;
                mesh.model_mesh = i;
                // The builder does not measure geometry; the loader's own bounds are
                // authoritative and are not part of the content.
                mesh.bounds_radius = 1.0f;
                scene.meshes.push_back(mesh);
            }
        }
    }

    uint32_t add_material(SceneData& scene, const glm::vec4& base_color, float metallic, float roughness,
                          float normal_strength, float emissive, bool has_alpha, const TextureRef& base_color_texture)
    {
        MaterialDesc material{};
        material.base_color = base_color;
        material.metallic = metallic;
        material.roughness = roughness;
        material.normal_strength = normal_strength;
        material.emissive = emissive;
        material.has_alpha = has_alpha;
        material.base_color_texture = base_color_texture;
        scene.materials.push_back(material);
        return static_cast<uint32_t>(scene.materials.size()) - 1;
    }

    uint32_t add_instance(SceneData& scene, uint32_t mesh, uint32_t material, const glm::vec3& position,
                          const glm::quat& rotation, const glm::vec3& scale, bool is_static)
    {
        InstanceDesc instance{};
        instance.mesh = mesh;
        instance.material = material;
        instance.position = position;
        instance.rotation = rotation;
        instance.scale = scale;
        instance.is_static = is_static;
        scene.instances.push_back(instance);
        return static_cast<uint32_t>(scene.instances.size()) - 1;
    }

    void add_light(SceneData& scene, const glm::vec3& position, float radius, const glm::vec3& color, float intensity)
    {
        LightDesc light{};
        light.type = LightDesc::Type::Point;
        light.position = position;
        light.radius = radius;
        light.color = glm::vec4(color, 1.0f);
        light.intensity = intensity;
        scene.lights.push_back(light);
    }

    // ---------------------------------------------------------------------------
    // Comparison helpers for the equivalence check
    // ---------------------------------------------------------------------------

    constexpr float kRelativeTolerance = 1e-5f;
    constexpr size_t kMaxDifferences = 24;

    class CompareSink
    {
    public:
        CompareSink(std::vector<std::string>& differences, float& max_deviation)
            : differences_(differences), max_deviation_(max_deviation)
        {
        }

        void float_field(const std::string& where, const char* field, float expected, float actual)
        {
            ++comparisons_;
            const float magnitude = std::max(1.0f, std::abs(expected));
            const float deviation = std::abs(expected - actual) / magnitude;
            max_deviation_ = std::max(max_deviation_, deviation);
            if (deviation > kRelativeTolerance)
            {
                report(where + "." + field + ": expected " + format(expected) + ", got " + format(actual));
            }
        }

        void int_field(const std::string& where, const char* field, long long expected, long long actual)
        {
            ++comparisons_;
            if (expected != actual)
            {
                report(where + "." + field + ": expected " + std::to_string(expected) + ", got " +
                       std::to_string(actual));
            }
        }

        void matrix_field(const std::string& where, const char* field, const glm::mat4& expected,
                          const glm::mat4& actual)
        {
            for (int column = 0; column < 4; ++column)
            {
                for (int row = 0; row < 4; ++row)
                {
                    char label[40];
                    std::snprintf(label, sizeof(label), "%s[%d][%d]", field, column, row);
                    float_field(where, label, expected[column][row], actual[column][row]);
                }
            }
        }

        void vec4_field(const std::string& where, const char* field, const glm::vec4& expected, const glm::vec4& actual)
        {
            for (int i = 0; i < 4; ++i)
            {
                char label[40];
                std::snprintf(label, sizeof(label), "%s[%d]", field, i);
                float_field(where, label, expected[i], actual[i]);
            }
        }

        void vec3_field(const std::string& where, const char* field, const glm::vec3& expected, const glm::vec3& actual)
        {
            for (int i = 0; i < 3; ++i)
            {
                char label[40];
                std::snprintf(label, sizeof(label), "%s[%d]", field, i);
                float_field(where, label, expected[i], actual[i]);
            }
        }

        size_t comparisons() const { return comparisons_; }

    private:
        static std::string format(float value)
        {
            char buffer[32];
            std::snprintf(buffer, sizeof(buffer), "%.9g", static_cast<double>(value));
            return buffer;
        }

        void report(std::string message)
        {
            if (differences_.size() < kMaxDifferences)
            {
                differences_.push_back(std::move(message));
            }
        }

        std::vector<std::string>& differences_;
        float& max_deviation_;
        size_t comparisons_ = 0;
    };

    std::string instance_name(size_t index) { return "instances[" + std::to_string(index) + "]"; }

    // Resolves an IR texture reference to the legacy bindless slot, which is the one
    // value that is expected to differ in representation rather than in meaning.
    // Procedural textures occupy slots [0, procedural_textures) and model textures
    // follow, because the renderer writes both into one descriptor array in that
    // order. If that layout changes, this function changes with it and nothing in the
    // content does.
    int32_t legacy_texture_slot(const SceneContentInfo& content, const TextureRef& ref, std::string& error)
    {
        switch (ref.source)
        {
            case TextureRef::Source::Procedural:
                if (ref.index >= content.procedural_textures)
                {
                    error = "procedural texture " + std::to_string(ref.index) + " is out of range (" +
                        std::to_string(content.procedural_textures) + " available)";
                    return -1;
                }
                return static_cast<int32_t>(ref.index);
            case TextureRef::Source::Model:
            {
                const SceneContentInfo::Model* model =
                    ref.path.empty() ? content.builtin_model() : content.find_model(ref.path);
                if (model == nullptr)
                {
                    error = "no model '" + ref.path +
                        "' is supplied by this scene (name one of the loaded glTF files, or leave the path empty "
                        "for the built-in model)";
                    return -1;
                }
                if (ref.index >= model->textures.size())
                {
                    error = "texture " + std::to_string(ref.index) + " of model '" + model->path +
                        "' is out of range (" + std::to_string(model->textures.size()) + " available)";
                    return -1;
                }
                // Model textures follow the procedural set, one model's block after another in
                // the order the list gives them.
                uint32_t base = content.procedural_textures;
                for (const SceneContentInfo::Model& previous : content.models)
                {
                    if (&previous == model)
                    {
                        break;
                    }
                    base += static_cast<uint32_t>(previous.textures.size());
                }
                return static_cast<int32_t>(base + ref.index);
            }
            case TextureRef::Source::File:
                error = "File texture '" + ref.path + "' has no legacy slot";
                return -1;
        }
        error = "unknown texture source";
        return -1;
    }

} // namespace

// The rate at which an instance orbits the scene centre lives in scene_data.hpp:
// the runtime needs the same value, and a builder with its own copy would animate
// the same scene differently from the runtime that plays it back.

// Texture references are named by kind, so the scene bodies stay readable and a
// literal index cannot silently mean a different texture after an edit. Declared in
// the header because the streaming path in the renderer builds references too.
TextureRef procedural_ref(uint32_t kind)
{
    TextureRef ref{};
    ref.source = TextureRef::Source::Procedural;
    ref.index = kind;
    return ref;
}

TextureRef model_texture_ref(const std::string& model_path, uint32_t slot)
{
    TextureRef ref{};
    ref.source = TextureRef::Source::Model;
    ref.index = slot;
    ref.path = model_path;
    return ref;
}

TextureRef model_texture_ref(uint32_t slot) { return model_texture_ref(std::string(), slot); }

// ---------------------------------------------------------------------------
// Demo scene
// ---------------------------------------------------------------------------

SceneData build_demo_scene_data(const SceneContentInfo& content)
{
    SceneData scene;
    add_builtin_meshes(scene, content);

    const uint32_t cube = 0;
    const uint32_t ground_plane = 1;
    const uint32_t model = 2;

    // Texture references, named by the slot the backend generates; the renderer
    // decides where each one lands, and there is no intermediate table index that can
    // drift out of step with the slot id.
    //
    // The two shared references are worth reading against their names, because the
    // handwritten scene's variable names did not describe what it bound them to:
    // `neutral_texture` held slot 0 (the checkerboard) and was used by the crown, the
    // glass and the light markers; `sphere_tex` was the model's base-colour map and
    // was used by the hero and the second swatch. Both bindings are reproduced here.
    // Which texture each surface *should* use is a content question for stage 1, not
    // something to change while porting the definition.
    const TextureRef checker = procedural_ref(ProceduralTexture::Checker);
    const TextureRef stripes = procedural_ref(ProceduralTexture::Stripes);
    const TextureRef rings = procedural_ref(ProceduralTexture::Rings);
    const TextureRef noise = procedural_ref(ProceduralTexture::Noise);
    const TextureRef ground = procedural_ref(ProceduralTexture::Ground);
    const TextureRef neutral = procedural_ref(ProceduralTexture::Checker);
    // The hero's and the second swatch's texture, from the built-in model's own set. Falls back to
    // the neutral albedo so every reference resolves even for a model without a base-colour map.
    const SceneContentInfo::Model* sphere_model = content.builtin_model();
    const bool has_model_base_color = sphere_model != nullptr && sphere_model->base_color_texture >= 0 &&
        static_cast<size_t>(sphere_model->base_color_texture) < sphere_model->textures.size();
    const TextureRef sphere_texture = has_model_base_color
        ? model_texture_ref(sphere_model->path, static_cast<uint32_t>(sphere_model->base_color_texture))
        : procedural_ref(ProceduralTexture::Neutral);

    enum class Span
    {
        None,
        Spin,
        Orbit,
    };

    // Instances are appended in the same order the handwritten scene used, and the
    // three spans replace its `group` field. Nesting the instance in its motion
    // means a driven instance is dynamic by construction, which is what stops
    // `is_static` from ever being set by hand.
    const auto add = [&](Span span, uint32_t mesh, const glm::vec3& position, const glm::vec3& scale, uint32_t material)
    {
        const uint32_t index =
            add_instance(scene, mesh, material, position, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), scale, span == Span::None);
        if (span != Span::None)
        {
            scene.motions.push_back({index, glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(0.0f),
                                     span == Span::Spin ? 0.22f : kOrbitRadiansPerSecond});
        }
        return index;
    };

    // A real floor mesh anchors the scene and makes contact shadows / SSAO easy to
    // read. Its mesh slot is stable even after asynchronous geometry arrives.
    add(Span::None, ground_plane, glm::vec3(0.0f), glm::vec3(1.0f),
        add_material(scene, glm::vec4(0.78f, 0.75f, 0.70f, 1.0f), 0.0f, 0.92f, 1.0f, 0.0f, false, ground));

    // Layered central plinth. Broad, low-frequency forms give the hero object a
    // silhouette and provide clean surfaces for AO, contact shadows and bloom.
    add(Span::None, cube, {0.0f, 0.25f, 0.0f}, {7.2f, 0.50f, 5.8f},
        add_material(scene, {0.30f, 0.32f, 0.35f, 1.0f}, 0.45f, 0.38f, 1.0f, 0.0f, false, noise));
    add(Span::None, cube, {0.0f, 0.62f, 0.0f}, {5.1f, 0.24f, 4.0f},
        add_material(scene, {0.50f, 0.46f, 0.40f, 1.0f}, 0.12f, 0.48f, 1.0f, 0.0f, false, rings));
    add(Span::None, cube, {0.0f, 1.25f, 0.0f}, {1.55f, 1.02f, 1.55f},
        add_material(scene, {0.22f, 0.24f, 0.27f, 1.0f}, 0.82f, 0.20f, 1.0f, 0.0f, false, noise));

    // Hero: textured, highly metallic and slowly spinning in place so the
    // environment reflection and temporal stability remain visible.
    add(Span::Spin, model, {0.0f, 3.45f, 0.0f}, {1.75f, 1.75f, 1.75f},
        add_material(scene, {1.0f, 0.76f, 0.32f, 1.0f}, 0.72f, 0.22f, 0.0f, 0.0f, false, sphere_texture));

    // A restrained orbiting crown provides controlled motion for TAA/motion vectors
    // without making the whole environment rotate.
    constexpr int crown_count = 10;
    for (int i = 0; i < crown_count; ++i)
    {
        const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(crown_count);
        add(Span::Orbit, model, {std::cos(a) * 3.15f, 3.45f + std::sin(a * 2.0f) * 0.42f, std::sin(a) * 3.15f},
            glm::vec3(0.22f),
            add_material(scene, {0.92f, 0.61f, 0.24f, 1.0f}, 0.88f, 0.16f, 0.0f, 0.0f, false, neutral));
    }

    // Six foreground material studies: the left half is dielectric, the right half
    // metallic, while roughness increases toward the outer edges.
    const std::array<glm::vec3, 6> swatch_colors = {glm::vec3(0.75f, 0.27f, 0.18f), glm::vec3(0.84f, 0.58f, 0.24f),
                                                    glm::vec3(0.70f, 0.72f, 0.64f), glm::vec3(0.72f, 0.76f, 0.82f),
                                                    glm::vec3(0.32f, 0.56f, 0.68f), glm::vec3(0.18f, 0.32f, 0.48f)};
    for (int i = 0; i < 6; ++i)
    {
        const float x = (static_cast<float>(i) - 2.5f) * 2.75f;
        add(Span::None, cube, {x, 0.28f, 5.15f}, {1.55f, 0.55f, 1.55f},
            add_material(scene, {0.24f, 0.25f, 0.27f, 1.0f}, 0.15f, 0.52f, 1.0f, 0.0f, false, noise));
        const float roughness = 0.10f + 0.16f * static_cast<float>(i % 3);
        const TextureRef swatch_texture =
            (i == 2) ? sphere_texture : ((i % 3 == 0) ? checker : ((i % 3 == 1) ? stripes : rings));
        add(Span::None, model, {x, 1.40f, 5.15f}, glm::vec3(0.82f),
            add_material(scene, glm::vec4(swatch_colors[i], 1.0f), i >= 3 ? 0.95f : 0.02f, roughness, 0.0f, 0.0f, false,
                         swatch_texture));
    }

    // Architectural backdrop: an asymmetric height rhythm frames the hero, catches
    // the cascaded shadows and separates the warm/cool accent lighting.
    const std::array<float, 7> fin_heights = {3.2f, 4.5f, 5.7f, 6.4f, 5.7f, 4.5f, 3.2f};
    for (int i = 0; i < 7; ++i)
    {
        const float height = fin_heights[i];
        const float x = (static_cast<float>(i) - 3.0f) * 2.75f;
        add(Span::None, cube, {x, height * 0.5f, -7.4f}, {0.34f, height, 1.05f},
            add_material(scene, {0.31f + i * 0.018f, 0.34f + i * 0.012f, 0.38f + i * 0.010f, 1.0f}, 0.22f, 0.56f, 1.0f,
                         0.0f, false, noise));
    }
    add(Span::None, cube, {0.0f, 6.55f, -7.4f}, {9.1f, 0.26f, 1.05f},
        add_material(scene, {0.28f, 0.30f, 0.34f, 1.0f}, 0.35f, 0.40f, 1.0f, 0.0f, false, noise));
    add(Span::None, cube, {-9.2f, 2.35f, -1.8f}, {0.85f, 4.7f, 6.2f},
        add_material(scene, {0.36f, 0.33f, 0.30f, 1.0f}, 0.08f, 0.68f, 1.0f, 0.0f, false, rings));
    add(Span::None, cube, {9.2f, 2.35f, -1.8f}, {0.85f, 4.7f, 6.2f},
        add_material(scene, {0.27f, 0.32f, 0.38f, 1.0f}, 0.35f, 0.42f, 1.0f, 0.0f, false, stripes));

    // Three translucent accent volumes exercise sorted alpha blending while staying
    // away from the hero silhouette.
    const std::array<glm::vec3, 3> glass_positions = {glm::vec3(-5.2f, 3.6f, 0.6f), glm::vec3(5.0f, 4.2f, -0.8f),
                                                      glm::vec3(-3.8f, 4.9f, -4.5f)};
    const std::array<glm::vec3, 3> glass_colors = {glm::vec3(0.22f, 0.70f, 0.92f), glm::vec3(1.0f, 0.42f, 0.20f),
                                                   glm::vec3(0.38f, 0.92f, 0.68f)};
    for (int i = 0; i < 3; ++i)
    {
        add(Span::None, model, glass_positions[i], glm::vec3(0.72f + i * 0.12f),
            add_material(scene, glm::vec4(glass_colors[i], 0.22f), 0.0f, 0.24f, 0.0f, 1.0f, true, neutral));
    }

    // Four visible key/fill/rim fixtures plus concealed architectural accents. The
    // latter retain enough overlap to make tiled-light culling meaningful.
    //
    // A visible fixture is two things: a light, and an instance that emits. The
    // handwritten scene derived the instance's emissive value from the light's
    // intensity, which stored one concept twice and made a material need to know
    // about a light to know how bright it was. They are separate here.
    const auto add_visible_light = [&](const glm::vec3& position, float radius, const glm::vec3& color, float intensity)
    {
        add_light(scene, position, radius, color, intensity);
        // Point-light intensity is in arbitrary scene units. The marker's radiance
        // is scaled so that relative fixture brightness survives the tone map.
        constexpr float kMarkerRadianceScale = 2.5f;
        const float radiance = std::max(2.0f, intensity * kMarkerRadianceScale);
        add(Span::None, model, position, glm::vec3(0.16f),
            add_material(scene, glm::vec4(color, 1.0f), 0.0f, 0.35f, 0.0f, radiance, false, neutral));
    };

    add_visible_light({-4.8f, 5.4f, 4.0f}, 9.0f, {1.0f, 0.58f, 0.24f}, 2.5f); // warm key
    add_visible_light({5.6f, 3.5f, 2.4f}, 8.0f, {0.28f, 0.52f, 1.0f}, 2.1f); // cool fill
    add_visible_light({0.0f, 5.3f, -5.8f}, 8.0f, {0.20f, 0.88f, 0.72f}, 2.0f); // teal rim
    add_visible_light({0.0f, 1.0f, 7.5f}, 6.0f, {1.0f, 0.78f, 0.48f}, 0.9f); // foreground kick

    for (int i = 0; i < 5; ++i)
    {
        const float x = (static_cast<float>(i) - 2.0f) * 3.5f;
        const glm::vec3 color = (i % 2 == 0) ? glm::vec3(0.22f, 0.58f, 1.0f) : glm::vec3(1.0f, 0.38f, 0.16f);
        add_light(scene, {x, 0.8f, -6.6f}, 3.8f, color, 0.50f);
    }

    constexpr int perimeter_lights = 12;
    for (int i = 0; i < perimeter_lights; ++i)
    {
        const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(perimeter_lights) + 0.12f;
        const glm::vec3 color = i % 2 == 0 ? glm::vec3(0.92f, 0.42f, 0.18f) : glm::vec3(0.18f, 0.46f, 0.92f);
        add_light(scene, {std::cos(a) * 12.0f, 0.34f, std::sin(a) * 12.0f}, 2.8f, color, 0.10f);
    }

    return scene;
}

// ---------------------------------------------------------------------------
// Stress scene
// ---------------------------------------------------------------------------

SceneData build_stress_scene_data(const SceneContentInfo& content, uint32_t object_count, uint32_t light_count)
{
    SceneData scene;
    add_builtin_meshes(scene, content);

    const uint32_t cube = 0;
    const uint32_t ground_plane = 1;
    const uint32_t model = 2;

    // Fixed composition, so two runs at the same count are comparable and each of
    // the four optimization directions this scene exists to justify has something
    // to measure:
    //   60% static  -> culling throughput, draw-call count, LOD
    //   20% orbit   -> motion vectors, TAA, per-frame object upload
    //   15% blend   -> the CPU transparent sort and the alpha pass
    //    5% large   -> geometry rasterization and cascade coverage
    // The large instances are few but each spans several cull views, which is what
    // stresses the multi-view culling the shadow pass relies on.
    constexpr float kStaticFraction = 0.60f;
    constexpr float kOrbitFraction = 0.20f;
    constexpr float kBlendFraction = 0.15f;

    const uint32_t static_count = static_cast<uint32_t>(kStaticFraction * object_count);
    const uint32_t orbit_count = static_cast<uint32_t>(kOrbitFraction * object_count);
    const uint32_t blend_count = static_cast<uint32_t>(kBlendFraction * object_count);

    // A square grid sized to hold the static subset; the whole spread is 30 units so
    // it sits inside the ground plane below.
    const uint32_t side = std::max(1u, static_cast<uint32_t>(std::sqrt(static_cast<float>(static_count))));

    // One shared mesh for the instanced majority. Using the model mesh when it has
    // one keeps a non-trivial mesh in play; otherwise the cube.
    const uint32_t instance_mesh = (content.model_meshes() == 0) ? cube : model;

    scene.instances.reserve(object_count + 1);
    scene.materials.reserve(object_count + 1);
    for (uint32_t i = 0; i < object_count; ++i)
    {
        InstanceDesc instance{};
        instance.mesh = instance_mesh;
        instance.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        instance.scale = glm::vec3(0.25f + 0.5f * hash01(i, 4));

        if (i < static_count)
        {
            const uint32_t gx = i % side;
            const uint32_t gz = i / side;
            instance.position = glm::vec3((static_cast<float>(gx) / static_cast<float>(side) - 0.5f) * 30.0f,
                                          0.4f + 0.6f * hash01(i, 5),
                                          (static_cast<float>(gz) / static_cast<float>(side) - 0.5f) * 30.0f);
            instance.is_static = true;
        }
        else if (i < static_count + orbit_count)
        {
            // Orbiting instances: these move every frame, so their motion vectors and
            // their per-frame ObjectData upload are real work rather than constants.
            const float angle = (static_cast<float>(i) / static_cast<float>(std::max(1u, orbit_count))) * 6.2831853f;
            const float radius = 5.0f + 8.0f * hash01(i, 6);
            instance.position =
                glm::vec3(std::cos(angle) * radius, 3.0f + 4.0f * hash01(i, 7), std::sin(angle) * radius);
            instance.scale = glm::vec3(0.35f);
            instance.is_static = false;
        }
        else if (i < static_count + orbit_count + blend_count)
        {
            // Transparent: these take the CPU sort path and the alpha pipeline. The
            // opacity belongs to the instance's material, which is built below.
            const float angle = hash01(i, 8) * 6.2831853f;
            const float radius = 2.0f + 11.0f * hash01(i, 9);
            instance.position =
                glm::vec3(std::cos(angle) * radius, 1.5f + 5.0f * hash01(i, 10), std::sin(angle) * radius);
            instance.scale = glm::vec3(0.6f);
            instance.is_static = true;
        }
        else
        {
            // A few large instances: each covers a wide screen area and spans several
            // cull views, which is the geometry-bound end of the spectrum.
            const float angle = hash01(i, 12) * 6.2831853f;
            instance.position = glm::vec3(std::cos(angle) * 6.0f, 2.5f, std::sin(angle) * 6.0f);
            instance.scale = glm::vec3(3.0f + 2.0f * hash01(i, 13));
            instance.is_static = true;
        }

        // Deterministic material variety: three colour families, so the fragment work
        // is not uniform across instances. Metallic and roughness are keyed on the
        // instance index, so almost every instance gets its own material -- the
        // handwritten scene stored these parameters inline on the object, and
        // sharing materials here would be a silent behaviour change.
        const float shade = 0.25f + 0.75f * hash01(i, 1);
        const glm::vec3 base = (i % 3 == 0) ? glm::vec3(0.85f, 0.35f, 0.25f)
            : (i % 3 == 1)                  ? glm::vec3(0.25f, 0.6f, 0.85f)
                                            : glm::vec3(0.8f, 0.75f, 0.3f);
        // The blend-instances are the ones in the blend span: that span is what makes
        // an instance's alpha less than one, and alpha is what the renderer uses to
        // classify an instance as transparent (`base_color.a < 1`). The material's
        // blend flag therefore follows the span rather than the material's own index.
        // The instance's texture rotation stays keyed on `i % 7` so that the fragment
        // work is not uniform, which is what the handwritten scene did.
        //
        // Stage 1 makes transparency a property of the material (the alpha mode belongs
        // there), at which point the span stops deciding it.
        const bool in_blend_span = i >= static_count + orbit_count && i < static_count + orbit_count + blend_count;
        const float alpha = in_blend_span ? 0.35f + 0.4f * hash01(i, 11) : 1.0f;
        const bool blended = alpha < 1.0f;
        instance.material = add_material(scene, glm::vec4(base * shade, alpha), hash01(i, 2),
                                         0.15f + 0.75f * hash01(i, 3), 0.0f, 0.0f, blended, procedural_ref(i % 7));

        scene.instances.push_back(instance);
        if (!instance.is_static)
        {
            scene.motions.push_back({static_cast<uint32_t>(scene.instances.size()) - 1, glm::vec3(0.0f, 1.0f, 0.0f),
                                     glm::vec3(0.0f), kOrbitRadiansPerSecond});
        }
    }

    // A ground plane so there is something for the shadows to land on; it also gives
    // the cascades a large receiver, which is where shadow artifacts surface.
    InstanceDesc ground{};
    ground.mesh = ground_plane;
    ground.material =
        add_material(scene, glm::vec4(0.55f, 0.55f, 0.58f, 1.0f), 0.0f, 0.9f, 0.0f, 0.0f, false, procedural_ref(4));
    ground.scale = glm::vec3(30.0f, 1.0f, 30.0f);
    ground.is_static = true;
    scene.instances.push_back(ground);

    // Lights: a ring of elevated sources. Count follows --stress-lights (0 keeps the
    // demo scene's 21) so the tiled-light path can be measured as it saturates.
    const uint32_t lights = (light_count == 0) ? 21u : light_count;
    for (uint32_t i = 0; i < lights; ++i)
    {
        const float angle = (static_cast<float>(i) / static_cast<float>(lights)) * 6.2831853f;
        const float radius = 4.0f + 9.0f * hash01(i, 20);
        add_light(scene, {std::cos(angle) * radius, 2.5f + 3.0f * hash01(i, 21), std::sin(angle) * radius},
                  3.0f + 2.0f * hash01(i, 22),
                  {0.5f + 0.5f * hash01(i, 23), 0.5f + 0.5f * hash01(i, 24), 0.5f + 0.5f * hash01(i, 25)}, 2.0f);
    }

    return scene;
}

// ---------------------------------------------------------------------------
// Equivalence check
// ---------------------------------------------------------------------------

namespace
{

    // The `group` field of the legacy representation, reconstructed from the IR. The
    // IR does not carry it: the span an instance sits in *is* the behaviour, and the
    // dynamic flag is derived from it.
    uint8_t legacy_group(const SceneData& scene, size_t index)
    {
        for (const MotionDesc& motion : scene.motions)
        {
            if (motion.instance != index)
            {
                continue;
            }
            // The demo scene's spin is authored as an exact 0.22 rad/s and its orbit as
            // the shared orbit rate. Nothing else is driven.
            return motion.radians_per_second == 0.22f ? 0 : 1;
        }
        return 2;
    }

} // namespace

SceneData build_hybrid_scene_data(const SceneContentInfo& content)
{
    SceneData scene;
    add_builtin_meshes(scene, content);

    // Six materials, one per feature the hybrid path has to get right. The point of this scene is
    // that each instance isolates something a wrong implementation would still render plausibly:
    // a masked material that never discards, a blended one that writes depth, an emitter that is
    // lit anyway, or a normal transformed by the model matrix instead of its inverse transpose all
    // produce an image; they just produce the wrong one.
    MaterialDesc ground{};
    ground.base_color = glm::vec4(0.40f, 0.39f, 0.37f, 1.0f);
    ground.roughness = 0.88f;
    ground.base_color_texture = procedural_ref(ProceduralTexture::Ground);
    scene.materials.push_back(ground);

    MaterialDesc opaque{};
    opaque.base_color = glm::vec4(0.82f, 0.80f, 0.76f, 1.0f);
    opaque.roughness = 0.32f;
    opaque.base_color_texture = procedural_ref(ProceduralTexture::Checker);
    scene.materials.push_back(opaque);

    // Alpha mask: the disc is cut out, and the same test runs in the G-Buffer, the depth prepass
    // and the shadow cascades. A mismatch between any two of those shows as a hole, or as a shadow
    // cast by something that is not drawn.
    MaterialDesc masked{};
    masked.base_color = glm::vec4(1.0f);
    masked.roughness = 0.55f;
    masked.alpha_mode = AlphaMode::Mask;
    masked.alpha_cutoff = 0.5f;
    masked.base_color_texture = procedural_ref(ProceduralTexture::AlphaMask);
    scene.materials.push_back(masked);

    // Alpha blend: never in the G-Buffer, never writing depth, and sorted back to front.
    MaterialDesc glass{};
    glass.base_color = glm::vec4(0.36f, 0.62f, 0.80f, 0.42f);
    glass.roughness = 0.10f;
    glass.alpha_mode = AlphaMode::Blend;
    scene.materials.push_back(glass);

    // An emitter is unlit at its own radiance: it must not darken with the scene's lighting, and
    // the ambient occlusion must not reach it either.
    MaterialDesc emitter{};
    emitter.base_color = glm::vec4(1.0f, 0.74f, 0.36f, 1.0f);
    emitter.emissive = 3.5f;
    scene.materials.push_back(emitter);

    // A normal map on a non-uniformly scaled instance. Scaling x and z by 0.55 and y by 2.4 while
    // transforming normals by the model matrix bends every normal away from its surface; the
    // inverse transpose is what keeps it perpendicular.
    MaterialDesc stretched{};
    stretched.base_color = glm::vec4(0.56f, 0.72f, 0.58f, 1.0f);
    stretched.roughness = 0.45f;
    stretched.normal_strength = 1.0f;
    stretched.base_color_texture = procedural_ref(ProceduralTexture::NormalMap);
    scene.materials.push_back(stretched);

    InstanceDesc floor_instance{};
    floor_instance.mesh = 1; // the ground plane
    floor_instance.material = 0;
    scene.instances.push_back(floor_instance);

    constexpr float kSpacing = 2.3f;
    for (uint32_t i = 0; i < 5; ++i)
    {
        InstanceDesc cube{};
        cube.mesh = 0;
        cube.material = 1 + i;
        cube.position = glm::vec3((static_cast<float>(i) - 2.0f) * kSpacing, 0.5f, 0.0f);
        if (i == 4)
        {
            cube.scale = glm::vec3(0.55f, 2.4f, 0.55f);
            cube.position.y = 1.2f;
        }
        scene.instances.push_back(cube);
    }

    // A transparent panel in front of the mask, so the compositing order is exercised rather than
    // just the transparent pipeline: the panel overlaps an opaque and a masked surface.
    InstanceDesc panel{};
    panel.mesh = 0;
    panel.material = 3;
    panel.position = glm::vec3(0.0f, 1.0f, 2.6f);
    panel.scale = glm::vec3(2.4f, 1.6f, 0.08f);
    scene.instances.push_back(panel);

    // Four point lights, placed so two of them overlap the panel's tiles: that overlap is what a
    // truncated tile list would drop, and the per-tile fallback is what keeps the image identical.
    for (uint32_t i = 0; i < 4; ++i)
    {
        LightDesc light{};
        light.type = LightDesc::Type::Point;
        const float angle = static_cast<float>(i) * (2.0f * 3.14159265f / 4.0f);
        light.position = glm::vec3(std::cos(angle) * 3.4f, 1.6f, 2.6f + std::sin(angle) * 1.6f);
        light.radius = 5.0f;
        light.color = glm::vec4(i % 2 == 0 ? 1.0f : 0.45f, i % 2 == 0 ? 0.55f : 0.85f, 1.0f, 1.0f);
        // Modest on purpose. The scene exists to be looked at and compared, and a light bright
        // enough to clip the HDR target hides exactly the shading differences it is there to show.
        light.intensity = 5.0f;
        scene.lights.push_back(light);
    }

    return scene;
}

SceneEquivalenceReport compare_scene_to_legacy(const SceneData& scene, const SceneContentInfo& content,
                                               const std::vector<LegacyObject>& objects,
                                               const std::vector<LegacyLight>& lights)
{
    SceneEquivalenceReport report;
    CompareSink sink(report.differences, report.max_deviation);

    sink.int_field("scene", "instance_count", static_cast<long long>(objects.size()),
                   static_cast<long long>(scene.instances.size()));
    sink.int_field("scene", "light_count", static_cast<long long>(lights.size()),
                   static_cast<long long>(scene.lights.size()));

    const size_t instance_count = std::min(objects.size(), scene.instances.size());
    for (size_t i = 0; i < instance_count; ++i)
    {
        const LegacyObject& expected = objects[i];
        const InstanceDesc& actual = scene.instances[i];
        const std::string where = instance_name(i);

        if (actual.mesh >= scene.meshes.size() || actual.material >= scene.materials.size())
        {
            report.differences.push_back(where + ": mesh " + std::to_string(actual.mesh) + " / material " +
                                         std::to_string(actual.material) + " is out of range, cannot compare");
            continue;
        }

        const MaterialDesc& material = scene.materials[actual.material];

        // The legacy mesh id is the index into the renderer's mesh record array:
        // cube 0, ground plane 1, then the model's primitives.
        const uint32_t legacy_mesh_id = (scene.meshes[actual.mesh].source == MeshDesc::Source::BuiltinCube) ? 0
            : (scene.meshes[actual.mesh].source == MeshDesc::Source::BuiltinGroundPlane)
            ? 1
            : 2 + scene.meshes[actual.mesh].model_mesh;
        sink.int_field(where, "mesh_id", expected.mesh_id, legacy_mesh_id);

        std::string texture_error;
        const int32_t slot = legacy_texture_slot(content, material.base_color_texture, texture_error);
        if (!texture_error.empty())
        {
            report.differences.push_back(where + ": " + texture_error);
        }
        else
        {
            sink.int_field(where, "tex_index", expected.tex_index, slot);
        }

        // The transform is compared as a composed matrix rather than as decomposed
        // TRS: the IR stores a quaternion, so there is no euler triple to compare,
        // and comparing the matrix is what the renderer actually consumes.
        const glm::mat4 expected_model = glm::translate(glm::mat4(1.0f), expected.pos) *
            glm::rotate(glm::mat4(1.0f), expected.rot.y, glm::vec3(0.0f, 1.0f, 0.0f)) *
            glm::scale(glm::mat4(1.0f), expected.scale);
        sink.matrix_field(where, "transform", expected_model, actual.transform());

        sink.vec4_field(where, "color", expected.color, material.base_color);
        // The renderer decides whether an instance is transparent from its alpha
        // (`base_color.a < 1`), not from the material's blend flag, so the quantized
        // alpha is what has to match. The blend flag itself is checked separately.
        sink.int_field(where, "has_alpha", expected.color.a < 1.0f ? 1 : 0, material.has_alpha ? 1 : 0);
        sink.float_field(where, "metallic", expected.metallic, material.metallic);
        sink.float_field(where, "roughness", expected.roughness, material.roughness);
        sink.float_field(where, "normal_strength", expected.normal_strength, material.normal_strength);
        sink.float_field(where, "emissive", expected.emissive, material.emissive);
        sink.int_field(where, "group", expected.group, legacy_group(scene, i));

        // The storage decision must agree with the behaviour it was derived from.
        if (expected.group != 2 && actual.is_static)
        {
            report.differences.push_back(where + ": drives an instance marked static");
        }
        if (expected.group == 2 && !actual.is_static)
        {
            report.differences.push_back(where + ": static instance marked dynamic");
        }
    }

    const size_t light_count = std::min(lights.size(), scene.lights.size());
    for (size_t i = 0; i < light_count; ++i)
    {
        const LegacyLight& expected = lights[i];
        const LightDesc& actual = scene.lights[i];
        const std::string where = "lights[" + std::to_string(i) + "]";

        if (actual.type != LightDesc::Type::Point)
        {
            report.differences.push_back(where + ": non-point light type has no legacy equivalent");
            continue;
        }
        sink.int_field(where, "type", 1, static_cast<long long>(actual.type));
        sink.float_field(where, "pos[0]", expected.pos.x, actual.position.x);
        sink.float_field(where, "pos[1]", expected.pos.y, actual.position.y);
        sink.float_field(where, "pos[2]", expected.pos.z, actual.position.z);
        sink.float_field(where, "pos[3]", expected.pos.w, actual.radius);
        sink.float_field(where, "color[0]", expected.color.x, actual.color.x);
        sink.float_field(where, "color[1]", expected.color.y, actual.color.y);
        sink.float_field(where, "color[2]", expected.color.z, actual.color.z);
        sink.float_field(where, "color[3]", expected.color.w, actual.intensity);
    }

    report.comparisons = sink.comparisons();
    report.equivalent = report.differences.empty();
    return report;
}

} // namespace vkengine
