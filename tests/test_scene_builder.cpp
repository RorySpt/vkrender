// Scene IR tests.
//
// Two things are checked here, and the second one is the reason this file exists:
//
//  1. `validate_scene_data` rejects malformed content. An out-of-range mesh or
//     material index is the classic silent failure of format-style code -- the
//     instance renders with whatever mesh happens to sit at that index and nothing
//     reports an error.
//  2. The ported builders produce *exactly* what the handwritten scene builders
//     produced, field by field. The legacy builders are reproduced below from their
//     original definitions, including the light ring and the boxes they used to make
//     mesh reuse visible, precisely so that a transcription error in the ported
//     version has something to disagree with. Sampling fields would not catch an
//     off-by-one in `tex_index`.
//
// The legacy code below is a test fixture: once the runtime consumes the IR
// directly (stage 1), the handwritten builders and this fixture are deleted
// together, and the equivalence check has done its job.

#include "scene/scene_builder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace vkengine;

static int failures = 0;

#define CHECK(cond)                                                     \
    do                                                                  \
    {                                                                   \
        if (!(cond))                                                    \
        {                                                               \
            ++failures;                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)

namespace
{

// ---------------------------------------------------------------------------
// The engine's content, as the backend exposes it today: 7 procedural textures
// (0-4 albedo patterns, 5 a normal map, 6 a neutral albedo) followed by the loaded
// model's textures, of which the model material's base-colour map is slot 0. The
// demo scene references model textures 0-5 and the model's single primitive.
// ---------------------------------------------------------------------------

SceneContentInfo demo_content()
{
    SceneContentInfo content;
    content.procedural_textures = ProceduralTexture::Count;
    // One model, six textures, one primitive -- the shape the shipped asset has.
    SceneContentInfo::Model model;
    model.path = std::string();
    model.textures.resize(6);
    for (size_t i = 0; i < model.textures.size(); ++i)
    {
        model.textures[i].role =
            (i == 5) ? SceneContentInfo::ModelTexture::Role::Linear : SceneContentInfo::ModelTexture::Role::Color;
    }
    model.base_color_texture = 0;
    model.meshes = 1;
    content.models.push_back(std::move(model));
    return content;
}

// ---------------------------------------------------------------------------
// Legacy scene fixture
// ---------------------------------------------------------------------------

constexpr float kPi = 3.14159265f;
constexpr uint32_t kLegacyCubeMeshId = 0;
constexpr uint32_t kLegacyGroundPlaneMeshId = 1;
constexpr uint32_t kLegacyModelMeshBaseId = 2;
// The handwritten scenes numbered model textures after the procedural set, so this has to come
// from the same place the IR gets it. A literal here is a second copy of that number, and it went
// stale the moment a pattern was added to the procedural list -- which the alpha mask did.
constexpr size_t kLegacySceneTextureCount = ProceduralTexture::Count;

struct LegacyScene
{
    std::vector<LegacyObject> objects;
    std::vector<LegacyLight> lights;
};

std::vector<LegacyObject> build_legacy_demo_objects(const SceneContentInfo& content)
{
    std::vector<LegacyObject> objects;

    // The handwritten builder read these two values off the loaded model at runtime:
    // no base-colour map means the texture index falls back to slot 0.
    const SceneContentInfo::Model* builtin = content.builtin_model();
    const float legacy_base_color_tex =
        (builtin != nullptr && builtin->base_color_texture >= 0) ? 0.0f : -1.0f;
    const int32_t sphere_tex = legacy_base_color_tex >= 0.0f
        ? static_cast<int32_t>(kLegacySceneTextureCount + static_cast<size_t>(legacy_base_color_tex))
        : 0;

    const auto add_object = [&](uint32_t mesh_id, const glm::vec3& pos, const glm::vec3& scale, const glm::vec4& color,
                                int32_t texture, float metallic, float roughness)
    {
        LegacyObject object;
        object.pos = pos;
        object.scale = scale;
        object.color = color;
        object.tex_index = texture;
        object.metallic = metallic;
        object.roughness = roughness;
        object.normal_strength = mesh_id <= kLegacyGroundPlaneMeshId ? 1.0f : 0.0f;
        object.mesh_id = mesh_id;
        objects.push_back(object);
    };

    add_object(kLegacyGroundPlaneMeshId, glm::vec3(0.0f), glm::vec3(1.0f), glm::vec4(0.78f, 0.75f, 0.70f, 1.0f), 4,
               0.0f, 0.92f);

    add_object(kLegacyCubeMeshId, {0.0f, 0.25f, 0.0f}, {7.2f, 0.50f, 5.8f}, {0.30f, 0.32f, 0.35f, 1.0f}, 3, 0.45f,
               0.38f);
    add_object(kLegacyCubeMeshId, {0.0f, 0.62f, 0.0f}, {5.1f, 0.24f, 4.0f}, {0.50f, 0.46f, 0.40f, 1.0f}, 2, 0.12f,
               0.48f);
    add_object(kLegacyCubeMeshId, {0.0f, 1.25f, 0.0f}, {1.55f, 1.02f, 1.55f}, {0.22f, 0.24f, 0.27f, 1.0f}, 3, 0.82f,
               0.20f);

    const size_t hero = objects.size();
    add_object(kLegacyModelMeshBaseId, {0.0f, 3.45f, 0.0f}, {1.75f, 1.75f, 1.75f}, {1.0f, 0.76f, 0.32f, 1.0f},
               sphere_tex, 0.72f, 0.22f);
    objects[hero].group = 0;

    constexpr int crown_count = 10;
    for (int i = 0; i < crown_count; ++i)
    {
        const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(crown_count);
        const size_t bead = objects.size();
        add_object(kLegacyModelMeshBaseId,
                   {std::cos(a) * 3.15f, 3.45f + std::sin(a * 2.0f) * 0.42f, std::sin(a) * 3.15f}, glm::vec3(0.22f),
                   {0.92f, 0.61f, 0.24f, 1.0f}, 0, 0.88f, 0.16f);
        objects[bead].group = 1;
    }

    const std::array<glm::vec3, 6> swatch_colors = {glm::vec3(0.75f, 0.27f, 0.18f), glm::vec3(0.84f, 0.58f, 0.24f),
                                                    glm::vec3(0.70f, 0.72f, 0.64f), glm::vec3(0.72f, 0.76f, 0.82f),
                                                    glm::vec3(0.32f, 0.56f, 0.68f), glm::vec3(0.18f, 0.32f, 0.48f)};
    for (int i = 0; i < 6; ++i)
    {
        const float x = (static_cast<float>(i) - 2.5f) * 2.75f;
        add_object(kLegacyCubeMeshId, {x, 0.28f, 5.15f}, {1.55f, 0.55f, 1.55f}, {0.24f, 0.25f, 0.27f, 1.0f}, 3, 0.15f,
                   0.52f);
        const float roughness = 0.10f + 0.16f * static_cast<float>(i % 3);
        const int32_t swatch_texture = i == 2 ? sphere_tex : i % 3;
        add_object(kLegacyModelMeshBaseId, {x, 1.40f, 5.15f}, glm::vec3(0.82f), glm::vec4(swatch_colors[i], 1.0f),
                   swatch_texture, i >= 3 ? 0.95f : 0.02f, roughness);
    }

    const std::array<float, 7> fin_heights = {3.2f, 4.5f, 5.7f, 6.4f, 5.7f, 4.5f, 3.2f};
    for (int i = 0; i < 7; ++i)
    {
        const float height = fin_heights[i];
        const float x = (static_cast<float>(i) - 3.0f) * 2.75f;
        add_object(kLegacyCubeMeshId, {x, height * 0.5f, -7.4f}, {0.34f, height, 1.05f},
                   {0.31f + i * 0.018f, 0.34f + i * 0.012f, 0.38f + i * 0.010f, 1.0f}, 3, 0.22f, 0.56f);
    }
    add_object(kLegacyCubeMeshId, {0.0f, 6.55f, -7.4f}, {9.1f, 0.26f, 1.05f}, {0.28f, 0.30f, 0.34f, 1.0f}, 3, 0.35f,
               0.40f);
    add_object(kLegacyCubeMeshId, {-9.2f, 2.35f, -1.8f}, {0.85f, 4.7f, 6.2f}, {0.36f, 0.33f, 0.30f, 1.0f}, 2, 0.08f,
               0.68f);
    add_object(kLegacyCubeMeshId, {9.2f, 2.35f, -1.8f}, {0.85f, 4.7f, 6.2f}, {0.27f, 0.32f, 0.38f, 1.0f}, 1, 0.35f,
               0.42f);

    const std::array<glm::vec3, 3> glass_positions = {glm::vec3(-5.2f, 3.6f, 0.6f), glm::vec3(5.0f, 4.2f, -0.8f),
                                                      glm::vec3(-3.8f, 4.9f, -4.5f)};
    const std::array<glm::vec3, 3> glass_colors = {glm::vec3(0.22f, 0.70f, 0.92f), glm::vec3(1.0f, 0.42f, 0.20f),
                                                   glm::vec3(0.38f, 0.92f, 0.68f)};
    for (int i = 0; i < 3; ++i)
    {
        const size_t glass = objects.size();
        add_object(kLegacyModelMeshBaseId, glass_positions[i], glm::vec3(0.72f + i * 0.12f),
                   glm::vec4(glass_colors[i], 0.22f), 0, 0.0f, 0.24f);
        objects[glass].emissive = 1.0f;
    }

    return objects;
}

LegacyScene build_legacy_demo(const SceneContentInfo& content)
{
    LegacyScene scene;
    scene.objects = build_legacy_demo_objects(content);

    const auto add_light =
        [&](const glm::vec3& position, float radius, const glm::vec3& color, float intensity, bool visible)
    {
        scene.lights.push_back({glm::vec4(position, radius), glm::vec4(color, intensity)});
        if (visible)
        {
            // The handwritten builder created the marker inside this same lambda, so
            // the markers interleave with the light list rather than being appended
            // afterwards. The ported builder does the same.
            LegacyObject marker;
            marker.pos = position;
            marker.scale = glm::vec3(0.16f);
            marker.color = glm::vec4(color, 1.0f);
            marker.tex_index = 0;
            marker.metallic = 0.0f;
            marker.roughness = 0.35f;
            marker.mesh_id = kLegacyModelMeshBaseId;
            constexpr float kMarkerRadianceScale = 2.5f;
            marker.emissive = std::max(2.0f, intensity * kMarkerRadianceScale);
            scene.objects.push_back(marker);
        }
    };

    add_light({-4.8f, 5.4f, 4.0f}, 9.0f, {1.0f, 0.58f, 0.24f}, 2.5f, true);
    add_light({5.6f, 3.5f, 2.4f}, 8.0f, {0.28f, 0.52f, 1.0f}, 2.1f, true);
    add_light({0.0f, 5.3f, -5.8f}, 8.0f, {0.20f, 0.88f, 0.72f}, 2.0f, true);
    add_light({0.0f, 1.0f, 7.5f}, 6.0f, {1.0f, 0.78f, 0.48f}, 0.9f, true);

    for (int i = 0; i < 5; ++i)
    {
        const float x = (static_cast<float>(i) - 2.0f) * 3.5f;
        const glm::vec3 color = (i % 2 == 0) ? glm::vec3(0.22f, 0.58f, 1.0f) : glm::vec3(1.0f, 0.38f, 0.16f);
        scene.lights.push_back({glm::vec4(x, 0.8f, -6.6f, 3.8f), glm::vec4(color, 0.50f)});
    }

    constexpr int perimeter_lights = 12;
    for (int i = 0; i < perimeter_lights; ++i)
    {
        const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(perimeter_lights) + 0.12f;
        const glm::vec3 color = i % 2 == 0 ? glm::vec3(0.92f, 0.42f, 0.18f) : glm::vec3(0.18f, 0.46f, 0.92f);
        scene.lights.push_back(
            {glm::vec4(std::cos(a) * 12.0f, 0.34f, std::sin(a) * 12.0f, 2.8f), glm::vec4(color, 0.10f)});
    }

    return scene;
}

LegacyScene build_legacy_stress(uint32_t object_count, uint32_t light_count)
{
    LegacyScene scene;

    const auto hash01 = [](uint32_t i, uint32_t salt)
    {
        uint32_t x = i * 2654435761u + salt * 40503u;
        x ^= x >> 15;
        x *= 2246822519u;
        x ^= x >> 13;
        return static_cast<float>(x & 0xFFFFFFu) / 16777216.0f;
    };

    constexpr float kStaticFraction = 0.60f;
    constexpr float kOrbitFraction = 0.20f;
    constexpr float kBlendFraction = 0.15f;

    const uint32_t static_count = static_cast<uint32_t>(kStaticFraction * object_count);
    const uint32_t orbit_count = static_cast<uint32_t>(kOrbitFraction * object_count);
    const uint32_t blend_count = static_cast<uint32_t>(kBlendFraction * object_count);
    const uint32_t side = std::max(1u, static_cast<uint32_t>(std::sqrt(static_cast<float>(static_count))));

    for (uint32_t i = 0; i < object_count; ++i)
    {
        LegacyObject o;
        const float shade = 0.25f + 0.75f * hash01(i, 1);
        const glm::vec3 base = (i % 3 == 0) ? glm::vec3(0.85f, 0.35f, 0.25f)
            : (i % 3 == 1)                  ? glm::vec3(0.25f, 0.6f, 0.85f)
                                            : glm::vec3(0.8f, 0.75f, 0.3f);
        o.color = glm::vec4(base * shade, 1.0f);
        o.metallic = hash01(i, 2);
        o.roughness = 0.15f + 0.75f * hash01(i, 3);
        o.tex_index = static_cast<int32_t>(i % 7);
        o.mesh_id = kLegacyModelMeshBaseId;
        o.scale = glm::vec3(0.25f + 0.5f * hash01(i, 4));

        if (i < static_count)
        {
            const uint32_t gx = i % side;
            const uint32_t gz = i / side;
            o.pos = glm::vec3((static_cast<float>(gx) / static_cast<float>(side) - 0.5f) * 30.0f,
                              0.4f + 0.6f * hash01(i, 5),
                              (static_cast<float>(gz) / static_cast<float>(side) - 0.5f) * 30.0f);
            o.group = 2;
        }
        else if (i < static_count + orbit_count)
        {
            const float angle = (static_cast<float>(i) / static_cast<float>(std::max(1u, orbit_count))) * 6.2831853f;
            const float radius = 5.0f + 8.0f * hash01(i, 6);
            o.pos = glm::vec3(std::cos(angle) * radius, 3.0f + 4.0f * hash01(i, 7), std::sin(angle) * radius);
            o.scale = glm::vec3(0.35f);
            o.group = 1;
        }
        else if (i < static_count + orbit_count + blend_count)
        {
            const float angle = hash01(i, 8) * 6.2831853f;
            const float radius = 2.0f + 11.0f * hash01(i, 9);
            o.pos = glm::vec3(std::cos(angle) * radius, 1.5f + 5.0f * hash01(i, 10), std::sin(angle) * radius);
            o.color.a = 0.35f + 0.4f * hash01(i, 11);
            o.scale = glm::vec3(0.6f);
            o.group = 2;
        }
        else
        {
            const float angle = hash01(i, 12) * 6.2831853f;
            o.pos = glm::vec3(std::cos(angle) * 6.0f, 2.5f, std::sin(angle) * 6.0f);
            o.scale = glm::vec3(3.0f + 2.0f * hash01(i, 13));
            o.group = 2;
        }
        scene.objects.push_back(o);
    }

    const uint32_t lights = (light_count == 0) ? 21u : light_count;
    for (uint32_t i = 0; i < lights; ++i)
    {
        const float angle = (static_cast<float>(i) / static_cast<float>(lights)) * 6.2831853f;
        const float radius = 4.0f + 9.0f * hash01(i, 20);
        scene.lights.push_back(
            {glm::vec4(std::cos(angle) * radius, 2.5f + 3.0f * hash01(i, 21), std::sin(angle) * radius,
                       3.0f + 2.0f * hash01(i, 22)),
             glm::vec4(0.5f + 0.5f * hash01(i, 23), 0.5f + 0.5f * hash01(i, 24), 0.5f + 0.5f * hash01(i, 25), 2.0f)});
    }

    LegacyObject ground;
    ground.pos = glm::vec3(0.0f);
    ground.scale = glm::vec3(30.0f, 1.0f, 30.0f);
    ground.mesh_id = kLegacyGroundPlaneMeshId;
    ground.color = glm::vec4(0.55f, 0.55f, 0.58f, 1.0f);
    ground.roughness = 0.9f;
    ground.metallic = 0.0f;
    ground.tex_index = 4;
    // The handwritten builder pushed the ground plane directly, so it never went
    // through add_object and kept normal_strength at its default.
    ground.normal_strength = 0.0f;
    ground.group = 2;
    scene.objects.push_back(ground);

    return scene;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

void expect_equivalent(const char* label, const SceneData& data, const SceneContentInfo& content,
                       const LegacyScene& legacy)
{
    const SceneEquivalenceReport report = compare_scene_to_legacy(data, content, legacy.objects, legacy.lights);
    if (!report.equivalent)
    {
        ++failures;
        std::printf("FAIL %s: the IR differs from the handwritten scene (%zu field comparisons)\n", label,
                    report.comparisons);
        for (const std::string& difference : report.differences)
        {
            std::printf("       %s\n", difference.c_str());
        }
        return;
    }
    std::printf("  %s: equivalent, %zu field comparisons, max deviation %.3g\n", label, report.comparisons,
                static_cast<double>(report.max_deviation));
}

bool has_error_containing(const SceneValidationResult& result, const char* needle)
{
    for (const std::string& error : result.errors)
    {
        if (error.find(needle) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

void expect_rejected(const char* label, const SceneData& data, const char* needle)
{
    const SceneValidationResult result = validate_scene_data(data);
    if (result.ok())
    {
        ++failures;
        std::printf("FAIL %s: validation accepted a scene it should have rejected\n", label);
        return;
    }
    if (!has_error_containing(result, needle))
    {
        ++failures;
        std::printf("FAIL %s: no error mentioning '%s'; got:\n", label, needle);
        for (const std::string& error : result.errors)
        {
            std::printf("       %s\n", error.c_str());
        }
    }
}

// A minimal valid scene to corrupt one field at a time.
SceneData one_instance_scene()
{
    SceneData scene;
    MeshDesc mesh{};
    mesh.bounds_radius = 1.0f;
    scene.meshes.push_back(mesh);
    MaterialDesc material{};
    scene.materials.push_back(material);
    InstanceDesc instance{};
    scene.instances.push_back(instance);
    return scene;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_valid_scenes_pass_validation()
{
    const SceneContentInfo content = demo_content();
    CHECK(validate_scene_data(build_demo_scene_data(content)).ok());

    const SceneData stress = build_stress_scene_data(content, 100, 8);
    const SceneValidationResult result = validate_scene_data(stress);
    for (const std::string& error : result.errors)
    {
        std::printf("       %s\n", error.c_str());
    }
    CHECK(result.ok());
}

void test_instance_mesh_index_out_of_range()
{
    SceneData scene = one_instance_scene();
    scene.instances[0].mesh = 4;
    expect_rejected("instance mesh out of range", scene, "mesh index 4 is out of range");
}

void test_instance_material_index_out_of_range()
{
    SceneData scene = one_instance_scene();
    scene.instances[0].material = 9;
    expect_rejected("instance material out of range", scene, "material index 9 is out of range");
}

void test_non_normalized_quaternion_is_rejected()
{
    SceneData scene = one_instance_scene();
    scene.instances[0].rotation = glm::quat(2.0f, 0.0f, 0.0f, 0.0f);
    expect_rejected("denormalized rotation", scene, "not normalized");
}

void test_zero_scale_is_rejected()
{
    SceneData scene = one_instance_scene();
    scene.instances[0].scale = glm::vec3(1.0f, 0.0f, 1.0f);
    expect_rejected("collapsed scale", scene, "zero component");
}

void test_parent_must_be_valid_and_not_self()
{
    SceneData scene = one_instance_scene();
    scene.instances[0].parent = 7;
    expect_rejected("parent out of range", scene, "parent index 7 is out of range");

    SceneData self = one_instance_scene();
    self.instances[0].parent = 0;
    expect_rejected("self parent", self, "refers to itself");
}

void test_motion_target_and_axis()
{
    SceneData scene = one_instance_scene();
    scene.motions.push_back({5, glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(0.0f), 1.0f});
    expect_rejected("motion target out of range", scene, "instance index 5 is out of range");

    SceneData axis = one_instance_scene();
    axis.instances[0].is_static = false;
    axis.motions.push_back({0, glm::vec3(0.0f), glm::vec3(0.0f), 1.0f});
    expect_rejected("zero motion axis", axis, "axis must be finite and non-zero");
}

// The invariant that lets the storage decision trust `is_static` alone: anything a
// motion drives has to be dynamic.
void test_driven_instance_cannot_be_static()
{
    SceneData scene = one_instance_scene();
    scene.instances[0].is_static = true;
    scene.motions.push_back({0, glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(0.0f), 1.0f});
    expect_rejected("static driven instance", scene, "which is marked static");
}

void test_material_range_checks()
{
    SceneData metallic = one_instance_scene();
    metallic.materials[0].metallic = 1.5f;
    expect_rejected("metallic above one", metallic, "metallic must be in [0, 1]");

    SceneData roughness = one_instance_scene();
    roughness.materials[0].roughness = -0.2f;
    expect_rejected("negative roughness", roughness, "roughness must be in [0, 1]");

    SceneData emissive = one_instance_scene();
    emissive.materials[0].emissive = -1.0f;
    expect_rejected("negative emissive", emissive, "emissive must be finite and non-negative");
}

void test_file_texture_requires_a_path()
{
    SceneData scene = one_instance_scene();
    scene.materials[0].base_color_texture.source = TextureRef::Source::File;
    expect_rejected("file texture without path", scene, "File source requires a path");
}

// A path on a procedural or model texture is a sign the reference was built wrong,
// and it would be silently ignored by every consumer.
void test_path_on_a_non_file_texture_is_rejected()
{
    SceneData scene = one_instance_scene();
    scene.materials[0].base_color_texture.path = "textures/brick.png";
    // The path is meaningful for a File texture (where it lives) and a Model one (which glTF it
    // comes from); a procedural texture is named by its pattern instead.
    expect_rejected("path on a procedural texture", scene, "a procedural texture is named by its pattern");
}

void test_empty_scene_is_rejected() { expect_rejected("empty scene", SceneData{}, "no meshes"); }

// The error list is capped, so a scene that is wrong everywhere stays readable.
void test_error_report_is_truncated()
{
    SceneData scene = one_instance_scene();
    scene.instances.resize(100);
    for (InstanceDesc& instance : scene.instances)
    {
        instance.mesh = 3;
    }
    const SceneValidationResult result = validate_scene_data(scene);
    CHECK(!result.ok());
    CHECK(has_error_containing(result, "more error(s)"));
    CHECK(result.errors.size() < 40);
}

void test_demo_scene_matches_the_handwritten_one()
{
    const SceneContentInfo content = demo_content();
    const SceneData data = build_demo_scene_data(content);
    const LegacyScene legacy = build_legacy_demo(content);

    CHECK(validate_scene_data(data).ok());
    expect_equivalent("demo scene", data, content, legacy);

    // Sanity: the fixture really did produce the scene the renderer used. If a
    // transcription error made both sides smaller in the same way, the field
    // comparison would still pass; the counts pin that down.
    CHECK(legacy.objects.size() == 44);
    CHECK(legacy.lights.size() == 21);
    CHECK(data.instances.size() == 44);
    CHECK(data.lights.size() == 21);
    CHECK(data.motions.size() == 11);
}

void test_stress_scene_matches_the_handwritten_one()
{
    const SceneContentInfo content = demo_content();

    // Several sizes, because the composition switches on the count (the grid side,
    // the orbit and blend spans) and an off-by-one there only shows up at some
    // counts.
    for (uint32_t count : {1u, 7u, 100u, 999u, 5005u})
    {
        const SceneData data = build_stress_scene_data(content, count, 0);
        const LegacyScene legacy = build_legacy_stress(count, 0);
        CHECK(validate_scene_data(data).ok());
        expect_equivalent("stress scene", data, content, legacy);
    }
}

// The transparent set is the one part of the stress scene that a material-per-instance
// port can plausibly move -- it decides both the CPU sort and the alpha pass. The
// field comparison already covers every instance's alpha and blend flag; this records
// the resulting size so a change in it is visible in the test output rather than only
// as a number of comparisons that went up.
void test_transparent_set_size_is_reported()
{
    const SceneContentInfo content = demo_content();
    constexpr uint32_t count = 5005;
    const SceneData data = build_stress_scene_data(content, count, 0);
    const LegacyScene legacy = build_legacy_stress(count, 0);

    size_t ir_transparent = 0;
    size_t legacy_transparent = 0;
    for (const InstanceDesc& instance : data.instances)
    {
        if (data.materials[instance.material].has_alpha)
        {
            ++ir_transparent;
        }
    }
    for (const LegacyObject& object : legacy.objects)
    {
        if (object.color.a < 1.0f)
        {
            ++legacy_transparent;
        }
    }
    CHECK(ir_transparent == legacy_transparent);
    std::printf("  transparent instances at %u objects: %zu of %zu\n", count, ir_transparent, data.instances.size());
}

} // namespace

int main()
{
    const auto start = std::chrono::steady_clock::now();

    test_valid_scenes_pass_validation();
    test_instance_mesh_index_out_of_range();
    test_instance_material_index_out_of_range();
    test_non_normalized_quaternion_is_rejected();
    test_zero_scale_is_rejected();
    test_parent_must_be_valid_and_not_self();
    test_motion_target_and_axis();
    test_driven_instance_cannot_be_static();
    test_material_range_checks();
    test_file_texture_requires_a_path();
    test_path_on_a_non_file_texture_is_rejected();
    test_empty_scene_is_rejected();
    test_error_report_is_truncated();
    test_demo_scene_matches_the_handwritten_one();
    test_stress_scene_matches_the_handwritten_one();
    test_transparent_set_size_is_reported();

    const auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    std::printf("test_scene_builder: %s (%d failure(s), %lld ms)\n", failures == 0 ? "PASS" : "FAIL", failures,
                static_cast<long long>(elapsed.count()));
    return failures == 0 ? 0 : 1;
}
