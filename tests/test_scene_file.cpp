// Scene file and scene runtime tests.
//
// Three things are checked, each of which has a specific way of going wrong:
//
//  1. `scene_to_json` / `scene_from_json` are exact inverses. `--dump-scene` exists so
//     the curated gallery can be edited instead of recompiled, and that only works if
//     a dump can be loaded back without changing the image. The check is field by
//     field on the whole scene, not a spot check: a dropped `normal_strength` or a
//     rotation written in the wrong component order is invisible in a screenshot.
//  2. Malformed files produce diagnostics that name the field. An error that says
//     only "parse failed" makes the author bisect their own file.
//  3. SceneManager turns a SceneData into the runtime list the renderer consumes:
//     instance order preserved (motion vectors and the transparent sort address
//     instances by index), material parameters attached per instance, and the motion
//     drivers producing the transform the content describes.

#include "scene/scene_builder.hpp"
#include "scene/scene_file.hpp"
#include "scene/scene_manager.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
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
// Helpers
// ---------------------------------------------------------------------------

bool same_float(float a, float b) { return a == b; }

bool same_vec3(const glm::vec3& a, const glm::vec3& b)
{
    return same_float(a.x, b.x) && same_float(a.y, b.y) && same_float(a.z, b.z);
}

bool same_vec4(const glm::vec4& a, const glm::vec4& b)
{
    return same_float(a.x, b.x) && same_float(a.y, b.y) && same_float(a.z, b.z) && same_float(a.w, b.w);
}

bool same_quat(const glm::quat& a, const glm::quat& b)
{
    return same_float(a.w, b.w) && same_float(a.x, b.x) && same_float(a.y, b.y) && same_float(a.z, b.z);
}

bool same_texture_ref(const TextureRef& a, const TextureRef& b)
{
    return a.source == b.source && a.index == b.index && a.path == b.path;
}

// Field-by-field equality, with the first mismatch reported so a failure says where.
bool same_scene(const SceneData& a, const SceneData& b, std::string& where)
{
    if (a.meshes.size() != b.meshes.size())
    {
        where = "meshes count";
        return false;
    }
    for (size_t i = 0; i < a.meshes.size(); ++i)
    {
        const MeshDesc& x = a.meshes[i];
        const MeshDesc& y = b.meshes[i];
        if (x.source != y.source || x.model_mesh != y.model_mesh || !same_vec3(x.bounds_center, y.bounds_center) ||
            !same_float(x.bounds_radius, y.bounds_radius))
        {
            where = "meshes[" + std::to_string(i) + "]";
            return false;
        }
    }
    if (a.materials.size() != b.materials.size())
    {
        where = "materials count";
        return false;
    }
    for (size_t i = 0; i < a.materials.size(); ++i)
    {
        const MaterialDesc& x = a.materials[i];
        const MaterialDesc& y = b.materials[i];
        if (!same_vec4(x.base_color, y.base_color) || !same_float(x.metallic, y.metallic) ||
            !same_float(x.roughness, y.roughness) || !same_float(x.normal_strength, y.normal_strength) ||
            !same_float(x.emissive, y.emissive) || x.has_alpha != y.has_alpha ||
            // The resolved mode and its threshold travel with the material now; a round trip
            // that dropped either would change which pipeline draws it.
            effective_alpha_mode(x) != effective_alpha_mode(y) || !same_float(x.alpha_cutoff, y.alpha_cutoff) ||
            !same_texture_ref(x.base_color_texture, y.base_color_texture))
        {
            where = "materials[" + std::to_string(i) + "]";
            return false;
        }
    }
    if (a.instances.size() != b.instances.size())
    {
        where = "instances count";
        return false;
    }
    for (size_t i = 0; i < a.instances.size(); ++i)
    {
        const InstanceDesc& x = a.instances[i];
        const InstanceDesc& y = b.instances[i];
        if (x.mesh != y.mesh || x.material != y.material || !same_vec3(x.position, y.position) ||
            !same_quat(x.rotation, y.rotation) || !same_vec3(x.scale, y.scale) || x.parent != y.parent ||
            x.is_static != y.is_static)
        {
            where = "instances[" + std::to_string(i) + "]";
            return false;
        }
    }
    if (a.lights.size() != b.lights.size())
    {
        where = "lights count";
        return false;
    }
    for (size_t i = 0; i < a.lights.size(); ++i)
    {
        const LightDesc& x = a.lights[i];
        const LightDesc& y = b.lights[i];
        if (x.type != y.type || !same_vec3(x.position, y.position) || !same_vec3(x.direction, y.direction) ||
            !same_float(x.radius, y.radius) || !same_vec4(x.color, y.color) || !same_float(x.intensity, y.intensity))
        {
            where = "lights[" + std::to_string(i) + "]";
            return false;
        }
    }
    if (a.motions.size() != b.motions.size())
    {
        where = "motions count";
        return false;
    }
    for (size_t i = 0; i < a.motions.size(); ++i)
    {
        const MotionDesc& x = a.motions[i];
        const MotionDesc& y = b.motions[i];
        if (x.instance != y.instance || !same_vec3(x.axis, y.axis) || !same_vec3(x.origin, y.origin) ||
            !same_float(x.radians_per_second, y.radians_per_second))
        {
            where = "motions[" + std::to_string(i) + "]";
            return false;
        }
    }
    return true;
}

void expect_round_trip(const char* label, const SceneData& scene)
{
    const std::string text = scene_to_json(scene);
    const SceneLoadResult loaded = scene_from_json(text);
    for (const SceneDiagnostic& error : loaded.errors)
    {
        std::printf("       %s\n", error.format().c_str());
    }
    if (!loaded.ok())
    {
        ++failures;
        std::printf("FAIL %s: the dump could not be loaded back\n", label);
        return;
    }
    std::string where;
    if (!same_scene(scene, loaded.scene, where))
    {
        ++failures;
        std::printf("FAIL %s: round trip changed %s\n", label, where.c_str());
        return;
    }
    std::printf("  %s: round trip exact (%zu instances, %zu materials, %zu lights)\n", label, scene.instances.size(),
                scene.materials.size(), scene.lights.size());
}

SceneContentInfo demo_content()
{
    SceneContentInfo content;
    content.procedural_textures = ProceduralTexture::Count;
    SceneContentInfo::Model model;
    model.textures.resize(6);
    model.base_color_texture = 0;
    model.meshes = 1;
    content.models.push_back(std::move(model));
    return content;
}

bool has_error_mentioning(const SceneLoadResult& result, const char* needle)
{
    for (const SceneDiagnostic& error : result.errors)
    {
        if (error.format().find(needle) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

bool has_warning_mentioning(const SceneLoadResult& result, const char* needle)
{
    for (const SceneDiagnostic& warning : result.warnings)
    {
        if (warning.format().find(needle) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

void expect_rejected(const char* label, const std::string& text, const char* needle)
{
    const SceneLoadResult result = scene_from_json(text);
    if (result.ok())
    {
        ++failures;
        std::printf("FAIL %s: the file was accepted\n", label);
        return;
    }
    if (!has_error_mentioning(result, needle))
    {
        ++failures;
        std::printf("FAIL %s: no diagnostic mentioning '%s'; got:\n", label, needle);
        for (const SceneDiagnostic& error : result.errors)
        {
            std::printf("       %s\n", error.format().c_str());
        }
    }
}

// A small valid scene, written as text so the tests exercise the parser rather than
// the writer.
std::string minimal_scene_text()
{
    return R"({
  "meshes": [ { "source": "cube", "bounds_radius": 0.866 } ],
  "materials": [ { "base_color": [1.0, 1.0, 1.0, 1.0], "base_color_texture": { "source": "procedural", "pattern": "checker" } } ],
  "instances": [ { "mesh": 0, "material": 0, "position": [1.0, 2.0, 3.0] } ],
  "lights": [ { "type": "point", "position": [0.0, 4.0, 0.0], "radius": 5.0, "intensity": 1.0 } ],
  "motions": []
})";
}

// ---------------------------------------------------------------------------
// Round trip
// ---------------------------------------------------------------------------

void test_gallery_round_trips_exactly() { expect_round_trip("demo scene", build_demo_scene_data(demo_content())); }

void test_stress_scene_round_trips_exactly()
{
    // Small enough to stay fast, large enough that the composition switches (grid
    // side, orbit and blend spans) rather than hitting a degenerate case.
    expect_round_trip("stress scene 999", build_stress_scene_data(demo_content(), 999, 32));
}

void test_round_trip_preserves_a_single_instance()
{
    expect_round_trip("one instance", build_stress_scene_data(demo_content(), 1, 1));
}

void test_dump_of_a_dump_is_identical()
{
    // Dumping a loaded scene must produce byte-identical text: otherwise the format
    // is not a fixed point and a file would drift a little on every edit cycle.
    const SceneData original = build_demo_scene_data(demo_content());
    const std::string first = scene_to_json(original);

    const SceneLoadResult loaded = scene_from_json(first);
    CHECK(loaded.ok());
    if (!loaded.ok())
    {
        return;
    }
    const std::string second = scene_to_json(loaded.scene);
    if (first != second)
    {
        ++failures;
        std::printf("FAIL dump of a dump differs (%zu vs %zu bytes)\n", first.size(), second.size());
        const size_t limit = std::min(first.size(), second.size());
        for (size_t i = 0; i < limit; ++i)
        {
            if (first[i] != second[i])
            {
                std::printf("       first difference at byte %zu\n", i);
                break;
            }
        }
    }
    else
    {
        std::printf("  dump of a dump: byte-identical (%zu bytes)\n", first.size());
    }
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

void test_minimal_scene_loads()
{
    const SceneLoadResult result = scene_from_json(minimal_scene_text());
    for (const SceneDiagnostic& error : result.errors)
    {
        std::printf("       %s\n", error.format().c_str());
    }
    CHECK(result.ok());
    CHECK(result.warnings.empty());
    CHECK(result.scene.instances.size() == 1);
    CHECK(result.scene.meshes.size() == 1);
    CHECK(result.scene.lights.size() == 1);
    CHECK(result.scene.instances[0].position == glm::vec3(1.0f, 2.0f, 3.0f));
    CHECK(result.scene.materials[0].base_color_texture.index == ProceduralTexture::Checker);
}

void test_syntax_error_names_the_byte()
{
    expect_rejected("truncated file", R"({ "meshes": [ )", "JSON syntax error at byte");
}

void test_root_must_be_an_object() { expect_rejected("array root", R"([1, 2, 3])", "root must be an object"); }

void test_out_of_range_reference_names_the_field()
{
    const std::string text = R"({
      "meshes": [ { "source": "cube", "bounds_radius": 1.0 } ],
      "materials": [ {} ],
      "instances": [ { "mesh": 7, "material": 0 } ],
      "lights": []
    })";
    expect_rejected("instance mesh out of range", text, "instances[0]: mesh index 7 is out of range");
}

void test_bad_type_names_the_field()
{
    const std::string text = R"({
      "meshes": [ { "source": "cube", "bounds_radius": "big" } ],
      "materials": [ {} ],
      "instances": [ { "mesh": 0, "material": 0 } ],
      "lights": []
    })";
    expect_rejected("string where a number belongs", text, "meshes[0].bounds_radius: expected a number");
}

void test_unknown_enum_value_lists_the_alternatives()
{
    const std::string text = R"({
      "meshes": [ { "source": "sphere", "bounds_radius": 1.0 } ],
      "materials": [ {} ],
      "instances": [ { "mesh": 0, "material": 0 } ],
      "lights": []
    })";
    expect_rejected("unknown mesh source", text, "is not one of cube, ground_plane, model");
}

void test_unknown_key_is_a_warning_not_an_error()
{
    const std::string text = R"({
      "meshes": [ { "source": "cube", "bounds_radius": 1.0, "souce": "typo" } ],
      "materials": [ {} ],
      "instances": [ { "mesh": 0, "material": 0 } ],
      "lights": []
    })";
    const SceneLoadResult result = scene_from_json(text);
    CHECK(result.ok());
    CHECK(has_warning_mentioning(result, "souce"));
}

void test_non_normalized_quaternion_is_rejected()
{
    const std::string text = R"({
      "meshes": [ { "source": "cube", "bounds_radius": 1.0 } ],
      "materials": [ {} ],
      "instances": [ { "mesh": 0, "material": 0, "rotation": [2.0, 0.0, 0.0, 0.0] } ],
      "lights": []
    })";
    expect_rejected("denormalized rotation", text, "not normalized");
}

void test_missing_file_is_reported()
{
    const SceneLoadResult result = load_scene_file("this/file/does/not/exist.json");
    CHECK(!result.ok());
    CHECK(has_error_mentioning(result, "cannot open"));
}

// A scene file may name a light type the format defines but the renderer does not
// implement. That is a renderer capability question, so it is refused by
// SceneManager rather than by the format's own validation.
void test_unimplemented_light_type_is_refused_by_the_manager()
{
    SceneData scene = build_stress_scene_data(demo_content(), 4, 2);
    scene.lights[0].type = LightDesc::Type::Spot;

    SceneManager manager;
    std::vector<std::string> errors;
    const bool applied = manager.apply(scene, [](const TextureRef&) { return 0; }, errors);
    CHECK(!applied);
    CHECK(!errors.empty());
    bool mentions_spot = false;
    for (const std::string& error : errors)
    {
        if (error.find("not implemented") != std::string::npos)
        {
            mentions_spot = true;
        }
    }
    CHECK(mentions_spot);
}

// ---------------------------------------------------------------------------
// SceneManager
// ---------------------------------------------------------------------------

// Resolves the way the renderer does: procedural slots first, then model textures.
int32_t demo_resolver(const TextureRef& ref)
{
    switch (ref.source)
    {
        case TextureRef::Source::Procedural:
            return ref.index < ProceduralTexture::Count ? static_cast<int32_t>(ref.index) : -1;
        case TextureRef::Source::Model:
            return ref.index < 6 ? static_cast<int32_t>(ProceduralTexture::Count + ref.index) : -1;
        case TextureRef::Source::File:
            return -1;
    }
    return -1;
}

void test_manager_preserves_instance_order_and_materials()
{
    const SceneData scene = build_demo_scene_data(demo_content());
    SceneManager manager;
    std::vector<std::string> errors;
    CHECK(manager.apply(scene, demo_resolver, errors));
    CHECK(errors.empty());
    CHECK(manager.instance_count() == scene.instances.size());

    // `instances()` is in storage order (static first), so every check goes through
    // the manager's own mapping back to the content index. Walking the mapping instead
    // of assuming identity is also what makes the mapping itself verified: a wrong
    // slot would show up here as an instance whose fields belong to another one.
    for (size_t content_index = 0; content_index < scene.instances.size(); ++content_index)
    {
        const InstanceDesc& desc = scene.instances[content_index];
        const MaterialDesc& material = scene.materials[desc.material];
        const SceneManager::RuntimeInstance& runtime = manager.instances()[manager.instance_slots()[content_index]];

        if (runtime.material != desc.material || runtime.mesh != desc.mesh)
        {
            ++failures;
            std::printf("FAIL instances[%zu]: material or mesh index not carried over\n", content_index);
            return;
        }
        if (!same_vec4(runtime.color, material.base_color))
        {
            ++failures;
            std::printf("FAIL instances[%zu]: color mismatch\n", content_index);
            return;
        }
        if (runtime.params.y != material.metallic || runtime.params.z != material.roughness ||
            runtime.params.w != material.emissive || runtime.material_params.x != material.normal_strength ||
            runtime.material_params.y != material.alpha_cutoff || runtime.alpha_mode != effective_alpha_mode(material))
        {
            ++failures;
            std::printf("FAIL instances[%zu]: material params mismatch\n", content_index);
            return;
        }
        if (!same_vec3(runtime.position, desc.position) || runtime.is_static != desc.is_static)
        {
            ++failures;
            std::printf("FAIL instances[%zu]: position or static flag mismatch\n", content_index);
            return;
        }
    }
    std::printf("  manager: %u instances carry their material and position\n", manager.instance_count());
}

// The storage partition is what lets the static prefix be uploaded once: every static
// instance must land before every dynamic one, and the two counts must add up.
void test_manager_partitions_static_before_dynamic()
{
    const SceneData scene = build_stress_scene_data(demo_content(), 500, 4);
    SceneManager manager;
    std::vector<std::string> errors;
    CHECK(manager.apply(scene, demo_resolver, errors));
    if (!errors.empty())
    {
        return;
    }

    size_t expected_static = 0;
    for (const InstanceDesc& instance : scene.instances)
    {
        expected_static += instance.is_static ? 1 : 0;
    }
    CHECK(manager.static_count() == expected_static);
    CHECK(manager.dynamic_count() == scene.instances.size() - expected_static);
    CHECK(manager.static_count() + manager.dynamic_count() == manager.instance_count());

    // Every slot below static_count holds a static instance, and every slot at or
    // above it holds a dynamic one. This is the invariant the renderer relies on when
    // it writes only the tail of the object array.
    bool ordered = true;
    for (uint32_t slot = 0; slot < manager.instance_count(); ++slot)
    {
        const bool should_be_static = slot < manager.static_count();
        if (manager.instances()[slot].is_static != should_be_static)
        {
            ordered = false;
        }
    }
    CHECK(ordered);

    // The mapping has to be a permutation: every slot used exactly once.
    std::vector<uint32_t> seen(manager.instance_count(), 0);
    bool permutation = true;
    for (uint32_t slot : manager.instance_slots())
    {
        if (slot >= seen.size() || seen[slot] != 0)
        {
            permutation = false;
            break;
        }
        seen[slot] = 1;
    }
    CHECK(permutation);
    std::printf("  partition: %u static then %u dynamic, mapping is a permutation\n", manager.static_count(),
                manager.dynamic_count());
}

void test_manager_texel_slots_come_from_the_material()
{
    const SceneData scene = build_demo_scene_data(demo_content());
    SceneManager manager;
    std::vector<std::string> errors;
    CHECK(manager.apply(scene, demo_resolver, errors));
    if (!errors.empty())
    {
        return;
    }
    for (size_t content_index = 0; content_index < scene.instances.size(); ++content_index)
    {
        const int32_t expected =
            demo_resolver(scene.materials[scene.instances[content_index].material].base_color_texture);
        const SceneManager::RuntimeInstance& runtime = manager.instances()[manager.instance_slots()[content_index]];
        if (runtime.texture_slot != expected)
        {
            ++failures;
            std::printf("FAIL instances[%zu]: texture slot %d, expected %d\n", content_index, runtime.texture_slot,
                        expected);
            return;
        }
        if (static_cast<int32_t>(runtime.params.x) != expected)
        {
            ++failures;
            std::printf("FAIL instances[%zu]: params.x does not match the resolved slot\n", content_index);
            return;
        }
    }
}

// The static flag is the storage decision's only input, so a scene where it disagrees
// with the motion list must not reach the runtime.
void test_manager_rejects_a_dynamic_instance_with_no_motion()
{
    SceneData scene = build_stress_scene_data(demo_content(), 8, 1);
    scene.instances[0].is_static = false;

    SceneManager manager;
    std::vector<std::string> errors;
    CHECK(!manager.apply(scene, demo_resolver, errors));
    bool mentioned = false;
    for (const std::string& error : errors)
    {
        if (error.find("no motion drives it") != std::string::npos)
        {
            mentioned = true;
        }
    }
    CHECK(mentioned);
}

// The motion driver has to reproduce the transform the content describes: an instance
// orbiting at w radians/second has moved by exactly that angle a second later.
void test_motion_driver_advances_by_the_authored_rate()
{
    SceneData scene;
    MeshDesc mesh{};
    mesh.source = MeshDesc::Source::BuiltinCube;
    mesh.bounds_radius = 1.0f;
    scene.meshes.push_back(mesh);
    MaterialDesc material{};
    scene.materials.push_back(material);

    InstanceDesc instance{};
    instance.position = glm::vec3(5.0f, 0.0f, 0.0f);
    instance.is_static = false;
    scene.instances.push_back(instance);
    // A quarter turn per second around the origin.
    scene.motions.push_back({0, glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(0.0f), 1.57079632679f});

    SceneManager manager;
    std::vector<std::string> errors;
    CHECK(manager.apply(scene, demo_resolver, errors));
    if (!errors.empty())
    {
        return;
    }

    manager.update(0.0f);
    const glm::vec3 at_zero = glm::vec3(manager.instances()[0].transform * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    CHECK(std::abs(at_zero.x - 5.0f) < 1e-5f);

    manager.update(1.0f);
    const glm::vec3 at_one = glm::vec3(manager.instances()[0].transform * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    // A quarter turn about +Y sends (5,0,0) to (0,0,-5) in a right-handed frame.
    CHECK(std::abs(at_one.x) < 1e-4f);
    CHECK(std::abs(at_one.z + 5.0f) < 1e-4f);
}

// Orbiting about a point that is not the origin has to leave that point fixed.
void test_motion_driver_orbits_around_its_origin()
{
    SceneData scene;
    MeshDesc mesh{};
    mesh.source = MeshDesc::Source::BuiltinCube;
    mesh.bounds_radius = 1.0f;
    scene.meshes.push_back(mesh);
    scene.materials.push_back(MaterialDesc{});

    InstanceDesc instance{};
    instance.position = glm::vec3(3.0f, 1.0f, 0.0f);
    instance.is_static = false;
    scene.instances.push_back(instance);
    scene.motions.push_back({0, glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(1.0f, 1.0f, 0.0f), 1.0f});

    SceneManager manager;
    std::vector<std::string> errors;
    CHECK(manager.apply(scene, demo_resolver, errors));
    if (!errors.empty())
    {
        return;
    }
    // The pivot itself is not an instance, but the offset from it must stay rigid: two
    // different times must give the same distance to the pivot.
    manager.update(0.7f);
    const glm::vec3 pivot(1.0f, 1.0f, 0.0f);
    const glm::vec3 at_one = glm::vec3(manager.instances()[0].transform * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    manager.update(2.9f);
    const glm::vec3 at_two = glm::vec3(manager.instances()[0].transform * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    CHECK(std::abs(glm::length(at_one - pivot) - glm::length(at_two - pivot)) < 1e-4f);
    CHECK(std::abs(glm::length(at_one - pivot) - 2.0f) < 1e-4f);
}

// The coarse level's bounds have to contain what they claim: a chunk box that does not
// enclose its instances is a chunk that will cull something visible. This is checked
// against each instance's own world-space box, computed independently here.
void test_chunk_bounds_contain_their_instances()
{
    const SceneData scene = build_stress_scene_data(demo_content(), 2000, 4);
    SceneManager manager;
    std::vector<std::string> errors;
    CHECK(manager.apply(scene, demo_resolver, errors));
    // The renderer supplies the real mesh bounds; without them the grid falls back to
    // the description's placeholder radius, which is not what this test is about.
    std::vector<glm::vec4> mesh_bounds;
    for (const MeshDesc& mesh : scene.meshes)
    {
        mesh_bounds.push_back(glm::vec4(mesh.bounds_center, mesh.bounds_radius));
    }
    manager.set_mesh_bounds(mesh_bounds);
    if (!errors.empty())
    {
        return;
    }

    CHECK(!manager.chunks().empty());
    // Chunk bounds accumulate the same AABBs this test recomputes, but in float and in a
    // different order, so an instance's bound can differ from the chunk's in the last
    // bits. The tolerance has to be applied in the direction that makes containment
    // easier, or a bound that matches exactly would be reported as outside.
    const float epsilon = 1e-3f;
    size_t checked = 0;
    for (const SceneManager::Chunk& chunk : manager.chunks())
    {
        // A chunk with nothing in it would have inverted bounds; the builder does not
        // create those.
        CHECK(chunk.instance_count() > 0);
        CHECK(chunk.bounds_min.x <= chunk.bounds_max.x);
        CHECK(chunk.bounds_min.y <= chunk.bounds_max.y);
        CHECK(chunk.bounds_min.z <= chunk.bounds_max.z);

        const auto contains = [&](uint32_t instance_index)
        {
            // Chunk members are storage slots into the runtime list.
            const SceneManager::RuntimeInstance& runtime = manager.instances()[instance_index];
            const MeshDesc& mesh = scene.meshes[runtime.mesh];
            const float radius = mesh.bounds_radius * runtime.radius_scale;
            const glm::vec3 center = glm::vec3(runtime.transform * glm::vec4(mesh.bounds_center, 1.0f));
            const glm::vec3 lo = center - glm::vec3(radius);
            const glm::vec3 hi = center + glm::vec3(radius);
            return glm::all(glm::greaterThanEqual(lo + glm::vec3(epsilon), chunk.bounds_min)) &&
                glm::all(glm::lessThanEqual(hi - glm::vec3(epsilon), chunk.bounds_max));
        };
        for (uint32_t instance_index : chunk.static_instances)
        {
            ++checked;
            if (!contains(instance_index))
            {
                ++failures;
                const SceneManager::RuntimeInstance& runtime = manager.instances()[instance_index];
                const MeshDesc& mesh = scene.meshes[runtime.mesh];
                const float radius = mesh.bounds_radius * runtime.radius_scale;
                const glm::vec3 center = glm::vec3(runtime.transform * glm::vec4(mesh.bounds_center, 1.0f));
                std::printf("FAIL chunk(%d,%d,%d) does not contain static instance %u\n", chunk.cell_x, chunk.cell_y,
                            chunk.cell_z, instance_index);
                std::printf("     chunk  [%.2f %.2f %.2f] .. [%.2f %.2f %.2f]\n", chunk.bounds_min.x,
                            chunk.bounds_min.y, chunk.bounds_min.z, chunk.bounds_max.x, chunk.bounds_max.y,
                            chunk.bounds_max.z);
                std::printf("     inst   [%.2f %.2f %.2f] .. [%.2f %.2f %.2f]  (mesh %u radius %.3f scale %.3f)\n",
                            center.x - radius, center.y - radius, center.z - radius, center.x + radius,
                            center.y + radius, center.z + radius, runtime.mesh, static_cast<double>(mesh.bounds_radius),
                            static_cast<double>(runtime.radius_scale));
                return;
            }
        }
        for (uint32_t instance_index : chunk.dynamic_instances)
        {
            ++checked;
            if (!contains(instance_index))
            {
                ++failures;
                std::printf("FAIL chunk(%d,%d,%d) does not contain dynamic instance %u\n", chunk.cell_x, chunk.cell_y,
                            chunk.cell_z, instance_index);
                return;
            }
        }
    }
    std::printf("  chunks: %zu bounds enclose %zu placements\n", manager.chunks().size(), checked);
}

// A grid where one cell holds everything is no grid at all, and one where every cell
// holds a single instance is not a coarse level either. Both failure modes are silent
// without a distribution.
void test_chunk_distribution_is_not_degenerate()
{
    const SceneData scene = build_stress_scene_data(demo_content(), 50000, 8);
    SceneManager manager;
    std::vector<std::string> errors;
    CHECK(manager.apply(scene, demo_resolver, errors));
    if (!errors.empty())
    {
        return;
    }
    CHECK(!manager.chunks().empty());
    CHECK(manager.chunks().size() > 1);

    // Every indexed instance appears at least once, and no instance count is absurd.
    size_t placements = 0;
    size_t largest = 0;
    for (const SceneManager::Chunk& chunk : manager.chunks())
    {
        placements += chunk.instance_count();
        largest = std::max<size_t>(largest, chunk.instance_count());
    }
    const size_t indexed = scene.instances.size() - manager.oversized_instances().size();
    // Conservative registration means an instance may appear in several chunks, but
    // never fewer than one.
    CHECK(placements >= indexed);
    // The ground plane is the scene's oversized instance; if it were in the grid, every
    // chunk would hold it and `largest` would include it everywhere.
    CHECK(!manager.oversized_instances().empty());
    CHECK(largest < indexed);
    CHECK(manager.chunk_size() > 0.0f);

    const std::string histogram = manager.chunk_histogram();
    CHECK(histogram.find("histogram=[") != std::string::npos);
    std::printf("  %s\n", histogram.c_str());
}

// A scene whose instances all move has nothing to put in a static prefix, and one where
// everything is oversized has no grid -- neither may crash or divide by zero.
void test_chunk_edge_cases()
{
    {
        SceneData scene = build_stress_scene_data(demo_content(), 1, 1);
        SceneManager manager;
        std::vector<std::string> errors;
        CHECK(manager.apply(scene, demo_resolver, errors));
        CHECK(!manager.chunks().empty() || !manager.oversized_instances().empty());
        CHECK(!manager.chunk_histogram().empty());
    }
    {
        // An empty scene: no instances at all.
        SceneData scene;
        MeshDesc mesh{};
        mesh.bounds_radius = 1.0f;
        scene.meshes.push_back(mesh);
        scene.materials.push_back(MaterialDesc{});
        SceneManager manager;
        std::vector<std::string> errors;
        CHECK(manager.apply(scene, demo_resolver, errors));
        CHECK(manager.chunks().empty());
        CHECK(manager.oversized_instances().empty());
        CHECK(manager.chunk_histogram() == "no chunks");
    }
}

void test_manager_reports_an_unresolvable_texture()
{
    const SceneData scene = build_demo_scene_data(demo_content());
    SceneManager manager;
    std::vector<std::string> errors;
    // A resolver that can satisfy nothing: the manager must refuse rather than hand
    // the renderer an instance pointing at slot -1.
    CHECK(!manager.apply(scene, [](const TextureRef&) { return -1; }, errors));
    CHECK(!errors.empty());
}

void test_manager_streamed_instance_appends()
{
    const SceneData scene = build_demo_scene_data(demo_content());
    SceneManager manager;
    std::vector<std::string> errors;
    CHECK(manager.apply(scene, demo_resolver, errors));
    const uint32_t before = manager.instance_count();
    const uint32_t scene_static_count = manager.static_count();

    MeshDesc mesh{};
    mesh.source = MeshDesc::Source::Model;
    mesh.bounds_radius = 1.0f;
    MaterialDesc material{};
    material.base_color = glm::vec4(0.42f, 0.82f, 0.92f, 1.0f);
    material.base_color_texture = procedural_ref(ProceduralTexture::Checker);
    InstanceDesc instance{};
    instance.position = glm::vec3(1.0f, 2.0f, 3.0f);
    instance.is_static = false;

    const uint32_t index = manager.add_streamed_instance(4, mesh, material, instance, demo_resolver);
    CHECK(manager.instance_count() == before + 1);
    CHECK(same_vec4(manager.instances()[index].color, material.base_color));

    // The instance carries the *renderer's* mesh id, not this table's mesh index: the two
    // tables have different lengths (one entry per scene mesh here, one per drawable mesh
    // there), and the renderer is the one that indexes a mesh table with it.
    CHECK(manager.instances()[index].mesh_id == 4u);

    // Appended instances are dynamic and must land after every existing one, so the
    // static prefix the renderer uploads once never moves.
    CHECK(manager.static_count() == scene_static_count);
    CHECK(index >= manager.static_count());

    // A second instance of the same mesh reuses its record and carries the same id. Getting
    // this wrong is what the id parameter exists to prevent: the streamed crown used to give
    // its four instances the ids 4, 5, 6 and 7 while the renderer had one entry at 4, so
    // three of them indexed past the end of the renderer's mesh table.
    const uint32_t mesh_count_before = manager.mesh_count();
    InstanceDesc second = instance;
    second.position = glm::vec3(-1.0f, 2.0f, -3.0f);
    const uint32_t second_index = manager.add_streamed_instance(4, mesh, material, second, demo_resolver);
    CHECK(manager.instance_count() == before + 2);
    CHECK(manager.mesh_count() == mesh_count_before); // shared, not appended again
    CHECK(manager.instances()[second_index].mesh_id == 4u);
    CHECK(manager.instances()[second_index].mesh == manager.instances()[index].mesh);

    // The appended instance orbits, so it must have moved by the time it is updated.
    manager.update(2.0f);
    const glm::vec3 moved = glm::vec3(manager.instances()[index].transform * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    CHECK(glm::length(moved - instance.position) > 0.1f);
}

} // namespace

int main()
{
    test_gallery_round_trips_exactly();
    test_stress_scene_round_trips_exactly();
    test_round_trip_preserves_a_single_instance();
    test_dump_of_a_dump_is_identical();

    test_minimal_scene_loads();
    test_syntax_error_names_the_byte();
    test_root_must_be_an_object();
    test_out_of_range_reference_names_the_field();
    test_bad_type_names_the_field();
    test_unknown_enum_value_lists_the_alternatives();
    test_unknown_key_is_a_warning_not_an_error();
    test_non_normalized_quaternion_is_rejected();
    test_missing_file_is_reported();
    test_unimplemented_light_type_is_refused_by_the_manager();

    test_manager_preserves_instance_order_and_materials();
    test_manager_partitions_static_before_dynamic();
    test_manager_texel_slots_come_from_the_material();
    test_manager_rejects_a_dynamic_instance_with_no_motion();
    test_motion_driver_advances_by_the_authored_rate();
    test_motion_driver_orbits_around_its_origin();
    test_chunk_bounds_contain_their_instances();
    test_chunk_distribution_is_not_degenerate();
    test_chunk_edge_cases();
    test_manager_reports_an_unresolvable_texture();
    test_manager_streamed_instance_appends();

    std::printf("test_scene_file: %s (%d failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
