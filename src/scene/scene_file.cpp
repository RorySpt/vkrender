#include "scene/scene_file.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <sstream>

namespace vkengine
{

// The scene format this build writes and the newest it reads.
//
// Version 2 added the material's alpha_mode/alpha_cutoff. It is a compatible addition --
// a version 1 file simply does not carry them, and the legacy has_alpha flag still means
// what it always did -- so the version exists to refuse a *newer* file, not to branch on
// behaviour here.
inline constexpr uint32_t kSceneFormatVersion = 2;

namespace
{

    using Json = nlohmann::json;

    // ---------------------------------------------------------------------------
    // Small field readers. Each one reports through the diagnostic list and leaves the
    // caller's value untouched on failure, so a partially bad file still produces a
    // usable scene plus a list of what was wrong with it.
    // ---------------------------------------------------------------------------

    class Reader
    {
    public:
        explicit Reader(SceneLoadResult& result) : result_(result) {}

        void error(std::string path, std::string message)
        {
            result_.errors.push_back({std::move(path), std::move(message)});
        }

        void warn(std::string path, std::string message)
        {
            result_.warnings.push_back({std::move(path), std::move(message)});
        }

        bool has(const Json& object, const char* key) const { return object.contains(key); }

        // Reports every key present in `object` that is not in `known`. A scene file is
        // written by hand, so a misspelled key is likely; silently ignoring it would make
        // the typo invisible.
        void check_known_keys(const Json& object, const std::string& path, std::initializer_list<const char*> known)
        {
            if (!object.is_object())
            {
                return;
            }
            for (const auto& [key, value] : object.items())
            {
                (void)value;
                bool found = false;
                for (const char* candidate : known)
                {
                    if (key == candidate)
                    {
                        found = true;
                        break;
                    }
                }
                if (!found)
                {
                    warn(path.empty() ? key : path + "." + key, "unknown key, ignored");
                }
            }
        }

        bool number(const Json& object, const char* key, const std::string& path, float& out, float fallback)
        {
            out = fallback;
            if (!object.contains(key))
            {
                return true;
            }
            const Json& value = object.at(key);
            if (!value.is_number())
            {
                error(path + "." + key, "expected a number");
                return false;
            }
            out = value.get<float>();
            return true;
        }

        bool unsigned_int(const Json& object, const char* key, const std::string& path, uint32_t& out,
                          uint32_t fallback)
        {
            out = fallback;
            if (!object.contains(key))
            {
                return true;
            }
            const Json& value = object.at(key);
            if (!value.is_number_unsigned() && !(value.is_number_integer() && value.get<int64_t>() >= 0))
            {
                error(path + "." + key, "expected a non-negative integer");
                return false;
            }
            out = value.get<uint32_t>();
            return true;
        }

        bool boolean(const Json& object, const char* key, const std::string& path, bool& out, bool fallback)
        {
            out = fallback;
            if (!object.contains(key))
            {
                return true;
            }
            if (!object.at(key).is_boolean())
            {
                error(path + "." + key, "expected true or false");
                return false;
            }
            out = object.at(key).get<bool>();
            return true;
        }

        bool string_field(const Json& object, const char* key, const std::string& path, std::string& out,
                          const std::string& fallback)
        {
            out = fallback;
            if (!object.contains(key))
            {
                return true;
            }
            if (!object.at(key).is_string())
            {
                error(path + "." + key, "expected a string");
                return false;
            }
            out = object.at(key).get<std::string>();
            return true;
        }

        // A fixed-length float array, which is how every vector and quaternion is
        // written. `min`/`max` are the count range accepted.
        bool floats(const Json& object, const char* key, const std::string& path, float* out, size_t count)
        {
            if (!object.contains(key))
            {
                return true;
            }
            const Json& value = object.at(key);
            if (!value.is_array() || value.size() != count)
            {
                error(path + "." + key, "expected an array of " + std::to_string(count) + " numbers");
                return false;
            }
            for (size_t i = 0; i < count; ++i)
            {
                if (!value[i].is_number())
                {
                    error(path + "." + key + "[" + std::to_string(i) + "]", "expected a number");
                    return false;
                }
                out[i] = value[i].get<float>();
            }
            return true;
        }

        bool vec3(const Json& object, const char* key, const std::string& path, glm::vec3& out)
        {
            float values[3] = {out.x, out.y, out.z};
            if (!floats(object, key, path, values, 3))
            {
                return false;
            }
            out = glm::vec3(values[0], values[1], values[2]);
            return true;
        }

        bool vec4(const Json& object, const char* key, const std::string& path, glm::vec4& out)
        {
            float values[4] = {out.x, out.y, out.z, out.w};
            if (!floats(object, key, path, values, 4))
            {
                return false;
            }
            out = glm::vec4(values[0], values[1], values[2], values[3]);
            return true;
        }

        // A quaternion is written [w, x, y, z], matching glm's constructor order, so a
        // reader does not have to remember a different convention from the code.
        bool quat(const Json& object, const char* key, const std::string& path, glm::quat& out)
        {
            float values[4] = {out.w, out.x, out.y, out.z};
            if (!floats(object, key, path, values, 4))
            {
                return false;
            }
            out = glm::quat(values[0], values[1], values[2], values[3]);
            return true;
        }

        // An enum written by name. Numbers are rejected rather than guessed at: a bare
        // `2` in a file gives the reader no way to tell whether the author meant the third
        // light type or made a typo.
        template <typename Enum>
        bool enum_field(const Json& object, const char* key, const std::string& path, Enum& out,
                        const std::pair<const char*, Enum>* names, size_t count)
        {
            if (!object.contains(key))
            {
                return true;
            }
            const Json& value = object.at(key);
            if (!value.is_string())
            {
                error(path + "." + key, "expected one of the names " + name_list(names, count) + " (not a number)");
                return false;
            }
            const std::string text = value.get<std::string>();
            for (size_t i = 0; i < count; ++i)
            {
                if (text == names[i].first)
                {
                    out = names[i].second;
                    return true;
                }
            }
            error(path + "." + key, "'" + text + "' is not one of " + name_list(names, count));
            return false;
        }

        // The list form forwards, for the call sites whose names are written out where they are
        // used. A table the caller owns should be passed whole instead: the procedural pattern
        // names used to be spelled out one index at a time here, and the copy stopped one entry
        // short of the table -- so the last pattern could be written to a file but never read back.
        template <typename Enum>
        bool enum_field(const Json& object, const char* key, const std::string& path, Enum& out,
                        const std::initializer_list<std::pair<const char*, Enum>>& names)
        {
            return enum_field(object, key, path, out, names.begin(), names.size());
        }

        bool required_object_array(const Json& root, const char* key, std::vector<Json>& out)
        {
            if (!root.contains(key))
            {
                return true;
            }
            const Json& value = root.at(key);
            if (!value.is_array())
            {
                error(key, "expected an array");
                return false;
            }
            for (size_t i = 0; i < value.size(); ++i)
            {
                if (!value[i].is_object())
                {
                    error(std::string(key) + "[" + std::to_string(i) + "]", "expected an object");
                    return false;
                }
                out.push_back(value[i]);
            }
            return true;
        }

    private:
        template <typename Enum>
        static std::string name_list(const std::pair<const char*, Enum>* names, size_t count)
        {
            std::string text;
            for (size_t i = 0; i < count; ++i)
            {
                if (!text.empty())
                {
                    text += ", ";
                }
                text += names[i].first;
            }
            return text;
        }

        SceneLoadResult& result_;
    };

    constexpr std::pair<const char*, MeshDesc::Source> kMeshSources[] = {
        {"cube", MeshDesc::Source::BuiltinCube},
        {"ground_plane", MeshDesc::Source::BuiltinGroundPlane},
        {"model", MeshDesc::Source::Model},
    };

    constexpr std::pair<const char*, TextureRef::Source> kTextureSources[] = {
        {"procedural", TextureRef::Source::Procedural},
        {"model", TextureRef::Source::Model},
        {"file", TextureRef::Source::File},
    };

    constexpr std::pair<const char*, LightDesc::Type> kLightTypes[] = {
        {"directional", LightDesc::Type::Directional},
        {"point", LightDesc::Type::Point},
        {"spot", LightDesc::Type::Spot},
        {"area", LightDesc::Type::Area},
    };

    // Pattern names, so a material says "checker" rather than 1. The ids are declared in
    // scene_data.hpp; this is the name table for them.
    constexpr std::pair<const char*, ProceduralTexture::Id> kProceduralNames[] = {
        {"checker", ProceduralTexture::Checker},      {"stripes", ProceduralTexture::Stripes},
        {"alpha_mask", ProceduralTexture::AlphaMask}, {"rings", ProceduralTexture::Rings},
        {"noise", ProceduralTexture::Noise},          {"ground", ProceduralTexture::Ground},
        {"normal_map", ProceduralTexture::NormalMap}, {"neutral", ProceduralTexture::Neutral},
    };

    const char* procedural_name(ProceduralTexture::Id id)
    {
        for (const auto& [name, value] : kProceduralNames)
        {
            if (value == id)
            {
                return name;
            }
        }
        return "neutral";
    }

    std::string procedural_name_or_number(uint32_t index)
    {
        if (index < ProceduralTexture::Count)
        {
            return procedural_name(static_cast<ProceduralTexture::Id>(index));
        }
        return std::to_string(index);
    }

    // ---------------------------------------------------------------------------
    // Readers
    // ---------------------------------------------------------------------------

    void read_mesh(Reader& reader, const Json& object, const std::string& path, MeshDesc& mesh)
    {
        reader.check_known_keys(object, path,
                                {"source", "model", "model_mesh", "bounds_center", "bounds_radius"});
        reader.enum_field(object, "source", path, mesh.source,
                          {{kMeshSources[0].first, kMeshSources[0].second},
                           {kMeshSources[1].first, kMeshSources[1].second},
                           {kMeshSources[2].first, kMeshSources[2].second}});
        // Which glTF, relative to the asset directory. Absent means the built-in model.
        reader.string_field(object, "model", path, mesh.model_path, mesh.model_path);
        reader.unsigned_int(object, "model_mesh", path, mesh.model_mesh, mesh.model_mesh);
        reader.vec3(object, "bounds_center", path, mesh.bounds_center);
        reader.number(object, "bounds_radius", path, mesh.bounds_radius, mesh.bounds_radius);
    }

    void read_texture_ref(Reader& reader, const Json& object, const std::string& path, TextureRef& ref)
    {
        reader.check_known_keys(object, path, {"source", "pattern", "slot", "model"});
        TextureRef::Source source = ref.source;
        if (reader.enum_field(object, "source", path, source,
                              {{kTextureSources[0].first, kTextureSources[0].second},
                               {kTextureSources[1].first, kTextureSources[1].second},
                               {kTextureSources[2].first, kTextureSources[2].second}}))
        {
            ref.source = source;
        }

        switch (ref.source)
        {
            case TextureRef::Source::Procedural:
            {
                // A pattern is named, not numbered: the ids are semantic and a bare index
                // would be unreadable in a file.
                ProceduralTexture::Id pattern = ProceduralTexture::Neutral;
                if (reader.enum_field(object, "pattern", path, pattern, kProceduralNames, std::size(kProceduralNames)))
                {
                    ref.index = pattern;
                }
                else if (object.contains("slot"))
                {
                    // Tolerate the numeric spelling so an older file still loads, but say so.
                    uint32_t slot = ref.index;
                    if (reader.unsigned_int(object, "slot", path, slot, ref.index))
                    {
                        ref.index = slot;
                        reader.warn(path, "'slot' is deprecated here; use 'pattern' with a name");
                    }
                }
                break;
            }
            case TextureRef::Source::Model:
                // Which glTF the texture comes from. Absent means the built-in model, which is
                // what a file written before models were addressable meant.
                reader.string_field(object, "model", path, ref.path, ref.path);
                reader.unsigned_int(object, "slot", path, ref.index, ref.index);
                break;
            case TextureRef::Source::File:
                reader.string_field(object, "path", path, ref.path, ref.path);
                break;
        }
    }

    void read_material(Reader& reader, const Json& object, const std::string& path, MaterialDesc& material)
    {
        reader.check_known_keys(object, path,
                                {"base_color", "metallic", "roughness", "normal_strength", "emissive", "has_alpha",
                                 "alpha_mode", "alpha_cutoff", "base_color_texture"});
        reader.vec4(object, "base_color", path, material.base_color);
        reader.number(object, "metallic", path, material.metallic, material.metallic);
        reader.number(object, "roughness", path, material.roughness, material.roughness);
        reader.number(object, "normal_strength", path, material.normal_strength, material.normal_strength);
        reader.number(object, "emissive", path, material.emissive, material.emissive);
        reader.number(object, "alpha_cutoff", path, material.alpha_cutoff, material.alpha_cutoff);
        reader.boolean(object, "has_alpha", path, material.has_alpha, material.has_alpha);
        // A named mode is the authority; the legacy flag below is only what a file written
        // before alpha_mode existed carries. The two are kept in step here so no reader of
        // the resulting MaterialDesc has to know which form the file used.
        if (object.contains("alpha_mode"))
        {
            std::string mode_name;
            if (reader.string_field(object, "alpha_mode", path, mode_name, std::string()) && !mode_name.empty())
            {
                AlphaMode mode = AlphaMode::Opaque;
                if (parse_alpha_mode(mode_name, mode))
                {
                    material.alpha_mode = mode;
                    material.has_alpha = mode == AlphaMode::Blend;
                }
                else
                {
                    reader.error(path + ".alpha_mode", "expected one of \"opaque\", \"mask\", \"blend\"");
                }
            }
        }
        if (object.contains("base_color_texture"))
        {
            if (!object.at("base_color_texture").is_object())
            {
                reader.error(path + ".base_color_texture", "expected an object");
            }
            else
            {
                read_texture_ref(reader, object.at("base_color_texture"), path + ".base_color_texture",
                                 material.base_color_texture);
            }
        }
    }

    void read_instance(Reader& reader, const Json& object, const std::string& path, InstanceDesc& instance)
    {
        reader.check_known_keys(object, path,
                                {"mesh", "material", "position", "rotation", "scale", "parent", "is_static"});
        reader.unsigned_int(object, "mesh", path, instance.mesh, instance.mesh);
        reader.unsigned_int(object, "material", path, instance.material, instance.material);
        reader.vec3(object, "position", path, instance.position);
        reader.quat(object, "rotation", path, instance.rotation);
        reader.vec3(object, "scale", path, instance.scale);
        if (object.contains("parent"))
        {
            if (object.at("parent").is_null())
            {
                instance.parent = InstanceDesc::kNoParent;
            }
            else
            {
                uint32_t parent = instance.parent;
                if (reader.unsigned_int(object, "parent", path, parent, instance.parent))
                {
                    instance.parent = parent;
                }
            }
        }
        reader.boolean(object, "is_static", path, instance.is_static, instance.is_static);
    }

    void read_light(Reader& reader, const Json& object, const std::string& path, LightDesc& light)
    {
        reader.check_known_keys(object, path, {"type", "position", "direction", "radius", "color", "intensity"});
        reader.enum_field(object, "type", path, light.type,
                          {{kLightTypes[0].first, kLightTypes[0].second},
                           {kLightTypes[1].first, kLightTypes[1].second},
                           {kLightTypes[2].first, kLightTypes[2].second},
                           {kLightTypes[3].first, kLightTypes[3].second}});
        reader.vec3(object, "position", path, light.position);
        reader.vec3(object, "direction", path, light.direction);
        reader.number(object, "radius", path, light.radius, light.radius);
        reader.vec4(object, "color", path, light.color);
        reader.number(object, "intensity", path, light.intensity, light.intensity);
    }

    void read_motion(Reader& reader, const Json& object, const std::string& path, MotionDesc& motion)
    {
        reader.check_known_keys(object, path, {"instance", "axis", "origin", "radians_per_second"});
        reader.unsigned_int(object, "instance", path, motion.instance, motion.instance);
        reader.vec3(object, "axis", path, motion.axis);
        reader.vec3(object, "origin", path, motion.origin);
        reader.number(object, "radians_per_second", path, motion.radians_per_second, motion.radians_per_second);
    }

    // ---------------------------------------------------------------------------
    // Writers
    // ---------------------------------------------------------------------------

    Json write_vec3(const glm::vec3& v) { return Json::array({v.x, v.y, v.z}); }
    Json write_vec4(const glm::vec4& v) { return Json::array({v.x, v.y, v.z, v.w}); }
    // [w, x, y, z], the same order the reader expects and glm's constructor takes.
    Json write_quat(const glm::quat& q) { return Json::array({q.w, q.x, q.y, q.z}); }

    Json write_texture_ref(const TextureRef& ref)
    {
        Json object;
        switch (ref.source)
        {
            case TextureRef::Source::Procedural:
                object["source"] = "procedural";
                object["pattern"] = procedural_name_or_number(ref.index);
                break;
            case TextureRef::Source::Model:
                object["source"] = "model";
                // Written only when it names something: a file that means the built-in model
                // should read as not naming one.
                if (!ref.path.empty())
                {
                    object["model"] = ref.path;
                }
                object["slot"] = ref.index;
                break;
            case TextureRef::Source::File:
                object["source"] = "file";
                object["path"] = ref.path;
                break;
        }
        return object;
    }

    // The pretty printer puts one number per line, which turns a position into seven
    // lines and buries the structure of a 44-instance file. Vectors and quaternions are
    // the one place a scene file is read by eye, so they are collapsed back onto one
    // line each. This is formatting only: the text still parses to the same document.
    std::string compact_arrays(const std::string& text)
    {
        std::string out;
        out.reserve(text.size());
        size_t i = 0;
        while (i < text.size())
        {
            if (text[i] != '[')
            {
                out += text[i++];
                continue;
            }
            // Find the matching bracket, and note whether anything nested or string-like
            // appears inside; only a flat run of scalars is collapsed.
            size_t depth = 0;
            size_t end = std::string::npos;
            bool flattenable = true;
            bool has_nested_array = false;
            for (size_t j = i; j < text.size(); ++j)
            {
                const char c = text[j];
                if (c == '"')
                {
                    flattenable = false;
                    break;
                }
                if (c == '[')
                {
                    ++depth;
                    if (depth > 1)
                    {
                        has_nested_array = true;
                    }
                }
                else if (c == ']')
                {
                    --depth;
                    if (depth == 0)
                    {
                        end = j;
                        break;
                    }
                }
            }
            if (end == std::string::npos || has_nested_array || !flattenable)
            {
                out += text[i++];
                continue;
            }

            out += '[';
            bool first = true;
            std::string token;
            for (size_t j = i + 1; j <= end; ++j)
            {
                const char c = j == end ? ',' : text[j];
                if (c == ',' || c == '\n' || c == ' ')
                {
                    if (!token.empty())
                    {
                        if (!first)
                        {
                            out += ", ";
                        }
                        out += token;
                        token.clear();
                        first = false;
                    }
                    continue;
                }
                token += c;
            }
            out += ']';
            i = end + 1;
        }
        return out;
    }

} // namespace

SceneLoadResult scene_from_json(const std::string& text)
{
    SceneLoadResult result;
    Reader reader(result);

    Json root;
    try
    {
        root = Json::parse(text);
    }
    catch (const Json::parse_error& error)
    {
        // The parser reports a byte offset; naming it is the most useful thing a
        // syntax error can say without a full location-tracking parser.
        result.errors.push_back(
            {"", std::string("JSON syntax error at byte ") + std::to_string(error.byte) + ": " + error.what()});
        return result;
    }

    if (!root.is_object())
    {
        result.errors.push_back({"", "the document root must be an object"});
        return result;
    }

    reader.check_known_keys(root, "", {"format_version", "meshes", "materials", "instances", "lights", "motions"});

    // A file from a newer format is refused rather than read for the fields this build
    // happens to know: the ones it does not know are exactly the ones that would change
    // the image, and "it loaded, but not quite" is the failure mode this avoids.
    uint32_t format_version = 1;
    reader.unsigned_int(root, "format_version", "", format_version, 1);
    if (format_version > kSceneFormatVersion)
    {
        reader.error("format_version",
                     "scene format version " + std::to_string(format_version) +
                         " is newer than this build understands (up to " + std::to_string(kSceneFormatVersion) + ")");
    }

    // ---- meshes ----
    std::vector<Json> meshes;
    if (reader.required_object_array(root, "meshes", meshes))
    {
        for (size_t i = 0; i < meshes.size(); ++i)
        {
            MeshDesc mesh{};
            read_mesh(reader, meshes[i], "meshes[" + std::to_string(i) + "]", mesh);
            result.scene.meshes.push_back(mesh);
        }
    }

    // ---- materials ----
    std::vector<Json> materials;
    if (reader.required_object_array(root, "materials", materials))
    {
        for (size_t i = 0; i < materials.size(); ++i)
        {
            MaterialDesc material{};
            read_material(reader, materials[i], "materials[" + std::to_string(i) + "]", material);
            result.scene.materials.push_back(material);
        }
    }

    // ---- instances ----
    std::vector<Json> instances;
    if (reader.required_object_array(root, "instances", instances))
    {
        for (size_t i = 0; i < instances.size(); ++i)
        {
            InstanceDesc instance{};
            read_instance(reader, instances[i], "instances[" + std::to_string(i) + "]", instance);
            result.scene.instances.push_back(instance);
        }
    }

    // ---- lights ----
    std::vector<Json> lights;
    if (reader.required_object_array(root, "lights", lights))
    {
        for (size_t i = 0; i < lights.size(); ++i)
        {
            LightDesc light{};
            read_light(reader, lights[i], "lights[" + std::to_string(i) + "]", light);
            result.scene.lights.push_back(light);
        }
    }

    // ---- motions ----
    std::vector<Json> motions;
    if (reader.required_object_array(root, "motions", motions))
    {
        for (size_t i = 0; i < motions.size(); ++i)
        {
            MotionDesc motion{};
            read_motion(reader, motions[i], "motions[" + std::to_string(i) + "]", motion);
            result.scene.motions.push_back(motion);
        }
    }

    // The same validation the runtime applies, so "the file parsed" and "the scene is
    // usable" are not two different bars. Its messages carry the same paths.
    if (result.errors.empty())
    {
        const SceneValidationResult validation = validate_scene_data(result.scene);
        for (const std::string& error : validation.errors)
        {
            result.errors.push_back({"", error});
        }
    }
    return result;
}

SceneLoadResult load_scene_file(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        SceneLoadResult result;
        result.errors.push_back({"", "cannot open '" + path + "' for reading"});
        return result;
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    SceneLoadResult result = scene_from_json(buffer.str());
    if (!result.ok())
    {
        // Say which file, once, rather than repeating it in every diagnostic.
        result.errors.front().path =
            path + (result.errors.front().path.empty() ? "" : ":" + result.errors.front().path);
    }
    return result;
}

std::string scene_to_json(const SceneData& scene)
{
    Json root;
    root["format_version"] = kSceneFormatVersion;

    // `setprecision` matters: the round trip has to be exact, and the default
    // six significant digits loses the low bits of a float.
    root["meshes"] = Json::array();
    for (const MeshDesc& mesh : scene.meshes)
    {
        Json object;
        switch (mesh.source)
        {
            case MeshDesc::Source::BuiltinCube:
                object["source"] = "cube";
                break;
            case MeshDesc::Source::BuiltinGroundPlane:
                object["source"] = "ground_plane";
                break;
            case MeshDesc::Source::Model:
                object["source"] = "model";
                // Only when it names something; see write_texture_ref.
                if (!mesh.model_path.empty())
                {
                    object["model"] = mesh.model_path;
                }
                break;
        }
        object["model_mesh"] = mesh.model_mesh;
        object["bounds_center"] = write_vec3(mesh.bounds_center);
        object["bounds_radius"] = mesh.bounds_radius;
        root["meshes"].push_back(object);
    }

    root["materials"] = Json::array();
    for (const MaterialDesc& material : scene.materials)
    {
        Json object;
        object["base_color"] = write_vec4(material.base_color);
        object["metallic"] = material.metallic;
        object["roughness"] = material.roughness;
        object["normal_strength"] = material.normal_strength;
        object["emissive"] = material.emissive;
        // The resolved mode, not the raw fields: a material that only carried the legacy
        // flag is written back naming what it actually rendered as, so a reader no longer
        // has to reproduce the fallback rule to know whether this blends.
        const AlphaMode alpha_mode = effective_alpha_mode(material);
        object["alpha_mode"] = alpha_mode_name(alpha_mode);
        object["alpha_cutoff"] = material.alpha_cutoff;
        // Kept in step for readers written before alpha_mode existed.
        object["has_alpha"] = alpha_mode == AlphaMode::Blend;
        object["base_color_texture"] = write_texture_ref(material.base_color_texture);
        root["materials"].push_back(object);
    }

    root["instances"] = Json::array();
    for (const InstanceDesc& instance : scene.instances)
    {
        Json object;
        object["mesh"] = instance.mesh;
        object["material"] = instance.material;
        object["position"] = write_vec3(instance.position);
        object["rotation"] = write_quat(instance.rotation);
        object["scale"] = write_vec3(instance.scale);
        // Written only when set: a flat scene should read as flat, and `null` is the
        // spelling the reader accepts for "no parent".
        object["parent"] = instance.parent == InstanceDesc::kNoParent ? Json(nullptr) : Json(instance.parent);
        object["is_static"] = instance.is_static;
        root["instances"].push_back(object);
    }

    root["lights"] = Json::array();
    for (const LightDesc& light : scene.lights)
    {
        Json object;
        switch (light.type)
        {
            case LightDesc::Type::Directional:
                object["type"] = "directional";
                break;
            case LightDesc::Type::Point:
                object["type"] = "point";
                break;
            case LightDesc::Type::Spot:
                object["type"] = "spot";
                break;
            case LightDesc::Type::Area:
                object["type"] = "area";
                break;
        }
        object["position"] = write_vec3(light.position);
        object["direction"] = write_vec3(light.direction);
        object["radius"] = light.radius;
        object["color"] = write_vec4(light.color);
        object["intensity"] = light.intensity;
        root["lights"].push_back(object);
    }

    root["motions"] = Json::array();
    for (const MotionDesc& motion : scene.motions)
    {
        Json object;
        object["instance"] = motion.instance;
        object["axis"] = write_vec3(motion.axis);
        object["origin"] = write_vec3(motion.origin);
        object["radians_per_second"] = motion.radians_per_second;
        root["motions"].push_back(object);
    }

    // The default float formatting is the shortest representation that still
    // round-trips exactly (nlohmann uses Grisu2 for this), which is what `--dump-scene`
    // needs: a lossy dump would make "export, edit, load" change the image.
    return compact_arrays(root.dump(2));
}

bool save_scene_file(const std::string& path, const SceneData& scene, std::string& error)
{
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file)
    {
        error = "cannot open '" + path + "' for writing";
        return false;
    }
    file << scene_to_json(scene) << '\n';
    if (!file)
    {
        error = "failed while writing '" + path + "'";
        return false;
    }
    return true;
}

} // namespace vkengine
