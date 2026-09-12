#include "scene/model_probe.hpp"

#include <cgltf.h>

namespace vkengine
{

bool probe_model(const std::filesystem::path& file, const std::string& path, SceneContentInfo::Model& out,
                 std::string& error)
{
    out = SceneContentInfo::Model{};
    out.path = path;

    cgltf_options options{};
    cgltf_data* data = nullptr;
    const std::string file_name = file.string();
    if (cgltf_parse_file(&options, file_name.c_str(), &data) != cgltf_result_success || data == nullptr)
    {
        error = "cannot parse '" + file_name + "' as glTF";
        return false;
    }

    // Primitive count, counted the way the loader counts it: triangles only. A primitive of
    // another type is skipped there with a warning, and a scene that counted it here would emit a
    // mesh record the loader never fills.
    uint32_t primitives = 0;
    for (cgltf_size mi = 0; mi < data->meshes_count; ++mi)
    {
        for (cgltf_size pi = 0; pi < data->meshes[mi].primitives_count; ++pi)
        {
            if (data->meshes[mi].primitives[pi].type == cgltf_primitive_type_triangles)
            {
                ++primitives;
            }
        }
    }
    if (primitives == 0)
    {
        error = "'" + file_name + "' has no triangle primitives";
        cgltf_free(data);
        return false;
    }
    out.meshes = primitives;

    // Every texture in the file, which is what the loader decodes.
    out.textures.resize(data->textures_count);

    // Whether a texture carries colour or data is a property of how it is used, not of the image:
    // the loader decides it from the material slots it appears in, and so does this. Only the
    // distinction the renderer acts on is reproduced -- a normal or metallic-roughness map is
    // linear and must not be sRGB-decoded, everything else is colour.
    for (cgltf_size m = 0; m < data->materials_count; ++m)
    {
        const cgltf_material& material = data->materials[m];
        const cgltf_texture_view* data_views[] = {&material.normal_texture, &material.occlusion_texture,
                                                  &material.pbr_metallic_roughness.metallic_roughness_texture};
        for (const cgltf_texture_view* view : data_views)
        {
            if (view->texture != nullptr)
            {
                const cgltf_size index = static_cast<cgltf_size>(view->texture - data->textures);
                if (index < out.textures.size())
                {
                    out.textures[index].role = SceneContentInfo::ModelTexture::Role::Linear;
                }
            }
        }
        // The base-colour map of the first material that has one, which is what a scene naming a
        // model without naming a texture means.
        if (out.base_color_texture < 0 && material.has_pbr_metallic_roughness &&
            material.pbr_metallic_roughness.base_color_texture.texture != nullptr)
        {
            out.base_color_texture = static_cast<int32_t>(material.pbr_metallic_roughness.base_color_texture.texture -
                                                          data->textures);
        }
    }

    cgltf_free(data);
    return true;
}

} // namespace vkengine
