// Build-time GLSL validation.
//
// Shaders used to be compiled only at runtime, so a syntax or type error in a
// .glsl file was invisible to the build and to CI: it surfaced the next time the
// application started. This tool compiles every shaders/*.glsl with shaderc
// using the same target environment and optimization level the renderer uses, and
// exits non-zero with the compiler diagnostics when any of them fails. It is
// wired to the `shaders_check` target, which is part of ALL.
//
// It deliberately does not share the renderer's compilation helper: that one
// pulls in the runtime paths, logging and context headers, which would drag the
// whole engine into this tool. Keeping the tool standalone means the build can
// validate shaders without a device, a window or the engine libraries.

#include <shaderc/shaderc.hpp>
#include <spdlog/spdlog.h>

#include "backend/shader_includer.hpp"
#include "core/shader_config.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace
{

struct ShaderSource
{
    const char* file;
    shaderc_shader_kind kind;
};

// Keep in sync with kShaderFiles in renderer.cpp plus the IBL/sky compute shaders.
constexpr ShaderSource kShaders[] = {
    // The shared geometry stage, used by the G-Buffer, the depth prepass and the forward
    // colour pass; and the three fragment stages those passes pair it with.
    {"geometry.vert.glsl", shaderc_vertex_shader},
    {"scene.frag.glsl", shaderc_fragment_shader},
    {"gbuffer.frag.glsl", shaderc_fragment_shader},
    {"deferred_lighting.frag.glsl", shaderc_fragment_shader},
    // The alpha test shared by the depth prepass and the shadow cascades.
    {"mask_discard.frag.glsl", shaderc_fragment_shader},
    {"shadow.vert.glsl", shaderc_vertex_shader},
    {"post.vert.glsl", shaderc_vertex_shader},
    {"post.frag.glsl", shaderc_fragment_shader},
    {"sky.vert.glsl", shaderc_vertex_shader},
    {"sky.frag.glsl", shaderc_fragment_shader},
    {"sky.comp.glsl", shaderc_compute_shader},
    {"taa.vert.glsl", shaderc_vertex_shader},
    {"taa.frag.glsl", shaderc_fragment_shader},
    // Reuses taa.vert.glsl as its vertex stage, so only the fragment half is listed.
    {"depth_copy.frag.glsl", shaderc_fragment_shader},
    {"ssao.frag.glsl", shaderc_fragment_shader},
    {"ssao_blur.frag.glsl", shaderc_fragment_shader},
    {"bloom_down.frag.glsl", shaderc_fragment_shader},
    {"bloom_up.frag.glsl", shaderc_fragment_shader},
    {"cull.comp.glsl", shaderc_compute_shader},
    {"transparent_cull.comp.glsl", shaderc_compute_shader},
    {"hiz_build.comp.glsl", shaderc_compute_shader},
    {"hiz_decide.comp.glsl", shaderc_compute_shader},
    {"cluster.comp.glsl", shaderc_compute_shader},
    {"equirect_to_cubemap.comp.glsl", shaderc_compute_shader},
    {"irradiance.comp.glsl", shaderc_compute_shader},
    {"prefilter.comp.glsl", shaderc_compute_shader},
    {"brdf.comp.glsl", shaderc_compute_shader},
};

std::string read_file(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return {};
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

} // namespace

int main(int argc, char** argv)
{
    const std::filesystem::path shader_dir =
        (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path(VKENGINE_SHADER_DIR);

    shaderc::Compiler compiler;
    shaderc::CompileOptions options;
    options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
    options.SetTargetSpirv(shaderc_spirv_version_1_6);
    options.SetOptimizationLevel(shaderc_optimization_level_performance);
    // Same shader-side constants and include resolution the renderer uses, so a shader
    // that only compiles in one of the two places cannot pass here and fail there.
    options.AddMacroDefinition(vkengine::kHiZLevelMacro, std::to_string(vkengine::kMaxHiZLevels));
    options.AddMacroDefinition(vkengine::kCullViewMacro, std::to_string(vkengine::kVkCullViewCount));
    options.AddMacroDefinition(vkengine::kCameraViewMacro, std::to_string(vkengine::kVkCameraCullView));
    options.AddMacroDefinition(vkengine::kBindlessTextureMacro, std::to_string(vkengine::kBindlessTextureCount));
    options.AddMacroDefinition(vkengine::kMaxPointLightsMacro, std::to_string(vkengine::kMaxPointLights));
    options.AddMacroDefinition(vkengine::kMaxLightsPerTileMacro, std::to_string(vkengine::kMaxLightsPerTile));
    // Same include resolution the renderer uses, so a shader that only compiles because a
    // header was found cannot pass here and fail there.
    options.SetIncluder(std::make_unique<vkengine::ShaderIncluder>(shader_dir));

    uint32_t checked = 0;
    uint32_t failures = 0;
    for (const ShaderSource& shader : kShaders)
    {
        const std::filesystem::path path = shader_dir / shader.file;
        const std::string source = read_file(path);
        if (source.empty())
        {
            spdlog::error("shader_check: '{}' is missing or empty", path.string());
            ++failures;
            continue;
        }
        ++checked;
        const shaderc::SpvCompilationResult result =
            compiler.CompileGlslToSpv(source.data(), source.size(), shader.kind, shader.file, options);
        if (result.GetCompilationStatus() != shaderc_compilation_status_success)
        {
            spdlog::error("shader_check: '{}' failed to compile:\n{}", shader.file, result.GetErrorMessage());
            ++failures;
        }
    }

    if (failures != 0)
    {
        spdlog::error("shader_check: {} of {} shaders failed validation", failures, checked);
        return 1;
    }
    spdlog::info("shader_check: {} shaders compiled cleanly", checked);
    return 0;
}
