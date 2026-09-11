#include "core/paths.hpp"

#include "core/log.hpp"

#include <array>

namespace vkengine
{

namespace
{

    std::filesystem::path g_shader_directory = VKENGINE_DEV_SHADER_DIR;
    std::filesystem::path g_shader_cache_directory = VKENGINE_DEV_SHADER_CACHE_DIR;
    std::filesystem::path g_asset_directory = VKENGINE_DEV_ASSET_DIR;
    std::filesystem::path g_executable_directory;

    std::filesystem::path first_existing(const std::array<std::filesystem::path, 3>& candidates)
    {
        std::error_code error;
        for (const std::filesystem::path& candidate : candidates)
        {
            if (std::filesystem::is_directory(candidate, error))
                return candidate;
            error.clear();
        }
        return candidates.back();
    }

} // namespace

void initialize_runtime_paths(const char* executable_path)
{
    std::error_code error;
    std::filesystem::path executable = std::filesystem::absolute(executable_path, error);
    if (error)
    {
        error.clear();
        executable = executable_path;
    }
    const std::filesystem::path executable_directory = executable.parent_path();
    const std::filesystem::path package_root = executable_directory.parent_path() / "share" / "vkengine";
    g_executable_directory = executable_directory;

    g_shader_directory = first_existing(
        {executable_directory / "shaders", package_root / "shaders", std::filesystem::path(VKENGINE_DEV_SHADER_DIR)});
    g_asset_directory = first_existing(
        {executable_directory / "assets", package_root / "assets", std::filesystem::path(VKENGINE_DEV_ASSET_DIR)});

    // Installed builds keep writable caches beside the executable; development
    // builds retain their per-build-tree cache.
    if (g_shader_directory == package_root / "shaders" || g_shader_directory == executable_directory / "shaders")
        g_shader_cache_directory = executable_directory / "shader_cache";
    else
        g_shader_cache_directory = VKENGINE_DEV_SHADER_CACHE_DIR;

    spdlog::info("Runtime paths: shaders='{}', assets='{}'", g_shader_directory.string(),
                 g_asset_directory.string());
}

const std::filesystem::path& shader_directory() { return g_shader_directory; }
const std::filesystem::path& shader_cache_directory() { return g_shader_cache_directory; }
const std::filesystem::path& asset_directory() { return g_asset_directory; }

std::filesystem::path pipeline_cache_path()
{
    // Beside the executable. A relative path would silently create / read a
    // different cache for every working directory the app is launched from.
    return g_executable_directory.empty() ? std::filesystem::path("vkengine_pipelines.cache")
                                          : g_executable_directory / "vkengine_pipelines.cache";
}

} // namespace vkengine
