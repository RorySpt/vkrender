#pragma once

#include <filesystem>

namespace vkengine
{

void initialize_runtime_paths(const char* executable_path);
const std::filesystem::path& shader_directory();
const std::filesystem::path& shader_cache_directory();
const std::filesystem::path& asset_directory();

} // namespace vkengine
