#pragma once

#include <filesystem>

namespace vkengine
{

void initialize_runtime_paths(const char* executable_path);
const std::filesystem::path& shader_directory();
const std::filesystem::path& shader_cache_directory();
const std::filesystem::path& asset_directory();
// Writable cache beside the executable. Resolved from argv[0] rather than the
// working directory so the same cache is found regardless of where the process
// was started from.
std::filesystem::path pipeline_cache_path();

} // namespace vkengine
