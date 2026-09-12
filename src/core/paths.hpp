#pragma once

#include <filesystem>
#include <string>

namespace vkengine
{

// Resolves the directory that read-only resources are loaded from.
//
// One root rather than one per resource kind. Resolving shaders and assets separately gave each of
// them its own list of candidates, and the product of those lists is a set of states nobody wants:
// a fresh asset tree beside the executable with the shaders still coming from the source tree is
// one of them, and it renders something that is neither the installed nor the development
// configuration without saying so. A single decision cannot produce that state.
//
// `explicit_root` comes from the command line or the environment. When it is empty the root is
// searched for, in this order: beside the executable (portable), the workspace layout this project
// builds into, the installed layout, the source tree (a development build).
//
// A candidate is a root when it holds **both** `shaders/` and `assets/` -- not merely when it is a
// directory, which every candidate trivially is. Without that test the first candidate would win
// unconditionally.
//
// Returns false when a named root is not usable, or when no candidate is. The caller reports that
// instead of continuing: starting without resources turns one clear failure into a file-not-found
// error somewhere deep in loading.
bool initialize_runtime_paths(const char* executable_path, const std::string& explicit_root);

// The resolved root, and the two read-only directories under it. Empty until
// initialize_runtime_paths has succeeded.
const std::filesystem::path& resource_root();
const std::filesystem::path& shader_directory();
const std::filesystem::path& asset_directory();

// Where the runtime is allowed to write: compiled SPIR-V and the Vulkan pipeline cache.
//
// Writable state is not part of the resource root's contract, because the two roles pull in
// opposite directions. A checkout, an unpacked distribution and a build tree all want the cache
// *inside* the root -- one directory holds the whole state, and deleting the root resets
// everything. An installed root lives under `share/` or `Program Files`, which is read-only by
// design and shared between users, so a cache written there would be wrong even where it is
// permitted.
//
// So the root is probed, not assumed: `<root>/cache` when it can actually be written to,
// otherwise the platform's per-user cache location (`%LOCALAPPDATA%`, `$XDG_CACHE_HOME` or
// `~/.cache`, `~/Library/Caches`). Empty when neither is writable -- a read-only run is still a
// valid run, it just recompiles.
const std::filesystem::path& cache_root();

// Under cache_root(); empty when caching is unavailable. Callers must test for that before joining
// a file name onto them: `path() / "x"` yields the relative `"x"`, which would be written to
// whatever the working directory happens to be.
const std::filesystem::path& shader_cache_directory();
std::filesystem::path pipeline_cache_path();

} // namespace vkengine
