#include "core/paths.hpp"

#include "core/log.hpp"

#include <cstdlib>
#include <fstream>
#include <vector>

namespace vkengine
{

namespace
{

    std::filesystem::path g_root;
    std::filesystem::path g_shader_directory;
    std::filesystem::path g_asset_directory;
    std::filesystem::path g_cache_root;
    std::filesystem::path g_shader_cache_directory;

    // The two directories a root has to hold. See the header for why the test is not simply "the
    // directory exists".
    bool is_resource_root(const std::filesystem::path& candidate)
    {
        std::error_code error;
        const bool usable = std::filesystem::is_directory(candidate / "shaders", error) &&
            std::filesystem::is_directory(candidate / "assets", error);
        error.clear();
        return usable;
    }

    // Creates `directory` if needed, then proves it is writable by writing a file into it.
    //
    // Asking create_directories is not enough: on a read-only mount, and for a directory that
    // already exists, it reports success -- which is exactly the case this has to detect. The probe
    // is removed again, so a successful test leaves nothing behind but the (empty) directory.
    bool is_writable_directory(const std::filesystem::path& directory)
    {
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        if (error)
        {
            return false;
        }

        const std::filesystem::path probe = directory / ".vkengine-write-probe";
        {
            std::ofstream stream(probe, std::ios::binary | std::ios::trunc);
            if (!stream)
            {
                return false;
            }
            stream << 'x';
            if (!stream)
            {
                return false;
            }
        }
        std::filesystem::remove(probe, error);
        return true;
    }

    // The per-user cache the platform defines, used when the root itself is not writable.
    std::filesystem::path platform_cache_directory()
    {
#if defined(_WIN32)
        if (const char* local = std::getenv("LOCALAPPDATA"); local != nullptr && *local != '\0')
        {
            return std::filesystem::path(local) / "vkengine" / "cache";
        }
#elif defined(__APPLE__)
        if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0')
        {
            return std::filesystem::path(home) / "Library" / "Caches" / "vkengine";
        }
#else
        if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && *xdg != '\0')
        {
            return std::filesystem::path(xdg) / "vkengine";
        }
        if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0')
        {
            return std::filesystem::path(home) / ".cache" / "vkengine";
        }
#endif
        return {};
    }

    std::filesystem::path resolve_cache_root(const std::filesystem::path& root)
    {
        const std::filesystem::path inside = root / "cache";
        if (is_writable_directory(inside))
        {
            return inside;
        }

        const std::filesystem::path fallback = platform_cache_directory();
        if (!fallback.empty() && is_writable_directory(fallback))
        {
            spdlog::info("Resource root '{}' is not writable; caches go to '{}'", root.string(), fallback.string());
            return fallback;
        }

        // Neither location works. Carry on without caches rather than refusing to start: the shaders
        // still compile, they are just compiled again on every launch.
        spdlog::warn("No writable cache directory; shader and pipeline caches are disabled");
        return {};
    }

} // namespace

bool initialize_runtime_paths(const char* executable_path, const std::string& explicit_root)
{
    std::error_code error;
    std::filesystem::path executable = std::filesystem::absolute(executable_path, error);
    if (error)
    {
        error.clear();
        executable = executable_path;
    }
    const std::filesystem::path executable_directory = executable.parent_path();

    // Where the resources may be, in order.
    //
    // Beside the executable comes first: a build that copied its resources next to the binary is
    // self-contained, and preferring some other tree that happens to be on the machine would make
    // the binary's behaviour depend on what else is installed.
    //
    // `<exe>/../../..` is the layout this project builds into,
    // `<root>/binaries/<platform>/<configure>/vkengine.exe`, so the root is three levels up;
    // `<exe>/../share/vkengine` is where install() puts the resources under a `bin/` prefix. Both
    // are listed here rather than derived from a build-time constant because the same binary can be
    // arranged either way after the fact.
    std::vector<std::filesystem::path> candidates;
    candidates.push_back(executable_directory);
    candidates.push_back(executable_directory.parent_path().parent_path().parent_path());
    candidates.push_back(executable_directory.parent_path() / "share" / "vkengine");
    candidates.push_back(std::filesystem::path(VKENGINE_DEV_ROOT));

    if (!explicit_root.empty())
    {
        // A named root that is not usable is an error, not a hint. Falling through to the search
        // would load whatever it found instead -- so a typo in --root would quietly render from a
        // different tree, which is precisely the state a single root exists to make impossible. It
        // did exactly that until this was checked.
        if (!is_resource_root(explicit_root))
        {
            spdlog::critical("Resource root '{}' does not hold both 'shaders/' and 'assets/'", explicit_root);
            return false;
        }
        g_root = explicit_root;
    }
    else
    {
        for (const std::filesystem::path& candidate : candidates)
        {
            if (is_resource_root(candidate))
            {
                g_root = candidate;
                break;
            }
        }
        if (g_root.empty())
        {
            std::string tried;
            for (const std::filesystem::path& candidate : candidates)
            {
                tried += (tried.empty() ? "" : ", ") + candidate.string();
            }
            spdlog::critical("No resource root found: none of [{}] holds both 'shaders/' and 'assets/'", tried);
            return false;
        }
    }

    g_shader_directory = g_root / "shaders";
    g_asset_directory = g_root / "assets";

    // Unlike the root, this is decided by probing rather than by reasoning about which layout was
    // matched: "is this directory writable" is the actual question, and the answer does not depend
    // on which of the candidates above happened to win.
    g_cache_root = resolve_cache_root(g_root);
    g_shader_cache_directory = g_cache_root.empty() ? std::filesystem::path() : g_cache_root / "shaders";

    spdlog::info("Runtime paths: root='{}', cache='{}'", g_root.string(),
                 g_cache_root.empty() ? std::string("<disabled>") : g_cache_root.string());
    return true;
}

const std::filesystem::path& resource_root() { return g_root; }
const std::filesystem::path& shader_directory() { return g_shader_directory; }
const std::filesystem::path& asset_directory() { return g_asset_directory; }
const std::filesystem::path& cache_root() { return g_cache_root; }
const std::filesystem::path& shader_cache_directory() { return g_shader_cache_directory; }

std::filesystem::path pipeline_cache_path()
{
    if (g_cache_root.empty())
    {
        return {};
    }
    // Absolute, under the cache root: a relative path would silently create and read a different
    // cache for every working directory the app is launched from.
    return g_cache_root / "pipelines.cache";
}

} // namespace vkengine
