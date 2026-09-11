#pragma once

#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include <cstdlib>
#include <string>
#include <string_view>

namespace vkengine
{

// Maps a VKENGINE_LOG value to a spdlog level. Accepts the usual names
// (trace/debug/info/warn/error/critical/off) and "warning" as an alias.
inline spdlog::level::level_enum parse_log_level(std::string_view text, spdlog::level::level_enum fallback)
{
    if (text == "trace")
        return spdlog::level::trace;
    if (text == "debug")
        return spdlog::level::debug;
    if (text == "info")
        return spdlog::level::info;
    if (text == "warn" || text == "warning")
        return spdlog::level::warn;
    if (text == "err" || text == "error")
        return spdlog::level::err;
    if (text == "critical")
        return spdlog::level::critical;
    if (text == "off")
        return spdlog::level::off;
    return fallback;
}

// Reads an environment variable into a std::string. std::getenv is flagged as
// deprecated by the MSVC CRT ("unsafe"), which this project builds with warnings
// as errors in tidy, so go through _dupenv_s on Windows.
inline std::string read_env(const char* name)
{
#ifdef _WIN32
    char* buffer = nullptr;
    size_t size = 0;
    if (_dupenv_s(&buffer, &size, name) != 0 || buffer == nullptr)
        return {};
    std::string value(buffer);
    std::free(buffer);
    return value;
#else
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string();
#endif
}

inline void init_log()
{
    spdlog::set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    // Release builds default to info: debug-level logging of every path probe,
    // shader cache hit and per-frame diagnostic is not what a shipped build
    // should emit, and there was previously no way to turn it down without
    // recompiling. VKENGINE_LOG overrides either default.
    spdlog::level::level_enum level = spdlog::level::info;
#ifdef _DEBUG
    level = spdlog::level::debug;
#endif
    const std::string requested = read_env("VKENGINE_LOG");
    if (!requested.empty())
    {
        level = parse_log_level(requested, level);
    }
    spdlog::set_level(level);
}

} // namespace vkengine
