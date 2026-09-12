#pragma once

#include "core/env.hpp"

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

// Reads an environment variable into a std::string, for the callers that want an owned copy
// (the log level is parsed from one). The environment access itself, including the CRT's
// getenv deprecation, lives in core/env.hpp.
inline std::string read_env(const char* name)
{
    const char* value = env_value(name);
    return value != nullptr ? std::string(value) : std::string();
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
