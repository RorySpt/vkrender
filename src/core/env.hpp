#pragma once

#include <cstdlib>

namespace vkengine
{

// The VKENGINE_* switches and diagnostics (the table in README.md) are read from the
// environment. They go through these accessors rather than std::getenv at each call site
// for two reasons:
//
//  - The MSVC CRT marks getenv deprecated ("unsafe") and clang-cl reports that as
//    -Wdeprecated-declarations: fifteen warnings in this tree at /W4, all the same one. The
//    replacement it suggests, _dupenv_s, allocates and has to be freed, and several of
//    these readers run once per frame, so that trade is the wrong way round here. The
//    warning is suppressed at the single call below instead of at every caller.
//  - Each call site used to parse the raw value itself with std::atof, which turns a typo
//    (VKENGINE_LOD_THRESHOLD=of) into 0 rather than into the default already written next
//    to it. env_float/env_int keep that default unless the value parses, which is what a
//    diagnostic switch should do.
//
// Nothing is cached: a variable that is read per frame stays a per-frame read, because
// std::getenv is a lookup and not a syscall. read_env() in core/log.hpp is the owning
// version of the same thing, for the callers that want a std::string.

#if defined(_MSC_VER) && defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif

// The value of `name`, or nullptr when it is not set. The pointer belongs to the C runtime
// and stays valid until the environment is modified, which this project never does.
inline const char* env_value(const char* name)
{
    return std::getenv(name);
}

#if defined(_MSC_VER) && defined(__clang__)
#pragma clang diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

// Whether `name` is set at all, whatever its value. This is the shape most of the switches
// use: set it to anything to turn the diagnostic on.
inline bool env_enabled(const char* name)
{
    return env_value(name) != nullptr;
}

// `name` as a float, or `fallback` when it is unset or does not parse at all.
inline float env_float(const char* name, float fallback)
{
    const char* value = env_value(name);
    if (value == nullptr)
    {
        return fallback;
    }
    char* end = nullptr;
    const float parsed = std::strtof(value, &end);
    // A value that consumed no characters ("", "of") is a typo, not a zero: the default is
    // kept rather than silently disabling whatever this variable controls.
    return end != value ? parsed : fallback;
}

// `name` as an int, or `fallback` when it is unset or does not parse at all. Base 10, which
// is what every caller of this wants.
inline int env_int(const char* name, int fallback)
{
    const char* value = env_value(name);
    if (value == nullptr)
    {
        return fallback;
    }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    return end != value ? static_cast<int>(parsed) : fallback;
}

} // namespace vkengine
